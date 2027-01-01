"""Stand-ins for Docker, a container and Pi, for the tests of `pi_session_lib` and of the harness that uses it: canned Pi
events, a process that plays them back, and a `docker` that only records. Not a test module itself.
"""

import json
import queue
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

LIBS = Path(__file__).resolve().parent.parent / "libs"
if str(LIBS) not in sys.path:
    sys.path.insert(0, str(LIBS))

import pi_session_lib as lib  # noqa: E402

BASE, HEAD = "harness/base", "harness/change"  # the refs of a harness session, unless a test gives its own


def event(kind: str, **fields) -> bytes:
    return (json.dumps({"type": kind, **fields}) + "\n").encode("utf-8")


def turn(tool_names=()) -> bytes:
    """One turn as Pi emits it: turn_start, a tool call and its result for each name, then turn_end."""
    out = event("turn_start")
    for name in tool_names:
        out += event("tool_execution_start", toolCallId="c", toolName=name, args={})
        out += event("tool_execution_end", toolCallId="c", toolName=name, result={}, isError=False)
    return out + event("turn_end", message={"role": "assistant", "content": []}, toolResults=[])


def final_message(text: str) -> bytes:
    return event("message_end", message={"role": "assistant", "content": [{"type": "text", "text": text}]})


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeStdout:
    """A binary stream with `read1`: hands out the canned chunks, then either ends or, for a silent Pi, waits for a kill."""

    def __init__(self, chunks, hang: bool = False) -> None:
        self._chunks: queue.Queue = queue.Queue()
        for chunk in chunks:
            self._chunks.put(chunk)
        if not hang:
            self._chunks.put(b"")

    def read1(self, _size: int) -> bytes:
        return self._chunks.get()

    def close_stream(self) -> None:
        self._chunks.put(b"")


class FakeProcess:
    def __init__(self, chunks, hang: bool = False, returncode: int = 0, wait_times_out: bool = False) -> None:
        self.stdout = FakeStdout(chunks, hang)
        self.returncode = returncode
        self.killed = False
        self._wait_times_out = wait_times_out  # the first wait() raises TimeoutExpired, as a docker client that will not end does

    def wait(self, timeout=None) -> int:
        if self._wait_times_out:
            self._wait_times_out = False
            raise subprocess.TimeoutExpired("docker", timeout)
        return self.returncode

    def kill(self) -> None:
        self.killed = True


class Recorder:
    """Stands in for `docker kill`: records that it ran and lets a hung fake stream end, as a killed container's does."""

    def __init__(self, process: FakeProcess) -> None:
        self.process, self.calls = process, 0

    def __call__(self) -> None:
        self.calls += 1
        self.process.stdout.close_stream()


class FakeContainer:
    """Stands in for `docker run` in a whole session: it keeps what the container was given (read while the folders exist),
    leaves results files in the results mount as the review tool does, and plays Pi's events."""

    def __init__(self, calls, *, results=("reasoning",), hang: bool = False, returncode: int = 0,
                 record: Optional[str] = None) -> None:
        self.calls, self.results, self.hang, self.returncode = calls, results, hang, returncode
        self.record = record
        self.runs = 0

    def __call__(self, command, stderr_file) -> FakeProcess:
        self.runs += 1
        self.command = command
        self.targets = [re.search(r"target=([^,]+)", command[i + 1]).group(1) for i, part in enumerate(command) if part == "--mount"]
        config, agent = mount_source(command, lib.C_CONFIG), mount_source(command, lib.C_AGENT)
        self.scratch = config.parent
        self.reviewers = json.loads((config / "reviewers.json").read_text(encoding="utf-8"))
        self.prompt_files = {p.name: p.read_text(encoding="utf-8") for p in sorted((config / "prompts").glob("*"))}
        self.servers = json.loads((agent / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]
        self.server = self.servers[lib.MCP_SERVER_NAME]
        self.model_url = json.loads((agent / "models.json").read_text(encoding="utf-8"))["providers"][lib.PROVIDER]["baseUrl"]
        self.relay_settings = json.loads((config / lib.RELAY_SETTINGS).read_text(encoding="utf-8"))
        self.relay_script = (config / lib.RELAY_SCRIPT).read_bytes()
        if self.record is not None:
            (mount_source(command, lib.C_RESULTS) / lib.RELAY_RECORD).write_text(self.record, encoding="utf-8")
        findings = mount_source(command, lib.C_FINDINGS)
        self.findings = {p.name: p.read_text(encoding="utf-8") for p in findings.iterdir()} if findings else None
        database = mount_source(command, lib.C_DB)
        self.database_existed = (database / lib.DB_FILE_NAME).is_file()
        for number, kind in enumerate(self.results):
            (mount_source(command, lib.C_RESULTS) / f"{kind}-{number}.json").write_text(
                json.dumps({"type": kind, "run_id": f"run{number}", "review_id": "r"}), encoding="utf-8")
        chunks = [event("turn_start"), *self.calls, event("turn_end"), event("agent_settled", aborted=False)]
        return FakeProcess(chunks[:2] if self.hang else chunks, self.hang, self.returncode)


class FakeDocker:
    """Stands in for `_docker` (`kill`, `rm`, `ps`): records each command; `ps` lists the container `listed` more times."""

    def __init__(self, listed: int = 0, log=None) -> None:
        self.commands, self.listed, self.log = [], listed, log

    def __call__(self, docker, *args):
        self.commands.append(args)
        if self.log is not None:
            self.log.append(args[0])
        out = b""
        if args[0] == "ps" and self.listed > 0:
            self.listed, out = self.listed - 1, b"abc123\n"
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr=b"")


def review_args(review_type: str = "reasoning", head: str = HEAD, findings=None, **params) -> dict:
    """The arguments of the `review` call a session is for; `params` replaces or adds keys of its params."""
    sent = {"repo_path": lib.C_REPO, "base_ref": BASE, "head_ref": head, **params}
    if findings is not None:
        sent.setdefault("findings_file", findings)
    return {"type": review_type, "params": sent}


def review_call(args: dict, *, ran: bool = True, text: str = "Reasoning review: 0 finding(s)", error: bool = False,
                call_id: str = "c1") -> bytes:
    """A `review` call as Pi emits it. Pi sends the start record before it checks the arguments; the end record carries
    `durationMs` only when the tool ran."""
    end = {"toolCallId": call_id, "toolName": lib.REVIEW_TOOL, "isError": error or not ran,
           "result": {"content": [{"type": "text", "text": text}]}}
    if ran:
        end["durationMs"] = 1200
    return event("tool_execution_start", toolCallId=call_id, toolName=lib.REVIEW_TOOL, args=args) + event("tool_execution_end", **end)


def mount_source(command: list, target: str):
    """The host folder `command` mounts at `target`, or None."""
    for spec in (command[i + 1] for i, part in enumerate(command) if part == "--mount"):
        fields = dict(part.split("=", 1) for part in spec.split(",") if "=" in part)
        if fields["target"] == target:
            return Path(fields["source"])
    return None


def run(chunks, *, max_turns=10, timeout=600, hang=False, clock=None, returncode=0):
    """Runs the driver's loop over canned output; returns (result, kill recorder, tracker)."""
    clock = clock or FakeClock()
    tracker = lib.CapTracker(max_turns, timeout, clock)
    process = FakeProcess(chunks, hang, returncode)
    recorder = Recorder(process)
    with tempfile.TemporaryDirectory() as tmp:
        result = lib.run_capped(["docker", "run"], tracker, spawn=lambda command, stderr: process, kill_container=recorder,
                              stderr_path=Path(tmp) / "stderr.log")
    return result, recorder, tracker


def command_for(mounts: lib.Mounts) -> list:
    return lib.docker_run_command(
        docker="docker", image="img", name="n", mounts=mounts, model="m", prompt="p", memory="4g", cpus="2", pids_limit=256,
        time_limit_seconds=615,
    )
