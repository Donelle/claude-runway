#!/usr/bin/env python3
"""Tests for harness/pi/pi_driver.py: the capped driver that runs Pi in a container against the codebase-reviewer.

No Docker, no LM Studio, no network: the process the driver starts is replaced by a fake that plays back canned Pi events,
and the container kill by a recorder. What this proves is the driver's own logic (reading Pi's stream, counting, stopping,
and which host folders the container can see); that Pi, Docker and the MCP server work together is checked by hand (see
harness/pi/README.md).

Stdlib-only (unittest, no pytest).

    .venv/bin/python -m unittest discover -s tests
"""

import contextlib
import dataclasses
import io
import json
import os
import queue
import re
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from typing import Optional
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
PI_DIR = REPO_ROOT / "harness" / "pi"
for _directory in (PI_DIR, REPO_ROOT / "libs", REPO_ROOT / "harness" / "live-tests" / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as changesets  # noqa: E402
import pi_driver as d  # noqa: E402
import reviewer_db_lib  # noqa: E402
import score_run  # noqa: E402

# What stands in for a claim of the change list, for the commit that fixed the defect and for another change's own text. None may
# ever reach the container's repository.
KEY_MARKER = "CHANGE-LIST-MARKER-4f9d1c"
FIX_MARKER = "THE-FIX-71c0aa"
OTHER_CHANGE_MARKER = "CHANGE-06-ONLY-8a2e7b"
BASE, HEAD = changesets.BASE_REF, changesets.HEAD_REF
REAL_LIST = changesets.CHANGE_SET_PATH
BASE_FILES = {
    "libs/version_lib.py": "base\n",
    ".github/instructions/rules.instructions.md": '---\napplyTo: "**/*.py"\n---\nA rule.\n',
}


def fixture_git(repo: Path, *args: str) -> str:
    """git in a fixture repository, with the user's own configuration left out (a signing key or hook of theirs must not matter)."""
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", *args],
                          check=True, capture_output=True, text=True, errors="replace", env=env)
    return done.stdout


def make_changes(parent: Path) -> dict:
    """A stand-in for a public repository, its change list and the cache. The repository has an older commit, the base, then
    `change-02` (with a defect), its fix on top, and `change-06` (clean) beside them, each changing `libs/version_lib.py`. Returns
    `{"cache", "list", "public", "base", "change-02", "change-06", "fix"}`."""
    public, cache, made = parent / "public", parent / "cache", {}
    public.mkdir()

    def commit(message: str, text: str) -> str:
        # newline="\n" on every file git commits here: write_text would turn each "\n" into "\r\n" on Windows, and git runs with no
        # configuration of the user's, so the CRLF would be committed and then read back by the tests.
        (public / "libs" / "version_lib.py").write_text(text, encoding="utf-8", newline="\n")
        fixture_git(public, "add", "-A")
        fixture_git(public, "commit", "-q", "-m", message)
        return fixture_git(public, "rev-parse", "HEAD").strip()

    fixture_git(public, "init", "-q")
    for relative, text in BASE_FILES.items():
        path = public / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    commit("older", "older\n")
    made["base"] = commit("base", "base\n")
    made["change-02"] = commit("the change", "change-02\n")
    made["fix"] = commit(FIX_MARKER, FIX_MARKER + "\n")
    fixture_git(public, "checkout", "-q", "--detach", made["base"])
    made["change-06"] = commit("another change", f"change-06\n{OTHER_CHANGE_MARKER}\n")
    defect = {"id": "F1", "claim": KEY_MARKER, "fix": made["fix"], "message": KEY_MARKER, "lines": {"libs/version_lib.py": ["1"]}}
    entry = {"repository": "https://example.invalid/public", "licence": "MIT"}
    listed = {"changes": [{"id": "change-02", **entry, "commit": made["change-02"], "defects": [defect]},
                          {"id": "change-06", **entry, "commit": made["change-06"], "clean": True, "defects": []}]}
    (parent / "list.json").write_text(json.dumps(listed), encoding="utf-8")
    for name in ("change-02", "change-06"):
        changesets.fetch_change(cache, changesets.Change(name, str(public), "MIT", made[name]))
    return {**made, "public": public, "cache": cache, "list": parent / "list.json"}


# One for the whole module: the driver only reads from it, and building it takes a few dozen git calls.
_FIXTURE: dict = {}


def setUpModule():
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # git's object files are read-only, which Windows will not delete
    _FIXTURE["tmp"] = tmp
    _FIXTURE["made"] = make_changes(Path(tmp.name))
    _FIXTURE["patch"] = mock.patch.object(changesets, "CHANGE_SET_PATH", made()["list"])
    _FIXTURE["patch"].start()


def tearDownModule():
    _FIXTURE.pop("patch").stop()
    _FIXTURE.pop("tmp").cleanup()


def made() -> dict:
    return _FIXTURE["made"]


def cache() -> Path:
    return made()["cache"]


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


FINDINGS = {"findings": [{"file": "libs/version_lib.py", "line_start": 35, "line_end": 35, "class": "logic",
                          "claim": "the success test is inverted", "failing_input": "returncode 0", "quote": "if x:",
                          "reviewers": ["general"]}]}
RUBRIC = [{"name": "wrong-result", "level": "moderate", "score": 0.5, "definition": "Wrong data for valid input."}]


def reviewer(role: str = "reasoning", **changes) -> dict:
    return {"name": role, "model": f"{role}-model", "prompt": "p", "active": True, "type": [role], "loadOnDemand": False, **changes}


def reviewers_for(role: str) -> dict:
    return {"rubric": RUBRIC if role == "classifier" else [], "reviewers": [reviewer(role)]}


def review_args(review_type: str = "reasoning", head: str = HEAD, findings=None, **params) -> dict:
    """The arguments of the `review` call a session is for; `params` replaces or adds keys of its params."""
    sent = {"repo_path": d.C_REPO, "base_ref": BASE, "head_ref": head, **params}
    if findings is not None:
        sent.setdefault("findings_file", findings)
    return {"type": review_type, "params": sent}


def review_call(args: dict, *, ran: bool = True, text: str = "Reasoning review: 0 finding(s)", error: bool = False,
                call_id: str = "c1") -> bytes:
    """A `review` call as Pi emits it. Pi sends the start record before it checks the arguments; the end record carries
    `durationMs` only when the tool ran."""
    end = {"toolCallId": call_id, "toolName": d.REVIEW_TOOL, "isError": error or not ran,
           "result": {"content": [{"type": "text", "text": text}]}}
    if ran:
        end["durationMs"] = 1200
    return event("tool_execution_start", toolCallId=call_id, toolName=d.REVIEW_TOOL, args=args) + event("tool_execution_end", **end)


def mount_source(command: list, target: str):
    """The host folder `command` mounts at `target`, or None."""
    for spec in (command[i + 1] for i, part in enumerate(command) if part == "--mount"):
        fields = dict(part.split("=", 1) for part in spec.split(",") if "=" in part)
        if fields["target"] == target:
            return Path(fields["source"])
    return None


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
        config, agent = mount_source(command, d.C_CONFIG), mount_source(command, d.C_AGENT)
        self.scratch = config.parent
        self.reviewers = json.loads((config / "reviewers.json").read_text(encoding="utf-8"))
        self.prompt_files = {p.name: p.read_text(encoding="utf-8") for p in sorted((config / "prompts").glob("*"))}
        self.server = json.loads((agent / "mcp.json").read_text(encoding="utf-8"))["mcpServers"][d.MCP_SERVER_NAME]
        self.model_url = json.loads((agent / "models.json").read_text(encoding="utf-8"))["providers"][d.PROVIDER]["baseUrl"]
        self.relay_settings = json.loads((config / d.RELAY_SETTINGS).read_text(encoding="utf-8"))
        self.relay_script = (config / d.RELAY_SCRIPT).read_bytes()
        if self.record is not None:
            (mount_source(command, d.C_RESULTS) / d.RELAY_RECORD).write_text(self.record, encoding="utf-8")
        findings = mount_source(command, d.C_FINDINGS)
        self.findings = {p.name: p.read_text(encoding="utf-8") for p in findings.iterdir()} if findings else None
        database = mount_source(command, d.C_DB)
        self.database_existed = (database / d.DB_FILE_NAME).is_file()
        for number, kind in enumerate(self.results):
            (mount_source(command, d.C_RESULTS) / f"{kind}-{number}.json").write_text(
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


@contextlib.contextmanager
def fake_root():
    """A stand-in for this checkout (`REPO_ROOT`). A session mounts its `libs/` and `mcpservers/` and keeps the harness database
    under it, so a test that runs a session never creates a database in the real checkout. No real docker command runs either."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp).resolve() / "root"
        for name in ("libs", "mcpservers"):
            (root / name).mkdir(parents=True)
        with mock.patch.object(d, "REPO_ROOT", root), mock.patch.object(d, "_docker", FakeDocker()):
            yield root


def run(chunks, *, max_turns=10, max_tool_calls=30, timeout=600, hang=False, clock=None, returncode=0):
    """Runs the driver's loop over canned output; returns (result, kill recorder, tracker)."""
    clock = clock or FakeClock()
    tracker = d.CapTracker(max_turns, max_tool_calls, timeout, clock)
    process = FakeProcess(chunks, hang, returncode)
    recorder = Recorder(process)
    with tempfile.TemporaryDirectory() as tmp:
        result = d.run_capped(["docker", "run"], tracker, spawn=lambda command, stderr: process, kill_container=recorder,
                              stderr_path=Path(tmp) / "stderr.log")
    return result, recorder, tracker


class LineSplitterTests(unittest.TestCase):
    def test_splits_on_lf_and_strips_a_cr(self):
        self.assertEqual(d.LineSplitter().feed(b'{"a":1}\r\n{"b":2}\n'), ['{"a":1}', '{"b":2}'])

    def test_a_record_split_across_chunks_is_joined(self):
        splitter = d.LineSplitter()
        self.assertEqual(splitter.feed(b'{"a":'), [])
        self.assertEqual(splitter.feed(b'1}\n'), ['{"a":1}'])

    def test_a_multibyte_character_split_across_chunks_is_not_corrupted(self):
        record = '{"t":"é"}\n'.encode("utf-8")
        cut = record.index("é".encode("utf-8")) + 1  # between the two bytes of é
        splitter = d.LineSplitter()
        self.assertEqual(splitter.feed(record[:cut]), [])
        self.assertEqual(splitter.feed(record[cut:]), ['{"t":"é"}'])

    def test_unicode_line_separators_inside_a_string_do_not_split_the_record(self):
        # U+2028 and U+2029 are legal inside a JSON string. str.splitlines() would cut this record in three. The characters
        # are built with chr() because they are invisible and a file write once stripped them from the source, which left
        # a test that passed for any splitter; the assertions below fail if they are ever missing again.
        value = f"a{chr(0x2028)}b{chr(0x2029)}c"
        record = json.dumps({"t": value}, ensure_ascii=False)
        self.assertIn(chr(0x2028), record)
        self.assertIn(chr(0x2029), record)
        self.assertEqual(len(record.splitlines()), 3)  # what a splitlines-based reader would have made of it
        lines = d.LineSplitter().feed((record + "\n").encode("utf-8"))
        self.assertEqual(lines, [record])
        self.assertEqual(d.parse_event(lines[0]), {"t": value})

    def test_flush_returns_a_last_record_with_no_lf(self):
        splitter = d.LineSplitter()
        splitter.feed(b'{"a":1}')
        self.assertEqual(splitter.flush(), ['{"a":1}'])
        self.assertEqual(splitter.flush(), [])


class ParseEventTests(unittest.TestCase):
    def test_blank_non_json_and_non_object_lines_are_not_events(self):
        for line in ("", "   ", "not json", "[1, 2]", "3", '"text"'):
            self.assertIsNone(d.parse_event(line), line)

    def test_an_object_is_an_event(self):
        self.assertEqual(d.parse_event('{"type":"turn_start"}'), {"type": "turn_start"})

    def test_message_text_joins_the_text_blocks_of_an_assistant_message_only(self):
        content = [{"type": "text", "text": "a"}, {"type": "toolCall"}, {"type": "text", "text": "b"}]
        self.assertEqual(d.message_text({"message": {"role": "assistant", "content": content}}), "ab")
        self.assertEqual(d.message_text({"message": {"role": "user", "content": "hi"}}), "")
        self.assertEqual(d.message_text({"message": {"role": "assistant", "content": "plain"}}), "plain")
        self.assertEqual(d.message_text({}), "")


class CapTrackerTests(unittest.TestCase):
    def test_finishing_in_the_last_allowed_turn_is_not_a_cap(self):
        tracker = d.CapTracker(2, 30, 600, FakeClock())
        for _ in range(2):
            self.assertIsNone(tracker.observe({"type": "turn_start"}))
            tracker.observe({"type": "turn_end"})
        self.assertEqual((tracker.turns_started, tracker.turns), (2, 2))

    def test_the_turn_after_the_limit_trips_it(self):
        tracker = d.CapTracker(2, 30, 600, FakeClock())
        reasons = [tracker.observe({"type": "turn_start"}) for _ in range(3)]
        self.assertEqual(reasons, [None, None, "turns"])

    def test_a_flood_of_tool_calls_inside_one_turn_trips_the_tool_cap(self):
        # The case a turn cap alone misses: one turn, endless tool calls.
        tracker = d.CapTracker(10, 3, 600, FakeClock())
        tracker.observe({"type": "turn_start"})
        reasons = [tracker.observe({"type": "tool_execution_start", "toolName": "read"}) for _ in range(4)]
        self.assertEqual(reasons, [None, None, None, "tool_calls"])
        self.assertEqual(tracker.turns_started, 1)

    def test_the_clock_runs_out_without_any_event(self):
        clock = FakeClock()
        tracker = d.CapTracker(10, 30, 60, clock)
        self.assertFalse(tracker.out_of_time())
        clock.now = 61
        self.assertTrue(tracker.out_of_time())

    def test_review_calls_and_errors_are_counted_by_the_reviewer_tool_name(self):
        tracker = d.CapTracker(10, 30, 600, FakeClock())
        tracker.observe({"type": "tool_execution_start", "toolName": "read"})
        tracker.observe({"type": "tool_execution_start", "toolName": d.REVIEW_TOOL})
        tracker.observe({"type": "tool_execution_end", "toolName": d.REVIEW_TOOL, "isError": True})
        tracker.observe({"type": "tool_execution_end", "toolName": "read", "isError": True})
        self.assertEqual((tracker.tool_calls, tracker.review_calls, tracker.review_errors), (2, 1, 1))

    def test_the_last_assistant_text_is_kept_and_agent_settled_is_noted(self):
        tracker = d.CapTracker(10, 30, 600, FakeClock())
        tracker.observe(json.loads(final_message("first")))
        tracker.observe(json.loads(final_message("last")))
        tracker.observe({"type": "agent_settled", "aborted": False})
        self.assertEqual((tracker.final_text, tracker.settled), ("last", True))


class RunCappedTests(unittest.TestCase):
    def test_a_run_that_calls_the_reviewer_and_settles_completes(self):
        chunks = [turn([d.REVIEW_TOOL]), final_message("two findings"), event("agent_settled", aborted=False)]
        result, kill, _ = run(chunks)
        self.assertEqual(result.stopped_by, "completed")
        self.assertEqual((result.turns, result.tool_calls, result.review_calls), (1, 1, 1))
        self.assertEqual(result.final_text, "two findings")
        self.assertEqual(kill.calls, 0)
        self.assertEqual(result.exit_status(), 0)

    def test_an_aborted_settle_is_not_a_completed_run(self):
        # Pi settles with aborted=true when the run was cut short; whatever the container's exit code, that is not a pass.
        for container_exit in (0, 1, 130):
            result, _, tracker = run([turn([d.REVIEW_TOOL]), event("agent_settled", aborted=True)], returncode=container_exit)
            self.assertTrue(tracker.settled and tracker.aborted)
            self.assertEqual((result.stopped_by, result.exit_status()), ("aborted", 1), container_exit)

    def test_a_settle_followed_by_a_failing_container_is_an_error_not_a_pass(self):
        # Pi settles before it shuts its MCP server down, so an OOM kill (137) or a crash in that shutdown ends nonzero after a
        # clean settle: the run must not read as success, as the docs say a failed container is exit 1.
        for container_exit in (1, 137):
            result, _, tracker = run([turn([d.REVIEW_TOOL]), event("agent_settled", aborted=False)], returncode=container_exit)
            self.assertTrue(tracker.settled)
            self.assertEqual((result.stopped_by, result.exit_status()), ("error", 1), container_exit)

    def test_a_settle_that_is_not_aborted_still_completes(self):
        result, _, tracker = run([turn([d.REVIEW_TOOL]), event("agent_settled", aborted=False)])
        self.assertFalse(tracker.aborted)
        self.assertEqual((result.stopped_by, result.exit_status()), ("completed", 0))

    def test_a_run_that_never_calls_the_reviewer_is_not_a_pass(self):
        result, _, _ = run([turn(["read"]), event("agent_settled", aborted=False)])
        self.assertEqual(result.stopped_by, "completed")
        self.assertEqual(result.exit_status(), 1)

    def test_the_turn_cap_kills_the_container(self):
        result, kill, _ = run([turn() * 5], max_turns=2)
        self.assertEqual(result.stopped_by, "turns")
        self.assertEqual(kill.calls, 1)
        self.assertEqual(result.exit_status(), 3)

    def test_the_tool_call_cap_kills_the_container_inside_one_turn(self):
        flood = event("turn_start") + event("tool_execution_start", toolName="read") * 50
        result, kill, _ = run([flood], max_tool_calls=5)
        self.assertEqual((result.stopped_by, result.turns), ("tool_calls", 0))
        self.assertEqual((kill.calls, result.exit_status()), (1, 3))

    def test_a_silent_pi_is_stopped_by_the_wall_clock(self):
        # No bytes ever arrive, so only the clock can stop it. The clock is already past the limit.
        clock = FakeClock()
        clock.now = 1000
        tracker = d.CapTracker(10, 30, 600, clock)
        tracker._started = 0  # started long ago, so the 600 s are used up
        process = FakeProcess([], hang=True)
        recorder = Recorder(process)
        with tempfile.TemporaryDirectory() as tmp:
            result = d.run_capped(["docker"], tracker, spawn=lambda command, stderr: process, kill_container=recorder,
                                  stderr_path=Path(tmp) / "e.log")
        self.assertEqual((result.stopped_by, recorder.calls, result.exit_status()), ("timeout", 1, 3))

    def test_a_stream_that_ends_without_a_settle_is_an_error_and_the_container_is_stopped(self):
        # The output of a `docker` client that was killed or crashed ends while its container goes on running with no caps, so
        # a stream that ends without a clean finish is followed by a `docker kill` (a no-op if the container already exited).
        result, kill, _ = run([turn()], returncode=137)
        self.assertEqual((result.stopped_by, kill.calls, result.exit_status()), ("error", 1, 1))
        # A clean container exit does not make it a finished run: without a settle, Pi never said it was done.
        result, kill, _ = run([turn()], returncode=0)
        self.assertEqual((result.stopped_by, kill.calls, result.exit_status()), ("error", 1, 1))

    def test_a_settle_followed_by_a_failing_container_also_stops_it(self):
        result, kill, _ = run([turn(), event("agent_settled", aborted=False)], returncode=137)
        self.assertEqual((result.stopped_by, kill.calls), ("error", 1))

    def test_an_interrupt_stops_the_client_before_the_container(self):
        # If the daemon has not created the container yet `docker kill` fails, so the client must already be dead by then or it
        # goes on to create the container.
        order = []

        class Process(FakeProcess):
            def kill(self):
                order.append("client")
                super().kill()

        process = Process([turn()], hang=True)
        recorder = Recorder(process)

        def kill_container():
            order.append("container")
            recorder()

        def interrupt(_event):
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(KeyboardInterrupt):
            d.run_capped(["docker"], d.CapTracker(10, 30, 600, FakeClock()), spawn=lambda c, e: process,
                         kill_container=kill_container, stderr_path=Path(tmp) / "e.log", on_event=interrupt)
        self.assertEqual(order, ["client", "container"])

    def test_an_interrupt_straight_after_the_client_starts_is_covered_too(self):
        process = FakeProcess([turn()], hang=True)
        recorder = Recorder(process)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(d.threading, "Thread", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            d.run_capped(["docker"], d.CapTracker(10, 30, 600, FakeClock()), spawn=lambda c, e: process,
                         kill_container=recorder, stderr_path=Path(tmp) / "e.log")
        self.assertEqual((recorder.calls, process.killed), (1, True))

    def test_noise_between_events_is_ignored(self):
        chunks = [b"warning: something\n", b"\n", turn([d.REVIEW_TOOL]), b"{broken\n", event("agent_settled", aborted=False)]
        result, _, _ = run(chunks)
        self.assertEqual((result.stopped_by, result.review_calls), ("completed", 1))

    def test_events_split_across_reads_are_still_counted(self):
        whole = turn([d.REVIEW_TOOL]) + event("agent_settled", aborted=False)
        result, _, _ = run([whole[:17], whole[17:60], whole[60:]])
        self.assertEqual((result.turns, result.review_calls, result.stopped_by), (1, 1, "completed"))

    def test_the_reviewers_own_result_is_returned_beside_the_callers_summary(self):
        end = event("tool_execution_end", toolName=d.REVIEW_TOOL, isError=False,
                    result={"content": [{"type": "text", "text": "2 finding(s)\n- backup.py:6-8 shell injection"}]})
        result, _, _ = run([event("turn_start"), event("tool_execution_start", toolName=d.REVIEW_TOOL), end,
                            final_message("injection, off by one"), event("agent_settled", aborted=False)])
        self.assertEqual(result.final_text, "injection, off by one")
        self.assertEqual(result.review_text, "2 finding(s)\n- backup.py:6-8 shell injection")

    def test_a_refusal_the_review_tool_returns_as_text_counts_as_a_review_error(self):
        # The tool answers a refused review with ordinary text starting "Error:" and isError false (a bad reviewers file,
        # nothing to run). Without this the run would exit 0.
        for text in ("Error: no active reasoning reviewer is configured; nothing to run", "  Error: Reviewers file 'x' is invalid"):
            end = event("tool_execution_end", toolName=d.REVIEW_TOOL, isError=False, result={"content": [{"type": "text", "text": text}]})
            result, _, _ = run([event("turn_start"), event("tool_execution_start", toolName=d.REVIEW_TOOL), end,
                                event("agent_settled", aborted=False)])
            self.assertEqual((result.review_calls, result.review_errors, result.exit_status()), (1, 1, 1), text)

    def test_a_result_that_only_mentions_an_error_later_is_not_a_refusal(self):
        text = "Reasoning review: 1 finding(s)\n## error-handling (1)\n- a.py:3 Error: swallowed exception"
        end = event("tool_execution_end", toolName=d.REVIEW_TOOL, isError=False, result={"content": [{"type": "text", "text": text}]})
        result, _, _ = run([event("turn_start"), event("tool_execution_start", toolName=d.REVIEW_TOOL), end,
                            event("agent_settled", aborted=False)])
        self.assertEqual((result.review_errors, result.exit_status()), (0, 0))

    def test_a_long_reviewer_result_is_returned_whole(self):
        # It was once cut at 4,000 characters with no marker, which would have passed for the whole result.
        text = "finding " * 2000
        end = event("tool_execution_end", toolName=d.REVIEW_TOOL, isError=False, result={"content": [{"type": "text", "text": text}]})
        result, _, _ = run([event("turn_start"), end, event("agent_settled", aborted=False)])
        self.assertEqual(result.review_text, text)

    def test_when_every_review_call_errored_the_run_is_not_a_pass(self):
        errored = d.RunResult(stopped_by="completed", review_calls=2, review_errors=2)
        mixed = d.RunResult(stopped_by="completed", review_calls=2, review_errors=1)
        self.assertEqual((errored.exit_status(), mixed.exit_status()), (1, 0))

    def test_another_tools_result_is_not_taken_for_the_reviewers(self):
        end = event("tool_execution_end", toolName="read", isError=False, result={"content": [{"type": "text", "text": "file text"}]})
        result, _, _ = run([event("turn_start"), end, event("agent_settled", aborted=False)])
        self.assertEqual(result.review_text, "")

    def test_an_event_is_counted_before_it_is_reported(self):
        # The progress line says "turn N": N must already include the turn that has just started (it once printed turn 0).
        seen = []
        tracker = d.CapTracker(10, 30, 600, FakeClock())
        process = FakeProcess([turn() + turn() + event("agent_settled", aborted=False)])
        with tempfile.TemporaryDirectory() as tmp:
            d.run_capped(["docker"], tracker, spawn=lambda command, stderr: process, kill_container=Recorder(process),
                         stderr_path=Path(tmp) / "e.log",
                         on_event=lambda e: seen.append(tracker.turns_started) if e.get("type") == "turn_start" else None)
        self.assertEqual(seen, [1, 2])

    def test_an_exception_while_reading_still_stops_the_container(self):
        # A failed log write, say: without this the container would go on, uncapped, while its folders are deleted.
        process = FakeProcess([turn(), event("agent_settled", aborted=False)])
        recorder = Recorder(process)

        def explode(_event):
            raise OSError("log write failed")

        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(OSError):
            d.run_capped(["docker"], d.CapTracker(10, 30, 600, FakeClock()), spawn=lambda c, e: process,
                         kill_container=recorder, stderr_path=Path(tmp) / "e.log", on_event=explode)
        self.assertEqual(recorder.calls, 1)

    def test_ctrl_c_while_waiting_for_the_client_after_the_stream_ended_still_stops_the_container(self):
        # The stream has drained and the read loop's cleanup has finished; the interrupt lands in the final wait.
        class InterruptedWait(FakeProcess):
            def wait(self, timeout=None):
                raise KeyboardInterrupt

        process = InterruptedWait([turn(), event("agent_settled", aborted=False)])
        recorder = Recorder(process)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(KeyboardInterrupt):
            d.run_capped(["docker"], d.CapTracker(10, 30, 600, FakeClock()), spawn=lambda c, e: process,
                         kill_container=recorder, stderr_path=Path(tmp) / "e.log")
        self.assertEqual((recorder.calls, process.killed), (1, True))

    def test_ctrl_c_while_reading_still_stops_the_container(self):
        process = FakeProcess([turn()], hang=True)
        recorder = Recorder(process)

        def interrupt(_event):
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(KeyboardInterrupt):
            d.run_capped(["docker"], d.CapTracker(10, 30, 600, FakeClock()), spawn=lambda c, e: process,
                         kill_container=recorder, stderr_path=Path(tmp) / "e.log", on_event=interrupt)
        self.assertEqual(recorder.calls, 1)

    def test_a_client_that_will_not_end_has_its_container_stopped_and_not_only_the_client(self):
        process = FakeProcess([event("agent_settled", aborted=False)], wait_times_out=True)
        recorder = Recorder(process)
        with tempfile.TemporaryDirectory() as tmp:
            result = d.run_capped(["docker"], d.CapTracker(10, 30, 600, FakeClock()), spawn=lambda c, e: process,
                                  kill_container=recorder, stderr_path=Path(tmp) / "e.log")
        self.assertEqual((recorder.calls, process.killed), (1, True))
        self.assertEqual(result.stopped_by, "completed")

    def test_a_run_that_ends_by_itself_never_runs_docker_kill(self):
        result, kill, _ = run([turn([d.REVIEW_TOOL]), event("agent_settled", aborted=False)])
        self.assertEqual((result.stopped_by, kill.calls), ("completed", 0))

    def test_the_stderr_tail_is_returned(self):
        process = FakeProcess([event("agent_settled", aborted=False)])
        tracker = d.CapTracker(10, 30, 600, FakeClock())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e.log"

            def spawn(command, stderr_file):
                stderr_file.write(b"reviewer: connected\n")
                stderr_file.flush()
                return process

            result = d.run_capped(["docker"], tracker, spawn=spawn, kill_container=Recorder(process), stderr_path=path)
        self.assertEqual(result.stderr_tail, ["reviewer: connected"])


def mounts_in(root: Path) -> d.Mounts:
    paths = {name: root / name for name in ("repo", "config", "agent", "results")}
    for path in paths.values():
        path.mkdir()
    return d.Mounts(d.REPO_ROOT / "libs", d.REPO_ROOT / "mcpservers", db=d.harness_db_dir(d.REPO_ROOT), **paths)


def command_for(mounts: d.Mounts) -> list:
    return d.docker_run_command(
        docker="docker", image="img", name="n", mounts=mounts, model="m", prompt="p", memory="4g", cpus="2", pids_limit=256,
        time_limit_seconds=615,
    )


class DockerCommandTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.mounts = mounts_in(Path(self._tmp.name))
        self.command = command_for(self.mounts)

    def mount_specs(self) -> list:
        return [self.command[i + 1] for i, part in enumerate(self.command) if part == "--mount"]

    def test_the_reviewer_code_the_repo_and_the_config_are_read_only_and_only_three_mounts_are_writable(self):
        specs = self.mount_specs()
        self.assertEqual(len(specs), 7)
        writable = [spec for spec in specs if not spec.endswith(",readonly")]
        self.assertEqual(sorted(re.search(r"target=([^,]+)", s).group(1) for s in writable), [d.C_AGENT, d.C_DB, d.C_RESULTS])

    def test_a_findings_folder_is_one_more_mount_and_read_only(self):
        self.mounts.findings = Path(self._tmp.name) / "findings"
        self.command = command_for(self.mounts)
        specs = self.mount_specs()
        self.assertEqual(len(specs), 8)
        (spec,) = [s for s in specs if f"target={d.C_FINDINGS}," in s]
        self.assertTrue(spec.endswith(",readonly"), spec)

    def test_mounts_use_the_mount_flag_never_v_so_a_windows_path_cannot_be_misread(self):
        self.assertNotIn("-v", self.command)
        self.assertNotIn("--volume", self.command)

    def test_the_resource_limits_the_environment_and_the_hardening_are_present(self):
        text = " ".join(self.command)
        for expected in ("--memory 4g", "--cpus 2", "--pids-limit 256", "--cap-drop ALL", "no-new-privileges", "--init",
                         f"PI_CODING_AGENT_DIR={d.C_AGENT}", "PI_TELEMETRY=0", "PI_OFFLINE=1", "PI_SKIP_VERSION_CHECK=1", "--rm"):
            self.assertIn(expected, text)

    def test_pi_is_limited_to_read_only_tools_plus_the_reviewer_server(self):
        tools = self.command[self.command.index("--tools") + 1]
        self.assertEqual(tools, "read,grep,find,ls,mcp__reviewer__*")
        for forbidden in ("bash", "edit", "write"):
            self.assertNotIn(forbidden, tools.split(","))

    def test_the_prompt_is_one_argument_after_the_double_dash_not_text_in_a_shell_string(self):
        prompt = 'it\'s "quoted"; rm -rf /'
        command = d.docker_run_command(docker="docker", image="img", name="n", mounts=self.mounts, model="m", prompt=prompt,
                                       memory="4g", cpus="2", pids_limit=1, time_limit_seconds=615)
        self.assertNotIn("sh", command[command.index("--entrypoint") + 1])  # no shell to splice it into...
        self.assertEqual(command.count(prompt), 1)
        self.assertEqual(command[-1], prompt)  # ...and handed over whole, as the last argument after "--"
        self.assertEqual(command[-2], "--")

    def test_the_mcp_file_registers_the_reviewer_with_the_scratch_database(self):
        server = d.mcp_file("http://host.docker.internal:1234/v1")["mcpServers"][d.MCP_SERVER_NAME]
        self.assertEqual(server["command"], d.C_VENV_PYTHON)
        self.assertEqual(server["exposure"], "direct")
        self.assertEqual(server["env"]["CLAUDE_RUNWAY_CODEBASE_REVIEWER_DB"], f"{d.C_DB}/codebase-reviewer.db")
        # In the mounted folder too, so the review's summary event outlives the container.
        self.assertEqual(server["env"]["CLAUDE_RUNWAY_METRICS_DB"], f"{d.C_DB}/metrics.db")
        self.assertEqual(server["env"]["REVIEW_OUTPUT_DIR"], d.C_RESULTS)
        self.assertEqual(server["env"]["REVIEWERS_FILE"], f"{d.C_CONFIG}/reviewers.json")
        self.assertEqual(server["env"]["CLAUDE_RUNWAY_LMSTUDIO_URL"], "http://host.docker.internal:1234/v1")
        self.assertNotIn("REVIEW_ID", server["env"])
        server = d.mcp_file("http://h:1234/v1", review_id="run-7")["mcpServers"][d.MCP_SERVER_NAME]
        self.assertEqual(server["env"]["REVIEW_ID"], "run-7")

    def test_the_mcp_file_leaves_both_timeouts_to_their_own_defaults_unless_asked(self):
        server = d.mcp_file("http://h:1234/v1")["mcpServers"][d.MCP_SERVER_NAME]
        self.assertNotIn("timeout", server)
        self.assertNotIn("CLAUDE_RUNWAY_LMSTUDIO_TIMEOUT_SECONDS", server["env"])

    def test_each_timeout_goes_where_the_program_that_enforces_it_reads_it(self):
        # Pi reads `timeout` (seconds) off the server entry; the reviewer reads its own limit from its environment.
        server = d.mcp_file("http://h:1234/v1", mcp_timeout=300)["mcpServers"][d.MCP_SERVER_NAME]
        self.assertEqual(server["timeout"], 300)
        self.assertNotIn("CLAUDE_RUNWAY_LMSTUDIO_TIMEOUT_SECONDS", server["env"])
        server = d.mcp_file("http://h:1234/v1", lmstudio_timeout=120)["mcpServers"][d.MCP_SERVER_NAME]
        self.assertNotIn("timeout", server)
        self.assertEqual(server["env"]["CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS"], "120")

    def test_display_url_hides_a_user_name_and_password_and_nothing_else(self):
        self.assertEqual(d.display_url("http://alice:s3cret@host.docker.internal:1234/v1"), "http://***@host.docker.internal:1234/v1")
        self.assertEqual(d.display_url("http://alice@h:1/v1"), "http://***@h:1/v1")
        self.assertEqual(d.display_url("http://h:1234/v1"), "http://h:1234/v1")

    def test_the_driver_source_spells_each_event_name_it_counts(self):
        # Only a spelling guard: it reads the driver's own source, so it cannot tell whether Pi uses these names. They come
        # from Pi's docs (json.md) and were seen in a real run's event log; the cap and counting tests above feed the same
        # names in, so a misspelling in the driver alone would make those fail.
        source = (PI_DIR / "pi_driver.py").read_text(encoding="utf-8")
        for name in ("turn_start", "turn_end", "tool_execution_start", "tool_execution_end", "agent_settled", "message_end"):
            self.assertIn(f'"{name}"', source)


class UnsafeMountsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.home = self.root / "home"
        (self.home / ".claude").mkdir(parents=True)
        (self.home / ".pi" / "agent").mkdir(parents=True)

    def fresh_mounts(self) -> d.Mounts:
        """A default Mounts in a new subdirectory, so one test can build several."""
        return mounts_in(Path(tempfile.mkdtemp(dir=self.root)))

    def test_the_default_layout_is_safe(self):
        self.assertEqual(d.unsafe_mounts(self.fresh_mounts(), self.home, d.REPO_ROOT), [])

    def test_the_checkout_itself_is_refused(self):
        mounts = self.fresh_mounts()
        mounts.repo = d.REPO_ROOT
        self.assertTrue(d.unsafe_mounts(mounts, self.home, d.REPO_ROOT))

    def test_a_folder_that_contains_the_checkout_is_refused(self):
        mounts = self.fresh_mounts()
        mounts.results = d.REPO_ROOT.parent
        self.assertTrue(d.unsafe_mounts(mounts, self.home, d.REPO_ROOT))

    def test_only_libs_and_mcpservers_may_come_from_inside_the_checkout_and_only_read_only(self):
        mounts = self.fresh_mounts()
        mounts.repo = d.REPO_ROOT / "tests"
        self.assertTrue(d.unsafe_mounts(mounts, self.home, d.REPO_ROOT))
        # The same folder as a writable mount is refused too: the exception is for read-only code.
        mounts = self.fresh_mounts()
        mounts.agent = d.REPO_ROOT / "libs"
        self.assertTrue(d.unsafe_mounts(mounts, self.home, d.REPO_ROOT))

    def test_claude_and_pi_folders_are_refused_whatever_the_mount_is_called(self):
        for sub in (".claude", ".pi", ".pi/agent"):
            mounts = self.fresh_mounts()
            mounts.agent = self.home / sub
            self.assertTrue(d.unsafe_mounts(mounts, self.home, d.REPO_ROOT), sub)

    def test_a_folder_that_contains_the_home_claude_folder_is_refused(self):
        mounts = self.fresh_mounts()
        mounts.results = self.home
        self.assertTrue(d.unsafe_mounts(mounts, self.home, d.REPO_ROOT))

    def fake_checkout(self) -> Path:
        checkout = Path(tempfile.mkdtemp(dir=self.root))
        (checkout / "libs").mkdir()
        (checkout / "mcpservers").mkdir()
        return checkout

    def test_the_reviewer_code_of_a_real_checkout_is_accepted(self):
        checkout = self.fake_checkout()
        self.assertEqual(d.unsafe_mounts(self.mounts_of(checkout), self.home, checkout), [])

    def mounts_of(self, checkout: Path) -> d.Mounts:
        mounts = self.fresh_mounts()
        mounts.libs, mounts.mcpservers = checkout / "libs", checkout / "mcpservers"
        mounts.db = d.harness_db_dir(checkout)
        return mounts

    def problems_with(self, field_name: str, folder: Path, checkout: Path) -> list:
        mounts = self.mounts_of(checkout)
        setattr(mounts, field_name, folder)
        return d.unsafe_mounts(mounts, self.home, checkout)

    def test_the_database_folder_is_the_only_writable_part_of_the_checkout_and_only_as_the_database_mount(self):
        checkout = self.fake_checkout()
        database = d.harness_db_dir(checkout)
        database.mkdir(parents=True)
        self.assertEqual(self.problems_with("db", database, checkout), [])
        # The same folder as any other mount, the folders above it, and a folder inside it are all refused.
        for field_name in ("repo", "config", "agent", "results", "findings"):
            with self.subTest(field=field_name):
                self.assertTrue(self.problems_with(field_name, database, checkout))
        for folder in (database.parent, database.parent.parent, checkout, database / "inner", database.parent / "db2"):
            with self.subTest(db=str(folder.relative_to(checkout.parent))):
                self.assertTrue(self.problems_with("db", folder, checkout))

    def test_a_database_folder_that_is_a_symlink_or_sits_below_one_is_refused(self):
        outside = Path(tempfile.mkdtemp(dir=self.root))
        (outside / "db").mkdir()
        for linked in ("db", "logs"):
            with self.subTest(linked=linked):
                checkout = self.fake_checkout()
                database = d.harness_db_dir(checkout)
                link = database if linked == "db" else database.parent
                link.parent.mkdir(parents=True)
                try:
                    link.symlink_to(outside / "db" if linked == "db" else outside, target_is_directory=True)
                except OSError as error:  # Windows without the symlink privilege
                    self.skipTest(f"cannot create a symlink here: {error}")
                problems = d.unsafe_mounts(self.mounts_of(checkout), self.home, checkout)
                self.assertTrue(any("own harness database folder" in p for p in problems), problems)

    def test_a_database_folder_under_the_home_claude_folder_is_still_refused(self):
        # The exception is for "inside the checkout" alone: it does not excuse an overlap with ~/.claude or ~/.pi.
        checkout = self.home / ".claude" / "checkout"
        for name in ("libs", "mcpservers"):
            (checkout / name).mkdir(parents=True)
        problems = d.unsafe_mounts(self.mounts_of(checkout), self.home, checkout)
        self.assertTrue(any("~/.claude" in p and "db" in p for p in problems), problems)

    def test_a_symlinked_reviewer_folder_is_refused_wherever_it_points(self):
        # Without this check a link to an unrelated folder (say ~/.ssh) passed: it overlaps none of the three roots.
        outside = Path(tempfile.mkdtemp(dir=self.root))
        for name in ("libs", "mcpservers"):
            for target in (outside, self.home / ".claude"):
                checkout = self.fake_checkout()
                (checkout / name).rmdir()
                try:
                    (checkout / name).symlink_to(target, target_is_directory=True)
                except OSError as error:  # Windows without the symlink privilege
                    self.skipTest(f"cannot create a symlink here: {error}")
                mounts = self.fresh_mounts()
                mounts.libs, mounts.mcpservers = checkout / "libs", checkout / "mcpservers"
                problems = d.unsafe_mounts(mounts, self.home, checkout)
                self.assertTrue(any(f"own {name}/ folder" in p for p in problems), (name, target, problems))

    def test_reviewer_code_from_another_folder_is_refused(self):
        checkout = self.fake_checkout()
        mounts = self.fresh_mounts()
        mounts.libs = self.fake_checkout() / "libs"
        mounts.mcpservers = checkout / "mcpservers"
        self.assertTrue(d.unsafe_mounts(mounts, self.home, checkout))


class ReviewersFileTests(unittest.TestCase):
    def test_the_built_file_is_one_reasoning_reviewer_with_the_model_and_context_given(self):
        data = d.reviewers_file("some-model", 4096, True)
        (reviewer,) = data["reviewers"]
        self.assertEqual((reviewer["model"], reviewer["contextLength"], reviewer["loadOnDemand"], reviewer["type"]),
                         ("some-model", 4096, True, ["reasoning"]))

    def test_the_built_file_is_accepted_by_the_servers_own_validator(self):
        from codebase_reviewer_config_lib import validate_reviewers
        # The function's own output, as is. This once added the missing `rubric` key itself before validating, which hid
        # that the default (no --config) file was refused by the server.
        validate_reviewers(d.reviewers_file("m", 8192, False))

    def test_the_models_file_points_pi_at_lm_studio_with_the_model_and_context(self):
        data = d.models_file("a/b", 8192, "http://host.docker.internal:1234/v1")
        provider = data["providers"][d.PROVIDER]
        self.assertEqual((provider["api"], provider["baseUrl"]), ("openai-completions", "http://host.docker.internal:1234/v1"))
        self.assertEqual(provider["models"], [{"id": "a/b", "contextWindow": 8192}])

    def test_a_caller_temperature_is_written_into_the_model_entry_and_0_is_one(self):
        for value in (0, 0.4):
            with self.subTest(value=value):
                data = d.models_file("a/b", 8192, "http://x/v1", value)
                self.assertEqual(data["providers"][d.PROVIDER]["models"],
                                 [{"id": "a/b", "contextWindow": 8192, "samplingParams": {"temperature": value}}])

    def test_a_session_spec_is_made_by_field_name_only(self):
        # A field inserted in the middle must not move what a positional argument means: a positional call is refused.
        with self.assertRaises(TypeError):
            d.SessionSpec("m", d.reviewers_file("m", 8192, False), "http://x/v1")  # pyright: ignore[reportCallIssue]

    def test_a_sessions_caller_temperature_is_in_the_models_file_it_mounts(self):
        spec = d.SessionSpec(model="m", reviewers=d.reviewers_file("m", 8192, False), lmstudio_url="http://x/v1",
                             cache=cache(), caller_temperature=0.4)
        with d.prepared_session(spec) as prepared:
            written = json.loads((prepared.mounts.agent / "models.json").read_text(encoding="utf-8"))
        self.assertEqual(written["providers"][d.PROVIDER]["models"][0]["samplingParams"], {"temperature": 0.4})


class CallerSamplingTests(unittest.TestCase):
    SAMPLING = {"top_k": 20, "top_p": 0.95, "repeat_penalty": 1.1, "presence_penalty": 0.0}

    def test_the_settings_go_in_the_model_entry_beside_the_temperature_or_alone(self):
        for temperature, expected in ((0.4, {"temperature": 0.4, **self.SAMPLING}), (None, self.SAMPLING)):
            with self.subTest(temperature=temperature):
                data = d.models_file("a/b", 8192, "http://x/v1", temperature, self.SAMPLING)
                self.assertEqual(data["providers"][d.PROVIDER]["models"][0]["samplingParams"], expected)
        self.assertNotIn("samplingParams", d.models_file("a/b", 8192, "http://x/v1", None, {})["providers"][d.PROVIDER]["models"][0])

    def test_a_sessions_settings_are_in_the_models_file_it_mounts(self):
        spec = d.SessionSpec(model="m", reviewers=d.reviewers_file("m", 8192, False), lmstudio_url="http://x/v1",
                             cache=cache(), caller_sampling={"top_k": 20})
        with d.prepared_session(spec) as prepared:
            written = json.loads((prepared.mounts.agent / "models.json").read_text(encoding="utf-8"))
        self.assertEqual(written["providers"][d.PROVIDER]["models"][0]["samplingParams"], {"top_k": 20})


class ConfigTests(unittest.TestCase):
    def write(self, data) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "config.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    REVIEWER = {"name": "g", "model": "m1", "prompt": "p", "active": True, "type": ["reasoning"], "loadOnDemand": True, "contextLength": 8192}

    def test_stages_is_dropped_and_an_empty_rubric_is_added(self):
        path = self.write({"stages": ["reasoning"], "reviewers": [self.REVIEWER]})
        self.assertEqual(d.reviewers_from_config(path), {"rubric": [], "reviewers": [self.REVIEWER]})

    def test_a_config_using_a_file_the_container_lacks_is_refused(self):
        with self.assertRaisesRegex(ValueError, "translator"):
            d.reviewers_from_config(self.write({"reviewers": [{**self.REVIEWER, "translator": "x.py"}]}))
        entry = {"name": "r", "level": "low", "score": 0.5, "definition": "d", "definitionFile": "x.md"}
        with self.assertRaisesRegex(ValueError, "definitionFile"):
            d.reviewers_from_config(self.write({"rubric": [entry], "reviewers": [self.REVIEWER]}))

    def test_a_verifier_or_classifier_alone_is_accepted_for_its_own_type_only(self):
        rubric = [{"name": "r", "level": "low", "score": 0.5, "definition": "d"}]
        for role in ("verifier", "classifier"):
            path = self.write({"rubric": rubric, "reviewers": [{**self.REVIEWER, "type": [role]}]})
            with self.subTest(role=role):
                self.assertEqual(d.reviewers_from_config(path, role)["reviewers"][0]["type"], [role])
                other = "classifier" if role == "verifier" else "verifier"
                with self.assertRaisesRegex(ValueError, f"no active {other} reviewer"):
                    d.reviewers_from_config(path, other)

    def test_an_understand_reviewer_converts_for_its_own_type(self):
        path = self.write({"reviewers": [{**self.REVIEWER, "name": "u", "type": ["understand"], "tools": ["read_file", "grep"]}, self.REVIEWER]})
        converted = d.reviewers_from_config(path, "understand")
        self.assertIn(["understand"], [reviewer["type"] for reviewer in converted["reviewers"]])

    def test_every_real_config_converts_for_each_type_it_has_a_reviewer_of(self):
        configs = [c for c in sorted((REPO_ROOT / "harness" / "live-tests" / "configs").glob("*.json")) if ".baselines." not in c.name]
        self.assertTrue(configs)
        seen: set = set()
        for config in configs:
            data = json.loads(config.read_text(encoding="utf-8"))
            roles = {role for r in data["reviewers"] if r.get("active", True) for role in r["type"]}
            for role in sorted(roles):
                with self.subTest(config=config.name, role=role):
                    d.reviewers_from_config(config, role)
                    seen.add(role)
        self.assertLessEqual({"reasoning", "verifier", "classifier"}, seen)

    def test_only_a_classifier_session_is_given_the_rubric_and_a_classifier(self):
        # A full pipeline config's rubric holds the change list's claims, so a reasoning or verifier session must not hold it.
        rubric = [{"name": "F1", "level": "high", "score": 0.5, "definition": "the claim"}]
        classifier = {**self.REVIEWER, "name": "c", "model": "m3", "type": ["classifier"]}
        both = {**self.REVIEWER, "name": "vc", "model": "m2", "type": ["verifier", "classifier"]}
        path = self.write({"rubric": rubric, "reviewers": [self.REVIEWER, both, classifier]})
        whole = d.reviewers_from_config(path, "reasoning")
        self.assertEqual(whole["rubric"], rubric)  # the config as a whole is unchanged: the orchestrator reads it this way
        for role in ("reasoning", "verifier"):
            with self.subTest(role=role):
                got = d.session_reviewers(whole, role)
                self.assertEqual(got["rubric"], [])
                self.assertNotIn("classifier", {r for entry in got["reviewers"] for r in entry["type"]})
                self.assertNotIn("c", [entry["name"] for entry in got["reviewers"]])
                self.assertNotIn("m3", d.models_in(got))
                d.validate_reviewers(json.loads(json.dumps(got)))  # and the review tool accepts what is left
        self.assertEqual([r["name"] for r in d.session_reviewers(whole, "verifier")["reviewers"]], ["g", "vc"])
        got = d.session_reviewers(whole, "classifier")
        self.assertEqual(got["rubric"], rubric)
        self.assertEqual([entry["type"] for entry in got["reviewers"]], [["reasoning"], ["verifier", "classifier"], ["classifier"]])
        self.assertEqual(whole["rubric"], rubric)  # nothing was changed in place


    def test_models_in_can_be_narrowed_to_one_type(self):
        data = {"reviewers": [{**self.REVIEWER, "model": "a"}, {**self.REVIEWER, "model": "b", "type": ["verifier"]}]}
        self.assertEqual((d.models_in(data, "verifier"), d.models_in(data, "reasoning")), (["b"], ["a"]))

    def test_a_config_with_no_active_reasoning_reviewer_is_refused(self):
        # The driver asks for review type "reasoning", which needs a reasoning reviewer, so the server would refuse it
        # with a plain "Error:" result, which a run would then have reported as a pass.
        for reviewers in ([{**self.REVIEWER, "type": ["verifier"]}], [{**self.REVIEWER, "active": False}]):
            with self.subTest(reviewers=reviewers), self.assertRaisesRegex(ValueError, "no active reasoning reviewer"):
                d.reviewers_from_config(self.write({"reviewers": reviewers}))

    def test_a_config_whose_reasoning_reviewer_sits_beside_others_is_accepted(self):
        verifier = {**self.REVIEWER, "name": "v", "type": ["verifier"]}
        result = d.reviewers_from_config(self.write({"reviewers": [self.REVIEWER, verifier]}))
        self.assertEqual([r["name"] for r in result["reviewers"]], ["g", "v"])

    def test_a_rubric_that_is_not_a_list_is_refused_not_iterated(self):
        for rubric in (None, "text", 3, {"name": "x"}):
            with self.subTest(rubric=rubric), self.assertRaises(ValueError):
                d.reviewers_from_config(self.write({"rubric": rubric, "reviewers": [self.REVIEWER]}))

    def test_a_rubric_that_is_not_a_list_is_a_usage_error_not_a_traceback(self):
        path = self.write({"rubric": None, "reviewers": [self.REVIEWER]})
        completed = subprocess.run([sys.executable, "-I", str(PI_DIR / "pi_driver.py"), "--dry-run", "--model", "m", "--config", str(path)],
                                   capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)

    def test_missing_unreadable_and_invalid_configs_say_so(self):
        with self.assertRaisesRegex(ValueError, "cannot read"):
            d.reviewers_from_config(Path("does-not-exist.json"))
        with self.assertRaisesRegex(ValueError, "no 'reviewers'"):
            d.reviewers_from_config(self.write({"stages": []}))
        with self.assertRaises(ValueError):
            d.reviewers_from_config(self.write({"reviewers": [{"name": "g"}]}))

    def test_models_in_lists_active_reviewers_once_each_in_order(self):
        data = {"reviewers": [{**self.REVIEWER, "model": "b"}, {**self.REVIEWER, "model": "a"}, {**self.REVIEWER, "model": "b"},
                              {**self.REVIEWER, "model": "off", "active": False}]}
        self.assertEqual(d.models_in(data), ["b", "a"])


class ContainerUrlTests(unittest.TestCase):
    """The container cannot use `localhost` (that is itself), so a loopback URL has its host swapped and nothing else."""

    def test_localhost_becomes_the_container_alias_and_the_port_and_path_are_kept(self):
        self.assertEqual(d.container_url("http://localhost:1234/v1"), "http://host.docker.internal:1234/v1")

    def test_another_port_is_not_overwritten_with_a_default(self):
        self.assertEqual(d.container_url("http://localhost:5555/v1"), "http://host.docker.internal:5555/v1")

    def test_every_loopback_spelling_is_swapped(self):
        for host in ("localhost", "LOCALHOST", "127.0.0.1", "0.0.0.0", "[::1]"):
            self.assertEqual(d.container_url(f"http://{host}:8/x"), "http://host.docker.internal:8/x", host)

    def test_a_url_with_no_port_gets_none_added(self):
        self.assertEqual(d.container_url("https://localhost/v1"), "https://host.docker.internal/v1")

    def test_a_host_the_container_can_already_reach_is_left_alone(self):
        for url in ("http://192.168.1.20:1234/v1", "http://my-box.lan:1234/v1", "http://host.docker.internal:1234/v1"):
            self.assertEqual(d.container_url(url), url)

    def test_credentials_in_the_url_are_kept(self):
        self.assertEqual(d.container_url("http://user:pw@localhost:1234/v1"), "http://user:pw@host.docker.internal:1234/v1")

    def test_a_different_alias_can_be_given(self):
        self.assertEqual(d.container_url("http://localhost:1/v1", alias="host.containers.internal"), "http://host.containers.internal:1/v1")

    def test_a_port_that_is_not_a_number_is_an_error(self):
        with self.assertRaises(ValueError):
            d.container_url("http://localhost:abc/v1")


class LmStudioUrlTests(unittest.TestCase):
    def test_the_driver_writes_neither_the_address_nor_the_port_itself(self):
        # The point of runway_defaults: an assumption about where LM Studio is lives in one file, not here.
        source = (PI_DIR / "pi_driver.py").read_text(encoding="utf-8")
        for assumption in (":1234", "localhost:", "127.0.0.1:"):
            self.assertNotIn(assumption, source)

    def test_a_dry_run_follows_the_environment_variable(self):
        environment = {**os.environ, "CLAUDE_RUNWAY_LMSTUDIO_URL": "http://localhost:5555/v1"}
        completed = subprocess.run([sys.executable, "-I", str(PI_DIR / "pi_driver.py"), "--dry-run", "--model", "m",
                                    "--cache", str(cache())],
                                   capture_output=True, text=True, timeout=60, env=environment)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("http://host.docker.internal:5555/v1", completed.stderr)

    def test_a_password_in_the_url_reaches_neither_the_command_nor_any_output(self):
        # The URL goes into files in the agent scratch folder; the command line is visible to `ps` and `docker inspect`.
        environment = {**os.environ, "CLAUDE_RUNWAY_LMSTUDIO_URL": "http://alice:s3cret@localhost:5555/v1"}
        completed = subprocess.run([sys.executable, "-I", str(PI_DIR / "pi_driver.py"), "--dry-run", "--model", "m",
                                    "--cache", str(cache())],
                                   capture_output=True, text=True, timeout=60, env=environment)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("s3cret", completed.stdout + completed.stderr)
        self.assertIn("http://***@host.docker.internal:5555/v1", completed.stderr)

    def test_the_preflight_messages_hide_a_password_in_the_url(self):
        url = "http://alice:s3cret@127.0.0.1:1/v1"
        for known in (False, None):
            with mock.patch.object(d, "model_known", return_value=known), \
                    mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
                problem = d.host_model_check(url, "m") or ""
            self.assertNotIn("s3cret", problem + stderr.getvalue(), known)

    def test_a_bad_port_in_the_environment_is_a_usage_error_not_a_traceback(self):
        environment = {**os.environ, "CLAUDE_RUNWAY_LMSTUDIO_URL": "http://localhost:abc/v1"}
        completed = subprocess.run([sys.executable, "-I", str(PI_DIR / "pi_driver.py"), "--dry-run", "--model", "m",
                                    "--cache", str(cache())],
                                   capture_output=True, text=True, timeout=60, env=environment)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("LM Studio URL", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)


class MainTests(unittest.TestCase):
    def test_a_dry_run_prints_the_command_and_leaves_no_scratch_directory(self):
        before = set(Path(tempfile.gettempdir()).glob("claude-runway-pi-*"))
        completed = subprocess.run(
            [sys.executable, "-I", str(PI_DIR / "pi_driver.py"), "--dry-run", "--model", "m", "--cache", str(cache())],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(completed.stdout.startswith("docker run --rm"))
        self.assertIn("--mount", completed.stdout)
        self.assertEqual(set(Path(tempfile.gettempdir()).glob("claude-runway-pi-*")), before)

    def test_an_unknown_change_and_a_nonpositive_cap_are_usage_errors(self):
        for extra in (["--change", "nope"], ["--max-turns", "0"], ["--timeout", "0"], ["--mcp-timeout", "0"],
                      ["--lmstudio-timeout", "-1"]):
            completed = subprocess.run([sys.executable, "-I", str(PI_DIR / "pi_driver.py"), "--dry-run", "--model", "m",
                                        "--cache", str(cache()), *extra],
                                       capture_output=True, text=True, timeout=60)
            self.assertEqual(completed.returncode, 2, extra)

    def test_the_timeout_flags_reach_the_mcp_file_the_container_is_given(self):
        written = {}

        def keep_then_remove(directory):
            written.update(json.loads((directory / "agent" / "mcp.json").read_text(encoding="utf-8")))
            remove(directory)

        remove = d._remove_tree
        with mock.patch.object(d, "_remove_tree", keep_then_remove), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            code = d.main(["--dry-run", "--model", "m", "--cache", str(cache()), "--mcp-timeout", "300", "--lmstudio-timeout", "120"])
        self.assertEqual(code, 0)
        server = written["mcpServers"][d.MCP_SERVER_NAME]
        self.assertEqual((server["timeout"], server["env"]["CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS"]), (300, "120"))


class UnsafeLogTests(unittest.TestCase):
    """`--log` is written by the driver on the host, so the container's mount checks do not cover it."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.home = self.root / "home"
        (self.home / ".claude").mkdir(parents=True)
        (self.home / ".pi" / "agent").mkdir(parents=True)

    def test_paths_under_claude_and_pi_are_refused(self):
        for target in (".claude/events.jsonl", ".pi/events.jsonl", ".pi/agent/auth.json", ".pi/agent/not-yet/x.jsonl", ".pi", ".claude"):
            self.assertTrue(d.unsafe_log(self.home / target, self.home), target)

    def test_dot_dot_cannot_reach_around_the_check(self):
        self.assertTrue(d.unsafe_log(self.home / "elsewhere" / ".." / ".pi" / "agent" / "settings.json", self.home))

    def test_a_path_in_the_checkout_or_a_temp_folder_is_allowed(self):
        self.assertIsNone(d.unsafe_log(d.REPO_ROOT / "pi-events.jsonl", self.home))
        self.assertIsNone(d.unsafe_log(self.root / "events.jsonl", self.home))
        self.assertIsNone(d.unsafe_log(self.home / ".pi-notes.jsonl", self.home))  # a sibling that only shares a prefix

    def test_the_driver_refuses_such_a_log_before_running_anything(self):
        env = dict(os.environ, HOME=str(self.home), USERPROFILE=str(self.home))
        target = self.home / ".pi" / "agent" / "settings.json"
        target.write_text("precious", encoding="utf-8")
        completed = subprocess.run(
            [sys.executable, "-I", str(PI_DIR / "pi_driver.py"), "--model", "m", "--no-preflight", "--dry-run", "--log", str(target)],
            capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("~/.pi", completed.stderr)
        self.assertEqual(target.read_text(encoding="utf-8"), "precious")


class FailurePathTests(unittest.TestCase):
    """What happens when something outside the run is wrong: no docker, a bad log path, a model LM Studio lacks."""

    def run_driver(self, *extra):
        return subprocess.run([sys.executable, "-I", str(PI_DIR / "pi_driver.py"), "--model", "m", "--no-preflight",
                               "--cache", str(cache()), *extra],
                              capture_output=True, text=True, timeout=120)

    def scratch_dirs(self) -> set:
        return set(Path(tempfile.gettempdir()).glob("claude-runway-pi-*"))

    def test_a_docker_that_cannot_be_started_is_a_usage_error_not_a_traceback(self):
        # In this process, on a stand-in root: a run that gets as far as docker has created the harness database.
        before = self.scratch_dirs()
        err = io.StringIO()
        with fake_root(), contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = d.main(["--model", "m", "--no-preflight", "--cache", str(cache()), "--docker", "no-such-docker-xyz"])
        self.assertEqual(code, 2, err.getvalue())
        self.assertIn("could not start", err.getvalue())
        self.assertEqual(self.scratch_dirs(), before)  # the scratch folder is removed on this path too

    def test_a_session_that_cannot_start_leaves_no_empty_log_to_get_in_the_way_of_a_retry(self):
        with tempfile.TemporaryDirectory() as tmp, fake_root(), contextlib.redirect_stderr(io.StringIO()), \
                contextlib.redirect_stdout(io.StringIO()):
            log = Path(tmp) / "events.jsonl"
            code = d.main(["--model", "m", "--no-preflight", "--cache", str(cache()), "--log", str(log),
                           "--docker", "no-such-docker-xyz"])
            self.assertEqual((code, log.exists()), (2, False))

    def test_spawning_a_missing_executable_raises_launch_error(self):
        with tempfile.TemporaryFile() as stderr_file, self.assertRaises(d.LaunchError):
            d._spawn(["no-such-docker-xyz", "run"], stderr_file)

    def test_a_log_path_that_cannot_be_written_is_a_usage_error_not_a_traceback(self):
        before = self.scratch_dirs()
        with tempfile.TemporaryDirectory() as tmp:
            completed = self.run_driver("--log", str(Path(tmp) / "missing-dir" / "events.jsonl"))
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("--log", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)
        self.assertEqual(self.scratch_dirs(), before)

    def test_an_existing_log_file_is_refused_and_left_as_it_was(self):
        before = self.scratch_dirs()
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "events.jsonl"
            log.write_text("keep me", encoding="utf-8")
            completed = self.run_driver("--log", str(log))
            self.assertEqual(log.read_text(encoding="utf-8"), "keep me")
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("already exists", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)
        self.assertEqual(self.scratch_dirs(), before)

    def test_read_only_files_in_the_scratch_folder_are_still_removed(self):
        # Git's object files are read-only, which Windows will not delete without a chmod.
        directory = Path(tempfile.mkdtemp(prefix="claude-runway-pi-test-"))
        locked = directory / "objects" / "ab" / "cdef"
        locked.parent.mkdir(parents=True)
        locked.write_text("x", encoding="utf-8")
        os.chmod(locked, 0o444)
        d._remove_tree(directory)
        self.assertFalse(directory.exists())

    def test_a_model_lm_studio_does_not_list_is_a_preflight_problem(self):
        with mock.patch.object(d, "model_known", return_value=False):
            problem = d.host_model_check("http://h:1/v1", "ghost-model")
        self.assertIn("ghost-model", problem)

    def test_when_lm_studio_cannot_be_asked_the_run_goes_on_with_a_warning(self):
        err = io.StringIO()
        with mock.patch.object(d, "model_known", return_value=None), contextlib.redirect_stderr(err):
            problem = d.host_model_check("http://h:1/v1", "some-model")
        self.assertIsNone(problem)
        self.assertIn("could not ask", err.getvalue())

    def test_a_known_model_is_no_problem(self):
        with mock.patch.object(d, "model_known", return_value=True):
            self.assertIsNone(d.host_model_check("http://h:1/v1", "m"))


class ChangeRepositoryTests(unittest.TestCase):
    """The repository the container reviews: only the change and its parent, built from the cache."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.scratch = Path(self._tmp.name)
        self.change = d.find_change("change-02")
        self.repo = d.build_change_repo(self.scratch, cache(), self.change)

    def git(self, *args: str) -> str:
        return fixture_git(self.repo, *args)

    def test_it_holds_the_change_and_its_parent_and_nothing_else(self):
        self.assertEqual(sorted(self.git("rev-list", "--all").split()), sorted([made()["base"], made()["change-02"]]))
        self.assertEqual(sorted(self.git("for-each-ref", "--format=%(refname)").split()), [f"refs/tags/{BASE}", f"refs/tags/{HEAD}"])
        # Every object in the store is reachable from those two tags: no stray history, no other change's files.
        stored = set(self.git("cat-file", "--batch-all-objects", "--batch-check=%(objectname)").split())
        reachable = {line.split()[0] for line in self.git("rev-list", "--objects", "--all").splitlines() if line.strip()}
        self.assertEqual(stored, reachable)
        # Copied, not borrowed: nothing in it points back at the cache it came from.
        self.assertFalse((self.repo / ".git" / "objects" / "info" / "alternates").exists())

    def test_the_commit_that_fixed_the_defect_is_not_in_it(self):
        fix = made()["fix"]
        self.assertEqual(fixture_git(made()["public"], "cat-file", "-t", fix).strip(), "commit")  # it is in the public repository
        with self.assertRaises(subprocess.CalledProcessError):
            self.git("cat-file", "-e", fix)

    def test_the_change_is_checked_out_so_the_working_tree_is_the_change(self):
        self.assertEqual(self.git("rev-parse", "HEAD").strip(), made()["change-02"])
        self.assertEqual(self.git("rev-parse", "--abbrev-ref", "HEAD").strip(), "HEAD")  # detached
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assertEqual((self.repo / "libs" / "version_lib.py").read_text(encoding="utf-8"), "change-02\n")
        # The repository's own review rules are in the working tree, where the reviewer reads them from.
        self.assertTrue((self.repo / ".github" / "instructions" / "rules.instructions.md").is_file())

    def test_the_reviewer_finds_the_repositorys_own_review_rules_in_it(self):
        # Why the change is checked out and not only fetched: the reviewer reads `.github/instructions/` from the working tree, so a
        # repository with no files would have been reviewed with no rules, unlike the real checkout it stands in for.
        import reasoning_reviewer_lib
        rules = reasoning_reviewer_lib.instruction_files_for(self.repo, ["libs/version_lib.py"])
        self.assertEqual([name for name, _text in rules], [".github/instructions/rules.instructions.md"])

    def test_the_diff_to_review_is_the_parent_against_the_change(self):
        self.assertEqual(self.git("diff", "--name-only", f"{BASE}...{HEAD}").split(), ["libs/version_lib.py"])

    def test_nothing_of_the_list_the_fix_or_another_change_is_anywhere_in_it(self):
        # Looked for in every object the repository has (loose or packed) and in every file of its working tree.
        everything = self.git("cat-file", "--batch-all-objects", "--batch")
        files = "".join(p.read_text(encoding="utf-8", errors="replace") for p in self.repo.rglob("*") if p.is_file() and ".git" not in p.parts)
        for marker in (KEY_MARKER, FIX_MARKER, OTHER_CHANGE_MARKER):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, everything)
                self.assertNotIn(marker, files)

    def test_gits_own_files_do_not_say_which_change_or_whose_repository_it_is(self):
        # A model with Pi's read-only tools can read them.
        text = "".join(p.read_text(encoding="utf-8", errors="replace") for p in (self.repo / ".git").rglob("*")
                       if p.is_file() and "objects" not in p.parts)
        for told in ("change-02", "example.invalid", cache().parent.name):
            with self.subTest(told=told):
                self.assertNotIn(told, text)

    def test_another_change_gets_its_own_repository_with_the_same_two_names(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            repo = d.build_change_repo(Path(tmp), cache(), d.find_change("change-06"))
            self.assertEqual((repo / "libs" / "version_lib.py").read_text(encoding="utf-8"), f"change-06\n{OTHER_CHANGE_MARKER}\n")
            refs = fixture_git(repo, "for-each-ref", "--format=%(refname)").split()
            self.assertEqual(sorted(refs), [f"refs/tags/{BASE}", f"refs/tags/{HEAD}"])

    def test_a_change_that_is_not_in_the_cache_stops_with_how_to_get_it_and_builds_nothing(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            scratch = Path(tmp) / "scratch"
            scratch.mkdir()
            with mock.patch.object(changesets, "fetch_change", side_effect=AssertionError("a session never fetches")), \
                    self.assertRaises(d.ChangeRepoError) as caught:
                d.build_change_repo(scratch, Path(tmp) / "empty", self.change)
            self.assertEqual(list(scratch.iterdir()), [])
        self.assertIn("change-02 is not in the cache", str(caught.exception))
        self.assertIn("orchestrate.py precheck", str(caught.exception))

    def test_a_git_that_cannot_run_or_hangs_is_a_clean_error_not_a_traceback(self):
        for failure in (FileNotFoundError("git"), subprocess.TimeoutExpired("git", 1)):
            with self.subTest(failure=type(failure).__name__), mock.patch.object(d.subprocess, "run", side_effect=failure), \
                    self.assertRaises(d.ChangeRepoError) as caught:
                d.check_cached(cache(), self.change)
            self.assertIn("could not run git", str(caught.exception))

    def test_a_fetch_that_fails_says_which_step_and_what_git_said(self):
        real = d._git

        def failing_fetch(repo, *args):
            if args[0] == "fetch":
                return subprocess.CompletedProcess(args, 128, stdout="", stderr="fatal: the remote hung up\nhint: more\n")
            return real(repo, *args)

        parent = self.scratch / "again"
        parent.mkdir()
        with mock.patch.object(d, "_git", failing_fetch), self.assertRaises(d.ChangeRepoError) as caught:
            d.build_change_repo(parent, cache(), self.change)
        message = str(caught.exception)
        self.assertIn("git fetch failed", message)
        self.assertIn("fatal: the remote hung up", message)
        self.assertNotIn("hint: more", message)  # the first line only

    def test_the_users_git_configuration_does_not_reach_the_repository(self):
        # A global autocrlf would rewrite the files the reviewer reads, and a global hooks path would run a hook on the checkout.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            hooks = Path(tmp) / "hooks"
            hooks.mkdir()
            ran = Path(tmp) / "hook-ran"
            hook = hooks / "post-checkout"
            hook.write_text(f"#!/bin/sh\ntouch '{ran}'\n", encoding="utf-8")
            hook.chmod(0o755)
            config = Path(tmp) / "gitconfig"
            config.write_text(f"[core]\n\tautocrlf = true\n\thooksPath = {hooks.as_posix()}\n", encoding="utf-8")
            target = Path(tmp) / "target"
            target.mkdir()
            with mock.patch.dict(os.environ, {"GIT_CONFIG_GLOBAL": str(config)}):
                repo = d.build_change_repo(target, cache(), self.change)
            self.assertNotIn(b"\r", (repo / "libs" / "version_lib.py").read_bytes())
            self.assertFalse(ran.exists())


class NoMountReachesTheChangeList(unittest.TestCase):
    """The change list is in this checkout under `harness/live-tests/`; the container may see `libs/`, `mcpservers/` and scratch folders."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.mounts = d.prepare_scratch(self.root, cache(), d.find_change("change-02"), "m", d.reviewers_file("m", 8192, False), 8192,
                                        "http://host.docker.internal:1234/v1")

    def test_no_folder_the_container_is_given_holds_the_list(self):
        key = REAL_LIST.resolve()
        self.assertTrue(key.is_file())
        for host, inside, _writable in self.mounts.as_list():
            with self.subTest(mount=inside):
                resolved = host.resolve()
                self.assertNotEqual(resolved, key)
                self.assertNotIn(resolved, key.parents)

    def test_the_same_holds_for_the_sources_on_the_command_line_the_container_is_started_with(self):
        command = command_for(self.mounts)
        sources = [re.search(r"source=([^,]+)", command[i + 1]).group(1) for i, part in enumerate(command) if part == "--mount"]
        self.assertEqual(len(sources), 7)
        key = REAL_LIST.resolve()
        for source in sources:
            with self.subTest(source=source):
                self.assertNotIn(Path(source).resolve(), [key, *key.parents])

    def test_the_cache_the_repository_came_from_is_not_mounted_either(self):
        source = cache().resolve()
        for host, inside, _writable in self.mounts.as_list():
            with self.subTest(mount=inside):
                resolved = host.resolve()
                self.assertNotIn(resolved, [source, *source.parents])  # not the cache, and not a folder above it
                self.assertNotIn(source, resolved.parents)  # not something inside it

    def test_a_mount_of_the_list_or_of_a_folder_it_is_in_is_refused(self):
        home = self.root / "home"
        key = REAL_LIST
        for folder in (key, key.parent, key.parent.parent, REPO_ROOT / "harness" / "pi"):
            for field_name in ("repo", "results", "db"):  # a read-only mount, a writable one and the database's
                mounts = mounts_in(Path(tempfile.mkdtemp(dir=self.root)))
                setattr(mounts, field_name, folder)
                with self.subTest(folder=str(folder), mount=field_name):
                    self.assertTrue(d.unsafe_mounts(mounts, home, d.REPO_ROOT))

    def test_the_list_is_in_harness_and_neither_of_the_two_folders_of_this_checkout_that_are_mounted(self):
        key = REAL_LIST.resolve()
        self.assertIn((REPO_ROOT / "harness").resolve(), key.parents)
        for mounted in (self.mounts.libs, self.mounts.mcpservers):
            self.assertNotIn(mounted.resolve(), key.parents)


class ChangeOptionTests(unittest.TestCase):
    """`--change` and `--cache` through `main`, in this process."""

    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = d.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def scratch_dirs(self) -> set:
        return set(Path(tempfile.gettempdir()).glob("claude-runway-pi-*"))

    def test_the_default_change_is_in_the_real_list_and_the_prompt_names_its_two_tags(self):
        self.assertEqual(len(d.find_change(d.DEFAULT_CHANGE, REAL_LIST).defects), 1)
        code, out, _err = self.run_main("--dry-run", "--model", "m", "--cache", str(cache()))
        self.assertEqual(code, 0)
        prompt = shlex.split(out)[-1]
        self.assertIn('"repo_path": "/work/repo"', prompt)
        self.assertIn('"base_ref": "harness/base"', prompt)
        self.assertIn('"head_ref": "harness/change"', prompt)
        for placeholder in ("{repo}", "{base}", "{head}"):
            self.assertNotIn(placeholder, prompt)  # none is left unfilled

    def test_change_picks_the_change_and_a_custom_prompt_may_use_the_placeholders(self):
        code, out, _err = self.run_main("--dry-run", "--model", "m", "--cache", str(cache()), "--change", "change-06",
                                        "--prompt", "review {base}..{head} in {repo}")
        self.assertEqual(code, 0)
        self.assertEqual(shlex.split(out)[-1], "review harness/base..harness/change in /work/repo")

    def test_an_unknown_change_is_a_usage_error_that_names_the_known_ones_and_runs_nothing(self):
        before = self.scratch_dirs()
        code, out, err = self.run_main("--dry-run", "--model", "m", "--cache", str(cache()), "--change", "change-99")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("unknown change 'change-99'", err)
        self.assertIn("change-02, change-06", err)
        self.assertEqual(self.scratch_dirs(), before)

    def test_a_change_that_cannot_be_fetched_is_said_before_anything_slow(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            before = self.scratch_dirs()
            # Neither the model preflight nor the image build may run first: with `--build` and a `docker` that does not exist,
            # a late check would end with "could not start", and a late preflight would call the patched function.
            with mock.patch.object(d, "host_model_check", side_effect=AssertionError("the preflight ran first")), \
                    mock.patch.object(changesets, "fetch_change", side_effect=changesets.FetchError("no network")):
                code, out, err = self.run_main("--model", "m", "--cache", tmp, "--build", "--docker", "no-such-docker-xyz")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("no network", err)
        self.assertNotIn("could not start", err)
        self.assertEqual(self.scratch_dirs(), before)

    def test_a_change_that_is_not_in_the_cache_is_fetched_into_it(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            real = changesets.fetch_change

            def from_the_fixture(folder, change, **more):
                return real(folder, dataclasses.replace(change, repository=str(made()["public"])), **more)

            with mock.patch.object(changesets, "fetch_change", side_effect=from_the_fixture) as fetched:
                for _time in range(2):
                    self.assertEqual(self.run_main("--dry-run", "--model", "m", "--cache", tmp)[0], 0)
            self.assertEqual(fetched.call_count, 1)  # the second run finds it there

    def test_a_bad_port_is_reported_before_anything_is_fetched(self):
        with mock.patch.object(changesets, "fetch_change", side_effect=AssertionError("fetched")):
            code, _out, err = self.run_main("--dry-run", "--model", "m", "--cache", "/no/such/cache", "--host-lmstudio-url", "http://localhost:abc/v1")
        self.assertEqual(code, 2)
        self.assertIn("LM Studio URL", err)

    def test_the_old_case_flag_is_gone(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            d.build_parser().parse_args(["--model", "m", "--case", "orders"])
        self.assertEqual(caught.exception.code, 2)


class ChangeInTheSummaryTests(unittest.TestCase):
    """A driver run on a change is read by score_run.py against the change list, with a fake Pi in place of the container."""

    REVIEW = ("Reasoning review: 1 finding(s) in 1 class(es) from 1 reviewer(s) (general), up to 1 diff chunk(s) each.\n"
              "These findings are not verified.\n\n## logic (1)\n- libs/version_lib.py:35 [general] the success test is inverted\n")

    def run_driver(self, *extra, review=REVIEW):
        container = FakeContainer([review_call(review_args(), text=review)])
        out, err = io.StringIO(), io.StringIO()
        with fake_root(), mock.patch.object(d, "_spawn", container), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = d.main(["--model", "m", "--no-preflight", "--cache", str(cache()), *extra])
        return code, json.loads(out.getvalue())

    def test_the_summary_names_the_change_that_was_reviewed(self):
        code, summary = self.run_driver()
        self.assertEqual((code, summary["change"], summary["stopped_by"]), (0, "change-02", "completed"))
        self.assertEqual(self.run_driver("--change", "change-06")[1]["change"], "change-06")

    def test_the_printed_summary_leaves_the_prompts_of_the_record_out(self):
        _code, summary = self.run_driver()
        self.assertNotIn("record", summary)
        self.assertIn("relay_counts", summary)

    def test_the_change_leads_the_json_so_a_person_reading_it_sees_what_was_reviewed(self):
        _code, summary = self.run_driver()
        self.assertEqual(next(iter(summary)), "change")

    def test_score_run_reads_it_against_the_lists_change_with_no_flag(self):
        _code, summary = self.run_driver()
        score = score_run.score_summary(summary)
        self.assertEqual((score.change, score.readable, score.findings, score.clean_false_alarms), ("change-02", True, 1, []))
        self.assertIn("change=change-02", score_run.one_line(summary, score))

    def test_the_same_run_on_the_clean_change_is_all_false_alarms(self):
        _code, summary = self.run_driver("--change", "change-06", review=self.REVIEW.replace("libs/version_lib.py", "libs/qdrant_retry.py"))
        score = score_run.score_summary(summary)
        self.assertEqual((score.change, len(score.clean_false_alarms)), ("change-06", 1))


class FreshInterpreterTests(unittest.TestCase):
    def test_the_driver_and_the_scorer_run_in_a_new_interpreter(self):
        # In a new interpreter: nothing the other harness tests imported can hide a missing import. A dry run goes through every
        # step before docker, including building the repository from the cache; scoring goes through the change list.
        program = (
            "import sys\n"
            f"sys.path.insert(0, {str(PI_DIR)!r})\n"
            "import pi_driver, score_run\n"
            f"pi_driver.changesets.CHANGE_SET_PATH = pi_driver.Path({str(made()['list'])!r})\n"
            f"code = pi_driver.main(['--dry-run', '--model', 'm', '--no-preflight', '--cache', {str(cache())!r}])\n"
            "score_run.score_summary({'change': 'change-02', 'review_text': 'Reasoning review: 0 finding(s)\\n'})\n"
            "print('RESULT', code)\n"
        )
        completed = subprocess.run([sys.executable, "-I", "-c", program], capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip().splitlines()[-1], "RESULT 0")

class PromptTests(unittest.TestCase):
    def test_the_reasoning_prompt_is_the_one_earlier_runs_used(self):
        self.assertEqual(d.default_prompt("reasoning"), d.DEFAULT_PROMPT)

    def test_each_type_is_named_and_only_a_verifier_or_classifier_is_given_a_findings_file(self):
        for role in ("reasoning", "verifier", "classifier"):
            with self.subTest(role=role):
                findings = None if role == "reasoning" else d.C_FINDINGS_FILE
                prompt = d.fill_prompt(d.default_prompt(role), HEAD, findings)
                self.assertIn(f'type "{role}"', prompt)
                params = json.loads(re.search(r"params (\{.*?\})\. ", prompt).group(1))
                # What the prompt asks for is exactly the call the session accepts.
                expected = d.ExpectedCall(role, HEAD, findings)
                self.assertEqual(expected.mismatches({"type": role, "params": params}), [])
                self.assertNotRegex(prompt, r"\{(type|repo|base|head|findings)\}")

    def test_a_caller_prompt_of_ones_own_asks_for_exactly_the_call_the_session_accepts(self):
        for role in ("reasoning", "verifier", "classifier"):
            with self.subTest(role=role):
                findings = None if role == "reasoning" else d.C_FINDINGS_FILE
                made = d.caller_prompt("Use type {type} with params:\n{params}", role)
                prompt = d.fill_prompt(made, HEAD, findings)
                self.assertIn(f"Use type {role} with", prompt)
                params = json.loads(prompt.split("params:\n", 1)[1])
                expected = d.ExpectedCall(role, HEAD, findings)
                self.assertEqual(expected.mismatches({"type": role, "params": params}), [])
                self.assertNotRegex(prompt, r"\{(type|params|repo|base|head|findings)\}")

    def test_a_custom_prompt_may_name_the_findings_file(self):
        self.assertEqual(d.fill_prompt("read {findings}", "h", d.C_FINDINGS_FILE), f"read {d.C_FINDINGS_FILE}")


class ExpectedCallTests(unittest.TestCase):

    def mismatches(self, args, role="reasoning", findings=None):
        return d.ExpectedCall(role, HEAD, findings).mismatches(args)

    def test_the_sessions_call_has_no_mismatch(self):
        self.assertEqual(self.mismatches(review_args()), [])
        self.assertEqual(self.mismatches(review_args("verifier", findings=d.C_FINDINGS_FILE), "verifier", d.C_FINDINGS_FILE), [])

    def test_a_wrong_type_is_one(self):
        (problem,) = self.mismatches(review_args("verifier"))
        self.assertIn("type was 'verifier', not 'reasoning'", problem)

    def test_swapped_refs_are_caught(self):
        problems = self.mismatches(review_args(base_ref=HEAD, head_ref=BASE))
        self.assertEqual([p.split()[0] for p in problems], ["base_ref", "head_ref"])

    def test_another_repository_is_caught_and_a_trailing_slash_is_not_another(self):
        self.assertTrue(self.mismatches(review_args(repo_path="/work")))
        self.assertTrue(self.mismatches(review_args(repo_path=None)))
        self.assertEqual(self.mismatches(review_args(repo_path=d.C_REPO + "/")), [])

    def test_head_ref_may_be_left_out_or_be_head_because_the_change_is_checked_out(self):
        args = review_args()
        del args["params"]["head_ref"]
        self.assertEqual(self.mismatches(args), [])
        self.assertEqual(self.mismatches(review_args(head_ref="HEAD")), [])
        self.assertTrue(self.mismatches(review_args(head_ref=None)))
        self.assertTrue(self.mismatches(review_args(head_ref="harness/other")))

    def test_the_findings_file_must_be_exactly_the_sessions(self):
        good = d.C_FINDINGS_FILE
        self.assertTrue(self.mismatches(review_args("verifier"), "verifier", good))  # left out: the earlier stages would run
        self.assertTrue(self.mismatches(review_args("verifier", findings="/findings/other.json"), "verifier", good))
        self.assertTrue(self.mismatches(review_args(findings=good)))  # a reasoning session takes none
        self.assertTrue(self.mismatches(review_args(findings="")))

    def test_other_params_are_the_callers_choice(self):
        self.assertEqual(self.mismatches(review_args(context_lines=5, chunk_chars=900)), [])

    def test_arguments_that_are_not_objects_are_mismatches_not_a_crash(self):
        for args in (None, "text", [], {"type": "reasoning"}, {"type": "reasoning", "params": "{}"}):
            with self.subTest(args=args):
                self.assertTrue(self.mismatches(args))

    def test_a_long_value_from_the_model_is_cut_in_the_message(self):
        (problem,) = self.mismatches(review_args(repo_path="x" * 5000))
        self.assertLess(len(problem), 300)


class CallCheckTests(unittest.TestCase):
    """Which `review` calls are judged: the ones that RAN, which only the end record's `durationMs` tells."""

    def tracked(self, *chunks):
        tracker = d.CapTracker(10, 30, 600, FakeClock(), d.ExpectedCall("reasoning", HEAD))
        for line in b"".join(chunks).decode("utf-8").splitlines():
            tracker.observe(json.loads(line))
        return tracker

    def test_a_call_that_ran_with_the_sessions_arguments_is_good(self):
        tracker = self.tracked(review_call(review_args()))
        self.assertEqual((tracker.good_calls, tracker.call_errors), (1, []))

    def test_a_call_that_ran_with_another_type_is_an_error_even_when_a_good_one_follows(self):
        tracker = self.tracked(review_call(review_args("classifier"), call_id="a"), review_call(review_args(), call_id="b"))
        self.assertEqual((tracker.good_calls, len(tracker.call_errors)), (1, 1))
        self.assertIn("classifier", tracker.call_errors[0])

    def test_a_refused_tool_call_that_ran_with_a_wrong_findings_file_is_still_an_error(self):
        # The tool ran and answered "Error: ..." itself: it was asked for something this session is not.
        tracker = self.tracked(review_call(review_args(findings="/etc/passwd"), text="Error: not usable"))
        self.assertEqual((tracker.good_calls, len(tracker.call_errors)), (0, 1))

    def test_a_call_pi_refused_before_running_followed_by_a_good_retry_is_not_a_failure(self):
        refused = review_call({"type": "reasoning", "params": "{}"}, ran=False, text="Validation failed for tool", call_id="a")
        tracker = self.tracked(refused, review_call(review_args(), call_id="b"))
        self.assertEqual((tracker.good_calls, tracker.call_errors, tracker.review_calls, tracker.review_errors), (1, [], 2, 1))

    def test_a_right_call_that_errored_is_neither_good_nor_a_wrong_call(self):
        tracker = self.tracked(review_call(review_args(), text="Error: model 'x' is not loaded"))
        self.assertEqual((tracker.good_calls, tracker.call_errors), (0, []))

    def test_with_no_duration_on_any_call_nothing_counts_as_good_so_the_session_cannot_pass(self):
        # What a later Pi that dropped `durationMs` would look like: it fails closed.
        tracker = self.tracked(review_call(review_args(), ran=False))
        self.assertEqual(tracker.good_calls, 0)
        self.assertTrue(d.session_failures(tracker, [{"type": "reasoning"}], "reasoning"))

    def test_an_end_with_no_start_has_unknown_arguments_and_is_an_error(self):
        end = event("tool_execution_end", toolCallId="z", toolName=d.REVIEW_TOOL, isError=False, durationMs=3, result={})
        self.assertEqual(len(self.tracked(end).call_errors), 1)

    def test_calls_that_share_an_id_must_all_be_right(self):
        starts = event("tool_execution_start", toolCallId="s", toolName=d.REVIEW_TOOL, args=review_args("verifier"))
        starts += event("tool_execution_start", toolCallId="s", toolName=d.REVIEW_TOOL, args=review_args())
        end = event("tool_execution_end", toolCallId="s", toolName=d.REVIEW_TOOL, isError=False, durationMs=3, result={})
        tracker = self.tracked(starts, end, end)
        self.assertTrue(tracker.call_errors)

    def test_a_refused_call_after_the_review_does_not_replace_its_text(self):
        # The session passes, so the text it reports has to be the review and not Pi's complaint about the extra call.
        tracker = self.tracked(review_call(review_args(), text="THE REVIEW", call_id="a"),
                               review_call({}, ran=False, text="Validation failed for tool", call_id="b"))
        self.assertEqual((tracker.good_calls, tracker.call_errors, tracker.review_text), (1, [], "THE REVIEW"))

    def test_the_review_text_is_the_last_call_that_ran(self):
        refused = review_call({}, ran=False, text="Validation failed for tool", call_id="a")
        first = review_call(review_args(), text="FIRST", call_id="b")
        second = review_call(review_args(), text="SECOND", call_id="c")
        self.assertEqual(self.tracked(refused, first).review_text, "FIRST")
        self.assertEqual(self.tracked(first, second).review_text, "SECOND")

    def test_when_no_call_ran_the_review_text_says_why_the_last_one_was_refused(self):
        tracker = self.tracked(review_call({}, ran=False, text="refused once", call_id="a"),
                               review_call({}, ran=False, text="refused again", call_id="b"))
        self.assertEqual(tracker.review_text, "refused again")

    def test_a_call_error_fails_a_run_that_otherwise_completed(self):
        self.assertEqual(d.RunResult(stopped_by="completed", review_calls=1, call_errors=["x"]).exit_status(), 1)
        self.assertEqual(d.RunResult(stopped_by="completed", review_calls=1, failures=["x"]).exit_status(), 1)
        self.assertEqual(d.RunResult(stopped_by="timeout", review_calls=1, failures=["x"]).exit_status(), 3)


class EventKeeperTests(unittest.TestCase):
    def test_streamed_updates_are_left_out_and_the_rest_is_kept_in_order(self):
        keeper = d.EventKeeper()
        for item in ({"type": "turn_start"}, {"type": "message_update", "delta": "a"}, {"type": "message_end", "n": 1},
                     {"type": "message_update", "delta": "b"}, {"type": "turn_end"}):
            keeper.add(item)
        self.assertEqual([e["type"] for e in keeper.kept()], ["turn_start", "message_end", "turn_end"])

    def test_past_the_limit_events_are_counted_and_the_list_ends_by_saying_how_many(self):
        sample = {"type": "message_end", "text": "x" * 40}
        keeper = d.EventKeeper(limit=2 * len(json.dumps(sample)))
        for _ in range(5):
            keeper.add(sample)
        kept = keeper.kept()
        self.assertEqual([e["type"] for e in kept], ["message_end", "message_end", "events_left_out"])
        self.assertEqual(kept[-1]["count"], 3)

    def test_a_small_event_after_one_that_did_not_fit_is_left_out_too_so_the_list_has_no_holes(self):
        keeper = d.EventKeeper(limit=300)
        for item in ({"type": "turn_start"}, {"type": "message_end", "text": "x" * 400}, {"type": "tool_execution_start"},
                     {"type": "turn_end"}):
            keeper.add(item)
        kept = keeper.kept()
        self.assertEqual([e["type"] for e in kept], ["turn_start", "events_left_out"])
        self.assertEqual(kept[-1]["count"], 3)

    def test_nothing_is_added_when_nothing_was_left_out(self):
        keeper = d.EventKeeper(limit=10_000)
        keeper.add({"type": "turn_start"})
        self.assertEqual(keeper.kept(), [{"type": "turn_start"}])


class SessionTests(unittest.TestCase):
    """A whole session through `run_session`, with a fake in place of the container."""


    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name)
        root = fake_root()
        self.root = root.__enter__()
        self.addCleanup(root.__exit__, None, None, None)

    def findings_file(self, data=None, name="findings.json") -> Path:
        path = self.folder / name
        path.write_text(json.dumps(data if data is not None else FINDINGS), encoding="utf-8")
        return path

    def spec(self, role="reasoning", **changes) -> "d.SessionSpec":
        values = {"model": "caller", "reviewers": reviewers_for(role), "lmstudio_url": "http://host.docker.internal:1234/v1",
                  "review_type": role, "cache": cache()}
        if role != "reasoning":
            data = FINDINGS
            if role == "classifier":
                data = {"findings": [{**FINDINGS["findings"][0], "verification": "confirmed"}]}
            values["findings_file"] = self.findings_file(data)
        values.update(changes)
        return d.SessionSpec(**values)

    def container_for(self, role="reasoning", **changes) -> FakeContainer:
        findings = None if role == "reasoning" else d.C_FINDINGS_FILE
        values = {"calls": [review_call(review_args(role, findings=findings))], "results": (role,)}
        values.update(changes)
        return FakeContainer(values.pop("calls"), **values)

    def test_each_type_runs_alone_and_returns_its_results(self):
        for role in ("reasoning", "verifier", "classifier"):
            with self.subTest(role=role):
                spec, container = self.spec(role, review_id="review-1"), self.container_for(role)
                result = d.run_session(spec, spawn=container)
                self.assertEqual((result.stopped_by, result.exit_status()), ("completed", 0), result)
                self.assertEqual((result.review_type, result.review_id, result.change), (role, "review-1", "change-02"))
                self.assertEqual([r["type"] for r in result.results], [role])
                self.assertEqual(container.server["env"]["REVIEW_ID"], "review-1")
                self.assertEqual(container.server["env"]["REVIEW_OUTPUT_DIR"], d.C_RESULTS)
                self.assertIn(f'type "{role}"', container.command[-1])
                self.assertFalse(container.scratch.exists())  # the results were read before the folders went

    def test_a_verifier_gets_only_a_copy_of_its_findings_file_read_only(self):
        spec = self.spec("verifier")
        (self.folder / "neighbour.log").write_text(KEY_MARKER, encoding="utf-8")
        container = self.container_for("verifier")
        d.run_session(spec, spawn=container)
        self.assertEqual(list(container.findings), ["findings.json"])
        self.assertEqual(json.loads(container.findings["findings.json"]), FINDINGS)
        (mount,) = [part for part in container.command if f"target={d.C_FINDINGS}," in part]
        self.assertTrue(mount.endswith(",readonly"))
        self.assertNotIn(str(spec.findings_file.parent), mount)

    def test_a_reasoning_session_has_no_findings_mount(self):
        container = self.container_for()
        d.run_session(self.spec(), spawn=container)
        self.assertNotIn(d.C_FINDINGS, container.targets)

    def test_a_call_of_the_wrong_type_fails_the_session(self):
        container = self.container_for("verifier", calls=[review_call(review_args())], results=("reasoning",))
        result = d.run_session(self.spec("verifier"), spawn=container)
        self.assertEqual((result.stopped_by, result.exit_status()), ("completed", 1))
        self.assertIn("type was 'reasoning'", result.call_errors[0])
        self.assertTrue(any("another review type" in f for f in result.failures), result.failures)

    def test_pis_events_are_kept_only_when_asked_and_without_the_streamed_updates(self):
        calls = [event("message_update", delta="a"), review_call(review_args()), event("message_update", delta="b")]
        kept = d.run_session(self.spec(keep_events=True), spawn=self.container_for(calls=calls))
        self.assertEqual([e["type"] for e in kept.events],
                         ["turn_start", "tool_execution_start", "tool_execution_end", "turn_end", "agent_settled"])
        self.assertEqual(kept.events[1]["args"], review_args())  # what the caller sent is in it
        plain = d.run_session(self.spec(), spawn=self.container_for(calls=calls))
        self.assertEqual(plain.events, [])

    def test_a_session_that_did_not_pass_keeps_its_events_too(self):
        calls = [review_call(review_args("verifier"), ran=False, text="Validation failed")]
        result = d.run_session(self.spec(keep_events=True), spawn=self.container_for(calls=calls, results=()))
        self.assertEqual(result.exit_status(), 1)
        self.assertEqual([e["type"] for e in result.events][:2], ["turn_start", "tool_execution_start"])

    def test_a_wrong_findings_file_fails_the_session(self):
        calls = [review_call(review_args("verifier", findings="/findings/else.json"))]
        result = d.run_session(self.spec("verifier"), spawn=self.container_for("verifier", calls=calls))
        self.assertEqual(result.exit_status(), 1)
        self.assertIn("findings_file", result.call_errors[0])

    def test_a_refused_call_and_a_good_retry_pass(self):
        calls = [review_call({"type": "reasoning", "params": "x"}, ran=False, text="Validation failed", call_id="a"),
                 review_call(review_args(), call_id="b")]
        result = d.run_session(self.spec(), spawn=self.container_for(calls=calls))
        self.assertEqual((result.exit_status(), result.call_errors, result.failures), (0, [], []))

    def test_a_session_whose_results_never_arrive_fails(self):
        result = d.run_session(self.spec(), spawn=self.container_for(results=()))
        self.assertEqual(result.exit_status(), 1)
        self.assertIn("no results file of the reasoning review came back", result.failures)

    def test_a_session_with_no_review_call_fails_and_says_so(self):
        result = d.run_session(self.spec(), spawn=self.container_for(calls=[], results=()))
        self.assertEqual(result.exit_status(), 1)
        self.assertTrue(any("no review call" in f for f in result.failures))

    def test_a_run_that_did_not_finish_is_not_also_blamed_for_its_missing_results(self):
        result = d.run_session(self.spec(), spawn=self.container_for(returncode=1, results=()))
        self.assertEqual((result.stopped_by, result.failures), ("error", []))

    def test_the_database_exists_before_the_container_starts_holds_no_record_and_is_kept(self):
        container = self.container_for()
        d.run_session(self.spec(), spawn=container)
        self.assertTrue(container.database_existed)
        path = d.harness_db_dir(self.root) / d.DB_FILE_NAME
        self.assertEqual(mount_source(container.command, d.C_DB), path.parent)
        with contextlib.closing(sqlite3.connect(path)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM runs").fetchone(), (0,))

    def test_pi_waits_the_sessions_limit_and_the_reviewer_is_given_only_what_the_host_set_for_it(self):
        name = "CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS"
        other = "CLAUDE_RUNWAY_LMSTUDIO_TIMEOUT_SECONDS"
        container = self.container_for()
        for host, options, expected in (({}, {}, None), ({name: "  "}, {}, None), ({other: "90"}, {}, None),
                                        ({name: "450"}, {}, "450"), ({name: "450"}, {"lmstudio_timeout": 50}, "50")):
            with self.subTest(host=host, options=options), mock.patch.dict(os.environ, host):
                for unset in {name, other} - set(host):
                    os.environ.pop(unset, None)
                d.run_session(self.spec(timeout=900, **options), spawn=container)
                self.assertEqual((container.server["timeout"], container.server["env"].get(name)), (900, expected))
                self.assertNotIn(other, container.server["env"])
        d.run_session(self.spec(timeout=900, mcp_timeout=100), spawn=container)
        self.assertEqual(container.server["timeout"], 100)

    def test_a_session_given_no_limit_takes_the_reviewers_request_timeout(self):
        name = "CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS"
        for host, expected in (({}, 600), ({name: "450"}, 450)):
            with self.subTest(host), mock.patch.dict(os.environ, host):
                if not host:
                    os.environ.pop(name, None)
                self.assertEqual(d.SessionSpec(model="m", reviewers={}, lmstudio_url="u").timeout, expected)

    def test_a_request_timeout_the_reviewer_would_refuse_starts_no_container(self):
        with mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS": "soon"}), \
                self.assertRaisesRegex(d.SessionError, "CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS"):
            d.run_session(self.spec(timeout=900), spawn=self.container_for())

    def test_pi_runs_under_timeout_with_a_margin_after_the_sessions_own_limit(self):
        container = self.container_for()
        d.run_session(self.spec(timeout=100), spawn=container)
        at = container.command.index("--entrypoint")
        self.assertEqual(container.command[at + 1], "/usr/bin/timeout")
        self.assertEqual(container.command[at + 3:at + 5], [f"--kill-after={d.KILL_AFTER_SECONDS}", str(100 + d.BACKSTOP_MARGIN_SECONDS)])

    def test_the_relay_starts_first_and_then_becomes_pi(self):
        container = self.container_for()
        d.run_session(self.spec(), spawn=container)
        at = container.command.index(d.C_VENV_PYTHON)
        self.assertEqual(container.command[at + 1:at + 4],
                         [f"{d.C_CONFIG}/{d.RELAY_SCRIPT}", f"{d.C_CONFIG}/{d.RELAY_SETTINGS}", "pi"])
        self.assertEqual(container.relay_script, (PI_DIR / d.RELAY_SCRIPT).read_bytes())

    def test_pi_and_the_reviewer_call_the_relay_and_the_relay_calls_lm_studio(self):
        container = self.container_for()
        d.run_session(self.spec(lmstudio_url="http://alice:s3cret@host.docker.internal:5555/v1"), spawn=container)
        relayed = f"http://127.0.0.1:{d.relay.DEFAULT_PORT}/v1"
        self.assertEqual((container.model_url, container.server["env"]["CLAUDE_RUNWAY_LMSTUDIO_URL"]),
                         (f"http://127.0.0.1:{d.relay.DEFAULT_PORT}/caller/v1", relayed))  # so the record tells them apart
        self.assertEqual(container.relay_settings, {
            "upstream": "http://alice:s3cret@host.docker.internal:5555/v1", "port": d.relay.DEFAULT_PORT,
            "record": f"{d.C_RESULTS}/{d.RELAY_RECORD}"})
        self.assertNotIn("s3cret", " ".join(container.command))
        self.assertEqual(container.server["env"]["CLAUDE_RUNWAY_CODEBASE_REVIEWER_MACHINE_URL"],
                         "http://alice:s3cret@host.docker.internal:5555/v1")

    def test_the_relays_record_and_the_reviewers_counts_come_back(self):
        record = "".join(json.dumps(entry) + "\n" for entry in (
            {"event": "request", "id": 1, "path": "/caller/v1/chat/completions"},
            {"event": "request", "id": 2, "path": "/api/v0/chat/completions"},
            {"event": "reply", "id": 2, "status": 200},
            {"event": "request", "id": 3, "path": "/api/v0/chat/completions"}))
        result = d.run_session(self.spec(), spawn=self.container_for(record=record))
        self.assertEqual((result.record, result.relay_counts), (record, {"requests": 2, "replies": 1}))
        self.assertEqual([r["type"] for r in result.results], ["reasoning"])  # the record is not read as a results file

    def test_a_record_the_relay_could_not_write_is_kept_and_its_counts_are_not_used(self):
        record = json.dumps({"event": "request", "id": 1, "path": "/api/v0/chat/completions"}) + "\n"
        with mock.patch.object(d, "relay_could_not_record", return_value=True):
            result = d.run_session(self.spec(), spawn=self.container_for(record=record))
        self.assertEqual((result.record, result.relay_counts), (record, None))
        self.assertIn(d.relay.RECORD_FAILED, result.stderr_tail[-1])

    def test_the_relay_saying_it_could_not_write_is_found_in_the_sessions_errors(self):
        stderr = self.folder / "err.log"
        self.assertFalse(d.relay_could_not_record(stderr))
        stderr.write_text("noise\n", encoding="utf-8")
        self.assertFalse(d.relay_could_not_record(stderr))
        stderr.write_text(f"noise\n{d.relay.RECORD_FAILED} (OSError)\nmore\n", encoding="utf-8")
        self.assertTrue(d.relay_could_not_record(stderr))

    def test_a_result_says_when_the_session_ended(self):
        before = time.time()
        result = d.run_session(self.spec(), spawn=self.container_for())
        self.assertGreaterEqual(result.ended_at, before - 1)

    def test_a_session_with_no_record_has_no_counts_from_one(self):
        result = d.run_session(self.spec(), spawn=self.container_for())
        self.assertEqual((result.record, result.relay_counts), (None, None))

    def test_two_sessions_never_share_a_container_name(self):
        names = set()
        for _ in range(2):
            with mock.patch.object(d.time, "time", return_value=1000.0), d.prepared_session(self.spec()) as session:
                names.add(session.name)
        self.assertEqual(len(names), 2)

    def test_a_spec_that_cannot_be_a_session_runs_nothing(self):
        bad = (
            ({"review_type": "reasoning", "findings_file": self.findings_file()}, "takes no findings file"),
            ({"review_type": "verifier"}, "needs a findings file"),
            ({"review_type": "summary"}, "unknown review type"),
            ({"review_id": "a\nb"}, "REVIEW_ID"),
            ({"timeout": 0}, "1 or more"),
            ({"mcp_timeout": 0}, "1 or more"),
            ({"change": "change-99"}, "unknown change"),
            ({"reviewers": reviewers_for("verifier")}, "no active reasoning reviewer"),
            ({"reviewers": {"rubric": [], "reviewers": [reviewer(translator="x.py")]}}, "translator"),
        )
        for changes, message in bad:
            with self.subTest(changes=list(changes)):
                container = self.container_for()
                values = {"model": "c", "reviewers": reviewers_for("reasoning"), "lmstudio_url": "http://h:1/v1", "cache": cache()}
                values.update(changes)
                with self.assertRaisesRegex(d.SessionError, message):
                    d.run_session(d.SessionSpec(**values), spawn=container)
                self.assertEqual(container.runs, 0)

    def test_a_file_that_is_not_a_findings_file_never_reaches_a_container(self):
        list_like = {"changes": [{"id": "change-02", "defects": [KEY_MARKER]}]}
        for data, name in ((list_like, "change_set.json"), ({"findings": [{"labels": KEY_MARKER}]}, "labelled.json")):
            with self.subTest(name=name):
                container = self.container_for("verifier")
                path = self.findings_file(data, name)
                with self.assertRaises(d.SessionError) as caught:
                    d.run_session(self.spec("verifier", findings_file=path), spawn=container)
                self.assertIn(name, str(caught.exception))  # the user's own path, not the scratch copy's
                self.assertNotIn(KEY_MARKER, str(caught.exception))
                self.assertEqual(container.runs, 0)

    def test_a_classifier_needs_findings_that_carry_their_verification(self):
        spec = self.spec("classifier")
        unverified = self.findings_file(FINDINGS, "unverified.json")  # its own name: spec() writes a verified findings.json
        with self.assertRaisesRegex(d.SessionError, "verification"):
            d.run_session(dataclasses.replace(spec, findings_file=unverified), spawn=self.container_for("classifier"))

    def test_a_missing_findings_file_says_which(self):
        with self.assertRaisesRegex(d.SessionError, "nowhere.json"):
            d.run_session(self.spec("verifier", findings_file=self.folder / "nowhere.json"), spawn=self.container_for("verifier"))

    def test_a_stop_that_is_already_set_starts_no_container(self):
        stop = threading.Event()
        stop.set()
        container = self.container_for()
        result = d.run_session(self.spec(), stop=stop, spawn=container)
        self.assertEqual((container.runs, result.stopped_by, result.exit_status()), (0, "stopped", 3))

    def test_a_stop_during_a_silent_run_ends_it_and_removes_that_container(self):
        stop = threading.Event()
        docker = FakeDocker()
        container = self.container_for(hang=True, results=())
        # The stop arrives from another thread, as an orchestrator's would, once the container is up and while Pi says nothing.
        def spawn(command, stderr_file):
            process = container(command, stderr_file)
            threading.Timer(0.2, stop.set).start()
            return process

        with mock.patch.object(d, "_docker", docker):
            result = d.run_session(self.spec(), stop=stop, spawn=spawn)
        self.assertEqual((result.stopped_by, result.exit_status(), result.failures), ("stopped", 3, []))
        self.assertIsNone(result.exit_code)
        name = container.command[container.command.index("--name") + 1]
        self.assertEqual(docker.commands, [("kill", name), ("rm", "--force", name), ("ps", "--all", "--quiet", "--filter", f"name={name}")])

    def test_a_container_that_may_be_left_is_reported_in_the_result(self):
        stop = threading.Event()
        container = self.container_for(hang=True, results=())
        with mock.patch.object(d, "_docker", FakeDocker(listed=99)), mock.patch.object(d, "REMOVE_PAUSE_SECONDS", 0), \
                contextlib.redirect_stderr(io.StringIO()):
            result = d.run_session(self.spec(), stop=stop, spawn=container, on_event=lambda e, t: stop.set())
        self.assertEqual(result.stopped_by, "stopped")
        self.assertIn("docker ps -a", result.failures[0])
        self.assertTrue(result.container_unconfirmed)


class ProcessGroupTests(unittest.TestCase):
    """Who a terminal's Ctrl+C reaches: it signals the foreground process group."""

    @unittest.skipIf(sys.platform == "win32", "POSIX process groups")
    def test_an_isolated_child_is_in_a_group_of_its_own_and_the_default_one_is_not(self):
        command = [sys.executable, "-I", "-c", "import os; print(os.getpgrp())"]
        groups = {}
        for name, spawn in (("default", d._spawn), ("isolated", d.spawn_isolated)):
            with tempfile.TemporaryFile() as stderr_file:
                process = spawn(command, stderr_file)
                out, _ = process.communicate(timeout=60)
            groups[name] = int(out)
        self.assertEqual(groups["default"], os.getpgrp())
        self.assertNotEqual(groups["isolated"], os.getpgrp())

    def test_each_platform_gets_its_own_way_of_leaving_the_group(self):
        with mock.patch.object(d.sys, "platform", "linux"):
            self.assertEqual(d.own_process_group(), {"start_new_session": True})
        # The constant exists only on Windows, so it is made for the other systems.
        with mock.patch.object(d.sys, "platform", "win32"), \
                mock.patch.object(d.subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, create=True):
            self.assertEqual(d.own_process_group(), {"creationflags": 0x200})

    def test_the_cleanup_commands_run_outside_the_terminals_group(self):
        with mock.patch.object(d.subprocess, "run") as ran:
            d._docker("docker", "kill", "box")
        for name, value in d.own_process_group().items():
            self.assertEqual(ran.call_args.kwargs[name], value)

    def test_every_git_that_sets_a_session_up_runs_outside_the_terminals_group(self):
        # A Ctrl+C that ends one of these makes the session read as failed instead of stopped.
        done = subprocess.CompletedProcess([], 0, "c" * 40, "")
        change = changesets.Change("change-02", commit="c" * 40)
        with tempfile.TemporaryDirectory() as parent, \
                mock.patch.object(d.subprocess, "run", return_value=done) as ran:
            changesets.cached_repo(Path(parent), change).mkdir()
            d.build_change_repo(Path(parent), Path(parent), change)
        commands = [call.args[0] for call in ran.call_args_list]
        # One look in the cache for each of the two refs and the commit's parent, then init, fetch and checkout.
        self.assertEqual(len(commands), 6, commands)
        for call in ran.call_args_list:
            for name, value in d.own_process_group().items():
                self.assertEqual(call.kwargs.get(name), value, call.args[0])

    def test_an_isolated_spawn_that_cannot_start_is_a_launch_error_too(self):
        with tempfile.TemporaryFile() as stderr_file, self.assertRaises(d.LaunchError):
            d.spawn_isolated([str(Path("no") / "such" / "docker")], stderr_file)


class CleanUpTests(unittest.TestCase):
    def stopped_run(self, process, order) -> "d.RunResult":
        """A run stopped at its first event, with `order` recording the container's `kill` and `remove`."""
        stop = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            return d.run_capped(["docker"], d.CapTracker(10, 30, 600, FakeClock()), spawn=lambda c, e: process,
                                kill_container=lambda: order.append("kill"), remove_container=lambda: order.append("remove"),
                                stderr_path=Path(tmp) / "e.log", stop=stop, on_event=lambda e: stop.set())

    def test_the_client_is_killed_and_has_exited_before_the_container_is_killed_then_removed(self):
        # `kill()` only asks. A client that is still alive could create the container after a removal found nothing.
        order = []

        class Process(FakeProcess):
            def kill(self):
                order.append("client killed")
                self.stdout.close_stream()

            def wait(self, timeout=None):
                order.append("client exited")
                return super().wait(timeout)

        result = self.stopped_run(Process([turn()], hang=True), order)
        self.assertEqual(order[:4], ["client killed", "client exited", "kill", "remove"])
        self.assertEqual((result.stopped_by, result.failures, result.container_unconfirmed), ("stopped", [], False))

    def test_a_client_that_does_not_exit_is_a_failure_and_its_container_is_still_removed(self):
        order = []

        class Process(FakeProcess):
            def kill(self):
                self.stdout.close_stream()

        with contextlib.redirect_stderr(io.StringIO()) as said:
            result = self.stopped_run(Process([turn()], hang=True, wait_times_out=True), order)
        self.assertEqual(order, ["kill", "remove"])
        (failure,) = result.failures
        self.assertIn("did not exit", failure)
        self.assertIn("docker ps -a", said.getvalue())
        self.assertTrue(result.container_unconfirmed)  # although the removal itself reported nothing

    def test_a_second_ctrl_c_while_waiting_for_the_client_still_kills_and_removes_the_container(self):
        order = []

        class Process(FakeProcess):
            def kill(self):
                self.stdout.close_stream()

            def wait(self, timeout=None):
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.stopped_run(Process([turn()], hang=True), order)
        self.assertEqual(order[:2], ["kill", "remove"])

    def test_a_clean_run_removes_nothing(self):
        removed = []
        process = FakeProcess([event("agent_settled", aborted=False)])
        with tempfile.TemporaryDirectory() as tmp:
            d.run_capped(["docker"], d.CapTracker(10, 30, 600, FakeClock()), spawn=lambda c, e: process, kill_container=Recorder(process),
                         remove_container=lambda: removed.append(True), stderr_path=Path(tmp) / "e.log")
        self.assertEqual(removed, [])

    def test_an_exit_from_the_containers_own_timeout_is_a_timeout(self):
        result, _, _ = run([turn()], returncode=d.TIMEOUT_EXIT_CODE)
        self.assertEqual((result.stopped_by, result.exit_status()), ("timeout", 3))

    def test_a_removal_is_checked_and_retried_until_the_container_is_gone(self):
        docker, waits = FakeDocker(listed=1), []
        with mock.patch.object(d, "_docker", docker):
            self.assertIsNone(d.remove_container("docker", "box", sleep=waits.append))
        self.assertEqual(([c[0] for c in docker.commands], len(waits)), (["rm", "ps", "rm", "ps"], 1))

    def test_a_docker_that_cannot_say_is_not_taken_as_gone(self):
        with mock.patch.object(d, "_docker", return_value=None):
            self.assertIn("box", d.remove_container("docker", "box", sleep=lambda s: None))


class PromptFileTests(unittest.TestCase):
    """A `promptFile` is copied into the container, so where it may come from guards what the container can read."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name).resolve()
        self.home = self.folder / "home"
        self.root = self.folder / "checkout"
        for sub in ("harness/live-tests/prompts", "harness/live-tests/logs"):
            (self.root / sub).mkdir(parents=True)

    def file(self, relative: str, text: str = "You verify.", under=None) -> Path:
        path = (under or self.root) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def problem(self, path: Path):
        return d.prompt_file_problem(path, self.home, (self.root,))

    def test_the_live_tests_prompts_folder_is_the_only_one_of_a_checkout(self):
        # Pinned: each folder added here is one more place a container can be given a file from.
        self.assertEqual(d.PROMPT_SUBDIRS, (("harness", "live-tests", "prompts"),))

    def test_a_markdown_file_in_a_prompt_folder_or_outside_the_checkout_is_allowed(self):
        for path in (self.file("harness/live-tests/prompts/a.md"),
                     self.file("mine/c.md", under=self.folder)):
            self.assertIsNone(self.problem(path), path)

    def test_everything_else_in_the_checkout_is_refused(self):
        for relative in ("harness/README.md", "harness/live-tests/logs/run.md", "harness/live-tests/logs/db/x.md", "notes.md"):
            with self.subTest(relative=relative):
                self.assertIn("not under", self.problem(self.file(relative)))

    def test_a_file_that_is_not_markdown_is_refused_wherever_it_is(self):
        for path in (self.file("harness/live-tests/prompts/key.json"), self.file("key.json", under=self.folder)):
            self.assertEqual(self.problem(path), "is not a .md file")

    def test_the_claude_and_pi_folders_are_refused(self):
        for sub in (".claude", ".pi"):
            self.assertEqual(self.problem(self.file(f"{sub}/x.md", under=self.home)), f"is under ~/{sub}")

    def test_dot_dot_and_a_symlink_do_not_get_around_it(self):
        secret = self.file("harness/live-tests/logs/secret.md", KEY_MARKER)
        self.assertTrue(self.problem(self.root / "harness" / "live-tests" / "prompts" / ".." / "logs" / "secret.md"))
        link = self.root / "harness" / "live-tests" / "prompts" / "innocent.md"
        try:
            link.symlink_to(secret)
        except OSError as error:
            self.skipTest(f"cannot create a symlink here: {error}")
        self.assertTrue(self.problem(link))

    def config(self, prompt_file: str, where: str = "harness/live-tests/configs/c.json") -> Path:
        return self.file(where, json.dumps({"reviewers": [reviewer(promptFile=prompt_file)]}))

    def test_a_relative_path_is_the_configs_folders_not_the_working_directorys(self):
        source = self.file("harness/live-tests/prompts/p.md")
        with mock.patch.object(d, "REPO_ROOT", self.root):
            converted = d.reviewers_from_config(self.config("../prompts/p.md"))
        self.assertEqual(converted["reviewers"][0]["promptFile"], str(source))

    def test_a_config_naming_a_refused_prompt_file_is_refused(self):
        self.file("harness/README.md")
        with mock.patch.object(d, "REPO_ROOT", self.root), self.assertRaisesRegex(ValueError, "promptFile .* not under"):
            d.reviewers_from_config(self.config("../../README.md"))

    def test_the_container_gets_a_copy_and_a_path_to_the_copy(self):
        source = self.file("harness/live-tests/prompts/p.md", "Reply in lines.")
        before = {"rubric": [], "reviewers": [reviewer(promptFile=str(source), replyFormat="lines"), reviewer(name="two")]}
        config_dir = self.folder / "config"
        config_dir.mkdir()
        after = d.copy_prompt_files(before, config_dir, (self.root,))
        self.assertEqual(after["reviewers"][0]["promptFile"], "prompts/0.md")
        self.assertEqual((config_dir / "prompts" / "0.md").read_text(encoding="utf-8"), "Reply in lines.")
        self.assertEqual(after["reviewers"][0]["replyFormat"], "lines")  # the per-reviewer choice passes through
        self.assertEqual(before["reviewers"][0]["promptFile"], str(source))  # the caller's own dict is left alone

    def test_a_session_built_by_hand_is_checked_where_the_copy_is_made(self):
        for value, message in ((str(self.file("harness/README.md")), "not under"), ("prompts/p.md", "relative"),
                               (str(self.root / "harness" / "live-tests" / "prompts" / "gone.md"), "cannot copy")):
            with self.subTest(value=value), self.assertRaisesRegex(d.SessionError, message):
                d.copy_prompt_files({"reviewers": [reviewer(promptFile=value)]}, self.folder, (self.root,))

    def test_something_that_is_not_a_regular_file_is_refused_before_it_is_read(self):
        folder = self.root / "harness" / "live-tests" / "prompts" / "folder.md"
        folder.mkdir()
        self.assertEqual(self.problem(folder), "is not a regular file")
        with self.assertRaisesRegex(d.SessionError, "not a regular file"):
            d.copy_prompt_files({"reviewers": [reviewer(promptFile=str(folder))]}, self.folder, (self.root,))
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            d.reviewers_from_config(folder)  # as the config itself

    @unittest.skipUnless(hasattr(os, "mkfifo"), "this system has no named pipes in the file system")
    def test_a_named_pipe_is_refused_and_never_waited_on(self):
        pipe = self.root / "harness" / "live-tests" / "prompts" / "pipe.md"
        os.mkfifo(pipe)
        config = self.config("../prompts/pipe.md")

        def with_the_checkout(config_path):
            with mock.patch.object(d, "REPO_ROOT", self.root):
                d.reviewers_from_config(config_path)

        for name, call in (("promptFile in a config", lambda: with_the_checkout(config)),
                           ("promptFile in a session", lambda: d.copy_prompt_files(
                               {"reviewers": [reviewer(promptFile=str(pipe))]}, self.folder, (self.root,))),
                           ("the config", lambda: with_the_checkout(pipe))):
            with self.subTest(name):
                raised: list = []

                def run(call=call, raised=raised):
                    try:
                        call()
                    except (ValueError, d.SessionError) as error:
                        raised.append(str(error))

                # A daemon thread with a limit: a read of the pipe would never return, and must fail this test, not hang it.
                worker = threading.Thread(target=run, daemon=True)
                worker.start()
                worker.join(10)
                self.assertFalse(worker.is_alive(), "it is waiting on the pipe")
                self.assertEqual(len(raised), 1)
                self.assertIn("not a regular file", raised[0])

    def test_a_session_with_a_prompt_file_puts_it_in_the_container(self):
        with fake_root() as root:
            source = root / "harness" / "live-tests" / "prompts" / "p.md"
            source.parent.mkdir(parents=True)
            source.write_text("You review.", encoding="utf-8")
            spec = d.SessionSpec(model="c", lmstudio_url="http://h:1/v1", cache=cache(),
                                 reviewers={"rubric": [], "reviewers": [reviewer(promptFile=str(source))]})
            container = FakeContainer([review_call(review_args())])
            result = d.run_session(spec, spawn=container)
        self.assertEqual(result.exit_status(), 0, result)
        self.assertEqual(container.prompt_files, {"0.md": "You review."})
        self.assertEqual(container.reviewers["reviewers"][0]["promptFile"], "prompts/0.md")


class HarnessDatabaseTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name) / "db"

    def test_it_is_created_with_the_schema_and_no_record(self):
        path = d.ensure_harness_db(self.folder)
        with contextlib.closing(sqlite3.connect(path)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM runs").fetchone(), (0,))

    def test_one_that_is_there_is_not_opened_at_all(self):
        # A container of another session may be writing it, and the host must then not touch it.
        self.folder.mkdir()
        path = self.folder / d.DB_FILE_NAME
        path.write_bytes(b"not even a database")
        with mock.patch.object(reviewer_db_lib, "connect", side_effect=AssertionError("it was opened")), \
                mock.patch.object(d.sqlite3, "connect", side_effect=AssertionError("it was opened")):
            self.assertEqual(d.ensure_harness_db(self.folder), path)
        self.assertEqual(path.read_bytes(), b"not even a database")

    def test_one_that_cannot_be_created_is_a_session_error(self):
        self.folder.write_text("a file where the folder goes", encoding="utf-8")
        with self.assertRaisesRegex(d.SessionError, "cannot create the harness database"):
            d.ensure_harness_db(self.folder)

    def test_it_lives_in_a_folder_git_ignores(self):
        ignored = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").split()
        self.assertIn("/".join(d.HARNESS_DB_SUBDIR[:-1]) + "/", ignored)


class ReadResultsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name) / "results"
        self.folder.mkdir()

    def test_finished_files_are_read_and_a_temporary_one_is_not(self):
        (self.folder / "reasoning-1.json").write_text('{"type": "reasoning"}', encoding="utf-8")
        (self.folder / ".reasoning-2.json.9.ab.tmp").write_text("{half", encoding="utf-8")
        self.assertEqual(d.read_results(self.folder), ([{"type": "reasoning"}], []))

    def test_a_file_that_cannot_be_read_is_reported(self):
        (self.folder / "a.json").write_text("{half", encoding="utf-8")
        (self.folder / "b.json").write_text("[1]", encoding="utf-8")
        results, problems = d.read_results(self.folder)
        self.assertEqual((results, len(problems)), ([], 2))

    def test_a_record_that_is_a_link_is_not_followed(self):
        outside = Path(self._tmp.name) / "outside.txt"
        outside.write_text(KEY_MARKER, encoding="utf-8")
        try:
            (self.folder / d.RELAY_RECORD).symlink_to(outside)
        except OSError as error:
            self.skipTest(f"cannot create a symlink here: {error}")
        text, problem = d.read_record(self.folder)
        self.assertIsNone(text)
        self.assertIn(d.RELAY_RECORD, problem)

    def test_a_link_in_the_folder_is_not_followed(self):
        outside = Path(self._tmp.name) / "outside.json"
        outside.write_text(json.dumps({"type": "reasoning", "secret": KEY_MARKER}), encoding="utf-8")
        try:
            (self.folder / "reasoning-1.json").symlink_to(outside)
        except OSError as error:
            self.skipTest(f"cannot create a symlink here: {error}")
        results, problems = d.read_results(self.folder)
        self.assertEqual((results, len(problems)), ([], 1))


class TypeOptionTests(unittest.TestCase):
    """`--type` and `--findings-file` through `main`."""

    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = d.main(["--dry-run", "--model", "m", "--cache", str(cache()), *argv])
        return code, out.getvalue(), err.getvalue()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.findings = Path(self._tmp.name) / "f.json"
        self.findings.write_text(json.dumps(FINDINGS), encoding="utf-8")
        self.config = Path(self._tmp.name) / "c.json"
        self.config.write_text(json.dumps({"reviewers": [reviewer("verifier")]}), encoding="utf-8")

    def test_a_verifier_session_is_printed_with_its_findings_mount_and_prompt(self):
        code, out, err = self.run_main("--type", "verifier", "--findings-file", str(self.findings), "--config", str(self.config))
        self.assertEqual(code, 0, err)
        command = shlex.split(out)
        self.assertIsNotNone(mount_source(command, d.C_FINDINGS))
        self.assertIn(f'"findings_file": "{d.C_FINDINGS_FILE}"', command[-1])

    def test_the_flags_that_do_not_go_together_are_usage_errors(self):
        for argv in (["--type", "verifier"], ["--type", "verifier", "--findings-file", str(self.findings)],
                     ["--type", "verifier", "--config", str(self.config)], ["--findings-file", str(self.findings)],
                     ["--type", "classifier", "--findings-file", str(self.findings), "--config", str(self.config)]):
            with self.subTest(argv=argv):
                self.assertEqual(self.run_main(*argv)[0], 2)

    def test_a_bad_findings_file_is_refused_before_anything_slow(self):
        self.findings.write_text('{"nope": 1}', encoding="utf-8")
        with mock.patch.object(d, "host_model_check", side_effect=AssertionError("the preflight ran first")), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code = d.main(["--model", "m", "--cache", str(cache()), "--type", "verifier", "--findings-file", str(self.findings),
                           "--config", str(self.config)])
        self.assertEqual(code, 2)
        self.assertIn("not usable", err.getvalue())

    def test_the_preflight_asks_about_the_caller_and_this_types_reviewers_only(self):
        self.config.write_text(json.dumps({"reviewers": [reviewer("reasoning"), reviewer("verifier")]}), encoding="utf-8")
        asked = []
        with mock.patch.object(d, "host_model_check", side_effect=lambda url, model: asked.append(model) or "stop here"), \
                contextlib.redirect_stderr(io.StringIO()):
            d.main(["--model", "m", "--cache", str(cache()), "--type", "verifier", "--findings-file", str(self.findings),
                    "--config", str(self.config)])
        self.assertEqual(asked, ["m"])  # the first problem ends the run
        asked.clear()
        with mock.patch.object(d, "host_model_check", side_effect=lambda url, model: asked.append(model)), \
                mock.patch.object(d, "run_session", side_effect=d.SessionError("not run")), contextlib.redirect_stderr(io.StringIO()):
            d.main(["--model", "m", "--cache", str(cache()), "--type", "verifier", "--findings-file", str(self.findings),
                    "--config", str(self.config)])
        self.assertEqual(asked, ["m", "verifier-model"])


class ModelKnownTests(unittest.TestCase):
    def listing(self, *ids) -> io.BytesIO:
        return io.BytesIO(json.dumps({"data": [{"id": model} for model in ids]}).encode("utf-8"))

    def test_a_listed_model_is_known_and_an_unlisted_one_is_not(self):
        with mock.patch.object(d.urllib.request, "urlopen", return_value=self.listing("a", "b")) as opened:
            self.assertIs(d.model_known("http://host:1234/v1", "a"), True)
        self.assertEqual(opened.call_args.args[0], "http://host:1234/api/v0/models")  # the REST API is at the root, not under /v1
        with mock.patch.object(d.urllib.request, "urlopen", return_value=self.listing("a")):
            self.assertIs(d.model_known("http://host:1234/v1/", "z"), False)

    def test_a_server_that_cannot_be_asked_or_answers_oddly_is_unknown_not_a_no(self):
        for outcome in (urllib.error.URLError("refused"), TimeoutError("slow"), io.BytesIO(b"not json"), io.BytesIO(b'{"nodata": 1}')):
            with self.subTest(outcome=repr(outcome)[:30]):
                kwargs = {"side_effect": outcome} if isinstance(outcome, Exception) else {"return_value": outcome}
                with mock.patch.object(d.urllib.request, "urlopen", **kwargs):
                    self.assertIsNone(d.model_known("http://host:1234/v1", "a"))


class DockerfileTests(unittest.TestCase):
    """Cheap guards against drift in the things the image must keep; building it is checked by hand."""

    def setUp(self):
        self.text = (PI_DIR / "Dockerfile").read_text(encoding="utf-8")

    def test_it_keeps_the_pieces_the_run_depends_on(self):
        for expected in ("--ignore-scripts", "--python 3.12", "safe.directory", "ARG PI_VERSION=", "ripgrep", "mcp[cli]>=2.0.0"):
            self.assertIn(expected, self.text)

    def test_it_never_bakes_the_checkout_or_a_credential_in(self):
        self.assertNotRegex(self.text, r"(?m)^\s*(COPY|ADD)\s+(?!--from)")
        self.assertNotIn("API_KEY", self.text)


class ContextAndUnderstandingTests(SessionTests):
    """A session given the change's context file and a saved understanding, and a session of the understand stage itself."""

    CONTEXT = {"description": "say what failed"}
    UNDERSTANDING = {"reviewer": "u", "problems": [], "warnings": [], "groups": [
        {"number": 1, "files": ["libs/version_lib.py"], "failed": False, "before": None, "differences": [], "problems": [],
         "lookups": {}}]}

    def extra_file(self, name, data) -> Path:
        path = self.folder / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def understand_spec(self, **changes) -> "d.SessionSpec":
        entry = reviewer("understand", tools=["read_file", "grep"])
        return self.spec("understand", reviewers={"rubric": [], "reviewers": [entry]}, findings_file=None, **changes)

    def test_each_type_runs_alone_and_returns_its_results(self):
        """The parent's cases run once, in the parent."""

    def test_a_verifier_gets_only_a_copy_of_its_findings_file_read_only(self):
        """The parent's cases run once, in the parent."""

    def test_the_files_are_copied_in_and_the_call_must_name_them(self):
        spec = self.spec(context_file=self.extra_file("about.json", self.CONTEXT),
                         understanding_file=self.extra_file("seen.json", self.UNDERSTANDING))
        given = {"context_file": d.C_CONTEXT_FILE, "understanding_file": d.C_UNDERSTANDING_FILE}
        container = self.container_for(calls=[review_call(review_args(**given))])
        result = d.run_session(spec, spawn=container)
        self.assertEqual(result.exit_status(), 0, result)
        self.assertEqual(sorted(container.findings), ["context.json", "understanding.json"])
        self.assertEqual(json.loads(container.findings["context.json"]), self.CONTEXT)
        for path in (d.C_CONTEXT_FILE, d.C_UNDERSTANDING_FILE):
            self.assertIn(path, container.command[-1])

    def test_a_call_that_leaves_a_file_out_is_not_the_sessions_call(self):
        spec = self.spec(context_file=self.extra_file("about.json", self.CONTEXT))
        result = d.run_session(spec, spawn=self.container_for())  # the plain reasoning call
        self.assertNotEqual(result.exit_status(), 0)
        self.assertIn("context_file was None", " ".join(result.call_errors))

    def test_an_understand_session_needs_no_findings_file_and_is_asked_for_differences(self):
        container = FakeContainer([review_call(review_args("understand"))], results=("understand",))
        result = d.run_session(self.understand_spec(), spawn=container)
        self.assertEqual(result.exit_status(), 0, result)
        self.assertIn('type "understand"', container.command[-1])
        self.assertNotIn("findings", container.command[-1])

    def test_an_understand_session_takes_neither_a_findings_file_nor_an_understanding(self):
        for name, path in (("findings_file", self.findings_file()),
                           ("understanding_file", self.extra_file("seen.json", self.UNDERSTANDING))):
            with self.subTest(name=name):
                spec = dataclasses.replace(self.understand_spec(), **{name: path})
                with self.assertRaisesRegex(d.SessionError, "takes no"):
                    d.run_session(spec, spawn=FakeContainer([]))

    def test_an_understanding_file_the_review_tool_could_not_read_is_refused_by_its_own_name(self):
        bad = self.extra_file("seen.json", {"groups": "none"})
        with self.assertRaisesRegex(d.SessionError, re.escape(str(bad))):
            d.run_session(self.spec(understanding_file=bad), spawn=FakeContainer([]))

    def test_a_context_file_with_keys_or_values_it_does_not_have_is_refused(self):
        """A change list has `changes` at the top like a context file, and only its entries give it away."""
        cases = {
            "a change list": {"changes": [{"id": "c1", "defects": [{"claim": "the answer"}]}]},
            "another top key": {"defects": []},
            "a wrong value": {"description": {"claim": "the answer"}},
            "a wrong related entry": {"changes": [{"file": "a", "see_also": [{"file": "b", "claim": "the answer"}]}]},
        }
        for name, data in cases.items():
            with self.subTest(name=name):
                bad = self.extra_file("about.json", data)
                with self.assertRaisesRegex(d.SessionError, re.escape(str(bad))) as raised:
                    d.run_session(self.spec(context_file=bad), spawn=FakeContainer([]))
                self.assertNotIn("the answer", str(raised.exception))

    def test_a_context_file_with_everything_a_context_file_has_is_taken(self):
        full = {"description": "d", "issue": "i", "changes": [
            {"file": "a", "language": "text", "see_also": [{"file": "b", "lines": [1, 2]}]}]}
        d.copy_context_file(self.extra_file("about.json", full), self.folder / "copy")
        self.assertEqual(json.loads((self.folder / "copy" / "context.json").read_text(encoding="utf-8")), full)

    def test_the_command_refuses_a_file_or_type_the_session_cannot_take(self):
        about = str(self.extra_file("about.json", {"defects": []}))
        seen = str(self.extra_file("seen.json", {"groups": "none"}))
        base = ["--dry-run", "--model", "m", "--cache", str(cache())]
        for argv, said in ((["--context-file", about], "about.json"), (["--understanding-file", seen], "seen.json"),
                           (["--type", "understand"], "needs --config")):
            with self.subTest(argv=argv[0]):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = d.main(base + argv)
                self.assertEqual((code, out.getvalue()), (2, ""))
                self.assertIn(said, err.getvalue())

    def test_a_caller_prompt_of_ones_own_names_the_files_it_is_given(self):
        made = d.caller_prompt("{type}\n{params}", "verifier", context=True, understanding=True)
        prompt = d.fill_prompt(made, HEAD, d.C_FINDINGS_FILE, d.C_CONTEXT_FILE, d.C_UNDERSTANDING_FILE)
        params = json.loads(prompt.split("\n", 1)[1])
        expected = d.ExpectedCall("verifier", HEAD, d.C_FINDINGS_FILE, context_file=d.C_CONTEXT_FILE,
                                  understanding_file=d.C_UNDERSTANDING_FILE)
        self.assertEqual(expected.mismatches({"type": "verifier", "params": params}), [])


class StuckCheckFiles(PromptFileTests):
    def data(self, prompt: str, message: str) -> dict:
        return {"reviewers": [reviewer()], "stuckCheck": {"model": "m", "promptFile": prompt, "messageFile": message,
                                                          "loadOnDemand": True}}

    def test_the_configs_two_files_are_read_and_copied_into_the_container(self):
        prompt = self.file("harness/live-tests/prompts/s.md", "Number only.")
        message = self.file("harness/live-tests/prompts/m.md", "{{recent_transcript}}")
        config = self.file("harness/live-tests/configs/c.json", json.dumps(self.data("../prompts/s.md", "../prompts/m.md")))
        with mock.patch.object(d, "REPO_ROOT", self.root):
            converted = d.reviewers_from_config(config)
        self.assertEqual((converted["stuckCheck"]["promptFile"], converted["stuckCheck"]["messageFile"]),
                         (str(prompt), str(message)))
        config_dir = self.folder / "config"
        config_dir.mkdir()
        after = d.copy_prompt_files(converted, config_dir, (self.root,))["stuckCheck"]
        self.assertEqual((config_dir / after["promptFile"]).read_text(encoding="utf-8"), "Number only.")
        self.assertEqual((config_dir / after["messageFile"]).read_text(encoding="utf-8"), "{{recent_transcript}}")

    def test_a_message_file_from_a_refused_folder_is_refused(self):
        self.file("harness/live-tests/prompts/s.md")
        self.file("harness/live-tests/logs/old.md")
        config = self.file("harness/live-tests/configs/c.json", json.dumps(self.data("../prompts/s.md", "../logs/old.md")))
        with mock.patch.object(d, "REPO_ROOT", self.root), self.assertRaisesRegex(ValueError, "messageFile .* not under"):
            d.reviewers_from_config(config)


if __name__ == "__main__":
    unittest.main()
