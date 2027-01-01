"""Runs one review of the codebase-reviewer in Pi (a coding agent), inside a throwaway Docker container, with caps.

`run_session(SessionSpec(...), stop=...)` writes the session's files into a scratch folder, starts one container, reads Pi's
JSON event stream, ends the session when a cap is reached or `stop` is set, and returns what came back. Pi has no turn limit of
its own, so this enforces it: it runs `docker kill` when a cap is reached.

`read_config` reads a config file, which is a reviewers file plus `stages`, and hands the caller the rest of it to read.

What is particular to a caller is given by the caller, in `SessionSpec`: the repository to review and its two refs, the folder
that holds the reviewer's code, the database folder, the image, the start of the container's name, and a folder the container must
not see. Choosing among a config's reviewers, loading models, combining results and building the image are the caller's work too.

The container sees only what `Mounts.as_list` lists. `~/.claude` and `~/.pi` are never among it, whoever calls. On the host a
session writes its scratch folder, which it deletes, and the database when it is missing.

One session runs one review of one type (understand, reasoning, verifier or classifier). A verifier or classifier session starts
from a findings file. A session can also be given what the change is for (a context file) and, for a reasoning, verifier or
classifier session, a saved understanding (a classifier does not use it). The container gets a checked copy of each.

A session passes only when Pi's `review` call that RAN was the one the session is for (type, repository, refs and files) and
the results file of that review came back.

Standard library only, apart from the reviewer's own libs.
"""

import contextlib
import copy
import json
import os
import posixpath
import queue
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Sequence, Union

import pi_relay as relay
from codebase_reviewer_config_lib import (MACHINE_URL_ENV_VAR, REQUEST_TIMEOUT_ENV_VAR, ROLES, ConfigError,
                                          ReviewersConfig, read_request_timeout, read_settings, validate_reviewers)
from runway_defaults import MCP_SERVERS_KEY, STAGE_CLASSIFIER, STAGE_REASONING, STAGE_UNDERSTAND, STAGE_VERIFIER

# What the container calls the host. Docker Desktop provides the name; on Linux `--add-host ...:host-gateway` does.
CONTAINER_HOST_ALIAS = "host.docker.internal"
# Hosts that mean "this machine". Inside a container that is the container itself, so a URL with one of them cannot be
# handed to the container as it is (see `container_url`).
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})

# A session ends after this many turns, or when its time is up. Tool calls are counted and have no limit: how many a review
# needs is for the model to decide, and calls that never end run out of time.
DEFAULT_MAX_TURNS = 10

DEFAULT_CONTEXT_LENGTH = 16384

# Where things are inside the container. Nothing here is a host path.
C_REVIEWER = "/opt/reviewer"  # `libs/` and `mcpservers/`, the reviewer's code, read-only
C_REPO = "/work/repo"  # the scratch repository (the reviewed commit and its parent), read-only
C_CONFIG = "/config"  # the reviewers file, read-only
C_AGENT = "/agent"  # PI_CODING_AGENT_DIR: Pi's settings, models.json and mcp.json for this run only
C_RESULTS = "/results"  # where the review tool saves its structured results (REVIEW_OUTPUT_DIR), for this run only
C_DB = "/db"  # the reviewer's database and text logs, shared by every session and kept between runs
# The relay (`pi_relay.py`) and its settings are copied into the config folder, and it writes its record into the results one.
RELAY_SCRIPT, RELAY_SETTINGS, RELAY_RECORD = "relay.py", "relay.json", "requests.jsonl"
STDERR_NAME = "pi-stderr.log"  # the session's stderr, in its scratch folder
C_FINDINGS = "/findings"  # only when the session has files to start from: a copy of each, read-only
C_FINDINGS_FILE = f"{C_FINDINGS}/findings.json"
C_CONTEXT_FILE = f"{C_FINDINGS}/context.json"
C_UNDERSTANDING_FILE = f"{C_FINDINGS}/understanding.json"
C_VENV_PYTHON = "/opt/venv/bin/python"
# The image's own `timeout`: Pi runs under it, so a container cannot outlive its time limit even if this process is killed
# outright (on Windows a killed process runs no cleanup). It fires BACKSTOP_MARGIN_SECONDS after the session's limit, so the
# cap kept here, which also records why the run ended, goes first.
C_TIMEOUT = "/usr/bin/timeout"
BACKSTOP_MARGIN_SECONDS = 15
KILL_AFTER_SECONDS = 10  # `timeout` sends SIGKILL this long after its SIGTERM, if the process is still there
TIMEOUT_EXIT_CODE = 124  # `timeout`'s own exit code for a command it had to end

DB_FILE_NAME = "codebase-reviewer.db"
METRICS_FILE_NAME = "metrics.db"

# How long one `docker kill`, `rm` or `ps` may take before it is given up on.
DOCKER_COMMAND_TIMEOUT_SECONDS = 30
REMOVE_ATTEMPTS = 3
REMOVE_PAUSE_SECONDS = 1.0
CLIENT_EXIT_SECONDS = 10  # how long a killed `docker` client is given to be gone (it takes milliseconds)

PROVIDER = "lmstudio"
MCP_SERVER_NAME = "reviewer"
# What Pi takes as an MCP server's name, and as the `type` of an entry that gives one (its docs/mcp.md, 1.6.0).
_MCP_SERVER_NAME_RULE = re.compile(r"[A-Za-z0-9_-]+")
_MCP_SERVER_TYPES = ("stdio", "http", "streamable-http")
# Pi names an MCP tool mcp__<server>__<tool>; --tools takes the pattern to expose the server's tools and nothing else MCP.
REVIEW_TOOL = f"mcp__{MCP_SERVER_NAME}__review"
# How the review tool words a refusal: `review()` in mcpservers/codebase_reviewer_mcp_server.py returns "Error: ..." as a normal
# result for an invalid reviewers file, bad parameters or nothing to run (its docstring promises the prefix).
REVIEW_REFUSAL_PREFIX = "Error:"
# Pi's own read-only tools. Never `bash`, `edit` or `write`: the run needs to look, not change.
READ_ONLY_TOOLS = ("read", "grep", "find", "ls")

# The review types that start from the diff and take no findings file.
FROM_THE_DIFF = (STAGE_UNDERSTAND, STAGE_REASONING)
# The types that take a saved understanding (`understanding_file`); the understand stage is what writes one.
TAKES_UNDERSTANDING = (STAGE_REASONING, STAGE_VERIFIER, STAGE_CLASSIFIER)
# {repo} is replaced with the repository's path inside the container, {base} and {head} with the two tags it holds, and
# {findings}, {context} and {understanding} with those files' paths (plain replace, so the JSON braces need no escaping).
REASONING_PARAMS = '{"repo_path": "{repo}", "base_ref": "{base}", "head_ref": "{head}"}'
# A verifier or classifier session starts from a findings file.
FINDINGS_PARAMS = '{"repo_path": "{repo}", "base_ref": "{base}", "head_ref": "{head}", "findings_file": "{findings}"}'
DEFAULT_PROMPT = (
    "An MCP tool named review is available. Call it once with type \"reasoning\" and params "
    + REASONING_PARAMS + ". Then list the findings it returns, one per line. Do not edit any file."
)
# The same words for a verifier or classifier session.
FINDINGS_PROMPT = (
    "An MCP tool named review is available. Call it once with type \"{type}\" and params "
    + FINDINGS_PARAMS + ". Then list the findings it returns, one per line. Do not edit any file."
)
# An understand session returns what the change does, not findings.
UNDERSTAND_PROMPT = (
    "An MCP tool named review is available. Call it once with type \"understand\" and params {params}. Then list what it "
    "returns. Do not edit any file."
)
# What a caller prompt of one's own must hold, so that one text serves every stage.
CALLER_PROMPT_PLACEHOLDERS = ("{type}", "{params}")


def params_template(review_type: str, *, context: bool = False, understanding: bool = False) -> str:
    """The params of a session's `review` call, with the placeholders still in them (see `fill_prompt`). `context` and
    `understanding` say whether the session is given those files."""
    params = REASONING_PARAMS if review_type in FROM_THE_DIFF else FINDINGS_PARAMS
    extra = ""
    if context:
        extra += ', "context_file": "{context}"'
    if understanding:
        extra += ', "understanding_file": "{understanding}"'
    return params[:-1] + extra + "}"


def default_prompt(review_type: str, *, context: bool = False, understanding: bool = False) -> str:
    """What Pi is asked in a session of `review_type`, with the placeholders still in it (see `fill_prompt`)."""
    params = params_template(review_type, context=context, understanding=understanding)
    if review_type == STAGE_UNDERSTAND:
        return UNDERSTAND_PROMPT.replace("{params}", params)
    plain = REASONING_PARAMS if review_type == STAGE_REASONING else FINDINGS_PARAMS
    words = DEFAULT_PROMPT if review_type == STAGE_REASONING else FINDINGS_PROMPT.replace("{type}", review_type)
    return words.replace(plain, params)


def caller_prompt(template: str, review_type: str, *, context: bool = False, understanding: bool = False) -> str:
    """A caller prompt of one's own for a session of `review_type`: `{type}` and `{params}` filled in, the placeholders
    inside the params still in it (see `fill_prompt`). The params are the default prompt's, so only the words differ."""
    params = params_template(review_type, context=context, understanding=understanding)
    return template.replace("{type}", review_type).replace("{params}", params)


def fill_prompt(prompt: str, base_ref: str, head_ref: str, findings_file: Optional[str], context_file: Optional[str] = None,
                understanding_file: Optional[str] = None) -> str:
    return (prompt.replace("{repo}", C_REPO).replace("{base}", base_ref).replace("{head}", head_ref)
            .replace("{findings}", findings_file or "").replace("{context}", context_file or "")
            .replace("{understanding}", understanding_file or ""))


class SessionError(Exception):
    """A session could not be set up, so nothing ran: a bad argument, a file the container must not be given, a change
    that is not in the cache, or no `docker`. The command line reports it as a usage error (exit 2)."""


def _shown(value: object, limit: int = 120) -> str:
    """`value` for a message about what a model sent: its repr, cut, since a model can send text of any length."""
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


@dataclass(frozen=True)
class ExpectedCall:
    """The one `review` call a session is for, as the container spells it."""

    review_type: str
    base_ref: str
    head_ref: str
    findings_file: Optional[str] = None
    repo_path: str = C_REPO
    context_file: Optional[str] = None
    understanding_file: Optional[str] = None

    def mismatches(self, args: object) -> list:
        """What is wrong with the arguments of a `review` call; empty when it is this session's call.

        The refs are checked as well as the type and the files: swapped refs would review another diff and the run would
        still look like a review. `head_ref` left out (or "HEAD") is accepted, because the container's repository has the change
        checked out, so it is the same commit. Other params (`context_lines`, `chunk_chars`, `pr`) are the caller's choice."""
        if not isinstance(args, dict):
            return ["its arguments were not an object"]
        problems = []
        if args.get("type") != self.review_type:
            problems.append(f"type was {_shown(args.get('type'))}, not {self.review_type!r}")
        params = args.get("params")
        if not isinstance(params, dict):
            return [*problems, "params was not an object"]
        repo = params.get("repo_path")
        if not isinstance(repo, str) or posixpath.normpath(repo) != self.repo_path:
            problems.append(f"repo_path was {_shown(repo)}, not {self.repo_path!r}")
        if params.get("base_ref") != self.base_ref:
            problems.append(f"base_ref was {_shown(params.get('base_ref'))}, not {self.base_ref!r}")
        if params.get("head_ref", "HEAD") not in (self.head_ref, "HEAD"):
            problems.append(f"head_ref was {_shown(params.get('head_ref'))}, not {self.head_ref!r}")
        for name, path in (("findings_file", self.findings_file), ("context_file", self.context_file),
                           ("understanding_file", self.understanding_file)):
            if params.get(name) != path:
                wanted = "none" if path is None else repr(path)
                problems.append(f"{name} was {_shown(params.get(name))}, not {wanted}")
        return problems

# ---------------------------------------------------------------------------
# Pi's event stream
# ---------------------------------------------------------------------------


class LineSplitter:
    """Turns chunks of bytes into complete lines, splitting on LF only.

    Pi's JSONL framing is strict: a record ends at LF (an optional CR before it is stripped). The Unicode line and
    paragraph separators (U+2028, U+2029) are valid INSIDE a JSON string, so `str.splitlines()` or `readline` would cut a
    record in two. A chunk may end mid-record, and even mid-way through a multi-byte character, so bytes are kept until
    the LF arrives and decoded only then."""

    def __init__(self) -> None:
        self._pending = b""

    def feed(self, chunk: bytes) -> list:
        self._pending += chunk
        *complete, self._pending = self._pending.split(b"\n")
        return [self._decode(line) for line in complete]

    def flush(self) -> list:
        """What is left when the stream ends: a last record with no LF, if there is one."""
        rest, self._pending = self._pending, b""
        return [self._decode(rest)] if rest else []

    @staticmethod
    def _decode(raw: bytes) -> str:
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        return raw.decode("utf-8", errors="replace")


def parse_event(line: str) -> Optional[dict]:
    """The record as a dict, or None for a blank line, text that is not JSON, or JSON that is not an object."""
    if not line.strip():
        return None
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


def message_text(event: dict) -> str:
    """The text of an assistant `message_end` record, or ''. Content is a list of blocks (or, for a user message, a string)."""
    message = event.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text")


def tool_result_text(event: dict) -> str:
    """The text of a `tool_execution_end` record's result (its content blocks joined), in full: it is the evidence a run
    is judged by, and a cut with no marker would pass for the whole result."""
    result = event.get("result")
    content = result.get("content") if isinstance(result, dict) else None
    if not isinstance(content, list):
        return ""
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


class CapTracker:
    """Counts what Pi does and says when a cap has been reached.

    A cap is reached when the work BEYOND it starts: with a limit of 10 turns, the 11th `turn_start` trips it, so a run
    that finishes in its 10th turn is a completed run and not a capped one. Time is checked apart (`out_of_time`), because
    a model that is thinking sends no events at all, and the wall clock must stop it all the same."""

    def __init__(self, max_turns: int, timeout_seconds: float, clock: Callable[[], float] = time.monotonic,
                 expected: Optional[ExpectedCall] = None) -> None:
        self.expected = expected  # the session's `review` call; None checks no arguments
        self.good_calls = 0  # review calls that ran, with this session's arguments, and did not error
        self.call_errors: list = []  # one line for each review call that ran with other arguments
        self._open_calls: dict = {}  # toolCallId -> the arguments of the review calls that have started and not ended
        self.max_turns = max_turns
        self.timeout_seconds = timeout_seconds
        self._clock = clock
        self._started = clock()
        self.turns_started = 0
        self.turns = 0  # finished (turn_end)
        self.tool_calls = 0
        self.review_calls = 0
        self.review_errors = 0
        self.settled = False
        self.aborted = False  # Pi settled because the run was aborted, which is not a finished run
        self.final_text = ""
        self.review_text = ""
        self._review_ran = False  # whether `review_text` came from a call that ran

    def elapsed(self) -> float:
        return self._clock() - self._started

    def remaining(self) -> float:
        return self.timeout_seconds - self.elapsed()

    def out_of_time(self) -> bool:
        return self.remaining() <= 0

    def observe(self, event: dict) -> Optional[str]:
        """Takes one record; returns the `stopped_by` reason ("turns") if it reached the turn limit, else None."""
        kind = event.get("type")
        if kind == "turn_start":
            self.turns_started += 1
            if self.turns_started > self.max_turns:
                return "turns"
        elif kind == "turn_end":
            self.turns += 1
        elif kind == "tool_execution_start":
            self.tool_calls += 1
            if event.get("toolName") == REVIEW_TOOL:
                self.review_calls += 1
                self._open_calls.setdefault(event.get("toolCallId"), []).append(event.get("args"))
        elif kind == "tool_execution_end":
            if event.get("toolName") == REVIEW_TOOL:
                # What the reviewer itself returned, kept because the caller's own summary of it can drop most of it. What Pi
                # says about a call it refused is kept only until a call runs, so a stray refused call after the review cannot
                # replace the review (`_check_call` says how the two are told apart).
                text = tool_result_text(event)
                ran = "durationMs" in event
                if ran or not self._review_ran:
                    self.review_text = text
                    self._review_ran = ran
                # The review tool reports its own refusals (a bad reviewers file, nothing to run) as ordinary text that
                # starts with "Error:" and an isError of false, so a refused review would otherwise read as a success.
                errored = bool(event.get("isError")) or text.lstrip().startswith(REVIEW_REFUSAL_PREFIX)
                if errored:
                    self.review_errors += 1
                self._check_call(event, errored)
        elif kind == "message_end":
            text = message_text(event)
            if text:
                self.final_text = text
        elif kind == "agent_settled":
            self.settled = True
            self.aborted = bool(event.get("aborted"))
        return None

    def _check_call(self, event: dict, errored: bool) -> None:
        """Judges the arguments of a `review` call when it ends, the first moment Pi says whether the tool ran.

        Pi sends `tool_execution_start` BEFORE it validates the arguments, so a call it refuses has a start record too. Only the
        end record of a call it executed carries `durationMs`; one refused for bad arguments, an unknown tool, a block, an abort
        or a truncated message has none (Pi 1.6.0, `agent-loop.js`). A refused call ran nothing, so it is not judged: a refused
        call followed by a good retry is not a failure. If a later Pi stopped sending `durationMs`, no call would count as good,
        and the session would fail for lack of one rather than pass unchecked."""
        pending = self._open_calls.get(event.get("toolCallId"), [])
        if "durationMs" not in event:
            if pending:
                pending.pop()  # a refused call ends straight after its own start, so the newest arguments are its own
            return
        # An end with no start has unknown arguments, which are not this session's. Calls that share an id can end in any order,
        # so every one of their arguments has to be right.
        candidates = list(pending) or [None]
        if pending:
            pending.pop(0)
        if self.expected is None:
            return
        problems = list(dict.fromkeys(problem for args in candidates for problem in self.expected.mismatches(args)))
        if problems:
            self.call_errors.append("a review call that ran was not this session's: " + "; ".join(problems))
        elif not errored:
            self.good_calls += 1


@dataclass
class RunResult:
    review_type: str = ""
    review_id: str = ""
    stopped_by: str = "completed"  # completed | turns | timeout | stopped | aborted | error
    turns: int = 0
    tool_calls: int = 0
    review_calls: int = 0
    review_errors: int = 0
    elapsed_seconds: float = 0.0
    exit_code: Optional[int] = None  # the container client's, when it ended on its own (None when it was stopped)
    final_text: str = ""  # what the caller model said at the end: its summary, which may leave most of the result out
    review_text: str = ""  # what the reviewer's own tool returned: the result to read
    call_errors: list = field(default_factory=list)  # review calls that ran with arguments other than this session's
    failures: list = field(default_factory=list)  # what else keeps the run from passing (no results, a container maybe left)
    # True when cleanup could not confirm the container is gone, so it may still be writing the database. It is only
    # known for a result that is RETURNED: after an exception there is none, and a caller must treat that session as unknown.
    container_unconfirmed: bool = False
    results: list = field(default_factory=list)  # the review tool's results files, as parsed JSON
    stderr_tail: list = field(default_factory=list)
    # Pi's events of the session, when the spec asked for them (`keep_events`): all but the streamed updates, up to a size limit
    # (see `EventKeeper`). Empty otherwise. It is how to see what the calling model sent when a session did not pass.
    events: list = field(default_factory=list)
    # The relay's record of every request and reply of the session (`pi_relay.py`): one JSON object to a line; None when there
    # is none. Whole prompts and replies, so whoever saves the result keeps it in a file of its own.
    record: Optional[str] = None
    # The reviewer's requests and replies as the record has them; None with no record, or one that is not complete.
    relay_counts: Optional[dict] = None
    # The session's own `mcp_servers` with no tool in any request of the calling model: one that did not start, or not in time,
    # or that Pi dropped. None when there is no whole record to tell from. It does not make the session fail.
    servers_not_offered: Optional[list] = field(default_factory=list)
    ended_at: Optional[float] = None  # when the session ended, in seconds since 1970, as the record's times are

    def exit_status(self) -> int:
        """How the session went, as an exit code: 0 it passed; 1 it finished without passing, Pi aborted or the container failed;
        3 a cap, the time limit or a stop request ended it."""
        if self.stopped_by in ("turns", "timeout", "stopped"):
            return 3
        if self.stopped_by == "completed" and self.review_calls > 0 and not self.call_errors and not self.failures:
            # Every call to the reviewer errored: the run worked and the review did not, which must not read as a pass.
            return 1 if self.review_errors >= self.review_calls else 0
        return 1


# The events of one session that are worth keeping are the whole messages (the calling model's reply, with the call it made),
# the tool's start and end and the turn and agent records. The streamed updates repeat each message piece by piece, which was
# about 60% of the bytes of a session, so they are left out. What is kept is cut at this many characters of JSON, since a
# session that ran for minutes can say a lot.
STREAMED_EVENTS = ("message_update",)
KEPT_EVENT_CHARS = 200_000


class EventKeeper:
    """Collects a session's events for `RunResult.events`: all but the streamed updates, until the first one that would take
    the JSON past `limit` characters. From that event on it keeps nothing and only counts, so what is held is the start of the
    session with no gaps, and `kept()` ends the list with a record that says how many were left out."""

    def __init__(self, limit: int = KEPT_EVENT_CHARS) -> None:
        self.limit = limit
        self._events: list = []
        self._size = 0
        self._left_out = 0

    def add(self, event: dict) -> None:
        if event.get("type") in STREAMED_EVENTS:
            return
        if not self._left_out:
            size = len(json.dumps(event))
            if self._size + size <= self.limit:
                self._events.append(event)
                self._size += size
                return
        # Once one event did not fit, a later smaller one is not kept either: a list with holes in it would look whole.
        self._left_out += 1

    def kept(self) -> list:
        if not self._left_out:
            return list(self._events)
        return [*self._events, {"type": "events_left_out", "count": self._left_out,
                                "reason": f"the events before these came to {self._size} characters, and the next one would have "
                                          f"passed the {self.limit} kept; this and every event after it are left out"}]


# ---------------------------------------------------------------------------
# The container command
# ---------------------------------------------------------------------------


@dataclass
class Mounts:
    """Host directories the container sees, each with where it appears and whether it can be written."""

    libs: Path
    mcpservers: Path
    repo: Path
    config: Path
    agent: Path
    results: Path
    db: Path
    findings: Optional[Path] = None  # the files a session starts from; None when it has none

    def as_list(self) -> list:
        """(host path, container path, writable) for every mount. This list is ALL the container can see of the host."""
        mounts = [
            (self.libs, f"{C_REVIEWER}/libs", False),
            (self.mcpservers, f"{C_REVIEWER}/mcpservers", False),
            (self.repo, C_REPO, False),
            (self.config, C_CONFIG, False),
            (self.agent, C_AGENT, True),
            (self.results, C_RESULTS, True),
            (self.db, C_DB, True),
        ]
        if self.findings is not None:
            mounts.append((self.findings, C_FINDINGS, False))
        return mounts


def _within(path: Path, folder: Path) -> bool:
    """Whether `path` is `folder` or inside it (both resolved by the caller)."""
    return path == folder or folder in path.parents


def prompt_file_problem(source: Path, home: Path, off_limits: Optional[Path] = None, prompt_folders: Sequence[Path] = ()) -> Optional[str]:
    """Why a reviewer's `promptFile` must not be copied into the container; None when it may be.

    The copy can be read inside the container, so this guards as much as `unsafe_mounts` does. A prompt is a `.md` file. It may
    not come from `~/.claude` or `~/.pi`, and inside `off_limits` (the folder the container must not see) only from one of
    `prompt_folders`. Symlinks and `..` are resolved first."""
    resolved = source.resolve()
    if resolved.suffix.lower() != ".md":
        return "is not a .md file"
    for label, folder in (("~/.claude", home / ".claude"), ("~/.pi", home / ".pi")):
        if _within(resolved, folder.resolve()):
            return f"is under {label}"
    if off_limits is not None:
        root = off_limits.resolve()
        allowed = [folder.resolve() for folder in prompt_folders]
        if _within(resolved, root) and not any(_within(resolved, folder) for folder in allowed):
            named = " or ".join(f"{folder.relative_to(root).as_posix() if _within(folder, root) else folder}/" for folder in allowed)
            return f"is in {root}" + (f" but not under {named}" if named else ", which a session may take no prompt from")
    if is_not_a_regular_file(resolved):
        return "is not a regular file"
    return None


def is_not_a_regular_file(path: Path) -> bool:
    """Whether something is at `path` that is not a plain file: asked BEFORE reading, because reading a named pipe waits for a
    writer, possibly for ever, and a `stop` signal is not watched yet. A missing file is left to whoever reads it."""
    return path.exists() and not path.is_file()


def container_lacks(reviewers: object, rubric: object, where: str) -> None:
    """Raises ValueError for a file the reviewers name that a session does not copy into the container."""
    for reviewer in reviewers if isinstance(reviewers, list) else []:
        if isinstance(reviewer, dict) and "translator" in reviewer:
            raise ValueError(f"{where}: reviewer {reviewer.get('name')!r} uses translator, a file the container does not have")
    for entry in rubric if isinstance(rubric, list) else []:  # anything else is left for the validator to name, not iterated
        if isinstance(entry, dict) and "definitionFile" in entry:
            raise ValueError(f"{where}: a rubric entry uses definitionFile, a file the container does not have")


# The keys of a config that every caller reads the same way: the reviewers file's own, and `stages`.
SHARED_CONFIG_KEYS = ("reviewers", "rubric", "stuckCheck", "stages")


@dataclass(frozen=True)
class ReviewConfig:
    """What `read_config` found in a config file, as far as it could be used."""

    data: dict  # the whole file as written, for the keys a caller reads itself
    stages: tuple  # the review types to run, in that order; () when there are none to be had
    reviewers: Optional[dict]  # the reviewers file a session is given, each `promptFile` absolute; None when it cannot be used
    settings: Optional[ReviewersConfig]  # the same, as the review tool's own validator reads it
    problems: tuple  # every reason the config cannot be used, one line each; () when it can


def read_config_file(path: Path) -> dict:
    """The JSON object in the file at `path`. Raises ValueError with the reason."""
    try:
        # `stat`, not `is_file`, which on Python 3.14 answers False for a file that may not be looked at. Asked first
        # because reading a named pipe waits for a writer, possibly for ever.
        if not stat.S_ISREG(Path(path).stat().st_mode):
            raise ValueError(f"{path} is not a regular file")
        text = Path(path).read_text(encoding="utf-8")
        data = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {path} ({type(exc).__name__}: {exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    return data


def _written_stages(data: dict, problems: list) -> Optional[tuple]:
    """The stages the config selects, in the order they run; None when it selects none itself (or not usably)."""
    if "stages" not in data:
        return None
    value = data["stages"]
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        problems.append(f"invalid: stages must be a non-empty list from {', '.join(ROLES)} (got {value!r})")
        return None
    unknown = [item for item in value if item not in ROLES]
    if unknown:
        problems.append(f"invalid: stages names unknown stage(s) {', '.join(map(repr, unknown))}")
    if len(set(value)) != len(value):
        problems.append("invalid: stages lists a stage more than once")
    return tuple(role for role in ROLES if role in value) or None


def _config_reviewers(data: dict, path: Path, off_limits: Optional[Path], prompt_folders: Sequence[Path]) -> dict:
    """The reviewers file out of a config's content. A `promptFile` is made an absolute path (it is relative to the config's
    folder), to be copied into the container with the session; `translator` and `definitionFile` name files a session does not
    copy, so a config that uses one is refused rather than run half-configured. Raises ValueError with the reason."""
    if not isinstance(data.get("reviewers"), list) or not data["reviewers"]:
        raise ValueError(f"{path} has no 'reviewers' list")
    # The review tool refuses a file without a `rubric` key. A config may leave it out: an empty one is valid until a
    # classifier reviewer is active (the validator then says so).
    rubric = data.get("rubric", [])
    container_lacks(data["reviewers"], rubric, str(path))
    folder = path.resolve().parent
    entries = []
    for entry in data["reviewers"]:
        if isinstance(entry, dict):
            entry = dict(entry)
            raw = entry.get("promptFile")
            if isinstance(raw, str) and raw.strip():
                source = Path(os.path.expanduser(raw.strip()))
                source = (source if source.is_absolute() else folder / source).resolve()
                problem = prompt_file_problem(source, Path.home(), off_limits, prompt_folders)
                if problem:
                    raise ValueError(f"{path}: reviewer {entry.get('name')!r}: promptFile {source} {problem}")
                entry["promptFile"] = str(source)
        entries.append(entry)
    reviewers = {"rubric": rubric, "reviewers": entries}
    if "stuckCheck" in data:
        reviewers["stuckCheck"] = data["stuckCheck"]
    return reviewers


def read_config(path: Path, off_limits: Optional[Path] = None, prompt_folders: Sequence[Path] = (),
                own_keys: Sequence[str] = ()) -> ReviewConfig:
    """Reads the config file at `path`: the review tool's reviewers file (`reviewers`, `rubric`, `stuckCheck`) and `stages`,
    the review types to run, which is every type an active reviewer has when left out.

    `own_keys` are the further keys the caller reads itself, from `ReviewConfig.data`; any other key is a problem, since a
    misspelt one would otherwise be ignored without a word. `off_limits` and `prompt_folders` say where a `promptFile` may come
    from (`prompt_file_problem`). Problems are collected, not raised, so a caller can add its own and report them together.
    Raises ValueError only when there is no content to judge."""
    path = Path(path)
    data = read_config_file(path)
    problems: list = []
    allowed = (*SHARED_CONFIG_KEYS, *own_keys)
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        problems.append(f"invalid: unknown key(s) {', '.join(map(repr, unknown))} (allowed: {', '.join(allowed)})")
    written = _written_stages(data, problems)
    stages = written or ()
    reviewers: Optional[dict] = None
    settings: Optional[ReviewersConfig] = None
    try:
        reviewers = _config_reviewers(data, path, off_limits, prompt_folders)
        settings = validate_reviewers(json.loads(json.dumps(reviewers)), path=str(path))
    except (ValueError, OSError, ConfigError) as exc:  # ConfigError is the config library's own, not a ValueError
        problems.append(f"invalid: {exc}")
        reviewers = None
    else:
        active = tuple(role for role in ROLES if settings.active_reviewers(role))
        stages = written or active
        if not active:
            problems.append(f"invalid: {path} has no active reviewer")
        problems += [f"stage {role!r} is selected, but no active reviewer has that type" for role in stages if role not in active]
    return ReviewConfig(data, stages, reviewers, settings, tuple(problems))


def has_active(reviewers: dict, review_type: str) -> bool:
    return any(r.get("active", True) and review_type in r["type"] for r in reviewers["reviewers"])


def container_url(host_url: str, alias: str = CONTAINER_HOST_ALIAS) -> str:
    """`host_url` as the container must spell it.

    A loopback address (`localhost`, `127.0.0.1`...) means "this machine", which inside a container is the container, so
    only the host name is swapped for `alias`; the scheme, port and path are kept, so an LM Studio on another port works
    without a flag. Any other host is already reachable from the container and comes back unchanged. Raises ValueError for
    a URL whose port is not a number."""
    parts = urllib.parse.urlsplit(host_url)
    if (parts.hostname or "").lower() not in LOOPBACK_HOSTS:
        return host_url
    userinfo, at = parts.netloc.rpartition("@")[:2]
    port = f":{parts.port}" if parts.port is not None else ""
    return urllib.parse.urlunsplit(parts._replace(netloc=f"{userinfo}{at}{alias}{port}"))


def models_in(reviewers: dict, review_type: Optional[str] = None) -> list:
    """The distinct models of the active reviewers (of `review_type`, when given), in file order."""
    return list(dict.fromkeys(r["model"] for r in reviewers["reviewers"]
                              if r.get("active", True) and (review_type is None or review_type in r["type"])))


def models_file(model: str, context_length: int, lmstudio_url: str, temperature: Optional[float] = None,
                sampling: Optional[Mapping] = None) -> dict:
    """Pi's models.json: LM Studio as an OpenAI-compatible endpoint. The key is a placeholder; LM Studio ignores it.
    `temperature` and `sampling` (by request argument name), when given, go in `samplingParams`, which Pi merges into every
    request body of such an endpoint; what is not given is not sent."""
    entry: dict = {"id": model, "contextWindow": context_length}
    params = {**({} if temperature is None else {"temperature": temperature}), **(sampling or {})}
    if params:
        entry["samplingParams"] = params
    return {
        "providers": {
            PROVIDER: {
                "baseUrl": lmstudio_url,
                "api": "openai-completions",
                "apiKey": "lm-studio",
                "models": [entry],
            }
        }
    }


def tool_prefix(server: str) -> str:
    """How Pi starts the name of each tool of `server`: it writes a `-` in a server's name as `_`."""
    return f"mcp__{server.replace('-', '_')}__"


def servers_without_a_tool(servers: Iterable[str], tools: Iterable[str]) -> list:
    """The `servers` none of whose tools is among `tools`, in the order given. A tool is its server's with the longest prefix it
    starts with: `mcp__a__b__ping` is a tool of `a__b`, not of `a`."""
    names = [MCP_SERVER_NAME, *servers]
    owners = {max((name for name in names if tool.startswith(tool_prefix(name))), key=lambda name: len(tool_prefix(name)), default=None)
              for tool in tools}
    return [name for name in names[1:] if name not in owners]


def mcp_servers_problems(servers: object) -> list:
    """What is wrong with the MCP servers a caller adds to a session, `{name: entry}` in the shape of Pi's `mcp.json`; empty when
    they can be written. Pi drops an entry it cannot use without a word, so the usual mistakes are said here, before anything
    starts. It is not all of Pi's rules: `RunResult.servers_not_offered` names a server it dropped for another reason. No line
    repeats a value, since `env`, `headers` and a URL can hold a secret."""
    if not isinstance(servers, Mapping):
        return [f"must be an object that maps a server's name to its entry (got {type(servers).__name__})"]
    problems = []
    seen: dict = {}
    for name, entry in servers.items():
        if not isinstance(name, str) or not _MCP_SERVER_NAME_RULE.fullmatch(name):
            problems.append(f"{name!r} is not a server name: Pi takes letters, digits, '_' and '-'")
            continue
        if name == MCP_SERVER_NAME:
            problems.append(f"{name!r} is the review server's own name: call this one something else")
        other = seen.setdefault(tool_prefix(name), name)
        if other != name:
            problems.append(f"{other!r} and {name!r} are one server to Pi, which reads '-' and '_' as the same: rename one")
        if not isinstance(entry, Mapping):
            problems.append(f"{name!r} must be an object (got {type(entry).__name__})")
            continue
        given = [key for key in ("command", "url") if key in entry]
        if len(given) != 1:
            problems.append(f"{name!r} must have either a command or a url" + (", not both" if given else ""))
        problems += [f"{name!r}: {key} must be a non-empty string" for key in given
                     if not isinstance(entry[key], str) or not entry[key].strip()]
        args = entry.get("args", [])
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            problems.append(f"{name!r}: args must be a list of strings")
        if "type" in entry and entry["type"] not in _MCP_SERVER_TYPES:
            problems.append(f"{name!r}: type must be one of {', '.join(_MCP_SERVER_TYPES)}")
    return problems


def pi_arguments(model: str, prompt: str, mcp_servers: Iterable[str] = ()) -> list:
    """Pi's own arguments for one non-interactive run with a JSON event stream. `mcp_servers` are the names of the servers the
    session has beside the reviewer: Pi offers the model only the tools `--tools` lists."""
    tools = ",".join([*READ_ONLY_TOOLS, *(f"{tool_prefix(name)}*" for name in (MCP_SERVER_NAME, *mcp_servers))])
    return [
        "--mode", "json", "--no-session", "--thinking", "off",
        "--provider", PROVIDER, "--model", model,
        "--tools", tools,
        # Nothing from outside the run shapes it: no AGENTS.md/CLAUDE.md, skills or prompt templates found on disk.
        "--no-context-files", "--no-skills", "--no-prompt-templates",
        "-p", "--", prompt,
    ]


def mcp_file(lmstudio_url: str, mcp_timeout: Optional[float] = None, lmstudio_timeout: Union[float, str, None] = None,
             review_id: str = "", *, machine_url: str = "", mcp_servers: Optional[Mapping] = None) -> dict:
    """Pi's mcp.json, registering the reviewer MCP server: the file `pi mcp add` would write, in the same shape.

    `mcp_servers` are written beside it as the caller gave them, but that an entry with no `exposure` gets `direct`. Pi's own
    default, `codemode`, and `deferred` do not declare a server's tools to the model, which then cannot call them here.

    It is written into the agent scratch folder instead of running `pi mcp add` in the container, so the LM Studio
    URL, which can carry a user name and password, is never on a command line (host `ps`, `docker inspect`, --dry-run).
    The relay's settings hold it for the same reason.
    `lmstudio_url` is where the reviewer sends its requests; in a session that is the relay, so `machine_url` names LM
    Studio itself, for the record of which machine ran the model.

    Two different limits, each left out when None so its own default holds: `mcp_timeout` is Pi's `timeout` for one request
    to this server, which a whole `review` call must fit in while the server sends no progress (Pi's default is 60 seconds);
    `lmstudio_timeout` is the reviewer's limit for one completion request to LM Studio (the reviewer's default is
    `DEFAULT_REQUEST_TIMEOUT_SECONDS`). A session passes its own time limit as the first, so Pi does not give up and call
    again while a review is still running, and as the second only what the host has set for the reviewer.

    The results folder and the review ID are the review tool's own settings: the model that calls it never sees or copies
    either."""
    env = {
        "REVIEWERS_FILE": f"{C_CONFIG}/reviewers.json",
        "CLAUDE_RUNWAY_CODEBASE_REVIEWER_DB": f"{C_DB}/{DB_FILE_NAME}",
        # The summary event of each review. Without this it lands under the container's HOME and is removed with the container.
        "CLAUDE_RUNWAY_METRICS_DB": f"{C_DB}/{METRICS_FILE_NAME}",
        "CLAUDE_RUNWAY_LMSTUDIO_URL": lmstudio_url,
        "REVIEW_OUTPUT_DIR": C_RESULTS,
    }
    if machine_url:
        env[MACHINE_URL_ENV_VAR] = machine_url
    if review_id:
        env["REVIEW_ID"] = review_id
    if lmstudio_timeout is not None:
        env[REQUEST_TIMEOUT_ENV_VAR] = str(lmstudio_timeout)
    server = {
        "command": C_VENV_PYTHON,
        "args": [f"{C_REVIEWER}/mcpservers/codebase_reviewer_mcp_server.py"],
        "env": env,
        "exposure": "direct",
    }
    if mcp_timeout is not None:
        server["timeout"] = mcp_timeout
    others = {name: {"exposure": "direct", **entry} for name, entry in (mcp_servers or {}).items()}
    return {MCP_SERVERS_KEY: {**others, MCP_SERVER_NAME: server}}


def display_url(url: str) -> str:
    """`url` safe to print: a user name and password in it become `***`. Nothing else is changed."""
    parts = urllib.parse.urlsplit(url)
    _userinfo, at, host = parts.netloc.rpartition("@")
    if not at:
        return url
    return urllib.parse.urlunsplit(parts._replace(netloc=f"***@{host}"))


def user_arguments() -> list:
    """`docker run`'s `--user` for this system. On Linux the files a container writes into a mounted folder would be root's
    and could not be removed. Windows has no such ids (and Docker Desktop maps ownership itself)."""
    getuid, getgid = getattr(os, "getuid", None), getattr(os, "getgid", None)
    if getuid is None or getgid is None:
        return []
    return ["--user", f"{getuid()}:{getgid()}"]


def docker_run_command(
    *, docker: str, image: str, name: str, mounts: Mounts, model: str, prompt: str,
    memory: str, cpus: str, pids_limit: int, time_limit_seconds: float, mcp_servers: Iterable[str] = (),
) -> list:
    """The whole `docker run` command line, as a list (never a shell string, so no quoting problem and no injection).

    It carries no LM Studio URL: that is in the files in the config and agent scratch folders."""
    command = [
        # --init: a small init process is PID 1, and it forwards signals and reaps children. Without it the entrypoint,
        # `timeout`, would be PID 1, which the kernel gives no default signal handling.
        docker, "run", "--rm", "--init", "--name", name,
        "--memory", memory, "--cpus", cpus, "--pids-limit", str(pids_limit),
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        # Docker Desktop already knows this name; plain Linux Docker needs to be told.
        "--add-host", "host.docker.internal:host-gateway",
        "--workdir", "/work",
    ]
    command += user_arguments()
    command += [
        "--env", f"PI_CODING_AGENT_DIR={C_AGENT}",
        "--env", "PI_TELEMETRY=0", "--env", "PI_OFFLINE=1", "--env", "PI_SKIP_VERSION_CHECK=1",
        "--env", "HOME=/tmp",
    ]
    # --mount rather than -v: a Windows path (C:\...) contains the colon that -v uses to split its fields.
    for host, inside, writable in mounts.as_list():
        spec = f"type=bind,source={host},target={inside}"
        command += ["--mount", spec if writable else spec + ",readonly"]
    command += ["--entrypoint", C_TIMEOUT, image, f"--kill-after={KILL_AFTER_SECONDS}", str(time_limit_seconds),
                # The relay starts first, in a process of its own, and then becomes Pi.
                C_VENV_PYTHON, f"{C_CONFIG}/{RELAY_SCRIPT}", f"{C_CONFIG}/{RELAY_SETTINGS}",
                "pi", *pi_arguments(model, prompt, mcp_servers)]
    return command


def unsafe_mounts(mounts: Mounts, home: Path, code: Path, database: Path, off_limits: Optional[Path] = None) -> list:
    """Reasons a mount list must not be used; empty when it is fine.

    No mount may overlap `~/.claude`, `~/.pi` or `off_limits` (when there is one): be that folder, a folder above it (which
    contains it) or a folder inside it. Two things may lie strictly inside `off_limits` all the same. The reviewer's own code,
    `libs/` and `mcpservers/` of `code`, read-only, because the MCP server cannot run without them. And `database`, writable, as
    the database mount only: not a folder above it or inside it. All three must be real folders: a symlink in their place (or,
    inside `off_limits`, above the database folder) could point anywhere, and Docker would mount whatever it points to."""
    code = code.resolve()
    root = off_limits.resolve() if off_limits is not None else None
    expected = database.resolve()
    if root is not None:
        spelled = database.absolute()
        # The outermost folder on the way down that IS `off_limits`, however it is spelled. What lies below it is not resolved,
        # so that a link there is seen.
        for folder in (*reversed(spelled.parents), spelled):
            if folder.resolve() == root:
                expected = root / spelled.relative_to(folder)
                break
    forbidden = {"~/.claude": (home / ".claude").resolve(), "~/.pi": (home / ".pi").resolve()}
    if root is not None:
        forbidden = {"the folder a session must not see": root, **forbidden}
    problems = []
    for name, host in (("libs", mounts.libs), ("mcpservers", mounts.mcpservers)):
        if host.is_symlink() or host.resolve() != code / name:
            problems.append(f"{host} is not the reviewer's own {name}/ folder ({code / name})")
    if mounts.db.is_symlink() or mounts.db.resolve() != expected:
        problems.append(f"{mounts.db} is not the session's own database folder ({expected})")
    for host, inside, writable in mounts.as_list():
        resolved = host.resolve()
        excepted = root is not None and root in resolved.parents and (
            (resolved in (code / "libs", code / "mcpservers") and not writable) or (inside == C_DB and resolved == expected))
        for label, path in forbidden.items():
            if excepted and path == root:
                continue
            if resolved == path or path in resolved.parents or resolved in path.parents:
                problems.append(f"{host} overlaps {label} ({path})")
    return problems


# ---------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------


def run_capped(
    command: list, tracker: CapTracker, *, spawn: Callable, kill_container: Callable, stderr_path: Path,
    on_event: Callable[[dict], None] = lambda event: None, clock: Callable[[], float] = time.monotonic,
    stop: Optional[threading.Event] = None, remove_container: Callable[[], Optional[str]] = lambda: None,
) -> RunResult:
    """Starts `command`, reads its JSON stream and stops it when a cap is reached or `stop` is set.

    `spawn(command, stderr_file)` returns an object with `stdout` (a binary stream with `read1`), `wait(timeout)` and `kill()`;
    `kill_container()` stops the container itself (killing the `docker` client alone would leave it running), and
    `remove_container()` removes whatever container is left, returning what is wrong when it cannot tell that none is. All three
    are arguments so a test can fake them. `stop` is how a caller ends a run: no operating system signal is involved, since on
    Windows a killed process runs no cleanup. A `stop` that is already set runs nothing."""
    result = RunResult()
    if stop is not None and stop.is_set():
        result.stopped_by = "stopped"
        return result
    chunks: queue.Queue = queue.Queue()
    with open(stderr_path, "wb") as stderr_file:
        process = spawn(command, stderr_file)
        stopped_by: Optional[str] = None

        def clean_up() -> None:
            """After a run that did not end cleanly. The client goes first, and is waited for, so that one the daemon has not
            been asked by yet never creates the container; then the container; then whatever the client left behind, because
            `docker kill` fails on a container that does not exist yet and does nothing to one that was created and never
            started. What the client asked for before it exited is out of reach here (see `stop_client`)."""
            problems: list = []
            try:
                if not stop_client(process):
                    problems.append(f"the docker client did not exit within {CLIENT_EXIT_SECONDS} s of being killed, so it may "
                                    "still start the container; check `docker ps -a`")
            finally:
                # In a `finally`: a second Ctrl+C that ends the wait must not leave the container running.
                kill_container()
                problems.append(remove_container())
                for problem in problems:
                    if problem:
                        result.container_unconfirmed = True
                    if problem and problem not in result.failures:
                        print(f"warning: {problem}", file=sys.stderr)
                        result.failures.append(problem)

        # Everything from here to the end of the wait is one protected block: the container must stop on EVERY way out, not
        # only when a cap trips (see the `except` below). Starting it straight after `spawn` leaves no gap before it.
        try:

            def read_stdout() -> None:
                # A thread, so the wall clock can fire while Pi is silent: a blocking read on this thread would wait forever.
                try:
                    while True:
                        chunk = process.stdout.read1(65536)
                        if not chunk:
                            break
                        chunks.put(chunk)
                except (OSError, ValueError):
                    pass  # the pipe was closed under us: the container is gone
                chunks.put(None)

            threading.Thread(target=read_stdout, daemon=True).start()

            splitter = LineSplitter()
            ended = False
            while not ended and stopped_by is None:
                if stop is not None and stop.is_set():
                    stopped_by = "stopped"
                    break
                if tracker.out_of_time():
                    stopped_by = "timeout"
                    break
                try:
                    chunk = chunks.get(timeout=max(0.05, min(0.5, tracker.remaining())))
                except queue.Empty:
                    continue
                lines = splitter.flush() if chunk is None else splitter.feed(chunk)
                ended = chunk is None
                for line in lines:
                    event = parse_event(line)
                    if event is None:
                        continue
                    # Count first, then report, so what `on_event` prints (turn 1, turn 2...) already includes this event.
                    stopped_by = tracker.observe(event)
                    on_event(event)
                    if stopped_by:
                        break
            if stopped_by:
                clean_up()
            try:
                exit_code = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                clean_up()
                exit_code = process.wait(timeout=30)
            if stopped_by is None:
                result.exit_code = exit_code
                if not tracker.settled or exit_code != 0:
                    # The stream ended without a clean finish. A `docker` client that was killed or crashed ends its output
                    # while the container goes on running with no caps, so make sure it is gone (nothing to do if it is).
                    clean_up()
        except BaseException:
            # An exception (Ctrl+C, a failed log write) while reading or waiting: without this the container would run on
            # uncapped while the caller deletes the folders it has mounted.
            clean_up()
            raise

    # A settle that says `aborted` is not a finished run, whatever the container's exit code was: it must not read as a pass.
    # Nor is a settle followed by a failing container (Pi settles before it shuts its MCP server down, so an OOM kill or a
    # crash during that shutdown still ends nonzero): only a settle and a clean container exit count as completed. A stream
    # that ends without a settle is an error even when the container exits 0, since Pi never said it had finished. An exit
    # with the `timeout` command's code is the backstop in the container ending a run that outlived its limit. A Pi that
    # ignores the backstop's first signal is killed KILL_AFTER_SECONDS later, and the exit is then 137, which stays `error`
    # on purpose: an out-of-memory kill gives 137 too. The time cap kept here is due BACKSTOP_MARGIN_SECONDS before the
    # backstop, so while this process is running its cap is what should end a run that is out of time.
    result.stopped_by = stopped_by or (
        "timeout" if result.exit_code == TIMEOUT_EXIT_CODE
        else "aborted" if tracker.aborted
        else "completed" if tracker.settled and result.exit_code == 0
        else "error"
    )
    result.turns, result.tool_calls = tracker.turns, tracker.tool_calls
    result.review_calls, result.review_errors = tracker.review_calls, tracker.review_errors
    result.call_errors = list(tracker.call_errors)
    result.elapsed_seconds = round(tracker.elapsed(), 1)
    result.final_text, result.review_text = tracker.final_text, tracker.review_text
    try:
        result.stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    except OSError:
        pass
    return result


def own_process_group() -> dict:
    """`subprocess` arguments that keep a child out of the terminal's process group, so that a Ctrl+C there reaches only this
    process. On Windows a process in a new group has Ctrl+C turned off."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _docker(docker: str, *args: str) -> Optional[subprocess.CompletedProcess]:
    """`docker <args>`, or None when it could not run or did not answer in time. A docker daemon that does not answer must
    not hang the caller on its way out. It runs in its own process group: these are the cleanup commands, and a second Ctrl+C
    must not end the `docker kill` that is removing a container."""
    try:
        return subprocess.run([docker, *args], capture_output=True, check=False, timeout=DOCKER_COMMAND_TIMEOUT_SECONDS,
                              **own_process_group())
    except (OSError, subprocess.TimeoutExpired):
        return None


def stop_client(process) -> bool:
    """Kills the `docker` client `process` (an object with `kill()` and `wait(timeout)`) and waits until it has exited; False
    when it has not within CLIENT_EXIT_SECONDS. Do it BEFORE removing the client's container: `kill()` returns while the
    client may still be alive, and a live one can still ask the daemon to create or start the container after a removal has
    looked and found nothing. What it asked for before it exited the daemon still carries out: a create sent just before the
    kill can leave a container that is never started, which can appear after a removal has looked."""
    with contextlib.suppress(OSError):
        process.kill()
    try:
        process.wait(timeout=CLIENT_EXIT_SECONDS)
    except subprocess.TimeoutExpired:
        return False
    return True


def kill_container(docker: str, name: str) -> None:
    if _docker(docker, "kill", name) is None:
        print(f"warning: docker kill {name} did not run or did not answer in {DOCKER_COMMAND_TIMEOUT_SECONDS} s", file=sys.stderr)


def remove_container(docker: str, name: str, *, sleep: Callable[[float], None] = time.sleep) -> Optional[str]:
    """Removes the container `name`, running or only created, and checks that it is gone. Returns None when it is, else what to
    tell the user. `--rm` removes a container that ran and ended by itself, and may still be doing so when this is called, hence
    the retries."""
    for attempt in range(REMOVE_ATTEMPTS):
        _docker(docker, "rm", "--force", name)
        listed = _docker(docker, "ps", "--all", "--quiet", "--filter", f"name={name}")
        if listed is not None and listed.returncode == 0 and not listed.stdout.strip():
            return None
        if attempt + 1 < REMOVE_ATTEMPTS:
            sleep(REMOVE_PAUSE_SECONDS)
    return f"could not confirm that the container {name} is gone; check `docker ps -a`"


class LaunchError(SessionError):
    """`docker` could not be started at all (not installed, not on PATH): nothing ran, so it is a usage error, not a failed run."""


def _spawn(command: list, stderr_file, **popen_arguments) -> subprocess.Popen:
    try:
        return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr_file, stdin=subprocess.DEVNULL,
                                **popen_arguments)
    except OSError as exc:
        raise LaunchError(f"could not start {command[0]!r}: {exc}") from exc


def spawn_isolated(command: list, stderr_file) -> subprocess.Popen:
    """`run_session`'s `spawn` for a caller that ends sessions with its `stop` signal and handles Ctrl+C itself.

    The `docker` client otherwise shares the terminal's process group, gets the Ctrl+C too and exits at once (code 130),
    often before the session loop has seen `stop`: the session then ends as an `error` and reads as failed rather than
    stopped (seen live on macOS in 2 of 5 tries). Not needed by a caller whose Ctrl+C is an
    exception in the one thread that is running: `run_capped`'s cleanup kills the client itself."""
    return _spawn(command, stderr_file, **own_process_group())


def copy_prompt_files(reviewers: dict, config_dir: Path, off_limits: Optional[Path] = None,
                      prompt_folders: Sequence[Path] = ()) -> dict:
    """The reviewers file the container gets: `reviewers`, with each `promptFile` copied under `config_dir` and renamed to
    match. Raises SessionError for one that must not be copied (see `prompt_file_problem`) or cannot be.

    The checks are made here, where the copy is, whatever the caller checked before."""
    try:
        container_lacks(reviewers.get("reviewers"), reviewers.get("rubric"), "the session's reviewers")
    except ValueError as exc:
        raise SessionError(str(exc)) from exc
    copied = copy.deepcopy(reviewers)
    entries = copied.get("reviewers")
    for number, reviewer in enumerate(entries if isinstance(entries, list) else []):
        if not isinstance(reviewer, dict) or "promptFile" not in reviewer:
            continue
        source = Path(os.path.expanduser(str(reviewer["promptFile"])))
        if not source.is_absolute():
            raise SessionError(f"promptFile {str(source)!r} is relative: a session needs an absolute path")
        problem = prompt_file_problem(source, Path.home(), off_limits, prompt_folders)
        if problem:
            raise SessionError(f"promptFile {source} {problem}")
        name = f"prompts/{number}.md"  # relative: the server resolves it against the reviewers file's own folder
        target = config_dir / name
        target.parent.mkdir(exist_ok=True)
        try:
            target.write_bytes(source.read_bytes())
        except OSError as exc:
            raise SessionError(f"cannot copy promptFile {source}: {exc}") from exc
        reviewer["promptFile"] = name
    return copied


def _copy_input(source: Path, kind: str, folder: Path, name: str, check: Callable[[str], object]) -> None:
    """Copies the session's `kind` file `source` to `folder/name` and checks the COPY, which is what the container is
    given, with the review tool's own reader `check`. Raises SessionError.

    A copy, because the source may sit in a folder no mount may reach, and because the container then gets this one file and
    nothing beside it."""
    # libs/ is on sys.path since this module was imported; imported here to keep this module's own imports light.
    from reasoning_reviewer_lib import ReviewError
    from reviewer_files_lib import MAX_FINDINGS_FILE_BYTES
    if not source.is_file():
        raise SessionError(f"{kind} file {source} is not a file")
    folder.mkdir(exist_ok=True)
    target = folder / name
    try:
        with open(source, "rb") as handle:
            target.write_bytes(handle.read(MAX_FINDINGS_FILE_BYTES + 1))  # one byte over: the reader refuses it as too long
        check(str(target))
    except OSError as exc:
        raise SessionError(f"cannot read the {kind} file {source}: {exc}") from exc
    except ReviewError as exc:
        # The reader names the copy; the user knows the file by its own path.
        raise SessionError(str(exc).replace(repr(str(target)), repr(str(source))).replace(str(target), str(source))) from exc


def copy_findings_file(source: Path, review_type: str, folder: Path) -> None:
    """The findings file, as `folder/findings.json`. The reader refuses any key it does not know, so a file that is not a
    findings file never gets in, and it never repeats a value from the file."""
    from reviewer_files_lib import read_findings_file
    _copy_input(source, "findings", folder, "findings.json", lambda path: read_findings_file(path, review_type))


def copy_context_file(source: Path, folder: Path) -> None:
    """The context file, as `folder/context.json`. A file holding a key or a kind of value a context file does not have is refused, so
    another file never gets in. Its content is checked against the change by the review tool."""
    from reviewer_context_lib import check_shape, read_context_file
    _copy_input(source, "context", folder, "context.json", lambda path: check_shape(*read_context_file(path)))


def copy_understanding_file(source: Path, folder: Path) -> None:
    """The understanding file, as `folder/understanding.json`."""
    from reviewer_files_lib import read_understanding_file
    _copy_input(source, "understanding", folder, "understanding.json", read_understanding_file)


def prepare_scratch(scratch: Path, spec: "SessionSpec") -> Mounts:
    """Fills `scratch` with everything the container reads or writes for one session of `spec`, and returns the mounts.

    Two mounts are not in `scratch`: the repository and the reviewer's code, both as the caller gave them. Nor is the database
    folder, which is only named here: `ensure_db` creates the database, just before a container starts."""
    config, agent, results = scratch / "config", scratch / "agent", scratch / "results"
    for directory in (config, agent, results):
        directory.mkdir()
    in_container = copy_prompt_files(spec.reviewers, config, spec.off_limits, spec.prompt_folders)
    try:
        # The server's own validator, on the file as it will see it, so a problem is found before a container starts.
        check = validate_reviewers(in_container, base_dir=config, path="the session's reviewers").stuck_check
    except ConfigError as exc:
        raise SessionError(str(exc)) from exc
    if not has_active(in_container, spec.review_type):
        raise SessionError(f"the session's reviewers have no active {spec.review_type} reviewer")
    (config / "reviewers.json").write_text(json.dumps(in_container, indent=2), encoding="utf-8")
    # Pi and the reviewer are pointed at the relay, and the relay at LM Studio.
    (config / RELAY_SCRIPT).write_bytes(Path(relay.__file__).read_bytes())
    watched = {"everyChars": check.every_chars, "repeatedShare": check.repeated_share, "maxRetry": check.max_retry,
               "repeatPenalty": check.repeat_penalty}
    (config / RELAY_SETTINGS).write_text(json.dumps(
        {"upstream": spec.lmstudio_url, "port": relay.DEFAULT_PORT, "record": f"{C_RESULTS}/{RELAY_RECORD}",
         "stuckCheck": watched}, indent=2),
        encoding="utf-8")
    relayed = relay.relay_url(spec.lmstudio_url)
    (agent / "models.json").write_text(
        json.dumps(models_file(spec.model, spec.context_length, relay.relay_url(spec.lmstudio_url, caller=True), spec.caller_temperature,
                               spec.caller_sampling), indent=2),
        encoding="utf-8")
    # As written on the host, so the review tool reads it in the container as it would outside.
    request_timeout = (spec.lmstudio_timeout if spec.lmstudio_timeout is not None
                       else os.environ.get(REQUEST_TIMEOUT_ENV_VAR, "").strip() or None)
    (agent / "mcp.json").write_text(
        json.dumps(mcp_file(relayed, spec.timeout if spec.mcp_timeout is None else spec.mcp_timeout, request_timeout, spec.review_id,
                            machine_url=spec.lmstudio_url, mcp_servers=spec.mcp_servers), indent=2),
        encoding="utf-8")
    findings = None
    if spec.findings_file is not None or spec.context_file is not None or spec.understanding_file is not None:
        findings = scratch / "findings"
        findings.mkdir()
    if findings is not None and spec.findings_file is not None:
        copy_findings_file(Path(spec.findings_file), spec.review_type, findings)
    if findings is not None and spec.context_file is not None:
        copy_context_file(Path(spec.context_file), findings)
    if findings is not None and spec.understanding_file is not None:
        copy_understanding_file(Path(spec.understanding_file), findings)
    return Mounts(spec.code / "libs", spec.code / "mcpservers", spec.repo, config, agent, results, spec.database, findings)


# Held while the database is created, so a second session of this process cannot start its container on a half-made file.
_DB_LOCK = threading.Lock()


def ensure_db(folder: Path) -> Path:
    """Creates the reviewer's database in `folder` when it is missing, and otherwise leaves it completely alone. Returns its path.

    It has to exist before a container starts: containers creating it together lost records. An existing file is NOT opened, because a container of another
    session may be writing it: host writes during a run lost records and damaged the database there, and closing a host
    connection to a WAL database can checkpoint it, unaware of locks held inside Docker's virtual machine (not tested, so
    not risked). `connect` creates the schema and adds no record."""
    path = folder / DB_FILE_NAME
    with _DB_LOCK:
        if not path.exists():
            from reviewer_db_lib import connect  # libs/ is on sys.path since this module was imported
            try:
                connect(path).close()
            except (OSError, sqlite3.Error) as exc:
                raise SessionError(f"cannot create the database {path}: {exc}") from exc
    return path


def read_results(folder: Path) -> tuple:
    """`(results, problems)`: the review tool's results files in `folder`, as parsed JSON, and what could not be read.

    The folder is one the container can write, so only a regular file is read: a link left in it must not make the host read
    some other file into the summary."""
    results: list = []
    problems: list = []
    for path in sorted(folder.glob("*.json")):  # the tool's temporary files end in .tmp
        if path.is_symlink() or not path.is_file():
            problems.append(f"results file {path.name} is not a regular file, so it was not read")
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            problems.append(f"results file {path.name} cannot be read ({type(exc).__name__}: {exc})")
            continue
        if isinstance(data, dict):
            results.append(data)
        else:
            problems.append(f"results file {path.name} is not a JSON object")
    return results, problems


def read_record(folder: Path) -> tuple:
    """`(text, problem)`: the relay's record in `folder`; the text is None when there is none or it cannot be read. The
    container can write the folder, so only a regular file is read, as in `read_results`."""
    path = folder / RELAY_RECORD
    if not path.exists() and not path.is_symlink():
        return None, None  # the container did not get as far as starting the relay
    if path.is_symlink() or not path.is_file():
        return None, f"the relay's record {RELAY_RECORD} is not a regular file, so it was not read"
    try:
        return path.read_text(encoding="utf-8", errors="replace"), None
    except OSError as exc:
        return None, f"the relay's record cannot be read ({type(exc).__name__}: {exc})"


def relay_could_not_record(stderr_path: Path) -> bool:
    """True when the relay said it could not write its record (a full disk), so the record is missing lines."""
    try:
        return relay.RECORD_FAILED in stderr_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def session_failures(tracker: CapTracker, results: list, review_type: str) -> list:
    """Why a run Pi finished is still not a passing session, beyond the calls `tracker.call_errors` already names."""
    failures = []
    if not tracker.good_calls and not tracker.call_errors:
        failures.append("no review call with this session's arguments ran and succeeded (a call Pi refuses before running "
                        "it does not count)")
    types = [str(r.get("type")) for r in results]
    if review_type not in types:
        failures.append(f"no results file of the {review_type} review came back")
    others = sorted({t for t in types if t != review_type})
    if others:
        failures.append(f"a results file of another review type came back: {', '.join(others)}")
    return failures


# ---------------------------------------------------------------------------
# One session
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class SessionSpec:
    """Everything one session needs. Whoever makes it has chosen the reviewers and loaded what must be loaded: the session
    runs one review of `review_type` on `repo`, in one container. Every field is given by name, so a field added in the
    middle never shifts the meaning of an argument written by position."""

    model: str  # Pi's calling model, as LM Studio lists it
    reviewers: dict  # the reviewers file's content (`rubric` and `reviewers`); a promptFile in it is an absolute host path
    lmstudio_url: str  # LM Studio as the CONTAINER sees it (see `container_url`)
    repo: Path  # the repository to review, mounted read-only
    base_ref: str  # the review is of `base_ref...head_ref`; `repo` has `head_ref` checked out
    head_ref: str
    code: Path  # the folder that holds the reviewer's own `libs/` and `mcpservers/`
    database: Path  # the folder of the reviewer's database, which the container writes
    image: str
    name_prefix: str  # the start of the container's name, so that a caller can tell its own containers from others
    off_limits: Optional[Path] = None  # a folder no mount may reach, apart from `code` and `database`
    prompt_folders: tuple = ()  # the folders inside `off_limits` a reviewer's `promptFile` may come from
    review_type: str = STAGE_REASONING
    findings_file: Optional[Path] = None  # required for a verifier or classifier session, refused for one from the diff
    context_file: Optional[Path] = None  # what the change is for (`context_file` of the review tool)
    understanding_file: Optional[Path] = None  # a saved understanding; refused for an understand session, which makes one
    review_id: str = ""  # groups the run records of one review; stored by the review tool itself
    context_length: int = DEFAULT_CONTEXT_LENGTH  # Pi's own model entry; the reviewers carry theirs
    caller_temperature: Optional[float] = None  # Pi's own model entry too; None sends no temperature
    caller_sampling: Optional[Mapping] = None  # Pi's own model entry too, by request argument name; what is not set is not sent
    mcp_servers: Mapping = field(default_factory=dict)  # more servers for the calling model: `{name: entry}` as Pi's `mcp.json` has them
    prompt: Optional[str] = None  # None is `default_prompt` for the type and the files given; the call check applies to any prompt
    max_turns: int = DEFAULT_MAX_TURNS
    # The whole session's limit in seconds. Not given, it is the reviewer's request timeout as the host has it.
    timeout: float = field(default_factory=lambda: read_request_timeout(os.environ))
    mcp_timeout: Optional[int] = None  # None is `timeout`
    lmstudio_timeout: Optional[int] = None  # None passes the host's `REQUEST_TIMEOUT_ENV_VAR` on, when it is set
    keep_events: bool = False  # put Pi's events in the result (`RunResult.events`)
    docker: str = "docker"
    memory: str = "4g"
    cpus: str = "2"
    pids_limit: int = 256


@dataclass
class PreparedSession:
    name: str  # the container's
    command: list
    mounts: Mounts
    scratch: Path
    expected: ExpectedCall


def check_spec(spec: SessionSpec) -> None:
    if spec.review_type not in ROLES:
        raise SessionError(f"unknown review type {spec.review_type!r}; the types are {', '.join(ROLES)}")
    if spec.review_type in FROM_THE_DIFF and spec.findings_file is not None:
        raise SessionError(f"session type {spec.review_type} takes no findings file: the review starts from the diff")
    if spec.understanding_file is not None and spec.review_type not in TAKES_UNDERSTANDING:
        raise SessionError(f"session type {spec.review_type} takes no understanding file: it is the stage that makes one")
    if spec.review_type not in FROM_THE_DIFF and spec.findings_file is None:
        raise SessionError(f"a {spec.review_type} session needs a findings file: without one the review tool runs the earlier "
                           "stages too, and a session runs one reviewer")
    if spec.max_turns < 1 or spec.timeout <= 0:
        raise SessionError("max_turns must be 1 or more, and timeout above 0")
    if any(value is not None and value < 1 for value in (spec.mcp_timeout, spec.lmstudio_timeout)):
        raise SessionError("mcp_timeout and lmstudio_timeout must each be 1 or more")
    servers = mcp_servers_problems(spec.mcp_servers)
    if servers:
        raise SessionError("\n".join(f"mcp_servers: {problem}" for problem in servers))
    try:
        read_settings({"REVIEW_ID": spec.review_id})  # the server's own rule for a review ID
        if spec.lmstudio_timeout is None:
            read_request_timeout(os.environ)  # found here, and not by the review tool after a container has started
    except ConfigError as exc:
        raise SessionError(str(exc)) from exc


@contextlib.contextmanager
def prepared_session(spec: SessionSpec):
    """Builds one session's files and `docker run` command and removes the files again on the way out. Nothing is started and
    the database is not touched. Raises SessionError."""
    check_spec(spec)
    # Here and not in `check_spec`, which a caller may ask before it has made the repository. Docker takes no relative path.
    if not (spec.repo.is_absolute() and spec.repo.is_dir()):
        raise SessionError(f"repo must be the absolute path of a folder that is there (got {str(spec.repo)!r})")
    for name in ("code", "database"):
        if not getattr(spec, name).is_absolute():
            raise SessionError(f"{name} must be an absolute path (got {str(getattr(spec, name))!r})")
    scratch = Path(tempfile.mkdtemp(prefix=f"{spec.name_prefix}-"))
    try:
        mounts = prepare_scratch(scratch, spec)
        problems = unsafe_mounts(mounts, Path.home(), spec.code, spec.database, spec.off_limits)
        if problems:
            raise SessionError("refusing to start, a mount would expose the host:\n  " + "\n  ".join(problems))
        findings = C_FINDINGS_FILE if spec.findings_file is not None else None
        context = C_CONTEXT_FILE if spec.context_file is not None else None
        understanding = C_UNDERSTANDING_FILE if spec.understanding_file is not None else None
        template = spec.prompt or default_prompt(spec.review_type, context=context is not None,
                                                 understanding=understanding is not None)
        prompt = fill_prompt(template, spec.base_ref, spec.head_ref, findings, context, understanding)
        # The random part: one caller may start several sessions in the same second, from the same process.
        name = f"{spec.name_prefix}-{os.getpid()}-{int(time.time())}-{uuid.uuid4().hex[:8]}"
        command = docker_run_command(
            docker=spec.docker, image=spec.image, name=name, mounts=mounts, model=spec.model, prompt=prompt,
            memory=spec.memory, cpus=spec.cpus, pids_limit=spec.pids_limit,
            time_limit_seconds=spec.timeout + BACKSTOP_MARGIN_SECONDS, mcp_servers=spec.mcp_servers)
        expected = ExpectedCall(spec.review_type, spec.base_ref, spec.head_ref, findings, context_file=context,
                                understanding_file=understanding)
        yield PreparedSession(name, command, mounts, scratch, expected)
    finally:
        shutil.rmtree(scratch)


def run_session(spec: SessionSpec, *, stop: Optional[threading.Event] = None,
                on_event: Callable[[dict, CapTracker], None] = lambda event, tracker: None,
                spawn: Optional[Callable] = None) -> RunResult:
    """Runs one session and returns how it went, with the review tool's results. Setting `stop` ends it and removes its
    container. Raises SessionError when it could not be set up; nothing ran then. The run's record is in the database
    (it is not read here: reading while a container writes has not been tested)."""
    with prepared_session(spec) as session:
        ensure_db(session.mounts.db)
        tracker = CapTracker(spec.max_turns, spec.timeout, expected=session.expected)
        keeper = EventKeeper() if spec.keep_events else None

        def seen(event: dict) -> None:
            if keeper is not None:
                keeper.add(event)
            on_event(event, tracker)

        result = run_capped(
            session.command, tracker, spawn=spawn or _spawn, stop=stop,
            kill_container=lambda: kill_container(spec.docker, session.name),
            remove_container=lambda: remove_container(spec.docker, session.name),
            stderr_path=session.scratch / STDERR_NAME, on_event=seen)
        if keeper is not None:
            result.events = keeper.kept()
        result.review_type, result.review_id = spec.review_type, spec.review_id
        # Read before the scratch folder goes.
        result.ended_at = round(time.time(), 3)
        result.results, unreadable = read_results(session.mounts.results)
        result.failures += unreadable
        result.record, problem = read_record(session.mounts.results)
        if relay_could_not_record(session.scratch / STDERR_NAME):
            problem = f"{relay.RECORD_FAILED}, so its counts are not used"
        if problem:
            result.stderr_tail.append(problem)  # not a failure of the review: only the record of it is missing
        elif result.record is not None:
            result.relay_counts = relay.reviewer_counts(result.record)
        if spec.mcp_servers:
            tools = relay.caller_tools(result.record) if result.record is not None and not problem else None
            result.servers_not_offered = None if tools is None else servers_without_a_tool(spec.mcp_servers, tools)
        if result.stopped_by == "completed":
            result.failures += session_failures(tracker, result.results, spec.review_type)
        return result

