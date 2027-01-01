#!/usr/bin/env python3
"""Run Pi (the coding agent) in a throwaway Docker container against the codebase-reviewer's MCP server, with caps.

Why this exists: calling the reviewer's libraries directly never exercises the path an agent takes: finding the `review`
tool over MCP and calling it. This does, with Pi as the agent, and it keeps the whole run in a
container: it never sees `~/.claude` or `~/.pi`, and the only thing of the host checkout it can write is the harness database
folder (`harness/live-tests/logs/db/`, ignored by Git). On the host the driver itself writes a temporary scratch folder that
it deletes, that database when it is missing, and the `--log` file, which is refused under `~/.claude` and `~/.pi` and never
overwrites a file. The session itself, its container and its caps are `libs/pi_session_lib.py`, which knows nothing of the harness;
this is what the harness adds: the change to review, the harness's own folders, its configs, and a command line.

What Pi is asked to review is a change of the harness's change set (`--change`, default `change-02`; see harness/README.md, "The
change set"): a real commit of a public repository, with a known defect or none. The container is given a scratch repository
that holds only that commit and its parent, built from a cache of the fetched commits (`--cache`, default
`harness/live-tests/logs/changes/`; the command line fetches a change that is not there). The commit that fixed the defect is
in neither. This checkout is not mounted (only the reviewer's own `libs/` and `mcpservers/` are, read-only, and the harness
database folder, writable), so neither is the change list, which sits in it under `harness/live-tests/`. The JSON summary names
the change, so `score_run.py` can read it against the list without being told.

One session runs one review of one type (`--type`: understand, reasoning, verifier or classifier) in one container. A verifier
or classifier session starts from a findings file (`--findings-file`). A session can also be given what the change is for
(`--context-file`) and, for a reasoning, verifier or classifier session, a saved understanding (`--understanding-file`; a classifier does not use it). The container gets a
checked copy of each. The driver does that one job:
reading configs for a whole run, choosing reviewers, loading models, combining and scoring belong to whoever calls it. It runs
from the command line, and `run_session(HarnessSpec(...), stop=...)` is the same session as a Python function.

A session passes only when Pi's `review` call that RAN was the one the session is for (type, repository, refs and files)
and the results file of that review came back.

A development tool, not product code (CI does not lint or type-check `harness/`; the logic here is covered by
`tests/test_harness_pi_driver.py`, and the library's by `tests/test_pi_session_lib.py` too, with a fake `docker`, no Docker
needed). See harness/pi/README.md.

    .venv/bin/python harness/pi/pi_driver.py --build --model <lm-studio-id>

Standard library only. Exit code: 0 = Pi finished, its review call was this session's and the results came back; 1 = it finished
without that (no review call ran, every call errored, a call that ran was another review, no results file), Pi aborted, or the
container failed; 2 = a bad argument, a failed preflight, a change that could not be fetched or docker could not be started
(nothing was run); 3 = a cap, the time limit or a stop request stopped the run.
"""

import argparse
import contextlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterator, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
PI_DIR = Path(__file__).resolve().parent

# `libs/` (the session library, the reviewer's config validator, `runway_defaults`) and `harness/live-tests/libs/` (the change
# set) are imported by bare name, as everywhere in this repository. The only harness module used is `change_set_lib`, which
# depends on nothing else there.
for _directory in (REPO_ROOT / "libs", REPO_ROOT / "harness" / "live-tests" / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as changesets  # noqa: E402
# As a module, so that what is the library's is read from the library: a name patched in a test is then the one that is used.
import pi_session_lib as sessions  # noqa: E402
from codebase_reviewer_config_lib import (DEFAULT_REQUEST_TIMEOUT_SECONDS, REQUEST_TIMEOUT_ENV_VAR, ROLES, ConfigError,  # noqa: E402
                                          read_request_timeout, validate_reviewers)
from runway_defaults import STAGE_CLASSIFIER, STAGE_REASONING, STAGE_UNDERSTAND  # noqa: E402

DEFAULT_IMAGE = "claude-runway-pi:dev"
CONTAINER_NAME_PREFIX = "claude-runway-pi"  # how the orchestrator knows a harness container


# The change to review when `--change` is not given: two lines replaced in one file, with a defect that can be judged from the
# diff alone, so a run measures whether the CALLER can drive the review tool, with a result small enough to read by eye. A
# bigger change is one `--change` away.
DEFAULT_CHANGE = "change-02"
# The most one `git` call on the cache or the scratch repository may take. A local fetch of two commits takes well under a
# second, so this only ends a call that is stuck (a lock, a prompt); it is not a tuning knob.
GIT_TIMEOUT_SECONDS = 120


# Folders of a checkout, as path parts. The database folder is the ONE writable thing of the checkout a container may be given.
# It is `db/` and never `logs/` above it: older logs can print the change list's claims.
HARNESS_DB_SUBDIR = ("harness", "live-tests", "logs", "db")
# The fetched commits of the change set, one bare repository each. Never mounted: a session gets a repository built from one.
CHANGE_CACHE = REPO_ROOT / "harness" / "live-tests" / "logs" / "changes"
# The only folders of a checkout a reviewer's `promptFile` may be copied from.
PROMPT_SUBDIRS = (("harness", "live-tests", "prompts"),)


def harness_db_dir(checkout: Path) -> Path:
    return checkout.joinpath(*HARNESS_DB_SUBDIR)


def prompt_folders(checkout: Path) -> tuple:
    return tuple(checkout.joinpath(*parts) for parts in PROMPT_SUBDIRS)


def prompt_file_problem(source: Path) -> Optional[str]:
    """Why a config's `promptFile` must not be copied into the container; None when it may be. In this checkout only the prompt
    folder will do: elsewhere there are old logs and notes on the known defects."""
    return sessions.prompt_file_problem(source, Path.home(), REPO_ROOT, prompt_folders(REPO_ROOT))


def reviewers_file(model: str, context_length: int, load_on_demand: bool) -> dict:
    """A reviewers file with one reasoning reviewer. The model and context are arguments, never constants, so a bigger
    machine changes the command line and nothing else."""
    return {
        # The server refuses a reviewers file without a `rubric` key; an empty one is valid until a classifier is active.
        "rubric": [],
        "reviewers": [
            {
                "name": "general",
                "model": model,
                "prompt": "You review a Python change for real defects: wrong results, crashes on valid input, injection, resource leaks.",
                "active": True,
                "type": [STAGE_REASONING],
                "loadOnDemand": load_on_demand,
                "contextLength": context_length,
            }
        ]
    }


def reviewers_from_config(path: Path, review_type: str = STAGE_REASONING) -> dict:
    """The reviewers file out of a `harness/live-tests/configs/*.json` config, so the models and contexts the harness
    already records are not copied into a second place.

    A live-test config is a reviewers file plus a `stages` key the server would reject, so `stages` is dropped and the rest
    is checked by the server's own validator. A `promptFile` is made an absolute path (it is relative to the config's folder),
    to be copied into the container with the session; `translator` and `definitionFile` name files the driver does not copy, so
    a config that uses one is refused rather than run half-configured. The config needs an active reviewer of `review_type`;
    its other reviewers are passed on as they are (choosing among them is the caller's job). Raises ValueError with the reason."""
    if sessions.is_not_a_regular_file(Path(path)):
        raise ValueError(f"cannot read {path}: it is not a regular file")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("reviewers"), list) or not data["reviewers"]:
        raise ValueError(f"{path} has no 'reviewers' list")
    # The harness fills in its own rubric for a config that has none; the server does not, and refuses a file without the key.
    # An empty one is valid until a classifier reviewer is active (the validator then says so).
    rubric = data.get("rubric", [])
    sessions.container_lacks(data["reviewers"], rubric, str(path))
    folder = Path(path).resolve().parent
    entries = []
    for entry in data["reviewers"]:
        if isinstance(entry, dict):
            entry = dict(entry)
            raw = entry.get("promptFile")
            if isinstance(raw, str) and raw.strip():
                source = Path(os.path.expanduser(raw.strip()))
                source = (source if source.is_absolute() else folder / source).resolve()
                problem = prompt_file_problem(source)
                if problem:
                    raise ValueError(f"{path}: reviewer {entry.get('name')!r}: promptFile {source} {problem}")
                entry["promptFile"] = str(source)
        entries.append(entry)
    reviewers = {"rubric": rubric, "reviewers": entries}
    if "stuckCheck" in data:
        reviewers["stuckCheck"] = data["stuckCheck"]
    try:
        validate_reviewers(reviewers, path=str(path))
    except ConfigError as exc:
        raise ValueError(str(exc)) from exc
    # The review tool refuses a review type with no reviewer for it with a plain "Error:" result, after a container has started.
    if not sessions.has_active(reviewers, review_type):
        raise ValueError(f"{path} has no active {review_type} reviewer: the review tool would refuse a {review_type} review")
    return reviewers


def session_reviewers(reviewers: dict, review_type: str) -> dict:
    """The reviewers file one session of `review_type` is given, from a whole config's (`reviewers_from_config`). A classifier
    session gets it as it is. Any other session gets no rubric and no classifier role: a config's rubric can describe the
    known defects, and only a classifier session may hold them. The review tool refuses an active classifier with no rubric, so
    the role is taken out of every reviewer, and a reviewer left with no role is dropped. The orchestrator makes each session's
    file itself; this is for a session started on its own."""
    if review_type == STAGE_CLASSIFIER:
        return reviewers
    entries = [{**entry, "type": [role for role in entry["type"] if role != STAGE_CLASSIFIER]}
               if isinstance(entry, dict) and isinstance(entry.get("type"), list) else entry
               for entry in reviewers["reviewers"]]
    return {**reviewers, "rubric": [],
            "reviewers": [entry for entry in entries if not (isinstance(entry, dict) and entry.get("type") == [])]}


def unsafe_log(path: Path, home: Path) -> Optional[str]:
    """Why `--log` must not write to `path`, or None when it may.

    The log is written by the driver on the host, so the container's mount checks do not cover it. Pi's own folder
    (`~/.pi`, where its credentials live) and `~/.claude` are never written to, whatever the user typed; the checkout is
    allowed, since a log kept beside the harness is natural. Symlinks and `..` are resolved first."""
    resolved = path.resolve()
    for label, protected in (("~/.claude", (home / ".claude").resolve()), ("~/.pi", (home / ".pi").resolve())):
        if resolved == protected or protected in resolved.parents:
            return f"--log {path} is inside {label} ({protected}), which the driver never writes to"
    return None


# ---------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------


def _remove_tree(directory: Path) -> None:
    """Removes a folder that holds a git repository."""
    changesets.remove_tree(directory)


class ChangeRepoError(sessions.SessionError):
    """The repository of a change could not be built: it is not in the cache, or a `git` failed. Nothing ran, so it
    is a usage error (exit 2), not a failed run."""


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    """`git -C repo ...` with the user's own git configuration left out. Raises ChangeRepoError only when git could not run at all
    (missing, timed out); a nonzero exit is the caller's to read.

    Left out (`GIT_CONFIG_GLOBAL`, `GIT_CONFIG_SYSTEM`) because this builds a repository meant to hold two commits and nothing
    else, and it is read by a container: a global `core.hooksPath` would run a hook on the checkout, `core.autocrlf` would
    rewrite the files the reviewer reads, and `init.templateDir` would add files. `GIT_TERMINAL_PROMPT=0`: never ask a person.

    In its own process group: a terminal's Ctrl+C would otherwise end a `git` that is setting a session up, and the session
    would read as failed rather than stopped. An interrupt of this process still ends it, since `run` kills its child then."""
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull, "GIT_TERMINAL_PROMPT": "0"}
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                              check=False, timeout=GIT_TIMEOUT_SECONDS, env=env, **sessions.own_process_group())
    except (OSError, subprocess.SubprocessError) as exc:
        raise ChangeRepoError(f"could not run git ({type(exc).__name__}: {exc})") from exc


def _first_line(done: subprocess.CompletedProcess) -> str:
    """The first line git said, from stderr (where its errors go), else stdout; a fixed phrase when it said nothing."""
    lines = (done.stderr.strip() or done.stdout.strip()).splitlines()
    return lines[0] if lines else "no message"


def find_change(wanted: str, list_path: Optional[Path] = None) -> changesets.Change:
    """The change list's entry for `wanted` (`change-02`).

    The list is read here, on the host; it is never copied or mounted (see `unsafe_mounts` and `build_change_repo`). Raises
    ValueError naming the known changes for one that is not listed, and `ChangeSetError` (also a ValueError) when the list
    itself cannot be read."""
    changes = changesets.load_change_set(list_path)
    change = next((c for c in changes if c.change_id == wanted), None)
    if change is None:
        raise ValueError(f"unknown change {wanted!r}; the change list has {', '.join(c.change_id for c in changes)}")
    return change


def check_cached(cache: Path, change: changesets.Change) -> None:
    """Raises ChangeRepoError unless the cache holds `change`. A session never fetches: it may start beside others, and the
    network is for the one place that says so (the precheck, or this driver's command line)."""
    try:
        cached = changesets.is_cached(cache, change, run=subprocess.run, **sessions.own_process_group())
    except (OSError, subprocess.SubprocessError) as exc:
        raise ChangeRepoError(f"could not run git ({type(exc).__name__}: {exc})") from exc
    if not cached:
        raise ChangeRepoError(f"{change.change_id} is not in the cache {cache}: run `harness/live-tests/orchestrate.py precheck`, "
                              "which fetches what is missing")


def ensure_cached(cache: Path, change: changesets.Change) -> None:
    """Fetches `change` into the cache when it is not there. Raises ChangeRepoError."""
    try:
        check_cached(cache, change)
    except ChangeRepoError:
        try:
            changesets.fetch_change(cache, change, run=subprocess.run, **sessions.own_process_group())
        except changesets.FetchError as exc:
            raise ChangeRepoError(str(exc)) from exc


def build_change_repo(parent: Path, cache: Path, change: changesets.Change) -> Path:
    """A repository at `parent / "repo"` that holds `change`'s commit and its parent, and nothing else.

    It is fetched from the cache, which has only those two commits, so the commit that fixed the defect cannot reach the folder
    the container is given, and neither can this checkout or the change list. The refs are the same for every change, and no
    remote is recorded, so nothing in it says which change or whose repository it is. The commit is then checked out
    (detached), so the repository is a real checkout: the reviewer reads the repository's own review rules
    (`.github/instructions/`) from the working tree, as it does in any checkout it is pointed at, and Pi's read-only tools see
    the files. Raises ChangeRepoError."""
    check_cached(cache, change)
    repo = parent / "repo"
    repo.mkdir()
    for args in (
        ("init", "-q"),
        # --no-tags: only the two refs named. --update-shallow: the cache holds no history before the parent, and git refuses to
        # fetch from such a repository unless told that this one may end there too.
        ("fetch", "-q", "--no-tags", "--update-shallow", str(changesets.cached_repo(cache, change)),
         *(f"refs/tags/{ref}:refs/tags/{ref}" for ref in (changesets.BASE_REF, changesets.HEAD_REF))),
        ("checkout", "-q", "--detach", f"refs/tags/{changesets.HEAD_REF}"),
    ):
        done = _git(repo, *args)
        if done.returncode != 0:
            raise ChangeRepoError(f"git {args[0]} failed while building the repository of {change.change_id}: {_first_line(done)}")
    (repo / ".git" / "FETCH_HEAD").unlink(missing_ok=True)  # it names the cache's folder, and so the change
    return repo


# ---------------------------------------------------------------------------
# One session
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# One session
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class HarnessSpec(sessions.SessionSpec):
    """A session on a change of the change set: what the library asks for, with the harness's own folders, refs and names filled
    in, and the change in place of a repository, which `run_session` and `prepared_session` build."""

    change: str = DEFAULT_CHANGE
    cache: Optional[Path] = None  # the folder of the fetched changes; None is `CHANGE_CACHE`
    repo: Path = Path()  # built from `change`; whatever is given here is not used
    base_ref: str = changesets.BASE_REF
    head_ref: str = changesets.HEAD_REF
    code: Path = field(default_factory=lambda: REPO_ROOT)
    database: Path = field(default_factory=lambda: harness_db_dir(REPO_ROOT))
    image: str = DEFAULT_IMAGE
    name_prefix: str = CONTAINER_NAME_PREFIX
    # Its logs can print the change list's claims, and the list itself is in it.
    off_limits: Optional[Path] = field(default_factory=lambda: REPO_ROOT)
    prompt_folders: tuple = field(default_factory=lambda: prompt_folders(REPO_ROOT))


@dataclass
class HarnessResult(sessions.RunResult):
    change: str = ""  # the change that was reviewed (`change-02`): what score_run.py reads the answers for


@contextlib.contextmanager
def _with_repository(spec: HarnessSpec) -> Iterator[HarnessSpec]:
    """`spec` with `repo` a repository of its change, which is removed on the way out. Raises SessionError."""
    sessions.check_spec(spec)
    try:
        change = find_change(spec.change)
    except ValueError as exc:
        raise sessions.SessionError(str(exc)) from exc
    cache = Path(spec.cache).expanduser().resolve() if spec.cache else CHANGE_CACHE
    parent = Path(tempfile.mkdtemp(prefix=f"{spec.name_prefix}-"))
    try:
        yield replace(spec, repo=build_change_repo(parent, cache, change))
    finally:
        _remove_tree(parent)


@contextlib.contextmanager
def prepared_session(spec: HarnessSpec) -> Iterator[sessions.PreparedSession]:
    """The library's `prepared_session` on `spec`'s change. Nothing is started and the harness database is not touched."""
    with _with_repository(spec) as ready, sessions.prepared_session(ready) as session:
        yield session


def run_session(spec: HarnessSpec, *, stop: Optional[threading.Event] = None,
                on_event: Callable[[dict, sessions.CapTracker], None] = lambda event, tracker: None,
                spawn: Optional[Callable] = None) -> HarnessResult:
    """The library's `run_session` on `spec`'s change. Raises SessionError when it could not be set up; nothing ran then."""
    with _with_repository(spec) as ready:
        result = sessions.run_session(ready, stop=stop, on_event=on_event, spawn=spawn)
    return HarnessResult(**vars(result), change=spec.change)


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


def model_known(base_url: str, model: str) -> Optional[bool]:
    """True/False when LM Studio lists/does not list `model`; None when it cannot be asked.

    LM Studio's own REST API is served at the server root, not under the OpenAI-compatible `/v1` (`rest_root` drops it)."""
    from lmstudio_model_loader_lib import rest_root  # libs/ is on sys.path since this module was imported
    try:
        with urllib.request.urlopen(f"{rest_root(base_url)}/api/v0/models", timeout=10) as response:
            return model in {m["id"] for m in json.load(response)["data"]}
    except (OSError, ValueError, KeyError):
        return None


def host_model_check(host_url: str, model: str) -> Optional[str]:
    """A problem with `model` on the host's LM Studio, or None. Not being able to ask is not a problem: it only warns."""
    known = model_known(host_url, model)
    if known is False:
        return f"LM Studio at {sessions.display_url(host_url)} does not list a model named {model!r} (`lms ls` shows the ids)"
    if known is None:
        print(f"warning: could not ask LM Studio at {sessions.display_url(host_url)} whether {model!r} exists; going on", file=sys.stderr)
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Pi in a throwaway container against the codebase-reviewer, with caps.")
    p.add_argument("--model", required=True, help="the model Pi calls the reviewer with, as LM Studio lists it (`lms ls`)")
    p.add_argument("--type", choices=ROLES, default=STAGE_REASONING, help="the review the session runs (default reasoning). Every type "
                   "but reasoning needs a --config with an active reviewer of the type; verifier and classifier also need "
                   "--findings-file")
    p.add_argument("--findings-file", type=Path, metavar="PATH", help="the findings file a verifier or classifier session starts "
                   "from (libs/reviewer_files_lib.py has the format). It is checked, and the container gets a read-only copy")
    p.add_argument("--context-file", type=Path, metavar="PATH", help="a file saying what the change is for "
                   "(libs/reviewer_context_lib.py has the format); the container gets a read-only copy")
    p.add_argument("--understanding-file", type=Path, metavar="PATH", help="a saved understanding (the `understanding` section of a "
                   "results file) for a reasoning, verifier or classifier session; the container gets a read-only copy")
    p.add_argument("--review-id", default="", help="an ID stored in the run's record, to group the sessions of one review")
    p.add_argument("--config", type=Path, help="a harness/live-tests/configs/*.json file: its reviewers (and rubric) become the reviewer's "
                   "REVIEWERS_FILE, so models and contexts are read from where the harness records them. Instead of --reviewer-model")
    p.add_argument("--reviewer-model", help="the model behind the one reviewer built from the arguments; default: the same as --model")
    p.add_argument("--context-length", type=int, default=sessions.DEFAULT_CONTEXT_LENGTH,
                   help=f"context tokens: Pi's model entry, and the reviewer built from the arguments (default {sessions.DEFAULT_CONTEXT_LENGTH}); "
                   "match what LM Studio loaded. A --config carries its own reviewer contexts")
    p.add_argument("--load-on-demand", action="store_true",
                   help="the reviewer built from the arguments may ask LM Studio to load its model (default: it must already be loaded)")
    p.add_argument("--change", default=DEFAULT_CHANGE,
                   help="the change the reviewer is asked to review, named as in harness/live-tests/change_set.json "
                   f"(default {DEFAULT_CHANGE}: two lines replaced, with a defect that can be judged from the diff)")
    p.add_argument("--cache", type=Path, metavar="PATH",
                   help="the folder of the fetched changes (default: harness/live-tests/logs/changes). A change that is not there is "
                   "fetched into it from its public repository. The container sees a scratch repository built from it, not the folder")
    p.add_argument("--prompt", help="what Pi is asked; {repo} is replaced by the repository's path in the container, "
                   "{base} and {head} by the two tags it holds (the change's parent and the change), {findings}, {context} and "
                   "{understanding} by those files' paths (nothing when not given). The review call is checked against the session "
                   "whatever the prompt says")
    p.add_argument("--host-lmstudio-url", help="LM Studio as this machine sees it, for the preflight check "
                   "(default: CLAUDE_RUNWAY_LMSTUDIO_URL, else LM Studio's own default)")
    p.add_argument("--lmstudio-url", help="LM Studio as the container sees it "
                   f"(default: the host URL with localhost swapped for {sessions.CONTAINER_HOST_ALIAS}, port and path kept)")
    p.add_argument("--max-turns", type=int, default=sessions.DEFAULT_MAX_TURNS)
    p.add_argument("--max-tool-calls", type=int, default=sessions.DEFAULT_MAX_TOOL_CALLS)
    p.add_argument("--timeout", type=int, help="wall-clock seconds for the whole run "
                   f"(default: {REQUEST_TIMEOUT_ENV_VAR}, else {DEFAULT_REQUEST_TIMEOUT_SECONDS})")
    p.add_argument("--mcp-timeout", type=int, help="seconds Pi waits for one request to the reviewer server, so for a whole "
                   "`review` call (default: --timeout, so Pi does not give up and call again while a review is running)")
    p.add_argument("--lmstudio-timeout", type=int, help="seconds the reviewer waits for one completion request to LM Studio "
                   f"(default: {REQUEST_TIMEOUT_ENV_VAR}, else {DEFAULT_REQUEST_TIMEOUT_SECONDS})")
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--build", action="store_true", help="build the image from harness/pi/Dockerfile first")
    p.add_argument("--docker", default="docker", help="the docker executable")
    p.add_argument("--memory", default="4g")
    p.add_argument("--cpus", default="2")
    p.add_argument("--pids-limit", type=int, default=256)
    p.add_argument("--log", type=Path, help="write every event Pi emitted to this new file (JSON lines); an existing file, "
                   "or one under ~/.claude or ~/.pi, is refused")
    p.add_argument("--dry-run", action="store_true", help="print the docker command and exit; nothing is built or run")
    p.add_argument("--no-preflight", action="store_true", help="skip asking the host's LM Studio whether the model exists")
    return p


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    if min(args.max_turns, args.max_tool_calls) < 1 or (args.timeout is not None and args.timeout < 1):
        print("error: --max-turns, --max-tool-calls and --timeout must each be 1 or more", file=sys.stderr)
        return 2
    if args.timeout is None:
        try:
            args.timeout = read_request_timeout(os.environ)
        except ConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if any(value is not None and value < 1 for value in (args.mcp_timeout, args.lmstudio_timeout)):
        print("error: --mcp-timeout and --lmstudio-timeout must each be 1 or more", file=sys.stderr)
        return 2
    if args.log:
        problem = unsafe_log(args.log, Path.home())
        if problem:
            print(f"error: {problem}", file=sys.stderr)
            return 2
    if args.config and (args.reviewer_model or args.load_on_demand):
        print("error: --config carries its own reviewers; do not combine it with --reviewer-model or --load-on-demand", file=sys.stderr)
        return 2
    if args.type in sessions.FROM_THE_DIFF and args.findings_file:
        print(f"error: --findings-file is for --type verifier or classifier: type {args.type} starts from the diff", file=sys.stderr)
        return 2
    if args.type not in sessions.FROM_THE_DIFF and not (args.findings_file and args.config):
        print(f"error: --type {args.type} needs --findings-file (the findings it works on) and --config (its reviewer; the one "
              "built from the arguments is a reasoning reviewer)", file=sys.stderr)
        return 2
    if args.type == STAGE_UNDERSTAND and not args.config:
        print("error: --type understand needs --config (its reviewer; the one built from the arguments is a reasoning reviewer)",
              file=sys.stderr)
        return 2
    if args.config:
        try:
            reviewers = session_reviewers(reviewers_from_config(args.config, args.type), args.type)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        reviewers = reviewers_file(args.reviewer_model or args.model, args.context_length, args.load_on_demand)
    from runway_defaults import LMSTUDIO_URL  # libs/ is on sys.path since this module was imported
    host_url = args.host_lmstudio_url or LMSTUDIO_URL
    try:
        lmstudio_in_container = args.lmstudio_url or sessions.container_url(host_url)
    except ValueError as exc:  # a port that is not a number
        print(f"error: LM Studio URL: {exc}", file=sys.stderr)
        return 2
    # The change is settled before anything slow (the model preflight, `--build`): one that is unknown or cannot be fetched is
    # said in the first seconds and not after an image build.
    cache = args.cache.expanduser().resolve() if args.cache else CHANGE_CACHE
    try:
        ensure_cached(cache, find_change(args.change))
    except (ValueError, ChangeRepoError) as exc:  # an unknown change, an unreadable list (ChangeSetError), a failed fetch
        print(f"error: {exc}", file=sys.stderr)
        return 2
    spec = HarnessSpec(
        model=args.model, reviewers=reviewers, lmstudio_url=lmstudio_in_container, review_type=args.type, change=args.change,
        cache=cache, findings_file=args.findings_file.expanduser() if args.findings_file else None, review_id=args.review_id,
        context_file=args.context_file.expanduser() if args.context_file else None,
        understanding_file=args.understanding_file.expanduser() if args.understanding_file else None,
        context_length=args.context_length, prompt=args.prompt, max_turns=args.max_turns, max_tool_calls=args.max_tool_calls,
        timeout=args.timeout, mcp_timeout=args.mcp_timeout, lmstudio_timeout=args.lmstudio_timeout, image=args.image,
        docker=args.docker, memory=args.memory, cpus=args.cpus, pids_limit=args.pids_limit)
    # The rest of the session's settings and its findings file, also before anything slow.
    try:
        sessions.check_spec(spec)
        with tempfile.TemporaryDirectory(prefix="claude-runway-pi-") as tmp:
            if spec.findings_file is not None:
                sessions.copy_findings_file(spec.findings_file, spec.review_type, Path(tmp) / "findings")
            if spec.context_file is not None:
                sessions.copy_context_file(spec.context_file, Path(tmp) / "findings")
            if spec.understanding_file is not None:
                sessions.copy_understanding_file(spec.understanding_file, Path(tmp) / "findings")
    except sessions.SessionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not args.no_preflight and not args.dry_run:
        for model in dict.fromkeys([args.model, *sessions.models_in(reviewers, args.type)]):
            problem = host_model_check(host_url, model)
            if problem:
                print(f"error: {problem}", file=sys.stderr)
                return 2

    if args.build and not args.dry_run:
        try:
            build = subprocess.run([args.docker, "build", "-t", args.image, str(PI_DIR)])
        except OSError as exc:
            print(f"error: could not start {args.docker!r}: {exc}", file=sys.stderr)
            return 2
        if build.returncode != 0:
            print("error: docker build failed", file=sys.stderr)
            return 2

    if args.dry_run:
        try:
            with prepared_session(spec) as session:
                print(shlex.join(session.command))
        except sessions.SessionError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"LM Studio as the container sees it (in the config folder's {sessions.RELAY_SETTINGS}; Pi and the reviewer are pointed "
              "at the relay): "
              f"{sessions.display_url(lmstudio_in_container)}", file=sys.stderr)
        return 0

    try:
        # "x", not "w": a mistyped path must not truncate a file that is already there.
        log_file = open(args.log, "x", encoding="utf-8") if args.log else None
    except FileExistsError:
        print(f"error: --log {args.log} already exists; the driver does not overwrite a file. Choose a new name.", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: cannot write --log {args.log}: {exc}", file=sys.stderr)
        return 2

    def on_event(event: dict, tracker: sessions.CapTracker) -> None:
        if log_file:
            log_file.write(json.dumps(event) + "\n")
        kind = event.get("type")
        if kind == "turn_start":
            print(f"[{tracker.elapsed():5.1f}s] turn {tracker.turns_started}", file=sys.stderr)
        elif kind == "tool_execution_start":
            print(f"[{tracker.elapsed():5.1f}s]   tool {event.get('toolName')}", file=sys.stderr)

    try:
        result = run_session(spec, on_event=on_event)
    except sessions.SessionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if log_file and log_file.tell() == 0:
            # Nothing ran, so the log this run made is empty: left behind, it would get the same command refused next time.
            log_file.close()
            args.log.unlink(missing_ok=True)
        return 2
    finally:
        if log_file:
            log_file.close()
    printed = {"change": result.change, **asdict(result)}  # first, so a person reading it sees what was reviewed
    printed.pop("record")  # every prompt and reply of the session: too long to print, and `relay_counts` sums it up
    print(json.dumps(printed, indent=2))
    return result.exit_status()


if __name__ == "__main__":
    sys.exit(main())
