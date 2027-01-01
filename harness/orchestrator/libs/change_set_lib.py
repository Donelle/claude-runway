"""The harness's change set: real commits of public repositories, each with the defects a later commit fixed, or none.

Read by the Pi scorer (`harness/pi/score_run.py`), the Pi driver and the orchestrator's config loader, commands, report and judge.

The list is `harness/live-tests/change_set.json`. A CHANGE is one commit, reviewed against its parent. It either introduced
defects, each with the commit that fixed it, that commit's message, what was wrong in one sentence and the lines the fix
changed (numbered as they are in the reviewed commit) or the files it brought back that the change had deleted, or it is CLEAN: no later fix traces back to it. Entries are chosen by
reading the commits. **The list is never mounted in a container**: the Pi driver mounts only `libs/` and `mcpservers/` of this
checkout, so a model that reads every file it can reach still cannot read it. Its claims do reach one kind of session: a full
pipeline config's rubric copies them, and only a classifier session is given the rubric.

THE REPOSITORIES are fetched once from their public address into a cache (`fetch_change`), only the reviewed commit and its
parent, so the fix is not in them; a session's repository is built from the cache with no network. Both name the two commits
the same way for every change (`BASE_REF`, `HEAD_REF`), so nothing a model sees tells one change from another.

WHAT A FINDING FOUND is not decided here. Its lines say where a model looked, not what it claimed: in the spike behind this
list 5 of 8 findings on a fixed line gave another reason than the fix. That is for the judge (`orchestrator_judge.py`) and the
rubric. `defects_at` only says whose fixed lines a finding touches, which lets the judge's report tell "the right line for
another reason" from "somewhere else".

    python harness/orchestrator/libs/change_set_lib.py lines <full clone> <reviewed commit> <fix commit> [path ...]

prints the `lines` of an entry, for adding one. Standard library only, and it imports nothing else from `harness/`.
"""

import argparse
import contextlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

# The two commits of a change, as tags, in every cached repository and every session's.
BASE_REF = "harness/base"
HEAD_REF = "harness/change"
# Where the list lives, on this side of the repository only (see the module docstring).
LIVE_TESTS = Path(__file__).resolve().parents[2] / "live-tests"  # the tests' data, and `logs/`
CHANGE_SET_PATH = LIVE_TESTS / "change_set.json"
# A fetch of two commits; this only ends one that is stuck.
FETCH_TIMEOUT_SECONDS = 180
_GIT_TIMEOUT_SECONDS = 120

_COMMIT = re.compile(r"[0-9a-f]{40}")
_CHANGE_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_LINES = re.compile(r"([1-9]\d*)(?:-([1-9]\d*))?")


class ChangeSetError(ValueError):
    """A change list (or a baselines file's `metadata`) that cannot be used; the message names the key."""


class FetchError(Exception):
    """A change's commits could not be fetched into the cache; the message says why."""


@dataclass(frozen=True)
class Defect:
    id: str
    claim: str  # what was wrong, in one sentence, written from the fix
    fix: str  # the commit that fixed it
    message: str  # that commit's message, without its sign-off lines
    lines: tuple  # (file, first line, last line) of what the fix changed, as in the reviewed commit
    deleted: tuple = ()  # files the change deleted and the fix brought back: they have no lines in the reviewed commit


@dataclass(frozen=True)
class Change:
    change_id: str
    repository: str = ""
    licence: str = ""
    commit: str = ""  # the commit to review; its parent is the base
    defects: tuple = ()
    clean: bool = False  # no known defect, so a finding on it is counted as a false positive


# ---------------------------------------------------------------------------
# the list
# ---------------------------------------------------------------------------


def _string(where: str, data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ChangeSetError(f"{where}: '{key}' must be a non-empty string")
    return value


def _commit(where: str, data: dict, key: str) -> str:
    value = _string(where, data, key)
    if not _COMMIT.fullmatch(value):
        raise ChangeSetError(f"{where}: '{key}' must be a full 40-character commit hash (got {value!r})")
    return value


def _only(where: str, data: object, allowed: tuple) -> dict:
    if not isinstance(data, dict):
        raise ChangeSetError(f"{where} must be an object")
    extra = sorted(set(data) - set(allowed))
    if extra:
        raise ChangeSetError(f"{where}: unknown key(s) {extra} (allowed: {list(allowed)}); a misspelt key would otherwise be ignored")
    return data


def _line_ranges(where: str, data: object) -> tuple:
    """`{"file": ["12", "40-43"]}` as `((file, 12, 12), (file, 40, 43))`."""
    if not isinstance(data, dict) or not data:
        raise ChangeSetError(f"{where}: 'lines' must name at least one file, as {{\"file\": [\"12\", \"40-43\"]}}")
    ranges: list = []
    for file, written in data.items():
        if not file.strip() or not isinstance(written, list) or not written:
            raise ChangeSetError(f"{where}: 'lines' of {file!r} must be a non-empty list, such as [\"12\", \"40-43\"]")
        for text in written:
            match = _LINES.fullmatch(text) if isinstance(text, str) else None
            first, last = (int(match[1]), int(match[2] or match[1])) if match else (1, 0)
            if last < first:
                raise ChangeSetError(f"{where}: 'lines' of {file!r} holds {text!r}, which is not a line (\"12\") or a range (\"40-43\")")
            ranges.append((file, first, last))
    return tuple(ranges)


def _deleted_files(where: str, data: object) -> tuple:
    if not isinstance(data, list) or not data or not all(isinstance(file, str) and file.strip() for file in data):
        raise ChangeSetError(f"{where}: 'deleted' must be a non-empty list of the files the change deleted")
    return tuple(data)


def _defect(where: str, raw: object) -> Defect:
    """A defect says where its fix was: `lines`, `deleted`, or both."""
    data = _only(where, raw, ("id", "claim", "fix", "message", "lines", "deleted"))
    deleted = _deleted_files(where, data["deleted"]) if "deleted" in data else ()
    lines = _line_ranges(where, data.get("lines")) if "lines" in data or not deleted else ()
    return Defect(_string(where, data, "id"), _string(where, data, "claim"), _commit(where, data, "fix"),
                  _string(where, data, "message"), lines, deleted)


def parse_change_set(data: object) -> tuple:
    """The `Change`s of a change list, `{"changes": [...]}`, or of a baselines file's `metadata`, which holds the same thing.
    Raises `ChangeSetError` naming what is wrong.

    Strict on purpose: a typo (a misspelt `claim`, a defect left out) would change what a run is judged against, or which
    changes count as clean, without anything saying so."""
    if not isinstance(data, dict) or not isinstance(data.get("changes"), list) or not data["changes"]:
        raise ChangeSetError("a change list needs 'changes': a non-empty list, one entry per commit to review")
    _only("the change list", data, ("changes",))
    changes: list = []
    seen_changes: set = set()
    seen_ids: set = set()
    for position, raw in enumerate(data["changes"]):
        where = f"changes[{position}]"
        entry = _only(where, raw, ("id", "repository", "licence", "commit", "clean", "defects"))
        change_id = _string(where, entry, "id")
        if not _CHANGE_ID.fullmatch(change_id):  # it names folders, and is part of a review's ID
            raise ChangeSetError(f"{where}: 'id' is {change_id!r}; use lower-case letters, digits and single hyphens")
        if change_id in seen_changes:
            raise ChangeSetError(f"{where}: change {change_id!r} is listed twice")
        seen_changes.add(change_id)
        where = f"changes[{change_id}]"
        repository = _string(where, entry, "repository")
        if not repository.startswith("https://"):  # git also takes local paths and commands (`ext::`) here
            raise ChangeSetError(f"{where}: 'repository' must be an https:// address (got {repository!r})")
        clean = entry.get("clean", False)
        if not isinstance(clean, bool):
            raise ChangeSetError(f"{where}: 'clean' must be true or false")
        if not isinstance(entry.get("defects"), list):
            raise ChangeSetError(f"{where}: 'defects' must be a list (empty for a clean change)")
        defects = tuple(_defect(f"{where}.defects[{number}]", item) for number, item in enumerate(entry["defects"]))
        for defect in defects:
            if defect.id in seen_ids:
                raise ChangeSetError(f"{where}: id {defect.id!r} is used twice (ids are unique across the whole file)")
            seen_ids.add(defect.id)
        if clean and defects:
            raise ChangeSetError(f"{where}: 'clean' is true but it lists defects; a clean change has none")
        if not clean and not defects:
            raise ChangeSetError(f"{where}: lists no defects; if it is a clean change say \"clean\": true, so an empty one is never an accident")
        changes.append(Change(change_id, repository, _string(where, entry, "licence"), _commit(where, entry, "commit"), defects, clean))
    return tuple(changes)


def load_change_set(path: Optional[Path] = None) -> tuple:
    """The `Change`s of the list file (default: `harness/live-tests/change_set.json`), in the file's order. Raises
    `ChangeSetError` naming the file when it cannot be read or is wrong."""
    path = Path(path) if path is not None else CHANGE_SET_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ChangeSetError(f"the change list {path} cannot be read as JSON ({exc})") from exc
    try:
        return parse_change_set(data)
    except ChangeSetError as exc:
        raise ChangeSetError(f"the change list {path}: {exc}") from exc


# ---------------------------------------------------------------------------
# the cached repositories
# ---------------------------------------------------------------------------


def cached_repo(cache: Path, change: Change) -> Path:
    """Where `change`'s repository is kept. The commit is in the name, so an entry that moves to another commit is fetched
    again and an old copy is never read for it."""
    return Path(cache) / f"{change.change_id}-{change.commit[:12]}"


def _git(run: Callable, repo: Path, *args: str, timeout: float = _GIT_TIMEOUT_SECONDS, **more) -> subprocess.CompletedProcess:
    return run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
               timeout=timeout, stdin=subprocess.DEVNULL, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, **more)


def is_cached(cache: Path, change: Change, *, run: Callable = subprocess.run, **more) -> bool:
    """Whether the cache holds `change`: its commit and that commit's parent, under the two refs. Raises what `run` raises
    when git cannot be run. `more` goes to `run`."""
    repo = cached_repo(cache, change)
    if not repo.is_dir():  # `git -C` would fail too, but a folder that is not there needs no process
        return False
    found = _git(run, repo, "rev-parse", "--verify", f"refs/tags/{HEAD_REF}^{{commit}}", **more)
    parent = _git(run, repo, "rev-parse", "--verify", f"refs/tags/{HEAD_REF}^1", **more)
    base = _git(run, repo, "rev-parse", "--verify", f"refs/tags/{BASE_REF}^{{commit}}", **more)
    return (found.returncode == parent.returncode == base.returncode == 0
            and found.stdout.strip() == change.commit and base.stdout.strip() == parent.stdout.strip())


def remove_tree(directory: Path) -> None:
    """Removes a folder with a git repository in it. Git's object files are read-only, which Windows will not delete without a
    chmod. Raises OSError for what still cannot be deleted."""
    def retry(function, path, error):
        if function not in (os.unlink, os.rmdir):
            raise error
        os.chmod(path, stat.S_IWRITE)
        function(path)
    shutil.rmtree(directory, onexc=retry)


def fetch_change(cache: Path, change: Change, *, run: Callable = subprocess.run, **more) -> Path:
    """Fetches `change`'s commit and its parent into the cache and returns the repository. THE FIX IS NOT FETCHED: `--depth=2`
    of the reviewed commit brings nothing that came after it, and `--no-tags` no other ref.

    Built beside its place and renamed into it, so a fetch that was cut off leaves nothing that looks complete. Raises
    `FetchError`."""
    target = cached_repo(cache, change)
    building = target.with_name(f".{target.name}-{uuid.uuid4().hex[:8]}")
    try:
        building.mkdir(parents=True)
        for args in (("init", "-q", "--bare"),
                     ("fetch", "-q", "--no-tags", "--depth=2", change.repository, change.commit),
                     ("update-ref", f"refs/tags/{HEAD_REF}", change.commit),
                     ("update-ref", f"refs/tags/{BASE_REF}", f"{change.commit}^1")):
            done = _git(run, building, *args, timeout=FETCH_TIMEOUT_SECONDS, **more)
            if done.returncode != 0:
                said = (done.stderr or done.stdout or "").strip().splitlines()
                raise FetchError(f"git {args[0]} failed for {change.change_id} ({change.repository} {change.commit[:12]}): "
                                 f"{said[0] if said else 'no message'}")
        if target.exists():  # it is not complete, or it would not be fetched
            remove_tree(target)
        building.rename(target)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FetchError(f"{change.change_id} could not be fetched from {change.repository} ({type(exc).__name__}: {exc})") from exc
    finally:
        with contextlib.suppress(OSError):  # gone after the rename; a leftover must not hide why the fetch failed
            remove_tree(building)
    return target


# ---------------------------------------------------------------------------
# the lines a fix changed
# ---------------------------------------------------------------------------


def _ranges(numbers: Sequence[int]) -> list:
    """`[3, 4, 5, 9]` as `["3-5", "9"]`."""
    runs: list = []
    for number in sorted(set(numbers)):
        if runs and number == runs[-1][1] + 1:
            runs[-1][1] = number
        else:
            runs.append([number, number])
    return [str(first) if first == last else f"{first}-{last}" for first, last in runs]


def fixed_lines(repo: Path, commit: str, fix: str, paths: Sequence[str] = ()) -> dict:
    """`{file: ["12", "40-43"]}`: the lines `fix` removed or replaced, as `commit` (an ancestor of it) has them. `repo` is a
    full clone. `paths` limits it to those files.

    The removed lines are read in the fix's parent and blamed back no further than `commit` (`commit..fix^`): a line git
    stops at `commit` for is in `commit`, under the file name and number it gives. A line written after `commit` is not,
    so it is left out. Raises ValueError when git fails."""
    def git(*args: str) -> str:
        done = _git(subprocess.run, repo, "-c", "core.quotePath=false", *args)
        if done.returncode != 0:
            raise ValueError(f"git {args[0]} failed in {repo}: {done.stderr.strip()}")
        return done.stdout

    commit = git("rev-parse", "--verify", f"{commit}^{{commit}}").strip()
    parent = git("rev-parse", "--verify", f"{fix}^1").strip()
    found: dict = {}
    old_file, in_header = None, False
    for line in git("diff", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames", "--unified=0",
                    "--src-prefix=a/", "--dst-prefix=b/", parent, fix, "--", *paths).splitlines():
        # `--- ` names a file only above its first hunk: below, it is a removed line that starts with `-- `, a comment in SQL.
        if line.startswith("diff --git "):
            old_file, in_header = None, True
        elif line.startswith("@@"):
            in_header = False
        elif in_header and line.startswith("--- "):
            old_file = line[6:].rstrip("\t") if line.startswith("--- a/") else None
        hunk = re.match(r"@@ -(\d+)(?:,(\d+))? \+", line)
        if not hunk or old_file is None:
            continue
        first, count = int(hunk[1]), int(hunk[2] or 1)
        if not count:
            continue  # only adds lines
        if parent == commit:  # the next commit fixed it: the numbers are already the reviewed commit's, and the range is empty
            found.setdefault(old_file, []).extend(range(first, first + count))
            continue
        for row in git("blame", "--porcelain", f"-L{first},+{count}", f"{commit}..{parent}", "--", old_file).split("\n\t"):
            # Each block is "<commit> <line there> <line here> ..." and its headers; the file name is given once per commit.
            for head, number in re.findall(r"^([0-9a-f]{40}) (\d+) \d+", row, re.MULTILINE):
                if head == commit:
                    found.setdefault(old_file, []).append(int(number))
    return {_name_in(git, commit, parent, file): _ranges(numbers) for file, numbers in found.items()}


def _name_in(git: Callable, commit: str, later: str, file: str) -> str:
    """`file` of `later` under the name `commit` has it by, following renames."""
    if git("ls-tree", "--name-only", commit, "--", file).strip():
        return file
    for row in git("diff", "--no-color", "--name-status", "--find-renames", "--diff-filter=R", commit, later).splitlines():
        _status, old, new = row.split("\t")
        if new == file:
            return old
    raise ValueError(f"{file} cannot be found in {commit[:12]}")


def defects_at(change: Change, finding: dict) -> list:
    """The ids of `change`'s defects whose fixed lines `finding` (`file`, `line_start`, `line_end`) touches, or, for a finding
    on a file the change deleted (`deleted`, no lines), those whose fix brought that file back. WHERE only: it does not say the
    finding is about them."""
    file, start = finding.get("file"), finding.get("line_start") or 0
    if finding.get("deleted"):
        return [defect.id for defect in change.defects if file in defect.deleted]
    end = finding.get("line_end") or start
    return [defect.id for defect in change.defects
            if any(file == fixed and start <= last and first <= end for fixed, first, last in defect.lines)] if start > 0 else []


# ---------------------------------------------------------------------------
# the clean changes
# ---------------------------------------------------------------------------


def finding_text(finding) -> str:
    """One finding (anything with `file`, `line_start`, `line_end`, `cls` and `claim`) as one line, to list it."""
    where = " (deleted)" if getattr(finding, "deleted", False) else f":{finding.line_start}-{finding.line_end}"
    return f"{finding.file}{where} [{finding.cls}] {finding.claim[:90]}"


def clean_findings(findings: list, change: Change) -> list:
    """Every finding on a clean change, as a line each; none for any other change. It is counted as a false positive whatever
    line it names. "Clean" means no known defect, so the report lists each one for a person to check."""
    return [finding_text(finding) for finding in findings] if change.clean else []


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Help for adding an entry to the harness's change list.")
    lines = parser.add_subparsers(dest="command", required=True).add_parser(
        "lines", help="the lines a fix changed, numbered as in the reviewed commit")
    lines.add_argument("clone", type=Path, help="a full clone of the repository")
    lines.add_argument("commit", help="the commit to review, which introduced the defect")
    lines.add_argument("fix", help="the later commit that fixed it")
    lines.add_argument("paths", nargs="*", help="only these files (leave out tests and docs)")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(fixed_lines(args.clone, args.commit, args.fix, args.paths), indent=2))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
