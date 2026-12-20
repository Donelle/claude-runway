"""
The tool executor of the `codebase-reviewer` server, and the in-process repo tools it runs.

Why it exists. The local models that review a change see only the diff, so when they need more of the repository they have
to guess. This module is the one place that reads it for them. Everything that needs a lookup goes through the same
executor: the reviewers' native tool calls (`reviewer_native_tools_lib`) today, and an MCP client later.

**Programming-language agnostic, by rule.** The tool facilitates a review that the MODELS do, so nothing here interprets
code as any particular language: no keyword or builtin lists, no notion of what a definition, a call or a function looks
like, no indentation rules, no test-file naming conventions. It finds text and returns it; what the text means is for the
model to work out. (An earlier version of this issue's work recognised definitions by `def`/`class`/`function`/`fn`/`func`
and silently found nothing in C, C++, Java or C#; that was removed. See the branch `archive/596-context-gatherer`.)

The contract, which every caller relies on:

  * `ToolExecutor(repo_root, head, base=None).run(name, args) -> ToolResult`: a tool name and its arguments in; result text out, with
    whether it was cut (`truncated`) and whether it failed (`error`). **It never raises.** An unknown tool, bad arguments,
    a path outside the repo, a path git does not track, a file that is not at the head, a bad regex, a git timeout: each
    comes back as `ToolResult(error=True)` text a model or a log can read.
  * **Read-only, always.** Only `git show`, `git grep`, `git ls-tree` and `git ls-files` run. Nothing is written.
  * **Two pinned commits.** Every tool reads the files as they are at `head`, never the working tree, so a run that takes
    minutes sees the same code even when a branch moves or a file is edited, and an untracked file (a `.env`, a scratch
    file) cannot be reached at all. With `base` (the merge base the change was cut from), a tool call with
    `version: before` reads the same way at `base`: the code as it was before the change, including a file the change
    deleted. The default is `after`, the head, and a result for `before` says so on its first line.
  * **Tracked files only, anywhere in the repo.** This is a different reader from `verifier_reviewer_lib.git_file_reader`,
    which reads only the change's own files and stays that way: grounding must refuse a finding whose quote is in a file the
    change did not touch.
  * **A cut or a failure is never silent.** A result that was shortened says where, in its text, and sets `truncated`; a
    line that was clipped says how much; a failure is an error result, never an empty answer.

The tools: `read_file(path, start_line, end_line, version)` and `grep(pattern, path_glob, version)` (a Perl-compatible regular expression,
matched by `git grep -P`, so the same for every language).

**Which regex syntax `grep` takes, and why it is Perl's.** `git grep -E` uses the platform's POSIX regex library: glibc
accepts `\\b`, `\\w` and `\\s`, while macOS's reads them as plain letters, so the same pattern found a definition on Linux and
said "no matches" on macOS. A wrong "no matches" tells a verifier a symbol is absent, so the rule is that a pattern that
would not be read as meant is an error, never an empty answer:

  * `-P` (PCRE2) reads those shorthands the same wherever git has it. Only when git says it was built without it
    (`USE_LIBPCRE` in its error, for a fixed pattern too: git repeats a bad pattern in its error, so those words alone may
    be the model's own) does the executor use `-E`, and then it REFUSES a pattern with a shorthand (a backslash before a
    letter, a digit, a backquote or a quote) instead of rewriting it: a wrong rewrite would be the same silent miss.
  * `\\<` and `\\>` are refused in both: PCRE reads them as a literal `<` and `>`.
  * `{,n}` is refused in both: not every regex library reads it as a repeat, and one that does not looks for the text.
  * A backspace character is refused: it is what a single-backslash `\\b` in a JSON request decodes to.

One limit: whether `\\w`, `\\b`, `\\d` and `\\s` count a character outside ASCII depends on the locale of the process that
runs git.

Standard library only, apart from `ReviewError` from the reasoning stage.
"""

import posixpath
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from reasoning_reviewer_lib import ReviewError

GIT_TIMEOUT_SECONDS = 10
# A tool's result text is cut to this many characters, with `truncated` set.
MAX_TOOL_RESULT_CHARS = 8000
# `read_file` returns at most this many lines per call; ask again with a later `start_line` for the rest.
MAX_READ_LINES = 400
# A file bigger than this is not read (a generated bundle or a dataset is no help to a reviewer).
MAX_FILE_BYTES = 2_000_000
# `grep` returns at most this many matching lines, each cut to MAX_LINE_CHARS.
GREP_MAX_LINES = 50
MAX_LINE_CHARS = 300
MAX_GREP_PATTERN_CHARS = 500
MAX_GLOB_CHARS = 200
# `grep` reads at most this much git output; it shows far less (GREP_MAX_LINES lines).
MAX_GREP_OUTPUT_BYTES = 400_000

TOOL_NAMES = ("read_file", "grep")

# The `version` argument of both tools: the code as the change left it (the head, the default) or as it was before it
# (the merge base of the change's range).
VERSIONS = ("before", "after")

_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:")
# A backslash and what it escapes. Matched left to right in pairs, so in `\\s` (a literal backslash, then `s`) the pair is
# the two backslashes and the `s` is not read as escaped.
_ESCAPE = re.compile(r"\\(.)")
# git's own words when it was built without PCRE2. The part that names the build flag, so a translated message still matches.
_NO_PCRE = b"USE_LIBPCRE"
# A repeat count with no lower bound, `{,3}`. Only that whole shape: `[({,]` is an ordinary set of characters.
_NO_LOWER_BOUND = re.compile(r"\{ *, *\d+ *\}")


@dataclass(frozen=True)
class _Limited:
    """A git command's output read up to a limit: the exit code, what was read, its first stderr bytes, and whether the
    command was stopped because it had more."""

    returncode: int
    stdout: bytes
    stderr: bytes
    over: bool


@dataclass(frozen=True)
class ToolResult:
    """What a tool call returned: the text, whether it was cut to fit, and whether it is an error message."""

    text: str
    truncated: bool = False
    error: bool = False


class LookupFailed(Exception):
    """A lookup at the head could not give an answer: git is missing, it ran out of time, or it returned an error. Not the
    same as 'no match' (which is an answer). `ToolExecutor.run` turns it into an error result."""


_LINE_CUT = re.compile(r" \.\.\.\[line cut: \d+ more characters\]")


def clip_line(line: str) -> str:
    """`line` as shown to a model: at most MAX_LINE_CHARS characters, and when it was longer the cut is SAID, in the line
    itself, with how much was left out. A line clipped without a word would show a model shortened code (a condition, an
    argument list) as if it were whole."""
    if len(line) <= MAX_LINE_CHARS:
        return line
    return f"{line[:MAX_LINE_CHARS]} ...[line cut: {len(line) - MAX_LINE_CHARS} more characters]"


def has_line_cut(text: str) -> bool:
    """Whether `text` holds a line `clip_line` shortened. A tool result with one is `truncated`."""
    return bool(_LINE_CUT.search(text))


def _numbered(lines: list, first: int, marked: Optional[range] = None) -> str:
    """`lines` as `<number> <mark> <code>`, numbered from `first`: the format a reviewer already reads in a diff chunk and
    a verifier in its code window. `>` marks the lines in `marked`. A line longer than MAX_LINE_CHARS is clipped
    visibly (`clip_line`)."""
    out = []
    for offset, line in enumerate(lines):
        number = first + offset
        mark = ">" if marked is not None and number in marked else " "
        out.append(f"{number:>5} {mark} {clip_line(line)}")
    return "\n".join(out)


def _cut(text: str, limit: int) -> "tuple[str, bool]":
    """`text` cut to at most `limit` characters at a line boundary; `(text, whether it was cut)`."""
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    newline = cut.rfind("\n")
    return (cut[:newline] if newline > 0 else cut), True


def _usable_ref(name: str, ref: str) -> None:
    """Raises `ReviewError` for a commit that git would read as an option, or that cannot be a commit id."""
    # A ref that starts with `-` would be read by git as an option, and whitespace or NUL is never in a commit id.
    if not ref or ref.startswith("-") or any(c.isspace() or c == "\0" for c in ref):
        raise ReviewError(f"{name} {ref!r} is not a usable git ref")


class ToolExecutor:
    """Runs the repo tools at pinned commits: `head` (the code as the change left it) and, when given, `base` (the code as
    it was before it). Build one per review run; it keeps each commit's file list and the files it has read, so a file asked
    for several times costs one `git show`."""

    def __init__(self, repo_root: "str | Path", head: str, base: Optional[str] = None):
        _usable_ref("head", head)
        if base is not None:
            _usable_ref("base", base)
        self.root = Path(repo_root)
        self.head = head
        self.base = base
        # Per commit: the files of its tree, and the files read from it. Kept apart, because a path is a different file at each.
        self._tracked: dict = {}
        self._files: dict = {}
        # Cleared the first time git says it has no PCRE2; how git was built does not change during a run.
        self._pcre = True
        self._tools: dict = {
            "read_file": self._tool_read_file,
            "grep": self._tool_grep,
        }

    # -- the one entry point --------------------------------------------------------------------------------------

    def run(self, name: object, args: object = None) -> ToolResult:
        """Runs tool `name` with `args` (a dict of its arguments). Never raises."""
        try:
            tool: Optional[Callable[..., ToolResult]] = self._tools.get(name) if isinstance(name, str) else None
            if tool is None:
                return _error(f"unknown tool {name!r}; the tools are: {', '.join(TOOL_NAMES)}")
            if args is None:
                args = {}
            if not isinstance(args, dict):
                return _error(f"the arguments of {name} must be an object of named values (got {type(args).__name__})")
            return tool(args)
        except Exception as exc:  # the contract: a model or a loop gets text, never a traceback
            return _error(f"{name if isinstance(name, str) else 'the tool'} failed: {type(exc).__name__}: {exc}")

    # -- git, read-only ---------------------------------------------------------------------------------------------

    def _git(self, args: list) -> Optional["subprocess.CompletedProcess[bytes]"]:
        """The result of a git command in the repo, or None when git is missing or too slow."""
        try:
            return subprocess.run(
                # quotePath off: otherwise git prints a non-ASCII path as `"\303\274.py"` and a lookup would miss the file.
                ["git", "-c", "core.quotePath=false", "-C", str(self.root), *args],
                capture_output=True, timeout=GIT_TIMEOUT_SECONDS, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    def _git_limited(self, args: list, max_bytes: int) -> Optional["_Limited"]:
        """Like `_git`, but never holds more than `max_bytes` of the command's output: it reads that much, then stops the
        command (`over` says it did). For `git grep` of a pattern that matches everywhere, where the whole output of a big
        repo would otherwise be read into memory before any cap applied. None when git is missing or ran out of time."""
        try:
            proc = subprocess.Popen(
                ["git", "-c", "core.quotePath=false", "-C", str(self.root), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        except OSError:
            return None
        timed_out: list = []

        def stop() -> None:
            timed_out.append(True)
            proc.kill()

        timer = threading.Timer(GIT_TIMEOUT_SECONDS, stop)
        timer.start()
        try:
            assert proc.stdout is not None and proc.stderr is not None
            out = proc.stdout.read(max_bytes + 1)
            over = len(out) > max_bytes
            if over:
                proc.kill()
            err = proc.stderr.read(4000)
            proc.wait()
        except (OSError, ValueError):
            proc.kill()
            proc.wait()
            return None
        finally:
            timer.cancel()
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
        if timed_out:
            return None
        if over:
            # Drop the line the limit cut in half, and report success: the output read so far is valid.
            return _Limited(0, out[:max_bytes].rsplit(b"\n", 1)[0], err, True)
        return _Limited(proc.returncode, out, err, False)

    def tracked_paths(self, commit: Optional[str] = None) -> frozenset:
        """Every file in `commit`'s tree (the head by default). Only an ANSWER is cached: git that is missing, too slow or
        failing raises LookupFailed and the next call asks again, instead of an empty list making every file 'not tracked' for the run."""
        commit = commit or self.head
        if commit not in self._tracked:
            done = self._git(["ls-tree", "-r", "-z", "--name-only", commit])
            if done is None:
                raise LookupFailed("the list of files could not be read: git timed out or is not available")
            if done.returncode != 0:
                reason = done.stderr.decode("utf-8", errors="replace").strip().splitlines()
                raise LookupFailed(f"the list of files could not be read: {reason[0][:200] if reason else 'git ls-tree returned an error'}")
            self._tracked[commit] = frozenset(p for p in done.stdout.decode("utf-8", errors="replace").split("\0") if p)
        return self._tracked[commit]

    def _check_path(self, path: object, commit: Optional[str] = None) -> "tuple[str, Optional[str]]":
        """`(clean path, None)` for a file in `commit`'s tree (the head by default), else `("", why not)`. The reasons are
        separate so a loop (or a person reading the log) can tell a typo from a path that is not allowed."""
        commit = commit or self.head
        if not isinstance(path, str) or not path.strip():
            return "", "path must be a non-empty string"
        if "\0" in path:
            return "", "path contains a NUL character"
        if path.startswith("/") or _WINDOWS_DRIVE.match(path):
            return "", f"{path!r} is outside the repository: give a path relative to the repository root"
        clean = posixpath.normpath(path[2:] if path.startswith("./") else path)
        if clean == ".." or clean.startswith("../"):
            return "", f"{path!r} is outside the repository"
        if clean == ".":
            return "", f"{path!r} is the repository root, a directory, not a file"
        try:
            tracked = self.tracked_paths(commit)
        except LookupFailed as exc:
            return "", f"{clean!r} could not be checked: {exc}"  # not 'not a tracked file': nothing is known about it
        if clean in tracked:
            return clean, None
        if any(p.startswith(clean + "/") for p in tracked):
            return "", f"{clean!r} is a directory, not a file"
        if commit != self.head:
            return "", f"{clean!r} is not a file of the version before the change ({commit[:12]}): it was added by the change, or never existed"
        listed = self._git(["--literal-pathspecs", "ls-files", "--error-unmatch", "--", clean])
        if listed is not None and listed.returncode == 0:
            return "", f"{clean!r} is tracked but is not in the commit under review ({self.head[:12]}): it was added or removed since"
        return "", f"{clean!r} is not a tracked file of this repository"

    def _read(self, path: object, commit: Optional[str] = None) -> "tuple[Optional[str], Optional[str]]":
        """`(text, None)` or `(None, why not)`, from `commit` (the head by default). A file that cannot be read is not retried within a run."""
        commit = commit or self.head
        clean, problem = self._check_path(path, commit)
        if problem is not None:
            return None, problem
        key = (commit, clean)
        if key not in self._files:
            # Bounded: git is stopped once it has handed back MAX_FILE_BYTES, so a large tracked dataset or generated
            # artifact is never buffered whole before the size check (`over`) refuses it.
            done = self._git_limited(["show", f"{commit}:{clean}"], MAX_FILE_BYTES)
            if done is None:
                self._files[key] = (None, f"git could not read {clean!r} (git is missing or timed out)")
            elif done.over:
                self._files[key] = (None, f"{clean!r} is larger than {MAX_FILE_BYTES} bytes and is not read")
            elif done.returncode != 0:
                self._files[key] = (None, f"{clean!r} is not readable at the {'head' if commit == self.head else 'earlier'} commit")
            elif b"\0" in done.stdout[:8000]:
                self._files[key] = (None, f"{clean!r} is a binary file")
            else:
                self._files[key] = (done.stdout.decode("utf-8", errors="replace"), None)
        return self._files[key]

    def _git_lacks_pcre(self) -> bool:
        """Whether git refuses `-P` for a pattern that is certainly valid. Asked before giving up on PCRE, because the
        error for a pattern that does not compile repeats the pattern, which may itself hold the words looked for."""
        probe = self._git_limited(["grep", "-q", "-P", "-e", "x", self.head, "--"], 1000)
        return probe is not None and _says_no_pcre(probe)

    # -- the tools ------------------------------------------------------------------------------------------------------

    def _version(self, tool: str, args: dict) -> "tuple[str, str, Optional[str]]":
        """`(commit, stamp, why not)` for the `version` argument of `tool`. `stamp` is the first line a result states its
        version on: empty when the argument was not given, so a call without it reads and answers exactly as it always did."""
        if "version" not in args:
            return self.head, "", None
        version = args["version"]
        if version not in VERSIONS:  # also a value that is not a string: it is never looked up in a dict or sent to git
            return self.head, "", f"{tool}: version must be one of {', '.join(repr(v) for v in VERSIONS)} (got {version!r})"
        if version == "after":
            return self.head, f"[version: after, the code as the change left it ({self.head[:12]})]\n", None
        if self.base is None:
            return self.head, "", f"{tool}: there is no version before the change in this run, so only version 'after' can be read"
        return self.base, f"[version: before, the code as it was before the change ({self.base[:12]})]\n", None

    def _tool_read_file(self, args: dict) -> ToolResult:
        problem = _unexpected(args, "read_file", {"path", "start_line", "end_line", "version"})
        if problem:
            return _error(problem)
        if "path" not in args:
            return _error("read_file needs a 'path'")
        commit, stamp, problem = self._version("read_file", args)
        if problem:
            return _error(problem)
        start = args.get("start_line", 1)
        end = args.get("end_line")
        for label, value in (("start_line", start), ("end_line", end)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                return _error(f"{label} must be a whole number of 1 or more (got {value!r})")
        text, problem = self._read(args["path"], commit)
        if text is None:
            return _error(problem or "the file cannot be read")
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        if not lines:
            return ToolResult(stamp + "(the file is empty)")
        if start > len(lines):
            return _error(f"start_line {start} is past the end of the file, which has {len(lines)} line(s)")
        last = min(end if end is not None else len(lines), len(lines))
        if last < start:
            return _error(f"end_line {end} is before start_line {start}")
        capped = min(last, start + MAX_READ_LINES - 1)
        shown, cut = _cut(_numbered(lines[start - 1 : capped], start), MAX_TOOL_RESULT_CHARS - len(stamp))
        truncated = cut or capped < last or has_line_cut(shown)
        if truncated:
            shown_last = start + shown.count("\n")
            shown += f"\n[cut: showing lines {start}-{shown_last} of {len(lines)}; ask for later lines with start_line]"
        return ToolResult(stamp + shown, truncated=truncated)

    def _tool_grep(self, args: dict) -> ToolResult:
        problem = _unexpected(args, "grep", {"pattern", "path_glob", "version"})
        if problem:
            return _error(problem)
        commit, stamp, problem = self._version("grep", args)
        if problem:
            return _error(problem)
        pattern, glob = args.get("pattern"), args.get("path_glob") or ""
        if not isinstance(pattern, str) or not pattern:
            return _error("grep needs a non-empty 'pattern'")
        if len(pattern) > MAX_GREP_PATTERN_CHARS or "\0" in pattern or "\n" in pattern:
            return _error(f"the pattern must be one line of at most {MAX_GREP_PATTERN_CHARS} characters")
        if not isinstance(glob, str) or len(glob) > MAX_GLOB_CHARS or "\0" in glob:
            return _error("path_glob must be a short string")
        # A glob is a path pattern, nothing else: `:(...)` is git's own pathspec syntax and `..` leaves the repo.
        if glob.startswith((":", "/")) or ".." in glob.split("/") or _WINDOWS_DRIVE.match(glob):
            return _error(f"path_glob {glob!r} must be a plain pattern relative to the repository root, for example 'libs/*.py'")
        problem = _misread_in_any_mode(pattern)
        if problem:
            return _error(problem)
        paths = [f":(glob){glob}"] if glob else []

        def search(mode: str) -> Optional[_Limited]:
            command = ["grep", "-n", "-I", mode, "--no-color", "-e", pattern, commit, "--", *paths]
            return self._git_limited(command, MAX_GREP_OUTPUT_BYTES)

        done = None
        if self._pcre:
            done = search("-P")
            if done is not None and _says_no_pcre(done) and self._git_lacks_pcre():
                self._pcre = False
        if not self._pcre:
            problem = _misread_without_pcre(pattern)
            if problem:
                return _error(problem)
            done = search("-E")
        if done is None:
            return _error("grep timed out or git is not available")
        if done.returncode == 1:
            return ToolResult(stamp + "no matches")
        if done.returncode != 0:
            reason = done.stderr.decode("utf-8", errors="replace").strip().splitlines()
            return _error(f"grep failed: {reason[0][:200] if reason else 'git grep returned an error'}")
        prefix = f"{commit}:"
        lines = [clip_line(raw[len(prefix):] if raw.startswith(prefix) else raw) for raw in done.stdout.decode("utf-8", errors="replace").split("\n") if raw]
        shown = lines[:GREP_MAX_LINES]
        text, cut = _cut("\n".join(shown), MAX_TOOL_RESULT_CHARS - len(stamp))
        # A clipped line counts: the matched text may be in the part that was left out.
        truncated = cut or done.over or len(lines) > len(shown) or has_line_cut(text)
        if truncated:
            counted = f"at least {len(lines)}" if done.over else str(len(lines))
            text += f"\n[cut: {counted} matching line(s), showing the first {text.count(chr(10)) + 1}]"
        return ToolResult(stamp + text, truncated=truncated)


def _error(text: str) -> ToolResult:
    return ToolResult(text, error=True)


def _says_no_pcre(done: _Limited) -> bool:
    return done.returncode not in (0, 1) and _NO_PCRE in done.stderr


def _misread_in_any_mode(pattern: str) -> Optional[str]:
    """Why `pattern` would not be read as meant even by `git grep -P`, or None. Each of these would otherwise come back as
    "no matches" on at least one platform."""
    if "\b" in pattern:
        return (
            "the pattern holds a backspace character, which is what a single backslash before b means inside JSON; "
            "for a word boundary write \\\\b in JSON (two backslashes)"
        )
    if any(escaped in "<>" for escaped in _ESCAPE.findall(pattern)):
        return "grep does not take \\< or \\>: use \\b for a word boundary, or < and > with no backslash for the characters"
    # Escapes are blanked first, so the literal text `\{,3}` is not taken for a repeat count.
    if _NO_LOWER_BOUND.search(_ESCAPE.sub("_", pattern)):
        return "grep does not take {,n}: write {0,n}"
    return None


def _misread_without_pcre(pattern: str) -> Optional[str]:
    """Why `pattern` cannot be run with `git grep -E`, or None. What a backslash before a letter, a digit, a backquote or a
    quote means differs between POSIX regex libraries, and one that does not know it matches the plain character."""
    found = sorted({f"\\{c}" for c in _ESCAPE.findall(pattern) if c.isalnum() or c in "`'"})
    if not found:
        return None
    return (
        f"this git was built without PCRE, so grep cannot use {', '.join(found)}: write an extended regular expression "
        "instead, for example [[:space:]] for a space, [[:alnum:]_] for a word character, [[:digit:]] for a digit"
    )


def _unexpected(args: dict, tool: str, allowed: set) -> Optional[str]:
    extra = sorted(str(k) for k in args if k not in allowed)
    return f"{tool} does not take {', '.join(repr(k) for k in extra)} (it takes: {', '.join(sorted(allowed))})" if extra else None


__all__ = [
    "TOOL_NAMES",
    "VERSIONS",
    "MAX_TOOL_RESULT_CHARS",
    "ToolResult",
    "LookupFailed",
    "ToolExecutor",
    "clip_line",
    "has_line_cut",
]
