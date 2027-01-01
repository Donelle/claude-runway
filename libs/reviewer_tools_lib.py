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
  * **Read-only, always.** Only `git show`, `git grep`, `git ls-tree`, `git ls-files`, `git diff`, `git blame`, `git log` and
    `git rev-parse` run. Nothing is written.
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
matched by `git grep -P`, so the same for every language), and four that do the mechanical part of understanding a change, for
models too small to plan several lookups themselves:

  * `list_changes()`: every changed file, and with it the mentions of each deleted or renamed one. That second part is the
    "automatic lookup": it happens inside the model's own `list_changes` call, never before a model has made one.
  * `compare(path, start_line, end_line)`: the old and the new version of a file or range, labelled BEFORE and AFTER.
  * `find_mentions(text)`: every line holding exactly that text, before and after, with true totals.
  * `history(path, start_line, end_line)`: the commits that last touched those lines, as of the base commit. It asks git to
    start at the base, so a commit that is not an ancestor of it (the change's own, above all) can never appear.

These four compare two versions, so in a run with no `base` each is an error that says so.

**Which regex syntax `grep` takes, and why it is Perl's.** `git grep -E` uses the platform's POSIX regex library: glibc
accepts `\\b`, `\\w` and `\\s`, while macOS's reads them as plain letters, so the same pattern found a definition on Linux and
said "no matches" on macOS. A wrong "no matches" tells a verifier a symbol is absent, so the rule is that a pattern that
would not be read as meant is an error, never an empty answer:

  * `-P` (PCRE2) reads those shorthands the same wherever git has it. Only when git says it was built without it
    (`USE_LIBPCRE` in its error, and the same for a probe pattern that is certainly valid: git repeats a bad pattern in its
    error, so those words alone may be the model's own) does the executor use `-E`, and then it REFUSES a pattern with a
    shorthand (a backslash before a letter, a digit, a backquote or a quote) instead of rewriting it: a wrong rewrite would
    be the same silent miss. Such a git still runs a `-P` pattern that holds no regex character, as plain text, so the probe
    must hold one.
  * `\\<` and `\\>` are refused in both: PCRE reads them as a literal `<` and `>`.
  * `{,n}` is refused in both: not every regex library reads it as a repeat, and one that does not looks for the text.
  * A backspace character is refused: it is what a single-backslash `\\b` in a JSON request decodes to.
  * A `$` that something must follow, or a `^` that text comes before, is refused: it means the end or the start of a line,
    so the pattern can never match, and the model meant the character (`\\$`, `\\^`).
  * `$` matches at the end of a CRLF line too. git hands over a line without its `\\n` only, so for a pattern with a `$` anchor,
    `-P` is told that `\\r\\n` ends a line (a lone `\\r` then ends one as well), and `-E`, which cannot be told, is given
    `\\r?$` for each `$` anchor.

One limit: whether `\\w`, `\\b`, `\\d` and `\\s` count a character outside ASCII depends on the locale of the process that
runs git.

Standard library only, apart from `ReviewError` from the reasoning stage.
"""

import os
import posixpath
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Container, Optional, Sequence

from reasoning_reviewer_lib import ReviewError
from runway_defaults import (
    REVIEWER_BAD_ARGUMENTS,
    REVIEWER_COMPARE,
    REVIEWER_FIND_MENTIONS,
    REVIEWER_GREP,
    REVIEWER_HISTORY,
    REVIEWER_LIST_CHANGES,
    REVIEWER_READ_FILE,
    REVIEWER_TOOL_DEFINITIONS,
)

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

# `find_mentions` shows at most this many lines of each version; its totals always count every one.
MENTION_MAX_LINES = 50
# A longer line holding the text is shown as this many characters around it.
MENTION_LINE_CHARS = 160
# The per-file counts `find_mentions` works its totals out from: small (one short line a file), so the limit is only a backstop.
MAX_COUNT_OUTPUT_BYTES = 5_000_000
# What `list_changes` may spend on the mentions of deleted and renamed files: characters of its result, names looked up (and as
# many again without their extension), and seconds after which no further lookup is started. A change set can delete hundreds of files.
AUTO_MENTION_CHARS = MAX_TOOL_RESULT_CHARS // 2
AUTO_MENTION_NAMES = 60
AUTO_MENTION_SECONDS = 10
# `history` shows at most this many commits, each message cut to MAX_MESSAGE_CHARS.
HISTORY_MAX_COMMITS = 20
MAX_MESSAGE_CHARS = 1000
# At most this many files that git treats as binary are searched again for their lines (their paths go on the command line).
_MARKED_FILES = 100
# Kept free in a result for the lines that say what was cut.
_NOTE_ROOM = 300
# The same for one name's lines, which may be one of several in a result.
_MENTION_NOTE_ROOM = 120
# The least `list_changes` gives the lines of one name.
_MIN_MENTION_ROOM = 700

# The tools `ToolExecutor.run` runs, as `runway_defaults` defines them.
TOOL_NAMES = tuple(REVIEWER_TOOL_DEFINITIONS)

# The `version` argument of `read_file` and `grep`: the code as the change left it (the head, the default) or as it was before it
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

# Finding a `$` or `^` that can never match (`_misplaced_anchor`). The pattern is first reduced: what takes one character
# without being that character (a class, `.`, `\w`) becomes _ANY_CHAR, and an escape that may take none (`\b`, `\A`) or that
# is not worth reading (`\x41`) becomes _UNREAD, which neither check counts as text.
_ANY_CHAR = "\x01"
_UNREAD = "\x02"
# A character class, escapes already reduced: `[^x]`, `[$]`, `[]$]`, `[[:digit:]$]`.
_CLASS = re.compile(r"\[\^?\]?(?:\[:\^?[a-z]+:\]|[^\]])*\]")
# What opens a group: `(?:`, `(?=`, `(?<name>`, `(?i:`, `(*atomic:`. Its punctuation is not text in front of a `^`.
_GROUP_OPENER = re.compile(r"\(\?(?:[=!>|]|<[=!]|P?<\w+>|'\w+'|[a-zA-Z^-]*:)|\(\*[A-Za-z_]*:")
# What cannot be judged is left out, and the rest of the pattern is still checked. `\Q` to `\E` (or to the end) is text as it
# stands; a comment is nothing; inside a group that must NOT match, never matching is what lets the rest match; and from a
# flag that has spaces and comments ignored, what is next to what cannot be told.
_QUOTE_OR_ESCAPE = re.compile(r"\\Q(.*?)(?:\\E|\Z)|\\(.)")
_COMMENT = re.compile(r"\(\?#[^)]*\)")
_NEGATIVE_OPENER = re.compile(r"\(\?<?!|\(\*n(?:la|lb|egative_[a-z]+):")
_FREE_SPACING = re.compile(r"\(\?[a-zA-Z^-]*x")
# A `$` with something after it that must take a character: text, any one character, a group of nothing but text (`$(HOME)`),
# or a `{` that is not a repeat count (`${HOME}`). Not when `?`, `*` or `{` may make it take none.
_TEXT_AFTER_END = re.compile(
    r"\$(?:"
    r"[^\\^$.|?*+()\[{\x02](?![?*{])"
    r"|\.(?![?*{])"
    r"|\([^\\^$.|?*+()\[\]{}\x01\x02]+\)(?![?*{])"
    r"|(?!\{ *(?:\d+ *(?:, *\d* *)?|, *\d+ *)\})\{(?![?*{])"
    r")"
)
_TEXT_BEFORE_START = re.compile(r"[^\\^$.|?*+()\[\]{}\x01\x02]\^")

# grep reads a line without its `\n`, so a line of a CRLF file ends in `\r` and a plain `$` would not match there. Put in front
# of a `-P` pattern, this makes `\r\n` end a line too. Only for a pattern with a `$` anchor, not a `$` that is text (`\$`,
# `[$]`): it also makes a lone `\r` a line end, which `.` then does not match, and a git built without PCRE would no longer run
# a plain word as plain text.
_ANY_LINE_END = "(*ANYCRLF)"
# What `git grep -E` is given has no such switch, so its `$` is rewritten: an escape and a bracket expression are matched
# first so that a `$` inside them is left alone (a backslash inside brackets is an ordinary character there).
_ERE_TOKEN = re.compile(r"\\.|\[\^?\]?(?:\[[:.=].*?[:.=]\]|[^\]])*\]|\$")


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
    """What a tool call returned: the text, whether it was cut to fit, whether it is an error message, whether anything was looked
    up, and, for a call refused because of how it was written, why (`refused_for`), so a caller never reads the text to find out."""

    text: str
    truncated: bool = False
    error: bool = False
    ran: bool = True  # False when nothing was looked up: no tool of that name (a user's own tool), or a call refused for its form
    refused_for: str = ""  # REVIEWER_BAD_ARGUMENTS for a call whose arguments were refused before anything was read, else ""


def _one_line(path: str) -> str:
    """`path` as shown to a model: as it is, or quoted with its line break written out, so one file never looks like two lines."""
    return repr(path) if "\n" in path or "\r" in path else path


@dataclass(frozen=True)
class ChangedFile:
    """One file of the change set. `old_path` is empty for an added file and `new_path` for a deleted one; the line counts are
    None for a file git treats as binary."""

    status: str  # added, deleted, renamed or edited
    old_path: str
    new_path: str
    added: Optional[int] = None
    removed: Optional[int] = None

    @property
    def label(self) -> str:
        return f"{_one_line(self.old_path)} -> {_one_line(self.new_path)}" if self.status == "renamed" else _one_line(self.new_path or self.old_path)


@dataclass(frozen=True)
class _Hunk:
    """One changed block: `old_count` lines from `old_start` became `new_count` lines from `new_start`. For an empty side the
    start is the line the block sits in front of."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int


@dataclass(frozen=True)
class _Mentions:
    """How many lines hold `text`: path -> count in each version. `over` says git had more files than were read. With `without`,
    the lines hold `text` as a whole word and none of those texts."""

    text: str
    before: dict
    after: dict
    over: bool = False
    without: tuple = ()

    @property
    def label(self) -> str:
        return repr(self.text) + (" (without the extension)" if self.without else "")

    @property
    def totals(self) -> str:
        least = "at least " if self.over else ""
        return (
            f"{least}{sum(self.before.values())} line(s) in {len(self.before)} file(s) before the change, "
            f"{least}{sum(self.after.values())} line(s) in {len(self.after)} file(s) after it"
        )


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


def _numbered(lines: list, first: int, marked: "Optional[Container[int]]" = None) -> str:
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


def _git_env() -> dict:
    """The environment git runs in: this process's, without the variable that overrides the `-U0` of a diff."""
    return {name: value for name, value in os.environ.items() if name != "GIT_DIFF_OPTS"}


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
            REVIEWER_READ_FILE: self._tool_read_file,
            REVIEWER_GREP: self._tool_grep,
            REVIEWER_LIST_CHANGES: self._tool_list_changes,
            REVIEWER_COMPARE: self._tool_compare,
            REVIEWER_FIND_MENTIONS: self._tool_find_mentions,
            REVIEWER_HISTORY: self._tool_history,
        }
        # The change set and the whole `list_changes` answer, once known: a model may ask again for every chunk of a diff.
        self._changes: Optional[tuple] = None
        self._listed: Optional[ToolResult] = None

    # -- the one entry point --------------------------------------------------------------------------------------

    def run(self, name: object, args: object = None) -> ToolResult:
        """Runs tool `name` with `args` (a dict of its arguments). Never raises."""
        try:
            tool: Optional[Callable[..., ToolResult]] = self._tools.get(name) if isinstance(name, str) else None
            if tool is None:
                return ToolResult(f"unknown tool {name!r}; the tools are: {', '.join(TOOL_NAMES)}", error=True, ran=False)
            if args is None:
                args = {}
            if not isinstance(args, dict):
                return _refused(f"the arguments of {name} must be an object of named values (got {type(args).__name__})")
            return tool(args)
        except LookupFailed as exc:
            return _error(f"{name}: {exc}")
        except Exception as exc:  # the contract: a model or a loop gets text, never a traceback
            return _error(f"{name if isinstance(name, str) else 'the tool'} failed: {type(exc).__name__}: {exc}")

    # -- git, read-only ---------------------------------------------------------------------------------------------

    def _git(self, args: list) -> Optional["subprocess.CompletedProcess[bytes]"]:
        """The result of a git command in the repo, or None when git is missing or too slow."""
        try:
            return subprocess.run(
                # quotePath off: otherwise git prints a non-ASCII path as `"\303\274.py"` and a lookup would miss the file.
                ["git", "-c", "core.quotePath=false", "-C", str(self.root), *args],
                capture_output=True, timeout=GIT_TIMEOUT_SECONDS, check=False, env=_git_env(),
            )
        except (OSError, subprocess.SubprocessError):
            return None

    def _git_limited(self, args: list, max_bytes: int) -> Optional["_Limited"]:
        """Like `_git`, but never holds more than `max_bytes` of the command's output: it reads that much, then stops the
        command (`over` says it did). For `git grep` of a pattern that matches everywhere, where the whole output of a big
        repo would otherwise be read into memory before any cap applied. None when git is missing or ran out of time."""
        try:
            proc = subprocess.Popen(
                ["git", "-c", "core.quotePath=false", "-C", str(self.root), *args],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_git_env(),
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
        clean, problem = _clean_path(path)
        if problem is not None:
            return "", problem
        try:
            tracked = self.tracked_paths(commit)
        except LookupFailed as exc:
            return "", f"{clean!r} could not be checked: {exc}"  # not 'not a tracked file': nothing is known about it
        if clean in tracked:
            return clean, None
        if any(p.startswith(clean + "/") for p in tracked):
            return "", f"{clean!r} is a directory, not a file"
        if commit != self.head:
            why = f"{clean!r} is not a file of the version before the change ({commit[:12]}): it was added by the change, or never existed"
            return "", why + ("; it exists after: use version 'after'" if self._exists(clean, self.head) else "")
        if self.base is not None and self._exists(clean, self.base):
            return "", f"no such file after the change: {clean!r}{self._renamed_to(clean)}; it exists before: use version 'before'"
        listed = self._git(["--literal-pathspecs", "ls-files", "--error-unmatch", "--", clean])
        if listed is not None and listed.returncode == 0:
            return "", f"{clean!r} is tracked but is not in the commit under review ({self.head[:12]}): it was added or removed since"
        return "", f"{clean!r} is not a tracked file of this repository"

    def has_file(self, path: object) -> bool:
        """Whether `path` is a tracked file after the change or before it. True when git cannot say, so that a caller that asks
        before a lookup makes the lookup, whose error then says what went wrong."""
        clean, problem = _clean_path(path)
        if problem is not None:
            return False
        try:
            return any(clean in self.tracked_paths(commit) for commit in (self.head, self.base) if commit is not None)
        except LookupFailed:
            return True

    def _exists(self, clean: str, commit: str) -> bool:
        """Whether `clean` is a file of `commit`, for wording an error: a list that cannot be read is just 'not known to'."""
        try:
            return clean in self.tracked_paths(commit)
        except LookupFailed:
            return False

    def _renamed_to(self, clean: str) -> str:
        """` (renamed to ...)` for the old path of a rename, else nothing. Only words an error, so it never fails one."""
        try:
            new = next((c.new_path for c in self.changes() if c.status == "renamed" and c.old_path == clean), "")
        except LookupFailed:
            return ""
        return f" (renamed to {new!r})" if new else ""

    def _read(self, path: object, commit: Optional[str] = None, keep: bool = True) -> "tuple[Optional[str], Optional[str]]":
        """`(text, None)` or `(None, why not)`, from `commit` (the head by default). A file that cannot be read is not retried within a run.

        The text of a file that was read is kept for the run, unless `keep` is False: a caller that goes through many files a model
        names, and needs each only once, would otherwise hold every one of them (up to MAX_FILE_BYTES each) until the executor is gone.
        A file that is already kept is still answered from what is kept, and a failure is always kept."""
        commit = commit or self.head
        clean, problem = self._check_path(path, commit)
        if problem is not None:
            return None, problem
        key = (commit, clean)
        if key in self._files:
            return self._files[key]
        # Bounded: git is stopped once it has handed back MAX_FILE_BYTES, so a large tracked dataset or generated
        # artifact is never buffered whole before the size check (`over`) refuses it.
        done = self._git_limited(["show", f"{commit}:{clean}"], MAX_FILE_BYTES)
        if done is None:
            answer: tuple = (None, f"git could not read {clean!r} (git is missing or timed out)")
        elif done.over:
            answer = (None, f"{clean!r} is larger than {MAX_FILE_BYTES} bytes and is not read")
        elif done.returncode != 0:
            answer = (None, f"{clean!r} is not readable at the {'head' if commit == self.head else 'earlier'} commit")
        elif b"\0" in done.stdout[:8000]:
            answer = (None, f"{clean!r} is a binary file")
        else:
            answer = (done.stdout.decode("utf-8", errors="replace"), None)
            if not keep:
                return answer
        self._files[key] = answer
        return answer

    def _git_lacks_pcre(self) -> bool:
        """Whether git refuses `-P` for a pattern that is certainly valid. Asked before giving up on PCRE, because the
        error for a pattern that does not compile repeats the pattern, which may itself hold the words looked for. The
        pattern must hold a regex character: git runs one that does not as plain text, with or without PCRE."""
        probe = self._git_limited(["grep", "-q", "-P", "-e", "x+", self.head, "--"], 1000)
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
        start, end, problem = _path_and_lines(args, REVIEWER_READ_FILE, {"path", "start_line", "end_line", "version"})
        if problem:
            return _refused(problem)
        commit, stamp, problem = self._version(REVIEWER_READ_FILE, args)
        if problem:
            return _bad_version(args, problem)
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
        capped = min(last, start + MAX_READ_LINES - 1)
        shown, cut = _cut(_numbered(lines[start - 1 : capped], start), MAX_TOOL_RESULT_CHARS - len(stamp))
        truncated = cut or capped < last or has_line_cut(shown)
        if truncated:
            shown_last = start + shown.count("\n")
            shown += f"\n[cut: showing lines {start}-{shown_last} of {len(lines)}; ask for later lines with start_line]"
        return ToolResult(stamp + shown, truncated=truncated)

    def _tool_grep(self, args: dict) -> ToolResult:
        problem = _unexpected(args, REVIEWER_GREP, {"pattern", "path_glob", "version"})
        if problem:
            return _refused(problem)
        commit, stamp, problem = self._version(REVIEWER_GREP, args)
        if problem:
            return _bad_version(args, problem)
        pattern, glob = args.get("pattern"), args.get("path_glob")
        glob = "" if glob is None else glob  # null is "not given"; any other value that is not a string is refused below
        if not isinstance(pattern, str) or not pattern:
            return _refused("grep needs a non-empty 'pattern'")
        if len(pattern) > MAX_GREP_PATTERN_CHARS or "\0" in pattern or "\n" in pattern:
            return _refused(f"the pattern must be one line of at most {MAX_GREP_PATTERN_CHARS} characters")
        if not isinstance(glob, str) or len(glob) > MAX_GLOB_CHARS or "\0" in glob:
            return _refused("path_glob must be a short string")
        # A glob is a path pattern, nothing else: `:(...)` is git's own pathspec syntax and `..` leaves the repo.
        if glob.startswith((":", "/")) or ".." in glob.split("/") or _WINDOWS_DRIVE.match(glob):
            return _refused(f"path_glob {glob!r} must be a plain pattern relative to the repository root, for example 'libs/*.py'")
        problem = _misread_in_any_mode(pattern)
        if problem:
            return _refused(problem)
        # A model writes `*` for "everywhere", but in a git glob it stops at the first `/` and would search the top folder only.
        paths = [f":(glob){glob}"] if glob not in ("", "*") else []

        def search(mode: str) -> Optional[_Limited]:
            if mode == "-E":
                sent = _ends_before_cr(pattern)
            else:
                sent = _ANY_LINE_END + pattern if "$" in _without_text(pattern) else pattern
            command = ["grep", "-n", "-I", mode, "--no-color", "-e", sent, commit, "--", *paths]
            return self._git_limited(command, MAX_GREP_OUTPUT_BYTES)

        done = None
        if self._pcre:
            done = search("-P")
            if done is not None and _says_no_pcre(done) and self._git_lacks_pcre():
                self._pcre = False
        if not self._pcre:
            problem = _misread_without_pcre(pattern)
            if problem:
                return _refused(problem)
            done = search("-E")
        if done is None:
            return _error("grep timed out or git is not available")
        if done.returncode == 1:
            if paths and self._no_file_under(commit, paths):
                return ToolResult(stamp + f"nothing was searched: no file with text matches path_glob {glob!r}, so this does not show that the "
                                  "text is absent. A path starts at the repository root; leave path_glob out to search every folder")
            return ToolResult(stamp + "no matches")
        if done.returncode != 0:
            reason = done.stderr.decode("utf-8", errors="replace").strip().splitlines()
            said = _with_own_pattern(reason[0], pattern)[:200] if reason else "git grep returned an error"
            return _error(f"grep failed: {said}")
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

    def _no_file_under(self, commit: str, paths: list) -> bool:
        """Whether `paths` select no file with text at `commit`: a model that gets a folder wrong would read "no matches" as "the text is
        not in the repository". False when git could not say."""
        done = self._git_limited(["grep", "-q", "-I", "-e", "", commit, "--", *paths], MAX_GREP_OUTPUT_BYTES)
        return done is not None and done.returncode == 1

    # -- the change set --------------------------------------------------------------------------------------------------

    def _need_base(self) -> str:
        if self.base is None:
            raise LookupFailed(f"there is no version before the change in this run, so there is nothing to compare; use {REVIEWER_READ_FILE} and {REVIEWER_GREP}")
        return self.base

    def _answer(self, args: list, what: str, max_bytes: Optional[int] = None) -> _Limited:
        """The output of a git command that must succeed; raises LookupFailed naming `what` could not be read."""
        done = self._git_limited(args, max_bytes or MAX_FILE_BYTES)
        if done is None:
            raise LookupFailed(f"{what} could not be read: git timed out or is not available")
        if done.returncode != 0:
            reason = done.stderr.decode("utf-8", errors="replace").strip().splitlines()
            raise LookupFailed(f"{what} could not be read: {reason[0][:200] if reason else 'git returned an error'}")
        return done

    def changes(self) -> tuple:
        """Every `ChangedFile` between the base and the head, in git's order. Like `tracked_paths`, only an answer is cached."""
        if self._changes is None:
            base = self._need_base()
            # -M said outright: whether a rename is seen must not depend on the user's git configuration.
            diff = ["diff", "--no-ext-diff", "--no-textconv", "--no-color", "-M", "-z"]
            named = self._answer([*diff, "--name-status", base, self.head, "--"], "the list of changes", MAX_COUNT_OUTPUT_BYTES)
            counted = self._answer([*diff, "--numstat", base, self.head, "--"], "the line counts of the change", MAX_COUNT_OUTPUT_BYTES)
            if named.over or counted.over:
                raise LookupFailed("the change set has too many files to list")
            counts = _parse_numstat(counted.stdout.decode("utf-8", errors="replace"))
            self._changes = _parse_name_status(named.stdout.decode("utf-8", errors="replace"), counts)
        return self._changes

    def is_deleted(self, path: object) -> bool:
        """Whether `path` names a file the change deleted. False when git cannot say."""
        if self.base is None:
            return False
        try:
            clean, problem = self._check_path(path, self.base)
            return problem is None and any(c.status == "deleted" and c.old_path == clean for c in self.changes())
        except LookupFailed:
            return False

    def _locate(self, path: object) -> "tuple[str, str, Optional[str]]":
        """`(old path, new path, why not)` for a path of either version: a renamed file is found by its old and its new
        name, a deleted one has no new path and an added one no old path."""
        base = self._need_base()
        # Both lists first: one that cannot be read must fail the call, not make the file look added or deleted.
        self.tracked_paths(self.head)
        self.tracked_paths(base)
        clean, problem = self._check_path(path)
        if problem is None:
            change = next((c for c in self.changes() if c.new_path == clean), None)
            return (change.old_path if change else clean), clean, None
        old, no_old = self._check_path(path, base)
        if no_old is not None:
            return "", "", problem
        change = next((c for c in self.changes() if c.old_path == old), None)
        return old, (change.new_path if change else ""), None

    def _lines(self, path: str, commit: Optional[str]) -> list:
        """The lines of a file `_locate` found; raises LookupFailed when it is not readable text."""
        text, problem = self._read(path, commit)
        if text is None:
            raise LookupFailed(problem or "the file cannot be read")
        return _split_lines(text)

    def _ends_line(self, path: str, commit: Optional[str]) -> bool:
        """Whether a file `_lines` read ends with a newline."""
        return (self._read(path, commit)[0] or "").endswith("\n")

    def file_lines(self, path: object, version: object, keep: bool = True) -> "tuple[Optional[list], Optional[str]]":
        """`(lines, None)` of a file in `version`, or `(None, why not)`: for checking a citation, where a cut would be wrong.
        With `keep` False the file's text is not kept for later reads (see `_read`)."""
        commit, _stamp, problem = self._version("the citation", {"version": version})
        if problem:
            return None, problem
        text, problem = self._read(path, commit, keep)
        return (None, problem) if text is None else (_split_lines(text), None)

    def commit_messages(self, limit: int) -> "tuple[list, bool]":
        """`([(commit id, message)], whether there are more)`: the messages of the change's own commits, newest first, at most
        `limit`. Merge commits are left out: their message says what was merged, not what the change is for. For the server's own
        use (`reviewer_context_lib`), not a tool a model can call. Raises LookupFailed when git cannot answer."""
        done = self._answer(
            # One more than is wanted, so that "there are more" is known. The encoding is said outright: a user can configure another.
            ["log", "--no-merges", "--no-show-signature", "--no-color", "--encoding=UTF-8", "-z", "--format=%H%x00%B", f"--max-count={limit + 1}",
             f"{self._need_base()}..{self.head}", "--"],
            "the commit messages of the change",
        )
        fields = done.stdout.decode("utf-8", errors="replace").split("\0")
        found = [(commit, message.strip()) for commit, message in zip(fields[0::2], fields[1::2], strict=False)]
        return found[:limit], done.over or len(found) > limit

    def _hunks(self, old: str, new: str) -> list:
        """The changed blocks between the two versions of one file."""
        done = self._answer(
            # No context and no joining of near blocks, whatever the user configured: each header is then exactly one block.
            # --text: for a text file marked `-diff` or `binary` in .gitattributes (a lock file) git shows no blocks at all.
            ["diff", "--text", "--no-ext-diff", "--no-textconv", "--no-color", "-U0", "--inter-hunk-context=0", f"{self.base}:{old}", f"{self.head}:{new}"],
            "the changed lines", 2 * MAX_FILE_BYTES + 1_000_000,
        )
        if done.over:
            raise LookupFailed(f"the change to this file is too large to compare; use {REVIEWER_READ_FILE} with version 'before' and 'after'")
        return _parse_hunks(done.stdout.decode("utf-8", errors="replace"))

    def _tool_list_changes(self, args: dict) -> ToolResult:
        problem = _unexpected(args, REVIEWER_LIST_CHANGES, set())
        if problem:
            return _refused(problem)
        if self._listed is not None:
            return self._listed
        changes = self.changes()
        head = f"[before: {self._need_base()[:12]}, after: {self.head[:12]}]\n"
        if not changes:
            return ToolResult(head + "no files changed")
        kinds = [(kind, sum(c.status == kind for c in changes)) for kind in ("added", "deleted", "renamed", "edited")]
        head += f"{len(changes)} file(s) changed: " + ", ".join(f"{n} {kind}" for kind, n in kinds if n) + "\n"
        mentions, cut_mentions, complete = self._mentions_of_gone(changes)
        lines = [clip_line(f"{c.status:<8} {c.label}  {_line_counts(c)}") for c in changes]
        text, cut = _cut("\n".join(lines), MAX_TOOL_RESULT_CHARS - len(head) - len(mentions) - _NOTE_ROOM)
        if cut:
            shown = text.count("\n") + 1
            text += f"\n[cut: showing {shown} of {len(changes)} changed files]"
        result = ToolResult(head + text + mentions, truncated=cut or cut_mentions or has_line_cut(text))
        if complete:
            self._listed = result
        return result

    def _mentions_of_gone(self, changes: tuple) -> "tuple[str, bool, bool]":
        """`(text, whether anything was left out, whether every lookup worked)`: who mentions the files the change deleted or
        renamed, in at most AUTO_MENTION_CHARS. Totals for every name first, then lines, so a common name cannot hide the rest.
        Each name is looked up as it is and then without its extension, which is how code often names a file. Such a short name
        can also be an ordinary word, so its lines come after those of the full names, the least common first."""
        names: dict = {}
        stems: dict = {}
        for change in changes:
            if change.status in ("deleted", "renamed"):
                name = posixpath.basename(change.old_path)
                # A file moved under the same name: its name is still right everywhere, only its old path is not.
                if name == posixpath.basename(change.new_path):
                    name = change.old_path
                names.setdefault(name, []).append(change)
                old, new = posixpath.splitext(change.old_path)[0], posixpath.splitext(change.new_path)[0]
                stem = old if posixpath.basename(old) == posixpath.basename(new) else posixpath.basename(old)
                # Only the extension changed: the name without it is still right.
                if old != new:
                    stems.setdefault(stem, []).append((change, name))
        if not names:
            return "", False, True
        lookups = [(name, files, ()) for name, files in names.items()]
        lookups += [
            (stem, [change for change, _ in gone], tuple(dict.fromkeys(name for _, name in gone)))
            for stem, gone in stems.items() if stem not in names
        ]
        out = (
            "\n\nMentions of the deleted and renamed files (lines holding the exact name; a name without its extension is listed "
            "when other lines hold it, and can also be an ordinary word that has nothing to do with the file):"
        )
        room = AUTO_MENTION_CHARS - len(out) - _NOTE_ROOM
        found: list = []
        silent: list = []
        asked, complete = {False: 0, True: 0}, True  # by whether the name is one without its extension
        started = time.monotonic()

        def late() -> bool:
            return time.monotonic() - started > AUTO_MENTION_SECONDS

        for name, files, without in lookups:
            if asked[bool(without)] == AUTO_MENTION_NAMES:
                continue
            if late():
                break
            what = files[0].status + (f", {len(files)} files" if len(files) > 1 else "")
            mentions = None
            try:
                if "\n" in name:  # git would look for each part by itself, and no one line can hold the whole
                    line = clip_line(f"\n{name!r} ({what}): not looked up: the name holds a line break")
                else:
                    mentions = self._count_mentions(name, without)
                    line = clip_line(f"\n{mentions.label} ({what}): {mentions.totals}")
            except LookupFailed as exc:
                complete = False
                line = clip_line(f"\n{name!r} ({what}): not looked up: {exc}")
            nobody = mentions is not None and not mentions.before and not mentions.after
            # Names nobody mentions share one line: a change that deletes many files must not spend its room on zeros.
            cost = (0 if without else len(repr(name)) + 2) if nobody else len(line)
            if cost > room:
                break
            asked[bool(without)] += 1
            room -= cost
            if nobody:
                if not without:
                    silent.append(repr(name))
                continue
            out += line
            if mentions is not None:
                found.append(mentions)
        if silent:
            out += "\nNo line holds these names, before or after the change: " + ", ".join(silent)
        left_out, short_left_out = len(names) - asked[False], len(lookups) - len(names) - asked[True]
        if left_out:
            out += f"\n[{left_out} more name(s) of deleted or renamed files not looked up: call {REVIEWER_FIND_MENTIONS} for each that matters]"
        if short_left_out:
            out += f"\n[{short_left_out} name(s) not looked up without the extension]"
        cut = bool(left_out or short_left_out)
        # Names something still mentions first, each with room enough for some lines: a few names shown well say more than all
        # of them shown without a line, and every name's total is above.
        found.sort(key=lambda m: (not m.after, bool(m.without), sum(m.after.values()) if m.without else 0))
        for index, mentions in enumerate(found):
            share = max(room // (len(found) - index), _MIN_MENTION_ROOM) - 2
            if share > room or late():
                cut = True
                break
            try:
                detail, shortened = self._mention_lines(mentions, share)
            except LookupFailed:
                detail, shortened, complete = "", True, False
            cut = cut or shortened
            if detail:
                out, room = f"{out}\n\n{detail}", room - len(detail) - 2
        if cut:
            out += f"\n[not every line is shown: call {REVIEWER_FIND_MENTIONS} with a name to see more]"
        return out, cut, complete

    def _tool_compare(self, args: dict) -> ToolResult:
        start, end, problem = _path_and_lines(args, REVIEWER_COMPARE, {"path", "start_line", "end_line"})
        if problem:
            return _refused(problem)
        old, new, problem = self._locate(args["path"])
        if problem:
            return _error(problem)
        before = self._lines(old, self.base) if old else []
        after = self._lines(new, self.head) if new else []
        # The range is in the lines of the version the model can see: after, unless the change deleted the file.
        ranged = after if new else before
        if start > max(len(ranged), 1):
            return _error(f"start_line {start} is past the end of the file, which has {len(ranged)} line(s) {'after' if new else 'before'} the change")
        last = min(end or len(ranged), len(ranged))
        hunks = self._hunks(old, new) if old and new else []
        if old and new and before != after and not hunks:
            raise LookupFailed(f"git showed no changed lines for {new!r}, but its text differs; use {REVIEWER_READ_FILE} with version 'before' and 'after'")
        # The same lines with a block can still differ in bytes that are not UTF-8: only the end of the file is explained here.
        ending = bool(hunks) and before == after and self._ends_line(old, self.base) != self._ends_line(new, self.head)
        if old and new and (ending or not hunks):
            same = "the same lines before and after the change; only the newline at the end of the file changed" if ending else "the same text before and after the change"
            note = f"{_one_line(new)} has {same}" + (f" (it was renamed from {_one_line(old)})" if old != new else "")
            shown, cut = _side(after, start, last, (), MAX_TOOL_RESULT_CHARS - len(note) - _NOTE_ROOM)
            return ToolResult(f"[{note}]\n{shown}", truncated=cut)
        old_first, old_last = (start, last) if not new else _before_range(hunks, start, last)
        old_marks = {n for h in hunks for n in range(h.old_start, h.old_start + h.old_count)}
        new_marks = {n for h in hunks for n in range(h.new_start, h.new_start + h.new_count)}
        old_head = f"BEFORE the change ({(self.base or '')[:12]})" + (f", {_one_line(old)}:" if old else ": the file did not exist; the change added it")
        new_head = f"AFTER the change ({self.head[:12]})" + (f", {_one_line(new)}:" if new else ": the file does not exist; the change deleted it")
        room = MAX_TOOL_RESULT_CHARS - len(old_head) - len(new_head) - _NOTE_ROOM
        wanted = len(_numbered(before[old_first - 1 : old_last], old_first)) if old else 0
        # Each side may have half, and what the old side does not need goes to the new one: neither can hide the other.
        old_text, old_cut = _side(before, old_first, old_last, old_marks, max(room // 2, room - len(_numbered(after[start - 1 : last], start)))) if old else ("", False)
        new_text, new_cut = _side(after, start, last, new_marks, max(room // 2, room - wanted)) if new else ("", False)
        mark = "[> marks a line the change removed or added]\n" if hunks else ""
        parts = [old_head + ("\n" + old_text if old else ""), new_head + ("\n" + new_text if new else "")]
        return ToolResult(mark + "\n\n".join(parts), truncated=old_cut or new_cut)

    # -- who mentions a text ---------------------------------------------------------------------------------------------

    def _grep_text(self, options: list, text: str, commits: list, max_bytes: int, paths: Sequence[str] = (),
                   without: Sequence[str] = ()) -> _Limited:
        """`git grep` for the exact `text` (`-F`), in `paths` or everywhere; paths ended by NUL so that any file name can be read back.
        With `without`, `text` must stand as a whole word (a short name is part of many others) on a line with none of those texts."""
        wanted = ["-e", text]
        for other in without:
            wanted += ["--and", "--not", "-e", other]
        words = ["-w"] if without else []
        command = ["--literal-pathspecs", "grep", *options, *words, "-F", "-z", "--no-color", "--no-column", *wanted, *commits, "--", *paths]
        done = self._git_limited(command, max_bytes)
        if done is None:
            raise LookupFailed(f"the search for {text[:100]!r} timed out or git is not available")
        if done.returncode not in (0, 1):  # 1 is git's "no match", which is an answer
            reason = done.stderr.decode("utf-8", errors="replace").strip().splitlines()
            raise LookupFailed(f"the search failed: {reason[0][:200] if reason else 'git grep returned an error'}")
        return done

    def _count_mentions(self, text: str, without: tuple = ()) -> _Mentions:
        base = self._need_base()
        # Counted apart from the lines, so the totals are true however few lines are read or shown.
        # `-a`: a text file marked `-diff` or `binary` in .gitattributes counts too, or a name it holds would look unused.
        done = self._grep_text(["-c", "-a"], text, [base] if base == self.head else [base, self.head], MAX_COUNT_OUTPUT_BYTES,
                               without=without)
        counts: dict = {base: {}, self.head: {}}
        # Read record by record, not line by line: a file name may hold a line break, and only the NUL ends it.
        record = re.compile(rf"({re.escape(base)}|{re.escape(self.head)}):([^\0]+)\0(\d+)(?:\n|\Z)")
        for found in record.finditer(done.stdout.decode("utf-8", errors="replace")):
            counts[found[1]][found[2]] = int(found[3])
        return _Mentions(text, counts[base], counts[self.head], done.over, without)

    def _mention_lines(self, mentions: _Mentions, limit: int) -> "tuple[str, bool]":
        """`(text, whether anything was left out)` in about `limit` characters: the totals, the count of each file, then the
        lines that fit. Files outside the change set come first: they are the ones the change may have forgotten."""
        base = self._need_base()
        touched = {p: c.status for c in self.changes() for p in (c.old_path, c.new_path) if p}
        out = clip_line(f"{mentions.label}: {mentions.totals}")
        paths = sorted({*mentions.before, *mentions.after}, key=lambda p: (p in touched, p))
        rows = []
        for path in paths:
            where = f"in the change set: {touched[path]}" if path in touched else "not in the change set"
            rows.append(clip_line(f"  {_one_line(path)} ({where}): {mentions.before.get(path, 0)} before, {mentions.after.get(path, 0)} after"))
        table, cut = _cut_whole("\n".join(rows), max((limit - len(out)) // 2, 0))
        if table:
            out += "\nLines in each file:\n" + table
        if cut:
            out += f"\n  [cut: {len(rows) - (table.count(chr(10)) + 1 if table else 0)} more file(s)]"
        room = limit - len(out) - _MENTION_NOTE_ROOM
        if room < _MENTION_NOTE_ROOM:
            return out + "\n[cut: no room to show the lines]", True
        sides = []
        # What still holds the text now comes first: that is what the change may have broken.
        for label, commit, counts in (("AFTER", self.head, mentions.after), ("BEFORE", base, mentions.before)):
            sides.append((label, sum(counts.values()), self._mention_rows(mentions, commit, touched, counts) if counts else []))
        # The first side has three quarters, or more when the second needs less or its own first line does; the second has the rest.
        first_line = len(sides[0][2][0]) if sides[0][2] else 0
        share = min(room, max(room * 3 // 4, room - len("\n".join(sides[1][2][:MENTION_MAX_LINES])), first_line))
        for label, total, rows in sides:
            shown, _ = _cut_whole("\n".join(rows[:MENTION_MAX_LINES]), share)
            room = share = room - len(shown)
            count = shown.count("\n") + 1 if shown else 0
            if total:
                out += f"\n{label}:" + (f"\n{shown}" if shown else "")
            else:
                out += f"\n{label}: no line holds it"
            if count < total:
                out += f"\n[cut: showing {count} of {total} line(s) {label.lower()}]"
                cut = True
        return out, cut or has_line_cut(out)

    def _mention_rows(self, mentions: _Mentions, commit: str, touched: dict, counts: dict) -> list:
        """The lines of `commit` that `mentions` counted as `path:line:text`, those outside the change set first. `counts` are the
        files known to hold one."""
        text, without = mentions.text, mentions.without
        found = self._found_rows(self._grep_text(["-n", "-I"], text, [commit], MAX_GREP_OUTPUT_BYTES, without=without), commit)
        # What git treats as binary is read apart, so the long lines of a real binary cannot use up the output limit of the rest.
        seen = {path for path, _number, _line in found}
        marked = [path for path in sorted(counts) if path not in seen][:_MARKED_FILES]
        if marked:
            found += self._found_rows(self._grep_text(["-n", "-a"], text, [commit], MAX_GREP_OUTPUT_BYTES, marked, without), commit)
        rows = []
        for path, number, line in found:
            shown = "[a line of a binary file, not shown]" if "\0" in line else _around(line, text)
            rows.append((path in touched, f"{_one_line(path)}:{number}:{shown}"))
        return [row for _touched, row in sorted(rows, key=lambda r: r[0])]

    @staticmethod
    def _found_rows(done: _Limited, commit: str) -> list:
        """`(path, line number, line)` of each line `git grep -n -z` found in `commit`."""
        # The path ends at the first NUL (it may hold a line break), the number at a NUL or, depending on git's version, a colon,
        # and the line, which in a binary file may hold a NUL, at the line break.
        record = re.compile(rf"{re.escape(commit)}:([^\0]+)\0(\d+)[\0:]([^\n]*)(?:\n|\Z)")
        return [(m[1], m[2], m[3]) for m in record.finditer(done.stdout.decode("utf-8", errors="replace"))]

    def _tool_find_mentions(self, args: dict) -> ToolResult:
        problem = _unexpected(args, REVIEWER_FIND_MENTIONS, {"text"})
        if problem:
            return _refused(problem)
        text = args.get("text")
        if not isinstance(text, str) or not text.strip():
            return _refused(f"{REVIEWER_FIND_MENTIONS} needs a non-empty 'text': the exact name to look for")
        if len(text) > MAX_GREP_PATTERN_CHARS or "\0" in text or "\n" in text:
            return _refused(f"the text must be one line of at most {MAX_GREP_PATTERN_CHARS} characters")
        mentions = self._count_mentions(text)
        if not mentions.before and not mentions.after:
            return ToolResult(f"no line holds {text!r}, before or after the change (the text is matched exactly, capitals included)")
        shown, cut = self._mention_lines(mentions, MAX_TOOL_RESULT_CHARS)
        return ToolResult(shown, truncated=cut)

    # -- who last touched some lines -------------------------------------------------------------------------------------

    def _tool_history(self, args: dict) -> ToolResult:
        start, end, problem = _path_and_lines(args, REVIEWER_HISTORY, {"path", "start_line", "end_line"})
        if problem:
            return _refused(problem)
        old, new, problem = self._locate(args["path"])
        if problem:
            return _error(problem)
        if not old:
            return _error(f"{new!r} was added by the change, so it has no history before it: use {REVIEWER_READ_FILE} to read it")
        base = self._need_base()
        count = len(self._lines(old, base))
        if not count:
            return ToolResult(f"{_one_line(old)} is empty before the change, so no commit touched a line of it")
        if start > count:
            return _error(f"start_line {start} is past the end of {old!r}, which has {count} line(s) before the change (history takes line numbers of the version before)")
        last = min(end or count, count)
        blame = self._answer(
            # A configured ignore list would blame another commit, and one that is missing would fail the command; an empty
            # `-c blame.ignoreRevsFile=` does not clear it. A configured text filter would change the line numbers.
            ["blame", "--no-ignore-revs-file", "--no-textconv", "--porcelain", "-L", f"{start},{last}", base, "--", old],
            "the history of these lines (a smaller range may work)", 2 * MAX_FILE_BYTES,
        )
        touched: dict = {}
        when: dict = {}  # commit -> its time, which git gives once, under the commit's first line
        current = ""
        for row in blame.stdout.decode("utf-8", errors="replace").split("\n"):
            found = _BLAME_ROW.match(row)
            if found:
                current = found[1]
                touched.setdefault(current, []).append(int(found[2]))
            elif row.startswith("committer-time "):
                when[current] = int(row.split(" ")[1])
        # Only the commits that will be shown are asked for: a long history would not fit on a command line.
        newest = sorted(touched, key=lambda c: when.get(c, 0), reverse=True)[:HISTORY_MAX_COMMITS]
        fields = self._answer(
            ["log", "--no-walk", "--no-show-signature", "--no-color", "-z", "--date=short", "--format=%H%x00%ad%x00%B", *newest, "--"],
            "the commit messages",
        ).stdout.decode("utf-8", errors="replace").split("\0")
        commits = list(zip(fields[0::3], fields[1::3], fields[2::3], strict=False))  # a last empty field follows the last NUL
        head = f"[history of {_one_line(old)}, lines {start}-{last} as numbered before the change ({base[:12]}): {len(touched)} commit(s), newest first]"
        shallow = self._git(["rev-parse", "--is-shallow-repository"])
        if shallow is not None and shallow.stdout.strip() == b"true":
            head += "\n[this clone does not hold the full history: the oldest commit shown may stand for earlier ones]"
        blocks = []
        clipped = False
        for commit, date, message in commits:
            message = message.strip()
            if len(message) > MAX_MESSAGE_CHARS:
                message = f"{message[:MAX_MESSAGE_CHARS]} ...[message cut: {len(message) - MAX_MESSAGE_CHARS} more characters]"
                clipped = True
            body = "\n".join("    " + line for line in message.split("\n"))
            blocks.append(f"commit {commit[:12]}, {date}, last touched line(s) {_spans(touched.get(commit, []))}\n{body}")
        text, cut = _cut("\n".join(blocks), MAX_TOOL_RESULT_CHARS - len(head) - _NOTE_ROOM)
        if cut or blame.over or len(touched) > len(blocks):
            text += f"\n[cut: not every commit is shown in full; ask for fewer lines than {start}-{last}]"
            clipped = True
        return ToolResult(f"{head}\n{text}", truncated=clipped)


# The first line of a `git blame --porcelain` entry: the commit, the line there, the line in the version asked about.
_BLAME_ROW = re.compile(r"([0-9a-f]{40,64}) \d+ (\d+)")
_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
_STATUS = {"A": "added", "D": "deleted", "R": "renamed"}


def _split_lines(text: str) -> list:
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def _parse_name_status(text: str, counts: dict) -> tuple:
    """`git diff --name-status -z`: a status, then one path, or two for a rename. Any other status is an edit."""
    fields = iter(text.split("\0"))
    out = []
    for code in fields:
        if not code:
            continue
        status = _STATUS.get(code[0], "edited")
        old = next(fields, "")
        new = next(fields, "") if status == "renamed" else old
        added, removed = counts.get(new, (None, None))
        out.append(ChangedFile(status, "" if status == "added" else old, "" if status == "deleted" else new, added, removed))
    return tuple(out)


def _parse_numstat(text: str) -> dict:
    """`git diff --numstat -z` as path -> (added, removed), the new path for a rename; None for each count of a binary file."""
    fields = iter(text.split("\0"))
    out = {}
    for field in fields:
        parts = field.split("\t", 2)
        if len(parts) != 3:
            continue
        added, removed, path = parts
        if not path:  # a rename: its two paths follow as fields of their own
            next(fields, "")
            path = next(fields, "")
        out[path] = (int(added), int(removed)) if added.isdigit() and removed.isdigit() else (None, None)
    return out


def _parse_hunks(text: str) -> list:
    """The blocks of a diff with no context lines. A line of code starts with `+` or `-` there, so none looks like a header."""
    out = []
    for old, old_count, new, new_count in _HUNK_HEADER.findall(text):
        removed, added = int(old_count or 1), int(new_count or 1)
        # git numbers an empty side by the line BEFORE the block.
        out.append(_Hunk(int(old) + (removed == 0), removed, int(new) + (added == 0), added))
    return out


def _before_range(hunks: list, start: int, end: int) -> "tuple[int, int]":
    """The lines before the change that lines `start`-`end` after it came from, lines removed right beside them included.
    The last is smaller than the first when there were none (all of `start`-`end` was added)."""

    def moved(line: int) -> "tuple[int, int]":
        shift = 0
        for h in hunks:
            if h.new_start <= line < h.new_start + h.new_count:
                return h.old_start, h.old_start + h.old_count - 1
            if h.new_start + h.new_count <= line:
                shift += h.old_count - h.new_count
        return line + shift, line + shift

    first, last = moved(start)[0], moved(end)[1]
    for h in hunks:
        if h.new_count == 0 and start <= h.new_start <= end + 1:
            first, last = min(first, h.old_start), max(last, h.old_start + h.old_count - 1)
    return first, last


def _side(lines: list, first: int, last: int, marked: Container[int], room: int) -> "tuple[str, bool]":
    """One side of a comparison, `(text, whether it was cut)`: lines `first`-`last` numbered, in at most about `room` characters."""
    if not lines:
        return "(the file is empty)", False
    if last < first:
        return "(no such lines: the change added them)", False
    capped = min(last, first + MAX_READ_LINES - 1)
    text, cut = _cut(_numbered(lines[first - 1 : capped], first, marked), room)
    if cut or capped < last:
        shown = first + text.count("\n")
        return f"{text}\n[cut: showing lines {first}-{shown} of {first}-{last}; compare a smaller range to see the rest]", True
    return text, has_line_cut(text)


def _cut_whole(text: str, limit: int) -> "tuple[str, bool]":
    """Like `_cut`, but a first line that does not fit is left out, not shown in part."""
    if len(text) <= limit:
        return text, False
    newline = text.rfind("\n", 0, max(limit, 0) + 1)
    return (text[:newline] if newline > 0 else ""), True


def _around(line: str, text: str) -> str:
    """`line`, or when it is long the part of it around `text`, with what was left out said the way `clip_line` says it. Cut from
    its start, a long line could lose the very text it was found for."""
    if len(line) <= MENTION_LINE_CHARS:
        return line
    room = max(MENTION_LINE_CHARS, len(text))
    first = min(max(line.find(text) - (room - len(text)) // 2, 0), len(line) - room)
    return f"{'... ' if first else ''}{line[first : first + room]} ...[line cut: {len(line) - room} more characters]"


def _line_counts(change: ChangedFile) -> str:
    if change.added is None or change.removed is None:
        return "(binary)"
    return f"+{change.added} -{change.removed}"


def _spans(numbers: list) -> str:
    """`[1, 2, 3, 7]` as `1-3, 7`."""
    out: list = []
    for number in sorted(numbers):
        if out and number == out[-1][1] + 1:
            out[-1][1] = number
        else:
            out.append([number, number])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def _line_range(args: dict) -> "tuple[int, Optional[int], Optional[str]]":
    """`(start_line, end_line or None, why not)` from a tool's arguments."""
    start, end = args.get("start_line", 1), args.get("end_line")
    for label, value in (("start_line", start), ("end_line", end)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            return 1, None, f"{label} must be a whole number of 1 or more (got {value!r})"
    start = 1 if start is None else start
    if end is not None and end < start:
        return 1, None, f"end_line {end} is before start_line {start}"
    return start, end, None


def _clean_path(path: object) -> "tuple[str, Optional[str]]":
    """`(clean path, None)`, or `("", why not)` for one that cannot name a file of any repository. Only the text is looked at."""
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
    return clean, None


def _path_and_lines(args: dict, tool: str, allowed: set) -> "tuple[int, Optional[int], Optional[str]]":
    """`(start_line, end_line or None, why not)` for a tool that takes a path and lines of it, with every check of its arguments
    that needs nothing read. The `version` is checked by `_version`."""
    problem = _unexpected(args, tool, allowed)
    if problem is None and "path" not in args:
        problem = f"{tool} needs a 'path'"
    if problem is None:
        problem = _clean_path(args["path"])[1]
    return (1, None, problem) if problem is not None else _line_range(args)


def _error(text: str) -> ToolResult:
    return ToolResult(text, error=True)


def _refused(text: str) -> ToolResult:
    """The result of a call whose arguments cannot be used, found before anything was read."""
    return ToolResult(text, error=True, ran=False, refused_for=REVIEWER_BAD_ARGUMENTS)


def _bad_version(args: dict, problem: str) -> ToolResult:
    """The result for a `version` that `_version` has a problem with. One that is a version, in a run that has none before the
    change, is a well-formed call that has no answer."""
    return _error(problem) if args["version"] in VERSIONS else _refused(problem)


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
    return _misplaced_anchor(pattern)


def _reduced_escape(match: re.Match) -> str:
    quoted, escaped = match.groups()
    if quoted is not None:
        return "a" if quoted else _UNREAD
    if escaped in "wWdDsS":
        return _ANY_CHAR
    # A backslash before anything else that is not a letter or a digit is that character itself.
    return _UNREAD if escaped.isalnum() else "a"


def _without_text(pattern: str) -> str:
    """`pattern` with its escapes, quoted text, character classes and comments reduced, so that a `$` or `^` left in it is an
    anchor."""
    return _COMMENT.sub("", _CLASS.sub(_ANY_CHAR, _QUOTE_OR_ESCAPE.sub(_reduced_escape, pattern)))


def _without_negative_groups(reduced: str) -> str:
    """`reduced` (escapes and classes gone, so every parenthesis opens or closes a group) with each group that must not match
    replaced by _UNREAD."""
    while opener := _NEGATIVE_OPENER.search(reduced):
        depth, end = 1, opener.end()
        while end < len(reduced) and depth:
            depth += {"(": 1, ")": -1}.get(reduced[end], 0)
            end += 1
        reduced = reduced[: opener.start()] + _UNREAD + reduced[end:]
    return reduced


def _misplaced_anchor(pattern: str) -> Optional[str]:
    """Why a `$` or a `^` in `pattern` can never match, or None. grep reads one line at a time, so nothing can follow the end of a
    line or come before its start, and a model that meant the character would be told the text is absent. One in a branch or group
    of a pattern that can match another way is refused too: "matches" for the rest would still hide it. Where it is not certain,
    the pattern is searched as it is."""
    reduced = _without_text(pattern)
    if spacing := _FREE_SPACING.search(reduced):
        reduced = reduced[: spacing.start()]
    reduced = _GROUP_OPENER.sub("|", _without_negative_groups(reduced))
    if _TEXT_AFTER_END.search(reduced):
        return (
            "$ means end of line, so nothing can follow it and this can never match; for the character itself write \\$ "
            "(in JSON, \\\\$ with two backslashes)"
        )
    if _TEXT_BEFORE_START.search(reduced):
        return (
            "^ means start of line, so nothing can come before it and this can never match; for the character itself write \\^ "
            "(in JSON, \\\\^ with two backslashes)"
        )
    return None


def _ends_before_cr(pattern: str) -> str:
    """`pattern` for `git grep -E`, with each `$` anchor also matching before a CRLF line's `\r`."""
    return _ERE_TOKEN.sub(lambda token: "\r?$" if token.group() == "$" else token.group(), pattern)


def _with_own_pattern(reason: str, pattern: str) -> str:
    """git's error line with the pattern the model sent in place of the one git was given, which it quotes when a pattern
    does not compile (`fatal: -e option, '<pattern>': <why>`). A line that quotes nothing is returned as it is."""
    head, quoted, why = reason.rpartition("': ")
    start, opened, _ = head.partition("'")
    return f"{start}'{pattern}': {why}" if quoted and opened else reason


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
    "ChangedFile",
    "LookupFailed",
    "ToolExecutor",
    "clip_line",
    "has_line_cut",
]
