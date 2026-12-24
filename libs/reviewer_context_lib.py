"""
What a review of the `codebase-reviewer` server is told about a change besides its diff: the commit messages, read from git, and
the context file a caller can pass.

Why it exists. A reviewer that sees only a diff can say that code is broken, but not that it does something other than what was meant.
The author has usually written down what was meant (a description, a ticket, the commit messages), and may know things the diff does
not show: the language version a file is written for, or the code elsewhere that a change has to agree with.

  * The CONTEXT FILE, `read_context_file(path)`: a JSON object
    `{"description": text, "issue": text, "changes": [{"file": path, "language": text, "see_also": [{"file": path, "lines": [36, 44]}]}]}`.
    Every key is optional, apart from the `file` of an entry and the `lines` of a `see_also`, without which an entry says nothing.
  * `build_context(described, changed, executor)` checks it against the change and the head commit and gives the `ChangeContext` the
    reasoning stage shows its reviewers. Every problem is reported at once, before any model is loaded.

The caller passes only the path of the file. Like a findings file, that path comes from a model and can name any file the server can
read, so a problem names a position in the file (`changes[2].see_also[0]`), never a value from it.

The texts are the author's claims, not facts and not instructions: how they are labelled, and how the reviewers are told to treat
them, is in `reasoning_reviewer_lib` (`ChangeContext`, `CONTEXT_FORMAT`). The language is a hint for the model, shown as it was
given: nothing here interprets, checks or guesses one.

Standard library only, apart from the sibling libs.
"""

import os
import posixpath
from pathlib import Path
from typing import Optional, Sequence

from reasoning_reviewer_lib import ChangeContext, FileContext, ReviewError
from reviewer_files_lib import problems_error, read_json_file, type_name, unknown_keys
from reviewer_tools_lib import MAX_FILE_BYTES, LookupFailed, ToolExecutor, clip_line, has_line_cut

PARAM = "context_file"
# The most of each text a review keeps, in characters. A request usually has less room than all of them together; `ChangeContext`
# cuts further for each reviewer. These bound what one long text can take from the others.
MAX_DESCRIPTION_CHARS = 4000
MAX_ISSUE_CHARS = 4000
MAX_COMMIT_CHARS = 1000
MAX_ALL_COMMITS_CHARS = 3000
MAX_RELATED_CHARS = 4000
MAX_COMMITS = 20
MAX_LANGUAGE_CHARS = 80

_TOP_KEYS = ("description", "issue", "changes")
_CHANGE_KEYS = ("file", "language", "see_also")
_SEE_ALSO_KEYS = ("file", "lines")


def read_context_file(path: str) -> "tuple[str, dict]":
    """`(the path as shown in messages, the JSON object in it)`. A leading `~` is expanded. Raises `ReviewError` when the file cannot
    be read or does not hold a JSON object; what is in the object is checked by `build_context`, which knows the change."""
    resolved = Path(os.path.expanduser(path))
    data = read_json_file(PARAM, resolved)
    if not isinstance(data, dict):
        raise ReviewError(f"{PARAM} {str(resolved)!r} must hold a JSON object (got {type_name(data)})")
    return str(resolved), data


def check_shape(shown: str, data: dict) -> None:
    """Raises `ReviewError` when `data`, a `read_context_file` answer, holds a key or a kind of value a context file does not have, at any
    level. It needs no change to check against (`build_context` does that), so a caller that hands the file on can first refuse one
    that is not a context file at all, such as a change list."""
    problems: list = []
    unknown_keys(data, _TOP_KEYS, "the top level", problems)
    _optional_text(data, "description", "", problems)
    _optional_text(data, "issue", "", problems)
    changes = data.get("changes", [])
    if not isinstance(changes, list):
        problems.append(f"changes: must be a list (got {type_name(changes)})")
        changes = []
    for number, entry in enumerate(changes):
        where = f"changes[{number}]"
        if not isinstance(entry, dict):
            problems.append(f"{where}: must be an object (got {type_name(entry)})")
            continue
        unknown_keys(entry, _CHANGE_KEYS, where, problems)
        _optional_text(entry, "file", f"{where}.", problems)
        _optional_text(entry, "language", f"{where}.", problems)
        see_also = entry.get("see_also", [])
        if not isinstance(see_also, list):
            problems.append(f"{where}.see_also: must be a list (got {type_name(see_also)})")
            continue
        for index, related in enumerate(see_also):
            inner = f"{where}.see_also[{index}]"
            if not isinstance(related, dict):
                problems.append(f"{inner}: must be an object (got {type_name(related)})")
                continue
            unknown_keys(related, _SEE_ALSO_KEYS, inner, problems)
            _optional_text(related, "file", f"{inner}.", problems)
            lines = related.get("lines", [])
            if not isinstance(lines, list) or not all(isinstance(n, int) for n in lines):
                problems.append(f"{inner}.lines: must be a list of whole numbers")
    if problems:
        raise problems_error(PARAM, shown, problems)


def _capped(text: str, limit: int, what: str, warnings: list) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    warnings.append(f"{what} is {len(text)} characters long; only the first {limit} are used")
    return f"{text[:limit]} ...[cut: {len(text) - limit} more characters]"


def _optional_text(data: dict, key: str, where: str, problems: list) -> str:
    """The string at `key`, "" when it is missing; a problem is recorded when it is something else."""
    value = data.get(key, "")
    if not isinstance(value, str):
        problems.append(f"{where}{key!r} must be a string (got {type_name(value)})")
        return ""
    return value


def _items(data: dict, key: str, where: str, problems: list) -> list:
    value = data.get(key, [])
    if not isinstance(value, list):
        problems.append(f"{where}{key!r} must be a list (got {type_name(value)})")
        return []
    return value


def _file_of(data: dict, where: str, problems: list) -> str:
    value = data.get("file")
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{where}: missing 'file'" if "file" not in data else f"{where}: 'file' must be a non-empty string")
        return ""
    return value


def _language(data: dict, where: str, problems: list) -> str:
    value = _optional_text(data, "language", f"{where}: ", problems).strip()
    # It becomes one line under `File:`, so a line break of any kind would let it write lines of its own there.
    if len(value) > MAX_LANGUAGE_CHARS or not all(c.isprintable() for c in value):
        problems.append(f"{where}: 'language' must be one line of at most {MAX_LANGUAGE_CHARS} characters")
        return ""
    return value


def _related(data: object, where: str, executor: ToolExecutor, problems: list, room: int, reads: dict) -> str:
    """One `see_also` entry as a label and its numbered lines at the head commit, "" with a problem recorded when it is wrong.

    The entry is always checked, but at most `room` characters of it are written (and a little over, so that a cut is known to be
    needed): a context file can list a large file many times, and what is past the limit would only be thrown away. `reads` holds, for
    every path met so far, only its line count (or why it cannot be read). The check of an entry reads its file the first time the
    path is met and uses that count after, so checking never reads a path twice. The lines themselves are kept for the last file read
    only (a list per large file would undo the bound on memory), so an entry that still has room to be written, and whose file is not
    the last one read, reads its file once more to get its lines. Every such entry writes at least its label out of the `room`, so the
    room is used up after a few dozen entries, and the reads in all are bounded by that and not by the number of entries or the size
    of the files. The executor is told not to keep the text either (`keep=False`): it would otherwise hold the text of every
    distinct file listed until it is dropped."""
    if not isinstance(data, dict):
        problems.append(f"{where}: must be an object (got {type_name(data)})")
        return ""
    unknown_keys(data, _SEE_ALSO_KEYS, where, problems)
    path = _file_of(data, where, problems)
    span = data.get("lines")
    if (
        not isinstance(span, list) or len(span) != 2
        or not all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in span) or span[1] < span[0]
    ):
        problems.append(f"{where}: 'lines' must be [first, last], two whole numbers of 1 or more in that order")
        span = None
    if not path:
        return ""
    counts = reads.setdefault("counts", {})
    if path not in counts:
        lines, why = executor.file_lines(path, "after", keep=False)
        counts[path] = None if lines is None or why is not None else len(lines)
        reads["last"] = (path, lines)
    count = counts[path]
    if count is None:
        # The executor's own reason repeats the path, which came from the file; these say what is wrong and name no value.
        problems.append(f"{where}: {_unreadable(path, executor)}")
        return ""
    if span is None:
        return ""
    first, last = span
    if last > count:
        problems.append(f"{where}: 'lines' ends past the end of the file, which has {count} line(s)")
        return ""
    if room <= 0:
        return ""
    if reads["last"][0] != path:
        reads["last"] = (path, executor.file_lines(path, "after", keep=False)[0])
    lines = reads["last"][1]
    if lines is None:  # git answered the first time and not now
        problems.append(f"{where}: {_unreadable(path, executor)}")
        return ""
    shown = repr(path) if not path.isprintable() else path
    parts = [f"Related code (not part of this change), {shown} lines {first}-{last}:\n"]
    written = len(parts[0])
    # `:` after the number, not the ` ` or `+` of the AFTER side: these lines are not the change's.
    for number, line in enumerate(lines[first - 1 : last], start=first):
        parts.append(f"{number:>5} : {clip_line(line)}\n")
        written += len(parts[-1])
        if written > room:
            break
    return "".join(parts)


def _unreadable(path: str, executor: ToolExecutor) -> str:
    """Why a `see_also` file cannot be shown, in words that name no value from the context file."""
    try:
        tracked = posixpath.normpath(path) in executor.tracked_paths()
    except LookupFailed as exc:
        return f"'file' could not be checked: {exc}"
    if not tracked:
        return "'file' is not a file of the head commit of the review (give its path from the repository root, as git shows it)"
    return (f"'file' is in the head commit but cannot be read as text: it may be binary, larger than {MAX_FILE_BYTES} bytes, "
            "or git did not answer")


def _cut_related(text: str, path: str, warnings: list) -> str:
    if has_line_cut(text):
        warnings.append(f"the related code for {path} has long lines that were cut")
    if len(text) <= MAX_RELATED_CHARS:
        return text
    warnings.append(f"the related code for {path} is more than {MAX_RELATED_CHARS} characters long; only the first {MAX_RELATED_CHARS} are used")
    kept = text[:MAX_RELATED_CHARS].rpartition("\n")[0]
    return f"{kept}\n    [cut: the rest of the related code is not shown]\n"


def _files(data: dict, changed: Sequence[str], executor: ToolExecutor, problems: list, warnings: list) -> dict:
    files: dict = {}
    reads: dict = {}
    for number, item in enumerate(_items(data, "changes", "", problems)):
        where = f"changes[{number}]"
        if not isinstance(item, dict):
            problems.append(f"{where}: must be an object (got {type_name(item)})")
            continue
        unknown_keys(item, _CHANGE_KEYS, where, problems)
        path = _file_of(item, where, problems)
        if path and path not in changed:
            problems.append(f"{where}: 'file' is not a file this change touches (give its path from the repository root, as git shows it)")
        elif path in files:
            problems.append(f"{where}: 'file' was already listed; put everything about one file in one entry")
        language = _language(item, where, problems)
        related = ""
        for position, entry in enumerate(_items(item, "see_also", f"{where}: ", problems)):
            # One more than the limit is room enough to know the text is over it; every entry is still checked.
            related += _related(entry, f"{where}.see_also[{position}]", executor, problems, MAX_RELATED_CHARS + 1 - len(related), reads)
        if path:
            files[path] = FileContext(language=language, related=_cut_related(related, path, warnings))
    return files


def _commits(executor: ToolExecutor, warnings: list) -> tuple:
    """`(short commit id, message)` for the change's commits, newest first, within the limits. Git not answering is a warning and not
    a refusal: the messages help a review, and it can be done without them."""
    if executor.base is None:
        return ()
    try:
        found, more = executor.commit_messages(MAX_COMMITS)
    except LookupFailed as exc:
        warnings.append(f"the change's commit messages were not shown to the reviewers: {exc}")
        return ()
    kept: list = []
    left = MAX_ALL_COMMITS_CHARS
    for commit, message in found:
        if not message:
            continue
        notes: list = []
        text = _capped(message, MAX_COMMIT_CHARS, f"the message of commit {commit[:12]}", notes)
        if len(text) > left:
            more = True  # left out whole: a note about its being cut would describe a message nobody sees
            break
        warnings.extend(notes)
        kept.append((commit[:12], text))
        left -= len(text)
    if more:
        warnings.append(f"only the {len(kept)} newest commit message(s) of the change are used; it has more than fit")
    return tuple(kept)


def build_context(
    described: "Optional[tuple[str, dict]]", changed: Sequence[str], executor: ToolExecutor, *, with_commits: bool = True
) -> ChangeContext:
    """The `ChangeContext` of a change: its commit messages (`with_commits`) and what the context file says (`described`,
    `read_context_file`'s answer, or None when there is none).

    `changed` are the paths of the change and `executor` reads the head commit. Raises `ReviewError` listing EVERY problem in the
    context file: an unknown key, a wrong type, a file the change does not touch or that is listed twice, a language that is not one
    short line, a `see_also` whose file or lines do not exist."""
    warnings: list = []
    commits = _commits(executor, warnings) if with_commits else ()
    if described is None:
        return ChangeContext(commits=commits, warnings=tuple(warnings))
    shown, data = described
    problems: list = []
    unknown_keys(data, _TOP_KEYS, "the top level", problems)
    description = _optional_text(data, "description", "", problems)
    issue = _optional_text(data, "issue", "", problems)
    try:
        executor.tracked_paths()  # asked first: when git cannot say which files exist, none of them may be reported as missing
    except LookupFailed as exc:
        raise ReviewError(f"{PARAM} {shown!r} could not be checked: {exc}") from exc
    files = _files(data, changed, executor, problems, warnings)
    if problems:
        raise problems_error(PARAM, shown, problems)
    return ChangeContext(
        supplied=True,
        description=_capped(description, MAX_DESCRIPTION_CHARS, "the description in the context file", warnings),
        issue=_capped(issue, MAX_ISSUE_CHARS, "the issue in the context file", warnings),
        commits=commits,
        files=files,
        warnings=tuple(warnings),
    )


__all__ = [
    "MAX_DESCRIPTION_CHARS",
    "MAX_ISSUE_CHARS",
    "MAX_COMMIT_CHARS",
    "MAX_ALL_COMMITS_CHARS",
    "MAX_RELATED_CHARS",
    "MAX_COMMITS",
    "MAX_LANGUAGE_CHARS",
    "read_context_file",
    "check_shape",
    "build_context",
]
