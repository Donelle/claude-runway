"""What the `understand` stage is tried with: each change's context file, and the check that neither a context file nor a
prompt gives the defect away.

    context/<change>.json   the review tool's own context file (`libs/reviewer_context_lib.py`), beside the change list:
                            what a real requester would have said about the change. A session is given a copy.

NO LEAKS. A context file and a prompt may say what a real requester would know, and nothing learned from the fix: not a
defect's `claim`, not the fixing commit and not its message. `leaks` finds those in any text; it compares ignoring case and
line breaks, so it catches a copy and not a paraphrase.

Standard library only, apart from the harness's own modules and libs.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for _directory in (REPO_ROOT / "libs", HERE):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as changesets  # noqa: E402
from reasoning_reviewer_lib import ReviewError  # noqa: E402
from reviewer_context_lib import read_context_file  # noqa: E402

CONTEXT_FOLDER = "context"
# A fixing commit written short is still the fixing commit.
_SHORT_HASH = 7


class UnderstandingSetError(ValueError):
    """A context file that cannot be used; the message names the file."""


def context_path(change_id: str, change_list: Optional[Path] = None) -> Optional[Path]:
    """The change's context file, or None when it has none. The folder is beside the change list, so another change list
    brings its own."""
    path = Path(change_list or changesets.CHANGE_SET_PATH).parent / CONTEXT_FOLDER / f"{change_id}.json"
    return path if os.path.lexists(path) else None


def context_text(path: Path) -> str:
    """Every text of the context file at `path`, as one string for the leak check. Raises UnderstandingSetError for a file
    the review tool could not read."""
    try:
        _shown, data = read_context_file(str(path))
    except ReviewError as exc:
        raise UnderstandingSetError(str(exc)) from exc
    found: list = []

    def walk(value: object) -> None:
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(data)
    return "\n".join(found)


def _flat(text: str) -> str:
    return " ".join(text.casefold().split())


def leaks(text: str, changes: Sequence[changesets.Change]) -> list:
    """What `text` gives away of the defects of `changes`, one line each, naming the defect and never quoting it."""
    said = _flat(text)
    found: list = []
    for change in changes:
        for defect in change.defects:
            of = f"of {change.change_id} ({defect.id})"
            if _flat(defect.claim).rstrip(".") in said:
                found.append(f"holds the claim {of}")
            if defect.fix[:_SHORT_HASH].casefold() in said:
                found.append(f"names the fixing commit {of}")
            subject = (defect.message.strip().splitlines() or [""])[0]
            if any(_flat(part).rstrip(".") in said for part in (defect.message, subject) if _flat(part).rstrip(".")):
                found.append(f"holds the message of the fixing commit {of}")
    return found
