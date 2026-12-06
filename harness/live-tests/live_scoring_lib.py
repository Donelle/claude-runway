"""The answer key of the `harness-live-tests` branch: the seeded bugs and decoys of each change, and which change is the clean control.

This is the part of the live harness that every consumer needs and that needs nothing else from it: the Pi scorer
(`harness/pi/score_run.py`), the Pi driver and the orchestrator's commands and report. It imports no other harness module.

The branch is a frozen copy of this repository (`harness-live-tests/base`) with six one-commit changes on top of it, tagged
`harness-live-tests/change-1` to `change-6`; see `harness/README.md`, "A real repository with seeded bugs". The answer key is
`harness/live-tests/answer_key.json`: for each change, the bugs and decoys it holds. **The file is never on the branch and never
mounted in a container**: the branch has no `harness/`, and the Pi driver mounts only `libs/` and `mcpservers/` of this checkout,
so a model that reads every file it can reach still cannot read the key. Its claim texts do reach one kind of session: a full
pipeline config's rubric copies them, and only a classifier session is given the rubric.

Nothing here credits a bug to a finding. A finding's line range says where a model looked, not what it claimed, so matching by
line gave a bug to any finding on nearby lines. What this module offers is the key itself, the `clean` flag of the
control change (any finding on it is a false positive, which needs no line), and the evidence kinds the key's entries carry.

Standard library only.
"""

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PREFIX = "harness-live-tests/"
BASE_REF = PREFIX + "base"
EVIDENCE_KINDS = ("diff", "same-file", "other-file")
# What to run when a tag is missing: the README's own command, so a person can paste it.
FETCH_COMMAND = "git fetch origin harness-live-tests 'refs/tags/harness-live-tests/*:refs/tags/harness-live-tests/*'"
# Where the key lives, on this side of the repository only (see the module docstring).
ANSWER_KEY_PATH = Path(__file__).resolve().parent / "answer_key.json"


class LiveMetadataError(ValueError):
    """An answer key (or a live sidecar's `metadata`) that cannot be used; the message names the key."""


@dataclass(frozen=True)
class LiveBug:
    id: str
    file: str
    line: int
    cls: str
    claim: str
    evidence: str


@dataclass(frozen=True)
class LiveDecoy:
    id: str
    file: str
    line: int
    claim: str
    evidence: str


@dataclass(frozen=True)
class LiveTag:
    tag_id: str  # `change-1`, without the `harness-live-tests/` prefix
    bugs: tuple = ()
    decoys: tuple = ()
    clean: bool = False  # the control: no change in behaviour, so any finding is a false positive

    @property
    def head(self) -> str:
        return PREFIX + self.tag_id


# ---------------------------------------------------------------------------
# the answer key
# ---------------------------------------------------------------------------


def _string(where: str, data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise LiveMetadataError(f"{where}: '{key}' must be a non-empty string")
    return value


def _line(where: str, data: dict) -> int:
    value = data.get("line")
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise LiveMetadataError(f"{where}: 'line' must be a whole number from 1")
    return value


def _evidence(where: str, data: dict) -> str:
    value = data.get("evidence")
    if value not in EVIDENCE_KINDS:
        raise LiveMetadataError(f"{where}: 'evidence' is {value!r}, which is none of {list(EVIDENCE_KINDS)}")
    return value


def _only(where: str, data: dict, allowed: tuple) -> None:
    extra = sorted(set(data) - set(allowed))
    if extra:
        raise LiveMetadataError(f"{where}: unknown key(s) {extra} (allowed: {list(allowed)}); a misspelt key would otherwise be ignored")


def parse_live_metadata(metadata) -> tuple:
    """The `LiveTag`s a live sidecar's `metadata` (or the answer key file, which holds the same thing) names, or
    `LiveMetadataError` naming what is wrong.

    Strict on purpose: a typo in an answer key (a misspelt `line`, a bug left out of a tag) would change which
    changes a baselines file is compared against, or which one is the clean control, without anything saying so."""
    if not isinstance(metadata, dict) or not isinstance(metadata.get("tags"), list) or not metadata["tags"]:
        raise LiveMetadataError("a live run's 'metadata' needs 'tags': a non-empty list, one entry per tag the run is against")
    _only("metadata", metadata, ("tags",))
    tags: list = []
    seen_tags: set = set()
    seen_ids: set = set()
    for position, raw in enumerate(metadata["tags"]):
        where = f"metadata.tags[{position}]"
        if not isinstance(raw, dict):
            raise LiveMetadataError(f"{where} must be an object")
        _only(where, raw, ("tagId", "clean", "bugs", "decoys"))
        tag_id = _string(where, raw, "tagId")
        if "/" in tag_id:
            raise LiveMetadataError(f"{where}: 'tagId' is {tag_id!r}; write it without the '{PREFIX}' prefix (for example 'change-1')")
        if tag_id == "base":
            raise LiveMetadataError(f"{where}: 'base' is what every tag is compared with, not a tag to review")
        if tag_id in seen_tags:
            raise LiveMetadataError(f"{where}: tag {tag_id!r} is listed twice")
        seen_tags.add(tag_id)
        where = f"metadata.tags[{tag_id}]"
        clean = raw.get("clean", False)
        if not isinstance(clean, bool):
            raise LiveMetadataError(f"{where}: 'clean' must be true or false")
        for key in ("bugs", "decoys"):
            if not isinstance(raw.get(key), list):
                raise LiveMetadataError(f"{where}: '{key}' must be a list (empty when the tag has none)")
        bugs, decoys = [], []
        for entry in raw["bugs"]:
            at = f"{where}.bugs"
            if not isinstance(entry, dict):
                raise LiveMetadataError(f"{at}: each entry must be an object")
            _only(at, entry, ("id", "file", "line", "class", "claim", "evidence"))
            bugs.append(LiveBug(_string(at, entry, "id"), _string(at, entry, "file"), _line(at, entry), _string(at, entry, "class"),
                                _string(at, entry, "claim"), _evidence(at, entry)))
        for entry in raw["decoys"]:
            at = f"{where}.decoys"
            if not isinstance(entry, dict):
                raise LiveMetadataError(f"{at}: each entry must be an object")
            _only(at, entry, ("id", "file", "line", "claim", "evidence"))
            decoys.append(LiveDecoy(_string(at, entry, "id"), _string(at, entry, "file"), _line(at, entry), _string(at, entry, "claim"),
                                    _evidence(at, entry)))
        for item_id in [*(b.id for b in bugs), *(d.id for d in decoys)]:
            if item_id in seen_ids:
                raise LiveMetadataError(f"{where}: id {item_id!r} is used twice (ids are unique across the whole file)")
            seen_ids.add(item_id)
        if clean and (bugs or decoys):
            raise LiveMetadataError(f"{where}: 'clean' is true but it lists bugs or decoys; a clean control has none")
        if not clean and not bugs and not decoys:
            raise LiveMetadataError(f"{where}: lists no bugs and no decoys; if it is the clean control say \"clean\": true, so an empty tag is never an accident")
        tags.append(LiveTag(tag_id, tuple(bugs), tuple(decoys), clean))
    return tuple(tags)


def load_answer_key(path: Optional[Path] = None) -> tuple:
    """The `LiveTag`s of the answer key file (default: `harness/live-tests/answer_key.json`), in the file's order.

    The file holds what a live sidecar's `metadata` holds, `{"tags": [...]}`, so the same strict parser reads both and its
    messages say `metadata.tags[...]` for either. Raises `LiveMetadataError` naming the file when it cannot be read or is wrong."""
    path = Path(path) if path is not None else ANSWER_KEY_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise LiveMetadataError(f"the answer key {path} cannot be read as JSON ({exc})") from exc
    try:
        return parse_live_metadata(data)
    except LiveMetadataError as exc:
        raise LiveMetadataError(f"the answer key {path}: {exc}") from exc


# ---------------------------------------------------------------------------
# finding the branch
# ---------------------------------------------------------------------------


def missing_refs(repo: Path, tags: tuple, **run_arguments) -> list:
    """The refs among `base` and `tags` that `repo` does not have as commits. `run_arguments` go to `subprocess.run`: a
    caller says how its `git` is to be started."""
    missing = []
    for ref in (BASE_REF, *(tag.head for tag in tags)):
        found = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                               capture_output=True, text=True, check=False, **run_arguments)
        if found.returncode != 0:
            missing.append(ref)
    return missing


def missing_refs_message(repo: Path, missing: list) -> str:
    """What to tell a person whose checkout lacks `missing`: the README's own `git fetch`, ready to paste, and where to run it
    (named in the sentence instead of using `git -C`)."""
    return (f"{repo} does not have {', '.join(missing)}. A single-branch clone does not carry the live branch. "
            f"Run this in {repo}:\n  {FETCH_COMMAND}")


# ---------------------------------------------------------------------------
# the clean control
# ---------------------------------------------------------------------------


def finding_text(finding) -> str:
    """One finding (anything with `file`, `line_start`, `line_end`, `cls` and `claim`) as one line, to list it."""
    return f"{finding.file}:{finding.line_start}-{finding.line_end} [{finding.cls}] {finding.claim[:90]}"


def clean_findings(findings: list, tag: LiveTag) -> list:
    """Every finding on the clean control, as a line each; none for any other change. A change that holds no bug and no
    decoy changes no behaviour, so a finding on it is a false positive whatever line it names."""
    return [finding_text(finding) for finding in findings] if tag.clean else []
