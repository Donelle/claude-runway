#!/usr/bin/env python3
"""Read one `pi_driver.py` run, to compare callers: did a review run, and what findings does its text list.

The driver prints a JSON summary whose `review_text` is the reviewer tool's own result and whose `change` names the change of
the harness's change set that was reviewed (`change-02`). It does not say whether that text is a review at all (a caller's
malformed call or a timeout produces text that is not); this does, and lists the findings it holds, so a comparison of callers
records the same facts for every run:

    .venv/bin/python harness/pi/pi_driver.py --model <caller> --config <config> > run.json
    .venv/bin/python harness/pi/score_run.py run.json            # or: ... | score_run.py -

A development tool, not product code (CI does not lint or type-check `harness/`; `tests/test_harness_pi_score_run.py` covers
it, no Docker or LM Studio needed). It reads the finding lines the reasoning review prints (`format_review` in
libs/reasoning_reviewer_lib.py: `- file:start[-end] [reviewers] claim`). It credits no defect to any finding: where a finding's lines
sit says where the model looked, not what it claimed. It counts the findings, and the ones on a clean change, which
has no known defect, so each is counted as a false alarm. Standard library only.

A run the driver says did not pass (`call_errors`: a `review` call that ran was not the session's, so its text may review
another diff; or `failures`) is still scored, but its row says `readable=NO` and `FAILED SESSION:` with the first reason.

Exit code: 0 = read; 2 = the input could not be read, names no change or one the change list does not have, or the list
itself could not be read.
"""

import argparse
import codecs
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
# `change_set_lib` (in harness/orchestrator/libs/) is the only harness module this uses, and it depends on nothing else there.
if str(REPO_ROOT / "harness" / "orchestrator" / "libs") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "harness" / "orchestrator" / "libs"))

import change_set_lib as changesets  # noqa: E402

# "- backup.py:6-8 [general] claim", or "- backup.py [general] claim" when the reviewer gave no line, or "(unknown file)".
FINDING_LINE = re.compile(r"^- (?P<file>\(unknown file\)|[^\s:\[]+)(?::(?P<start>\d+)(?:-(?P<end>\d+))?)? \[(?P<who>[^\]]*)\] (?P<claim>.*)$")
CLASS_LINE = re.compile(r"^## (?P<cls>.+?) \(\d+\)$")
INCOMPLETE_PREFIX = "INCOMPLETE REVIEW:"
REFUSAL_PREFIX = "Error:"
# The line a reasoning review's text opens with (after an INCOMPLETE REVIEW line, when there is one): `format_review`.
REVIEW_HEADER = "Reasoning review:"


@dataclass
class ParsedFinding:
    """What `change_set_lib.clean_findings` reads from a finding: where it points, its class and its claim."""

    file: str
    line_start: int
    line_end: int
    cls: str
    claim: str


def parse_review_text(text: str) -> list:
    """The findings a reasoning review's text lists, in order. `also, at ...` alternates are separate defects that share
    lines with a finding, so they are read too (their file is the finding's). A line with no number gets 0, which
    scoring treats as not pointing anywhere."""
    findings: list = []
    cls = ""
    last_file = ""
    for raw in text.splitlines():
        heading = CLASS_LINE.match(raw)
        if heading:
            cls = heading.group("cls")
            continue
        match = FINDING_LINE.match(raw)
        if match:
            start = int(match.group("start") or 0)
            end = int(match.group("end") or start)
            last_file = match.group("file")
            findings.append(ParsedFinding(last_file, start, end, cls, match.group("claim")))
            continue
        alternate = re.match(r"^\s+also, at (?P<start>\d+)(?:-(?P<end>\d+))? \[[^\]]*\]: (?P<claim>.*)$", raw)
        if alternate and last_file:
            start = int(alternate.group("start"))
            findings.append(ParsedFinding(last_file, start, int(alternate.group("end") or start), cls, alternate.group("claim")))
    return findings


@dataclass
class RunScore:
    readable: bool  # the review can be taken as it stands; when False, `note` says why
    change: str = ""  # the change the run reviewed, as the driver named it
    clean_false_alarms: list = field(default_factory=list)  # findings on a clean change: each is counted as a false alarm
    listed: list = field(default_factory=list)  # every finding the review text holds, one line each (file:lines [class] claim)
    findings: int = 0
    # How many of the review's `file:line` places the caller's final message repeats (the caller's summary can drop most of it).
    final_repeats: int = 0
    note: str = ""


def final_repeats(final_text: str, findings: list) -> int:
    """Findings whose `file:line` (the start line alone is enough) the caller's final message names again."""
    return sum(1 for f in findings if f.line_start > 0 and re.search(rf"{re.escape(f.file)}:{f.line_start}\b", final_text or ""))


def session_problem(summary: dict) -> str:
    """The note for a run the driver says did not pass, with its first reason and how many more there are; "" when it gives
    none. A summary from a driver that reported neither list, or a hand-edited one holding something else there, gives none."""
    reasons: list = []
    for key in ("call_errors", "failures"):
        value = summary.get(key)
        if isinstance(value, list):
            reasons += [str(item) for item in value]
    if not reasons:
        return ""
    more = f" (+{len(reasons) - 1} more)" if len(reasons) > 1 else ""
    return f"FAILED SESSION: {reasons[0]}{more}"


def score_summary(summary: dict, changes: Optional[tuple] = None) -> RunScore:
    """Reads one driver summary: its findings, and the ones on a clean change, using the change list's entry for the change it names.

    `changes` is the list as `change_set_lib.load_change_set` returns it; left out, the file is read. Raises ValueError when
    the summary names no change or one the list does not have, and `ChangeSetError` (also a ValueError) when the list cannot be
    read; each message says which."""
    change = summary.get("change")
    if not isinstance(change, str) or not change:
        raise ValueError("the summary names no change, so there is no entry of the change list to read it against: it is not the output of "
                         "this pi_driver.py. Run the driver again")
    if changes is None:
        changes = changesets.load_change_set()
    entry = next((c for c in changes if c.change_id == change), None)
    if entry is None:
        raise ValueError(f"the summary's change {change!r} is not in the change list, which has {', '.join(c.change_id for c in changes)}")
    # A hand-edited file can hold anything here; a number or null reads as no text, not as a crash.
    text = summary.get("review_text")
    text = text if isinstance(text, str) else ""
    final_text = summary.get("final_text")
    final_text = final_text if isinstance(final_text, str) else ""
    stripped = text.lstrip()
    if not stripped:
        return RunScore(False, change, note="no review text: the review tool returned nothing")
    if stripped.startswith(REFUSAL_PREFIX):
        return RunScore(False, change, note="the review tool refused: " + stripped.splitlines()[0])
    if REVIEW_HEADER not in stripped.splitlines()[0] and not stripped.startswith(INCOMPLETE_PREFIX):
        # Not a review at all: Pi's own "Validation failed for tool ..." (the caller sent the call wrongly), "MCP request timed
        # out after 60000ms", or anything else the tool's result does not open with. A reviewer never ran, or never answered.
        return RunScore(False, change, note="no review ran: " + stripped.splitlines()[0][:90])
    findings = parse_review_text(text)
    # An INCOMPLETE REVIEW header means a reviewer's reply was unreadable or failed: a finding missing may be that, not the model's eye.
    incomplete = "INCOMPLETE REVIEW: a reviewer reported a problem, so a finding may be missing because of a failed reply" if stripped.startswith(INCOMPLETE_PREFIX) else ""
    note = "; ".join(part for part in (incomplete, session_problem(summary)) if part)
    return RunScore(
        readable=not note, change=change, clean_false_alarms=changesets.clean_findings(findings, entry),
        listed=[changesets.finding_text(finding) for finding in findings], findings=len(findings),
        final_repeats=final_repeats(final_text, findings), note=note,
    )


def one_line(summary: dict, score: RunScore) -> str:
    """The run as one row of `key=value` pairs. Use `--json` for the findings themselves."""
    return (
        f"change={score.change} stopped_by={summary.get('stopped_by')} readable={'yes' if score.readable else 'NO'} "
        f"clean_false_alarms={len(score.clean_false_alarms)} findings={score.findings} "
        f"review_calls={summary.get('review_calls')} review_errors={summary.get('review_errors')} "
        f"turns={summary.get('turns')} tool_calls={summary.get('tool_calls')} "
        f"seconds={summary.get('elapsed_seconds')} caller_repeated={score.final_repeats}/{score.findings}"
        + (f" ({score.note})" if score.note else "")
    )


def load_summary(source: str) -> Optional[dict]:
    """The driver's JSON from a file, or from stdin for `-`. None when it is not a JSON object.

    A file is decoded by its byte order mark: Windows PowerShell 5.1's `>` writes UTF-16, and some editors put a mark on
    UTF-8. Raises UnicodeDecodeError for a file in neither."""
    if source == "-":
        raw = sys.stdin.read()
    else:
        data = Path(source).read_bytes()
        raw = data.decode("utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig")
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Read one pi_driver.py JSON summary: did a review run, and which findings does it list.")
    parser.add_argument("summary", help="the driver's JSON output file, or - for stdin")
    parser.add_argument("--json", action="store_true", help="print the score as JSON instead of one line")
    args = parser.parse_args(argv)
    try:
        summary = load_summary(args.summary)
    except (OSError, UnicodeDecodeError) as exc:
        print(f"error: cannot read {args.summary}: {exc}", file=sys.stderr)
        return 2
    if summary is None:
        print(f"error: {args.summary} is not a JSON object (the driver prints one on stdout)", file=sys.stderr)
        return 2
    try:
        score = score_summary(summary)
    except ValueError as exc:  # no change, an unknown one, or a list that cannot be read (ChangeSetError): the message says which
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(asdict(score), indent=2) if args.json else one_line(summary, score))
    return 0


if __name__ == "__main__":
    sys.exit(main())
