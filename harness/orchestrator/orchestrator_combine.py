"""Judges each review session and combines one stage's usable results: the pure half of the harness's review pipeline.

One session runs ONE reviewer for one stage. This module says whether that reviewer's result can be used, and merges the
usable ones with the functions the review tool's own stages use (`collect_findings`, `combine`, `classify_answers`), so a
review run one reviewer at a time gives what the all-in-one review gives. The one rule that matters most: a reviewer that
failed must never read as a reviewer that found nothing.

It starts no session, loads no model, reads and writes no file (grounding reads through a function the caller gives) and
knows nothing about tests or the change list. `orchestrator_pipeline` does the ordering and the saving.

ORDER MATTERS. `collect_findings` merges in the order it is given findings, so the caller passes the usable sessions in
the review tool's own reviewer order (`orchestrator_memory.StageNeed.reviewers`), not in config order, and not in the
order the sessions happened to finish.

Standard library only, apart from the sibling libs.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "libs") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "libs"))

from classifier_reviewer_lib import MAX_CLASSIFIED_FINDINGS, Classified, classify_answers  # noqa: E402
from reasoning_reviewer_lib import collect_findings  # noqa: E402
from reviewer_files_lib import (  # noqa: E402
    MAX_LINE_NUMBER,
    classifier_answers,
    finding_from_dict,
    reasoning_findings,
    understanding_from_data,
    understanding_section,
    verifier_decisions,
)
from verifier_reviewer_lib import (  # noqa: E402
    CONFIRMED,
    MAX_VERIFIED_FINDINGS,
    REJECTED,
    UNCHECKED,
    Ungrounded,
    Verified,
    caching_reader,
    combine,
    flatten,
    ground_step,
)

from runway_defaults import STAGE_UNDERSTAND, STAGE_REASONING, STAGE_VERIFIER  # noqa: E402
from reviewer_understand_lib import UnderstandingReview  # noqa: E402
from reviewer_understand_merge_lib import merge_understandings, named_problem  # noqa: E402

# What became of one session.
USABLE = "usable"
FAILED = "failed"
STOPPED = "stopped"  # ended because the run was told to stop: neither a result nor a failure

# What became of one stage of one review.
COMBINED = "combined"
NOTHING_TO_CHECK = "nothing to check"  # skipped: nothing was left to pass to it
NO_USABLE_REVIEWER = "no usable reviewer"
MISMATCH = "verifiers disagree on the findings"  # their grounded lists differ: their decisions are dropped, and the findings go on unchecked
DEPENDENCY_FAILED = "skipped: an earlier stage has no result"
NOT_RUN = "not run"  # the run was stopped, or ended early, before this stage could be combined

# A stage's section of the results file is named after its type, except this one.
_SECTIONS = {STAGE_UNDERSTAND: "understanding"}

# A stage with one of these leaves the review without a result it was asked for.
INCOMPLETE_OUTCOMES = frozenset({NO_USABLE_REVIEWER, DEPENDENCY_FAILED, NOT_RUN})


class VerifierMismatch(Exception):
    """The verifiers do not list the same grounded findings in the same order, so their decisions cannot be matched up."""


@dataclass(frozen=True)
class SessionVerdict:
    """What became of one reviewer's session. A usable one carries its stage's section of the results file, with line
    numbers capped (see `_capped_section`), and its own entry in it; `entry` is None for a verifier that had nothing
    grounded to check."""

    reviewer: str
    status: str
    reason: str = ""
    section: Optional[dict] = None
    entry: Optional[dict] = None


@dataclass(frozen=True)
class StageResult:
    """One stage of one review: how it ended, what became of each reviewer (in the review tool's order) and what they
    reported. `problems` and `warnings` are said in the report and do not make the stage incomplete: it is complete
    when at least one reviewer was usable."""

    stage: str
    outcome: str
    reviewers: tuple = ()
    problems: tuple = ()
    warnings: tuple = ()
    error: str = ""

    @property
    def complete(self) -> bool:
        """A stage is complete when it has a result to pass on (see `INCOMPLETE_OUTCOMES`), which takes at least one
        usable reviewer. A reviewer that failed, or reported a problem, is named in `problems` and does not make
        the stage incomplete: the usable reviewers' results are what it passed on."""
        return self.outcome not in INCOMPLETE_OUTCOMES


# ---------------------------------------------------------------------------
# Judging one session
# ---------------------------------------------------------------------------


def judge_session(stage: str, reviewer: str, review_id: str, result: Any, *, error: Optional[str] = None,
                  stop_asked: bool = False, given: Optional[Sequence] = None,
                  rubric: Optional[Sequence[str]] = None) -> SessionVerdict:
    """Whether `reviewer`'s `stage` session gave a result that can be combined.

    `result` is the driver's `RunResult` (used by its shape); None when the session runner raised, and `error` then says
    what it raised. For a classifier session, `given` is the findings it was given (its answers refer to them by position,
    so a results file that lists others cannot be used) and `rubric` the names of the rubric's entries (each answer has to
    rate every one, once)."""

    def failed(reason: str) -> SessionVerdict:
        return SessionVerdict(reviewer, FAILED, reason)

    if error is not None or result is None:
        return failed(f"the session could not run: {error or 'it returned nothing'}")
    try:
        # Only when the run was told to stop: a session that says "stopped" otherwise has simply not passed.
        if stop_asked and result.stopped_by == "stopped":
            return SessionVerdict(reviewer, STOPPED, "the run was stopped")
        status = result.exit_status()
        if status != 0:
            return failed(_why_not_passed(result, status))
        files = [item for item in result.results if item.get("type") == stage]
        if not files:
            return failed(f"no results file of the {stage} review came back")
        if len(files) > 1:
            # Nothing says which call is the review (the names hold a random run id), and picking one could report no
            # findings when the other had some.
            return failed(f"the session saved {len(files)} results files of the {stage} review, and nothing says which "
                          "one is the review")
        if review_id and files[0].get("review_id") != review_id:
            return failed("its results file is not of this review (the review ID differs)")
        name = _SECTIONS.get(stage, stage)
        section = files[0].get(name)
        if not isinstance(section, dict):
            return failed(f"its results file has no {name} section")
        if stage == STAGE_UNDERSTAND:
            return _judge_understanding(reviewer, section)
        return _judge_section(stage, reviewer, _capped_section(section), given, rubric)
    except Exception as exc:  # the data comes out of a container: whatever shape it has, this reviewer alone fails
        return failed(f"its results do not have the expected shape ({type(exc).__name__}: {exc})")


def _why_not_passed(result: Any, status: int) -> str:
    parts = [f"the session did not pass (ended: {result.stopped_by}, exit status {status})"]
    calls, errors = result.review_calls, result.review_errors
    if calls and errors >= calls:
        parts.append("every review call returned an error")
        text = str(result.review_text).strip()
        if text:
            parts.append(text.splitlines()[0][:300])
    parts += [str(item) for item in (*result.call_errors, *result.failures)]
    return "; ".join(parts)


def _judge_understanding(reviewer: str, section: dict) -> SessionVerdict:
    """The understand stage's rules. It failed when it understood nothing: no group, or every group failed, which is the
    review tool's own rule. A missing or unchecked answer is a result, not a failure. One that failed keeps its section, since
    the merge of two reviewers is told of it (`combine_understanding`)."""
    if not all(isinstance(line, str) for key in ("problems", "warnings") for line in section[key]):
        raise TypeError("problems or warnings hold something other than text")
    groups = section["groups"]
    if not all(isinstance(group, dict) and isinstance(group["differences"], list) for group in groups):
        raise TypeError("a group is not as the review tool saves it")
    understanding_from_data(section, reviewer)  # read here, so a section that cannot be merged fails this reviewer alone
    if not any(group["failed"] is not True for group in groups):
        said = [*section["problems"], *(line for group in groups for line in group["problems"])]
        return SessionVerdict(reviewer, FAILED, "it understood nothing" + (f": {str(said[0])[:300]}" if said else ""), section=section)
    return SessionVerdict(reviewer, USABLE, section=section)


def _judge_section(stage: str, reviewer: str, section: dict, given: Optional[Sequence],
                   rubric: Optional[Sequence[str]]) -> SessionVerdict:
    """The rules that look inside the results: a session can pass while its reviewer failed."""

    def failed(reason: str) -> SessionVerdict:
        return SessionVerdict(reviewer, FAILED, reason)

    # Read everything combining will read, here, so bad data fails this reviewer and not the whole stage later.
    listed: list = []
    if stage != STAGE_REASONING:
        listed = [finding_from_dict(item) for item in section["findings"]]
    for item in section.get("ungrounded", []):
        finding_from_dict(item["finding"])
        str(item["reason"])
    for key in ("errors", "warnings"):
        if not all(isinstance(line, str) for line in section[key]):
            raise TypeError(f"{key} holds something other than text")
    if given is not None and listed != list(given):
        return failed("its results list other findings than it was given")

    entries = [entry for entry in section["reviewers"] if entry["name"] == reviewer]
    if len(entries) > 1:
        return failed("its results hold more than one entry for the reviewer")
    if not entries:
        # With nothing grounded the review tool returns before it asks any verifier, so there is no entry to have.
        if stage == STAGE_VERIFIER and not listed:
            return SessionVerdict(reviewer, USABLE, section=section)
        return failed("its results hold no entry for the reviewer, although there was something to check")
    entry = entries[0]
    if "error" in entry:
        return failed(str(entry["error"]))
    if entry["requests"] > 0 and entry["readable"] <= 0:
        return failed(f"it sent {entry['requests']} request(s) and got no readable reply")

    if stage == STAGE_REASONING:
        reasoning_findings(entry)
    elif stage == STAGE_VERIFIER:
        decisions = verifier_decisions(entry)
        _check_positions(decisions, len(listed))
        _check_positions(entry["gave_up"], len(listed))
        if any(decision.verdict not in (CONFIRMED, REJECTED) for decision in decisions.values()):
            raise ValueError("a verdict is neither confirmed nor rejected")
    else:
        answers = classifier_answers(entry)
        _check_positions(answers, len(listed))
        for answer in answers.values():
            # An entry left out would be averaged as 0, "does not fit", and one rated twice would be counted twice.
            if rubric is not None and sorted(rating.entry for rating in answer.ratings) != sorted(rubric):
                return failed("an answer does not rate each entry of the rubric once")
            for rating in answer.ratings:
                if isinstance(rating.probability, bool) or not isinstance(rating.probability, (int, float)):
                    raise TypeError("a probability is not a number")
    return SessionVerdict(reviewer, USABLE, section=section, entry=entry)


def _check_positions(positions, count: int) -> None:
    for position in positions:
        if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < count:
            raise ValueError(f"a position is outside the {count} finding(s) listed")


def _capped(finding: object) -> object:
    """A finding dict with line numbers no larger than the findings file allows.

    The reply parser takes any line number a model writes, and the all-in-one review passes it on in memory; reading it
    back from a file refuses one above the limit, which would fail every verifier over one invented number. Capping keeps
    the order of the two numbers, and where a quote occurs more than once the occurrence nearest the claim stays the same
    for any real file.

    ONE EXCEPTION to matching the all-in-one review: two findings of one file and class whose ranges are apart only above
    the limit come to overlap once capped, so the merged reasoning findings hold one (the other claim kept as its
    alternate) where the tool lists two. The verifier gets capped numbers either way, and checks each claim."""
    if not isinstance(finding, dict):
        return finding  # left for the reader to refuse
    capped = dict(finding)
    for key in ("line_start", "line_end"):
        value = capped.get(key)
        if isinstance(value, int) and value > MAX_LINE_NUMBER:
            capped[key] = MAX_LINE_NUMBER
    if isinstance(capped.get("alternates"), list):
        capped["alternates"] = [_capped(item) for item in capped["alternates"]]
    return capped


def _capped_section(section: dict) -> dict:
    """`section` with every finding in it capped, wherever a results file holds one."""
    capped = dict(section)
    if isinstance(capped.get("findings"), list):
        capped["findings"] = [_capped(item) for item in capped["findings"]]
    if isinstance(capped.get("ungrounded"), list):
        capped["ungrounded"] = [
            {**item, "finding": _capped(item.get("finding"))} if isinstance(item, dict) else item
            for item in capped["ungrounded"]
        ]
    if isinstance(capped.get("reviewers"), list):
        capped["reviewers"] = [
            {**entry, "findings": [_capped(item) for item in entry["findings"]]}
            if isinstance(entry, dict) and isinstance(entry.get("findings"), list) else entry
            for entry in capped["reviewers"]
        ]
    return capped


# ---------------------------------------------------------------------------
# Combining a stage
# ---------------------------------------------------------------------------


def stage_notes(verdicts: Sequence[SessionVerdict]) -> tuple:
    """`(problems, warnings)` of a stage: why each failed reviewer failed and what each usable one reported, in the
    reviewers' order. A warning several reviewers report is listed once; with two understand reviewers each line names its own."""
    problems: list = []
    warnings: list = []
    for verdict in verdicts:
        if verdict.status == FAILED:
            problems.append(f"reviewer {verdict.reviewer!r}: {verdict.reason}")
        elif verdict.status == USABLE and verdict.section is not None:
            section = verdict.section
            if "groups" in section:
                # The understand stage's problems are what it could not answer: said, and no reason to call the review incomplete.
                found = [*section["warnings"], *section["problems"],
                         *(str(line) for group in section["groups"] for line in group.get("problems", ()))]
                if len(verdicts) > 1:
                    found = [named_problem(verdict.reviewer, line) for line in found]
            else:
                problems.extend(section["errors"])
                found = section["warnings"]
            warnings.extend(line for line in found if line not in warnings)
    return tuple(problems), tuple(warnings)


def _section_of(verdict: SessionVerdict) -> dict:
    if verdict.section is None:
        raise ValueError(f"reviewer {verdict.reviewer!r} has no usable result to combine")
    return verdict.section


def combine_understanding(verdicts: Sequence[SessionVerdict]) -> dict:
    """What the understand stage passes on, from every reviewer's verdict in the reviewers file's order, at least one of them usable:
    with one reviewer its own section, as it saved it; with two, their merge. A reviewer that failed is part of the merge, as it is in
    the review tool: with its section when it saved one, else as a review with no groups and its problem."""
    if len(verdicts) == 1:
        return _section_of(verdicts[0])
    reviews = [
        UnderstandingReview(reviewer=verdict.reviewer, problems=[verdict.reason]) if verdict.section is None
        else understanding_from_data(verdict.section, verdict.reviewer)
        for verdict in verdicts
    ]
    return understanding_section(merge_understandings(reviews))


def combine_reasoning(usable: Sequence[SessionVerdict]) -> list:
    """The reasoning stage's findings: each usable reviewer's own, merged by `collect_findings`, in the order a following
    stage takes them."""
    collected: list = []
    for verdict in usable:
        _section_of(verdict)
        collected.extend(reasoning_findings(verdict.entry or {}))
    return [finding for group in collect_findings(collected) for finding in group.findings]


def combine_verification(usable: Sequence[SessionVerdict]) -> tuple:
    """`(verified, ungrounded)`: what the usable verifiers make of each finding, as the review tool's `Verified` items.

    Every verifier grounds the findings itself and its decisions refer to its own list by position, so the lists must be
    the same. Raises VerifierMismatch when they are not."""
    if not usable:
        raise ValueError("there is no usable verifier to combine")
    first = _section_of(usable[0])
    listed = [finding_from_dict(item) for item in first["findings"]]
    for verdict in usable[1:]:
        other = [finding_from_dict(item) for item in _section_of(verdict)["findings"]]
        if other != listed:
            raise VerifierMismatch(
                f"verifier {verdict.reviewer!r} lists {len(other)} grounded finding(s) and {usable[0].reviewer!r} "
                f"lists {len(listed)}" + (", but not the same ones in the same order" if len(other) == len(listed) else "")
            )
    asked = [(verifier_decisions(v.entry), set(v.entry["gave_up"])) for v in usable if v.entry is not None]
    verified = []
    for position, finding in enumerate(listed):
        decisions = tuple(given[position] for given, _gave_up in asked if position in given)
        status = combine(decisions)
        note = ""
        # The review tool's own notes for an unchecked finding.
        if status == UNCHECKED:
            if position >= MAX_VERIFIED_FINDINGS:
                note = "not sent to the verifiers (over the limit)"
            elif any(position in gave_up for _given, gave_up in asked):
                note = "a verifier used up its tool calls or its room for their results and gave no usable verdict"
            else:
                note = "no verifier gave a usable answer"
        verified.append(Verified(finding, status, decisions, note))
    ungrounded = [Ungrounded(finding_from_dict(item["finding"]), item["reason"]) for item in first.get("ungrounded", [])]
    return verified, ungrounded


def drop_verification(usable: Sequence[SessionVerdict], why: str) -> tuple:
    """`(verified, ungrounded)` for verifiers whose lists differ (`VerifierMismatch`): none of their decisions is used, so
    every finding the first usable verifier grounded goes on as unchecked, with `why` as its note.

    AI Notes: taking the first verifier's list was a choice made without the verifiers' agreement on it. If it needs
    revisiting, ground the reasoning stage's findings again here with the file reader (`ground_unverified`, which the
    pipeline already uses for a run with no verifier stage; it needs `reader_for`) and pass those on as unchecked, so
    no verifier's list decides what the classifier is given."""
    first = _section_of(usable[0])
    verified = [Verified(finding_from_dict(item), UNCHECKED, note=why) for item in first["findings"]]
    ungrounded = [Ungrounded(finding_from_dict(item["finding"]), item["reason"]) for item in first.get("ungrounded", [])]
    return verified, ungrounded


def ground_unverified(findings: Sequence, read_file: Callable[[str], Optional[str]]) -> tuple:
    """`(verified, ungrounded)` for a run with no verifier stage: the review tool still drops a finding whose quoted code
    is not in the file, and corrects line numbers, before it hands anything to the classifier. No model is needed.

    `read_file(path)` gives a changed file's text as reviewed, or None."""
    grounded, ungrounded = ground_step(findings, caching_reader(read_file))
    return [Verified(finding, UNCHECKED, note="no verifier is active") for finding in grounded], ungrounded


def classification_inputs(verified: Sequence) -> tuple:
    """`(findings, statuses)` to give the classifiers: every finding not rejected, one per claim, since the classifier
    takes one claim at a time."""
    findings: list = []
    statuses: list = []
    for item in verified:
        if item.status != REJECTED:
            units = flatten(item.finding)
            findings.extend(units)
            statuses.extend([item.status] * len(units))
    return findings, statuses


def combine_classification(findings: Sequence, statuses: Sequence[str], usable: Sequence[SessionVerdict],
                           rubric: Sequence) -> list:
    """The review tool's `Classified` item for each finding the classifiers were given: each usable classifier's
    probabilities, averaged by `classify_answers` against the config's rubric."""
    given_by = [classifier_answers(v.entry) for v in usable if v.entry is not None]
    classified = []
    for position, (finding, status) in enumerate(zip(findings, statuses, strict=True)):
        given = tuple(answers[position] for answers in given_by if position in answers)
        decided = classify_answers(given, rubric)
        note = ""
        if position >= MAX_CLASSIFIED_FINDINGS:
            note = "not sent to the classifiers (over the limit)"
        elif decided.status == UNCHECKED:
            note = "no classifier gave a usable answer"
        classified.append(Classified(
            finding, decided.status, status, decided.entry, decided.level, decided.confidence,
            overlap=decided.overlap, overlapping=decided.overlapping, scores=decided.scores, classifications=given,
            note=note,
        ))
    return classified
