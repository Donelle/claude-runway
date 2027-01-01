"""What a harness run came to: what each review raised, the comparison with a baselines file, and the report.

`build` makes the report as data and `write` saves it in the run's folder as `report.json` and `report.md`. The folder is
outside everything a container can see, which it must be: a model that could read earlier reports would see what earlier reviews found.

NOTHING HERE SAYS WHICH KNOWN DEFECT A FINDING FOUND. A finding's line range says where a model looked, not what it claimed, so
crediting by line would give a defect to any finding on nearby lines. The report keeps every finding whole, with what each
stage made of it (verifier status, classified rubric entry, level and average probability), for whoever judges them; the one
count that needs no judging is the findings on the clean changes. It also shows what the understand stage answered,
for a person to read: nothing scores those answers. What the stage is for is measured by the defects found with and without
it.

THE RULE THAT MATTERS MOST: something that was not measured is NEVER shown as nothing found. A reviewer that failed, a
stage with no usable reviewer, verifiers that disagreed and a stage that never ran are "not counted", with the reason. A
stage skipped because nothing was left to check is a real empty result. A count from a stage that lost a reviewer, or in
which one reported a problem, is marked partial.

A RUN WITH NO REASONING STAGE starts from fixed findings, so it raises nothing: it has no count before verification (a
verifier run counts what stands, a classifier run counts nothing). It has CHECKS instead, which are about the code and
not about how good a model is: every review ran with no stage errors; grounding kept every valid quote and dropped each
wrong one; every finding given to a classifier got a usable answer; and each average repeated from run to run. A failed
check makes a complete run incomplete.

COUNTS, for each review: BEFORE verification, every finding the usable reasoning reviewers raised, with the lines they
raised it with, a repeat counted once; for each reasoning reviewer, its own findings; and, only when a verifier stage
ran, AFTER it, everything not rejected.

A finding's text comes out of a container, so it is kept to one printable line wherever it is printed.

Standard library only, apart from the harness's own modules and libs.
"""

import hashlib
import json
import os
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _directory in (REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator", HERE, HERE / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as changesets  # noqa: E402
# The four below are in `harness/orchestrator/`, which is put on sys.path just above.
import orchestrator_combine as combining  # noqa: E402  # pyright: ignore[reportMissingImports]
import orchestrator_control as control  # noqa: E402  # pyright: ignore[reportMissingImports]
import orchestrator_memory as memory  # noqa: E402  # pyright: ignore[reportMissingImports]
import orchestrator_models as models  # noqa: E402  # pyright: ignore[reportMissingImports]
from orchestrator_config import BASELINES_SUFFIX, LiveTest  # noqa: E402
from codebase_reviewer_config_lib import sampling_keys, sampling_texts, thinking_texts  # noqa: E402
from reviewer_files_lib import finding_to_dict, reasoning_findings  # noqa: E402
from verifier_reviewer_lib import REJECTED, flatten  # noqa: E402
from runway_defaults import STAGE_UNDERSTAND, STAGE_REASONING, STAGE_VERIFIER, STAGE_CLASSIFIER  # noqa: E402

REPORT_JSON = "report.json"
REPORT_MD = "report.md"
# The bars a live baselines file's `expect` may hold, by the key it is written with, and the figure of this run's totals it
# limits. A `min_` bar is a floor, a `max_` bar a ceiling. Only what needs no judging: the findings on the clean changes.
BARS = {
    "max_clean_false_positives": "clean_false_positives_max",
}
_MEASURED_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CLAIM_CHARS = 300
# How far the same finding's average for the same rubric entry may differ between runs. The averages are read from token
# probabilities, not from a sampled token, and at temperature 0 in practice repeat to about a thousandth.
REPEAT_TOLERANCE = 0.1
# The names of the checks of a run with no reasoning stage.
NO_STAGE_ERRORS = "every review ran with no stage errors"
QUOTES = "grounding kept every valid quote and dropped each wrong one"
ANSWERS = "every finding given to the classifiers got a usable answer"
REPEATS = f"each average repeats from run to run (within {REPEAT_TOLERANCE:g})"


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------


def _wording(claim: str) -> str:
    """A claim's text with case, spacing and a closing full stop set aside."""
    return " ".join(claim.casefold().split()).rstrip(".")


def _repeats(finding, other) -> bool:
    """Whether two findings are one claim reported twice (one reviewer on two chunks, or two reviewers agreeing): the
    same file, class and wording, over lines that overlap."""
    return ((finding.file, finding.cls, _wording(finding.claim)) == (other.file, other.cls, _wording(other.claim))
            and finding.line_start <= other.line_end and other.line_start <= finding.line_end)


def without_repeats(findings: Sequence) -> list:
    """`findings` as they are to be counted: each keeps the lines it was reported with, and a repeat of an earlier one is
    left out."""
    kept: list = []
    for finding in findings:
        if not any(_repeats(finding, earlier) for earlier in kept):
            kept.append(finding)
    return kept


def not_scored(why: str) -> dict:
    """A count that was not made, and why. (`scored` is the key's name in report.json; it means "counted".)"""
    return {"scored": False, "why": why}


def _raised(findings: Sequence, change: changesets.Change, partial: bool) -> dict:
    claims = without_repeats(findings)
    return {"scored": True, "partial": partial, "claims": len(claims),
            "clean_false_positives": changesets.clean_findings(claims, change)}


# Said wherever a count that is "partial" is not used: the run is complete, but a stage that fed it lost something.
PARTIAL_WHY = "a reviewer was lost or reported a problem in a stage that fed it, so findings may be missing"


def _lost_something(stage: combining.StageResult) -> bool:
    """Whether a stage lost a reviewer or had a problem reported, so what it passed on may be short."""
    return bool(stage.problems) or any(verdict.status != combining.USABLE for verdict in stage.reviewers)


def _reviewer_score(verdict: Optional[combining.SessionVerdict], change: changesets.Change) -> dict:
    if verdict is None:
        return not_scored("it did not run")
    if verdict.status != combining.USABLE:
        return not_scored(f"{verdict.status}: {verdict.reason}")
    partial = bool(verdict.section and verdict.section.get("errors"))
    return _raised(reasoning_findings(verdict.entry or {}), change, partial)


def score_review(review, change: changesets.Change, reasoning_reviewers: Sequence[str]) -> dict:
    """`{"before": score, "after": score or None, "reviewers": {name: score}}` of one `ReviewResult`. `after` is None
    when the run has no verifier stage: findings that were only grounded for a classifier are not "after verification".
    `before` is None when the run has no reasoning stage: nothing was raised, so there is nothing to score there."""
    reasoning = review.stage(STAGE_REASONING)
    verdicts = {verdict.reviewer: verdict for verdict in (reasoning.reviewers if reasoning else ())}
    per_reviewer = {name: _reviewer_score(verdicts.get(name), change) for name in reasoning_reviewers}
    if reasoning is None:  # a stage of the run that did not run still has a result, so this one was never selected
        before = None
    elif reasoning.outcome != combining.COMBINED:
        before = not_scored(f"the reasoning stage: {reasoning.outcome}")
    else:
        raised: list = []
        for verdict in reasoning.reviewers:
            if verdict.status == combining.USABLE:
                raised.extend(reasoning_findings(verdict.entry or {}))
        before = _raised(raised, change, _lost_something(reasoning))
    verifier = review.stage(STAGE_VERIFIER)
    partial = before is not None and bool(before.get("partial"))
    if verifier is None:
        after = None
    elif before is not None and not before["scored"]:
        after = not_scored(before["why"])
    elif verifier.outcome == combining.COMBINED:
        standing = [item.finding for item in review.verification or () if item.status != REJECTED]
        after = _raised(standing, change, partial or _lost_something(verifier))
    elif verifier.outcome == combining.NOTHING_TO_CHECK:
        after = _raised([], change, partial)
    else:
        after = not_scored(f"the verifier stage: {verifier.outcome}")
    return {"before": before, "after": after, "reviewers": per_reviewer}


def totals(changes: Sequence, scored_reviews: Sequence, runs: int) -> dict:
    """The per-run averages of `scored_reviews`, a `(change, count)` for each review that should have one, and as
    `clean_false_positives_max` the findings on clean changes in the run that raised the most. Not counted
    unless every change was counted `runs` times: an average over what happens to be there would pass for a result."""
    by_change: dict = {change.change_id: [] for change in changes}
    missing = []
    partial = False
    for change, count in scored_reviews:
        if count is None or not count["scored"]:
            missing.append(change)
            continue
        partial = partial or count["partial"]
        by_change[change].append(count)
    short = sorted(change for change, found in by_change.items() if len(found) != runs)
    if missing or short:
        return not_scored(f"not every review was counted (short: {', '.join(short or sorted(set(missing)))})")
    every = [count for found in by_change.values() for count in found]
    return {"scored": True, "partial": partial, "runs": runs,
            "claims": sum(count["claims"] for count in every) / runs,
            "clean_false_positives": sum(len(count["clean_false_positives"]) for count in every) / runs,
            # Each change's counts are in run order, so the n-th of each is the n-th run.
            "clean_false_positives_max": max(sum(len(found[number]["clean_false_positives"]) for found in by_change.values())
                                             for number in range(runs))}


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def _not_compared(why: str) -> dict:
    return {"compared": False, "why": why}


def _measured(value: object) -> bool:
    found = _MEASURED_DATE.match(str(value))
    if not found:
        return False
    try:
        date.fromisoformat(found.group(0))
    except ValueError:
        return False
    return True


def _bar(name: str, limit: float, got: float) -> dict:
    return {"bar": name, "limit": limit, "got": got, "passed": got >= limit if name.startswith("min_") else got <= limit}


def baselines_path(config_path: Path) -> Path:
    """Where a config's baselines file is: beside it, named after it."""
    return Path(config_path).with_name(Path(config_path).stem + BASELINES_SUFFIX)


def read_baselines(path: Path) -> tuple:
    """`(data, "")` of a baselines file of a measured live run, or `(None, why it cannot be compared with)`."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        # The config's own file is the usual one; a file named by hand is checked for before this.
        return None, "the config has no baselines file"
    except (OSError, ValueError) as exc:
        return None, f"{path.name} cannot be read ({type(exc).__name__}: {exc})"
    if not isinstance(data, dict) or data.get("runType") != "live":
        return None, f"{path.name} is not for a live run"
    if not _measured(data.get("measured")):
        return None, f"{path.name} has no measured date (it says {data.get('measured')!r})"
    return data, ""


def measured_on_other(path: Path, data: Mapping, changes: Sequence) -> str:
    """Why the file's numbers are not about `changes`, the ones this run reviewed: "" when they are, commit for commit and
    defect for defect."""
    try:
        counted_on = changesets.parse_change_set(data.get("metadata"))
    except changesets.ChangeSetError as exc:
        return f"{path.name}: {exc}"
    theirs, ours = {c.change_id: c for c in counted_on}, {c.change_id: c for c in changes}
    if set(theirs) != set(ours):
        return f"its numbers were counted on {', '.join(sorted(theirs))}, and this run scored {', '.join(sorted(ours))}"
    if theirs != ours:
        return "its commits or defects differ from the change list's, so its numbers were counted differently"
    return ""


def reviewed_other_commits(report: Mapping, changes: Sequence) -> str:
    """Why the change list no longer says what the run reviewed: "" when each change it reviewed is still at the commit its
    report names."""
    commits = report["run"].get("commits")
    if not isinstance(commits, dict):
        return "the run's report does not say which commits it reviewed, so run it again"
    now = {change.change_id: change.commit for change in changes}
    moved = [name for name in report["run"]["changes"] if commits.get(name) is None or commits[name] != now.get(name)]
    return f"the change list no longer has the commit the run reviewed for {', '.join(moved)}" if moved else ""


def compare_baselines(config_path: Path, status: str, changes: Sequence, before: dict, after: Optional[dict]) -> dict:
    """The bars of the config's baselines file against this run's totals, or why they are not compared. Bars apply to
    what stands after verification when a verifier ran, else to before it. They are compared only for a complete run of
    exactly the changes, with exactly the defects, that the file's bars were counted on, and a bar on clean changes only
    when one of those changes is clean. A missed bar is only
    reported: it does not change how the run ended."""
    path = baselines_path(config_path)
    data, why = read_baselines(path)
    if data is None:
        return _not_compared(why)
    expect = data.get("expect")
    if expect is None and data.get("defects"):
        # Which defects were found is not known here: only a judge says it.
        return _not_compared(f"{path.name} counts the known defects found, which `orchestrate.py judge` compares")
    if not isinstance(expect, dict) or not expect:
        return _not_compared(f"{path.name} has no bars")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in expect.values()):
        return _not_compared(f"{path.name} has a bar that is not a number")
    unknown = sorted(set(expect) - set(BARS))
    if unknown:
        # A key no live run reads would never be applied, and the run would pass without anything saying so.
        return _not_compared(f"{path.name}: 'expect' has {unknown}, which is not a live bar (they are {sorted(BARS)})")
    other = measured_on_other(path, data, changes)
    if other:
        return _not_compared(other)
    if status != control.COMPLETE:
        return _not_compared(f"the run is {status}, not complete")
    if "max_clean_false_positives" in expect and not any(change.clean for change in changes):
        # With no clean change reviewed the count is always 0, so the bar would pass without testing anything.
        return _not_compared("its bar counts findings on clean changes, and this run reviews no clean change")
    on, measured_on = (after, "after verification") if after is not None else (before, "before verification")
    if on is None:
        return _not_compared("the run raises no findings and has no verifier stage, so nothing is counted")
    if not on["scored"]:
        return _not_compared(f"there is no count {measured_on}: {on['why']}")
    if on["partial"]:
        # A run that lost a reviewer is complete, but its counts may be short, so a bar on them would pass for a result.
        return _not_compared(f"the count {measured_on} may be short: {PARTIAL_WHY}")
    bars = [_bar(name, expect[name], on[figure]) for name, figure in BARS.items() if name in expect]
    return {"compared": True, "measured": str(data["measured"]), "model": str(data.get("model", "")), "on": measured_on,
            "bars": bars, "passed": all(bar["passed"] for bar in bars)}


# ---------------------------------------------------------------------------
# The checks of a run with no reasoning stage
# ---------------------------------------------------------------------------


def _check(name: str, problems: Sequence[str], detail: str = "") -> dict:
    return {"check": name, "passed": not problems, "detail": "; ".join(problems) or detail}


def _not_checked(name: str, why: str) -> dict:
    return {"check": name, "passed": None, "detail": why}


def _units(test: LiveTest, change: str) -> list:
    """Each claim a review of `change` was given, as grounding takes them: one per claim."""
    return [unit for finding in test.supplied[change].findings for unit in flatten(finding)]


def _quote_problems(test: LiveTest, listed: Sequence[dict]) -> list:
    problems: list = []
    for item in listed:
        key, change, result = item["key"], item["change"], item["result"]
        if result is None or result["verification"] is None:
            problems.append(f"{key}: there is no verification result")
            continue
        wanted = set(test.must_drop.get(change, ()))
        given = [unit.claim for unit in _units(test, change)]
        expected = Counter(given)
        dropped = {row["finding"]["claim"]: row["reason"] for row in result["ungrounded"]}
        found = Counter(row["finding"]["claim"] for row in (*result["ungrounded"], *result["verification"]))
        for claim in given:
            if claim in wanted and claim not in dropped:
                problems.append(f"{key}: not dropped, although its quote is wrong: {one_line(claim, 80)}")
            elif claim not in wanted and claim in dropped:
                problems.append(f"{key}: dropped ({one_line(dropped[claim], 80)}): {one_line(claim, 80)}")
            elif claim not in found:
                problems.append(f"{key}: not in the results at all: {one_line(claim, 80)}")
        # Nothing else is in the results either: each claim as often as it was given, kept and dropped together.
        problems += [f"{key}: {found[claim]} time(s) in the results, given {expected[claim]}: {one_line(claim, 80)}"
                     for claim in found if found[claim] != expected[claim]]
    return problems


def _nothing_to_classify(item: Mapping) -> bool:
    """Whether the review's classifier stage was skipped because the verifier stage before it left nothing."""
    stages = {stage["stage"]: stage["outcome"] for stage in item["result"]["stages"]} if item["result"] else {}
    return stages.get(STAGE_CLASSIFIER) == combining.NOTHING_TO_CHECK


def _answer_problems(test: LiveTest, listed: Sequence[dict]) -> list:
    problems: list = []
    for item in listed:
        key, result = item["key"], item["result"]
        if _nothing_to_classify(item):
            continue
        if result is None or result["classification"] is None:
            problems.append(f"{key}: there is no classification result")
            continue
        rows = result["classification"]
        # What the classifiers were given: the file's findings when they are first, else what the verifier did not reject.
        if test.stages[0] == STAGE_CLASSIFIER:
            given = [unit.claim for unit in _units(test, item["change"])]
        else:
            given = [row["finding"]["claim"] for row in result["verification"] or () if row["status"] != REJECTED]
        if len(rows) != len(given):
            problems.append(f"{key}: {len(rows)} answer(s) for {len(given)} finding(s)")
        elif Counter(row["finding"]["claim"] for row in rows) != Counter(given):
            problems.append(f"{key}: the answers are not for the findings given to the classifiers")
        problems += [f"{key}: no usable answer for: {one_line(row['finding']['claim'], 80)}"
                     for row in rows if row["status"] not in ("classified", "unclassified")]
    return problems


def _repeat_check(test: LiveTest, listed: Sequence[dict]) -> dict:
    """Whether each finding's average for each rubric entry came out the same from run to run. Matched by claim: what a
    verifier stage lets through can differ between runs."""
    if test.runs < 2:
        return _not_checked(REPEATS, "there is one run: give --runs 2 or more")
    averages: dict = {}
    for item in listed:
        for row in (item["result"] or {}).get("classification") or ():
            for entry, mean in row["scores"].items():
                averages.setdefault((item["change"], row["finding"]["claim"], entry), []).append(mean)
    compared = {key: values for key, values in averages.items() if len(values) > 1}
    if not compared:
        return _check(REPEATS, ["no average was there in two runs, so nothing was compared"])
    differ = [f"{change}, {entry}, {one_line(claim, 60)}: {', '.join(f'{value:.4f}' for value in values)}"
              for (change, claim, entry), values in compared.items() if max(values) - min(values) > REPEAT_TOLERANCE]
    return _check(REPEATS, differ, f"{len(compared)} average(s) compared over {test.runs} runs")


def _stage_errors(item: Mapping) -> list:
    """What went wrong in a review of a run with no reasoning stage. A stage is complete with one usable reviewer, so the
    review's `complete` does not say that every reviewer worked: a failed reviewer, a problem and verifiers that disagree
    are all errors of the code under test here, whatever the review went on to pass."""
    result = item["result"]
    if result is None:
        return [f"{item['key']}: it did not run"]
    problems = [f"{item['key']}: the review is not complete"] if not result["complete"] else []
    for stage in result["stages"]:
        name = stage["stage"]
        problems += [f"{item['key']}: {name}: {problem}" for problem in stage["problems"]]
        problems += [f"{item['key']}: {name}: reviewer {verdict['reviewer']!r}: {verdict['status']}: {verdict['reason']}"
                     for verdict in stage["reviewers"] if verdict["status"] != combining.USABLE]
        if stage["outcome"] == combining.MISMATCH:
            problems.append(f"{item['key']}: {name}: the verifiers' lists of grounded findings differ")
    return problems


def code_checks(test: LiveTest, status: str, listed: Sequence[dict]) -> list:
    """The checks of a run with no reasoning stage, as `{"check", "passed", "detail"}`; none for any other run.
    `passed` is None when it was not checked. `listed` is the report's reviews."""
    if STAGE_REASONING in test.stages:
        return []
    names = [NO_STAGE_ERRORS]
    names += [QUOTES] if test.stages[0] == STAGE_VERIFIER else []
    names += [ANSWERS, REPEATS] if STAGE_CLASSIFIER in test.stages else []
    never_ran = {control.STOPPED: "the run was stopped", control.COULD_NOT_START: "the run could not start"}
    if status in never_ran:
        return [_not_checked(name, never_ran[status]) for name in names]
    checks = [_check(NO_STAGE_ERRORS, [problem for item in listed for problem in _stage_errors(item)])]
    if QUOTES in names:
        expected = sum(len(test.must_drop.get(item["change"], ())) for item in listed)
        checks.append(_check(QUOTES, _quote_problems(test, listed),
                             f"{expected} wrong quote(s) expected to be dropped"))
    if ANSWERS in names:
        if all(_nothing_to_classify(item) for item in listed):  # no classifier was asked anything
            checks += [_not_checked(name, "nothing reached a classifier") for name in (ANSWERS, REPEATS)]
        else:
            answered = sum(len((item["result"] or {}).get("classification") or ()) for item in listed)
            checks.append(_check(ANSWERS, _answer_problems(test, listed), f"{answered} answer(s) looked at"))
            checks.append(_repeat_check(test, listed))
    return checks


def check_text(check: Mapping) -> str:
    """One check in a line, for the report and the command line."""
    said = "not checked" if check["passed"] is None else "passed" if check["passed"] else "FAILED"
    return f"{said}: {check['check']}" + (f" ({one_line(check['detail'], 600)})" if check["detail"] else "")


# ---------------------------------------------------------------------------
# What the sessions saved
# ---------------------------------------------------------------------------


_COUNTS = ("requests", "replies", "readable")


def _entry_counts(result: object, stage: str, reviewer: str) -> dict:
    """The reviewer's counts in a saved result; {} for any shape that does not hold them (it came out of a container)."""
    try:
        for item in result["results"]:  # pyright: ignore[reportIndexIssue]
            for entry in item.get(stage, {}).get("reviewers", []):
                if entry.get("name") == reviewer:
                    return {key: entry[key] for key in _COUNTS if isinstance(entry.get(key), int)}
    except (AttributeError, KeyError, TypeError):
        pass
    return {}


def _session_counts(result: object, stage: str, reviewer: str) -> dict:
    """A session's counts: those of its saved review result, else those of the relay's record, which a killed session has
    too. A count that neither gives is left out: it is not known, which is not 0. The record does not say which replies
    the reviewer could read, so `readable` is known from it only when nothing was replied."""
    counts = _entry_counts(result, stage, reviewer)
    if counts:
        return counts
    recorded = result.get("relay_counts") if isinstance(result, dict) else None
    if not isinstance(recorded, dict):
        return {}
    counts = {key: recorded[key] for key in ("requests", "replies") if isinstance(recorded.get(key), int)}
    if counts.get("replies") == 0:
        counts["readable"] = 0
    return counts


def read_sessions(folder: Path) -> tuple:
    """`(sessions, problems)`: what each saved session file under the run's findings says, in file order."""
    sessions: list = []
    problems: list = []
    root = Path(folder) / control.FINDINGS_FOLDER
    for path in sorted(root.glob("**/sessions/*.json")):
        # No `is_file` filter first: on Python 3.14 it is False for a file that may not be looked at, which would drop
        # that session without a word. Whatever cannot be read is said.
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            asked, result = data["request"], data["result"]
            seconds = result.get("elapsed_seconds") if isinstance(result, dict) else None
            session = {
                "review": asked["review"], "stage": asked["stage"], "reviewer": asked["reviewer"],
                "model": asked["model"], "status": data["verdict"]["status"], "reason": data["verdict"]["reason"],
                "seconds": seconds if isinstance(seconds, (int, float)) else None, "error": data.get("error"),
                "file": path.relative_to(folder).as_posix(),
            }
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"{path.name} cannot be read ({type(exc).__name__}: {exc})")
            continue
        session.update(_session_counts(result, session["stage"], session["reviewer"]))
        if isinstance(result, dict) and "servers_not_offered" in result:
            session["servers_not_offered"] = result["servers_not_offered"]
        sessions.append(session)
    return sessions, problems


def server_table(names: Sequence[str], sessions: Sequence[dict]) -> list:
    """One row for each MCP server the config gives the calling model: in how many of the sessions that ran its tools were never
    offered to it, and for how many that is not known. Names only, since an entry can hold a secret."""
    told = [session["servers_not_offered"] for session in sessions if "servers_not_offered" in session]
    return [{"server": name, "sessions": len(told), "not_offered": sum(1 for missing in told if missing and name in missing),
             "unknown": sum(1 for missing in told if missing is None)} for name in names]


def _server_lines(rows: Sequence[Mapping]) -> list:
    lines = []
    for row in rows:
        said = f"MCP server {row['server']!r}: "
        if row["not_offered"]:
            lines.append(f"{said}none of its tools reached the calling model in {row['not_offered']} of {row['sessions']} session(s)"
                         + (f" (not known for {row['unknown']})" if row["unknown"] else ""))
        elif row["unknown"]:  # silence would read as "its tools were there"
            lines.append(f"{said}whether its tools reached the calling model is not known for {row['unknown']} of "
                         f"{row['sessions']} session(s)")
    return lines


def reviewer_table(demand: memory.Demand, sessions: Sequence[dict], outcome) -> list:
    """One row for each reviewer of each stage, over every review: its sessions, what became of them, its requests and
    replies, and its time. A reviewer that failed with no saved session (its model could not be had, or its result could
    not be saved) still counts as failed, and `unsaved` says how many of its failures those are.

    A count is the sum over the sessions it is known for. `uncounted` holds, for each count that some session does not
    give, how many do not, a session that ran and could not be saved among them; with nothing but 0 counted beside them,
    the count is None, as 0 would read as "it asked nothing". An understand reviewer has no `readable` count: its result
    holds none, so its requests and replies come from the relay's record."""
    rows: dict = {}
    for stage in demand.stages:
        for name, model in stage.reviewers:
            rows[(stage.role, name)] = {"stage": stage.role, "reviewer": name, "model": model, "sessions": 0,
                                        "usable": 0, "failed": 0, "stopped": 0, "unsaved": 0, "requests": 0,
                                        "replies": 0, "readable": None if stage.role == STAGE_UNDERSTAND else 0,
                                        "uncounted": {}, "seconds": 0.0}

    def count(row: dict, session: Mapping) -> None:
        for key in _COUNTS:
            if row[key] is None:
                continue
            if key in session:
                row[key] += session[key]
            else:
                row["uncounted"][key] = row["uncounted"].get(key, 0) + 1

    saved = set()
    for session in sessions:
        row = rows.get((session["stage"], session["reviewer"]))
        if row is None:
            continue
        saved.add((session["review"], session["stage"], session["reviewer"]))
        row["sessions"] += 1
        if session["status"] in ("usable", "failed", "stopped"):
            row[session["status"]] += 1
        count(row, session)
        row["seconds"] = round(row["seconds"] + (session["seconds"] or 0.0), 1)
    for review in outcome.reviews if outcome else ():
        for stage in review.stages:
            for verdict in stage.reviewers:
                row = rows.get((stage.stage, verdict.reviewer))
                if row is not None and verdict.status == combining.FAILED \
                        and (review.review.key, stage.stage, verdict.reviewer) not in saved:
                    row["failed"] += 1
                    row["unsaved"] += 1
    for review_key, stage, reviewer in outcome.unsaved if outcome else ():
        row = rows.get((stage, reviewer))
        if row is not None and (review_key, stage, reviewer) not in saved:
            count(row, {})  # it ran, so what it asked is not known
    for row in rows.values():
        for key in row["uncounted"]:
            row[key] = row[key] or None
    return list(rows.values())


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def _review_data(review, *, verified: bool) -> dict:
    return {
        "complete": review.complete,
        "understanding": review.understanding,
        "stages": [{
            "stage": stage.stage, "outcome": stage.outcome, "error": stage.error, "problems": list(stage.problems),
            "warnings": list(stage.warnings),
            "reviewers": [{"reviewer": v.reviewer, "status": v.status, "reason": v.reason} for v in stage.reviewers],
        } for stage in review.stages],
        "findings": [finding_to_dict(finding) for finding in review.findings],
        # With no verifier stage the pipeline only grounds the findings for the classifier: that is not a verification.
        "verification": None if not verified or review.verification is None else [
            {"finding": finding_to_dict(item.finding), "status": item.status, "note": item.note,
             "decisions": [{"reviewer": d.reviewer, "verdict": d.verdict} for d in item.decisions]}
            for item in review.verification],
        "ungrounded": [{"finding": finding_to_dict(item.finding), "reason": item.reason} for item in review.ungrounded],
        "classification": None if review.classification is None else [
            {"finding": finding_to_dict(item.finding), "status": item.status, "verification": item.verification,
             "entry": item.entry, "level": item.level, "confidence": item.confidence,
             "scores": {score.entry: score.mean for score in item.scores},
             "overlapping": list(item.overlapping), "note": item.note}
            for item in review.classification],
    }


def _counts(reviews: Sequence[dict], sessions: Sequence[dict]) -> dict:
    found = [item["result"] for item in reviews if item["result"] is not None]
    verified = [row for result in found for row in result["verification"] or ()]
    classified = [row for result in found for row in result["classification"] or ()]
    return {
        "reviews": len(reviews), "complete_reviews": sum(1 for result in found if result["complete"]),
        "sessions": len(sessions),
        **{f"sessions_{status}": sum(1 for s in sessions if s["status"] == status)
           for status in ("usable", "failed", "stopped")},
        "findings": sum(len(result["findings"]) for result in found),
        "ungrounded": sum(len(result["ungrounded"]) for result in found),
        **{status: sum(1 for row in verified if row["status"] == status)
           for status in ("confirmed", "disputed", "unchecked", "rejected")},
        **{f"classification_{status}": sum(1 for row in classified if row["status"] == status)
           for status in ("classified", "unclassified", "unchecked")},
    }


def _model_data(inventory: memory.Inventory, stage_names: Sequence[str], plan, folder: Path, run) -> dict:
    try:
        events = models.read_record(Path(folder) / control.RECORD_FILE)
    except OSError as exc:
        events = [{"event": "unreadable", "model": "", "error": str(exc)}]
    return {
        "budget": {"bytes": inventory.budget.bytes, "source": inventory.budget.source},
        "estimates": {model: {"bytes": estimate.bytes, "source": estimate.source, "confidence": estimate.confidence}
                      for model, estimate in inventory.need_estimates.items()},
        "planned": {"all_fit": plan.all_fit, "loads": plan.loads, "bytes_loaded": plan.bytes_loaded,
                    "phases": [{"before": stage_names[phase.stage], "unload": list(phase.unload),
                                "load": list(phase.load)} for phase in plan.phases]},
        "actual": events,
        "loaded_before": list(run.loaded_before),
        "loaded_after": None if run.loaded_after is None else list(run.loaded_after),
        "unloaded": list(run.unloaded), "left": dict(run.left),
    }


def build(test: LiveTest, run, folder: Path, *, inventory: memory.Inventory, preview: tuple, change_set: Sequence,
          reviews: Sequence, started: float, ended: float, session_limit: float, session_limit_source: str) -> dict:
    """The report of `run` (an `orchestrator_control.ReviewRun`). `preview` is `orchestrator_models.preview`'s answer,
    `change_set` the change list's changes, and `reviews` the reviews the run was to make. A run that gave no outcome (it was refused at
    the model checks, or ended in an error) is reported from what was saved, and nothing of it is scored."""
    demand = inventory.demand
    by_id = {change.change_id: change for change in change_set}
    chosen = [by_id[change] for change in test.changes]
    reasoning = [name for stage in demand.stages if stage.role == STAGE_REASONING for name, _model in stage.reviewers]
    results = {item.review.key: item for item in (run.outcome.reviews if run.outcome else ())}
    verifying = STAGE_VERIFIER in test.stages
    reasoned = STAGE_REASONING in test.stages
    listed = []
    for review in reviews:
        change, number = review.key.split("/run-")
        result = results.get(review.key)
        if result is None:
            why = f"the run gave no result for it ({run.error or run.status})"
            scores = {"before": not_scored(why) if reasoned else None, "after": not_scored(why) if verifying else None,
                      "reviewers": {name: not_scored(why) for name in reasoning}}
        else:
            scores = score_review(result, by_id[change], reasoning)
        listed.append({
            "key": review.key, "review_id": review.review_id, "change": change, "run": int(number),
            "result": None if result is None else _review_data(result, verified=verifying),
            "scores": scores})
    before = totals(chosen, [(item["change"], item["scores"]["before"]) for item in listed], test.runs) \
        if reasoned else None
    after = totals(chosen, [(item["change"], item["scores"]["after"]) for item in listed], test.runs) \
        if verifying else None
    sessions, unreadable = read_sessions(folder)
    reviewers = [{**row, "temperature": test.temperatures[(row["stage"], row["reviewer"])],
                  "sampling": sampling_keys(test.samplings.get((row["stage"], row["reviewer"]), {})),
                  "thinking": test.thinkings.get((row["stage"], row["reviewer"]), {}),
                  "max_output_tokens": test.output_limits.get((row["stage"], row["reviewer"]))}
                 for row in reviewer_table(demand, sessions, run.outcome)]
    checks = code_checks(test, run.status, listed)
    status, exit_code = run.status, run.exit_code
    if status == control.COMPLETE and any(check["passed"] is False for check in checks):
        status, exit_code = control.INCOMPLETE, control.EXIT_CODES[control.INCOMPLETE]
    return {
        "run": {
            "folder": Path(folder).name, "config": test.name, "config_path": str(test.path), "status": status,
            "exit_code": exit_code, "started": started, "ended": ended, "seconds": round(ended - started, 1),
            "stages": list(test.stages), "changes": list(test.changes), "runs": test.runs, "caller": test.caller,
            "commits": {change.change_id: change.commit for change in chosen},
            "max_running": test.max_running,
            "session_timeout_seconds": session_limit, "session_timeout_source": session_limit_source,
            # None when the config sets none: no temperature is sent, and the harness does not know LM Studio's own.
            "caller_temperature": test.caller_temperature,
            "caller_sampling": sampling_keys(test.caller_sampling),  # only what the config sets
            "caller_thinking": dict(test.caller_thinking),
            "caller_mcp_servers": server_table(list(test.caller_mcp_servers), sessions),
            # None for the driver's own prompt. The hash tells two wordings of one file apart.
            "caller_prompt": {"file": test.caller_prompt_file,
                              "sha256": hashlib.sha256(test.caller_prompt.encode("utf-8")).hexdigest()}
            if test.caller_prompt else None,
        },
        "error": run.error, "check_failures": list(run.check_failures), "reasons": list(run.reasons),
        "report_problems": unreadable,
        "checks": checks,
        "counts": _counts(listed, sessions),
        "totals": {"before": before, "after": after},
        "baselines": compare_baselines(test.path, status, chosen, before, after),
        "reviews": listed,
        "reviewers": reviewers,
        "sessions": sessions,
        "models": _model_data(inventory, preview[0], preview[1], folder, run),
        "database": {
            "read": run.database.read, "why_not": list(run.database.why_not), "integrity": run.database.integrity,
            "problems": list(run.database.problems),
            "records": [{"review": r.review, "stage": r.stage, "reviewer": r.reviewer, "status": r.status,
                         "run_id": r.run_id} for r in run.database.records],
            "recovered": [{"review": r.review, "stage": r.stage, "reviewer": r.reviewer, "requests": r.requests,
                           "run_id": r.run_id} for r in run.recovered],
        },
    }


# ---------------------------------------------------------------------------
# For a person to read
# ---------------------------------------------------------------------------


def one_line(text: object, limit: int = _CLAIM_CHARS) -> str:
    """`text` as one printable line, cut at `limit`. What a model wrote is data: it must not add lines or headings."""
    flat = " ".join(str(text).split())
    flat = "".join(char if char.isprintable() else " " for char in flat)
    return flat if len(flat) <= limit else flat[:limit] + "..."


_UNIT_FIELDS = ("file", "line_start", "line_end", "class", "claim", "failing_input", "quote", "reviewers")
_ALTERNATE_FIELDS = ("line_start", "line_end", "claim", "failing_input", "quote", "reviewers")


def claims_of(finding: Mapping) -> list:
    """One finding for each claim, the way grounding takes them: the merged finding's own claim, then each alternate, which
    shares the merged finding's file and class. A merged finding can hold several claims, and each is a finding."""
    own = {key: finding.get(key) for key in _UNIT_FIELDS}
    if finding.get("deleted"):  # written only for a finding on a file the change deleted
        own["deleted"] = True
    return [own, *({**own, **{key: alternate.get(key) for key in _ALTERNATE_FIELDS}}
                   for alternate in finding.get("alternates") or ())]


def identity(unit: Mapping) -> tuple:
    """Which claim this is: every field a claim is written with. Two claims at the same file, lines and wording can differ
    in the code they quote or the input they fail on, and one can stand while the other was dropped."""
    return tuple(json.dumps(unit.get(key), sort_keys=True) for key in _UNIT_FIELDS)


def where(finding: Mapping) -> str:
    start, end = finding.get("line_start") or 0, finding.get("line_end") or 0
    lines = "" if start <= 0 else f":{start}" + (f"-{end}" if end > start else "")
    if finding.get("deleted"):
        lines = " (deleted)"
    return one_line(f"{finding.get('file') or '(no file)'}{lines}")


def score_text(score: Optional[dict]) -> str:
    """One count in a line, for the report and the command line."""
    if score is None:
        return "no verifier stage"
    if not score["scored"]:
        return f"not counted ({one_line(score['why'], 200)})"
    text = f"{score['claims']} finding(s); clean false positives {len(score['clean_false_positives'])}"
    return text + (" (PARTIAL)" if score["partial"] else "")


def _totals_lines(title: str, found: Optional[dict]) -> list:
    if found is None:
        return []
    if not found["scored"]:
        return [f"- {title}: not counted ({one_line(found['why'], 200)})"]
    return [f"- {title}{' (PARTIAL)' if found['partial'] else ''}, per run: {found['claims']:g} finding(s); clean false "
            f"positives {found['clean_false_positives']:g}"]


def _count_line(result: dict, fixed: bool) -> str:
    """What became of the findings on the way, so that one that is not in the feedback below is still accounted for."""
    source = "fixed finding(s) given" if fixed else "combined finding(s) from reasoning"
    parts = [f"{len(result['findings'])} {source}",
             f"{len(result['ungrounded'])} dropped as ungrounded (the quoted code is not in the file)"]
    if result["verification"] is not None:
        statuses = [row["status"] for row in result["verification"]]
        parts.append("claims verified: " + ", ".join(
            f"{statuses.count(status)} {status}" for status in ("confirmed", "disputed", "unchecked", "rejected")))
    return "Counts: " + "; ".join(parts) + "."


def _answer_text(answer: object) -> str:
    """One saved answer of the understand stage in a line, with the answers shown beside it and who gave each when two reviewers'
    were merged. It came out of a container, so any shape is taken."""
    if not isinstance(answer, Mapping):
        return "no answer saved"
    status = f"[{one_line(answer.get('status'), 40)}] " if answer.get("status") else ""
    unchecked = "" if answer.get("checked") is True else " (unchecked)"
    who = f" (by {one_line(answer.get('reviewer'), 100)})" if answer.get("reviewer") else ""
    also = answer.get("also")
    others = "".join(f" / {_answer_text(other)}" for other in also) if isinstance(also, list) else ""
    return f"{status}{one_line(answer.get('answer'), 600)}{unchecked}{who}{others}"


def understanding_lines(section: Optional[Mapping]) -> list:
    """What the understand stage answered, group by group; nothing for a review it gave nothing."""
    if not section:
        return []
    lines = ["Understanding (what the stage answered):"]
    for group in section.get("groups", ()):
        failed = " FAILED" if group.get("failed") else ""
        lines.append(f"- group {one_line(group.get('number'), 10)}{failed}: {one_line(', '.join(map(str, group.get('files', ()))))}")
        lines.append(f"  - before: {_answer_text(group.get('before'))}")
        for entry in group.get("differences", ()):
            number = one_line(entry.get("number"), 10)
            given = ", ".join(map(str, entry.get("given_by") or ()))
            only = f" (only {one_line(given, 100)} gave it)" if entry.get("disputed") else ""
            lines.append(f"  - difference {number}{only}, now: {_answer_text(entry.get('now'))}")
            lines.append(f"    - intended: {_answer_text(entry.get('intended'))}")
            lines.append(f"    - relied on: {_answer_text(entry.get('relied_on'))}")
    return lines


def _feedback_lines(result: dict, fixed: bool) -> list:
    """Every finding the review raised, and what the furthest stage that has a result made of it. A finding the verifiers
    rejected, or that was dropped as ungrounded, is listed too, as such: the report is what a person (or a judge) reads
    to see what was found, so nothing is left out of it."""
    if result["classification"] is not None:
        lines = ["Classified:"]
        for row in result["classification"]:
            if row["status"] == "classified":
                outcome = f"{row['entry']} [{row['level']}], average probability {row['confidence']:.2f}"
            elif row["status"] == "unclassified":
                outcome = "unclassified (it matched no entry of the rubric)"
            else:
                outcome = row["status"] + (f": {row['note']}" if row["note"] else "")
            said = f" ({row['verification']})" if row["verification"] else ""
            lines.append(f"- {where(row['finding'])}{said} {one_line(row['finding']['claim'])} -> {one_line(outcome)}")
    elif result["verification"] is not None:
        lines = ["After verification:"]
        lines += [f"- {where(row['finding'])} ({row['status']}) {one_line(row['finding']['claim'])}"
                  for row in result["verification"] if row["status"] != REJECTED]
    else:
        lines = ["Fixed findings, as given:" if fixed else "Findings, as the reasoning stage combined them:"]
        # What grounding dropped is listed once, below, so it is left out of this list. Every claim of a merged finding is
        # listed, and a dropped claim takes out one claim that is the same in every field and no other.
        dropped = Counter(identity(row["finding"]) for row in result["ungrounded"])
        for finding in result["findings"]:
            for unit in claims_of(finding):
                if dropped[identity(unit)] > 0:
                    dropped[identity(unit)] -= 1
                else:
                    lines.append(f"- {where(unit)} {one_line(unit['claim'])}")
    if len(lines) == 1:
        lines.append("- none")
    rejected = [row for row in result["verification"] or () if row["status"] == REJECTED]
    if rejected:
        lines += ["Rejected by verification:"]
        lines += [f"- {where(row['finding'])} {one_line(row['finding']['claim'])}" for row in rejected]
    if result["ungrounded"]:
        lines += ["Dropped as ungrounded:"]
        lines += [f"- {where(row['finding'])} {one_line(row['finding']['claim'])} ({one_line(row['reason'], 200)})"
                  for row in result["ungrounded"]]
    return lines


def _prompt_text(prompt: Optional[dict]) -> str:
    if prompt is None:
        return ""
    return f" Caller prompt: {one_line(prompt['file'])} (sha256 {prompt['sha256'][:12]})."


def _temperature_text(value: Optional[float]) -> str:
    return "default" if value is None else f"{value:g}"


def _count_text(row: Mapping, key: str) -> str:
    """A reviewer row's count: `-` when it is not known, `6+` when some session's is not."""
    if row[key] is None:
        return "-"
    return f"{row[key]}+" if key in row.get("uncounted", {}) else str(row[key])


def render(report: dict) -> str:
    run, counts, found = report["run"], report["counts"], report["totals"]
    added = run.get("caller_mcp_servers") or []  # a report from before there were any has no key
    servers = [f"MCP servers: {', '.join(row['server'] for row in added)}"] if added else []
    lines = [f"# Harness run: {one_line(run['config'])}", "",
             f"**{run['status']}** (exit {run['exit_code']}) in {run['seconds']:g} s. Stages: {', '.join(run['stages'])}. "
             f"Calling model: {one_line(run['caller'])} (temperature {_temperature_text(run['caller_temperature'])}"
             f"{''.join(f', {text}' for text in [*sampling_texts(run['caller_sampling']), *thinking_texts(run.get('caller_thinking') or {}), *servers])})."
             f"{_prompt_text(run['caller_prompt'])} {counts['reviews']} review(s): "
             f"{', '.join(run['changes'])}, {run['runs']} run(s) each. Session limit: {run['session_timeout_seconds']:g} s "
             f"(from {one_line(run['session_timeout_source'])}).", "",
             # Said before any problem: an error is listed under a reviewer whichever of the two models caused it.
             f"Every session runs on the calling model ({one_line(run['caller'])}), which calls the review tool. The tool "
             "then asks the reviewer's own model. So a tool call that was refused is the calling model's, even where the "
             "error is listed under a reviewer."]
    wrong =[report["error"], *report["check_failures"], *report["reasons"], *report["report_problems"], *_server_lines(added)]
    if any(wrong):
        lines += ["", "## What went wrong", *(f"- {one_line(item, 600)}" for item in wrong if item)]
    fixed = STAGE_REASONING not in run["stages"]
    if report["checks"]:
        lines += ["", "## Checks", *(f"- {check_text(check)}" for check in report["checks"])]
    lines += ["", "## Findings raised", *_totals_lines("Before verification", found["before"]),
              *_totals_lines("After verification", found["after"])]
    baselines = report["baselines"]
    if baselines["compared"]:
        lines.append(f"- Baselines ({one_line(baselines['measured'])}, {one_line(baselines['model'])}), "
                     f"{baselines['on']}: {'all met' if baselines['passed'] else 'NOT all met'}")
        lines += [f"  - {'ok' if bar['passed'] else 'MISSED'} {bar['bar']}: {bar['got']:g} (bar {bar['limit']:g})"
                  for bar in baselines["bars"]]
    else:
        lines.append(f"- Baselines: not compared ({one_line(baselines['why'], 300)})")
    for item in report["reviews"]:
        lines += ["", f"## {item['key']} (`{item['review_id']}`)"]
        if item["scores"]["before"] is not None:
            lines.append(f"- Before verification: {score_text(item['scores']['before'])}")
        if item["scores"]["after"] is not None:
            lines.append(f"- After verification: {score_text(item['scores']['after'])}")
        lines += [f"- Reviewer {one_line(name)}: {score_text(score)}"
                  for name, score in item["scores"]["reviewers"].items()]
        result = item["result"]
        if result is None:
            continue
        for stage in result["stages"]:
            lines.append(f"- {stage['stage']} stage: {stage['outcome']}")
            lines += [f"  - problem: {one_line(problem, 600)}" for problem in stage["problems"]]
            lines += [f"  - warning: {one_line(warning, 600)}" for warning in stage["warnings"]]
            if stage["error"]:
                lines.append(f"  - error: {one_line(stage['error'], 600)}")
        understood = understanding_lines(result.get("understanding"))
        if understood:
            lines += ["", *understood]
        lines += ["", _count_line(result, fixed), "", *_feedback_lines(result, fixed)]
    lines += ["", "## Reviewers",
              "| Stage | Reviewer | Reviewer model | Temperature | Sessions | Usable | Failed | Requests | Replies | Readable | Seconds |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in report["reviewers"]:
        cells = [row["stage"], row["reviewer"], row["model"], _temperature_text(row["temperature"]),
                 row["sessions"], row["usable"], row["failed"], *(_count_text(row, key) for key in _COUNTS),
                 row["seconds"]]
        lines.append("| " + " | ".join(one_line(cell).replace("|", "\\|") for cell in cells) + " |")
    uncounted = [f"{one_line(row['stage'])} {one_line(row['reviewer'])}: {max(row['uncounted'].values())}"
                 for row in report["reviewers"] if row.get("uncounted")]
    if uncounted:
        lines += ["", f"Sessions with counts that are not known ({'; '.join(uncounted)}): no saved review result gives "
                      "them; a saved session without one gives what the relay's record holds. `-`: not known. `+`: at "
                      "least that many."]
    # Only the reviewers that set one, so a run with none reads as it did.
    sampled = [f"- {one_line(row['stage'])} {one_line(row['reviewer'])}: {', '.join(sampling_texts(row['sampling']))}"
               for row in report["reviewers"] if row["sampling"]]
    if sampled:
        lines += ["", "Sampling settings:", *sampled]
    thinking = [f"- {one_line(row['stage'])} {one_line(row['reviewer'])}: {', '.join(thinking_texts(row['thinking']))}"
                for row in report["reviewers"] if row.get("thinking")]
    if thinking:
        lines += ["", "Thinking settings:", *thinking]
    limited = [f"- {one_line(row['stage'])} {one_line(row['reviewer'])}: maxOutputTokens: {row['max_output_tokens']}"
               for row in report["reviewers"] if row.get("max_output_tokens") is not None]
    if limited:
        lines += ["", "Output limits:", *limited]
    unsaved = [f"{one_line(row['stage'])} {one_line(row['reviewer'])}: {row['unsaved']}"
               for row in report["reviewers"] if row["unsaved"]]
    if unsaved:  # without this a row can show more failures than sessions and nothing says why
        lines += ["", f"Failures with no saved session ({'; '.join(unsaved)}): the reviewer's model could not be used, or "
                      "the session's result could not be saved. The problems listed under each review say which."]
    loads = report["models"]
    budget = loads["budget"]
    lines += ["", "## Models",
              f"- Budget: {memory.gib(budget['bytes']) if budget['bytes'] is not None else 'none'} "
              f"({one_line(budget['source'])})",
              f"- Planned, for the model checks and the first review: {loads['planned']['loads']} load(s), "
              f"{memory.gib(loads['planned']['bytes_loaded'])}"]
    lines += [f"  - before {phase['before']}: unload {', '.join(phase['unload']) or 'nothing'}; load "
              f"{', '.join(phase['load'])}" for phase in loads["planned"]["phases"]]
    lines.append("- What happened: " + ("; ".join(one_line(f"{e['event']} {e['model']}") for e in loads["actual"])
                                        or "nothing was loaded"))
    after = "LM Studio could not be asked" if loads["loaded_after"] is None else ", ".join(loads["loaded_after"]) or "nothing"
    lines += [f"- Loaded before: {', '.join(loads['loaded_before']) or 'nothing'}; after: {after}"]
    lines += [f"- MAY BE LEFT LOADED: {one_line(model)}: {one_line(why, 400)}" for model, why in loads["left"].items()]
    database = report["database"]
    lines += ["", "## Database"]
    if database["read"]:
        tally: dict = {}
        for record in database["records"]:
            tally[record["status"]] = tally.get(record["status"], 0) + 1
        said = ", ".join(f"{number} {status}" for status, number in tally.items()) or "no session to match"
        lines.append(f"- Integrity: {one_line(database['integrity'], 400)}. Session records: {said}")
    lines += [f"- Added from the relay's record: {one_line(item['review'])} {one_line(item['stage'])} "
              f"{one_line(item['reviewer'])}, {item['requests']} request(s) (run `{item['run_id']}`)"
              for item in database.get("recovered", [])]
    lines += [f"- {one_line(problem, 600)}" for problem in database["problems"]]
    return "\n".join(lines) + "\n"


def write(folder: Path, report: dict) -> tuple:
    """Saves the report as `report.json` and `report.md` in the run's folder, each in one step. Returns their paths."""
    folder = Path(folder)
    written = []
    for name, text in ((REPORT_JSON, json.dumps(report, indent=2, default=str) + "\n"), (REPORT_MD, render(report))):
        path = folder / name
        temporary = folder / f"{name}.tmp"
        temporary.write_text(text, encoding="utf-8", errors="replace")
        os.replace(temporary, path)
        written.append(path)
    return tuple(written)
