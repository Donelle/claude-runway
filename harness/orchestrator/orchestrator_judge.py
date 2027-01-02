"""A judge for a finished run: for each finding, whether it states a known defect of the change it was made on.

A finding's lines say where a model looked, not what it claimed, so a finding on a line the fix changed can still be about
something else. The judge is a second model that reads the finding beside each known defect (what was wrong, the message of the
commit that fixed it and the lines that commit changed) and says which defect the finding states, or none. It is the harness's
own tool: it is not part of a review, and the review tool never sees it. How it runs is `testing.judge` of the run's config, which
holds `agents.pi` too, because each machine and format has models of its own: its `model` (`--judge-model` replaces it), the
`contextLength` it is loaded with and its prompt, the file `promptFile`, as the caller may have: no wording is
kept in code. A reply's token limit is the room the context has left after the request, worked out for each one (a model that
thinks first spends most of its reply thinking, which counts against the limit; a fixed number left the longest thinker
"unjudged"); `maxReplyTokens`, optional, replaces it.

WHAT IT READS: every finding the run's report lists for each review, also one that grounding dropped (its quote is not in the
file) or that the verifiers rejected, so the result says when the pipeline threw away a finding that states a known defect.

WHAT COMES OUT, for each finding: THE FIX'S REASON (it states a known defect), A DIFFERENT REASON ON A CHANGED LINE (it states
none, though it names a line the fix changed), UNRELATED (neither), or NOT JUDGED. A finding on a clean change is a FALSE ALARM
without asking: there is no known defect to state. "Unrelated" is not "wrong": the code may hold a defect nobody has listed.
For each known defect, the result then says in how many reviews a finding that the pipeline kept stated it. The command sets
those counts beside a recorded baseline (`orchestrator_baselines.py`), and the result then holds that under `baselines`.

THE RUBRIC. When the run had a classifier, its answer for each finding is set beside the judge's, so a person can see where the
two disagree on whether the finding is a defect: the rubric's entries are kinds of defect and the judge's are known defects, so their
names are never compared. The judge is not given the rubric's answer, nor what the verifiers made of the finding, so neither can lead it.

THE RULE THAT MATTERS MOST: a reply that cannot be read, or a request that failed, is "not judged", with the reason. It is never
read as "none", which is a real answer. A defect is in the same way "not known", and not "missed", for a review that gave no
result, lost a reviewer or holds a finding that was not judged.

Standard library only, apart from the harness's own modules and libs. The model call is `ask(system, content) -> text`,
given by the caller, so the tests use a fake.
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _directory in (REPO_ROOT / "libs", HERE, HERE / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as changesets  # noqa: E402
import orchestrator_baselines as baselines  # noqa: E402
import orchestrator_report as reports  # noqa: E402
from codebase_reviewer_config_lib import sampling_keys, sampling_texts, thinking_texts  # noqa: E402
from verifier_reviewer_lib import REJECTED  # noqa: E402
from runway_defaults import STAGE_REASONING, STAGE_CLASSIFIER  # noqa: E402

JUDGE_JSON = "judge.json"
JUDGE_MD = "judge.md"
# The most one request may take when neither the config's `timeoutSeconds` nor `--timeout` says. A model that answers at once
# needs a few seconds; one that thinks before it answers can take the whole limit, and one that loops is ended by it.
REQUEST_TIMEOUT_SECONDS = 120
# How much of a finding's text goes into the request, so that one very long claim cannot crowd out the known defects.
_FIELD_CHARS = 700
# How many of the differing findings the report marks "read this": the judge is a model too, and a person checks a sample.
READ_THESE = 5
NONE = "none"

# What the pipeline did with a finding.
CLASSIFIED = "classified"
UNCLASSIFIED = "unclassified"
NOT_CLASSIFIED = "not classified"
KEPT = "kept"  # a run with no classifier stage: the finding stands at the end of the pipeline
REJECTED_BY_VERIFIERS = "rejected by verification"
UNGROUNDED = "dropped as ungrounded"
# Findings the pipeline threw away: they are not in the review's result, and the rubric has no answer for them.
DROPPED = (REJECTED_BY_VERIFIERS, UNGROUNDED)

# What a finding turned out to be.
FIXS_REASON = "the fix's reason"
DIFFERENT_REASON = "a different reason on a changed line"
UNRELATED = "unrelated"
FALSE_ALARM = "false alarm"  # on a clean change
NOT_JUDGED = "not judged"
_READING_KEYS = {FIXS_REASON: "fixs_reason", DIFFERENT_REASON: "different_reason", UNRELATED: "unrelated",
                 FALSE_ALARM: "false_alarm", NOT_JUDGED: "not_judged"}

# How the rubric's answer stands beside the judge's.
AGREE = "agree"
DIFFER = "differ"
NO_RUBRIC_ANSWER = "no rubric answer"


class NotJudgeable(Exception):
    """A run that cannot be judged; the message says why."""


class Stopped(Exception):
    """The judge was asked to stop (`stop`) between two findings; nothing is kept of what it had judged."""


class AskFailed(Exception):
    """The model call failed or gave nothing usable; the message says why."""


# ---------------------------------------------------------------------------
# The findings to judge
# ---------------------------------------------------------------------------


def read_report(folder: Path) -> dict:
    """The `report.json` of a run's folder. Raises `NotJudgeable` for one that is not there or cannot be read. A run with no
    reasoning stage is judged too: it starts from fixed findings, which are known defects' claims."""
    path = Path(folder) / reports.REPORT_JSON
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        stages = report["run"]["stages"]
        if not isinstance(stages, list) or not all(isinstance(stage, str) for stage in stages):
            raise TypeError(f"run.stages is {stages!r}, not a list of stage names")
        _ = (report["reviews"], report["reviewers"], report["run"]["caller"], report["run"]["folder"], report["run"]["config"],
             report["run"]["config_path"])
    except FileNotFoundError:
        raise NotJudgeable(f"{path} is not there: the run has no report (was it stopped before the report was made?)") from None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise NotJudgeable(f"{path} cannot be read as a run's report ({type(exc).__name__}: {exc})") from exc
    return report


def findings_of(report: Mapping) -> list:
    """Every finding the report lists, as `{"review", "change", "finding", "outcome", "rubric"}`, in report order. `rubric` is
    `{"entry", "level", "confidence"}` when the classifier answered (all None for "matched no entry"), and None for a
    finding it was never asked about. A review with no result lists none."""
    rows: list = []
    # What a finding that stands at the end is called, when no classifier answered for it.
    standing = (NOT_CLASSIFIED, "the classifier stage gave no result") if STAGE_CLASSIFIER in report["run"]["stages"] else (KEPT, "")
    for item in report["reviews"]:
        result = item["result"]
        if result is None:
            continue

        def row(finding: Mapping, outcome: str, rubric: Optional[dict] = None, note: str = "", *, of: Mapping = item) -> dict:
            return {"review": of["key"], "change": of["change"], "finding": dict(finding), "outcome": outcome,
                    "rubric": rubric, "note": note}

        classified = result["classification"]
        if classified is not None:
            for found in classified:
                if found["status"] == "classified":
                    rows.append(row(found["finding"], CLASSIFIED, {"entry": found["entry"], "level": found["level"],
                                                                   "confidence": found["confidence"]}))
                elif found["status"] == "unclassified":
                    rows.append(row(found["finding"], UNCLASSIFIED, {"entry": None, "level": None, "confidence": None}))
                else:  # the classifier could not answer for it
                    rows.append(row(found["finding"], NOT_CLASSIFIED, note=found.get("note") or found["status"]))
        elif result["verification"] is not None:
            rows += [row(found["finding"], standing[0], note=standing[1])
                     for found in result["verification"] if found["status"] != REJECTED]
        else:
            # No verifier and no classification: what grounding kept of what reasoning combined.
            dropped = {}
            for found in result["ungrounded"]:
                dropped[reports.identity(found["finding"])] = dropped.get(reports.identity(found["finding"]), 0) + 1
            for combined in result["findings"]:
                for unit in reports.claims_of(combined):
                    if dropped.get(reports.identity(unit), 0) > 0:
                        dropped[reports.identity(unit)] -= 1
                    else:
                        rows.append(row(unit, standing[0], note=standing[1]))
        rows += [row(found["finding"], REJECTED_BY_VERIFIERS) for found in result["verification"] or ()
                 if found["status"] == REJECTED]
        rows += [row(found["finding"], UNGROUNDED, note=found["reason"]) for found in result["ungrounded"]]
    return rows


def expected_defects(expected: object) -> Optional[dict]:
    """What `testing.judge.findings` says, as `{change: [defect ids]}`: None for none or for `"all"`, which stands for every
    change and defect and so restricts nothing. `expected` is the config's own value (`"all"`, or pairs of a change and its
    defect ids) or already such a mapping."""
    if expected is None or expected in ("all", "None"):  # "None": nothing is expected, so there is no defect to restrict
        return None
    return {change: list(ids) for change, ids in (expected.items() if isinstance(expected, Mapping) else expected)}


def rows_for(report: Mapping, expected: object = None) -> list:
    """`findings_of(report)`, with the findings of a change that the expectation does not list left out: nothing is compared
    for it, so they are not judged (and so are not "not judged" either)."""
    rows = findings_of(report)
    listed = expected_defects(expected)
    return rows if listed is None else [row for row in rows if row["change"] in listed]


# ---------------------------------------------------------------------------
# Asking the judge
# ---------------------------------------------------------------------------


def shown_to_judge(change: changesets.Change) -> str:
    """A hash of what the judge reads of `change`'s known defects (`defects_known`). The result keeps it for each change it
    judged findings of: the judge is shown every defect of a change, not only the expected ones, so a baseline is the same
    measurement only while this text is the same."""
    return hashlib.sha256(defects_known(change).encode("utf-8")).hexdigest()


def defects_known(change: changesets.Change) -> str:
    """The known defects of `change` as the judge reads them. Nothing of the rubric."""
    lines: list = []
    for defect in change.defects:
        where = ", ".join(f"{file}:{first}" + (f"-{last}" if last != first else "") for file, first, last in defect.lines)
        lines += [f"{defect.id}: {defect.claim}",
                  f"  The commit that fixed it says: {reports.one_line(defect.message, _FIELD_CHARS)}"]
        if where:
            lines.append(f"  It changed these lines: {reports.one_line(where, _FIELD_CHARS)}")
        if defect.deleted:
            lines.append(f"  It brought back what the reviewed change had deleted: {reports.one_line(', '.join(defect.deleted), _FIELD_CHARS)}")
    return "\n".join(lines)


def build_request(row: Mapping, change: changesets.Change) -> str:
    """What the judge is asked for one finding: the known defects of the change it was made on and the finding. It holds
    nothing from the rubric's answer."""
    finding = row["finding"]
    shown = {name: reports.one_line(finding.get(name) or "", _FIELD_CHARS) for name in ("claim", "failing_input", "quote")}
    return (f"Known defects of the reviewed change:\n{defects_known(change)}\n\n"
            "A reviewer's finding on that change:\n"
            f"Where: {reports.one_line(reports.where(finding), 200)}\n"
            f"Kind: {reports.one_line(finding.get('class') or '', 80)}\n"
            f"Claim: {shown['claim']}\n"
            f"Failing input: {shown['failing_input']}\n"
            f"Quoted code: {shown['quote']}\n\n"
            "Which known defect, if any, does this finding state?")


_THINKING = re.compile(r"<think>.*?</think>|\[THINK\].*?\[/THINK\]", re.DOTALL | re.IGNORECASE)
_MATCH = re.compile(r"^[ \t]*MATCH:[ \t]*(\S.*?)[ \t]*$", re.IGNORECASE | re.MULTILINE)
_REASON = re.compile(r"^[ \t]*REASON:[ \t]*(\S.*?)[ \t]*$", re.IGNORECASE | re.MULTILINE)


def parse_reply(text: str, ids: Sequence[str]) -> tuple:
    """`(match, reason)` of a reply: `match` is one of `ids` (the known defects of the finding's change) or None for "none". Raises
    `ValueError` saying what is wrong with a reply that is not exactly one `MATCH:` line (one of `ids`, or none) and one
    `REASON:` line, with no other text (a `<think>` or `[THINK]` block aside). Never guesses."""
    text = _THINKING.sub("", text)
    matches, reasons = _MATCH.findall(text), _REASON.findall(text)
    if len(matches) != 1:
        raise ValueError(f"expected one MATCH line, found {len(matches)}")
    if len(reasons) != 1:
        raise ValueError(f"expected one REASON line, found {len(reasons)}")
    if sum(1 for line in text.splitlines() if line.strip()) != 2:
        raise ValueError("the reply holds text besides the MATCH and REASON lines")
    said = matches[0].strip().rstrip(".").strip("`*").strip()
    if said.casefold() == NONE:
        return None, reasons[0]
    by_name = {name.casefold(): name for name in ids}
    if said.casefold() not in by_name:
        raise ValueError(f"MATCH is {reports.one_line(said, 40)!r}, which is neither a known defect of the finding's change nor none")
    return by_name[said.casefold()], reasons[0]


def judge(rows: Sequence, changes: Sequence, ask: Callable[[str, str], str], system: str,
          stop: Callable[[], bool] = lambda: False) -> list:
    """One judgment for each row, in order: `{"status": "judged", "match": id or None, "reason"}`, `{"status": "unjudged",
    "why"}`, or `{"status": "not asked"}` for a finding on a clean change, which has nothing to match. A finding is placed only
    among the defects of the change it was made on: a reply naming another cannot be read, so it is unjudged. A request that
    failed or a reply that cannot be read is unjudged; the other findings are still judged. `stop()` is asked before each
    request: when it is true this raises `Stopped` (a request already sent is waited for)."""
    by_id = {change.change_id: change for change in changes}
    judgments: list = []
    for row in rows:
        if stop():
            raise Stopped("asked to stop")
        change = by_id.get(row["change"])
        if change is None:
            judgments.append({"status": "unjudged", "why": f"the change list has no change {row['change']}"})
            continue
        if change.clean:
            judgments.append({"status": "not asked"})
            continue
        try:
            match, reason = parse_reply(ask(system, build_request(row, change)), [defect.id for defect in change.defects])
        except AskFailed as exc:
            judgments.append({"status": "unjudged", "why": str(exc)})
        except ValueError as exc:
            judgments.append({"status": "unjudged", "why": f"the reply cannot be read: {exc}"})
        else:
            judgments.append({"status": "judged", "match": match, "reason": reason})
    return judgments


# ---------------------------------------------------------------------------
# What it comes to
# ---------------------------------------------------------------------------


def _reading(row: Mapping, judgment: Mapping, change: Optional[changesets.Change]) -> str:
    if judgment["status"] == "unjudged" or change is None:
        return NOT_JUDGED
    if change.clean:
        return FALSE_ALARM
    if judgment["match"] is not None:
        return FIXS_REASON
    return DIFFERENT_REASON if changesets.defects_at(change, row["finding"]) else UNRELATED


def compare(rows: Sequence, judgments: Sequence, changes: Sequence) -> list:
    """Each row with its judgment, its `reading` (what the finding turned out to be), and how the rubric's answer stands beside
    it: `verdict` is agree (both match the finding to something, or neither does), differ, no rubric answer (the finding never reached the classifier, or it could not answer) or not
    judged. `lost` is true for a finding that states a known defect and that the pipeline threw away."""
    by_id = {change.change_id: change for change in changes}
    compared: list = []
    for row, judgment in zip(rows, judgments, strict=True):
        reading = _reading(row, judgment, by_id.get(row["change"]))
        if reading == NOT_JUDGED:
            verdict = NOT_JUDGED
        elif row["rubric"] is None:
            verdict = NO_RUBRIC_ANSWER
        else:  # a finding on a clean change states no defect, so the rubric is right to match none
            verdict = AGREE if (row["rubric"]["entry"] is None) == (judgment.get("match") is None) else DIFFER
        compared.append({**row, "judge": judgment, "reading": reading, "verdict": verdict,
                         "lost": reading == FIXS_REASON and row["outcome"] in DROPPED})
    return compared


def counts(compared: Sequence) -> dict:
    return {"findings": len(compared),
            **{key: sum(1 for row in compared if row["reading"] == reading) for reading, key in _READING_KEYS.items()},
            "thrown_away": sum(1 for row in compared if row["lost"]),
            "false_alarm_thrown_away": sum(1 for row in compared if row["reading"] == FALSE_ALARM and row["outcome"] in DROPPED)}


def rubric_counts(compared: Sequence) -> dict:
    return {verdict.replace(" ", "_"): sum(1 for row in compared if row["verdict"] == verdict)
            for verdict in (AGREE, DIFFER, NO_RUBRIC_ANSWER, NOT_JUDGED)}


def defects_found(report: Mapping, compared: Sequence, changes: Sequence, expected: object = None) -> list:
    """For each known defect of the run's changes, in how many of its reviews it was `found` (a finding the pipeline kept
    states it), `thrown_away` (only a finding it threw away does), `missed` (none does) or `not_known`: none does, but the
    review gave no result, lost a reviewer or holds a finding that was not judged. With `expected` listing changes (and their
    defects), only those are counted. A review is whole, so that a defect can be `missed`, when what it raised was counted
    whole; a run with no reasoning stage raised nothing, so its review is whole when its result is complete."""
    by_id = {change.change_id: change for change in changes}
    listed = expected_defects(expected)
    reasoned = STAGE_REASONING in report["run"]["stages"]
    found: dict = {}
    for item in report["reviews"]:
        if listed is not None and item["change"] not in listed:
            continue
        change = by_id.get(item["change"])
        rows = [row for row in compared if row["review"] == item["key"]]
        if reasoned:
            raised = item["scores"]["before"]
            whole = item["result"] is not None and raised is not None and raised["scored"] and not raised["partial"]
        else:
            whole = item["result"] is not None and bool(item["result"]["complete"])
        whole = whole and not any(row["reading"] == NOT_JUDGED for row in rows)
        for defect in change.defects if change else ():
            if listed is not None and defect.id not in listed[item["change"]]:
                continue
            entry = found.setdefault(defect.id, {"id": defect.id, "change": item["change"], "claim": defect.claim,
                                                 "reviews": 0, "found": 0, "thrown_away": 0, "missed": 0, "not_known": 0})
            stating = [row for row in rows if row["judge"].get("match") == defect.id]
            entry["reviews"] += 1
            entry["found" if any(not row["lost"] for row in stating) else "thrown_away" if stating
                  else "missed" if whole else "not_known"] += 1
    return list(found.values())


def readings_text(found: Mapping) -> str:
    alarms = f" ({found['false_alarm_thrown_away']} of them thrown away by the pipeline)" if found["false_alarm"] else ""
    return (f"{found['fixs_reason']} give the fix's reason, {found['different_reason']} a different reason on a changed line, "
            f"{found['unrelated']} unrelated, {found['false_alarm']} false alarm(s) on clean changes{alarms}, "
            f"{found['not_judged']} not judged")


def defects_text(defects: Sequence, expected: bool = False) -> str:
    """How many known defects (`expected` ones, when the config listed them) were found in at least one review, and why the
    others were not."""
    if expected and not defects:
        return "no defect is expected"
    seen = [defect for defect in defects if defect["found"]]
    others = [defect for defect in defects if not defect["found"]]
    lost = [defect for defect in others if defect["thrown_away"]]
    unknown = [defect for defect in others if not defect["thrown_away"] and defect["not_known"]]
    return (f"{len(seen)} of {len(defects)}{' expected defects' if expected else ''} found" + (f" ({', '.join(defect['id'] for defect in seen)})" if seen else "")
            + (f"; stated only by a finding the pipeline threw away: {', '.join(defect['id'] for defect in lost)}" if lost else "")
            + (f"; not known: {', '.join(defect['id'] for defect in unknown)}" if unknown else ""))


def rubric_counts_text(found: Mapping) -> str:
    return (f"{found['agree']} agree with the judge, {found['differ']} differ, {found['no_rubric_answer']} with no rubric answer, "
            f"{found['not_judged']} not judged")


def own_model_problem(model: str, report: Mapping) -> Optional[str]:
    """Why `model` should not judge this run: it is one of the reviewers' models (understand, reasoning, verifier, classifier),
    which helped write or check the findings or gave the rubric's answer, so it would grade its own work. None when it is not. The calling model
    is not one of them: it only sends the call to the review tool and writes none of the findings, so it may judge."""
    used = {row["model"] for row in report["reviewers"]}
    if model in used:
        return (f"{model} is one of the reviewers' models of this run ({', '.join(sorted(used))}), so it would grade its own "
                "work. Name another in the config's testing.judge.model or with --judge-model, or pass --allow-same-model")
    return None


def build(report: Mapping, changes: Sequence, model: str, ask: Callable[[str, str], str], system: str, prompt_file: str,
          stop: Callable[[], bool] = lambda: False, temperature: float = 0, expected: object = None,
          sampling: Optional[Mapping] = None, thinking: Optional[Mapping] = None) -> dict:
    """The judge's result for a run's report: its model, the `temperature`, `sampling` and `thinking` settings it was asked with, its prompt (the file, and a hash of the text so that results from
    different wordings can be told apart), the counts, the known defects and every finding. `rubric` is None for a run with no
    classifier stage: there is no answer to compare. `expected` is `testing.judge.findings`: None (none given: every change and known
    defect is covered, and none is called expected), `"all"` (the same, but every known defect is an expected one), or the
    changes and defects the run must find, in which case only those are judged. `expected` of the result says which."""
    rows = rows_for(report, expected)
    compared = compare(rows, judge(rows, changes, ask, system, stop), changes)
    listed = expected_defects(expected)
    by_id = {change.change_id: change for change in changes}
    shown = {key: shown_to_judge(by_id[key]) for key in sorted({row["change"] for row in rows}) if key in by_id}
    return {"model": model, "temperature": temperature, "sampling": sampling_keys(sampling or {}), "thinking": dict(thinking or {}), "prompt": {"file": prompt_file, "sha256": hashlib.sha256(system.encode("utf-8")).hexdigest()},
            "run": report["run"]["folder"], "config": report["run"]["config"], "counts": counts(compared),
            "expected": expected if expected is None or expected in ("all", "None") else listed,
            "defects": defects_found(report, compared, changes, expected), "shown": shown,
            "rubric": rubric_counts(compared) if STAGE_CLASSIFIER in report["run"]["stages"] else None, "findings": compared}


# ---------------------------------------------------------------------------
# For a person to read
# ---------------------------------------------------------------------------


def _cell(text: object, limit: int = 160) -> str:
    return reports.one_line(text, limit).replace("|", "\\|")


def _rubric_text(row: Mapping) -> str:
    rubric = row["rubric"]
    if rubric is None:
        return f"none ({row['outcome']})"
    if rubric["entry"] is None:
        return "matched no entry"
    return f"{rubric['entry']} [{rubric['level']}] {rubric['confidence']:.2f}"


def _judge_text(row: Mapping) -> str:
    judgment = row["judge"]
    if judgment["status"] == "unjudged":
        return f"NOT JUDGED: {judgment['why']}"
    if judgment["status"] == "not asked":
        return "not asked (clean change)"
    return judgment["match"] or NONE


def _judge_with_reason(row: Mapping) -> str:
    judgment = row["judge"]
    return _judge_text(row) + (f": {judgment['reason']}" if judgment["status"] == "judged" else "")


def _listed(title: str, rows: Sequence, more: Callable[[Mapping], str]) -> list:
    """A section with one line for each of `rows`; nothing when there are none."""
    if not rows:
        return []
    return ["", f"## {title}", *(f"- {_cell(row['review'])}, {_cell(reports.where(row['finding']))}: {more(row)}" for row in rows)]


def render(result: Mapping) -> str:
    found, findings = result["counts"], result["findings"]
    lines = [f"# Judge of {_cell(result['config'])}", "",
             f"Run `{_cell(result['run'])}`, judged by `{_cell(result['model'])}` at temperature {result['temperature']:g}"
             f"{''.join(f', {text}' for text in [*sampling_texts(result['sampling']), *thinking_texts(result.get('thinking') or {})])} "
             "with the prompt "
             f"`{_cell(result['prompt']['file'])}` (sha256 {result['prompt']['sha256'][:12]}). The judge is a model too, and nothing "
             "checks it: read a sample of the findings yourself. It was given each finding and the known defects of its change, "
             "and nothing of what the verifiers or the rubric made of it.", "",
             "## What the findings are",
             f"- {found['findings']} finding(s): {readings_text(found)}.",
             f"- Give the fix's reason, but were thrown away by the pipeline: {found['thrown_away']}.", "",
             "## The expected defects" if result["expected"] is not None else "## The known defects",
            f"{defects_text(result['defects'], result['expected'] is not None)}.", "",
             "| Defect | Change | Reviews | Found | Thrown away | Missed | Not known | What was wrong |", "|---|---|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join([defect["id"], defect["change"], *(str(defect[key]) for key in (
        "reviews", "found", "thrown_away", "missed", "not_known")), _cell(defect["claim"], 240)]) + " |" for defect in result["defects"]]
    if result.get("baselines"):
        lines += ["", "## Against the baseline", *(f"- {_cell(line, 800)}" for line in baselines.lines(result["baselines"]))]
    lines += _listed("Thrown away by the pipeline, though they give the fix's reason", [row for row in findings if row["lost"]],
                     lambda row: f"{row['outcome']}; judge {_cell(_judge_with_reason(row), 300)}")
    lines += _listed("A different reason on a line the fix changed", [row for row in findings if row["reading"] == DIFFERENT_REASON],
                     lambda row: f"{_cell(row['finding'].get('claim') or '')} (judge: {_cell(row['judge']['reason'], 300)})")
    lines += _listed("On clean changes: check each one, the change may hold a defect nobody has listed",
                     [row for row in findings if row["reading"] == FALSE_ALARM],
                     lambda row: f"{row['outcome']}; {_cell(row['finding'].get('claim') or '', 300)}")
    if result["rubric"] is not None:
        lines += ["", "## Where the rubric and the judge stand",
                  f"{rubric_counts_text(result['rubric'])}. They agree when the rubric matches the finding to an entry and the judge to a "
                  "known defect, or when neither matches it to anything; whether the entry is the right kind is not checked. A finding has no rubric answer when it was thrown away before the "
                  "classifier, or the classifier could not answer."]
        differing = [row for row in findings if row["verdict"] == DIFFER]
        first = [id(row) for row in differing[:READ_THESE]]
        lines += _listed("Where they differ", differing, lambda row: (
            f"{'**read this** ' if id(row) in first else ''}rubric {_cell(_rubric_text(row))}; judge "
            f"{_cell(_judge_with_reason(row), 300)}"))
    rubric_column = result["rubric"] is not None
    lines += ["", "## Every finding",
              "| Review | Where | Claim | Pipeline |" + (" Rubric |" if rubric_column else "") + " Judge | What it is |",
              "|---|---|---|---|---|---|" + ("---|" if rubric_column else "")]
    for row in findings:
        cells = [_cell(row["review"], 60), _cell(reports.where(row["finding"]), 80), _cell(row["finding"].get("claim") or ""),
                 _cell(row["outcome"], 40), *([_cell(_rubric_text(row), 60)] if rubric_column else []),
                 _cell(_judge_with_reason(row), 240), row["reading"]]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def earlier_model(folder: Path) -> Optional[str]:
    """The model of the judge result already in the run's folder, which `write` replaces: its name, `"unknown"` when there is
    a file that cannot be read as a result, and None when there is no earlier result."""
    path = Path(folder) / JUDGE_JSON
    if not path.exists():
        return None
    try:
        model = json.loads(path.read_text(encoding="utf-8"))["model"]
    except (OSError, ValueError, KeyError, TypeError):
        return "unknown"
    return model if isinstance(model, str) and model else "unknown"


def write(folder: Path, result: Mapping) -> tuple:
    """Saves the judge's result as `judge.json` and `judge.md` in the run's folder, each in one step. The run's own report is
    left as it is. Returns their paths."""
    folder = Path(folder)
    written = []
    for name, text in ((JUDGE_JSON, json.dumps(result, indent=2, default=str) + "\n"), (JUDGE_MD, render(result))):
        path = folder / name
        temporary = folder / f"{name}.tmp"
        temporary.write_text(text, encoding="utf-8", errors="replace")
        os.replace(temporary, path)
        written.append(path)
    return tuple(written)
