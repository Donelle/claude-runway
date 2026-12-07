"""A judge for a finished full-pipeline run: an independent reading of each finding, set beside what the rubric made of it.

The rubric is answered by a small local classifier (a yes/no question for each finding and entry, averaged over classifiers).
Nothing checks it. The judge is a second model that reads the same findings and says which seeded item of the answer key
each one states (B1-B7 bugs, D1-D4 decoys), or none, so that a person can see where the two disagree. It is the harness's
own tool: it is not part of a review, and the review tool never sees it. How it runs is `testing.judge` of the run's config,
as `callerModel` is, because each machine and format has models of its own: its `model` (`--judge-model` replaces it), the
`contextLength` it is loaded with and its prompt, the file `promptFile`, as the caller's is `callerPromptFile`: no wording is
kept in code. A reply's token limit is the room the context has left after the request, worked out for each one (a model that
thinks first spends most of its reply thinking, which counts against the limit; a fixed number left the longest thinker
"unjudged"); `maxReplyTokens`, optional, replaces it.

WHAT IT READS: every finding the run's report lists for each review, not only the classified ones. A finding that grounding
dropped (its quote is not in the file) or that the verifiers rejected never reaches the classifier, so the rubric has no
answer for it; the judge still places it, and the report says when the pipeline threw away something the judge matches to a
seeded item.

WHAT IT IS NOT GIVEN: the rubric's entry, level or probability, and what the verifiers made of the finding. It sees the
finding (file, lines, class, claim, failing input, quoted code) and the key's items, so it cannot be led by the rubric.

THE RULE THAT MATTERS MOST: a reply that cannot be read, or a request that failed, is "unjudged", with the reason. It is never
read as "none", which is a real answer (the finding states no seeded item).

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

import orchestrator_report as reports  # noqa: E402
from verifier_reviewer_lib import REJECTED  # noqa: E402

JUDGE_JSON = "judge.json"
JUDGE_MD = "judge.md"
# The most one request may take when neither the config's `timeoutSeconds` nor `--timeout` says. A model that answers at once
# needs a few seconds; one that thinks before it answers can take the whole limit, and one that loops is ended by it.
REQUEST_TIMEOUT_SECONDS = 120
# How much of a finding's text goes into the request, so that one very long claim cannot crowd out the key's items.
_FIELD_CHARS = 700
# How many differing findings the report marks "to read": the judge is a model too, and a person checks a sample.
READ_THESE = 5
NONE = "none"

# What the pipeline did with a finding.
CLASSIFIED = "classified"
UNCLASSIFIED = "unclassified"
NOT_CLASSIFIED = "not classified"
REJECTED_BY_VERIFIERS = "rejected by verification"
UNGROUNDED = "dropped as ungrounded"
# Findings the pipeline threw away before the classifier: the rubric has no answer for them.
DROPPED = (REJECTED_BY_VERIFIERS, UNGROUNDED)

AGREE = "agree"
DIFFER = "differ"
NO_RUBRIC_ANSWER = "no rubric answer"
NOT_JUDGED = "not judged"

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
    """The `report.json` of a run's folder. Raises `NotJudgeable` for one that is not there, cannot be read, or is not of a
    full pipeline (a reasoning stage, and a classifier whose answers the judge is checking)."""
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
    missing = [stage for stage in ("reasoning", "classifier") if stage not in stages]
    if missing:
        raise NotJudgeable(f"{report['run'].get('config')} runs {', '.join(stages)}: only a run with a {' and a '.join(missing)} "
                           "stage has findings and a rubric answer to compare (use a pipeline-*-all config)")
    return report


def findings_of(report: Mapping) -> list:
    """Every finding the report lists, as `{"review", "change", "finding", "outcome", "rubric"}`, in report order. `rubric` is
    `{"entry", "level", "confidence"}` when the classifier answered (all None for "matched no entry"), and None for a
    finding it was never asked about. A review with no result lists none."""
    rows: list = []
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
            rows += [row(found["finding"], NOT_CLASSIFIED, note="the classifier stage gave no result")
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
                        rows.append(row(unit, NOT_CLASSIFIED, note="the classifier stage gave no result"))
        rows += [row(found["finding"], REJECTED_BY_VERIFIERS) for found in result["verification"] or ()
                 if found["status"] == REJECTED]
        rows += [row(found["finding"], UNGROUNDED, note=found["reason"]) for found in result["ungrounded"]]
    return rows


# ---------------------------------------------------------------------------
# Asking the judge
# ---------------------------------------------------------------------------


def key_text(tags: Sequence) -> str:
    """The answer key as the judge reads it: each change, then its items. Nothing of the rubric."""
    lines: list = []
    for tag in tags:
        if tag.clean:
            lines.append(f"{tag.tag_id}: no defect at all (a finding about it matches no item)")
            continue
        lines.append(f"{tag.tag_id}:")
        lines += [f"  {bug.id} (a planted bug) in {bug.file}: {bug.claim}" for bug in tag.bugs]
        lines += [f"  {decoy.id} (a false alarm: the code is fine) in {decoy.file}: {decoy.claim}" for decoy in tag.decoys]
    return "\n".join(lines)


def build_request(row: Mapping, tag) -> str:
    """What the judge is asked for one finding: the items of the change it was made on (`tag`) and the finding. It holds
    nothing from the rubric's answer."""
    finding = row["finding"]
    shown = {name: reports.one_line(finding.get(name) or "", _FIELD_CHARS) for name in ("claim", "failing_input", "quote")}
    return (f"Known items:\n{key_text([tag])}\n\n"
            f"The finding below was made on {row['change']}.\n"
            f"Where: {reports.one_line(reports.where(finding), 200)}\n"
            f"Kind: {reports.one_line(finding.get('class') or '', 80)}\n"
            f"Claim: {shown['claim']}\n"
            f"Failing input: {shown['failing_input']}\n"
            f"Quoted code: {shown['quote']}\n\n"
            "Which known item, if any, does this finding state?")


_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MATCH = re.compile(r"^[ \t]*MATCH:[ \t]*(\S.*?)[ \t]*$", re.IGNORECASE | re.MULTILINE)
_REASON = re.compile(r"^[ \t]*REASON:[ \t]*(\S.*?)[ \t]*$", re.IGNORECASE | re.MULTILINE)


def parse_reply(text: str, ids: Sequence[str]) -> tuple:
    """`(match, reason)` of a reply: `match` is one of `ids` (the items of the finding's change) or None for "none". Raises
    `ValueError` saying what is wrong with a reply that is not exactly one `MATCH:` line (one of `ids`, or none) and one
    `REASON:` line, with no other text (a `<think>` block aside). Never guesses."""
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
        raise ValueError(f"MATCH is {reports.one_line(said, 40)!r}, which is neither an item of the finding's change nor none")
    return by_name[said.casefold()], reasons[0]


def judge(rows: Sequence, tags: Sequence, ask: Callable[[str, str], str], system: str,
          stop: Callable[[], bool] = lambda: False) -> list:
    """One judgment for each row, in order: `{"status": "judged", "match": id or None, "reason"}` or `{"status": "unjudged",
    "why"}`. A finding is placed only among the items of the change it was made on: a reply naming an item of another change
    cannot be read, so it is unjudged. A request that failed or a reply that cannot be read is unjudged; the other findings are
    still judged. `stop()` is asked before each request: when it is true this raises `Stopped` (a request already sent is
    waited for)."""
    by_change = {tag.tag_id: tag for tag in tags}
    judgments: list = []
    for row in rows:
        if stop():
            raise Stopped("asked to stop")
        tag = by_change.get(row["change"])
        if tag is None:
            judgments.append({"status": "unjudged", "why": f"the answer key has no change {row['change']}"})
            continue
        ids = [item.id for item in (*tag.bugs, *tag.decoys)]
        try:
            match, reason = parse_reply(ask(system, build_request(row, tag)), ids)
        except AskFailed as exc:
            judgments.append({"status": "unjudged", "why": str(exc)})
        except ValueError as exc:
            judgments.append({"status": "unjudged", "why": f"the reply cannot be read: {exc}"})
        else:
            judgments.append({"status": "judged", "match": match, "reason": reason})
    return judgments


# ---------------------------------------------------------------------------
# Setting the two side by side
# ---------------------------------------------------------------------------


def _level_of(match: Optional[str], tags: Sequence) -> Optional[str]:
    """The level the rubric gives an item: a bug is high, a decoy low. None for no match."""
    for tag in tags:
        if any(bug.id == match for bug in tag.bugs):
            return "high"
        if any(decoy.id == match for decoy in tag.decoys):
            return "low"
    return None


def compare(rows: Sequence, judgments: Sequence, tags: Sequence) -> list:
    """Each row with its judgment and how they stand: `verdict` is agree, differ, no rubric answer (the finding was dropped
    before the classifier, or the classifier could not answer it) or not judged. `same_level` compares only the level (bug or decoy), the coarser reading. `lost` is true for
    a finding the pipeline threw away before the classifier that the judge matches to a seeded item."""
    compared: list = []
    for row, judgment in zip(rows, judgments, strict=True):
        match = judgment.get("match")
        rubric = row["rubric"]
        if judgment["status"] != "judged":
            verdict, same_level = NOT_JUDGED, None
        elif rubric is None:
            verdict, same_level = NO_RUBRIC_ANSWER, None
        else:
            verdict = AGREE if rubric["entry"] == match else DIFFER
            same_level = rubric["level"] == _level_of(match, tags)
        lost = judgment["status"] == "judged" and match is not None and row["outcome"] in DROPPED
        compared.append({**row, "judge": judgment, "verdict": verdict, "same_level": same_level, "lost": lost})
    return compared


def counts(compared: Sequence) -> dict:
    total = {verdict: sum(1 for row in compared if row["verdict"] == verdict)
             for verdict in (AGREE, DIFFER, NO_RUBRIC_ANSWER, NOT_JUDGED)}
    with_both = [row for row in compared if row["same_level"] is not None]
    return {"findings": len(compared), **{key.replace(" ", "_"): value for key, value in total.items()},
            "same_level": sum(1 for row in with_both if row["same_level"]), "with_both_answers": len(with_both),
            "lost_before_classifier": sum(1 for row in compared if row["lost"])}


def own_model_problem(model: str, report: Mapping) -> Optional[str]:
    """Why `model` should not judge this run: it is one of the reviewers' models (reasoning, verifier, classifier), which wrote
    or checked the findings and gave the rubric's answer, so it would grade its own work. None when it is not. The calling model
    is not one of them: it only sends the call to the review tool and writes none of the findings, so it may judge."""
    used = {row["model"] for row in report["reviewers"]}
    if model in used:
        return (f"{model} is one of the reviewers' models of this run ({', '.join(sorted(used))}), so it would grade its own "
                "work. Name another in the config's testing.judge.model or with --judge-model, or pass --allow-same-model")
    return None


def build(report: Mapping, tags: Sequence, model: str, ask: Callable[[str, str], str], system: str, prompt_file: str,
          stop: Callable[[], bool] = lambda: False) -> dict:
    """The judge's result for a run's report: its model, its prompt (the file, and a hash of the text so that results from
    different wordings can be told apart), the counts and every finding with both answers."""
    rows = findings_of(report)
    compared = compare(rows, judge(rows, tags, ask, system, stop), tags)
    return {"model": model, "prompt": {"file": prompt_file, "sha256": hashlib.sha256(system.encode("utf-8")).hexdigest()},
            "run": report["run"]["folder"], "config": report["run"]["config"], "counts": counts(compared), "findings": compared}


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
    if judgment["status"] != "judged":
        return f"NOT JUDGED: {judgment['why']}"
    return judgment["match"] or NONE


def _judge_with_reason(row: Mapping) -> str:
    judgment = row["judge"]
    return _judge_text(row) + (f": {judgment['reason']}" if judgment["status"] == "judged" else "")


def render(result: Mapping) -> str:
    found = result["counts"]
    differing = [row for row in result["findings"] if row["verdict"] == DIFFER]
    lost = [row for row in result["findings"] if row["lost"]]
    lines = [f"# Judge of {_cell(result['config'])}", "",
             f"Run `{_cell(result['run'])}`, judged by `{_cell(result['model'])}` with the prompt "
             f"`{_cell(result['prompt']['file'])}` (sha256 {result['prompt']['sha256'][:12]}). The judge is a model too, and it is not "
             "checked: read the findings marked *read this* yourself. It was given each finding and the answer key's items, "
             "and nothing of the rubric's answer.", "",
             "## Where the rubric and the judge stand",
             f"- {found['findings']} finding(s): {found['agree']} agree, {found['differ']} differ, {found['no_rubric_answer']} "
             f"had no rubric answer (dropped before the classifier, or the classifier could not answer), "
             f"{found['not_judged']} not judged.",
             f"- Bug or decoy, ignoring which one: the same level for {found['same_level']} of {found['with_both_answers']} "
             "finding(s) that have both answers.",
             f"- Thrown away before the classifier, yet matched to a seeded item by the judge: {found['lost_before_classifier']}."]
    if differing:
        lines += ["", "## Where they differ", *(
            f"- {'**read this** ' if number < READ_THESE else ''}{_cell(row['review'])}, "
            f"{_cell(reports.where(row['finding']))}: rubric {_cell(_rubric_text(row))}; judge {_cell(_judge_text(row))}"
            + (f" ({_cell(row['judge']['reason'], 300)})" if row["judge"]["status"] == "judged" else "")
            for number, row in enumerate(differing))]
    if lost:
        lines += ["", "## Thrown away before the classifier, but the judge matches a seeded item", *(
            f"- {_cell(row['review'])}, {_cell(reports.where(row['finding']))} ({row['outcome']}): judge "
            f"{_cell(_judge_text(row))} ({_cell(row['judge']['reason'], 300)})" for row in lost)]
    lines += ["", "## Every finding", "| Review | Where | Claim | Pipeline | Rubric | Judge | Verdict |",
              "|---|---|---|---|---|---|---|"]
    for row in result["findings"]:
        lines.append("| " + " | ".join([_cell(row["review"], 60), _cell(reports.where(row["finding"]), 80),
                                        _cell(row["finding"].get("claim") or ""), _cell(row["outcome"], 40),
                                        _cell(_rubric_text(row), 60), _cell(_judge_with_reason(row), 240), row["verdict"]]) + " |")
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
