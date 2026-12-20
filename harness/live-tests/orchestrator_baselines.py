"""How often a config's pipeline finds each known defect: the record of it, and a later run set beside that record.

This is what says whether another model or another prompt is better or worse. A run's own report cannot: a finding's lines say
where a model looked, not what it claimed, so whether one states a known defect is the judge's answer (`orchestrator_judge.py`).
Both halves therefore belong to `orchestrate.py judge`:

  `record`   the contents of a baselines file, `<config name>.baselines.json`, from a judged run: for each known defect, in how
             many of the run's reviews it was found.
  `compare`  a judged run beside such a file, defect by defect: BETTER, SAME or WORSE, by the share of the reviews that found it,
             so a run of one review can be set beside a record of three. The file may be another config's, which is how a copy
             of a config with one model or prompt changed is compared with the original.

LIKE FOR LIKE. The counts are compared only when they count the same thing: the same commits and defects, a complete run, and the
same judge (its model, temperature and prompt text), since another judge reads the same finding differently. Otherwise the
answer is why not, never a pass. The REVIEWERS' models and prompts are not checked: they are what a comparison is for.

A result that is worse is a result, not a fault: nothing here changes an exit code. A clean change has no defect to find; its
number is the findings raised on it (`expect` in the file, `orchestrator_report.compare_bars`).

Standard library only, apart from the harness's own modules.
"""

import math
from pathlib import Path
from typing import Mapping, Optional, Sequence

import orchestrator_report as reports  # first: it puts `harness/orchestrator/`, where the next one is, on sys.path
import orchestrator_control as control  # isort: skip  # pyright: ignore[reportMissingImports]

BETTER, SAME, WORSE = "better", "same", "worse"


def _not_compared(why: str) -> dict:
    return {"compared": False, "why": why}


def _reviewed(report: Mapping, changes: Sequence) -> list:
    """The changes of the list that the run reviewed."""
    return [change for change in changes if change.change_id in report["run"]["changes"]]


def models_text(report: Mapping) -> str:
    """The models that made a run's findings, by stage, and the calling model."""
    by_stage: dict = {}
    for row in report["reviewers"]:
        by_stage.setdefault(row["stage"], []).append(row["model"])
    return "; ".join([*(f"{stage}: {', '.join(names)}" for stage, names in by_stage.items()), f"caller: {report['run']['caller']}"])


def judge_identity(result: Mapping) -> dict:
    """What decides how a finding is read: the judge's model, its temperature and the text of its prompt."""
    return {"model": result["model"], "temperature": result["temperature"], "promptSha256": result["prompt"]["sha256"]}


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _counts_problem(defects: object) -> str:
    """What is wrong with a file's `defects`, `{"F2": {"found": 2, "reviews": 3}}`; "" when nothing is."""
    if not isinstance(defects, dict) or not defects:
        return "does not say how often each known defect was found"
    for name, entry in defects.items():
        if not isinstance(entry, dict) or not _is_count(entry.get("found")) or not _is_count(entry.get("reviews")) \
                or not entry["reviews"] or entry["found"] > entry["reviews"]:
            return f"has no usable count for {name}: it needs 'found' and 'reviews', whole numbers with found at most reviews"
    return ""


def _compare_defects(path: Path, data: Mapping, report: Mapping, result: Mapping, changes: Sequence) -> dict:
    problem = _counts_problem(data.get("defects"))
    if problem:
        return _not_compared(f"{path.name} {problem}")
    other = reports.measured_on_other(path, data, _reviewed(report, changes))
    if other:
        return _not_compared(other)
    status = report["run"].get("status")
    if status != control.COMPLETE:
        return _not_compared(f"the run is {status}, not complete")
    judge = judge_identity(result)
    differing = [key for key in judge if not isinstance(data.get("judge"), dict) or data["judge"].get(key) != judge[key]]
    if differing:
        return _not_compared(f"{path.name} was counted by another judge (its {', '.join(differing)} differ{'s' * (len(differing) == 1)}), "
                             "which may read the same finding differently")
    now = {defect["id"]: defect for defect in result["defects"]}
    then = data["defects"]
    if set(now) != set(then):
        return _not_compared(f"{path.name} counts {', '.join(sorted(then))}, and this run was judged on {', '.join(sorted(now)) or 'none'}")
    unknown = [name for name, defect in now.items() if defect["not_known"]]
    if unknown:
        return _not_compared(f"whether {', '.join(unknown)} was found is not known for every review of this run")
    rows = []
    for name, defect in now.items():
        # The shares as whole numbers, so that 1 of 3 and 2 of 6 are the same one.
        mine, theirs = defect["found"] * then[name]["reviews"], then[name]["found"] * defect["reviews"]
        rows.append({"id": name, "change": defect["change"], "found": defect["found"], "reviews": defect["reviews"],
                     "baseline_found": then[name]["found"], "baseline_reviews": then[name]["reviews"],
                     "verdict": BETTER if mine > theirs else WORSE if mine < theirs else SAME})
    return {"compared": True, "defects": rows}


def compare(path: Path, report: Mapping, result: Mapping, changes: Sequence) -> dict:
    """A judged run (its `report`, and the judge's `result`) beside the baselines file at `path`: `{"file", "compared", "why"}`,
    and when the file could be read what it was measured with, `defects` and `clean`. Each of those two is None when the file
    holds no such number, and otherwise says itself whether it was compared."""
    path = Path(path)
    data, why = reports.read_baselines(path)
    if data is None:
        return {"file": path.name, **_not_compared(why)}
    defects = _compare_defects(path, data, report, result, changes) if data.get("defects") or not data.get("expect") else None
    clean = reports.compare_bars(path, data, str(report["run"].get("status")), _reviewed(report, changes),
                                 report["totals"]["before"], report["totals"]["after"]) if data.get("expect") else None
    parts = [part for part in (defects, clean) if part is not None]
    return {"file": path.name, "compared": any(part["compared"] for part in parts),
            "why": "; ".join(part["why"] for part in parts if not part["compared"]),
            "measured": str(data["measured"]), "model": str(data.get("model", "")), "this_run": models_text(report),
            "defects": defects, "clean": clean}


def lines(compared: Mapping) -> list:
    """The comparison for a person, a line each: the command prints them and `judge.md` lists them."""
    if not compared["compared"]:
        return [f"not compared ({reports.one_line(compared['why'], 400)})"]
    said = [f"against {reports.one_line(compared['file'])}, measured {reports.one_line(compared['measured'])}"]
    if compared["why"]:
        said.append(f"not compared: {reports.one_line(compared['why'], 400)}")
    rows = compared["defects"]["defects"] if compared["defects"] and compared["defects"]["compared"] else []
    for row in rows:
        said.append(f"{row['id']} ({row['change']}): {row['verdict'].upper()}, found in {row['found']} of {row['reviews']} review(s); "
                    f"baseline {row['baseline_found']} of {row['baseline_reviews']}")
    if any(row["reviews"] < row["baseline_reviews"] and row["verdict"] != SAME for row in rows):
        said.append("this run has fewer reviews than the baseline, so a difference may be chance: repeat it with --runs")
    if compared["clean"] and compared["clean"]["compared"]:
        said += [f"{bar['bar']}: {'met' if bar['passed'] else 'NOT met'}, {bar['got']:g} per run; baseline at most {bar['limit']:g}"
                 for bar in compared["clean"]["bars"]]
    if compared["model"] != compared["this_run"]:
        said += [f"models of this run: {reports.one_line(compared['this_run'], 600)}",
                 f"models of the baseline: {reports.one_line(compared['model'], 600)}"]
    return said


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def not_recordable(report: Mapping, result: Mapping, changes: Sequence) -> str:
    """Why a judged run cannot be recorded as a baseline: a number that was not fully counted would pass for a result. "" when
    it can."""
    status = report["run"].get("status")
    if status != control.COMPLETE:
        return f"the run is {status}, not complete"
    if result["counts"]["not_judged"]:
        return f"{result['counts']['not_judged']} finding(s) were not judged"
    unknown = [defect["id"] for defect in result["defects"] if defect["not_known"]]
    if unknown:
        return f"whether {', '.join(unknown)} was found is not known for every review"
    if not result["defects"] and _clean_count(report, changes) is None:
        return "it has no known defect to find and no count of the findings on a clean change"
    return ""


def _clean_count(report: Mapping, changes: Sequence) -> Optional[float]:
    """The findings on clean changes per run, at the end of the pipeline; None when no clean change was reviewed or counted."""
    totals = report["totals"]["after"] if report["totals"]["after"] is not None else report["totals"]["before"]
    if totals is None or not totals["scored"] or not any(change.clean for change in _reviewed(report, changes)):
        return None
    return totals["clean_false_positives"]


def record(report: Mapping, result: Mapping, changes: Sequence, entries: Sequence, *, measured: str, machine: str,
           builds: Mapping) -> dict:
    """The contents of a baselines file for a judged run that `not_recordable` finds nothing wrong with. `entries` are the change
    list's own entries, as its file holds them; those of the changes the run reviewed are copied, so that a list that changes
    later is noticed. `builds` says which build of each model LM Studio had: an id can be another build on another machine."""
    data: dict = {
        "measured": measured, "runType": "live", "run": report["run"]["folder"], "runs": report["run"]["runs"], "machine": machine,
        "note": f"A small sample: {report['run']['runs']} run(s) of each change. A difference of one review may be chance.",
        "model": models_text(report), "builds": dict(builds), "judge": judge_identity(result),
        "metadata": {"changes": [entry for entry in entries if entry["id"] in report["run"]["changes"]]}}
    if result["defects"]:
        data["defects"] = {defect["id"]: {"found": defect["found"], "reviews": defect["reviews"]} for defect in result["defects"]}
    clean = _clean_count(report, changes)
    if clean is not None:
        # The bar is a ceiling in whole findings, so the run it was counted on meets it.
        data["expect"] = {"max_clean_false_positives": math.ceil(clean)}
    return data
