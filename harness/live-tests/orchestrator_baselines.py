"""How often a config's pipeline finds each known defect: the record of it, and a later judged run set beside that record.

A run's own report cannot say this: a finding's lines say where a model looked, not what it claimed, so whether one states a
known defect is the judge's answer (`orchestrator_judge.py`). The record is `<config name>.baselines.json`, beside the config:

  `record`   its contents, from a finished run and (for a change with known defects) the judge's result of it: for each known
             defect, in how many of the run's reviews it was found. For a clean change, which has no defect to find, the most
             findings any one run raised on it (`expect`, which the run's own report compares too).
  `compare`  a judged run beside such a file, or beside another config's (a copy with one model or prompt changed): for each
             known defect, the reviews that found it then and now; for a clean change, the findings on it beside the file's
             limit. A few runs are a small sample.

The two are compared only when they count the same thing: the same commits and defects and a complete run, and for the defect
counts also the same judge (its model, prompt and request settings, since another judge reads the same finding differently),
the same `testing.judge.findings` and no defect whose answer is not known. Otherwise the answer is why not. The REVIEWERS' models and prompts are not checked:
they are what a comparison is for.

Standard library only, apart from the harness's own modules.
"""

from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import orchestrator_report as reports  # first: it puts `harness/orchestrator/`, where the next one is, on sys.path
import orchestrator_control as control  # isort: skip  # pyright: ignore[reportMissingImports]

PARTIAL_WHY = reports.PARTIAL_WHY

# What of a judge's result decides how it reads a finding, and so has to be the same for two counts to be compared.
_JUDGE_KEYS = ("model", "temperature", "sampling", "thinking")


class NotRecordable(Exception):
    """A run that cannot be a baseline; the message says why."""


def judge_identity(result: Mapping) -> dict:
    return {**{key: result[key] for key in _JUDGE_KEYS}, "promptSha256": result["prompt"]["sha256"]}


def models_text(report: Mapping) -> str:
    """The models that made a run's findings, by stage, and the calling model."""
    by_stage: dict = {}
    for row in report["reviewers"]:
        by_stage.setdefault(row["stage"], []).append(row["model"])
    return "; ".join([*(f"{stage}: {', '.join(names)}" for stage, names in by_stage.items()), f"caller: {report['run']['caller']}"])


def _reviewed(report: Mapping, changes: Sequence) -> list:
    return [change for change in changes if change.change_id in report["run"]["changes"]]


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _covered(change, result: Mapping) -> bool:
    """Whether `testing.judge.findings` covers the change: a list covers only the changes it names."""
    expected = result["expected"]
    return not isinstance(expected, dict) or change.change_id in expected


def _why_not_defects(path: Path, data: Mapping, result: Mapping) -> str:
    """Why the file's defect counts and this run's are not set beside each other; "" when they are."""
    then = data.get("defects")
    if then is None:
        return f"{path.name} holds no defect counts"
    if not isinstance(then, dict) or not all(isinstance(entry, dict) and _is_count(entry.get("found"))
                                             and _is_count(entry.get("reviews")) for entry in then.values()):
        return f"{path.name}: 'defects' needs, for each defect, the whole numbers 'found' and 'reviews'"
    judge, recorded = judge_identity(result), data.get("judge")
    differing = [key for key, value in judge.items() if not isinstance(recorded, dict) or recorded.get(key) != value]
    if differing:
        return f"{path.name} was counted by another judge (not the same {', '.join(differing)})"
    if data.get("findings") != result["expected"]:
        return f"testing.judge.findings differs: {data.get('findings')!r} in {path.name}, {result['expected']!r} now"
    now = {defect["id"]: defect for defect in result["defects"]}
    if set(now) != set(then):
        return f"{path.name} counts {', '.join(sorted(then)) or 'none'}, and this run was judged on {', '.join(sorted(now)) or 'none'}"
    unknown = [name for name, defect in now.items() if defect["not_known"]]
    if unknown:
        return f"whether {', '.join(unknown)} was found is not known for every review of this run"
    return ""


def _clean(path: Path, data: Mapping, report: Mapping) -> tuple:
    """`({"found", "limit", "met"}, "")` of the findings on the clean changes, or `(None, why they are not compared)`. They are
    counted without the judge, so which judge counted the file does not matter."""
    expect = data.get("expect")
    limit = expect.get("max_clean_false_positives") if isinstance(expect, dict) else None
    if not isinstance(limit, (int, float)) or isinstance(limit, bool):
        return None, f"{path.name} holds no limit on the findings on a clean change"
    totals = report["totals"]["after"] if report["totals"]["after"] is not None else report["totals"]["before"]
    if totals is None or not totals["scored"]:
        return None, "this run has no count of the findings on a clean change"
    if totals["partial"]:
        return None, f"the count of the findings on a clean change may be short: {PARTIAL_WHY}"
    found = totals["clean_false_positives_max"]
    return {"found": found, "limit": limit, "met": found <= limit}, ""


def compare(path: Path, report: Mapping, result: Mapping, changes: Sequence) -> dict:
    """A judged run (its `report`, and the judge's `result`) beside the baselines file at `path`. `{"file", "compared": False,
    "why"}`, or `{"file", "compared": True, "why", "measured", "models", "baseline_models", "defects", "clean"}`: each defect
    with the reviews that found it now (`found` of `reviews`) and then (`baseline_found` of `baseline_reviews`); `clean`, for a
    clean change, the findings on it in the run that raised the most beside the file's limit (None when there is no such
    count); and `why`, what of the two was left out, "" when nothing was."""
    path = Path(path)
    data, why = reports.read_baselines(path)
    if data is not None:
        status = report["run"].get("status")
        why = (reports.reviewed_other_commits(report, changes)
               or reports.measured_on_other(path, data, _reviewed(report, changes))
               or ("" if status == control.COMPLETE else f"the run is {status}, not complete"))
    if data is None or why:
        return {"file": path.name, "compared": False, "why": why}
    covered = [change for change in _reviewed(report, changes) if _covered(change, result)]
    rows: list = []
    clean, reasons = None, []
    if any(not change.clean for change in covered):
        why = _why_not_defects(path, data, result)
        if why:
            reasons.append(why)
        else:
            then = data["defects"]
            rows = [{"id": defect["id"], "change": defect["change"], "found": defect["found"], "reviews": defect["reviews"],
                     "baseline_found": then[defect["id"]]["found"], "baseline_reviews": then[defect["id"]]["reviews"]}
                    for defect in result["defects"]]
    if any(change.clean for change in covered):
        clean, why = _clean(path, data, report)
        if why:
            reasons.append(why)
    if not rows and clean is None:
        return {"file": path.name, "compared": False, "why": "; ".join(reasons) or "no change the run reviewed is covered"}
    return {"file": path.name, "compared": True, "why": "; ".join(reasons), "measured": str(data["measured"]),
            "models": models_text(report), "baseline_models": str(data.get("model", "")), "defects": rows, "clean": clean}


def lines(compared: Mapping) -> list:
    """The comparison for a person, a line each: the command prints them and `judge.md` lists them."""
    if not compared["compared"]:
        return [f"not compared ({reports.one_line(compared['why'], 400)})"]
    said = [f"against {reports.one_line(compared['file'])}, measured {reports.one_line(compared['measured'])}"]
    if compared["why"]:
        said.append(f"not compared: {reports.one_line(compared['why'], 400)}")
    said += [f"{row['id']} ({row['change']}): found in {row['found']} of {row['reviews']} review(s); baseline "
             f"{row['baseline_found']} of {row['baseline_reviews']}" for row in compared["defects"]]
    clean = compared["clean"]
    if clean:
        said.append(f"clean change: {clean['found']:g} finding(s) in the run with the most; baseline at most {clean['limit']:g} "
                    f"({'met' if clean['met'] else 'NOT met'})")
    return [*said, f"models of this run: {reports.one_line(compared['models'], 600)}",
            f"models of the baseline: {reports.one_line(compared['baseline_models'], 600)}"]


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def _judged_other_defects(result: Mapping, reviewed: Sequence, shown: Callable) -> str:
    """What differs between the defects `result` was judged on and the change list's now, for the changes reviewed; "" when
    nothing does. The defects the judge was told of are copied into the file from the change list, so they must be the same.
    The judge is shown every known defect of a change, expected or not, so `result["shown"]` (a hash of what it read, for
    each change it judged findings of) is compared with `shown(change)`, the same hash of the change list now."""
    now = {(defect.id, defect.claim, change.change_id) for change in reviewed for defect in change.defects}
    judged = {(defect["id"], defect["claim"], defect["change"]) for defect in result["defects"]}
    differing = judged - now
    if not isinstance(result["expected"], dict):  # every known defect was expected, so each must have been judged
        differing |= now - judged
    named = {change for _name, _claim, change in differing}
    read = result["shown"]
    other = {change.change_id for change in reviewed if change.change_id in read and read[change.change_id] != shown(change)}
    return ", ".join(sorted({f"{name} of {change}" for name, _claim, change in differing})
                     + sorted(f"what the judge read of {change}" for change in other - named))


def record(report: Mapping, result: Optional[Mapping], changes: Sequence, entries: Sequence, *, measured: str, machine: str,
           builds: Mapping, shown: Callable) -> dict:
    """The contents of a baselines file for a finished run. `result` is the judge's (None when the run has none: a run of clean
    changes only needs none). `entries` are the change list's own entries, as its file holds them; those of the changes the run
    reviewed are copied, so that a list that changes later is noticed. `builds` says which build of each model this machine
    has: an id can be another build on another machine. `shown(change)` is what the judge reads of a change's known defects, as a
    hash (`orchestrator_judge.shown_to_judge`). Raises `NotRecordable`."""
    status, runs = report["run"].get("status"), report["run"]["runs"]
    if status != control.COMPLETE:
        raise NotRecordable(f"the run is {status}, not complete")
    moved = reports.reviewed_other_commits(report, changes)
    if moved:
        raise NotRecordable(moved)
    reviewed = _reviewed(report, changes)
    if result is None and any(not change.clean for change in reviewed):
        raise NotRecordable("the run is not judged, and only the judge says which defects were found: run `judge` first")
    data: dict = {
        "runType": "live", "measured": measured, "runs": runs, "run": report["run"]["folder"], "machine": machine,
        "note": f"A small sample: {runs} run(s) of each change. A difference of one review may be chance.",
        "model": models_text(report), "builds": dict(builds),
        "metadata": {"changes": [entry for entry in entries if entry["id"] in report["run"]["changes"]]}}
    if result is not None and result["defects"]:
        if "shown" not in result:
            raise NotRecordable("the judge's result does not say what it read of the known defects: run `judge` again")
        changed = _judged_other_defects(result, reviewed, shown)
        if changed:
            raise NotRecordable(f"the change list's known defects are not the ones the run was judged on ({changed}): run `judge` again")
        unknown = [defect["id"] for defect in result["defects"] if defect["not_known"]]
        if unknown:
            raise NotRecordable(f"whether {', '.join(unknown)} was found is not known for every review")
        data["judge"] = judge_identity(result)
        data["findings"] = result["expected"]
        data["defects"] = {defect["id"]: {"found": defect["found"], "reviews": defect["reviews"]} for defect in result["defects"]}
    totals = report["totals"]["after"] if report["totals"]["after"] is not None else report["totals"]["before"]
    if any(change.clean for change in reviewed) and totals is not None and totals["scored"]:
        if totals["partial"]:
            raise NotRecordable(f"the count of the findings on a clean change may be short: {PARTIAL_WHY}")
        data["expect"] = {"max_clean_false_positives": totals["clean_false_positives_max"]}
    if "defects" not in data and "expect" not in data:
        raise NotRecordable("it counted no known defect and no finding on a clean change, so there is nothing to record")
    return data
