"""How often a config's pipeline finds each known defect: the record of it, and a later judged run set beside that record.

A run's own report cannot say this: a finding's lines say where a model looked, not what it claimed, so whether one states a
known defect is the judge's answer (`orchestrator_judge.py`). The record is `<config name>.baselines.json`, beside the config:

  `record`   its contents, from a finished run and (for a change with known defects) the judge's result of it: for each known
             defect, in how many of the run's reviews it was found. For a clean change, which has no defect to find, the bar on
             the findings raised on it (`expect`, which the run's own report compares).
  `compare`  a judged run beside such a file, or beside another config's (a copy with one model or prompt changed): for each
             known defect, the reviews that found it then and now. Nothing is concluded from the two: a few runs are a small sample.

The two are compared only when they count the same thing: the same commits and defects, a complete run, the same judge (its
model, prompt and request settings, since another judge reads the same finding differently), the same `testing.judge.findings`
and no defect whose answer is not known. Otherwise the answer is why not. The REVIEWERS' models and prompts are not checked:
they are what a comparison is for.

Standard library only, apart from the harness's own modules.
"""

from pathlib import Path
from typing import Mapping, Optional, Sequence

import orchestrator_report as reports  # first: it puts `harness/orchestrator/`, where the next one is, on sys.path
import orchestrator_control as control  # isort: skip  # pyright: ignore[reportMissingImports]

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


def _why_not(path: Path, data: Mapping, report: Mapping, result: Mapping, changes: Sequence) -> str:
    """Why the file's defect counts and this run's are not set beside each other; "" when they are."""
    then = data.get("defects")
    if then is None:
        return f"{path.name} holds no defect counts"
    if not isinstance(then, dict) or not all(isinstance(entry, dict) and _is_count(entry.get("found"))
                                             and _is_count(entry.get("reviews")) for entry in then.values()):
        return f"{path.name}: 'defects' needs, for each defect, the whole numbers 'found' and 'reviews'"
    other = reports.measured_on_other(path, data, _reviewed(report, changes))
    if other:
        return other
    status = report["run"].get("status")
    if status != control.COMPLETE:
        return f"the run is {status}, not complete"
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


def compare(path: Path, report: Mapping, result: Mapping, changes: Sequence) -> dict:
    """A judged run (its `report`, and the judge's `result`) beside the baselines file at `path`. `{"file", "compared": False,
    "why"}`, or `{"file", "compared": True, "measured", "models", "baseline_models", "defects"}`, each defect with the reviews that
    found it now (`found` of `reviews`) and then (`baseline_found` of `baseline_reviews`)."""
    path = Path(path)
    data, why = reports.read_baselines(path)
    why = why if data is None else _why_not(path, data, report, result, changes)
    if data is None or why:
        return {"file": path.name, "compared": False, "why": why}
    then = data["defects"]
    return {"file": path.name, "compared": True, "measured": str(data["measured"]), "models": models_text(report),
            "baseline_models": str(data.get("model", "")),
            "defects": [{"id": defect["id"], "change": defect["change"], "found": defect["found"], "reviews": defect["reviews"],
                         "baseline_found": then[defect["id"]]["found"], "baseline_reviews": then[defect["id"]]["reviews"]}
                        for defect in result["defects"]]}


def lines(compared: Mapping) -> list:
    """The comparison for a person, a line each: the command prints them and `judge.md` lists them."""
    if not compared["compared"]:
        return [f"not compared ({reports.one_line(compared['why'], 400)})"]
    return [f"against {reports.one_line(compared['file'])}, measured {reports.one_line(compared['measured'])}",
            *(f"{row['id']} ({row['change']}): found in {row['found']} of {row['reviews']} review(s); baseline "
              f"{row['baseline_found']} of {row['baseline_reviews']}" for row in compared["defects"]),
            f"models of this run: {reports.one_line(compared['models'], 600)}",
            f"models of the baseline: {reports.one_line(compared['baseline_models'], 600)}"]


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def record(report: Mapping, result: Optional[Mapping], changes: Sequence, entries: Sequence, *, measured: str, machine: str,
           builds: Mapping) -> dict:
    """The contents of a baselines file for a finished run. `result` is the judge's (None when the run has none: a run of clean
    changes only needs none). `entries` are the change list's own entries, as its file holds them; those of the changes the run
    reviewed are copied, so that a list that changes later is noticed. `builds` says which build of each model this machine
    has: an id can be another build on another machine. Raises `NotRecordable`."""
    status, runs = report["run"].get("status"), report["run"]["runs"]
    if status != control.COMPLETE:
        raise NotRecordable(f"the run is {status}, not complete")
    reviewed = _reviewed(report, changes)
    if result is None and any(not change.clean for change in reviewed):
        raise NotRecordable("the run is not judged, and only the judge says which defects were found: run `judge` first")
    data: dict = {
        "runType": "live", "measured": measured, "runs": runs, "run": report["run"]["folder"], "machine": machine,
        "note": f"A small sample: {runs} run(s) of each change. A difference of one review may be chance.",
        "model": models_text(report), "builds": dict(builds),
        "metadata": {"changes": [entry for entry in entries if entry["id"] in report["run"]["changes"]]}}
    if result is not None and result["defects"]:
        unknown = [defect["id"] for defect in result["defects"] if defect["not_known"]]
        if unknown:
            raise NotRecordable(f"whether {', '.join(unknown)} was found is not known for every review")
        data["judge"] = judge_identity(result)
        data["findings"] = result["expected"]
        data["defects"] = {defect["id"]: {"found": defect["found"], "reviews": defect["reviews"]} for defect in result["defects"]}
    totals = report["totals"]["after"] if report["totals"]["after"] is not None else report["totals"]["before"]
    if any(change.clean for change in reviewed) and totals is not None and totals["scored"]:
        data["expect"] = {"max_clean_false_positives": totals["clean_false_positives"]}
    if "defects" not in data and "expect" not in data:
        raise NotRecordable("it counted no known defect and no finding on a clean change, so there is nothing to record")
    return data
