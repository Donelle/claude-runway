#!/usr/bin/env python3
"""Show, and optionally try out, the model load plan for a reviewers file on this machine.

    .venv/bin/python harness/orchestrator/plan_check.py REVIEWERS_FILE --caller <model id>              # preview
    .venv/bin/python harness/orchestrator/plan_check.py REVIEWERS_FILE --caller <model id> --apply      # carry it out

(.venv/Scripts/python.exe on Windows.) The PREVIEW prints the memory budget and where it came from, each model's estimate
and where that came from, and every load and unload the plan makes. It loads nothing and sends no model a request; it asks
LM Studio what it has and asks `lms` for estimates. `--apply` runs the real model driver through the whole plan, model
checks included, with NO review sessions, and after each step compares what LM Studio has loaded with what the driver
believes. At the end only what was loaded before it started should be loaded.

REVIEWERS_FILE is in the codebase-reviewer's own format (`libs/codebase_reviewer_config_lib.py`). Model ids are LM Studio's
(`lms ls`). Nothing is downloaded.

A development tool, not product code; `tests/test_harness_orchestrator_plan_check.py` covers its logic with no LM Studio.
Exit code: 0 = fine; 1 = a model check failed, or what happened did not match (what LM Studio had loaded, the loads the
preview planned, or what was left at the end); 2 = it refused the run or could not run; 3 = it was stopped.
"""

import argparse
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Callable, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "libs") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "libs"))

from codebase_reviewer_config_lib import ConfigError, load_reviewers_file  # noqa: E402
from runway_defaults import LMSTUDIO_URL  # noqa: E402

import codebase_reviewer_memory_lib as memory  # noqa: E402
import codebase_reviewer_models_lib as models  # noqa: E402
import codebase_reviewer_planner_lib as planner  # noqa: E402

EXIT_FINE, EXIT_MISMATCH, EXIT_CANNOT_RUN, EXIT_STOPPED = 0, 1, 2, 3


def _listed(names) -> str:
    return ", ".join(sorted(names)) or "nothing"


def work_by_phase(inventory: memory.Inventory, plan: planner.Plan) -> list:
    """What runs while each set is loaded, as lists of `(stage index, model)` in stage order, stage 0 being the model checks:
    first what needs no load, then one list for each of the plan's phases. To the plan's own work it adds the work of the
    models that stay loaded, which runs when its stage comes up."""
    loadable = inventory.loadable()
    stages = [frozenset(inventory.demand.needs), *(stage.models for stage in inventory.demand.stages)]
    sets = [list(plan.already), *(list(phase.serves) for phase in plan.phases)]
    planned = [{stage for stage, _model in work} for work in sets]  # the stages each set serves, as the planner has it
    for index, wanted in enumerate(stages):
        # The first set the stage has work in; with none, the one still loaded when the stage comes up.
        here = next((number for number, served in enumerate(planned) if index in served), None)
        if here is None:
            here = max((number for number, served in enumerate(planned) if any(stage < index for stage in served)),
                       default=0)
        sets[here].extend((index, model) for model in wanted - loadable)
    return [sorted(work) for work in sets]


def _runs(inventory: memory.Inventory, work: list) -> list:
    """One line for each stage in `work`: the models checked, or the sessions one review runs."""
    lines = []
    for index in sorted({stage for stage, _model in work}):
        models_here = {model for stage, model in work if stage == index}
        if index == 0:
            lines.append(f"       runs: model checks of {_listed(models_here)}")
            continue
        stage = inventory.demand.stages[index - 1]
        reviewers = [(name, model) for name, model in stage.reviewers if model in models_here]
        named = ", ".join(f"{name} on {model}" for name, model in reviewers)
        lines.append(f"       runs: {len(reviewers)} {stage.role} session(s): {named}")
    return lines


def describe_preview(inventory: memory.Inventory, stage_names: list, plan: planner.Plan, reviews: int) -> str:
    """The preview as text."""
    demand, budget = inventory.demand, inventory.budget
    lines = [f"budget: {memory.gib(budget.bytes) if budget.bytes is not None else 'none'} ({budget.source})",
             f"calling model: {demand.caller} (loaded first and held for the whole run)", "", "models the run needs:"]
    for model, need in demand.needs.items():
        estimate = inventory.need_estimates[model]
        source = estimate.source + (f", {estimate.confidence} confidence" if estimate.confidence else "")
        why = inventory.pinned_reason(model)
        loaded = " (loaded now)" if model in inventory.loaded_before else ""
        lines.append(f"  {model}: {memory.gib(estimate.bytes)} ({source}); {', '.join(need.roles)}; "
                     f"context {need.context or 'LM Studio default'}; "
                     f"{'stays loaded: ' + why if why else 'loaded and unloaded by the plan'}{loaded}")
        if estimate.note:
            lines.append(f"      estimate note: {estimate.note}")
    others = {model: held for model, held in inventory.loaded_estimates.items() if model not in demand.needs}
    if others:
        lines.append("loaded now and not used by the run (counted against the budget, never unloaded):")
        lines.extend(f"  {model}: {memory.gib(estimate.bytes)} ({estimate.source})" for model, estimate in others.items())
    lines += ["", "plan (the models it loads and unloads, and the sessions of one review; the calling model and others that stay "
              "are not part of it):"]
    before, *during = work_by_phase(inventory, plan)
    if not plan.phases:
        # With any load at all, `before` is empty: the checks need every loadable model, so work starts with the first one.
        lines.append("  nothing to load: every model it needs stays loaded")
        lines.extend(_runs(inventory, before))
    for number, (phase, work) in enumerate(zip(plan.phases, during, strict=True), start=1):
        changes = ([f"unload {_listed(phase.unload)}"] if phase.unload else []) + [f"load {', '.join(phase.load)}"]
        lines.append(f"  {number}. before {stage_names[phase.stage]}: {'; '.join(changes)}")
        lines.extend(_runs(inventory, work))
    lines.append(f"{plan.loads} load(s), {memory.gib(plan.bytes_loaded)} loaded in all, for the model checks and the first review")
    if plan.all_fit:
        lines.append("everything fits at once: each review runs through all its stages before the next review starts, "
                     "and a model with nothing left to do in a review is unloaded and loaded again for the next one")
    else:
        lines.append("not everything fits at once: each review runs through all its stages before the next review starts, "
                     "and the models its stages need are loaded again for each review")
    sessions = ", ".join(f"{stage.role} {len(stage.reviewers) * reviews}" for stage in demand.stages)
    lines.append(f"sessions for {reviews} review(s): {sessions}")
    return "\n".join(lines)


def apply_plan(driver: models.ModelDriver, inventory: memory.Inventory, loaded_now: Callable[[], frozenset],
               out: Callable[[str], None]) -> bool:
    """Takes the driver through the model checks and every stage with no sessions. False when LM Studio ever had something
    other loaded than the driver believed."""
    remaining = [set(stage.models) for stage in inventory.demand.stages]
    matched = True

    def compare(after: str) -> None:
        nonlocal matched
        there, believed = loaded_now(), driver.believed_loaded
        if there == believed:
            out(f"  {after}: LM Studio matches ({_listed(there)})")
        else:
            matched = False
            out(f"  {after}: MISMATCH: LM Studio has {_listed(there)}; the driver believes {_listed(believed)}")

    driver.prepare(remaining)
    compare("after the model checks")
    while any(remaining):
        ready = driver.next_ready(remaining)
        index = next((i for i, stage in enumerate(remaining) if stage), None)
        if index is None:
            break
        role = inventory.demand.stages[index].role
        compare(f"ready for {role}")
        done = remaining[index] & (ready.models | set(ready.unavailable))
        if not done:
            raise models.DriverError(f"the driver returned with nothing of the {role} stage usable")
        for model in sorted(done & set(ready.unavailable)):
            out(f"  {role}: {model} is unavailable: {ready.unavailable[model]}")
        remaining[index] -= done
    return matched


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preview, and optionally carry out, the model load plan for a reviewers file.")
    parser.add_argument("reviewers_file", type=Path, help="a reviewers file, in the codebase-reviewer's format")
    parser.add_argument("--caller", required=True, help="the model Pi would call the review tool with, as LM Studio lists it")
    parser.add_argument("--reviews", type=int, default=1, help="how many reviews (changes x runs) the preview counts sessions for")
    parser.add_argument("--memory-gb", type=float, help=f"the memory the models may use, in GiB (default: {memory.BUDGET_ENV_VAR}, "
                        "else a cautious figure detected on this machine)")
    parser.add_argument("--lmstudio-url", help="LM Studio's OpenAI-compatible URL (default: CLAUDE_RUNWAY_LMSTUDIO_URL, else its own default)")
    parser.add_argument("--apply", action="store_true", help="carry the plan out: load, check and unload the models, with no sessions")
    parser.add_argument("--record", type=Path, help="where --apply records each load and unload (a new file; default: a temporary one)")
    return parser


def main(argv: Optional[list] = None, *, env: Optional[Mapping[str, str]] = None, http: Optional[memory.Http] = None,
         which: Callable = shutil.which, run: memory.Run = memory.run_command, checker: Optional[Callable] = None,
         system: Optional[str] = None, machine: Optional[str] = None, stop: Optional[threading.Event] = None,
         out: Callable[[str], None] = lambda line: print(line, flush=True)) -> int:
    args = build_parser().parse_args(argv)
    env = os.environ if env is None else env
    http = http or memory.urllib_http
    base_url = args.lmstudio_url or LMSTUDIO_URL
    if args.reviews < 1:
        out("error: --reviews must be 1 or more")
        return EXIT_CANNOT_RUN
    if args.record and args.record.exists():
        out(f"error: --record {args.record} already exists; choose a new file")
        return EXIT_CANNOT_RUN

    def listed() -> dict:
        return memory.list_models(base_url, http)

    def loaded_now() -> frozenset:
        return frozenset(model for model, info in listed().items() if info.loaded)

    estimator = memory.make_estimator(base_url, which=which, run=run)
    try:
        config = load_reviewers_file(str(args.reviewers_file))
        demand = memory.demand_from_config(config, args.caller)
        budget = memory.resolve_budget(args.memory_gb, env, base_url, system=system, machine=machine, which=which, run=run)
        inventory = memory.survey(demand, budget, listed(), estimator,
                                  caller_named_by="testing.caller.model, or --caller of plan_check.py")
        stage_names, plan = models.preview(inventory)
    except memory.PlanRefused as exc:
        out("the run is refused; nothing was loaded:")
        for problem in exc.problems:
            out(f"  - {problem}")
        return EXIT_CANNOT_RUN
    except (ConfigError, ValueError, memory.InventoryError) as exc:  # BudgetError and PlanError are ValueErrors
        out(f"error: {exc}")
        return EXIT_CANNOT_RUN
    out(f"LM Studio: {base_url}")  # the survey has refused one that holds a password
    out(describe_preview(inventory, stage_names, plan, args.reviews))
    if not args.apply:
        out("preview only: nothing was loaded")
        return EXIT_FINE

    before = frozenset(inventory.loaded_before)
    record = args.record or Path(tempfile.mkdtemp(prefix="claude-runway-plan-check-")) / "record.jsonl"
    out(f"\ncarrying it out (record: {record}); loaded before: {_listed(before)}")
    driver: Optional[models.ModelDriver] = None
    code = EXIT_FINE
    try:
        driver = models.ModelDriver(
            inventory, base_url, record_path=record, estimator=estimator, checker=checker, stop=stop, http=http,
            on_event=lambda message: out(f"  {message}"))
        with driver:
            if not apply_plan(driver, inventory, loaded_now, out):
                code = EXIT_MISMATCH
    except models.CheckFailed as exc:
        out("model checks failed:")
        for problem in exc.problems:
            out(f"  - {problem}")
        code = EXIT_MISMATCH
    except (models.Stopped, KeyboardInterrupt):
        out("stopped")
        code = EXIT_STOPPED
    except (models.DriverError, memory.InventoryError, planner.PlanError) as exc:
        out(f"error: {exc}")
        code = EXIT_CANNOT_RUN
    if driver is None:
        return code

    report = driver.close()  # already closed on leaving the block: this returns that report
    try:
        entries = models.read_record(record)
    except OSError as exc:
        # The rest still has to be said: above all, what is loaded now.
        out(f"\ncould not read the run's record back, so its loads cannot be compared with the preview ({exc})")
        if code == EXIT_FINE:
            code = EXIT_CANNOT_RUN
    else:
        carried = [entry["model"] for entry in entries if entry["event"] == "loaded" and entry["model"] != demand.caller]
        carried_bytes = sum(inventory.need_estimates[model].bytes for model in carried)
        out(f"\nloads carried out (without the calling model): {len(carried)}, {memory.gib(carried_bytes)}; "
            f"the preview planned {plan.loads}, {memory.gib(plan.bytes_loaded)}")
        # Only a run that went all the way is held to the preview: a stopped or failed one was cut short.
        if code == EXIT_FINE and (len(carried), carried_bytes) != (plan.loads, plan.bytes_loaded):
            out("MISMATCH: the loads differ from the preview")
            code = EXIT_MISMATCH
    try:
        after = loaded_now()
    except memory.InventoryError as exc:
        out(f"could not ask what is loaded at the end: {exc}")
        return EXIT_CANNOT_RUN if code == EXIT_FINE else code
    if after == before and not report.left:
        out(f"at the end, as before it started: {_listed(after)}")
    else:
        out(f"at the end: {_listed(after)}; before it started: {_listed(before)}")
        for model, why in report.left.items():
            out(f"  {model}: {why}")
        if code == EXIT_FINE:
            code = EXIT_MISMATCH
    return code


if __name__ == "__main__":
    sys.exit(main())
