"""Loads and unloads LM Studio models for a review run, following the planner, and checks each model before it is used.

It does not follow a fixed plan. At every step it looks at what LM Studio REALLY has loaded, asks the planner for the
cheapest way to serve what is left from there, and carries out only the first part of the answer. A skipped stage, a load
that fails and a model someone else loads then all go through the same code. When nothing unexpected happens this costs what
the previewed plan said, because the rest of a cheapest plan is itself a cheapest plan.

HOW A CALLER USES IT (`prepare` once, then `next_ready` until its work is done):

    with ModelDriver(inventory, base_url, record_path=path, estimator=estimator, stop=stop) as driver:
        driver.prepare(remaining)            # loads the calling model and runs every model check
        while any(remaining):
            ready = driver.next_ready(remaining)
            ...run the work whose model is in `ready.models` and whose review has finished its earlier stages...
            ...take finished, skipped and unavailable work out of `remaining`...

`remaining` holds one collection for each stage of `inventory.demand.stages`, in order: the models that still have
unfinished work in that stage. THE CALLER FINISHES THE WORK IT STARTED BEFORE IT CALLS AGAIN, since a call may unload a
model. One thread calls the driver.

WHAT IT HOLDS TO:
  * It unloads only models it loaded (each through its own `ModelLoader`, whose rule that is). A load whose outcome is not
    clear is reported as "may be left loaded" and never unloaded.
  * A failed load request is not forgotten: LM Studio may finish it later. For the rest of the run, that model being loaded
    without the run holding it is reported as "may be left loaded", and so is a request LM Studio never answered, seen
    loaded or not.
  * It asks again only after LM Studio answers a load with an error (not enough memory, say). After a timeout or a dropped
    connection it does not, since the first request may still be running and a second could load a second copy.
  * It never asks LM Studio for a load that the memory rule says does not fit.
  * It writes what it is about to load to the run's record BEFORE the request, so a run that is killed leaves a trace.
  * Every pass through `next_ready` makes a model usable, gives up on one, pins one or learns that a set does not fit, and
    each can happen only so often, so it ends.

WHAT IT CANNOT PROMISE: that the models really fit (estimates are coarse, and other programs are not measured), or that
nothing else loads a model between its look and its load. See harness/orchestrator/README.md.

Standard library only, apart from the sibling libs (the classifier check imports `openai` when it runs).
"""

import json
import os
import sys
import threading
import time
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "libs") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "libs"))

from codebase_reviewer_config_lib import read_request_timeout  # noqa: E402
from credential_redaction_lib import display_safe  # noqa: E402
from lmstudio_model_loader_lib import ModelLoader, ModelLoadError  # noqa: E402

import orchestrator_memory as memory  # noqa: E402
import orchestrator_planner as planner  # noqa: E402
from runway_defaults import STAGE_CLASSIFIER, STAGE_REASONING, STAGE_UNDERSTAND, STAGE_VERIFIER  # noqa: E402

# The checks ask for one word. A model that thinks before it answers (many reviewers and calling models)
# cannot do that in a few tokens, so it gets room to think.
PROBE_TOKENS = 40
THINKING_PROBE_TOKENS = 2000
CHECK_TIMEOUT_SECONDS = 90
# A guard against a loop that stops making progress. Far above what any run needs: each pass changes something that can
# change only a few times per model.
MAX_PASSES = 200
# The record's events after which a model may still be loaded on the run's account.
_MAY_BE_LOADED = frozenset({"loading", "loaded", "load_failed", "load_unconfirmed", "unload_failed"})
_LOAD_PATH = "/api/v1/models/load"  # the one request that asks LM Studio to load a model
# HTTP statuses that something between here and LM Studio sends when LM Studio did not answer it: a load may still be running.
_NO_ANSWER_STATUSES = frozenset({408, 502, 504})
_NOT_ASKED_AGAIN = "LM Studio did not answer, so it was not asked again: it may still load it (check `lms ps`)"


class Stopped(Exception):
    """A stop was asked for. Nothing more is loaded; `close` unloads what the run loaded."""


class DriverError(Exception):
    """The run cannot go on: LM Studio does not answer, the calling model cannot be had, or the record cannot be written."""


class CheckFailed(Exception):
    """One or more models failed their check. `problems` lists every one."""

    def __init__(self, problems: list):
        super().__init__("\n".join(problems))
        self.problems = list(problems)


@dataclass(frozen=True)
class _Failure:
    why: str
    unanswered: bool = False  # a load was asked for and LM Studio never answered, so it may still be carrying it out


def _answered_with_error(exc: Optional[BaseException]) -> bool:
    """Whether a load request that raised `exc` was answered by LM Studio with an error, which means it is done with it.
    Anything else (a timeout, a dropped connection, a gateway's status, a reply that cannot be read) is no answer."""
    return isinstance(exc, urllib.error.HTTPError) and exc.code not in _NO_ANSWER_STATUSES


@dataclass(frozen=True)
class Ready:
    models: frozenset  # loaded and usable now
    unavailable: dict  # model -> why; its work cannot be run
    all_fit: bool  # everything still needed fits at once, so the caller may finish one review at a time


@dataclass
class CloseReport:
    unloaded: list = field(default_factory=list)
    left: dict = field(default_factory=dict)  # model -> why it is, or may be, still loaded on the run's account


# ---------------------------------------------------------------------------
# The run's record
# ---------------------------------------------------------------------------


class RunRecord:
    """What the run did to models, one JSON object per line, flushed to disk as it happens: what a killed run leaves behind."""

    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DriverError(f"cannot write the run's record {self.path} ({exc})") from exc

    def write(self, event: str, model: str, **details) -> None:
        line = json.dumps({"time": time.time(), "event": event, "model": model, **details})
        try:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise DriverError(f"cannot write the run's record {self.path} ({exc})") from exc


def read_record(path: Path) -> list:
    """The record's entries; a line that was cut short by a kill is skipped. [] when there is no record."""
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return []
    entries = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and isinstance(entry.get("event"), str) and isinstance(entry.get("model"), str):
            entries.append(entry)
    return entries


def left_behind(path: Path, loaded: Iterable[str]) -> list:
    """The models among `loaded` that the run with this record may have left there: the last thing it did with each was to
    start or finish loading it, or to fail to unload it. For a run that was killed. It only reports."""
    last: dict = {}
    for entry in read_record(path):
        last[entry["model"]] = entry["event"]
    here = set(loaded)
    return sorted(model for model, event in last.items() if event in _MAY_BE_LOADED and model in here)


# ---------------------------------------------------------------------------
# Model checks
# ---------------------------------------------------------------------------


def check_ends_turn(base_url: str, model: str, max_tokens: int, http: memory.Http = memory.urllib_http,
                    reasoning_effort: Optional[str] = None) -> Optional[str]:
    """Asks `model`, which must already be loaded (LM Studio would otherwise load it itself, with its own settings), for one
    word. None when it ends its turn, else why that is a problem. A model that never ends its turn (usually a base model
    rather than the -Instruct build, or a build without its chat template) runs to the context limit on every request.
    `reasoning_effort`, when given, is sent as the reviewer's own requests send it."""
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": "You review code."},
                         {"role": "user", "content": "Reply with the single word: ok"}]}
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    try:
        reply = http("POST", f"{base_url.rstrip('/')}/chat/completions", body, CHECK_TIMEOUT_SECONDS)
        choice = reply["choices"][0]  # pyright: ignore[reportIndexIssue]  (any other shape is caught just below)
        finish = choice.get("finish_reason")
        content = (choice.get("message") or {}).get("content")
    except Exception as exc:
        return f"{model}: could not check that it ends its turn ({memory.error_detail(exc)})"
    if finish == "stop":
        return None
    said = display_safe(str(content or ""), 80) or ""
    return (f"{model} did not end its turn: asked to reply with one word and capped at {max_tokens} tokens, it stopped for "
            f"{finish!r} after {said!r}. Such a model runs to the context limit on every request and times out. Use its "
            "-Instruct build, or check its chat template in LM Studio.")


def _ask_yes_probability(base_url: str, model: str, system: str, content: str, reasoning_effort: Optional[str] = None) -> tuple:
    """`(probability or None, (failure kind, detail))`, asked the way the classifier stage asks, and limited as a reviewer's
    request is."""
    import openai_lib  # imported here: only a run with a classifier needs the `openai` package
    from lmstudio_client import build_client

    client = build_client(base_url, timeout=read_request_timeout(os.environ))
    value = openai_lib.yes_probability(client, model, system, content, reasoning_effort=reasoning_effort)
    return value, openai_lib.take_failure()


def check_yes_no(base_url: str, model: str, ask: Callable = _ask_yes_probability,
                 reasoning_effort: Optional[str] = None) -> Optional[str]:
    """Asks a classifier one question with an obvious answer. None when a probability came back, else why it cannot be a
    classifier. Ending its turn is not enough: a model can begin every yes/no reply with something that is neither.
    `reasoning_effort`, when given, is sent as the classifier's own requests send it."""
    sent = {} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}
    try:
        value, (kind, detail) = ask(base_url, model, "You check whether a statement is true.",
                                    "Statement: 2 is greater than 1.\n\nIs the statement true?", **sent)
    except Exception as exc:  # whatever stops the question (no `openai` package, say) fails this check, not the others
        return f"{model}: could not ask it a yes/no question ({memory.error_detail(exc)})"
    if value is not None:
        return None
    shown = display_safe(detail)  # the server's text, as sent
    if kind == "no_probabilities":
        return (f"{model} returned no token probabilities, which a classifier needs: a model that thinks before it answers "
                "returns none, so set 'thinking': false on the classifier, or use a model and runtime that return them")
    if kind == "no_answer":
        return (f"{model} cannot be a classifier: asked a yes/no question it began its reply with something other than Yes "
                f"or No (its likeliest first tokens: {shown})")
    return f"{model}: could not ask it a yes/no question: {kind or 'unknown'}{': ' + shown if shown else ''}"


def model_checker(base_url: str, http: memory.Http = memory.urllib_http, ask: Callable = _ask_yes_probability) -> Callable:
    """`checker(model, need)`: the checks `need`'s roles call for, asked with each `reasoning_effort` its uses send. Returns
    a problem, or None."""

    def check(model: str, need: memory.ModelNeed) -> Optional[str]:
        thinks = {memory.CALLER, memory.CHECKER, STAGE_UNDERSTAND, STAGE_REASONING, STAGE_VERIFIER} & set(need.roles)
        limit = THINKING_PROBE_TOKENS if thinks else PROBE_TOKENS
        for effort in dict.fromkeys(effort for _role, effort in need.efforts) or (None,):
            problem = check_ends_turn(base_url, model, limit, http, effort)
            if problem is not None:
                return problem
        if STAGE_CLASSIFIER in need.roles:
            classifying = dict.fromkeys(effort for role, effort in need.efforts if role == STAGE_CLASSIFIER)
            for effort in classifying or (None,):
                problem = check_yes_no(base_url, model, ask, effort)
                if problem is not None:
                    return problem
        return None

    return check


# ---------------------------------------------------------------------------
# The plan, before anything is loaded
# ---------------------------------------------------------------------------

CHECK_STAGE = "model checks"


def preview(inventory: memory.Inventory) -> tuple:
    """`(stage names, plan)` the driver would follow from where LM Studio is now, if nothing unexpected happened. The first
    stage is the model checks, which need every model loaded once; the rest are the run's own. The calling model and every
    other pinned model are not part of the plan. Loads nothing."""
    loadable = inventory.loadable()
    names = [CHECK_STAGE, *(stage.role for stage in inventory.demand.stages)]
    stages = [loadable, *(stage.models & loadable for stage in inventory.demand.stages)]
    sizes = {model: estimate.bytes for model, estimate in inventory.need_estimates.items()}
    return names, planner.plan_loads(stages, sizes, inventory.fits())


# ---------------------------------------------------------------------------
# The driver
# ---------------------------------------------------------------------------


class ModelDriver:
    """See the module docstring. A context manager: leaving it unloads what the run loaded, however the run ends."""

    def __init__(self, inventory: memory.Inventory, base_url: str, *, record_path: Path, estimator: Callable,
                 checker: Optional[Callable] = None, stop: Optional[threading.Event] = None,
                 http: Optional[memory.Http] = None, on_event: Optional[Callable[[str], None]] = None):
        self._demand = inventory.demand
        self._budget = inventory.budget
        self._base_url = base_url
        self._http = http or memory.urllib_http
        self._estimator = estimator
        self._checker = checker or model_checker(base_url, self._http)
        self._stop = stop or threading.Event()
        self._tell = on_event or (lambda message: None)
        self._record = RunRecord(record_path)
        # What this run loaded, each with a `ModelLoader` of its own: a loader never forgets a model it thinks it owns, so
        # one that has vanished is forgotten by dropping its loader.
        self._ours: dict = {}
        # What is loaded but not by this run, with the context it has. Never unloaded.
        self._others: dict = dict(inventory.loaded_before)
        self._other_bytes = {model: estimate.bytes for model, estimate in inventory.loaded_estimates.items()}
        self._need_bytes = {model: estimate.bytes for model, estimate in inventory.need_estimates.items()}
        self._required = {model for model, need in self._demand.needs.items() if not need.load_on_demand}
        self._unavailable: dict = {}
        self._stuck: set = set()  # ours that would not unload: still ours, and in the way until they go
        self._bad: list = []  # sets of models that were seen not to load together
        self._unclear: dict = {}  # model -> why it may be loaded on this run's account
        self._failed: set = set()  # models a load request of this run failed for: LM Studio may still finish one
        self._unanswered: set = set()  # of those, the ones whose request got no answer and has not been seen to finish
        self._loading: Optional[str] = None  # the model whose load request is in flight, or was interrupted
        self._report: Optional[CloseReport] = None

    def __enter__(self) -> "ModelDriver":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    # -- what a caller may ask ---------------------------------------------------

    @property
    def owned(self) -> frozenset:
        """The models this run loaded and has not unloaded."""
        return frozenset(self._ours)

    @property
    def believed_loaded(self) -> frozenset:
        """What the driver believes LM Studio has loaded: what this run loaded, and what it found there."""
        return frozenset(self._ours) | frozenset(self._others)

    def prepare(self, remaining: Sequence[Iterable[str]]) -> None:
        """Loads the calling model and checks every model the run needs, each once it is loaded. The checks are planned as a
        first stage together with `remaining`, so they end holding what comes next. Every model is checked before this
        raises CheckFailed with all the failures."""
        stages = self._stages(remaining)
        unchecked = set(self._demand.needs)
        failures: list = []
        while True:
            for model in sorted(unchecked & set(self._unavailable)):
                failures.append(f"{model}: {self._unavailable[model]}")
                unchecked.discard(model)
            if not unchecked:
                break
            ready = self._advance([frozenset(unchecked), *stages])
            for model in sorted(unchecked & ready.models):
                self._check_stop()
                self._tell(f"checking {model}")
                problem = self._checker(model, self._demand.needs[model])
                if problem:
                    failures.append(problem)
                    self._tell(f"check failed: {problem}")
                unchecked.discard(model)
        if failures:
            raise CheckFailed(failures)

    def next_ready(self, remaining: Sequence[Iterable[str]]) -> Ready:
        """Makes models ready for the earliest stage of `remaining` that has work, unloading and loading as the plan says,
        and returns what is usable now. At least one of that stage's models is usable on return, unless no work is left
        that can be run. Raises Stopped and DriverError."""
        return self._advance(self._stages(remaining))

    def close(self) -> CloseReport:
        """Unloads everything this run loaded, the calling model last, trying each even when another fails. Safe to call
        twice. The report names what is, or may be, still loaded on the run's account."""
        if self._report is not None:
            return self._report
        report = CloseReport()
        caller = self._demand.caller
        order = sorted(model for model in self._ours if model != caller) + ([caller] if caller in self._ours else [])
        interrupted: Optional[BaseException] = None
        for model in order:
            try:
                if self._unload(model):
                    report.unloaded.append(model)
                else:
                    report.left[model] = "it would not unload"
            except DriverError as exc:  # only the record could not be written
                if model in self._ours:
                    report.left[model] = str(exc)
                else:
                    report.unloaded.append(model)
            except BaseException as exc:  # a second Ctrl+C: the other models must still be unloaded
                interrupted = exc
                report.left[model] = "its unload was interrupted"
        suspects = self._failed | set(self._unclear)
        if suspects:
            try:
                loaded = {model for model, info in self._listed().items() if info.loaded}
            except DriverError:
                loaded = suspects  # LM Studio cannot be asked, so say they may be
            for model in sorted(suspects - set(report.left)):
                if model in loaded:
                    why = self._unclear.get(model, "a request of this run to load it failed")
                    report.left[model] = f"may be left loaded: {why}"
                elif model in self._unanswered:
                    # Said although it is not there: LM Studio may still carry the request out, after the run has gone.
                    report.left[model] = ("may be left loaded: LM Studio never answered the request to load it; check "
                                          "`lms ps`")
        if self._loading is not None and self._loading not in report.unloaded:
            # Said without looking, for the same reason: an abandoned load can still finish.
            report.left.setdefault(self._loading, "may be left loaded: its load was interrupted; check `lms ps`")
        self._report = report
        for model, why in report.left.items():
            self._tell(f"MAY BE LEFT LOADED: {model}: {why}")
        if interrupted is not None:
            raise interrupted
        return report

    # -- one pass of the plan ----------------------------------------------------

    def _stages(self, remaining: Sequence[Iterable[str]]) -> list:
        stages = [frozenset(stage) for stage in remaining]
        if len(stages) != len(self._demand.stages):
            raise ValueError(f"remaining has {len(stages)} stage(s); the run has {len(self._demand.stages)}")
        unknown = frozenset().union(*stages) - set(self._demand.needs)
        if unknown:
            raise ValueError(f"remaining names models the run does not need: {', '.join(sorted(unknown))}")
        return stages

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise Stopped("a stop was asked for")

    def _advance(self, stages: list) -> Ready:
        for _ in range(MAX_PASSES):
            self._check_stop()
            self._reconcile()
            for model in self._held_models():
                self._ensure(model)
            work = [stage - set(self._unavailable) for stage in stages]
            needed = frozenset().union(*work)
            # A model with nothing left to do goes at once. It is never needed again, so this cannot cause a reload.
            for model in sorted(self._loadable_resident() - needed):
                self._unload(model)
            first = next((index for index, stage in enumerate(work) if stage), None)
            self._enforce_rule(work[first] if first is not None else frozenset())
            if first is None:
                return self._ready(needed)
            fits = self._fits()
            outside = set(self._others) | self._stuck | set(self._held_models())  # loaded whatever the plan does
            to_plan = [stage - outside for stage in work]
            too_big = sorted(model for model in frozenset().union(*to_plan) - self._loadable_resident()
                             if not fits(frozenset({model})))
            if too_big:
                for model in too_big:
                    self._give_up(model, self._why_no_room(model))
                continue
            plan = planner.plan_loads(to_plan, self._need_bytes, fits, self._loadable_resident())
            # What is loaded and has work now must run before it can be unloaded. Anything else the plan wants for this
            # stage can be loaded straight away, so that its work runs beside it.
            busy = work[first] & self._usable()
            if plan.phases and plan.phases[0].stage == first and not busy & set(plan.phases[0].unload):
                self._apply(plan.phases[0])
            if (work[first] - set(self._unavailable)) & self._usable():
                return self._ready(needed)
        raise DriverError("the model plan stopped making progress")

    def _ready(self, needed: frozenset) -> Ready:
        loadable = needed - set(self._others) - self._stuck - set(self._held_models()) - set(self._unavailable)
        return Ready(self._usable(), dict(self._unavailable), self._fits()(loadable))

    def _apply(self, phase: planner.Phase) -> None:
        """Carries one phase out, and returns early as soon as anything is not as the plan assumed, so it is planned again."""
        for model in phase.unload:
            if model in self._loadable_resident() and not self._unload(model):
                return
        for model in phase.load:
            if model in self._unavailable or model in self._usable():
                continue
            if not self._fits()(self._loadable_resident() | {model}):
                return
            learned = len(self._bad)
            self._load(model)
            if model not in self._ours or len(self._bad) != learned:
                return

    # -- what is loaded, and what fits --------------------------------------------

    def _usable(self) -> frozenset:
        return self.believed_loaded - set(self._unavailable)

    def _loadable_resident(self) -> frozenset:
        """What this run loaded that the plan may unload."""
        held = self._held_models()
        return frozenset(model for model in self._ours if model not in held and model not in self._stuck)

    def _held_bytes(self) -> int:
        """The memory taken by what the plan cannot unload."""
        always = self._held_models()
        held = sum(self._other_bytes[model] for model in self._others)
        held += sum(self._need_bytes[model] for model in self._stuck if model not in always)
        held += sum(self._need_bytes[model] for model in always if model in self._ours)
        return held

    def _fits(self) -> planner.Fits:
        if self._budget.bytes is None:
            if self._stuck - set(self._held_models()):
                # One reviewer model at a time, and one that would not unload is that one.
                return lambda models: not models
            return planner.one_at_a_time_fits(self._bad)
        return planner.budget_fits(self._need_bytes, self._budget.bytes - self._held_bytes(), self._bad)

    def _why_no_room(self, model: str) -> str:
        if self._budget.bytes is None:
            return "a model that would not unload is in the way, and with no memory budget one reviewer model is loaded at a time"
        return (f"it ({memory.gib(self._need_bytes[model])}) does not fit beside what stays loaded "
                f"({memory.gib(self._held_bytes())}) within the budget of {memory.gib(self._budget.bytes)}")

    def _enforce_rule(self, busy: frozenset) -> None:
        """Unloads this run's models until what is left fits, which matters when something else has taken memory. A model
        with no work right now goes first, and the largest of those."""
        while self._loadable_resident() and not self._fits()(self._loadable_resident()):
            victim = min(self._loadable_resident(), key=lambda m: (m in busy, -self._need_bytes[m], m))
            self._tell(f"what is loaded no longer fits: unloading {victim}")
            self._unload(victim)

    def _listed(self) -> dict:
        try:
            return memory.list_models(self._base_url, self._http)
        except memory.InventoryError as exc:
            raise DriverError(str(exc)) from exc

    def _reconcile(self) -> None:
        """Brings what the driver believes into line with what LM Studio really has loaded."""
        loaded = {model: info for model, info in self._listed().items() if info.loaded}
        for model in sorted(set(self._ours) - set(loaded)):
            del self._ours[model]
            self._stuck.discard(model)
            self._record.write("vanished", model)
            self._tell(f"{model}, which this run loaded, is no longer loaded")
        for model in sorted(set(self._others) - set(loaded)):
            del self._others[model]
            self._unclear.pop(model, None)
            self._tell(f"{model}, which this run did not load, is no longer loaded")
            if model in self._required:
                self._give_up(model, "it was unloaded during the run, and its reviewer has loadOnDemand false")
        for model, info in sorted(loaded.items()):
            if model in self._ours:
                continue
            if model in self._others:
                if self._others[model] != info.loaded_context:
                    self._pin(model, info)
                continue
            if model in self._failed:
                self._note_unclear(model, "a request of this run to load it failed, and it is loaded now")
            else:
                counted = "it counts against the budget, and " if self._budget.bytes is not None else ""
                self._tell(f"{model} was loaded by something else during the run: {counted}the run will not unload it")
            self._pin(model, info)

    def _note_unclear(self, model: str, why: str) -> None:
        """`model` is loaded, and it cannot be told whether this run's request did that: it is reported, never unloaded."""
        self._unanswered.discard(model)  # it has been seen loaded, so it is no longer something still to come
        self._unclear[model] = why
        self._record.write("load_unconfirmed", model)
        self._tell(f"MAY BE LEFT LOADED: {model}: {why}. This run will not unload it")

    def _pin(self, model: str, info: memory.ModelInfo) -> None:
        """Takes `model` as loaded by someone else: it counts against the budget and is never unloaded."""
        try:
            size = self._estimator(model, info.loaded_context, info.size_bytes).bytes
        except memory.EstimateError:
            size = self._budget.bytes or 0  # of unknown size: taken to fill the budget
            then = ("nothing is loaded beside it" if self._budget.bytes is not None else
                    "with no memory budget no size is used, so this does not stop a reviewer model being loaded beside it")
            self._tell(f"the memory {model} takes cannot be estimated: {then}")
        self._others[model] = info.loaded_context
        self._other_bytes[model] = size
        need = self._demand.needs.get(model)
        if need is not None and need.context and info.loaded_context and info.loaded_context < need.context:
            problem = f"it is loaded with {info.loaded_context} tokens of context, but the run needs {need.context}"
            if model in self._held_models():
                raise DriverError(f"{self._held_name(model)} cannot be used: {problem}")
            self._give_up(model, problem)

    def _give_up(self, model: str, reason: str) -> None:
        if model not in self._unavailable:
            self._unavailable[model] = reason
            self._tell(f"{model} is unavailable: {reason}")

    # -- loading and unloading ----------------------------------------------------

    def _held_models(self) -> tuple:
        """The models held for the whole run: the calling model and, when there is one of its own, the checking model."""
        checker = self._demand.checker
        return (self._demand.caller, checker) if checker and checker != self._demand.caller else (self._demand.caller,)

    def _held_name(self, model: str) -> str:
        return f"the calling model {model}" if model == self._demand.caller else f"the stuck check's model {model}"

    def _ensure(self, caller: str) -> None:
        """Loads one of the models held for the whole run, when it is not loaded."""
        if caller in self._ours or caller in self._others:
            return
        if self._budget.bytes is not None:
            need = self._need_bytes[caller]
            for model in sorted(self._loadable_resident()):
                if self._held_bytes() + need + sum(self._need_bytes[m] for m in self._loadable_resident()) <= self._budget.bytes:
                    break
                self._unload(model)
            if self._held_bytes() + need > self._budget.bytes:
                raise DriverError(f"{self._held_name(caller)} ({memory.gib(need)}) no longer fits beside what is loaded "
                                  f"({memory.gib(self._held_bytes())}) within the budget of {memory.gib(self._budget.bytes)}")
        self._load(caller)

    def _load(self, model: str) -> None:
        """Loads `model`. When LM Studio refuses, unloads what else the run can and tries once more. When it does not answer
        at all, does not ask again. When that is the end of it, gives up on the model, or on the run when it is one held for
        the whole run."""
        failure = self._load_once(model)
        if failure is None:
            return
        is_caller = model in self._held_models()
        if failure.unanswered:
            self._abandon(model, failure)
            return
        self._tell(f"could not load {model} ({failure.why}): trying once more with nothing else of this run's beside it")
        beside = sorted(self._loadable_resident() - {model})
        for other in beside:
            self._unload(other)
        gone = frozenset(other for other in beside if other not in self._ours)
        if not is_caller and not self._fits()(self._loadable_resident() | {model}):
            self._give_up(model, f"could not load: {failure.why}")
            return
        again = self._load_once(model)
        if again is None:
            if gone and model in self._ours and not is_caller:
                self._bad.append(gone | {model})
                self._tell(f"{model} loaded without {', '.join(sorted(gone))}: this run will not hold them together again")
            return
        self._abandon(model, again)

    def _abandon(self, model: str, failure: _Failure) -> None:
        """`model` will not be asked for again: its reviewers cannot run, and without the calling model nothing can."""
        why = f"{failure.why}. {_NOT_ASKED_AGAIN}" if failure.unanswered else failure.why
        if model in self._held_models():
            raise DriverError(f"cannot load {self._held_name(model)}: {why}")
        self._give_up(model, f"could not load: {why}")

    def _load_once(self, model: str) -> Optional[_Failure]:
        """One load request. None when the model is now loaded (by this run or, as it turns out, by someone else), else how
        it failed."""
        self._check_stop()
        context = self._demand.needs[model].context
        self._record.write("loading", model, context=context)
        self._tell(f"loading {model}" + (f" with {context} tokens of context" if context else ""))
        asked: list = []

        def http(method: str, url: str, body: Optional[dict], timeout: float) -> object:
            if url.endswith(_LOAD_PATH):
                asked.append(url)  # the loader looks first, and when that look fails it has asked for nothing
            return memory.listing_retried(self._http)(method, url, body, timeout)  # retries that look, never the load

        loader = ModelLoader(self._base_url, http=http)
        self._loading = model  # not cleared by an interrupt, so that `close` reports it
        started = time.monotonic()
        try:
            loaded_now = loader.acquire(model, load_on_demand=True, context_length=context)
        except ModelLoadError as exc:
            unanswered = bool(asked) and not _answered_with_error(exc.__cause__)
            self._record.write("load_failed", model, error=str(exc))
            if asked:
                self._failed.add(model)
            if unanswered:
                self._unanswered.add(model)
            info = self._listed().get(model)
            self._loading = None
            if info is None or not info.loaded:
                return _Failure(str(exc), unanswered)
            # Loaded all the same (a request that timed out, say). Nothing shows that it is this run's, so it is not unloaded.
            if asked:
                self._note_unclear(model, f"the request to load it failed ({exc}), yet it is loaded")
                self._pin(model, info)
            else:
                self._adopt(model, info)
            return None
        if loaded_now:
            self._ours[model] = loader  # before `_loading` is cleared: at every moment one of the two names the model
            self._loading = None
            self._record.write("loaded", model)
            self._tell(f"loaded {model} in {time.monotonic() - started:.1f}s")
        else:
            self._loading = None
            info = self._listed().get(model)
            if info is None or not info.loaded:
                return _Failure("it was reported as loaded, and then was not")
            self._adopt(model, info)
        self._check_stop()
        return None

    def _adopt(self, model: str, info: memory.ModelInfo) -> None:
        """`model` turned out to be loaded without the request just made having loaded it. It is not this run's to unload,
        and if an earlier request of this run for it failed, that one may be what loaded it, so it is reported."""
        if model in self._failed:
            self._note_unclear(model, "a request of this run to load it failed, and it is loaded now")
        else:
            self._record.write("found_loaded", model)
        self._pin(model, info)

    def _unload(self, model: str) -> bool:
        """Unloads a model this run loaded. False when it would not unload: it is then in the way until it goes."""
        try:
            self._ours[model].release(model)
        except ModelLoadError as exc:
            self._stuck.add(model)
            self._tell(str(exc))
            self._record.write("unload_failed", model, error=str(exc))
            return False
        del self._ours[model]
        self._stuck.discard(model)
        self._tell(f"unloaded {model}")
        self._record.write("unloaded", model)
        return True
