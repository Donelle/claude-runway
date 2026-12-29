"""What a review run needs loaded, how much memory each model takes, and how much the run may use.

Everything here happens BEFORE any model is loaded:

  * the DEMAND (`demand_from_config`): each distinct model the calling model and the reviewers need, once, however many roles
    use it, because it is one loaded copy;
  * what LM Studio has (`list_models`): downloaded, loaded or not, and with how much context;
  * an ESTIMATE of each model's memory (`estimate_model`): LM Studio's own (`lms load --estimate-only`), else its file size
    times FALLBACK_FACTOR;
  * the BUDGET (`resolve_budget`): the memory the models may use;
  * the SURVEY (`survey`): which models stay loaded whatever happens (PINNED) and which the run may load and unload, with
    every reason the run cannot work listed at once.

HOW FAR TO TRUST AN ESTIMATE: not far. On the MLX builds measured on a MacBook, LM Studio's estimate was 1.4 times the file
size with "Confidence: LOW", and did not change with the context length in the models tried. Nothing here measures what
other programs use either. The budget is the real protection against over-committing a machine, which is why a detected one
is deliberately cautious.

Standard library only, apart from the sibling libs. Commands and HTTP are arguments, so the tests need neither `lms`,
`nvidia-smi` nor LM Studio.
"""

import json
import math
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "libs") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "libs"))

from codebase_reviewer_config_lib import ROLES, TOOL_USE_CAPABILITY, ReviewersConfig  # noqa: E402
from credential_redaction_lib import display_safe  # noqa: E402
from lmstudio_model_loader_lib import rest_root  # noqa: E402
from reviewer_db_lib import lmstudio_host  # noqa: E402
from reviewer_scheduler_lib import plan_stages  # noqa: E402

import orchestrator_planner as planner  # noqa: E402

GIB = 1024 ** 3

CALLER = "caller"  # the role of the model Pi calls the review tool with
# The context the calling model is loaded with when a config gives none (`testing.caller.contextLength`). It is the
# driver's own default for Pi's model entry (`pi_driver.DEFAULT_CONTEXT_LENGTH`; a test keeps the two equal, without this
# module importing the driver).
CALLER_CONTEXT = 16384

BUDGET_ENV_VAR = "CLAUDE_RUNWAY_HARNESS_MODEL_MEMORY_GB"
# A detected budget is a cautious share of the machine: a safety margin that was chosen, not a measured limit.
MAC_SHARE = (2, 3)  # of Apple Silicon's unified memory, which the OS and every other program also use
NVIDIA_HEADROOM_BYTES = 2 * GIB  # left free on the largest NVIDIA card

# When `lms` cannot estimate, a model is taken to need its file size times this: what LM Studio's own estimate came to for
# every MLX build tried.
FALLBACK_FACTOR = 1.4
FALLBACK_SOURCE = f"file size x {FALLBACK_FACTOR}"
LMS_SOURCE = "lms estimate"

COMMAND_TIMEOUT_SECONDS = 60
LIST_TIMEOUT_SECONDS = 15.0
LIST_PATH = "/api/v0/models"  # the list that says which models are loaded
# How often that list is asked for while LM Studio answers with a server error (HTTP 5xx), and the pause before each new
# try. A real LM Studio answered 500 to a list asked for just as a load started, and was well again a moment later.
LIST_ATTEMPTS = 3
LIST_RETRY_PAUSE_SECONDS = 0.5

# (method, url, json body or None, timeout seconds) -> parsed JSON. The shape `ModelLoader` takes, so one fake serves both.
Http = Callable[[str, str, Optional[dict], float], object]
# (command as a list, timeout seconds) -> the finished command, with text output; None when it did not run or finish.
Run = Callable[[list, float], Optional[subprocess.CompletedProcess]]


class InventoryError(Exception):
    """LM Studio cannot say what it has."""


class EstimateError(Exception):
    """A model's memory cannot be estimated at all."""


class BudgetError(ValueError):
    """A memory budget the person set is not usable. It is never ignored in favor of another one."""


class PlanRefused(Exception):
    """The run cannot work as asked, and nothing has been loaded. `problems` lists every reason, one line each."""

    def __init__(self, problems: list):
        super().__init__("\n".join(problems))
        self.problems = list(problems)


def check_url(base_url: str) -> None:
    """Raises InventoryError for an LM Studio URL with a user name or password in it, in words that do not repeat it.

    `urllib` does not sign in with them (they only travel in the address), while its errors and the model loader's can carry
    the password into the output and the run's record: with no port in the URL, the first request's error quotes it; through
    an HTTP proxy the requests work, so a later error holds the whole address. So nothing is asked of such a URL, and no
    error has to be cleaned. Any "@" counts: a password with a "/" left unencoded in it does not parse as one."""
    if "@" in base_url:
        raise InventoryError('the LM Studio URL has an "@" in it, as one with a user name or password does. These are not '
                             "supported: nothing signs in with them, and an error could repeat the password. Take them out "
                             "of --lmstudio-url or CLAUDE_RUNWAY_LMSTUDIO_URL.")


def gib(count: Optional[int]) -> str:
    return "unknown" if count is None else f"{count / GIB:.2f} GiB"


def urllib_http(method: str, url: str, body: Optional[dict], timeout: float) -> object:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json", **({"Content-Type": "application/json"} if data is not None else {})}
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8")
    return json.loads(raw) if raw.strip() else {}


def error_detail(exc: BaseException) -> str:
    """What went wrong with a request, safe to show: the server's own words for an HTTP error, else the exception's."""
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:  # the body only adds detail: if it cannot be read, the status still says what happened
            body = ""
        return f"HTTP {exc.code}" + (f": {display_safe(body)}" if body.strip() else "")
    return display_safe(str(exc)) or type(exc).__name__


def listing_retried(http: Http) -> Http:
    """`http`, except that a request for the model list that LM Studio answers with a server error is made again. Only that
    one: it changes nothing, so asking twice is safe. Everything else, a load above all, is sent once. Without this, one
    such answer ends the run, and on the loader's look before a load it passes for a refused load."""
    def ask(method: str, url: str, body: Optional[dict], timeout: float) -> object:
        attempts = LIST_ATTEMPTS if method == "GET" and url.endswith(LIST_PATH) else 1
        for _ in range(attempts - 1):
            try:
                return http(method, url, body, timeout)
            except urllib.error.HTTPError as exc:
                if exc.code < 500:
                    raise
            time.sleep(LIST_RETRY_PAUSE_SECONDS)
        return http(method, url, body, timeout)  # the last try: whatever it raises is the answer

    return ask


def run_command(command: list, timeout: float) -> Optional[subprocess.CompletedProcess]:
    """Runs a command with nothing on stdin, so one that asks a question ends instead of waiting for an answer."""
    try:
        return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                              timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------------------
# What the run needs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelNeed:
    """One model, with everything that uses it."""

    model: str
    roles: tuple  # CALLER first when it is the calling model, then the reviewer roles in stage order
    load_on_demand: bool  # False: its reviewers say it must already be loaded
    context: Optional[int]  # the context it must have; None leaves it to LM Studio's default
    # Each distinct (role, `reasoning_effort` sent) among its uses, None where a use sends none; the model checks ask with them.
    efforts: tuple = ()


@dataclass(frozen=True)
class StageNeed:
    role: str
    reviewers: tuple  # (reviewer name, model), in the scheduler's order

    @property
    def models(self) -> frozenset:
        return frozenset(model for _name, model in self.reviewers)


@dataclass(frozen=True)
class Demand:
    caller: str
    needs: Mapping[str, ModelNeed]  # by model id, the calling model first
    stages: tuple  # the StageNeeds, in the order they must run; a stage nobody is active in is not listed


def demand_from_config(config: ReviewersConfig, caller: str, roles: tuple = ROLES,
                       caller_context: int = CALLER_CONTEXT, caller_effort: Optional[str] = None) -> Demand:
    """What a run of `config`'s active reviewers in the stages of `roles`, called by `caller`, needs loaded. The grouping by
    stage and model is the scheduler's own (`plan_stages`); how and when to load is not. `caller_context` is what the
    calling model is asked to be loaded with; a reviewer on the same model that asks for more wins. `caller_effort` is the
    `reasoning_effort` the calling model is asked with, None for none."""
    if not caller or not caller.strip():
        raise ValueError("a calling model is required")
    stages = []
    uses: dict = {caller: [CALLER]}
    contexts: dict = {caller: [caller_context]}
    on_demand: dict = {caller: True}
    efforts: dict = {caller: [(CALLER, caller_effort)]}
    for stage in plan_stages(config, roles):
        reviewers = []
        for reviewer in stage.reviewers():
            reviewers.append((reviewer.name, reviewer.model))
            model_roles = uses.setdefault(reviewer.model, [])
            if stage.role not in model_roles:
                model_roles.append(stage.role)
            sent = efforts.setdefault(reviewer.model, [])
            if (stage.role, reviewer.effort_sent()) not in sent:
                sent.append((stage.role, reviewer.effort_sent()))
            if reviewer.context_length is not None:
                contexts.setdefault(reviewer.model, []).append(reviewer.context_length)
            # The calling model is loaded by the run whatever its reviewers say, so their `loadOnDemand: false` is satisfied.
            if reviewer.model != caller:
                # Reviewers sharing a model agree on this: the config validator refuses a file where they do not.
                on_demand[reviewer.model] = reviewer.load_on_demand
        stages.append(StageNeed(stage.role, tuple(reviewers)))
    if not stages:
        raise ValueError(f"no reviewer is active in the stage(s) {', '.join(roles)}")
    needs = {
        # The largest context any use asks for: one loaded copy serves them all.
        model: ModelNeed(model, tuple(model_roles), on_demand[model], max(contexts.get(model, []), default=None),
                         tuple(efforts[model]))
        for model, model_roles in uses.items()
    }
    return Demand(caller, needs, tuple(stages))


# ---------------------------------------------------------------------------
# What LM Studio has
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelInfo:
    id: str
    type: str
    loaded: bool
    loaded_context: Optional[int]  # None when it is not loaded, or LM Studio does not say
    size_bytes: Optional[int]  # the file's size; None when LM Studio does not say
    # What LM Studio's `/api/v0/models` entry lists under `capabilities` (for example "tool_use"); empty when the entry has
    # none, which the caller check reads as "does not report tool_use", the same as the reviewers' rule.
    capabilities: tuple = ()


def _positive_int(value: object) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def list_models(base_url: str, http: Http = urllib_http) -> dict:
    """Every model LM Studio has downloaded, by id. Which are loaded comes from its `/api/v0/models` (what the reviewer's own
    loader reads); file sizes come from `/api/v1/models`, matched by exactly the same id. A size that cannot be had is left
    unknown, never borrowed from another build of the model, which can be twice the size. Raises InventoryError.

    It is the first request of a survey and of every pass of the model driver, ahead of anything the model loader asks, so
    it is also where a URL that must not be used is refused."""
    check_url(base_url)
    root = rest_root(base_url)
    try:
        payload = listing_retried(http)("GET", f"{root}{LIST_PATH}", None, LIST_TIMEOUT_SECONDS)
    except Exception as exc:
        raise InventoryError(
            f"cannot list LM Studio's models at {root} ({error_detail(exc)}); is LM Studio's server running?"
        ) from exc
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise InventoryError(f"LM Studio's model list at {root} has an unexpected shape")
    sizes: dict = {}
    try:
        detailed = http("GET", f"{root}/api/v1/models", None, LIST_TIMEOUT_SECONDS)
        entries = detailed.get("models") if isinstance(detailed, dict) else None
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, dict) and isinstance(entry.get("key"), str):
                sizes[entry["key"]] = _positive_int(entry.get("size_bytes"))
    except Exception:
        pass  # only the fallback estimate needs sizes, and it says so when it has none
    models = {}
    for entry in data:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            continue
        loaded = entry.get("state") == "loaded"
        capabilities = entry.get("capabilities")
        models[entry["id"]] = ModelInfo(
            id=entry["id"], type=str(entry.get("type") or ""), loaded=loaded,
            loaded_context=_positive_int(entry.get("loaded_context_length")) if loaded else None,
            size_bytes=sizes.get(entry["id"]),
            capabilities=tuple(c for c in capabilities if isinstance(c, str)) if isinstance(capabilities, list) else ())
    return models


# ---------------------------------------------------------------------------
# Estimates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Estimate:
    bytes: int
    source: str  # LMS_SOURCE or FALLBACK_SOURCE
    confidence: str = ""  # LM Studio's own word for its estimate
    note: str = ""  # why the fallback was used


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# "Total" and not "GPU": the same on a Mac, and the larger of the two where part of a model stays off the GPU.
_TOTAL_MEMORY = re.compile(r"Estimated Total Memory:\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([KMGT]iB)\b")
_CONFIDENCE = re.compile(r"Confidence:\s*([A-Za-z]+)")
_UNITS = {"KiB": 1024, "MiB": 1024 ** 2, "GiB": GIB, "TiB": 1024 ** 4}


def parse_estimate(text: str) -> Optional[tuple]:
    """`(bytes, confidence)` from the output of `lms load --estimate-only`, or None when it holds no total this can read."""
    clean = _ANSI.sub("", text)
    found = _TOTAL_MEMORY.search(clean)
    if not found:
        return None
    amount = int(float(found.group(1).replace(",", "")) * _UNITS[found.group(2)])
    if amount <= 0:
        return None
    confidence = _CONFIDENCE.search(clean)
    return amount, confidence.group(1) if confidence else ""


def estimate_model(model: str, context: Optional[int], *, size_bytes: Optional[int], lms: Optional[str],
                   run: Run = run_command) -> Estimate:
    """The memory `model` is expected to take with `context` tokens. `lms` is the path of LM Studio's command line tool, or
    None when it must not be asked: not installed, or LM Studio is on another computer, which a local `lms` would not
    describe. It prints its estimate on stderr. Whenever it gives no readable estimate, the file size times FALLBACK_FACTOR
    is used and the estimate says why. Raises EstimateError when there is no file size either."""
    why = "lms is not available for this LM Studio"
    if lms and model.startswith("-"):
        # A model id is the person's own text, and `lms` would read this one as an option.
        why = 'lms was not asked: it would read an id that starts with "-" as an option'
    elif lms:
        command = [lms, "load", model, "--estimate-only", "-y"]
        if context:
            command += ["--context-length", str(context)]
        done = run(command, COMMAND_TIMEOUT_SECONDS)
        if done is None:
            why = f"lms did not run, or did not answer within {COMMAND_TIMEOUT_SECONDS} s"
        elif done.returncode != 0:
            lines = _ANSI.sub("", done.stderr or done.stdout or "").strip().splitlines()
            why = f"lms exited {done.returncode}: {display_safe(lines[0]) if lines else 'no message'}"
        else:
            parsed = parse_estimate(f"{done.stderr}\n{done.stdout}")
            if parsed:
                return Estimate(parsed[0], LMS_SOURCE, parsed[1])
            why = "lms printed no estimate this can read"
    if size_bytes:
        return Estimate(math.ceil(size_bytes * FALLBACK_FACTOR), FALLBACK_SOURCE, note=why)
    raise EstimateError(f"cannot estimate the memory of {model!r}: {why}, and LM Studio gives no file size for it")


def make_estimator(base_url: str, *, which: Callable[[str], Optional[str]] = shutil.which,
                   run: Run = run_command) -> Callable[[str, Optional[int], Optional[int]], Estimate]:
    """`estimator(model, context, size_bytes)` for the LM Studio at `base_url`."""
    lms = None if lmstudio_host(base_url) else which("lms")

    def estimator(model: str, context: Optional[int], size_bytes: Optional[int]) -> Estimate:
        return estimate_model(model, context, size_bytes=size_bytes, lms=lms, run=run)

    return estimator


# ---------------------------------------------------------------------------
# The budget
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Budget:
    bytes: Optional[int]  # None: no budget is known, so one reviewer model is loaded at a time
    source: str  # where it came from, in words for a person


def _gib_value(raw: object, name: str) -> int:
    try:
        value = float(str(raw).strip())
    except ValueError:
        raise BudgetError(f"{name} must be a number of GiB above 0 (got {raw!r})") from None
    if not math.isfinite(value) or value <= 0:
        raise BudgetError(f"{name} must be a number of GiB above 0 (got {raw!r})")
    return int(value * GIB)


def resolve_budget(option_gib: Optional[float], env: Mapping[str, str], base_url: str, *, system: Optional[str] = None,
                   machine: Optional[str] = None, which: Callable[[str], Optional[str]] = shutil.which,
                   run: Run = run_command) -> Budget:
    """The memory the models may use: `--memory-gb`, else BUDGET_ENV_VAR, else a cautious default read from this machine,
    else None (one reviewer model at a time). Both settings are checked when set, even when the other one wins. Raises
    BudgetError."""
    raw = env.get(BUDGET_ENV_VAR, "").strip()
    from_env = _gib_value(raw, BUDGET_ENV_VAR) if raw else None
    if option_gib is not None:
        return Budget(_gib_value(option_gib, "--memory-gb"), "--memory-gb")
    if from_env is not None:
        return Budget(from_env, BUDGET_ENV_VAR)
    one_at_a_time = "one reviewer model at a time"
    host = lmstudio_host(base_url)
    if host:
        return Budget(None, f"LM Studio is on another computer ({host}), whose memory cannot be read: {one_at_a_time}")
    system = platform.system() if system is None else system
    machine = platform.machine() if machine is None else machine
    if system == "Darwin":
        # An Intel Mac's graphics memory is not its system memory, so only Apple Silicon is read.
        if machine == "arm64":
            done = run(["sysctl", "-n", "hw.memsize"], COMMAND_TIMEOUT_SECONDS)
            text = done.stdout.strip() if done is not None and done.returncode == 0 else ""
            if text.isdigit() and int(text) > 0:
                total = int(text)
                share, of = MAC_SHARE
                return Budget(total * share // of, f"detected: {share}/{of} of {gib(total)} unified memory")
    else:
        smi = which("nvidia-smi")
        done = run([smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"], COMMAND_TIMEOUT_SECONDS) if smi else None
        if done is not None and done.returncode == 0:
            cards = [int(line) * 1024 ** 2 for line in (raw_line.strip() for raw_line in done.stdout.splitlines()) if line.isdigit()]
            # The largest card only: a model is not assumed to be split across cards.
            if cards and max(cards) > NVIDIA_HEADROOM_BYTES:
                return Budget(max(cards) - NVIDIA_HEADROOM_BYTES,
                              f"detected: the largest NVIDIA card's {gib(max(cards))} less {gib(NVIDIA_HEADROOM_BYTES)}")
    return Budget(None, f"no memory budget could be detected: {one_at_a_time}")


# ---------------------------------------------------------------------------
# The survey: what is pinned, and whether the run can work
# ---------------------------------------------------------------------------

PINNED_CALLER = "calling model"
PINNED_LOADED = "loaded before the run"
PINNED_REQUIRED = "loadOnDemand is false"


@dataclass
class Inventory:
    demand: Demand
    budget: Budget
    listed: Mapping[str, ModelInfo]
    # For each model the run needs: its estimate at the context the run needs, which is what loading it would take.
    need_estimates: dict = field(default_factory=dict)
    # For each model loaded before the run: its estimate at the context it is loaded with, which is what it takes now.
    loaded_estimates: dict = field(default_factory=dict)

    @property
    def loaded_before(self) -> dict:
        """The models loaded before the run, each with its context (None when LM Studio does not say)."""
        return {model: info.loaded_context for model, info in self.listed.items() if info.loaded}

    def pinned_reason(self, model: str) -> Optional[str]:
        """Why `model` is never loaded or unloaded by the plan (it stays, or must already be there); None when the run may
        load and unload it. The calling model is loaded by the run when it is not loaded yet, and then held throughout."""
        if model == self.demand.caller:
            return PINNED_CALLER
        need = self.demand.needs.get(model)
        info = self.listed.get(model)
        if need is not None and not need.load_on_demand:
            return PINNED_REQUIRED
        if info is not None and info.loaded:
            return PINNED_LOADED
        return None

    def loadable(self) -> frozenset:
        """The models the plan may load and unload."""
        return frozenset(model for model in self.demand.needs if self.pinned_reason(model) is None)

    def pinned_before_loading(self) -> dict:
        """`{model: bytes}` of what the budget must hold throughout: everything loaded before the run, and the calling
        model, which the run loads when it is not."""
        held = {model: estimate.bytes for model, estimate in self.loaded_estimates.items()}
        caller = self.demand.caller
        if caller not in held and caller in self.need_estimates:
            held[caller] = self.need_estimates[caller].bytes
        return held

    def fits(self) -> planner.Fits:
        """The planner's rule at the start of the run."""
        sizes = {model: estimate.bytes for model, estimate in self.need_estimates.items()}
        if self.budget.bytes is None:
            return planner.one_at_a_time_fits()
        return planner.budget_fits(sizes, self.budget.bytes - sum(self.pinned_before_loading().values()))


def survey(demand: Demand, budget: Budget, listed: Mapping[str, ModelInfo], estimator: Callable) -> Inventory:
    """Estimates every model that matters and checks that the run can work, before anything is loaded. Raises PlanRefused
    with EVERY problem found."""
    inventory = Inventory(demand, budget, listed)
    problems: list = []
    for model, need in demand.needs.items():
        info = listed.get(model)
        if info is None:
            problems.append(f"{model} is not downloaded (LM Studio does not list it)")
            continue
        if model == demand.caller and TOOL_USE_CAPABILITY not in info.capabilities:
            # The calling model has to call the `review` tool. One that does not report tool_use sometimes answers with a
            # made-up tool result instead, and the run fails minutes in: the reviewers' own rule, applied to the caller.
            problems.append(f"the calling model {model!r} (testing.caller.model, or --caller of plan_check.py) does not "
                            f"report '{TOOL_USE_CAPABILITY}' in LM Studio, so it cannot call the review tool: choose a model "
                            "that reports it")
        if not need.load_on_demand and not info.loaded:
            problems.append(f"{model} is not loaded, and its reviewer has loadOnDemand false: load it first")
        if info.loaded and need.context and info.loaded_context and info.loaded_context < need.context:
            problems.append(f"{model} is loaded with {info.loaded_context} tokens of context, but the run needs "
                            f"{need.context}: unload it, or load it with at least that many")
        try:
            inventory.need_estimates[model] = estimator(model, need.context, info.size_bytes)
        except EstimateError as exc:
            problems.append(str(exc))
    for model, context in inventory.loaded_before.items():
        try:
            inventory.loaded_estimates[model] = estimator(model, context, listed[model].size_bytes)
        except EstimateError as exc:
            problems.append(str(exc))
    loadable = inventory.loadable()
    if len(loadable) > planner.MAX_MODELS:
        problems.append(f"the run would load and unload {len(loadable)} models, and the planner takes at most "
                        f"{planner.MAX_MODELS}")
    problems.extend(_budget_problems(inventory, loadable))
    if problems:
        raise PlanRefused(problems)
    return inventory


def _budget_problems(inventory: Inventory, loadable: frozenset) -> list:
    """What cannot fit. Said only of models whose estimates are known; the others already have their own problem."""
    budget = inventory.budget.bytes
    if budget is None:
        return []
    held = inventory.pinned_before_loading()
    total = sum(held.values())
    listing = ", ".join(f"{model} {gib(size)}" for model, size in held.items()) or "none"
    if total > budget:
        return [f"the models that stay loaded need {gib(total)} ({listing}), more than the budget of {gib(budget)} "
                f"({inventory.budget.source}): unload what the run does not use, choose a smaller calling model, or raise "
                "--memory-gb"]
    problems = []
    for model in sorted(loadable):
        estimate = inventory.need_estimates.get(model)
        if estimate is not None and estimate.bytes > budget - total:
            problems.append(
                f"{model} ({gib(estimate.bytes)}) does not fit beside the models that stay loaded ({listing}; {gib(total)} "
                f"together) within the budget of {gib(budget)} ({inventory.budget.source}): use a smaller model, make the "
                "calling model this reviewer's model, or raise --memory-gb")
    return problems
