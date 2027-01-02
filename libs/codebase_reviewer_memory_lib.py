"""What a review run needs loaded, how much memory each model takes, and how much the run may use.

Everything here happens BEFORE any model is loaded:

  * the DEMAND (`demand_from_config`): each distinct model the calling model and the reviewers need, once, however many roles
    use it, because it is one loaded copy;
  * what LM Studio has (`list_models`): downloaded, loaded or not, and with how much context;
  * an ESTIMATE of each model's memory (`estimate_model`): the size LM Studio lists for it, plus an allowance for its
    context;
  * the BUDGET (`resolve_budget`): the memory the models may use;
  * the SURVEY (`survey`): which models stay loaded whatever happens (PINNED) and which the run may load and unload, with
    every reason the run cannot work listed at once.

HOW FAR TO TRUST AN ESTIMATE: not far. The context allowance is a rule of thumb, while what a context really takes depends
on the model's layers and attention heads, which LM Studio does not list. Nothing here measures what other programs use
either. The budget is the real protection against over-committing a machine, which is why a detected one
is deliberately cautious.

Standard library only, apart from the sibling libs. Commands and HTTP are arguments, so the tests need neither
`nvidia-smi` nor LM Studio.
"""

import http.client
import json
import math
import platform
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

from codebase_reviewer_config_lib import ROLES, TOOL_USE_CAPABILITY, ReviewersConfig
from credential_redaction_lib import display_safe
from lmstudio_model_loader_lib import rest_root
from reviewer_db_lib import lmstudio_host
from reviewer_scheduler_lib import plan_stages

import codebase_reviewer_planner_lib as planner

GIB = 1024 ** 3

CALLER = "caller"  # the role of the model Pi calls the review tool with
# The context the calling model is loaded with when the caller gives none. It is the session
# library's own default for Pi's model entry (`pi_session_lib.DEFAULT_CONTEXT_LENGTH`; a test keeps the two equal, without this
# module importing that library).
CALLER_CONTEXT = 16384

BUDGET_ENV_VAR = "CLAUDE_RUNWAY_REVIEW_MODEL_MEMORY_GB"
# A detected budget is a cautious share of the machine: a safety margin that was chosen, not a measured limit.
MAC_SHARE = (2, 3)  # of Apple Silicon's unified memory, which the OS and every other program also use
NVIDIA_HEADROOM_BYTES = 2 * GIB  # left free on the largest NVIDIA card

# A model's context is taken to need 1 GiB for each this many tokens.
CONTEXT_TOKENS_PER_GIB = 16384
COMMAND_TIMEOUT_SECONDS = 60
LIST_TIMEOUT_SECONDS = 15.0
LIST_PATH = "/api/v0/models"  # the list that says which models are loaded
SIZES_PATH = "/api/v1/models"  # the list that gives each model's size
# How often either list is asked for while LM Studio answers with a server error (HTTP 5xx), times out or cuts the
# connection, and the pause before each new try. A real LM Studio answered 500 to a list asked for just as a load started,
# and was well again a moment later.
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


class _LeftOpenConnection(http.client.HTTPConnection):
    """A connection that does not ask the server to close it after the reply. `urllib` always asks that, and LM Studio's
    reply with its model sizes then often stops partway: on a Windows machine the request failed about a third of the
    time, and not once in 30 without asking."""

    def putheader(self, header, *values) -> None:
        if header.lower() != "connection":
            super().putheader(header, *values)


class _LeftOpenSecureConnection(_LeftOpenConnection, http.client.HTTPSConnection):
    pass


class _LeftOpenHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
    def http_open(self, req):
        return self.do_open(_LeftOpenConnection, req)

    def https_open(self, req):
        return self.do_open(_LeftOpenSecureConnection, req)


def urllib_http(method: str, url: str, body: Optional[dict], timeout: float) -> object:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json", **({"Content-Type": "application/json"} if data is not None else {})}
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    # For a GET only: a load or an unload is sent as it always was. Proxies and errors are `urllib`'s either way.
    send = urllib.request.build_opener(_LeftOpenHandler).open if method == "GET" else urllib.request.urlopen
    with send(request, timeout=timeout) as response:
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


def _no_reply(exc: BaseException) -> bool:
    """Whether a server that is there gave no complete reply: the request timed out, or the connection was cut. A refused
    connection is not that: nothing is listening."""
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return (isinstance(reason, (TimeoutError, ConnectionError, http.client.IncompleteRead))
            and not isinstance(reason, ConnectionRefusedError))


def listing_retried(http: Http) -> Http:
    """`http`, except that a request for a model list that LM Studio answers with a server error, or does not answer in
    full, is made again. Only those: they change nothing, so asking twice is safe. Everything else, a load above all, is
    sent once. Without this, one such failure ends the run, and on the loader's look before a load it passes for a refused
    load."""
    def ask(method: str, url: str, body: Optional[dict], timeout: float) -> object:
        attempts = LIST_ATTEMPTS if method == "GET" and url.endswith((LIST_PATH, SIZES_PATH)) else 1
        for _ in range(attempts - 1):
            try:
                return http(method, url, body, timeout)
            except urllib.error.HTTPError as exc:
                if exc.code < 500:
                    raise
            except Exception as exc:
                if not _no_reply(exc):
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
                       caller_context: int = CALLER_CONTEXT) -> Demand:
    """What a run of `config`'s active reviewers in the stages of `roles`, called by `caller`, needs loaded. The grouping by
    stage and model is the scheduler's own (`plan_stages`); how and when to load is not. `caller_context` is what the
    calling model is asked to be loaded with; a reviewer on the same model that asks for more wins."""
    if not caller or not caller.strip():
        raise ValueError("a calling model is required")
    stages = []
    uses: dict = {caller: [CALLER]}
    contexts: dict = {caller: [caller_context]}
    on_demand: dict = {caller: True}
    for stage in plan_stages(config, roles):
        reviewers = []
        for reviewer in stage.reviewers():
            reviewers.append((reviewer.name, reviewer.model))
            model_roles = uses.setdefault(reviewer.model, [])
            if stage.role not in model_roles:
                model_roles.append(stage.role)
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
        model: ModelNeed(model, tuple(model_roles), on_demand[model], max(contexts.get(model, []), default=None))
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
    # none, which the caller check reads as "does not report tool_use".
    capabilities: tuple = ()


def _positive_int(value: object) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def list_models(base_url: str, http: Http = urllib_http) -> dict:
    """Every model LM Studio has downloaded, by id. Which are loaded comes from its `/api/v0/models` (what the reviewer's own
    loader reads); file sizes come from `/api/v1/models`, matched by exactly the same id. A model with no size there is left
    unknown, never given that of another build of the model, which can be twice the size. Raises InventoryError, also when
    the sizes cannot be asked for: every estimate rests on them.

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
    try:
        detailed = listing_retried(http)("GET", f"{root}{SIZES_PATH}", None, LIST_TIMEOUT_SECONDS)
    except Exception as exc:
        raise InventoryError(
            f"LM Studio listed its models, but not their sizes ({root}{SIZES_PATH}: {error_detail(exc)})") from exc
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise InventoryError(f"LM Studio's model list at {root} has an unexpected shape")
    sizes: dict = {}
    entries = detailed.get("models") if isinstance(detailed, dict) else None
    if not isinstance(entries, list):
        raise InventoryError(f"LM Studio's list of model sizes at {root} has an unexpected shape")
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("key"), str):
            sizes[entry["key"]] = _positive_int(entry.get("size_bytes"))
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


def estimate_model(model: str, context: Optional[int], size_bytes: Optional[int]) -> Estimate:
    """The memory `model` is expected to take with `context` tokens: `size_bytes`, the size LM Studio lists for it, plus
    1 GiB for every CONTEXT_TOKENS_PER_GIB tokens. A context that is not known counts as that many. Nothing is loaded.
    Raises EstimateError when LM Studio lists no size."""
    if not size_bytes:
        raise EstimateError(f"cannot estimate the memory of {model!r}: LM Studio gives no size for it")
    return Estimate(size_bytes + (context or CONTEXT_TOKENS_PER_GIB) * GIB // CONTEXT_TOKENS_PER_GIB)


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


def survey(demand: Demand, budget: Budget, listed: Mapping[str, ModelInfo], estimator: Callable, *,
           caller_named_by: str = "") -> Inventory:
    """Estimates every model that matters and checks that the run can work, before anything is loaded. `caller_named_by` is
    where the person chose the calling model, in words, for the refusal of one that cannot do the job. Raises PlanRefused
    with EVERY problem found."""
    inventory = Inventory(demand, budget, listed)
    problems: list = []
    where = f" ({caller_named_by})" if caller_named_by else ""
    for model, need in demand.needs.items():
        info = listed.get(model)
        if info is None:
            problems.append(f"{model} is not downloaded (LM Studio does not list it)")
            continue
        if model == demand.caller and TOOL_USE_CAPABILITY not in info.capabilities:
            # The calling model has to call the `review` tool. One that does not report tool_use sometimes answers with a
            # made-up tool result instead, and the run fails minutes in: the reviewers' own rule, applied to the caller.
            problems.append(f"the calling model {model!r}{where} does not "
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
