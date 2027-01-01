#!/usr/bin/env python3
"""Run a live test of the codebase-reviewer with every reviewer in a Pi session of its own, watch it and stop it.

    .venv/bin/python harness/orchestrator/orchestrate.py list
    .venv/bin/python harness/orchestrator/orchestrate.py precheck
    .venv/bin/python harness/orchestrator/orchestrate.py run <config name or path> [--runs N] [--plan-only] [--memory-gb N]
                                                       [--timeout S] [--no-understand]
    .venv/bin/python harness/orchestrator/orchestrate.py stop                  # from another terminal
    .venv/bin/python harness/orchestrator/orchestrate.py judge <run folder or its name> [--judge-model M]
                                                       [--allow-same-model] [--timeout S] [--baselines FILE]
    .venv/bin/python harness/orchestrator/orchestrate.py record <run folder or its name>

(.venv/Scripts/python.exe on Windows.)

  list      every config in `configs/`: runnable (with its stages, changes and runs), or every reason it is not. Loads
            nothing.
  precheck  what a run needs: no other run and no leftover harness container, Docker, the image, the database (created
            when missing), LM Studio, the memory budget and the commits of the change set (fetched from their public
            repositories into `logs/changes/` when missing; a `run` needs only its own). It names models a
            killed run may have left. It removes and unloads nothing.
  run       the precheck again, then the test, with a line for each event and a report in the run's folder under
            `logs/`. `--runs` replaces the config's `testing.runs`; the reviews run one after another, each through all the
            stages before the next starts. `--plan-only` only shows the model load plan: it needs
            LM Studio and nothing else, and creates nothing. The limit of one session, in seconds, is the config's
            `testing.sessionTimeoutSeconds`, else `--timeout`, else `CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS` (600
            when unset). It is printed first, with a warning for each reviewer whose `timeoutSeconds` is not shorter. Ctrl+C
            stops the run. `--no-understand` leaves the understand stage and its model out of a config that has it (the verifier
            then gets no context file either), so the two runs can be compared. HOWEVER IT ENDS, its last line starts `run ended`, which is what a watcher of the output waits for
            (an argument the parser refuses stops it before that).
  stop      asks the active run (or the judge of one) to stop, waits for it, and says what it unloaded and what may be
            left. It asks only the one it finds first, and names any other it then sees. A judge stops between two
            findings (a request already sent is waited for), writes nothing and unloads its model.
  judge     after a run with a reasoning stage: loads the judge model, has it say for every
            finding the run's report lists whether it states a known defect of its change, and writes `judge.json` and
            `judge.md` in the run's folder: which defects were found, and the rubric's answer beside the judge's when the run
            had a classifier. The model is the config's
            `testing.judge.model`; `--judge-model` replaces it. A model that is one of the run's reviewers is
            refused unless `--allow-same-model` (the calling model is not: it writes no finding). It unloads what it loaded. The run's own report is not changed. A judge result already
            in the folder is replaced, and a line says which model made it. Ctrl+C or `stop` stops it: nothing is
            written and the model is unloaded. A run with no finding needs no model: every known
            defect counts as missed, or as not known where a review gave no result. The defects
            found are then set beside the config's baselines file, or the one `--baselines` names (a copy of a config with
            another model or prompt is compared with the original's). HOWEVER IT ENDS, its last line starts `judge ended`, which is what a watcher of the output
            waits for (an argument the parser refuses stops it before that).

  record    writes the config's baselines file from a finished run: how often each known defect was found (from the judge's
            result, so run `judge` first), or for a clean change the most findings any one run raised on it. Loads no model. Refused for a run
            that is not complete, or where whether a defect was found is not known.

EXIT CODE of `run`: 0 complete; 1 incomplete (a failed check of a run with no reasoning stage included); 2 could not
start (nothing ran); 3 stopped. `list` gives 0 when it could list. `precheck` gives 0 when a run could start, else 2.
`judge` gives 0 when every finding was judged, 1 when some could not be, 2 when it could not start, 3 when it was stopped. A difference from the
baseline does not change it. `record` gives 0 when it wrote the file, else 2.
`stop` gives 0 when no run is active or the stopped one ended with nothing left, else 1; 2 means it could not do its
job. For a judge it gives 0 once the judge has ended (the judge's own output says whether its model was unloaded).

A development tool, not product code; `tests/test_harness_orchestrator_cli.py` covers it with fakes. See
`docs/architecture/codebase-reviewer-orchestrator.md`.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _directory in (REPO_ROOT / "libs", REPO_ROOT / "harness" / "pi", HERE, HERE / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as changesets  # noqa: E402
import orchestrator_baselines as baselines  # noqa: E402
import orchestrator_config as configs  # noqa: E402
import orchestrator_judge as judging  # noqa: E402
import orchestrator_report as reports  # noqa: E402
from codebase_reviewer_config_lib import (DEFAULT_REQUEST_TIMEOUT_SECONDS, REQUEST_TIMEOUT_ENV_VAR, ConfigError,  # noqa: E402
                                          read_request_timeout)
import codebase_reviewer_control_lib as control  # noqa: E402
import codebase_reviewer_memory_lib as memory  # noqa: E402
import codebase_reviewer_models_lib as models  # noqa: E402
import codebase_reviewer_recover_lib as recovery  # noqa: E402
import pi_driver  # noqa: E402  # pyright: ignore[reportMissingImports]
import pi_session_lib  # noqa: E402
import plan_check  # noqa: E402  # pyright: ignore[reportMissingImports]
import shared_db_check  # noqa: E402  # pyright: ignore[reportMissingImports]
from lmstudio_model_loader_lib import ModelLoader, ModelLoadError  # noqa: E402
from reasoning_reviewer_lib import output_limit_for  # noqa: E402
from runway_defaults import LMSTUDIO_URL  # noqa: E402
from verifier_reviewer_lib import change_file_reader  # noqa: E402
from runway_defaults import STAGE_REASONING, STAGE_VERIFIER, STAGE_CLASSIFIER  # noqa: E402

EXIT_OK, EXIT_NOT_CLEAN, EXIT_CANNOT_RUN, EXIT_STOPPED = 0, 1, 2, 3
RUN_ENDED = "run ended"  # how the last line of every `run` starts
JUDGE_ENDED = "judge ended"  # and of every `judge`


def _print(line: str) -> None:
    print(line, flush=True)


def make_judge_ask(setup_url: str, model: str, timeout: float, context_length: int, max_reply_tokens: int = 0,
                   temperature: float = 0, sampling: Optional[Mapping] = None) -> Callable:
    """The real `ask(system, content) -> text` of the judge: one request to `model` in LM Studio. A request that failed, or a
    reply that was cut off at the limit (such a reply is not an answer), raises `judging.AskFailed`.

    THE LIMIT is worked out for each request, as the reviewers' is (`reasoning_reviewer_lib.output_limit_for`): the room the
    `context_length` has left after the request. A model that thinks before it answers spends most of a reply on thinking, and
    LM Studio counts that against the limit, so a fixed number cuts off whichever finding it thinks longest about, while the
    answer itself is two lines. `max_reply_tokens`, when not 0, replaces the computed limit."""
    import openai_lib  # imported here: only a judge needs the `openai` package
    from lmstudio_client import build_client

    client = build_client(setup_url, timeout=timeout)

    def ask(system: str, content: str) -> str:
        limit = max_reply_tokens or output_limit_for(context_length, len(system) + len(content))
        text = openai_lib.complete(client, model, system, content, max_tokens=limit, temperature=temperature,
                                   **(sampling or {}))
        if text is None:
            kind, detail = openai_lib.take_failure()
            if kind == "timeout":
                # Said on its own: a model that loops while it thinks gets here, and the limit is a setting.
                raise judging.AskFailed(f"the request ran past the {timeout:g}-second limit (the model may be looping while it "
                                        "thinks; raise testing.judge.timeoutSeconds or pass --timeout)")
            raise judging.AskFailed(f"the request failed: {kind or 'unknown'}" + (f" ({reports.one_line(detail, 200)})" if detail else ""))
        cut = openai_lib.take_cut_off()
        if cut:
            if cut.limit is None:
                of = f" of its {cut.output}" if cut.output is not None else ""
                used = f" ({cut.thinking}{of} output tokens were thinking)" if cut.thinking is not None else ""
                raise judging.AskFailed(f"the context was full before the reply ended{used}; raise testing.judge.contextLength")
            spent = f" ({cut.thinking} of those tokens were thinking)" if cut.thinking is not None else ""
            raise judging.AskFailed(
                f"the reply ran into the {limit}-token limit before it ended{spent}"
                + ("; raise testing.judge.maxReplyTokens" if max_reply_tokens else "; raise testing.judge.contextLength"))
        return text

    return ask


# What the names of the harness's containers start with. Every one of them can write the harness database.
CONTAINER_PREFIXES = (f"{pi_driver.CONTAINER_NAME_PREFIX}-", f"{shared_db_check.CONTAINER_NAME_PREFIX}-")


def _with_effort(sampling: Mapping, effort: Optional[str]) -> dict:
    """A model's request arguments: its sampling settings and, when its config sets one, its `reasoning_effort`."""
    return {**sampling, **({} if effort is None else {"reasoning_effort": effort})}


@dataclass
class Setup:
    """Everything the commands reach outside themselves for. The defaults are the real ones; a test gives fakes."""

    configs_dir: Path = configs.CONFIGS
    change_list: Optional[Path] = None  # None: `harness/live-tests/change_set.json`
    findings_dir: Optional[Path] = None  # None: `harness/live-tests/findings/`
    logs_dir: Path = changesets.LIVE_TESTS / "logs"
    database: Path = field(default_factory=lambda: pi_driver.harness_db_dir(REPO_ROOT) / pi_session_lib.DB_FILE_NAME)
    cache: Path = pi_driver.CHANGE_CACHE  # the fetched commits of the change set
    lock_path: Optional[Path] = None  # None: the machine's one lock
    lmstudio_url: str = LMSTUDIO_URL
    env: Mapping[str, str] = field(default_factory=lambda: os.environ)
    http: Callable = memory.urllib_http
    which: Callable = shutil.which
    run_command: Callable = memory.run_command  # `lms` and `nvidia-smi`
    process: Callable = subprocess.run  # `docker` and `git`
    session: Callable = pi_driver.run_session
    # `(LM Studio URL, model, timeout, context length, max reply tokens or 0, temperature, sampling settings)` -> the judge's `ask`
    judge_asker: Callable = make_judge_ask
    checker: Optional[Callable] = None  # None: the model driver's own checks
    system: Optional[str] = None
    machine: Optional[str] = None
    docker: str = "docker"
    image: str = pi_driver.DEFAULT_IMAGE
    out: Callable[[str], None] = _print

    def estimator(self) -> Callable:
        return memory.make_estimator(self.lmstudio_url, which=self.which, run=self.run_command)

    def listed(self) -> dict:
        return memory.list_models(self.lmstudio_url, self.http)

    def budget(self, memory_gb: Optional[float]) -> memory.Budget:
        return memory.resolve_budget(memory_gb, self.env, self.lmstudio_url, system=self.system,
                                     machine=self.machine, which=self.which, run=self.run_command)

    def containers(self) -> tuple:
        return control.list_containers(CONTAINER_PREFIXES, self.docker, run=self.process)

    def recorded_as(self) -> recovery.RecordedAs:
        """What every harness session records its run under, for the killed ones that could not."""
        head = changesets.HEAD_REF
        return recovery.RecordedAs(changesets.BASE_REF, head, branch=head,  # what git calls a checked-out tag
                                   metrics_db=self.database.parent / pi_session_lib.METRICS_FILE_NAME)


class CannotRun(Exception):
    """A command cannot do its job; `lines` says why."""

    def __init__(self, *lines: str):
        super().__init__("\n".join(lines))
        self.lines = list(lines)


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------


def command_list(setup: Setup) -> int:
    budget = setup.budget(None)
    try:
        listed: Optional[dict] = setup.listed()
        setup.out(f"memory budget: {memory.gib(budget.bytes) if budget.bytes is not None else 'none'} ({budget.source})")
    except memory.InventoryError as exc:
        listed = None
        setup.out(f"model checks skipped, so a config shown as runnable may still lack a model: {exc}")
    estimator = configs.remembering(setup.estimator())
    found = configs.discover(setup.configs_dir)
    runnable = 0
    for path in found:
        test = None
        try:
            test = configs.load(path, change_list=setup.change_list, findings_dir=setup.findings_dir)
            problems = [] if listed is None else configs.model_problems(test, listed, budget, estimator)
        except configs.NotRunnable as exc:
            problems = exc.problems
        if problems:
            setup.out(f"not runnable  {path.stem}")
            for problem in problems:
                setup.out(f"    - {reports.one_line(problem, 600)}")
        else:
            assert test is not None  # no problems means it loaded
            runnable += 1
            setup.out(f"runnable      {path.stem}" + (" (models not checked)" if listed is None else ""))
            setup.out(f"    stages: {', '.join(test.stages)}; changes: {', '.join(test.changes)}; runs: {test.runs}; "
                      f"caller: {test.caller}"
                      + (f"; caller prompt: {test.caller_prompt_file}" if test.caller_prompt_file else "")
                      + (f"; judge: {test.judge.model}" + (" (NOT DOWNLOADED: `judge` cannot use it)"
                                                           if listed is not None and test.judge.model not in listed else "")
                         if test.judge.model else ""))
    setup.out(f"{runnable} of {len(found)} config(s) runnable")
    return EXIT_OK


# ---------------------------------------------------------------------------
# precheck
# ---------------------------------------------------------------------------


@dataclass
class Precheck:
    failures: list = field(default_factory=list)
    listed: Optional[dict] = None
    budget: Optional[memory.Budget] = None


def _asked(setup: Setup, command: list, *, timeout: float = pi_session_lib.DOCKER_COMMAND_TIMEOUT_SECONDS, **more) -> tuple:
    """`(whether it succeeded, the first line it said)` of a `docker` or `git` command."""
    try:
        done = setup.process(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                             timeout=timeout, stdin=subprocess.DEVNULL, **more)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    said = ((done.stdout if done.returncode == 0 else done.stderr or done.stdout) or "").strip().splitlines()
    return done.returncode == 0, said[0] if said else ""


def _check_changes(setup: Setup, wanted: Optional[Sequence[str]], ok: Callable, failed: Callable) -> None:
    """Fetches the wanted changes the cache lacks. The only place of a run that uses the network: a session's repository is
    built from the cache."""
    changes = [change for change in changesets.load_change_set(setup.change_list) if wanted is None or change.change_id in wanted]
    fetched, problems = 0, []
    for change in changes:
        try:
            if not changesets.is_cached(setup.cache, change, run=setup.process):
                changesets.fetch_change(setup.cache, change, run=setup.process)
                fetched += 1
        except changesets.FetchError as exc:
            problems.append(str(exc))
        except (OSError, subprocess.SubprocessError) as exc:  # no git: every other change would say the same
            problems.append(f"the cached changes cannot be checked ({type(exc).__name__}: {exc})")
            break
    if problems:
        failed("; ".join(problems))
    else:
        ok(f"{len(changes)} change(s) of the change set are in the cache" + (f" ({fetched} fetched now)" if fetched else ""))


def precheck(setup: Setup, memory_gb: Optional[float], wanted: Optional[Sequence[str]] = None) -> Precheck:
    """Every check, each said as it is made. `wanted` names the changes the run needs (None: every one). THE CALLER HOLDS THE MACHINE'S LOCK, so no run is alive and none can start:
    that is what lets it touch the database and call a run that never ended dead."""
    result = Precheck()

    def ok(text: str) -> None:
        setup.out(f"  ok    {text}")

    def failed(text: str) -> None:
        result.failures.append(text)
        setup.out(f"  FAIL  {reports.one_line(text, 800)}")

    ok("no other harness run is active")
    running, said = _asked(setup, [setup.docker, "version", "--format", "{{.Server.Version}}"])
    if running:
        ok(f"Docker {said}")
    else:
        failed(f"Docker is not answering: {said}")
    containers, problem = setup.containers()
    if containers is None:
        failed(problem)
    elif containers:
        # One may be writing the shared database, and this run could then not read its records.
        failed(f"harness container(s) are already there: {', '.join(containers)}. Wait for them to end, or check "
               "`docker ps -a` and remove them yourself")
    else:
        ok("no harness container is there")
    present, said = _asked(setup, [setup.docker, "image", "inspect", setup.image, "--format", "{{.Id}}"])
    if present:
        ok(f"the image {setup.image}")
    elif running:
        failed(f"there is no image {setup.image}: build it with `docker build -t {setup.image} harness/pi`")
    if containers == []:  # with a container there, or none that can be listed, the database is left alone
        try:
            ok(f"the database {pi_session_lib.ensure_db(setup.database.parent)}")
        except (pi_session_lib.SessionError, OSError) as exc:
            failed(str(exc))
    try:
        result.listed = setup.listed()
        ok(f"LM Studio lists {len(result.listed)} model(s)")
    except memory.InventoryError as exc:
        failed(str(exc))
    try:
        budget = result.budget = setup.budget(memory_gb)
        size = memory.gib(budget.bytes) if budget.bytes is not None else "none"
        ok(f"memory budget: {size} ({budget.source})")
    except memory.BudgetError as exc:
        failed(str(exc))
    if result.listed is not None:
        loaded = sorted(model for model, info in result.listed.items() if info.loaded)
        setup.out(f"  note  loaded now: {', '.join(loaded) or 'nothing'}")
        for dead in control.dead_runs(setup.logs_dir, loaded):
            what = dead.problem or f"may have left loaded: {', '.join(dead.models)}"
            setup.out(f"  note  the run in {dead.folder.name} never ended; {what}. Nothing was unloaded")
    try:
        _check_changes(setup, wanted, ok, failed)
    except changesets.ChangeSetError as exc:
        failed(str(exc))
    return result


def command_precheck(setup: Setup, memory_gb: Optional[float]) -> int:
    setup.out("precheck:")
    with control.MachineLock(setup.lock_path):
        result = precheck(setup, memory_gb)
    setup.out("a run could start" if not result.failures else f"{len(result.failures)} check(s) failed")
    return EXIT_OK if not result.failures else EXIT_CANNOT_RUN


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _load_test(setup: Setup, wanted: str, runs: Optional[int] = None, understand: bool = True) -> configs.LiveTest:
    try:
        return configs.load(configs.find(wanted, setup.configs_dir), change_list=setup.change_list,
                            findings_dir=setup.findings_dir, runs=runs, understand=understand)
    except configs.NotRunnable as exc:
        raise CannotRun(f"{wanted} cannot be run:", *(f"  - {line}" for line in exc.problems)) from exc


def _survey(setup: Setup, test: configs.LiveTest, listed: Mapping, budget: memory.Budget, estimator: Callable) -> tuple:
    """`(inventory, (stage names, plan))`, before anything is loaded."""
    try:
        inventory = memory.survey(test.demand(), budget, listed, estimator, caller_named_by=configs.CALLER_NAMED_BY)
    except memory.PlanRefused as exc:
        raise CannotRun("the run is refused; nothing was loaded:", *(f"  - {line}" for line in exc.problems)) from exc
    return inventory, models.preview(inventory)


def plan_only(setup: Setup, test: configs.LiveTest, memory_gb: Optional[float]) -> int:
    """The load plan, from what LM Studio has. No lock, Docker, database or fetch, and nothing is created or loaded."""
    inventory, (stage_names, plan) = _survey(setup, test, setup.listed(), setup.budget(memory_gb), setup.estimator())
    setup.out(plan_check.describe_preview(inventory, stage_names, plan, len(test.changes) * test.runs))
    setup.out("plan only: nothing was loaded")
    return EXIT_OK


def session_limit(setup: Setup, test: configs.LiveTest, given: Optional[int]) -> tuple:
    """`(seconds one session may take, where that came from)`: the config's, else `--timeout`, else the reviewer's request
    timeout on this machine. That variable is read whichever wins, since each session's requests use it."""
    try:
        requests = read_request_timeout(setup.env)
    except ConfigError as exc:
        raise CannotRun(str(exc)) from exc
    if test.session_timeout is not None:
        return test.session_timeout, "the config's testing.sessionTimeoutSeconds"
    if given is not None:
        return given, "--timeout"
    return requests, REQUEST_TIMEOUT_ENV_VAR if setup.env.get(REQUEST_TIMEOUT_ENV_VAR, "").strip() else "the default"


def say_session_limit(setup: Setup, test: configs.LiveTest, limit: float, source: str) -> None:
    """The session limit, and a warning for each reviewer whose own request limit can never be reached under it."""
    setup.out(f"session limit: {limit:g} s (from {source})")
    for name, seconds in test.request_timeouts.items():
        if seconds >= limit:
            setup.out(f"WARNING: reviewer {name!r} has timeoutSeconds {seconds:g}, which is not shorter than the session limit "
                      f"of {limit:g} s: the session will end before one of its requests can run that long")


def session_runner(setup: Setup, test: configs.LiveTest, demand: memory.Demand, timeout: float) -> Callable:
    """The pipeline's `run_session`: one request as one Pi session on the change its review is of."""
    url = pi_session_lib.container_url(setup.lmstudio_url)

    def run_session(request, stop: threading.Event) -> object:
        change = request.review.key.split("/")[0]
        # What the change is for. A verifier is shown none of it, except a sentence an understanding quoted, so it is given the
        # file only with an understanding. A classifier only checks a finding against the rubric.
        told = request.stage in pi_session_lib.FROM_THE_DIFF or (
            request.stage == STAGE_VERIFIER and request.understanding_file is not None)
        context = test.contexts.get(change) if told else None
        prompt = None
        if test.caller_prompt:
            prompt = pi_session_lib.caller_prompt(test.caller_prompt, request.stage, context=context is not None,
                                             understanding=request.understanding_file is not None)
        spec = pi_driver.HarnessSpec(
            model=test.caller, reviewers=request.reviewers, lmstudio_url=url, review_type=request.stage,
            change=change, cache=setup.cache, findings_file=request.findings_file, context_file=context,
            understanding_file=request.understanding_file,
            review_id=request.review.review_id, context_length=demand.needs[test.caller].context, timeout=timeout,
            image=setup.image, docker=setup.docker, keep_events=True, caller_temperature=test.caller_temperature,
            caller_sampling=_with_effort(test.caller_sampling, test.caller_effort),
            mcp_servers=test.caller_mcp_servers, prompt=prompt)
        # Isolated: a Ctrl+C here must reach only this process, or the `docker` client ends before the stop is seen.
        return setup.session(spec, stop=stop, spawn=pi_session_lib.spawn_isolated)

    return run_session


def readers(setup: Setup, test: configs.LiveTest) -> Optional[Callable]:
    """The pipeline's `reader_for`, needed only with reasoning and classifier stages and no verifier stage: a changed
    file's text as that review sees it, read as the review tool reads it. Every change's file list is read now, so that a
    git that fails stops the run before it starts."""
    if STAGE_REASONING not in test.stages or STAGE_CLASSIFIER not in test.stages or STAGE_VERIFIER in test.stages:
        return None
    made = {}
    by_id = {change.change_id: change for change in changesets.load_change_set(setup.change_list)}
    base, head = f"refs/tags/{changesets.BASE_REF}", f"refs/tags/{changesets.HEAD_REF}"
    for change in test.changes:
        repo = changesets.cached_repo(setup.cache, by_id[change])
        try:
            done = setup.process(
                ["git", "-C", str(repo), "diff", "--no-color", "--no-ext-diff", "--no-textconv",
                 "--src-prefix=a/", "--dst-prefix=b/", f"{base}...{head}", "--"],
                capture_output=True, timeout=pi_driver.GIT_TIMEOUT_SECONDS, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            raise CannotRun(f"git diff of {change} could not run ({type(exc).__name__}: {exc})") from exc
        if done.returncode != 0:
            raise CannotRun(f"git diff of {change} failed: {done.stderr.decode('utf-8', 'replace').strip()}")
        made[change] = change_file_reader(repo, head, done.stdout.decode("utf-8", "replace"), base)
    return lambda review: made[review.key.split("/")[0]]


def supplier(test: configs.LiveTest) -> Optional[Callable]:
    """The pipeline's `supplied`, for a run with no reasoning stage: the fixed findings of the change a review is of."""
    if STAGE_REASONING in test.stages:
        return None
    return lambda review: test.supplied[review.key.split("/")[0]]


def _report(setup: Setup, test: configs.LiveTest, result, folder: Path, **about) -> int:
    """Writes the report and says how the run ended. The exit code is the run's, except that a complete run whose
    report could not be made is not clean."""
    code, status = result.exit_code, result.status
    try:
        report = reports.build(test, result, folder, **about)
        _json, markdown = reports.write(folder, report)
    except Exception as exc:  # the run is over: how it ended must still be said
        traceback.print_exc()
        why = f"the report could not be made ({type(exc).__name__}: {exc})"
        setup.out(f"{why}; the findings are in {folder}")
        if code == EXIT_OK:
            code, status = EXIT_NOT_CLEAN, control.INCOMPLETE
            try:
                control.write_state(folder, status, error=why)  # or `stop` would still say the run is complete
            except OSError as failed:
                setup.out(f"the run's state still says complete: it could not be rewritten ({failed})")
    else:
        for item in report["reviews"]:
            after = item["scores"]["after"]
            shown = after if after is not None else item["scores"]["before"]
            if shown is not None:  # a classifier-only run has nothing to count
                setup.out(f"{item['key']}, {'after' if after is not None else 'before'} verification: "
                          f"{reports.score_text(shown)}")
        for check in report["checks"]:
            setup.out(f"check {reports.check_text(check)}")
        baselines = report["baselines"]
        if baselines["compared"]:
            setup.out(f"baselines: {'all met' if baselines['passed'] else 'NOT all met'}")
        else:
            setup.out(f"baselines: not compared ({reports.one_line(baselines['why'], 300)})")
        setup.out(f"report: {markdown}")
        if report["run"]["status"] != status:  # a failed check: the run is not clean after all
            status, code = report["run"]["status"], report["run"]["exit_code"]
            try:
                control.write_state(folder, status, error="a check of the run failed (see its report)")
            except OSError as failed:
                setup.out(f"the run's state still says complete: it could not be rewritten ({failed})")
    # Only what was still loaded when the run ended: the lines above say what it unloaded along the way.
    setup.out(f"unloaded at the end: {', '.join(result.unloaded) or 'nothing'}")
    for model, why in result.left.items():
        setup.out(f"MAY BE LEFT LOADED: {model}: {reports.one_line(why, 600)}")
    setup.out(f"the run is {status} (exit {code})" + (f": {reports.one_line(result.error, 600)}"
                                                            if result.error else ""))
    for problem in result.check_failures:
        setup.out(f"  - {reports.one_line(problem, 600)}")
    return code


def command_run(setup: Setup, wanted: str, *, only_plan: bool, memory_gb: Optional[float], timeout: Optional[int],
                runs: Optional[int] = None, understand: bool = True) -> int:
    test = _load_test(setup, wanted, runs, understand)
    limit, source = session_limit(setup, test, timeout)
    say_session_limit(setup, test, limit, source)
    if only_plan:
        return plan_only(setup, test, memory_gb)
    with control.MachineLock(setup.lock_path) as lock:
        setup.out("precheck:")
        checked = precheck(setup, memory_gb, test.changes)
        if checked.failures or checked.listed is None or checked.budget is None:
            raise CannotRun("the run cannot start; nothing was loaded")
        estimator = setup.estimator()
        inventory, preview = _survey(setup, test, checked.listed, checked.budget, estimator)
        reader_for = readers(setup, test)
        run_session = session_runner(setup, test, inventory.demand, limit)
        change_set = changesets.load_change_set(setup.change_list)
        folder = control.make_run_folder(setup.logs_dir, test.name)
        reviews = test.reviews(folder.name)
        control.write_state(folder, control.RUNNING, config=str(test.path))
        lock.name_run(folder)
        setup.out(f"run folder: {folder}")
        setup.out(f"{len(reviews)} review(s) of {', '.join(test.changes)}; stages: {', '.join(test.stages)}; "
                  f"{preview[1].loads} planned load(s) for the model checks and the first review. `stop` or Ctrl+C ends it")
        stop = threading.Event()
        tell = control.Progress(setup.out)
        started = time.time()
        result = control.run_controlled(
            lambda: control.run_review(
                folder, reviews=reviews, reviewers_doc=test.reviewers_doc, inventory=inventory,
                base_url=setup.lmstudio_url, estimator=estimator, run_session=run_session, database=setup.database,
                containers=setup.containers, recorded_as=setup.recorded_as(), stop=stop, tell=tell, max_running=test.max_running,
                reader_for=reader_for, checker=setup.checker, http=setup.http, supplied=supplier(test)),
            folder, stop, tell)
        assert isinstance(result, control.ReviewRun)
        # Still holding the lock, so `stop` returns only once the report is there; and a late Ctrl+C must not lose it.
        with control.caught_signals([]):
            return _report(setup, test, result, folder, inventory=inventory, preview=preview, change_set=change_set,
                           reviews=reviews, started=started, ended=time.time(), session_limit=limit, session_limit_source=source)


# ---------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------


def _run_folder(setup: Setup, given: str) -> Path:
    """The folder of a finished run: `given` as a path, else as a name under `logs/`."""
    for path in (Path(given), setup.logs_dir / given):
        if os.path.isdir(path):
            return path
    raise CannotRun(f"there is no run folder {given!r}: give its path, or its name under {setup.logs_dir}")


def _ask_judge(setup: Setup, folder: Path, model: str, settings: configs.JudgeSettings, seconds: float,
               build: Callable) -> dict:
    """`build(ask)` with the judge model loaded, which is unloaded again however it ends."""
    if model not in setup.listed():
        raise CannotRun(f"the judge model {model} is not downloaded (LM Studio does not list it)")
    loader = ModelLoader(setup.lmstudio_url, http=setup.http)
    setup.out(f"loading the judge model {model}. `stop` or Ctrl+C ends it")
    try:
        loader.acquire(model, load_on_demand=True, context_length=settings.context_length)
    except ModelLoadError as exc:
        raise CannotRun(f"the judge model could not be loaded: {exc}") from exc
    try:
        return build(setup.judge_asker(setup.lmstudio_url, model, seconds, settings.context_length, settings.max_reply_tokens,
                                       settings.temperature, _with_effort(settings.sampling, settings.effort)))
    finally:
        # The loader unloads only a model it loaded itself: one that was loaded already is used and left loaded.
        try:
            if loader.release(model):
                setup.out(f"unloaded {model}")
        except ModelLoadError as exc:
            setup.out(f"MAY BE LEFT LOADED: {model}: {reports.one_line(exc, 600)}")
        control.clear_stop_request(folder)


def command_judge(setup: Setup, given: str, *, judge_model: Optional[str], allow_same: bool,
                  timeout: Optional[int] = None, baselines_file: Optional[str] = None) -> int:
    folder = _run_folder(setup, given)
    if baselines_file and not os.path.isfile(baselines_file):  # it was named, so "not compared" at the end would be too late
        raise CannotRun(f"there is no baselines file {baselines_file!r}")
    try:
        report = judging.read_report(folder)
    except judging.NotJudgeable as exc:
        raise CannotRun(str(exc)) from exc
    settings, why = configs.judge_settings(Path(report["run"]["config_path"]), setup.change_list)
    if why:
        raise CannotRun("; ".join(why))
    if not settings.prompt:
        raise CannotRun(f"no judge settings: {report['run']['config']} has no testing.judge (or its file {report['run']['config_path']} "
                        "cannot be read). Add one to the config: model, contextLength and promptFile")
    model = judge_model or settings.model
    problem = judging.own_model_problem(model, report)
    if problem and not allow_same:
        raise CannotRun(problem)
    change_set = changesets.load_change_set(setup.change_list)

    def build(ask: Callable[[str, str], str]) -> dict:
        return judging.build(report, change_set, model, ask, settings.prompt, settings.prompt_file,
                             stop=lambda: control.stop_requested(folder), temperature=settings.temperature,
                             sampling=settings.sampling, thinking=settings.thinking, expected=settings.findings)

    def no_one_to_ask(_system: str, _content: str) -> str:
        raise judging.AskFailed("the judge was not loaded")

    try:
        with control.MachineLock(setup.lock_path) as lock:  # no run is active, so none is using the memory or the models
            # Named, so that `stop` can ask it to stop. A request left in the folder (by a stopped run, or an earlier judge)
            # is cleared first, or it would stop this one at once.
            control.clear_stop_request(folder)
            lock.name_run(folder, control.JUDGE_KIND)
            clean = {change.change_id for change in change_set if change.clean}
            # A finding on a clean change is not asked about, so only one on another change needs the model.
            if any(row["change"] not in clean for row in judging.rows_for(report, settings.findings)):
                # The command line's, else the config's, else the command's own limit for one request.
                seconds = timeout or settings.timeout_seconds or judging.REQUEST_TIMEOUT_SECONDS
                result = _ask_judge(setup, folder, model, settings, seconds, build)
            else:
                # Still a result, and one a comparison most needs: a pipeline that raised nothing found nothing.
                setup.out("the run's report lists no finding on a change with known defects to judge, so no judge model is loaded")
                result = build(no_one_to_ask)
            against = Path(baselines_file) if baselines_file else reports.baselines_path(Path(report["run"]["config_path"]))
            result["baselines"] = baselines.compare(against, report, result, change_set)
            # Still holding the lock: another judge of this folder cannot start between the two files, and `stop` cannot say
            # the judge ended before they are there.
            earlier = judging.earlier_model(folder)
            if earlier is not None:
                setup.out(f"this run's earlier judge result (judged by {earlier}) is replaced: judge.json and judge.md hold "
                          "only the latest")
            _json, markdown = judging.write(folder, result)
    except judging.Stopped:
        setup.out("the judge was asked to stop: nothing was written")
        return EXIT_STOPPED
    found = result["counts"]
    setup.out(f"judged {found['findings']} finding(s): {judging.readings_text(found)}")
    setup.out(f"defects: {judging.defects_text(result['defects'], result['expected'] is not None)}")
    if result["rubric"] is not None:
        setup.out(f"the rubric: {judging.rubric_counts_text(result['rubric'])}")
    for line in baselines.lines(result["baselines"]):
        setup.out(f"baselines: {line}")
    setup.out(f"judge: {markdown}")
    return EXIT_OK if not found["not_judged"] else EXIT_NOT_CLEAN


# ---------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------


def _builds(setup: Setup, names: Sequence[str]) -> dict:
    """Which build of each model this machine has, as `lms ls --json` lists it now (`"safetensors 4bit, mlx-community"`); "unknown"
    for one it does not say, as for every model when LM Studio is on another machine."""
    entries: dict = {}
    lms = None if memory.lmstudio_host(setup.lmstudio_url) else setup.which("lms")
    done = setup.run_command([lms, "ls", "--json"], memory.LIST_TIMEOUT_SECONDS) if lms else None
    if done is not None and done.returncode == 0:
        try:
            entries = {entry["modelKey"]: entry for entry in json.loads(done.stdout)}
        except (ValueError, KeyError, TypeError):
            pass  # the counts are still worth recording
    found = {}
    for name in sorted(set(names)):
        entry = entries.get(name, {})
        quantization = entry.get("quantization")
        if isinstance(quantization, dict):
            quantization = quantization.get("name")
        build = " ".join(str(part) for part in (entry.get("format"), quantization) if part)
        found[name] = ", ".join(part for part in (build, str(entry.get("publisher") or "")) if part) or "unknown"
    return found


def command_record(setup: Setup, given: str) -> int:
    folder = _run_folder(setup, given)
    try:
        report = judging.read_report(folder)
    except judging.NotJudgeable as exc:
        raise CannotRun(str(exc)) from exc
    judged = folder / judging.JUDGE_JSON
    change_set = changesets.load_change_set(setup.change_list)
    entries = json.loads(Path(setup.change_list or changesets.CHANGE_SET_PATH).read_text(encoding="utf-8"))["changes"]
    path = reports.baselines_path(Path(report["run"]["config_path"]))
    try:
        result = json.loads(judged.read_text(encoding="utf-8")) if judged.exists() else None
        names = [*(row["model"] for row in report["reviewers"]), report["run"]["caller"], *([result["model"]] if result else [])]
        builds = _builds(setup, names)
        data = baselines.record(
            report, result, change_set, entries, measured=date.fromtimestamp(report["run"]["ended"]).isoformat(),
            machine=f"{setup.system or platform.system()} {setup.machine or platform.machine()}", builds=builds,
            shown=judging.shown_to_judge)
    except baselines.NotRecordable as exc:
        raise CannotRun(f"not recorded: {exc}") from exc
    except (OSError, KeyError, TypeError) as exc:
        raise CannotRun(f"not recorded: the run's report or judge result cannot be read ({type(exc).__name__}: {exc})") from exc
    replaced = path.exists()
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    except OSError as exc:
        raise CannotRun(f"not recorded: {path} cannot be written ({type(exc).__name__}: {exc})") from exc
    unknown = [name for name, build in builds.items() if build == "unknown"]
    if unknown:
        setup.out(f"no build is known for {', '.join(unknown)}")
    setup.out(f"baselines: recorded in {path}" + (" (the earlier one is replaced)" if replaced else ""))
    return EXIT_OK


# ---------------------------------------------------------------------------
# stop
# ---------------------------------------------------------------------------


def command_stop(setup: Setup) -> int:
    found = control.stop_run(control.MachineLock(setup.lock_path), setup.out)
    if found.result == control.NO_RUN:
        setup.out("no harness run is active")
        return EXIT_OK
    if found.result == control.IN_PRECHECK:
        setup.out("a precheck is under way (or a run that is still in its own): nothing was asked to stop. "
                  "Run `stop` again once the run has started")
        return EXIT_NOT_CLEAN
    if found.kind == control.JUDGE_KIND:
        # The judge of a run that had ended: that run's state says nothing about it, and it starts no container. It unloads its
        # own model before it lets the lock go, and says in its own output if that failed (`MAY BE LEFT LOADED`).
        setup.out(f"the judge of {found.folder} ended. Its own output says whether it unloaded its model")
        if found.another is not None:
            setup.out(f"another run holds the lock now ({found.another}): it was NOT asked to stop. Run `stop` again to stop it")
            return EXIT_NOT_CLEAN
        return EXIT_OK
    state = found.state or {}
    clean = control.is_final(found.state)
    if clean:
        setup.out(f"the run ended: {state.get('status')}")
        setup.out(f"unloaded at the end: {', '.join(state.get('unloaded') or []) or 'nothing'}")
    else:
        setup.out(f"the run in {found.folder} is gone without saying how it ended: run `precheck` to see what it left")
    for model, why in (state.get("left") or {}).items():
        clean = False
        setup.out(f"MAY BE LEFT LOADED: {model}: {reports.one_line(why, 600)}")
    if found.another is not None:
        # No look at the containers: any there may be the other run's.
        setup.out(f"another run holds the lock now ({found.another}): it was NOT asked to stop, and containers were not "
                  "checked. Run `stop` again to stop it")
        return EXIT_NOT_CLEAN
    containers, problem = setup.containers()
    if containers is None:
        clean = False
        setup.out(problem)
    elif containers:
        clean = False
        setup.out(f"harness container(s) still there: {', '.join(containers)} (check `docker ps -a`)")
    else:
        setup.out("no harness container is left")
    return EXIT_OK if clean else EXIT_NOT_CLEAN


# ---------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------


def _from_one(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run, watch and stop a live test of the codebase-reviewer.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every config, runnable or why not")
    budget_help = (f"the memory the models may use, in GiB (default: {memory.BUDGET_ENV_VAR}, else a cautious figure "
                   "detected on this machine)")
    check = commands.add_parser("precheck", help="check what a run needs")
    check.add_argument("--memory-gb", type=float, help=budget_help)
    run = commands.add_parser("run", help="run a config")
    run.add_argument("config", help="a config's name in configs/, or the path of one anywhere")
    run.add_argument("--runs", type=_from_one,
                     help="how many times to review each change (default: the config's testing.runs)")
    run.add_argument("--plan-only", action="store_true", help="only show the model load plan; load and create nothing")
    run.add_argument("--no-understand", action="store_true",
                     help="leave the understand stage and its model out, to compare a run with and without it")
    run.add_argument("--memory-gb", type=float, help=budget_help)
    run.add_argument("--timeout", type=_from_one,
                     help="seconds one session may take; a config's testing.sessionTimeoutSeconds replaces it (default: "
                          f"{REQUEST_TIMEOUT_ENV_VAR}, else {DEFAULT_REQUEST_TIMEOUT_SECONDS})")
    commands.add_parser("stop", help="stop the active run and wait for it")
    judge = commands.add_parser("judge", help="have a judge model read the findings of a finished run with a reasoning stage")
    judge.add_argument("run", help="the run's folder, or its name under logs/")
    judge.add_argument("--judge-model", help="the judge model (default: the config's testing.judge.model)")
    judge.add_argument("--allow-same-model", action="store_true",
                       help="let one of the run's reviewers' models judge it (it would grade its own work)")
    judge.add_argument("--timeout", type=_from_one,
                       help="seconds one request may take (default: the config's testing.judge.timeoutSeconds, else "
                            f"{judging.REQUEST_TIMEOUT_SECONDS})")
    judge.add_argument("--baselines", metavar="FILE",
                       help="the baselines file to compare with, such as that of the config this one is a copy of (default: the "
                            "config's own, beside it)")
    record = commands.add_parser("record", help="write the config's baselines file from a finished, judged run")
    record.add_argument("run", help="the run's folder, or its name under logs/")
    return parser


def main(argv: Optional[list] = None, setup: Optional[Setup] = None) -> int:
    args = build_parser().parse_args(argv)
    setup = setup or Setup()
    code: Optional[int] = None
    try:
        code = _command(args, setup)
        return code
    finally:
        # What a watcher of the output of a background `run` or `judge` waits for, so it never depends on anything else.
        ended = {"run": RUN_ENDED, "judge": JUDGE_ENDED}.get(args.command)
        if ended:
            setup.out(f"{ended} (exit {code})" if code is not None else f"{ended} on an unexpected error")


def _command(args: argparse.Namespace, setup: Setup) -> int:
    try:
        if args.command == "list":
            return command_list(setup)
        if args.command == "precheck":
            return command_precheck(setup, args.memory_gb)
        if args.command == "stop":
            return command_stop(setup)
        if args.command == "judge":
            return command_judge(setup, args.run, judge_model=args.judge_model, allow_same=args.allow_same_model,
                                 timeout=args.timeout, baselines_file=args.baselines)
        if args.command == "record":
            return command_record(setup, args.run)
        return command_run(setup, args.config, only_plan=args.plan_only, memory_gb=args.memory_gb, timeout=args.timeout,
                           runs=args.runs, understand=not args.no_understand)
    except CannotRun as exc:
        for line in exc.lines:
            setup.out(line)
    except (control.ControlError, memory.InventoryError, ValueError) as exc:
        # ValueError: a change list that cannot be used, a budget that is not a number, an LM Studio URL with no usable port, a review ID that is refused.
        setup.out(f"error: {exc}")
    except KeyboardInterrupt:  # before or after the run itself, which handles Ctrl+C on its own
        setup.out("interrupted")
        return EXIT_STOPPED
    return EXIT_CANNOT_RUN


if __name__ == "__main__":
    sys.exit(main())
