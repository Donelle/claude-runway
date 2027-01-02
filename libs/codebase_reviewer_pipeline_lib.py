"""Runs each review's sessions in order, as many at once as asked, and combines each stage as it ends.

A REVIEW is one change reviewed once. Its stages (understanding, reasoning, verification, then classification) run in order,
each reviewer in a session of its own. The understand stage passes what it understood on as an understanding file, which the
reasoning and verifier sessions are given; a review goes on without it when the stage gives nothing. From reasoning on, what
one stage passes on is written to a findings file for the next. Reviews are
independent of one another, and run one after another in the order given: each goes through all its stages before the next
one starts, so a run that fails or is stopped leaves the earlier reviews whole. `codebase_reviewer_combine_lib` decides which
sessions can be used and merges them; the model driver of `codebase_reviewer_models_lib` decides which models are loaded.

A run with no reasoning stage starts each review from findings the caller SUPPLIES (`supplied`): they take the place of
what the stages before the first one would have passed on, and are written to that stage's findings file the same way.

HOW A CALLER USES IT:

    with ModelDriver(inventory, ..., stop=stop) as driver:
        outcome = run_pipeline(reviews, reviewers_doc, inventory.demand, driver, run_session, findings_dir, stop=stop)

`run_session(request, stop)` runs ONE session and returns the Pi driver's `RunResult` (used by its shape). The caller
binds what this module is not told: which change a review is of, the calling model, the time limits. So nothing here
knows about tests or the change list. The caller also closes the model driver, which unloads what it loaded.

WHAT IT HOLDS TO:
  * One thread, the caller's, calls the model driver. It is asked what is ready only while no session is running, since
    that may unload a model and load another. With one session at a time it is asked before every session. With more, a free
    slot is filled from the same answer until a model runs out of work in a stage or a session fails; the running ones then
    finish and it is asked again, so it can plan again.
  * A model that runs out of work in a stage is unloaded at once, while the other sessions go on, unless the next stage uses
    it.
  * No session starts after the stop signal. Running sessions are given the same signal.
  * No session is retried.
  * Each session's result is saved as soon as it ends, whatever became of it.
  * On an unexpected exception it sets the stop signal, waits for the running sessions and saves what each gave before
    the exception goes on, so no container is left running behind it.

SAVED FILES, under `<findings folder>/<review key>/`: `sessions/<stage>-<position>-<reviewer>.json` (what was asked for,
the whole result and the verdict on it; the result of a session that did not pass also holds Pi's events, see
`RunResult.events`) `sessions/<the same name>.requests.jsonl`
(the session's record of requests and replies, when it has one) `verifier-input.json` and `classifier-input.json` (each stage's input,
supplied findings included) and `understanding.json` (what the understand stage understood).

Standard library only, apart from the sibling libs.
"""

import copy
import dataclasses
import json
import re
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from codebase_reviewer_config_lib import ConfigError, validate_reviewers
from reviewer_files_lib import FindingsInput, findings_document
from runway_defaults import STAGE_UNDERSTAND, STAGE_REASONING, STAGE_VERIFIER, STAGE_CLASSIFIER

import codebase_reviewer_combine_lib as combining
import codebase_reviewer_memory_lib as memory
import codebase_reviewer_models_lib as models

# LM Studio runs this many requests at once for one model by default; more are queued.
QUEUE_FREE_SESSIONS = 4
_KEY_PART = re.compile(r"[A-Za-z0-9._-]+")
_NOT_IN_A_FILE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_NAME_CHARS = 60
RECORD_SUFFIX = ".requests.jsonl"  # the session's record of requests and replies, beside its `.json` file


class PipelineError(Exception):
    """The pipeline cannot go on for a reason that is a fault in how it is used or in the plan, not in a review."""


@dataclass(frozen=True)
class Review:
    """One review. `key` names its folder under the findings folder (`change-02/run-1`); `review_id` is what each of its
    sessions records, and what each results file must carry ("" for none)."""

    key: str
    review_id: str = ""


@dataclass(frozen=True)
class SessionRequest:
    """One reviewer's session: everything the runner needs that the pipeline decides."""

    review: Review
    stage: str  # the review type: "understand", "reasoning", "verifier" or "classifier"
    reviewer: str
    model: str  # the reviewer's model
    position: int  # 1-based, in the stage's order
    reviewers: dict  # this session's reviewers file: the one entry, and the rubric
    findings_file: Optional[Path]  # None for an understand or a reasoning session
    understanding_file: Optional[Path] = None  # for a reasoning or verifier session, when the understand stage gave one


SessionRunner = Callable[[SessionRequest, threading.Event], object]
# `reader_for(review)` gives `read_file(path)`: a changed file's text as that review sees it, or None.
ReaderFactory = Callable[[Review], Callable[[str], Optional[str]]]
# `supplied(review)` gives the `reviewer_files_lib.FindingsInput` a review with no reasoning stage starts from: the
# findings and, when the first stage is the classifier, what verification made of each (`statuses`).
SuppliedFactory = Callable[[Review], FindingsInput]


@dataclass(frozen=True)
class ReviewResult:
    """What one review came to. `findings` are the reasoning stage's, merged, or the supplied ones in a run with no
    reasoning stage. `verification` holds the review tool's `Verified` items. With reasoning and classifier stages and no
    verifier stage they are all unchecked, and there are none when nothing was left to classify. `classification` holds
    its `Classified` items. Either is None when nothing produced it, which includes a stage skipped as nothing to check
    (the stage's outcome tells that from a failure) and, for `verification`, a run that starts at the classifier."""

    review: Review
    stages: tuple  # a StageResult for every stage of the run, in order
    findings: tuple = ()
    verification: Optional[tuple] = None
    ungrounded: tuple = ()
    classification: Optional[tuple] = None
    understanding: Optional[dict] = None  # the understand stage's section of its results file; None when it gave none

    def stage(self, name: str) -> Optional[combining.StageResult]:
        return next((result for result in self.stages if result.stage == name), None)

    @property
    def complete(self) -> bool:
        return all(result.complete for result in self.stages)


@dataclass(frozen=True)
class PipelineOutcome:
    reviews: tuple  # a ReviewResult for each review, in the order given
    stopped: bool = False
    error: str = ""  # why the run ended early, when it was not a stop
    unsaved: tuple = ()  # (review key, stage, reviewer) of each session that ran and whose file could not be saved

    @property
    def status(self) -> str:
        """`complete`, `incomplete` or `stopped`."""
        if self.stopped:
            return "stopped"
        return "complete" if not self.error and all(review.complete for review in self.reviews) else "incomplete"


def run_pipeline(reviews: Sequence[Review], reviewers_doc: dict, demand, driver, run_session: SessionRunner,
                 findings_dir: Path, *, max_running: int = 1, stop: Optional[threading.Event] = None,
                 on_event: Optional[Callable[[str], None]] = None,
                 reader_for: Optional[ReaderFactory] = None,
                 supplied: Optional[SuppliedFactory] = None) -> PipelineOutcome:
    """Runs every review through the stages of `demand` and returns what each came to.

    `reviewers_doc` is a reviewers file's content as written (`rubric` and `reviewers`; a `promptFile` in it is an
    absolute path) and `demand` is what `codebase_reviewer_memory_lib.demand_from_config` made of it, which is also the model
    driver's. A demand that has a reviewer of one of its stages missing, added or out of order is refused. One that
    leaves out a whole stage is not: that is how stages are selected, so the caller must mean it. `on_event` is called with one line per event, only from this thread. `reader_for` is needed for a run with
    reasoning and classifier stages and no verifier stage, where the findings are grounded here. `supplied` is needed for
    a run with no reasoning stage, and refused for one with it; it is asked once for each review, before anything runs.

    Raises ValueError for arguments that cannot work (nothing has run then), the model driver's DriverError when it fails
    before the first session, and PipelineError when the model driver offers nothing that can run. A stop, and a DriverError
    later in the run, are reported in the outcome with what was done by then.
    The model driver is the caller's to close."""
    pipeline = _Pipeline(reviews, reviewers_doc, demand, driver, run_session, Path(findings_dir), max_running,
                         stop or threading.Event(), on_event or (lambda message: None), reader_for, supplied)
    return pipeline.run()


def _safe_key(key: str) -> bool:
    parts = key.split("/")
    return all(_KEY_PART.fullmatch(part) and part not in (".", "..") for part in parts)


@dataclass
class _Entry:
    """One reviewer of one stage, as the config has it."""

    position: int
    name: str
    model: str
    session_file: dict


class _ReviewState:
    """One review part of the way through its stages."""

    def __init__(self, review: Review, entries: Sequence[_Entry]):
        self.review = review
        self.index = 0  # the stage it is on; the number of stages when it is over
        self.pending: list = list(entries)
        self.verdicts: dict = {}  # position -> SessionVerdict, for the current stage
        self.size = len(entries)
        self.input_file: Optional[Path] = None
        self.understanding: Optional[dict] = None
        self.understanding_file: Optional[Path] = None
        self.results: dict = {}  # stage index -> StageResult
        self.findings: tuple = ()
        self.verification: Optional[tuple] = None
        self.ungrounded: tuple = ()
        self.classification: Optional[tuple] = None
        self.given: tuple = ()  # what the classifiers were given, and
        self.statuses: tuple = ()  # what verification made of each


class _Pipeline:
    def __init__(self, reviews, reviewers_doc, demand, driver, run_session, findings_dir, max_running, stop, tell,
                 reader_for, supplied=None):
        self.reviews = list(reviews)
        self.driver = driver
        self.run_session = run_session
        self.folder = findings_dir
        self.max_running = max_running
        self.stop = stop
        self.tell = tell
        self.reader_for = reader_for
        self.supplied = supplied
        self.stages = [stage.role for stage in demand.stages]
        self.error = ""
        self.unsaved: list = []
        self._check_arguments()
        try:
            config = validate_reviewers(copy.deepcopy(reviewers_doc), path="the run's reviewers")
        except ConfigError as exc:
            raise ValueError(str(exc)) from exc
        self.rubric = config.rubric
        self.file_order = [reviewer.name for reviewer in config.reviewers]
        self.entries = self._entries(reviewers_doc, config, demand)
        self.states = [_ReviewState(review, self.entries[0]) for review in self.reviews]
        if supplied is not None:
            self._take_supplied(supplied)

    # -- before anything runs ------------------------------------------------------

    def _check_arguments(self) -> None:
        if not self.reviews:
            raise ValueError("there is no review to run")
        seen: set = set()
        for review in self.reviews:
            if not _safe_key(review.key):
                raise ValueError(f"review key {review.key!r} cannot name a folder: use letters, digits, '.', '_' and '-', "
                                 "in parts separated by '/'")
            if review.key.lower() in seen:  # one folder on a file system that ignores case
                raise ValueError(f"two reviews have the key {review.key!r}")
            seen.add(review.key.lower())
        if self.max_running < 1:
            raise ValueError("max_running must be 1 or more")
        if not self.stages:
            raise ValueError("there is no stage to run")
        reasoning = STAGE_REASONING in self.stages
        if STAGE_UNDERSTAND in self.stages and not reasoning:
            raise ValueError("the understand stage needs the reasoning stage: a run without it starts from supplied findings")
        if not reasoning and self.supplied is None:
            raise ValueError("a run with no reasoning stage needs supplied: the findings each review starts from")
        if reasoning and self.supplied is not None:
            raise ValueError("a run with a reasoning stage takes no supplied findings: its findings are the ones that "
                             "stage raises")
        if reasoning and STAGE_CLASSIFIER in self.stages and STAGE_VERIFIER not in self.stages and self.reader_for is None:
            raise ValueError("a run with a classifier and no verifier stage needs reader_for: the findings are grounded "
                             "before they are classified, as the review tool does")

    def _take_supplied(self, supplied: SuppliedFactory) -> None:
        """Puts each review where the stages before its first one would have left it."""
        for state in self.states:
            start = supplied(state.review)
            findings = tuple(start.findings)
            if not findings:  # or a run that checked nothing would read as complete
                raise ValueError(f"review {state.review.key!r} was supplied no findings")
            if self.stages[0] == STAGE_CLASSIFIER:
                statuses = tuple(start.statuses)
                if len(statuses) != len(findings):
                    raise ValueError(f"review {state.review.key!r} was supplied {len(findings)} finding(s) and "
                                     f"{len(statuses)} status(es): a classifier needs one for each")
                state.given, state.statuses = findings, statuses
            state.findings = findings

    def _write_supplied(self) -> None:
        """The first stage's findings file of each review, as a stage before it would have written it."""
        first = self.stages[0]
        for state in self.states:
            path = self.folder / state.review.key / f"{first}-input.json"
            statuses = state.statuses if first == STAGE_CLASSIFIER else None
            if not self._write(path, findings_document(state.findings, statuses)):
                return  # the run is ending: nothing is started
            state.input_file = path

    def _entries(self, doc: dict, config, demand) -> list:
        """For each stage, its reviewers in the review tool's own order (`demand.stages`), each with the reviewers file its
        session gets."""
        # Compared both ways: a reviewer the demand left out would never run, and its review would still read as complete.
        roles = tuple(stage.role for stage in demand.stages)
        expected = memory.demand_from_config(config, demand.caller, roles).stages
        if expected != demand.stages:
            def listed(found) -> str:
                return "; ".join(
                    f"{stage.role}: " + ", ".join(f"{name!r} on {model!r}" for name, model in stage.reviewers)
                    for stage in found)

            raise ValueError(f"the demand was not made from this reviewers file: for its stages the file gives "
                             f"[{listed(expected)}] and the demand has [{listed(demand.stages)}]")
        # The validated reviewers are in the file's order, one for each entry of it.
        written = {reviewer.name: raw for reviewer, raw in zip(config.reviewers, doc["reviewers"], strict=True)}
        stages = []
        for stage in demand.stages:
            entries = []
            for position, (name, model) in enumerate(stage.reviewers, start=1):
                # The containers neither load nor unload: the model driver does, so the review tool only checks.
                entry = {**copy.deepcopy(written[name]), "loadOnDemand": False}
                # Only a classifier session is given the rubric: it is what findings are classified against, and a reasoning or
                # verifier session must not be steered by it. The review tool accepts an empty rubric until a classifier is
                # active.
                rubric = copy.deepcopy(doc.get("rubric", [])) if stage.role == STAGE_CLASSIFIER else []
                session_file = {"rubric": rubric, "reviewers": [entry]}
                if "stuckCheck" in doc:  # read by the session's relay
                    session_file["stuckCheck"] = copy.deepcopy(doc["stuckCheck"])
                entries.append(_Entry(position, name, model, session_file))
            stages.append(entries)
        return stages

    # -- the run ---------------------------------------------------------------------

    def run(self) -> PipelineOutcome:
        if self.max_running > QUEUE_FREE_SESSIONS:
            self.tell(f"warning: {self.max_running} sessions at once is more than {QUEUE_FREE_SESSIONS}: LM Studio queues "
                      "the extra requests, queue time counts against each session's time limit, and the memory estimates "
                      "do not show what concurrency costs")
        if self.supplied is not None:
            self._write_supplied()
        stopped = False
        ran = False  # whether any session has started
        with ThreadPoolExecutor(max_workers=self.max_running) as pool:
            try:
                while self._unfinished() and not self.error:
                    if self.stop.is_set():
                        stopped = True
                        break
                    try:
                        ready = self.driver.next_ready(self._remaining())
                    except models.Stopped:
                        stopped = True
                        break
                    except models.DriverError as exc:
                        if not ran:
                            raise
                        self._end_early(str(exc))
                        break
                    failed = self._fail_unavailable(ready.unavailable)
                    started = self._run_batch(pool, ready)
                    ran = ran or started
                    if not failed and not started and self._unfinished() and not self.error and not self.stop.is_set():
                        raise PipelineError("the model driver made nothing ready that can run")
            except BaseException:
                self.stop.set()  # before the pool waits for the running sessions, so their containers are removed
                raise
        return self._outcome(stopped=stopped or (self.stop.is_set() and bool(self._unfinished())))

    def _unfinished(self) -> list:
        return [state for state in self.states if state.index < len(self.stages)]

    def _active(self) -> Optional[_ReviewState]:
        """The review being run: the first, in the order given, that is not over."""
        return next(iter(self._unfinished()), None)

    def _remaining(self) -> list:
        """For each stage, the models that the review being run still has unfinished work for: what the model driver plans
        from. The reviews after it are not counted: they start when it is over."""
        remaining: list = [set() for _ in self.stages]
        for state in self._unfinished()[:1]:
            for entry in self.entries[state.index]:
                if entry.position not in state.verdicts:
                    remaining[state.index].add(entry.model)
            for later in range(state.index + 1, len(self.stages)):
                remaining[later].update(entry.model for entry in self.entries[later])
        return remaining

    def _fail_unavailable(self, unavailable: dict) -> bool:
        """Fails every waiting reviewer whose model cannot be had, in this stage and in any stage a review then moves on to.
        True when it failed one."""
        failed = False
        again = True
        while again:
            again = False
            for state in self._unfinished():
                entry = next((item for item in state.pending if item.model in unavailable), None)
                if entry is None:
                    continue
                state.pending.remove(entry)
                reason = f"its model {entry.model!r} cannot be used: {unavailable[entry.model]}"
                self._record(state, entry, combining.SessionVerdict(entry.name, combining.FAILED, reason))
                failed = again = True
        return failed

    def _runnable(self, ready) -> list:
        """The waiting sessions of the review being run whose model is ready, in the order to start them."""
        state = self._active()
        if state is None:
            return []
        usable = set(ready.models) - set(ready.unavailable)
        return [(state, entry) for entry in sorted(state.pending, key=lambda item: item.position) if entry.model in usable]

    def _run_batch(self, pool: ThreadPoolExecutor, ready) -> bool:
        """Runs sessions on one answer of the model driver and returns when none is running. True when it started one."""
        futures: dict = {}  # future -> (the order started, state, entry, request)
        started = 0
        replan = False

        def fill() -> None:
            nonlocal started
            for state, entry in self._runnable(ready):
                if len(futures) >= self.max_running or self.stop.is_set() or self.error:
                    return
                request = self._request(state, entry)
                state.pending.remove(entry)
                self.tell(f"{state.review.key}: {request.stage} {entry.name!r} started")
                futures[pool.submit(self._call, request)] = (started, state, entry, request)
                started += 1

        try:
            fill()
            while futures:
                done, _waiting = wait(futures, return_when=FIRST_COMPLETED)
                for future in sorted(done, key=lambda item: futures[item][0]):
                    # Raises what a runner raised that is not an Exception, while the session is still listed to be saved.
                    answer = future.result()
                    _order, state, entry, request = futures.pop(future)
                    before = self._remaining()
                    verdict = self._ended(state, entry, request, *answer)
                    left = any(was - now for was, now in zip(before, self._remaining(), strict=True))
                    replan = replan or left or verdict.status == combining.FAILED
                # With nothing running the model driver is asked again before anything else starts.
                if futures and not replan:
                    fill()
                elif futures and not self.stop.is_set() and not self.error:
                    self._unload_finished()
        except BaseException:
            self.stop.set()
            self._save_abandoned(futures)
            raise
        return started > 0

    def _unload_finished(self) -> None:
        """Frees the models that have no work left in the stage while other sessions run. An error ends the run early, once
        those are done."""
        try:
            self.driver.unload_finished(self._remaining())
        except models.DriverError as exc:
            self._end_early(str(exc))

    def _save_abandoned(self, futures: dict) -> None:
        """On the way out of an unexpected exception: waits for the sessions that were running and saves what each gave. None
        of it is combined. A second interrupt during a wait goes through."""
        for future, (_order, state, entry, request) in sorted(futures.items(), key=lambda item: item[1][0]):
            wait([future])  # outside the `try`: an interrupt of this wait is not something the session raised
            try:
                ran, result, error = future.result()
            except BaseException as exc:  # what the runner raised that is not an Exception
                ran, result, error = True, None, f"{type(exc).__name__}: {exc}"
            if not ran:
                continue
            try:
                self._save_session(request, result, error, self._judge(state, entry, request, result, error))
            except Exception as exc:  # the exception already on its way out must not be replaced by one from here
                print(f"warning: could not save a session's result ({type(exc).__name__}: {exc})", file=sys.stderr)

    def _request(self, state: _ReviewState, entry: _Entry) -> SessionRequest:
        return SessionRequest(
            review=state.review, stage=self.stages[state.index], reviewer=entry.name, model=entry.model,
            position=entry.position, reviewers=copy.deepcopy(entry.session_file), findings_file=state.input_file,
            understanding_file=(state.understanding_file if self.stages[state.index] in (STAGE_REASONING, STAGE_VERIFIER) else None))

    def _call(self, request: SessionRequest) -> tuple:
        """In a worker thread: `(started, result, error)`."""
        if self.stop.is_set():  # asked for between the start being decided and now
            return False, None, None
        try:
            return True, self.run_session(request, self.stop), None
        except Exception as exc:  # whatever stops one session fails its reviewer, not the run
            return True, None, f"{type(exc).__name__}: {exc}"

    def _ended(self, state: _ReviewState, entry: _Entry, request: SessionRequest, ran: bool, result: object,
               error: Optional[str]) -> combining.SessionVerdict:
        if not ran:
            verdict = combining.SessionVerdict(entry.name, combining.STOPPED, "the run was stopped before it started")
        else:
            verdict = self._judge(state, entry, request, result, error)
            self._save_session(request, result, error, verdict)
        self._record(state, entry, verdict)
        return verdict

    def _judge(self, state: _ReviewState, entry: _Entry, request: SessionRequest, result: object,
               error: Optional[str]) -> combining.SessionVerdict:
        classifying = request.stage == STAGE_CLASSIFIER
        return combining.judge_session(
            request.stage, entry.name, request.review.review_id, result, error=error, stop_asked=self.stop.is_set(),
            given=state.given if classifying else None,
            rubric=[item.name for item in self.rubric] if classifying else None)

    def _record(self, state: _ReviewState, entry: _Entry, verdict: combining.SessionVerdict) -> None:
        why = "" if verdict.status == combining.USABLE else f": {verdict.reason}"
        self.tell(f"{state.review.key}: {self.stages[state.index]} {entry.name!r} {verdict.status}{why}")
        state.verdicts[entry.position] = verdict
        if len(state.verdicts) == state.size:
            if any(item.status == combining.STOPPED for item in state.verdicts.values()):
                return  # a stage with a stopped session is not combined
            self._finish_stage(state)

    # -- one stage has ended -------------------------------------------------------

    def _finish_stage(self, state: _ReviewState) -> None:
        """Combines the stage the review is on, then moves it to the next stage or ends it."""
        stage = self.stages[state.index]
        verdicts = tuple(state.verdicts[position] for position in sorted(state.verdicts))
        usable = [verdict for verdict in verdicts if verdict.status == combining.USABLE]
        problems, warnings = combining.stage_notes(verdicts)

        def result(outcome: str, error: str = "") -> combining.StageResult:
            return combining.StageResult(stage, outcome, verdicts, problems, warnings, error)

        outcome, error = combining.COMBINED, ""

        if stage == STAGE_UNDERSTAND:
            self._finish_understanding(state, result, usable)
            return
        if not usable:
            self._end_review(state, result(combining.NO_USABLE_REVIEWER), combining.DEPENDENCY_FAILED)
            return
        if stage == STAGE_REASONING:
            state.findings = tuple(combining.combine_reasoning(usable))
        elif stage == STAGE_VERIFIER:
            try:
                verified, ungrounded = combining.combine_verification(usable)
            except combining.VerifierMismatch as exc:
                # Their decisions cannot be matched up, so none is used; the findings go on unchecked, and the stage says why.
                outcome, error = combining.MISMATCH, str(exc)
                verified, ungrounded = combining.drop_verification(usable, "the verifiers' lists of grounded findings differ")
            state.verification, state.ungrounded = tuple(verified), tuple(ungrounded)
        else:
            state.classification = tuple(combining.combine_classification(state.given, state.statuses, usable, self.rubric))
        done = result(outcome, error)
        if state.index + 1 == len(self.stages):
            state.results[state.index] = done
            state.index += 1
            said = "combined" if outcome == combining.COMBINED else f"{outcome}, none of their decisions used"
            self.tell(f"{state.review.key}: {stage} {said}")
            return
        self._pass_on(state, done)

    def _finish_understanding(self, state: _ReviewState, result: Callable, usable: list) -> None:
        """Saves what was understood and moves the review on. With nothing usable it goes on all the same, as the review tool
        does: the later stages run without it, and the failed stage leaves the review incomplete."""
        done = result(combining.COMBINED if usable else combining.NO_USABLE_REVIEWER)
        if usable:
            # In the reviewers file's order, as the review tool merges them: the sessions are in the order their models are used.
            # The failed ones too: the tool's merge is told of them.
            ordered = sorted(state.verdicts.values(), key=lambda verdict: self.file_order.index(verdict.reviewer))
            state.understanding = combining.combine_understanding(ordered)
            path = self.folder / state.review.key / "understanding.json"
            if not self._write(path, state.understanding):
                state.results[state.index] = done
                state.index += 1
                state.verdicts = {}
                return  # the run is ending: the later stages are reported as not run
            state.understanding_file = path
        state.results[state.index] = done
        state.index += 1
        state.verdicts = {}
        following = self.stages[state.index]  # there is one: the understand stage needs the reasoning stage
        said = "combined, passed to" if usable else f"{done.outcome}, going on to"
        self.tell(f"{state.review.key}: understand {said} {following}")
        state.pending = list(self.entries[state.index])
        state.size = len(state.pending)

    def _pass_on(self, state: _ReviewState, done: combining.StageResult) -> None:
        """Writes what the next stage takes, or ends the review when there is nothing to take."""
        following = self.stages[state.index + 1]
        statuses = None
        if following == STAGE_VERIFIER:
            findings: tuple = state.findings
        else:
            if done.stage == STAGE_REASONING:  # no verifier stage: ground here, as the review tool does
                verified, ungrounded = [], []
                if state.findings:
                    assert self.reader_for is not None  # checked before anything ran
                    verified, ungrounded = combining.ground_unverified(state.findings, self.reader_for(state.review))
                state.verification, state.ungrounded = tuple(verified), tuple(ungrounded)
            given, found = combining.classification_inputs(state.verification or ())
            state.given, state.statuses = tuple(given), tuple(found)
            findings, statuses = state.given, state.statuses
        if not findings:
            self._end_review(state, done, combining.NOTHING_TO_CHECK)
            return
        path = self.folder / state.review.key / f"{following}-input.json"
        saved = self._write(path, findings_document(findings, statuses))
        state.results[state.index] = done
        state.index += 1
        state.verdicts = {}  # the ended stage's, which must not be reported as the next one's
        if not saved:
            return  # the run is ending: the later stages are reported as not run
        said = "combined" if done.outcome == combining.COMBINED else f"{done.outcome}, none of their decisions used"
        self.tell(f"{state.review.key}: {done.stage} {said}, {len(findings)} finding(s) passed to {following}")
        state.input_file = path
        state.pending = list(self.entries[state.index])
        state.size = len(state.pending)

    def _end_review(self, state: _ReviewState, last: combining.StageResult, rest: str) -> None:
        """Ends a review early: `last` is the stage that ended it, and every later stage is skipped as `rest`."""
        state.results[state.index] = last
        for later in range(state.index + 1, len(self.stages)):
            state.results[later] = combining.StageResult(self.stages[later], rest)
            self.tell(f"{state.review.key}: {self.stages[later]} skipped ({rest})")
        state.index = len(self.stages)
        state.pending = []
        state.verdicts = {}

    def _end_early(self, error: str) -> None:
        if not self.error:
            self.error = error
            self.tell(f"the run cannot go on: {error}")

    # -- saving ------------------------------------------------------------------

    def _write(self, path: Path, data: object) -> bool:
        """Saves `data` as JSON. When it cannot, the run ends early: a stage must not run on findings that were not saved,
        and a result that is lost must be said."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2, default=repr) + "\n", encoding="utf-8")
        except (OSError, ValueError) as exc:
            self._end_early(f"cannot save {path} ({exc})")
            return False
        return True

    def _write_text(self, path: Path, text: str) -> None:
        """Saves a session's record. Losing it is said and no more: no stage reads it."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        except (OSError, ValueError) as exc:
            self.tell(f"warning: cannot save {path} ({exc})")

    def _save_session(self, request: SessionRequest, result: object, error: Optional[str],
                      verdict: combining.SessionVerdict) -> None:
        name = _NOT_IN_A_FILE_NAME.sub("-", request.reviewer)[:_MAX_NAME_CHARS]
        path = self.folder / request.review.key / "sessions" / f"{request.stage}-{request.position:02d}-{name}.json"
        saved = result
        if dataclasses.is_dataclass(result) and not isinstance(result, type):
            saved = dataclasses.asdict(result)
            if verdict.status == combining.USABLE:
                saved.pop("events", None)  # Pi's events are kept to explain a session that did not pass, not for one that did
            record = saved.pop("record", None)  # every prompt and reply: a file of its own beside the session's
            if record is not None:
                self._write_text(path.with_suffix(RECORD_SUFFIX), record)
        written = self._write(path, {
            "request": {
                "review": request.review.key, "review_id": request.review.review_id, "stage": request.stage,
                "reviewer": request.reviewer, "model": request.model, "position": request.position,
                "reviewers": request.reviewers,
                "findings_file": None if request.findings_file is None else str(request.findings_file),
                "understanding_file": None if request.understanding_file is None else str(request.understanding_file),
            },
            "result": saved,
            "error": error,
            "verdict": {"status": verdict.status, "reason": verdict.reason},
        })
        if not written:
            self.unsaved.append((request.review.key, request.stage, request.reviewer))

    # -- the outcome ---------------------------------------------------------------

    def _outcome(self, *, stopped: bool) -> PipelineOutcome:
        reviews = []
        for state in self.states:
            stages = []
            for index, stage in enumerate(self.stages):
                result = state.results.get(index)
                if result is None:
                    verdicts: tuple = ()
                    if index == state.index:
                        verdicts = tuple(state.verdicts[position] for position in sorted(state.verdicts))
                    problems, warnings = combining.stage_notes(verdicts)
                    result = combining.StageResult(stage, combining.NOT_RUN, verdicts, problems, warnings)
                stages.append(result)
            reviews.append(ReviewResult(
                state.review, tuple(stages), state.findings, state.verification, state.ungrounded, state.classification,
                state.understanding))
        return PipelineOutcome(tuple(reviews), stopped=stopped, error=self.error, unsaved=tuple(self.unsaved))
