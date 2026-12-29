"""
The orchestrator of the `codebase-reviewer` server: a review as steps over one run's state, with a policy choosing
the next step and a loop that enforces what no policy may break.

Why it exists. Before this module the pipeline was fixed code: `run_classified_review` called `run_verified_review`,
which called `run_reasoning_review`, so nothing chose the next step at run time. Splitting the stages out as steps that
read and update one `RunState` lets a policy (rules in code first, a local model later) pick the next action, while the
loop, not the policy, keeps the invariants. With nothing supplied (below) this module changes no behaviour: `RulesPolicy`
reproduces today's order for each review type, and every step calls the same stage functions the `run_*` wrappers call.

What is here:

  * `RunState`: one per `review` call, in memory only (nothing carries across calls). Holds the inputs (config,
    loader, clients, the PINNED head commit, the diff, the recorder) and what each step produced.
  * The steps `understand`, `reason`, `ground`, `verify`, `classify` and `finish`: each `(state, action) -> None`. `understand`
    (`reviewer_understand_lib`, one reviewer or two) comes first in every review type and is skipped when no understand reviewer is active, so a
    configuration without one runs as it always did.
  * `Policy.next_action(state) -> Action`, and `RulesPolicy(review_type)`.
  * `run_orchestrated(state, policy)`: asks the policy for an action, checks it, runs it, repeats; returns the
    formatted result.

Invariants the loop enforces (an action that breaks one is recorded and replaced by `finish`):

  * each step runs at most once, `understand` before `reason` (never after it: `reason` would already have run without it) and
    `reason` before the rest; `ground` only after `reason`; `verify` only after `ground`, and only
    on grounded findings; `classify` only after `verify`, and only on findings still standing (not rejected).
  * `targets`, when an action names them, must be findings the step could take. A strict subset is refused for now:
    what becomes of the findings left out is new behaviour, and belongs to a later change.
  * a step cap per run (`MAX_STEPS`); at the cap the run ends with a note in the result.
  * the run always finishes and the recorder always closes, also when a step raises (the exception propagates
    unchanged after the close, so the `review` tool's `Error:` text is the same as before).

A run can also start from findings the caller supplied (a findings file, `libs/reviewer_files_lib.py`) instead of from the reasoning
stage: `supply_findings` fills the state in as if the steps before the requested stage had run and lists them in `RunState.supplied`.
The rules policy then skips them, and the loop counts them as done where a step needs one before it, so `verifier` runs only
`ground` and `verify`, and `classifier` only `classify`. `results_of` turns a finished run into the structured results the server
saves when it is asked to.

With a `stuckCheck` in the reviewers file, the checking model is loaded before the first step and kept beside whatever the
steps load, and every reply of a reviewer is watched while it is written (`reviewer_stuck_lib`).

Standard library only, apart from the sibling libs. The model clients are passed in, so tests run with stubs.
"""

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Sequence, override

from classifier_reviewer_lib import (
    ClassificationReview,
    ClassifiedReview,
    ProbabilityFn,
    classify_findings,
    format_classified_review,
)
from codebase_reviewer_config_lib import (
    UNDERSTAND_ROLE, ConfigError, ReviewersConfig, reasoning_support_warnings, tool_support_problems,
)
from lmstudio_model_loader_lib import ModelLoader, ModelLoadError
from reasoning_reviewer_lib import (
    ChangeContext,
    CompleteFn,
    Finding,
    ReasoningReview,
    ReviewError,
    context_tokens_for,
    format_review,
    old_code_for,
    old_code_index,
    run_reasoning_review,
)
import openai_lib
import verifier_reviewer_lib
from reviewer_db_lib import NULL_RECORDER
from reviewer_files_lib import (
    RESULTS_VERSION,
    FindingsInput,
    classifier_section,
    reasoning_section,
    supplied_reasoning,
    understanding_section,
    verifier_section,
)
from reviewer_stuck_lib import StuckChecker
from reviewer_tools_lib import ToolExecutor
from reviewer_understand_lib import (
    UnderstandingReview,
    evidence_for,
    format_differences,
    reason_context,
    source_texts,
    stage_header,
    understand_only_text,
    understand_step,
)
from runway_defaults import STAGE_UNDERSTAND, STAGE_REASONING, STAGE_VERIFIER, STAGE_CLASSIFIER
from verifier_reviewer_lib import (
    UNCHECKED,
    VerificationReview,
    Verified,
    VerifiedReview,
    caching_reader,
    format_verified_review,
    ground_step,
    preflight_models,
    standing,
    verify_step,
)

# The most steps (not counting `finish`) one run may take. The rules policies use at most five (the classifier type, with `understand`); the cap is the guard for
# the policies that come later, which can choose to repeat a step.
MAX_STEPS = 8

UNDERSTAND = "understand"
REASON = "reason"
GROUND = "ground"
VERIFY = "verify"
CLASSIFY = "classify"
FINISH = "finish"
STEPS = (UNDERSTAND, REASON, GROUND, VERIFY, CLASSIFY)

# The most characters of the understand stage's evidence one finding's verifier message asks for; the verifier cuts it to its own room.
EVIDENCE_CHARS = 4000

# The stage a refused action or a hit cap is noted under in the run's record.
NOTE_STAGE = "orchestrator"


@dataclass(frozen=True)
class Action:
    """One thing a policy asks for: a step (or `finish`), and optionally the findings it should work on.
    `targets=None` means every finding the step is allowed to take."""

    name: str
    targets: Optional[tuple] = None


class Policy(Protocol):
    """Chooses the next action from the run's state. A policy may also have a `preflight_roles` attribute: the roles
    (in the order to check them) whose already-loaded models are checked before the first step, so a model that is
    not loaded is reported at once and not after minutes of reasoning."""

    def next_action(self, state: "RunState") -> Action: ...


@dataclass
class RunState:
    """Everything one review run knows. Inputs are set when the run is built; the rest is filled in by the steps."""

    config: ReviewersConfig
    loader: ModelLoader
    client: object
    repo_root: "str | Path"
    # The commit the whole run reads: the diff was cut from it and every later read of a cited file sees the same code.
    head: str
    diff: str
    max_reviewers: int
    # The commit the change was cut from (the merge base of the range): what `version: before` reads. None when a run has none,
    # and the tools then say there is no earlier version.
    base: Optional[str] = None
    chunk_chars: Optional[int] = None
    lessons: Sequence[str] = ()
    # What is known about the change besides its diff (its commit messages, and the caller's context file). The reasoning stage
    # shows it to a model, the understand stage its description, issue and commit messages, and the verifiers only the sentences
    # an understanding quotes from those texts.
    context: Optional[ChangeContext] = None
    probability_client: Optional[object] = None
    recorder: Any = NULL_RECORDER
    # Test seams, the same ones the `run_*` functions have: a stub model call, a stub probability call, a stub file reader.
    complete: Optional[CompleteFn] = None
    probability: Optional[ProbabilityFn] = None
    read_file: Optional[Callable[[str], Optional[str]]] = None
    # The tool executor reviewers with `tools` run their tool calls through. Built once, on first use, from `repo_root` and
    # `head` and only when an active reviewer has `tools`, so a run with none never starts one; a test may set it to a stub.
    executor: object = None
    # The steps whose result the caller supplied instead of running them (a findings file; `supply_findings` sets it with what
    # those steps would have produced). The rules policy skips them, `refusal` counts them as done where a step needs one before it,
    # and they are never in `done`, which lists only the steps that really ran.
    supplied: tuple = ()

    # What the steps produce.
    understanding: Optional[UnderstandingReview] = None
    reasoning: Optional[ReasoningReview] = None
    findings: list = field(default_factory=list)
    read: Optional[Callable[[str], Optional[str]]] = None
    grounded: Optional[list] = None
    ungrounded: list = field(default_factory=list)
    verification: Optional[VerificationReview] = None
    classification: Optional[ClassificationReview] = None
    # Steps run so far, in order; and what the loop itself had to say (a refused action, the cap), shown as warnings.
    done: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    result: Optional[str] = None


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


def _executor(state: RunState, role: str) -> object:
    """The run's tool executor when an active `role` reviewer has `tools`, else None (and none is built)."""
    if state.executor is None and any(r.tools for r in state.config.active_reviewers(role)):
        state.executor = ToolExecutor(state.repo_root, state.head, state.base)
    return state.executor


def understand(state: RunState, action: Action) -> None:
    """The active understand reviewers answer what the change did (`understand_step`). A reviewer that fails does not stop the review:
    the stage comes back marked failed, and the result says so on its first line."""
    state.understanding = understand_step(
        state.config, state.loader, state.client, state.diff, state.max_reviewers,
        executor=_executor(state, UNDERSTAND_ROLE), context=state.context, complete=state.complete, recorder=state.recorder,
    )
    state.recorder.note(
        UNDERSTAND_ROLE,
        f"{state.understanding.difference_count} difference(s) in {len(state.understanding.groups)} group(s)"
        + (f"; failed: {', '.join(map(str, state.understanding.failed_groups))}" if state.understanding.failed_groups else "")
        + ("; the stage failed" if state.understanding.failed else ""),
        detail=tuple(state.understanding.problems),
    )


def _with_understanding(state: RunState, executor: object) -> Optional[ChangeContext]:
    """The run's context with what the understand stage found added for the reasoning reviewers, or the context itself (the same
    object, or None) when nothing was understood, so a run without the stage sends the requests it always did. The lines the stage
    cited are read through `executor`, the reasoning reviewers' own when they have tools."""
    if state.understanding is None:
        return state.context
    reader = executor or ToolExecutor(state.repo_root, state.head, state.base)
    differences, per_file = reason_context(state.understanding, reader)
    if not differences and not per_file:
        return state.context
    return replace(state.context or ChangeContext(), differences=differences, understood=per_file)


def reason(state: RunState, action: Action) -> None:
    """Every active reasoning reviewer over the diff (`run_reasoning_review`)."""
    executor = _executor(state, STAGE_REASONING)
    state.reasoning = run_reasoning_review(
        state.config, state.loader, state.client, state.diff, state.repo_root, state.max_reviewers,
        chunk_chars=state.chunk_chars, lessons=state.lessons, complete=state.complete, recorder=state.recorder,
        executor=executor, context=_with_understanding(state, executor),
    )
    state.findings = [finding for group in state.reasoning.groups for finding in group.findings]


def ground(state: RunState, action: Action) -> None:
    """Drops every finding whose quoted code is not in the file as it is at the pinned head or, for a file the change deleted, as it
    was at the pinned base. Needs no model."""
    # Looked up on the module at call time (not imported by name), the same way `run_verified_review` reaches it, so a
    # test that replaces `verifier_reviewer_lib.git_file_reader` reaches both paths.
    reader = state.read_file or verifier_reviewer_lib.change_file_reader(state.repo_root, state.head, state.diff, state.base)
    state.read = caching_reader(reader)
    state.grounded, state.ungrounded = ground_step(state.findings, state.read, state.recorder)


def verify(state: RunState, action: Action) -> None:
    """Every active verifier confirms or rejects each grounded finding."""
    assert state.grounded is not None and state.read is not None
    # What the change replaced or removed where a finding points, from the diff the run already has: shown to the verifiers as the
    # old version of the cited lines.
    index = old_code_index(state.diff)
    executor = _executor(state, STAGE_VERIFIER)
    understanding, sources = state.understanding, source_texts(state.context)
    # Only what the understand stage cited for the finding's group, read again from the repository: never its answers or its statuses.
    evidence: Optional[Callable[[Finding], str]] = None
    if understanding is not None and not understanding.failed:
        reader = executor or ToolExecutor(state.repo_root, state.head, state.base)

        def evidence_of(finding: Finding) -> str:
            return evidence_for(understanding, reader, sources, finding.file, EVIDENCE_CHARS)

        evidence = evidence_of
    state.verification = verify_step(
        state.config, state.loader, state.client, state.grounded, state.ungrounded, state.read, state.max_reviewers,
        complete=state.complete, recorder=state.recorder, executor=executor,
        old_code=lambda finding: old_code_for(index, finding.file, finding.line_start, finding.line_end), evidence=evidence,
    )


def classify(state: RunState, action: Action) -> None:
    """Every active classifier checks each finding the verifiers did not reject against the rubric."""
    assert state.verification is not None
    kept = standing(state.verification)
    state.classification = classify_findings(
        state.config, state.loader, state.client, [v.finding for v in kept], state.max_reviewers,
        statuses=[v.status for v in kept], probability=state.probability, probability_client=state.probability_client,
        recorder=state.recorder,
    )


def finish(state: RunState, action: Action) -> None:
    """Formats the result from whatever ran, and gives the run's record its counts, sizes and result text. What the loop
    had to say (`state.notes`) is added to the warnings of the last stage's result, so the caller sees it."""
    reasoning = state.reasoning
    if reasoning is None and state.understanding is not None and UNDERSTAND in state.done:
        _finish_understanding(state)
        return
    if reasoning is None:
        detail = f": {'; '.join(state.notes)}" if state.notes else ""
        raise ReviewError(f"the review ended before any stage ran{detail}")
    verification = state.verification
    classification = state.classification
    if verification is None and state.grounded is not None:
        # The run ended after `ground` and before `verify` (the step cap, or an action the loop refused). Grounding
        # already decided what stands: report ITS result, not the raw reasoning findings, which would hand back the
        # findings it dropped as ordinary ones and lose the line numbers it corrected. Every surviving finding is
        # unchecked, since no verifier was asked about it; `format_verified_review` says exactly that.
        verification = VerificationReview(
            verified=[Verified(f, UNCHECKED, note="the run ended before the verifiers were asked") for f in state.grounded],
            ungrounded=state.ungrounded,
        )
        # Kept on the state, so the structured results hold what grounding decided too.
        state.verification = verification
    # Warnings go on the last result that exists, where the formatter for that kind of review reads them.
    (classification or verification or reasoning).warnings.extend(state.notes)
    if verification is not None and classification is not None:
        text = format_classified_review(ClassifiedReview(verified=VerifiedReview(reasoning, verification), classification=classification))
    elif verification is not None:
        text = format_verified_review(VerifiedReview(reasoning=reasoning, verification=verification))
    else:
        text = format_review(reasoning)
    counts: dict = {"chunks": reasoning.chunks, "findings": reasoning.finding_count}
    if verification is not None:
        counts["confirmed"] = len(verification.confirmed)
    state.recorder.set_counts(**counts)
    understanding = state.understanding
    if understanding is not None:
        # Its failure comes first, before any count, like every other stage's: a caller reads the first line. What it found goes last.
        header = stage_header(understanding) if UNDERSTAND in state.done else None
        text = (header + "\n" if header else "") + text + "\n\n" + format_differences(understanding) + _understanding_problems(understanding)
    # The savings record compares the diff the local models read with what comes back. A run that started from supplied findings
    # never sent the diff to a model (it was cut only to name the files of the change), so it claims no saving.
    state.recorder.set_sizes(len(state.diff) if REASON in state.done else None, len(text))
    state.recorder.set_result_text(text)
    state.result = text


def _understanding_problems(review: UnderstandingReview) -> str:
    """What went wrong in the understand stage, as the end of a result lists it."""
    lines = []
    if review.problems:
        lines += ["", f"Understand stage problems ({len(review.problems)}):", *(f"- {p}" for p in review.problems)]
    if review.warnings:
        lines += ["", "Understand stage warnings:", *(f"- {w}" for w in review.warnings)]
    return "\n".join(lines)


def _finish_understanding(state: RunState) -> None:
    """The result of a review of type `understand`, which has no reasoning to report."""
    assert state.understanding is not None
    text = understand_only_text(state.understanding)
    if state.notes:
        text += "\n\nNotes:\n" + "\n".join(f"- {n}" for n in state.notes)
    state.recorder.set_counts(chunks=len(state.understanding.groups))
    state.recorder.set_sizes(len(state.diff), len(text))
    state.recorder.set_result_text(text)
    state.result = text


_STEP_FUNCTIONS: dict = {UNDERSTAND: understand, REASON: reason, GROUND: ground, VERIFY: verify, CLASSIFY: classify, FINISH: finish}


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

# The order each review type has always run in, and the roles whose resident models are checked up front (in this order:
# the classifier's check came before the verifier's, which came before the reasoning stage's own).
_RULES: dict = {
    STAGE_UNDERSTAND: ((UNDERSTAND,), ()),
    STAGE_REASONING: ((UNDERSTAND, REASON), ()),
    STAGE_VERIFIER: ((UNDERSTAND, REASON, GROUND, VERIFY), (STAGE_VERIFIER,)),
    STAGE_CLASSIFIER: ((UNDERSTAND, REASON, GROUND, VERIFY, CLASSIFY), (STAGE_CLASSIFIER, STAGE_VERIFIER)),
}


class RulesPolicy(Policy):
    """Today's order for a review type: `understand` is understand; `reasoning` is reason; `verifier` is reason, ground, verify;
    `classifier` is reason, ground, verify, classify; each of the last three with `understand` before it when an understand reviewer
    is active; each then `finish`. A step whose result the caller supplied (`RunState.supplied`) is skipped."""

    def __init__(self, review_type: str):
        if review_type not in _RULES:
            raise ValueError(f"unknown review type {review_type!r}; known types: {', '.join(_RULES)}")
        self.review_type = review_type
        self.plan, self.preflight_roles = _RULES[review_type]

    @override
    def next_action(self, state: RunState) -> Action:
        for name in self.plan:
            if name == UNDERSTAND and (
                REASON in state.supplied
                or (self.review_type != UNDERSTAND and not state.config.active_reviewers(UNDERSTAND_ROLE))
            ):
                # A run with no reasoning stage has nothing to give the answers to. With no understand reviewer the other types run as
                # they always did (a type of its own is refused by the step, which says so).
                continue
            if name not in state.done and name not in state.supplied:
                return Action(name)
        return Action(FINISH)


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


def _eligible(state: RunState, name: str) -> list:
    """The findings step `name` is allowed to take, given what has run."""
    if name == GROUND:
        return state.findings
    if name == VERIFY:
        return state.grounded or []
    if name == CLASSIFY:
        return [v.finding for v in standing(state.verification)] if state.verification is not None else []
    return []


# What a step needs to have run before it, and why that matters.
_NEEDS = {
    GROUND: (REASON, "there are no findings to ground before the reasoning stage has run"),
    VERIFY: (GROUND, "a finding must be grounded (its quoted code found in the file) before a verifier is asked about it"),
    CLASSIFY: (VERIFY, "only a finding still standing after verification is classified"),
}


def refusal(state: RunState, action: object) -> Optional[str]:
    """Why `action` is not allowed now, or None when it is. The loop's own check: a policy never needs to repeat it."""
    if not isinstance(action, Action):
        return f"the policy returned {action!r}, which is not an Action"
    name = action.name
    if name == FINISH:
        return None
    if name not in STEPS:
        return f"unknown action {name!r} (steps: {', '.join(STEPS)}, or {FINISH})"
    if name in state.done:
        return f"{name} already ran; each step runs at most once"
    if name in state.supplied:
        return f"{name} is not run: its result came with the findings the caller supplied"
    if name == UNDERSTAND and REASON in state.supplied:
        return "understand is not run: the reasoning stage did not run, so nothing would be given its answers"
    if name == UNDERSTAND and REASON in state.done:
        return "understand after reason is not allowed: reason has already run without what it answers"
    if name in _NEEDS:
        needed, why = _NEEDS[name]
        if needed not in state.done and needed not in state.supplied:
            return f"{name} before {needed} is not allowed: {why}"
    if action.targets is None:
        return None
    if name == REASON:
        return "reason takes no targets"
    eligible = _eligible(state, name)
    outside = [t for t in action.targets if t not in eligible]
    if outside:
        return f"{name} was given {len(outside)} target(s) that are not findings it may take now (not grounded, or not standing)"
    if len(action.targets) != len(eligible) or any(f not in action.targets for f in eligible):
        return f"{name} was given {len(action.targets)} of {len(eligible)} eligible finding(s); a subset is not supported yet"
    return None


# The steps that send tools, and the reviewer role each is run by. GROUND and CLASSIFY send none.
_TOOL_STEP_ROLES = {UNDERSTAND: UNDERSTAND_ROLE, REASON: STAGE_REASONING, VERIFY: STAGE_VERIFIER}


def _run_roles(state: RunState, policy: Optional[Policy] = None) -> Optional[tuple]:
    """The reviewer roles of the steps this run will ask a model to do: the policy's plan, less the steps the caller supplied.
    None, meaning every role, for a policy with no plan."""
    plan = getattr(policy, "plan", None)
    if plan is None:
        return None
    steps = {**_TOOL_STEP_ROLES, CLASSIFY: STAGE_CLASSIFIER}
    return tuple(
        steps[step] for step in plan
        # `understand` does not run when the reasoning stage was supplied (a run from a findings file).
        if step in steps and step not in state.supplied and not (step == UNDERSTAND and REASON in state.supplied)
    )


def _check_thinking_support(state: RunState, policy: Optional[Policy] = None) -> None:
    """Notes on the result each reviewer of this run whose model may not do what its thinking settings ask
    (`reasoning_support_warnings`). The run goes on."""
    state.notes.extend(reasoning_support_warnings(state.config, state.loader.reasoning_options, _run_roles(state, policy)))


def _check_tool_support(state: RunState, policy: Optional[Policy] = None) -> None:
    """Refuses the run when a reviewer that will run has `tools` and its model does not report `tool_use` in LM Studio, before any
    model is loaded: such a reviewer cannot call tools, and running it without them would be a different review than the file asks
    for. Only the reviewers of the steps this run will do are looked at (the policy's plan, less the steps the caller supplied): a
    review that starts from supplied findings is not refused over a reasoner it never calls. A policy with no plan is checked
    for every role. A model LM Studio does not list cannot be checked, and is a note on the result. Nothing is asked of LM Studio
    when none of those reviewers has `tools`."""
    plan = getattr(policy, "plan", None)
    roles = None if plan is None else tuple(
        _TOOL_STEP_ROLES[step] for step in plan
        # `understand` does not run when the reasoning stage was supplied (a run from a findings file), so it cannot refuse the run.
        if step in _TOOL_STEP_ROLES and step not in state.supplied and not (step == UNDERSTAND and REASON in state.supplied)
    )
    if not any(reviewer.tools and (roles is None or any(role in reviewer.roles for role in roles)) for reviewer in state.config.active_reviewers()):
        return
    errors, warnings = tool_support_problems(state.config, state.loader.model_details, roles)
    for warning in warnings:
        state.notes.append(warning)
    if errors:
        raise ConfigError("\n".join(errors), errors)


def _start_stuck_check(state: RunState, policy: Optional[Policy] = None) -> Optional[StuckChecker]:
    """Loads the checking model and makes every reply of this run's reviewers watched. None, and nothing changed, without a
    `stuckCheck` or for a run that asks no reviewer for a reply. A checking model that must already be loaded and is not
    refuses the run, like a reviewer's; one that cannot be loaded leaves the run unchecked, with a note saying so."""
    check = state.config.stuck_check
    roles = _run_roles(state, policy)
    watched = [role for role in _TOOL_STEP_ROLES.values() if roles is None or role in roles]
    if check is None or not any(state.config.active_reviewers(role) for role in watched):
        return None
    checker = check.checker
    try:
        state.loader.acquire(checker.model, load_on_demand=checker.load_on_demand, context_length=checker.context_length)
    except ModelLoadError as exc:
        if not checker.load_on_demand:
            raise
        state.notes.append(f"the stuck check did not run, so no reply was watched: {exc}")
        return None
    state.loader.keep(checker.model)
    try:
        started = StuckChecker(
            check, state.client, context_tokens_for(checker, state.loader),
            complete=state.complete, workers=state.max_reviewers,
        )
    except BaseException:
        state.loader.let_go(checker.model)
        raise
    state.complete = started.watching(state.complete or openai_lib.complete)
    return started


def _end_stuck_check(state: RunState, checker: StuckChecker) -> None:
    checker.close()
    # Read before the model is unloaded, which ends a check still running: that one is not a check that went unanswered.
    note = checker.unanswered_note()
    if note:
        state.notes.append(note)
    try:
        state.loader.let_go(checker.check.checker.model)
    except ModelLoadError as exc:
        state.notes.append(str(exc))


def _drive(state: RunState, policy: Policy, max_steps: int) -> str:
    _check_tool_support(state, policy)
    _check_thinking_support(state, policy)
    if UNDERSTAND in state.supplied and state.understanding is not None:
        state.notes.append("the understanding was read from a file, and the understand stage did not run")
    if REASON in state.supplied and state.context is not None and state.context.supplied:
        # The verifiers are still sent the sentences a saved understanding quoted from the file, under the same conditions as
        # `verify` builds their evidence: saying it was shown to no model would then be false.
        understanding = state.understanding
        quoted = (
            VERIFY not in state.supplied and bool(state.config.active_reviewers(STAGE_VERIFIER))
            and understanding is not None and not understanding.failed
        )
        shown = "not shown as a whole to any model" if quoted else "not shown to any model"
        may_see = "; the verifiers may be shown sentences the understanding quotes from it" if quoted else ""
        state.notes.append(f"the context file was checked but {shown}: it is for the reasoning stage, which did not run{may_see}")
    # The preflight exists to report a model that is not loaded before minutes of reasoning. A run that starts from supplied findings
    # has no reasoning to wait for, and the stage that does run checks its own resident models (`run_stages`) before any request.
    roles = () if REASON in state.supplied else tuple(getattr(policy, "preflight_roles", ()))
    plan = tuple(getattr(policy, "plan", ()))
    understand_runs = (
        REASON not in state.supplied and REASON in plan and UNDERSTAND in plan and bool(state.config.active_reviewers(UNDERSTAND_ROLE))
    )
    if understand_runs:
        # The understand stage runs before `reason`, so the reasoning stage's own check (in `run_stages`) would come only after up to
        # 1 + 4 x 8 conversations: its resident models are checked here too, last, as that check always came after the others.
        roles += (STAGE_REASONING,)
    for role in roles:
        preflight_models(state.config, state.loader, (role,))
    checker = _start_stuck_check(state, policy)
    try:
        _run_steps(state, policy, max_steps)
    finally:
        if checker is not None:
            _end_stuck_check(state, checker)
    finish(state, Action(FINISH))
    assert state.result is not None
    return state.result


def _run_steps(state: RunState, policy: Policy, max_steps: int) -> None:
    """Asks the policy for actions and runs them until it says `finish`, one is refused, or the cap is hit."""
    steps = 0
    while True:
        action = policy.next_action(state)
        problem = refusal(state, action)
        if problem is not None:
            state.recorder.note(NOTE_STAGE, f"refused: {problem}; finishing the run")
            state.notes.append(f"the orchestrator refused an action ({problem}) and ended the run")
            break
        if action.name == FINISH:
            break
        if steps >= max_steps:
            problem = f"the step cap ({max_steps}) was reached before the policy finished"
            state.recorder.note(NOTE_STAGE, f"{problem}; finishing the run")
            state.notes.append(f"{problem}; the run ended there")
            break
        _STEP_FUNCTIONS[action.name](state, action)
        state.done.append(action.name)
        steps += 1


def run_orchestrated(state: RunState, policy: Policy, *, max_steps: int = MAX_STEPS) -> str:
    """Runs one review: asks `policy` for an action until it says `finish` (or an action is refused, or the cap is hit),
    and returns the formatted result. The run's recorder is closed whichever way this ends: `finished`, `refused` for a
    configuration, model-loading or review error (the same three the server reports as an `Error:`), `errored` for
    anything else; an exception is re-raised unchanged after the close."""
    try:
        text = _drive(state, policy, max_steps)
    except (ConfigError, ModelLoadError, ReviewError) as exc:
        state.recorder.close("refused", error=str(exc))
        raise
    except BaseException as exc:
        state.recorder.close("errored", error=f"{type(exc).__name__}: {exc}")
        raise
    state.recorder.close("finished")
    return text


# ---------------------------------------------------------------------------
# Starting from supplied findings, and saving the results
# ---------------------------------------------------------------------------

# The steps whose results a findings file supplies, for each review type that accepts one: the file stands in for everything before
# the stage the type is named after (the verifier's own grounding is part of that stage: it needs the repository, not a model).
# The understand stage is not among them, but it does not run either: a run that has no `reason` has nothing to give its answers to
# (`RulesPolicy` skips it, `refusal` refuses it). An understanding file (`supply_understanding`) can still give the verifiers its evidence.
_SUPPLIED_BY_FINDINGS = {STAGE_VERIFIER: (REASON,), STAGE_CLASSIFIER: (REASON, GROUND, VERIFY)}


def supply_findings(state: RunState, supplied: FindingsInput, review_type: str) -> None:
    """Starts `state` from the findings the caller supplied (a findings file) instead of from the stages before `review_type`'s own,
    so the type's own stage runs alone: `verifier` takes the findings in place of the reasoning stage's (grounding and the verifiers
    still run), `classifier` takes them as findings that already stand after verification, each with the status the verifier gave it.

    What the skipped steps would have left behind is filled in: the findings, a `ReasoningReview` that says where they came from (it
    is what the result text's header and the recorded counts read) and, for the classifier, a `VerificationReview` of the supplied
    statuses. The findings are used as given: nothing is merged, corrected or dropped here. Raises `ValueError` for a review type that
    takes no findings file (`reasoning` has no earlier stage to replace)."""
    if review_type not in _SUPPLIED_BY_FINDINGS:
        raise ValueError(f"a {review_type!r} review takes no findings file; the types that do: {', '.join(_SUPPLIED_BY_FINDINGS)}")
    findings = list(supplied.findings)
    state.supplied = _SUPPLIED_BY_FINDINGS[review_type]
    state.findings = findings
    state.reasoning = supplied_reasoning(findings, review_type)
    if review_type == STAGE_CLASSIFIER:
        state.verification = VerificationReview(
            verified=[Verified(finding, status) for finding, status in zip(findings, supplied.statuses, strict=True)], supplied=True
        )


def supply_understanding(state: RunState, understanding: UnderstandingReview) -> None:
    """Starts `state` from an understanding the caller supplied (an understanding file, its citations already checked again) instead of
    running the stage: the reasoning stage is shown it, the verifiers get its evidence, and `understand` is listed as supplied."""
    state.understanding = understanding
    if UNDERSTAND not in state.supplied:
        state.supplied = (UNDERSTAND, *state.supplied)


def results_of(state: RunState, *, review_type: str, run_id: str, review_id: str = "") -> dict:
    """The structured results of a finished run, as the server saves them (see `libs/reviewer_files_lib.py` for what each section
    holds): which review it was (`type`, `run_id`, and the `review_id` that groups the runs of one review when one is set), the commit
    it read (`head`), the steps that ran, and one section for each stage that really ran in it. A stage whose result was supplied
    has no section: its findings are the input, not something this run produced."""
    results: dict = {"version": RESULTS_VERSION, "type": review_type, "run_id": run_id}
    if review_id:
        results["review_id"] = review_id
    results["head"] = state.head
    results["steps"] = list(state.done)
    if UNDERSTAND in state.done and state.understanding is not None:
        results["understanding"] = understanding_section(state.understanding)
    if REASON in state.done and state.reasoning is not None:
        results[STAGE_REASONING] = reasoning_section(state.reasoning)
    if (GROUND in state.done or VERIFY in state.done) and state.verification is not None:
        results[STAGE_VERIFIER] = verifier_section(state.verification)
    if CLASSIFY in state.done and state.classification is not None:
        results[STAGE_CLASSIFIER] = classifier_section(state.classification)
    return results


__all__ = [
    "MAX_STEPS",
    "UNDERSTAND",
    "REASON",
    "GROUND",
    "VERIFY",
    "CLASSIFY",
    "FINISH",
    "STEPS",
    "Action",
    "Policy",
    "RunState",
    "RulesPolicy",
    "understand",
    "reason",
    "ground",
    "verify",
    "classify",
    "finish",
    "refusal",
    "supply_findings",
    "supply_understanding",
    "results_of",
    "run_orchestrated",
]
