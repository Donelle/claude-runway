"""Which models to load, and when: the pure half of a review run's model planning.

A STAGE IS PLANNED ON ITS OWN, once the stage before it is complete. Only its models are loaded: nothing is loaded for a
later stage. A model of it that the next stage uses too stays loaded after its work is done, while it fits (`keeping`). When a stage's models do not all fit at once they are split into the FEWEST ROUNDS that do (load
a round, run its work, unload it, load the next). It does no I/O: sizes and the rule come from
`codebase_reviewer_memory_lib`, and `codebase_reviewer_models_lib` carries the answer out.

Only models the run may load and unload are given to it. A model that stays loaded whatever happens (the calling model, one
the person had loaded) is left out of the stages, and the rule already accounts for its memory.

THE RULE (`Fits`) says whether a set of models may be loaded together. It must be MONOTONE: every subset of a set that
fits also fits. A total-size budget, "one model at a time" and "never again hold a set that failed to load together" are all
monotone, and `stage_rounds` depends on it.

Standard library only.
"""

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

# The most loadable models one plan may involve. The split of a stage into rounds is exact and its size grows quickly with
# the number of models. Real configs name a handful, so more is refused rather than planned by some weaker rule.
MAX_MODELS = 10

# Whether a set of loadable models may be resident together. Must be monotone (see the module docstring).
Fits = Callable[[frozenset], bool]


class PlanError(ValueError):
    """No plan can be made: a model cannot be loaded even alone, or one has no size."""


@dataclass(frozen=True)
class Phase:
    """One change of what is resident. Apply `unload`, then `load`; `serves` can then run.

    `stage` is the index, in the stages given to `plan_loads`, of the stage that needs this change. Work whose model is
    already resident when a stage starts runs BEFORE the stage's first phase, so a phase may unload such a model.

    `serves` is the work that runs while this phase's set is resident, as `(stage index, model)` in stage order."""

    stage: int
    unload: tuple  # model ids, sorted
    load: tuple  # model ids, sorted
    resident: frozenset  # the loadable models resident after this phase
    serves: tuple


@dataclass(frozen=True)
class Plan:
    phases: tuple
    bytes_loaded: int

    @property
    def loads(self) -> int:
        return sum(len(phase.load) for phase in self.phases)


def budget_fits(sizes: Mapping[str, int], capacity: int, bad: Iterable[frozenset] = ()) -> Fits:
    """The rule of a memory budget: the models' sizes add up to no more than `capacity`, and they hold none of the `bad`
    sets (combinations that were seen to fail to load together). Loading nothing always fits, even with no room left."""
    known_bad = tuple(frozenset(item) for item in bad)

    def fits(models: frozenset) -> bool:
        if not models:
            return True
        if any(item <= models for item in known_bad):
            return False
        return sum(sizes[model] for model in models) <= capacity

    return fits


def one_at_a_time_fits(bad: Iterable[frozenset] = ()) -> Fits:
    """The rule when no memory budget is known: one loadable model at a time."""
    known_bad = tuple(frozenset(item) for item in bad)

    def fits(models: frozenset) -> bool:
        return not models or (len(models) == 1 and not any(item <= models for item in known_bad))

    return fits


def stage_rounds(models: Iterable[str], sizes: Mapping[str, int], fits: Fits, resident: Iterable[str] = ()) -> list:
    """`models` split into the fewest sets that each satisfy `fits`, which every model must on its own. Among splits with
    the same number of sets, the one whose first set holds the most bytes already `resident`, so less is loaded again; that
    set comes first. Equal inputs give the same answer.

    Every way of grouping them is tried, cutting off one as soon as it has more sets than the best so far: `plan_loads` takes
    at most MAX_MODELS."""
    resident = frozenset(resident)
    # Largest first: a poor grouping is then cut off early.
    ordered = sorted(frozenset(models), key=lambda model: (-sizes.get(model, 0), model))

    def held(group: frozenset) -> int:
        return sum(sizes.get(model, 0) for model in group & resident)

    best: list = []
    best_key = (len(ordered) + 1, 0)
    groups: list = []

    def place(index: int) -> None:
        nonlocal best, best_key
        if len(groups) > best_key[0]:
            return
        if index == len(ordered):
            key = (len(groups), -max((held(group) for group in groups), default=0))
            if key < best_key:
                best, best_key = list(groups), key
            return
        model = ordered[index]
        for number, group in enumerate(groups):
            if fits(group | {model}):
                groups[number] = group | {model}
                place(index + 1)
                groups[number] = group
        groups.append(frozenset({model}))
        place(index + 1)
        groups.pop()

    place(0)
    return sorted(best, key=lambda group: (-held(group), -sum(sizes.get(m, 0) for m in group), sorted(group)))


def keeping(group: Iterable[str], finished: Iterable[str], sizes: Mapping[str, int], fits: Fits) -> frozenset:
    """`group`, plus each of `finished` that still fits beside it, the largest first. `finished` is what is loaded, has no
    work left in this stage and is used by the next one too: keeping it saves loading it again."""
    kept = frozenset(group)
    for model in sorted(frozenset(finished) - kept, key=lambda name: (-sizes.get(name, 0), name)):
        if fits(kept | {model}):
            kept |= {model}
    return kept


def plan_loads(stages: Sequence[Iterable[str]], sizes: Mapping[str, int], fits: Fits) -> Plan:
    """The loads and unloads that serve `stages` (the loadable models each one needs, in stage order) one after the other,
    starting with none of them loaded. A stage with no loadable model unloads what is there. `sizes` gives each model's
    bytes, as whole numbers. Raises PlanError."""
    wanted = [frozenset(stage) for stage in stages]
    held: frozenset = frozenset()
    needed: frozenset = frozenset().union(*wanted)
    if len(needed) > MAX_MODELS:
        raise PlanError(f"{len(needed)} loadable models are more than the planner takes ({MAX_MODELS})")
    unsized = sorted(model for model in needed if model not in sizes)
    if unsized:
        raise PlanError(f"no size for: {', '.join(unsized)}")
    for model in sorted(needed):
        if not fits(frozenset({model})):
            raise PlanError(f"{model} does not fit even when it is the only loadable model resident")
    phases: list = []
    loaded_bytes = 0

    def change(index: int, group: frozenset, serves: frozenset) -> None:
        """Makes `group` what is resident, for stage `index`, which has the work of `serves` run from it."""
        nonlocal held, loaded_bytes
        work = tuple((index, model) for model in sorted(serves))
        if group != held:
            loaded_bytes += sum(sizes[model] for model in group - held)
            phases.append(Phase(index, tuple(sorted(held - group)), tuple(sorted(group - held)), group, work))
            held = group
        else:  # nothing changes: the work runs from what the last phase left loaded
            last = phases[-1]
            phases[-1] = Phase(last.stage, last.unload, last.load, last.resident, last.serves + work)

    for index, stage in enumerate(wanted):
        shared = stage & wanted[index + 1] if index + 1 < len(wanted) else frozenset()
        if not stage and held:
            change(index, frozenset(), frozenset())
        pending = stage
        while pending:
            group = stage_rounds(pending, sizes, fits, held)[0]
            # What is loaded and has work runs before anything takes its place.
            keep = held & pending
            if not keep <= group and fits(keep):
                group = keep
            change(index, keeping(group, (held & shared) - pending, sizes, fits), group & pending)
            pending = pending - group
    return Plan(tuple(phases), loaded_bytes)
