"""Which models to load, and when: the pure half of a review run's model planning.

Some machines cannot hold every model a review run needs at once. Given the models each stage needs and a rule that says
which sets of models fit, `plan_loads` returns the loads and unloads that serve every stage in order while loading the
fewest bytes (then the fewest times). It does no I/O: sizes and the rule come from `codebase_reviewer_memory_lib`, and
`codebase_reviewer_models_lib` carries a plan out.

Only models the run may load and unload are given to it. A model that stays loaded whatever happens (the calling model, one
the person had loaded) is left out of the stages, and the rule already accounts for its memory.

THE RULE (`Fits`) says whether a set of models may be loaded together. It must be MONOTONE: every subset of a set that
fits also fits. A total-size budget, "one model at a time" and "never again hold a set that failed to load together" are all
monotone, and the argument below depends on it.

THE SEARCH is a shortest path (Dijkstra). A state is (the current stage, which of that stage's models have been served, the
resident set). A resident model of the current stage is served at once and costs nothing; a stage whose models are all
served gives way to the next. One step loads ONE not-yet-served model of the current stage, first evicting a MINIMAL set so
that it fits. The cost of a step is (its size, 1), so plans are compared by bytes loaded and then by number of loads.

WHY SUCH A NARROW STEP LOSES NOTHING. Take any valid schedule and change it without raising its cost:
  (a) several loads at once cost the same as the same loads one at a time;
  (b) a load made before the stage that needs it can wait until that stage: in between, less is resident, which still fits;
  (c) an eviction that space does not require can be skipped: with more resident, everything the smaller set could do is
      still possible, because a model can always be evicted later for nothing;
  (d) running work as soon as its model is resident changes nothing about what is loaded.
What is left is exactly the search's step. (b) and (c) need the rule to be monotone. `tests/test_codebase_reviewer_planner_lib.py`
checks the result against a search that takes none of these shortcuts.

WHEN EVERYTHING FITS AT ONCE the plan is a single phase that loads it all (`all_fit`). The plan is for one pass through the
stages, which is one review: the pipeline runs each review through all its stages before the next, and asks for
a plan again for each. Running one stage for every review before the next would load no more than this plan (any schedule
takes at least one review through all its stages, so it cannot load less than the best plan for one), and the pipeline does
not do that, so that each review is whole before the next starts.

Standard library only.
"""

import heapq
import itertools
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

# The most loadable models one plan may involve. The search is exact and its size grows quickly with this number. Real
# configs name a handful of models, so more is refused rather than planned by some weaker rule nobody asked for.
MAX_MODELS = 10

# Whether a set of loadable models may be resident together. Must be monotone (see the module docstring).
Fits = Callable[[frozenset], bool]


class PlanError(ValueError):
    """No plan can be made: a model cannot be loaded even alone, one has no size, or there are too many models."""


@dataclass(frozen=True)
class Phase:
    """One change of what is resident. Apply `unload`, then `load`; `serves` can then run.

    `stage` is the index, in the stages given to `plan_loads`, of the stage that needs this change. Work whose model is
    already resident when a stage starts runs BEFORE the stage's first phase, so a phase may unload such a model.

    `serves` is the work that runs while this phase's set is resident, as `(stage index, model)` in stage order. It starts
    in `stage` and can reach later stages, whose models this set also holds."""

    stage: int
    unload: tuple  # model ids, sorted
    load: tuple  # model ids, in load order
    resident: frozenset  # the loadable models resident after this phase
    serves: tuple


@dataclass(frozen=True)
class Plan:
    phases: tuple
    all_fit: bool  # every model the stages need fits at once
    bytes_loaded: int
    already: tuple  # the `(stage index, model)` work that what was resident to begin with serves, before the first phase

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


def _minimal_evictions(resident: frozenset, keep: frozenset, fits: Fits) -> list:
    """Every smallest set of `resident` models to unload so that the rest plus `keep` fits: a set is listed only when no
    subset of it already works. `keep` is never evicted. Smaller sets come first, in a fixed order."""
    candidates = sorted(resident - keep)
    found: list = []
    for count in range(len(candidates) + 1):
        for chosen in itertools.combinations(candidates, count):
            evicted = frozenset(chosen)
            if any(earlier <= evicted for earlier in found):
                continue
            if fits((resident - evicted) | keep):
                found.append(evicted)
    return found


def plan_loads(stages: Sequence[Iterable[str]], sizes: Mapping[str, int], fits: Fits,
               resident: Iterable[str] = ()) -> Plan:
    """The cheapest way to serve `stages` (the loadable models each one needs, in stage order; an empty stage is skipped)
    starting with `resident` loaded. `sizes` gives each model's bytes, as whole numbers. Equal inputs give the same plan.

    `resident` may itself break the rule (something else took memory); nothing is then loaded until enough of it has been
    unloaded. Raises PlanError."""
    wanted = [frozenset(stage) for stage in stages]
    resident = frozenset(resident)
    needed: frozenset = frozenset().union(*wanted)
    models = sorted(needed | resident)
    if len(models) > MAX_MODELS:
        raise PlanError(f"{len(models)} loadable models are more than the planner takes ({MAX_MODELS})")
    unsized = [model for model in models if model not in sizes]
    if unsized:
        raise PlanError(f"no size for: {', '.join(unsized)}")
    for model in sorted(needed):
        if not fits(frozenset({model})):
            raise PlanError(f"{model} does not fit even when it is the only loadable model resident")
    if fits(needed):
        return _load_everything(wanted, needed, sizes, fits, resident)
    return _search(wanted, sizes, fits, resident)


def _load_everything(wanted: list, needed: frozenset, sizes: Mapping[str, int], fits: Fits, resident: frozenset) -> Plan:
    """The plan when everything fits: one phase that loads what is missing, so no review has to wait for another's stage."""
    missing = needed - resident
    start = (0, frozenset(), resident)
    # The first stage that what is already resident does not serve, as in the search.
    first = _advance(wanted, *start)
    already = tuple(_served(wanted, start, first))
    if not missing:
        return Plan((), True, 0, already)
    # Only models nothing needs can be in the way here, and as few of them as possible are unloaded.
    evicted = _minimal_evictions(resident, needed, fits)[0]
    after = (resident - evicted) | needed
    rest = tuple(_served(wanted, first, (len(wanted), frozenset(), after)))
    phase = Phase(first[0], tuple(sorted(evicted)), tuple(sorted(missing)), after, rest)
    return Plan((phase,), True, sum(sizes[model] for model in missing), already)


def _advance(wanted: list, stage: int, served: frozenset, resident: frozenset) -> tuple:
    """The state after serving everything it can for free: `(stage, served, resident)`, where the current stage still has
    a model to serve, or `stage` is past the last."""
    while stage < len(wanted):
        served = served | (wanted[stage] & resident)
        if served != wanted[stage]:
            break
        stage, served = stage + 1, frozenset()
    return stage, served, resident


def _served(wanted: list, before: tuple, after: tuple) -> list:
    """The `(stage, model)` work served on the way from the state `before` to the state `after`, in stage order."""
    work = []
    for stage in range(before[0], min(after[0] + 1, len(wanted))):
        done = wanted[stage] if stage < after[0] else after[1]
        had = before[1] if stage == before[0] else frozenset()
        work.extend((stage, model) for model in sorted(done - had))
    return work


def _search(wanted: list, sizes: Mapping[str, int], fits: Fits, resident: frozenset) -> Plan:
    start = _advance(wanted, 0, frozenset(), resident)
    best = {start: (0, 0)}
    came_from: dict = {}  # state -> (the state before, the stage loading, the model loaded, what was evicted)
    order = itertools.count()  # breaks ties by the order states were found, which is fixed by the sorting below
    queue = [(0, 0, next(order), start)]
    while queue:
        loaded_bytes, loads, _, state = heapq.heappop(queue)
        if (loaded_bytes, loads) > best[state]:
            continue  # a cheaper way to this state was found after this entry was queued
        stage, served, held = state
        if stage == len(wanted):
            already = tuple(_served(wanted, (0, frozenset(), resident), start))
            return Plan(_phases(wanted, came_from, state), False, loaded_bytes, already)
        for model in sorted(wanted[stage] - served):
            for evicted in _minimal_evictions(held, frozenset({model}), fits):
                after = _advance(wanted, stage, served, (held - evicted) | {model})
                cost = (loaded_bytes + sizes[model], loads + 1)
                if after not in best or cost < best[after]:
                    best[after] = cost
                    came_from[after] = (state, stage, model, evicted)
                    heapq.heappush(queue, (cost[0], cost[1], next(order), after))
    # Unreachable while every needed model fits alone, which `plan_loads` checks first.
    raise PlanError("no sequence of loads serves every stage")


def _phases(wanted: list, came_from: dict, goal: tuple) -> tuple:
    """The steps that led to `goal`, as phases. Consecutive steps of one stage merge when the later one evicts nothing
    the phase has loaded: those models fit together, so they are loaded together and their work can run side by side.
    Moving the later step's evictions to the start of the phase only makes less resident, which still fits."""
    steps = []
    state = goal
    while state in came_from:
        before, stage, model, evicted = came_from[state]
        # The resident set right after the load, which `_advance` never changes.
        steps.append((stage, model, evicted, state[2], tuple(_served(wanted, before, state))))
        state = before
    phases: list = []
    for stage, model, evicted, after, serves in reversed(steps):
        last = phases[-1] if phases else None
        if last is not None and last.stage == stage and not evicted & set(last.load):
            phases[-1] = Phase(stage, tuple(sorted(set(last.unload) | evicted)), (*last.load, model), after,
                               (*last.serves, *serves))
        else:
            phases.append(Phase(stage, tuple(sorted(evicted)), (model,), after, serves))
    return tuple(phases)
