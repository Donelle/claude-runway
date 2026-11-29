#!/usr/bin/env python3
"""Tests for harness/orchestrator/orchestrator_planner.py: which models to load, and when.

The planner takes shortcuts (it loads only what the current stage needs and evicts only to make room), so the main tests
compare it with an INDEPENDENT search that takes none: any model may be loaded or unloaded at any time. They must agree on
the cheapest cost, and every plan the planner returns is replayed step by step.

Stdlib-only (unittest, no pytest).

    .venv/bin/python -m unittest discover -s tests
"""

import heapq
import itertools
import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _directory in (REPO_ROOT / "harness" / "orchestrator",):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import orchestrator_planner as p  # noqa: E402

GIB = 1024 ** 3


def gib(value: float) -> int:
    return int(value * GIB)


def exhaustive_cost(wanted, sizes, fits, resident=frozenset(), reviews=1):
    """`(bytes, loads)` of the cheapest schedule found by trying EVERY move: load any model, unload any model, run any work
    whose model is resident and whose review has finished its earlier stages. No shortcut of the planner's is assumed."""
    wanted = [frozenset(stage) for stage in wanted]
    everything = sorted(frozenset().union(*wanted) | frozenset(resident))

    def settle(stage, served):
        while stage < len(wanted) and served == wanted[stage]:
            stage, served = stage + 1, frozenset()
        return stage, served

    start = (tuple(settle(0, frozenset()) for _ in range(reviews)), frozenset(resident))
    best = {start: (0, 0)}
    order = itertools.count()
    queue = [(0, 0, next(order), start)]
    while queue:
        loaded_bytes, loads, _, state = heapq.heappop(queue)
        if (loaded_bytes, loads) > best[state]:
            continue
        progress, held = state
        if all(stage == len(wanted) for stage, _served in progress):
            return loaded_bytes, loads
        moves = []
        for model in everything:
            if model in held:
                moves.append(((progress, held - {model}), 0, 0))
            elif fits(held | {model}):
                moves.append(((progress, held | {model}), sizes[model], 1))
        for index, (stage, served) in enumerate(progress):
            if stage < len(wanted):
                for model in (wanted[stage] - served) & held:
                    changed = progress[:index] + (settle(stage, served | {model}),) + progress[index + 1:]
                    moves.append(((changed, held), 0, 0))
        for after, more_bytes, more_loads in moves:
            cost = (loaded_bytes + more_bytes, loads + more_loads)
            if after not in best or cost < best[after]:
                best[after] = cost
                heapq.heappush(queue, (cost[0], cost[1], next(order), after))
    return None


def replay(test, plan, wanted, sizes, fits, resident=frozenset()):
    """Carries `plan` out on paper, as a caller would, and asserts that it is a valid schedule: a stage's resident work runs
    first; every phase belongs to the stage that is current; everything resident fits after every load; only loaded models
    are unloaded; every stage is served; each phase says exactly which work its resident set serves; and the plan's own
    totals are right."""
    wanted = [frozenset(stage) for stage in wanted]
    held = frozenset(resident)
    loaded_bytes = loads = 0

    def settle(stage, served):
        """As far as what is resident takes it: the new position, and the work served on the way."""
        done = []
        while stage < len(wanted):
            new = (wanted[stage] & held) - served
            done.extend((stage, model) for model in new)
            served = served | new
            if served != wanted[stage]:
                break
            stage, served = stage + 1, frozenset()
        return stage, served, sorted(done)

    stage, served, work = settle(0, frozenset())
    test.assertEqual(sorted(plan.already), work, "what needs no load")
    everything = list(plan.already)
    for phase in plan.phases:
        test.assertEqual(phase.stage, stage if stage < len(wanted) else None, "a phase for a stage that is not current")
        test.assertTrue(set(phase.unload) <= held, "unloads something that is not loaded")
        held = held - set(phase.unload)
        for model in phase.load:
            test.assertNotIn(model, held, "loads what is already loaded")
            held = held | {model}
            test.assertTrue(fits(held), f"does not fit after loading {model}: {sorted(held)}")
            loaded_bytes += sizes[model]
            loads += 1
        test.assertEqual(phase.resident, held)
        stage, served, work = settle(stage, served)
        test.assertEqual(sorted(phase.serves), work, "what a phase says it serves")
        test.assertEqual([s for s, _model in phase.serves], sorted(s for s, _model in phase.serves), "in stage order")
        everything.extend(phase.serves)
    test.assertEqual(stage, len(wanted), "not every stage was served")
    test.assertEqual(sorted(everything), sorted((index, model) for index, stage in enumerate(wanted) for model in stage))
    test.assertEqual((plan.bytes_loaded, plan.loads), (loaded_bytes, loads))


def random_case(rng):
    """A small problem: models with sizes, up to four stages, one of the three kinds of rule, perhaps a starting set."""
    names = ["a", "b", "c", "d", "e"][: rng.randint(2, 5)]
    sizes = {name: rng.randint(1, 9) for name in names}
    wanted = [frozenset(rng.sample(names, rng.randint(0, min(3, len(names))))) for _ in range(rng.randint(1, 4))]
    kind = rng.choice(["budget", "budget", "budget-with-bad-sets", "one"])
    if kind == "one":
        fits = p.one_at_a_time_fits()
    else:
        capacity = rng.randint(max(sizes.values()), sum(sizes.values()))
        bad = []
        if kind == "budget-with-bad-sets":
            bad = [frozenset(rng.sample(names, 2)) for _ in range(rng.randint(1, 2))]
        fits = p.budget_fits(sizes, capacity, bad)
    resident = frozenset()
    if rng.random() < 0.4:
        chosen = frozenset(rng.sample(names, rng.randint(1, len(names))))
        resident = chosen if fits(chosen) else frozenset()
    return wanted, sizes, fits, resident


class AgainstEveryPossibleSchedule(unittest.TestCase):
    def test_the_planner_matches_an_exhaustive_search_on_many_small_cases(self):
        rng = random.Random(2230)
        not_trivial = 0
        for number in range(600):
            wanted, sizes, fits, resident = random_case(rng)
            with self.subTest(case=number, wanted=[sorted(s) for s in wanted], sizes=sizes, resident=sorted(resident)):
                plan = p.plan_loads(wanted, sizes, fits, resident)
                replay(self, plan, wanted, sizes, fits, resident)
                self.assertEqual((plan.bytes_loaded, plan.loads), exhaustive_cost(wanted, sizes, fits, resident))
                not_trivial += not plan.all_fit
        # Guards the comparison itself: cases where everything fits would prove nothing about the search.
        self.assertGreater(not_trivial, 200)

    def test_a_starting_set_that_breaks_the_rule_is_unloaded_before_anything_is_loaded(self):
        sizes = {"a": 5, "b": 5, "c": 5}
        fits = p.budget_fits(sizes, 10)
        resident = frozenset({"a", "b", "c"})  # something else took memory: all three no longer fit
        wanted = [{"a"}, {"b"}, {"c"}]
        plan = p.plan_loads(wanted, sizes, fits, resident)
        self.assertEqual(plan.loads, 0)  # they are loaded already, so each stage's work runs from them
        self.assertEqual((plan.bytes_loaded, plan.loads), exhaustive_cost(wanted, sizes, fits, resident))

    def test_interleaving_reviews_never_loads_less_than_the_best_plan_for_one(self):
        rng = random.Random(224)
        compared = 0
        for number in range(200):
            wanted, sizes, fits, _resident = random_case(rng)
            if len(sizes) > 3 or len(wanted) > 3:
                continue
            one = p.plan_loads(wanted, sizes, fits)
            for reviews in (2, 3):
                with self.subTest(case=number, reviews=reviews):
                    self.assertEqual((one.bytes_loaded, one.loads), exhaustive_cost(wanted, sizes, fits, reviews=reviews))
            compared += 1
        self.assertGreater(compared, 30)


class TheWorkedExample(unittest.TestCase):
    """The ticket's example. The calling model (also a reasoning reviewer) is pinned, so it is not given to the planner.
    `llama` is a reasoning reviewer AND the classifier; `deepseek` is the verifier."""

    SIZES = {"llama": gib(11.14), "deepseek": gib(10.57)}
    CALLER = gib(8.95)
    STAGES = [{"llama", "deepseek"}, {"llama"}, {"deepseek"}, {"llama"}]  # checks, reasoning, verification, classification

    def plan(self, budget):
        fits = p.budget_fits(self.SIZES, gib(budget) - self.CALLER)
        plan = p.plan_loads(self.STAGES, self.SIZES, fits)
        replay(self, plan, self.STAGES, self.SIZES, fits)
        return plan

    def test_with_room_for_both_each_is_loaded_once(self):
        plan = self.plan(32)
        self.assertTrue(plan.all_fit)
        self.assertEqual(plan.loads, 2)
        self.assertEqual(len(plan.phases), 1)
        self.assertEqual(plan.phases[0].unload, ())
        self.assertEqual(plan.phases[0].serves, ((0, "deepseek"), (0, "llama"), (1, "llama"), (2, "deepseek"), (3, "llama")))
        self.assertEqual(plan.already, ())

    def test_with_room_for_one_the_checks_end_on_the_reasoning_model(self):
        plan = self.plan(21)
        self.assertFalse(plan.all_fit)
        self.assertEqual(plan.loads, 4)
        # Checking `deepseek` first means `llama` is still loaded when reasoning starts. The other order takes five loads.
        self.assertEqual([phase.load for phase in plan.phases], [("deepseek",), ("llama",), ("deepseek",), ("llama",)])
        self.assertEqual([phase.stage for phase in plan.phases], [0, 0, 2, 3])
        self.assertEqual([phase.serves for phase in plan.phases],
                         [((0, "deepseek"),), ((0, "llama"), (1, "llama")), ((2, "deepseek"),), ((3, "llama"),)])


class NamedBehaviour(unittest.TestCase):
    def test_the_order_inside_a_stage_ends_on_what_the_next_stage_needs(self):
        sizes = {"a": 1, "b": 1}
        plan = p.plan_loads([{"a", "b"}, {"a"}], sizes, p.one_at_a_time_fits())
        self.assertEqual([phase.load for phase in plan.phases], [("b",), ("a",)])

    def test_a_model_is_kept_through_a_stage_that_does_not_use_it_when_it_fits(self):
        sizes = {"reviewer": 4, "verifier": 4}
        stages = [{"reviewer"}, {"verifier"}, {"reviewer"}]  # the reasoning model is also the classifier
        self.assertEqual(p.plan_loads(stages, sizes, p.budget_fits(sizes, 8)).loads, 2)
        self.assertEqual(p.plan_loads(stages, sizes, p.budget_fits(sizes, 7)).loads, 3)

    def test_the_cheaper_model_is_the_one_that_is_evicted(self):
        sizes = {"big": 10, "small": 1, "other": 5}
        # `big` and `small` are needed again; there is room for `other` only by evicting one of them.
        stages = [{"big", "small"}, {"other"}, {"big", "small"}]
        plan = p.plan_loads(stages, sizes, p.budget_fits(sizes, 15))
        self.assertEqual([phase.unload for phase in plan.phases if "other" in phase.load], [("small",)])

    def test_models_that_fit_together_are_loaded_in_one_phase(self):
        sizes = {"a": 3, "b": 3, "c": 3}
        plan = p.plan_loads([{"a", "b"}, {"c"}], sizes, p.budget_fits(sizes, 6))
        self.assertEqual(plan.phases[0].load, ("a", "b"))

    def test_a_set_that_failed_to_load_together_is_never_resident_again(self):
        sizes = {"a": 1, "b": 1}
        fits = p.budget_fits(sizes, 100, bad=[frozenset({"a", "b"})])
        plan = p.plan_loads([{"a", "b"}, {"a", "b"}], sizes, fits)
        replay(self, plan, [{"a", "b"}, {"a", "b"}], sizes, fits)
        self.assertFalse(plan.all_fit)
        self.assertEqual(plan.loads, 3)

    def test_a_model_that_cannot_fit_alone_is_refused(self):
        sizes = {"a": 11}
        with self.assertRaisesRegex(p.PlanError, "a does not fit"):
            p.plan_loads([{"a"}], sizes, p.budget_fits(sizes, 10))

    def test_a_model_with_no_size_is_refused(self):
        with self.assertRaisesRegex(p.PlanError, "no size for: a"):
            p.plan_loads([{"a"}], {}, p.one_at_a_time_fits())

    def test_ten_models_are_planned_and_eleven_are_refused(self):
        sizes = {f"m{index:02d}": 1 for index in range(11)}
        names = sorted(sizes)
        ten = [set(names[:5]), set(names[5:10]), set(names[:5])]
        fits = p.budget_fits(sizes, 2)
        replay(self, p.plan_loads(ten, sizes, fits), ten, sizes, fits)
        with self.assertRaisesRegex(p.PlanError, "11 loadable models"):
            p.plan_loads([set(names)], sizes, fits)

    def test_nothing_to_load_is_an_empty_plan(self):
        for stages in ([], [set(), set()]):
            plan = p.plan_loads(stages, {}, p.one_at_a_time_fits())
            self.assertEqual((plan.phases, plan.all_fit, plan.bytes_loaded), ((), True, 0))

    def test_what_is_already_resident_is_not_loaded_again(self):
        sizes = {"a": 1, "b": 1}
        plan = p.plan_loads([{"a"}, {"b"}], sizes, p.one_at_a_time_fits(), resident={"a"})
        self.assertEqual([(phase.stage, phase.unload, phase.load) for phase in plan.phases], [(1, ("a",), ("b",))])

    def test_when_everything_fits_only_what_is_in_the_way_is_unloaded(self):
        sizes = {"a": 4, "b": 4, "old": 4, "older": 1}
        fits = p.budget_fits(sizes, 9)
        plan = p.plan_loads([{"a"}, {"b"}], sizes, fits, resident={"old", "older"})
        self.assertTrue(plan.all_fit)
        self.assertEqual(plan.phases[0].unload, ("old",))
        replay(self, plan, [{"a"}, {"b"}], sizes, fits, resident=frozenset({"old", "older"}))

    def test_equal_inputs_give_the_same_plan(self):
        rng = random.Random(7)
        for _ in range(50):
            wanted, sizes, fits, resident = random_case(rng)
            again = [frozenset(sorted(stage, reverse=True)) for stage in wanted]
            self.assertEqual(p.plan_loads(wanted, sizes, fits, resident), p.plan_loads(again, dict(reversed(sizes.items())), fits, resident))


class TheRules(unittest.TestCase):
    def test_loading_nothing_always_fits(self):
        self.assertTrue(p.budget_fits({}, -5)(frozenset()))
        self.assertTrue(p.one_at_a_time_fits()(frozenset()))

    def test_every_rule_is_monotone(self):
        rng = random.Random(11)
        for _ in range(100):
            _wanted, sizes, fits, _resident = random_case(rng)
            names = sorted(sizes)
            for count in range(len(names) + 1):
                for chosen in itertools.combinations(names, count):
                    if fits(frozenset(chosen)):
                        for smaller in range(count):
                            for subset in itertools.combinations(chosen, smaller):
                                self.assertTrue(fits(frozenset(subset)), (chosen, subset))


if __name__ == "__main__":
    unittest.main()
