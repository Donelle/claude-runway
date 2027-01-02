#!/usr/bin/env python3
"""Tests for libs/codebase_reviewer_planner_lib.py: which models to load, and when.

`stage_rounds` is compared with an INDEPENDENT count that tries every way of grouping the models, and every plan
`plan_loads` returns is replayed step by step.

Stdlib-only (unittest, no pytest).

    .venv/bin/python -m unittest discover -s tests
"""

import itertools
import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _directory in (REPO_ROOT / "libs",):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import codebase_reviewer_planner_lib as p  # noqa: E402

GIB = 1024 ** 3


def gib(value: float) -> int:
    return int(value * GIB)


def fewest(models, fits) -> int:
    """The fewest groups that each fit, found by trying every group that holds the first model, then the rest."""
    models = frozenset(models)
    if not models:
        return 0
    first, *rest = sorted(models)
    groups = (frozenset({first, *others}) for count in range(len(rest) + 1) for others in itertools.combinations(rest, count))
    return 1 + min(fewest(models - group, fits) for group in groups if fits(group))


def replay(test, plan, wanted, sizes, fits):
    """Carries `plan` out on paper and asserts that it is a valid schedule: one stage at a time; after each phase only the
    current stage's models are resident and they fit; only loaded models are unloaded; every stage's work is served once,
    in order; no stage takes more loading rounds than its models need; and the plan's own totals are right."""
    wanted = [frozenset(stage) for stage in wanted]
    held: frozenset = frozenset()
    loaded_bytes = loads = 0
    served: list = []
    for phase in plan.phases:
        test.assertTrue(set(phase.unload) <= held, "unloads something that is not loaded")
        held = held - set(phase.unload)
        test.assertFalse(set(phase.load) & held, "loads what is already loaded")
        held = held | set(phase.load)
        test.assertEqual(phase.resident, held)
        test.assertTrue(held <= wanted[phase.stage], f"holds a model stage {phase.stage} does not use: {sorted(held)}")
        test.assertTrue(fits(held), f"does not fit: {sorted(held)}")
        test.assertTrue({model for _stage, model in phase.serves} <= held, "serves a model that is not loaded")
        loaded_bytes += sum(sizes[model] for model in phase.load)
        loads += len(phase.load)
        served.extend(phase.serves)
    test.assertEqual(sorted(served), sorted((index, model) for index, stage in enumerate(wanted) for model in stage))
    test.assertEqual([s for s, _model in served], sorted(s for s, _model in served), "in stage order")
    for index, stage in enumerate(wanted):
        rounds = sum(1 for phase in plan.phases if phase.stage == index and phase.load)
        test.assertLessEqual(rounds, fewest(stage, fits), f"stage {index} takes more rounds than its models need")
    test.assertEqual((plan.bytes_loaded, plan.loads), (loaded_bytes, loads))


def random_case(rng):
    """A small problem: models with sizes, up to four stages, one of the three kinds of rule, perhaps a starting set."""
    names = ["a", "b", "c", "d", "e"][: rng.randint(2, 5)]
    sizes = {name: rng.randint(1, 9) for name in names}
    wanted = [frozenset(rng.sample(names, rng.randint(0, len(names)))) for _ in range(rng.randint(1, 4))]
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


class TheRoundsOfOneStage(unittest.TestCase):
    def test_there_are_never_more_than_the_fewest_that_fit(self):
        rng = random.Random(340)
        several = 0
        for number in range(600):
            wanted, sizes, fits, resident = random_case(rng)
            stage = wanted[0]
            with self.subTest(case=number, stage=sorted(stage), sizes=sizes, resident=sorted(resident)):
                groups = p.stage_rounds(stage, sizes, fits, resident)
                self.assertEqual(len(groups), fewest(stage, fits))
                self.assertTrue(all(fits(group) for group in groups))
                self.assertEqual(sorted(m for group in groups for m in group), sorted(stage))  # each model once
                several += len(groups) > 1
        self.assertGreater(several, 150)  # cases where everything fits together would prove nothing

    def test_a_split_filling_the_first_round_greedily_would_miss_is_found(self):
        sizes = {"a": 4, "b": 16, "c": 11, "d": 9, "e": 8}
        groups = p.stage_rounds(sizes, sizes, p.budget_fits(sizes, 25))
        self.assertEqual(sorted(sorted(group) for group in groups), [["a", "c", "e"], ["b", "d"]])

    def test_the_round_with_what_is_already_loaded_comes_first(self):
        sizes = {"a": 5, "b": 5}
        for resident in ("a", "b"):
            with self.subTest(resident):
                self.assertEqual(p.stage_rounds(sizes, sizes, p.budget_fits(sizes, 5), {resident})[0], {resident})

    def test_equal_inputs_give_the_same_answer(self):
        rng = random.Random(7)
        for _ in range(50):
            wanted, sizes, fits, resident = random_case(rng)
            again = sorted(wanted[0], reverse=True)
            self.assertEqual(p.stage_rounds(wanted[0], sizes, fits, resident),
                             p.stage_rounds(again, dict(reversed(sizes.items())), fits, resident))


class AWholePlan(unittest.TestCase):
    def test_every_plan_is_a_valid_schedule(self):
        rng = random.Random(2230)
        for number in range(600):
            wanted, sizes, fits, _resident = random_case(rng)
            with self.subTest(case=number, wanted=[sorted(s) for s in wanted], sizes=sizes):
                replay(self, p.plan_loads(wanted, sizes, fits), wanted, sizes, fits)

    def test_a_later_stages_model_is_not_loaded_early_when_everything_fits(self):
        sizes = {"verifier": 7, "verifier-2": 9, "classifier": 8}
        stages = [{"verifier", "verifier-2"}, {"classifier"}]
        plan = p.plan_loads(stages, sizes, p.budget_fits(sizes, 27))
        replay(self, plan, stages, sizes, p.budget_fits(sizes, 27))
        self.assertEqual([(phase.stage, phase.unload, phase.load) for phase in plan.phases],
                         [(0, (), ("verifier", "verifier-2")), (1, ("verifier", "verifier-2"), ("classifier",))])

    def test_a_model_the_next_stage_also_uses_is_not_loaded_again(self):
        sizes = {"a": 3, "b": 3}
        plan = p.plan_loads([{"a", "b"}, {"a"}], sizes, p.budget_fits(sizes, 6))
        self.assertEqual(plan.loads, 2)
        self.assertEqual([(phase.unload, phase.load) for phase in plan.phases], [((), ("a", "b")), (("b",), ())])

    def test_a_model_the_next_stage_uses_is_kept_through_a_later_round(self):
        sizes = {"a": 2, "b": 2, "c": 2}
        plan = p.plan_loads([{"a", "b", "c"}, {"a"}], sizes, p.budget_fits(sizes, 4))
        replay(self, plan, [{"a", "b", "c"}, {"a"}], sizes, p.budget_fits(sizes, 4))
        self.assertEqual([(phase.unload, phase.load) for phase in plan.phases], [((), ("a", "b")), (("b",), ("c",)),
                                                                                (("c",), ())])

    def test_a_stage_with_no_model_of_its_own_unloads_what_is_there(self):
        sizes = {"a": 1}
        plan = p.plan_loads([{"a"}, set(), {"a"}], sizes, p.budget_fits(sizes, 5))
        self.assertEqual([(phase.stage, phase.unload, phase.load) for phase in plan.phases],
                         [(0, (), ("a",)), (1, ("a",), ()), (2, (), ("a",))])

    def test_a_set_that_failed_to_load_together_is_never_resident_again(self):
        sizes = {"a": 1, "b": 1}
        fits = p.budget_fits(sizes, 100, bad=[frozenset({"a", "b"})])
        plan = p.plan_loads([{"a", "b"}, {"a", "b"}], sizes, fits)
        replay(self, plan, [{"a", "b"}, {"a", "b"}], sizes, fits)
        self.assertEqual(plan.loads, 3)

    def test_a_model_that_cannot_fit_alone_is_refused(self):
        sizes = {"a": 11}
        with self.assertRaisesRegex(p.PlanError, "a does not fit"):
            p.plan_loads([{"a"}], sizes, p.budget_fits(sizes, 10))

    def test_more_models_than_the_planner_takes_are_refused(self):
        names = [f"m{number}" for number in range(p.MAX_MODELS + 1)]
        sizes = {name: gib(1) for name in names}
        fits = p.budget_fits(sizes, gib(100))
        p.plan_loads([set(names[:-1])], sizes, fits)
        # Counted over the whole plan, not per stage.
        with self.assertRaisesRegex(p.PlanError, "more than the planner takes"):
            p.plan_loads([set(names[:-1]), {names[-1]}], sizes, fits)

    def test_a_model_with_no_size_is_refused(self):
        with self.assertRaisesRegex(p.PlanError, "no size for: a"):
            p.plan_loads([{"a"}], {}, p.one_at_a_time_fits())

    def test_nothing_to_load_is_an_empty_plan(self):
        for stages in ([], [set(), set()]):
            plan = p.plan_loads(stages, {}, p.one_at_a_time_fits())
            self.assertEqual((plan.phases, plan.bytes_loaded), ((), 0))


class TheWorkedExample(unittest.TestCase):
    """The calling model (also a reasoning reviewer) is pinned, so it is not given to the planner. `llama` is a reasoning
    reviewer AND the classifier; `deepseek` is the verifier."""

    SIZES = {"llama": gib(11.14), "deepseek": gib(10.57)}
    STAGES = [{"llama"}, {"deepseek"}, {"llama"}]  # reasoning, verification, classification

    def test_each_stage_loads_its_own_model_however_much_room_there_is(self):
        for budget in (21, 32):
            with self.subTest(budget=budget):
                fits = p.budget_fits(self.SIZES, gib(budget) - gib(8.95))
                plan = p.plan_loads(self.STAGES, self.SIZES, fits)
                replay(self, plan, self.STAGES, self.SIZES, fits)
                self.assertEqual([phase.load for phase in plan.phases], [("llama",), ("deepseek",), ("llama",)])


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
