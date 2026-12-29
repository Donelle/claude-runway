#!/usr/bin/env python3
"""Tests for harness/orchestrator/orchestrator_models.py: carrying a model load plan out, and the model checks.

The driver runs the REAL `ModelLoader` against a fake LM Studio that tracks what is loaded, can be told to fail, and
records the two things the driver must never do (unload an instance it did not load; send a request to a model that is
not loaded).

Stdlib-only (unittest, no pytest).

    .venv/bin/python -m unittest discover -s tests
"""

import http.client
import io
import json
import os
import random
import sys
import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _directory in (TESTS_DIR, REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import fake_lmstudio_harness as fake  # noqa: E402
import orchestrator_memory as memory  # noqa: E402
import orchestrator_models as m  # noqa: E402
from codebase_reviewer_config_lib import validate_reviewers  # noqa: E402
from fake_lmstudio_harness import CALLER, EXAMPLE_REVIEWERS, EXAMPLE_SIZES, URL, config, gib  # noqa: E402


def says_yes(base_url, model, system, content):
    return 0.99, (None, None)


class Run:
    """One run against a fake LM Studio. `budget` is in GiB (None: no budget). `preload` is `[(model, context)]`."""

    def __init__(self, test, reviewers=EXAMPLE_REVIEWERS, sizes=EXAMPLE_SIZES, budget=21, preload=()):
        self.test = test
        self.studio = fake.FakeLMStudio(sizes)
        for model, context in preload:
            self.studio.load_by_hand(model, context)
        folder = tempfile.TemporaryDirectory()
        test.addCleanup(folder.cleanup)
        self.record = Path(folder.name) / "record.jsonl"
        self.budget = memory.Budget(None if budget is None else gib(budget), "test")
        self.demand = memory.demand_from_config(config(reviewers), CALLER)
        self.inventory = memory.survey(self.demand, self.budget, memory.list_models(URL, self.studio), fake.estimator)
        self.stop = threading.Event()
        self.events: list = []
        self.on_event = lambda message: None
        self.over_budget: list = []
        self.studio.after_load = self._watch_the_budget
        self.served: list = []
        self.unavailable: dict = {}

    def _watch_the_budget(self, model):
        if self.budget.bytes is not None and self.studio.bytes_loaded() > self.budget.bytes:
            self.over_budget.append((model, sorted(self.studio.loaded)))

    def _event(self, message):
        self.events.append(message)
        self.on_event(message)

    def driver(self, checker=None):
        return m.ModelDriver(
            self.inventory, URL, record_path=self.record, estimator=fake.estimator, stop=self.stop, http=self.studio,
            checker=checker or m.model_checker(URL, self.studio, says_yes), on_event=self._event)

    def remaining(self):
        return [set(stage.models) for stage in self.demand.stages]

    def work(self, driver, remaining, before_step=lambda step: None, limit=100):
        """Plays the pipeline: runs the earliest stage's ready work, drops what cannot run, until nothing is left."""
        for step in range(limit):
            if not any(remaining):
                return
            before_step(step)
            ready = driver.next_ready(remaining)
            index = next(i for i, stage in enumerate(remaining) if stage)
            role = self.demand.stages[index].role
            usable = remaining[index] & ready.models
            lost = remaining[index] & set(ready.unavailable)
            self.test.assertTrue(usable or lost, f"nothing of the {role} stage was made ready")
            for model in usable:
                self.test.assertIn(model, self.studio.loaded, f"{model} was called ready and is not loaded")
            self.served.extend((role, model) for model in sorted(usable))
            self.unavailable.update(ready.unavailable)
            remaining[index] -= usable | lost
        self.test.fail("the run did not finish")

    def finish(self, before_step=lambda step: None):
        """A whole run: checks, work and close. Returns the close report."""
        driver = self.driver()
        with driver:
            remaining = self.remaining()
            driver.prepare(remaining)
            self.work(driver, remaining, before_step)
        return driver.close()

    def safe(self):
        """What must hold at the end of every run."""
        self.test.assertEqual(self.studio.violations, [])
        self.test.assertEqual(self.over_budget, [])


class TheWorkedExample(unittest.TestCase):
    def test_with_room_for_one_beside_the_caller_it_loads_four_times_in_the_planned_order(self):
        run = Run(self, budget=21)
        report = run.finish()
        self.assertEqual(run.studio.loads(), ["gemma", "deepseek", "llama", "deepseek", "llama"])
        self.assertEqual(run.served, [("reasoning", "gemma"), ("reasoning", "llama"), ("verifier", "deepseek"),
                                      ("classifier", "llama")])
        self.assertEqual((run.studio.loaded_ids(), report.left), (set(), {}))
        self.assertEqual(report.unloaded[-1], CALLER)  # the calling model goes last
        run.safe()

    def test_the_preview_is_what_happens(self):
        for budget in (21, 32, None):
            with self.subTest(budget=budget):
                run = Run(self, budget=budget)
                _names, plan = m.preview(run.inventory)
                self.assertEqual(run.studio.history, [])
                run.finish()
                self.assertEqual(run.studio.loads()[1:], [model for phase in plan.phases for model in phase.load])

    def test_with_room_for_all_each_model_is_loaded_once_and_it_says_everything_fits(self):
        run = Run(self, budget=32)
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            self.assertEqual(run.studio.loaded_ids(), {"gemma", "llama", "deepseek"})
            self.assertTrue(driver.next_ready(remaining).all_fit)
            run.work(driver, remaining)
        self.assertEqual(run.studio.loads(), ["gemma", "deepseek", "llama"])
        run.safe()

    def test_with_no_budget_only_one_reviewer_model_is_ever_loaded_beside_the_caller(self):
        run = Run(self, budget=None)
        most: list = []
        watch = run.studio.after_load
        run.studio.after_load = lambda model: (most.append(len(run.studio.loaded)), watch(model))
        run.finish()
        self.assertEqual(max(most), 2)
        self.assertEqual(len(run.studio.loads()), 5)
        run.safe()

    def test_every_model_is_checked_once_and_only_while_loaded(self):
        run = Run(self, budget=21)
        run.finish()
        self.assertEqual(sorted(run.studio.chats), [("deepseek", 2000), ("gemma", 2000), ("llama", 2000)])
        run.safe()  # a request to a model that was not loaded is a violation

    def test_a_model_with_nothing_left_to_do_is_unloaded_at_once(self):
        run = Run(self, budget=32)
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            remaining[0].clear()
            remaining[1].clear()  # verification is done: only the classifier's model is still needed
            driver.next_ready(remaining)
            self.assertEqual(run.studio.loaded_ids(), {"gemma", "llama"})

    def test_a_skipped_stage_loads_nothing(self):
        run = Run(self, budget=21)
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            before = len(run.studio.loads())
            remaining[1].clear()  # nothing to verify
            run.work(driver, remaining)
        self.assertEqual(run.studio.loads()[before:], [])

    def test_models_that_fit_together_are_loaded_in_the_same_step(self):
        reviewers = [("a", "alpha", "reasoning"), ("b", "beta", "reasoning")]
        run = Run(self, reviewers, {"gemma": 1, "alpha": 1, "beta": 1}, budget=1)
        with run.driver() as driver:
            self.assertEqual(driver.next_ready(run.remaining()).models, frozenset({"gemma", "alpha", "beta"}))

    def test_a_loaded_models_work_runs_before_it_is_unloaded_for_another_of_the_same_stage(self):
        reviewers = [("a", "alpha", "reasoning"), ("b", "beta", "reasoning")]
        run = Run(self, reviewers, {"gemma": 1, "alpha": 1, "beta": 1}, budget=None)  # one reviewer model at a time
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)  # the checks end holding `beta`
            loads = run.studio.loads()
            self.assertEqual(driver.next_ready(remaining).models, frozenset({"gemma", "beta"}))
            self.assertEqual(run.studio.loads(), loads)  # nothing was swapped away before `beta` could run
            run.work(driver, remaining)
        self.assertEqual(run.studio.loads(), ["gemma", "alpha", "beta", "alpha"])
        run.safe()

    def test_another_model_for_the_same_stage_is_loaded_beside_one_that_is_already_there(self):
        reviewers = [("a", "alpha", "reasoning"), ("b", "beta", "reasoning")]
        run = Run(self, reviewers, {"gemma": 1, "alpha": 1, "beta": 1}, budget=1, preload=[("alpha", 8192)])
        with run.driver() as driver:
            self.assertLessEqual({"alpha", "beta"}, driver.next_ready(run.remaining()).models)

    def test_remaining_must_match_the_runs_stages_and_models(self):
        run = Run(self)
        with run.driver() as driver:
            with self.assertRaisesRegex(ValueError, "stage"):
                driver.next_ready([set()])
            with self.assertRaisesRegex(ValueError, "does not need"):
                driver.next_ready([{"stranger"}, set(), set()])


class WhatSomeoneElseLoaded(unittest.TestCase):
    def test_a_model_loaded_before_the_run_is_used_and_never_unloaded(self):
        run = Run(self, budget=32, preload=[("llama", 16384)])
        report = run.finish()
        self.assertEqual(run.studio.loads(), ["gemma", "deepseek"])
        self.assertNotIn("llama", run.studio.unloads())
        self.assertEqual((run.studio.loaded_ids(), report.left), ({"llama"}, {}))
        run.safe()

    def test_a_calling_model_loaded_before_the_run_stays(self):
        run = Run(self, preload=[("gemma", 262144)])
        run.finish()
        self.assertNotIn("gemma", run.studio.loads())
        self.assertEqual(run.studio.loaded_ids(), {"gemma"})
        run.safe()

    def test_a_model_that_appears_mid_run_counts_against_the_budget(self):
        sizes = {**EXAMPLE_SIZES, "intruder": gib(5)}
        run = Run(self, sizes=sizes, budget=32)
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)  # all three loaded: 30.66 GiB
            run.studio.load_by_hand("intruder")
            run.work(driver, remaining)
        self.assertEqual(run.studio.loaded_ids(), {"intruder"})
        self.assertTrue(any("intruder was loaded by something else" in event for event in run.events))
        self.assertEqual(run.unavailable, {})  # there is still room for one at a time
        run.safe()

    def test_what_the_run_loaded_is_unloaded_when_it_no_longer_fits(self):
        sizes = {**EXAMPLE_SIZES, "intruder": gib(5)}
        run = Run(self, sizes=sizes, budget=32)
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            run.studio.load_by_hand("intruder")
            driver.next_ready(remaining)
            self.assertLessEqual(run.studio.bytes_loaded(), gib(32))

    def test_when_it_leaves_no_room_the_reviewers_are_unavailable_and_the_run_goes_on(self):
        sizes = {**EXAMPLE_SIZES, "intruder": gib(12)}
        run = Run(self, sizes=sizes, budget=21)
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)  # ends with llama loaded: 20.09 GiB
            run.studio.load_by_hand("intruder")
            run.work(driver, remaining)
        self.assertEqual(sorted(run.unavailable), ["deepseek", "llama"])
        self.assertIn("does not fit", run.unavailable["llama"])
        self.assertIn(("reasoning", "gemma"), run.served)  # the calling model's own reviewer still runs
        run.safe()

    def test_a_model_of_unknown_size_lets_nothing_load_beside_it(self):
        sizes = {**EXAMPLE_SIZES, "mystery": 0}
        run = Run(self, sizes=sizes, budget=21)
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            run.studio.load_by_hand("mystery")
            loads = len(run.studio.loads())
            run.work(driver, remaining)
        self.assertEqual(len(run.studio.loads()), loads)
        self.assertIn("the memory mystery takes cannot be estimated: nothing is loaded beside it", run.events)

    def test_with_no_budget_it_does_not_claim_that_nothing_loads_beside_what_it_cannot_size(self):
        # With no budget no size is used: one reviewer model at a time still loads beside whatever stays loaded.
        run = Run(self, sizes={**EXAMPLE_SIZES, "mystery": 0}, budget=None)
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            run.studio.load_by_hand("mystery")
            loads = len(run.studio.loads())
            run.work(driver, remaining)
        self.assertGreater(len(run.studio.loads()), loads)
        said = [event for event in run.events if "mystery" in event]
        self.assertEqual(len(said), 2, said)  # that it appeared, and that it cannot be sized
        self.assertFalse([event for event in said if "nothing is loaded beside" in event or "against the budget" in event])
        self.assertIn("with no memory budget", said[1])

    def test_one_loaded_by_someone_else_between_the_look_and_the_load_is_theirs(self):
        run = Run(self, budget=32)

        def someone_else(message):
            if message.startswith("loading deepseek"):
                run.studio.load_by_hand("deepseek", 8192)

        run.on_event = someone_else
        report = run.finish()
        self.assertNotIn("deepseek", run.studio.unloads())
        self.assertEqual((run.studio.loaded_ids(), report.left), ({"deepseek"}, {}))
        run.safe()

    def test_a_calling_model_reloaded_with_too_little_context_stops_the_run(self):
        run = Run(self, preload=[("gemma", 32768)])
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            run.studio.drop("gemma")
            run.studio.load_by_hand("gemma", 4096)
            with self.assertRaisesRegex(m.DriverError, "calling model gemma cannot be used"):
                driver.next_ready(remaining)
        self.assertEqual(run.studio.loaded_ids(), {"gemma"})
        run.safe()

    def test_a_required_model_that_is_unloaded_mid_run_is_unavailable_and_not_loaded_by_the_run(self):
        reviewers = [*EXAMPLE_REVIEWERS[:2], ("verifier", "deepseek", "verifier", {"loadOnDemand": False}),
                     EXAMPLE_REVIEWERS[3]]
        run = Run(self, reviewers, budget=32, preload=[("deepseek", 8192)])
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            run.studio.drop("deepseek")
            run.work(driver, remaining)
        self.assertIn("loadOnDemand false", run.unavailable["deepseek"])
        self.assertNotIn("deepseek", run.studio.loads())
        self.assertIn(("classifier", "llama"), run.served)
        run.safe()


class WhatVanishes(unittest.TestCase):
    def test_a_model_the_run_loaded_that_vanishes_is_loaded_again(self):
        for lost in ("llama", "gemma"):  # a reviewer's model, and the calling model
            with self.subTest(lost):
                run = Run(self, budget=32)
                with run.driver() as driver:
                    remaining = run.remaining()
                    driver.prepare(remaining)
                    run.studio.drop(lost)
                    run.work(driver, remaining)
                self.assertEqual(run.studio.loads().count(lost), 2)
                self.assertEqual(run.studio.loaded_ids(), set())
                run.safe()

    def test_a_calling_model_loaded_by_someone_else_that_vanishes_is_loaded_by_the_run(self):
        run = Run(self, budget=32, preload=[("gemma", 16384)])
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            run.studio.drop("gemma")
            run.work(driver, remaining)
        self.assertEqual(run.studio.loads().count("gemma"), 1)
        self.assertEqual(run.studio.loaded_ids(), set())  # the run loaded it, so the run unloaded it
        run.safe()


class LoadsThatFail(unittest.TestCase):
    def test_a_load_that_works_alone_teaches_the_run_not_to_hold_that_set_again(self):
        run = Run(self, budget=32)
        run.studio.load_faults["llama"] = ["refuse"]  # beside deepseek
        together: list = []
        watch = run.studio.after_load
        run.studio.after_load = lambda model: (together.append({"llama", "deepseek"} <= run.studio.loaded_ids()), watch(model))
        report = run.finish()
        self.assertNotIn(True, together)
        self.assertEqual(run.unavailable, {})
        self.assertEqual([role for role, _model in run.served], ["reasoning", "reasoning", "verifier", "classifier"])
        self.assertTrue(any("will not hold them together again" in event for event in run.events))
        self.assertEqual(report.left, {})
        run.safe()

    def test_a_model_that_cannot_be_loaded_for_its_check_refuses_the_run(self):
        run = Run(self, budget=32)
        run.studio.load_faults["llama"] = ["refuse", "refuse"]
        with self.assertRaises(m.CheckFailed) as caught, run.driver() as driver:
            driver.prepare(run.remaining())
        self.assertIn("llama: could not load", "\n".join(caught.exception.problems))
        self.assertIn(("deepseek", 2000), run.studio.chats)  # the others are still checked
        self.assertEqual(run.studio.loaded_ids(), set())
        run.safe()

    def test_a_model_that_stops_loading_later_costs_only_its_own_reviewers(self):
        run = Run(self, budget=21)
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            run.studio.load_faults["deepseek"] = ["refuse", "refuse"]
            run.work(driver, remaining)
        self.assertIn("could not load", run.unavailable["deepseek"])
        self.assertIn(("classifier", "llama"), run.served)
        self.assertEqual(run.studio.loads().count("deepseek"), 1)  # only the one for its check
        run.safe()

    def test_a_calling_model_that_will_not_load_stops_the_run_and_leaves_nothing(self):
        run = Run(self, budget=32)
        run.studio.load_faults["gemma"] = ["refuse", "refuse"]
        with self.assertRaisesRegex(m.DriverError, "cannot load the calling model"), run.driver() as driver:
            driver.prepare(run.remaining())
        self.assertEqual(run.studio.history, [])

    def test_a_calling_model_that_loads_on_the_second_try_carries_on(self):
        run = Run(self, budget=32)
        run.studio.load_faults["gemma"] = ["refuse"]
        run.finish()
        self.assertEqual(run.studio.loaded_ids(), set())
        run.safe()

    def test_a_load_that_fails_yet_leaves_the_model_loaded_is_reported_and_never_unloaded(self):
        run = Run(self, budget=32)
        run.studio.load_faults["llama"] = ["loads-anyway"]
        report = run.finish()
        self.assertNotIn("llama", run.studio.unloads())
        self.assertEqual(run.studio.loaded_ids(), {"llama"})
        self.assertIn("may be left loaded", report.left["llama"])
        self.assertIn("load_unconfirmed", [e["event"] for e in m.read_record(run.record) if e["model"] == "llama"])
        self.assertEqual(m.left_behind(run.record, run.studio.loaded_ids()), ["llama"])
        run.safe()

    def test_a_failed_load_that_finishes_later_is_not_taken_for_someone_elses(self):
        run = Run(self, budget=21)
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            run.studio.load_faults["deepseek"] = ["refuse", "refuse"]
            remaining[0].clear()
            driver.next_ready(remaining)  # fails to load deepseek
            run.studio.load_by_hand("deepseek", 8192)  # LM Studio finishes it after all
            driver.next_ready(remaining)
        report = driver.close()
        self.assertIn("a request of this run to load it failed", report.left["deepseek"])
        self.assertNotIn("deepseek", [u for u in run.studio.unloads()[-3:]])
        self.assertIn("deepseek", run.studio.loaded_ids())


def no_answers() -> list:
    """Ways a load request ends with LM Studio not having answered it: it may still be carrying it out. New objects each
    time, since an HTTP error's body can be read only once."""
    return [TimeoutError("timed out"), ConnectionResetError("reset by peer"), urllib.error.URLError("unreachable"),
            http.client.RemoteDisconnected("closed without a reply"), ValueError("the reply is not JSON"),
            *(fake.http_error(status) for status in (408, 502, 504))]


# One model beside the calling model, so every load request for it belongs to the one load under test: with more, a retry
# that works teaches the run a set to avoid, and that brings reloads of its own.
ONE_TO_LOAD = [("general", CALLER, "reasoning"), ("second", "llama", "reasoning")]


class LoadsLMStudioNeverAnswers(unittest.TestCase):
    """After a timeout or a dropped connection the run sends no second request, and does not forget the first."""

    def unanswered_in_verification(self, run, driver):
        """A run at 21 GiB that has done its checks and reasoning, then asks for the verifier's model and gets nothing."""
        remaining = run.remaining()
        driver.prepare(remaining)
        run.studio.load_faults["deepseek"] = ["no-answer"]
        remaining[0].clear()
        run.unavailable.update(driver.next_ready(remaining).unavailable)
        return remaining

    def test_it_is_not_asked_again(self):
        for fault in no_answers():
            with self.subTest(repr(fault)):
                run = Run(self, budget=32)
                run.studio.load_faults["llama"] = [fault]
                driver = run.driver()
                with self.assertRaises(m.CheckFailed) as caught, driver:
                    driver.prepare(run.remaining())
                self.assertEqual(run.studio.requested.count("llama"), 1)
                self.assertIn("it was not asked again", "\n".join(caught.exception.problems))
                self.assertIn("never answered", driver.close().left["llama"])
                run.safe()

    def test_an_error_lm_studio_answers_with_is_tried_once_more(self):
        for status in (400, 404, 500, 503):
            with self.subTest(status):
                run = Run(self, ONE_TO_LOAD, budget=32)
                run.studio.load_faults["llama"] = [status]
                report = run.finish()
                self.assertEqual(run.studio.requested.count("llama"), 2)
                self.assertEqual((run.unavailable, report.left), ({}, {}))
                run.safe()

    def test_when_the_second_try_gets_no_answer_there_is_no_third(self):
        run = Run(self, budget=32)
        run.studio.load_faults["llama"] = ["refuse", "no-answer"]
        driver = run.driver()
        with self.assertRaises(m.CheckFailed) as caught, driver:
            driver.prepare(run.remaining())
        self.assertEqual(run.studio.requested.count("llama"), 2)
        self.assertIn("it was not asked again", "\n".join(caught.exception.problems))
        self.assertIn("never answered", driver.close().left["llama"])
        run.safe()

    def test_later_in_the_run_it_costs_only_its_own_reviewers_and_is_still_named_at_the_end(self):
        run = Run(self, budget=21)
        driver = run.driver()
        with driver:
            run.work(driver, self.unanswered_in_verification(run, driver))
        self.assertIn("it was not asked again", run.unavailable["deepseek"])
        self.assertIn(("classifier", "llama"), run.served)
        self.assertEqual(run.studio.requested.count("deepseek"), 2)  # its check's, and the one never answered
        self.assertIn("never answered", driver.close().left["deepseek"])  # though it is not there
        run.studio.finish_load("deepseek")  # LM Studio finishes it after the run has gone: the record still points at it
        self.assertEqual(m.left_behind(run.record, run.studio.loaded_ids()), ["deepseek"])
        run.safe()

    def test_one_that_finishes_while_the_run_goes_on_is_reported_and_never_unloaded(self):
        run = Run(self, budget=21)
        driver = run.driver()
        with driver:
            remaining = self.unanswered_in_verification(run, driver)
            run.studio.finish_load("deepseek")
            run.work(driver, remaining)
        self.assertTrue(any(event.startswith("MAY BE LEFT LOADED: deepseek") for event in run.events))
        self.assertIn("a request of this run to load it failed", driver.close().left["deepseek"])
        self.assertIn("deepseek", run.studio.loaded_ids())
        run.safe()  # unloading what the run was never told it loaded would be a violation

    def test_one_that_finishes_after_the_runs_last_look_is_reported(self):
        run = Run(self, budget=21)
        driver = run.driver()
        with driver:
            run.work(driver, self.unanswered_in_verification(run, driver))
            run.studio.finish_load("deepseek")
        self.assertIn("a request of this run to load it failed", driver.close().left["deepseek"])
        self.assertEqual(m.left_behind(run.record, run.studio.loaded_ids()), ["deepseek"])
        run.safe()

    def test_one_that_finished_and_is_gone_again_is_not_reported(self):
        run = Run(self, budget=21)
        driver = run.driver()
        with driver:
            remaining = self.unanswered_in_verification(run, driver)
            run.studio.finish_load("deepseek")
            driver.next_ready(remaining)  # sees it
            run.studio.drop("deepseek")
            run.work(driver, remaining)
        self.assertNotIn("deepseek", driver.close().left)

    def test_for_the_calling_model_it_stops_the_run_after_one_request(self):
        run = Run(self, budget=32)
        run.studio.load_faults["gemma"] = ["no-answer"]
        driver = run.driver()
        with self.assertRaisesRegex(m.DriverError, "cannot load the calling model gemma.*it was not asked again"), driver:
            driver.prepare(run.remaining())
        self.assertEqual(run.studio.requested, ["gemma"])
        self.assertIn("never answered", driver.close().left["gemma"])

    def test_a_look_that_fails_before_anything_is_asked_for_is_not_a_failed_load(self):
        for someone_else_loads_it in (False, True):
            with self.subTest(someone_else_loads_it=someone_else_loads_it):
                run = Run(self, ONE_TO_LOAD, budget=32)
                state = {"armed": False, "used": False}

                def lose_one_look(method, url, body, run=run, state=state, theirs=someone_else_loads_it):
                    if state["armed"] and method == "GET" and url.endswith("/api/v0/models"):
                        state.update(armed=False, used=True)
                        if theirs:
                            run.studio.load_by_hand("llama", 8192)
                        raise OSError("connection reset")

                def arm(message, state=state):
                    if message.startswith("loading llama") and not state["used"]:
                        state["armed"] = True

                run.studio.before_request = lose_one_look
                run.on_event = arm
                report = run.finish()
                self.assertTrue(state["used"])
                self.assertEqual(report.left, {})  # nothing was asked for, so nothing of the run's can turn up
                self.assertEqual(run.studio.requested.count("llama"), 0 if someone_else_loads_it else 1)
                run.safe()


class ARefusedLoadThatIsThereAfterAll(unittest.TestCase):
    """LM Studio is not known to load a model after refusing to, but nothing shows it cannot, so every failed request is
    watched until the run ends."""

    def test_one_that_is_there_by_the_retry_is_reported_and_never_unloaded(self):
        for budget in (21, 32):
            with self.subTest(budget=budget):
                run = Run(self, budget=budget)
                run.studio.load_faults["llama"] = ["refuse"]

                def turns_up(message, run=run):
                    if message.startswith("could not load llama"):
                        run.studio.load_by_hand("llama", 8192)

                run.on_event = turns_up
                report = run.finish()
                self.assertIn("may be left loaded", report.left["llama"])
                self.assertNotIn("llama", run.studio.unloads())
                self.assertEqual(m.left_behind(run.record, run.studio.loaded_ids()), ["llama"])
                run.safe()

    def refused_twice(self, before_close):
        """A run whose checks lose `llama` to two refusals; `before_close(run)` happens after its last look."""
        run = Run(self, budget=21)
        run.studio.load_faults["llama"] = ["refuse", "refuse"]
        driver = run.driver()
        with self.assertRaises(m.CheckFailed), driver:
            try:
                driver.prepare(run.remaining())
            finally:
                before_close(run)
        return run, driver.close()

    def test_one_that_is_there_only_when_the_run_ends_is_reported(self):
        run, report = self.refused_twice(lambda run: run.studio.load_by_hand("llama", 8192))
        self.assertIn("a request of this run to load it failed", report.left["llama"])
        self.assertEqual(m.left_behind(run.record, run.studio.loaded_ids()), ["llama"])
        run.safe()

    def test_one_that_never_turns_up_is_not_reported(self):
        _run, report = self.refused_twice(lambda run: None)
        self.assertEqual(report.left, {})

    def test_when_lm_studio_cannot_be_asked_at_the_end_it_is_named(self):
        def gone(run):
            def refuse_looks(method, url, body):
                if method == "GET":
                    raise OSError("connection refused")

            run.studio.before_request = refuse_looks

        _run, report = self.refused_twice(gone)
        self.assertIn("may be left loaded", report.left["llama"])


class AModelListAnsweredWithAServerError(unittest.TestCase):
    """A real LM Studio answered HTTP 500 to a list asked for just as a load started, and was well again a moment later."""

    def setUp(self):
        patched = mock.patch("time.sleep")
        patched.start()
        self.addCleanup(patched.stop)

    @staticmethod
    def errors(studio, times):
        """The next `times` requests for the model list are answered with HTTP 500. Returns how many are still to come."""
        left = [times]

        def before(method, url, body):
            if method == "GET" and url.endswith("/api/v0/models") and left[0]:
                left[0] -= 1
                raise fake.http_error(500, b"Internal Server Error")

        studio.before_request = before
        return left

    def test_on_the_look_before_a_load_it_is_not_taken_for_a_refused_load(self):
        run = Run(self, budget=32)
        armed: list = []

        def arm(message):
            if message.startswith("loading llama") and not armed:  # the loader looks next, and then loads
                armed.append(self.errors(run.studio, 1))

        run.on_event = arm
        driver = run.driver()
        with driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            self.assertEqual(run.studio.unloads(), [])  # nothing was moved out of llama's way
            run.work(driver, remaining)
        self.assertEqual(armed, [[0]])  # the error was given
        self.assertEqual(run.studio.loads(), ["gemma", "deepseek", "llama"])
        self.assertFalse([e for e in run.events if "trying once more" in e or "hold them together" in e])
        self.assertEqual((run.studio.loaded_ids(), driver.close().left, run.unavailable), (set(), {}, {}))
        run.safe()

    def test_on_the_runs_own_look_the_run_goes_on(self):
        run = Run(self, budget=21)
        driver = run.driver()
        with driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            left = self.errors(run.studio, 2)
            run.work(driver, remaining)
        self.assertEqual((left, run.unavailable, driver.close().left), ([0], {}, {}))
        self.assertEqual(run.studio.loaded_ids(), set())
        run.safe()

    def test_right_after_an_unanswered_load_the_run_goes_on_and_does_not_ask_for_the_load_again(self):
        run = Run(self, ONE_TO_LOAD, budget=32)
        run.studio.load_faults["llama"] = ["no-answer"]
        armed: list = []

        def arm(method, url, body):
            if method == "POST" and url.endswith("/api/v1/models/load") and body["model"] == "llama":
                armed.append(self.errors(run.studio, 1))  # for the look that follows the failed request

        run.studio.before_request = arm
        driver = run.driver()
        with self.assertRaises(m.CheckFailed), driver:
            driver.prepare(run.remaining())
        self.assertEqual(armed, [[0]])
        self.assertEqual(run.studio.requested.count("llama"), 1)
        self.assertIn("never answered", driver.close().left["llama"])
        run.safe()

    def test_one_that_goes_on_answering_errors_still_stops_the_run(self):
        run = Run(self, budget=32)
        driver = run.driver()
        with self.assertRaisesRegex(m.DriverError, "HTTP 500"), driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            self.errors(run.studio, 1000)
            run.work(driver, remaining)
        self.assertEqual(run.studio.loaded_ids(), set())  # what the run loaded is still unloaded
        run.safe()


class UnloadsThatFail(unittest.TestCase):
    """A model that will not unload is counted as loaded. What still fits beside it may be loaded: its memory is just never
    taken as free."""

    def test_what_would_need_the_memory_of_a_model_that_will_not_unload_is_not_loaded(self):
        for budget in (21, None):
            with self.subTest(budget=budget):
                run = Run(self, budget=budget)
                with run.driver() as driver:
                    remaining = run.remaining()
                    driver.prepare(remaining)  # ends with llama loaded
                    run.studio.unload_faults = {"llama"}
                    run.work(driver, remaining)
                    report = driver.close()
                self.assertIn("deepseek", run.unavailable)
                self.assertEqual(run.studio.loads().count("deepseek"), 1)
                self.assertIn(("classifier", "llama"), run.served)  # the stuck model is still usable
                self.assertEqual(report.left, {"llama": "it would not unload"})
                self.assertEqual(run.studio.loaded_ids(), {"llama"})
                run.safe()

    def test_beside_it_what_still_fits_is_loaded_and_nothing_more(self):
        reviewers = [("r", "stays", "reasoning"), ("v", "toobig", "verifier"), ("k", "small", "classifier")]
        sizes = {CALLER: gib(2), "stays": gib(6), "toobig": gib(5), "small": gib(1)}  # 4 GiB are free beside `stays`
        run = Run(self, reviewers, sizes, budget=12)
        with run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            run.studio.unload_faults = {"stays"}
            run.studio.drop("small")  # so that it has to be loaded while `stays` will not go
            asked = len(run.studio.requested)
            run.work(driver, remaining)
        self.assertEqual(run.studio.requested[asked:], ["small"])
        self.assertEqual(list(run.unavailable), ["toobig"])  # it would fit only if that memory were free
        self.assertIn("does not fit", run.unavailable["toobig"])
        self.assertIn(("classifier", "small"), run.served)
        self.assertEqual(driver.close().left, {"stays": "it would not unload"})
        run.safe()

    def test_a_lost_calling_model_is_loaded_again_beside_it_where_it_fits(self):
        reviewers = [("r", "a", "reasoning"), ("v", "b", "verifier"), ("k", "c", "classifier")]
        sizes = {CALLER: gib(2), "a": gib(5), "b": gib(5), "c": gib(3), "intruder": gib(6)}
        for label, budget, intruder, fits in (("no budget", None, False, True), ("room", 12, False, True),
                                              ("no room", 12, True, False)):
            with self.subTest(label):
                run = Run(self, reviewers, sizes, budget)
                with run.driver() as driver:
                    remaining = run.remaining()
                    driver.prepare(remaining)
                    run.studio.unload_faults = {"a"}
                    remaining[0].clear()
                    driver.next_ready(remaining)  # `a` has no work left, and its unload fails
                    self.assertIn("a", run.studio.loaded)
                    run.studio.drop(CALLER)
                    if intruder:
                        run.studio.load_by_hand("intruder")  # with `a`, leaves 1 GiB for a 2 GiB calling model
                    asked = run.studio.requested.count(CALLER)
                    if fits:
                        driver.next_ready(remaining)
                    else:
                        with self.assertRaisesRegex(m.DriverError, "no longer fits"):
                            driver.next_ready(remaining)
                self.assertEqual(run.studio.requested.count(CALLER) - asked, 1 if fits else 0)
                run.safe()


class Stopping(unittest.TestCase):
    def test_a_stop_before_anything_loads_nothing(self):
        run = Run(self)
        run.stop.set()
        with self.assertRaises(m.Stopped), run.driver() as driver:
            driver.prepare(run.remaining())
        self.assertEqual(run.studio.history, [])

    def test_a_stop_during_a_load_takes_effect_when_it_returns_and_unloads_it(self):
        run = Run(self, budget=32)
        run.studio.after_load = lambda model: run.stop.set() if model == "deepseek" else None
        with self.assertRaises(m.Stopped), run.driver() as driver:
            driver.prepare(run.remaining())
        self.assertEqual(run.studio.loads(), ["gemma", "deepseek"])  # nothing was loaded after the stop
        self.assertEqual(run.studio.loaded_ids(), set())
        run.safe()

    def test_a_stop_during_the_last_load_of_a_step_is_not_answered_with_ready_models(self):
        run = Run(self, budget=21)
        with self.assertRaises(m.Stopped), run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            remaining[0].clear()  # next: verification, which takes exactly one load
            run.studio.after_load = lambda model: run.stop.set()
            driver.next_ready(remaining)  # a caller given a result here would start sessions after the stop
        self.assertEqual(run.studio.loads()[-1], "deepseek")
        self.assertEqual(run.studio.loaded_ids(), set())
        run.safe()

    def test_a_stop_between_checks_sends_no_further_request(self):
        run = Run(self, budget=32)
        run.on_event = lambda message: run.stop.set() if message == "checking deepseek" else None
        with self.assertRaises(m.Stopped), run.driver() as driver:
            driver.prepare(run.remaining())
        self.assertEqual([model for model, _tokens in run.studio.chats], ["deepseek"])
        self.assertEqual(run.studio.loaded_ids(), set())

    def test_a_stop_between_stages_loads_nothing_more(self):
        run = Run(self, budget=21)
        with self.assertRaises(m.Stopped), run.driver() as driver:
            remaining = run.remaining()
            driver.prepare(remaining)
            loads = len(run.studio.loads())
            run.stop.set()
            driver.next_ready(remaining)
        self.assertEqual(len(run.studio.loads()), loads)
        self.assertEqual(run.studio.loaded_ids(), set())

    def test_ctrl_c_during_a_load_unloads_the_rest_and_reports_the_one_in_flight(self):
        run = Run(self, budget=32)
        run.studio.load_faults["llama"] = ["interrupt"]
        driver = run.driver()
        with self.assertRaises(KeyboardInterrupt), driver:
            driver.prepare(run.remaining())
        self.assertEqual(run.studio.loaded_ids(), set())
        self.assertIn("its load was interrupted", driver.close().left["llama"])
        self.assertEqual(m.left_behind(run.record, {"llama", "deepseek"}), ["llama"])

    def test_ctrl_c_as_a_load_returns_still_leaves_its_model_named(self):
        class InterruptedAsItIsFiled(dict):
            def __setitem__(self, model, loader):
                if model == "llama":
                    raise KeyboardInterrupt  # the load has returned, and the run has not yet filed it as its own
                super().__setitem__(model, loader)

        run = Run(self, budget=32)
        driver = run.driver()
        driver._ours = InterruptedAsItIsFiled()
        with self.assertRaises(KeyboardInterrupt), driver:
            driver.prepare(run.remaining())
        self.assertIn("llama", run.studio.loaded_ids())
        self.assertIn("llama", driver.close().left)

    def test_ctrl_c_just_after_a_load_is_filed_unloads_it_and_does_not_also_call_it_left(self):
        class InterruptedOnceItIsFiled(dict):
            def __setitem__(self, model, loader):
                super().__setitem__(model, loader)
                if model == "llama":
                    raise KeyboardInterrupt  # filed as the run's own, and not yet taken off the load in flight

        run = Run(self, budget=32)
        driver = run.driver()
        driver._ours = InterruptedOnceItIsFiled()
        with self.assertRaises(KeyboardInterrupt), driver:
            driver.prepare(run.remaining())
        report = driver.close()
        self.assertIn("llama", report.unloaded)
        self.assertEqual((report.left, run.studio.loaded_ids()), ({}, set()))

    def test_a_second_ctrl_c_while_closing_still_unloads_the_others(self):
        run = Run(self, budget=32)
        driver = run.driver()
        driver.prepare(run.remaining())

        def interrupt(method, url, body):
            if url.endswith("unload") and body["instance_id"].startswith("deepseek"):
                raise KeyboardInterrupt

        run.studio.before_request = interrupt
        with self.assertRaises(KeyboardInterrupt):
            driver.close()
        self.assertEqual(run.studio.loaded_ids(), {"deepseek"})
        self.assertIn("deepseek", driver.close().left)

    def test_closing_twice_unloads_once(self):
        run = Run(self, budget=32)
        driver = run.driver()
        driver.prepare(run.remaining())
        first = driver.close()
        unloads = len(run.studio.unloads())
        self.assertIs(driver.close(), first)
        self.assertEqual(len(run.studio.unloads()), unloads)


class TheRecord(unittest.TestCase):
    def test_a_load_is_written_down_before_it_is_asked_for(self):
        run = Run(self, budget=32)
        seen: list = []

        def look(method, url, body):
            if url.endswith("/api/v1/models/load"):
                last = m.read_record(run.record)[-1]
                seen.append((last["event"], last["model"] == body["model"]))

        run.studio.before_request = look
        run.finish()
        self.assertEqual(seen, [("loading", True)] * 3)

    def test_a_record_that_cannot_be_written_stops_the_run_before_any_load(self):
        run = Run(self, budget=32)
        run.record = run.record.parent  # a folder: it cannot be appended to
        with self.assertRaisesRegex(m.DriverError, "cannot write the run's record"), run.driver() as driver:
            driver.prepare(run.remaining())
        self.assertEqual(run.studio.history, [])

    def test_what_a_killed_run_may_have_left(self):
        run = Run(self)
        record = m.RunRecord(run.record)
        for event, model in [("loading", "a"), ("loading", "b"), ("loaded", "b"), ("loading", "c"), ("loaded", "c"),
                             ("unloaded", "c"), ("found_loaded", "d"), ("loading", "e"), ("load_failed", "e"),
                             ("loaded", "f"), ("unload_failed", "f"), ("loaded", "g"), ("vanished", "g")]:
            record.write(event, model)
        with open(run.record, "a", encoding="utf-8") as handle:
            handle.write('{"event": "loading", "mod')  # cut short by the kill
        everything = set("abcdefg")
        # `e` too: a load that failed may still finish.
        self.assertEqual(m.left_behind(run.record, everything), ["a", "b", "e", "f"])
        self.assertEqual(m.left_behind(run.record, {"b", "z"}), ["b"])
        self.assertEqual(m.left_behind(run.record.with_name("none.jsonl"), everything), [])

    def test_a_url_with_a_password_gets_no_request_and_leaves_no_record_of_it(self):
        run = Run(self, budget=32)
        driver = m.ModelDriver(run.inventory, "http://admin:hunter2@localhost:1234/v1", record_path=run.record,
                               estimator=fake.estimator, http=run.studio, on_event=run._event)
        with self.assertRaisesRegex(m.DriverError, "not supported") as caught, driver:
            driver.prepare(run.remaining())
        self.assertEqual((run.studio.requested, run.record.exists()), ([], False))
        self.assertNotIn("hunter2", "\n".join([str(caught.exception), *run.events]))

    def test_every_line_is_json(self):
        run = Run(self, budget=21)
        run.finish()
        for line in run.record.read_text(encoding="utf-8").splitlines():
            self.assertIn("event", json.loads(line))


class RandomTrouble(unittest.TestCase):
    """Many runs in which loads and unloads fail, some load requests get no answer and finish later (even after the run),
    and models come and go at random. Whatever happens, the run must end, must never unload what it did not load, load past
    the budget or ask again for a load that had no answer, and must leave nothing it asked for that it does not report."""

    finished_late = 0

    def one_run(self, seed):
        rng = random.Random(seed)
        names = ["alpha", "beta", "gamma", "delta"][: rng.randint(1, 4)]
        sizes = {CALLER: gib(rng.randint(1, 4)), **{name: gib(rng.randint(1, 8)) for name in names},
                 "intruder": gib(rng.randint(1, 8))}
        reviewers = []
        for role in ("reasoning", "verifier", "classifier"):
            for number in range(rng.randint(1 if role == "reasoning" else 0, 2)):
                reviewers.append((f"{role}-{number}", rng.choice([*names, CALLER]), role))
        budget = rng.choice([None, rng.randint(8, 30)])
        try:
            run = Run(self, reviewers, sizes, budget)
        except memory.PlanRefused:
            return False
        for model in sizes:
            if model != "intruder" and rng.random() < 0.3:
                run.studio.load_faults[model] = [rng.choice(["refuse", "refuse", "no-answer", "loads-anyway", None])
                                                 for _ in range(rng.randint(1, 3))]
        stubborn = {model for model in sizes if rng.random() < 0.1}
        driver = run.driver()

        def finish_some(chance):
            for model in sorted(run.studio.pending):
                if rng.random() < chance:
                    run.studio.finish_load(model)
                    self.finished_late += 1

        def trouble(step):
            finish_some(0.3)
            if rng.random() < 0.2 and run.studio.loaded:
                run.studio.drop(rng.choice(sorted(run.studio.loaded)))
            if rng.random() < 0.15 and "intruder" not in run.studio.loaded:
                run.studio.load_by_hand("intruder")
            if rng.random() < 0.15:
                run.studio.unload_faults = set(stubborn)

        try:
            with driver:
                remaining = run.remaining()
                driver.prepare(remaining)
                run.work(driver, remaining, trouble)
                finish_some(0.5)  # after the run's last look
        except m.CheckFailed:
            pass
        except m.DriverError as exc:
            self.assertNotIn("stopped making progress", str(exc))
        report = driver.close()
        finish_some(1.0)  # after the run has gone
        run.safe()
        # Whatever is still loaded was loaded by someone else, or is in the report.
        for model, held in run.studio.loaded.items():
            if held["ours"] or held.get("requested"):
                self.assertIn(model, report.left, f"{model} was left loaded and not reported")
        self.assertLessEqual(set(driver.owned), set(report.left) | set())
        return True

    def test_every_run_ends_safely(self):
        ran = 0
        for seed in range(700):
            with self.subTest(seed=seed):
                ran += bool(self.one_run(seed))
        self.assertGreater(ran, 400)  # most cases must really run, or this proves little
        self.assertGreater(self.finished_late, 100)  # and loads must really finish late


class TheModelChecks(unittest.TestCase):
    def http(self, reply):
        def call(method, url, body, timeout):
            self.asked = (method, url, body)
            if isinstance(reply, BaseException):
                raise reply
            return reply

        return call

    def test_a_model_that_ends_its_turn_passes(self):
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}
        self.assertIsNone(m.check_ends_turn(URL, "a", 40, self.http(reply)))
        self.assertEqual((self.asked[0], self.asked[1]), ("POST", f"{URL}/chat/completions"))
        self.assertEqual((self.asked[2]["model"], self.asked[2]["max_tokens"], self.asked[2]["temperature"]), ("a", 40, 0))

    def test_a_model_that_runs_to_the_limit_is_explained(self):
        reply = {"choices": [{"finish_reason": "length", "message": {"content": "ok ok ok " * 50}}]}
        problem = m.check_ends_turn(URL, "a", 40, self.http(reply))
        self.assertIn("did not end its turn", problem or "")
        self.assertIn("-Instruct", problem or "")
        self.assertLess(len(problem or ""), 500)

    def test_a_failed_request_and_a_reply_of_another_shape_are_problems(self):
        token = "sk-" + "a1B2" * 12
        error = urllib.error.HTTPError(URL, 400, "bad", {}, io.BytesIO(f"no such model, key {token}".encode()))
        problem = m.check_ends_turn(URL, "a", 40, self.http(error))
        self.assertIn("could not check", problem or "")
        self.assertIn("HTTP 400", problem or "")
        self.assertNotIn(token, problem or "")
        for reply in ({}, {"choices": []}, [], "text"):
            self.assertIn("could not check", m.check_ends_turn(URL, "a", 40, self.http(reply)) or "", repr(reply))

    def test_a_classifier_must_give_a_probability(self):
        self.assertIsNone(m.check_yes_no(URL, "a", says_yes))
        for kind, detail, words in [("no_probabilities", None, "no token probabilities"),
                                    ("no_answer", "'' 99%", "cannot be a classifier"),
                                    ("timeout", None, "could not ask it a yes/no question: timeout"),
                                    (None, None, "unknown")]:
            problem = m.check_yes_no(URL, "a", lambda *a, kind=kind, detail=detail: (None, (kind, detail)))
            self.assertIn(words, problem or "", kind)

        def broken(*a):
            raise ImportError("no openai")

        self.assertIn("could not ask", m.check_yes_no(URL, "a", broken) or "")

    def test_the_classifier_question_is_limited_by_the_reviewers_request_timeout(self):
        name = "CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS"
        with mock.patch.dict(os.environ, {name: "450", "CLAUDE_RUNWAY_LMSTUDIO_TIMEOUT_SECONDS": "7"}), \
                mock.patch("lmstudio_client.build_client") as build, \
                mock.patch("openai_lib.yes_probability", return_value=0.9):
            self.assertIsNone(m.check_yes_no(URL, "a"))
        build.assert_called_once_with(URL, timeout=450)

    def test_which_checks_each_role_gets(self):
        asked: list = []
        caps: list = []

        def http(method, url, body, timeout):
            caps.append(body["max_tokens"])
            return {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}

        check = m.model_checker(URL, http, lambda *a: asked.append(a[1]) or (0.9, (None, None)))
        for roles, cap, classifies in [(("reasoning",), 2000, False), (("verifier",), 2000, False),
                                       (("understand",), 2000, False),
                                       (("caller", "reasoning"), 2000, False), (("classifier",), 40, True),
                                       (("reasoning", "classifier"), 2000, True)]:
            asked.clear()
            caps.clear()
            self.assertIsNone(check("a", memory.ModelNeed("a", roles, True, None)))
            self.assertEqual((caps, bool(asked)), ([cap], classifies), roles)

    def test_the_checks_send_the_reasoning_effort_of_the_reviewers_on_the_model(self):
        sent: list = []
        asked: list = []

        def http(method, url, body, timeout):
            sent.append(body.get("reasoning_effort"))
            return {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}

        check = m.model_checker(URL, http, lambda *a, **kw: asked.append(kw.get("reasoning_effort")) or (0.9, (None, None)))
        need = memory.ModelNeed("a", ("reasoning", "classifier"), True, None,
                                (("reasoning", None), ("classifier", "none")))
        self.assertIsNone(check("a", need))
        self.assertEqual(sent, [None, "none"])  # once for each distinct setting
        self.assertEqual(asked, ["none"])  # the classifier's own, not the reasoning reviewer's

    def test_a_classifier_that_does_not_end_its_turn_is_not_also_asked_yes_or_no(self):
        asked: list = []
        http = self.http({"choices": [{"finish_reason": "length", "message": {}}]})
        check = m.model_checker(URL, http, lambda *a: asked.append(1) or (0.9, (None, None)))
        self.assertIsNotNone(check("a", memory.ModelNeed("a", ("classifier",), True, None)))
        self.assertEqual(asked, [])

    def test_every_failed_check_is_reported(self):
        run = Run(self, budget=32)
        run.studio.finish_reasons = {"llama": "length", "deepseek": "length"}
        with self.assertRaises(m.CheckFailed) as caught, run.driver() as driver:
            driver.prepare(run.remaining())
        self.assertEqual(len(caught.exception.problems), 2)
        self.assertEqual(run.studio.loaded_ids(), set())


class TheStuckChecksModelIsHeld(unittest.TestCase):
    def test_it_is_loaded_once_stays_through_the_run_and_is_unloaded_at_the_end(self):
        sizes = {"gemma": gib(2), "llama": gib(11), "deepseek": gib(10), "check": gib(3)}
        run = Run(self, sizes=sizes)
        data = fake.reviewers_data(EXAMPLE_REVIEWERS)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name in ("system.md", "message.md"):
            (Path(folder.name) / name).write_text("x", encoding="utf-8")
        data["stuckCheck"] = {"model": "check", "promptFile": "system.md", "messageFile": "message.md", "loadOnDemand": True,
                              "contextLength": 8192}
        run.demand = memory.demand_from_config(validate_reviewers(data, base_dir=folder.name), CALLER)
        run.inventory = memory.survey(run.demand, run.budget, memory.list_models(URL, run.studio), fake.estimator)
        during = []
        report = run.finish(lambda step: during.append("check" in run.studio.loaded))
        self.assertEqual([during[0], all(during[1:])], [True, True])
        self.assertEqual(report.left, {})
        self.assertIn("check", report.unloaded)
        self.assertNotIn("check", run.studio.loaded)
        self.assertEqual(sum(1 for message in run.events if message.startswith("loading check")), 1)
        run.safe()


if __name__ == "__main__":
    unittest.main()
