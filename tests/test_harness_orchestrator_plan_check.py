#!/usr/bin/env python3
"""Tests for harness/orchestrator/plan_check.py: the script that previews, and tries out, a model load plan.

A fake LM Studio; no network. A model's size is the fake's file size plus 1 GiB for each 16,384 tokens of context.

Stdlib-only (unittest, no pytest).

    .venv/bin/python -m unittest discover -s tests
"""

import json
import random
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SCRIPT = REPO_ROOT / "harness" / "orchestrator" / "plan_check.py"
for _directory in (TESTS_DIR, REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import fake_lmstudio_harness as fake  # noqa: E402
import codebase_reviewer_memory_lib as memory  # noqa: E402
import codebase_reviewer_models_lib as models  # noqa: E402
import plan_check  # noqa: E402
from fake_lmstudio_harness import CALLER, EXAMPLE_REVIEWERS, EXAMPLE_SIZES, URL, gib  # noqa: E402


class PlanCheck(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.reviewers = self.folder / "reviewers.json"
        self.reviewers.write_text(json.dumps(fake.reviewers_data(EXAMPLE_REVIEWERS)), encoding="utf-8")
        self.record = self.folder / "record.jsonl"
        self.studio = fake.FakeLMStudio(EXAMPLE_SIZES)
        self.lines: list = []

    def run_it(self, *arguments, env=None, record=True, **options):
        extra = ["--record", str(self.record)] if record and "--apply" in arguments else []
        code = plan_check.main(
            [str(self.reviewers), "--caller", CALLER, "--lmstudio-url", URL, *arguments, *extra],
            env=env or {}, http=self.studio, which=lambda name: None, run=lambda command, timeout: None,
            out=self.lines.append, **options)
        self.text = "\n".join(self.lines)
        return code

    # -- the preview -------------------------------------------------------------

    def test_the_preview_says_what_it_would_do_and_loads_nothing(self):
        self.assertEqual(self.run_it("--memory-gb", "22", "--reviews", "6"), 0, self.text)
        for part in ("budget: 22.00 GiB (--memory-gb)", "calling model: gemma", "gemma: 9.95 GiB;",
                     "stays loaded: calling model", "llama: 11.64 GiB; reasoning, classifier; context 8192",
                     "1. before reasoning: load llama", "unload llama; load deepseek",
                     "3 load(s), 34.35 GiB loaded in all, for the first review", "each stage has only its own models loaded",
                     "sessions for 6 review(s): reasoning 12, verifier 6, classifier 6", "preview only: nothing was loaded"):
            self.assertIn(part, self.text)
        self.assertEqual(self.studio.history, [])

    def test_with_room_for_all_a_later_stages_model_is_still_not_loaded_early(self):
        self.assertEqual(self.run_it("--memory-gb", "64"), 0, self.text)
        self.assertIn("1. before reasoning: load llama\n", self.text)
        self.assertIn("3 load(s)", self.text)

    def test_the_files_context_is_used_for_the_calling_model_it_names_and_for_no_other(self):
        for named, context in ((CALLER, 65536), ("someone-else", memory.CALLER_CONTEXT)):
            with self.subTest(named=named):
                self.lines.clear()
                data = {**fake.reviewers_data(EXAMPLE_REVIEWERS), "agents": {"pi": {"model": named, "contextLength": 65536}}}
                self.reviewers.write_text(json.dumps(data), encoding="utf-8")
                self.assertEqual(self.run_it("--memory-gb", "64"), 0, self.text)
                line = next(line for line in self.text.splitlines() if "stays loaded: calling model" in line)
                self.assertIn(f"context {context}", line)

    def test_without_caller_the_files_calling_model_is_planned(self):
        data = {**fake.reviewers_data(EXAMPLE_REVIEWERS), "agents": {"pi": {"model": CALLER, "contextLength": 65536}}}
        self.reviewers.write_text(json.dumps(data), encoding="utf-8")
        code = plan_check.main([str(self.reviewers), "--lmstudio-url", URL, "--memory-gb", "64"], env={}, http=self.studio,
                               which=lambda name: None, run=lambda command, timeout: None, out=self.lines.append)
        text = "\n".join(self.lines)
        self.assertEqual(code, 0, text)
        self.assertIn(f"calling model: {CALLER} (loaded first and held for the whole run)", text)
        line = next(line for line in text.splitlines() if "stays loaded: calling model" in line)
        self.assertIn("context 65536", line)

    def test_with_no_caller_given_or_in_the_file_it_says_so_and_asks_lm_studio_nothing(self):
        def http(*arguments, **options):
            self.fail("LM Studio was asked")

        code = plan_check.main([str(self.reviewers), "--lmstudio-url", URL], env={}, http=http, out=self.lines.append)
        self.assertEqual(code, 2, self.lines)
        self.assertEqual(self.lines, ["error: no calling model: give --caller, or name one in the file's agents.pi.model"])

    def shown_plan(self) -> str:
        """The preview's plan: from its heading to the count of loads."""
        return self.text[self.text.index("plan (the models"):self.text.index(" load(s), ")].split("\n", 1)[1]

    def write_reviewers(self, reviewers: list) -> None:
        self.reviewers.write_text(json.dumps(fake.reviewers_data(reviewers)), encoding="utf-8")

    def test_the_preview_says_which_work_runs_while_each_set_is_loaded(self):
        self.assertEqual(self.run_it("--memory-gb", "22", "--reviews", "6"), 0, self.text)
        self.assertEqual(self.shown_plan().rsplit("\n", 1)[0], "\n".join([
            "  1. before reasoning: load llama",
            # The calling model's own reviewer is not in the plan: it still shows.
            "       runs: 2 reasoning session(s): general on gemma, second on llama",
            "  2. before verifier: unload llama; load deepseek",
            "       runs: 1 verifier session(s): verifier on deepseek",
            "  3. before classifier: unload deepseek; load llama",
            "       runs: 1 classifier session(s): classifier on llama"]))



    def test_with_nothing_to_load_the_work_is_still_listed(self):
        for model in ("llama", "deepseek"):
            self.studio.load_by_hand(model, 8192)
        self.assertEqual(self.run_it("--memory-gb", "64"), 0, self.text)
        self.assertIn("\n".join([
            "  nothing to load: every model it needs stays loaded",
            "       runs: 2 reasoning session(s): general on gemma, second on llama",
            "       runs: 1 verifier session(s): verifier on deepseek",
            "       runs: 1 classifier session(s): classifier on llama",
            "0 load(s)"]), self.text)

    def test_a_stage_only_a_model_that_stays_works_in_shows_under_the_set_loaded_then(self):
        self.studio = fake.FakeLMStudio({CALLER: gib(1), "alpha": gib(1), "beta": gib(1)})
        self.write_reviewers([("a", "alpha", "reasoning"), ("v", CALLER, "verifier"), ("c", "beta", "classifier")])
        self.assertEqual(self.run_it("--memory-gb", "4"), 0, self.text)
        self.assertIn("\n".join([
            "  1. before reasoning: load alpha",
            "       runs: 1 reasoning session(s): a on alpha",
            "  2. before verifier: unload alpha",
            "       runs: 1 verifier session(s): v on gemma",
            "  3. before classifier: load beta",
            "       runs: 1 classifier session(s): c on beta"]), self.text)

    def test_a_stage_that_needs_two_sets_shows_its_sessions_under_each(self):
        self.studio = fake.FakeLMStudio({CALLER: gib(1), "alpha": gib(1), "beta": gib(1)})
        self.write_reviewers([("a", "alpha", "reasoning"), ("a2", "alpha", "reasoning"), ("b", "beta", "reasoning")])
        self.assertEqual(self.run_it("--memory-gb", "4", "--reviews", "3"), 0, self.text)
        self.assertIn("2 reasoning session(s): a on alpha, a2 on alpha", self.text)
        self.assertIn("1 reasoning session(s): b on beta", self.text)

    def test_every_piece_of_work_is_shown_exactly_once_and_in_stage_order(self):
        rng = random.Random(223)
        shown = 0
        for number in range(500):
            names = ["alpha", "beta", "gamma", "delta"][: rng.randint(1, 4)]
            sizes = {CALLER: gib(rng.randint(1, 3)), **{name: gib(rng.randint(1, 6)) for name in names}}
            reviewers = [(f"{role}-{count}", rng.choice([*names, CALLER]), role)
                         for role in ("reasoning", "verifier", "classifier")
                         for count in range(rng.randint(1 if role == "reasoning" else 0, 3))]
            studio = fake.FakeLMStudio(sizes)
            for name in names:
                if rng.random() < 0.2:
                    studio.load_by_hand(name, 8192)
            demand = memory.demand_from_config(fake.config(reviewers), CALLER)
            budget = memory.Budget(None if rng.random() < 0.2 else gib(rng.randint(6, 30)), "test")
            try:
                inventory = memory.survey(demand, budget, memory.list_models(URL, studio), fake.estimator)
            except memory.PlanRefused:
                continue
            shown += 1
            with self.subTest(case=number):
                _names, plan = models.preview(inventory)
                sets = plan_check.work_by_phase(inventory, plan)
                self.assertEqual(len(sets), len(plan.phases) + 1)
                everything = [(index, model) for index, stage in enumerate(demand.stages) for model in stage.models]
                self.assertEqual(sorted(pair for work in sets for pair in work), sorted(everything))
                stages = [index for work in sets for index, _model in work]
                self.assertEqual(stages, sorted(stages))
        self.assertGreater(shown, 300)

    def test_the_budget_can_come_from_the_variable(self):
        self.assertEqual(self.run_it(env={memory.BUDGET_ENV_VAR: "32"}), 0, self.text)
        self.assertIn(f"budget: 32.00 GiB ({memory.BUDGET_ENV_VAR})", self.text)

    def test_with_no_budget_it_says_so(self):
        self.assertEqual(self.run_it(system="Linux", machine="x86_64"), 0, self.text)
        self.assertIn("budget: none (no memory budget could be detected: one reviewer model at a time)", self.text)

    def test_a_model_loaded_now_that_the_run_does_not_use_is_listed(self):
        self.studio.sizes["embedder"] = gib(0.5)
        self.studio.load_by_hand("embedder", 2048)
        self.assertEqual(self.run_it("--memory-gb", "32"), 0, self.text)
        self.assertIn("loaded now and not used by the run", self.text)
        self.assertIn("embedder: 0.62 GiB", self.text)  # with its 2048 tokens

    # -- carrying it out -----------------------------------------------------------

    def test_apply_does_what_the_preview_said_and_leaves_things_as_they_were(self):
        for budget, loads in (("22", 3), ("64", 3)):
            with self.subTest(budget=budget):
                self.setUp()
                self.assertEqual(self.run_it("--memory-gb", budget, "--apply"), 0, self.text)
                self.assertIn(f"loads carried out (without the calling model): {loads}", self.text)
                self.assertIn("at the end, as before it started: nothing", self.text)
                self.assertIn("ready for reasoning: LM Studio matches", self.text)
                self.assertNotIn("MISMATCH", self.text)
                self.assertEqual((self.studio.loaded_ids(), self.studio.violations), (set(), []))

    def test_what_was_loaded_before_is_still_loaded_after(self):
        self.studio.load_by_hand("deepseek", 8192)
        self.assertEqual(self.run_it("--memory-gb", "64", "--apply"), 0, self.text)
        self.assertIn("at the end, as before it started: deepseek", self.text)
        self.assertEqual(self.studio.loaded_ids(), {"deepseek"})

    def test_without_record_it_makes_one_and_says_where(self):
        self.assertEqual(self.run_it("--memory-gb", "32", "--apply", record=False), 0, self.text)
        where = Path(self.text.split("carrying it out (record: ")[1].split(")")[0])
        self.addCleanup(lambda: (where.unlink(missing_ok=True), where.parent.rmdir()))
        self.assertTrue(where.is_file())

    def test_loads_that_differ_from_the_preview_are_a_mismatch(self):
        self.studio.load_faults["llama"] = ["refuse", "refuse"]  # so the run gives it up, and loads less than planned
        self.assertEqual(self.run_it("--memory-gb", "32", "--apply"), 1, self.text)
        self.assertIn("MISMATCH: the loads differ from the preview", self.text)

    def test_a_model_left_loaded_is_a_mismatch_and_is_named(self):
        self.studio.load_faults["llama"] = ["loads-anyway"]
        self.assertEqual(self.run_it("--memory-gb", "32", "--apply"), 1, self.text)
        self.assertIn("llama: may be left loaded", self.text)

    def test_something_else_still_loaded_at_the_end_is_a_mismatch_even_when_the_loads_match(self):
        self.studio.sizes["extra"] = gib(0.1)  # small enough to fit beside everything, so the plan does not change

        def someone_else(model):
            if model == "llama":  # the last load of this plan
                self.studio.load_by_hand("extra")

        self.studio.after_load = someone_else
        self.assertEqual(self.run_it("--memory-gb", "32", "--apply"), 1, self.text)
        self.assertNotIn("the loads differ", self.text)
        self.assertIn("at the end: extra; before it started: nothing", self.text)

    def test_when_lm_studio_has_something_else_than_the_driver_believes_it_says_so(self):
        inventory = memory.survey(memory.demand_from_config(fake.config(EXAMPLE_REVIEWERS), CALLER),
                                  memory.Budget(gib(32), "test"), memory.list_models(URL, self.studio), fake.estimator)
        out: list = []
        with models.ModelDriver(inventory, URL, record_path=self.record, estimator=fake.estimator, http=self.studio) as driver:
            matched = plan_check.apply_plan(driver, inventory, lambda: frozenset({"something-else"}), out.append)
        self.assertFalse(matched)
        self.assertIn("MISMATCH: LM Studio has something-else", "\n".join(out))

    def test_a_stop_ends_it_with_everything_unloaded(self):
        stop = threading.Event()
        self.studio.after_load = lambda model: stop.set() if model == "deepseek" else None
        self.assertEqual(self.run_it("--memory-gb", "32", "--apply", stop=stop), 3, self.text)
        self.assertIn("stopped", self.text)
        self.assertEqual(self.studio.loaded_ids(), set())

    def test_ctrl_c_ends_it_and_names_the_load_in_flight(self):
        self.studio.load_faults["llama"] = ["interrupt"]
        self.assertEqual(self.run_it("--memory-gb", "32", "--apply"), 3, self.text)
        self.assertIn("llama: may be left loaded: its load was interrupted", self.text)
        self.assertEqual(self.studio.loaded_ids(), set())

    def test_a_calling_model_that_will_not_load_could_not_run(self):
        self.studio.load_faults[CALLER] = ["refuse", "refuse"]
        self.assertEqual(self.run_it("--memory-gb", "32", "--apply"), 2, self.text)
        self.assertIn("cannot load the calling model", self.text)

    # -- what stops it before it starts ---------------------------------------------

    def test_a_run_that_cannot_fit_is_refused_with_the_reason_and_nothing_loads(self):
        self.assertEqual(self.run_it("--memory-gb", "19.8", "--apply"), 2, self.text)
        self.assertIn("the run is refused; nothing was loaded:", self.text)
        self.assertIn("llama (11.64 GiB) does not fit", self.text)
        self.assertEqual(self.studio.history, [])

    def test_a_calling_model_without_tool_use_is_refused_with_where_it_was_chosen(self):
        self.studio.capabilities[CALLER] = []
        self.assertEqual(self.run_it("--memory-gb", "22"), 2, self.text)
        self.assertIn(f"{CALLER!r} (agents.pi.model, or --caller of plan_check.py) does not report 'tool_use'", self.text)

    def test_bad_input_could_not_run(self):
        self.record.write_text("old\n", encoding="utf-8")
        for arguments, env, words in [(("--reviews", "0"), None, "--reviews must be 1 or more"),
                                      (("--memory-gb", "0"), None, "--memory-gb must be a number"),
                                      ((), {memory.BUDGET_ENV_VAR: "lots"}, memory.BUDGET_ENV_VAR),
                                      (("--apply",), None, "already exists")]:
            with self.subTest(words):
                self.lines.clear()
                self.assertEqual(self.run_it(*arguments, env=env), 2, self.text)
                self.assertIn(words, self.text)
        self.assertEqual(self.studio.history, [])

    def test_a_url_with_a_password_is_refused_and_nothing_is_asked_loaded_or_written(self):
        asked: list = []
        self.studio.before_request = lambda method, url, body: asked.append(url)
        url = "http://admin:hunter2@localhost:1234/v1"
        self.assertEqual(self.run_it("--memory-gb", "32", "--apply", "--lmstudio-url", url), 2, self.text)
        self.assertIn("not supported", self.text)
        self.assertNotIn("hunter2", self.text)
        self.assertEqual((asked, self.record.exists()), ([], False))

    def test_a_record_that_cannot_be_read_back_does_not_stop_the_end_from_being_checked(self):
        unreadable = PermissionError(13, "Permission denied")
        with mock.patch.object(plan_check.models, "read_record", side_effect=unreadable):
            self.assertEqual(self.run_it("--memory-gb", "64", "--apply"), 2, self.text)
        self.assertIn("could not read the run's record back", self.text)
        self.assertIn("at the end, as before it started: nothing", self.text)

    def test_a_bad_or_missing_reviewers_file(self):
        for content in ("{not json", json.dumps({"reviewers": []}), None):
            with self.subTest(content=content):
                self.lines.clear()
                if content is None:
                    self.reviewers.unlink()
                else:
                    self.reviewers.write_text(content, encoding="utf-8")
                self.assertEqual(self.run_it("--memory-gb", "32"), 2, self.text)
                self.assertIn("error:", self.text)

    def test_an_unreachable_lm_studio_could_not_run(self):
        def refused(method, url, body):
            raise OSError("connection refused")

        self.studio.before_request = refused
        self.assertEqual(self.run_it("--memory-gb", "32"), 2, self.text)
        self.assertIn("is LM Studio's server running?", self.text)

    def test_it_runs_as_a_script(self):
        done = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=60,
                              check=False, cwd=self.folder)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("--memory-gb", done.stdout)


if __name__ == "__main__":
    unittest.main()
