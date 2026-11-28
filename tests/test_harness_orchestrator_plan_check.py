#!/usr/bin/env python3
"""Tests for harness/orchestrator/plan_check.py: the script that previews, and tries out, a model load plan.

A fake LM Studio and a fake `lms`; no network.

Stdlib-only (unittest, no pytest).

    .venv/bin/python -m unittest discover -s tests
"""

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SCRIPT = REPO_ROOT / "harness" / "orchestrator" / "plan_check.py"
for _directory in (TESTS_DIR, REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import fake_lmstudio_harness as fake  # noqa: E402
import orchestrator_memory as memory  # noqa: E402
import orchestrator_models as models  # noqa: E402
import plan_check  # noqa: E402
from fake_lmstudio_harness import CALLER, EXAMPLE_REVIEWERS, EXAMPLE_SIZES, GIB, URL, gib  # noqa: E402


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

    def lms(self, command, timeout):
        """`lms load <model> --estimate-only`: the fake's file size, printed on stderr as the real one does."""
        model = command[2]
        text = f"Model: {model}\nEstimated Total Memory: {self.studio.sizes[model] / GIB:.2f} GiB\nConfidence: LOW\n"
        return subprocess.CompletedProcess(command, 0, "", text)

    def run_it(self, *arguments, env=None, record=True, **options):
        extra = ["--record", str(self.record)] if record and "--apply" in arguments else []
        code = plan_check.main(
            [str(self.reviewers), "--caller", CALLER, "--lmstudio-url", URL, *arguments, *extra],
            env=env or {}, http=self.studio, which=lambda name: "/usr/bin/lms" if name == "lms" else None, run=self.lms,
            checker=options.pop("checker", models.model_checker(URL, self.studio, lambda *a: (0.9, (None, None)))),
            out=self.lines.append, **options)
        self.text = "\n".join(self.lines)
        return code

    # -- the preview -------------------------------------------------------------

    def test_the_preview_says_what_it_would_do_and_loads_nothing(self):
        self.assertEqual(self.run_it("--memory-gb", "21", "--reviews", "6"), 0, self.text)
        for part in ("budget: 21.00 GiB (--memory-gb)", "calling model: gemma", "lms estimate, LOW confidence",
                     "stays loaded: calling model", "reasoning, classifier; context 8192",
                     "1. before model checks: load deepseek", "unload deepseek; load llama",
                     "4 load(s), 43.42 GiB loaded in all", "not everything fits at once",
                     "sessions for 6 review(s): reasoning 12, verifier 6, classifier 6", "preview only: nothing was loaded"):
            self.assertIn(part, self.text)
        self.assertEqual((self.studio.history, self.studio.chats), ([], []))

    def test_with_room_for_all_the_preview_loads_each_once(self):
        self.assertEqual(self.run_it("--memory-gb", "32"), 0, self.text)
        self.assertIn("1. before model checks: load deepseek, llama", self.text)
        self.assertIn("2 load(s)", self.text)
        self.assertIn("everything fits at once", self.text)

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
        self.assertIn("embedder: 0.50 GiB", self.text)

    # -- carrying it out -----------------------------------------------------------

    def test_apply_does_what_the_preview_said_and_leaves_things_as_they_were(self):
        for budget, loads in (("21", 4), ("32", 2)):
            with self.subTest(budget=budget):
                self.setUp()
                self.assertEqual(self.run_it("--memory-gb", budget, "--apply"), 0, self.text)
                self.assertIn(f"loads carried out (without the calling model): {loads}", self.text)
                self.assertIn("at the end, as before it started: nothing", self.text)
                self.assertIn("after the model checks: LM Studio matches", self.text)
                self.assertNotIn("MISMATCH", self.text)
                self.assertEqual((self.studio.loaded_ids(), self.studio.violations), (set(), []))

    def test_what_was_loaded_before_is_still_loaded_after(self):
        self.studio.load_by_hand("deepseek", 8192)
        self.assertEqual(self.run_it("--memory-gb", "32", "--apply"), 0, self.text)
        self.assertIn("at the end, as before it started: deepseek", self.text)
        self.assertEqual(self.studio.loaded_ids(), {"deepseek"})

    def test_without_record_it_makes_one_and_says_where(self):
        self.assertEqual(self.run_it("--memory-gb", "32", "--apply", record=False), 0, self.text)
        where = Path(self.text.split("carrying it out (record: ")[1].split(")")[0])
        self.addCleanup(lambda: (where.unlink(missing_ok=True), where.parent.rmdir()))
        self.assertTrue(where.is_file())

    def test_a_failed_check_is_listed_and_everything_is_unloaded(self):
        self.studio.finish_reasons = {"llama": "length"}
        self.assertEqual(self.run_it("--memory-gb", "21", "--apply"), 1, self.text)
        self.assertIn("model checks failed:", self.text)
        self.assertIn("llama did not end its turn", self.text)
        self.assertNotIn("the loads differ", self.text)  # a run cut short is not held to the preview
        self.assertIn("at the end, as before it started: nothing", self.text)

    def test_loads_that_differ_from_the_preview_are_a_mismatch(self):
        self.studio.load_faults["llama"] = ["refuse"]  # so the run unloads, retries and learns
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
        with models.ModelDriver(inventory, URL, record_path=self.record, estimator=fake.estimator, http=self.studio,
                                checker=lambda model, need: None) as driver:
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
        self.assertIn("llama (11.14 GiB) does not fit", self.text)
        self.assertEqual(self.studio.history, [])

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
