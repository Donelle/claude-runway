#!/usr/bin/env python3
"""Tests for libs/codebase_reviewer_memory_lib.py: what a run needs, what each model takes, and what it may use.

No `lms`, `nvidia-smi` or LM Studio: commands and HTTP are fakes.

Stdlib-only (unittest, no pytest).

    .venv/bin/python -m unittest discover -s tests
"""

import subprocess
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _directory in (TESTS_DIR, REPO_ROOT / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import fake_lmstudio_harness as fake  # noqa: E402
import codebase_reviewer_memory_lib as m  # noqa: E402
import pi_session_lib  # noqa: E402
from codebase_reviewer_config_lib import validate_reviewers  # noqa: E402
from fake_lmstudio_harness import CALLER, EXAMPLE_REVIEWERS, EXAMPLE_SIZES, GIB, URL, config, gib  # noqa: E402

REMOTE = "http://gpu-box.example.test:1234/v1"
# What LM Studio's CLI printed on a MacBook (it writes this to stderr).
REAL_OUTPUT = """Model: meta-llama-3.1-8b-instruct
Context Length: 16,384
Estimated GPU Memory:   11.14 GiB
Estimated Total Memory: 11.14 GiB
Confidence: LOW

Estimate: This model may be loaded based on your resource guardrails settings.
"""


def done(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class Commands:
    """A fake `run`: answers by the command's program name, and records what was asked."""

    def __init__(self, **answers):
        self.answers = answers
        self.asked: list = []

    def __call__(self, command, timeout):
        self.asked.append(command)
        return self.answers.get(Path(command[0]).name.replace("-", "_"))


def which_finds(*names):
    return lambda name: f"/usr/bin/{name}" if name in names else None


class Estimates(unittest.TestCase):
    def test_the_real_output_is_read(self):
        self.assertEqual(m.parse_estimate(REAL_OUTPUT), (int(11.14 * GIB), "LOW"))

    def test_other_units_colour_codes_and_thousands_separators_are_read(self):
        self.assertEqual(m.parse_estimate("Estimated Total Memory: 112.29 MiB")[0], int(112.29 * 1024 ** 2))
        self.assertEqual(m.parse_estimate("Estimated Total Memory: 1,024.50 MiB")[0], int(1024.5 * 1024 ** 2))
        self.assertEqual(m.parse_estimate("\x1b[32mEstimated Total Memory:\x1b[0m \x1b[1m2.00 GiB\x1b[0m"), (2 * GIB, ""))

    def test_the_total_is_read_and_not_the_gpu_part(self):
        text = "Estimated GPU Memory: 4.00 GiB\nEstimated Total Memory: 9.00 GiB\n"
        self.assertEqual(m.parse_estimate(text)[0], 9 * GIB)

    def test_output_with_no_total_it_can_read_is_none(self):
        for text in ("", "Model not found", "Estimated Total Memory: 3 GB", "Estimated Total Memory: lots",
                     "Estimated Total Memory: 0.00 GiB", "Estimated GPU Memory: 3.00 GiB"):
            self.assertIsNone(m.parse_estimate(text), text)

    def test_lms_is_asked_for_an_estimate_only_with_the_context_and_its_stderr_is_read(self):
        run = Commands(lms=done(stderr=REAL_OUTPUT))
        estimate = m.estimate_model("llama", 16384, size_bytes=gib(8), lms="/usr/bin/lms", run=run)
        self.assertEqual((estimate.bytes, estimate.source, estimate.confidence), (int(11.14 * GIB), m.LMS_SOURCE, "LOW"))
        self.assertEqual(run.asked, [["/usr/bin/lms", "load", "llama", "--estimate-only", "-y", "--context-length", "16384"]])

    def test_with_no_context_none_is_passed(self):
        run = Commands(lms=done(stderr=REAL_OUTPUT))
        m.estimate_model("llama", None, size_bytes=gib(8), lms="/usr/bin/lms", run=run)
        self.assertNotIn("--context-length", run.asked[0])

    def test_every_way_lms_can_fail_falls_back_to_the_file_size_and_says_why(self):
        cases = {
            "did not run": None,
            "lms exited 1: Model not found": done(1, stderr="Model not found\n\nNo model found."),
            "printed no estimate": done(0, stderr="something else"),
        }
        for why, answer in cases.items():
            with self.subTest(why):
                run = Commands(lms=answer)
                estimate = m.estimate_model("llama", 8192, size_bytes=1000, lms="/usr/bin/lms", run=run)
                self.assertEqual((estimate.bytes, estimate.source), (1400, m.FALLBACK_SOURCE))
                self.assertIn(why, estimate.note)

    def test_a_model_id_that_looks_like_an_option_is_never_given_to_lms(self):
        run = Commands(lms=done(stderr=REAL_OUTPUT))
        estimate = m.estimate_model("--yes", 1, size_bytes=1000, lms="/usr/bin/lms", run=run)
        self.assertEqual((estimate.source, run.asked), (m.FALLBACK_SOURCE, []))
        self.assertIn('starts with "-"', estimate.note)  # the reason it was not asked, not that `lms` is missing
        self.assertIn("not available", m.estimate_model("--yes", 1, size_bytes=1000, lms=None, run=run).note)

    def test_with_neither_lms_nor_a_file_size_it_cannot_be_estimated(self):
        with self.assertRaisesRegex(m.EstimateError, "no file size"):
            m.estimate_model("llama", 1, size_bytes=None, lms=None)

    def test_a_remote_lm_studio_is_never_asked_through_the_local_lms(self):
        run = Commands(lms=done(stderr=REAL_OUTPUT))
        estimate = m.make_estimator(REMOTE, which=which_finds("lms"), run=run)("llama", 8192, 1000)
        self.assertEqual(estimate.source, m.FALLBACK_SOURCE)
        self.assertEqual(run.asked, [])
        local = m.make_estimator(URL, which=which_finds("lms"), run=run)("llama", 8192, 1000)
        self.assertEqual(local.source, m.LMS_SOURCE)


class TheRealCommandRunner(unittest.TestCase):
    def test_a_command_that_reads_input_gets_none_and_ends(self):
        result = m.run_command([sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))"], 30)
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "''"))

    def test_a_command_that_does_not_finish_or_start_is_none(self):
        self.assertIsNone(m.run_command([sys.executable, "-c", "import time; time.sleep(30)"], 0.2))
        self.assertIsNone(m.run_command(["/no/such/program-claude-runway"], 5))


class TheSettingsEachModelIsAskedWith(unittest.TestCase):
    def test_each_distinct_role_and_reasoning_effort_of_a_models_reviewers_is_kept(self):
        def entry(name, kind, **settings):
            return {"name": name, "model": "a", "prompt": "p", "active": True, "type": [kind], "loadOnDemand": True, **settings}

        config = validate_reviewers({
            "rubric": [{"name": "r", "level": "low", "definition": "d", "score": 0.5}],
            "reviewers": [entry("one", "reasoning"), entry("two", "reasoning", reasoningEffort="low"),
                          entry("three", "reasoning"), entry("four", "classifier", thinking=False)],
        })
        need = m.demand_from_config(config, "caller").needs
        self.assertEqual(need["a"].efforts, (("reasoning", None), ("reasoning", "low"), ("classifier", "none")))
        self.assertEqual(need["caller"].efforts, (("caller", None),))


class TheBudget(unittest.TestCase):
    MAC = {"system": "Darwin", "machine": "arm64"}

    def resolve(self, option=None, env=None, url=URL, run=None, which=None, **machine):
        return m.resolve_budget(option, env or {}, url, run=run or Commands(), which=which or which_finds(),
                                **(machine or self.MAC))

    def test_the_option_wins_over_the_variable_which_wins_over_detection(self):
        run = Commands(sysctl=done(stdout=str(48 * GIB)))
        env = {m.BUDGET_ENV_VAR: "20"}
        self.assertEqual(self.resolve(21, env, run=run), m.Budget(21 * GIB, "--memory-gb"))
        self.assertEqual(self.resolve(None, env, run=run), m.Budget(20 * GIB, m.BUDGET_ENV_VAR))
        self.assertEqual(self.resolve(None, run=run).bytes, 32 * GIB)

    def test_a_blank_variable_is_not_set(self):
        run = Commands(sysctl=done(stdout=str(48 * GIB)))
        self.assertEqual(self.resolve(None, {m.BUDGET_ENV_VAR: "  "}, run=run).bytes, 32 * GIB)

    def test_a_bad_value_is_an_error_even_when_the_other_one_wins(self):
        for bad in ("0", "-3", "lots", "nan", "inf", "12GB"):
            with self.subTest(bad), self.assertRaisesRegex(m.BudgetError, m.BUDGET_ENV_VAR):
                self.resolve(16, {m.BUDGET_ENV_VAR: bad})
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(bad), self.assertRaisesRegex(m.BudgetError, "--memory-gb"):
                self.resolve(bad)

    def test_apple_silicon_is_two_thirds_of_unified_memory(self):
        run = Commands(sysctl=done(stdout="51539607552\n"))
        budget = self.resolve(run=run)
        self.assertEqual(budget.bytes, 32 * GIB)
        self.assertIn("2/3 of 48.00 GiB", budget.source)

    def test_the_largest_nvidia_card_less_the_headroom(self):
        run = Commands(nvidia_smi=done(stdout="8192\n32607\n"))
        budget = self.resolve(run=run, which=which_finds("nvidia-smi"), system="Windows", machine="AMD64")
        self.assertEqual(budget.bytes, 32607 * 1024 ** 2 - 2 * GIB)
        self.assertIn("largest NVIDIA card", budget.source)
        self.assertEqual(run.asked[0][1:], ["--query-gpu=memory.total", "--format=csv,noheader,nounits"])

    def test_when_nothing_can_be_detected_it_is_one_model_at_a_time(self):
        cases = {
            "an Intel Mac": dict(system="Darwin", machine="x86_64", run=Commands(sysctl=done(stdout=str(32 * GIB)))),
            "sysctl fails": dict(system="Darwin", machine="arm64", run=Commands(sysctl=done(1))),
            "sysctl says nothing useful": dict(system="Darwin", machine="arm64", run=Commands(sysctl=done(stdout="?"))),
            "no nvidia-smi": dict(system="Linux", machine="x86_64"),
            "nvidia-smi fails": dict(system="Linux", machine="x86_64", which=which_finds("nvidia-smi"),
                                     run=Commands(nvidia_smi=done(9, stderr="no driver"))),
            "nvidia-smi hangs": dict(system="Windows", machine="AMD64", which=which_finds("nvidia-smi"), run=Commands()),
            "a card smaller than the headroom": dict(system="Windows", machine="AMD64", which=which_finds("nvidia-smi"),
                                                     run=Commands(nvidia_smi=done(stdout="1024\n"))),
        }
        for name, arguments in cases.items():
            with self.subTest(name):
                budget = self.resolve(**arguments)
                self.assertIsNone(budget.bytes)
                self.assertIn("one reviewer model at a time", budget.source)

    def test_a_remote_lm_studios_memory_is_not_read_from_this_machine(self):
        run = Commands(sysctl=done(stdout=str(48 * GIB)))
        budget = self.resolve(url=REMOTE, run=run)
        self.assertIsNone(budget.bytes)
        self.assertIn("gpu-box.example.test", budget.source)
        self.assertEqual(run.asked, [])


class ListingModels(unittest.TestCase):
    def test_states_contexts_and_sizes(self):
        studio = fake.FakeLMStudio({"a": 10, "b": 20})
        studio.load_by_hand("b", 4096)
        listed = m.list_models(URL, studio)
        self.assertEqual(listed["a"], m.ModelInfo("a", "llm", False, None, 10, ("tool_use",)))
        self.assertEqual(listed["b"], m.ModelInfo("b", "llm", True, 4096, 20, ("tool_use",)))

    def test_capabilities_are_kept_and_an_entry_without_any_has_none(self):
        studio = fake.FakeLMStudio({"a": 10, "b": 20, "c": 30})
        studio.capabilities.update({"b": ["tool_use", "vision"], "c": None})
        listed = m.list_models(URL, studio)
        self.assertEqual(listed["a"].capabilities, ("tool_use",))
        self.assertEqual(listed["b"].capabilities, ("tool_use", "vision"))
        self.assertEqual(listed["c"].capabilities, ())

    def test_without_the_sizes_endpoint_sizes_are_unknown(self):
        def http(method, url, body, timeout):
            if url.endswith("/api/v1/models"):
                raise OSError("404")
            return {"data": [{"id": "a", "state": "not-loaded"}]}

        self.assertIsNone(m.list_models(URL, http)["a"].size_bytes)

    def test_a_size_is_not_borrowed_from_another_build_of_the_model(self):
        def http(method, url, body, timeout):
            if url.endswith("/api/v1/models"):
                return {"models": [{"key": "a", "size_bytes": 99}]}
            return {"data": [{"id": "a@4bit", "state": "not-loaded"}]}

        self.assertIsNone(m.list_models(URL, http)["a@4bit"].size_bytes)

    def test_an_unreachable_server_is_an_error_that_names_it(self):
        def http(method, url, body, timeout):
            raise OSError("connection refused")

        with self.assertRaisesRegex(m.InventoryError, "at http://localhost:1234 .*connection refused"):
            m.list_models(URL, http)

    @staticmethod
    def answering(*answers):
        """An `http` that raises or returns each of `answers` in turn for the model list, the last one from then on."""
        asked: list = []

        def http(method, url, body, timeout):
            if url.endswith("/api/v1/models"):
                return {"models": []}
            asked.append((method, url))
            answer = answers[min(len(asked), len(answers)) - 1]
            if isinstance(answer, BaseException):
                raise answer
            return answer

        return http, asked

    def test_a_server_error_is_asked_again_after_a_pause(self):
        http, asked = self.answering(fake.http_error(500), fake.http_error(503), {"data": [{"id": "a"}]})
        with mock.patch("time.sleep") as sleep:
            self.assertEqual(list(m.list_models(URL, http)), ["a"])
        self.assertEqual(len(asked), 3)
        self.assertEqual(sleep.call_args_list, [mock.call(0.5), mock.call(0.5)])

    def test_a_server_error_every_time_is_given_up_on_after_three(self):
        http, asked = self.answering(*(fake.http_error(500, b"Internal Server Error") for _ in range(3)))
        with mock.patch("time.sleep"), self.assertRaisesRegex(m.InventoryError, "HTTP 500: Internal Server Error"):
            m.list_models(URL, http)
        self.assertEqual(len(asked), 3)

    def test_any_other_failure_is_not_asked_again(self):
        for failure in (fake.http_error(404), OSError("connection refused"), TimeoutError("timed out")):
            with self.subTest(repr(failure)):
                http, asked = self.answering(failure)
                with self.assertRaises(m.InventoryError):
                    m.list_models(URL, http)
                self.assertEqual(len(asked), 1)

    def test_only_the_list_is_ever_asked_for_again(self):
        for method, path in (("POST", "/api/v1/models/load"), ("POST", "/api/v1/models/unload"),
                             ("POST", "/v1/chat/completions"), ("GET", "/api/v1/models")):
            with self.subTest(path):
                asked: list = []

                def http(method, url, body, timeout, asked=asked):
                    asked.append(url)
                    raise fake.http_error(500)

                with mock.patch("time.sleep"), self.assertRaises(urllib.error.HTTPError):
                    m.listing_retried(http)(method, "http://localhost:1234" + path, None, 1.0)
                self.assertEqual(len(asked), 1)

    def test_a_url_with_a_user_name_or_password_is_refused_before_anything_is_asked(self):
        asked: list = []
        for url in ("http://someone:hunter2@localhost:1234/v1", "http://someone:hunter2@localhost/v1",
                    "http://hunter2@localhost:1234/v1", "http://someone:hunter2/more@localhost:1234/v1"):
            with self.subTest(url):
                with self.assertRaisesRegex(m.InventoryError, "not supported") as caught:
                    m.list_models(url, lambda *a: asked.append(a) or {"data": []})
                self.assertNotIn("hunter2", str(caught.exception))
        self.assertEqual(asked, [])

    def test_the_real_http_function_never_gets_to_quote_a_password(self):
        # With no port, `urllib` puts what follows the first ":" into its error. No network: it never gets that far.
        with self.assertRaises(m.InventoryError) as caught:
            m.list_models("http://someone:hunter2@127.0.0.1/v1", m.urllib_http)
        self.assertNotIn("hunter2", str(caught.exception))

    def test_an_unexpected_shape_is_an_error(self):
        with self.assertRaisesRegex(m.InventoryError, "unexpected shape"):
            m.list_models(URL, lambda *a: {"data": "x"})


class TheDemand(unittest.TestCase):
    def test_each_model_appears_once_with_every_role(self):
        demand = m.demand_from_config(config(EXAMPLE_REVIEWERS), CALLER)
        self.assertEqual(list(demand.needs), ["gemma", "llama", "deepseek"])
        self.assertEqual(demand.needs["gemma"].roles, ("caller", "reasoning"))
        self.assertEqual(demand.needs["llama"].roles, ("reasoning", "classifier"))
        self.assertEqual([stage.role for stage in demand.stages], ["reasoning", "verifier", "classifier"])
        self.assertEqual(demand.stages[0].models, frozenset({"gemma", "llama"}))
        self.assertEqual(demand.stages[2].reviewers, (("classifier", "llama"),))

    def test_the_calling_model_needs_its_own_context_or_a_reviewers_larger_one(self):
        small = m.demand_from_config(config(EXAMPLE_REVIEWERS), CALLER)
        self.assertEqual(small.needs["gemma"].context, m.CALLER_CONTEXT)
        large = m.demand_from_config(config([("general", "gemma", "reasoning", {"contextLength": 32768})]), CALLER)
        self.assertEqual(large.needs["gemma"].context, 32768)
        self.assertEqual(small.needs["llama"].context, 8192)

    def test_a_calling_context_that_is_given_replaces_the_default_unless_a_reviewer_on_the_model_asks_for_more(self):
        alone = m.demand_from_config(config([("only", "llama", "reasoning")]), "caller-only", caller_context=4096)
        self.assertEqual(alone.needs["caller-only"].context, 4096)
        shared = config([("general", "gemma", "reasoning", {"contextLength": 8192})])
        for asked, loaded in ((4096, 8192), (32768, 32768)):
            with self.subTest(asked=asked):
                self.assertEqual(m.demand_from_config(shared, CALLER, caller_context=asked).needs[CALLER].context, loaded)

    def test_the_calling_context_is_the_drivers_own_default(self):
        self.assertEqual(m.CALLER_CONTEXT, pi_session_lib.DEFAULT_CONTEXT_LENGTH)

    def test_a_calling_model_with_no_reviewer_of_its_own(self):
        demand = m.demand_from_config(config([("only", "llama", "reasoning")]), "caller-only")
        self.assertEqual(demand.needs["caller-only"].roles, ("caller",))

    def test_load_on_demand_false_is_kept_except_for_the_calling_model(self):
        reviewers = [("a", "gemma", "reasoning", {"loadOnDemand": False}), ("b", "llama", "reasoning", {"loadOnDemand": False})]
        demand = m.demand_from_config(config(reviewers), CALLER)
        self.assertTrue(demand.needs["gemma"].load_on_demand)
        self.assertFalse(demand.needs["llama"].load_on_demand)

    def test_no_context_length_leaves_it_to_lm_studio(self):
        data = fake.reviewers_data([("a", "llama", "reasoning")])
        del data["reviewers"][0]["contextLength"]
        self.assertIsNone(m.demand_from_config(validate_reviewers(data), CALLER).needs["llama"].context)

    def test_only_the_selected_stages(self):
        demand = m.demand_from_config(config(EXAMPLE_REVIEWERS), CALLER, ("reasoning",))
        self.assertEqual([stage.role for stage in demand.stages], ["reasoning"])
        self.assertNotIn("deepseek", demand.needs)

    def test_two_understand_reviewers_on_two_models_are_both_counted_in_file_order(self):
        tools = {}
        demand = m.demand_from_config(config([("u1", "llama", "understand", tools), ("u2", "deepseek", "understand", tools),
                                              ("r1", "gemma", "reasoning")]), CALLER)
        self.assertEqual(demand.stages[0].reviewers, (("u1", "llama"), ("u2", "deepseek")))
        self.assertEqual((demand.needs["llama"].roles, demand.needs["deepseek"].roles), (("understand",), ("understand",)))

    def test_no_active_reviewer_or_no_caller_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no reviewer is active"):
            m.demand_from_config(config(EXAMPLE_REVIEWERS), CALLER, ())
        with self.assertRaisesRegex(ValueError, "calling model"):
            m.demand_from_config(config(EXAMPLE_REVIEWERS), "  ")


class TheSurvey(unittest.TestCase):
    def survey(self, studio, budget_gib=21, reviewers=EXAMPLE_REVIEWERS, estimator=fake.estimator, **more):
        budget = m.Budget(None if budget_gib is None else gib(budget_gib), "test")
        return m.survey(m.demand_from_config(config(reviewers), CALLER), budget, m.list_models(URL, studio), estimator, **more)

    def refusal(self, *args, **kwargs) -> list:
        with self.assertRaises(m.PlanRefused) as caught:
            self.survey(*args, **kwargs)
        return caught.exception.problems

    def test_a_caller_that_reports_tool_use_is_not_refused_for_it(self):
        studio = fake.FakeLMStudio(EXAMPLE_SIZES)
        self.assertEqual(studio.capabilities, {})  # the fake lists tool_use unless told otherwise
        self.survey(studio)

    def test_a_caller_that_does_not_report_tool_use_is_refused_by_name_and_nothing_is_loaded(self):
        for capabilities in ([], ["vision"], None):  # none listed, others listed, no `capabilities` key at all
            with self.subTest(capabilities=capabilities):
                studio = fake.FakeLMStudio(EXAMPLE_SIZES)
                studio.capabilities[CALLER] = capabilities
                problems = self.refusal(studio)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(f"{CALLER!r} does not report", problems[0])
                self.assertIn("tool_use", problems[0])
                self.assertEqual(studio.history, [])

    def test_the_refusal_says_where_the_caller_was_chosen_when_it_is_told(self):
        studio = fake.FakeLMStudio(EXAMPLE_SIZES)
        studio.capabilities[CALLER] = []
        (problem,) = self.refusal(studio, caller_named_by="the --model option")
        self.assertIn(f"{CALLER!r} (the --model option) does not report", problem)

    def test_a_caller_that_is_not_downloaded_has_only_its_not_downloaded_problem(self):
        studio = fake.FakeLMStudio({name: size for name, size in EXAMPLE_SIZES.items() if name != CALLER})
        problems = [problem for problem in self.refusal(studio) if CALLER in problem]
        self.assertEqual(problems, [f"{CALLER} is not downloaded (LM Studio does not list it)"])

    def test_only_the_caller_needs_tool_use_here(self):
        studio = fake.FakeLMStudio(EXAMPLE_SIZES)
        studio.capabilities.update({"llama": [], "deepseek": None})  # reviewers' own rule is the review tool's business
        self.survey(studio)

    def test_what_is_pinned_and_what_the_plan_may_load(self):
        studio = fake.FakeLMStudio({**EXAMPLE_SIZES, "embedder": gib(0.1)})
        studio.load_by_hand("embedder", 2048)
        inventory = self.survey(studio)
        self.assertEqual(inventory.loadable(), frozenset({"llama", "deepseek"}))
        self.assertEqual(inventory.pinned_reason("gemma"), m.PINNED_CALLER)
        self.assertEqual(inventory.pinned_reason("embedder"), m.PINNED_LOADED)
        self.assertEqual(inventory.pinned_before_loading(), {"embedder": gib(0.1), "gemma": gib(8.95)})
        self.assertEqual(studio.history, [])

    def test_a_model_loaded_before_the_run_is_pinned_even_when_a_reviewer_uses_it(self):
        studio = fake.FakeLMStudio(EXAMPLE_SIZES)
        studio.load_by_hand("llama", 16384)
        inventory = self.survey(studio, budget_gib=32)
        self.assertEqual(inventory.pinned_reason("llama"), m.PINNED_LOADED)
        self.assertEqual(inventory.loadable(), frozenset({"deepseek"}))

    def test_a_loaded_model_is_estimated_at_the_context_it_has(self):
        asked = []

        def estimator(model, context, size):
            asked.append((model, context))
            return fake.estimator(model, context, size)

        studio = fake.FakeLMStudio(EXAMPLE_SIZES)
        studio.load_by_hand("gemma", 262144)
        self.survey(studio, estimator=estimator)
        self.assertIn(("gemma", 262144), asked)
        self.assertIn(("gemma", m.CALLER_CONTEXT), asked)

    def test_every_problem_is_listed_at_once(self):
        studio = fake.FakeLMStudio({"gemma": gib(8.95), "llama": gib(11.14)})
        studio.load_by_hand("gemma", 4096)
        reviewers = [*EXAMPLE_REVIEWERS[:1], ("second", "llama", "reasoning", {"loadOnDemand": False}), EXAMPLE_REVIEWERS[2]]
        problems = self.refusal(studio, reviewers=reviewers)
        text = "\n".join(problems)
        self.assertIn("deepseek is not downloaded", text)
        self.assertIn("llama is not loaded, and its reviewer has loadOnDemand false", text)
        self.assertIn("gemma is loaded with 4096 tokens of context, but the run needs 16384", text)
        self.assertEqual(len(problems), 3)

    def test_a_loaded_model_whose_context_is_not_said_is_accepted(self):
        studio = fake.FakeLMStudio(EXAMPLE_SIZES)
        studio.load_by_hand("gemma", 0)
        self.assertEqual(self.survey(studio).loaded_before, {"gemma": None})

    def test_a_model_that_cannot_be_estimated_is_a_problem(self):
        studio = fake.FakeLMStudio({**EXAMPLE_SIZES, "llama": 0})
        self.assertIn("cannot estimate the memory of 'llama'", "\n".join(self.refusal(studio)))

    def test_a_reviewer_that_cannot_fit_beside_what_stays_is_refused_with_the_figures_and_ways_out(self):
        problems = self.refusal(fake.FakeLMStudio(EXAMPLE_SIZES), budget_gib=19.8)
        self.assertEqual(len(problems), 1)
        for part in ("llama (11.14 GiB) does not fit", "gemma 8.95 GiB", "19.80 GiB", "calling model", "--memory-gb"):
            self.assertIn(part, problems[0])

    def test_what_stays_loaded_may_not_exceed_the_budget_on_its_own(self):
        studio = fake.FakeLMStudio({**EXAMPLE_SIZES, "big": gib(30)})
        studio.load_by_hand("big")
        problems = self.refusal(studio, budget_gib=32)
        self.assertEqual(len(problems), 1)
        self.assertIn("stay loaded need 38.95 GiB", problems[0])
        self.assertIn("unload what the run does not use", problems[0])

    def test_with_no_budget_nothing_is_refused_for_memory(self):
        inventory = self.survey(fake.FakeLMStudio(EXAMPLE_SIZES), budget_gib=None)
        self.assertTrue(inventory.fits()(frozenset({"llama"})))
        self.assertFalse(inventory.fits()(frozenset({"llama", "deepseek"})))

    def test_the_rule_leaves_room_for_what_stays_loaded(self):
        inventory = self.survey(fake.FakeLMStudio(EXAMPLE_SIZES), budget_gib=32)
        self.assertTrue(inventory.fits()(frozenset({"llama", "deepseek"})))
        self.assertFalse(self.survey(fake.FakeLMStudio(EXAMPLE_SIZES), budget_gib=21).fits()(frozenset({"llama", "deepseek"})))

    def test_more_models_than_the_planner_takes_is_refused(self):
        reviewers = [(f"r{n}", f"m{n}", "reasoning") for n in range(11)]
        studio = fake.FakeLMStudio({CALLER: 1, **{f"m{n}": 1 for n in range(11)}})
        self.assertIn("11 models", "\n".join(self.refusal(studio, reviewers=reviewers)))


if __name__ == "__main__":
    unittest.main()
