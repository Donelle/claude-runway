"""Tests of the harness orchestrator's config loader (`harness/live-tests/orchestrator_config.py`).

Configs are written to a temporary folder, and every config in the repository is read as well. No network, Docker or LM
Studio: what LM Studio has is given as data, and estimates come from the fake.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _directory in (TESTS_DIR, REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator", REPO_ROOT / "harness" / "pi",
                   REPO_ROOT / "harness" / "live-tests", REPO_ROOT / "harness" / "live-tests" / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as changesets  # noqa: E402
import fake_lmstudio_harness as fake  # noqa: E402
import orchestrator_config as configs  # noqa: E402
import orchestrator_control as control  # noqa: E402
import orchestrator_memory as memory  # noqa: E402
import orchestrator_pipeline as pipeline  # noqa: E402
import pi_driver  # noqa: E402
import reviewer_files_lib as reviewer_files  # noqa: E402
from verifier_reviewer_lib import git_file_reader, ground_findings  # noqa: E402

EVERY_CHANGE = tuple(f"change-{number:02}" for number in range(1, 18) if number != 7)  # 07 was removed from the list
STAGES = ("reasoning", "verifier", "classifier")
NO_CALLER = "no testing.caller.model"


def a_config(testing=None, **over):
    """A three-stage config that runs, with `testing` replacing its block."""
    data = fake.reviewers_data(fake.EXAMPLE_REVIEWERS)
    data["stages"] = list(STAGES)
    data["testing"] = {"caller": {"model": fake.CALLER}} if testing is None else testing
    data.update(over)
    return data


def judge_node(**over):
    """A `testing.judge` that is complete (its prompt is `j.md` beside the config), with `over` replacing keys."""
    node = {"model": "seed-coder", "contextLength": 8192, "promptFile": "j.md"}
    node.update(over)
    return node


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def write(self, data, name="mine.json"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return path

    def load(self, data, name="mine.json"):
        return configs.load(self.write(data, name))

    def problems(self, data):
        with self.assertRaises(configs.NotRunnable) as caught:
            self.load(data)
        return caught.exception.problems

    def assert_one_problem(self, data, *words):
        found = self.problems(data)
        self.assertEqual(len(found), 1, found)
        for word in words:
            self.assertIn(word, found[0])


class CallerMcpServersTests(Base):
    def test_they_are_taken_as_written_and_a_config_without_them_has_none(self):
        servers = {"notes": {"command": "npx", "args": ["-y", "notes"]}, "far": {"url": "https://host/mcp"}}
        self.assertEqual(self.load(a_config({"caller": {"model": "gemma", "mcpServers": servers}})).caller_mcp_servers, servers)
        self.assertEqual(self.load(a_config()).caller_mcp_servers, {})

    def test_each_mistake_refuses_the_config_and_repeats_no_value(self):
        for servers in (None, [], {"reviewer": {"command": "x"}}, {"a b": {"command": "x"}}, {"x": {"env": {"T": "s3cret"}}},
                        {"x": {"command": "c", "url": "s3cret"}}, {"x": {"command": "c", "args": "s3cret"}},
                        {"x": {"url": "u", "type": "sse"}}):
            with self.subTest(servers=servers):
                data = a_config({"caller": {"model": "gemma", "mcpServers": servers}})
                self.assert_one_problem(data, "testing.caller.mcpServers: ")
                self.assertNotIn("s3cret", self.problems(data)[0])


class LoadTests(Base):
    def test_the_defaults_are_every_change_once_one_session_at_a_time(self):
        test = self.load(a_config())
        self.assertEqual((test.name, test.changes, test.runs, test.max_running, test.caller),
                         ("mine", EVERY_CHANGE, 1, 1, fake.CALLER))
        self.assertEqual(test.stages, STAGES)

    def test_what_is_written_is_taken_and_the_callers_name_is_trimmed(self):
        test = self.load(a_config({"changes": ["change-06", "change-01"], "runs": 3, "maxRunning": 2,
                                   "caller": {"model": "  gemma "}}))
        self.assertEqual((test.changes, test.runs, test.max_running, test.caller),
                         (("change-06", "change-01"), 3, 2, "gemma"))

    def test_the_judge_is_read_from_testing_and_is_empty_when_there_is_none(self):
        self.assertEqual(self.load(a_config()).judge, configs.JudgeSettings())
        self.write("Say which item it is.\nMATCH: <id>\n", "j.md")
        test = self.load(a_config({"caller": {"model": "gemma"}, "judge": judge_node(model="  seed-coder ")}))
        self.assertEqual((test.judge.model, test.judge.context_length, test.judge.max_reply_tokens, test.judge.prompt_file),
                         ("seed-coder", 8192, 0, "j.md"))  # 0: no maxReplyTokens, so each reply's limit is worked out
        replaced = self.load(a_config({"caller": {"model": "gemma"}, "judge": judge_node(maxReplyTokens=600)}), "other.json")
        self.assertEqual(replaced.judge.max_reply_tokens, 600)

    def test_a_judge_is_not_part_of_what_a_run_needs_loaded(self):
        # A run never loads it: it is for `orchestrate.py judge`, run afterwards.
        self.write("Say which item it is.\n", "j.md")
        test = self.load(a_config({"caller": {"model": "gemma"}, "judge": judge_node()}))
        self.assertEqual(sorted(test.demand().needs), ["deepseek", "gemma", "llama"])

    def test_the_judge_helper_reads_only_that_node_and_is_quiet_about_a_file_it_cannot_read(self):
        self.write("Say which item it is.\n", "j.md")
        path = self.write(a_config({"caller": {"model": "gemma"}, "judge": judge_node()}))
        settings, problems = configs.judge_settings(path)
        self.assertEqual((settings.model, settings.context_length, settings.max_reply_tokens, problems), ("seed-coder", 8192, 0, []))
        for unreadable in (self.write(a_config()), self.write("{", "broken.json"), self.root / "none.json"):
            self.assertEqual(configs.judge_settings(unreadable), (configs.JudgeSettings(), []))

    def test_neither_testing_nor_stages_reaches_a_sessions_reviewers_file(self):
        self.assertEqual(sorted(self.load(a_config()).reviewers_doc), ["reviewers", "rubric"])

    def test_stages_left_out_are_every_stage_an_active_reviewer_has(self):
        data = a_config()
        del data["stages"]
        self.assertEqual(self.load(data).stages, STAGES)
        data["reviewers"][2]["active"] = False  # the verifier
        self.assertEqual(self.load(data).stages, ("reasoning", "classifier"))

    def test_stages_run_in_the_reviews_order_however_they_are_written(self):
        self.assertEqual(self.load(a_config(stages=["classifier", "reasoning"])).stages, ("reasoning", "classifier"))

    def test_the_demand_covers_the_selected_stages_only_and_suits_the_pipeline(self):
        test = self.load(a_config(stages=["reasoning"]))
        demand = test.demand()
        self.assertEqual([stage.role for stage in demand.stages], ["reasoning"])
        self.assertEqual(sorted(demand.needs), ["gemma", "llama"])  # the verifier's model is not needed
        pipeline._Pipeline(test.reviews("run"), test.reviewers_doc, demand, None, None, self.root, 1, None, None, None)

    def test_a_prompt_file_is_made_absolute_from_the_configs_folder(self):
        self.write("You verify.", "prompts/v.md")
        data = a_config()
        del data["reviewers"][2]["prompt"]
        data["reviewers"][2]["promptFile"] = "../prompts/v.md"
        test = self.load(data, "configs/mine.json")
        self.assertEqual(test.reviewers_doc["reviewers"][2]["promptFile"], str(self.root / "prompts" / "v.md"))
        self.assertEqual(len(test.demand().stages), 3)


class UnderstandStageTests(Base):
    """The understand stage's place in a run, its context files and the leak check, with a change list of the test's own."""

    CLAIM = "The total is printed before the last row is added to it."

    def setUp(self):
        super().setUp()
        defect = {"id": "F1", "claim": self.CLAIM, "fix": "b" * 40, "message": "add the last row first",
                  "lines": {"a.py": ["1"]}}
        change = {"id": "change-01", "repository": "https://example.invalid/r", "licence": "MIT", "commit": "a" * 40,
                  "defects": [defect]}
        self.change_list = self.write({"changes": [change]}, "change_set.json")

    def a_config(self, **over):
        data = a_config(**over)
        data["reviewers"].append({"name": "reads-first", "model": "gpt", "prompt": "p", "active": True,
                                  "type": ["understand"], "loadOnDemand": True,
                                  "contextLength": 32768, "contextShare": 0.6})
        data["stages"] = over.get("stages", ["understand", *STAGES])
        return data

    def loaded(self, data, **options):
        return configs.load(self.write(data), change_list=self.change_list, **options)

    def refused(self, data):
        with self.assertRaises(configs.NotRunnable) as caught:
            self.loaded(data)
        return "\n".join(caught.exception.problems)

    def test_it_runs_first_and_can_be_left_out_with_its_model(self):
        test = self.loaded(self.a_config())
        self.assertEqual(test.stages, ("understand", *STAGES))
        self.assertIn("gpt", test.demand().needs)
        without = self.loaded(self.a_config(), understand=False)
        self.assertEqual(without.stages, STAGES)
        self.assertNotIn("gpt", without.demand().needs)
        self.assertEqual(without.reviewers_doc, test.reviewers_doc)

    def test_it_needs_the_reasoning_stage(self):
        self.assertIn("needs the 'reasoning' stage", self.refused(self.a_config(stages=["understand", "verifier"])))

    def test_a_change_with_a_context_file_is_given_it_with_and_without_the_stage(self):
        self.assertEqual(self.loaded(self.a_config()).contexts, {})
        path = self.write({"description": "print a total"}, "context/change-01.json")
        for understand in (True, False):
            with self.subTest(understand=understand):
                self.assertEqual(self.loaded(self.a_config(), understand=understand).contexts, {"change-01": path})

    def test_a_context_file_that_gives_the_defect_away_is_refused(self):
        for said in (self.CLAIM, "b" * 7, "Add the last row first"):
            with self.subTest(said=said):
                self.write({"description": said}, "context/change-01.json")
                self.assertIn("context file of change-01", self.refused(self.a_config()))

    def test_a_prompt_that_gives_a_defect_away_is_refused(self):
        data = self.a_config()
        data["reviewers"][-1]["prompt"] = f"Remember: {self.CLAIM}"
        self.assertIn("reviewer 'reads-first': prompt holds the claim", self.refused(data))

class SessionTimeoutTests(Base):
    def config(self, testing=None, stages=("reasoning", "verifier")):
        data = fake.reviewers_data([("general", "gemma", "reasoning"), ("verifier", "llama", "verifier")])
        data["stages"] = list(stages)
        data["testing"] = {"caller": {"model": "gemma"}, "changes": ["change-02"], **(testing or {})}
        return data

    def test_it_is_read_and_none_when_the_config_has_none(self):
        self.assertIsNone(self.load(self.config()).session_timeout)
        self.assertEqual(self.load(self.config({"sessionTimeoutSeconds": 900})).session_timeout, 900)

    def test_a_value_that_is_not_a_whole_number_from_1_is_refused_with_the_key_named(self):
        for bad in (0, -1, 1.5, "600", True, None):
            with self.subTest(bad=bad), self.assertRaises(configs.NotRunnable) as caught:
                self.load(self.config({"sessionTimeoutSeconds": bad}))
            self.assertIn("testing.sessionTimeoutSeconds", " ".join(caught.exception.problems))

    def test_the_request_timeouts_are_those_of_the_reviewers_the_run_uses(self):
        data = self.config()
        data["reviewers"][0]["timeoutSeconds"] = 90
        self.assertEqual(self.load(data).request_timeouts, {"general": 90})


class CallerContextTests(Base):
    def test_without_one_the_calling_model_gets_the_default(self):
        test = self.load(a_config())
        self.assertEqual(test.caller_context, memory.CALLER_CONTEXT)
        self.assertEqual(test.demand().needs[fake.CALLER].context, memory.CALLER_CONTEXT)

    def test_a_configured_one_is_what_the_run_needs_the_calling_model_loaded_with(self):
        # A model of the caller's own, so that no reviewer's context is mixed in.
        for wanted in (4096, 32768):
            with self.subTest(wanted=wanted):
                test = self.load(a_config({"caller": {"model": "caller-only", "contextLength": wanted}}), f"{wanted}.json")
                self.assertEqual(test.demand().needs["caller-only"].context, wanted)


class CallerPromptTests(Base):
    TEXT = "Call review with type {type} and params {params}."

    def with_prompt(self, value):
        return a_config({"caller": {"model": fake.CALLER, "promptFile": value}})

    def test_without_one_the_drivers_own_prompt_is_used(self):
        test = self.load(a_config())
        self.assertEqual((test.caller_prompt_file, test.caller_prompt), ("", ""))

    def test_the_file_is_read_from_the_configs_folder(self):
        self.write(self.TEXT, "prompts/c.md")
        test = self.load(self.with_prompt("../prompts/c.md"), "configs/mine.json")
        self.assertEqual((test.caller_prompt_file, test.caller_prompt), ("../prompts/c.md", self.TEXT))

    def test_crlf_line_ends_are_read_as_lf(self):
        (self.root / "c.md").write_bytes(b"type {type}\r\nparams {params}\r\n")
        self.assertEqual(self.load(self.with_prompt("c.md")).caller_prompt, "type {type}\nparams {params}\n")

    def test_both_placeholders_are_required(self):
        for text, missing in (("type {type}", "{params}"), ("params {params}", "{type}")):
            with self.subTest(missing=missing):
                self.write(text, "c.md")
                self.assert_one_problem(self.with_prompt("c.md"), "must hold", missing)

    def test_what_is_not_a_usable_file_is_refused(self):
        self.write(self.TEXT, "c.txt")
        self.write(self.TEXT + "x" * configs.MAX_CALLER_PROMPT_BYTES, "long.md")
        self.write(self.TEXT + "\0", "nul.md")
        for value, words in ((7, "must be a file name"), (" ", "must be a file name"), ("none.md", "cannot be read"),
                             ("c.txt", "is not a .md file"), ("long.md", "is longer than"), ("nul.md", "NUL")):
            with self.subTest(value=value):
                self.assert_one_problem(self.with_prompt(value), "testing.caller.promptFile", words)

    def test_a_file_in_the_checkout_but_outside_the_prompt_folder_is_refused(self):
        self.assert_one_problem(self.with_prompt(str(configs.REPO_ROOT / "README.md")), "but not under harness/live-tests/prompts/")


class ReviewTests(Base):
    def test_one_review_for_each_change_and_run_with_its_own_id(self):
        test = self.load(a_config({"changes": ["change-06", "change-01"], "runs": 2, "caller": {"model": "gemma"}}))
        self.assertEqual(
            [(review.key, review.review_id) for review in test.reviews("20261128-1-mine")],
            [("change-06/run-1", "20261128-1-mine-change-06-r1"), ("change-06/run-2", "20261128-1-mine-change-06-r2"),
             ("change-01/run-1", "20261128-1-mine-change-01-r1"), ("change-01/run-2", "20261128-1-mine-change-01-r2")])

    def test_the_longest_run_folder_there_is_gives_ids_that_are_taken(self):
        test = self.load(a_config({"runs": 999, "caller": {"model": "gemma"}}))
        folder = control.make_run_folder(self.root, "n" * 300)
        self.assertLessEqual(len(folder.name) + 4, configs.LONGEST_RUN_FOLDER_NAME)
        self.assertEqual(len(test.reviews(folder.name)), 999 * len(EVERY_CHANGE))

    def test_an_id_the_review_tool_would_refuse_is_refused_here(self):
        test = self.load(a_config())
        for name in ("a\x07b", "x" * 300, " padded"):
            with self.subTest(name=name[:10]), self.assertRaises(ValueError):
                test.reviews(name)

    def test_a_run_count_that_would_make_ids_too_long_is_refused_when_the_config_is_loaded(self):
        self.assert_one_problem(a_config({"runs": 10 ** 90, "caller": {"model": "gemma"}}), "review IDs")


class NotRunnableTests(Base):
    """The ticket's reasons, each on its own."""

    def test_a_file_that_is_not_json_or_not_an_object(self):
        for text in ("{", "[1]", b"\xff".decode("latin-1")):
            with self.subTest(text=text):
                path = self.root / "bad.json"
                path.write_bytes(text.encode("latin-1"))
                with self.assertRaises(configs.NotRunnable) as caught:
                    configs.load(path)
                self.assertIn("invalid", caught.exception.problems[0])

    def test_a_folder_or_a_missing_file(self):
        for path in (self.root, self.root / "none.json"):
            with self.assertRaises(configs.NotRunnable):
                configs.load(path)

    @unittest.skipIf(sys.platform == "win32", "no named pipes")
    def test_a_named_pipe_is_refused_without_waiting_for_a_writer(self):
        path = self.root / "pipe.json"
        os.mkfifo(path)
        with self.assertRaises(configs.NotRunnable) as caught:
            configs.load(path)
        self.assertIn("not a regular file", caught.exception.problems[0])

    def test_a_file_that_may_not_be_looked_at_says_it_cannot_be_read(self):
        path = self.write(a_config())
        with mock.patch.object(configs.Path, "stat", side_effect=PermissionError("denied")), \
                mock.patch.object(configs.Path, "resolve", lambda self, *a, **k: self):
            with self.assertRaises(configs.NotRunnable) as caught:
                configs.load(path)
        self.assertIn("cannot read", caught.exception.problems[0])
        self.assertIn("denied", caught.exception.problems[0])

    def test_an_unknown_key_is_not_dropped_quietly(self):
        self.assert_one_problem(a_config(stagez=["reasoning"]), "invalid", "'stagez'")

    def test_what_the_servers_own_validator_refuses(self):
        data = a_config()
        data["reviewers"][0]["contextLength"] = "big"
        self.assert_one_problem(data, "invalid", "contextLength")

    def test_translator_and_definition_file(self):
        for place, key in ((("reviewers", 0), "translator"), (("rubric", 0), "definitionFile")):
            with self.subTest(key=key):
                data = a_config()
                data[place[0]][place[1]][key] = "x.py"
                self.assert_one_problem(data, key)

    def test_a_prompt_file_that_must_not_reach_a_container(self):
        data = a_config()
        data["reviewers"][0]["promptFile"] = str(REPO_ROOT / "harness" / "live-tests" / "change_set.json")
        self.assert_one_problem(data, "promptFile", "not a .md file")

    def test_no_caller_model(self):
        self.assert_one_problem(a_config({}), NO_CALLER)
        data = a_config()
        del data["testing"]
        self.assert_one_problem(data, NO_CALLER)
        for node in ({}, {"model": "  "}, {"model": 3}, {"contextLength": 4096}):
            with self.subTest(node=node):
                self.assert_one_problem(a_config({"caller": node}), "testing.caller.model")

    def test_a_caller_node_of_the_wrong_kind_or_with_an_unknown_key(self):
        for node in ("gemma", None, ["gemma"]):
            with self.subTest(node=node):
                self.assert_one_problem(a_config({"caller": node}), "testing.caller must be an object")
        self.assert_one_problem(a_config({"caller": {"model": "gemma", "minP": 1}}), "testing.caller",
                                "unknown key", "minP")

    def test_a_temperature_that_is_not_a_number_of_0_or_more_is_refused_naming_its_key(self):
        self.write("x\n", "j.md")
        for bad in (-0.1, -1, "0.2", True, None, float("nan"), float("inf")):
            with self.subTest(value=bad):
                self.assert_one_problem(a_config({"caller": {"model": "gemma", "temperature": bad}}),
                                        "testing.caller", "'temperature'")
                self.assert_one_problem(a_config({"caller": {"model": "gemma"}, "judge": judge_node(temperature=bad)}),
                                        "testing.judge", "'temperature'")

    def test_the_caller_and_judge_temperatures_are_read_and_have_no_maximum(self):
        self.write("x\n", "j.md")
        for value in (0, 0.3, 5):
            with self.subTest(value=value):
                test = self.load(a_config({"caller": {"model": "gemma", "temperature": value},
                                           "judge": judge_node(temperature=value)}), "warm.json")
                self.assertEqual((test.caller_temperature, test.judge.temperature), (value, value))

    def test_the_caller_and_judge_take_the_reviewers_sampling_settings(self):
        self.write("x\n", "j.md")
        written = {"topK": 20, "topP": 0.95, "repeatPenalty": 1.1, "presencePenalty": 0}
        test = self.load(a_config({"caller": {"model": "gemma", **written}, "judge": judge_node(**written)}), "tuned.json")
        read = {"top_k": 20, "top_p": 0.95, "repeat_penalty": 1.1, "presence_penalty": 0}
        self.assertEqual((test.caller_sampling, test.judge.sampling), (read, read))
        test = self.load(a_config({"caller": {"model": "gemma"}, "judge": judge_node()}), "plain.json")
        self.assertEqual((test.caller_sampling, test.judge.sampling), ({}, {}))
        self.assertTrue(test.samplings)
        self.assertEqual([dict(value) for value in test.samplings.values()], [{}] * len(test.samplings))

    def test_an_invalid_caller_or_judge_sampling_setting_is_refused_naming_the_block_and_the_key(self):
        self.write("x\n", "j.md")
        for key, bad in (("topK", 0), ("topP", 2), ("repeatPenalty", 0), ("presencePenalty", "1")):
            with self.subTest(key=key):
                self.assert_one_problem(a_config({"caller": {"model": "gemma", key: bad}}), "testing.caller", repr(key))
                self.assert_one_problem(a_config({"caller": {"model": "gemma"}, "judge": judge_node(**{key: bad})}),
                                        "testing.judge", repr(key))

    def test_the_caller_and_judge_take_the_reviewers_thinking_settings(self):
        self.write("x\n", "j.md")
        test = self.load(a_config({"caller": {"model": "gemma", "thinking": False},
                                   "judge": judge_node(reasoningEffort="xhigh")}), "tuned.json")
        self.assertEqual((test.caller_thinking, test.caller_effort), ({"thinking": False}, "none"))
        self.assertEqual((test.judge.thinking, test.judge.effort), ({"reasoningEffort": "xhigh"}, "xhigh"))
        test = self.load(a_config({"caller": {"model": "gemma"}, "judge": judge_node()}), "plain.json")
        self.assertEqual((test.caller_effort, test.judge.effort), (None, None))

    def test_an_invalid_caller_or_judge_thinking_setting_is_refused_naming_the_block_and_the_key(self):
        self.write("x\n", "j.md")
        for key, bad in (("thinking", "off"), ("reasoningEffort", "max")):
            with self.subTest(key=key):
                self.assert_one_problem(a_config({"caller": {"model": "gemma", key: bad}}), "testing.caller", repr(key))
                self.assert_one_problem(a_config({"caller": {"model": "gemma"}, "judge": judge_node(**{key: bad})}),
                                        "testing.judge", repr(key))

    def test_with_no_temperature_the_caller_has_none_and_the_judge_has_0(self):
        self.write("x\n", "j.md")
        test = self.load(a_config({"caller": {"model": "gemma"}, "judge": judge_node()}))
        self.assertIsNone(test.caller_temperature)
        self.assertEqual(test.judge.temperature, 0)

    def test_temperatures_gives_every_active_reviewers_own(self):
        data = a_config()
        data["reviewers"][0]["temperature"] = 0.7
        found = self.load(data).temperatures
        self.assertEqual(sorted(found.values()), [0] * (len(data["reviewers"]) - 1) + [0.7])
        self.assertEqual(found[(data["reviewers"][0]["type"][0], data["reviewers"][0]["name"])], 0.7)

    def test_the_temperatures_are_kept_from_loading_so_a_prompt_file_gone_later_does_not_cost_the_report(self):
        # The report is built after the run, which can last hours; a prompt file renamed meanwhile must not stop it.
        self.write("You verify.", "prompts/v.md")
        data = a_config()
        del data["reviewers"][2]["prompt"]
        data["reviewers"][2]["promptFile"] = "../prompts/v.md"
        data["reviewers"][2]["temperature"] = 0.4
        test = self.load(data, "configs/mine.json")
        (self.root / "prompts" / "v.md").unlink()
        with self.assertRaises(configs.ConfigError):
            test.demand()  # reading the reviewers file again does fail now: this is what the report must not do
        kept = test.temperatures
        self.assertEqual(kept[(data["reviewers"][2]["type"][0], data["reviewers"][2]["name"])], 0.4)
        self.assertEqual(len(kept), len(data["reviewers"]))

    def test_a_callers_context_length_that_is_not_a_whole_number_from_1(self):
        for bad in (0, -1, 1.5, True, "8192", None):
            with self.subTest(value=bad):
                self.assert_one_problem(a_config({"caller": {"model": "gemma", "contextLength": bad}}),
                                        "testing.caller.contextLength")

    def test_the_callers_old_flat_keys_are_refused(self):
        for old in ("callerModel", "callerPromptFile"):
            with self.subTest(key=old):
                self.assert_one_problem(a_config({"caller": {"model": "gemma"}, old: "x"}), "unknown key", old)

    def test_an_unknown_change(self):
        self.assert_one_problem(a_config({"caller": {"model": "gemma"}, "changes": ["change-99"]}), "unknown change", "change-99")

    def test_testing_values_of_the_wrong_kind(self):
        for key, value in (("runs", 0), ("runs", True), ("runs", "2"), ("maxRunning", 0), ("maxRunning", 1.5),
                           ("changes", []), ("changes", "change-06"), ("changes", [1]),
                           ("changes", ["change-06", "change-06"])):
            with self.subTest(key=key, value=value):
                self.assert_one_problem(a_config({"caller": {"model": "gemma"}, key: value}), f"testing.{key}")

    def test_an_unknown_testing_key_and_a_testing_that_is_no_object(self):
        self.assert_one_problem(a_config({"caller": {"model": "gemma"}, "memoryGb": 8}), "unknown key", "memoryGb")
        found = self.problems(a_config(["gemma"]))
        self.assertTrue(any("must be an object" in line for line in found), found)

    def test_stages_that_are_not_a_usable_list(self):
        for value in ([], "reasoning", ["reasoning", "summary"], ["reasoning", "reasoning"]):
            with self.subTest(value=value):
                self.assert_one_problem(a_config(stages=value), "invalid", "stages")

    def test_a_selected_stage_with_no_active_reviewer(self):
        data = a_config()
        data["reviewers"][2]["active"] = False
        self.assert_one_problem(data, "'verifier'", "no active reviewer")

    def test_a_config_with_no_active_reviewer_says_so(self):
        data = a_config()
        for entry in data["reviewers"]:
            entry["active"] = False
        self.assertTrue(any("invalid" in line for line in self.problems(data)))

    def test_every_reason_found_is_listed_at_once(self):
        data = a_config({"changes": ["nope"], "runs": 0}, stages=["verifier"], extra=1)
        data["reviewers"][0]["translator"] = "t.py"
        text = "\n".join(self.problems(data))
        for words in ("'extra'", NO_CALLER, "unknown change", "testing.runs", "translator"):
            self.assertIn(words, text)

    def test_a_change_list_that_cannot_be_read(self):
        with self.assertRaises(configs.NotRunnable) as caught:
            configs.load(self.write(a_config()), change_list=self.root / "no-list.json")
        self.assertIn("change list", caught.exception.problems[0])


class JudgePromptTests(Base):
    TEXT = "Say which item it is.\nMATCH: <id>\n"

    def with_prompt(self, value):
        return a_config({"caller": {"model": fake.CALLER}, "judge": judge_node(promptFile=value)})

    def test_the_file_is_read_from_the_configs_folder_and_needs_no_placeholder(self):
        self.write(self.TEXT, "prompts/j.md")
        test = self.load(self.with_prompt("../prompts/j.md"), "configs/mine.json")
        self.assertEqual((test.judge.prompt_file, test.judge.prompt), ("../prompts/j.md", self.TEXT))

    def test_crlf_line_ends_are_read_as_lf(self):
        (self.root / "j.md").write_bytes(b"one\r\ntwo\r\n")
        self.assertEqual(self.load(self.with_prompt("j.md")).judge.prompt, "one\ntwo\n")

    def test_what_is_not_a_usable_file_is_refused_naming_the_key(self):
        self.write(self.TEXT, "j.txt")
        self.write(self.TEXT + "x" * configs.MAX_CALLER_PROMPT_BYTES, "long.md")
        for value, words in ((7, "must be a file name"), (" ", "must be a file name"), ("none.md", "cannot be read"),
                             ("j.txt", "is not a .md file"), ("long.md", "is longer than")):
            with self.subTest(value=value):
                self.assert_one_problem(self.with_prompt(value), "testing.judge.promptFile", words)

    def test_a_file_in_the_checkout_but_outside_the_prompt_folder_is_refused(self):
        self.assert_one_problem(self.with_prompt(str(configs.REPO_ROOT / "README.md")), "testing.judge.promptFile",
                                "but not under harness/live-tests/prompts/")

    def test_the_judge_command_is_told_why_a_named_file_cannot_be_used(self):
        settings, problems = configs.judge_settings(self.write(self.with_prompt("none.md")))
        self.assertEqual((settings.prompt_file, settings.prompt), ("", ""))
        self.assertIn("cannot be read", problems[0])


class JudgeFindingsTests(Base):
    """`testing.judge.findings`: what the run is expected to find, `"all"` or a list of changes with their defects."""

    def setUp(self):
        super().setUp()
        self.write("Say which item it is.\n", "j.md")

    def config(self, findings, **testing):
        return a_config({"caller": {"model": "gemma"}, "judge": judge_node(findings=findings), **testing})

    def test_none_given_is_none_and_all_is_all(self):
        self.assertIsNone(self.load(a_config({"caller": {"model": "gemma"}, "judge": judge_node()})).judge.findings)
        self.assertEqual(self.load(self.config("all")).judge.findings, configs.ALL)

    def test_a_list_is_read_in_order_and_an_entry_with_no_defects_means_every_defect_of_its_change(self):
        got = self.load(self.config([{"key": "change-13"}, {"key": "change-02", "defects": ["F2"]}])).judge.findings
        self.assertEqual(got, (("change-13", ("F11", "F12")), ("change-02", ("F2",))))

    def test_a_list_may_narrow_a_change_to_some_of_its_defects(self):
        self.assertEqual(self.load(self.config([{"key": "change-13", "defects": ["F12"]}])).judge.findings,
                         (("change-13", ("F12",)),))

    def test_it_is_not_there_for_the_judge_command_to_find_in_a_reviewers_file_a_session_gets(self):
        test = self.load(self.config("all"))
        self.assertEqual(sorted(test.reviewers_doc), ["reviewers", "rubric"])
        self.assertNotIn("findings", json.dumps(test.reviewers_doc))
        self.assertNotIn("judge", json.dumps(test.reviewers_doc))

    def test_a_word_other_than_all_is_refused(self):
        for bad in ("every", "ALL", ""):
            with self.subTest(value=bad):
                self.assert_one_problem(self.config(bad), "testing.judge.findings", '"all"')

    def test_what_is_neither_all_nor_a_non_empty_list_is_refused(self):
        for bad in ([], {}, 3, None, True):
            with self.subTest(value=bad):
                self.assert_one_problem(self.config(bad), "testing.judge.findings", "non-empty list")

    def test_an_entry_that_is_not_an_object_or_has_other_keys_is_refused(self):
        self.assert_one_problem(self.config(["change-02"]), "testing.judge.findings[0]", "must be an object")
        self.assert_one_problem(self.config([{"key": "change-02", "defect": ["F2"]}]), "testing.judge.findings[0]",
                                "unknown key", "'defect'")

    def test_a_key_that_is_not_one_of_the_runs_changes_or_is_named_twice_is_refused(self):
        self.assert_one_problem(self.config([{"key": "change-13"}], changes=["change-02"]), "testing.judge.findings[0]",
                                "'change-13'", "testing.changes")
        for bad in (None, 7, "change-99"):
            with self.subTest(key=bad):
                self.assert_one_problem(self.config([{"key": bad}]), "testing.judge.findings[0]", "key must be a change")
        self.assert_one_problem(self.config([{"key": "change-02"}, {"key": "change-02"}]), "testing.judge.findings[1]",
                                "change-02", "more than once")

    def test_a_clean_change_is_refused_because_it_has_no_defect_to_expect(self):
        self.assert_one_problem(self.config([{"key": "change-06"}]), "testing.judge.findings[0]", "clean change")

    def test_none_says_nothing_is_expected_and_is_not_the_same_as_leaving_it_out(self):
        got = self.load(self.config(configs.NOTHING, changes=["change-06"])).judge.findings
        self.assertEqual(got, "None")

    def test_none_is_refused_for_a_change_that_has_defects(self):
        self.assert_one_problem(self.config("None", changes=["change-06", "change-13"]), "testing.judge.findings", "change-13")

    def test_defects_must_be_ids_the_change_has_each_named_once(self):
        self.assert_one_problem(self.config([{"key": "change-13", "defects": ["F2"]}]), "testing.judge.findings[0]", "no defect 'F2'",
                                "F11, F12")
        self.assert_one_problem(self.config([{"key": "change-13", "defects": ["F11", "F11"]}]), "testing.judge.findings[0]",
                                "more than once")
        for bad in ([], "F11", [3], None):
            with self.subTest(defects=bad):
                self.assert_one_problem(self.config([{"key": "change-13", "defects": bad}]), "testing.judge.findings[0]",
                                        "non-empty list of defect ids")

    def test_every_problem_is_reported_not_only_the_first(self):
        found = self.problems(self.config([{"key": "change-06"}, {"key": "change-13", "defects": ["F2"]}]))
        self.assertEqual(len(found), 2, found)

    def test_findings_needs_the_judge_node_it_is_a_key_of(self):
        data = a_config({"caller": {"model": "gemma"}, "judge": {"findings": "all"}})
        found = self.problems(data)
        self.assertTrue(any("testing.judge.model" in line for line in found), found)

    def test_the_judge_command_reads_it_and_checks_it_against_the_change_list(self):
        settings, problems = configs.judge_settings(self.write(self.config([{"key": "change-13"}])))
        self.assertEqual((settings.findings, problems), ((("change-13", ("F11", "F12")),), []))
        settings, problems = configs.judge_settings(self.write(self.config("all"), "all.json"))
        self.assertEqual((settings.findings, problems), (configs.ALL, []))
        _settings, problems = configs.judge_settings(self.write(self.config([{"key": "change-13", "defects": ["F2"]}]), "bad.json"))
        self.assertIn("no defect 'F2'", problems[0])
        # Its own testing.changes narrows what a key may name.
        _settings, problems = configs.judge_settings(self.write(self.config([{"key": "change-13"}], changes=["change-02"]), "n.json"))
        self.assertIn("testing.changes", problems[0])


class JudgeNodeProblemTests(Base):
    def test_a_judge_without_a_prompt_file_is_refused(self):
        node = judge_node()
        del node["promptFile"]
        self.assert_one_problem(a_config({"caller": {"model": "gemma"}, "judge": node}), "testing.judge.promptFile", "required")

    def test_a_judge_model_that_is_not_a_model_id_is_refused(self):
        self.write("x\n", "j.md")
        for bad in ("", "  ", 7, ["seed-coder"], None):
            with self.subTest(model=bad):
                self.assert_one_problem(a_config({"caller": {"model": "gemma"}, "judge": judge_node(model=bad)}), "testing.judge.model")

    def test_a_number_that_is_not_a_whole_number_from_one_is_refused_naming_its_key(self):
        self.write("x\n", "j.md")
        for key in ("contextLength", "maxReplyTokens", "timeoutSeconds"):
            for bad in (0, -1, 1.5, "300", True, None):
                with self.subTest(key=key, value=bad):
                    self.assert_one_problem(a_config({"caller": {"model": "gemma"}, "judge": judge_node(**{key: bad})}),
                                            f"testing.judge.{key}", "whole number")

    def test_a_missing_context_length_is_refused_and_not_defaulted(self):
        self.write("x\n", "j.md")
        node = judge_node()
        del node["contextLength"]
        self.assert_one_problem(a_config({"caller": {"model": "gemma"}, "judge": node}), "testing.judge.contextLength")

    def test_a_missing_max_reply_tokens_is_allowed_because_the_limit_is_worked_out_from_the_context(self):
        self.write("x\n", "j.md")
        node = judge_node()
        self.assertNotIn("maxReplyTokens", node)
        self.assertEqual(self.load(a_config({"caller": {"model": "gemma"}, "judge": node})).judge.max_reply_tokens, 0)

    def test_timeout_seconds_is_optional_and_is_read_when_it_is_there(self):
        self.write("x\n", "j.md")
        self.assertEqual(self.load(a_config({"caller": {"model": "gemma"}, "judge": judge_node()})).judge.timeout_seconds, 0)
        node = judge_node(timeoutSeconds=90)
        self.assertEqual(self.load(a_config({"caller": {"model": "gemma"}, "judge": node}), "other.json").judge.timeout_seconds, 90)

    def test_a_judge_that_is_not_an_object_is_refused(self):
        self.assert_one_problem(a_config({"caller": {"model": "gemma"}, "judge": "seed-coder"}), "testing.judge must be an object")

    def test_the_judge_has_no_key_of_its_own_anywhere_else_in_a_config(self):
        # The judge is `testing.judge`. A top-level key, the old flat keys or a misspelling inside it are refused.
        self.write("x\n", "j.md")
        self.assert_one_problem(a_config(judge="seed-coder"), "unknown key", "judge")
        for old in ("judgeModel", "judgePromptFile", "judgePrompt"):
            self.assert_one_problem(a_config({"caller": {"model": "gemma"}, old: "x"}), "unknown key", old)
        self.assert_one_problem(a_config({"caller": {"model": "gemma"}, "judge": judge_node(maxTokens=5)}), "testing.judge", "maxTokens")


class ConfigLibraryErrorTests(Base):
    def test_the_config_librarys_own_error_is_a_reason_and_not_a_crash(self):
        with mock.patch.object(configs.pi_session_lib, "validate_reviewers", side_effect=configs.ConfigError("refused late")):
            self.assertIn("invalid: refused late", self.problems(a_config()))


class FindTests(Base):
    def setUp(self):
        super().setUp()
        self.folder = self.root / "configs"
        self.write(a_config(), "configs/one.json")
        self.write({}, "configs/one.baselines.json")
        self.elsewhere = self.write(a_config(), "elsewhere/temp.json")

    def find(self, wanted):
        return configs.find(wanted, self.folder)

    def test_the_folder_lists_its_configs_and_not_the_baselines(self):
        self.assertEqual([path.name for path in configs.discover(self.folder)], ["one.json"])

    def test_a_name_with_or_without_json(self):
        for wanted in ("one", "one.json"):
            self.assertEqual(self.find(wanted), self.folder / "one.json")

    def test_a_path_anywhere(self):
        self.assertEqual(self.find(str(self.elsewhere)), self.elsewhere)

    def test_a_json_file_in_the_current_folder_comes_before_a_name(self):
        before = os.getcwd()
        self.addCleanup(os.chdir, before)
        os.chdir(self.root / "elsewhere")
        self.assertEqual(self.find("temp.json"), self.elsewhere)

    def test_a_bare_name_is_not_taken_from_the_current_folder(self):
        self.write("{}", "elsewhere/one")
        before = os.getcwd()
        self.addCleanup(os.chdir, before)
        os.chdir(self.root / "elsewhere")
        self.assertEqual(self.find("one"), self.folder / "one.json")

    def test_nothing_of_that_name_or_a_baselines_file(self):
        for wanted in ("two", "one.baselines", "one.baselines.json", str(self.root / "no" / "where.json")):
            with self.subTest(wanted=wanted), self.assertRaises(configs.NotRunnable):
                self.find(wanted)


class ModelProblemTests(Base):
    def problems_here(self, budget=32, sizes=None, loaded=(), data=None, estimator=fake.estimator):
        lm = fake.FakeLMStudio(sizes or fake.EXAMPLE_SIZES)
        for model, context in loaded:
            lm.load_by_hand(model, context)
        found = configs.model_problems(self.load(data or a_config()), memory.list_models(fake.URL, lm),
                                       memory.Budget(fake.gib(budget), "test"), estimator)
        self.assertEqual((lm.requested, lm.chats), ([], []), "listing must load nothing and ask no model anything")
        return found

    def test_a_machine_that_can_run_it(self):
        self.assertEqual(self.problems_here(), [])

    def test_a_model_that_is_not_downloaded(self):
        sizes = {key: value for key, value in fake.EXAMPLE_SIZES.items() if key != "deepseek"}
        self.assertIn("not downloaded", self.problems_here(sizes=sizes)[0])

    def test_a_model_that_does_not_fit(self):
        self.assertTrue(any("does not fit" in line for line in self.problems_here(budget=15)))

    def test_a_loaded_model_with_too_little_context(self):
        self.assertIn("context", self.problems_here(loaded=[("gemma", 2048)])[0])

    def test_estimates_are_asked_for_once_for_each_model_and_context(self):
        asked = []

        def counting(model, context, size):
            asked.append((model, context))
            return fake.estimator(model, context, size)

        remembered = configs.remembering(counting)
        for _ in range(3):
            self.problems_here(estimator=remembered)
        self.assertEqual(len(asked), len(set(asked)))
        self.assertEqual(len(asked), 3)


class FixedFindingsTests(Base):
    """A config with no reasoning stage starts from `findings/<stage>/<change>.json`."""

    def setUp(self):
        super().setUp()
        self.findings = self.root / "fixed"
        for change in ("change-01", "change-06"):
            self.give("verifier", change, ["one", "two"])
            self.give("classifier", change, ["one"])
        self.expect({"change-06": ["two"]})

    def give(self, stage, change, claims, raw=None):
        items = [{"file": "a.py", "line_start": 1, "line_end": 1, "class": "uncategorized", "claim": claim,
                  "failing_input": "", "quote": "x = 1", "reviewers": ["fixture"],
                  **({"verification": "unchecked"} if stage == "classifier" else {})} for claim in claims]
        self.write(raw if raw is not None else {"findings": items}, f"fixed/{stage}/{change}.json")

    def expect(self, by_change):
        self.write({"verifier": by_change}, "fixed/expected.json")

    def load_fixed(self, stages=("verifier",), testing=None, **over):
        data = a_config({"caller": {"model": "gemma"}, **(testing or {})}, stages=list(stages))
        return configs.load(self.write(data), findings_dir=self.findings, **over)

    def refused(self, *words, **how):
        with self.assertRaises(configs.NotRunnable) as caught:
            self.load_fixed(**how)
        self.assertEqual(len(caught.exception.problems), 1, caught.exception.problems)
        for word in words:
            self.assertIn(word, caught.exception.problems[0])

    def test_the_changes_default_to_those_that_have_findings(self):
        test = self.load_fixed()
        self.assertEqual((test.stages, test.changes), (("verifier",), ("change-01", "change-06")))
        self.assertEqual([finding.claim for finding in test.supplied["change-01"].findings], ["one", "two"])
        self.assertEqual(test.must_drop, {"change-01": (), "change-06": ("two",)})

    def test_only_the_changes_asked_for_are_read(self):
        self.give("verifier", "change-01", [], raw="not read")
        test = self.load_fixed(testing={"changes": ["change-06"]})
        self.assertEqual((test.changes, sorted(test.supplied)), (("change-06",), ["change-06"]))

    def test_a_classifier_run_reads_its_own_files_with_their_statuses(self):
        test = self.load_fixed(stages=("classifier",))
        self.assertEqual(test.supplied["change-06"].statuses, ("unchecked",))
        self.assertEqual(test.must_drop, {})

    def test_a_classifier_after_a_verifier_starts_from_the_verifiers_files(self):
        test = self.load_fixed(stages=("classifier", "verifier"))
        self.assertEqual(test.stages, ("verifier", "classifier"))
        self.assertEqual(len(test.supplied["change-01"].findings), 2)

    def test_a_run_with_a_reasoning_stage_reads_none(self):
        test = self.load_fixed(stages=("reasoning", "verifier"))
        self.assertEqual((test.supplied, test.must_drop), ({}, {}))

    def test_a_change_with_no_file(self):
        self.refused("fixed findings for change-02", "is not a file", testing={"changes": ["change-02"]})

    def test_a_file_the_review_tool_would_refuse(self):
        self.give("verifier", "change-06", [], raw={"findings": [{"claim": "no file or quote"}]})
        self.refused("fixed findings for change-06", testing={"changes": ["change-06"]})

    def test_a_file_that_holds_no_findings(self):
        self.give("verifier", "change-06", [])
        self.refused("holds no findings", testing={"changes": ["change-06"]})

    def test_no_files_at_all(self):
        shutil.rmtree(self.findings / "classifier")
        self.refused("no fixed findings for a classifier run", stages=("classifier",))

    def test_expectations_that_cannot_be_read(self):
        for raw in ("{", {"other": {}}, {"verifier": {"change-06": "two"}}):
            with self.subTest(raw=raw):
                self.write(raw, "fixed/expected.json")
                self.refused("cannot read", "expected.json")

    def test_an_expectation_for_a_claim_the_findings_do_not_hold(self):
        self.expect({"change-06": ["three"]})
        self.refused("hold no claim 'three'")

    def test_runs_given_to_the_loader_replace_the_configs(self):
        self.assertEqual(self.load_fixed(testing={"runs": 2}).runs, 2)
        self.assertEqual(self.load_fixed(testing={"runs": 2}, runs=5).runs, 5)
        self.assertEqual(self.load_fixed(testing={"runs": 2}, runs=5).reviews("r")[-1].key, "change-06/run-5")


class RepositoryConfigTests(unittest.TestCase):
    """The configs and fixed findings in the repository."""

    def test_every_config_loads_and_names_its_changes_and_caller(self):
        found = configs.discover()
        self.assertTrue(found)
        for path in found:
            with self.subTest(config=path.name):
                testing = json.loads(path.read_text(encoding="utf-8"))["testing"]
                self.assertTrue(testing["changes"])
                test = configs.load(path)
                self.assertEqual(test.caller, testing["caller"]["model"])
                self.assertEqual(test.changes, tuple(testing["changes"]))
                self.assertTrue(test.demand().stages)
                self.assertEqual(bool(test.supplied), "reasoning" not in test.stages)

    def test_a_classifier_config_runs_more_than_once_so_that_its_averages_can_be_compared(self):
        # With no reasoning stage the classifiers start from fixed findings, so their averages are compared between runs.
        for path in configs.discover():
            test = configs.load(path)
            if "classifier" in test.stages and "reasoning" not in test.stages:
                with self.subTest(config=path.name):
                    self.assertGreaterEqual(test.runs, 2)

class RepositoryJudgeTests(unittest.TestCase):
    """What `testing.judge.findings` says in the configs in the repository."""

    def test_a_config_that_lists_defects_names_ones_its_change_has(self):
        by_id = {change.change_id: change for change in changesets.load_change_set()}
        for path in configs.discover():
            findings = configs.load(path).judge.findings
            if isinstance(findings, tuple):
                for change, ids in findings:
                    with self.subTest(config=path.name, change=change):
                        self.assertEqual(set(ids) - {defect.id for defect in by_id[change].defects}, set())


class RepositoryFindingsTests(unittest.TestCase):
    """`harness/live-tests/findings/`: what a session is given, which must not say which finding is right."""

    CHANGES = {change.change_id: change for change in changesets.load_change_set()}

    def files(self, stage):
        found = sorted((configs.FINDINGS / stage).glob("*.json"))
        self.assertTrue(found)
        return {path.stem: reviewer_files.read_findings_file(str(path), stage) for path in found}

    def test_nothing_in_a_file_labels_a_finding(self):
        for stage in ("verifier", "classifier"):
            for change, given in self.files(stage).items():
                with self.subTest(stage=stage, change=change):
                    self.assertEqual({finding.cls for finding in given.findings}, {"uncategorized"})
                    self.assertEqual({finding.reviewers for finding in given.findings}, {("fixture",)})
                    claims = [finding.claim for finding in given.findings]
                    self.assertEqual(len(claims), len(set(claims)))
                    if stage == "classifier":
                        self.assertEqual(set(given.statuses), {"unchecked"})

    def test_they_hold_a_finding_on_the_fixed_lines_of_every_defect_of_their_change_and_one_elsewhere(self):
        # A check of the fixtures: a verifier or classifier is given something to accept and something to turn down.
        for stage in ("verifier", "classifier"):
            for change, given in self.files(stage).items():
                with self.subTest(stage=stage, change=change):
                    places = [changesets.defects_at(self.CHANGES[change], reviewer_files.finding_to_dict(finding))
                              for finding in given.findings]
                    self.assertEqual({id for found in places for id in found}, {defect.id for defect in self.CHANGES[change].defects})
                    self.assertIn([], places)

    def test_one_verifier_finding_is_expected_to_be_dropped(self):
        listed = json.loads((configs.FINDINGS / configs.EXPECTED_FILE).read_text(encoding="utf-8"))["verifier"]
        self.assertEqual({change: len(claims) for change, claims in listed.items()}, {"change-05": 1})

    def test_grounding_drops_exactly_the_findings_expected_to_be_dropped(self):
        # The review tool's own grounding, on the files as they are at each change.
        listed = json.loads((configs.FINDINGS / configs.EXPECTED_FILE).read_text(encoding="utf-8"))["verifier"]
        for stage in ("verifier", "classifier"):
            for change, given in self.files(stage).items():
                if not changesets.is_cached(pi_driver.CHANGE_CACHE, self.CHANGES[change]):
                    self.skipTest("the changes are not in the cache (`orchestrate.py precheck` fetches them)")
                repo = changesets.cached_repo(pi_driver.CHANGE_CACHE, self.CHANGES[change])
                paths = sorted({finding.file for finding in given.findings})
                _grounded, ungrounded = ground_findings(given.findings, git_file_reader(repo, f"refs/tags/{changesets.HEAD_REF}", paths))
                with self.subTest(stage=stage, change=change):
                    self.assertEqual([item.finding.claim for item in ungrounded],
                                     listed.get(change, []) if stage == "verifier" else [])


if __name__ == "__main__":
    unittest.main()
