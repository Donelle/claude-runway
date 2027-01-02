#!/usr/bin/env python3
"""Tests for libs/codebase_reviewer_config_lib.py: the codebase-reviewer
server's settings and the reviewers file.

Stdlib-only (unittest) and no network:

    .venv/bin/python -m unittest discover -s tests
"""

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(REPO_ROOT / "libs"))

from codebase_reviewer_config_lib import (  # noqa: E402
    DEFAULT_REPLY_FORMAT,
    LEVELS,
    MAX_REVIEW_ID_CHARS,
    REPLY_FORMATS,
    ROLES,
    ConfigError,
    PiSettings,
    advisories,
    reasoning_support_warnings,
    REASONING_EFFORTS,
    describe_config,
    load_prompt,
    load_reviewers_file,
    read_settings,
    validate_reviewers,
)


def _valid() -> dict:
    return {
        "rubric": [
            {"name": "misleading-content", "level": "low", "definition": "a misleading message.", "score": 0.4},
            {"name": "data-loss", "level": "high", "definition": "loses data.", "score": 0.8},
        ],
        "reviewers": [
            {
                "name": "quoting",
                "model": "model-a",
                "prompt": "look at quoting",
                "active": True,
                "type": "reasoning",
                "loadOnDemand": False,
            },
            {
                "name": "classifier",
                "model": "model-b",
                "prompt": "classify",
                "active": True,
                "type": "classifier",
                "loadOnDemand": True,
                "contextLength": 32768,
            },
        ],
    }


def _problems(data, **kwargs) -> list:
    with unittest.TestCase().assertRaises(ConfigError) as ctx:
        validate_reviewers(data, **kwargs)
    return ctx.exception.problems


class TheStuckCheckSection(unittest.TestCase):
    def config(self, section):
        return validate_reviewers({**_valid(), "stuckCheck": section})

    def test_it_is_on_with_the_defaults_without_the_section(self):
        check = validate_reviewers(_valid()).stuck_check
        self.assertEqual((check.every_chars, check.repeated_share, check.max_retry, check.repeat_penalty), (7500, 0.5, 1, 1.05))

    def test_an_empty_section_keeps_the_defaults(self):
        check = self.config({}).stuck_check
        self.assertEqual((check.every_chars, check.repeated_share, check.max_retry, check.repeat_penalty), (7500, 0.5, 1, 1.05))

    def test_a_key_replaces_its_default_and_is_described(self):
        config = self.config({"everyChars": 2000, "repeatedShare": 0.75})
        self.assertEqual((config.stuck_check.every_chars, config.stuck_check.repeated_share), (2000, 0.75))
        self.assertIn("75% or more of its latest lines", describe_config(config))

    def test_the_retries_are_read_and_none_is_allowed(self):
        config = self.config({"maxRetry": 0, "repeatPenalty": 1.2})
        self.assertEqual((config.stuck_check.max_retry, config.stuck_check.repeat_penalty), (0, 1.2))
        self.assertIn("asked again up to 0 time(s)", describe_config(config))

    def test_every_problem_is_named(self):
        said = " | ".join(_problems(
            {**_valid(), "stuckCheck": {"everyChars": 0, "repeatedShare": 2, "maxRetry": -1, "repeatPenalty": 0, "model": "m"}}))
        for part in ("everyChars must be", "repeatedShare must be", "maxRetry must be", "repeatPenalty must be", "unknown key 'model'"):
            self.assertIn(part, said)
        self.assertIn("must be an object", " | ".join(_problems({**_valid(), "stuckCheck": True})))


class AgentsTests(unittest.TestCase):
    """`agents.pi`: the calling model's settings."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def config(self, pi):
        return validate_reviewers({**_valid(), "agents": {"pi": pi}}, base_dir=self.folder)

    def problems(self, agents):
        with self.assertRaises(ConfigError) as caught:
            validate_reviewers({**_valid(), "agents": agents}, base_dir=self.folder)
        return caught.exception.problems

    def test_it_is_optional_and_only_the_model_is_required_in_it(self):
        self.assertIsNone(validate_reviewers(_valid()).pi)
        self.assertIsNone(validate_reviewers({**_valid(), "agents": {}}).pi)
        self.assertEqual(self.config({"model": " m "}).pi, PiSettings("m"))
        self.assertEqual(PiSettings("m").context_length, 16384)
        self.assertIsNone(PiSettings("m").temperature)

    def test_every_key_is_read(self):
        (self.folder / "c.md").write_bytes(b"type {type}\r\nparams {params}")
        servers = {"notes": {"command": "npx", "env": {"TOKEN": "s3cret"}}}
        config = self.config({"model": "m", "contextLength": 4096, "promptFile": "c.md", "temperature": 0, "topK": 20, "topP": 0.9,
                              "repeatPenalty": 1.1, "presencePenalty": 0, "thinking": False, "mcpServers": servers})
        self.assertEqual(config.pi, PiSettings(
            model="m", context_length=4096, prompt_file="c.md", prompt="type {type}\nparams {params}", temperature=0,
            sampling={"top_k": 20, "top_p": 0.9, "repeat_penalty": 1.1, "presence_penalty": 0}, thinking={"thinking": False},
            effort="none", mcp_servers=servers))
        text = describe_config(config)
        self.assertIn("Calling model (agents.pi): m (context 4096); prompt: c.md; temperature: 0; topK: 20; topP: 0.9; "
                      "repeatPenalty: 1.1; presencePenalty: 0; thinking: false; more MCP servers: notes", text)
        self.assertNotIn("s3cret", text)

    def test_the_description_names_no_calling_model_without_one(self):
        self.assertNotIn("Calling model", describe_config(validate_reviewers(_valid())))

    def test_each_wrong_key_is_one_problem_that_names_it(self):
        (self.folder / "bare.md").write_text("call review", encoding="utf-8")
        for pi, words in (
                ({"model": ""}, "agents.pi.model"), ({}, "agents.pi.model"), ("m", "agents.pi must be an object"),
                ({"model": "m", "minP": 1}, "agents.pi: unknown key 'minP'"),
                ({"model": "m", "contextLength": 0}, "agents.pi.contextLength"),
                ({"model": "m", "contextLength": None}, "agents.pi.contextLength"),
                ({"model": "m", "promptFile": "gone.md"}, "agents.pi.promptFile 'gone.md' cannot be read"),
                ({"model": "m", "promptFile": "bare.md"}, "must hold {type} and {params}"),
                ({"model": "m", "temperature": -1}, "agents.pi: 'temperature'"), ({"model": "m", "topK": 0}, "agents.pi: 'topK'"),
                ({"model": "m", "reasoningEffort": "max"}, "agents.pi: 'reasoningEffort'"),
                ({"model": "m", "mcpServers": []}, "agents.pi.mcpServers: ")):
            with self.subTest(pi=pi):
                (problem,) = self.problems({"pi": pi})
                self.assertIn(words, problem)

    def test_an_agent_that_is_not_known_and_a_section_that_is_no_object(self):
        self.assertEqual(self.problems({"Pi": {"model": "m"}}), ["agents: unknown key 'Pi' (allowed: pi)"])
        for section in (None, [], "pi"):
            with self.subTest(section=section):
                self.assertIn("'agents' must be an object", self.problems(section)[0])

    def test_its_problems_come_with_the_files_others(self):
        data = {**_valid(), "agents": {"pi": {"topK": 0, "minP": 1}, "other": {}}, "extra": 1}
        data["rubric"][0]["level"] = "huge"
        said = " | ".join(_problems(data))
        for part in ("'topK'", "'minP'", "agents.pi.model", "'other'", "'extra' (allowed: agents, reviewers, rubric, stuckCheck)", "'level'"):
            self.assertIn(part, said)


class FixedVocabularies(unittest.TestCase):
    def test_levels_are_low_moderate_high_in_that_order(self):
        self.assertEqual(LEVELS, ("low", "moderate", "high"))

    def test_roles_are_in_stage_order(self):
        self.assertEqual(ROLES, ("understand", "reasoning", "verifier", "classifier"))


class ValidFile(unittest.TestCase):
    def test_a_valid_config_parses(self):
        config = validate_reviewers(_valid())
        self.assertEqual([e.name for e in config.rubric], ["misleading-content", "data-loss"])
        self.assertEqual(config.rubric[1].level, "high")
        self.assertEqual(config.rubric[1].score, 0.8)
        quoting, classifier = config.reviewers
        self.assertEqual((quoting.role, classifier.role), ("reasoning", "classifier"))
        self.assertFalse(quoting.load_on_demand)
        self.assertIsNone(quoting.context_length)
        self.assertEqual(classifier.context_length, 32768)
        self.assertTrue(classifier.load_on_demand)

    def test_a_reviewer_without_load_on_demand_is_loaded_on_demand(self):
        data = _valid()
        del data["reviewers"][1]["loadOnDemand"]
        config = validate_reviewers(data)
        self.assertTrue(config.reviewers[1].load_on_demand)
        self.assertIn("model model-b (loaded on demand, context 32768)", describe_config(config))

    def test_active_reviewers_filters_by_role_and_active_flag(self):
        data = _valid()
        data["reviewers"].append(
            {"name": "off", "model": "model-c", "prompt": "p", "active": False, "type": "reasoning", "loadOnDemand": False}
        )
        config = validate_reviewers(data)
        self.assertEqual([r.name for r in config.active_reviewers()], ["quoting", "classifier"])
        self.assertEqual([r.name for r in config.active_reviewers("reasoning")], ["quoting"])
        self.assertEqual([r.name for r in config.active_reviewers("classifier")], ["classifier"])

    def test_several_entries_may_share_a_level(self):
        data = _valid()
        data["rubric"].append({"name": "other-low", "level": "low", "definition": "d", "score": 0.1})
        self.assertEqual(len(validate_reviewers(data).rubric), 3)

    def test_empty_lists_are_allowed(self):
        config = validate_reviewers({"rubric": [], "reviewers": []})
        self.assertEqual(config.rubric, ())
        self.assertEqual(config.reviewers, ())

    def test_describe_config_lists_rubric_and_reviewers(self):
        text = describe_config(validate_reviewers(_valid()))
        self.assertIn("misleading-content [low, min average probability 0.4]", text)
        self.assertIn("classifier: active, classifier, model model-b (loaded on demand, context 32768)", text)
        self.assertIn("quoting: active, reasoning, model model-a (must already be loaded)", text)


class SchemaErrors(unittest.TestCase):
    def test_top_level_must_be_an_object(self):
        self.assertTrue(any("top level" in p for p in _problems([])))

    def test_missing_required_top_level_keys_are_both_reported(self):
        problems = _problems({})
        self.assertIn("missing required key 'rubric'", problems)
        self.assertIn("missing required key 'reviewers'", problems)

    def test_unknown_top_level_key(self):
        data = _valid()
        data["reviewer"] = []
        self.assertTrue(any("unknown top-level key 'reviewer'" in p for p in _problems(data)))

    def test_unknown_level_is_an_error_naming_the_allowed_ones(self):
        data = _valid()
        data["rubric"][0]["level"] = "critical"
        problems = _problems(data)
        self.assertEqual(len(problems), 1)
        self.assertIn("'level' must be one of low, moderate, high", problems[0])
        self.assertIn("'critical'", problems[0])

    def test_duplicate_rubric_names(self):
        data = _valid()
        data["rubric"][1]["name"] = "misleading-content"
        problems = _problems(data)
        self.assertEqual(len(problems), 1)
        self.assertIn("duplicate rubric name 'misleading-content'", problems[0])

    def test_duplicate_reviewer_names(self):
        data = _valid()
        data["reviewers"][1]["name"] = "quoting"
        problems = _problems(data)
        self.assertTrue(any("duplicate reviewer name 'quoting'" in p for p in problems))

    def test_score_must_be_a_probability_above_0_and_at_most_1(self):
        # 2 and 3 are the old 1-5 scores: refused, not read as something else.
        for bad in (0, 0.0, -0.1, 1.01, 2, 3, 5, "0.5", True, None):
            with self.subTest(score=bad):
                data = _valid()
                data["rubric"][0]["score"] = bad
                self.assertTrue(any("'score' must be a probability above 0 and at most 1" in p for p in _problems(data)))
        for good in (0.01, 0.5, 0.7, 1, 1.0):
            with self.subTest(score=good):
                data = _valid()
                data["rubric"][0]["score"] = good
                self.assertEqual(validate_reviewers(data).rubric[0].score, float(good))

    def test_blank_or_missing_required_strings(self):
        for key in ("name", "definition"):
            for value in ("", "  ", None, 3):
                with self.subTest(rubric_key=key, value=value):
                    data = _valid()
                    data["rubric"][0][key] = value
                    self.assertTrue(any(f"'{key}' is required" in p for p in _problems(data)))
        for key in ("name", "model", "prompt"):
            for value in ("", " ", None, 3):
                with self.subTest(reviewer_key=key, value=value):
                    data = _valid()
                    data["reviewers"][0][key] = value
                    self.assertTrue(any(f"'{key}' is required" in p for p in _problems(data)))

    def test_active_must_be_there_and_a_boolean(self):
        for value in ("true", 1, None):
            with self.subTest(value=value):
                data = _valid()
                data["reviewers"][0]["active"] = value
                self.assertTrue(any("'active' is required and must be true or false" in p for p in _problems(data)))
        data = _valid()
        del data["reviewers"][0]["active"]
        self.assertTrue(any("'active' is required" in p for p in _problems(data)))

    def test_load_on_demand_must_be_a_boolean_when_it_is_there(self):
        for value in ("true", 1, None):
            with self.subTest(value=value):
                data = _valid()
                data["reviewers"][0]["loadOnDemand"] = value
                self.assertEqual(_problems(data), [f"reviewers[0] ('quoting'): 'loadOnDemand' must be true or false (got {value!r})"])

    def test_type_is_one_role_written_as_a_string(self):
        for role in ROLES:
            with self.subTest(type=role):
                data = _valid()
                data["reviewers"][0]["type"] = role
                self.assertEqual(validate_reviewers(data).reviewers[0].role, role)

    def test_a_missing_or_unknown_type_is_refused(self):
        expected = f"reviewers[0] ('quoting'): 'type' is required and must be one of {', '.join(ROLES)} (got {{!r}})"
        for bad in ("judge", "", None, 3, {}):
            with self.subTest(type=bad):
                data = _valid()
                data["reviewers"][0]["type"] = bad
                self.assertEqual(_problems(data), [expected.format(bad)])
        data = _valid()
        del data["reviewers"][0]["type"]
        self.assertEqual(_problems(data), [expected.format(None)])

    def test_a_list_is_refused_and_the_message_says_how_to_write_it(self):
        for bad in (["verifier"], [], ["reasoning", "verifier"], ["understand", "reasoning"], ["reasoning", "reasoning"]):
            with self.subTest(type=bad):
                data = _valid()
                data["reviewers"][0]["type"] = bad
                self.assertEqual(_problems(data), [
                    f"reviewers[0] ('quoting'): 'type' must be a string, not a list (got {bad!r}): write one of "
                    f"{', '.join(ROLES)}. A reviewer has one type, so give each role its own entry"])

    def test_context_length_must_be_a_positive_whole_number(self):
        for bad in (0, -5, 1.5, "4096", True):
            with self.subTest(contextLength=bad):
                data = _valid()
                data["reviewers"][1]["contextLength"] = bad
                self.assertTrue(any("'contextLength' must be a whole number of 1 or more" in p for p in _problems(data)))

    def test_unknown_keys_in_an_entry_are_reported(self):
        # A misspelt `loadOnDemand` would otherwise quietly mean something else.
        data = _valid()
        data["reviewers"][0]["loadondemand"] = True
        data["rubric"][0]["severity"] = 3
        problems = _problems(data)
        self.assertTrue(any("unknown key 'loadondemand'" in p for p in problems))
        self.assertTrue(any("unknown key 'severity'" in p for p in problems))

    def test_entries_must_be_objects_and_lists_must_be_lists(self):
        problems = _problems({"rubric": ["x"], "reviewers": [3]})
        self.assertTrue(any(p.startswith("rubric[0]: must be an object") for p in problems))
        self.assertTrue(any(p.startswith("reviewers[0]: must be an object") for p in problems))
        problems = _problems({"rubric": {}, "reviewers": "x"})
        self.assertTrue(any("'rubric' must be a list" in p for p in problems))
        self.assertTrue(any("'reviewers' must be a list" in p for p in problems))

    def test_every_problem_is_reported_at_once(self):
        data = _valid()
        data["rubric"][0]["level"] = "critical"
        data["rubric"][1]["name"] = "misleading-content"
        data["rubric"][1]["score"] = 9  # not a probability
        data["reviewers"][0]["model"] = ""
        data["reviewers"][1]["type"] = "judge"
        data["reviewers"][1]["loadOnDemand"] = "yes"
        with self.assertRaises(ConfigError) as ctx:
            validate_reviewers(data, path="/x/reviewers.json")
        problems = ctx.exception.problems
        self.assertGreaterEqual(len(problems), 6)
        message = str(ctx.exception)
        self.assertIn("/x/reviewers.json", message)
        self.assertIn(f"({len(problems)} problems)", message)
        for problem in problems:
            self.assertIn(problem, message)

    def test_reviewers_sharing_a_model_must_agree_on_load_on_demand(self):
        data = _valid()
        data["reviewers"][1]["model"] = "model-a"
        problems = _problems(data)
        self.assertEqual(len(problems), 1)
        self.assertIn("share model 'model-a' but disagree on 'loadOnDemand'", problems[0])

    def test_leaving_load_on_demand_out_disagrees_with_false_on_a_shared_model(self):
        data = _valid()
        data["reviewers"][1]["model"] = "model-a"
        del data["reviewers"][1]["loadOnDemand"]
        problems = _problems(data)
        self.assertEqual(len(problems), 1)
        self.assertIn("share model 'model-a' but disagree on 'loadOnDemand'", problems[0])

    def test_reviewers_sharing_an_on_demand_model_must_agree_on_context_length(self):
        data = _valid()
        second = copy.deepcopy(data["reviewers"][1])
        second["name"] = "second"
        second["contextLength"] = 8192
        data["reviewers"].append(second)
        problems = _problems(data)
        self.assertEqual(len(problems), 1)
        self.assertIn("disagree on 'contextLength'", problems[0])

    def test_context_length_is_ignored_for_a_model_that_is_not_loaded_on_demand(self):
        data = _valid()
        data["reviewers"][0]["contextLength"] = 4096
        second = copy.deepcopy(data["reviewers"][0])
        second["name"] = "second"
        second["contextLength"] = 8192
        data["reviewers"].append(second)
        validate_reviewers(data)

    def test_an_active_classifier_needs_a_rubric(self):
        data = _valid()
        data["rubric"] = []
        self.assertTrue(any("active classifier" in p for p in _problems(data)))
        data["reviewers"][1]["active"] = False
        validate_reviewers(data)


class DefinitionFile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_a_readable_relative_definition_file_resolves_against_base_dir(self):
        (self.dir / "full.md").write_text("a long definition", encoding="utf-8")
        data = _valid()
        data["rubric"][0]["definitionFile"] = "full.md"
        config = validate_reviewers(data, base_dir=self.dir)
        self.assertEqual(config.rubric[0].definition_file, str(self.dir / "full.md"))
        self.assertEqual(config.rubric[1].definition_file, "")

    def test_a_missing_definition_file_is_an_error_naming_it(self):
        data = _valid()
        data["rubric"][0]["definitionFile"] = "nope.md"
        problems = _problems(data, base_dir=self.dir)
        self.assertEqual(len(problems), 1)
        self.assertIn("'definitionFile'", problems[0])
        self.assertIn("nope.md", problems[0])

    def test_a_directory_is_not_a_definition_file(self):
        data = _valid()
        data["rubric"][0]["definitionFile"] = str(self.dir)
        self.assertTrue(any("cannot be read" in p for p in _problems(data, base_dir=self.dir)))

    def test_definition_file_must_be_a_non_empty_string(self):
        data = _valid()
        data["rubric"][0]["definitionFile"] = ""
        self.assertTrue(any("'definitionFile' must be a non-empty path" in p for p in _problems(data)))


class LoadFile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _write(self, content, name="reviewers.json") -> Path:
        path = self.dir / name
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        return path

    def test_a_valid_file_loads_and_records_its_path(self):
        path = self._write(_valid())
        config = load_reviewers_file(str(path))
        self.assertEqual(config.path, str(path))
        self.assertEqual(len(config.reviewers), 2)

    def test_the_path_is_required_and_has_no_default(self):
        for value in (None, "", "   "):
            with self.subTest(value=value):
                with self.assertRaises(ConfigError) as ctx:
                    load_reviewers_file(value)
                self.assertIn("REVIEWERS_FILE is not set", str(ctx.exception))
                self.assertIn("no default", str(ctx.exception))

    def test_a_missing_file_names_the_path(self):
        missing = self.dir / "absent.json"
        with self.assertRaises(ConfigError) as ctx:
            load_reviewers_file(str(missing))
        # The message quotes the path with repr(), which doubles every backslash in a
        # Windows path; compare against the same quoted form so the check holds on both.
        self.assertIn(repr(str(missing)), str(ctx.exception))
        self.assertIn("does not exist", str(ctx.exception))

    def test_a_directory_is_not_a_file(self):
        with self.assertRaises(ConfigError) as ctx:
            load_reviewers_file(str(self.dir))
        self.assertIn(repr(str(self.dir)), str(ctx.exception))  # repr-quoted, see above
        self.assertIn("not a file", str(ctx.exception))

    def test_an_unreadable_file_names_the_path_and_the_cause(self):
        path = self._write(_valid())
        path.chmod(0)
        self.addCleanup(path.chmod, 0o600)
        if os.access(path, os.R_OK):
            self.skipTest("running as a user that can read a mode-000 file")
        with self.assertRaises(ConfigError) as ctx:
            load_reviewers_file(str(path))
        self.assertIn(str(path), str(ctx.exception))
        self.assertIn("cannot be read", str(ctx.exception))

    @unittest.skipIf(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), "needs POSIX permissions and a non-root user")
    def test_a_file_in_a_folder_that_may_not_be_entered_is_unreadable_not_missing(self):
        locked = self.dir / "locked"
        locked.mkdir()
        path = locked / "reviewers.json"
        path.write_text(json.dumps(_valid()), encoding="utf-8")
        locked.chmod(0)
        self.addCleanup(locked.chmod, 0o700)
        with self.assertRaises(ConfigError) as ctx:
            load_reviewers_file(str(path))
        self.assertIn(repr(str(path)), str(ctx.exception))
        self.assertIn("cannot be read (Permission denied)", str(ctx.exception))
        self.assertNotIn("does not exist", str(ctx.exception))

    def test_a_path_that_cannot_name_a_file_does_not_exist(self):
        plain = self._write("x", name="plain")
        for path in (str(plain / "reviewers.json"), str(self.dir / "nul\0byte.json")):
            with self.subTest(path=path):
                with self.assertRaises(ConfigError) as ctx:
                    load_reviewers_file(path)
                self.assertIn("does not exist", str(ctx.exception))

    @unittest.skipIf(os.name == "nt", "needs symlinks without extra privileges")
    def test_a_symlink_loop_does_not_exist(self):
        loop = self.dir / "loop"
        loop.symlink_to(loop)
        with self.assertRaises(ConfigError) as ctx:
            load_reviewers_file(str(loop))
        self.assertIn("does not exist", str(ctx.exception))

    def test_a_file_that_is_not_utf8_text_is_unreadable(self):
        path = self.dir / "binary.json"
        path.write_bytes(b"\xff\xfe\x00\x80")
        with self.assertRaises(ConfigError) as ctx:
            load_reviewers_file(str(path))
        self.assertIn("cannot be read", str(ctx.exception))

    def test_invalid_json_names_the_path_and_the_parse_error(self):
        path = self._write("{not json")
        with self.assertRaises(ConfigError) as ctx:
            load_reviewers_file(str(path))
        self.assertIn(repr(str(path)), str(ctx.exception))  # repr-quoted, see above
        self.assertIn("not valid JSON", str(ctx.exception))

    def test_content_problems_are_all_reported_with_the_path(self):
        data = _valid()
        data["rubric"][0]["level"] = "bad"
        data["reviewers"][0]["active"] = "yes"
        path = self._write(data)
        with self.assertRaises(ConfigError) as ctx:
            load_reviewers_file(str(path))
        self.assertEqual(len(ctx.exception.problems), 2)
        self.assertIn(repr(str(path)), str(ctx.exception))  # repr-quoted, see above

    def test_a_relative_path_resolves_against_base_dir(self):
        self._write(_valid())
        config = load_reviewers_file("reviewers.json", base_dir=self.dir)
        self.assertEqual(config.path, str(self.dir / "reviewers.json"))

    def test_definition_file_is_relative_to_the_reviewers_file_not_the_cwd(self):
        sub = self.dir / "sub"
        sub.mkdir()
        (sub / "full.md").write_text("text", encoding="utf-8")
        data = _valid()
        data["rubric"][0]["definitionFile"] = "full.md"
        (sub / "reviewers.json").write_text(json.dumps(data), encoding="utf-8")
        config = load_reviewers_file(str(sub / "reviewers.json"), base_dir=self.dir)
        self.assertEqual(config.rubric[0].definition_file, str(sub / "full.md"))


class Settings(unittest.TestCase):
    def test_defaults_when_unset_or_blank(self):
        for env in ({}, {"MAX_REVIEWERS": "", "MAX_REVIEW_ROUNDS": "  "}):
            with self.subTest(env=env):
                settings = read_settings(env)
                self.assertEqual(settings.max_reviewers, 3)
                self.assertEqual(settings.max_review_rounds, 3)
                self.assertEqual(settings.reviewers_file, "")

    def test_values_are_read(self):
        settings = read_settings(
            {
                "REVIEWERS_FILE": "/r.json",
                "MAX_REVIEWERS": "1",
                "MAX_REVIEW_ROUNDS": " 7 ",
                "QDRANT_URL": "http://q:6333",
                "QDRANT_API_KEY": "k",
            }
        )
        self.assertEqual(settings.reviewers_file, "/r.json")
        self.assertEqual(settings.max_reviewers, 1)
        self.assertEqual(settings.max_review_rounds, 7)
        self.assertEqual(settings.qdrant_url, "http://q:6333")
        self.assertEqual(settings.qdrant_api_key, "k")

    def test_the_request_timeout_is_600_unless_set(self):
        name = "CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS"
        for env, expected in (({}, 600), ({name: "  "}, 600), ({name: " 900 "}, 900), ({name: "0.5"}, 0.5),
                              ({"CLAUDE_RUNWAY_LMSTUDIO_TIMEOUT_SECONDS": "7"}, 600)):
            with self.subTest(env=env):
                self.assertEqual(read_settings(env).request_timeout, expected)

    def test_a_request_timeout_that_is_not_a_number_above_0_is_an_error_that_names_it(self):
        name = "CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS"
        for bad in ("soon", "0", "-1", "inf", "nan"):
            with self.subTest(bad=bad), self.assertRaises(ConfigError) as caught:
                read_settings({name: bad})
            self.assertIn(name, str(caught.exception))

    def test_a_bad_value_is_an_error_not_a_silent_default(self):
        for bad in ("three", "0", "-2", "1.5"):
            with self.subTest(value=bad):
                with self.assertRaises(ConfigError) as ctx:
                    read_settings({"MAX_REVIEWERS": bad})
                self.assertIn("MAX_REVIEWERS", str(ctx.exception))

    def test_every_bad_setting_is_reported_together(self):
        with self.assertRaises(ConfigError) as ctx:
            read_settings({"MAX_REVIEWERS": "x", "MAX_REVIEW_ROUNDS": "y"})
        self.assertEqual(len(ctx.exception.problems), 2)

    def test_not_requiring_the_reviewers_file_here(self):
        # Whether it is set is checked where the file is loaded, so a caller that
        # wants only the numbers (or doctor reporting a blank value) can read them.
        self.assertEqual(read_settings({}).reviewers_file, "")


class ReviewIdAndOutputFolder(unittest.TestCase):
    """`REVIEW_ID` groups the runs of one review and `REVIEW_OUTPUT_DIR` names the folder results are saved to; both are off by default."""

    def test_both_are_off_when_unset_or_blank(self):
        for env in ({}, {"REVIEW_ID": "", "REVIEW_OUTPUT_DIR": ""}, {"REVIEW_ID": "  ", "REVIEW_OUTPUT_DIR": " \t "}):
            with self.subTest(env=env):
                settings = read_settings(env)
                self.assertEqual((settings.review_id, settings.results_dir), ("", ""))

    def test_the_values_are_read_without_the_whitespace_around_them(self):
        settings = read_settings({"REVIEW_ID": " 2026-11-27-all-1 ", "REVIEW_OUTPUT_DIR": " ~/results "})
        self.assertEqual((settings.review_id, settings.results_dir), ("2026-11-27-all-1", "~/results"))

    def test_the_folder_is_only_read_here_never_checked_so_doctor_touches_no_file_system(self):
        self.assertEqual(read_settings({"REVIEW_OUTPUT_DIR": "/no/such/folder/anywhere"}).results_dir, "/no/such/folder/anywhere")

    def test_an_id_that_is_not_printable_text_or_is_too_long_is_an_error_with_the_other_bad_settings(self):
        for bad in ("two\nlines", "tab\there", "bell\a", "x" * (MAX_REVIEW_ID_CHARS + 1)):
            with self.subTest(review_id=bad[:12]):
                with self.assertRaises(ConfigError) as ctx:
                    read_settings({"REVIEW_ID": bad, "MAX_REVIEWERS": "many"})
                self.assertEqual(len(ctx.exception.problems), 2)
                self.assertIn("REVIEW_ID must be printable text of at most 200 characters", str(ctx.exception))

    def test_an_id_of_the_longest_allowed_length_is_accepted(self):
        self.assertEqual(read_settings({"REVIEW_ID": "x" * MAX_REVIEW_ID_CHARS}).review_id, "x" * MAX_REVIEW_ID_CHARS)


class PromptSources(unittest.TestCase):
    """`prompt`, `promptFile`, or both: one of the two is required."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        (self.dir / "lens.md").write_text("The lens from a file.\n", encoding="utf-8")

    def _config(self, **change):
        data = _valid()
        reviewer = data["reviewers"][0]
        for key, value in change.items():
            if value is _ABSENT:
                reviewer.pop(key, None)
            else:
                reviewer[key] = value
        return validate_reviewers(data, base_dir=self.dir)

    def _problems_for(self, **change):
        data = _valid()
        for key, value in change.items():
            if value is _ABSENT:
                data["reviewers"][0].pop(key, None)
            else:
                data["reviewers"][0][key] = value
        return _problems(data, base_dir=self.dir)

    def test_prompt_alone_still_works(self):
        reviewer = self._config().reviewers[0]
        self.assertEqual((reviewer.prompt, reviewer.prompt_file), ("look at quoting", ""))
        self.assertEqual(load_prompt(reviewer), "look at quoting")

    def test_prompt_file_alone_is_enough_and_resolves_against_base_dir(self):
        reviewer = self._config(prompt=_ABSENT, promptFile="lens.md").reviewers[0]
        self.assertEqual(reviewer.prompt, "")
        self.assertEqual(reviewer.prompt_file, str(self.dir / "lens.md"))
        self.assertEqual(load_prompt(reviewer), "The lens from a file.")

    def test_both_are_merged_into_one_prompt_text_first(self):
        reviewer = self._config(promptFile="lens.md").reviewers[0]
        self.assertEqual(load_prompt(reviewer), "look at quoting\n\nThe lens from a file.")

    def test_neither_is_an_error_naming_both_keys(self):
        problems = self._problems_for(prompt=_ABSENT)
        self.assertEqual(len(problems), 1)
        self.assertIn("one of 'prompt' or 'promptFile' is required", problems[0])
        self.assertIn("'quoting'", problems[0])

    def test_a_blank_prompt_is_an_error_even_when_a_prompt_file_is_given(self):
        for value in ("", "  ", None, 3):
            with self.subTest(value=value):
                problems = self._problems_for(prompt=value, promptFile="lens.md")
                self.assertTrue(any("'prompt' is required and must be a non-empty string" in p for p in problems), problems)

    def test_a_missing_prompt_file_is_an_error_naming_it_even_with_a_prompt(self):
        problems = self._problems_for(promptFile="nope.md")
        self.assertEqual(len(problems), 1)
        self.assertIn("'promptFile'", problems[0])
        self.assertIn("nope.md", problems[0])

    def test_a_directory_is_not_a_prompt_file(self):
        self.assertTrue(any("cannot be read" in p for p in self._problems_for(promptFile=str(self.dir))))

    def test_a_blank_prompt_file_is_an_error(self):
        (self.dir / "empty.md").write_text("  \n\n", encoding="utf-8")
        problems = self._problems_for(prompt=_ABSENT, promptFile="empty.md")
        self.assertTrue(any("'promptFile'" in p and "is empty" in p for p in problems), problems)

    def test_prompt_file_must_be_a_non_empty_string(self):
        for value in ("", 3, None):
            with self.subTest(value=value):
                self.assertTrue(any("'promptFile' must be a non-empty path" in p for p in self._problems_for(promptFile=value)))

    def test_prompt_file_is_an_allowed_key(self):
        self.assertFalse(any("unknown key" in p for p in self._problems_for(prompt=_ABSENT, promptFile="nope.md")))

    def test_load_prompt_reads_the_file_at_run_time(self):
        reviewer = self._config(prompt=_ABSENT, promptFile="lens.md").reviewers[0]
        (self.dir / "lens.md").write_text("edited since validation", encoding="utf-8")
        self.assertEqual(load_prompt(reviewer), "edited since validation")

    def test_load_prompt_reports_a_file_that_went_away_or_went_blank(self):
        reviewer = self._config(prompt=_ABSENT, promptFile="lens.md").reviewers[0]
        (self.dir / "lens.md").write_text("   ", encoding="utf-8")
        with self.assertRaises(ConfigError) as blank:
            load_prompt(reviewer)
        self.assertIn("'quoting'", str(blank.exception))
        (self.dir / "lens.md").unlink()
        with self.assertRaises(ConfigError) as gone:
            load_prompt(reviewer)
        self.assertIn("cannot be read", str(gone.exception))
        self.assertIn("lens.md", str(gone.exception))

    def test_describe_config_says_where_each_prompt_comes_from(self):
        text = describe_config(self._config(promptFile="lens.md"))
        self.assertIn("prompt: inline text + " + str(self.dir / "lens.md"), text)
        self.assertIn("prompt: inline text", text)


class ReplyFormatAndTranslator(unittest.TestCase):
    """`replyFormat` (how the reasoning reply is read) and `translator` (a script that converts it first)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        (self.dir / "tr.py").write_text("print('x')\n", encoding="utf-8")

    def _config(self, **change):
        data = _valid()
        data["reviewers"][0].update(change)
        return validate_reviewers(data, base_dir=self.dir)

    def _problems_for(self, **change):
        data = _valid()
        data["reviewers"][0].update(change)
        return _problems(data, base_dir=self.dir)

    def test_the_default_is_lines_and_json_stays_selectable(self):
        self.assertEqual(DEFAULT_REPLY_FORMAT, "lines")
        self.assertEqual(REPLY_FORMATS, ("lines", "json"))
        self.assertEqual(self._config().reviewers[0].reply_format, "lines")
        for value in REPLY_FORMATS:
            self.assertEqual(self._config(replyFormat=value).reviewers[0].reply_format, value)

    def test_an_unknown_or_mistyped_format_is_a_problem_naming_the_choices(self):
        for value in ("JSON", "xml", "", None, 3, ["lines"]):
            with self.subTest(value=value):
                problems = self._problems_for(replyFormat=value)
                self.assertTrue(any("'replyFormat' must be one of lines, json" in p for p in problems), problems)

    def test_both_keys_are_allowed(self):
        reviewer = self._config(replyFormat="json", translator="tr.py").reviewers[0]  # no ConfigError: both are known keys
        self.assertEqual((reviewer.reply_format, reviewer.translator), ("json", str(self.dir / "tr.py")))

    def test_no_translator_is_the_empty_string(self):
        self.assertEqual(self._config().reviewers[0].translator, "")

    def test_a_translator_resolves_against_the_reviewers_file_directory(self):
        self.assertEqual(self._config(translator="tr.py").reviewers[0].translator, str(self.dir / "tr.py"))

    def test_a_missing_file_a_directory_and_a_non_string_are_each_a_problem(self):
        (self.dir / "adir").mkdir()
        for value in ("nope.py", "adir"):
            with self.subTest(value=value):
                self.assertTrue(any("'translator'" in p and "is not a file" in p for p in self._problems_for(translator=value)))
        for value in ("", "  ", 5, None):
            with self.subTest(value=value):
                self.assertTrue(any("'translator' must be a non-empty path" in p for p in self._problems_for(translator=value)))

    @unittest.skipIf(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), "needs POSIX permissions and a non-root user")
    def test_a_translator_that_may_not_be_looked_at_is_a_problem_not_a_crash(self):
        locked = self.dir / "locked"
        locked.mkdir()
        (locked / "tr.py").write_text("", encoding="utf-8")
        locked.chmod(0)
        self.addCleanup(locked.chmod, 0o700)
        for value, reason in (("locked/tr.py", "Permission denied"), ("x" * 300, "File name too long")):
            with self.subTest(reason=reason):
                problems = self._problems_for(translator=value)
                self.assertTrue(any("'translator'" in p and f"cannot be read ({reason})" in p for p in problems), problems)

    @unittest.skipIf(os.name == "nt", "the executable bit means nothing on Windows")
    def test_a_script_that_is_not_python_has_to_be_executable(self):
        script = self.dir / "convert"
        script.write_text("#!/bin/sh\ncat\n", encoding="utf-8")
        script.chmod(0o644)
        self.assertTrue(any("is not executable" in p for p in self._problems_for(translator="convert")))
        script.chmod(0o755)
        self.assertEqual(self._config(translator="convert").reviewers[0].translator, str(script))

    def test_describe_config_shows_a_format_and_translator_only_when_they_matter(self):
        plain = describe_config(self._config())
        self.assertNotIn("reply format", plain)
        self.assertNotIn("translator", plain)
        text = describe_config(self._config(replyFormat="json", translator="tr.py"))
        self.assertIn("reply format: json", text)
        self.assertIn("translator: " + str(self.dir / "tr.py"), text)

    def test_a_prompt_file_on_a_reasoning_reviewer_gets_an_advisory_naming_the_format(self):
        (self.dir / "lens.md").write_text("A lens that says how to reply.\n", encoding="utf-8")
        notes = advisories(self._config(promptFile="lens.md"))
        self.assertTrue(any("'quoting'" in n and "replaces the built-in reply instructions" in n and "'lines'" in n for n in notes), notes)
        notes = advisories(self._config(promptFile="lens.md", replyFormat="json"))
        self.assertTrue(any("'json'" in n for n in notes), notes)

    def test_no_prompt_file_no_such_advisory(self):
        self.assertFalse(any("promptFile" in n for n in advisories(self._config())))

    def test_a_prompt_file_on_a_verifier_gets_an_advisory_naming_the_verdict(self):
        (self.dir / "lens.md").write_text("A lens that says how to reply.\n", encoding="utf-8")
        notes = advisories(self._config(type="verifier", promptFile="lens.md"))
        self.assertTrue(any("'quoting' is a verifier with a 'promptFile'" in n and "JSON verdict" in n for n in notes), notes)


class SamplingIsGone(unittest.TestCase):
    """A classifier is asked once per rubric entry and its token probabilities are read, so there is nothing to sample:
    `samples` is not a setting any more."""

    def test_samples_is_an_unknown_key_on_any_reviewer(self):
        for index in (0, 1):  # a reasoning reviewer and the classifier
            with self.subTest(reviewer=index):
                data = _valid()
                data["reviewers"][index]["samples"] = 3
                problems = _problems(data)
                self.assertTrue(any("'samples'" in p and "unknown" in p.lower() for p in problems), problems)

    def test_a_reviewer_has_no_samples_field(self):
        self.assertFalse(hasattr(validate_reviewers(_valid()).reviewers[1], "samples"))

    def test_describe_config_says_nothing_about_samples(self):
        self.assertNotIn("sample", describe_config(validate_reviewers(_valid())))


_ABSENT = object()


class Temperature(unittest.TestCase):
    def _with(self, value, index=0):
        data = _valid()
        data["reviewers"][index]["temperature"] = value
        return data

    def test_it_is_0_when_the_key_is_absent(self):
        self.assertEqual([r.temperature for r in validate_reviewers(_valid()).reviewers], [0, 0])

    def test_any_type_of_reviewer_may_set_it_and_there_is_no_maximum(self):
        for index in (0, 1):  # a reasoning reviewer and the classifier
            for value in (0, 0.7, 1, 2.5, 100):
                with self.subTest(reviewer=index, value=value):
                    self.assertEqual(validate_reviewers(self._with(value, index)).reviewers[index].temperature, value)

    def test_what_is_not_a_finite_number_of_0_or_more_is_refused_by_name(self):
        for value in ("0.7", None, True, [], -0.1, -1, float("nan"), float("inf"), 10**400):
            with self.subTest(value=repr(value)[:20]):
                problems = _problems(self._with(value))
                self.assertTrue(any("'temperature' must be a number of 0 or more" in p for p in problems), problems)

    def test_the_same_model_and_prompt_advisory_needs_both_reviewers_at_0(self):
        def notes(first, second):
            data = _valid()
            one = {**data["reviewers"][0], "type": "reasoning", "temperature": first}
            two = {**one, "name": "again", "temperature": second}
            data["reviewers"] = [one, two]
            return [n for n in advisories(validate_reviewers(data)) if "same prompt" in n]

        self.assertEqual(len(notes(0, 0)), 1)
        for first, second in ((0.7, 0), (0, 0.7), (0.7, 0.7)):
            with self.subTest(first=first, second=second):
                self.assertEqual(notes(first, second), [])

    def test_describe_config_shows_it_only_when_above_0(self):
        self.assertNotIn("temperature", describe_config(validate_reviewers(_valid())))
        self.assertIn("temperature: 0.7", describe_config(validate_reviewers(self._with(0.7))))


class ThinkingSettings(unittest.TestCase):
    def _with(self, index=0, **settings):
        data = _valid()
        data["reviewers"][index].update(settings)
        return data

    def _reviewer(self, index=0, **settings):
        return validate_reviewers(self._with(index, **settings)).reviewers[index]

    def test_with_neither_set_a_request_carries_no_reasoning_effort(self):
        for reviewer in validate_reviewers(_valid()).reviewers:
            self.assertEqual((reviewer.effort_sent(), reviewer.thinking_settings(), reviewer.request_options()), (None, {}, {}))

    def test_thinking_false_sends_none_and_an_effort_is_sent_as_written(self):
        for index in (0, 1):  # a reasoning reviewer and the classifier
            with self.subTest(reviewer=index):
                self.assertEqual(self._reviewer(index, thinking=False).request_options(), {"reasoning_effort": "none"})
                for effort in REASONING_EFFORTS:
                    self.assertEqual(self._reviewer(index, reasoningEffort=effort).request_options(), {"reasoning_effort": effort})

    def test_thinking_true_sends_nothing_by_itself(self):
        self.assertEqual(self._reviewer(thinking=True).request_options(), {})
        self.assertEqual(self._reviewer(thinking=True, reasoningEffort="low").request_options(), {"reasoning_effort": "low"})

    def test_an_unknown_effort_is_refused_naming_the_allowed_ones(self):
        name = _valid()["reviewers"][0]["name"]
        for value in ("off", "on", "max", "", 1, True, None, ["low"]):
            with self.subTest(value=value):
                problems = _problems(self._with(reasoningEffort=value))
                self.assertTrue(any(f"({name!r}): 'reasoningEffort' must be one of 'minimal', 'low'" in p for p in problems), problems)

    def test_an_effort_of_none_points_at_the_thinking_flag(self):
        problems = _problems(self._with(reasoningEffort="none"))
        self.assertTrue(any("use 'thinking': false" in p for p in problems), problems)

    def test_thinking_must_be_true_or_false(self):
        for value in ("off", 0, None, "false"):
            with self.subTest(value=value):
                problems = _problems(self._with(thinking=value))
                self.assertTrue(any("'thinking' must be true or false" in p for p in problems), problems)

    def test_thinking_false_with_an_effort_is_refused(self):
        problems = _problems(self._with(thinking=False, reasoningEffort="low"))
        self.assertTrue(any("cannot be set too" in p for p in problems), problems)

    def test_describe_config_shows_only_the_ones_set(self):
        self.assertNotIn("thinking:", describe_config(validate_reviewers(_valid())))
        self.assertIn("; thinking: false", describe_config(validate_reviewers(self._with(thinking=False))))
        self.assertIn("; reasoningEffort: low", describe_config(validate_reviewers(self._with(reasoningEffort="low"))))

    def test_the_settings_text_holds_what_changes_a_request_and_is_empty_without(self):
        self.assertEqual(validate_reviewers(_valid()).reviewers[0].settings_text(), "")
        self.assertEqual(self._reviewer(thinking=True).settings_text(), "")
        self.assertEqual(self._reviewer(thinking=False, temperature=0.7, topK=20).settings_text(),
                         "thinking: false, temperature: 0.7, topK: 20")
        self.assertEqual(self._reviewer(reasoningEffort="low").settings_text(), "reasoningEffort: low")

    def test_reviewers_that_think_differently_do_not_only_repeat_each_other(self):
        def notes(**second):
            data = _valid()
            one = {**data["reviewers"][0], "type": "reasoning"}
            data["reviewers"] = [one, {**one, "name": "again", **second}]
            return [n for n in advisories(validate_reviewers(data)) if "same prompt" in n]

        self.assertTrue(notes())
        self.assertTrue(notes(thinking=True))  # sends what the first one sends
        self.assertFalse(notes(thinking=False))
        self.assertFalse(notes(reasoningEffort="high"))


class ReasoningSupportWarnings(unittest.TestCase):
    LEVELS = {"allowed_options": ["low", "medium", "high"], "default": "low"}
    ON_OFF = {"allowed_options": ["off", "on"], "default": "on"}

    def _warnings(self, options, roles=None, **settings):
        data = _valid()
        data["reviewers"][0].update(settings)
        asked = []

        def listed(model):
            asked.append(model)
            return options

        return reasoning_support_warnings(validate_reviewers(data), listed, roles), asked

    def test_lm_studio_is_not_asked_for_a_reviewer_that_sends_nothing(self):
        for settings in ({}, {"thinking": True}):
            self.assertEqual(self._warnings(None, **settings), ([], []))

    def test_an_option_the_model_lists_is_not_warned_about(self):
        self.assertEqual(self._warnings(self.ON_OFF, thinking=False)[0], [])
        self.assertEqual(self._warnings(self.LEVELS, reasoningEffort="high")[0], [])

    def test_thinking_off_on_a_model_that_cannot_turn_it_off_is_warned_about(self):
        warnings = self._warnings(self.LEVELS, thinking=False)[0]
        self.assertEqual(len(warnings), 1)
        self.assertIn("'thinking': false", warnings[0])
        self.assertIn("its options: low, medium, high", warnings[0])

    def test_a_level_the_model_does_not_list_is_warned_about(self):
        warnings = self._warnings(self.ON_OFF, reasoningEffort="low")[0]
        self.assertIn("'reasoningEffort': 'low'", warnings[0])

    def test_a_model_listed_with_no_reasoning_setting_is_warned_about(self):
        self.assertIn("no reasoning setting", self._warnings({}, thinking=False)[0][0])

    def test_a_model_that_cannot_be_asked_about_is_not_warned_about(self):
        self.assertEqual(self._warnings(None, thinking=False)[0], [])

    def test_only_the_roles_asked_for_are_looked_at(self):
        self.assertEqual(self._warnings(self.LEVELS, roles=("understand",), thinking=False), ([], []))


class SamplingSettings(unittest.TestCase):
    ALL = {"topK": 20, "topP": 0.95, "repeatPenalty": 1.1, "presencePenalty": 0}

    def _with(self, index=0, **settings):
        data = _valid()
        data["reviewers"][index].update(settings)
        return data

    def test_with_none_set_a_request_adds_nothing(self):
        for reviewer in validate_reviewers(_valid()).reviewers:
            self.assertEqual((reviewer.sampling(), reviewer.request_options()), ({}, {}))

    def test_any_type_of_reviewer_may_set_them_and_a_request_carries_each(self):
        for index in (0, 1):  # a reasoning reviewer and the classifier
            with self.subTest(reviewer=index):
                reviewer = validate_reviewers(self._with(index, **self.ALL, timeoutSeconds=30)).reviewers[index]
                self.assertEqual(reviewer.request_options(),
                                 {"timeout": 30, "top_k": 20, "top_p": 0.95, "repeat_penalty": 1.1, "presence_penalty": 0})

    def test_only_the_ones_set_are_carried(self):
        reviewer = validate_reviewers(self._with(topP=1, presencePenalty=-1.5)).reviewers[0]
        self.assertEqual(reviewer.request_options(), {"top_p": 1.0, "presence_penalty": -1.5})

    def test_there_is_no_maximum_beyond_what_each_value_means(self):
        reviewer = validate_reviewers(self._with(topK=10**6, repeatPenalty=50, presencePenalty=100)).reviewers[0]
        self.assertEqual((reviewer.top_k, reviewer.repeat_penalty, reviewer.presence_penalty), (10**6, 50, 100))

    def test_an_invalid_value_is_refused_naming_the_reviewer_and_the_key(self):
        common = ("1", None, True, [], float("nan"), float("inf"))
        bad = {"topK": (*common, 0, -1, 1.5, 20.0), "topP": (*common, 0, -0.1, 1.01),
               "repeatPenalty": (*common, 0, -1, 10**400), "presencePenalty": (*common, 10**400)}
        name = _valid()["reviewers"][0]["name"]
        for key, values in bad.items():
            for value in values:
                with self.subTest(key=key, value=repr(value)[:20]):
                    problems = _problems(self._with(**{key: value}))
                    self.assertTrue(any(f"({name!r}): {key!r} must be" in p for p in problems), problems)

    def test_every_bad_setting_is_reported_at_once(self):
        problems = _problems(self._with(topK=0, topP=2))
        self.assertEqual([key for key in ("'topK'", "'topP'") if any(key in p for p in problems)], ["'topK'", "'topP'"])

    def test_describe_config_shows_only_the_ones_set(self):
        self.assertNotIn("topK", describe_config(validate_reviewers(_valid())))
        text = describe_config(validate_reviewers(self._with(topK=20, repeatPenalty=1.1)))
        self.assertIn("; topK: 20; repeatPenalty: 1.1", text)
        self.assertNotIn("topP", text)

    def test_reviewers_with_different_penalties_do_not_only_repeat_each_other(self):
        def notes(**second):
            data = _valid()
            one = {**data["reviewers"][0], "type": "reasoning"}
            data["reviewers"] = [one, {**one, "name": "again", **second}]
            return [n for n in advisories(validate_reviewers(data)) if "same prompt" in n]

        for key in ("repeatPenalty", "presencePenalty"):
            with self.subTest(key=key):
                self.assertEqual(notes(**{key: 1.2}), [])
        for key, value in (("topK", 20), ("topP", 0.5)):  # no effect at temperature 0
            with self.subTest(key=key):
                self.assertEqual(len(notes(**{key: value})), 1)


class RequestTimeout(unittest.TestCase):
    def _with(self, value, index=0):
        data = _valid()
        data["reviewers"][index]["timeoutSeconds"] = value
        return data

    def test_without_the_key_a_request_is_given_no_timeout_of_its_own(self):
        for one in validate_reviewers(_valid()).reviewers:
            self.assertIsNone(one.timeout_seconds)
            self.assertEqual(one.request_options(), {})

    def test_any_type_of_reviewer_may_set_it_and_there_is_no_maximum(self):
        for index in (0, 1):  # a reasoning reviewer and the classifier
            for value in (0.5, 1, 700, 10**6):
                with self.subTest(reviewer=index, value=value):
                    one = validate_reviewers(self._with(value, index)).reviewers[index]
                    self.assertEqual(one.timeout_seconds, value)
                    self.assertEqual(one.request_options(), {"timeout": value})

    def test_what_is_not_a_finite_number_above_0_is_refused_by_name(self):
        for value in ("700", None, True, [], 0, -1, float("nan"), float("inf"), 10**400):
            with self.subTest(value=repr(value)[:20]):
                problems = _problems(self._with(value))
                self.assertTrue(any("'timeoutSeconds' must be a number above 0" in p for p in problems), problems)

    def test_describe_config_shows_it_only_when_set(self):
        self.assertNotIn("request timeout", describe_config(validate_reviewers(_valid())))
        self.assertIn("request timeout: 700s", describe_config(validate_reviewers(self._with(700))))

    def test_describe_config_shows_the_settings_request_timeout(self):
        settings = read_settings({"CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS": "450"})
        self.assertIn("request timeout 450s", describe_config(validate_reviewers(_valid()), settings))


class MaxOutputTokens(unittest.TestCase):
    def _with(self, value, index=0):
        data = _valid()
        data["reviewers"][index]["maxOutputTokens"] = value
        return data

    def test_without_the_key_there_is_no_limit_of_the_reviewers_own(self):
        for one in validate_reviewers(_valid()).reviewers:
            self.assertIsNone(one.max_output_tokens)
            self.assertNotIn("maxOutputTokens", one.settings_text())
        self.assertNotIn("maxOutputTokens", describe_config(validate_reviewers(_valid())))

    def test_any_type_of_reviewer_may_set_it_and_there_is_no_maximum(self):
        for index in (0, 1):  # a reasoning reviewer and the classifier
            for value in (1, 10000, 10**12):
                with self.subTest(reviewer=index, value=value):
                    one = validate_reviewers(self._with(value, index)).reviewers[index]
                    self.assertEqual(one.max_output_tokens, value)
                    self.assertEqual(one.request_options(), {})  # each stage puts it in the request's own limit

    def test_what_is_not_a_whole_number_of_1_or_more_is_refused_naming_the_reviewer_and_the_key(self):
        name = _valid()["reviewers"][0]["name"]
        for value in ("10", None, True, [], 0, -1, 1.5, 20.0, float("nan"), float("inf")):
            with self.subTest(value=repr(value)):
                problems = _problems(self._with(value))
                self.assertTrue(any(f"({name!r}): 'maxOutputTokens' must be a whole number of 1 or more" in p for p in problems),
                                problems)

    def test_describe_config_and_the_recorded_settings_name_it(self):
        config = validate_reviewers(self._with(10000))
        self.assertIn("; maxOutputTokens: 10000", describe_config(config))
        self.assertEqual(config.reviewers[0].settings_text(), "maxOutputTokens: 10000")


class UnderstandReviewer(unittest.TestCase):
    """The `understand` role: a reviewer that answers what a change did, by reading and searching the repository."""

    @staticmethod
    def understander(**changes) -> dict:
        return {"name": "reader", "model": "model-u", "prompt": "answer", "active": True, "type": "understand",
                "loadOnDemand": False, **changes}

    def config(self, *understanders):
        data = _valid()
        data["reviewers"] = [*data["reviewers"], *understanders]
        return data

    def test_it_is_the_first_stage_and_a_valid_reviewer_is_accepted(self):
        config = validate_reviewers(self.config(self.understander()))
        self.assertEqual([r.name for r in config.active_reviewers("understand")], ["reader"])
        self.assertEqual(ROLES[0], "understand")

    def test_a_config_with_none_is_what_it_was(self):
        self.assertEqual(validate_reviewers(_valid()).active_reviewers("understand"), [])

    def test_two_active_understand_reviewers_are_accepted_in_file_order(self):
        config = validate_reviewers(self.config(self.understander(), self.understander(name="second", model="model-v")))
        self.assertEqual([r.name for r in config.active_reviewers("understand")], ["reader", "second"])

    def test_three_active_understand_reviewers_are_refused_with_the_count(self):
        problems = _problems(self.config(
            self.understander(), self.understander(name="second", model="model-v"), self.understander(name="third", model="model-w")))
        self.assertTrue(any("3 understand reviewers are active" in p and "at most two" in p and "'third'" in p for p in problems), problems)

    def test_an_inactive_second_one_is_fine(self):
        config = validate_reviewers(self.config(self.understander(), self.understander(name="second", active=False)))
        self.assertEqual([r.name for r in config.active_reviewers("understand")], ["reader"])

    def test_it_names_no_tools(self):
        config = validate_reviewers(self.config(self.understander()))
        self.assertEqual(config.active_reviewers("understand")[0].tools, ())


if __name__ == "__main__":
    unittest.main()
