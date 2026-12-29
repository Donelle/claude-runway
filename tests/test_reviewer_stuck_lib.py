#!/usr/bin/env python3
"""Tests for `libs/reviewer_stuck_lib.py`, the `stuckCheck` section of a reviewers file, and a review run with one.

Stdlib-only (unittest), no network, no LM Studio: the model calls are stubs, LM Studio's REST API is `tests/fake_lmstudio.py`.

    .venv/bin/python -m unittest discover -s tests
"""

import json
import os
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(REPO_ROOT / "libs"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import openai_lib  # noqa: E402
import reviewer_orchestrator_lib as orch  # noqa: E402
import reviewer_stuck_lib as stuck  # noqa: E402
from codebase_reviewer_config_lib import ConfigError, describe_config, validate_reviewers  # noqa: E402
from fake_lmstudio import FakeLmStudio  # noqa: E402
from lmstudio_model_loader_lib import ModelLoader, ModelNotLoadedError  # noqa: E402
from reviewer_db_lib import NullRecorder  # noqa: E402

BASE = "http://localhost:1234/v1"
DIFF = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n+x = 1\n"
TEMPLATE = "T:{{task_or_unknown}}\nE:{{previous_transcript_or_unknown}}\nR:{{recent_transcript}}\nL:{{tool_records_or_unknown}}\n"


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "system.md").write_text("Answer one number.", encoding="utf-8")
        (self.folder / "message.md").write_text(TEMPLATE, encoding="utf-8")

    def data(self, **check):
        section = {"model": "checker", "promptFile": "system.md", "messageFile": "message.md", "loadOnDemand": True, **check}
        reviewer = {"name": "r", "model": "model-a", "prompt": "look", "active": True, "type": ["reasoning"],
                    "loadOnDemand": False, "replyFormat": "json"}
        return {"rubric": [], "reviewers": [reviewer], "stuckCheck": section}

    def config(self, **check):
        return validate_reviewers(self.data(**check), base_dir=self.folder)


class TheSection(Files):
    def test_the_defaults(self):
        check = self.config().stuck_check
        self.assertEqual((check.interval_seconds, check.min_chars, check.threshold), (60, 4000, 0.71))
        self.assertEqual((check.checker.model, check.checker.temperature, check.checker.roles), ("checker", 0, ()))

    def test_every_setting_is_read(self):
        check = self.config(intervalSeconds=5, minChars=10, threshold=0.5, contextLength=4096, temperature=0.2, thinking=False,
                            maxOutputTokens=8, timeoutSeconds=30).stuck_check
        self.assertEqual((check.interval_seconds, check.min_chars, check.threshold), (5, 10, 0.5))
        self.assertEqual(check.checker.request_options(), {"timeout": 30.0, "reasoning_effort": "none"})
        self.assertEqual((check.checker.context_length, check.checker.max_output_tokens), (4096, 8))

    def test_without_the_section_there_is_no_check(self):
        data = self.data()
        del data["stuckCheck"]
        self.assertIsNone(validate_reviewers(data, base_dir=self.folder).stuck_check)

    def test_every_problem_is_named(self):
        data = self.data(intervalSeconds=0, threshold=2, minChars=0, colour="red")
        del data["stuckCheck"]["messageFile"]
        with self.assertRaises(ConfigError) as caught:
            validate_reviewers(data, base_dir=self.folder)
        said = str(caught.exception)
        for part in ("'colour'", "'intervalSeconds'", "'threshold'", "'minChars'", "'messageFile' is required"):
            self.assertIn(part, said)

    def test_a_model_shared_with_a_reviewer_is_loaded_one_way(self):
        with self.assertRaises(ConfigError) as caught:
            self.config(model="model-a")  # the reviewer says it must already be loaded
        self.assertIn("disagree on 'loadOnDemand'", str(caught.exception))
        self.assertEqual(self.config(model="model-a", loadOnDemand=False).stuck_check.checker.model, "model-a")

    def test_the_description_says_what_is_checked(self):
        self.assertIn("Stuck check: model checker (loaded on demand)", describe_config(self.config()))


class TheAnswer(unittest.TestCase):
    def test_one_number_from_0_to_1(self):
        for reply, score in (("0", 0.0), ("1", 1.0), ("1.0", 1.0), (" 0.87\n", 0.87), (".5", 0.5),
                             ("<think>no</think>0.2", 0.2), ("[THINK]1[/THINK] 0.3", 0.3)):
            self.assertEqual(stuck.parse_score(reply), score, reply)

    def test_anything_else_is_no_answer(self):
        # A garbled reply that merely starts with a digit must not be read as a number.
        for reply in (None, "", "0ri::ally", "0.5 because", "2", "1.5", "stuck"):
            self.assertIsNone(stuck.parse_score(reply), reply)


class TheMessage(unittest.TestCase):
    def build(self, written, room, task="task", records="records"):
        return stuck.build_message(TEMPLATE, task, written, records, room)

    def test_the_two_passages_have_nothing_missing_between_them(self):
        written = "a" * 100 + "b" * stuck.RECENT_CHARS
        said = self.build(written, 100_000)
        self.assertIn("E:" + "a" * 100 + "\n", said)
        self.assertIn("R:" + "b" * stuck.RECENT_CHARS + "\n", said)

    def test_a_short_reply_has_no_earlier_passage(self):
        said = self.build("short", 100_000)
        self.assertIn("R:short\n", said)
        self.assertIn("E:none: the reply began with the activity below", said)

    def test_when_it_does_not_fit_the_oldest_is_left_out(self):
        written = "old" * 100 + "x" * stuck.RECENT_CHARS
        said = self.build(written, len(TEMPLATE) + stuck.RECENT_CHARS + len("records") + len("task") + 6)
        self.assertIn("E:oldold\n", said)
        self.assertNotIn("oldoldold", said)

    def test_the_most_recent_part_comes_first_when_there_is_little_room(self):
        said = self.build("0123456789", len(TEMPLATE) + 4)
        self.assertIn("R:6789\n", said)
        self.assertIn("T:unknown", said)

    def test_a_slot_name_in_the_reply_is_left_alone(self):
        self.assertIn("R:{{task_or_unknown}}\n", self.build("{{task_or_unknown}}", 100_000))

    def test_the_tool_records(self):
        history = [{"role": "assistant", "tool_calls": [{"function": {"name": "grep", "arguments": "{}"}}]},
                   {"role": "tool", "content": "z" * 1000}]
        said = stuck.tool_records(history)
        self.assertEqual(said, "call: grep {}\nresult: " + "z" * stuck.TOOL_ENTRY_CHARS)
        self.assertEqual(stuck.tool_records(None), "none recorded before this reply")


class Watching(Files):
    def watch(self, answers, **check):
        """A watch whose checks answer `answers` in turn, one second apart by a clock the test moves."""
        self.now = 0.0
        self.asked = []
        replies = iter(answers)

        def ask(client, model, system, content, **options):
            self.asked.append((model, system, content, options))
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        section = {"intervalSeconds": 1, "minChars": 3, **check}
        checker = stuck.StuckChecker(self.config(**section).stuck_check, object(), 8192, complete=ask, clock=lambda: self.now)
        self.addCleanup(checker.close)
        return checker.watch("the task")

    def feed(self, watch, piece="abc", wait=True):
        self.now += 1
        verdict = watch.feed(piece)
        if wait and watch._pending is not None:
            watch._pending.result()
        return verdict

    def test_two_high_numbers_in_a_row_stop_it(self):
        watch = self.watch(["0.9", "0.95"])
        self.assertIsNone(self.feed(watch))  # asks
        self.assertIsNone(self.feed(watch))  # reads 0.9, asks again
        self.assertEqual(self.feed(watch), "the stuck check answered 0.90 and 0.95 after 9 characters")
        model, system, content, options = self.asked[0]
        self.assertEqual((model, system), ("checker", "Answer one number."))
        self.assertIn("T:the task", content)
        self.assertIn("R:abc", content)
        self.assertEqual(options["temperature"], 0)

    def test_one_high_number_between_others_does_not(self):
        watch = self.watch(["0.9", "0.2", "0.9", "nonsense", "0.9", RuntimeError("down"), "0.9", "0.1"])
        self.assertEqual([self.feed(watch) for _ in range(8)], [None] * 8)

    def test_nothing_is_asked_before_enough_is_written_or_the_interval_has_passed(self):
        watch = self.watch(["0.9"], minChars=10, intervalSeconds=100)
        self.feed(watch, "a" * 20)
        self.assertEqual(self.asked, [])
        self.now += 100
        self.feed(watch, "a")
        self.assertEqual(len(self.asked), 1)

    def test_checks_that_give_no_answer_are_counted_with_the_last_reason(self):
        watch = self.watch(["0.1", RuntimeError("down"), "no idea"])
        for _ in range(3):
            self.feed(watch)
        note = watch._checker.unanswered_note()
        self.assertIn("no answer 2 of 3 time(s)", note)
        self.assertIn("it answered 'no idea', which is not a number", note)

    def test_answered_checks_leave_no_note(self):
        watch = self.watch(["0.1", "0.2"])
        self.feed(watch)
        self.feed(watch)
        self.assertIsNone(watch._checker.unanswered_note())

    def test_closing_does_not_wait_for_a_check_still_being_made(self):
        release, ended = threading.Event(), threading.Event()

        def ask(*args, **options):
            release.wait(30)
            ended.set()
            return "0"

        self.now = 0.0
        checker = stuck.StuckChecker(self.config(intervalSeconds=1, minChars=1).stuck_check, object(), 8192, complete=ask,
                                     clock=lambda: self.now)
        self.addCleanup(release.set)
        watch = checker.watch("the task")
        self.now = 1.0
        watch.feed("abc")
        checker.close()
        self.assertFalse(ended.is_set())
        self.assertIsNone(checker.unanswered_note())

    def test_the_wrapped_call_is_watched(self):
        checker = stuck.StuckChecker(self.config().stuck_check, object(), 8192, complete=lambda *a, **k: "0")
        self.addCleanup(checker.close)
        seen = {}

        def complete(client, model, system, content, **options):
            seen.update(options)
            return "reply"

        self.assertEqual(checker.watching(complete)(None, "m", "s", "c", history=[], max_tokens=4), "reply")
        self.assertEqual(seen["max_tokens"], 4)
        self.assertTrue(callable(seen["watch"].feed))

    def test_a_watched_requests_settings_say_so(self):
        check = self.config().stuck_check
        checker = stuck.StuckChecker(check, object(), 8192, complete=lambda *a, **k: "0")
        self.addCleanup(checker.close)
        self.assertIs(getattr(checker.watching(lambda *a, **k: ""), "stuck_check"), check)  # noqa: B009 -- an attribute of a function
        reviewer = self.config().reviewers[0]
        self.assertEqual(reviewer.settings_text(check), "stuckCheck: checker every 60s")
        self.assertEqual(reviewer.settings_text(), "")


class AReviewWithTheSection(Files):
    def run_review(self, complete, studio=None, config=None, diff=DIFF, **overrides):
        studio = studio or FakeLmStudio(loaded=["model-a"])
        state = orch.RunState(
            config=config or self.config(), loader=ModelLoader(BASE, http=studio), client=object(), repo_root=Path("."),
            head="0" * 40, diff=diff, max_reviewers=1, complete=complete, recorder=NullRecorder(), **overrides)
        return orch.run_orchestrated(state, orch.RulesPolicy("reasoning")), studio

    def test_the_checking_model_is_beside_the_reviewers_and_unloaded_after(self):
        during = []
        studio = FakeLmStudio(loaded=["model-a"])

        def complete(client, model, system, content, **options):
            during.append(("watch" in options, sorted(studio.loaded)))
            return json.dumps({"findings": []})

        self.run_review(complete, studio)
        self.assertEqual(during, [(True, ["checker", "model-a"])])
        self.assertEqual(sorted(studio.loaded), ["model-a"])

    def test_a_stopped_reply_says_why_and_the_review_goes_on(self):
        def complete(client, model, system, content, **options):
            openai_lib._usage_state.cut_off = openai_lib.CutOff(None, stopped="answered 0.90 and 0.95")
            return ""

        text, _studio = self.run_review(complete)
        self.assertIn("INCOMPLETE REVIEW", text)
        self.assertIn("stopped because it was no longer getting anywhere (answered 0.90 and 0.95)", text)

    def test_the_chunk_after_a_stopped_one_is_still_reviewed(self):
        # Two files, each too long to share a request with the other.
        first = DIFF.replace("+x = 1", "+x = 1  # " + "a" * 300)
        diff = first + first.replace("a.py", "b.py")
        asked = []

        def complete(client, model, system, content, **options):
            asked.append(content)
            if len(asked) == 1:
                openai_lib._usage_state.cut_off = openai_lib.CutOff(None, stopped="answered 0.90 and 0.95")
                return ""
            finding = {"file": "b.py", "line": 1, "severity": "low", "claim": "the second chunk was read", "quote": "x = 1"}
            return json.dumps({"findings": [finding]})

        text, _studio = self.run_review(complete, diff=diff, chunk_chars=500)
        self.assertEqual(len(asked), 2)
        self.assertIn("INCOMPLETE REVIEW", text)
        self.assertIn("the second chunk was read", text)

    def test_a_review_whose_checks_all_fail_says_so(self):
        answered = threading.Event()

        def complete(client, model, system, content, **options):
            if model == "checker":
                answered.set()
                raise RuntimeError("HTTP 400")
            watch = options["watch"]
            watch.feed("x" * 10)
            watch._checker.clock = lambda: watch._last + 100
            watch.feed("x" * 10)
            answered.wait(30)
            watch._pending.result()
            return json.dumps({"findings": []})

        text, _studio = self.run_review(complete, config=self.config(minChars=1))
        self.assertIn("the stuck check gave no answer 1 of 1 time(s)", text)
        self.assertIn("RuntimeError: HTTP 400", text)

    def test_without_the_section_nothing_is_watched_or_loaded(self):
        data = self.data()
        del data["stuckCheck"]
        seen = []

        def complete(client, model, system, content, **options):
            seen.append("watch" in options)
            return json.dumps({"findings": []})

        _text, studio = self.run_review(complete, config=validate_reviewers(data, base_dir=self.folder))
        self.assertEqual(seen, [False])
        self.assertEqual(studio.posts("/api/v1/models/load"), [])

    def test_a_checking_model_that_cannot_be_loaded_leaves_the_review_unwatched_and_says_so(self):
        seen = []

        def complete(client, model, system, content, **options):
            seen.append("watch" in options)
            return json.dumps({"findings": []})

        text, _studio = self.run_review(complete, FakeLmStudio(loaded=["model-a"], capacity=1))
        self.assertEqual(seen, [False])
        self.assertIn("the stuck check did not run", text)

    def test_one_that_must_already_be_loaded_and_is_not_refuses_the_review(self):
        config = self.config()
        check = config.stuck_check
        config = replace(config, stuck_check=replace(check, checker=replace(check.checker, load_on_demand=False)))
        with self.assertRaises(ModelNotLoadedError):
            self.run_review(lambda *a, **k: self.fail("no request"), config=config)


if __name__ == "__main__":
    unittest.main()
