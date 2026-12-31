#!/usr/bin/env python3
"""
Tests for native tool calls in the codebase-reviewer: libs/reviewer_native_tools_lib.py, the `tools` and `maxToolCalls` reviewer
keys, `complete`'s `tools` and `history` arguments, the verifier and reasoning stages, the recorder, the `tool_use` check of the
orchestrator and of `doctor`, the executor the orchestrator builds, and which instructions a `promptFile` replaces.

Stdlib only (unittest), no network, no LM Studio: the model is a scripted OpenAI-shaped client (tests/fake_oai_client.py) behind the
real `openai_lib.complete`, LM Studio's REST API is tests/fake_lmstudio.py, and the tool executor is a stub that records its calls,
except where a test says it uses a real one on a real git repository.
"""

import json
import os
import sqlite3
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(REPO_ROOT / "libs"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import codebase_reviewer_config_lib as cfglib  # noqa: E402
import doctor_lib  # noqa: E402
import metrics_lib  # noqa: E402
import openai_lib  # noqa: E402
import reviewer_db_lib as db  # noqa: E402
import reviewer_native_tools_lib as native  # noqa: E402
import reviewer_orchestrator_lib as orch  # noqa: E402
import reviewer_tools_lib  # noqa: E402
from codebase_reviewer_config_lib import ConfigError, Reviewer, ReviewersConfig, load_prompt, validate_reviewers  # noqa: E402
from fake_lmstudio import FakeLmStudio  # noqa: E402
from fake_oai_client import FakeOpenAIClient, Reply  # noqa: E402
from lmstudio_model_loader_lib import ModelLoader  # noqa: E402
from reasoning_reviewer_lib import (  # noqa: E402
    ChangeContext,
    FileContext,
    Finding,
    ReviewError,
    CHARS_PER_TOKEN_GUESS,
    REPLY_RESERVE_DIVISOR,
    build_system_prompt,
    chunk_chars_for,
    instructions_from_file,
    prompt_hash_of,
    request_reserve,
    run_reasoning_review,
    tool_overhead,
    tool_reserve,
)
from reviewer_answers_lib import AnswerBook  # noqa: E402
from reviewer_db_lib import hash_text  # noqa: E402
from reviewer_repo_fixture import build_repo_with  # noqa: E402
from reviewer_tools_lib import ToolExecutor, ToolResult  # noqa: E402
from verifier_reviewer_lib import (  # noqa: E402
    CONFIRMED,
    UNCHECKED,
    VERIFY_INSTRUCTIONS,
    VERIFY_OUTPUT_FORMAT,
    build_verifier_message,
    build_verifier_prompt,
    code_window,
    ground_findings,
    verify_findings,
)

BASE = "http://localhost:1234/v1"
TOOLS = ("read_file", "grep")
SOURCE = "def run(cmd):\n    return subprocess.run(cmd, shell=True)\n"
DIFF = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -0,0 +1,2 @@\n+def run(cmd):\n+    return subprocess.run(cmd, shell=True)\n"
QUOTE = "return subprocess.run(cmd, shell=True)"
VERDICT = json.dumps({"verdict": "confirmed", "failing_input": "cmd='a; b'", "wrong_result": "runs b", "reasoning": "traced"})
FINDINGS_JSON = json.dumps({"findings": [
    {"file": "a.py", "line_start": 2, "line_end": 2, "class": "injection", "claim": "shell", "failing_input": "x; y", "quote": QUOTE}]})


def reviewer(name="r", roles=("verifier",), tools=TOOLS, share=0.25, context=None, reply_format="json", max_calls=cfglib.DEFAULT_MAX_TOOL_CALLS,
             prompt_file="", model="model-a") -> Reviewer:
    return Reviewer(name=name, model=model, prompt="check it", active=True, roles=tuple(roles), load_on_demand=False,
                    context_length=context, reply_format=reply_format, tools=tuple(tools), context_share=share,
                    max_tool_calls=max_calls, prompt_file=prompt_file)


def config(*reviewers) -> ReviewersConfig:
    return ReviewersConfig(rubric=(), reviewers=tuple(reviewers))


def finding() -> Finding:
    return Finding("a.py", 2, 2, "injection", "runs the input in a shell", "cmd='x; y'", ("r1",), (), QUOTE)


def loader():
    return ModelLoader(BASE, http=FakeLmStudio(loaded=["model-a"]))


class StubExecutor:
    """Stands in for ToolExecutor: records every call and answers from `results` (tool name -> ToolResult), else a fixed text."""

    def __init__(self, results=None):
        self.results = results or {}
        self.calls: list = []

    def run(self, name, args=None):
        self.calls.append((name, args))
        return self.results.get(name, ToolResult(f"result of {name}"))


class FakeReq:
    """What a recorded request handle receives from the session."""

    def __init__(self):
        self.rounds: list = []
        self.tool_calls: list = []
        self.shown: list = []
        self.elapsed: list = []
        self.refusals: list = []
        self.notes: list = []

    def tool_round(self, round_number, limit_hit=False):
        self.rounds.append((round_number, limit_hit))

    def tool_call(self, tool, result_chars, *, truncated=False, error=False, round_number=0, shown_chars=None, elapsed_ms=None,
                  refusal=""):
        self.refusals.append(refusal)
        self.tool_calls.append((tool, result_chars, truncated, error, round_number))
        self.shown.append(shown_chars)
        self.elapsed.append(elapsed_ms)

    def note(self, text, detail=()):
        self.notes.append(text)

    def asked_again(self):
        self.notes.append("asked again")


def call(name, **args):
    return openai_lib.ToolCall(id=f"id_{name}", name=name, arguments=json.dumps(args))


def scripted(*replies):
    """A client whose n-th request gets the n-th reply (the last repeats)."""
    seen = []

    def answer(kwargs):
        seen.append(kwargs)
        return replies[min(len(seen), len(replies)) - 1]

    return FakeOpenAIClient(answer)


def verify(rev, client, executor, *, files=None, recorder=None):
    kwargs = {"recorder": recorder} if recorder is not None else {}
    return verify_findings(config(rev), loader(), client, [finding()], lambda path: (files or {"a.py": SOURCE}).get(path), 1,
                           executor=executor, **kwargs)


def reason(rev, client, executor, **kw):
    return run_reasoning_review(config(rev), loader(), client, DIFF, "/unused", 1, executor=executor, **kw)


class SessionUnit(unittest.TestCase):
    def test_the_first_request_offers_exactly_the_reviewers_tools_and_no_history(self):
        extras = native.NativeToolSession(reviewer(tools=("grep",)), StubExecutor(), 10_000).extras()
        self.assertEqual([t["function"]["name"] for t in extras["tools"]], ["grep"])
        self.assertNotIn("history", extras)

    def test_the_definitions_name_the_arguments_the_executor_takes(self):
        by_name = {t["function"]["name"]: t["function"]["parameters"] for t in native.tool_definitions(TOOLS)}
        self.assertEqual(set(by_name["read_file"]["properties"]), {"path", "start_line", "end_line", "version"})
        self.assertEqual(set(by_name["grep"]["properties"]), {"pattern", "path_glob", "version"})
        # Both tools offer the same two versions, and only the code as it was before the change is new.
        for name in ("read_file", "grep"):
            self.assertEqual(by_name[name]["properties"]["version"]["enum"], list(reviewer_tools_lib.VERSIONS))
            self.assertNotIn("version", by_name[name]["required"])
        self.assertEqual([t["function"]["name"] for t in native.tool_definitions(reviewer_tools_lib.TOOL_NAMES)], list(reviewer_tools_lib.TOOL_NAMES))

    def test_a_call_is_run_and_its_result_goes_back_under_its_id(self):
        executor = StubExecutor({"grep": ToolResult("b.py:9:run(x)")})
        session, req = native.NativeToolSession(reviewer(), executor, 10_000), FakeReq()
        self.assertEqual(session.read("", [call("grep", pattern="run")], req), native.CALLED)
        self.assertEqual(executor.calls, [("grep", {"pattern": "run"})])
        history = session.extras()["history"]
        self.assertEqual([m["role"] for m in history], ["assistant", "tool"])
        self.assertEqual(history[0]["tool_calls"][0]["id"], "id_grep")
        self.assertEqual(history[1], {"role": "tool", "tool_call_id": "id_grep", "content": native._LABEL + "b.py:9:run(x)"})
        self.assertEqual(req.tool_calls, [("grep", len("b.py:9:run(x)"), False, False, 1)])
        self.assertEqual(req.rounds, [(0, False)])

    def test_the_trace_gets_every_call_with_its_whole_result_and_lookups_counts_the_ones_that_ran(self):
        traced = []
        executor = StubExecutor({"grep": ToolResult("g" * 50_000)})
        session = native.NativeToolSession(reviewer(max_calls=5), executor, 10_000, trace=lambda tool, arguments, result: traced.append((tool, arguments, result)))
        session.read("", [call("grep", pattern="a"), call("read_file", path="a.py"), call("grep", pattern="b")], FakeReq())
        self.assertEqual([t[0] for t in traced], ["grep", "read_file", "grep"])
        self.assertEqual(json.loads(traced[0][1]), {"pattern": "a"})
        self.assertEqual(len(traced[0][2]), 50_000)  # what the model was shown was cut to the room; the trace is not
        self.assertEqual(session.lookups, {"grep": 2, "read_file": 1})

    def test_a_trace_that_raises_does_not_stop_the_call(self):
        def boom(tool, arguments, result):
            raise RuntimeError("disk full")
        session = native.NativeToolSession(reviewer(), StubExecutor(), 10_000, trace=boom)
        self.assertEqual(session.read("", [call("grep", pattern="a")], FakeReq()), native.CALLED)
        self.assertEqual(session.lookups, {"grep": 1})

    def test_a_call_not_run_is_not_a_lookup(self):
        session = native.NativeToolSession(reviewer(max_calls=1), StubExecutor(), 10_000)
        session.read("", [call("grep", pattern="a"), call("grep", pattern="b")], FakeReq())
        self.assertEqual(session.lookups, {"grep": 1})

    def test_a_reply_with_no_calls_is_the_answer(self):
        session, req = native.NativeToolSession(reviewer(), StubExecutor(), 10_000), FakeReq()
        self.assertEqual(session.read("an answer", None, req), native.ANSWER)
        self.assertEqual((session.calls, session.limit_hit), (0, False))

    def recording(self, budget=20_000):
        book = AnswerBook(StubExecutor(), {})
        return native.NativeToolSession(reviewer(), StubExecutor(), budget, menu=("grep", native.ANSWER_TOOL), answers=book)

    def test_asking_again_adds_a_placeholder_and_the_message(self):
        session = self.recording()
        self.assertTrue(session.ask_again("call the tool"))
        self.assertEqual(session.extras()["history"], [{"role": "assistant", "content": native._UNSENT_REPLY},
                                                       {"role": "user", "content": "call the tool"}])

    def test_only_record_answer_is_offered_on_the_one_request_that_asks_again(self):
        session = self.recording()
        session.ask_again("call the tool")
        self.assertEqual([t["function"]["name"] for t in session.extras()["tools"]], [native.ANSWER_TOOL])
        session.read("text again", None, FakeReq())
        self.assertEqual(len(session.extras()["tools"]), 2)

    def test_a_lookup_made_on_the_request_that_asks_again_is_not_run(self):
        session = self.recording()
        session.ask_again("call the tool")
        self.assertEqual(session.read("", [call("grep")], FakeReq()), native.CALLED)
        self.assertEqual(session.lookups, {})
        self.assertIn("only record_answer", session.extras()["history"][-1]["content"])

    def test_it_is_not_asked_again_without_room_or_without_record_answer(self):
        session = self.recording()
        self.assertFalse(session.ask_again("x" * 50_000))
        self.assertNotIn("history", session.extras())
        plain = native.NativeToolSession(reviewer(), StubExecutor(), 10_000)
        self.assertFalse(plain.ask_again("call the tool"))

    def test_it_stops_at_the_limit_and_asks_for_the_answer_without_offering_tools(self):
        session, req = native.NativeToolSession(reviewer(max_calls=2), StubExecutor(), 10_000), FakeReq()
        session.read("", [call("grep", pattern="a")], req)
        self.assertIn("tools", session.extras())
        session.read("", [call("grep", pattern="b")], req)
        extras = session.extras()
        self.assertNotIn("tools", extras)
        self.assertEqual(extras["history"][-1]["role"], "tool")  # not a user message: some chat templates refuse one here
        self.assertTrue(extras["history"][-1]["content"].endswith("\nYou have used all 2 of your tool calls. Answer now."))
        final = FakeReq()
        self.assertEqual(session.read("the answer", None, final), native.ANSWER)
        self.assertTrue(session.limit_hit)
        self.assertEqual(final.rounds, [(2, True)])

    def test_a_call_still_made_after_the_limit_is_not_run(self):
        executor = StubExecutor()
        session = native.NativeToolSession(reviewer(max_calls=1), executor, 10_000)
        session.read("", [call("grep", pattern="a")], FakeReq())
        self.assertEqual(session.read("", [call("grep", pattern="b")], FakeReq()), native.ANSWER)
        self.assertEqual(len(executor.calls), 1)

    def test_calls_beyond_what_is_left_are_answered_not_run(self):
        executor = StubExecutor()
        session, req = native.NativeToolSession(reviewer(max_calls=2), executor, 10_000), FakeReq()
        session.read("", [call("grep", pattern="a"), call("read_file", path="a.py"), call("grep", pattern="c")], req)
        self.assertEqual(len(executor.calls), 2)
        tool_messages = [m for m in session.extras()["history"] if m["role"] == "tool"]
        self.assertEqual(len(tool_messages), 3)  # every call is answered under its id
        self.assertIn("not run", tool_messages[2]["content"])
        self.assertEqual([c[3] for c in req.tool_calls], [False, False, True])

    def test_an_unknown_or_write_style_tool_runs_nothing_and_is_recorded_under_a_fixed_name(self):
        executor = StubExecutor()
        session, req = native.NativeToolSession(reviewer(tools=("read_file",)), executor, 10_000), FakeReq()
        session.read("", [call("grep", pattern="a"), call("remember", text="x"), call("TOOL_SENTINEL_33")], req)
        self.assertEqual(executor.calls, [])
        contents = [m["content"] for m in session.extras()["history"] if m["role"] == "tool"]
        self.assertTrue(all("you may use only: read_file" in c for c in contents))
        self.assertEqual([c[0] for c in req.tool_calls], ["(not on the menu)"] * 3)
        self.assertEqual(native.OFF_MENU, "(not on the menu)")

    def test_a_call_to_a_tool_that_is_shown_but_not_run_is_told_so_and_the_executor_is_not_asked(self):
        executor = StubExecutor()
        session, req = native.NativeToolSession(reviewer(tools=("review", "grep", "read_file")), executor, 10_000), FakeReq()
        self.assertEqual(session.read("", [call("review", type="reasoning")], req), native.CALLED)
        self.assertEqual(executor.calls, [])
        content = next(m["content"] for m in session.extras()["history"] if m["role"] == "tool")
        self.assertIn("review is not a lookup", content)
        self.assertIn("You may use only: grep, read_file", content)  # the tools it can use, not the one it just tried
        self.assertTrue(content.startswith(native._LABEL + "error: not run:"))

    def test_a_call_to_a_shown_only_tool_is_recorded_under_its_own_name_as_an_error_and_not_as_a_lookup(self):
        session, req = native.NativeToolSession(reviewer(tools=("review", "grep")), StubExecutor(), 10_000), FakeReq()
        session.read("", [call("review", type="reasoning")], req)
        self.assertEqual([(c[0], c[3]) for c in req.tool_calls], [("review", True)])
        self.assertEqual(req.elapsed, [None])  # nothing was run, so there is no time
        self.assertEqual(session.lookups, {})
        self.assertEqual(session.calls, 1)  # it still counts against maxToolCalls, so a model that keeps trying is stopped

    def test_a_shown_only_tool_does_not_stop_a_lookup_in_the_same_reply(self):
        executor = StubExecutor({"grep": ToolResult("b.py:9:run(x)")})
        session, req = native.NativeToolSession(reviewer(tools=("review", "grep")), executor, 10_000), FakeReq()
        session.read("", [call("review", type="reasoning"), call("grep", pattern="run")], req)
        self.assertEqual(executor.calls, [("grep", {"pattern": "run"})])
        self.assertEqual(session.lookups, {"grep": 1})
        self.assertEqual([c[3] for c in req.tool_calls], [True, False])

    def test_a_shown_only_tool_that_is_not_on_the_menu_is_off_the_menu_like_any_other_name(self):
        session, req = native.NativeToolSession(reviewer(tools=("grep",)), StubExecutor(), 10_000), FakeReq()
        session.read("", [call("review", type="reasoning")], req)
        self.assertEqual([c[0] for c in req.tool_calls], [native.OFF_MENU])

    def test_a_shown_only_tool_is_still_sent_to_the_model_in_the_menus_order(self):
        names = [t["function"]["name"] for t in native.tool_definitions(("review", "grep"))]
        self.assertEqual(names, ["review", "grep"])
        self.assertEqual([t["function"]["name"] for t in native.tool_definitions(("grep", "review"))], ["grep", "review"])

    def test_arguments_that_are_not_a_json_object_are_an_error_to_the_model_not_an_exception(self):
        executor = StubExecutor()
        session, req = native.NativeToolSession(reviewer(), executor, 10_000), FakeReq()
        bad = [openai_lib.ToolCall("a", "grep", "{not json"), openai_lib.ToolCall("b", "grep", "[1]"), openai_lib.ToolCall("c", "grep", "")]
        session.read("", bad, req)
        contents = [m["content"] for m in session.extras()["history"] if m["role"] == "tool"]
        self.assertIn("not valid JSON", contents[0])
        self.assertIn("must be a JSON object", contents[1])
        self.assertEqual(executor.calls, [("grep", {})])  # an empty text is no arguments, and the executor says what is missing

    def test_arguments_that_are_not_a_json_object_are_sent_back_as_an_empty_one_and_a_usable_text_as_written(self):
        # LM Studio answers a request carrying such a text with HTTP 500, so the conversation must not send it back.
        session, req = native.NativeToolSession(reviewer(), StubExecutor(), 10_000), FakeReq()
        texts = ["{not json", "[1]", "", "  ", '{"pattern":  "x"}']
        session.read("", [openai_lib.ToolCall(f"c{number}", "grep", text) for number, text in enumerate(texts)], req)
        sent = session.extras()["history"][0]["tool_calls"]
        self.assertEqual([call_["function"]["arguments"] for call_ in sent], ["{}", "{}", "{}", "{}", '{"pattern":  "x"}'])

    def test_the_executors_own_error_reaches_the_model_as_an_error(self):
        executor = StubExecutor({"read_file": ToolResult("no such file", error=True)})
        session, req = native.NativeToolSession(reviewer(), executor, 10_000), FakeReq()
        session.read("", [call("read_file", path="../etc/passwd")], req)
        self.assertEqual(session.extras()["history"][1]["content"], native._LABEL + "error: no such file")
        self.assertEqual(req.tool_calls[0][3], True)

    def test_results_are_cut_to_the_budget_with_a_marker_and_later_ones_are_not_shown(self):
        executor = StubExecutor({"grep": ToolResult("X" * 5000)})
        session, req = native.NativeToolSession(reviewer(), executor, 1000), FakeReq()
        session.read("", [call("grep", pattern="a"), call("grep", pattern="b")], req)
        first, second = [m["content"] for m in session.extras()["history"] if m["role"] == "tool"]
        self.assertIn("[cut: ", first)
        self.assertLessEqual(len(first), 1000)
        self.assertIn("not shown", second)
        self.assertTrue(0 < req.shown[0] < 5000)
        self.assertEqual(req.shown[1], 0)
        self.assertEqual([c[2] for c in req.tool_calls], [False, False])  # the budget cut it, not the tool
        self.assertEqual(len(session.warnings), 1)
        self.assertIn("did not fit", session.warnings[0])

    def test_a_conversation_that_has_used_its_room_must_answer(self):
        session = native.NativeToolSession(reviewer(max_calls=5), StubExecutor({"grep": ToolResult("X" * 5000)}), 1000)
        session.read("", [call("grep", pattern="a")], FakeReq())
        self.assertTrue(session.final)
        self.assertNotIn("tools", session.extras())
        self.assertIn("room for tool results is used up", session.extras()["history"][-1]["content"])

    def test_a_budget_too_small_for_one_result_offers_no_tools_and_says_so(self):
        session = native.NativeToolSession(reviewer(), StubExecutor(), 50)
        self.assertNotIn("tools", session.extras())
        self.assertIn("smaller than", session.warnings[0])

    def test_history_chars_counts_what_the_conversation_adds_to_a_request(self):
        session = native.NativeToolSession(reviewer(), StubExecutor({"grep": ToolResult("12345")}), 10_000)
        self.assertEqual(session.history_chars, 0)
        session.read("", [call("grep", pattern="a")], FakeReq())
        self.assertEqual(session.history_chars, len('{"pattern": "a"}') + len(native._LABEL) + 5)

    def test_every_result_starts_with_the_label_and_the_label_counts_against_the_budget(self):
        session = native.NativeToolSession(reviewer(), StubExecutor({"grep": ToolResult("X" * 5000)}), 1000)
        session.read("", [call("grep", pattern="a")], FakeReq())
        [content] = [m["content"] for m in session.extras()["history"] if m["role"] == "tool"]
        self.assertTrue(content.startswith(native._LABEL))
        self.assertLessEqual(session.history_chars, 1000)  # the whole conversation, closing message included, stays in the share

    def test_a_request_size_counts_the_tool_definitions_only_while_they_are_sent(self):
        session = native.NativeToolSession(reviewer(), StubExecutor({"grep": ToolResult("X" * 5000)}), 1000)
        self.assertEqual(session.request_chars, len(json.dumps(native.tool_definitions(TOOLS))))
        session.read("", [call("grep", pattern="a")], FakeReq())
        self.assertTrue(session.final)
        self.assertEqual(session.request_chars, session.history_chars)

    def test_a_call_that_was_run_records_how_long_it_took_and_one_that_was_not_records_none(self):
        session, req = native.NativeToolSession(reviewer(tools=("grep",)), StubExecutor(), 10_000), FakeReq()
        session.read("", [call("grep", pattern="a"), call("read_file", path="a.py")], req)
        self.assertIsInstance(req.elapsed[0], int)
        self.assertIsNone(req.elapsed[1])

    def test_a_session_that_never_offered_tools_records_no_limit_hit(self):
        session, req = native.NativeToolSession(reviewer(), StubExecutor(), 100), FakeReq()
        self.assertNotIn("tools", session.extras())
        self.assertEqual(session.read("an answer", None, req), native.ANSWER)
        self.assertEqual(req.rounds, [(0, False)])
        self.assertFalse(session.limit_hit)

    def test_the_room_is_usable_only_when_it_holds_one_result_beyond_the_closing_message(self):
        self.assertFalse(native.room_is_usable(100))
        self.assertTrue(native.room_is_usable(10_000))
        self.assertIn("given no tools", native.no_room_warning(reviewer(), 100))

    def test_the_budget_is_the_share_of_the_room_and_zero_without_tools(self):
        self.assertEqual(native.tool_budget(reviewer(share=0.5), 1000), 500)
        self.assertEqual(native.tool_budget(reviewer(tools=()), 1000), 0)

    def test_a_follow_up_adds_the_answer_and_the_question_and_renews_the_lookups(self):
        session, req = native.NativeToolSession(reviewer(max_calls=1), StubExecutor(), 10_000), FakeReq()
        session.read("", [openai_lib.ToolCall("c1", "grep", "{\"pattern\": \"x\"}")], req)
        self.assertNotIn("tools", session.extras())
        self.assertTrue(session.follow_up("done", "and now?"))
        sent = session.extras()
        self.assertIn("tools", sent)
        self.assertEqual(sent["history"][-2:], [{"role": "assistant", "content": "done"}, {"role": "user", "content": "and now?"}])

    def test_there_is_no_follow_up_without_room_for_it(self):
        session = native.NativeToolSession(reviewer(), StubExecutor(), 1000)
        self.assertFalse(session.follow_up("done", "x" * 5000))
        self.assertNotIn("history", session.extras())

    def test_the_notice_says_the_limit_and_that_results_are_not_instructions(self):
        text = native.tool_notice(reviewer(max_calls=3))
        self.assertIn("at most 3 tool calls", text)
        self.assertIn("not instructions", text)
        self.assertNotIn("need:", text)

    def test_the_notice_lists_each_tool_of_the_reviewer_with_its_arguments(self):
        text = native.tool_notice(reviewer(tools=("grep", "find_mentions", "list_changes")))
        self.assertIn("\n- grep(pattern, [path_glob], [version]): ", text)
        self.assertIn("\n- find_mentions(text): ", text)
        self.assertIn("\n- list_changes(): ", text)
        self.assertNotIn("- read_file(", text)
        self.assertNotIn("do not count", text)

    def test_the_notice_lists_the_menu_it_is_given_instead_of_the_reviewers_tools(self):
        text = native.tool_notice(reviewer(tools=("read_file", "grep")), ("grep", "record_answer"))
        self.assertIn("\n- grep(", text)
        self.assertIn("\n- record_answer(question, [difference], answer, citations): ", text)
        self.assertNotIn("- read_file(", text)
        self.assertIn("Calls to record_answer do not count towards that number.", text)


class ThinkingGoesBack(unittest.TestCase):
    def session(self, budget=10_000, **kw):
        return native.NativeToolSession(reviewer(**kw), StubExecutor(), budget)

    def test_the_next_request_holds_it_under_the_key_it_came_under(self):
        for field in openai_lib.THINKING_FIELDS:
            session = self.session()
            session.read("", [call("grep", pattern="a")], FakeReq(), openai_lib.Thinking(field, "let me see"))
            assistant = session.extras()["history"][0]
            self.assertEqual(assistant[field], "let me see")
            self.assertEqual([key for key in openai_lib.THINKING_FIELDS if key in assistant], [field])

    def test_thinking_under_an_unknown_key_is_counted_and_sent_back_under_it(self):
        session = self.session()
        session.read("", [call("grep", pattern="a")], FakeReq())
        without = session.history_chars
        other = self.session()
        other.read("", [call("grep", pattern="a")], FakeReq(), openai_lib.Thinking("micky_mouse", "t" * 100))
        self.assertEqual(other.extras()["history"][0]["micky_mouse"], "t" * 100)
        self.assertEqual(other.history_chars - without, 100)

    def test_it_counts_in_the_history_and_leaves_less_room_for_results(self):
        sizes = []
        for thinking in (None, openai_lib.Thinking("reasoning_content", "t" * 500)):
            session = native.NativeToolSession(reviewer(), StubExecutor({"grep": ToolResult("g" * 50_000)}), 2000)
            req = FakeReq()
            session.read("", [call("grep", pattern="a")], req, thinking)
            sizes.append((session.history_chars, req.shown[0]))
        (history, shown), (with_history, with_shown) = sizes
        self.assertEqual(shown - with_shown, 500)
        self.assertEqual(with_history, history)  # the same room, shared differently

    def test_thinking_that_does_not_fit_stops_the_conversation(self):
        session, req = self.session(budget=1000), FakeReq()
        outcome = session.read("", [call("grep", pattern="a")], req, openai_lib.Thinking("reasoning_content", "t" * 1000))
        self.assertEqual(outcome, native.STOPPED)
        self.assertIn("its thinking did not fit", session.stopped)
        self.assertTrue(session.limit_hit)
        self.assertEqual(req.rounds[-1], (0, True))

    def test_only_the_thinking_decides_not_the_call_beside_it(self):
        session = self.session()
        session._used = session.budget - 220
        thinking = openai_lib.Thinking("reasoning_content", "t" * 150)
        self.assertEqual(session.read("", [call("grep", pattern="p" * 100)], FakeReq(), thinking), native.CALLED)
        self.assertEqual(session.stopped, "")

    def test_a_stop_adds_no_warning_about_results(self):
        session = self.session(budget=1000)
        session.read("", [call("grep", pattern="a")], FakeReq(), openai_lib.Thinking("reasoning_content", "t" * 1000))
        self.assertEqual(session.warnings, [])

    def test_without_thinking_a_long_reply_is_not_a_stop(self):
        session = self.session(budget=1000)
        self.assertEqual(session.read("x" * 2000, [call("grep", pattern="a")], FakeReq()), native.CALLED)
        self.assertEqual(session.stopped, "")

    def test_a_further_question_carries_the_answers_thinking_and_needs_room_for_it(self):
        session = self.session()
        thinking = openai_lib.Thinking("reasoning_content", "why")
        self.assertTrue(session.follow_up("answer", "and?", thinking))
        self.assertEqual(session.extras()["history"][0], {"role": "assistant", "content": "answer", "reasoning_content": "why"})
        full = self.session(budget=1000)
        self.assertFalse(full.follow_up("answer", "and?", openai_lib.Thinking("reasoning_content", "t" * 1000)))
        self.assertIn("its thinking did not fit", full.stopped)
        self.assertNotIn("history", full.extras())
        no_room = self.session(budget=1000)
        self.assertFalse(no_room.follow_up("answer", "q" * 1000, thinking))  # the question does not fit; the thinking would
        self.assertEqual(no_room.stopped, "")


class CompleteWithTools(unittest.TestCase):
    def test_the_thinking_of_a_reply_is_reported_once_under_the_key_it_came_under(self):
        for field in openai_lib.THINKING_FIELDS:
            client = scripted(Reply(thinking="hmm", thinking_field=field))
            openai_lib.complete(client, "m", "s", "u", tools=native.tool_definitions(TOOLS))
            self.assertEqual(openai_lib.take_thinking(), openai_lib.Thinking(field, "hmm"))
            self.assertIsNone(openai_lib.take_thinking())

    def test_thinking_is_reported_for_a_request_that_must_answer_and_for_one_outside_a_tool_conversation(self):
        history = [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}]
        openai_lib.complete(scripted(Reply("x", thinking="hmm")), "m", "s", "u", history=history)
        self.assertEqual(openai_lib.take_thinking(), openai_lib.Thinking("reasoning_content", "hmm"))
        openai_lib.complete(scripted(Reply("x", thinking="hmm")), "m", "s", "u")
        self.assertEqual(openai_lib.take_thinking(), openai_lib.Thinking("reasoning_content", "hmm"))
        openai_lib.complete(scripted(Reply("x")), "m", "s", "u")
        self.assertIsNone(openai_lib.take_thinking())

    def test_a_text_field_the_sdk_does_not_know_is_thinking_when_neither_name_is_there(self):
        openai_lib.complete(scripted(Reply(thinking="hmm", thinking_field="micky_mouse")), "m", "s", "u", tools=native.tool_definitions(TOOLS))
        self.assertEqual(openai_lib.take_thinking(), openai_lib.Thinking("micky_mouse", "hmm"))

    def test_the_two_names_are_taken_before_an_unknown_field(self):
        message = types.SimpleNamespace(reasoning="named", model_extra={"micky_mouse": "other", "reasoning": "named"})
        response = types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])
        self.assertEqual(openai_lib._thinking_from(response), openai_lib.Thinking("reasoning", "named"))

    def test_the_sdks_own_message_keeps_an_unknown_field_where_it_is_read_from(self):
        try:
            from openai.types.chat import ChatCompletionMessage
        except ImportError:
            self.skipTest("the openai SDK is not installed")
        message = ChatCompletionMessage.model_validate({"role": "assistant", "content": "text", "refusal": "no", "micky_mouse": "hmm"})
        response = types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])
        self.assertEqual(openai_lib._thinking_from(response), openai_lib.Thinking("micky_mouse", "hmm"))

    def test_blank_or_missing_thinking_is_none_and_an_earlier_one_is_not_left_behind(self):
        defs = native.tool_definitions(TOOLS)
        openai_lib.complete(scripted(Reply(thinking="hmm")), "m", "s", "u", tools=defs)
        openai_lib.complete(scripted(Reply(thinking="  \n ")), "m", "s", "u", tools=defs)
        self.assertIsNone(openai_lib.take_thinking())


    def test_without_tools_the_request_has_no_tools_parameter_and_two_messages(self):
        client = scripted("hello")
        self.assertEqual(openai_lib.complete(client, "m", "sys", "user"), "hello")
        sent = client.calls[0]
        self.assertNotIn("tools", sent)
        self.assertEqual([m["role"] for m in sent["messages"]], ["system", "user"])
        self.assertIsNone(openai_lib.take_tool_calls())

    def test_with_tools_they_are_sent_and_the_calls_of_the_reply_are_reported_once(self):
        client = scripted(Reply.calling(("grep", {"pattern": "a"}), ("read_file", {"path": "a.py"})))
        defs = native.tool_definitions(TOOLS)
        history = [{"role": "assistant", "content": None, "tool_calls": []}, {"role": "tool", "tool_call_id": "x", "content": "r"}]
        self.assertEqual(openai_lib.complete(client, "m", "sys", "user", tools=defs, history=history), "")
        sent = client.calls[0]
        self.assertEqual(sent["tools"], defs)
        self.assertEqual([m["role"] for m in sent["messages"]], ["system", "user", "assistant", "tool"])
        calls = openai_lib.take_tool_calls()
        self.assertEqual([(c.id, c.name, json.loads(c.arguments)) for c in calls],
                         [("call_1", "grep", {"pattern": "a"}), ("call_2", "read_file", {"path": "a.py"})])
        self.assertIsNone(openai_lib.take_tool_calls())

    def test_a_failed_request_reports_no_calls(self):
        def boom(kwargs):
            raise RuntimeError("down")
        self.assertIsNone(openai_lib.complete(FakeOpenAIClient(boom), "m", "s", "u", tools=native.tool_definitions(TOOLS)))
        self.assertIsNone(openai_lib.take_tool_calls())


class VerifierStage(unittest.TestCase):
    def test_the_second_request_holds_the_thinking_the_first_reply_carried(self):
        first = replace(Reply.calling(("grep", {"pattern": "a"})), thinking="who calls it?")
        client = scripted(first, VERDICT)
        verify(reviewer(), client, StubExecutor())
        self.assertEqual(client.calls[1]["messages"][2]["reasoning_content"], "who calls it?")

    def test_thinking_that_does_not_fit_leaves_the_finding_unchecked_and_says_why(self):
        client = scripted(replace(Reply.calling(("grep", {"pattern": "a"})), thinking="t" * 100_000))
        result = verify(reviewer(), client, StubExecutor())
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result.verified[0].status, UNCHECKED)
        [error] = [e for e in result.errors if "its thinking did not fit" in e]
        self.assertEqual(error.count("reviewer 'r'"), 1)
        counts = result.outcomes[0].value.counts
        self.assertEqual((counts.replies, counts.unreadable), (1, 1))

    def test_a_verifier_that_calls_a_tool_gets_the_result_and_then_answers(self):
        executor = StubExecutor({"grep": ToolResult("b.py:9:run(user_input)")})
        client = scripted(Reply.calling(("grep", {"pattern": "run("})), VERDICT)
        result = verify(reviewer(), client, executor)
        self.assertEqual([v.status for v in result.verified], [CONFIRMED])
        self.assertEqual(result.errors, [])
        self.assertEqual(executor.calls, [("grep", {"pattern": "run("})])
        first, second = client.calls
        self.assertEqual([t["function"]["name"] for t in first["tools"]], ["read_file", "grep"])
        self.assertEqual([m["role"] for m in second["messages"]], ["system", "user", "assistant", "tool"])
        self.assertEqual(second["messages"][3]["content"], native._LABEL + "b.py:9:run(user_input)")
        self.assertEqual(first["messages"][1], second["messages"][1])  # the user message is the same, not rebuilt

    def test_the_system_prompt_gets_the_short_notice_only_for_a_reviewer_with_tools(self):
        rev = reviewer()
        client = scripted(VERDICT)
        verify(rev, client, StubExecutor())
        system = client.calls[0]["messages"][0]["content"]
        self.assertEqual(system, build_verifier_prompt(rev) + "\n\n" + native.tool_notice(rev))
        plain = scripted(VERDICT)
        verify(reviewer(tools=()), plain, StubExecutor())
        self.assertEqual(plain.calls[0]["messages"][0]["content"], build_verifier_prompt(reviewer(tools=())))

    def test_a_verifier_whose_room_for_results_is_too_small_runs_without_tools_and_without_the_notice(self):
        rev = reviewer(share=0.001)
        client = scripted(VERDICT)
        result = verify(rev, client, StubExecutor())
        self.assertNotIn("tools", client.calls[0])
        self.assertEqual(client.calls[0]["messages"][0]["content"], build_verifier_prompt(rev))
        self.assertTrue(any("given no tools" in w for w in result.outcomes[0].value.warnings))
        self.assertEqual(result.verified[0].status, CONFIRMED)

    def test_after_the_call_limit_the_request_has_no_tools_and_a_missing_verdict_is_no_vote(self):
        client = scripted(Reply.calling(("grep", {"pattern": "a"})))  # keeps calling, even when no tools are offered
        result = verify(reviewer(max_calls=2), client, StubExecutor())
        self.assertEqual(len(client.calls), 3)
        self.assertNotIn("tools", client.calls[2])
        self.assertIn("Answer now", client.calls[2]["messages"][-1]["content"])
        [item] = result.verified
        self.assertEqual(item.status, UNCHECKED)
        self.assertIn("used up its tool calls or its room", item.note)
        self.assertEqual(result.outcomes[0].value.limit_hit, {0})

    def test_the_replies_that_called_tools_count_as_readable(self):
        client = scripted(Reply.calling(("grep", {"pattern": "a"})), VERDICT)
        result = verify(reviewer(), client, StubExecutor())
        counts = result.outcomes[0].value.counts
        self.assertEqual((counts.requests, counts.replies, counts.readable), (2, 2, 2))

    def test_a_verifier_without_tools_makes_one_request_with_no_tools_parameter(self):
        client = scripted(VERDICT)
        executor = StubExecutor()
        rev = reviewer(tools=())
        verify(rev, client, executor)
        self.assertEqual(len(client.calls), 1)
        self.assertNotIn("tools", client.calls[0])
        self.assertEqual(client.calls[0]["messages"][0]["content"], build_verifier_prompt(rev))
        room = chunk_chars_for(rev, build_verifier_prompt(rev)) - len(build_verifier_message(finding(), ""))
        self.assertEqual(client.calls[0]["messages"][1]["content"], build_verifier_message(finding(), code_window(SOURCE, 2, 2, room)))
        self.assertEqual(executor.calls, [])

    def test_a_reviewer_with_tools_but_no_executor_runs_without_tools_and_says_so(self):
        client = scripted(VERDICT)
        result = verify(reviewer(), client, None)
        self.assertEqual(len(client.calls), 1)
        self.assertNotIn("tools", client.calls[0])
        self.assertTrue(any("no tool executor was given" in w for w in result.warnings))

    def test_a_reply_the_output_limit_stopped_is_not_run_and_is_reported_as_cut_off(self):
        executor = StubExecutor()
        reply = Reply.calling(("grep", {"pattern": "run("}))
        client = scripted(Reply(reply.content, "maxPredictedTokensReached", "length", None, reply.tool_calls))
        result = verify(reviewer(), client, executor)
        self.assertEqual((executor.calls, len(client.calls)), ([], 1))
        self.assertEqual(len(result.errors), 1)
        self.assertIn("cut off at the output limit", result.errors[0])

    def test_another_verifiers_answer_still_decides_when_one_gives_up(self):
        asker = reviewer(name="asker", model="model-a", max_calls=1)
        plain = reviewer(name="plain", model="model-b", tools=())

        def answer(kwargs):
            return VERDICT if kwargs["model"] == "model-b" else Reply.calling(("grep", {"pattern": "a"}))

        result = verify_findings(config(asker, plain), ModelLoader(BASE, http=FakeLmStudio(loaded=["model-a", "model-b"])),
                                 FakeOpenAIClient(answer), [finding()], lambda path: SOURCE, 2, executor=StubExecutor())
        self.assertEqual([d.reviewer for d in result.verified[0].decisions], ["plain"])
        self.assertEqual(result.verified[0].status, CONFIRMED)

    def test_a_verifier_reads_a_file_the_change_did_not_touch_through_the_real_executor(self):
        with tempfile.TemporaryDirectory() as tmp:
            head = build_repo_with(Path(tmp), {"a.py": SOURCE, "caller.py": "from a import run\nrun(user_supplied)\n"})
            client = scripted(Reply.calling(("grep", {"pattern": "run\\("})), VERDICT)
            result = verify(reviewer(), client, ToolExecutor(tmp, head))
        self.assertEqual(result.verified[0].status, CONFIRMED)
        self.assertIn("caller.py:2:run(user_supplied)", client.calls[1]["messages"][3]["content"])

    def test_the_real_executor_answers_a_path_outside_the_repo_and_an_untracked_one_with_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            head = build_repo_with(Path(tmp), {"a.py": SOURCE})
            (Path(tmp) / "scratch.py").write_text("secret = 1\n", encoding="utf-8")
            client = scripted(Reply.calling(("read_file", {"path": "../outside.py"}), ("read_file", {"path": "scratch.py"}),
                                            ("remember", {"text": "x"})), VERDICT)
            result = verify(reviewer(), client, ToolExecutor(tmp, head))
        tool_messages = [m["content"] for m in client.calls[1]["messages"] if m["role"] == "tool"]
        self.assertEqual(len(tool_messages), 3)
        self.assertTrue(all(m.startswith(native._LABEL + "error:") for m in tool_messages), tool_messages)
        self.assertEqual(result.errors, [])

    def test_grounding_still_refuses_a_finding_whose_quote_is_outside_the_files_of_the_change(self):
        elsewhere = Finding("caller.py", 2, 2, "injection", "shell", "x", ("r1",), (), "run(user_supplied)")
        files = {"a.py": SOURCE}  # the change's own files: the reader never returns caller.py
        grounded, ungrounded = ground_findings([elsewhere], lambda path: files.get(path))
        self.assertEqual((grounded, len(ungrounded)), ([], 1))

    def test_the_reserve_for_results_is_kept_back_from_the_code_it_is_shown(self):
        rev = reviewer(share=0.5, context=4096)
        system = build_verifier_prompt(rev)
        plain = chunk_chars_for(rev, system)
        self.assertEqual(chunk_chars_for(rev, system, reserve=native.tool_budget(rev, plain)), plain - plain // 2)


class TheToolDefinitionsTakeContext(unittest.TestCase):
    """The `tools` parameter is part of what the model is sent, so a request is sized with it: the system prompt, the code and
    the definitions together stay inside the context, not just the prompt and the code."""

    CONTEXT = 5120  # small, but with room left for a big tool result beside the prompt and the definitions

    def usable_chars(self):
        return (self.CONTEXT - self.CONTEXT // REPLY_RESERVE_DIVISOR) * CHARS_PER_TOKEN_GUESS

    def sent_chars(self, call):
        """Everything one request carries that the model has to hold: every message and the tool definitions."""
        return sum(len(str(m.get("content") or "")) for m in call["messages"]) + len(json.dumps(call.get("tools", [])))

    def big_result(self, rev, system, executor):
        """A tool result that fills the conversation's room for results to within a little more than the least that still lets
        the model be offered the tools again: the worst follow-up request the sizing has to allow for."""
        room = tool_reserve(rev, system, executor) - native._FINAL_ROOM - len(native._LABEL) - 250
        return ToolResult("r" * room)

    def test_the_overhead_is_the_definitions_the_reviewer_is_offered_and_nothing_without_tools(self):
        rev = reviewer(roles=("reasoning",), tools=("grep",))
        self.assertEqual(tool_overhead(rev, StubExecutor()), len(json.dumps(native.tool_definitions(("grep",)))))
        self.assertGreater(tool_overhead(reviewer(roles=("reasoning",)), StubExecutor()), tool_overhead(rev, StubExecutor()))
        self.assertEqual(tool_overhead(reviewer(roles=("reasoning",), tools=()), StubExecutor()), 0)
        self.assertEqual(tool_overhead(reviewer(roles=("reasoning",)), None), 0)  # no executor: no tools are offered

    def test_the_share_for_results_is_taken_after_the_definitions_and_both_come_out_of_the_diffs_room(self):
        rev = reviewer(roles=("reasoning",), context=self.CONTEXT, share=0.5)
        system = build_system_prompt(rev)
        executor = StubExecutor()
        overhead = tool_overhead(rev, executor)
        left = chunk_chars_for(rev, system, reserve=overhead)
        self.assertEqual(tool_reserve(rev, system, executor), left // 2)
        self.assertEqual(request_reserve(rev, system, executor), overhead + left // 2)
        self.assertEqual(request_reserve(reviewer(roles=("reasoning",), tools=()), system, executor), 0)

    BIG_DIFF = ("diff --git a/big.py b/big.py\n--- a/big.py\n+++ b/big.py\n@@ -0,0 +1,400 @@\n"
                + "".join(f"+value_{i} = compute({i}) + padding_padding_padding_padding\n" for i in range(400)))

    def test_a_reasoning_follow_up_with_a_full_set_of_results_and_its_definitions_fits_the_context(self):
        rev = reviewer(roles=("reasoning",), context=self.CONTEXT)
        executor = StubExecutor()
        system = build_system_prompt(rev) + "\n\n" + native.tool_notice(rev)
        executor.results["read_file"] = self.big_result(rev, system, executor)
        client = scripted(Reply.calling(("read_file", {"path": "big.py"})), "NONE")
        run_reasoning_review(config(rev), loader(), client, self.BIG_DIFF, "/unused", 1, executor=executor)
        first, follow_up = client.calls[:2]
        self.assertIn("tools", follow_up)  # the room left was enough to be offered the tools again
        self.assertGreater(len(follow_up["messages"][-1]["content"]), 500)  # and the result is a big one
        for call in (first, follow_up):
            self.assertLessEqual(self.sent_chars(call), self.usable_chars(), self.sent_chars(call))

    def test_an_explicit_chunk_size_is_cut_to_leave_room_for_the_definitions_too(self):
        rev = reviewer(roles=("reasoning",), context=self.CONTEXT)
        executor = StubExecutor()
        system = build_system_prompt(rev) + "\n\n" + native.tool_notice(rev)
        executor.results["read_file"] = self.big_result(rev, system, executor)
        client = scripted(Reply.calling(("read_file", {"path": "big.py"})), "NONE")
        run_reasoning_review(config(rev), loader(), client, self.BIG_DIFF, "/unused", 1, executor=executor, chunk_chars=100_000)
        for call in client.calls[:2]:
            self.assertLessEqual(self.sent_chars(call), self.usable_chars(), self.sent_chars(call))

    def test_what_is_said_about_the_change_does_not_make_a_request_with_tools_bigger(self):
        # The metadata comes out of the diff's room, which is already net of the tool definitions and the results' reserve. A context
        # sized before those came off would pass a test without tools and send a request the context cannot hold.
        big = ChangeContext(
            supplied=True, description="d\n" * 1500, issue="i" * 4000, commits=tuple((f"c{n}", "m" * 900) for n in range(3)),
            files={"big.py": FileContext("Python", "Related code:\n" + "    1 : r\n" * 300)},
        )
        rev = reviewer(roles=("reasoning",), context=self.CONTEXT)
        for size in (None, 100_000):
            with self.subTest(chunk_chars=size):
                executor = StubExecutor()
                system = build_system_prompt(rev) + "\n\n" + native.tool_notice(rev)
                executor.results["read_file"] = self.big_result(rev, system, executor)
                client = scripted(Reply.calling(("read_file", {"path": "big.py"})), "NONE")
                result = run_reasoning_review(
                    config(rev), loader(), client, self.BIG_DIFF, "/unused", 1, executor=executor, context=big, chunk_chars=size
                )
                first, follow_up = client.calls[:2]
                self.assertIn("tools", follow_up)  # the follow-up still had room to be offered the tools again
                for call in (first, follow_up):
                    self.assertLessEqual(self.sent_chars(call), self.usable_chars(), self.sent_chars(call))
                # Not a test that passes because the text was dropped: what fits is shown, and what does not is said.
                self.assertTrue(any("Description:" in c["messages"][1]["content"] for c in client.calls), "the metadata was never shown")
                self.assertTrue(any("cut to fit" in w or "left out" in w for w in result.warnings), result.warnings)

    def test_a_verifier_follow_up_with_a_full_set_of_results_and_its_definitions_fits_the_context(self):
        rev = reviewer(context=self.CONTEXT)
        executor = StubExecutor()
        system = build_verifier_prompt(rev) + "\n\n" + native.tool_notice(rev)
        executor.results["read_file"] = self.big_result(rev, system, executor)
        # The cited line has long neighbours, so its window has to shrink to the room the verifier has.
        filler = "".join(f"line_{i} = '" + "p" * 600 + "'\n" for i in range(40))
        text = filler + "def run(cmd):\n    return subprocess.run(cmd, shell=True)\n" + filler
        client = scripted(Reply.calling(("read_file", {"path": "a.py"})), VERDICT)
        verify(rev, client, executor, files={"a.py": text})
        first, follow_up = client.calls[:2]
        self.assertIn("tools", follow_up)
        for call in (first, follow_up):
            self.assertLessEqual(self.sent_chars(call), self.usable_chars(), self.sent_chars(call))

    def test_a_reasoning_reviewer_with_no_room_for_its_tools_runs_without_them_and_says_so(self):
        # The prompt and the definitions together leave under 500 characters for the diff, but the prompt alone fits: the
        # reviewer is not refused, it runs as one without tools.
        rev = reviewer(roles=("reasoning",), context=2048)
        client = scripted(FINDINGS_JSON)
        review = reason(rev, client, StubExecutor())
        self.assertEqual(len(client.calls), 1)
        self.assertNotIn("tools", client.calls[0])
        self.assertFalse([e for e in review.errors if "ReviewError" in e or "kept for its tool" in e], review.errors)
        self.assertTrue(any("was given no tools" in w for w in review.warnings), review.warnings)
        self.assertEqual(review.finding_count, 1)

    def test_a_reviewer_that_was_given_no_tools_is_sized_like_one_without(self):
        with_tools = reviewer(roles=("reasoning",), context=2048)
        without = reviewer(roles=("reasoning",), tools=(), context=2048)
        asked_with, asked_without = scripted("NONE"), scripted("NONE")
        run_reasoning_review(config(with_tools), loader(), asked_with, self.BIG_DIFF, "/unused", 1, executor=StubExecutor())
        run_reasoning_review(config(without), loader(), asked_without, self.BIG_DIFF, "/unused", 1, executor=StubExecutor())
        # Nothing is held back for tools it does not have: the diff is cut into the same number of requests, of the same size.
        self.assertEqual(len(asked_with.calls), len(asked_without.calls))
        self.assertEqual([len(c["messages"][1]["content"]) for c in asked_with.calls],
                         [len(c["messages"][1]["content"]) for c in asked_without.calls])

    def test_a_verifier_with_no_room_for_its_tools_verifies_without_them_and_says_so(self):
        for context in (1536, 2048):
            with self.subTest(context=context):
                client = scripted(VERDICT)
                result = verify(reviewer(context=context), client, StubExecutor())
                self.assertEqual(result.errors, [])
                self.assertNotIn("tools", client.calls[0])
                self.assertTrue(any("was given no tools" in w for w in result.warnings), result.warnings)
                self.assertEqual([v.status for v in result.verified], [CONFIRMED])

    def test_a_reviewer_run_without_tools_is_sized_as_it_always_was(self):
        rev = reviewer(roles=("reasoning",), tools=(), context=self.CONTEXT)
        system = build_system_prompt(rev)
        client = scripted("NONE")
        run_reasoning_review(config(rev), loader(), client, self.BIG_DIFF, "/unused", 1, executor=StubExecutor())
        self.assertNotIn("tools", client.calls[0])
        self.assertLessEqual(len(client.calls[0]["messages"][1]["content"]), chunk_chars_for(rev, system))


class ReasoningStage(unittest.TestCase):
    def test_the_second_request_holds_the_thinking_the_first_reply_carried(self):
        first = replace(Reply.calling(("grep", {"pattern": "a"})), thinking="who calls it?", thinking_field="reasoning")
        client = scripted(first, FINDINGS_JSON)
        reason(reviewer(roles=("reasoning",)), client, StubExecutor())
        self.assertEqual(client.calls[1]["messages"][2]["reasoning"], "who calls it?")

    def test_thinking_that_does_not_fit_stops_that_chunk_and_reports_it(self):
        client = scripted(replace(Reply.calling(("grep", {"pattern": "a"})), thinking="t" * 100_000))
        review = reason(reviewer(roles=("reasoning",)), client, StubExecutor())
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(review.finding_count, 0)
        self.assertTrue(any("chunk 1/1" in e and "its thinking did not fit" in e for e in review.errors))

    def test_a_chunk_whose_reply_calls_a_tool_is_continued_with_the_result_and_then_answered(self):
        executor = StubExecutor({"read_file": ToolResult("   10   def helper(): ...")})
        client = scripted(Reply.calling(("read_file", {"path": "util.py", "start_line": 1, "end_line": 20})), FINDINGS_JSON)
        review = reason(reviewer(roles=("reasoning",)), client, executor)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[1]["messages"][-1]["content"], native._LABEL + "   10   def helper(): ...")
        self.assertEqual(client.calls[0]["messages"][1], client.calls[1]["messages"][1])  # the chunk, unchanged
        self.assertEqual(review.finding_count, 1)
        self.assertEqual(review.errors, [])

    def test_the_system_prompt_gets_the_notice_and_no_lookup_syntax(self):
        rev = reviewer(roles=("reasoning",), reply_format="lines")
        client = scripted("NONE")
        reason(rev, client, StubExecutor())
        system = client.calls[0]["messages"][0]["content"]
        self.assertEqual(system, build_system_prompt(rev) + "\n\n" + native.tool_notice(rev))
        self.assertNotIn("need:", system)
        self.assertNotIn('{"need"', system)

    def test_a_reviewer_without_tools_sends_todays_prompt_once_per_chunk_with_no_tools_parameter(self):
        rev = reviewer(roles=("reasoning",), tools=())
        client = scripted(FINDINGS_JSON)
        reason(rev, client, StubExecutor())
        self.assertEqual(len(client.calls), 1)
        self.assertNotIn("tools", client.calls[0])
        self.assertEqual(client.calls[0]["messages"][0]["content"], build_system_prompt(rev))

    def test_a_reply_after_the_call_limit_that_is_not_findings_is_a_problem_for_that_chunk(self):
        client = scripted(Reply.calling(("grep", {"pattern": "a"})))
        review = reason(reviewer(roles=("reasoning",), max_calls=1), client, StubExecutor())
        self.assertEqual(len(client.calls), 2)
        self.assertNotIn("tools", client.calls[1])
        self.assertEqual(review.finding_count, 0)
        self.assertTrue(review.errors)

    def test_a_reply_the_output_limit_stopped_is_not_run(self):
        executor = StubExecutor()
        reply = Reply.calling(("grep", {"pattern": "run("}))
        client = scripted(Reply(reply.content, "maxPredictedTokensReached", "length", None, reply.tool_calls))
        review = reason(reviewer(roles=("reasoning",), reply_format="lines"), client, executor)
        self.assertEqual((executor.calls, len(client.calls)), ([], 1))
        self.assertIn("cut off at the output limit", review.errors[0])

    def test_without_an_executor_a_reviewer_with_tools_runs_without_tools_and_the_review_says_so(self):
        client = scripted(FINDINGS_JSON)
        review = reason(reviewer(roles=("reasoning",)), client, None)
        self.assertNotIn("tools", client.calls[0])
        self.assertTrue(any("no tool executor was given" in w for w in review.warnings))

    def test_chunks_are_cut_smaller_to_leave_room_for_the_results(self):
        rev = reviewer(roles=("reasoning",), context=4096, share=0.5)
        system = build_system_prompt(rev)
        plain = chunk_chars_for(rev, system)
        self.assertEqual(chunk_chars_for(rev, system, reserve=native.tool_budget(rev, plain)), plain - plain // 2)
        with self.assertRaises(ReviewError):
            chunk_chars_for(reviewer(context=1024), "s" * 100, reserve=2000)

    def test_a_follow_up_request_stays_within_what_the_sizing_allows_with_an_explicit_chunk_size(self):
        rev = reviewer(roles=("reasoning",), context=4096, share=0.5)
        system = build_system_prompt(rev) + "\n\n" + native.tool_notice(rev)
        capacity = (4096 - 4096 // 4) * 3
        natural = chunk_chars_for(rev, system)
        big_diff = ("diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -0,0 +1,900 @@\n"
                    + "".join(f"+value_{i} = compute({i})\n" for i in range(900)))
        client = scripted(Reply.calling(("read_file", {"path": "util.py"})), FINDINGS_JSON)
        run_reasoning_review(config(rev), loader(), client, big_diff, "/unused", 1, executor=StubExecutor({"read_file": ToolResult("r" * 20000)}),
                             chunk_chars=natural)
        second = client.calls[1]["messages"]
        self.assertLessEqual(sum(len(str(m.get("content") or "")) for m in second), capacity)


class ConfigKeys(unittest.TestCase):
    def entry(self, **extra):
        return {"name": "r", "model": "m", "prompt": "p", "active": True, "type": ["verifier"], "loadOnDemand": False, **extra}

    def load(self, **extra):
        return validate_reviewers({"rubric": [], "reviewers": [self.entry(**extra)]}).reviewers[0]

    def test_the_keys_default_to_no_tools_the_epics_share_and_five_calls(self):
        r = self.load()
        self.assertEqual((r.tools, r.context_share, r.max_tool_calls), ((), 0.25, 5))
        self.assertEqual(cfglib.DEFAULT_MAX_TOOL_CALLS, 5)

    def test_tools_share_and_call_limit_are_read(self):
        r = self.load(tools=["grep", "read_file"], contextShare=0.4, maxToolCalls=7)
        self.assertEqual((r.tools, r.context_share, r.max_tool_calls), (("grep", "read_file"), 0.4, 7))

    def test_every_bad_value_is_reported_together(self):
        with self.assertRaises(ConfigError) as caught:
            validate_reviewers({"rubric": [], "reviewers": [self.entry(tools=["grep", "grep", "rm", 3], contextShare=1.5, maxToolCalls=0)]})
        text = str(caught.exception)
        self.assertIn("lists 'grep' twice", text)
        self.assertIn("'rm', which is not a tool", text)
        self.assertIn("'contextShare' must be a number above 0 and at most 1", text)
        self.assertIn("'maxToolCalls' must be a whole number of 1 or more", text)

    def test_the_limit_must_be_a_positive_whole_number(self):
        for bad in (0, -1, 1.5, "5", True, None):
            with self.assertRaises(ConfigError, msg=repr(bad)):
                validate_reviewers({"rubric": [], "reviewers": [self.entry(maxToolCalls=bad)]})

    def test_tools_must_be_a_list_and_the_share_a_real_number(self):
        for extra in ({"tools": "grep"}, {"contextShare": 0}, {"contextShare": True}, {"contextShare": "x"}):
            with self.assertRaises(ConfigError, msg=str(extra)):
                validate_reviewers({"rubric": [], "reviewers": [self.entry(**extra)]})

    def test_the_config_lists_the_tools_the_executor_runs_exactly(self):
        self.assertEqual(cfglib.EXECUTED_TOOLS, reviewer_tools_lib.TOOL_NAMES)
        self.assertEqual(tuple(native._TOOL_DEFINITIONS), cfglib.EXECUTED_TOOLS)

    def test_the_config_lists_the_tools_shown_but_not_run_exactly(self):
        self.assertEqual(tuple(native._SHOWN_ONLY_DEFINITIONS), cfglib.SHOWN_ONLY_TOOLS)
        self.assertFalse(set(cfglib.SHOWN_ONLY_TOOLS) & set(reviewer_tools_lib.TOOL_NAMES))

    def test_a_reviewers_file_may_name_what_is_shown_and_what_is_run_and_nothing_else(self):
        self.assertEqual(cfglib.KNOWN_TOOLS, cfglib.SHOWN_ONLY_TOOLS + cfglib.EXECUTED_TOOLS)
        cfg = validate_reviewers({"rubric": [], "reviewers": [self.entry(tools=["review", "grep"])]})
        self.assertEqual(cfg.reviewers[0].tools, ("review", "grep"))
        with self.assertRaises(ConfigError):
            validate_reviewers({"rubric": [], "reviewers": [self.entry(tools=["record_answer"])]})

    def test_describe_config_and_advisories_mention_tools(self):
        cfg = validate_reviewers({"rubric": [], "reviewers": [self.entry(tools=["grep"], contextShare=0.3, maxToolCalls=4)]})
        self.assertIn("tools: grep (up to 4 calls, up to 0.3 of its room", cfglib.describe_config(cfg))
        self.assertTrue(any("'tools' but no 'contextLength'" in n for n in cfglib.advisories(cfg)))
        sized = validate_reviewers({"rubric": [], "reviewers": [self.entry(tools=["grep"], contextLength=8192, loadOnDemand=True)]})
        self.assertFalse(any("'tools' but no 'contextLength'" in n for n in cfglib.advisories(sized)))

    def test_a_prompt_file_needs_no_lookup_instructions_and_no_advisory_asks_for_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lens.md"
            path.write_text("Check it.\n", encoding="utf-8")
            cfg = validate_reviewers({"rubric": [], "reviewers": [self.entry(tools=["grep"], promptFile=str(path), type=["reasoning"])]})
        self.assertFalse(any("how to ask" in n or "lookups" in n for n in cfglib.advisories(cfg)))

    def test_the_two_context_shares_and_two_limits_are_two_recorded_setups_with_tools_and_one_without(self):
        quarter, half, few = reviewer(share=0.25), reviewer(share=0.5), reviewer(max_calls=2)
        self.assertNotEqual(prompt_hash_of(quarter, True), prompt_hash_of(half, True))
        self.assertNotEqual(prompt_hash_of(quarter, True), prompt_hash_of(few, True))
        self.assertNotEqual(prompt_hash_of(quarter, True), prompt_hash_of(quarter, False))
        self.assertEqual(prompt_hash_of(quarter, False), prompt_hash_of(half, False))
        self.assertEqual(prompt_hash_of(quarter, False), hash_text(load_prompt(quarter)))
        # Naming tools changes nothing until a request is made with them.
        self.assertEqual(prompt_hash_of(quarter), prompt_hash_of(reviewer(tools=())))


FILE_TEXT = "FILE-LENS: you verify one claim. Reply with a verdict, and call a tool if you need one."


class PromptFile(unittest.TestCase):
    """A promptFile carries the instructions, so the server adds none after it (a verifier only when verifier is its only type)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "lens.md"
        self.path.write_text(FILE_TEXT, encoding="utf-8")

    def rev(self, **kw):
        return reviewer(prompt_file=str(self.path), **kw)

    def test_which_reviewers_get_their_instructions_from_the_file(self):
        self.assertFalse(instructions_from_file(reviewer(), "verifier"))
        self.assertFalse(instructions_from_file(reviewer(roles=("reasoning",)), "reasoning"))
        self.assertTrue(instructions_from_file(self.rev(), "verifier"))
        self.assertTrue(instructions_from_file(self.rev(roles=("reasoning",)), "reasoning"))
        # shared with a reasoning role: its reply instructions would not suit the verifier, so the verifier keeps the built-ins
        self.assertFalse(instructions_from_file(self.rev(roles=("reasoning", "verifier")), "verifier"))
        self.assertTrue(instructions_from_file(self.rev(roles=("reasoning", "verifier")), "reasoning"))
        self.assertFalse(instructions_from_file(self.rev(roles=("verifier", "classifier")), "verifier"))

    def test_a_verifier_only_reviewer_with_a_file_gets_its_lens_and_file_and_nothing_built_in(self):
        system = build_verifier_prompt(self.rev())
        self.assertEqual(system, "check it\n\n" + FILE_TEXT)  # inline prompt first, then the file, as always merged
        self.assertNotIn(VERIFY_INSTRUCTIONS, system)
        self.assertNotIn(VERIFY_OUTPUT_FORMAT, system)

    def test_a_verifier_that_shares_its_file_with_a_reasoning_role_is_as_it_always_was(self):
        system = build_verifier_prompt(self.rev(roles=("reasoning", "verifier")))
        self.assertEqual(system, "\n\n".join(["check it\n\n" + FILE_TEXT, VERIFY_INSTRUCTIONS, VERIFY_OUTPUT_FORMAT]))

    def test_a_verifier_without_a_file_is_as_it_always_was(self):
        self.assertEqual(build_verifier_prompt(reviewer(tools=())),
                         "\n\n".join(["check it", VERIFY_INSTRUCTIONS, VERIFY_OUTPUT_FORMAT]))

    def test_a_file_reviewer_with_tools_is_still_a_separate_recorded_setup(self):
        # The recorder tells a request with tools apart from a plain one by hashing the tools in, whoever wrote the instructions.
        self.assertNotEqual(prompt_hash_of(self.rev(), True), prompt_hash_of(self.rev(), False))

    def test_two_context_shares_are_two_recorded_setups_with_tools_and_one_without(self):
        quarter, half = self.rev(share=0.25), self.rev(share=0.5)
        self.assertNotEqual(prompt_hash_of(quarter, True), prompt_hash_of(half, True))
        # Without tools the share does nothing, and the hash is what it always was: the prompt alone.
        self.assertEqual(prompt_hash_of(quarter, False), prompt_hash_of(half, False))
        self.assertEqual(prompt_hash_of(quarter, False), hash_text(load_prompt(quarter)))


class ToolSupport(unittest.TestCase):
    @staticmethod
    def listing(**models):
        return lambda model: models.get(model)

    def test_a_model_that_reports_tool_use_is_accepted(self):
        errors, warnings = cfglib.tool_support_problems(config(reviewer()), self.listing(**{"model-a": {"capabilities": ["tool_use"]}}))
        self.assertEqual((errors, warnings), ([], []))

    def test_a_listed_model_without_tool_use_is_an_error_naming_the_reviewer_and_the_model(self):
        errors, _ = cfglib.tool_support_problems(config(reviewer(name="strict")), self.listing(**{"model-a": {"capabilities": []}}))
        self.assertEqual(len(errors), 1)
        self.assertIn("'strict'", errors[0])
        self.assertIn("'model-a'", errors[0])
        self.assertIn("tool_use", errors[0])
        errors, _ = cfglib.tool_support_problems(config(reviewer()), self.listing(**{"model-a": {"id": "model-a"}}))
        self.assertEqual(len(errors), 1)  # no capabilities field at all is no tool_use

    def test_a_model_that_is_not_listed_is_a_warning_not_an_error(self):
        errors, warnings = cfglib.tool_support_problems(config(reviewer()), self.listing())
        self.assertEqual(errors, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn("could not be checked", warnings[0])

    def test_a_reviewer_without_tools_is_never_looked_at_and_may_use_any_model(self):
        asked = []

        def details(model):
            asked.append(model)

        errors, warnings = cfglib.tool_support_problems(config(reviewer(tools=())), details)
        self.assertEqual((errors, warnings, asked), ([], [], []))

    def test_an_inactive_reviewer_is_not_checked_and_a_shared_model_is_asked_once(self):
        asked = []

        def details(model):
            asked.append(model)
            return {"capabilities": ["tool_use"]}

        inactive = Reviewer(name="off", model="model-b", prompt="p", active=False, roles=("verifier",), load_on_demand=False, tools=TOOLS)
        cfglib.tool_support_problems(config(reviewer(name="one"), reviewer(name="two"), inactive), details)
        self.assertEqual(asked, ["model-a"])

    def test_the_orchestrator_refuses_the_run_before_any_step_when_a_model_cannot_call_tools(self):
        stub_loader = mock.Mock()
        stub_loader.model_details.return_value = {"capabilities": []}
        state = orch.RunState(config=config(reviewer()), loader=stub_loader, client=None, repo_root=Path("."), head="0" * 40, diff="",
                              max_reviewers=1)
        with self.assertRaises(ConfigError) as caught:
            orch._check_tool_support(state)
        self.assertIn("'model-a'", str(caught.exception))

    def test_with_roles_only_reviewers_of_those_roles_are_checked(self):
        asked = []

        def details(model):
            asked.append(model)
            return {"capabilities": []}

        mixed = config(reviewer(name="reasoner", roles=("reasoning",), model="model-r"), reviewer(name="verifier", roles=("verifier",), model="model-v"))
        errors, _ = cfglib.tool_support_problems(mixed, details, ("reasoning",))
        self.assertEqual((len(errors), asked), (1, ["model-r"]))
        self.assertIn("'reasoner'", errors[0])
        asked.clear()
        self.assertEqual(len(cfglib.tool_support_problems(mixed, details)[0]), 2)  # no roles: every reviewer, as doctor does
        self.assertEqual(cfglib.tool_support_problems(mixed, details, ()), ([], []))  # no step uses tools: nothing is looked at

    def _refusing_state(self, *reviewers, supplied=()):
        stub_loader = mock.Mock()
        stub_loader.model_details.return_value = {"capabilities": []}
        state = orch.RunState(config=config(*reviewers), loader=stub_loader, client=None, repo_root=Path("."), head="0" * 40, diff="",
                              max_reviewers=1)
        state.supplied = supplied
        return state, stub_loader

    def test_a_review_is_not_refused_over_a_reviewer_it_will_not_call(self):
        reasoner = reviewer(name="reasoner", roles=("reasoning",), model="model-r")
        verifier = reviewer(name="verifier", roles=("verifier",), model="model-v")
        classifier = reviewer(name="clf", roles=("classifier",), model="model-c")
        # A reasoning review runs the reasoning step only: the verifier and the classifier are never called.
        state, loader = self._refusing_state(verifier, classifier)
        orch._check_tool_support(state, orch.RulesPolicy("reasoning"))
        loader.model_details.assert_not_called()
        # The same reviewers are checked when the review runs their step.
        state, _ = self._refusing_state(verifier)
        with self.assertRaises(ConfigError) as caught:
            orch._check_tool_support(state, orch.RulesPolicy("verifier"))
        self.assertIn("'verifier'", str(caught.exception))
        # A review that starts from supplied findings does not run the reasoner, so its model is not checked either.
        state, loader = self._refusing_state(reasoner, supplied=(orch.REASON, orch.GROUND))
        orch._check_tool_support(state, orch.RulesPolicy("classifier"))
        loader.model_details.assert_not_called()
        # The classifier step sends no tools, so a classifier is never what a run is refused over.
        state, loader = self._refusing_state(classifier, supplied=(orch.REASON, orch.GROUND, orch.VERIFY))
        orch._check_tool_support(state, orch.RulesPolicy("classifier"))
        loader.model_details.assert_not_called()

    def test_an_understand_reviewer_without_tool_use_refuses_the_run_before_any_model_loads(self):
        understander = reviewer(name="understander", roles=("understand",), model="model-u")
        for review_type in ("understand", "reasoning", "classifier"):
            with self.subTest(review_type):
                state, loader = self._refusing_state(understander)
                with self.assertRaises(ConfigError) as caught:
                    orch._check_tool_support(state, orch.RulesPolicy(review_type))
                self.assertIn("'understander'", str(caught.exception))
                self.assertIn("tool_use", str(caught.exception))
                loader.acquire.assert_not_called()
        # A run that starts from supplied findings does not run the understand stage, so its model is not looked at.
        state, loader = self._refusing_state(understander, supplied=(orch.REASON,))
        orch._check_tool_support(state, orch.RulesPolicy("verifier"))
        loader.model_details.assert_not_called()

    def test_the_orchestrator_notes_a_model_it_could_not_check_and_asks_nothing_without_tools(self):
        stub_loader = mock.Mock()
        stub_loader.model_details.return_value = None
        state = orch.RunState(config=config(reviewer()), loader=stub_loader, client=None, repo_root=Path("."), head="0" * 40, diff="",
                              max_reviewers=1)
        orch._check_tool_support(state)
        self.assertEqual(len(state.notes), 1)
        none = orch.RunState(config=config(reviewer(tools=())), loader=stub_loader, client=None, repo_root=Path("."), head="0" * 40,
                             diff="", max_reviewers=1)
        stub_loader.model_details.reset_mock()
        orch._check_tool_support(none)
        stub_loader.model_details.assert_not_called()

    def test_the_runs_executor_is_built_with_the_head_and_the_merge_base(self):
        # `version: before` reads the commit the run pinned as the change's base; a run with none has no earlier version.
        for base in ("1" * 40, None):
            with self.subTest(base=base):
                state = orch.RunState(config=config(reviewer()), loader=None, client=None, repo_root=Path("."), head="0" * 40, diff="",
                                      max_reviewers=1, base=base)
                executor = orch._executor(state, "verifier")
                self.assertEqual((executor.head, executor.base), ("0" * 40, base))
        none = orch.RunState(config=config(reviewer(tools=())), loader=None, client=None, repo_root=Path("."), head="0" * 40, diff="",
                             max_reviewers=1, base="1" * 40)
        self.assertIsNone(orch._executor(none, "verifier"))  # no reviewer with tools: no executor is built at all

    def test_doctor_reports_a_tools_reviewer_whose_model_cannot_call_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            reviewers = Path(tmp) / "reviewers.json"
            reviewers.write_text(json.dumps({"rubric": [], "reviewers": [
                {"name": "r", "model": "model-a", "prompt": "p", "active": True, "type": ["verifier"], "loadOnDemand": False,
                 "tools": ["grep"]}]}), encoding="utf-8")
            with mock.patch.object(doctor_lib, "ModelLoader") as loader_class:
                loader_class.return_value.model_details.return_value = {"capabilities": []}
                problem, summary = doctor_lib._check_reviewers_file({"REVIEWERS_FILE": str(reviewers)}, {}, Path(tmp))
                self.assertIn("does not report 'tool_use'", problem or "")
                loader_class.return_value.model_details.return_value = None
                problem, summary = doctor_lib._check_reviewers_file({"REVIEWERS_FILE": str(reviewers)}, {}, Path(tmp))
                self.assertIsNone(problem)
                self.assertIn("could not be checked", summary)


class ReasoningOptions(unittest.TestCase):
    def test_a_models_options_are_read_from_the_v1_model_list(self):
        found = {"allowed_options": ["off", "on"], "default": "on"}
        loader = ModelLoader("http://x:1234/v1", http=FakeLmStudio(reasoning={"a": found, "b": None}))
        self.assertEqual(loader.reasoning_options("a"), found)
        self.assertEqual(loader.reasoning_options("b"), {})  # listed, with no reasoning setting
        self.assertIsNone(loader.reasoning_options("c"))  # not listed

    def test_a_list_that_cannot_be_read_is_nothing_known(self):
        loader = ModelLoader("http://x:1234/v1", http=FakeLmStudio(fail_on={"/api/v1/models": OSError("down")}))
        self.assertIsNone(loader.reasoning_options("a"))


class DoctorThinkingSettings(unittest.TestCase):
    def test_doctor_notes_a_thinking_setting_the_model_does_not_list_without_calling_it_a_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            reviewers = Path(tmp) / "reviewers.json"
            reviewers.write_text(json.dumps({"rubric": [], "reviewers": [
                {"name": "r", "model": "model-a", "prompt": "p", "active": True, "type": ["verifier"], "loadOnDemand": False,
                 "thinking": False}]}), encoding="utf-8")
            with mock.patch.object(doctor_lib, "ModelLoader") as loader_class:
                loader_class.return_value.reasoning_options.return_value = {"allowed_options": ["low"]}
                problem, summary = doctor_lib._check_reviewers_file({"REVIEWERS_FILE": str(reviewers)}, {}, Path(tmp))
        self.assertIsNone(problem)
        self.assertIn("lists no such option", summary)


class Recording(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.db_path = self.dir / "r.db"
        patcher = mock.patch.dict(os.environ, {
            "CLAUDE_RUNWAY_CODEBASE_REVIEWER_DB": str(self.db_path),
            "CLAUDE_RUNWAY_METRICS_DB": str(self.dir / "metrics.db"),
            "CLAUDE_RUNWAY_SAVINGS_DB": str(self.dir / "savings.db"),
            "CLAUDE_RUNWAY_TRACK_SAVINGS": "",
        })
        patcher.start()
        self.addCleanup(patcher.stop)

    def rows(self, sql, *args):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            return conn.execute(sql, args).fetchall()
        finally:
            conn.close()

    def record(self, replies, executor, rev=None):
        rec = db.RunRecorder(source="test", review_type="verifier")
        with rec:
            verify(rev or reviewer(), scripted(*replies), executor, recorder=rec)
        return rec

    def test_schema_has_the_table_and_the_columns(self):
        self.assertEqual(db.SCHEMA_VERSION, 16)
        self.record([VERDICT], StubExecutor())
        self.assertTrue({"need_round", "need_limit_hit", "asked_again"} <= {r["name"] for r in self.rows("PRAGMA table_info(requests)")})
        self.assertTrue({"request_id", "round", "tool", "result_chars", "truncated", "error", "shown_chars", "elapsed_ms", "refusal"}
                        <= {r["name"] for r in self.rows("PRAGMA table_info(tool_calls)")})

    def test_the_review_event_carries_the_tool_calls_per_stage_and_the_requests_that_hit_the_limit(self):
        rec = self.record([Reply.calling(("grep", {"pattern": "a"}), ("read_file", {"path": "a.py"})), VERDICT], StubExecutor(),
                          rev=reviewer(max_calls=2))
        meta = metrics_lib.MetricsStore().detail("codebase-reviewer", limit=5)[0]["metadata"]
        self.assertEqual(meta["tool_calls"], {"verifier": 2})
        self.assertEqual(meta["tool_limit_hits"], 1)
        self.assertEqual(rec.run_id, meta["run_id"])

    def test_a_review_event_without_tools_has_no_calls_and_no_limit_hits(self):
        self.record([VERDICT], None, rev=reviewer(tools=()))
        meta = metrics_lib.MetricsStore().detail("codebase-reviewer", limit=5)[0]["metadata"]
        self.assertEqual((meta["tool_calls"], meta["tool_limit_hits"]), ({}, 0))

    def test_a_call_records_how_long_the_tool_took(self):
        self.record([Reply.calling(("grep", {"pattern": "a"}), ("nosuchtool", {})), VERDICT], StubExecutor())
        calls = self.rows("SELECT tool, elapsed_ms FROM tool_calls ORDER BY id")
        self.assertIsInstance(calls[0]["elapsed_ms"], int)
        self.assertIsNone(calls[1]["elapsed_ms"])

    def test_each_request_records_its_round_and_each_call_its_tool_and_size(self):
        executor = StubExecutor({"grep": ToolResult("X" * 40, truncated=True)})
        self.record([Reply.calling(("grep", {"pattern": "a"}), ("nosuchtool", {})), VERDICT], executor)
        requests = self.rows("SELECT need_round, need_limit_hit FROM requests ORDER BY started_at, rowid")
        self.assertEqual([(r["need_round"], r["need_limit_hit"]) for r in requests], [(0, 0), (1, 0)])
        calls = self.rows("SELECT round, tool, result_chars, truncated, error, shown_chars FROM tool_calls ORDER BY id")
        off_menu = len("error: not run: you may use only: read_file, grep")
        self.assertEqual([tuple(c) for c in calls], [(1, "grep", 40, 1, 0, 40), (1, native.OFF_MENU, off_menu, 0, 1, off_menu)])

    def test_a_budget_cut_shows_in_shown_chars_not_in_truncated(self):
        executor = StubExecutor({"grep": ToolResult("X" * 20000)})
        self.record([Reply.calling(("grep", {"pattern": "a"}), ("grep", {"pattern": "b"})), VERDICT], executor, rev=reviewer(context=4096))
        calls = self.rows("SELECT result_chars, truncated, shown_chars FROM tool_calls ORDER BY id")
        self.assertEqual([c["result_chars"] for c in calls], [20000, 20000])
        self.assertEqual([c["truncated"] for c in calls], [0, 0])
        self.assertTrue(0 < calls[0]["shown_chars"] < 20000)
        self.assertEqual(calls[1]["shown_chars"], 0)

    def test_the_request_that_had_to_answer_is_recorded_as_having_hit_the_limit(self):
        self.record([Reply.calling(("grep", {"pattern": "a"})), VERDICT], StubExecutor(), rev=reviewer(max_calls=1))
        hit = self.rows("SELECT need_round FROM requests WHERE need_limit_hit = 1")
        self.assertEqual([r["need_round"] for r in hit], [1])

    def test_nothing_the_model_wrote_or_the_tools_returned_reaches_the_database_file(self):
        marker_args, marker_result, marker_tool = "ARGS_SENTINEL_91", "RESULT_SENTINEL_57", "TOOL_SENTINEL_33"
        executor = StubExecutor({"grep": ToolResult(marker_result)})
        self.record([Reply.calling(("grep", {"pattern": marker_args}), (marker_tool, {"pattern": "x"})), VERDICT], executor)
        raw = b""
        for suffix in ("", "-wal", "-shm"):
            path = Path(str(self.db_path) + suffix)
            if path.exists():
                raw += path.read_bytes()
        for marker in (marker_args, marker_result, marker_tool):
            self.assertNotIn(marker.encode(), raw, marker)

    def test_a_run_without_tools_records_no_tool_calls_and_no_round(self):
        rec = db.RunRecorder(source="test", review_type="verifier")
        with rec:
            verify(reviewer(tools=()), scripted(VERDICT), None, recorder=rec)
        self.assertEqual(self.rows("SELECT COUNT(*) AS n FROM tool_calls")[0]["n"], 0)
        self.assertIsNone(self.rows("SELECT need_round FROM requests")[0]["need_round"])

    def test_a_version_8_file_made_before_shown_chars_gets_the_column(self):
        db.connect(self.db_path).close()
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("ALTER TABLE tool_calls DROP COLUMN shown_chars")
        conn.execute("PRAGMA user_version=8")
        conn.commit()
        conn.close()
        db.connect(self.db_path).close()
        self.assertIn("shown_chars", {r["name"] for r in self.rows("PRAGMA table_info(tool_calls)")})
        self.assertEqual(self.rows("PRAGMA user_version")[0][0], db.SCHEMA_VERSION)

    def test_a_version_7_file_is_migrated(self):
        db.connect(self.db_path).close()
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("DROP TABLE tool_calls")
        conn.execute("ALTER TABLE requests DROP COLUMN need_round")
        conn.execute("ALTER TABLE requests DROP COLUMN need_limit_hit")
        conn.execute("PRAGMA user_version=7")
        conn.commit()
        conn.close()
        db.connect(self.db_path).close()
        self.assertTrue({"need_round", "need_limit_hit", "asked_again"} <= {r["name"] for r in self.rows("PRAGMA table_info(requests)")})
        self.assertEqual(self.rows("SELECT COUNT(*) AS n FROM tool_calls")[0]["n"], 0)
        self.assertEqual(self.rows("PRAGMA user_version")[0][0], db.SCHEMA_VERSION)

    def test_a_new_file_has_no_cannot_tell_column_and_records_a_run(self):
        self.record([VERDICT], StubExecutor())
        self.assertNotIn("need_cannot_tell", {r["name"] for r in self.rows("PRAGMA table_info(requests)")})
        self.assertEqual(self.rows("SELECT COUNT(*) AS n FROM requests")[0]["n"], 1)

    def test_a_file_that_still_has_the_cannot_tell_column_keeps_its_old_values_and_records_new_runs(self):
        self.record([VERDICT], StubExecutor())
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("ALTER TABLE requests ADD COLUMN need_cannot_tell INTEGER")
        conn.execute("UPDATE requests SET need_cannot_tell = 1")
        conn.commit()
        conn.close()
        self.record([VERDICT], StubExecutor())
        self.assertEqual([r["need_cannot_tell"] for r in self.rows("SELECT need_cannot_tell FROM requests ORDER BY rowid")], [1, None])


class OrchestratorExecutor(unittest.TestCase):
    def state(self, *reviewers):
        return orch.RunState(config=config(*reviewers), loader=None, client=None, repo_root=Path("."), head="0" * 40, diff="",
                             max_reviewers=1)

    def test_no_executor_is_built_when_no_active_reviewer_has_tools(self):
        state = self.state(reviewer(tools=()))
        self.assertIsNone(orch._executor(state, "verifier"))

    def test_one_executor_is_built_once_for_a_reviewer_with_tools(self):
        state = self.state(reviewer())
        first = orch._executor(state, "verifier")
        self.assertIsInstance(first, ToolExecutor)
        self.assertIs(orch._executor(state, "verifier"), first)

    def test_only_the_role_asked_about_decides(self):
        state = self.state(reviewer(roles=("verifier",)))
        self.assertIsNone(orch._executor(state, "reasoning"))

    def test_the_steps_hand_the_executor_to_the_stages(self):
        stub = StubExecutor()
        state = self.state(reviewer(roles=("reasoning", "verifier")))
        state.executor = stub
        with mock.patch.object(orch, "run_reasoning_review") as run_reasoning:
            run_reasoning.return_value = mock.Mock(groups=[])
            orch.reason(state, mock.Mock())
        self.assertIs(run_reasoning.call_args.kwargs["executor"], stub)
        state.grounded, state.read = [], lambda p: None
        with mock.patch.object(orch, "verify_step") as run_verify:
            orch.verify(state, mock.Mock())
        self.assertIs(run_verify.call_args.kwargs["executor"], stub)


class ReadSentResultTests(unittest.TestCase):
    """Reading a tool message back, for a reader of the requests."""

    def test_what_the_session_adds_is_not_part_of_the_result(self):
        told = native._AFTER_RESULT + native._FINAL.format(limit=5)
        self.assertEqual(native.read_sent_result(native._LABEL + "error: no" + told, 5), (9, 9, True))
        self.assertEqual(native.read_sent_result(native._LABEL + "abc" + native._CUT.format(n=40), 5), (43, 3, False))

    def test_a_result_there_was_no_room_to_show_has_no_size(self):
        self.assertEqual(native.read_sent_result(native._UNSHOWN + native._AFTER_RESULT + native._FINAL_BUDGET, 5),
                         (0, 0, False))


if __name__ == "__main__":
    unittest.main()
