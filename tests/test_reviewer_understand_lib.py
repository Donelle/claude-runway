#!/usr/bin/env python3
"""Tests for the understand stage of the codebase-reviewer: libs/reviewer_understand_lib.py, how its answers are recorded
(`understanding_items`, the debug file) and how they are saved, loaded and handed to the later stages.

Stdlib only (unittest), no network, no LM Studio: the model is a scripted OpenAI-shaped client (tests/fake_oai_client.py) behind the
real `openai_lib.complete`, and the repository is a real throwaway git repository whose files are prose, because nothing here may
depend on a programming language.

    .venv/bin/python -m unittest tests.test_reviewer_understand_lib
"""

import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(REPO_ROOT / "libs"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import reviewer_db_lib as db  # noqa: E402
import reviewer_files_lib as files  # noqa: E402
import reviewer_understand_lib as und  # noqa: E402
from codebase_reviewer_config_lib import Reviewer, ReviewersConfig  # noqa: E402
from fake_lmstudio import FakeLmStudio  # noqa: E402
from fake_oai_client import FakeOpenAIClient, Reply  # noqa: E402
from lmstudio_model_loader_lib import ModelLoader  # noqa: E402
from reasoning_reviewer_lib import ChangeContext, ReviewError  # noqa: E402
from reviewer_repo_fixture import build_repo_with, git, write  # noqa: E402
from reviewer_tools_lib import ToolExecutor  # noqa: E402

BASE_URL = "http://localhost:1234/v1"
TOOLS = ("read_file", "grep", "compare", "history", "find_mentions")
OLD_LINE = "Refunds are allowed within 30 days."
NEW_LINE = "Refunds are allowed within 14 days."
FAQ_LINE = "Ask about the 30 days refund window."
STATED_QUOTE = "Because finance asked for 14 days."


def reviewer(name="u", tools=TOOLS, roles=("understand",), active=True) -> Reviewer:
    return Reviewer(name=name, model="model-a", prompt="understand it", active=active, roles=tuple(roles), load_on_demand=False,
                    context_length=None, reply_format=None, tools=tuple(tools), context_share=0.25, max_tool_calls=12, prompt_file="")


def config(*reviewers) -> ReviewersConfig:
    return ReviewersConfig(rubric=(), reviewers=tuple(reviewers))


def loader():
    return ModelLoader(BASE_URL, http=FakeLmStudio(loaded=["model-a"]))


class Repo:
    """A repository of prose: the change shortens the refund window in policy.txt (and, with `two_files`, edits notes.txt too)."""

    def __init__(self, root: Path, two_files: bool = False):
        build_repo_with(root, {"policy.txt": f"{OLD_LINE}\nShipping is free.\n", "faq.txt": f"{FAQ_LINE}\n", "notes.txt": "one\ntwo\n"})
        write(root / "policy.txt", f"{NEW_LINE}\nShipping is free.\n")
        if two_files:
            write(root / "notes.txt", "one\ntwo\nthree\n")
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", f"Shorten the refund window\n\n{STATED_QUOTE}")
        self.head = git(root, "rev-parse", "HEAD")
        self.base = git(root, "rev-parse", "HEAD~1")
        self.short = git(root, "rev-parse", "--short", "HEAD")
        self.diff = git(root, "diff", self.base, self.head)
        self.executor = ToolExecutor(root, self.head, self.base)
        self.context = ChangeContext(supplied=True, commits=((self.short, f"Shorten the refund window\n\n{STATED_QUOTE}"),))
        self.root = root


def cite(path, version, line, quote):
    return {"path": path, "version": version, "start_line": line, "end_line": line, "quote": quote}


def good_script(short: str, relied="DEPENDENTS the faq still says 30 days"):
    """The calls a model makes, step by step: a list of rounds for each step (a round is a list of (tool, arguments))."""
    relied_citations = [cite("faq.txt", "after", 1, FAQ_LINE)] if relied.startswith("DEPENDENTS") else []
    return {
        "before": [[("record_answer", {"question": "before", "answer": "Refunds took 30 days.",
                                       "citations": [cite("policy.txt", "before", 1, OLD_LINE)]})]],
        "now": [[("record_answer", {"question": "now", "difference": 1, "answer": "before: 30 days now: 14 days",
                                    "citations": [cite("policy.txt", "before", 1, OLD_LINE), cite("policy.txt", "after", 1, NEW_LINE)]})]],
        "intended": [[("record_answer", {"question": "intended", "difference": 1, "answer": "STATED the commit says finance asked",
                                         "citations": [{"source": f"commit {short}", "quote": STATED_QUOTE}]})]],
        "relied_on": [[("record_answer", {"question": "relied_on", "difference": 1, "answer": relied, "citations": relied_citations})]],
    }


class Model:
    """A scripted model: knows the step from the system prompt and the round from how many tool rounds the conversation holds."""

    def __init__(self, script=None, overview=None):
        self.script = script or {}
        self.overview = overview
        self.seen: list = []
        self.client = FakeOpenAIClient(self)

    def __call__(self, kwargs):
        messages = kwargs["messages"]
        system = messages[0]["content"]
        self.seen.append(kwargs)
        if und._OVERVIEW_INSTRUCTIONS in system:
            return self.overview if self.overview is not None else "GROUP: policy.txt\nGROUP: notes.txt"
        step = next((s for s in und.STEPS if und._STEP_INSTRUCTIONS[s] in system), None)
        rounds = self.script.get(step, [])
        done = sum(1 for m in messages if m["role"] == "assistant" and m.get("tool_calls"))
        if done < len(rounds):
            return Reply.calling(*rounds[done])
        return "done"


def failing_client():
    def boom(kwargs):
        raise RuntimeError("down")
    return FakeOpenAIClient(boom)


class Temp(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def repo(self, **kw) -> Repo:
        return Repo(self.dir / "repo", **kw)

    def run_stage(self, repo, client, rev=None, **kw):
        return und.understand_step(config(rev or reviewer()), loader(), client, repo.diff, 1, executor=repo.executor,
                                   context=repo.context, **kw)


class ParseGroups(unittest.TestCase):
    FILES = ["a.txt", "b.txt", "c.txt"]

    def test_groups_are_read_in_order(self):
        groups, notes = und.parse_groups("GROUP: a.txt, b.txt\nGROUP: c.txt", self.FILES)
        self.assertEqual(groups, [("a.txt", "b.txt"), ("c.txt",)])
        self.assertEqual(notes, [])

    def test_a_file_left_out_gets_a_group_and_a_note(self):
        groups, notes = und.parse_groups("GROUP: a.txt", self.FILES)
        self.assertEqual(groups, [("a.txt",), ("b.txt", "c.txt")])
        self.assertTrue(any("left out" in n for n in notes))

    def test_unknown_and_repeated_paths_are_ignored(self):
        groups, notes = und.parse_groups("GROUP: a.txt, zzz.txt\nGROUP: a.txt, b.txt, c.txt", self.FILES)
        self.assertEqual(groups, [("a.txt",), ("b.txt", "c.txt")])
        self.assertTrue(any("not changed files" in n for n in notes))

    def test_a_reply_with_no_group_line_is_one_group(self):
        groups, notes = und.parse_groups("I cannot say.", self.FILES)
        self.assertEqual(groups, [tuple(self.FILES)])
        self.assertTrue(notes)

    def test_thinking_and_markdown_around_a_line_are_tolerated(self):
        reply = "<think>GROUP: c.txt</think>\n- **Group 1:** `a.txt`, `b.txt`\n* GROUP 2: c.txt"
        self.assertEqual(und.parse_groups(reply, self.FILES)[0], [("a.txt", "b.txt"), ("c.txt",)])

    def test_more_groups_than_the_limit_are_joined_to_the_last_allowed(self):
        names = [f"f{n}.txt" for n in range(und.MAX_GROUPS + 3)]
        groups, _ = und.parse_groups("\n".join(f"GROUP: {n}" for n in names), names)
        self.assertEqual(len(groups), und.MAX_GROUPS)
        self.assertEqual(sorted(p for g in groups for p in g), sorted(names))


class TheStage(Temp):
    def test_one_file_runs_four_conversations_and_no_overview(self):
        repo = self.repo()
        model = Model(good_script(repo.short))
        review = self.run_stage(repo, model.client)
        self.assertFalse(review.failed)
        self.assertEqual(review.failed_groups, [])
        self.assertEqual(review.difference_count, 1)
        group = review.groups[0]
        self.assertEqual(group.files, ("policy.txt",))
        self.assertTrue(group.before.checked)
        entry = group.differences[0]
        self.assertEqual((entry.number, entry.intended.status, entry.relied_on.status), (1, "STATED", "DEPENDENTS"))
        self.assertTrue(all(a.checked for _, a in review.answers()))
        self.assertEqual(len(review.answers()), 4)
        steps = [next(s for s in und.STEPS if und._STEP_INSTRUCTIONS[s] in c["messages"][0]["content"]) for c in model.seen]
        self.assertEqual([s for i, s in enumerate(steps) if i == 0 or steps[i - 1] != s], list(und.STEPS))
        self.assertFalse(any(und._OVERVIEW_INSTRUCTIONS in c["messages"][0]["content"] for c in model.seen))

    def test_two_files_are_split_by_an_overview_request(self):
        repo = self.repo(two_files=True)
        model = Model(good_script(repo.short), overview="GROUP: policy.txt\nGROUP: notes.txt")
        review = self.run_stage(repo, model.client)
        self.assertEqual([g.files for g in review.groups], [("policy.txt",), ("notes.txt",)])
        self.assertTrue(any(und._OVERVIEW_INSTRUCTIONS in c["messages"][0]["content"] for c in model.seen))

    def test_the_overview_failing_ends_the_stage_with_no_groups(self):
        repo = self.repo(two_files=True)
        review = self.run_stage(repo, failing_client())
        self.assertTrue(review.failed)
        self.assertEqual(review.groups, [])
        self.assertTrue(review.problems)

    def test_a_failing_model_marks_the_group_failed_and_the_header_says_so(self):
        repo = self.repo()
        review = self.run_stage(repo, failing_client())
        self.assertTrue(review.failed)
        self.assertEqual(review.failed_groups, [1])
        self.assertIn("UNDERSTAND STAGE FAILED", und.stage_header(review))
        self.assertTrue(review.problems and "LM Studio request failed" in review.problems[0])

    def test_a_wrong_quote_is_refused_and_the_model_can_fix_it(self):
        repo = self.repo()
        script = good_script(repo.short)
        bad = {"question": "before", "answer": "Refunds took 30 days.", "citations": [cite("policy.txt", "before", 1, "Refunds take 99 days.")]}
        script["before"] = [[("record_answer", bad)], script["before"][0]]
        model = Model(script)
        review = self.run_stage(repo, model.client)
        self.assertTrue(review.groups[0].before.checked)
        tool_messages = [m["content"] for c in model.seen for m in c["messages"] if m["role"] == "tool"]
        self.assertTrue(any("not saved" in text.lower() or "not found" in text.lower() or "does not" in text.lower() for text in tool_messages))

    def test_an_answer_that_never_gets_right_is_kept_marked_unchecked(self):
        repo = self.repo()
        script = good_script(repo.short)
        bad = {"question": "before", "answer": "Refunds took 30 days.", "citations": [cite("policy.txt", "before", 1, "Refunds take 99 days.")]}
        script["before"] = [[("record_answer", bad)]] * 5
        review = self.run_stage(repo, Model(script).client)
        before = review.groups[0].before
        self.assertIsNotNone(before)
        self.assertFalse(before.checked)
        self.assertTrue(before.problems)
        self.assertIn("UNCHECKED", und.group_text(review.groups[0]))

    def test_intended_cannot_be_stated_without_quoting_a_source(self):
        repo = self.repo()
        script = good_script(repo.short)
        script["intended"] = [[("record_answer", {"question": "intended", "difference": 1, "answer": "STATED obviously", "citations": []})]] * 5
        review = self.run_stage(repo, Model(script).client)
        answer = review.groups[0].differences[0].intended
        self.assertFalse(answer.checked)

    def test_not_stated_needs_no_citation(self):
        repo = self.repo()
        script = good_script(repo.short)
        script["intended"] = [[("record_answer", {"question": "intended", "difference": 1, "answer": "NOT STATED nothing says", "citations": []})]]
        review = self.run_stage(repo, Model(script).client)
        answer = review.groups[0].differences[0].intended
        self.assertTrue(answer.checked)
        self.assertEqual(answer.status, "NOT STATED")

    def test_no_difference_means_no_later_questions(self):
        repo = self.repo()
        script = good_script(repo.short)
        script["now"] = []
        model = Model(script)
        review = self.run_stage(repo, model.client)
        self.assertEqual(review.difference_count, 0)
        self.assertTrue(any("recorded no difference" in p for p in review.problems))
        used = {next(s for s in und.STEPS if und._STEP_INSTRUCTIONS[s] in c["messages"][0]["content"]) for c in model.seen}
        self.assertEqual(used, {"before", "now"})

    def test_found_none_is_written_with_where_it_looked(self):
        repo = self.repo()
        script = good_script(repo.short, relied="FOUND NONE nothing mentions it")
        script["relied_on"] = [[("grep", {"pattern": "30 days"})], [script["relied_on"][0][0]]]
        review = self.run_stage(repo, Model(script).client)
        text = und.group_text(review.groups[0])
        self.assertIn("found none is not proof", text)
        self.assertIn("grep x1", text)
        self.assertEqual(review.groups[0].lookups["relied_on"], {"grep": 1})

    def test_it_needs_a_reviewer_an_executor_and_a_diff(self):
        repo = self.repo()
        with self.assertRaises(ReviewError):
            und.understand_step(config(reviewer(active=False)), loader(), Model().client, repo.diff, 1, executor=repo.executor)
        with self.assertRaises(ReviewError):
            und.understand_step(config(reviewer()), loader(), Model().client, repo.diff, 1, executor=None)
        with self.assertRaises(ReviewError):
            und.understand_step(config(reviewer()), loader(), Model().client, "", 1, executor=repo.executor)

    def test_the_prompts_name_the_sources_a_citation_may_quote(self):
        repo = self.repo()
        model = Model(good_script(repo.short))
        self.run_stage(repo, model.client)
        first_user = [c["messages"][1]["content"] for c in model.seen][0]
        self.assertIn(f"commit {repo.short}", first_user)
        self.assertIn(OLD_LINE, first_user)


class Handover(Temp):
    def understood(self, **kw):
        repo = self.repo()
        review = self.run_stage(repo, Model(good_script(repo.short, **kw)).client)
        return repo, review

    def test_reason_context_has_one_line_per_difference_and_the_group_for_each_file(self):
        repo, review = self.understood()
        overview, per_file = und.reason_context(review)
        self.assertIn("[1.1]", overview)
        self.assertIn("intended: stated", overview)
        self.assertIn("relied on: dependents", overview)
        self.assertIn("Group 1", per_file["policy.txt"])
        self.assertEqual(und.reason_context(None), ("", {}))

    def test_a_failed_group_hands_nothing_on(self):
        review = und.UnderstandingReview(groups=[und.GroupResult(1, ("a.txt",), failed=True)])
        self.assertEqual(und.reason_context(review), ("", {}))

    def test_the_verifier_gets_cited_lines_and_quotes_but_no_answers(self):
        repo, review = self.understood()
        sources = und.source_texts(repo.context)
        text = und.evidence_for(review, repo.executor, sources, "policy.txt", 4000)
        self.assertIn("policy.txt (before) lines 1-1", text)
        self.assertIn(OLD_LINE, text)
        self.assertIn(NEW_LINE, text)
        self.assertIn(STATED_QUOTE, text)
        for model_written in ("Refunds took 30 days", "STATED", "DEPENDENTS", "finance asked for 14 days", "before: 30 days now"):
            self.assertNotIn(model_written, text.replace(STATED_QUOTE, ""))
        self.assertEqual(und.evidence_for(review, repo.executor, sources, "faq.txt", 4000).count("policy.txt"), 0)
        self.assertEqual(und.evidence_for(review, repo.executor, sources, "notes.txt", 4000), "")
        self.assertEqual(und.evidence_for(None, repo.executor, sources, "policy.txt", 4000), "")
        self.assertEqual(und.evidence_for(review, repo.executor, sources, "policy.txt", 10), "")

    def test_a_quote_the_sources_do_not_hold_is_not_evidence(self):
        repo, review = self.understood()
        text = und.evidence_for(review, repo.executor, {}, "policy.txt", 4000)
        self.assertNotIn(STATED_QUOTE, text)

    def test_recheck_keeps_good_answers_and_marks_a_changed_citation(self):
        repo, review = self.understood()
        sources = und.source_texts(repo.context)
        again = und.recheck(review, repo.executor, sources)
        self.assertTrue(all(a.checked for _, a in again.answers()))
        self.assertEqual(again.groups[0].differences[0].intended.status, "STATED")
        # Without the sources the quoted sentence can no longer be found.
        without = und.recheck(review, repo.executor, {})
        self.assertFalse(without.groups[0].differences[0].intended.checked)
        self.assertTrue(without.groups[0].before.checked)

    def test_the_headers_and_text_of_a_result(self):
        _, review = self.understood()
        self.assertIsNone(und.stage_header(review))
        review.groups.append(und.GroupResult(2, ("x.txt",), failed=True))
        self.assertIn("PARTLY FAILED", und.stage_header(review))
        text = und.understand_only_text(review)
        self.assertIn("Differences (understand stage", text)
        self.assertIn("Group 2 (x.txt): not understood", text)
        self.assertTrue(text.startswith("UNDERSTAND STAGE PARTLY FAILED"))


class SavedAndLoaded(Temp):
    def test_the_section_round_trips_through_a_file(self):
        repo = self.repo()
        review = self.run_stage(repo, Model(good_script(repo.short)).client)
        path = self.dir / "understanding.json"
        path.write_text(json.dumps(files.understanding_section(review)), encoding="utf-8")
        loaded = files.read_understanding_file(str(path))
        self.assertEqual(loaded.reviewer, review.reviewer)
        self.assertEqual(files.understanding_section(loaded), files.understanding_section(review))

    def test_a_bad_file_reports_every_problem_without_echoing_values(self):
        path = self.dir / "bad.json"
        path.write_text(json.dumps({"groups": [{"number": 0, "files": "x", "secret": "TOPSECRET"}, 5], "extra": "TOPSECRET"}), encoding="utf-8")
        with self.assertRaises(ReviewError) as caught:
            files.read_understanding_file(str(path))
        message = str(caught.exception)
        self.assertNotIn("TOPSECRET", message)
        self.assertIn("groups[0]", message)
        self.assertIn("groups[1]", message)

    def test_a_file_that_is_not_an_object_is_refused(self):
        path = self.dir / "list.json"
        path.write_text("[]", encoding="utf-8")
        with self.assertRaises(ReviewError):
            files.read_understanding_file(str(path))


class Recording(Temp):
    def setUp(self):
        super().setUp()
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

    def recorded(self, repo=None, client=None):
        repo = repo or self.repo()
        rec = db.RunRecorder(source="test", review_type="understand")
        with rec:
            review = self.run_stage(repo, client or Model(good_script(repo.short)).client, recorder=rec)
        return repo, review, rec

    def test_each_conversation_is_a_request_with_the_understand_role(self):
        self.recorded()
        rows = self.rows("SELECT role, subject_kind, subject_id, reviewer FROM requests ORDER BY started_at, id")
        self.assertEqual({r["role"] for r in rows}, {"understand"})
        self.assertEqual({r["subject_kind"] for r in rows}, {"group"})
        self.assertEqual({r["subject_id"] for r in rows}, {"1/before", "1/now", "1/intended", "1/relied_on"})

    def test_each_saved_answer_is_a_row_with_its_text_and_citations(self):
        repo, _, _ = self.recorded()
        rows = self.rows("SELECT * FROM understanding_items ORDER BY id")
        self.assertEqual(len(rows), 4)
        by_question = {r["question"]: r for r in rows}
        self.assertEqual(set(by_question), {"before", "now", "intended", "relied_on"})
        intended = by_question["intended"]
        self.assertEqual((intended["difference"], intended["status"], intended["checked"]), (1, "stated", 1))
        self.assertIn("finance asked", intended["answer"])
        self.assertEqual(json.loads(intended["citations"]), [{"source": f"commit {repo.short}", "quote": STATED_QUOTE}])
        self.assertEqual((intended["citations_given"], intended["citations_verified"]), (1, 1))
        self.assertIsNone(by_question["before"]["difference"])
        request_ids = {r["id"] for r in self.rows("SELECT id FROM requests")}
        self.assertTrue({r["request_id"] for r in rows} <= request_ids)

    def test_an_unchecked_answer_is_recorded_as_such(self):
        repo = self.repo()
        script = good_script(repo.short)
        bad = {"question": "before", "answer": "Refunds took 30 days.", "citations": [cite("policy.txt", "before", 1, "Refunds take 99 days.")]}
        script["before"] = [[("record_answer", bad)]] * 5
        self.recorded(repo, Model(script).client)
        row = self.rows("SELECT * FROM understanding_items WHERE question = 'before'")[0]
        self.assertEqual((row["checked"], row["citations_given"], row["citations_verified"]), (0, 1, 0))
        self.assertTrue(row["problems"])

    def test_the_database_holds_no_prompt_and_no_raw_reply(self):
        self.recorded()
        conn = sqlite3.connect(str(self.db_path))
        try:
            dump = "\n".join(conn.iterdump())
        finally:
            conn.close()
        self.assertNotIn(und._COMMON[:60], dump)
        self.assertNotIn("Changed code of this group", dump)

    def test_the_debug_file_holds_the_prompt_the_reply_and_every_tool_call_whole(self):
        _, _, rec = self.recorded()
        path = db.debug_dir(self.db_path) / rec.debug_file()
        self.assertTrue(path.is_file())
        text = path.read_text(encoding="utf-8")
        self.assertIn(und._COMMON, text)
        self.assertIn("system prompt", text)
        self.assertIn("record_answer(", text)
        self.assertIn("Changed code of this group", text)
        self.assertIn("done", text)

    def test_the_debug_file_is_named_by_day_run_and_review_type(self):
        started = time.mktime((2026, 12, 21, 18, 5, 46, 0, 0, -1))
        self.assertEqual(db.debug_file_name(started, "abc123", "understand"), "20261221-abc123-understand.log")
        _, _, rec = self.recorded()
        self.assertEqual(rec.debug_file(), db.debug_file_name(rec._started, rec.run_id, "understand"))

    def test_a_review_type_that_is_not_a_plain_word_cannot_change_the_folder(self):
        name = db.debug_file_name(0.0, "abc123", "../x/y")
        self.assertNotIn("/", name)
        self.assertTrue(name.endswith("-abc123-___x_y.log"))

    def test_the_debug_file_is_not_pruned_with_the_session_logs(self):
        _, _, rec = self.recorded()
        path = db.debug_dir(self.db_path) / rec.debug_file()
        self.assertNotEqual(db.debug_dir(self.db_path), db.log_dir(self.db_path))
        db.prune_logs(db.log_dir(self.db_path), keep=0, max_age_days=0)
        db.prune_logs(db.debug_dir(self.db_path).parent, keep=0, max_age_days=0)
        self.assertTrue(path.is_file())

    def test_a_run_with_no_debug_entries_makes_no_debug_file(self):
        rec = db.RunRecorder(source="test", review_type="reasoning")
        with rec:
            pass
        self.assertFalse((db.debug_dir(self.db_path) / rec.debug_file()).exists())

    def test_the_null_recorder_accepts_everything_the_stage_sends(self):
        repo = self.repo()
        review = self.run_stage(repo, Model(good_script(repo.short)).client, recorder=db.NULL_RECORDER)
        self.assertFalse(review.failed)
        db.NULL_RECORDER.debug("kind", "text", request="r", reviewer="x", where="w")


class TheAnswerItem(unittest.TestCase):
    def test_a_partly_unchecked_answer_counts_the_citations_that_were_found(self):
        from reviewer_answers_lib import Answer
        answer = Answer("before", "text", ({"path": "a"}, {"path": "b"}), False, ("citation 2: no such file",), None, "")
        item = und.answer_item(3, answer, {"grep": 2})
        self.assertEqual((item["group"], item["citations_given"], item["citations_verified"]), (3, 2, 1))
        self.assertEqual(item["lookups"], {"grep": 2})
        self.assertEqual(item["status"], "")
        self.assertEqual(und.answer_item(1, replace(answer, checked=True, problems=()), {})["citations_verified"], 2)


if __name__ == "__main__":
    unittest.main()
