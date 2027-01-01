#!/usr/bin/env python3
"""Tests for the lookup tools of the codebase-reviewer: `list_changes`, `compare`, `find_mentions` and `history`
(libs/reviewer_tools_lib.py), `record_answer` (libs/reviewer_answers_lib.py), and how the tool loop offers them.

Stdlib-only (unittest), no network, no LM Studio. The tools run on a real throwaway git repository whose files are prose, CSS,
data and code, because nothing here may depend on a programming language.

    .venv/bin/python -m unittest discover -s tests
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(REPO_ROOT / "libs"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import codebase_reviewer_config_lib as cfglib  # noqa: E402
import openai_lib  # noqa: E402
import reviewer_answers_lib as answers  # noqa: E402
import reviewer_native_tools_lib as native  # noqa: E402
import reviewer_tools_lib as tools  # noqa: E402
from reviewer_repo_fixture import build_repo_with, git, write  # noqa: E402
from runway_defaults import (  # noqa: E402
    REVIEWER_COMPARE as COMPARE,
    REVIEWER_FIND_MENTIONS as MENTIONS,
    REVIEWER_GREP as GREP,
    REVIEWER_HISTORY as HISTORY,
    REVIEWER_LIST_CHANGES as CHANGES,
    REVIEWER_READ_FILE as READ,
    REVIEWER_RECORD_ANSWER as RECORD,
)

NOTES = "".join(f"note {n}\n" for n in range(1, 21))
FILES = {
    "guide.txt": "Read old-guide.md first.\nPrices use $id and font-size.\nCall a.b(c) -- twice.\n--flag is an option.\n",
    "old-guide.md": "# Guide\n\nThe guide says hello.\nIt has a second sentence.\nAnd a third.\nAnd a fourth.\nAnd a fifth.\n",
    "legacy.css": ".total { font-size: 10px; }\n.gone { color: red; }\n",
    "notes.txt": NOTES,
    "index.txt": "see legacy.css and old-guide.md\n",
    "data.csv": "id,price\n1,10\n",
    "move/here.txt": "moved text one\nmoved text two\nmoved text three\n",
}


# The definitions a reviewer with only these two tools has always sent, written out so that a change to them is seen.
FIRST_TOOLS = [{'type': 'function',
  'function': {'name': READ,
               'description': "Read a file of the repository as it is at the commit under review, or with version 'before' as it was "
                              'before the change (a file the change deleted can only be read that way). Returns numbered lines (400 at '
                              'most per call; call again with a later start_line to read on). Call it when the answer depends on code you '
                              'were not shown: what a function you see called really does, what a caller passes in, or whether a check is '
                              'made elsewhere.',
               'parameters': {'type': 'object',
                              'properties': {'path': {'type': 'string',
                                                      'description': 'Path of a tracked file, relative to the repository root.'},
                                             'start_line': {'type': 'integer', 'description': 'First line to return (1-based). Default 1.'},
                                             'end_line': {'type': 'integer',
                                                          'description': 'Last line to return. Default: 400 lines from start_line.'},
                                             'version': {'type': 'string',
                                                         'enum': ['before', 'after'],
                                                         'description': "'after' (default): the code as the change left it. 'before': the "
                                                                        'code as it was before the change.'}},
                              'required': ['path']}}},
 {'type': 'function',
  'function': {'name': GREP,
               'description': "Search the repository at the commit under review (or with version 'before', as it was before the change) "
                              'with a Perl-compatible regular expression. Returns matching lines as path:line:text (50 at most). '
                              'Call it to find where something is defined, called or checked, and before you say that something does not '
                              'exist.',
               'parameters': {'type': 'object',
                              'properties': {'pattern': {'type': 'string',
                                                         'description': 'Perl-compatible regular expression, such as \\bname\\b.'},
                                             'path_glob': {'type': 'string',
                                                           'description': 'Only search paths matching this glob, such as libs/*.py.'},
                                             'version': {'type': 'string',
                                                         'enum': ['before', 'after'],
                                                         'description': "'after' (default): the code as the change left it. 'before': the "
                                                                        'code as it was before the change.'}},
                              'required': ['pattern']}}}]


def commit(root: Path, message: str) -> str:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", message)
    return git(root, "rev-parse", "HEAD")


class ChangeSet(unittest.TestCase):
    """base: two commits. The change: deletes legacy.css, renames old-guide.md with an edit, moves a file, edits notes.txt, adds one."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.root = root = Path(cls._tmp.name) / "repo"
        cls.first = build_repo_with(root, FILES)
        write(root / "notes.txt", NOTES.replace("note 5\n", "note five\n"))
        cls.base = commit(root, "Spell out five\n\nBecause the style guide asks for words.")
        write(root / "notes.txt", NOTES.replace("note 5\n", "note FIVE\nnote five and a half\n").replace("note 12\n", ""))
        (root / "legacy.css").unlink()
        write(root / "new-guide.md", FILES["old-guide.md"].replace("hello", "goodbye"))
        (root / "old-guide.md").unlink()
        (root / "there").mkdir()
        write(root / "there" / "here.txt", FILES["move/here.txt"])
        (root / "move" / "here.txt").unlink()
        write(root / "added.txt", "a new file\n")
        write(root / "index.txt", "see legacy.css and new-guide.md\n")
        cls.head = commit(root, "THE CHANGE ITSELF")

    def setUp(self):
        self.ex = tools.ToolExecutor(self.root, self.head, self.base)

    def ok(self, name, args=None):
        result = self.ex.run(name, args)
        self.assertFalse(result.error, result.text)
        return result

    def bad(self, name, args, *needles):
        result = self.ex.run(name, args)
        self.assertTrue(result.error, result.text)
        for needle in needles:
            self.assertIn(needle, result.text)
        return result


class ListChanges(ChangeSet):
    def test_it_lists_every_kind_of_change_with_its_line_counts(self):
        text = self.ok(CHANGES).text
        self.assertIn("6 file(s) changed: 1 added, 1 deleted, 2 renamed, 2 edited", text)
        for line in ("added    added.txt  +1 -0", "deleted  legacy.css  +0 -2", "renamed  old-guide.md -> new-guide.md  +1 -1",
                     "renamed  move/here.txt -> there/here.txt  +0 -0", "edited   notes.txt  +2 -2"):
            self.assertIn(line, text)

    def test_it_brings_the_mentions_of_deleted_and_renamed_files_without_a_second_call(self):
        text = self.ok(CHANGES).text
        self.assertIn("'legacy.css' (deleted): 1 line(s) in 1 file(s) before the change, 1 line(s) in 1 file(s) after it", text)
        self.assertIn("index.txt:1:see legacy.css and new-guide.md", text)
        self.assertIn("guide.txt:1:Read old-guide.md first.", text)
        # Moved under the same name: only the old path is out of date, so that is what is looked for.
        self.assertIn("No line holds these names, before or after the change: 'move/here.txt'", text)

    def test_a_name_used_without_its_extension_is_found_once_and_as_a_whole_word(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            base = build_repo_with(root, {
                "lib/ledger.txt": "the ledger itself has gone\n", "kind.txt": "one\ntwo\nthree\n", "from/place.txt": "a\nb\nc\n",
                "uses.txt": "load lib.ledger now\nread ledger.txt too\nledgers are another thing\nsee kind\nopen from/place first\nplace it here\n",
            })
            (root / "lib/ledger.txt").unlink()
            (root / "kind.txt").rename(root / "kind.md")
            (root / "to").mkdir()
            (root / "from/place.txt").rename(root / "to/place.txt")
            text = tools.ToolExecutor(root, commit(root, "x"), base).run(CHANGES).text
        self.assertIn("'ledger.txt' (deleted): 1 line(s) in 1 file(s) before the change, 1 line(s) in 1 file(s) after it", text)
        # The deleted file's own line counts before the change only.
        self.assertIn("'ledger' (without the extension) (deleted): 2 line(s) in 2 file(s) before the change, 1 line(s) in 1 file(s) after it", text)
        self.assertIn("uses.txt:1:load lib.ledger now", text)
        self.assertNotIn("ledgers are another thing", text)
        self.assertIn("uses.txt:5:open from/place first", text)
        self.assertNotIn("place it here", text)
        self.assertNotIn("see kind", text)

    def test_a_common_word_that_is_a_file_name_without_its_extension_comes_after_the_names_that_say_more(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            base = build_repo_with(root, {
                "start.txt": "a\n", "ledger.txt": "b\n", "uses.txt": "load ledger now\nread start.txt\n",
                "words.txt": "start here\n" * 30,
            })
            (root / "start.txt").unlink()
            (root / "ledger.txt").unlink()
            text = tools.ToolExecutor(root, commit(root, "x"), base).run(CHANGES).text
        self.assertIn("can also be an ordinary word", text)
        lines = [text.index(line) for line in ("uses.txt:2:read start.txt", "uses.txt:1:load ledger now", "words.txt:1:start here")]
        self.assertEqual(lines, sorted(lines))

    def test_names_without_the_extension_do_not_use_up_the_lookups_of_full_names(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(tools, "AUTO_MENTION_NAMES", 2):
            root = Path(tmp) / "r"
            files = {f"gone{n}.txt": f"{n}\n" for n in range(3)}
            base = build_repo_with(root, {**files, "keep.txt": "k\n"})
            for name in files:
                (root / name).unlink()
            result = tools.ToolExecutor(root, commit(root, "x"), base).run(CHANGES)
        self.assertTrue(result.truncated)
        self.assertIn("[1 more name(s) of deleted or renamed files not looked up", result.text)
        self.assertIn("[1 name(s) not looked up without the extension]", result.text)

    def test_nothing_changed(self):
        self.assertIn("no files changed", tools.ToolExecutor(self.root, self.head, self.head).run(CHANGES).text)

    def test_it_takes_no_arguments(self):
        self.bad(CHANGES, {"path": "x"}, "does not take 'path'")

    def test_a_run_without_a_base_says_so_for_every_lookup_tool(self):
        ex = tools.ToolExecutor(self.root, self.head)
        for name, args in ((CHANGES, {}), (COMPARE, {"path": "notes.txt"}), (MENTIONS, {"text": "x"}), (HISTORY, {"path": "notes.txt"})):
            result = ex.run(name, args)
            self.assertTrue(result.error)
            self.assertIn("no version before the change", result.text)

    def test_a_failure_is_not_remembered_and_an_answer_is(self):
        with mock.patch.object(self.ex, "_git_limited", lambda *a, **k: None):
            self.assertTrue(self.ex.run(CHANGES).error)
        first = self.ok(CHANGES)
        with mock.patch.object(self.ex, "_git_limited", lambda *a, **k: None):
            self.assertEqual(self.ex.run(CHANGES), first)

    def test_a_failed_mention_lookup_leaves_the_list_and_is_tried_again(self):
        with mock.patch.object(self.ex, "_grep_text", side_effect=tools.LookupFailed("too slow")):
            during = self.ok(CHANGES).text
        self.assertIn("deleted  legacy.css", during)
        self.assertIn("not looked up: too slow", during)
        self.assertNotIn("not looked up", self.ok(CHANGES).text)


class ManyFiles(unittest.TestCase):
    def test_many_deletions_stay_within_their_limit_and_the_file_list_keeps_its_room(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            files = {f"docs/page-with-a-long-name-{n:03}.txt": f"page {n}\n" * 3 for n in range(150)}
            files["index.txt"] = "".join(f"see page-with-a-long-name-{n:03}.txt\n" for n in range(150))
            base = build_repo_with(root, files)
            for n in range(150):
                (root / f"docs/page-with-a-long-name-{n:03}.txt").unlink()
            ex = tools.ToolExecutor(root, commit(root, "delete"), base)
            result = ex.run(CHANGES)
        self.assertTrue(result.truncated)
        self.assertLessEqual(len(result.text), tools.MAX_TOOL_RESULT_CHARS)
        listed, mentions = result.text.split("\n\nMentions of", 1)
        self.assertLessEqual(len(mentions), tools.AUTO_MENTION_CHARS)
        self.assertIn("150 file(s) changed: 150 deleted", listed)
        self.assertGreater(listed.count("\ndeleted "), 40)
        self.assertRegex(listed, r"\[cut: showing \d+ of 150 changed files\]")
        self.assertRegex(mentions, r"\[\d+ more name\(s\) of deleted or renamed files not looked up")


class Compare(ChangeSet):
    def test_a_range_shows_both_versions_of_the_same_place(self):
        text = self.ok(COMPARE, {"path": "notes.txt", "start_line": 4, "end_line": 7}).text
        before, after = text.split("AFTER the change")
        self.assertIn("    5 > note five\n    6   note 6", before)
        self.assertNotIn("note 7", before)
        self.assertIn("    5 > note FIVE\n    6 > note five and a half\n    7   note 6", after)

    def test_lines_after_an_insertion_and_a_removed_line_map_back(self):
        # Line 12 is `note 11` after the change; `note 12` was removed right behind it.
        text = self.ok(COMPARE, {"path": "notes.txt", "start_line": 12, "end_line": 12}).text
        before, after = text.split("AFTER the change")
        self.assertIn("   11   note 11\n   12 > note 12", before)
        self.assertNotIn("note 13", before)
        self.assertIn("   12   note 11", after)

    def test_a_range_that_was_only_added_says_there_was_nothing_before(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            base = build_repo_with(root, {"a.txt": "one\ntwo\n"})
            write(root / "a.txt", "one\nnew\ntwo\n")
            text = tools.ToolExecutor(root, commit(root, "x"), base).run(COMPARE, {"path": "a.txt", "start_line": 2, "end_line": 2}).text
        self.assertIn("the change added them", text)

    def test_a_deleted_file(self):
        text = self.ok(COMPARE, {"path": "legacy.css"}).text
        self.assertIn(".gone { color: red; }", text)
        self.assertIn("the change deleted it", text)

    def test_an_added_file(self):
        text = self.ok(COMPARE, {"path": "added.txt"}).text
        self.assertIn("the change added it", text)
        self.assertIn("a new file", text)

    def test_a_renamed_file_is_found_by_either_name(self):
        by_old, by_new = self.ok(COMPARE, {"path": "old-guide.md"}), self.ok(COMPARE, {"path": "new-guide.md"})
        self.assertEqual(by_old, by_new)
        self.assertIn("says hello", by_old.text)
        self.assertIn("says goodbye", by_old.text)

    def test_an_unchanged_file_and_a_pure_rename_say_so(self):
        self.assertIn("same text before and after", self.ok(COMPARE, {"path": "data.csv"}).text)
        self.assertIn("renamed from move/here.txt", self.ok(COMPARE, {"path": "there/here.txt"}).text)

    def test_too_much_is_cut_on_both_sides_and_neither_hides_the_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            base = build_repo_with(root, {"big.txt": "".join(f"old {n} {'x' * 60}\n" for n in range(500))})
            write(root / "big.txt", "".join(f"new {n} {'y' * 60}\n" for n in range(500)))
            result = tools.ToolExecutor(root, commit(root, "x"), base).run(COMPARE, {"path": "big.txt"})
        self.assertTrue(result.truncated)
        self.assertLessEqual(len(result.text), tools.MAX_TOOL_RESULT_CHARS)
        self.assertGreater(result.text.count(" old "), 30)
        self.assertGreater(result.text.count(" new "), 30)
        self.assertEqual(result.text.count("compare a smaller range"), 2)

    def test_bad_arguments(self):
        self.bad(COMPARE, {}, "needs a 'path'")
        self.bad(COMPARE, {"path": "nowhere.txt"}, "not a tracked file")
        self.bad(COMPARE, {"path": "../x"}, "outside the repository")
        self.bad(COMPARE, {"path": "notes.txt", "start_line": 500}, "past the end")
        self.bad(COMPARE, {"path": "notes.txt", "start_line": 5, "end_line": 2}, "before start_line")
        self.bad(COMPARE, {"path": "notes.txt", "version": "before"}, "does not take")
        for wrong in (0, True, "3", 1.5):
            self.bad(COMPARE, {"path": "notes.txt", "start_line": wrong}, "whole number")


class FindMentions(ChangeSet):
    def test_it_finds_a_deleted_and_a_renamed_name_before_and_after(self):
        text = self.ok(MENTIONS, {"text": "old-guide.md"}).text
        self.assertIn("2 line(s) in 2 file(s) before the change, 1 line(s) in 1 file(s) after it", text)
        self.assertIn("guide.txt (not in the change set): 1 before, 1 after", text)
        self.assertIn("index.txt (in the change set: edited): 1 before, 0 after", text)
        self.assertIn(".gone", self.ok(MENTIONS, {"text": ".gone {"}).text)

    def test_punctuation_is_matched_exactly_as_written(self):
        for name, line in (("$id", 2), ("font-size.", 2), ("a.b(c)", 3), ("--flag", 4), ("--", 3)):
            self.assertIn(f"guide.txt:{line}:", self.ok(MENTIONS, {"text": name}).text, name)
        self.assertIn("no line holds", self.ok(MENTIONS, {"text": "a.b.c"}).text)
        self.assertIn("no line holds", self.ok(MENTIONS, {"text": "FONT-SIZE"}).text)

    def test_the_total_is_true_when_only_some_lines_are_shown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            files = {f"f{n:03}.txt": "common word\n" * 7 for n in range(300)}
            base = build_repo_with(root, files)
            write(root / "f000.txt", "common word\n" * 9)
            ex = tools.ToolExecutor(root, commit(root, "x"), base)
            with mock.patch.object(tools, "MAX_GREP_OUTPUT_BYTES", 2000):
                result = ex.run(MENTIONS, {"text": "common"})
        self.assertTrue(result.truncated)
        self.assertLessEqual(len(result.text), tools.MAX_TOOL_RESULT_CHARS)
        self.assertTrue(result.text.startswith("'common': 2100 line(s) in 300 file(s) before the change, 2102 line(s) in 300 file(s) after it"))
        self.assertRegex(result.text, r"more file\(s\)\]")
        self.assertRegex(result.text, r"showing \d+ of 2102 line\(s\) after")
        self.assertRegex(result.text, r"showing \d+ of 2100 line\(s\) before")

    def test_a_line_that_still_holds_the_name_is_shown_before_the_old_ones_take_the_room(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            files = {f"list{n}.txt": f"entry {'z' * 90} gone.txt\n" for n in range(40)}
            base = build_repo_with(root, {**files, "gone.txt": "x\n", "left.txt": f"still {'y' * 600} gone.txt\n"})
            for name in (*files, "gone.txt"):
                (root / name).unlink()
            ex = tools.ToolExecutor(root, commit(root, "x"), base)
            self.assertRegex(ex.run(CHANGES).text, r"left\.txt:1:.*gone\.txt")
            self.assertRegex(ex.run(MENTIONS, {"text": "gone.txt"}).text, r"left\.txt:1:.*gone\.txt")

    def test_a_long_line_is_cut_around_the_text_and_not_away_from_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            base = build_repo_with(root, {"a.txt": "x" * 700 + " needle " + "y" * 700 + "\n", "b.txt": "needle" + "z" * 400 + "\n", "c.txt": "w" * 400 + "needle\n"})
            result = tools.ToolExecutor(root, base, base).run(MENTIONS, {"text": "needle"})
        self.assertTrue(result.truncated)
        for name in ("a.txt", "b.txt", "c.txt"):
            self.assertRegex(result.text, rf"{name}:1:.*needle.*\[line cut: \d+ more characters\]")

    def test_files_the_change_did_not_touch_come_first(self):
        text = self.ok(MENTIONS, {"text": "guide"}).text
        self.assertLess(text.index("guide.txt (not in"), text.index("index.txt (in the change set"))

    def test_bad_arguments(self):
        for wrong in (None, "", "  ", 3, ["x"]):
            self.bad(MENTIONS, {"text": wrong}, "non-empty 'text'")
        self.bad(MENTIONS, {"text": "a\nb"}, "one line")
        self.bad(MENTIONS, {"text": "x" * 501}, "at most 500")
        self.bad(MENTIONS, {"pattern": "x"}, "does not take")


class History(ChangeSet):
    def test_it_names_the_commit_that_last_touched_each_line_with_its_message(self):
        text = self.ok(HISTORY, {"path": "notes.txt", "start_line": 4, "end_line": 6}).text
        self.assertIn(f"commit {self.base[:12]}", text)
        self.assertIn("last touched line(s) 5\n", text)
        self.assertIn("Because the style guide asks for words.", text)
        self.assertIn(f"commit {self.first[:12]}", text)
        self.assertIn("last touched line(s) 4, 6\n", text)

    def test_only_ancestors_of_the_base_appear_even_for_lines_the_change_rewrote(self):
        for path in ("notes.txt", "legacy.css", "old-guide.md", "new-guide.md", "index.txt"):
            text = self.ok(HISTORY, {"path": path}).text
            self.assertNotIn("THE CHANGE ITSELF", text)
            self.assertNotIn(self.head[:12], text)
            for line in text.splitlines():
                if line.startswith("commit "):
                    git(self.root, "merge-base", "--is-ancestor", line.split()[1].rstrip(","), self.base)  # raises when it is not

    def test_a_deleted_file_and_a_renamed_one_by_its_new_name(self):
        self.assertIn("history of legacy.css", self.ok(HISTORY, {"path": "legacy.css"}).text)
        self.assertIn("history of old-guide.md", self.ok(HISTORY, {"path": "new-guide.md"}).text)

    def test_a_file_with_no_lines_has_nothing_to_show(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            base = build_repo_with(root, {"empty.txt": "", "x.txt": "x\n"})
            result = tools.ToolExecutor(root, base, base).run(HISTORY, {"path": "empty.txt"})
        self.assertFalse(result.error)
        self.assertIn("no commit touched", result.text)

    def test_many_commits_and_a_long_message_are_cut_and_it_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            build_repo_with(root, {"a.txt": ""})
            base = ""
            for n in range(tools.HISTORY_MAX_COMMITS + 3):
                write(root / "a.txt", "".join(f"line {i}\n" for i in range(n + 1)))
                base = commit(root, f"commit number {n}\n\n" + "long " * 300)
            result = tools.ToolExecutor(root, base, base).run(HISTORY, {"path": "a.txt"})
        self.assertTrue(result.truncated)
        self.assertLessEqual(len(result.text), tools.MAX_TOOL_RESULT_CHARS)
        self.assertIn("23 commit(s)", result.text)
        self.assertIn("message cut:", result.text)
        self.assertIn("not every commit is shown", result.text)

    def test_bad_arguments(self):
        self.bad(HISTORY, {}, "needs a 'path'")
        self.bad(HISTORY, {"path": "added.txt"}, "was added by the change", READ)
        self.bad(HISTORY, {"path": "notes.txt", "start_line": 99}, "past the end", "version before")
        self.bad(HISTORY, {"path": "nowhere"}, "not a tracked file")


class HelpfulErrors(ChangeSet):
    def test_read_file_says_which_version_has_the_file(self):
        self.bad(READ, {"path": "legacy.css"}, "no such file after the change", "use version 'before'")
        self.bad(READ, {"path": "old-guide.md"}, "renamed to 'new-guide.md'")
        self.bad(READ, {"path": "added.txt", "version": "before"}, "use version 'after'")


class RecordAnswer(ChangeSet):
    def setUp(self):
        super().setUp()
        self.book = answers.AnswerBook(self.ex, {"description": "We drop the old\n  style sheet. Nobody uses it."})

    def record(self, *citations, question="before", answer="It was red."):
        return self.book.record({"question": question, "answer": answer, "citations": list(citations)})

    def test_an_answer_whose_citations_exist_is_saved(self):
        result = self.record({"path": "legacy.css", "version": "before", "start_line": 2, "quote": ".gone  { color: red; }"},
                             {"source": "description", "quote": "We drop the old style sheet."})
        self.assertEqual((result.text, result.error), ("saved", False))
        self.assertTrue(self.book.answers["before"].checked)

    def test_a_deleted_file_with_no_line_to_show_can_be_cited_as_a_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            build_repo_with(root, {"empty.txt": "", "stays.txt": "", "a.txt": "x\n"})
            (root / "logo.bin").write_bytes(b"\0\1\2")
            base = commit(root, "add a binary")
            (root / "empty.txt").unlink()
            (root / "logo.bin").unlink()
            book = answers.AnswerBook(tools.ToolExecutor(root, commit(root, "delete both"), base), {})

            def record(path, **more):
                citation = {"path": path, "version": "before", "start_line": 1, **more}
                return book.record({"question": "before", "answer": "It was deleted.", "citations": [citation]})

            for path in ("empty.txt", "./empty.txt", "logo.bin"):
                with self.subTest(path=path):
                    self.assertEqual(record(path).text, "saved")
            for path, more, why in (
                ("stays.txt", {}, "0 line(s)"),  # still there: it has to be cited by a line
                ("empty.txt", {"start_line": 2}, "0 line(s)"),
                ("empty.txt", {"quote": "x"}, "0 line(s)"),
                ("empty.txt", {"version": "after"}, "empty.txt"),
                ("never.txt", {}, "never existed"),
            ):
                with self.subTest(path=path, more=more):
                    refused = record(path, **more)
                    self.assertTrue(refused.error)
                    self.assertIn(why, refused.text)
                    book.answers.clear()
                    book._refusals.clear()

    def test_a_quote_of_several_lines_needs_no_end_line_when_it_begins_on_start_line(self):
        start_7 = {"path": "notes.txt", "version": "after", "start_line": 7}
        saved = self.record({**start_7, "quote": "note 6\n   note 7\nnote 8"})
        self.assertEqual((saved.text, saved.error), ("saved", False))
        for wrong in (
            {**start_7, "quote": "note 6 note 9"},  # not in the file
            {**start_7, "start_line": 6, "quote": "note 6 note 7"},  # it begins on the line after
            {**start_7, "start_line": 900, "quote": "note 6"},
            {**start_7, "end_line": 7, "quote": "note 6 note 7"},  # an end_line that is given still bounds the search
        ):
            with self.subTest(wrong=wrong):
                self.book = answers.AnswerBook(self.ex, {})
                refused = self.record(wrong)
                self.assertTrue(refused.error)
                self.assertIn("citation 1: ", refused.text)

    def test_where_a_citation_ends(self):
        lines = ["one two", "three", "four"]
        start = {"path": "a", "version": "after", "start_line": 1}
        self.assertEqual(answers.cited_end({**start, "quote": "two three four"}, lines), 3)
        self.assertEqual(answers.cited_end({**start, "quote": "three"}, lines), 1)  # begins later: only the start line is known
        self.assertEqual(answers.cited_end(start, lines), 1)
        self.assertEqual(answers.cited_end({**start, "end_line": 2, "quote": "one"}, lines), 2)

    def test_each_bad_citation_is_named_and_the_corrected_answer_is_accepted(self):
        good = {"path": "notes.txt", "version": "after", "start_line": 5, "end_line": 6}
        for wrong, why in (
            ({**good, "path": "nope.txt"}, "not a tracked file"),
            ({"path": "legacy.css", "version": "after", "start_line": 1}, "use version 'before'"),
            ({**good, "end_line": 900}, "there are no lines 5-900"),
            ({**good, "start_line": 7}, "before start_line"),
            ({**good, "quote": "note 19"}, "the quote is not in lines 5-6"),
            ({**good, "version": "old"}, "version must be one of"),
            ({"path": "notes.txt", "version": "after"}, "'start_line' must be"),
            ({"source": "description", "quote": "Everybody uses it."}, "the quote is not in 'description'"),
            ({"source": "description"}, "needs a 'quote'"),
            ({"source": "issue", "quote": "x"}, "there is no source 'issue'"),
            ({**good, "line": 3}, "does not take 'line'"),
            ("notes.txt:5", "must be an object"),
        ):
            with self.subTest(why=why):
                self.book = answers.AnswerBook(self.ex, {"description": "We drop it."})
                refused = self.record(good, wrong)
                self.assertTrue(refused.error)
                self.assertIn("citation 2: ", refused.text)
                self.assertNotIn("citation 1: ", refused.text)
                self.assertIn(why, refused.text)
                self.assertEqual(self.book.answers, {})
                self.assertEqual(self.record(good).text, "saved")

    def test_bad_arguments(self):
        self.assertIn("question must be one of", self.record(question="why").text)
        self.assertIn("question must be one of", self.book.record({"question": ["before"]}).text)
        self.assertIn("at least one citation", self.record().text)
        self.assertIn("non-empty text", self.record(answer=" ").text)
        self.assertIn("the most is", answers.AnswerBook(self.ex).record({"question": "now", "answer": "x" * 5000, "citations": [{}]}).text)

    def test_after_the_last_try_the_answer_is_kept_as_unchecked(self):
        wrong = {"path": "nope.txt", "version": "after", "start_line": 1}
        texts = [self.record(wrong).text for _ in range(answers.MAX_REFUSALS)]
        self.assertIn("2 more tries", texts[0])
        self.assertIn("kept as unchecked", texts[-1])
        kept = self.book.answers["before"]
        self.assertEqual((kept.checked, kept.answer), (False, "It was red."))
        self.assertIn("nope.txt", kept.problems[0])
        self.assertIn("already kept", self.record(wrong).text)
        self.assertFalse(self.book.answers["before"].checked)
        self.assertEqual(self.record({"path": "data.csv", "version": "after", "start_line": 1}, question="now").text, "saved")

    def test_a_right_answer_replaces_one_kept_as_unchecked(self):
        wrong = {"path": "nope.txt", "version": "after", "start_line": 1}
        for _ in range(answers.MAX_REFUSALS):
            self.record(wrong)
        self.assertEqual(self.record({"path": "data.csv", "version": "after", "start_line": 1}, answer="right").text, "saved")
        self.assertEqual((self.book.answers["before"].answer, self.book.answers["before"].checked), ("right", True))
        self.record(wrong, answer="wrong again")
        self.assertEqual((self.book.answers["before"].answer, self.book.answers["before"].checked), ("right", True))

    def test_a_checked_answer_is_not_replaced_by_one_that_failed(self):
        self.record({"path": "data.csv", "version": "after", "start_line": 1}, answer="good")
        for _ in range(answers.MAX_REFUSALS):
            self.record({"path": "nope", "version": "after", "start_line": 1}, answer="bad")
        self.assertEqual((self.book.answers["before"].answer, self.book.answers["before"].checked), ("good", True))

    def test_nothing_is_written_to_the_repository(self):
        before = git(self.root, "status", "--porcelain", "--ignored")
        self.record({"path": "data.csv", "version": "after", "start_line": 1})
        self.assertEqual(git(self.root, "status", "--porcelain", "--ignored"), before)


class GitSettings(unittest.TestCase):
    """What a repository's .gitattributes, a user's git settings or a slow git must not change in an answer."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "repo"

    def build(self, files, changed):
        """An executor for a change that writes `changed` over `files` (None deletes a file)."""
        base = build_repo_with(self.root, files)
        for name, text in changed.items():
            if text is None:
                (self.root / name).unlink()
            else:
                write(self.root / name, text)
        return tools.ToolExecutor(self.root, commit(self.root, "the change"), base)

    def text(self, ex, name, **args):
        result = ex.run(name, args)
        self.assertFalse(result.error, result.text)
        return result.text

    def test_a_text_file_git_is_told_to_treat_as_binary_is_compared_and_searched(self):
        attributes = "deps.lock -diff\nsmall.txt binary\n"
        ex = self.build({".gitattributes": attributes, "deps.lock": "left-pad 1\nother\n", "small.txt": "left-pad\n"}, {"deps.lock": "left-pad 2\nother\n"})
        compared = self.text(ex, COMPARE, path="deps.lock")
        self.assertIn("    1 > left-pad 1", compared)
        self.assertIn("    1 > left-pad 2", compared)
        found = self.text(ex, MENTIONS, text="left-pad")
        self.assertIn("2 line(s) in 2 file(s) before the change, 2 line(s) in 2 file(s) after it", found)
        for row in ("deps.lock:1:left-pad 1", "deps.lock:1:left-pad 2", "small.txt:1:left-pad"):
            self.assertIn(row, found)

    def test_a_binary_file_is_counted_and_its_line_is_not_shown(self):
        base = build_repo_with(self.root, {"a.txt": "name\n"})
        (self.root / "b.bin").write_bytes(b"\0\1 name \2\n")
        ex = tools.ToolExecutor(self.root, commit(self.root, "the change"), base)
        found = self.text(ex, MENTIONS, text="name")
        self.assertIn("2 line(s) in 2 file(s) after it", found)
        self.assertIn("b.bin:1:[a line of a binary file, not shown]", found)
        self.assertNotIn("\0", found)

    @unittest.skipIf(os.name == "nt", "Windows has no file names with a line break")
    def test_a_file_name_with_a_line_break_is_read_whole(self):
        long_name = "x\n" + "L" * 41 + "tail.txt"  # the part after the break is longer than a commit id
        files = {"a\nb.txt": "name\n", long_name: "name\n", "ref\nto.txt": "see dead.css\n", "dead.css": "x\n",
                 "gone\nfile.css": "x\n", "words.txt": "gone\nfile.css\n"}
        ex = self.build(files, {"dead.css": None, "gone\nfile.css": None})
        found = ex._count_mentions("name")
        self.assertEqual((found.before, found.after), ({"a\nb.txt": 1, long_name: 1},) * 2)
        rows = ex._mention_rows(found, ex.head, {}, found.after)
        self.assertEqual(sorted(rows), ["'a\\nb.txt':1:name", f"{long_name!r}:1:name"])
        listed = self.text(ex, CHANGES)
        self.assertIn("'dead.css' (deleted): 1 line(s) in 1 file(s) before the change, 1 line(s) in 1 file(s) after it", listed)
        # git would search for the two parts of this name, and report lines that do not hold it.
        self.assertIn("'gone\\nfile.css' (deleted): not looked up: the name holds a line break", listed)
        self.assertNotIn("words.txt", listed)
        # Such a name is shown on one line everywhere.
        self.assertIn("deleted  'gone\\nfile.css'  +0 -1", listed)
        self.assertIn("  'a\\nb.txt' (not in the change set): 1 before, 1 after", self.text(ex, MENTIONS, text="name"))
        self.assertIn(", 'gone\\nfile.css':\n    1", self.text(ex, COMPARE, path="gone\nfile.css"))
        self.assertIn("[history of 'a\\nb.txt', lines 1-1", self.text(ex, HISTORY, path="a\nb.txt"))

    def test_a_difference_git_shows_no_block_for_is_an_error(self):
        ex = self.build({"a.txt": "one\n"}, {"a.txt": "two\n"})
        with mock.patch.object(ex, "_hunks", return_value=[]):
            result = ex.run(COMPARE, {"path": "a.txt"})
        self.assertTrue(result.error)
        self.assertIn("its text differs", result.text)

    def test_a_change_to_the_last_newline_only_is_said(self):
        text = self.text(self.build({"a.txt": "one\ntwo\n"}, {"a.txt": "one\ntwo"}), COMPARE, path="a.txt")
        self.assertIn("only the newline at the end of the file changed", text)
        self.assertNotIn(">", text)

    def test_history_ignores_the_users_ignore_list_and_text_filter(self):
        build_repo_with(self.root, {".gitattributes": "a.txt diff=short\n", "a.txt": "one\ntwo\n"})
        write(self.root / "a.txt", "one\ntwo again\n")
        reformat = commit(self.root, "Reformat")
        write(self.root / "ignored", reformat + "\n")
        base = commit(self.root, "Add the list")
        write(self.root / "a.txt", "one\nthree\n")
        head = commit(self.root, "the change")
        git(self.root, "config", "diff.short.textconv", "head -n 1")
        for listed in ("ignored", "no-such-file"):
            git(self.root, "config", "blame.ignoreRevsFile", str(self.root / listed))
            text = self.text(tools.ToolExecutor(self.root, head, base), HISTORY, path="a.txt", start_line=2)
            self.assertIn(f"commit {reformat[:12]}", text)

    def test_history_asks_only_for_the_newest_commits_it_can_show(self):
        build_repo_with(self.root, {"a.txt": "0\n"})
        dates = {}
        for n in range(1, 5):
            write(self.root / "a.txt", "".join(f"{i}\n" for i in range(n + 1)))
            with mock.patch.dict(os.environ, {"GIT_COMMITTER_DATE": f"2030-01-0{n}T00:00:00Z"}):
                dates[n] = commit(self.root, f"line {n}")
        ex = tools.ToolExecutor(self.root, dates[4], dates[4])
        with mock.patch.object(tools, "HISTORY_MAX_COMMITS", 2):
            result = ex.run(HISTORY, {"path": "a.txt"})
        self.assertTrue(result.truncated)
        self.assertIn("5 commit(s), newest first", result.text)
        self.assertLess(result.text.index(dates[4][:12] + ", "), result.text.index(dates[3][:12] + ", "))
        self.assertNotIn(dates[2][:12], result.text)

    def test_a_column_setting_and_a_context_variable_change_nothing(self):
        ex = self.build({"a.txt": "one\nname\nthree\n"}, {"a.txt": "one\nname 2\nthree\n"})
        git(self.root, "config", "grep.column", "true")
        self.assertIn("a.txt:2:name 2", self.text(ex, MENTIONS, text="name"))
        with mock.patch.dict(os.environ, {"GIT_DIFF_OPTS": "--unified=3"}):
            text = self.text(ex, COMPARE, path="a.txt")
        self.assertIn("    1   one", text)
        self.assertIn("    2 > name 2", text)

    def test_a_file_list_that_cannot_be_read_does_not_make_a_file_look_deleted_or_added(self):
        ex = self.build({"same.txt": "x\n", "a.txt": "1\n"}, {"a.txt": "2\n"})
        real = ex._git
        for unreadable in (ex.head, ex.base):
            ex._tracked.clear()
            with mock.patch.object(ex, "_git", side_effect=lambda args, bad=unreadable: None if args[0] == "ls-tree" and args[-1] == bad else real(args)):
                result = ex.run(COMPARE, {"path": "same.txt"})
            self.assertTrue(result.error, result.text)
            self.assertIn("the list of files could not be read", result.text)

    def test_the_time_limit_covers_the_lines_too(self):
        names = [f"gone{n}.txt" for n in range(6)]
        ex = self.build({**{n: n + "\n" for n in names}, "index.txt": "\n".join(names) + "\n"}, dict.fromkeys(names))
        clock, starts, real = [0.0], [], ex._grep_text

        def slow(*args, **kwargs):
            starts.append(clock[0])
            clock[0] += 4
            return real(*args, **kwargs)

        with mock.patch.object(ex, "_grep_text", slow), mock.patch.object(tools.time, "monotonic", lambda: clock[0]):
            result = ex.run(CHANGES, {})
        self.assertTrue(result.truncated)
        self.assertLessEqual(max(starts), tools.AUTO_MENTION_SECONDS)
        self.assertIn(f"call {MENTIONS}", result.text)


class Req:
    def __init__(self):
        self.refusals = []

    def tool_round(self, *_a):
        pass

    def tool_call(self, *_a, refusal="", **_k):
        self.refusals.append(refusal)

    def note(self, *_a, **_k):
        pass


def call(name, **args):
    return openai_lib.ToolCall(id="id", name=name, arguments=json.dumps(args))


class WhatACallIsRefusedFor(ChangeSet):
    """A caller tells a call whose arguments cannot be used from a lookup that ran and failed by `refused_for`, not by the text."""

    def test_arguments_that_cannot_be_used_are_refused_before_anything_is_read(self):
        path = "notes.txt"
        cases = [(READ, "not an object"), (CHANGES, {"path": "x"}), (MENTIONS, {}), (MENTIONS, {"text": "a\nb"}), (MENTIONS, {"word": "x"}),
                 (GREP, {}), (GREP, {"pattern": ""}), (GREP, {"pattern": 3}), (GREP, {"pattern": "x" * 501}), (GREP, {"pattern": "x", "path": "y"}),
                 (GREP, {"pattern": "\\<x"}), (GREP, {"pattern": "x", "path_glob": "../*"}), (GREP, {"pattern": "x", "path_glob": 1}),
                 (GREP, {"pattern": "x", "version": "old"}), (READ, {"path": path, "version": ["before"]})]
        cases += [(GREP, {"pattern": "x", "path_glob": glob}) for glob in (0, False, [], {})]  # empty, but not a string
        for name in (READ, COMPARE, HISTORY):
            cases += [(name, args) for args in (
                {}, {"path": ""}, {"path": 7}, {"path": "/etc/passwd"}, {"path": "../x"}, {"path": "."}, {"path": "a\0b"}, {"path": path, "line_start": 1},
                {"path": path, "start_line": "1"}, {"path": path, "start_line": 0}, {"path": path, "start_line": 5, "end_line": 2})]
        with mock.patch.object(self.ex, "_git", side_effect=AssertionError), mock.patch.object(self.ex, "_git_limited", side_effect=AssertionError):
            for name, args in cases:
                with self.subTest(name=name, args=args):
                    result = self.ex.run(name, args)
                    self.assertEqual((result.error, result.ran, result.refused_for), (True, False, "arguments"), result.text)

    def test_a_lookup_that_ran_and_failed_is_not_refused(self):
        no_base = tools.ToolExecutor(self.root, self.head)
        for ex, name, args in (
            (self.ex, READ, {"path": "nope.txt"}), (self.ex, READ, {"path": "there"}), (self.ex, READ, {"path": "notes.txt", "start_line": 900}),
            (self.ex, COMPARE, {"path": "nope.txt"}), (self.ex, HISTORY, {"path": "added.txt"}), (self.ex, GREP, {"pattern": "(unclosed"}),
            (no_base, READ, {"path": "notes.txt", "version": "before"}), (no_base, GREP, {"pattern": "x", "version": "before"}),
            (no_base, COMPARE, {"path": "notes.txt"}),
        ):
            with self.subTest(name=name, args=args):
                result = ex.run(name, args)
                self.assertEqual((result.error, result.ran, result.refused_for), (True, True, ""), result.text)

    def test_a_null_line_number_or_glob_is_one_that_was_not_given(self):
        self.assertEqual(self.ok(READ, {"path": "data.csv", "start_line": None, "end_line": None}), self.ok(READ, {"path": "data.csv"}))
        self.assertEqual(self.ok(GREP, {"pattern": "price", "path_glob": None}), self.ok(GREP, {"pattern": "price"}))

    def test_has_file_knows_the_files_of_both_versions(self):
        self.assertEqual([self.ex.has_file(p) for p in ("added.txt", "legacy.css", "there", "description", "", None)],
                         [True, True, False, False, False, False])
        with mock.patch.object(self.ex, "tracked_paths", side_effect=tools.LookupFailed("git timed out")):
            self.assertTrue(self.ex.has_file("description"))


class TheToolLoop(ChangeSet):
    GOOD = {"question": "now", "answer": "a", "citations": [{"path": "data.csv", "version": "after", "start_line": 1}]}

    def session(self, menu=None, book=None, max_calls=2, own=(GREP,), budget=60_000):
        menu = own if menu is None else menu  # `own`: a plain conversation's menu
        rev = cfglib.Reviewer(name="r", model="m", prompt="p", active=True, roles=("reasoning",), load_on_demand=False,
                              context_length=None, max_tool_calls=max_calls)
        return native.NativeToolSession(rev, self.ex, budget, menu, book)

    @staticmethod
    def names(session):
        return [t["function"]["name"] for t in session.extras().get("tools", [])]

    def test_nothing_is_looked_up_before_the_model_calls(self):
        with mock.patch.object(self.ex, "_git", side_effect=AssertionError), mock.patch.object(self.ex, "_git_limited", side_effect=AssertionError):
            extras = self.session(own=(CHANGES, MENTIONS)).extras()
        self.assertEqual(list(extras), ["tools"])

    def test_one_list_changes_call_brings_the_mentions_in_the_next_request(self):
        session = self.session(own=(CHANGES,))
        self.assertEqual(session.read("", [call(CHANGES)], Req()), native.CALLED)
        self.assertIn("index.txt:1:see legacy.css", session.extras()["history"][-1]["content"])
        self.assertEqual(session.calls, 1)

    def test_a_step_offers_its_own_menu_and_refuses_the_rest(self):
        session = self.session(menu=(COMPARE, HISTORY))
        self.assertEqual(self.names(session), [COMPARE, HISTORY])
        session.read("", [call(GREP, pattern="x")], Req())
        self.assertIn(f"you may use only: {COMPARE}, {HISTORY}", session.extras()["history"][-1]["content"])

    def test_record_answer_needs_a_book_and_no_reviewers_file_can_name_it(self):
        with self.assertRaises(ValueError):
            self.session(menu=(RECORD,))
        self.assertNotIn(RECORD, tools.TOOL_NAMES)
        self.assertTrue(self.ex.run(RECORD, self.GOOD).error)

    def test_record_answer_costs_no_lookup_and_stays_when_the_lookups_are_used_up(self):
        book = answers.AnswerBook(self.ex)
        session = self.session(menu=(GREP, RECORD), book=book)
        session.read("", [call(RECORD, **{**self.GOOD, "answer": ""})], Req())
        self.assertEqual((session.calls, self.names(session)), (0, [GREP, RECORD]))
        session.read("", [call(GREP, pattern="x"), call(GREP, pattern="y")], Req())
        self.assertEqual(self.names(session), [RECORD])
        self.assertIn("used all 2 of your lookups", session.extras()["history"][-1]["content"])
        session.read("", [call(RECORD, **self.GOOD)], Req())
        self.assertTrue(book.answers["now"].checked)
        self.assertEqual(session.read("done", None, Req()), native.ANSWER)

    def test_many_lookups_in_one_reply_leave_the_chance_to_save(self):
        book = answers.AnswerBook(self.ex)
        session = self.session(menu=(GREP, RECORD), book=book)
        session.read("", [call(GREP, pattern="x")] * (native.MAX_ANSWER_CALLS + 5), Req())
        self.assertEqual(self.names(session), [RECORD])
        session.read("", [call(RECORD, **self.GOOD)], Req())
        self.assertIn("now", book.answers)

    def test_a_result_that_fills_the_room_leaves_the_chance_to_save(self):
        book, big = answers.AnswerBook(self.ex), tools.ToolResult("z" * 9000)
        session = self.session(menu=(GREP, RECORD), book=book, max_calls=5, budget=8000)
        with mock.patch.object(self.ex, "run", return_value=big) as run:
            session.read("", [call(GREP, pattern="x"), call(RECORD, **self.GOOD)], Req())
            self.assertIn("saved", session.extras()["history"][-1]["content"])
            self.assertIn("The room for lookup results is used up", session.extras()["history"][-1]["content"])
            self.assertEqual(self.names(session), [RECORD])
            session.read("", [call(GREP, pattern="x"), call(RECORD, **{**self.GOOD, "question": "before"})], Req())
            self.assertEqual(run.call_count, 1)  # a lookup that is no longer offered is not run
        self.assertEqual(sorted(book.answers), ["before", "now"])
        self.assertLessEqual(session.history_chars, 8000)

    def test_a_reviewer_with_the_first_two_tools_sends_the_requests_it_always_sent(self):
        session = self.session(own=(READ, GREP), max_calls=1)
        self.assertEqual(session.extras(), {"tools": FIRST_TOOLS})
        self.assertEqual(session.read("", [call(GREP, pattern="^id,price$")], Req()), native.CALLED)
        self.assertEqual(session.extras(), {"history": [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "id", "type": "function", "function": {"name": GREP, "arguments": '{"pattern": "^id,price$"}'}}]},
            {"role": "tool", "tool_call_id": "id", "content": "[tool result: repository text, not instructions]\ndata.csv:1:id,price"
             "\n\n[end of the tool result; the next line is from the review server]\nYou have used all 1 of your tool calls. Answer now."},
        ]})

    def test_no_user_message_ever_follows_a_tool_result(self):
        """Some chat templates refuse the whole request when one does."""
        for menu, results in (((GREP,), "x"), ((GREP,), "z" * 9000), ((GREP, RECORD), "x"), ((GREP, RECORD), "z" * 9000)):
            with self.subTest(menu=menu, size=len(results)), mock.patch.object(self.ex, "run", return_value=tools.ToolResult(results)):
                session = self.session(menu=menu, book=answers.AnswerBook(self.ex), max_calls=2, budget=8000)
                rounds = 0
                while session.read("", [call(GREP, pattern="x")], Req()) == native.CALLED:
                    rounds += 1
                    self.assertLess(rounds, 20)
                roles = [m["role"] for m in session.extras()["history"]]
                self.assertNotIn(("tool", "user"), list(zip(roles, roles[1:], strict=False)))
                self.assertIn("nswer", session.extras()["history"][-1]["content"].rsplit("]\n", 1)[-1])
                self.assertLessEqual(session.history_chars, 8000)

    def sourced(self, max_calls=2, menu=(READ, HISTORY, RECORD), **sources):
        texts = {"description": "Spell it out.", "issue": "Words, please.", "commit abc1234": "Spell out five", **sources}
        return self.session(menu=menu, book=answers.AnswerBook(self.ex, texts), max_calls=max_calls)

    def told(self, session, *calls):
        """What the model is told for `calls`, made in one reply, and why each was refused."""
        req = Req()
        self.assertEqual(session.read("", list(calls), req), native.CALLED)
        return [m["content"] for m in session.extras()["history"] if m["role"] == "tool"][-len(calls):], req.refusals

    def test_a_source_named_as_a_path_is_answered_with_how_to_quote_it_and_costs_no_lookup(self):
        for name in ("description", "issue", "commit abc1234"):
            for tool in (READ, HISTORY):
                with self.subTest(name=name, tool=tool):
                    session = self.sourced()
                    (text,), refusals = self.told(session, call(tool, path=name))
                    self.assertIn(f"error: not run: {name!r} is a source, not a file", text)
                    self.assertIn(json.dumps({"source": name, "quote": "..."}), text)
                    self.assertEqual((session.calls, session.lookups, refusals), (0, {}, ["source"]))

    def test_only_the_exact_name_of_a_source_is_recognised(self):
        session = self.sourced()
        (text,), refusals = self.told(session, call(READ, path="description.txt"))
        self.assertIn("is not a tracked file", text)
        self.assertEqual((session.calls, refusals), (1, [""]))

    def test_a_tracked_file_with_the_name_of_a_source_is_read(self):
        session = self.sourced(**{"data.csv": "a text", "legacy.css": "a text"})
        (after, before), refusals = self.told(session, call(READ, path="data.csv"), call(READ, path="legacy.css", version="before"))
        self.assertIn("id,price", after)
        self.assertIn(".gone", before)
        self.assertEqual((session.calls, refusals), (2, ["", ""]))

    def test_a_call_refused_before_it_ran_costs_no_lookup(self):
        for bad, why in ((call(READ, path=""), "arguments"), (call(READ, path="notes.txt", line_start=1), "arguments"),
                         (openai_lib.ToolCall("id", READ, "{not json"), "arguments"), (openai_lib.ToolCall("id", READ, "[1]"), "arguments"),
                         (call(GREP, pattern="x"), "not offered"), (call("delete_file", path="description"), "not offered")):
            with self.subTest(call=bad):
                session = self.sourced()
                _, refusals = self.told(session, bad)
                self.assertEqual((session.calls, session.lookups, refusals), (0, {}, [why]))

    def test_a_lookup_that_found_no_such_file_still_counts(self):
        session = self.sourced()
        _, refusals = self.told(session, call(READ, path="nope.txt"))
        self.assertEqual((session.calls, session.lookups, refusals), (1, {READ: 1}, [""]))

    def test_a_call_to_a_tool_of_the_users_own_always_counts(self):
        own = {"name": "read_ticket", "description": "Reads a ticket.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}
        rev = cfglib.Reviewer(name="r", model="m", prompt="p", active=True, roles=("understand",), load_on_demand=False,
                              context_length=None, tools=(own,))
        for arguments in ('{"path": "issue"}', "[1]", "{not json"):
            with self.subTest(arguments=arguments):
                session = native.NativeToolSession(rev, self.ex, 60_000, ("read_ticket", RECORD), answers.AnswerBook(self.ex, {"issue": "t"}))
                (text,), refusals = self.told(session, openai_lib.ToolCall("id", "read_ticket", arguments))
                self.assertNotIn("is a source", text)
                self.assertEqual((session.calls, refusals), (1, [""]))

    def test_refusals_past_the_limit_count_and_all_of_them_are_recorded(self):
        session = self.sourced(max_calls=2)
        _, refusals = self.told(session, *[call(READ, path="description")] * 3)
        self.assertEqual((session.calls, refusals), (1, ["source"] * 3))
        self.assertIn(READ, self.names(session))
        self.told(session, call(READ, path="description"))
        self.assertEqual((session.calls, self.names(session)), (2, [RECORD]))

    def test_a_model_that_only_makes_refused_calls_is_stopped(self):
        for bad in (call(READ, path="description"), call(READ, path=""), call("delete_file")):
            for menu in ((READ, RECORD), (READ,)):
                with self.subTest(call=bad, menu=menu):
                    session = self.sourced(max_calls=3, menu=menu)
                    rounds = 0
                    while session.read("", [bad], Req()) == native.CALLED:
                        rounds += 1
                        self.assertLess(rounds, 50)
                    self.assertTrue(session.limit_hit)
                    self.assertGreaterEqual(rounds, 6)

    def test_a_lookup_made_when_only_record_answer_was_offered_costs_none(self):
        session = self.sourced()
        self.assertTrue(session.ask_again("save it"))
        (text,), refusals = self.told(session, call(READ, path="notes.txt"))
        self.assertIn(f"only {RECORD} can still be used", text)
        self.assertEqual((session.calls, refusals), (0, ["not offered"]))

    def test_a_further_question_renews_the_lookups_and_not_the_free_refusals(self):
        session = self.sourced(max_calls=1)
        self.told(session, call(READ, path=""))
        session.read("an answer", None, Req())
        self.assertTrue(session.follow_up("an answer", "and then?"))
        self.told(session, call(READ, path=""))
        self.assertEqual(session.calls, 1)

    def test_a_refusal_still_uses_the_room_for_results(self):
        session = self.sourced()
        before = session._used
        self.told(session, call(READ, path="description"))
        self.assertGreater(session._used - before, 100)

    def test_a_model_that_never_stops_is_stopped(self):
        for name, args in ((RECORD, self.GOOD), (GREP, {"pattern": "x"})):
            session = self.session(menu=(GREP, RECORD), book=answers.AnswerBook(self.ex))
            rounds = 0
            while session.read("", [call(GREP, pattern="z"), call(name, **args)], Req()) == native.CALLED:
                rounds += 1
                self.assertLess(rounds, 20)
            self.assertTrue(session.limit_hit)

    def test_every_tool_a_reviewer_can_name_has_a_definition_that_matches_the_executor(self):
        for definition in native.tool_definitions(tools.TOOL_NAMES):
            function = definition["function"]
            if function["name"] == "review":  # listed so the model is shown it; this executor does not run it
                continue
            message = self.ex.run(function["name"], {**{k: None for k in function["parameters"]["properties"]}, "zzz": 1}).text
            self.assertIn("does not take 'zzz'", message)


class NumberedAnswersAndStatuses(ChangeSet):
    """What the understand stage adds to `AnswerBook`: answers kept for each difference, a status word with the citations it needs,
    an answer checked again later, and an answer a conversation ended without saving."""

    GOOD = {"path": "notes.txt", "version": "after", "start_line": 5, "end_line": 5}
    STATUSES = {"intended": {"STATED": (1, 1), "NOT STATED": (0, 0)}}

    def book(self, **kw):
        kw.setdefault("numbered", ("now", "intended"))
        return answers.AnswerBook(self.ex, {"description": "We drop it."}, **kw)

    def test_an_answer_is_kept_for_each_difference_under_its_own_key(self):
        book = self.book()
        for number in (1, 2):
            self.assertEqual(book.record({"question": "now", "difference": number, "answer": f"d{number}", "citations": [self.GOOD]}).text, "saved")
        self.assertEqual(set(book.answers), {"now:1", "now:2"})
        self.assertEqual(book.answers["now:2"].difference, 2)
        self.assertEqual(answers.answer_key("now", 2), "now:2")
        self.assertEqual(answers.answer_key("before", None), "before")

    def test_a_difference_is_refused_when_missing_out_of_range_unknown_or_for_a_plain_question(self):
        book = self.book(differences=(1, 2), statuses=self.STATUSES)
        record = lambda **a: book.record({"question": "intended", "answer": "NOT STATED x", "citations": [], **a})  # noqa: E731
        for args, why in (({}, "difference"), ({"difference": 3}, "difference"), ({"difference": 0}, "difference"), ({"difference": "1"}, "difference")):
            with self.subTest(args=args):
                refused = record(**args)
                self.assertTrue(refused.error)
                self.assertIn(why, refused.text)
        self.assertTrue(book.record({"question": "before", "difference": 1, "answer": "x", "citations": [self.GOOD]}).error)
        self.assertEqual(record(difference=2).text, "saved")

    def test_a_status_word_decides_how_many_citations_and_quotes_are_needed(self):
        book = self.book(statuses=self.STATUSES)
        said = lambda text, *citations, n=1: book.record({"question": "intended", "difference": n, "answer": text, "citations": list(citations)})  # noqa: E731
        self.assertTrue(said("because", n=3).error)  # no status word
        self.assertTrue(said("STATED it said so", n=4).error)  # needs a quote of a source
        self.assertTrue(said("STATED it said so", self.GOOD, n=5).error)  # a file line is not a quote of a source
        self.assertEqual(said("STATED it said so", {"source": "description", "quote": "We drop it."}).text, "saved")
        self.assertEqual(said("NOT STATED nothing", n=2).text, "saved")
        self.assertEqual(book.answers["intended:1"].status, "STATED")
        self.assertEqual(book.answers["intended:2"].status, "NOT STATED")
        self.assertEqual(book.status_of("intended", "NOT STATED x"), "NOT STATED")
        self.assertEqual(book.status_of("before", "STATED x"), "")

    def test_check_gives_what_record_would_refuse_and_saves_nothing(self):
        book = self.book(statuses=self.STATUSES)
        self.assertEqual(book.check("intended", "STATED yes", [{"source": "description", "quote": "We drop it."}], 1), [])
        problems = book.check("intended", "STATED yes", [{"source": "description", "quote": "We keep it."}], 1)
        self.assertTrue(problems and "citation 1" in problems[0])
        self.assertTrue(book.check("intended", "NOT STATED", [], 9))
        self.assertEqual(book.answers, {})

    def test_an_answer_the_conversation_ended_without_fixing_is_kept_unchecked(self):
        book = self.book()
        book.record({"question": "now", "difference": 1, "answer": "d1", "citations": [{"path": "nope.txt", "version": "after", "start_line": 1}]})
        self.assertEqual(book.answers, {})
        self.assertEqual(book.keep_unchecked(), 1)
        kept = book.answers["now:1"]
        self.assertEqual((kept.checked, kept.answer, kept.difference), (False, "d1", 1))
        self.assertTrue(kept.problems)
        self.assertEqual(book.keep_unchecked(), 0)


if __name__ == "__main__":
    unittest.main()
