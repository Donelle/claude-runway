"""Tests for `libs/reviewer_context_lib.py`: the context file, the commit messages, and every reason a file is refused.

Real throwaway git repositories, no network and no model.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "libs"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import reviewer_context_lib as ctx  # noqa: E402
from reasoning_reviewer_lib import ReviewError  # noqa: E402
from reviewer_repo_fixture import build_repo_with, git  # noqa: E402
from reviewer_tools_lib import LookupFailed, ToolExecutor  # noqa: E402

CHANGED = ["app/pricing.py", "app/added.py"]


class ContextCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.root = Path(cls._tmp.name) / "repo"
        cls.base = build_repo_with(cls.root, {
            "app/pricing.py": "def total(items):\n    return sum(items)\n",
            "app/orders.py": "one\ntwo\nthree\nfour\n",
            "app/wide.txt": "x" * 900 + "\n",
            "app/long.txt": "".join(f"line {n} {'y' * 60}\n" for n in range(1, 201)),
            "app/blob.bin": "a\0b",
        })
        (cls.root / "app/pricing.py").write_bytes(b"def total(items):\n    return sum(items) + 1\n")
        git(cls.root, "commit", "-q", "-am", "Add one to the total\n\nRounding was wrong.")
        (cls.root / "app/added.py").write_bytes(b"X = 1\n")
        git(cls.root, "add", "app/added.py")
        git(cls.root, "commit", "-q", "-m", "Add a constant")
        cls.head = git(cls.root, "rev-parse", "HEAD")
        # After the head, in the working tree only: a `see_also` must read the head's version.
        (cls.root / "app/orders.py").write_bytes(b"EDITED SINCE\n")

    def setUp(self):
        self.executor = ToolExecutor(self.root, self.head, self.base)

    def build(self, data, **kw):
        return ctx.build_context(("/x/context.json", data), CHANGED, self.executor, **kw)

    def refused(self, data) -> str:
        with self.assertRaises(ReviewError) as caught:
            self.build(data)
        return str(caught.exception)


class ReadingTheFile(ContextCase):
    def read(self, raw: bytes):
        path = Path(self._tmp.name) / "context.json"
        path.write_bytes(raw)
        return ctx.read_context_file(str(path))

    def test_the_object_in_the_file_is_returned_with_its_path(self):
        shown, data = self.read(b'{"description": "d"}')
        self.assertTrue(shown.endswith("context.json"))
        self.assertEqual(data, {"description": "d"})

    def test_a_file_that_cannot_be_used_is_refused_under_the_parameters_own_name(self):
        for raw, why in ((b"[1]", "must hold a JSON object (got list)"), (b"{", "is not valid JSON"), (b'"\xff"', "is not UTF-8 text")):
            with self.subTest(why=why), self.assertRaises(ReviewError) as caught:
                self.read(raw)
            self.assertIn(why, str(caught.exception))
            self.assertTrue(str(caught.exception).startswith("context_file "))
        with self.assertRaises(ReviewError) as caught:
            ctx.read_context_file(os.path.join(self._tmp.name, "absent.json"))
        self.assertIn("is not a file", str(caught.exception))


class WhatAContextHolds(ContextCase):
    def test_everything_given_is_kept(self):
        built = self.build({
            "description": "Fix the total", "issue": "Totals are one short",
            "changes": [{"file": "app/pricing.py", "language": "Python 2.7", "see_also": [{"file": "app/orders.py", "lines": [2, 3]}]}],
        })
        self.assertTrue(built.supplied)
        self.assertEqual((built.description, built.issue), ("Fix the total", "Totals are one short"))
        known = built.files["app/pricing.py"]
        self.assertEqual(known.language, "Python 2.7")
        self.assertEqual(known.related, "Related code (not part of this change), app/orders.py lines 2-3:\n    2 : two\n    3 : three\n")
        self.assertEqual(built.warnings, ())

    def test_every_key_is_optional(self):
        built = self.build({})
        self.assertTrue(built.supplied)
        self.assertEqual((built.description, built.issue, built.files), ("", "", {}))
        self.assertEqual(self.build({"changes": [{"file": "app/added.py"}]}).files["app/added.py"].language, "")

    def test_the_commit_messages_come_from_git_newest_first_with_or_without_a_file(self):
        without = ctx.build_context(None, CHANGED, self.executor)
        self.assertFalse(without.supplied)
        self.assertEqual([m for _, m in without.commits], ["Add a constant", "Add one to the total\n\nRounding was wrong."])
        self.assertEqual(without.commits[0][0], self.head[:12])
        self.assertEqual(self.build({}).commits, without.commits)

    def test_they_can_be_left_out(self):
        self.assertEqual(ctx.build_context(None, CHANGED, self.executor, with_commits=False).commits, ())

    def test_git_not_giving_them_is_a_warning_and_not_a_refusal(self):
        with mock.patch.object(self.executor, "commit_messages", side_effect=LookupFailed("git timed out")):
            built = ctx.build_context(None, CHANGED, self.executor)
        self.assertEqual(built.commits, ())
        self.assertIn("git timed out", built.warnings[0])

    def test_a_run_with_no_merge_base_has_no_commit_messages(self):
        self.assertEqual(ctx.build_context(None, CHANGED, ToolExecutor(self.root, self.head)).commits, ())


class TextsAreLimited(ContextCase):
    def test_a_long_description_and_issue_are_cut_with_a_warning_each(self):
        built = self.build({"description": "d" * 4001, "issue": "i" * 5000})
        self.assertEqual(built.description, "d" * 4000 + " ...[cut: 1 more characters]")
        self.assertIn("...[cut: 1000 more characters]", built.issue)
        self.assertEqual(len(built.warnings), 2)
        self.assertIn("the description in the context file is 4001 characters long", built.warnings[0])

    def test_text_at_the_limit_is_whole(self):
        built = self.build({"description": "d" * 4000})
        self.assertEqual((built.description, built.warnings), ("d" * 4000, ()))

    def test_commit_messages_are_cut_one_by_one_and_together(self):
        found = [(f"{n:040}", "m" * 1200) for n in range(5)]
        with mock.patch.object(self.executor, "commit_messages", return_value=(found, False)):
            built = ctx.build_context(None, CHANGED, self.executor)
        self.assertLess(len(built.commits), 5)
        self.assertLessEqual(sum(len(m) for _, m in built.commits), ctx.MAX_ALL_COMMITS_CHARS)
        self.assertIn("[cut: 200 more characters]", built.commits[0][1])
        self.assertIn(f"only the {len(built.commits)} newest commit message(s)", built.warnings[-1])
        # A message left out whole is not also reported as cut: only the kept ones are.
        cut = [w for w in built.warnings if "only the first 1000 are used" in w]
        self.assertEqual(len(cut), len(built.commits))

    def test_more_commits_than_are_read_is_said(self):
        with mock.patch.object(ctx, "MAX_COMMITS", 1):
            built = ctx.build_context(None, CHANGED, self.executor)
        self.assertEqual([m for _, m in built.commits], ["Add a constant"])
        self.assertIn("only the 1 newest", built.warnings[0])

    def test_long_related_code_is_cut_between_lines_with_a_warning(self):
        built = self.build({"changes": [{"file": "app/added.py", "see_also": [{"file": "app/long.txt", "lines": [1, 200]}]}]})
        related = built.files["app/added.py"].related
        self.assertLess(len(related), ctx.MAX_RELATED_CHARS + 100)
        self.assertTrue(related.splitlines()[-2].endswith("y" * 60))
        self.assertIn("[cut:", related.splitlines()[-1])
        self.assertIn("the related code for app/added.py", built.warnings[0])

    def test_a_context_file_cannot_make_the_server_write_more_related_code_than_it_keeps(self):
        # 50 entries of 200 numbered lines are 10,000 lines; only about 60 fit, so only about that many are ever written.
        entry = {"file": "app/long.txt", "lines": [1, 200]}
        with mock.patch.object(ctx, "clip_line", side_effect=lambda line: line) as clipped:
            built = self.build({"changes": [{"file": "app/added.py", "see_also": [entry] * 50}]})
        self.assertLess(clipped.call_count, 200)
        self.assertLess(len(built.files["app/added.py"].related), ctx.MAX_RELATED_CHARS + 100)
        self.assertIn("is more than 4000 characters long; only the first 4000 are used", built.warnings[0])

    def test_an_entry_after_the_limit_is_used_up_is_still_checked(self):
        good = {"file": "app/long.txt", "lines": [1, 200]}
        for bad, expected in (
            ({"file": "app/orders.py", "lines": [4, 5]}, "changes[0].see_also[30]: 'lines' ends past the end of the file"),
            ({"file": "app/none.py", "lines": [1, 1]}, "changes[0].see_also[30]: 'file' is not a file of the head commit"),
            ({"file": "app/orders.py", "lines": [3, 2]}, "changes[0].see_also[30]: 'lines' must be [first, last]"),
        ):
            with self.subTest(expected=expected):
                message = self.refused({"changes": [{"file": "app/added.py", "see_also": [good] * 30 + [bad]}]})
                self.assertIn(expected, message)
                self.assertIn("(1 problem)", message)

    def test_the_same_file_listed_again_is_not_read_again(self):
        entries = [{"file": "app/orders.py", "lines": [1, 1]}, {"file": "app/orders.py", "lines": [2, 2]}, {"file": "app/long.txt", "lines": [1, 1]}]
        with mock.patch.object(self.executor, "file_lines", wraps=self.executor.file_lines) as read:
            self.build({"changes": [{"file": "app/added.py", "see_also": entries}]})
        self.assertEqual([c.args[0] for c in read.call_args_list], ["app/orders.py", "app/long.txt"])

    def test_files_listed_alternately_are_each_read_once_once_the_limit_is_used_up(self):
        # The first entry uses up the room; the 100 after it are only checked, and must not read and split a file each time.
        entries = [{"file": "app/long.txt", "lines": [1, 200]}]
        entries += [{"file": "app/orders.py", "lines": [1, 1]}, {"file": "app/long.txt", "lines": [1, 1]}] * 50
        with mock.patch.object(self.executor, "file_lines", wraps=self.executor.file_lines) as read:
            self.build({"changes": [{"file": "app/added.py", "see_also": entries}]})
        self.assertEqual([c.args[0] for c in read.call_args_list], ["app/long.txt", "app/orders.py"])
        # ...and an entry after them is still checked, against the same answer.
        bad = {"file": "app/orders.py", "lines": [5, 5]}
        with mock.patch.object(self.executor, "file_lines", wraps=self.executor.file_lines) as read:
            message = self.refused({"changes": [{"file": "app/added.py", "see_also": entries + [bad]}]})
        self.assertEqual(len(read.call_args_list), 2)
        self.assertIn("changes[0].see_also[101]: 'lines' ends past the end of the file, which has 4 line(s)", message)

    def test_a_file_that_cannot_be_read_is_asked_for_once_however_often_it_is_listed(self):
        entries = [{"file": "app/blob.bin", "lines": [1, 1]}, {"file": "app/orders.py", "lines": [1, 1]}] * 5
        with mock.patch.object(self.executor, "file_lines", wraps=self.executor.file_lines) as read:
            message = self.refused({"changes": [{"file": "app/added.py", "see_also": entries}]})
        self.assertEqual([c.args[0] for c in read.call_args_list], ["app/blob.bin", "app/orders.py"])
        self.assertIn("(5 problem", message)

    def test_checking_many_distinct_files_does_not_leave_their_text_in_the_executor(self):
        entries = [{"file": f, "lines": [1, 1]} for f in ("app/orders.py", "app/long.txt", "app/wide.txt", "app/pricing.py")]
        built = self.build({"changes": [{"file": "app/added.py", "see_also": entries}]})
        self.assertIn("app/orders.py", built.files["app/added.py"].related)  # the check did read them
        self.assertEqual([v for v in self.executor._files.values() if v[0] is not None], [])
        # A failure is still kept, so a file that cannot be read is not asked for again.
        self.refused({"changes": [{"file": "app/added.py", "see_also": [{"file": "app/blob.bin", "lines": [1, 1]}]}]})
        self.assertEqual([v[0] for v in self.executor._files.values()], [None])

    def test_a_file_already_kept_by_another_reader_is_still_answered_from_what_is_kept(self):
        self.executor.file_lines("app/orders.py", "after")  # the default: kept
        with mock.patch.object(self.executor, "_git_limited", side_effect=AssertionError("git was asked again")):
            lines, why = self.executor.file_lines("app/orders.py", "after", keep=False)
        self.assertEqual((lines, why), (["one", "two", "three", "four"], None))

    def test_a_long_related_line_is_clipped_with_a_warning(self):
        built = self.build({"changes": [{"file": "app/added.py", "see_also": [{"file": "app/wide.txt", "lines": [1, 1]}]}]})
        self.assertIn("[line cut: 600 more characters]", built.files["app/added.py"].related)
        self.assertIn("long lines that were cut", built.warnings[0])


class WhatIsRefused(ContextCase):
    def see(self, **entry):
        return {"changes": [{"file": "app/added.py", "see_also": [entry]}]}

    def test_each_problem_by_itself(self):
        also = "changes[0].see_also[0]"
        cases = (
            ({"descripton": "x"}, "unknown key(s) 'descripton'"),
            ({"changes": [{"file": "app/added.py", "lang": "C"}]}, "changes[0]: unknown key(s) 'lang'"),
            (self.see(file="app/orders.py", lines=[1, 1], why="x"), f"{also}: unknown key(s) 'why'"),
            ({"description": 3}, "'description' must be a string (got int)"),
            ({"issue": None}, "'issue' must be a string (got NoneType)"),
            ({"changes": {}}, "'changes' must be a list (got dict)"),
            ({"changes": ["x"]}, "changes[0]: must be an object (got str)"),
            ({"changes": [{"language": "C"}]}, "changes[0]: missing 'file'"),
            ({"changes": [{"file": " "}]}, "changes[0]: 'file' must be a non-empty string"),
            ({"changes": [{"file": "app/orders.py"}]}, "changes[0]: 'file' is not a file this change touches"),
            ({"changes": [{"file": "app/added.py"}, {"file": "app/added.py"}]}, "changes[1]: 'file' was already listed"),
            ({"changes": [{"file": "app/added.py", "language": 3}]}, "changes[0]: 'language' must be a string"),
            ({"changes": [{"file": "app/added.py", "language": "C\nAFTER (new version)"}]}, "changes[0]: 'language' must be one line"),
            ({"changes": [{"file": "app/added.py", "language": "C\u2028x"}]}, "changes[0]: 'language' must be one line"),
            ({"changes": [{"file": "app/added.py", "language": "x" * 81}]}, "at most 80 characters"),
            ({"changes": [{"file": "app/added.py", "see_also": "x"}]}, "changes[0]: 'see_also' must be a list"),
            ({"changes": [{"file": "app/added.py", "see_also": ["x"]}]}, f"{also}: must be an object"),
            (self.see(lines=[1, 1]), f"{also}: missing 'file'"),
            (self.see(file="app/orders.py"), f"{also}: 'lines' must be [first, last]"),
            (self.see(file="app/orders.py", lines=[3, 2]), f"{also}: 'lines' must be [first, last]"),
            (self.see(file="app/orders.py", lines=[0, 2]), f"{also}: 'lines' must be [first, last]"),
            (self.see(file="app/orders.py", lines=[True, 2]), f"{also}: 'lines' must be [first, last]"),
            (self.see(file="app/orders.py", lines=[4, 5]), f"{also}: 'lines' ends past the end of the file, which has 4 line(s)"),
            (self.see(file="app/none.py", lines=[1, 1]), f"{also}: 'file' is not a file of the head commit of the review"),
            (self.see(file="../secret", lines=[1, 1]), f"{also}: 'file' is not a file of the head commit of the review"),
            (self.see(file="app/blob.bin", lines=[1, 1]), f"{also}: 'file' is in the head commit but cannot be read as text"),
        )
        for data, expected in cases:
            with self.subTest(expected=expected):
                message = self.refused(data)
                self.assertIn(expected, message)
                self.assertIn("(1 problem)", message)

    def test_every_problem_is_listed_at_once_and_no_value_is_repeated(self):
        message = self.refused({
            "extra": 1, "description": ["SECRET-1"],
            "changes": [{"file": "SECRET-2", "language": "SECRET-3\n", "see_also": [{"file": "SECRET-4", "lines": [1, 2]}]}, {"language": "C\nSECRET-5"}],
        })
        self.assertIn("context_file '/x/context.json' is not usable (6 problems):", message)
        self.assertNotIn("SECRET", message)

    def test_git_not_answering_is_not_reported_as_a_missing_file(self):
        with mock.patch.object(self.executor, "tracked_paths", side_effect=LookupFailed("git timed out")):
            message = self.refused(self.see(file="app/orders.py", lines=[1, 1]))
        self.assertIn("could not be checked: git timed out", message)
        self.assertNotIn("not a file of the head commit", message)

    def test_a_tracked_file_that_cannot_be_read_is_not_called_missing_and_a_later_git_failure_is_not_either(self):
        entry = self.see(file="app/orders.py", lines=[1, 1])
        with mock.patch.object(self.executor, "file_lines", return_value=(None, "git could not read 'app/orders.py' (SECRET)")):
            message = self.refused(entry)
            self.assertIn("is in the head commit but cannot be read as text: it may be binary, larger than 2000000 bytes", message)
            self.assertNotIn("SECRET", message)
            with mock.patch.object(self.executor, "tracked_paths", side_effect=[frozenset(CHANGED), LookupFailed("git timed out")]):
                message = self.refused(entry)
        self.assertIn("'file' could not be checked: git timed out", message)
        self.assertNotIn("not a file of the head commit", message)


class TheShapeAlone(unittest.TestCase):
    """What can be checked with no change to check against, for a caller that only hands the file on."""

    def test_every_key_and_value_a_context_file_has_passes(self):
        ctx.check_shape("about.json", {"description": "d", "issue": "i", "changes": [
            {"file": "a", "language": "text", "see_also": [{"file": "b", "lines": [1, 2]}]}]})
        ctx.check_shape("about.json", {})

    def test_what_a_context_file_does_not_have_is_reported_together(self):
        with self.assertRaises(ReviewError) as raised:
            ctx.check_shape("about.json", {"other": 1, "issue": 2, "changes": [
                "text", {"id": "c1", "see_also": [3, {"lines": "all"}]}, {"see_also": {}}]})
        said = str(raised.exception)
        for part in ("the top level", "issue", "changes[0]", "changes[1]", "changes[1].see_also[0]", "changes[1].see_also[1].lines",
                     "changes[2].see_also"):
            with self.subTest(part=part):
                self.assertIn(part, said)


class CommitMessagesFromGit(unittest.TestCase):
    def test_merges_and_commits_outside_the_range_are_left_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            build_repo_with(root, {"a.txt": "a\n"})
            trunk = git(root, "rev-parse", "--abbrev-ref", "HEAD")
            git(root, "checkout", "-q", "-b", "feature")
            git(root, "commit", "-q", "--allow-empty", "-m", "café: mine")
            git(root, "checkout", "-q", trunk)
            git(root, "commit", "-q", "--allow-empty", "-m", "theirs")
            git(root, "checkout", "-q", "feature")
            git(root, "merge", "-q", "--no-ff", "-m", "a merge", trunk)
            # Settings of the user's that would change what git prints.
            git(root, "config", "i18n.logOutputEncoding", "ISO-8859-1")
            git(root, "config", "log.showSignature", "true")
            base, head = git(root, "merge-base", trunk, "feature"), git(root, "rev-parse", "HEAD")
            found, more = ToolExecutor(root, head, base).commit_messages(20)
        self.assertEqual(([m for _, m in found], more), (["café: mine"], False))

    def test_a_run_with_no_base_is_a_failed_lookup_and_it_is_not_a_tool_a_model_can_call(self):
        executor = ToolExecutor(".", "HEAD")
        with self.assertRaises(LookupFailed):
            executor.commit_messages(5)
        self.assertIn("unknown tool", executor.run("commit_messages", {}).text)


if __name__ == "__main__":
    unittest.main()
