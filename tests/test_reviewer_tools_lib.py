#!/usr/bin/env python3
"""Tests for libs/reviewer_tools_lib.py: the tool executor and its two repo tools, `read_file` and `grep`.

Stdlib-only (unittest), no network. The tools run against a real throwaway git repository built by
`tests/reviewer_repo_fixture.py`; nothing here needs LM Studio.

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

import reviewer_tools_lib as tools  # noqa: E402
from reasoning_reviewer_lib import ReviewError  # noqa: E402
from reviewer_repo_fixture import build_repo, build_repo_with, git  # noqa: E402
from runway_defaults import (  # noqa: E402
    REVIEWER_COMPARE as COMPARE,
    REVIEWER_FIND_MENTIONS as MENTIONS,
    REVIEWER_GREP as GREP,
    REVIEWER_HISTORY as HISTORY,
    REVIEWER_LIST_CHANGES as CHANGES,
    REVIEWER_READ_FILE as READ,
)


class RepoCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name) / "repo"
        cls.head = build_repo(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.ex = tools.ToolExecutor(self.root, self.head)


class TheExecutorNeverRaises(RepoCase):
    """Every failure comes back as `ToolResult(error=True)` text."""

    def assert_error(self, result, *needles):
        self.assertIsInstance(result, tools.ToolResult)
        self.assertTrue(result.error, result.text)
        for needle in needles:
            self.assertIn(needle, result.text)

    def test_an_unknown_tool_is_an_error_naming_the_real_ones(self):
        self.assert_error(self.ex.run("rm_rf", {}), "unknown tool", READ, GREP)

    def test_a_tool_name_that_is_not_a_string_is_an_error(self):
        self.assert_error(self.ex.run(None, {}), "unknown tool")
        self.assert_error(self.ex.run([READ], {}), "unknown tool")

    def test_arguments_that_are_not_an_object_are_an_error(self):
        self.assert_error(self.ex.run(READ, "app/orders.py"), "must be an object")

    def test_a_missing_argument_is_an_error(self):
        self.assert_error(self.ex.run(READ, {}), "needs a 'path'")
        self.assert_error(self.ex.run(GREP, {}), "non-empty 'pattern'")

    def test_an_argument_the_tool_does_not_take_is_an_error(self):
        self.assert_error(self.ex.run(READ, {"path": "app/orders.py", "mode": "w"}), "does not take", "mode")

    def test_a_path_outside_the_repo_is_an_error(self):
        self.assert_error(self.ex.run(READ, {"path": "../outside.txt"}), "outside the repository")
        self.assert_error(self.ex.run(READ, {"path": "app/../../outside.txt"}), "outside the repository")
        self.assert_error(self.ex.run(READ, {"path": "/etc/passwd"}), "outside the repository")
        self.assert_error(self.ex.run(READ, {"path": "C:\\Windows\\win.ini"}), "outside the repository")

    def test_an_untracked_path_is_an_error(self):
        self.assert_error(self.ex.run(READ, {"path": "app/scratch.py"}), "not a tracked file")
        self.assert_error(self.ex.run(READ, {"path": ".env"}), "not a tracked file")

    def test_nothing_under_dot_git_is_readable(self):
        self.assert_error(self.ex.run(READ, {"path": ".git/config"}), "not a tracked file")

    def test_a_file_that_is_staged_but_missing_at_the_head_is_an_error_of_its_own(self):
        self.assert_error(self.ex.run(READ, {"path": "late.py"}), "not in the commit under review")

    def test_a_directory_is_an_error(self):
        self.assert_error(self.ex.run(READ, {"path": "app"}), "directory")

    def test_a_bad_regex_is_an_error_not_an_exception(self):
        self.assert_error(self.ex.run(GREP, {"pattern": "(unclosed"}), "grep failed")

    def test_a_glob_that_would_smuggle_git_pathspec_syntax_is_refused(self):
        self.assert_error(self.ex.run(GREP, {"pattern": "def", "path_glob": ":(top)../*"}), "path_glob")
        self.assert_error(self.ex.run(GREP, {"pattern": "def", "path_glob": "../*"}), "path_glob")

    def test_a_head_that_git_would_read_as_an_option_is_refused_up_front(self):
        for bad in ("--output=x", "", "a b", "a\0b"):
            with self.assertRaises(ReviewError):
                tools.ToolExecutor(self.root, bad)

    def test_a_repo_that_is_not_a_git_repository_gives_errors_not_exceptions(self):
        with tempfile.TemporaryDirectory() as empty:
            ex = tools.ToolExecutor(empty, "HEAD")
            # git failing is 'could not be checked', not 'not a tracked file': nothing is known about the file.
            self.assert_error(ex.run(READ, {"path": "x.py"}), "could not be checked")
            self.assert_error(ex.run(GREP, {"pattern": "x"}), "grep failed")


class OnlyTheHeadsTrackedFilesAreVisible(RepoCase):
    def test_read_file_returns_the_head_version_not_the_working_tree(self):
        # The fixture edited pricing.py in the working tree after the commit; the head still has `return total`.
        text = self.ex.run(READ, {"path": "app/pricing.py"}).text
        self.assertIn("return total\n", text + "\n")
        self.assertNotIn("1000", text)

    def test_a_dot_slash_prefix_is_accepted(self):
        self.assertFalse(self.ex.run(READ, {"path": "./app/orders.py"}).error)

    def test_read_file_numbers_lines_and_honours_a_range(self):
        result = self.ex.run(READ, {"path": "app/pricing.py", "start_line": 2, "end_line": 3})
        self.assertFalse(result.error)
        lines = result.text.split("\n")
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].lstrip().startswith("2 "))
        self.assertIn("total = 0", lines[0])
        self.assertIn("for item in items:", lines[1])

    def test_read_file_start_past_the_end_is_an_error(self):
        result = self.ex.run(READ, {"path": "app/orders.py", "start_line": 500})
        self.assertTrue(result.error)
        self.assertIn("past the end", result.text)

    def test_read_file_rejects_a_bad_line_number(self):
        for bad in (0, -1, True, "3", 2.5):
            self.assertTrue(self.ex.run(READ, {"path": "app/orders.py", "start_line": bad}).error, bad)

    def test_a_long_file_is_cut_with_a_note_saying_how_to_continue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_repo(root)
            (root / "big.txt").write_text("\n".join(f"line {i}" for i in range(1, 1001)) + "\n", encoding="utf-8")
            git(root, "add", "big.txt")
            git(root, "commit", "-q", "-m", "big")
            ex = tools.ToolExecutor(root, git(root, "rev-parse", "HEAD"))
            result = ex.run(READ, {"path": "big.txt"})
            self.assertFalse(result.error)
            self.assertTrue(result.truncated)
            self.assertIn("start_line", result.text)
            self.assertLessEqual(len(result.text), tools.MAX_TOOL_RESULT_CHARS + 200)

    def test_grep_finds_matches_with_paths_and_line_numbers(self):
        result = self.ex.run(GREP, {"pattern": "def total_price"})
        self.assertFalse(result.error)
        self.assertIn("app/pricing.py:1:def total_price(items):", result.text)

    def test_a_bare_star_as_path_glob_searches_every_folder(self):
        everywhere = self.ex.run(GREP, {"pattern": "total_price"})
        self.assertIn("app/", everywhere.text)
        self.assertEqual(self.ex.run(GREP, {"pattern": "total_price", "path_glob": "*"}), everywhere)

    def test_grep_honours_a_path_glob(self):
        result = self.ex.run(GREP, {"pattern": "total_price", "path_glob": "app/*.py"})
        self.assertIn("app/pricing.py", result.text)
        self.assertNotIn("tests/test_pricing.py", result.text)

    def test_a_path_glob_that_matches_no_file_is_not_reported_as_absent_text(self):
        wrong = self.ex.run(GREP, {"pattern": "total_price", "path_glob": "nowhere/*.py"})
        self.assertFalse(wrong.error)
        self.assertIn("no file with text matches path_glob 'nowhere/*.py'", wrong.text)
        self.assertNotIn("no matches", wrong.text)
        self.assertEqual(self.ex.run(GREP, {"pattern": "zzz_not_anywhere", "path_glob": "app/*.py"}).text, "no matches")

    def test_grep_never_sees_an_untracked_file(self):
        self.assertEqual(self.ex.run(GREP, {"pattern": "scratch_only"}).text, "no matches")
        self.assertEqual(self.ex.run(GREP, {"pattern": "hunter2"}).text, "no matches")

    def test_grep_never_sees_a_staged_but_uncommitted_file(self):
        self.assertEqual(self.ex.run(GREP, {"pattern": "late_function"}).text, "no matches")

    def test_grep_with_no_match_is_a_normal_result_not_an_error(self):
        result = self.ex.run(GREP, {"pattern": "zzz_not_anywhere"})
        self.assertFalse(result.error)
        self.assertEqual(result.text, "no matches")

    def test_grep_is_capped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_repo(root)
            (root / "many.txt").write_text("\n".join(f"hit {i}" for i in range(500)) + "\n", encoding="utf-8")
            git(root, "add", "many.txt")
            git(root, "commit", "-q", "-m", "many")
            result = tools.ToolExecutor(root, git(root, "rev-parse", "HEAD")).run(GREP, {"pattern": "^hit"})
            self.assertTrue(result.truncated)
            self.assertLessEqual(result.text.count("\n") + 1, tools.GREP_MAX_LINES + 1)


class TheCodeAsItWasBeforeTheChange(unittest.TestCase):
    """`version: before` reads the merge base of the change, `after` (the default) the head."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name) / "repo"
        cls.base = build_repo_with(cls.root, {
            "app/pricing.py": "def total(items):\n    return sum(items)\n",
            "app/legacy.py": "def legacy_total(items):\n    return 0\n",
            "app/keep.py": "KEEP = 1\n",
        })
        (cls.root / "app" / "pricing.py").write_bytes(b"def total(items):\n    return sum(items) + 1\n")
        (cls.root / "app" / "legacy.py").unlink()
        (cls.root / "app" / "added.py").write_bytes(b"def added_total():\n    return 2\n")
        git(cls.root, "add", "-A")
        git(cls.root, "commit", "-q", "-m", "the change")
        cls.head = git(cls.root, "rev-parse", "HEAD")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.ex = tools.ToolExecutor(self.root, self.head, self.base)

    def test_before_reads_the_file_as_it_was_and_says_which_version_it_is(self):
        result = self.ex.run(READ, {"path": "app/pricing.py", "version": "before"})
        self.assertFalse(result.error, result.text)
        self.assertTrue(result.text.startswith("[version: before"), result.text)
        self.assertIn(self.base[:12], result.text.splitlines()[0])
        self.assertIn("    2       return sum(items)", result.text)
        self.assertNotIn("+ 1", result.text)

    def test_after_and_no_version_read_the_head_and_a_call_without_version_is_unchanged(self):
        plain = self.ex.run(READ, {"path": "app/pricing.py"})
        after = self.ex.run(READ, {"path": "app/pricing.py", "version": "after"})
        self.assertFalse(plain.text.startswith("["), plain.text)
        self.assertIn("return sum(items) + 1", plain.text)
        self.assertTrue(after.text.startswith("[version: after"), after.text)
        self.assertEqual(after.text.split("\n", 1)[1], plain.text)

    def test_a_file_the_change_deleted_is_readable_before_and_not_after(self):
        before = self.ex.run(READ, {"path": "app/legacy.py", "version": "before"})
        self.assertFalse(before.error, before.text)
        self.assertIn("def legacy_total(items):", before.text)
        self.assertTrue(self.ex.run(READ, {"path": "app/legacy.py"}).error)
        self.assertTrue(self.ex.run(READ, {"path": "app/legacy.py", "version": "after"}).error)

    def test_a_file_the_change_added_does_not_exist_before(self):
        result = self.ex.run(READ, {"path": "app/added.py", "version": "before"})
        self.assertTrue(result.error)
        self.assertIn("not a file of the version before the change", result.text)
        self.assertFalse(self.ex.run(READ, {"path": "app/added.py"}).error)

    def test_both_versions_of_one_path_are_cached_apart(self):
        for _ in range(2):
            self.assertIn("sum(items) + 1", self.ex.run(READ, {"path": "app/pricing.py"}).text)
            self.assertNotIn("sum(items) + 1", self.ex.run(READ, {"path": "app/pricing.py", "version": "before"}).text)

    def test_grep_before_finds_what_the_change_removed_and_labels_the_answer(self):
        before = self.ex.run(GREP, {"pattern": "legacy_total", "version": "before"})
        self.assertFalse(before.error, before.text)
        self.assertTrue(before.text.startswith("[version: before"), before.text)
        self.assertIn("app/legacy.py:1:def legacy_total(items):", before.text)
        self.assertEqual(self.ex.run(GREP, {"pattern": "legacy_total"}).text, "no matches")
        self.assertIn("app/added.py:1:def added_total", self.ex.run(GREP, {"pattern": "added_total"}).text)
        self.assertTrue(self.ex.run(GREP, {"pattern": "added_total", "version": "before"}).text.endswith("no matches"))

    def test_a_version_that_is_not_before_or_after_is_an_error_naming_the_two(self):
        for bad in ("old", "", None, 1, ["before"], {"v": "before"}):
            with self.subTest(bad=bad):
                for name, args in ((READ, {"path": "app/keep.py"}), (GREP, {"pattern": "KEEP"})):
                    result = self.ex.run(name, {**args, "version": bad})
                    self.assertTrue(result.error)
                    self.assertIn("'before'", result.text)
                    self.assertIn("'after'", result.text)

    def test_without_a_version_before_the_change_only_after_can_be_read(self):
        ex = tools.ToolExecutor(self.root, self.head)
        for name, args in ((READ, {"path": "app/keep.py"}), (GREP, {"pattern": "KEEP"})):
            before = ex.run(name, {**args, "version": "before"})
            self.assertTrue(before.error)
            self.assertIn("no version before the change", before.text)
            self.assertFalse(ex.run(name, {**args, "version": "after"}).error)
            self.assertFalse(ex.run(name, args).error)

    def test_a_base_that_git_would_read_as_an_option_is_refused_up_front(self):
        for bad in ("--output=x", "", "a b", "a\0b"):
            with self.assertRaises(ReviewError):
                tools.ToolExecutor(self.root, self.head, bad)

    def test_a_result_with_the_version_line_still_fits_the_result_limit(self):
        # Eighty numbered lines of exactly 99 characters come to 7,999 characters, one under the limit: without the version line a
        # result is whole, and with it (72 characters) the stamp must be paid for by cutting, or the result goes over the limit.
        text = "".join("x" * 91 + "\n" for _ in range(80))
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "r"
            first = build_repo_with(repo, {"big.txt": text})
            ex = tools.ToolExecutor(repo, first, first)
            plain = ex.run(READ, {"path": "big.txt"})
            self.assertFalse(plain.truncated)
            self.assertEqual(len(plain.text), 7999)
            for version in ("before", "after"):
                with self.subTest(version=version):
                    result = ex.run(READ, {"path": "big.txt", "version": version})
                    self.assertTrue(result.truncated)
                    self.assertLessEqual(len(result.text.split("\n[cut:")[0]), tools.MAX_TOOL_RESULT_CHARS)

    def test_grep_with_a_version_line_still_fits_the_result_limit(self):
        # Fifty matches of 148 characters each come to 7,990 characters: whole without the version line, over the limit with it.
        text = "".join("match" + "x" * 143 + "\n" for _ in range(50))
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "r"
            first = build_repo_with(repo, {"big.txt": text})
            ex = tools.ToolExecutor(repo, first, first)
            plain = ex.run(GREP, {"pattern": "match"})
            self.assertFalse(plain.truncated)
            self.assertEqual(len(plain.text), 7990)
            result = ex.run(GREP, {"pattern": "match", "version": "before"})
            self.assertTrue(result.truncated)
            self.assertLessEqual(len(result.text.split("\n[cut:")[0]), tools.MAX_TOOL_RESULT_CHARS)


class RegexSyntax(unittest.TestCase):
    """The shorthands must mean the same on every platform, and a pattern that would not be read as meant must be an error:
    `git grep -E` said "no matches" for `\\b` on macOS, which tells a verifier the symbol is not there."""

    FILE = "def total_price(items):\n    count = 1234\n    kinds = List<int>\n    path = a\\sb\n"
    # git's own words, from a build without PCRE2.
    NO_PCRE = b"fatal: cannot use Perl-compatible regexes when not compiled with USE_LIBPCRE\n"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.ex = tools.ToolExecutor(root, build_repo_with(root, {"m.py": self.FILE}))

    def without_pcre(self):
        """Makes the executor's git refuse `-P` as a build without PCRE2 does; returns the modes it was asked to run.
        Such a build still runs a pattern with no regex character, as plain text (`compile_regexp` in git's grep.c)."""
        modes: list = []
        real = self.ex._git_limited

        def fake(args, max_bytes):
            if args[0] == "grep":
                modes.append("-P" if "-P" in args else "-E")
                if "-P" in args and set("$()*+.?[\\^{|") & set(args[args.index("-e") + 1]):
                    return tools._Limited(128, b"", self.NO_PCRE, False)
            return real(args, max_bytes)

        self.ex._git_limited = fake
        return modes

    def assert_line(self, pattern, number):
        result = self.ex.run(GREP, {"pattern": pattern})
        self.assertFalse(result.error, f"{pattern!r}: {result.text}")
        self.assertIn(f"m.py:{number}:", result.text, pattern)

    def assert_refused(self, pattern, *needles):
        result = self.ex.run(GREP, {"pattern": pattern})
        self.assertTrue(result.error, f"{pattern!r}: {result.text}")
        self.assertNotEqual(result.text, "no matches")
        for needle in needles:
            self.assertIn(needle, result.text)

    def test_each_shorthand_matches_a_known_line(self):
        for pattern, number in ((r"\bdef total_price\b", 1), (r"def\stotal_price", 1), (r"def \w+\(", 1), (r"= \d{4}", 2)):
            self.assert_line(pattern, number)

    def test_extended_regular_expression_forms_still_match(self):
        for pattern, number in (
            ("def (other|total_price)", 1),
            (r"total_price\(items\)", 1),
            ("def[[:space:]]+total", 1),
            ("count = [0-9]{4}", 2),
            (r"a\\sb", 4),
            ("List<int>", 3),
        ):
            self.assert_line(pattern, number)

    def test_a_shorthand_that_matches_nothing_is_still_no_matches(self):
        result = self.ex.run(GREP, {"pattern": r"\bzzz_not_anywhere\b"})
        self.assertFalse(result.error, result.text)
        self.assertEqual(result.text, "no matches")

    def test_posix_word_boundaries_in_angle_brackets_are_refused_not_read_as_characters(self):
        for pattern in (r"\<total_price", r"total_price\>"):
            self.assert_refused(pattern, r"use \b")

    def test_a_backspace_from_a_single_backslash_in_json_is_refused(self):
        pattern = json.loads('{"pattern": "\\btotal_price"}')["pattern"]
        self.assertEqual(pattern[0], "\b")
        self.assert_refused(pattern, "backspace", "two backslashes")

    def test_a_repeat_with_no_lower_bound_is_refused(self):
        for pattern in ("= 1{,3}", "= 1{ , 3 }"):
            self.assert_refused(pattern, "{0,n}")
        self.assert_line("count = [0-9]{0,4}", 2)

    def test_a_brace_and_comma_that_are_not_a_repeat_are_searched_for(self):
        for pattern in ("count[ {,]", r"zzz\{,3}"):
            result = self.ex.run(GREP, {"pattern": pattern})
            self.assertFalse(result.error, f"{pattern!r}: {result.text}")

    # Each line holds the text a model would be looking for with the pattern it got wrong.
    ANCHORS = "a $in b\ny = x^2\necho ${HOME} $(PWD) $name $5 a.$b\ntotal cost\ndef f(x):\ntotal price\n"

    def anchors_executor(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        return tools.ToolExecutor(root, build_repo_with(root, {"a.txt": self.ANCHORS}))

    def assert_anchor_refused(self, patterns, needle):
        self.ex = self.anchors_executor()
        for pattern in patterns:
            self.assert_refused(pattern, needle, "can never match")
            self.assertEqual(self.ex.run(GREP, {"pattern": pattern}).refused_for, "arguments", pattern)

    def test_an_end_of_line_with_something_after_it_is_refused(self):
        self.assert_anchor_refused(
            (
                "'$in':", "$in", "a $in", "$$in", "$in?", "$in|zzz", "zzz|$in", "(?:$in)", "$ b", r"$\.b", r"$\{HOME\}",
                "$5", "$}", "$]", "${HOME}", "${name}", "$(PWD)", r"$\w+", r"$\d", "$[a-z]+", "$[$]", "$.", "$.+",
                # What cannot be judged elsewhere in the pattern does not hide it.
                "$in(?!x)", "(?!x)$in", "(?!(x)y)$in", r"$in\Qfoo\E", r"\Qfoo\E$in", r"$name(?!\w)", r"(?<![\w])$name",
                "$in(?#c)", "$(?#c)in", "$in(?x)", "(*nla:x)$in", "(*negative_lookbehind:x)$in",
            ),
            r"write \$",
        )

    def test_a_start_of_line_with_text_before_it_is_refused(self):
        self.assert_anchor_refused(
            ("x^2", "a ^b", r"\.^b", "a|x^2", "(x^2)", "[$]x^2", "x^2(?<!y)", "(?!y)x^2", "x(?#c)^2", r"x^2\Qy"), r"write \^"
        )

    def test_an_anchor_that_can_match_is_searched_as_before(self):
        ex = self.anchors_executor()
        for pattern, number in (
            (r"\$in", 1), ("[$]in", 1), ("'?[$]in", 1), (r"x\^2", 2), (r"\$\{HOME\}", 3), (r"\$\(PWD\)", 3),
            ("cost$", 4), ("cost$|zzz", 4), ("(cost$)", 4), ("(?:cost)$", 4), ("cost$$", 4),
            ("^def", 5), ("zzz|^def", 5), ("(^def)", 5), ("(?:^def)", 5), ("(?i)^DEF", 5), ("(?i:^DEF)", 5),
            ("(?<word>^def)", 5), ("(*atomic:^def)", 5), ("z*^def", 5), ("[^x]ef", 5), ("[^]x]ef", 5),
            ("[[:alpha:]^]ef", 5), (r"\b^def", 5),
            # What follows the `$` may be nothing.
            ("cost$x?", 4), ("cost$z*", 4), (r"cost$\s*", 4), ("cost$[a-z]*", 4), ("cost$.{0,2}", 4), ("cost$(x)?", 4),
            ("cost$(?=)", 4), (r"cost$\b", 4),
            # A group that must not match.
            ("(?!a^)total cost", 4), ("total(?!$x) cost", 4), ("(?<!a^)total cost", 4), ("(*nla:a^)total cost", 4),
            # Layout that changes what is next to what.
            ("(?x) cost$ # the end", 4), ("cost$(?#x$y)", 4), (r"\Q$in\E", 1), (r"\Qcost\E$", 4), (r"cost$\Q\E", 4),
            ("total(?!(x)$y) cost", 4),
        ):
            result = ex.run(GREP, {"pattern": pattern})
            self.assertFalse(result.error, f"{pattern!r}: {result.text}")
            self.assertIn(f"a.txt:{number}:", result.text, pattern)

    def line_end_executor(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        content = "total cost\ncost $5 more\n\nend }\n"
        # `-text`: a git set to convert line endings would otherwise commit both files with LF.
        files = {".gitattributes": "* -text\n", "crlf.txt": content.replace("\n", "\r\n"), "lf.txt": content}
        return tools.ToolExecutor(root, build_repo_with(root, files))

    def assert_end_of_line_matches_both_endings(self):
        for pattern, number in (
            ("cost$", 1), ("^total cost$", 1), ("cost$|zzz", 1), ("(cost)$", 1), ("co[s]t$", 1), ("^$", 3), (r"\}$", 4),
            ("cost [$]5", 2), (r"cost \$5", 2),
        ):
            result = self.ex.run(GREP, {"pattern": pattern})
            self.assertFalse(result.error, f"{pattern!r}: {result.text}")
            for name in ("crlf.txt", "lf.txt"):
                self.assertIn(f"{name}:{number}:", result.text, pattern)

    def test_an_end_of_line_matches_in_a_file_with_either_ending(self):
        self.ex = self.line_end_executor()
        # The files really are stored differently: git did not convert the CRLF one.
        self.assertIn("\r", self.ex.run(READ, {"path": "crlf.txt"}).text)
        self.assert_end_of_line_matches_both_endings()

    def test_an_end_of_line_matches_in_a_file_with_either_ending_without_pcre(self):
        self.ex = self.line_end_executor()
        modes = self.without_pcre()
        self.assert_end_of_line_matches_both_endings()
        self.assertIn("-E", modes)

    def test_without_pcre_a_plain_word_is_found_before_and_after_the_switch(self):
        self.ex = self.line_end_executor()
        modes = self.without_pcre()
        self.assertIn("lf.txt:1:", self.ex.run(GREP, {"pattern": "total"}).text)
        self.assertEqual(modes, ["-P"])
        self.assertIn("lf.txt:1:", self.ex.run(GREP, {"pattern": "cost$"}).text)
        self.assertIn("lf.txt:1:", self.ex.run(GREP, {"pattern": "total"}).text)
        # The search, the probe and the -E search for `cost$`, then -E straight away.
        self.assertEqual(modes, ["-P", "-P", "-P", "-E", "-E"])

    def test_a_pattern_with_no_end_of_line_crosses_a_lone_carriage_return(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        files = {".gitattributes": "* -text\n", "m.txt": "aa\rbb\n"}
        ex = tools.ToolExecutor(root, build_repo_with(root, files))
        self.assertIn("m.txt:1:", ex.run(GREP, {"pattern": "aa.bb"}).text)

    def test_an_end_of_line_pattern_crosses_a_lone_carriage_return(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        files = {".gitattributes": "* -text\n", "m.txt": "key a\rb end\r\nkey end\n"}
        ex = tools.ToolExecutor(root, build_repo_with(root, files))
        for pattern, numbers in (
            ("^key.*end$", (1, 2)), ("a.b end$", (1,)), ("(?<=end$)", (1, 2)), ("(?:end$|zzz)", (1, 2)), ("[d]$", (1, 2)),
            (r"end\Q\E$", (1, 2)), ("(?x) end $ # the $ end", (1, 2)),
        ):
            result = ex.run(GREP, {"pattern": pattern})
            self.assertFalse(result.error, f"{pattern!r}: {result.text}")
            for number in numbers:
                self.assertIn(f"m.txt:{number}:", result.text, pattern)
        # A repeat mark on a `$` is left for git to refuse, as it does a `$` with no rewrite.
        self.assertTrue(ex.run(GREP, {"pattern": "$?end"}).error)

    def test_a_dollar_that_is_text_does_not_change_what_ends_a_line(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        files = {".gitattributes": "* -text\n", "m.txt": "price $\r\nplain $x\r\nmid $\rtail\n"}
        ex = tools.ToolExecutor(root, build_repo_with(root, files))
        # `.` takes the `\r` after the `$`, as it does with no `$` in the pattern.
        for pattern, numbers in (("[$].", (1, 2, 3)), (r"\$.", (1, 2, 3)), (r"\Q$\E.", (1, 2, 3)), (r"(?#$)\x24.", (1, 2, 3)), (r"\$.*tail", (3,))):
            result = ex.run(GREP, {"pattern": pattern})
            for number in numbers:
                self.assertIn(f"m.txt:{number}:", result.text, pattern)

    def test_a_pattern_that_does_not_compile_is_reported_as_it_was_sent(self):
        for pcre in (True, False):
            self.ex._pcre = pcre
            for pattern in ("(unclosed", "(cost$"):
                result = self.ex.run(GREP, {"pattern": pattern})
                self.assertTrue(result.error, pattern)
                self.assertIn(f"'{pattern}': ", result.text)

    def test_a_bad_pattern_holding_gits_build_flag_does_not_switch_pcre_off(self):
        # git repeats a pattern that does not compile in its error, so the words are there on a git that has PCRE2.
        self.assert_refused("(USE_LIBPCRE", "grep failed")
        self.assert_line(r"\bcount\b", 2)

    def test_without_pcre_a_plain_pattern_still_matches_and_pcre_is_not_tried_again(self):
        modes = self.without_pcre()
        self.assert_line("def (other|total_price)", 1)
        self.assert_line("def[[:space:]]+total", 1)
        # The first -P is the search, the second the check with a fixed pattern.
        self.assertEqual(modes, ["-P", "-P", "-E", "-E"])

    def test_without_pcre_a_shorthand_is_refused_by_name_and_never_run(self):
        modes = self.without_pcre()
        for shorthand in (r"\b", r"\B", r"\w", r"\W", r"\s", r"\S", r"\d", r"\D", r"\t", r"\1", r"\`", r"\'"):
            self.assert_refused(f"total{shorthand}price", "without PCRE", shorthand)
        self.assertNotIn("-E", modes)
        self.assertEqual(self.ex.run(GREP, {"pattern": r"\btotal"}).refused_for, "arguments")  # nothing was searched

    def test_without_pcre_an_escaped_backslash_or_punctuation_is_not_a_shorthand(self):
        self.without_pcre()
        self.assert_line(r"a\\sb", 4)
        self.assert_line(r"total_price\(items\)", 1)

    def test_another_pcre_error_is_reported_and_does_not_switch_modes(self):
        modes: list = []
        real = self.ex._git_limited

        def spy(args, max_bytes):
            modes.extend(a for a in args if a in ("-P", "-E"))
            return real(args, max_bytes)

        self.ex._git_limited = spy
        self.assert_refused("(unclosed", "grep failed")
        self.assert_line(r"\bcount\b", 2)
        self.assertEqual(modes, ["-P", "-P"])


class FoundByTheReview(unittest.TestCase):
    """Defects the pre-PR review found, each pinned by the input that showed it."""

    def executor(self, files):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        head = build_repo_with(root, files)
        return tools.ToolExecutor(root, head)

    def test_a_non_ascii_path_is_found_and_not_shown_quoted(self):
        # Without core.quotePath=false git prints `"\303\274.py"`, so the file was silently missed.
        ex = self.executor({"ü.py": "def helper(x):\n    return x\n", "caller.py": "helper(1)\n"})
        self.assertIn("ü.py:1:", ex.run(GREP, {"pattern": "def helper"}).text)
        self.assertNotIn('"\\303', ex.run(GREP, {"pattern": "def helper"}).text)
        self.assertIn("return x", ex.run(READ, {"path": "ü.py"}).text)

    def test_an_empty_file_reads_as_empty_not_as_an_error(self):
        ex = self.executor({"e.py": "", "x.py": "a = 1\n"})
        result = ex.run(READ, {"path": "e.py"})
        self.assertFalse(result.error)
        self.assertIn("empty", result.text)

    def test_the_repository_root_is_a_directory_not_a_staged_file(self):
        ex = self.executor({"x.py": "a = 1\n"})
        for path in (".", "./"):
            result = ex.run(READ, {"path": path})
            self.assertTrue(result.error)
            self.assertIn("repository root", result.text)
            self.assertNotIn("added or removed", result.text)

    def test_grep_stops_reading_git_output_at_its_limit_and_says_so(self):
        ex = self.executor({"many.txt": "\n".join(f"hit {i} " + "x" * 80 for i in range(5000)) + "\n"})
        with mock.patch.object(tools, "MAX_GREP_OUTPUT_BYTES", 2000):
            result = ex.run(GREP, {"pattern": "^hit"})
        self.assertFalse(result.error)
        self.assertTrue(result.truncated)
        self.assertIn("at least", result.text)
        self.assertLessEqual(result.text.count("\n") + 1, tools.GREP_MAX_LINES + 1)

    def test_a_stopped_git_command_does_not_leave_a_wrong_exit_code(self):
        ex = self.executor({"many.txt": "\n".join("hit" for _ in range(3000)) + "\n"})
        done = ex._git_limited(["grep", "-n", "-e", "hit", ex.head, "--"], 100)
        assert done is not None
        self.assertTrue(done.over)
        self.assertEqual(done.returncode, 0)
        self.assertLessEqual(len(done.stdout), 100)
        self.assertFalse(done.stdout.endswith(b"\n"))
        self.assertEqual(ex.run(GREP, {"pattern": "zzz"}).text, "no matches")  # the executor still works afterwards


class FoundByCopilot(unittest.TestCase):
    """Defects the Copilot review of the pull request found, each pinned by the input that showed it."""

    TAIL = "TAIL_MARKER_AT_THE_END"
    LONG_LINE = "x = compute(" + "argument, " * 40 + TAIL + ")"  # 435 characters; the part that matters is at the end

    def executor(self, files):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        return tools.ToolExecutor(root, build_repo_with(root, files))

    def test_a_long_line_is_clipped_visibly_and_the_result_says_it_was_cut(self):
        ex = self.executor({"long.py": f"def f():\n    {self.LONG_LINE}\n"})
        result = ex.run(READ, {"path": "long.py"})
        extra = len("    " + self.LONG_LINE) - tools.MAX_LINE_CHARS
        self.assertTrue(result.truncated)
        self.assertFalse(result.error)
        self.assertIn(f"...[line cut: {extra} more characters]", result.text)
        self.assertNotIn(self.TAIL, result.text)  # the text is shorter, and now it says so

    def test_a_line_at_exactly_the_limit_is_not_clipped(self):
        ex = self.executor({"edge.py": "y" * tools.MAX_LINE_CHARS + "\n"})
        result = ex.run(READ, {"path": "edge.py"})
        self.assertFalse(result.truncated)
        self.assertNotIn("line cut", result.text)
        self.assertIn("y" * tools.MAX_LINE_CHARS, result.text)

    def test_grep_flags_a_clipped_match_even_when_the_searched_text_was_in_the_cut_part(self):
        ex = self.executor({"long.py": f"def f():\n    {self.LONG_LINE}\n"})
        result = ex.run(GREP, {"pattern": self.TAIL})
        self.assertFalse(result.error)
        self.assertTrue(result.truncated)
        self.assertIn("line cut:", result.text)
        self.assertNotIn(self.TAIL, result.text)

    def test_grep_of_short_lines_is_not_flagged(self):
        ex = self.executor({"short.py": "def f():\n    return 1\n"})
        result = ex.run(GREP, {"pattern": "return"})
        self.assertFalse(result.truncated)

    def test_clip_line_and_has_line_cut_agree(self):
        self.assertEqual(tools.clip_line("short"), "short")
        self.assertFalse(tools.has_line_cut(tools.clip_line("short")))
        clipped = tools.clip_line("z" * (tools.MAX_LINE_CHARS + 7))
        self.assertTrue(clipped.endswith("...[line cut: 7 more characters]"))
        self.assertTrue(tools.has_line_cut(clipped))

    def test_a_file_is_never_buffered_whole_before_the_size_check(self):
        ex = self.executor({"big.txt": "A" * 100_000 + "\n"})
        buffered: list = []
        real = ex._git

        def spy(args):
            if args and args[0] == "show":
                buffered.append("buffered whole by _git")
            return real(args)

        ex._git = spy
        with mock.patch.object(tools, "MAX_FILE_BYTES", 2000):
            result = ex.run(READ, {"path": "big.txt"})
        self.assertEqual(buffered, [], "`git show` must go through the bounded read, not `_git`, which buffers everything")
        self.assertTrue(result.error)
        self.assertIn("larger than 2000 bytes", result.text)

    def test_a_file_exactly_at_the_limit_is_still_read(self):
        content = "B" * 1999 + "\n"  # 2000 bytes
        ex = self.executor({"edge.txt": content})
        with mock.patch.object(tools, "MAX_FILE_BYTES", 2000):
            result = ex.run(READ, {"path": "edge.txt"})
        self.assertFalse(result.error, result.text)
        self.assertIn("B" * 300, result.text)

    def test_an_oversized_file_is_refused_once_and_not_retried(self):
        ex = self.executor({"big.txt": "A" * 100_000 + "\n"})
        calls: list = []
        real = ex._git_limited

        def spy(args, max_bytes):
            calls.append(args[0])
            return real(args, max_bytes)

        ex._git_limited = spy
        with mock.patch.object(tools, "MAX_FILE_BYTES", 2000):
            for _ in range(3):
                self.assertTrue(ex.run(READ, {"path": "big.txt"}).error)
        self.assertEqual(calls.count("show"), 1)


class FailuresAreNotRemembered(unittest.TestCase):
    """A lookup that failed once must not be cached as an answer."""

    def executor(self, files):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.head = build_repo_with(root, files)
        return tools.ToolExecutor(root, self.head)

    def test_a_failed_list_of_files_is_not_cached_as_no_files(self):
        ex = self.executor({"a.txt": "one\ntwo\n"})
        with mock.patch.object(ex, "_git", lambda *args, **kwargs: None):  # ls-tree times out
            during = ex.run(READ, {"path": "a.txt"})
        self.assertTrue(during.error)
        self.assertIn("could not be checked", during.text)
        self.assertNotIn("not a tracked file", during.text)
        after = ex.run(READ, {"path": "a.txt"})  # git works again: the failure was not remembered
        self.assertFalse(after.error, after.text)
        self.assertIn("one", after.text)


class LanguageAgnostic(unittest.TestCase):
    """The tools find and return text; they never interpret code as any language (decision of 2026-11-08)."""

    FILES = {
        "util.c": "int helper(int x)\n{\n    return x * 2;\n}\n",
        "Service.cs": "public class Service\n{\n    public int Helper(int x) { return x * 2; }\n}\n",
        "Util.java": "class Util {\n    static int helper(int x) { return x * 2; }\n}\n",
        "run.sh": "helper() {\n  echo $((1 * 2))\n}\n",
        "calc.py": "def helper(x):\n    return x * 2\n",
    }

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.ex = tools.ToolExecutor(root, build_repo_with(root, self.FILES))

    def test_grep_finds_a_function_in_every_language_the_same_way(self):
        for path, needle in (("util.c", "int helper"), ("Service.cs", "int Helper"), ("Util.java", "static int helper"), ("run.sh", "helper\\(\\)"), ("calc.py", "def helper")):
            result = self.ex.run(GREP, {"pattern": needle})
            self.assertFalse(result.error, result.text)
            self.assertIn(f"{path}:", result.text)

    def test_read_file_returns_any_languages_text_unchanged_apart_from_numbering(self):
        for path, text in self.FILES.items():
            result = self.ex.run(READ, {"path": path})
            self.assertFalse(result.error, result.text)
            for line in text.splitlines():
                self.assertIn(line, result.text)

    def test_there_are_no_tools_that_read_code_as_a_language(self):
        self.assertEqual(tools.TOOL_NAMES, (READ, GREP, CHANGES, COMPARE, MENTIONS, HISTORY))
        self.assertTrue(self.ex.run("definitions", {"names": ["helper"]}).error)
        self.assertTrue(self.ex.run("callers", {"function": "helper"}).error)
