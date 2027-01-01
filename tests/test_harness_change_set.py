#!/usr/bin/env python3
"""Tests for harness/orchestrator/libs/change_set_lib.py: the list of real changes, the cache of their commits, the lines a fix
changed, and the clean changes.

No Docker, no LM Studio, no network: the shipped list is read as it is, and everything that runs git works on a small
repository made here, with a commit that introduces a defect and later commits that fix it.

Stdlib-only (unittest, no pytest).

    .venv/bin/python -m unittest discover -s tests
"""

import ast
import collections
import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS = REPO_ROOT / "harness"
for _directory in (REPO_ROOT / "libs", HARNESS / "orchestrator" / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as s  # noqa: E402

Finding = collections.namedtuple("Finding", "file line_start line_end cls claim")
A, B, F = "a" * 40, "b" * 40, "f" * 40


def finding(file="src/a.py", start=10, end=None, text="a claim") -> Finding:
    return Finding(file, start, start if end is None else end, "c", text)


class TheShippedList(unittest.TestCase):
    def setUp(self):
        self.changes = s.load_change_set()

    def test_it_holds_at_least_ten_real_defects_and_some_clean_changes(self):
        self.assertGreaterEqual(sum(len(change.defects) for change in self.changes), 10)
        self.assertEqual(len([change for change in self.changes if change.clean]), 3)

    def test_every_repository_has_a_licence_that_allows_it(self):
        self.assertEqual({change.licence for change in self.changes} - {"Apache-2.0", "MIT"}, set())

    def test_no_id_says_what_the_change_is(self):
        # The id is in a review's ID and in folder names, so it must not name a repository, a defect or a clean change.
        for change in self.changes:
            self.assertRegex(change.change_id, r"^change-\d\d$")

    def test_it_is_on_this_side_of_the_repository_where_no_container_mount_reaches(self):
        # The Pi driver mounts `libs/` and `mcpservers/` of this checkout and nothing else of it.
        path = s.CHANGE_SET_PATH.resolve()
        self.assertEqual(path, (HARNESS / "live-tests" / "change_set.json").resolve())
        for mounted in ("libs", "mcpservers"):
            self.assertNotIn((REPO_ROOT / mounted).resolve(), path.parents)

    def test_a_list_that_cannot_be_used_is_refused_naming_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "list.json"
            for text in (b"{", b"[]", b'{"changes": []}', b'{"changes": "\x80"}'):
                path.write_bytes(text)
                with self.subTest(text=text), self.assertRaises(s.ChangeSetError) as caught:
                    s.load_change_set(path)
                self.assertIn(str(path), str(caught.exception))
            with self.assertRaises(s.ChangeSetError) as caught:
                s.load_change_set(Path(tmp) / "nope.json")
            self.assertIn("cannot be read", str(caught.exception))


class ParsingIsStrict(unittest.TestCase):
    GOOD = {"changes": [
        {"id": "change-01", "repository": "https://example.org/a", "licence": "MIT", "commit": A, "defects": [
            {"id": "F1", "claim": "it crashes", "fix": F, "message": "Fix the crash", "lines": {"src/a.py": ["12", "40-43"]}}]},
        {"id": "change-02", "repository": "https://example.org/b", "licence": "MIT", "commit": B, "clean": True, "defects": []},
    ]}

    def setUp(self):
        self.data = copy.deepcopy(self.GOOD)
        self.first, self.second = self.data["changes"]
        self.defect = self.first["defects"][0]

    def refused(self, said: str) -> None:
        with self.assertRaises(s.ChangeSetError) as caught:
            s.parse_change_set(self.data)
        self.assertIn(said, str(caught.exception))

    def test_a_good_list_reads(self):
        one, two = s.parse_change_set(self.data)
        self.assertEqual((one.change_id, one.commit, one.clean), ("change-01", A, False))
        self.assertEqual(one.defects, (s.Defect("F1", "it crashes", F, "Fix the crash", (("src/a.py", 12, 12), ("src/a.py", 40, 43))),))
        self.assertEqual((two.clean, two.defects), (True, ()))

    def test_a_misspelt_key_is_refused_so_it_is_not_ignored(self):
        for where in (self.data, self.first, self.defect):
            where["clam"] = "x"
            self.refused("unknown key(s) ['clam']")
            del where["clam"]

    def test_a_change_with_no_defects_must_say_it_is_clean_and_a_clean_one_has_none(self):
        del self.second["clean"]
        self.refused('say "clean": true')
        self.second.update(clean=True, defects=[dict(self.defect, id="F2")])
        self.refused("'clean' is true but it lists defects")
        self.second["clean"] = "yes"
        self.refused("'clean' must be true or false")

    def test_an_id_is_used_once(self):
        self.second.pop("clean")
        self.second["defects"] = [dict(self.defect)]
        self.refused("'F1' is used twice")
        self.second["id"] = "change-01"
        self.refused("listed twice")

    def test_an_id_that_could_not_name_a_folder_is_refused(self):
        for name in ("Change-1", "a/b", "../x", "a b", "-a", "a--b"):
            self.first["id"] = name
            self.refused("use lower-case letters")

    def test_a_commit_is_a_full_hash(self):
        for text in ("main", "abc1234", "-" * 40, A.upper()):
            self.first["commit"] = text
            self.refused("full 40-character commit hash")

    def test_only_an_https_address_is_fetched_from(self):
        # git also runs commands (`ext::sh -c ...`) and reads local paths given as a repository.
        for address in ("ext::sh -c id", "/some/path", "http://example.org/a", "git@example.org:a", "--upload-pack=id"):
            self.first["repository"] = address
            self.refused("must be an https:// address")

    def test_lines_are_numbers_or_ranges_of_a_named_file(self):
        for lines in ({}, None, {"a.py": []}, {"a.py": "12"}, {"a.py": [12]}, {"a.py": ["0"]}, {"a.py": ["9-3"]}, {"a.py": ["x"]}):
            with self.subTest(lines=lines):
                self.defect["lines"] = lines
                self.refused("'lines'")

    def test_no_changes_is_refused(self):
        for data in ({}, {"changes": []}, {"changes": "x"}, None):
            self.data = data
            self.refused("needs 'changes'")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", "-c",
         "core.autocrlf=false", "-c", "core.hooksPath=/dev/null", *args], check=True, capture_output=True, text=True,
        encoding="utf-8").stdout.strip()


class ARepository(unittest.TestCase):
    """`start`, then `bug` (the reviewed commit), then later commits, with the fixes among them."""

    BUG = ["one", "two", "broken = 1", "broken = 2", "five", "also broken", "seven"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.repo = self.dir / "public"
        self.repo.mkdir()
        git(self.repo, "init", "-q")
        self.commit("older", ["one", "also broken"])
        self.start = self.commit("start", ["one", "two", "also broken", "seven"])
        self.bug = self.commit("bug", self.BUG)

    def commit(self, message: str, lines: list, name: str = "code.py") -> str:
        (self.repo / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", message)
        return git(self.repo, "rev-parse", "HEAD")

    def change(self, **more) -> s.Change:
        # Built directly: the parser takes only https addresses, and a test has no network.
        return s.Change("change-01", str(self.repo), "MIT", self.bug, **more)


class TheCache(ARepository):
    def setUp(self):
        super().setUp()
        self.fix = self.commit("the fix", [line.replace("broken", "fixed") for line in self.BUG])
        git(self.repo, "tag", "v1")
        self.cache = self.dir / "cache"

    def test_it_holds_the_commit_and_its_parent_and_not_the_fix(self):
        self.assertFalse(s.is_cached(self.cache, self.change()))
        repo = s.fetch_change(self.cache, self.change())
        self.assertEqual(repo, s.cached_repo(self.cache, self.change()))
        self.assertTrue(s.is_cached(self.cache, self.change()))
        self.assertEqual(sorted(git(repo, "for-each-ref", "--format=%(refname) %(objectname)").split("\n")),
                         [f"refs/tags/{s.BASE_REF} {self.start}", f"refs/tags/{s.HEAD_REF} {self.bug}"])
        commits = git(repo, "cat-file", "--batch-all-objects", "--batch-check=%(objecttype) %(objectname)").split("\n")
        self.assertEqual({line.split()[1] for line in commits if line.startswith("commit")}, {self.start, self.bug})
        self.assertNotEqual(subprocess.run(["git", "-C", str(repo), "cat-file", "-e", self.fix], capture_output=True).returncode, 0)

    def test_a_fetch_that_fails_says_why_and_leaves_nothing_that_looks_complete(self):
        gone = s.Change("change-01", str(self.dir / "gone"), "MIT", self.bug)
        with self.assertRaises(s.FetchError) as caught:
            s.fetch_change(self.cache, gone)
        self.assertIn("change-01", str(caught.exception))
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertFalse(s.is_cached(self.cache, gone))

    def test_no_git_is_a_fetch_error(self):
        def no_git(*_args, **_more):
            raise FileNotFoundError("git")
        with self.assertRaises(s.FetchError):
            s.fetch_change(self.cache, self.change(), run=no_git)

    def test_a_copy_that_is_not_whole_is_not_used_and_is_replaced(self):
        repo = s.fetch_change(self.cache, self.change())
        git(repo, "update-ref", "-d", f"refs/tags/{s.BASE_REF}")
        self.assertFalse(s.is_cached(self.cache, self.change()))
        s.fetch_change(self.cache, self.change())
        self.assertTrue(s.is_cached(self.cache, self.change()))

    def test_a_copy_that_is_not_whole_is_replaced_where_read_only_files_cannot_be_deleted(self):
        # Git's object files are read-only and Windows refuses to delete such a file; here `os.unlink` refuses it the same way.
        repo = s.fetch_change(self.cache, self.change())
        git(repo, "update-ref", "-d", f"refs/tags/{s.BASE_REF}")
        real = os.unlink

        def as_on_windows(path, *args, dir_fd=None, **more):
            if not os.stat(path, dir_fd=dir_fd, follow_symlinks=False).st_mode & 0o200:
                raise PermissionError(13, "Access is denied", str(path))
            real(path, *args, dir_fd=dir_fd, **more)
        with mock.patch.object(os, "unlink", as_on_windows):
            s.fetch_change(self.cache, self.change())
        self.assertTrue(s.is_cached(self.cache, self.change()))
        self.assertEqual(list(self.cache.iterdir()), [repo])

    def test_an_entry_that_moves_to_another_commit_is_fetched_again(self):
        s.fetch_change(self.cache, self.change())
        moved = s.Change("change-01", str(self.repo), "MIT", self.fix)
        self.assertFalse(s.is_cached(self.cache, moved))


class TheLinesAFixChanged(ARepository):
    def blamed(self, fix: str, name: str = "code.py") -> set:
        """The same answer worked out the long way: `git blame` of the whole file at the fix's parent, and the lines of it the
        fix removed."""
        rows = git(self.repo, "blame", "-l", "-s", "-n", f"{self.bug}..{fix}^", "--", name).split("\n")
        removed = set()
        after = git(self.repo, "show", f"{fix}:{name}").split("\n")
        for row in rows:
            head, text = row.split(") ", 1) if ") " in row else (row.split(")")[0], "")
            commit, number = head.split()[0].lstrip("^"), int(head.split()[1])
            if text not in after and self.bug.startswith(commit):
                removed.add(number)
        return removed

    def numbers(self, found: dict, name: str = "code.py") -> set:
        wanted = set()
        for text in found.get(name, []):
            first, _, last = text.partition("-")
            wanted.update(range(int(first), int(last or first) + 1))
        return wanted

    def test_lines_are_numbered_as_in_the_reviewed_commit_when_later_commits_moved_them(self):
        self.commit("more above", ["zero", "zero and a half", *self.BUG])
        fix = self.commit("the fix", ["zero", "zero and a half", "one", "two", "good = 1", "good = 2", "five", "also broken", "seven"])
        found = s.fixed_lines(self.repo, self.bug, fix)
        self.assertEqual(found, {"code.py": ["3-4"]})
        self.assertEqual(self.numbers(found), self.blamed(fix))

    def test_a_line_that_is_older_than_the_reviewed_commit_has_its_number_there(self):
        self.commit("more above", ["zero", *self.BUG])
        fix = self.commit("the fix", ["zero", *self.BUG[:5], "works", "seven"])
        found = s.fixed_lines(self.repo, self.bug, fix)
        self.assertEqual(found, {"code.py": ["6"]})
        self.assertEqual(self.numbers(found), self.blamed(fix))

    def test_a_line_written_after_the_reviewed_commit_is_left_out(self):
        self.commit("a new mistake", [*self.BUG, "new and wrong"])
        fix = self.commit("the fix", [*self.BUG[:2], "good = 1", *self.BUG[3:], "new and right"])
        self.assertEqual(s.fixed_lines(self.repo, self.bug, fix), {"code.py": ["3"]})

    def test_the_very_next_commit_can_be_the_fix(self):
        fix = self.commit("the fix", [*self.BUG[:2], "good", *self.BUG[4:]])
        self.assertEqual(s.fixed_lines(self.repo, self.bug, fix), {"code.py": ["3-4"]})

    def test_a_file_that_was_renamed_since_is_given_by_its_old_name(self):
        git(self.repo, "mv", "code.py", "moved.py")
        git(self.repo, "commit", "-q", "-m", "move")
        fix = self.commit("the fix", [*self.BUG[:2], "good", *self.BUG[3:]], "moved.py")
        self.assertEqual(s.fixed_lines(self.repo, self.bug, fix), {"code.py": ["3"]})

    def test_a_removed_line_that_looks_like_a_file_header_hides_nothing_after_it(self):
        # A removed SQL comment `-- a/x` is `--- a/x` in the diff, which is also how a file's header starts.
        for comment in ("-- old note", "-- a/other.sql"):
            with self.subTest(comment=comment):
                bug = self.commit("a query", [comment, "select 1;", "select 2;", "select 3;"], "q.sql")
                self.commit("unrelated", ["x", comment], "notes.txt")
                fix = self.commit("the fix", ["select 1;", "select 2;", "select 4;"], "q.sql")
                self.assertEqual(s.fixed_lines(self.repo, bug, fix), {"q.sql": ["1", "4"]})

    def test_only_the_named_files_are_read(self):
        (self.repo / "notes.txt").write_text("a\n", encoding="utf-8")
        fix = self.commit("the fix", [*self.BUG[:2], "good", *self.BUG[3:]])
        self.assertEqual(s.fixed_lines(self.repo, self.bug, fix, ["notes.txt"]), {})

    def test_the_command_prints_the_lines_of_an_entry(self):
        fix = self.commit("the fix", [*self.BUG[:2], "good", *self.BUG[3:]])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(s.main(["lines", str(self.repo), self.bug, fix]), 0)
            self.assertEqual(s.main(["lines", str(self.repo), self.bug, "no-such-commit"]), 2)
        self.assertEqual(json.loads(out.getvalue()), {"code.py": ["3"]})
        self.assertIn("error: git rev-parse failed", err.getvalue())


class WhereAFindingIs(unittest.TestCase):
    CHANGE = s.Change("change-01", defects=(s.Defect("F1", "x", F, "m", (("src/a.py", 10, 12), ("src/b.py", 5, 5))),
                                            s.Defect("F2", "y", F, "m", (("src/a.py", 12, 12),))))

    def at(self, file, start, end=None):
        return s.defects_at(self.CHANGE, {"file": file, "line_start": start, "line_end": end if end is not None else start})

    def test_it_is_on_a_defects_line_when_the_two_ranges_touch(self):
        for where, wanted in ((("src/a.py", 10), ["F1"]), (("src/a.py", 12), ["F1", "F2"]), (("src/a.py", 1, 10), ["F1"]),
                              (("src/b.py", 5), ["F1"]), (("src/a.py", 13), []), (("src/a.py", 1, 9), []), (("src/c.py", 10), []),
                              (("src/a.py", 0), [])):
            with self.subTest(where=where):
                self.assertEqual(self.at(*where), wanted)


class ADefectOnADeletedFile(unittest.TestCase):
    def change(self, **where) -> s.Change:
        defect = {"id": "F1", "claim": "still imported", "fix": F, "message": "Restore it", **where}
        entry = {"id": "change-01", "repository": "https://example.com/r", "licence": "MIT", "commit": A, "defects": [defect]}
        return s.parse_change_set({"changes": [entry]})[0]

    def test_it_names_the_file_and_needs_no_lines(self):
        defect = self.change(deleted=["src/old.py"]).defects[0]
        self.assertEqual((defect.deleted, defect.lines), (("src/old.py",), ()))
        both = self.change(deleted=["src/old.py"], lines={"src/a.py": ["3"]}).defects[0]
        self.assertEqual((both.deleted, both.lines), (("src/old.py",), (("src/a.py", 3, 3),)))

    def test_a_defect_that_says_neither_or_names_no_file_is_refused(self):
        for where in ({}, {"deleted": []}, {"deleted": "src/old.py"}, {"deleted": [" "]}, {"deleted": [3]}, {"deleted": ["a"], "lines": {}}):
            with self.subTest(where=where), self.assertRaises(s.ChangeSetError):
                self.change(**where)

    def test_a_finding_on_the_deleted_file_is_at_the_defect(self):
        change = self.change(deleted=["src/old.py"], lines={"src/a.py": ["3"]})
        gone = {"file": "src/old.py", "line_start": 0, "line_end": 0}
        self.assertEqual(s.defects_at(change, {**gone, "deleted": True}), ["F1"])
        self.assertEqual(s.defects_at(change, gone), [])  # no line and not marked: it says nothing about where it is
        self.assertEqual(s.defects_at(change, {**gone, "file": "src/other.py", "deleted": True}), [])
        self.assertEqual(s.defects_at(change, {"file": "src/a.py", "line_start": 3, "line_end": 3}), ["F1"])

    def test_it_is_listed_with_no_line(self):
        gone = collections.namedtuple("Gone", "file line_start line_end cls claim deleted")("src/old.py", 0, 0, "c", "a claim", True)
        self.assertEqual(s.finding_text(gone), "src/old.py (deleted) [c] a claim")


class CleanChanges(unittest.TestCase):
    def test_every_finding_on_a_clean_change_is_listed_whatever_it_says_or_names(self):
        listed = s.clean_findings([finding(), finding(file="src/x.py", start=1), finding(start=0)], s.Change("change-02", clean=True))
        self.assertEqual(len(listed), 3)
        self.assertTrue(all(line.startswith("src/") for line in listed))

    def test_any_other_change_lists_nothing_even_at_a_fixed_line(self):
        self.assertEqual(s.clean_findings([finding(start=10), finding(start=1, end=100000)], WhereAFindingIs.CHANGE), [])

    def test_a_finding_is_one_line_with_its_claim_cut_at_ninety_characters(self):
        self.assertEqual(s.finding_text(finding(text="x" * 200)), "src/a.py:10-10 [c] " + "x" * 90)


class StandsAlone(unittest.TestCase):
    def test_the_module_imports_nothing_but_the_standard_library(self):
        tree = ast.parse((HARNESS / "orchestrator" / "libs" / "change_set_lib.py").read_text(encoding="utf-8"))
        imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        self.assertEqual(sorted(imported - set(sys.stdlib_module_names)), [])


if __name__ == "__main__":
    unittest.main()
