#!/usr/bin/env python3
"""Tests for harness/live-tests/live_scoring_lib.py: the answer key of the `harness-live-tests` branch and the clean control.

No Docker, no LM Studio, no network, and no clone of the branch: the real key file is read as it is shipped, and findings are
canned. The checks that a checkout has the branch's refs use a tiny temporary git repository with `harness-live-tests/*` tags.

Stdlib-only (unittest, no pytest).

    .venv/bin/python -m unittest discover -s tests
"""

import ast
import collections
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS = REPO_ROOT / "harness"
for _directory in (REPO_ROOT / "libs", HARNESS / "live-tests"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import live_scoring_lib as s  # noqa: E402

Finding = collections.namedtuple("Finding", "file line_start line_end cls claim")


def finding(file="libs/a.py", start=10, end=None, text="a claim") -> Finding:
    return Finding(file, start, start if end is None else end, "c", text)


def bug(id="B1", file="libs/a.py", line=10, evidence="other-file") -> s.LiveBug:
    return s.LiveBug(id, file, line, "logic", "the claim", evidence)


def decoy(id="D1", file="libs/a.py", line=30, evidence="diff") -> s.LiveDecoy:
    return s.LiveDecoy(id, file, line, "the claim", evidence)


TAG = s.LiveTag("change-1", (bug(),), (decoy(),))
CLEAN = s.LiveTag("change-5", clean=True)


class TheShippedAnswerKey(unittest.TestCase):
    def setUp(self):
        self.tags = s.load_answer_key()

    def test_it_lists_the_six_changes_with_the_totals_harness_readme_gives(self):
        self.assertEqual([t.tag_id for t in self.tags], [f"change-{n}" for n in range(1, 7)])
        self.assertEqual([t.tag_id for t in self.tags if t.clean], ["change-5"])
        bugs = collections.Counter(b.evidence for t in self.tags for b in t.bugs)
        decoys = collections.Counter(d.evidence for t in self.tags for d in t.decoys)
        # harness/README.md, "Totals": 7 bugs (1 diff, 3 same-file, 3 other-file) and 4 decoys (1, 2, 1).
        self.assertEqual((dict(bugs), dict(decoys)), ({"diff": 1, "same-file": 3, "other-file": 3}, {"diff": 1, "same-file": 2, "other-file": 1}))

    def test_change_six_is_one_bug_and_one_decoy_both_judgeable_from_the_diff(self):
        six = next(t for t in self.tags if t.tag_id == "change-6")
        self.assertEqual([(b.id, b.file, b.line, b.evidence) for b in six.bugs], [("B7", "libs/version_lib.py", 35, "diff")])
        self.assertEqual([(d.id, d.file, d.line, d.evidence) for d in six.decoys], [("D4", "libs/version_lib.py", 30, "diff")])

    def test_it_is_on_this_side_of_the_repository_where_no_container_mount_reaches(self):
        # The Pi driver mounts `libs/` and `mcpservers/` of this checkout and nothing else of it. The key must not be in either,
        # and must not be on the branch (which has no harness/ at all; see tests/test_harness_pi_driver.py for the mounts).
        key = s.ANSWER_KEY_PATH.resolve()
        self.assertEqual(key, (HARNESS / "live-tests" / "answer_key.json").resolve())
        for mounted in ("libs", "mcpservers"):
            self.assertNotIn((REPO_ROOT / mounted).resolve(), key.parents)

    def test_a_bad_key_file_is_refused_naming_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answer_key.json"
            for text in ("{", "[]", '{"tags": []}', '{"tags": [{"tagId": "change-1", "bugs": [], "decoys": []}]}'):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaises(s.LiveMetadataError) as caught:
                    s.load_answer_key(path)
                self.assertIn(str(path), str(caught.exception))

    def test_a_missing_key_file_is_a_clear_error_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(s.LiveMetadataError) as caught:
            s.load_answer_key(Path(tmp) / "nope.json")
        self.assertIn("cannot be read", str(caught.exception))

    def test_a_key_that_is_not_utf8_is_refused_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answer_key.json"
            path.write_bytes(b'{"tags": "\x80"}')
            with self.assertRaises(s.LiveMetadataError):
                s.load_answer_key(path)


class ParsingIsStrict(unittest.TestCase):
    def refused(self, data) -> str:
        with self.assertRaises(s.LiveMetadataError) as caught:
            s.parse_live_metadata(data)
        return str(caught.exception)

    def good(self) -> dict:
        return {"tags": [
            {"tagId": "change-1", "bugs": [{"id": "B1", "file": "a.py", "line": 3, "class": "logic", "claim": "x", "evidence": "diff"}], "decoys": []},
            {"tagId": "change-5", "clean": True, "bugs": [], "decoys": []},
        ]}

    def test_a_good_key_reads(self):
        tags = s.parse_live_metadata(self.good())
        self.assertEqual([(t.tag_id, t.clean, len(t.bugs)) for t in tags], [("change-1", False, 1), ("change-5", True, 0)])
        self.assertEqual(tags[0].head, "harness-live-tests/change-1")

    def test_a_misspelt_key_is_refused_so_it_is_not_ignored(self):
        data = self.good()
        data["tags"][0]["bugs"][0]["lines"] = 3
        self.assertIn("unknown key(s) ['lines']", self.refused(data))

    def test_an_empty_tag_must_say_it_is_the_clean_control(self):
        data = self.good()
        data["tags"][1].pop("clean")
        self.assertIn('say "clean": true', self.refused(data))

    def test_a_clean_tag_with_a_bug_is_refused(self):
        data = self.good()
        data["tags"][1]["bugs"] = [dict(data["tags"][0]["bugs"][0], id="B9")]
        self.assertIn("'clean' is true but it lists", self.refused(data))

    def test_ids_are_unique_across_the_whole_file(self):
        data = self.good()
        data["tags"].insert(1, {"tagId": "change-2", "bugs": [dict(data["tags"][0]["bugs"][0])], "decoys": []})
        self.assertIn("used twice", self.refused(data))

    def test_a_tag_is_written_without_the_prefix_and_base_is_never_one(self):
        data = self.good()
        data["tags"][0]["tagId"] = "harness-live-tests/change-1"
        self.assertIn("without the 'harness-live-tests/' prefix", self.refused(data))
        data["tags"][0]["tagId"] = "base"
        self.assertIn("not a tag to review", self.refused(data))

    def test_a_line_is_a_whole_number_from_one_and_never_a_bool(self):
        for bad in (0, -1, 2.5, "3", True):
            data = self.good()
            data["tags"][0]["bugs"][0]["line"] = bad
            with self.subTest(line=bad):
                self.assertIn("'line'", self.refused(data))

    def test_a_tag_listed_twice_is_refused(self):
        data = self.good()
        data["tags"].append(dict(data["tags"][1]))
        self.assertIn("listed twice", self.refused(data))

    def test_an_evidence_kind_it_does_not_know_is_refused_naming_the_key(self):
        data = self.good()
        data["tags"][0]["bugs"][0]["evidence"] = "elsewhere"
        self.assertIn("'evidence'", self.refused(data))

    def test_an_unknown_top_level_key_is_refused(self):
        data = self.good()
        data["case"] = ["orders"]
        self.assertIn("unknown key(s)", self.refused(data))

    def test_no_tags_is_refused(self):
        for data in ({}, {"tags": []}, {"tags": "change-1"}, None):
            with self.subTest(data=data):
                self.assertIn("needs 'tags'", self.refused(data))


class NothingIsCreditedByLine(unittest.TestCase):
    """A finding's lines say where a model looked, not what it claimed, so no bug or decoy is credited from them."""

    def test_the_line_scoring_is_gone(self):
        for name in ("score_tag", "TagScore", "kind_totals", "finding_distance", "nearest_anchor", "LINE_TOLERANCE"):
            with self.subTest(name=name):
                self.assertFalse(hasattr(s, name))

    def test_every_finding_on_the_clean_change_is_listed_whatever_it_says_or_names(self):
        listed = s.clean_findings([finding(), finding(file="libs/x.py", start=1), finding(start=0)], CLEAN)
        self.assertEqual(len(listed), 3)
        self.assertTrue(all(line.startswith("libs/") for line in listed))

    def test_a_change_that_is_not_the_clean_control_lists_nothing_even_at_a_bugs_own_line(self):
        # The old rule credited B1 here (line 10, and every range that spans it). Nothing is credited now.
        self.assertEqual(s.clean_findings([finding(start=10), finding(start=1, end=100000, text="nonsense claim")], TAG), [])

    def test_the_real_change_three_finding_is_listed_and_credits_no_bug(self):
        # Seen in a real run: a finding on 108-479 that is not the seeded bug (B5, line 477) was credited with it.
        real = Finding("libs/sync_manifest_lib.py", 108, 479, "general", "`save_manifest` does not handle an exception")
        change_three = next(t for t in s.load_answer_key() if t.tag_id == "change-3")
        self.assertEqual(s.clean_findings([real], change_three), [])
        self.assertEqual(s.finding_text(real), "libs/sync_manifest_lib.py:108-479 [general] `save_manifest` does not handle an exception")

    def test_a_finding_is_one_line_with_its_claim_cut_at_ninety_characters(self):
        text = s.finding_text(finding(text="x" * 200))
        self.assertEqual(text, "libs/a.py:10-10 [c] " + "x" * 90)


class StandsAlone(unittest.TestCase):
    def test_the_module_imports_nothing_but_the_standard_library(self):
        tree = ast.parse((HARNESS / "live-tests" / "live_scoring_lib.py").read_text(encoding="utf-8"))
        imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        self.assertEqual(sorted(imported - set(sys.stdlib_module_names)), [])


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args], check=True, capture_output=True)


def make_repo(folder: Path, tag_ids=("change-1", "change-5")) -> Path:
    """A throwaway repository with `harness-live-tests/base` and one commit per tag on top of it."""
    repo = folder / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "f.txt").write_text("base\n", encoding="utf-8")
    git(repo, "add", "f.txt")
    git(repo, "commit", "-q", "-m", "base")
    git(repo, "tag", s.BASE_REF)
    for tag_id in tag_ids:
        (repo / "f.txt").write_text(f"{tag_id}\n", encoding="utf-8")
        git(repo, "commit", "-q", "-am", tag_id)
        git(repo, "tag", s.PREFIX + tag_id)
    return repo


class FindingTheBranch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_nothing_is_missing_when_every_ref_is_present(self):
        self.assertEqual(s.missing_refs(make_repo(self.dir), (TAG, CLEAN)), [])

    def test_a_missing_tag_is_named_and_the_present_ones_are_not(self):
        self.assertEqual(s.missing_refs(make_repo(self.dir, tag_ids=("change-1",)), (TAG, CLEAN)), ["harness-live-tests/change-5"])

    def test_a_checkout_with_no_base_is_missing_it_too(self):
        repo = self.dir / "empty"
        repo.mkdir()
        git(repo, "init", "-q")
        self.assertEqual(s.missing_refs(repo, (TAG, CLEAN))[0], s.BASE_REF)


class FindingTheBranchMessage(unittest.TestCase):
    def test_it_names_the_checkout_the_missing_refs_and_the_exact_fetch_command(self):
        checkout = Path("/some/checkout")
        message = s.missing_refs_message(checkout, ["harness-live-tests/change-6"])
        # The message shows the path the way the platform writes it (backslashes on Windows), so the expected text is built the same way.
        self.assertIn(f"{checkout} does not have harness-live-tests/change-6", message)
        self.assertIn("git fetch origin harness-live-tests 'refs/tags/harness-live-tests/*:refs/tags/harness-live-tests/*'", message)
        self.assertEqual(s.FETCH_COMMAND, "git fetch origin harness-live-tests 'refs/tags/harness-live-tests/*:refs/tags/harness-live-tests/*'")


if __name__ == "__main__":
    unittest.main()
