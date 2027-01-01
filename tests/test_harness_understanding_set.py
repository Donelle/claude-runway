"""Tests of the harness's context files and leak check (`harness/orchestrator/libs/understanding_set_lib.py`).
Everything is written to a temporary folder. No network, Docker or LM Studio."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _directory in (REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator" / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as changesets  # noqa: E402
import understanding_set_lib as understanding  # noqa: E402

FIX = "abcdef0123456789abcdef0123456789abcdef01"
DEFECT = changesets.Defect("F1", "An empty set selects nothing, where it is meant to select everything.", FIX,
                           "fix the set when it is empty\n\nIt selected nothing.", (("a.py", 1, 1),))
CHANGE = changesets.Change("change-01", defects=(DEFECT,))


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.change_list = self.root / "change_set.json"

    def write(self, name, data) -> Path:
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return path


class Leaks(unittest.TestCase):
    def one(self, text):
        found = understanding.leaks(text, [CHANGE])
        self.assertEqual(len(found), 1, found)
        self.assertIn("change-01 (F1)", found[0])
        self.assertNotIn("selects nothing", found[0])  # it names the defect and never quotes it
        return found[0]

    def test_the_claim_is_found_whatever_its_case_line_breaks_or_full_stop(self):
        self.assertIn("claim", self.one("Note: an EMPTY set\nselects nothing, where it is meant to select everything"))

    def test_the_fixing_commit_is_found_written_short_or_whole(self):
        for said in (FIX, FIX[:7], FIX[:12].upper()):
            with self.subTest(said=said):
                self.assertIn("fixing commit", self.one(f"see {said}"))

    def test_the_fixs_message_is_found_whole_or_by_its_subject(self):
        for said in (DEFECT.message, "Fix the set when it is empty"):
            with self.subTest(said=said):
                self.assertIn("message", self.one(said))

    def test_what_a_requester_would_say_is_no_leak(self):
        self.assertEqual(understanding.leaks("Specific query: filter by namespace", [CHANGE]), [])

    def test_a_clean_change_has_nothing_to_give_away(self):
        self.assertEqual(understanding.leaks("anything", [changesets.Change("change-05", clean=True)]), [])


class ContextFiles(Base):
    def test_it_is_looked_for_beside_the_change_list(self):
        self.assertIsNone(understanding.context_path("change-01", self.change_list))
        path = self.write("context/change-01.json", {"description": "d"})
        self.assertEqual(understanding.context_path("change-01", self.change_list), path)

    def test_every_text_of_it_is_read(self):
        path = self.write("context/change-01.json", {
            "description": "one", "issue": "two", "changes": [{"file": "a.py", "language": "three"}]})
        for word in ("one", "two", "a.py", "three"):
            self.assertIn(word, understanding.context_text(path))

    def test_a_file_the_review_tool_could_not_read_is_refused(self):
        with self.assertRaises(understanding.UnderstandingSetError):
            understanding.context_text(self.write("context/change-01.json", "[1]"))


if __name__ == "__main__":
    unittest.main()
