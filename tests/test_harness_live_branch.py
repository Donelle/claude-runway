#!/usr/bin/env python3
"""Tests for harness/live-tests/live_branch_lib.py: where the `harness-live-tests` branch's refs are checked and the `git fetch` that gets them.

No Docker, no LM Studio, no network, and no clone of the branch: a tiny temporary git repository with `harness-live-tests/*` tags.

Stdlib-only (unittest, no pytest).

    .venv/bin/python -m unittest discover -s tests
"""

import ast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS = REPO_ROOT / "harness"
for _directory in (REPO_ROOT / "libs", HARNESS / "live-tests" / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import live_branch_lib as b  # noqa: E402
import live_scoring_lib as s  # noqa: E402

TAG = s.LiveTag("change-1")
CLEAN = s.LiveTag("change-5", clean=True)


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
    git(repo, "tag", b.BASE_REF)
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
        self.assertEqual(b.missing_refs(make_repo(self.dir), (TAG, CLEAN)), [])

    def test_a_missing_tag_is_named_and_the_present_ones_are_not(self):
        self.assertEqual(b.missing_refs(make_repo(self.dir, tag_ids=("change-1",)), (TAG, CLEAN)), ["harness-live-tests/change-5"])

    def test_a_checkout_with_no_base_is_missing_it_too(self):
        repo = self.dir / "empty"
        repo.mkdir()
        git(repo, "init", "-q")
        self.assertEqual(b.missing_refs(repo, (TAG, CLEAN))[0], b.BASE_REF)


class FindingTheBranchMessage(unittest.TestCase):
    def test_it_names_the_checkout_the_missing_refs_and_the_exact_fetch_command(self):
        message = b.missing_refs_message(Path("/some/checkout"), ["harness-live-tests/change-6"])
        self.assertIn("/some/checkout does not have harness-live-tests/change-6", message)
        self.assertIn("git fetch origin harness-live-tests 'refs/tags/harness-live-tests/*:refs/tags/harness-live-tests/*'", message)
        self.assertEqual(b.FETCH_COMMAND, "git fetch origin harness-live-tests 'refs/tags/harness-live-tests/*:refs/tags/harness-live-tests/*'")


class StandsAlone(unittest.TestCase):
    def test_the_module_imports_nothing_but_the_standard_library_and_the_answer_key(self):
        tree = ast.parse((HARNESS / "live-tests" / "libs" / "live_branch_lib.py").read_text(encoding="utf-8"))
        imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        self.assertEqual(sorted(imported - set(sys.stdlib_module_names)), ["live_scoring_lib"])


if __name__ == "__main__":
    unittest.main()
