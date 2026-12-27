#!/usr/bin/env python3
"""Tests for libs/reviewer_understand_merge_lib.py: how what two understand reviewers each understood becomes one result. Stdlib
only; the reviews are built by hand, and their files are prose, because nothing here may depend on a programming language.

    .venv/bin/python -m unittest tests.test_reviewer_understand_merge_lib
"""

import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(REPO_ROOT / "libs"))

from reviewer_answers_lib import Answer  # noqa: E402
from reviewer_understand_lib import DifferenceEntry, GroupResult, UnderstandingReview  # noqa: E402
from reviewer_understand_merge_lib import merge_understandings  # noqa: E402


def cite(path, start, end=None, version="after", quote=None):
    citation = {"path": path, "version": version, "start_line": start}
    if end is not None:
        citation["end_line"] = end
    if quote is not None:
        citation["quote"] = quote
    return citation


def answer(question, text, *citations, number=None, status="", checked=True):
    return Answer(question, text, tuple(citations), checked, (), number, status)


def difference(number, text, *citations, intended=None, relied=None, checked=True):
    words = {"intended": intended, "relied_on": relied}
    later = {q: answer(q, f"{word} {text}", number=number, status=word) if word else None for q, word in words.items()}
    return DifferenceEntry(number, answer("now", text, *citations, number=number, checked=checked), later["intended"], later["relied_on"])


def group(number, files, *differences, before=None, failed=False, **kw):
    said = answer("before", before, cite(files[0], 1, version="before")) if before else None
    return GroupResult(number=number, files=tuple(files), before=said, differences=list(differences), failed=failed, **kw)


def review(name, *groups, problems=()):
    return UnderstandingReview(reviewer=name, groups=list(groups), problems=list(problems))


def texts(answer_):
    return [(a.reviewer, a.answer) for a in (answer_, *answer_.also)]


class TheSameDifference(unittest.TestCase):
    def merged(self, mine, theirs):
        out = merge_understandings([review("a", group(1, ["a.txt", "b.txt"], *mine)), review("b", group(1, ["a.txt", "b.txt"], *theirs))])
        return out.groups[0].differences

    def test_overlapping_cited_lines_make_one_difference(self):
        entries = self.merged([difference(1, "shorter window", cite("a.txt", 4, 8))], [difference(1, "fewer days", cite("a.txt", 8, 9))])
        self.assertEqual([(e.number, e.given_by, e.disputed) for e in entries], [(1, ("a", "b"), False)])
        self.assertEqual(texts(entries[0].now), [("a", "shorter window"), ("b", "fewer days")])

    def test_lines_apart_another_file_or_the_other_version_are_two_differences(self):
        for name, other in (("apart", cite("a.txt", 20)), ("file", cite("b.txt", 4)), ("version", cite("a.txt", 4, version="before"))):
            with self.subTest(name):
                entries = self.merged([difference(1, "x", cite("a.txt", 4))], [difference(1, "y", other)])
                self.assertEqual([(e.number, e.given_by, e.disputed) for e in entries], [(1, ("a",), True), (2, ("b",), True)])
                self.assertEqual(entries[1].now.difference, 2)

    def test_each_is_matched_once_the_most_shared_lines_first(self):
        entries = self.merged(
            [difference(1, "small", cite("a.txt", 10)), difference(2, "big", cite("a.txt", 10, 30))],
            [difference(1, "theirs", cite("a.txt", 10, 20))])
        self.assertEqual([e.given_by for e in entries], [("a",), ("a", "b")])

    def test_a_quote_over_several_lines_reaches_as_far_as_it_holds_breaks(self):
        entries = self.merged(
            [difference(1, "x", cite("a.txt", 5, quote="one\ntwo\nthree"))], [difference(1, "y", cite("a.txt", 7))])
        self.assertEqual([e.given_by for e in entries], [("a", "b")])

    def test_a_deleted_file_cited_by_both_is_one_difference(self):
        entries = self.merged(
            [difference(1, "gone", cite("a.txt", 1, version="before"))], [difference(1, "removed", cite("a.txt", 1, version="before"))])
        self.assertEqual(len(entries), 1)


class TwoAnswersToOneQuestion(unittest.TestCase):
    def merged(self, one, two):
        out = merge_understandings([review("a", group(1, ["a.txt"], one)), review("b", group(1, ["a.txt"], two))])
        return out.groups[0].differences[0]

    def test_a_checked_answer_wins_over_an_unchecked_one(self):
        entry = self.merged(difference(1, "wrong", cite("a.txt", 2), checked=False), difference(1, "right", cite("a.txt", 2)))
        self.assertEqual(texts(entry.now), [("b", "right")])
        self.assertEqual(entry.given_by, ("a", "b"))

    def test_two_unchecked_answers_are_both_kept(self):
        entry = self.merged(
            difference(1, "one", cite("a.txt", 2), checked=False), difference(1, "two", cite("a.txt", 2), checked=False))
        self.assertEqual(texts(entry.now), [("a", "one"), ("b", "two")])

    def test_status_words_say_whether_they_agree_and_free_text_does_not(self):
        entry = self.merged(
            difference(1, "one", cite("a.txt", 2), intended="STATED", relied="FOUND NONE"),
            difference(1, "two", cite("a.txt", 2), intended="NOT STATED", relied="FOUND NONE"))
        self.assertEqual((entry.intended.agreed, entry.relied_on.agreed, entry.now.agreed), (False, True, None))

    def test_a_question_only_one_answered_has_no_agreement(self):
        entry = self.merged(difference(1, "one", cite("a.txt", 2), intended="STATED"), difference(1, "two", cite("a.txt", 2)))
        self.assertIsNone(entry.intended.agreed)
        self.assertEqual(entry.intended.reviewer, "a")


class DifferentGroupings(unittest.TestCase):
    def test_the_first_reviewers_groups_are_kept_and_the_others_answers_are_placed_in_them(self):
        first = review("a", group(1, ["a.txt"], before="a was"), group(2, ["b.txt"], before="b was"))
        second = review("b", group(
            1, ["a.txt", "b.txt"], difference(1, "in b", cite("b.txt", 3)), difference(2, "in a", cite("a.txt", 3)), before="both were"))
        out = merge_understandings([first, second])
        self.assertEqual([(g.number, g.files) for g in out.groups], [(1, ("a.txt",)), (2, ("b.txt",))])
        self.assertEqual([texts(g.before) for g in out.groups], [[("a", "a was"), ("b", "both were")], [("a", "b was"), ("b", "both were")]])
        self.assertEqual([[d.now.answer for d in g.differences] for g in out.groups], [["in a"], ["in b"]])

    def test_without_the_first_reviewers_groups_the_seconds_are_kept(self):
        first = review("a", problems=["reviewer 'a': the overview request failed"])
        second = review("b", group(1, ["a.txt"], difference(1, "x", cite("a.txt", 1))))
        out = merge_understandings([first, second])
        self.assertEqual((out.reviewers, len(out.groups), out.failed), (("a", "b"), 1, False))
        self.assertEqual(out.problems, ["reviewer 'a': the overview request failed"])

    def test_a_first_reviewer_that_failed_every_group_does_not_set_the_grouping(self):
        first = review("a", group(1, ["a.txt", "b.txt"], failed=True))
        second = review("b", group(1, ["a.txt"]), group(2, ["b.txt"]))
        self.assertEqual([g.files for g in merge_understandings([first, second]).groups], [("a.txt",), ("b.txt",)])

    def test_an_unchecked_before_stays_for_a_file_no_checked_one_is_about(self):
        def unchecked(number, files, text):
            return GroupResult(number, tuple(files), before=answer("before", text, cite(files[0], 1), checked=False))

        whole = review("a", unchecked(1, ["a.txt", "b.txt"], "whole"))
        parts = review("b", group(1, ["a.txt"], before="only a"), unchecked(2, ["b.txt"], "only b"))
        self.assertEqual(texts(merge_understandings([whole, parts]).groups[0].before), [("a", "whole"), ("b", "only a"), ("b", "only b")])
        covered = review("b", group(1, ["a.txt", "b.txt"], before="both"))
        self.assertEqual(texts(merge_understandings([whole, covered]).groups[0].before), [("b", "both")])

    def test_nothing_from_either_is_a_failed_stage(self):
        out = merge_understandings([review("a"), review("b")])
        self.assertTrue(out.failed)
        self.assertEqual(out.groups, [])


class Failures(unittest.TestCase):
    def test_a_group_one_reviewer_failed_takes_the_others_answers_and_is_not_disputed(self):
        first = review("a", group(1, ["a.txt"], difference(1, "half done", cite("a.txt", 9)), failed=True, problems=["group 1 now: down"]))
        second = review("b", group(1, ["a.txt"], difference(1, "x", cite("a.txt", 1))))
        out = merge_understandings([first, second])
        self.assertFalse(out.groups[0].failed)
        self.assertEqual([(d.now.answer, d.disputed) for d in out.groups[0].differences], [("x", False)])
        self.assertEqual(out.groups[0].problems, ["reviewer 'a' (its own numbering): group 1 now: down"])

    def test_a_group_both_failed_is_failed(self):
        out = merge_understandings([review("a", group(1, ["a.txt"], failed=True)), review("b", group(1, ["a.txt"], failed=True))])
        self.assertEqual(out.failed_groups, [1])

    def test_a_reviewer_that_understood_the_files_and_gave_no_difference_disputes_it(self):
        first = review("a", group(1, ["a.txt"], difference(1, "x", cite("a.txt", 1))))
        out = merge_understandings([first, review("b", group(1, ["a.txt"]))])
        self.assertTrue(out.groups[0].differences[0].disputed)


class LookupsAndFoundLines(unittest.TestCase):
    def test_a_relied_on_answer_keeps_its_reviewers_lookups_and_found_lines_are_combined(self):
        first = review("a", group(1, ["a.txt"], difference(1, "x", cite("a.txt", 1), relied="FOUND NONE"),
                                  lookups={"relied_on": {"grep": 1}}, found=[("c.txt", 1)]))
        second = review("b", group(1, ["a.txt"], difference(1, "y", cite("a.txt", 1), relied="FOUND NONE"),
                                   lookups={"relied_on": {"grep": 4}}, found=[("c.txt", 1), ("d.txt", 2)]))
        merged = merge_understandings([first, second]).groups[0]
        relied = merged.differences[0].relied_on
        self.assertEqual([a.looked for a in (relied, *relied.also)], [{"grep": 1}, {"grep": 4}])
        self.assertEqual(merged.found, [("c.txt", 1), ("d.txt", 2)])
        self.assertEqual(merged.lookups, {"relied_on": {"grep": 5}})


if __name__ == "__main__":
    unittest.main()
