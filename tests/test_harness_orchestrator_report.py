"""Tests of the harness orchestrator's report (`harness/live-tests/orchestrator_report.py`): what each review raised, the
comparison with a baselines file, and what the report says. Nothing is credited to a known defect by line. Results are built as the pipeline builds them; the whole report of a
real run through the commands is covered in `test_harness_orchestrator_cli.py`. No network, Docker or LM Studio.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _directory in (REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator", REPO_ROOT / "harness" / "pi",
                   REPO_ROOT / "harness" / "live-tests", REPO_ROOT / "harness" / "live-tests" / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as changesets  # noqa: E402
import orchestrator_combine as combining  # noqa: E402
import orchestrator_pipeline as pipeline  # noqa: E402
import orchestrator_report as reports  # noqa: E402
from reasoning_reviewer_lib import Finding, collect_findings  # noqa: E402
from reviewer_files_lib import finding_to_dict  # noqa: E402
from verifier_reviewer_lib import CONFIRMED, REJECTED, UNCHECKED, Verified, ground_findings  # noqa: E402

DEFECT = changesets.Defect("F1", "wrong", "f" * 40, "Fix it", (("a.py", 10, 10),))
BUGGY = changesets.Change("change-01", "https://example.org/a", "MIT", "a" * 40, (DEFECT,))
CLEAN = changesets.Change("change-06", "https://example.org/a", "MIT", "b" * 40, clean=True)


def finding(line=10, claim="the sum is wrong", file="a.py", cls="logic", end=None, who=("r1",)):
    return Finding(file=file, line_start=line, line_end=end or line, cls=cls, claim=claim, failing_input="any",
                   reviewers=who, quote="x")


def usable(name, findings=(), errors=()):
    entry = {"name": name, "requests": 1, "replies": 1, "readable": 1,
             "findings": [finding_to_dict(item) for item in findings]}
    return combining.SessionVerdict(name, combining.USABLE, section={"errors": list(errors), "warnings": []}, entry=entry)


def failed(name, why="it broke"):
    return combining.SessionVerdict(name, combining.FAILED, why)


def stage(name, outcome=combining.COMBINED, verdicts=(), problems=()):
    return combining.StageResult(name, outcome, tuple(verdicts), tuple(problems))


def review(*stages, verification=None, findings=()):
    return pipeline.ReviewResult(pipeline.Review("change-01/run-1", "id"), tuple(stages), tuple(findings),
                                 None if verification is None else tuple(verification))


class NoReasoningStageTests(unittest.TestCase):
    """A run that starts from fixed findings raises nothing, so there is no count before verification."""

    def test_what_stands_after_verification_is_counted_and_nothing_before_it(self):
        result = review(
            stage("verifier", verdicts=[usable("v")]),
            verification=[Verified(finding(10), CONFIRMED), Verified(finding(50, "other claim"), REJECTED)])
        got = reports.score_review(result, BUGGY, ())
        self.assertIsNone(got["before"])
        self.assertEqual((got["after"]["claims"], got["after"]["clean_false_positives"], got["after"]["partial"]), (1, [], False))
        self.assertNotIn("found", got["after"])

    def test_a_verifier_with_no_result_is_not_scored(self):
        got = reports.score_review(review(stage("verifier", combining.NO_USABLE_REVIEWER, [failed("v")])), BUGGY, ())
        self.assertEqual((got["before"], got["after"]["scored"]), (None, False))

    def test_a_classifier_alone_is_not_scored_at_all(self):
        got = reports.score_review(review(stage("classifier", verdicts=[usable("c")])), BUGGY, ())
        self.assertEqual((got["before"], got["after"], got["reviewers"]), (None, None, {}))

    def test_baselines_are_not_compared_when_nothing_is_counted(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "mine.json"
            config.with_name("mine.baselines.json").write_text(json.dumps(
                {"runType": "live", "measured": "2026-12-01", "expect": {"max_clean_false_positives": 0},
                 "metadata": {"changes": [listed(CLEAN)]}}),
                encoding="utf-8")
            got = reports.compare_baselines(config, "complete", [CLEAN], None, None)
        self.assertEqual((got["compared"], "nothing is counted" in got["why"]), (False, True))


class CodeCheckTests(unittest.TestCase):
    """The checks of a run with no reasoning stage, on results written by hand."""

    @staticmethod
    def a_test(stages, claims=("one", "two"), dropped=(), runs=2):
        given = SimpleNamespace(findings=tuple(finding(10, claim) for claim in claims))
        return SimpleNamespace(stages=stages, runs=runs, supplied={"change-01": given},
                               must_drop={"change-01": tuple(dropped)})

    @staticmethod
    def item(run=1, complete=True, outcome=combining.COMBINED, verification=(), ungrounded=(), classification=None,
             rejected=(), problems=(), reviewers=()):
        rows = None if classification is None else [
            {"finding": {"claim": claim}, "status": status, "scores": {"wrong": score}}
            for claim, status, score in classification]
        return {"key": f"change-01/run-{run}", "change": "change-01", "result": {
            "complete": complete,
            "stages": [{"stage": "classifier", "outcome": outcome, "problems": list(problems),
                        "reviewers": [{"reviewer": name, "status": status, "reason": "why"} for name, status in reviewers]}],
            "verification": [{"finding": {"claim": claim}, "status": CONFIRMED} for claim in verification]
            + [{"finding": {"claim": claim}, "status": REJECTED} for claim in rejected],
            "ungrounded": [{"finding": {"claim": claim}, "reason": "why"} for claim in ungrounded],
            "classification": rows}}

    def passed(self, test, *items, status="complete"):
        return {check["check"]: check["passed"] for check in reports.code_checks(test, status, items)}

    def test_a_run_with_a_reasoning_stage_has_none(self):
        self.assertEqual(reports.code_checks(self.a_test(("reasoning", "verifier")), "complete", []), [])

    def test_a_run_that_was_stopped_or_could_not_start_is_not_checked(self):
        item = {"key": "change-01/run-1", "change": "change-01", "result": None}
        for status in ("stopped", "could-not-start"):
            with self.subTest(status):
                got = reports.code_checks(self.a_test(("verifier",)), status, [item])
                self.assertEqual([check["passed"] for check in got], [None, None])
                self.assertTrue(all(reports.check_text(check).startswith("not checked: ") for check in got))

    def test_a_stage_that_lost_a_reviewer_or_had_a_problem_or_disagreed_fails_the_check_though_the_review_is_complete(self):
        # A stage is complete with one usable reviewer, so "complete" no longer says that every reviewer worked.
        test = self.a_test(("classifier",), runs=1)
        for label, over, said in (
                ("a reviewer failed", {"reviewers": [("c-first", combining.USABLE), ("c-second", "failed")]}, "c-second"),
                ("a problem was reported", {"problems": ["reviewer 'c-first': the answer was not read"]}, "was not read"),
                ("the verifiers disagreed", {"outcome": combining.MISMATCH}, "lists of grounded findings differ")):
            with self.subTest(label):
                got = {check["check"]: check for check in reports.code_checks(test, "complete", [self.item(**over)])}
                self.assertIs(got[reports.NO_STAGE_ERRORS]["passed"], False)
                self.assertIn(said, got[reports.NO_STAGE_ERRORS]["detail"])
        fine = self.item(reviewers=[("c-first", combining.USABLE), ("c-second", combining.USABLE)])
        self.assertIs(self.passed(test, fine)[reports.NO_STAGE_ERRORS], True)

    def test_a_finding_that_is_neither_kept_nor_dropped(self):
        got = reports.code_checks(self.a_test(("verifier",)), "complete", [self.item(verification=["one"])])
        self.assertIs(got[1]["passed"], False)
        self.assertIn("not in the results at all: two", got[1]["detail"])

    def test_a_finding_in_the_results_that_was_not_given_or_more_often_than_given(self):
        for label, results, said in (
                ("invented", {"verification": ["one", "two", "three"]}, "1 time(s) in the results, given 0: three"),
                ("kept twice", {"verification": ["one", "two", "one"]}, "2 time(s) in the results, given 1: one"),
                ("kept and dropped", {"verification": ["one", "two"], "ungrounded": ["two"]},
                 "2 time(s) in the results, given 1: two")):
            with self.subTest(label):
                got = reports.code_checks(self.a_test(("verifier",), dropped=("two",) if "ungrounded" in results else ()),
                                          "complete", [self.item(**results)])
                self.assertIs(got[1]["passed"], False)
                self.assertIn(said, got[1]["detail"])

    def test_a_claim_given_twice_has_to_come_back_twice(self):
        test = self.a_test(("verifier",), claims=("one", "one"))
        self.assertIs(self.passed(test, self.item(verification=["one", "one"]))[reports.QUOTES], True)
        self.assertIs(self.passed(test, self.item(verification=["one"]))[reports.QUOTES], False)

    def test_a_classifier_after_a_verifier_answers_for_every_finding_not_rejected(self):
        test = self.a_test(("verifier", "classifier"), runs=1)
        one, two = ("one", "classified", 0.9), ("two", "classified", 0.2)
        for label, item, expected, said in (
                ("both answered", self.item(verification=["one", "two"], classification=[one, two]), True, ""),
                ("one rejected", self.item(verification=["one"], rejected=["two"], classification=[one]), True, ""),
                ("one missing", self.item(verification=["one", "two"], classification=[one]), False,
                 "1 answer(s) for 2 finding(s)"),
                ("a rejected one answered", self.item(verification=["one"], rejected=["two"], classification=[one, two]),
                 False, "2 answer(s) for 1 finding(s)"),
                ("one twice, one missing", self.item(verification=["one", "two"], classification=[one, one]), False,
                 "not for the findings given")):
            with self.subTest(label):
                check = {c["check"]: c for c in reports.code_checks(test, "complete", [item])}[reports.ANSWERS]
                self.assertIs(check["passed"], expected, check["detail"])
                self.assertIn(said, check["detail"])

    def test_a_review_with_no_result(self):
        item = {"key": "change-01/run-1", "change": "change-01", "result": None}
        self.assertEqual(set(self.passed(self.a_test(("verifier", "classifier"), runs=1), item).values()),
                         {False, None})

    def test_an_unclassified_finding_is_a_usable_answer_and_an_unchecked_one_is_not(self):
        test = self.a_test(("classifier",), runs=1)
        for status, expected in (("unclassified", True), ("unchecked", False)):
            with self.subTest(status):
                item = self.item(classification=[("one", "classified", 0.9), ("two", status, 0.1)])
                self.assertIs(self.passed(test, item)[reports.ANSWERS], expected)

    def test_a_classifier_given_first_answers_for_every_finding(self):
        item = self.item(classification=[("one", "classified", 0.9)])
        got = reports.code_checks(self.a_test(("classifier",), runs=1), "complete", [item])
        self.assertIn("1 answer(s) for 2 finding(s)", got[1]["detail"])

    def test_a_classifier_that_nothing_reached_is_not_checked_rather_than_passed(self):
        test = self.a_test(("verifier", "classifier"), dropped=("one", "two"))
        items = [self.item(run, outcome=combining.NOTHING_TO_CHECK, ungrounded=["one", "two"]) for run in (1, 2)]
        self.assertEqual(self.passed(test, *items),
                         {reports.NO_STAGE_ERRORS: True, reports.QUOTES: True, reports.ANSWERS: None,
                          reports.REPEATS: None})

    def test_a_classifier_that_something_reached_in_one_review_is_checked(self):
        test = self.a_test(("verifier", "classifier"), runs=1)
        nothing = self.item(1, outcome=combining.NOTHING_TO_CHECK, verification=["one", "two"])
        answered = self.item(2, verification=["one"], rejected=["two"], classification=[("one", "classified", 0.9)])
        got = {check["check"]: check for check in reports.code_checks(test, "complete", [nothing, answered])}
        self.assertEqual((got[reports.ANSWERS]["passed"], got[reports.ANSWERS]["detail"]), (True, "1 answer(s) looked at"))

    def test_averages_are_compared_by_claim_across_the_runs(self):
        first = self.item(1, classification=[("one", "classified", 0.9), ("two", "classified", 0.2)])
        for second, expected in (([("two", "classified", 0.25), ("one", "classified", 0.9)], True),
                                 ([("one", "classified", 0.9), ("two", "classified", 0.31)], False),
                                 ([("another", "classified", 0.9), ("claim", "classified", 0.9)], False)):
            with self.subTest(second=second):
                got = self.passed(self.a_test(("classifier",)), first, self.item(2, classification=second))
                self.assertIs(got[reports.REPEATS], expected)


class RepeatTests(unittest.TestCase):
    def kept(self, *findings):
        return reports.without_repeats(findings)

    def test_one_claim_reported_twice_over_overlapping_lines_counts_once_and_keeps_the_first_lines(self):
        first = finding(10, "The sum is wrong.", end=12)
        self.assertEqual(self.kept(first, finding(12, "the  SUM is wrong", end=30, who=("r2",))), [first])

    def test_what_differs_is_kept(self):
        base = finding(10)
        for other in (finding(11), finding(10, "another claim"), finding(10, file="b.py"), finding(10, cls="output")):
            with self.subTest(other=other):
                self.assertEqual(len(self.kept(base, other)), 2)

    def test_a_later_repeat_does_not_widen_what_the_first_covers(self):
        # Widening would swallow a second report further down, and could turn two defects into one.
        self.assertEqual(len(self.kept(finding(10, end=12), finding(12, end=20), finding(18, end=18))), 2)


class ScoreReviewTests(unittest.TestCase):
    def score(self, result, names=("r1",)):
        return reports.score_review(result, BUGGY, names)

    def test_before_counts_each_reviewers_own_findings_and_after_what_was_not_rejected(self):
        raised = [finding(10), finding(50, "other claim")]
        result = review(
            stage("reasoning", verdicts=[usable("r1", raised)]), stage("verifier", verdicts=[usable("v")]),
            verification=[Verified(raised[0], CONFIRMED), Verified(raised[1], REJECTED)])
        got = self.score(result)
        self.assertEqual((got["before"]["claims"], got["after"]["claims"], got["reviewers"]["r1"]["claims"]), (2, 1, 2))
        # A finding on the line the fix changed, and one elsewhere, credit nothing: no defect appears in any count.
        for count in (got["before"], got["after"], got["reviewers"]["r1"]):
            self.assertEqual(set(count), {"scored", "partial", "claims", "clean_false_positives"})
        self.assertFalse(got["before"]["partial"] or got["after"]["partial"])

    def test_an_unchecked_finding_still_stands_after_verification(self):
        result = review(stage("reasoning", verdicts=[usable("r1", [finding()])]), stage("verifier"),
                        verification=[Verified(finding(), UNCHECKED)])
        self.assertEqual(self.score(result)["after"]["claims"], 1)

    def test_a_merged_findings_wide_range_is_not_what_is_counted_before(self):
        wide = finding(10, end=50)  # what merging would make of two reports
        result = review(stage("reasoning", verdicts=[usable("r1", [finding(30, "elsewhere")])]), findings=[wide])
        got = reports.score_review(result, CLEAN, ("r1",))["before"]
        self.assertEqual(got["clean_false_positives"], ["a.py:30-30 [logic] elsewhere"])

    def test_no_verifier_stage_has_no_after_score_even_with_grounded_findings(self):
        result = review(stage("reasoning", verdicts=[usable("r1", [finding()])]), stage("classifier"),
                        verification=[Verified(finding(), UNCHECKED)])
        self.assertIsNone(self.score(result)["after"])

    def test_a_reasoning_stage_with_nothing_usable_is_not_counted(self):
        for outcome in (combining.NO_USABLE_REVIEWER, combining.NOT_RUN):
            with self.subTest(outcome=outcome):
                result = review(stage("reasoning", outcome, [failed("r1")]),
                                stage("verifier", combining.DEPENDENCY_FAILED))
                got = self.score(result)
                self.assertEqual((got["before"]["scored"], got["after"]["scored"], got["reviewers"]["r1"]["scored"]),
                                 (False, False, False))
                self.assertNotIn("claims", got["before"])  # nothing that reads as zero found

    def test_a_verifier_with_no_result_leaves_after_not_scored(self):
        for outcome in (combining.NO_USABLE_REVIEWER, combining.MISMATCH, combining.DEPENDENCY_FAILED, combining.NOT_RUN):
            with self.subTest(outcome=outcome):
                got = self.score(review(stage("reasoning", verdicts=[usable("r1", [finding()])]),
                                        stage("verifier", outcome)))
                self.assertTrue(got["before"]["scored"])
                self.assertFalse(got["after"]["scored"])
                self.assertIn(outcome, got["after"]["why"])

    def test_nothing_to_check_is_a_real_empty_result(self):
        got = self.score(review(stage("reasoning", verdicts=[usable("r1")]),
                                stage("verifier", combining.NOTHING_TO_CHECK)))
        self.assertEqual((got["after"]["scored"], got["after"]["claims"], got["after"]["partial"]), (True, 0, False))

    def test_a_lost_reviewer_or_a_reported_problem_makes_the_count_partial(self):
        lost = review(stage("reasoning", verdicts=[usable("r1", [finding()]), failed("r2")], problems=["r2 broke"]),
                      stage("verifier", combining.NOTHING_TO_CHECK))
        got = self.score(lost, ("r1", "r2"))
        self.assertEqual((got["before"]["partial"], got["after"]["partial"]), (True, True))
        self.assertFalse(got["reviewers"]["r1"]["partial"])  # its own claims are all there
        self.assertFalse(got["reviewers"]["r2"]["scored"])
        verifier_short = review(stage("reasoning", verdicts=[usable("r1", [finding()])]),
                                stage("verifier", verdicts=[usable("v"), failed("v2")]),
                                verification=[Verified(finding(), CONFIRMED)])
        got = self.score(verifier_short)
        self.assertEqual((got["before"]["partial"], got["after"]["partial"]), (False, True))

    def test_a_reviewer_that_reported_an_unread_reply_has_a_partial_count(self):
        got = self.score(review(stage("reasoning", verdicts=[usable("r1", errors=["one reply unread"])])))
        self.assertTrue(got["reviewers"]["r1"]["partial"])

    def test_a_reviewer_that_never_ran_is_not_counted(self):
        got = self.score(review(stage("reasoning", combining.NOT_RUN, [usable("r1", [finding()])])), ("r1", "r2"))
        self.assertTrue(got["reviewers"]["r1"]["scored"])
        self.assertEqual(got["reviewers"]["r2"], reports.not_scored("it did not run"))


def one(change, *findings, partial=False):
    return (change.change_id, reports._raised(list(findings), change, partial))


class TotalsTests(unittest.TestCase):
    def test_figures_are_averaged_over_the_runs(self):
        found = reports.totals([BUGGY, CLEAN], [one(BUGGY, finding()), one(BUGGY, finding(50, "d")),
                                              one(CLEAN, finding()), one(CLEAN)], runs=2)
        self.assertEqual((found["claims"], found["clean_false_positives"]), (1.5, 0.5))
        # The runs raised 1 and 0 findings on the clean change: the limit a baseline records is the run that raised the most.
        self.assertEqual(found["clean_false_positives_max"], 1)
        self.assertNotIn("kinds", found)  # no per-kind found figures: nothing is credited to a defect

    def test_a_review_that_was_not_counted_or_is_missing_means_no_totals(self):
        for scored in ([one(BUGGY, finding()), ("change-06", reports.not_scored("x"))], [one(BUGGY, finding())],
                       [one(BUGGY), one(CLEAN), ("change-01", None)]):
            with self.subTest(scored=len(scored)):
                got = reports.totals([BUGGY, CLEAN], scored, runs=1)
                self.assertFalse(got["scored"])
                self.assertNotIn("claims", got)

    def test_one_partial_count_makes_the_totals_partial(self):
        self.assertTrue(reports.totals([BUGGY], [one(BUGGY, partial=True)], 1)["partial"])


def listed(change):
    """A change as a change list, or a baselines file's metadata, holds it."""
    return {"id": change.change_id, "repository": change.repository, "licence": change.licence, "commit": change.commit, "clean": change.clean,
            "defects": [{"id": d.id, "claim": d.claim, "fix": d.fix, "message": d.message,
                         "lines": {file: [f"{first}-{last}"] for file, first, last in d.lines}} for d in change.defects]}


class BaselineTests(unittest.TestCase):
    """Only what needs no judging can be a bar: the findings on clean changes."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = Path(folder.name) / "mine.json"
        self.before = reports.totals([CLEAN], [one(CLEAN, finding(), finding(50, "d"))], 1)  # 2 on the clean change
        self.after = reports.totals([CLEAN], [one(CLEAN, finding())], 1)  # 1

    def compare(self, status="complete", changes=(CLEAN,), before=None, after="same", **over):
        data = {"measured": "2026-11-28", "model": "m", "runType": "live", "metadata": {"changes": [listed(CLEAN)]},
                "expect": {"max_clean_false_positives": 1}}
        data.update(over)
        self.config.with_name("mine.baselines.json").write_text(json.dumps(data), encoding="utf-8")
        return reports.compare_baselines(self.config, status, list(changes), before or self.before,
                                         self.after if after == "same" else after)

    def test_the_only_bar_is_the_findings_on_the_clean_change(self):
        self.assertEqual(list(reports.BARS), ["max_clean_false_positives"])

    def test_bars_apply_to_after_verification_when_a_verifier_ran(self):
        got = self.compare()
        self.assertEqual((got["compared"], got["passed"], got["on"]), (True, True, "after verification"))
        self.assertEqual([bar["bar"] for bar in got["bars"]], ["max_clean_false_positives"])

    def test_and_to_before_it_when_none_did(self):
        got = self.compare(after=None)
        self.assertEqual((got["passed"], got["on"]), (False, "before verification"))
        self.assertEqual([bar["passed"] for bar in got["bars"]], [False])

    def test_a_bar_that_counted_found_defects_is_named_not_applied(self):
        for name in ("min_found", "min_diff_found"):
            with self.subTest(name=name):
                got = self.compare(expect={name: 1})
                self.assertFalse(got["compared"])
                self.assertIn(name, got["why"])
                self.assertIn("not a live bar", got["why"])

    def test_every_bar_name_can_be_written(self):
        got = self.compare(expect={name: 0 for name in reports.BARS})
        self.assertEqual(len(got["bars"]), len(reports.BARS))

    def assert_not_compared(self, got, words):
        self.assertFalse(got["compared"], got)
        self.assertIn(words, got["why"])

    def test_each_reason_not_to_compare(self):
        other = changesets.Change("change-06", "https://example.org/a", "MIT", "b" * 40, (DEFECT,))
        cases = [
            ("not for a live run", {"runType": "synthetic"}),
            ("no measured date", {"measured": "not yet measured"}),
            ("no measured date", {"measured": "2026-13-45"}),
            ("no bars", {"expect": {}}),
            ("not a number", {"expect": {"max_clean_false_positives": "1"}}),
            ("not a live bar", {"expect": {"bugs_found_of_38": 3}}),
            ("needs 'changes'", {"metadata": {}}),
            ("differ from the change list", {"metadata": {"changes": [listed(other)]}}),
            ("were counted on", {"metadata": {"changes": [listed(BUGGY)]}}),
        ]
        for words, over in cases:
            with self.subTest(words=words, over=over):
                self.assert_not_compared(self.compare(**over), words)

    def test_a_clean_control_bar_is_not_compared_when_the_run_reviews_no_clean_change(self):
        # The clean count is always 0 when no clean change was reviewed, so "at most 0" would pass without testing anything.
        raised = reports.totals([BUGGY], [one(BUGGY, finding(), finding(50, "d"), finding(70, "e"))], 1)
        self.assertEqual(raised["clean_false_positives"], 0.0)
        got = self.compare(changes=(BUGGY,), before=raised, after=raised, metadata={"changes": [listed(BUGGY)]},
                           expect={"max_clean_false_positives": 0})
        self.assert_not_compared(got, "reviews no clean change")
        self.assertNotIn("passed", got)

    def test_the_same_bar_is_compared_when_a_clean_change_is_among_those_reviewed(self):
        both = [BUGGY, CLEAN]
        totals = reports.totals(both, [one(BUGGY, finding()), one(CLEAN)], 1)
        got = self.compare(changes=both, before=totals, after=totals, metadata={"changes": [listed(BUGGY), listed(CLEAN)]},
                           expect={"max_clean_false_positives": 0})
        self.assertEqual((got["compared"], got["passed"]), (True, True))

    def test_only_a_complete_run_is_compared(self):
        for status in ("incomplete", "stopped", "could-not-start"):
            self.assert_not_compared(self.compare(status=status), status)

    def test_a_count_that_may_be_short_is_not_compared(self):
        # A run that lost a reviewer is complete, but what it raised may be missing, so a bar on it would pass for a result.
        short = reports.totals([CLEAN], [one(CLEAN, partial=True)], 1)
        self.assertTrue(short["partial"])
        self.assert_not_compared(self.compare(after=short), "may be short")
        self.assert_not_compared(self.compare(before=short, after=None), "may be short")

    def test_totals_that_were_not_counted_are_not_compared(self):
        self.assert_not_compared(self.compare(after=reports.not_scored("short")), "short")

    def test_no_file_and_a_broken_one(self):
        self.assert_not_compared(
            reports.compare_baselines(self.config, "complete", [CLEAN], self.before, None), "no baselines file")
        self.config.with_name("mine.baselines.json").write_text("{", encoding="utf-8")
        self.assert_not_compared(
            reports.compare_baselines(self.config, "complete", [CLEAN], self.before, None), "cannot be read")


class TextTests(unittest.TestCase):
    def test_what_a_model_wrote_stays_on_one_line(self):
        said = reports.one_line("bad\n# heading\r\n\x1b[2J end")
        self.assertEqual(said, "bad # heading  [2J end")  # the escape character became a space
        self.assertTrue(said.isprintable())
        self.assertEqual(len(reports.one_line("a" * 1000, 20)), 23)

    def test_a_count_that_was_not_made_reads_as_not_counted_never_as_nothing_found(self):
        self.assertEqual(reports.score_text(reports.not_scored("it broke")), "not counted (it broke)")
        self.assertEqual(reports.score_text(None), "no verifier stage")
        self.assertIn("(PARTIAL)", reports.score_text(reports._raised([], BUGGY, True)))
        self.assertEqual(reports.score_text(reports._raised([finding()], CLEAN, False)), "1 finding(s); clean false positives 1")


class DeletedFileTests(unittest.TestCase):
    GONE = {"file": "old.py", "line_start": 0, "line_end": 0, "class": "c", "claim": "x", "failing_input": "i", "quote": "q",
            "reviewers": ["r1"], "deleted": True, "alternates": [{"line_start": 0, "line_end": 0, "claim": "y", "failing_input": "",
                                                                  "quote": "q", "reviewers": ["r2"]}]}

    def test_a_finding_on_a_deleted_file_is_shown_with_no_line(self):
        self.assertEqual(reports.where(self.GONE), "old.py (deleted)")
        self.assertEqual(reports.where({"file": "a.py", "line_start": 0}), "a.py")

    def test_each_of_its_claims_says_the_file_was_deleted_and_no_other_finding_gains_a_key(self):
        self.assertEqual([(unit["claim"], unit["deleted"]) for unit in reports.claims_of(self.GONE)], [("x", True), ("y", True)])
        self.assertNotIn("deleted", reports.claims_of({"file": "a.py", "line_start": 1, "line_end": 1, "claim": "x"})[0])


class EveryFindingIsListedTests(unittest.TestCase):
    """The report is what a person, or a judge, reads to see what was found: nothing is left out of it, and nothing in it
    says a finding found a known defect."""

    def result(self, **over):
        base = {"findings": [], "verification": None, "ungrounded": [], "classification": None}
        base.update(over)
        return base

    def row(self, line, claim, status="confirmed"):
        return {"finding": {"file": "a.py", "line_start": line, "line_end": line, "claim": claim}, "status": status}

    def test_a_rejected_and_a_dropped_finding_are_listed_as_such(self):
        text = "\n".join(reports._feedback_lines(self.result(
            verification=[self.row(10, "stands"), self.row(20, "gone", "rejected")],
            ungrounded=[{"finding": self.row(30, "no quote")["finding"], "reason": "quote not in the file"}]), False))
        self.assertIn("a.py:10 (confirmed) stands", text)
        self.assertIn("Rejected by verification:\n- a.py:20 gone", text)
        self.assertIn("Dropped as ungrounded:\n- a.py:30 no quote (quote not in the file)", text)

    def test_a_classified_finding_shows_its_entry_level_and_average_and_credits_nothing(self):
        row = dict(self.row(108, "`save_manifest` does not handle an exception"), status="classified", verification="confirmed",
                   entry="F5", level="high", confidence=0.61, note="")
        row["finding"]["line_end"] = 479
        lines = reports._feedback_lines(self.result(classification=[row]), False)
        self.assertEqual(lines[0], "Classified:")
        self.assertIn("a.py:108-479 (confirmed) `save_manifest` does not handle an exception -> F5 [high], average probability 0.61",
                      lines[1])
        for word in ("found", "missed", "credited", "hit"):
            self.assertNotIn(word, "\n".join(lines).replace("`save_manifest` does not handle an exception", ""))

    def test_a_finding_dropped_as_ungrounded_is_listed_once_when_no_verifier_ran(self):
        # No verification and no classification: the combined findings are listed, and so is what grounding dropped.
        kept, dropped = self.row(10, "stays")["finding"], self.row(30, "no quote")["finding"]
        lines = reports._feedback_lines(self.result(
            findings=[kept, dropped], ungrounded=[{"finding": dropped, "reason": "quote not in the file"}]), False)
        text = "\n".join(lines)
        self.assertEqual(text.count("no quote"), 1)
        self.assertIn("Findings, as the reasoning stage combined them:\n- a.py:10 stays", text)
        self.assertIn("Dropped as ungrounded:\n- a.py:30 no quote", text)

    def test_nothing_raised_says_none(self):
        self.assertEqual(reports._feedback_lines(self.result(), False), ["Findings, as the reasoning stage combined them:", "- none"])


class EveryClaimIsListedTests(unittest.TestCase):
    """A merged finding can hold several claims, and grounding drops one claim at a time. With no verifier the report lists
    the combined findings, so each claim has to be listed once, and a dropped claim must not hide a standing one that only
    looks like it. These run the real path: merge, ground, `finding_to_dict`, then the report's listing."""

    FILE = "def save(path, data):\n    open(path).write(data)\n"
    GOOD, BAD = "open(path).write(data)", "with open(path) as fh: fh.write(data)"  # the second is not in FILE
    CLAIM = "save does not handle an exception from open"

    def raised(self, reviewer, claim, quote, cls="error-handling", failing_input="any"):
        return Finding(file="a.py", line_start=1, line_end=2, cls=cls, claim=claim, failing_input=failing_input,
                       reviewers=(reviewer,), quote=quote)

    def sections(self, *raised):
        """`(listed, dropped)`: the lines under "Findings, as the reasoning stage combined them" and under "Dropped"."""
        merged = [item for group in collect_findings(raised) for item in group.findings]
        _grounded, ungrounded = ground_findings(merged, lambda name: self.FILE if name == "a.py" else None)
        result = {"findings": [finding_to_dict(item) for item in merged], "verification": None, "classification": None,
                  "ungrounded": [{"finding": finding_to_dict(item.finding), "reason": item.reason} for item in ungrounded]}
        lines = reports._feedback_lines(result, False)
        cut = lines.index("Dropped as ungrounded:") if "Dropped as ungrounded:" in lines else len(lines)
        return [line for line in lines[1:cut] if line != "- none"], lines[cut + 1:]

    def test_the_same_claim_with_one_good_quote_and_one_bad_lists_the_standing_one(self):
        # Reviewers r1 and r2 make one claim at the same lines; only r1's quote is in the file. They merge into one finding
        # with an alternate, and grounding drops r2's claim. The standing claim must not go with it.
        for order in ((self.GOOD, self.BAD), (self.BAD, self.GOOD)):
            with self.subTest(good_first=order[0] == self.GOOD):
                listed, dropped = self.sections(self.raised("r1", self.CLAIM, order[0]), self.raised("r2", self.CLAIM, order[1]))
                self.assertEqual((len(listed), len(dropped)), (1, 1), (listed, dropped))

    def test_the_same_claim_with_another_failing_input_is_a_claim_of_its_own(self):
        listed, dropped = self.sections(self.raised("r1", self.CLAIM, self.GOOD, failing_input="an empty path"),
                                        self.raised("r2", self.CLAIM, self.BAD, failing_input="a missing directory"))
        self.assertEqual((len(listed), len(dropped)), (1, 1), (listed, dropped))

    def test_two_findings_of_different_classes_with_one_claim_are_told_apart(self):
        listed, dropped = self.sections(self.raised("r1", self.CLAIM, self.GOOD, cls="error-handling"),
                                        self.raised("r2", self.CLAIM, self.BAD, cls="other"))
        self.assertEqual((len(listed), len(dropped)), (1, 1), (listed, dropped))

    def test_an_alternate_with_a_different_claim_is_listed_with_its_parent(self):
        other = "save ignores the return of write"
        listed, dropped = self.sections(self.raised("r1", self.CLAIM, self.GOOD), self.raised("r2", other, self.GOOD))
        self.assertEqual((len(listed), len(dropped)), (2, 0), (listed, dropped))
        self.assertTrue(any(other in line for line in listed) and any(self.CLAIM in line for line in listed))

    def test_a_standing_alternate_is_listed_when_its_parent_was_dropped(self):
        other = "save ignores the return of write"
        listed, dropped = self.sections(self.raised("r1", self.CLAIM, self.BAD), self.raised("r2", other, self.GOOD))
        self.assertEqual((len(listed), len(dropped)), (1, 1), (listed, dropped))
        self.assertIn(other, listed[0])

    def test_a_claim_given_twice_with_one_copy_dropped_is_listed_once(self):
        # Identical in every field: the dropped copy takes out one listed copy, not both.
        unit = {"file": "a.py", "line_start": 1, "line_end": 2, "class": "c", "claim": "x", "failing_input": "i", "quote": "q",
                "reviewers": ["r1"]}
        lines = reports._feedback_lines({"findings": [unit, dict(unit)], "verification": None, "classification": None,
                                         "ungrounded": [{"finding": dict(unit), "reason": "gone"}]}, False)
        cut = lines.index("Dropped as ungrounded:")
        self.assertEqual([line for line in lines[1:cut]], ["- a.py:1-2 x"])
        self.assertEqual(len(lines) - cut - 1, 1)


class ReviewerTableTests(unittest.TestCase):
    def test_a_failure_with_no_saved_session_is_counted_apart(self):
        demand = SimpleNamespace(stages=[SimpleNamespace(role="reasoning", reviewers=[("a", "m"), ("b", "m")])])
        saved = {"review": "change-01/run-1", "stage": "reasoning", "reviewer": "a", "status": "failed", "seconds": 1.0}
        verdicts = [SimpleNamespace(reviewer=name, status=combining.FAILED) for name in ("a", "b")]
        outcome = SimpleNamespace(unsaved=(), reviews=[SimpleNamespace(
            review=SimpleNamespace(key="change-01/run-1"),
            stages=[SimpleNamespace(stage="reasoning", reviewers=verdicts)])])
        rows = {row["reviewer"]: row for row in reports.reviewer_table(demand, [saved], outcome)}
        self.assertEqual({name: (row["sessions"], row["failed"], row["unsaved"]) for name, row in rows.items()},
                         {"a": (1, 1, 0), "b": (0, 1, 1)})


    def test_a_session_that_ran_and_was_not_saved_has_no_known_count(self):
        ran = SimpleNamespace(reviews=[], unsaved=(("change-01/run-9", "reasoning", "a"),))
        row, shown = self.rows(outcome=ran)
        self.assertEqual((shown, row["requests"]), (["-", "-", "-"], None))
        row, shown = self.rows({"requests": 2, "replies": 2, "readable": 2}, outcome=ran)
        self.assertEqual(shown, ["2+", "2+", "2+"])

    def test_no_reply_at_all_means_none_was_readable(self):
        counts = reports._session_counts({"results": [], "relay_counts": {"requests": 1, "replies": 0}}, "reasoning", "a")
        self.assertEqual(counts, {"requests": 1, "replies": 0, "readable": 0})

    def test_an_understand_row_gives_the_requests_and_replies_of_the_record(self):
        demand = SimpleNamespace(stages=[SimpleNamespace(role="understand", reviewers=[("u", "m")])])
        saved = {"review": "change-01/run-1", "stage": "understand", "reviewer": "u", "status": "usable", "seconds": 1.0,
                 "requests": 22, "replies": 21}
        (row,) = reports.reviewer_table(demand, [saved], None)
        self.assertEqual([reports._count_text(row, key) for key in ("requests", "replies", "readable")], ["22", "21", "-"])
        self.assertEqual(row["uncounted"], {})

    def rows(self, *sessions, outcome=None):
        demand = SimpleNamespace(stages=[SimpleNamespace(role="reasoning", reviewers=[("a", "m")])])
        saved = [{"review": f"change-01/run-{number}", "stage": "reasoning", "reviewer": "a", "status": "failed",
                  "seconds": 1.0, **counts} for number, counts in enumerate(sessions, 1)]
        (row,) = reports.reviewer_table(demand, saved, outcome)
        return row, [reports._count_text(row, key) for key in ("requests", "replies", "readable")]

    def test_counts_are_summed_over_the_sessions_that_give_them(self):
        row, shown = self.rows({"requests": 6, "replies": 5, "readable": 4}, {"requests": 1, "replies": 0, "readable": 0})
        self.assertEqual((shown, row["uncounted"]), (["7", "5", "4"], {}))

    def test_a_row_with_a_session_that_gives_no_count_says_at_least(self):
        row, shown = self.rows({"requests": 6, "replies": 5, "readable": 4}, {})
        self.assertEqual((shown, row["uncounted"]),
                         (["6+", "5+", "4+"], {"requests": 1, "replies": 1, "readable": 1}))

    def test_a_count_no_session_gives_is_not_known_rather_than_0(self):
        row, shown = self.rows({})
        self.assertEqual((shown, row["requests"]), (["-", "-", "-"], None))

    def test_0_beside_a_session_that_is_not_counted_is_not_shown_as_0(self):
        row, shown = self.rows({"requests": 0, "replies": 0, "readable": 0}, {})
        self.assertEqual((shown, row["replies"]), (["-", "-", "-"], None))

    def test_a_reviewer_with_no_session_asked_nothing(self):
        _row, shown = self.rows()
        self.assertEqual(shown, ["0", "0", "0"])


class SessionFileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.sessions = self.folder / "findings" / "change-01" / "run-1" / "sessions"
        self.sessions.mkdir(parents=True)

    def save(self, name, result):
        (self.sessions / name).write_text(json.dumps({
            "request": {"review": "change-01/run-1", "stage": "reasoning", "reviewer": "r1", "model": "m"},
            "result": result, "error": None, "verdict": {"status": "usable", "reason": ""}}), encoding="utf-8")

    def test_counts_and_time_are_read_from_a_saved_result(self):
        self.save("a.json", {"elapsed_seconds": 4.5, "results": [{"reasoning": {"reviewers": [
            {"name": "r1", "requests": 3, "replies": 2, "readable": 1}]}}]})
        got, problems = reports.read_sessions(self.folder)
        self.assertEqual((got[0]["requests"], got[0]["readable"], got[0]["seconds"], problems), (3, 1, 4.5, []))

    def test_any_shape_out_of_a_container_is_taken(self):
        for number, result in enumerate((None, "text", {"results": "no"}, {"results": [1]},
                                         {"results": [{"reasoning": {"reviewers": [None]}}]})):
            self.save(f"{number}.json", result)
        got, problems = reports.read_sessions(self.folder)
        self.assertEqual((len(got), problems), (5, []))
        self.assertNotIn("requests", got[0])

    def test_a_session_with_no_review_result_is_counted_from_the_relays_record(self):
        self.save("a.json", {"elapsed_seconds": 600.0, "results": [], "relay_counts": {"requests": 6, "replies": 5}})
        got, _problems = reports.read_sessions(self.folder)
        self.assertEqual((got[0]["requests"], got[0]["replies"]), (6, 5))
        self.assertNotIn("readable", got[0])  # the record cannot say what the reviewer could read

    def test_a_record_with_no_requests_is_a_true_0(self):
        self.save("a.json", {"results": [], "relay_counts": {"requests": 0, "replies": 0}})
        got, _problems = reports.read_sessions(self.folder)
        self.assertEqual((got[0]["requests"], got[0]["replies"], got[0]["readable"]), (0, 0, 0))

    def test_the_saved_review_result_is_used_before_the_record(self):
        self.save("a.json", {"relay_counts": {"requests": 9, "replies": 9}, "results": [{"reasoning": {"reviewers": [
            {"name": "r1", "requests": 3, "replies": 2, "readable": 1}]}}]})
        got, _problems = reports.read_sessions(self.folder)
        self.assertEqual((got[0]["requests"], got[0]["replies"], got[0]["readable"]), (3, 2, 1))

    def test_a_file_that_cannot_be_read_is_said(self):
        (self.sessions / "broken.json").write_text("{", encoding="utf-8")
        got, problems = reports.read_sessions(self.folder)
        self.assertEqual(got, [])
        self.assertIn("broken.json", problems[0])

    def test_a_file_that_may_not_be_looked_at_is_said_not_dropped(self):
        self.save("denied.json", None)
        # What Python 3.14 answers when the file's stat is refused, and then what reading it does.
        with mock.patch.object(Path, "is_file", return_value=False), \
                mock.patch.object(Path, "read_text", side_effect=PermissionError("denied")):
            got, problems = reports.read_sessions(self.folder)
        self.assertEqual((got, len(problems)), ([], 1))
        self.assertIn("denied.json", problems[0])


class UnderstandingTextTests(unittest.TestCase):
    ANSWER = {"answer": "it prints y\nnow", "status": "STATED", "checked": False}

    def test_each_answer_is_one_line_and_an_unchecked_one_says_so(self):
        section = {"groups": [{"number": 1, "files": ["a.py"], "failed": False, "before": None,
                               "differences": [{"number": 2, "now": self.ANSWER, "intended": None, "relied_on": None}]}]}
        lines = reports.understanding_lines(section)
        self.assertIn("  - before: no answer saved", lines)
        self.assertIn("  - difference 2, now: [STATED] it prints y now (unchecked)", lines)

    def test_merged_answers_name_their_reviewers_and_a_disputed_difference_says_so(self):
        now = {"answer": "one", "checked": True, "reviewer": "a", "also": [{"answer": "two", "checked": True, "reviewer": "b"}]}
        only = {"answer": "three", "checked": True, "reviewer": "a", "also": []}
        section = {"groups": [{"number": 1, "files": ["a.txt"], "failed": False, "before": None, "differences": [
            {"number": 1, "now": now, "intended": None, "relied_on": None, "given_by": ["a", "b"], "disputed": False},
            {"number": 2, "now": only, "intended": None, "relied_on": None, "given_by": ["a"], "disputed": True}]}]}
        lines = reports.understanding_lines(section)
        self.assertIn("  - difference 1, now: one (by a) / two (by b)", lines)
        self.assertIn("  - difference 2 (only a gave it), now: three (by a)", lines)

    def test_a_review_the_stage_gave_nothing_shows_nothing(self):
        self.assertEqual(reports.understanding_lines(None), [])

    def test_the_stages_requests_are_not_counted_as_none(self):
        demand = SimpleNamespace(stages=[SimpleNamespace(role="understand", reviewers=[("u", "m")])])
        saved = {"review": "change-01/run-1", "stage": "understand", "reviewer": "u", "status": "usable", "seconds": 2.0}
        (row,) = reports.reviewer_table(demand, [saved], None)
        self.assertEqual((row["sessions"], row["requests"], row["seconds"]), (1, None, 2.0))


if __name__ == "__main__":
    unittest.main()
