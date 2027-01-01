"""Tests of the harness orchestrator's combining half (`harness/orchestrator/orchestrator_combine.py`): which sessions can
be used, and how a stage's usable results become one. Every results file here is built with the real
`reviewer_files_lib` section functions and every session result is the driver's own `RunResult`, so neither format can
drift. No network, Docker or LM Studio.
"""

import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _directory in (TESTS_DIR, REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator", REPO_ROOT / "harness" / "pi"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import orchestrator_combine as combine  # noqa: E402
import reviewer_files_lib as files  # noqa: E402
from classifier_reviewer_lib import (  # noqa: E402
    MAX_CLASSIFIED_FINDINGS,
    Classification,
    ClassificationReview,
    Classified,
    ClassifierResult,
    Rating,
)
from codebase_reviewer_config_lib import Reviewer, RubricEntry  # noqa: E402
from pi_session_lib import RunResult  # noqa: E402
from reasoning_reviewer_lib import Alternate, Finding, ReasoningReview, ReplyCount, ReviewerResult  # noqa: E402
from reviewer_scheduler_lib import ReviewerOutcome  # noqa: E402
from verifier_reviewer_lib import (  # noqa: E402
    DeletedFileText,
    CONFIRMED,
    DISPUTED,
    MAX_VERIFIED_FINDINGS,
    REJECTED,
    UNCHECKED,
    Decision,
    Ungrounded,
    VerificationReview,
    Verified,
    VerifierResult,
)

REVIEW_ID = "run-1"
RUBRIC = (RubricEntry("injection", "high", "input reaches a shell", 0.6),
          RubricEntry("wrong-result", "moderate", "wrong data", 0.5))


def finding(claim="adds one too many", quote="x = x + 2", line=3, file="a.py", cls="output", alternates=()) -> Finding:
    return Finding(file=file, line_start=line, line_end=line, cls=cls, claim=claim, failing_input="x=1",
                   reviewers=("general",), alternates=tuple(alternates), quote=quote)


def counts(requests=1, replies=1, unreadable=0) -> ReplyCount:
    return ReplyCount(requests, replies, unreadable)


def outcome(role, name, value=None, error=None) -> ReviewerOutcome:
    reviewer = Reviewer(name=name, model="m", prompt="p", active=True, roles=(role,), load_on_demand=False)
    return ReviewerOutcome(role=role, reviewer=reviewer, value=value, error=error)


def reasoning(name="r", findings=(), problems=(), replies=None, error=None) -> dict:
    value = ReviewerResult(reviewer=name, findings=list(findings), chunks=1, counts=replies or counts())
    return files.reasoning_section(ReasoningReview(
        outcomes=[outcome("reasoning", name, None if error else value, error)], errors=list(problems)))


def verifier(name="v", findings=(), verdicts=None, gave_up=(), problems=(), replies=None, error=None, ungrounded=(),
             warnings=()) -> dict:
    """A verifier session's section. `verdicts` is `{position: "confirmed" or "rejected"}`. With no findings there is no
    reviewer entry, as the review tool leaves it."""
    decisions = {position: Decision(name, verdict, "in", "out", "why") for position, verdict in (verdicts or {}).items()}
    value = VerifierResult(reviewer=name, decisions=decisions, limit_hit=set(gave_up), counts=replies or counts())
    outcomes = [outcome("verifier", name, None if error else value, error)] if findings else []
    return files.verifier_section(VerificationReview(
        verified=[Verified(item, UNCHECKED) for item in findings], ungrounded=list(ungrounded), outcomes=outcomes,
        errors=list(problems), warnings=list(warnings)))


def classifier(name="c", findings=(), probabilities=None, problems=(), replies=None, error=None) -> dict:
    """A classifier session's section. `probabilities` is `{position: (injection, wrong-result)}`."""
    answers = {
        position: Classification(name, tuple(Rating(entry.name, value) for entry, value in zip(RUBRIC, values, strict=True)))
        for position, values in (probabilities or {}).items()
    }
    value = ClassifierResult(reviewer=name, answers=answers, counts=replies or counts())
    return files.classifier_section(ClassificationReview(
        classified=[Classified(item, UNCHECKED, CONFIRMED) for item in findings],
        outcomes=[outcome("classifier", name, None if error else value, error)], errors=list(problems)))


def session(stage, section, review_id=REVIEW_ID, **over) -> RunResult:
    """The driver's result of a session that passed, holding one results file with `section`."""
    results = {"version": files.RESULTS_VERSION, "type": stage, "run_id": "abc", "review_id": review_id, stage: section}
    values = dict(review_type=stage, stopped_by="completed", review_calls=1, results=[results])
    values.update(over)
    return RunResult(**values)


def judge(stage, result, name=None, **over) -> combine.SessionVerdict:
    return combine.judge_session(stage, name or stage[0], REVIEW_ID, result, **over)


def usable(stage, section, name=None) -> combine.SessionVerdict:
    verdict = judge(stage, session(stage, section), name)
    assert verdict.status == combine.USABLE, verdict.reason
    return verdict


class Failing(unittest.TestCase):
    def assertFailed(self, verdict, words):
        self.assertEqual(verdict.status, combine.FAILED, verdict.reason)
        self.assertIn(words, verdict.reason)
        self.assertIsNone(verdict.section)


class ASessionThatDidNotPass(Failing):
    def test_a_runner_that_raised(self):
        self.assertFailed(judge("reasoning", None, error="SessionError: no image"), "no image")

    def test_a_runner_that_returned_nothing(self):
        self.assertFailed(judge("reasoning", None), "returned nothing")

    def test_any_exit_status_but_zero_even_with_good_results(self):
        good = reasoning(findings=[finding()])
        for over, words in (
            ({"stopped_by": "timeout"}, "ended: timeout, exit status 3"),
            ({"stopped_by": "turns"}, "ended: turns"),
            ({"stopped_by": "aborted"}, "exit status 1"),
            ({"failures": ["the container may be left behind"]}, "may be left behind"),
            ({"call_errors": ["a review call that ran was not this session's: type"]}, "was not this session's"),
            ({"review_calls": 0}, "exit status 1"),
        ):
            with self.subTest(over=over):
                self.assertFailed(judge("reasoning", session("reasoning", good, **over), "r"), words)

    def test_every_review_call_errored_says_what_the_tool_said(self):
        result = session("reasoning", reasoning(), review_errors=1,
                         review_text="Error: model 'm' is not loaded\nmore")
        verdict = judge("reasoning", result, "r")
        self.assertFailed(verdict, "every review call returned an error")
        self.assertIn("Error: model 'm' is not loaded", verdict.reason)

    def test_a_session_ended_by_a_stop_is_stopped_not_failed(self):
        result = session("reasoning", reasoning(), stopped_by="stopped")
        self.assertEqual(judge("reasoning", result, "r", stop_asked=True).status, combine.STOPPED)

    def test_a_session_that_says_stopped_when_nothing_asked_for_it_failed(self):
        self.assertFailed(judge("reasoning", session("reasoning", reasoning(), stopped_by="stopped"), "r"), "stopped")

    def test_a_session_that_finished_before_the_stop_is_still_usable(self):
        verdict = judge("reasoning", session("reasoning", reasoning()), "r", stop_asked=True)
        self.assertEqual(verdict.status, combine.USABLE)


class TheResultsFile(Failing):
    def test_no_results_file_of_the_stage(self):
        self.assertFailed(judge("reasoning", session("reasoning", reasoning(), results=[]), "r"), "no results file")
        other = session("verifier", verifier())
        self.assertFailed(judge("reasoning", other, "r"), "no results file of the reasoning review")

    def test_two_results_files_fail_the_reviewer_even_when_they_agree(self):
        one = session("reasoning", reasoning(findings=[finding()]))
        one.results = one.results * 2
        self.assertFailed(judge("reasoning", one, "r"), "2 results files")

    def test_another_reviews_results_file(self):
        result = session("reasoning", reasoning(), review_id="someone-else")
        self.assertFailed(judge("reasoning", result, "r"), "review ID differs")

    def test_with_no_review_id_asked_for_none_is_checked(self):
        result = session("reasoning", reasoning(), review_id="anything")
        self.assertEqual(combine.judge_session("reasoning", "r", "", result).status, combine.USABLE)

    def test_a_file_without_the_stages_section(self):
        result = session("reasoning", reasoning())
        del result.results[0]["reasoning"]
        self.assertFailed(judge("reasoning", result, "r"), "has no reasoning section")


class TheReviewersEntry(Failing):
    def test_an_entry_with_an_error(self):
        verdict = judge("reasoning", session("reasoning", reasoning(error="every request failed")), "r")
        self.assertFailed(verdict, "every request failed")

    def test_requests_and_no_readable_reply(self):
        for replies in (counts(2, 2, 2), counts(2, 0, 0)):
            with self.subTest(replies=replies):
                section = reasoning(replies=replies, problems=["unreadable"])
                self.assertFailed(judge("reasoning", session("reasoning", section), "r"), "no readable reply")

    def test_one_readable_reply_is_enough(self):
        section = reasoning(replies=counts(3, 3, 2), problems=["chunk 2/3: the reply was not JSON"])
        self.assertEqual(usable("reasoning", section, "r").status, combine.USABLE)

    def test_a_reviewer_that_found_nothing_is_a_usable_result(self):
        verdict = usable("reasoning", reasoning(), "r")
        self.assertEqual(combine.combine_reasoning([verdict]), [])

    def test_no_entry_for_the_reviewer_asked(self):
        for stage, section in (
            ("reasoning", reasoning(name="someone")),
            ("verifier", verifier(name="someone", findings=[finding()])),
            ("classifier", classifier(name="someone", findings=[finding()])),
        ):
            with self.subTest(stage=stage):
                self.assertFailed(judge(stage, session(stage, section), "expected"), "no entry")

    def test_a_classifier_with_no_entry_and_no_findings_still_failed(self):
        section = classifier()
        section["reviewers"] = []
        self.assertFailed(judge("classifier", session("classifier", section), "c"), "no entry")

    def test_a_verifier_with_nothing_grounded_has_no_entry_and_is_usable(self):
        section = verifier(ungrounded=[Ungrounded(finding(), "its quote is not in a.py")])
        self.assertEqual(section["reviewers"], [])
        verdict = usable("verifier", section, "v")
        self.assertIsNone(verdict.entry)
        verified, ungrounded = combine.combine_verification([verdict])
        self.assertEqual((verified, [item.reason for item in ungrounded]), ([], ["its quote is not in a.py"]))

    def test_two_entries_for_one_reviewer(self):
        section = reasoning()
        section["reviewers"] *= 2
        self.assertFailed(judge("reasoning", session("reasoning", section), "r"), "more than one entry")


class DataOfTheWrongShape(Failing):
    def broken(self, stage, section, change, name):
        change(section)
        self.assertFailed(judge(stage, session(stage, section), name), "do not have the expected shape")

    def test_reasoning(self):
        for label, change in (
            ("no reviewers", lambda s: s.pop("reviewers")),
            ("no counts", lambda s: s["reviewers"][0].pop("requests")),
            ("a finding with no claim", lambda s: s["reviewers"][0]["findings"][0].pop("claim")),
            ("a finding that is text", lambda s: s["reviewers"][0].update(findings=["text"])),
            ("errors that are not text", lambda s: s.update(errors=[1])),
            ("no warnings", lambda s: s.pop("warnings")),
        ):
            with self.subTest(label):
                self.broken("reasoning", reasoning(findings=[finding()]), change, "r")

    def test_verifier(self):
        for label, change in (
            ("a position past the list", lambda s: s["reviewers"][0]["decisions"][0].update(finding=1)),
            ("a negative position", lambda s: s["reviewers"][0]["decisions"][0].update(finding=-1)),
            ("a position that is a bool", lambda s: s["reviewers"][0]["decisions"][0].update(finding=False)),
            ("another verdict", lambda s: s["reviewers"][0]["decisions"][0].update(verdict="maybe")),
            ("no gave_up", lambda s: s["reviewers"][0].pop("gave_up")),
            ("gave_up past the list", lambda s: s["reviewers"][0].update(gave_up=[7])),
            ("no findings", lambda s: s.pop("findings")),
            ("a broken ungrounded item", lambda s: s.update(ungrounded=[{"reason": "x"}])),
        ):
            with self.subTest(label):
                self.broken("verifier", verifier(findings=[finding()], verdicts={0: CONFIRMED}), change, "v")

    def test_classifier(self):
        for label, change in (
            ("a probability that is text", lambda s: s["reviewers"][0]["answers"][0]["probabilities"][0].update(probability="1")),
            ("a position past the list", lambda s: s["reviewers"][0]["answers"][0].update(finding=5)),
            ("no entry name", lambda s: s["reviewers"][0]["answers"][0]["probabilities"][0].pop("entry")),
        ):
            with self.subTest(label):
                self.broken("classifier", classifier(findings=[finding()], probabilities={0: (0.9, 0.1)}), change, "c")

    def test_a_result_that_is_not_a_run_result(self):
        self.assertFailed(judge("reasoning", object()), "do not have the expected shape")

    def test_each_answer_has_to_rate_every_rubric_entry_once(self):
        names = [entry.name for entry in RUBRIC]

        def judged(change):
            section = classifier(findings=[finding()], probabilities={0: (0.9, 0.1)})
            change(section["reviewers"][0]["answers"][0]["probabilities"])
            return judge("classifier", session("classifier", section), "c", rubric=names)

        self.assertEqual(judged(lambda ratings: ratings.reverse()).status, combine.USABLE)
        for label, change in (
            ("one left out", lambda ratings: ratings.pop()),
            ("none", lambda ratings: ratings.clear()),
            ("one twice", lambda ratings: ratings.append(dict(ratings[0]))),
            ("one the rubric does not have", lambda ratings: ratings[0].update(entry="other")),
        ):
            with self.subTest(label):
                self.assertFailed(judged(change), "each entry of the rubric once")

    def test_a_classifier_that_lists_other_findings_than_it_was_given(self):
        section = classifier(findings=[finding("other")], probabilities={0: (0.9, 0.1)})
        verdict = judge("classifier", session("classifier", section), "c", given=[finding("asked")])
        self.assertFailed(verdict, "other findings than it was given")


class TooLargeALineNumber(unittest.TestCase):
    """The reply parser takes any line number; reading one back from a file does not."""

    HUGE = 10**12

    def test_a_reasoning_finding_and_its_alternate_are_capped_and_combine(self):
        other = Alternate("another", "y=2", ("general",), self.HUGE, self.HUGE + 1, "y")
        raised = Finding("a.py", self.HUGE, self.HUGE, "output", "claim", "", ("general",), (other,), "x")
        verdict = usable("reasoning", reasoning(findings=[raised]), "r")
        [merged] = combine.combine_reasoning([verdict])
        self.assertEqual((merged.line_start, merged.line_end), (files.MAX_LINE_NUMBER, files.MAX_LINE_NUMBER))
        self.assertEqual(merged.alternates[0].line_end, files.MAX_LINE_NUMBER)

    def test_an_ungrounded_finding_is_capped_too(self):
        section = verifier(ungrounded=[Ungrounded(finding(line=self.HUGE), "no quote")])
        _verified, [dropped] = combine.combine_verification([usable("verifier", section, "v")])
        self.assertEqual(dropped.finding.line_start, files.MAX_LINE_NUMBER)

    def test_the_saved_data_is_not_changed(self):
        section = reasoning(findings=[finding(line=self.HUGE)])
        usable("reasoning", section, "r")
        self.assertEqual(section["reviewers"][0]["findings"][0]["line_start"], self.HUGE)


class CombiningVerifiers(unittest.TestCase):
    FINDINGS = [finding("one"), finding("two", line=5), finding("three", line=7), finding("four", line=9)]

    def pair(self, first: dict, second: dict, findings=None, **second_over):
        findings = findings or self.FINDINGS
        return [usable("verifier", verifier("v1", findings, first), "v1"),
                usable("verifier", verifier("v2", findings, second, **second_over), "v2")]

    def test_each_status(self):
        verified, _ = combine.combine_verification(self.pair(
            {0: CONFIRMED, 1: REJECTED, 2: CONFIRMED}, {0: CONFIRMED, 1: REJECTED, 2: REJECTED}))
        self.assertEqual([item.status for item in verified], [CONFIRMED, REJECTED, DISPUTED, UNCHECKED])
        self.assertEqual([item.note for item in verified], ["", "", "", "no verifier gave a usable answer"])
        self.assertEqual([d.reviewer for d in verified[0].decisions], ["v1", "v2"])

    def test_one_verifiers_answer_decides_what_the_other_did_not_answer(self):
        verified, _ = combine.combine_verification(self.pair({0: REJECTED}, {}, self.FINDINGS[:1]))
        self.assertEqual(verified[0].status, REJECTED)

    def test_a_verifier_that_kept_asking_is_said(self):
        verified, _ = combine.combine_verification(self.pair({}, {}, self.FINDINGS[:1], gave_up=[0]))
        self.assertIn("used up its tool calls or its room", verified[0].note)

    def test_findings_over_the_limit_say_so(self):
        many = [finding(f"claim {n}", line=n + 1) for n in range(MAX_VERIFIED_FINDINGS + 1)]
        verified, _ = combine.combine_verification([usable("verifier", verifier("v", many, {}), "v")])
        self.assertEqual(verified[-1].note, "not sent to the verifiers (over the limit)")
        self.assertEqual(verified[-2].note, "no verifier gave a usable answer")

    def test_lists_that_differ_combine_nothing(self):
        first = usable("verifier", verifier("v1", self.FINDINGS[:2], {0: CONFIRMED}), "v1")
        for label, other in (
            ("one fewer", self.FINDINGS[:1]),
            ("another order", self.FINDINGS[1::-1]),
            ("another line", [self.FINDINGS[0], finding("two", line=6)]),
            ("nothing grounded", []),
        ):
            with self.subTest(label):
                second = usable("verifier", verifier("v2", other, {}), "v2")
                with self.assertRaises(combine.VerifierMismatch):
                    combine.combine_verification([first, second])

    def test_dropping_the_verification_passes_the_first_verifiers_findings_on_unchecked(self):
        first = usable("verifier", verifier("v1", self.FINDINGS[:2], {0: CONFIRMED}), "v1")
        second = usable("verifier", verifier("v2", self.FINDINGS[:1], {}), "v2")
        verified, ungrounded = combine.drop_verification([first, second], "they differ")
        self.assertEqual([(item.finding.claim, item.status, item.note) for item in verified],
                         [(claim.claim, UNCHECKED, "they differ") for claim in self.FINDINGS[:2]])
        self.assertEqual(ungrounded, [])

    def test_no_usable_verifier_is_an_error_of_the_caller(self):
        with self.assertRaises(ValueError):
            combine.combine_verification([])


class WhatTheClassifiersAreGiven(unittest.TestCase):
    def test_everything_not_rejected_one_claim_at_a_time_with_its_status(self):
        other = Alternate("also this", "y", ("second",), 4, 4, "y")
        verified = [Verified(finding("a", alternates=[other]), DISPUTED), Verified(finding("b"), REJECTED),
                    Verified(finding("c"), CONFIRMED), Verified(finding("d"), UNCHECKED)]
        given, statuses = combine.classification_inputs(verified)
        self.assertEqual([item.claim for item in given], ["a", "also this", "c", "d"])
        self.assertEqual(statuses, [DISPUTED, DISPUTED, CONFIRMED, UNCHECKED])
        self.assertTrue(all(not item.alternates for item in given))

    def test_all_rejected_leaves_nothing(self):
        self.assertEqual(combine.classification_inputs([Verified(finding(), REJECTED)]), ([], []))


class CombiningClassifiers(unittest.TestCase):
    def test_the_probabilities_are_averaged_against_the_rubric(self):
        listed = [finding("a"), finding("b", line=5), finding("c", line=7)]
        verdicts = [
            usable("classifier", classifier("c1", listed, {0: (0.9, 0.7), 1: (0.1, 0.2)}), "c1"),
            usable("classifier", classifier("c2", listed, {0: (0.5, 0.9), 1: (0.3, 0.2)}), "c2"),
        ]
        first, second, third = combine.combine_classification(
            listed, [CONFIRMED, DISPUTED, UNCHECKED], verdicts, RUBRIC)
        self.assertEqual((first.status, first.entry, first.level, first.verification),
                         ("classified", "injection", "high", CONFIRMED))
        self.assertEqual(first.overlapping, ("wrong-result",))
        self.assertAlmostEqual(first.confidence or 0, 0.7)
        self.assertEqual((second.status, second.verification), ("unclassified", DISPUTED))
        self.assertEqual((third.status, third.note), (UNCHECKED, "no classifier gave a usable answer"))

    def test_findings_over_the_limit_say_so(self):
        many = [finding(f"claim {n}", line=n + 1) for n in range(MAX_CLASSIFIED_FINDINGS + 1)]
        classified = combine.combine_classification(
            many, [CONFIRMED] * len(many), [usable("classifier", classifier("c", many, {}), "c")], RUBRIC)
        self.assertEqual(classified[-1].note, "not sent to the classifiers (over the limit)")

    def test_statuses_must_match_the_findings(self):
        with self.assertRaises(ValueError):
            combine.combine_classification([finding()], [], [], RUBRIC)


class GroundingWithNoVerifier(unittest.TestCase):
    def test_drops_what_is_not_there_corrects_lines_and_leaves_the_rest_unchecked(self):
        text = "a = 1\nb = 2\n"
        raised = [finding("there", "b = 2", line=40), finding("not there", "c = 3"), finding("no quote", "")]
        verified, ungrounded = combine.ground_unverified(raised, lambda path: text)
        self.assertEqual([(v.finding.claim, v.finding.line_start, v.status, v.note) for v in verified],
                         [("there", 2, UNCHECKED, "no verifier is active")])
        self.assertEqual([item.finding.claim for item in ungrounded], ["not there", "no quote"])

    def test_a_finding_on_a_deleted_file_reaches_the_classifiers_marked(self):
        verified, _ = combine.ground_unverified([finding("lost", "b = 2", line=2)], lambda path: DeletedFileText("a = 1\nb = 2\n"))
        findings, _ = combine.classification_inputs(verified)
        self.assertEqual([(f.deleted, f.line_start) for f in findings], [(True, 0)])


class WhetherAStageIsComplete(unittest.TestCase):
    def test_neither_problems_nor_warnings_make_it_incomplete(self):
        warned = usable("verifier", verifier("v", warnings=["some over the limit"]), "v")
        problems, warnings = combine.stage_notes([warned, warned])
        self.assertEqual((problems, warnings), ((), ("some over the limit",)))
        self.assertTrue(combine.StageResult("verifier", combine.COMBINED, (warned,), problems, warnings).complete)
        self.assertTrue(combine.StageResult("verifier", combine.COMBINED, (warned,), ("one unread",)).complete)

    def test_a_failed_reviewer_is_named_and_does_not_make_the_stage_incomplete(self):
        failed = combine.SessionVerdict("v1", combine.FAILED, "timed out")
        problems, _ = combine.stage_notes([failed])
        self.assertEqual(problems, ("reviewer 'v1': timed out",))
        self.assertTrue(combine.StageResult("verifier", combine.COMBINED, (failed,), problems).complete)

    def test_a_stage_with_only_failed_reviewers_is_incomplete(self):
        failed = combine.SessionVerdict("v1", combine.FAILED, "timed out")
        problems, _ = combine.stage_notes([failed])
        self.assertFalse(combine.StageResult("verifier", combine.NO_USABLE_REVIEWER, (failed,), problems).complete)

    def test_each_outcome(self):
        for outcome_name, complete in (
            (combine.COMBINED, True), (combine.NOTHING_TO_CHECK, True), (combine.NO_USABLE_REVIEWER, False),
            (combine.MISMATCH, True), (combine.DEPENDENCY_FAILED, False), (combine.NOT_RUN, False),
        ):
            with self.subTest(outcome_name):
                self.assertEqual(combine.StageResult("verifier", outcome_name).complete, complete)


if __name__ == "__main__":
    unittest.main()
