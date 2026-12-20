"""Tests of the harness's record of found defects (`harness/live-tests/orchestrator_baselines.py`): what a baselines file holds,
how a judged run stands beside one, and when the two are not compared. The command is covered in
`test_harness_orchestrator_cli.py`. No network, Docker or LM Studio.
"""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _directory in (REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator", REPO_ROOT / "harness" / "pi",
                   REPO_ROOT / "harness" / "live-tests", REPO_ROOT / "harness" / "live-tests" / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as changesets  # noqa: E402
import orchestrator_baselines as baselines  # noqa: E402
import orchestrator_config as configs  # noqa: E402
import orchestrator_judge as judging  # noqa: E402
import orchestrator_report as reports  # noqa: E402

BUGGY = {"id": "change-13", "repository": "https://example.org/a", "licence": "MIT", "commit": "a" * 40, "defects": [
    {"id": name, "claim": f"{name} is wrong", "fix": "f" * 40, "message": "Fix it", "lines": {"a.py": ["10"]}} for name in ("F1", "F2")]}
CLEAN = {"id": "change-06", "repository": "https://example.org/a", "licence": "MIT", "commit": "b" * 40, "clean": True, "defects": []}
ENTRIES = [BUGGY, CLEAN]
CHANGES = changesets.parse_change_set({"changes": ENTRIES})


def a_report(change="change-13", runs=3, status="complete", clean_alarms=0.0, model="reasoner"):
    count = {"scored": True, "partial": False, "runs": runs, "claims": 2.0, "clean_false_positives": clean_alarms}
    return {"run": {"folder": "20261219-run", "config": "mine", "status": status, "changes": [change], "runs": runs, "caller": "caller"},
            "totals": {"before": count, "after": count},
            "reviewers": [{"stage": "reasoning", "reviewer": "general", "model": model},
                          {"stage": "reasoning", "reviewer": "second", "model": "other"},
                          {"stage": "verifier", "reviewer": "v", "model": "checker"}]}


def judged(reviews=3, not_judged=0, model="judge", temperature=0, sha="abc", **found):
    """A judge's result: `F1=2` is F1 found in 2 of the `reviews`."""
    return {"model": model, "temperature": temperature, "prompt": {"file": "p.md", "sha256": sha}, "counts": {"not_judged": not_judged},
            "defects": [{"id": name, "change": "change-13", "reviews": reviews, "found": times, "thrown_away": 0,
                         "missed": reviews - times, "not_known": 0} for name, times in found.items()]}


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "mine.baselines.json"

    def recorded(self, report=None, result=None, **over):
        """A file recorded from 3 reviews that found F1 twice and F2 never, unless told otherwise."""
        data = baselines.record(report or a_report(), result or judged(F1=2, F2=0), CHANGES, ENTRIES, measured="2026-12-19",
                                machine="Darwin arm64", builds={"reasoner": "mlx 8bit"})
        data.update(over)
        self.path.write_text(json.dumps(data), encoding="utf-8")
        return data

    def compare(self, report=None, result=None):
        return baselines.compare(self.path, report or a_report(runs=1), result or judged(1, F1=1, F2=0), CHANGES)

    def verdicts(self, *args, **kwargs):
        got = self.compare(*args, **kwargs)
        self.assertTrue(got["compared"], got["why"])
        return {row["id"]: row["verdict"] for row in got["defects"]["defects"]}


class ComparingTests(Base):
    def test_each_defect_is_better_the_same_or_worse_by_the_share_of_reviews_that_found_it(self):
        self.recorded()  # F1 in 2 of 3, F2 in 0 of 3
        for reviews, found, expected in ((3, {"F1": 2, "F2": 0}, ("same", "same")), (6, {"F1": 4, "F2": 0}, ("same", "same")),
                                         (1, {"F1": 1, "F2": 0}, ("better", "same")), (1, {"F1": 0, "F2": 1}, ("worse", "better")),
                                         (3, {"F1": 1, "F2": 0}, ("worse", "same"))):
            with self.subTest(reviews=reviews, found=found):
                self.assertEqual(tuple(self.verdicts(result=judged(reviews, **found)).values()), expected)

    def test_another_model_is_compared_and_both_are_named_because_that_is_what_it_is_for(self):
        self.recorded()
        got = self.compare(a_report(runs=1, model="swapped"))
        self.assertTrue(got["compared"])
        said = "\n".join(baselines.lines(got))
        self.assertIn("models of this run: reasoning: swapped, other; verifier: checker; caller: caller", said)
        self.assertIn("models of the baseline: reasoning: reasoner, other; verifier: checker; caller: caller", said)
        self.assertNotIn("models of", "\n".join(baselines.lines(self.compare())))

    def test_the_lines_give_both_counts_and_warn_when_fewer_reviews_than_the_baseline_made_a_difference(self):
        self.recorded()
        said = "\n".join(baselines.lines(self.compare(result=judged(1, F1=0, F2=0))))
        self.assertIn("F1 (change-13): WORSE, found in 0 of 1 review(s); baseline 2 of 3", said)
        self.assertIn("F2 (change-13): SAME, found in 0 of 1 review(s); baseline 0 of 3", said)
        self.assertIn("a difference may be chance", said)
        self.assertNotIn("may be chance", "\n".join(baselines.lines(self.compare(a_report(), judged(F1=0, F2=0)))))

    def assert_not_compared(self, words, got):
        self.assertFalse(got["compared"], got)
        self.assertIn(words, got["why"])
        self.assertEqual(len(baselines.lines(got)), 1)
        self.assertIn("not compared", baselines.lines(got)[0])

    def test_another_judge_is_refused_whichever_part_of_it_differs(self):
        self.recorded()
        for said, over in (("model", {"model": "another"}), ("temperature", {"temperature": 0.5}), ("promptSha256", {"sha": "def"})):
            with self.subTest(said):
                got = self.compare(result=judged(1, F1=1, F2=0, **over))
                self.assert_not_compared("another judge", got)
                self.assertIn(said, got["why"])
        self.recorded(judge=None)
        self.assert_not_compared("another judge", self.compare())

    def test_a_run_that_is_not_like_the_one_recorded_is_not_compared(self):
        self.recorded()
        unknown = judged(1, F1=1, F2=0)
        unknown["defects"][1].update(missed=0, not_known=1)
        for words, report, result in (("incomplete, not complete", a_report(runs=1, status="incomplete"), None),
                                      ("whether F2 was found is not known", None, unknown),
                                      ("this run was judged on F1", None, judged(1, F1=1)),
                                      ("were counted on change-13", a_report("change-06", runs=1), judged(1))):
            with self.subTest(words):
                self.assert_not_compared(words, self.compare(report, result))

    def test_a_change_list_that_has_moved_on_is_noticed(self):
        data = self.recorded()
        moved = copy.deepcopy(data["metadata"])
        moved["changes"][0]["commit"] = "c" * 40
        self.recorded(metadata=moved)
        self.assert_not_compared("differ from the change list's", self.compare())

    def test_a_file_that_is_missing_broken_or_holds_no_usable_count_is_said(self):
        self.assert_not_compared("no baselines file", self.compare())
        self.path.write_text("{", encoding="utf-8")
        self.assert_not_compared("cannot be read", self.compare())
        for words, over in (("not for a live run", {"runType": "x"}), ("no measured date", {"measured": ""}),
                            ("does not say how often", {"defects": {}}), ("does not say how often", {"defects": [1]})):
            with self.subTest(words=words, over=over):
                self.recorded(**over)
                self.assert_not_compared(words, self.compare())
        for entry in ({"found": 1}, {"found": 2, "reviews": 1}, {"found": 0, "reviews": 0}, {"found": True, "reviews": 1},
                      {"found": -1, "reviews": 3}, {"found": 0.5, "reviews": 1}, 3):
            with self.subTest(entry=entry):
                self.recorded(defects={"F1": entry, "F2": {"found": 0, "reviews": 3}})
                self.assert_not_compared("no usable count for F1", self.compare())

    def test_a_clean_change_is_compared_by_the_findings_raised_on_it(self):
        self.recorded(a_report("change-06", clean_alarms=4 / 3), judged())
        for alarms, expected in ((2.0, "met, 2 per run; baseline at most 2"), (3.0, "NOT met, 3 per run; baseline at most 2")):
            with self.subTest(alarms=alarms):
                got = self.compare(a_report("change-06", runs=1, clean_alarms=alarms), judged(1))
                self.assertEqual((got["compared"], got["defects"]), (True, None))
                self.assertIn(f"max_clean_false_positives: {expected}", baselines.lines(got))


class RecordingTests(Base):
    def test_the_file_holds_the_counts_the_judge_and_what_it_was_measured_with(self):
        data = self.recorded()
        self.assertEqual(data["defects"], {"F1": {"found": 2, "reviews": 3}, "F2": {"found": 0, "reviews": 3}})
        self.assertEqual(data["judge"], {"model": "judge", "temperature": 0, "promptSha256": "abc"})
        self.assertEqual((data["measured"], data["runs"], data["machine"], data["builds"]),
                         ("2026-12-19", 3, "Darwin arm64", {"reasoner": "mlx 8bit"}))
        self.assertEqual(data["model"], "reasoning: reasoner, other; verifier: checker; caller: caller")
        self.assertIn("small sample", data["note"])
        self.assertEqual(data["metadata"], {"changes": [BUGGY]})  # only what the run reviewed
        self.assertNotIn("expect", data)  # a count of findings on clean changes would be 0 whatever the run did

    def test_a_clean_changes_ceiling_is_one_the_run_itself_meets(self):
        for alarms, ceiling in ((0.0, 0), (1.0, 1), (4 / 3, 2)):
            data = self.recorded(a_report("change-06", clean_alarms=alarms), judged())
            self.assertEqual(data["expect"], {"max_clean_false_positives": ceiling})
            self.assertNotIn("defects", data)

    def test_a_run_whose_counts_are_not_whole_is_not_recordable(self):
        unknown = judged(F1=2)
        unknown["defects"][0].update(not_known=1)
        not_counted = a_report("change-06")
        not_counted["totals"] = {"before": reports.not_scored("x"), "after": reports.not_scored("x")}
        self.assertEqual(baselines.not_recordable(a_report(), judged(F1=2, F2=0), CHANGES), "")
        self.assertEqual(baselines.not_recordable(a_report("change-06"), judged(), CHANGES), "")
        for words, report, result in (("not complete", a_report(status="stopped"), judged(F1=2)), ("not judged", a_report(), judged(not_judged=1, F1=2)),
                                      ("F1 was found is not known", a_report(), unknown), ("no known defect", not_counted, judged())):
            with self.subTest(words):
                self.assertIn(words, baselines.not_recordable(report, result, CHANGES))

    def test_the_runs_own_report_leaves_defect_counts_to_the_judge(self):
        self.recorded()
        totals = a_report()["totals"]
        got = reports.compare_baselines(self.path.with_name("mine.json"), "complete", [CHANGES[0]], totals["before"], totals["after"])
        self.assertFalse(got["compared"])
        self.assertIn("`orchestrate.py judge` compares", got["why"])


class ShippedFilesTests(unittest.TestCase):
    """A shipped baselines file that a run of its config could not be compared with would only say so at the end of a live run."""

    def test_each_one_can_still_be_compared_with_a_run_of_its_config(self):
        change_set = changesets.load_change_set()
        for path in sorted(configs.CONFIGS.glob(f"*{configs.BASELINES_SUFFIX}")):
            with self.subTest(path.name):
                config = path.with_name(path.name.removesuffix(configs.BASELINES_SUFFIX) + ".json")
                testing = json.loads(config.read_text(encoding="utf-8"))["testing"]
                settings, why = configs.judge_settings(config)
                self.assertEqual(list(why), [])
                data = json.loads(path.read_text(encoding="utf-8"))
                report = {**a_report(), "run": {**a_report()["run"], "changes": testing["changes"], "runs": 1}}
                result = judging.build({**report, "run": {**report["run"], "config": config.stem, "stages": ["reasoning"]}, "reviews": [
                    {"key": f"{change}/run-1", "change": change, "result": {"complete": True, "findings": [], "verification": None,
                                                                         "ungrounded": [], "classification": None},
                     "scores": {"before": {"scored": True, "partial": False}}} for change in testing["changes"]]},
                    change_set, settings.model, lambda _system, _content: "", settings.prompt, settings.prompt_file,
                    temperature=settings.temperature, expected=settings.findings)
                got = baselines.compare(path, report, result, change_set)
                self.assertEqual((got["compared"], got["why"]), (True, ""))
                self.assertEqual("unknown" in data["builds"].values(), False)


if __name__ == "__main__":
    unittest.main()
