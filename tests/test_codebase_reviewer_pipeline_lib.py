"""Tests of the orchestrator's review pipeline (`libs/codebase_reviewer_pipeline_lib.py`).

The fake session runner is the review tool itself with only the model calls stubbed: each session's one-reviewer file and
findings file go through the real `run_orchestrated` and `results_of`, which build the results with the real
`reviewer_files_lib` section functions, and come back in the driver's own `RunResult`. So the pipeline can be compared
with the all-in-one review of the same config and the same replies. Tests of the model loading it asks for use the real
`ModelDriver` over a fake LM Studio. No network, Docker or LM Studio.
"""

import copy
import dataclasses
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _directory in (TESTS_DIR, REPO_ROOT / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import fake_lmstudio_harness as fake  # noqa: E402
import codebase_reviewer_combine_lib as combine  # noqa: E402
import codebase_reviewer_memory_lib as memory  # noqa: E402
import codebase_reviewer_models_lib as models  # noqa: E402
import codebase_reviewer_pipeline_lib as pipeline  # noqa: E402
import reviewer_files_lib as files  # noqa: E402
import reviewer_orchestrator_lib as review_tool  # noqa: E402
import reviewer_understand_lib as understanding_lib  # noqa: E402
from reviewer_understand_merge_lib import merge_understandings  # noqa: E402
from codebase_reviewer_config_lib import validate_reviewers  # noqa: E402
from fake_lmstudio import FakeLmStudio  # noqa: E402
from lmstudio_model_loader_lib import ModelLoader  # noqa: E402
from pi_session_lib import RunResult  # noqa: E402
from reasoning_reviewer_lib import Finding  # noqa: E402

CALLER = "caller"
HEAD = "0" * 40
BASE = "http://localhost:1234/v1"
# How long a test waits for another thread before it fails rather than hang.
WAIT_SECONDS = 10

FILE_TEXT = "x = 1\ny = 2\nz = 3\nw = 4\n"
DIFF = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,4 +1,4 @@\n+x = 1\n+y = 2\n+z = 3\n+w = 4\n"
VERIFIER_MARKER = "checking ONE reported defect"

RUBRIC = [
    {"name": "injection", "level": "high", "score": 0.6, "definition": "DEF-INJECTION input reaches a shell."},
    {"name": "wrong-result", "level": "moderate", "score": 0.5, "definition": "DEF-WRONG wrong data for valid input."},
]


def raised(claim, quote, line=1, cls="output"):
    """One finding as a reasoning reply names it."""
    return {"file": "a.py", "line_start": line, "line_end": line, "class": cls, "claim": claim,
            "failing_input": "any", "quote": quote}


def doc(*reviewers):
    """A reviewers file. Each item is `(name, role)` or `(name, role, extra keys)`; the model is `m-<name>`."""
    entries = []
    for item in reviewers:
        name, role, *extra = item
        entry = {"name": name, "model": f"m-{name}", "prompt": "look", "active": True, "type": role,
                 "loadOnDemand": True, "contextLength": 8192, "replyFormat": "json"}
        entry.update(extra[0] if extra else {})
        entries.append(entry)
    return {"rubric": copy.deepcopy(RUBRIC), "reviewers": entries}


def supplied_findings(*quotes, statuses=()):
    """The findings a run with no reasoning stage starts from: one for each quote, claimed as "about <quote>"."""
    return files.FindingsInput(
        tuple(Finding("a.py", 1, 1, "output", f"about {quote}", "any", ("fixture",), quote=quote) for quote in quotes),
        statuses)


def demand_of(reviewers_doc, caller=CALLER):
    return memory.demand_from_config(validate_reviewers(copy.deepcopy(reviewers_doc)), caller)


class World:
    """What the models say. Keys are model ids."""

    def __init__(self, findings=None, verdicts=None, probabilities=None):
        self.findings = findings or {}  # model -> the findings it raises, or a string it replies with as it is
        self.verdicts = verdicts or {}  # (model, claim) -> "confirmed" | "rejected" | "garbage"; else confirmed
        self.probabilities = probabilities or {}  # (model, rubric entry name) -> probability; else 0.9

    def complete(self, client, model, system, text, **options):
        if VERIFIER_MARKER not in system:
            said = self.findings.get(model, [])
            return said if isinstance(said, str) else json.dumps({"findings": said})
        verdict = next((value for (who, claim), value in self.verdicts.items() if who == model and claim in text),
                       "confirmed")
        if verdict == "garbage":
            return "I cannot tell."
        return json.dumps({"verdict": verdict, "failing_input": "any", "wrong_result": "1", "reasoning": "because"})

    def probability(self, client, model, system, content, **options):
        entry = next(item["name"] for item in RUBRIC if item["definition"].split()[0] in system + content)
        return self.probabilities.get((model, entry), 0.9)

    def state(self, config, loader, review_root, **over):
        values = dict(config=config, loader=loader, client=object(), repo_root=review_root, head=HEAD, diff=DIFF,
                      max_reviewers=1, complete=self.complete, probability=self.probability,
                      read_file=lambda path: FILE_TEXT if path == "a.py" else None)
        values.update(over)
        return review_tool.RunState(**values)  # pyright: ignore[reportArgumentType]


class Sessions:
    """The fake session runner. `before(request, stop)` runs first and may return a `RunResult` to use instead of
    running the review, or raise."""

    def __init__(self, root, world=None, before=None):
        self.root = Path(root)
        self.world = world or World()
        self.before = before
        self.requests: list = []
        self.log: list = []  # ("start" | "end", review key, reviewer)
        self.active = 0
        self.peak = 0
        self._lock = threading.Lock()

    def __call__(self, request, stop):
        with self._lock:
            self.requests.append(request)
            self.log.append(("start", request.review.key, request.reviewer))
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            instead = self.before(request, stop) if self.before else None
            return instead if instead is not None else self.review(request)
        finally:
            with self._lock:
                self.active -= 1
                self.log.append(("end", request.review.key, request.reviewer))

    def review(self, request):
        config = validate_reviewers(copy.deepcopy(request.reviewers))
        loader = ModelLoader(BASE, http=FakeLmStudio(loaded=[request.model]))
        state = self.world.state(config, loader, self.root)
        if request.findings_file is not None:
            supplied = files.read_findings_file(str(request.findings_file), request.stage)
            review_tool.supply_findings(state, supplied, request.stage)
        text = review_tool.run_orchestrated(state, review_tool.RulesPolicy(request.stage))
        results = review_tool.results_of(
            state, review_type=request.stage, run_id=f"run{len(self.requests)}", review_id=request.review.review_id)
        return RunResult(review_type=request.stage, stopped_by="completed", review_calls=1, review_text=text,
                         results=[json.loads(json.dumps(results))])

    def started(self):
        return [(key, name) for kind, key, name in self.log if kind == "start"]

    def stages_run(self):
        return [request.stage for request in self.requests]


class Driver:
    """A fake model driver. It says every model that still has work is ready, or one model of the earliest stage with
    work (`one_at_a_time`)."""

    def __init__(self, sessions=None, one_at_a_time=False, unavailable=None, ready_errors=None):
        self.sessions = sessions
        self.one_at_a_time = one_at_a_time
        self.unavailable = unavailable or {}
        self.ready_errors = ready_errors or {}  # call number (from 1) -> what that call raises
        self.calls: list = []  # each call's `remaining`
        self.called_while_running: list = []
        self.unload_calls: list = []  # the `remaining` of each call of `unload_finished`
        self.unload_error = None
        self.on_unload = lambda: None

    def unload_finished(self, remaining):
        self.unload_calls.append([set(stage) for stage in remaining])
        self.on_unload()
        if self.unload_error:
            raise self.unload_error

    def next_ready(self, remaining):
        self.calls.append([set(stage) for stage in remaining])
        if self.sessions is not None and self.sessions.active:
            self.called_while_running.append(len(self.calls))
        error = self.ready_errors.get(len(self.calls))
        if error:
            raise error
        wanted = [stage - set(self.unavailable) for stage in self.calls[-1]]
        ready = set().union(*wanted) if wanted else set()
        if self.one_at_a_time:
            ready = set(sorted(next((stage for stage in wanted if stage), set()))[:1])
        return models.Ready(frozenset(ready), dict(self.unavailable))


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.findings_dir = self.root / "findings"
        self.stop = threading.Event()
        self.events: list = []
        self.on_event = lambda message: None
        self.sessions = Sessions(self.root)
        self.driver = Driver(self.sessions)

    def _event(self, message):
        self.events.append(message)
        self.on_event(message)

    def run_it(self, reviewers_doc, reviews=("change-6/run-1",), world=None, before=None, driver=None, demand=None,
               findings_dir=None, **options):
        if world is not None:
            self.sessions.world = world
        self.sessions.before = before
        if driver is not None:
            self.driver = driver
        self.driver.sessions = self.sessions
        chosen = [item if isinstance(item, pipeline.Review) else pipeline.Review(item, item.replace("/", "-"))
                  for item in reviews]
        return pipeline.run_pipeline(
            chosen, reviewers_doc, demand or demand_of(reviewers_doc), self.driver, self.sessions,
            findings_dir or self.findings_dir, stop=self.stop, on_event=self._event, **options)

    def outcomes(self, review):
        return [stage.outcome for stage in review.stages]

    def safe(self):
        self.assertEqual(self.driver.called_while_running, [], "the driver was asked while a session was running")
        self.assertEqual(self.sessions.active, 0)


ALL_STAGES = doc(("r1", "reasoning"), ("v1", "verifier"), ("c1", "classifier"))
ONE_FINDING = World(findings={"m-r1": [raised("x is wrong", "x = 1")]})


class ASessionThatCannotBeSaved(Base):
    def test_it_is_named_in_the_outcome(self):
        (self.findings_dir / "change-6/run-1/sessions/reasoning-01-r1.json").mkdir(parents=True)  # a file cannot go there
        outcome = self.run_it(doc(("r1", "reasoning")))
        self.assertEqual(outcome.unsaved, (("change-6/run-1", "reasoning", "r1"),))
        self.assertEqual(outcome.status, "incomplete")


# ---------------------------------------------------------------------------
# The same results as the all-in-one review
# ---------------------------------------------------------------------------

# `r1` is on demand and listed first; `r2` must already be loaded, so the review tool runs it FIRST. Their findings at line
# 1 merge, and the main claim is whichever came first, so these two orders give different results.
SEVERAL = doc(
    ("r1", "reasoning"), ("r2", "reasoning", {"loadOnDemand": False}), ("r3", "reasoning"),
    ("v1", "verifier"), ("v2", "verifier"), ("c1", "classifier"), ("c2", "classifier"), ("c3", "classifier"),
)
SEVERAL_WORLD = World(
    findings={
        "m-r1": [raised("alpha adds too much", "x = 1"), raised("bravo only here", "z = 3", line=3),
                 raised("charlie is not there", "q = 9", line=2), raised("delta is misplaced", "w = 4", line=40)],
        "m-r2": [raised("echo wrong constant", "x = 1"), raised("foxtrot both reject", "y = 2", line=2, cls="other")],
        "m-r3": [raised("alpha adds too much", "x = 1"), raised("golf nobody answers", "z = 3", line=3, cls="late")],
    },
    verdicts={
        ("m-v1", "bravo"): "confirmed", ("m-v2", "bravo"): "rejected",
        ("m-v1", "foxtrot"): "rejected", ("m-v2", "foxtrot"): "rejected",
        ("m-v1", "golf"): "garbage", ("m-v2", "golf"): "garbage",
    },
    # Floats whose sum depends on the order they are added in.
    probabilities={
        ("m-c1", "injection"): 0.1, ("m-c2", "injection"): 0.2, ("m-c3", "injection"): 0.3,
        ("m-c1", "wrong-result"): 0.7, ("m-c2", "wrong-result"): 0.6, ("m-c3", "wrong-result"): 0.2,
    },
)


class TheSameAsTheAllInOneReview(Base):
    def in_process(self, reviewers_doc, review_type):
        config = validate_reviewers(copy.deepcopy(reviewers_doc))
        resident = [r.model for r in config.reviewers if not r.load_on_demand]
        state = self.sessions.world.state(config, ModelLoader(BASE, http=FakeLmStudio(loaded=resident)), self.root)
        review_tool.run_orchestrated(state, review_tool.RulesPolicy(review_type))
        return state

    def compare(self, reviewers_doc, review_type, world=SEVERAL_WORLD, **over):
        outcome = self.run_it(reviewers_doc, world=world, reader_for=lambda review: lambda path: FILE_TEXT, **over)
        [got] = outcome.reviews
        expected = self.in_process(reviewers_doc, review_type)
        self.assertIsNotNone(expected.reasoning)
        self.assertEqual(list(got.findings),
                         [f for group in expected.reasoning.groups for f in group.findings])  # pyright: ignore
        if review_type != "reasoning":
            self.assertIsNotNone(expected.verification)
            self.assertEqual(list(got.verification or ()), expected.verification.verified)  # pyright: ignore
            self.assertEqual(list(got.ungrounded), expected.verification.ungrounded)  # pyright: ignore
        if review_type == "classifier":
            self.assertIsNotNone(expected.classification)
            self.assertEqual(list(got.classification or ()), expected.classification.classified)  # pyright: ignore
        self.safe()
        return got

    def test_three_stages_with_several_reviewers_each(self):
        got = self.compare(SEVERAL, "classifier")
        # What the case is meant to exercise really happened.
        statuses = {item.finding.claim: item.status for item in got.verification}
        self.assertEqual(statuses["bravo only here"], "disputed")
        self.assertEqual(statuses["foxtrot both reject"], "rejected")
        self.assertEqual(statuses["golf nobody answers"], "unchecked")
        self.assertEqual([item.finding.claim for item in got.ungrounded], ["charlie is not there"])
        self.assertEqual({item.finding.claim: item.finding.line_start for item in got.verification}["delta is misplaced"], 4)
        self.assertNotIn("foxtrot both reject", [item.finding.claim for item in got.classification])
        self.assertTrue(any(item.alternates for item in got.findings))

    def test_the_review_tools_order_is_not_config_order_here_and_it_matters(self):
        got = self.compare(SEVERAL, "classifier")
        self.assertEqual([name for name, _model in demand_of(SEVERAL).stages[0].reviewers], ["r2", "r1", "r3"])
        merged = next(item for item in got.findings if item.alternates)
        self.assertEqual(merged.claim, "echo wrong constant")  # r2's, though r1 is listed first

    def test_reasoning_and_verifier(self):
        reviewers = {**SEVERAL, "reviewers": SEVERAL["reviewers"][:5]}
        got = self.compare(reviewers, "verifier")
        self.assertIsNone(got.classification)

    def test_reasoning_alone(self):
        reviewers = {**SEVERAL, "reviewers": SEVERAL["reviewers"][:3]}
        got = self.compare(reviewers, "reasoning")
        self.assertIsNone(got.verification)

    def test_with_no_verifier_the_findings_are_grounded_before_they_are_classified(self):
        reviewers = {**SEVERAL, "reviewers": SEVERAL["reviewers"][:3] + SEVERAL["reviewers"][5:]}
        got = self.compare(reviewers, "classifier")
        self.assertEqual({item.status for item in got.verification}, {"unchecked"})
        self.assertEqual({item.verification for item in got.classification}, {"unchecked"})
        self.assertEqual([item.finding.claim for item in got.ungrounded], ["charlie is not there"])
        self.assertNotIn("verifier", self.sessions.stages_run())

    def test_an_invented_line_number_fails_nobody(self):
        world = World(findings={"m-r1": [raised("huge", "y = 2", line=10**12)]})
        outcome = self.run_it(ALL_STAGES, world=world)
        [review] = outcome.reviews
        self.assertEqual(outcome.status, "complete")
        self.assertEqual([item.finding.line_start for item in review.verification], [2])


# ---------------------------------------------------------------------------
# What each session is given, and what is saved
# ---------------------------------------------------------------------------


class WhatASessionIsGiven(Base):
    def test_the_stuck_check_goes_to_every_session_for_its_relay(self):
        self.run_it({**copy.deepcopy(SEVERAL), "stuckCheck": {"everyChars": 100}}, world=SEVERAL_WORLD)
        self.assertTrue(self.sessions.requests)
        for request in self.sessions.requests:
            self.assertEqual(request.reviewers["stuckCheck"], {"everyChars": 100})

    def test_a_reviewers_file_with_its_one_entry_not_loaded_on_demand_and_the_rubric_only_for_a_classifier(self):
        reviewers = copy.deepcopy(SEVERAL)
        written = copy.deepcopy(reviewers)
        self.run_it(reviewers, world=SEVERAL_WORLD)
        self.assertEqual(reviewers, written, "the caller's reviewers file was changed")
        self.assertEqual(len(self.sessions.requests), len(written["reviewers"]))
        by_name = {entry["name"]: entry for entry in written["reviewers"]}
        for request in self.sessions.requests:
            with self.subTest(request.reviewer):
                # Only a classifier session holds the rubric (its entries can describe the known defects); the others get an
                # empty one, which the review tool accepts until a classifier is active.
                self.assertEqual(request.reviewers, {
                    "rubric": RUBRIC if request.stage == "classifier" else [],
                    "reviewers": [{**by_name[request.reviewer], "loadOnDemand": False}]})
                validate_reviewers(copy.deepcopy(request.reviewers))
                self.assertEqual(request.model, f"m-{request.reviewer}")
                self.assertEqual(request.review.review_id, "change-6-run-1")

    def test_each_stages_input_file(self):
        self.run_it(SEVERAL, world=SEVERAL_WORLD)
        folder = self.findings_dir / "change-6" / "run-1"
        inputs = {request.stage: request.findings_file for request in self.sessions.requests}
        self.assertEqual(inputs, {"reasoning": None, "verifier": folder / "verifier-input.json",
                                  "classifier": folder / "classifier-input.json"})
        verifying = files.read_findings_file(str(inputs["verifier"]), "verifier")
        self.assertTrue(any(item.alternates for item in verifying.findings), "the verifier's file keeps alternates")
        classifying = files.read_findings_file(str(inputs["classifier"]), "classifier")
        self.assertFalse(any(item.alternates for item in classifying.findings))
        self.assertEqual(set(classifying.statuses), {"confirmed", "disputed", "unchecked"})


class WhatIsSaved(Base):
    def saved(self, name):
        return json.loads((self.findings_dir / "change-6" / "run-1" / "sessions" / name).read_text(encoding="utf-8"))

    def test_every_session_with_its_full_result_and_verdict(self):
        reviewers = doc(("r1", "reasoning"), ("../odd name", "reasoning", {"model": "m-odd"}), ("r3", "reasoning"))

        def before(request, stop):
            if request.reviewer == "r3":
                raise RuntimeError("no container")
            if request.reviewer == "../odd name":
                return RunResult(stopped_by="timeout", stderr_tail=["slow"])

        self.run_it(reviewers, world=ONE_FINDING, before=before)
        sessions = self.findings_dir / "change-6" / "run-1" / "sessions"
        self.assertEqual(sorted(path.name for path in sessions.iterdir()),
                         ["reasoning-01-r1.json", "reasoning-02-..-odd-name.json", "reasoning-03-r3.json"])
        good = self.saved("reasoning-01-r1.json")
        self.assertEqual(good["verdict"], {"status": "usable", "reason": ""})
        self.assertEqual(good["result"]["results"][0]["reasoning"]["reviewers"][0]["name"], "r1")
        self.assertIn("review_text", good["result"])
        self.assertEqual(good["request"]["reviewers"]["reviewers"][0]["loadOnDemand"], False)
        slow = self.saved("reasoning-02-..-odd-name.json")
        self.assertEqual((slow["result"]["stderr_tail"], slow["verdict"]["status"]), (["slow"], "failed"))
        broken = self.saved("reasoning-03-r3.json")
        self.assertEqual((broken["result"], broken["error"]), (None, "RuntimeError: no container"))

    def test_a_sessions_record_is_saved_beside_it_and_not_inside_it(self):
        def before(request, stop):
            return RunResult(stopped_by="timeout", record='{"event": "request"}\n', relay_counts={"requests": 1, "replies": 0})

        self.run_it(doc(("r1.5", "reasoning")), world=ONE_FINDING, before=before)
        sessions = self.findings_dir / "change-6" / "run-1" / "sessions"
        self.assertEqual(sorted(path.name for path in sessions.iterdir()),
                         ["reasoning-01-r1.5.json", "reasoning-01-r1.5.requests.jsonl"])
        self.assertEqual((sessions / "reasoning-01-r1.5.requests.jsonl").read_text(encoding="utf-8"), '{"event": "request"}\n')
        saved = self.saved("reasoning-01-r1.5.json")["result"]
        self.assertNotIn("record", saved)
        self.assertEqual(saved["relay_counts"], {"requests": 1, "replies": 0})

    def test_pis_events_are_saved_for_a_session_that_did_not_pass_and_left_out_for_one_that_did(self):
        events = [{"type": "turn_start"}, {"type": "turn_end"}]
        reviewers = doc(("r1", "reasoning"), ("r2", "reasoning"))

        def before(request, stop):
            if request.reviewer == "r2":
                return RunResult(stopped_by="timeout", events=events)

        original = Sessions.review

        def review_with_events(sessions, request):
            result = original(sessions, request)
            result.events = list(events)
            return result

        with mock.patch.object(Sessions, "review", review_with_events):
            self.run_it(reviewers, world=ONE_FINDING, before=before)
        good, bad = self.saved("reasoning-01-r1.json"), self.saved("reasoning-02-r2.json")
        self.assertEqual((good["verdict"]["status"], bad["verdict"]["status"]), ("usable", "failed"))
        self.assertNotIn("events", good["result"])
        self.assertEqual(bad["result"]["events"], events)

    def test_when_nothing_can_be_saved_the_run_ends_and_says_so(self):
        not_a_folder = self.root / "taken"
        not_a_folder.write_text("a file", encoding="utf-8")
        outcome = self.run_it(ALL_STAGES, reviews=("one", "two"), world=ONE_FINDING, findings_dir=not_a_folder)
        self.assertEqual(outcome.status, "incomplete")
        self.assertIn("cannot save", outcome.error)
        self.assertEqual(self.sessions.stages_run(), ["reasoning"])
        first, second = outcome.reviews
        self.assertEqual(self.outcomes(first), ["combined", "not run", "not run"])
        self.assertEqual([stage.reviewers for stage in first.stages[1:]], [(), ()])
        self.assertEqual(self.outcomes(second), ["not run"] * 3)
        self.safe()

    def test_when_only_the_input_file_cannot_be_written_the_next_stage_does_not_run(self):
        (self.findings_dir / "change-6" / "run-1" / "verifier-input.json").mkdir(parents=True)
        outcome = self.run_it(ALL_STAGES, world=ONE_FINDING)
        self.assertIn("verifier-input.json", outcome.error)
        self.assertEqual(self.sessions.stages_run(), ["reasoning"])
        [review] = outcome.reviews
        self.assertEqual(self.outcomes(review), ["combined", "not run", "not run"])
        self.assertEqual(review.stages[1].reviewers, ())


# ---------------------------------------------------------------------------
# The failure rules
# ---------------------------------------------------------------------------


def fails(*names):
    """A `before` that makes the named reviewers' sessions time out."""
    return lambda request, stop: RunResult(stopped_by="timeout") if request.reviewer in names else None


class WhatEndsEarly(Base):
    def test_everything_usable_is_complete(self):
        outcome = self.run_it(ALL_STAGES, world=ONE_FINDING)
        self.assertEqual((outcome.status, self.outcomes(outcome.reviews[0])), ("complete", ["combined"] * 3))
        self.safe()

    def test_a_failed_reviewer_lets_the_others_carry_on_and_the_run_is_complete(self):
        reviewers = doc(("r1", "reasoning"), ("r2", "reasoning"), ("v1", "verifier"))
        outcome = self.run_it(reviewers, world=ONE_FINDING, before=fails("r2"))
        [review] = outcome.reviews
        self.assertEqual((outcome.status, self.outcomes(review)), ("complete", ["combined", "combined"]))
        self.assertIn("r2", review.stage("reasoning").problems[0])
        self.assertEqual([v.status for v in review.stage("reasoning").reviewers], ["usable", "failed"])
        self.assertIn("reviewer 'r2'", review.stage("reasoning").problems[0])
        self.assertEqual([item.status for item in review.verification], ["confirmed"])
        self.assertEqual(self.sessions.stages_run().count("reasoning"), 2, "no session is retried")

    def test_a_failed_reviewers_findings_are_not_combined(self):
        reviewers = doc(("r1", "reasoning"), ("r2", "reasoning"))
        world = World(findings={"m-r1": [raised("kept", "x = 1")], "m-r2": [raised("dropped", "y = 2", line=2)]})

        def before(request, stop):
            if request.reviewer == "r2":
                result = self.sessions.review(request)
                result.failures.append("the container may be left behind")
                return result

        [review] = self.run_it(reviewers, world=world, before=before).reviews
        self.assertEqual([item.claim for item in review.findings], ["kept"])

    def test_a_usable_reviewer_that_reported_a_problem_leaves_the_run_complete(self):
        reviewers = doc(("r1", "reasoning"), ("v1", "verifier"), ("v2", "verifier"))
        world = World(findings={"m-r1": [raised("one", "x = 1"), raised("two", "y = 2", line=2)]},
                      verdicts={("m-v2", "two"): "garbage"})
        outcome = self.run_it(reviewers, world=world)
        [review] = outcome.reviews
        self.assertEqual(outcome.status, "complete")
        self.assertEqual([v.status for v in review.stage("verifier").reviewers], ["usable", "usable"])
        self.assertTrue(review.stage("verifier").problems)
        self.assertEqual([item.status for item in review.verification], ["confirmed", "confirmed"])

    def test_no_usable_reasoning_reviewer_skips_what_depends_on_it(self):
        outcome = self.run_it(ALL_STAGES, world=ONE_FINDING, before=fails("r1"))
        [review] = outcome.reviews
        self.assertEqual(outcome.status, "incomplete")
        self.assertEqual(self.outcomes(review), [
            combine.NO_USABLE_REVIEWER, combine.DEPENDENCY_FAILED, combine.DEPENDENCY_FAILED])
        self.assertEqual(self.sessions.stages_run(), ["reasoning"])
        self.assertIsNone(review.verification)

    def test_an_unreadable_only_reply_is_not_a_clean_review(self):
        outcome = self.run_it(ALL_STAGES, world=World(findings={"m-r1": "I have no idea."}))
        [review] = outcome.reviews
        self.assertEqual((outcome.status, review.stages[0].outcome), ("incomplete", combine.NO_USABLE_REVIEWER))

    def test_no_usable_verifier_skips_the_classifier(self):
        outcome = self.run_it(ALL_STAGES, world=ONE_FINDING, before=fails("v1"))
        [review] = outcome.reviews
        self.assertEqual(self.outcomes(review), ["combined", combine.NO_USABLE_REVIEWER, combine.DEPENDENCY_FAILED])
        self.assertEqual(self.sessions.stages_run(), ["reasoning", "verifier"])
        self.assertEqual(len(review.findings), 1)
        self.assertIsNone(review.classification)

    def test_no_usable_classifier_leaves_the_verified_findings(self):
        outcome = self.run_it(ALL_STAGES, world=ONE_FINDING, before=fails("c1"))
        [review] = outcome.reviews
        self.assertEqual(outcome.status, "incomplete")
        self.assertEqual(self.outcomes(review), ["combined", "combined", combine.NO_USABLE_REVIEWER])
        self.assertEqual(len(review.verification), 1)
        self.assertIsNone(review.classification)

    def test_a_classifier_that_leaves_out_a_rubric_entry_failed(self):
        def before(request, stop):
            if request.reviewer == "c1":
                result = self.sessions.review(request)
                del result.results[0]["classifier"]["reviewers"][0]["answers"][0]["probabilities"][0]
                return result

        outcome = self.run_it(ALL_STAGES, world=ONE_FINDING, before=before)
        [review] = outcome.reviews
        self.assertEqual((outcome.status, review.stages[2].outcome), ("incomplete", combine.NO_USABLE_REVIEWER))
        self.assertIn("each entry of the rubric once", review.stage("classifier").problems[0])
        self.assertIsNone(review.classification)

    def test_verifiers_that_list_different_findings_are_dropped_and_the_findings_go_on_unchecked(self):
        reviewers = doc(("r1", "reasoning"), ("v1", "verifier"), ("v2", "verifier"), ("c1", "classifier"))

        def before(request, stop):
            if request.reviewer == "v2":
                result = self.sessions.review(request)
                result.results[0]["verifier"]["findings"][0]["line_start"] = 3
                result.results[0]["verifier"]["findings"][0]["line_end"] = 3
                return result

        outcome = self.run_it(reviewers, world=ONE_FINDING, before=before)
        [review] = outcome.reviews
        self.assertEqual(outcome.status, "complete")
        self.assertEqual(self.outcomes(review), ["combined", combine.MISMATCH, "combined"])
        self.assertIn("'v2'", review.stage("verifier").error)
        self.assertEqual([item.status for item in review.verification], ["unchecked"])
        self.assertEqual(len(review.classification), 1)
        self.assertIn("classifier", self.sessions.stages_run())

    def test_verifiers_that_disagree_in_the_last_stage_are_not_announced_as_combined(self):
        reviewers = doc(("r1", "reasoning"), ("v1", "verifier"), ("v2", "verifier"))

        def before(request, stop):
            if request.reviewer == "v2":
                result = self.sessions.review(request)
                result.results[0]["verifier"]["findings"][0]["line_start"] = 3
                result.results[0]["verifier"]["findings"][0]["line_end"] = 3
                return result

        outcome = self.run_it(reviewers, world=ONE_FINDING, before=before)
        self.assertEqual(self.outcomes(outcome.reviews[0])[-1], combine.MISMATCH)
        self.assertTrue(any(f"verifier {combine.MISMATCH}, none of their decisions used" in line for line in self.events), self.events)
        self.assertFalse(any(line.endswith("verifier combined") for line in self.events), self.events)


class NothingToPassOn(Base):
    def check(self, world, expected, reviewers=ALL_STAGES, **over):
        outcome = self.run_it(reviewers, world=world, **over)
        [review] = outcome.reviews
        self.assertEqual((outcome.status, self.outcomes(review)), ("complete", expected))
        self.safe()
        return review

    def test_no_findings(self):
        self.check(World(), ["combined", combine.NOTHING_TO_CHECK, combine.NOTHING_TO_CHECK])
        self.assertEqual(self.sessions.stages_run(), ["reasoning"])
        self.assertFalse((self.findings_dir / "change-6" / "run-1" / "verifier-input.json").exists())

    def test_every_finding_ungrounded(self):
        review = self.check(World(findings={"m-r1": [raised("made up", "q = 9")]}),
                            ["combined", "combined", combine.NOTHING_TO_CHECK])
        self.assertEqual(self.sessions.stages_run(), ["reasoning", "verifier"])
        self.assertEqual((review.verification, len(review.ungrounded)), ((), 1))

    def test_every_finding_rejected(self):
        world = World(findings={"m-r1": [raised("x is wrong", "x = 1")]}, verdicts={("m-v1", "x is wrong"): "rejected"})
        review = self.check(world, ["combined", "combined", combine.NOTHING_TO_CHECK])
        self.assertEqual(self.sessions.stages_run(), ["reasoning", "verifier"])
        self.assertEqual([item.status for item in review.verification], ["rejected"])

    def test_no_findings_with_no_verifier_stage_reads_no_file(self):
        reviewers = doc(("r1", "reasoning"), ("c1", "classifier"))
        review = self.check(World(), ["combined", combine.NOTHING_TO_CHECK], reviewers,
                            reader_for=lambda review: self.fail("nothing to ground"))
        # Empty, as when every finding is dropped: None would read as a verification with no result.
        self.assertEqual((review.verification, review.ungrounded, review.classification), ((), (), None))

    def test_every_finding_ungrounded_with_no_verifier_stage(self):
        reviewers = doc(("r1", "reasoning"), ("c1", "classifier"))
        review = self.check(World(findings={"m-r1": [raised("made up", "q = 9")]}),
                            ["combined", combine.NOTHING_TO_CHECK], reviewers,
                            reader_for=lambda review: lambda path: FILE_TEXT)
        self.assertEqual((review.verification, len(review.ungrounded)), ((), 1))

    def test_a_failed_reviewer_does_not_stop_a_later_stage_from_having_nothing_to_check(self):
        reviewers = doc(("r1", "reasoning"), ("r2", "reasoning"), ("v1", "verifier"))
        outcome = self.run_it(reviewers, world=World(), before=fails("r2"))
        self.assertEqual(outcome.status, "complete")
        self.assertEqual(self.outcomes(outcome.reviews[0]), ["combined", combine.NOTHING_TO_CHECK])


# ---------------------------------------------------------------------------
# Order and concurrency
# ---------------------------------------------------------------------------


TWO_AND_ONE = doc(("r1", "reasoning"), ("r2", "reasoning"), ("v1", "verifier"))


class TheOrderOfSessions(Base):
    WORLD = World(findings={"m-r1": [raised("x is wrong", "x = 1")]})

    def order(self, driver):
        outcome = self.run_it(TWO_AND_ONE, reviews=("a", "b"), world=self.WORLD, driver=driver)
        self.assertEqual(outcome.status, "complete")
        self.assertEqual([review.review.key for review in outcome.reviews], ["a", "b"])
        self.safe()
        return self.sessions.started()

    def test_each_review_is_finished_before_the_next_starts(self):
        for driver in (Driver(), Driver(one_at_a_time=True)):
            with self.subTest(one_at_a_time=driver.one_at_a_time):
                self.setUp()
                self.assertEqual(self.order(driver), [
                    ("a", "r1"), ("a", "r2"), ("a", "v1"), ("b", "r1"), ("b", "r2"), ("b", "v1")])

    def test_the_driver_is_asked_before_every_session(self):
        self.order(Driver())
        self.assertEqual(len(self.driver.calls), 6)

    def test_what_the_driver_is_told_is_what_the_review_being_run_has_left(self):
        self.order(Driver(one_at_a_time=True))
        whole = [{"m-r1", "m-r2"}, {"m-v1"}]
        self.assertEqual(self.driver.calls[0], whole)
        self.assertEqual(self.driver.calls[1], [{"m-r2"}, {"m-v1"}])
        # `a` is done with m-r1 and m-r2, and `b` is not counted: it starts when `a` is over
        self.assertEqual(self.driver.calls[2], [set(), {"m-v1"}])
        self.assertEqual(self.driver.calls[3], whole)  # `b` starts from the beginning
        self.assertEqual(self.driver.calls[-1], [set(), {"m-v1"}])

    def test_a_review_that_ends_early_lets_the_next_one_start(self):
        outcome = self.run_it(TWO_AND_ONE, reviews=("a", "b"), world=World())
        self.assertEqual([self.outcomes(review) for review in outcome.reviews],
                         [["combined", combine.NOTHING_TO_CHECK]] * 2)
        self.assertEqual(self.sessions.started(), [("a", "r1"), ("a", "r2"), ("b", "r1"), ("b", "r2")])

    def test_skipped_work_leaves_what_the_driver_is_told(self):
        self.run_it(TWO_AND_ONE, world=World())
        # Two calls, one before each reasoning session: with the verifier skipped, nothing is ever asked for it.
        self.assertEqual(self.driver.calls, [[{"m-r1", "m-r2"}, {"m-v1"}], [{"m-r2"}, {"m-v1"}]])


SAME_MODEL = doc(*[(name, "reasoning", {"model": "shared"}) for name in ("r1", "r2", "r3")])
THREE = doc(("r1", "reasoning"), ("r2", "reasoning"), ("r3", "reasoning"))


class SeveralAtOnce(Base):
    def test_never_more_than_the_maximum_and_that_many_when_there_is_work(self):
        together = threading.Barrier(2, timeout=WAIT_SECONDS)

        def before(request, stop):
            together.wait()  # passes only when two sessions are running at once

        reviewers = doc(*[(f"r{n}", "reasoning") for n in range(1, 5)])
        outcome = self.run_it(reviewers, before=before, max_running=2)
        self.assertEqual(outcome.status, "complete")
        self.assertEqual(self.sessions.peak, 2)
        self.safe()

    def held(self, reviewers, release_on, max_running=2, fail=()):
        """Runs three sessions, two at once. `r2` stays running until `release_on(kind, value)` says so, `kind` being
        "event" (a progress line) or "start" (a session starting)."""
        gate = threading.Event()
        waited: list = []

        def before(request, stop):
            if release_on("start", request.reviewer):
                gate.set()
            if request.reviewer == "r2":
                waited.append(gate.wait(WAIT_SECONDS))
            if request.reviewer in fail:
                return RunResult(stopped_by="timeout")

        def on_event(message):
            if release_on("event", message):
                gate.set()

        self.on_event = on_event
        self.run_it(reviewers, before=before, max_running=max_running)
        self.assertEqual(waited, [True], "r2 was held until it timed out")
        self.safe()
        return [(kind, name) for kind, _key, name in self.sessions.log]

    def test_a_free_slot_is_filled_while_the_models_work_goes_on(self):
        log = self.held(SAME_MODEL, lambda kind, value: kind == "start" and value == "r3")
        self.assertLess(log.index(("start", "r3")), log.index(("end", "r2")))

    def test_after_a_model_runs_out_of_work_the_running_ones_finish_before_the_driver_is_asked(self):
        log = self.held(THREE, lambda kind, value: kind == "event" and "'r1' usable" in value)
        self.assertGreater(log.index(("start", "r3")), log.index(("end", "r2")))
        self.assertEqual(self.driver.calls[1], [{"m-r3"}])

    def test_the_driver_is_told_at_once_when_a_model_runs_out_of_work_and_not_when_it_has_more(self):
        told = threading.Event()  # r2 runs until the driver has been told
        self.driver.on_unload = told.set
        self.run_it(THREE, before=lambda request, stop: self.assertTrue(
            request.reviewer != "r2" or told.wait(WAIT_SECONDS)), max_running=2)
        self.assertEqual(self.driver.unload_calls, [[{"m-r2", "m-r3"}]])
        self.driver = Driver(self.sessions)
        self.sessions.log.clear()
        self.findings_dir = self.root / "again"
        self.held(SAME_MODEL, lambda kind, value: kind == "start" and value == "r3")
        self.assertEqual(self.driver.unload_calls, [])

    def test_an_error_while_unloading_ends_the_run_after_the_running_session(self):
        self.driver.unload_error = models.DriverError("the record cannot be written")
        released = threading.Event()

        def before(request, stop):
            if request.reviewer == "r2":
                self.assertTrue(released.wait(WAIT_SECONDS))

        self.on_event = lambda message: released.set() if "cannot go on" in message else None
        outcome = self.run_it(THREE, before=before, max_running=2)
        self.assertEqual((outcome.status, outcome.error), ("incomplete", "the record cannot be written"))
        self.assertEqual(self.sessions.started(), [("change-6/run-1", "r1"), ("change-6/run-1", "r2")])
        self.assertEqual(self.sessions.active, 0)

    def test_after_a_failed_session_the_running_ones_finish_before_the_driver_is_asked(self):
        log = self.held(SAME_MODEL, lambda kind, value: kind == "event" and "'r1' failed" in value, fail=("r1",))
        self.assertGreater(log.index(("start", "r3")), log.index(("end", "r2")))

    def test_more_than_four_at_once_prints_a_warning(self):
        self.run_it(doc(("r1", "reasoning")), max_running=5)
        self.assertTrue(any(line.startswith("warning: 5 sessions at once") for line in self.events))

    def test_four_does_not(self):
        self.run_it(doc(("r1", "reasoning")), max_running=4)
        self.assertFalse(any(line.startswith("warning") for line in self.events))


# ---------------------------------------------------------------------------
# Stopping
# ---------------------------------------------------------------------------


class Stopping(Base):
    def test_a_stop_before_the_run_starts_no_session(self):
        self.stop.set()
        outcome = self.run_it(ALL_STAGES, reviews=("a", "b"), world=ONE_FINDING)
        self.assertEqual((outcome.status, self.sessions.requests, self.driver.calls), ("stopped", [], []))
        self.assertEqual([self.outcomes(review) for review in outcome.reviews], [["not run"] * 3] * 2)

    def test_a_stop_during_a_session_starts_nothing_more_and_does_not_combine_its_stage(self):
        reviewers = doc(("r1", "reasoning"), ("r2", "reasoning"), ("v1", "verifier"))

        def before(request, stop):
            self.assertIs(stop, self.stop, "a session is given the same stop signal")
            if request.reviewer == "r2":
                stop.set()
                return RunResult(stopped_by="stopped")

        outcome = self.run_it(reviewers, reviews=("a", "b"), world=ONE_FINDING, before=before)
        self.assertEqual(outcome.status, "stopped")
        self.assertEqual(self.sessions.started(), [("a", "r1"), ("a", "r2")])
        first = outcome.reviews[0]
        self.assertEqual(self.outcomes(first), ["not run", "not run"])
        self.assertEqual([v.status for v in first.stages[0].reviewers], ["usable", "stopped"])
        self.assertEqual(first.findings, ())
        self.safe()

    def test_a_stop_between_stages_keeps_what_was_combined(self):
        def on_event(message):
            if "reasoning combined" in message:
                self.stop.set()

        self.on_event = on_event
        outcome = self.run_it(ALL_STAGES, world=ONE_FINDING)
        [review] = outcome.reviews
        self.assertEqual((outcome.status, self.outcomes(review)), ("stopped", ["combined", "not run", "not run"]))
        self.assertEqual((len(review.findings), self.sessions.stages_run()), (1, ["reasoning"]))

    def test_with_several_at_once_nothing_starts_after_the_signal(self):
        both = threading.Barrier(2, timeout=WAIT_SECONDS)

        def before(request, stop):
            both.wait()
            stop.set()
            return RunResult(stopped_by="stopped")

        outcome = self.run_it(THREE, before=before, max_running=2)
        self.assertEqual((outcome.status, len(self.sessions.requests)), ("stopped", 2))
        self.safe()

    def test_a_slot_that_comes_free_after_the_signal_is_not_filled(self):
        both = threading.Barrier(2, timeout=WAIT_SECONDS)
        first_ended = threading.Event()
        waited: list = []

        def before(request, stop):
            both.wait()
            if request.reviewer == "r1":
                stop.set()  # and then finishes normally, with its model still wanted by the others
            else:
                waited.append(first_ended.wait(WAIT_SECONDS))

        def on_event(message):
            if "'r1' usable" in message:
                first_ended.set()

        self.on_event = on_event
        outcome = self.run_it(SAME_MODEL, before=before, max_running=2)
        self.assertEqual((outcome.status, waited), ("stopped", [True]))
        self.assertFalse([line for line in self.events if "'r3'" in line], "r3 was announced after the stop")
        self.assertEqual([v.reviewer for v in outcome.reviews[0].stages[0].reviewers], ["r1", "r2"])

    def test_a_stop_after_the_last_session_ended_leaves_a_complete_run(self):
        def on_event(message):
            if "reasoning combined" in message:
                self.stop.set()

        self.on_event = on_event
        self.assertEqual(self.run_it(doc(("r1", "reasoning"))).status, "complete")

    def test_the_driver_stopping_during_a_load(self):
        for call in (1, 2):  # before the first session, and after it
            driver = Driver(ready_errors={call: models.Stopped("stop")})
            with self.subTest(call=call):
                self.sessions = Sessions(self.root, ONE_FINDING)
                outcome = self.run_it(ALL_STAGES, driver=driver)
                self.assertEqual(outcome.status, "stopped")


# ---------------------------------------------------------------------------
# Models and errors
# ---------------------------------------------------------------------------


class AModelThatCannotBeHad(Base):
    def test_only_its_reviewers_fail_and_the_rest_carry_on(self):
        reviewers = doc(("r1", "reasoning"), ("r2", "reasoning"), ("v1", "verifier"))
        outcome = self.run_it(reviewers, reviews=("a", "b"), world=ONE_FINDING,
                              driver=Driver(unavailable={"m-r2": "could not load: no room"}))
        self.assertEqual(outcome.status, "complete")
        self.assertEqual(self.sessions.started(), [("a", "r1"), ("a", "v1"), ("b", "r1"), ("b", "v1")])
        for review in outcome.reviews:
            self.assertEqual(self.outcomes(review), ["combined", "combined"])
            self.assertIn("could not load: no room", review.stage("reasoning").problems[0])
        self.assertFalse(list(self.findings_dir.rglob("*r2.json")), "no session ran, so none is saved")

    def test_when_it_is_every_reviewer_of_a_stage_the_later_ones_are_skipped(self):
        outcome = self.run_it(ALL_STAGES, world=ONE_FINDING, driver=Driver(unavailable={"m-v1": "could not load: x"}))
        self.assertEqual(self.outcomes(outcome.reviews[0]),
                         ["combined", combine.NO_USABLE_REVIEWER, combine.DEPENDENCY_FAILED])
        self.assertEqual(self.sessions.stages_run(), ["reasoning"])

    def test_when_it_is_the_first_stage_nothing_runs_and_the_run_still_ends(self):
        outcome = self.run_it(ALL_STAGES, driver=Driver(unavailable={"m-r1": "could not load: x"}))
        self.assertEqual((outcome.status, self.sessions.requests), ("incomplete", []))


class ErrorsThatEndTheRun(Base):
    def test_a_driver_error_before_the_first_session_is_the_callers_and_nothing_runs(self):
        with self.assertRaisesRegex(models.DriverError, "no LM Studio"):
            self.run_it(ALL_STAGES, driver=Driver(ready_errors={1: models.DriverError("no LM Studio")}))
        self.assertEqual(self.sessions.requests, [])

    def test_a_driver_error_later_keeps_what_was_done(self):
        outcome = self.run_it(ALL_STAGES, world=ONE_FINDING,
                              driver=Driver(ready_errors={2: models.DriverError("LM Studio went away")}))
        [review] = outcome.reviews
        self.assertEqual((outcome.status, outcome.error), ("incomplete", "LM Studio went away"))
        self.assertEqual(self.outcomes(review), ["combined", "not run", "not run"])
        self.assertEqual(len(review.findings), 1)

    def test_a_driver_that_makes_nothing_ready_is_not_asked_for_ever(self):
        class Nothing(Driver):
            def next_ready(self, remaining):
                return models.Ready(frozenset(), {})

        with self.assertRaises(pipeline.PipelineError):
            self.run_it(ALL_STAGES, driver=Nothing())
        self.assertTrue(self.stop.is_set())

    def test_an_unexpected_exception_stops_and_waits_for_the_running_sessions(self):
        both = threading.Barrier(2, timeout=WAIT_SECONDS)
        finished: list = []

        class Boom(BaseException):
            pass

        def before(request, stop):
            both.wait()
            if request.reviewer == "r1":
                raise Boom
            finished.append(stop.wait(WAIT_SECONDS))

        with self.assertRaises(Boom):
            self.run_it(THREE, before=before, max_running=2)
        self.assertEqual(finished, [True], "the other session was told to stop and waited for")
        self.assertEqual(len(self.sessions.requests), 2)
        self.assertEqual(self.sessions.active, 0)
        saved = self.saved_verdicts()
        self.assertEqual(saved["reasoning-02-r2.json"], ("usable", None))
        self.assertEqual(saved["reasoning-01-r1.json"], ("failed", "Boom: "))
        self.assertEqual(len(saved), 2)

    def saved_verdicts(self):
        found = {}
        for path in self.findings_dir.rglob("sessions/*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            found[path.name] = (data["verdict"]["status"], data["error"])
        return found

    def test_when_the_callers_own_code_raises_the_running_session_is_still_saved(self):
        both = threading.Barrier(2, timeout=WAIT_SECONDS)

        def before(request, stop):
            both.wait()
            if request.reviewer == "r2":
                stop.wait(WAIT_SECONDS)
                return RunResult(stopped_by="stopped")

        def on_event(message):
            if "'r1' usable" in message:
                raise RuntimeError("the progress output is gone")

        self.on_event = on_event
        with self.assertRaisesRegex(RuntimeError, "progress output"):
            self.run_it(THREE, before=before, max_running=2)
        self.assertEqual({name: status for name, (status, _error) in self.saved_verdicts().items()},
                         {"reasoning-01-r1.json": "usable", "reasoning-02-r2.json": "stopped"})

    def test_a_save_that_fails_on_the_way_out_does_not_replace_the_exception(self):
        def on_event(message):
            if message.startswith("the run cannot go on"):
                raise RuntimeError("and so is the progress output")

        class Boom(BaseException):
            pass

        def before(request, stop):
            raise Boom

        taken = self.root / "taken"
        taken.write_text("a file", encoding="utf-8")
        self.on_event = on_event
        with mock.patch("sys.stderr", new_callable=io.StringIO) as errors:
            with self.assertRaises(Boom):
                self.run_it(doc(("r1", "reasoning")), before=before, findings_dir=taken)
        self.assertIn("could not save a session's result", errors.getvalue())


class ArgumentsThatCannotWork(Base):
    def refused(self, words, reviewers=ALL_STAGES, **over):
        with self.assertRaises(ValueError) as caught:
            self.run_it(reviewers, **over)
        self.assertIn(words, str(caught.exception))
        self.assertEqual((self.sessions.requests, self.driver.calls), ([], []))

    def test_reviews(self):
        self.refused("no review to run", reviews=())
        for key in ("", "/abs", "a//b", "..", "a/../b", "a\\b", "c:d", "a/."):
            with self.subTest(key=key):
                self.refused("cannot name a folder", reviews=(pipeline.Review(key),))
        self.refused("two reviews", reviews=("same", "SAME"))

    def test_the_maximum(self):
        self.refused("max_running", max_running=0)

    def test_a_selection_without_reasoning_needs_supplied_findings(self):
        self.refused("needs supplied", doc(("v1", "verifier")))

    def test_a_selection_with_reasoning_takes_no_supplied_findings(self):
        self.refused("takes no supplied findings", supplied=lambda review: supplied_findings("x = 1"))

    def test_a_review_supplied_nothing(self):
        self.refused("supplied no findings", doc(("v1", "verifier")),
                     supplied=lambda review: files.FindingsInput(()))

    def test_a_classifier_needs_a_status_for_each_finding(self):
        self.refused("needs one for each", doc(("c1", "classifier")),
                     supplied=lambda review: supplied_findings("x = 1", "y = 2", statuses=("confirmed",)))

    def test_a_classifier_with_no_verifier_needs_a_reader(self):
        self.refused("needs reader_for", doc(("r1", "reasoning"), ("c1", "classifier")))

    def test_a_demand_made_from_another_reviewers_file(self):
        refusal = "was not made from this reviewers file"
        self.refused(refusal, doc(("r1", "reasoning")), demand=demand_of(doc(("other", "reasoning"))))
        self.refused(refusal, doc(("r1", "reasoning")),
                     demand=demand_of(doc(("r1", "reasoning", {"model": "another"}))))

    def test_a_demand_that_leaves_out_or_reorders_a_reviewer(self):
        written = doc(("r1", "reasoning"), ("r2", "reasoning"), ("v1", "verifier"))
        for label, other in (
            ("one missing", doc(("r1", "reasoning"), ("v1", "verifier"))),
            ("one missing and its stage too", doc(("r1", "reasoning"))),
            ("another order", doc(("r2", "reasoning"), ("r1", "reasoning"), ("v1", "verifier"))),
            ("one the file does not have", doc(("r1", "reasoning"), ("r2", "reasoning"), ("r3", "reasoning"),
                                               ("v1", "verifier"))),
            ("a stage the file does not have", {**written, "reviewers": written["reviewers"]
                                                + doc(("c1", "classifier"))["reviewers"]}),
        ):
            with self.subTest(label):
                self.refused("was not made from this reviewers file", written, demand=demand_of(other))

    def test_a_demand_with_its_stages_in_another_order(self):
        """The stages run in the demand's order, and `understand` hands its answers on only when it runs first."""
        config = validate_reviewers(copy.deepcopy(WITH_UNDERSTAND))
        real = memory.demand_from_config(config, CALLER, ("understand", "reasoning", "verifier"))
        first, second, third = real.stages
        for label, stages in (("understand after reasoning", (second, first, third)),
                              ("verifier before reasoning", (first, third, second))):
            with self.subTest(label):
                self.refused("was not made from this reviewers file", WITH_UNDERSTAND,
                             demand=dataclasses.replace(real, stages=stages))

    def test_any_selection_of_whole_stages_is_accepted(self):
        config = validate_reviewers(copy.deepcopy(SEVERAL))
        for roles in (("reasoning",), ("reasoning", "verifier"), ("reasoning", "classifier"),
                      ("reasoning", "verifier", "classifier")):
            with self.subTest(roles):
                self.sessions = Sessions(self.root, SEVERAL_WORLD)
                outcome = self.run_it(SEVERAL, demand=memory.demand_from_config(config, CALLER, roles),
                                      reader_for=lambda review: lambda path: FILE_TEXT)
                self.assertEqual([stage.stage for stage in outcome.reviews[0].stages], list(roles))

    def test_a_reviewers_file_that_is_not_valid(self):
        good = doc(("r1", "reasoning"))
        broken = copy.deepcopy(good)
        del broken["reviewers"][0]["active"]
        self.refused("active", broken, demand=demand_of(good))

    def test_selected_stages_only(self):
        demand = memory.demand_from_config(validate_reviewers(copy.deepcopy(ALL_STAGES)), CALLER, ("reasoning",))
        outcome = pipeline.run_pipeline([pipeline.Review("a")], ALL_STAGES, demand, Driver(self.sessions),
                                        self.sessions, self.findings_dir)
        self.assertEqual(self.outcomes(outcome.reviews[0]), ["combined"])
        self.assertEqual(self.sessions.stages_run(), ["reasoning"])


# ---------------------------------------------------------------------------
# Starting from supplied findings
# ---------------------------------------------------------------------------


class SuppliedFindings(Base):
    def saved(self, name):
        return json.loads((self.findings_dir / "change-6/run-1" / name).read_text(encoding="utf-8"))

    def test_a_verifier_run_is_given_them_in_its_findings_file(self):
        wrong = "this is not in the file"
        given = supplied_findings("x = 1", wrong)
        outcome = self.run_it(doc(("v1", "verifier"), ("v2", "verifier")), supplied=lambda review: given)
        self.safe()
        self.assertEqual((outcome.status, self.sessions.stages_run()), ("complete", ["verifier", "verifier"]))
        review = outcome.reviews[0]
        self.assertEqual(self.outcomes(review), ["combined"])
        self.assertEqual(review.findings, given.findings)
        self.assertEqual([item.finding.claim for item in review.verification], ["about x = 1"])
        self.assertEqual([item.finding.claim for item in review.ungrounded], [f"about {wrong}"])
        self.assertEqual([item["claim"] for item in self.saved("verifier-input.json")["findings"]],
                         ["about x = 1", f"about {wrong}"])

    def test_a_classifier_follows_the_verifier_as_in_a_whole_review(self):
        reviewers = doc(("v1", "verifier"), ("c1", "classifier"))
        outcome = self.run_it(reviewers, supplied=lambda review: supplied_findings("x = 1", "y = 2"),
                              world=World(verdicts={("m-v1", "about y = 2"): "rejected"}))
        self.assertEqual((outcome.status, self.sessions.stages_run()), ("complete", ["verifier", "classifier"]))
        self.assertEqual([item.finding.claim for item in outcome.reviews[0].classification], ["about x = 1"])

    def test_a_classifier_run_keeps_the_statuses_it_was_given(self):
        given = supplied_findings("x = 1", "y = 2", statuses=("confirmed", "unchecked"))
        outcome = self.run_it(doc(("c1", "classifier")), supplied=lambda review: given)
        self.safe()
        self.assertEqual((outcome.status, self.sessions.stages_run()), ("complete", ["classifier"]))
        review = outcome.reviews[0]
        self.assertEqual([item.verification for item in review.classification], ["confirmed", "unchecked"])
        self.assertIsNone(review.verification)
        self.assertEqual([item["verification"] for item in self.saved("classifier-input.json")["findings"]],
                         ["confirmed", "unchecked"])

    def test_each_review_gets_its_own_and_is_asked_once(self):
        asked: list = []

        def supplied(review):
            asked.append(review.key)
            return supplied_findings("x = 1" if review.key == "one" else "y = 2")

        outcome = self.run_it(doc(("v1", "verifier")), reviews=("one", "two"), supplied=supplied)
        self.assertEqual(asked, ["one", "two"])
        self.assertEqual([review.findings[0].claim for review in outcome.reviews], ["about x = 1", "about y = 2"])


# ---------------------------------------------------------------------------
# With the real model driver
# ---------------------------------------------------------------------------


class WithTheRealModelDriver(Base):
    """The worked example of the model planning ticket: `gemma` calls and reviews, `llama` reviews and classifies,
    `deepseek` verifies; in 21 GiB one reviewer model fits beside the calling model."""

    SIZES = {"gemma": fake.gib(8.95), "llama": fake.gib(11.14), "deepseek": fake.gib(10.57)}

    def reviewers(self):
        def entry(name, role, model):
            return (name, role, {"model": model})

        return doc(entry("general", "reasoning", "gemma"), entry("second", "reasoning", "llama"),
                   entry("check", "verifier", "deepseek"), entry("sort", "classifier", "llama"))

    def go(self, world, reviews=("a", "b")):
        reviewers = self.reviewers()
        studio = fake.FakeLMStudio(self.SIZES)
        demand = demand_of(reviewers, "gemma")
        budget = memory.Budget(fake.gib(21), "test")
        inventory = memory.survey(demand, budget, memory.list_models(fake.URL, studio), fake.estimator)
        loads_at_session: list = []

        def before(request, stop):
            self.assertIn(request.model, studio.loaded, f"{request.reviewer} started without its model")
            loads_at_session.append((request.stage, list(studio.loads())))

        self.sessions.world, self.sessions.before = world, before
        driver = models.ModelDriver(
            inventory, fake.URL, record_path=self.root / "record.jsonl", estimator=fake.estimator, stop=self.stop,
            http=studio)
        with driver:
            outcome = pipeline.run_pipeline(
                [pipeline.Review(key) for key in reviews], reviewers, demand, driver, self.sessions, self.findings_dir,
                stop=self.stop)
        self.assertEqual(studio.violations, [])
        self.assertEqual(studio.loaded_ids(), set())
        return outcome, studio, loads_at_session

    def test_a_whole_run_loads_each_model_when_the_review_being_run_needs_it(self):
        world = World(findings={"gemma": [raised("x is wrong", "x = 1")]})
        outcome, studio, _ = self.go(world)
        self.assertEqual(outcome.status, "complete")
        # Review `a` loads `llama` to reason, `deepseek` to verify and `llama` to classify. Review `b` starts with `llama`
        # still loaded, and loads the other two again.
        self.assertEqual(studio.loads(), ["gemma", "llama", "deepseek", "llama", "deepseek", "llama"])
        self.assertEqual(self.sessions.stages_run(),
                         ["reasoning"] * 2 + ["verifier", "classifier"] + ["reasoning"] * 2 + ["verifier", "classifier"])

    def test_a_model_two_stages_use_is_loaded_once_when_one_session_runs_at_a_time(self):
        reviewers = doc(("r1", "reasoning", {"model": "llama"}), ("r2", "reasoning", {"model": "deepseek"}),
                        ("check", "verifier", {"model": "llama"}))
        studio = fake.FakeLMStudio(self.SIZES)
        demand = demand_of(reviewers, "gemma")
        inventory = memory.survey(demand, memory.Budget(fake.gib(31), "test"), memory.list_models(fake.URL, studio),
                                  fake.estimator)
        self.sessions.world = World(findings={"llama": [raised("x is wrong", "x = 1")]})
        driver = models.ModelDriver(inventory, fake.URL, record_path=self.root / "record.jsonl",
                                    estimator=fake.estimator, stop=self.stop, http=studio)
        with driver:
            pipeline.run_pipeline([pipeline.Review("a")], reviewers, demand, driver, self.sessions, self.findings_dir,
                                  stop=self.stop)
        self.assertEqual(self.sessions.stages_run(), ["reasoning", "reasoning", "verifier"])
        self.assertEqual(studio.loads(), ["gemma", "deepseek", "llama"])  # `llama` once

    def test_a_model_that_is_done_is_unloaded_while_another_session_runs_unless_the_next_stage_uses_it(self):
        for next_model, leaves in (("gemma", True), ("llama", False)):
            with self.subTest(next_stage_uses=next_model):
                self.setUp()
                reviewers = doc(("quick", "reasoning", {"model": "llama"}), ("slow", "reasoning", {"model": "deepseek"}),
                                ("check", "verifier", {"model": next_model}))
                studio = fake.FakeLMStudio(self.SIZES)
                demand = demand_of(reviewers, "gemma")
                inventory = memory.survey(demand, memory.Budget(fake.gib(40), "test"), memory.list_models(fake.URL, studio),
                                          fake.estimator)
                go_on = threading.Event()
                while_running: list = []

                def before(request, stop, go_on=go_on, studio=studio, while_running=while_running):
                    if request.reviewer == "slow":
                        self.assertTrue(go_on.wait(WAIT_SECONDS))
                        while_running.append(set(studio.loaded_ids()))

                # `slow` is let go by the unload, or, where there must be none, by the start of the next thing said after `quick`.
                self.on_event = lambda message, go_on=go_on, leaves=leaves: (
                    go_on.set() if (message == "unloaded llama" if leaves else "'quick' usable" in message) else None)
                self.sessions.world = World(findings={"llama": [raised("x is wrong", "x = 1")]})
                self.sessions.before = before
                driver = models.ModelDriver(inventory, fake.URL, record_path=self.root / "record.jsonl",
                                            estimator=fake.estimator, stop=self.stop, http=studio, on_event=self._event)
                with driver:
                    outcome = pipeline.run_pipeline([pipeline.Review("a")], reviewers, demand, driver, self.sessions,
                                                    self.findings_dir, max_running=2, stop=self.stop, on_event=self._event)
                self.assertEqual(outcome.status, "complete")
                self.assertEqual(while_running, [{"gemma", "deepseek"} if leaves else {"gemma", "llama", "deepseek"}])
                self.assertEqual(studio.loads().count("llama"), 1)
                self.assertEqual((studio.violations, studio.loaded_ids()), ([], set()))

    def test_no_model_is_loaded_for_a_skipped_stage(self):
        outcome, studio, loads_at_session = self.go(World())
        self.assertEqual(outcome.status, "complete")
        self.assertEqual(self.sessions.stages_run(), ["reasoning"] * 4)
        # Nothing was found, so the verifier's model is never loaded.
        self.assertEqual(studio.loads(), loads_at_session[-1][1])
        self.assertEqual(studio.loads(), ["gemma", "llama"])


# ---------------------------------------------------------------------------
# The understand stage
# ---------------------------------------------------------------------------


UNDERSTAND = ("u1", "understand", {})
WITH_UNDERSTAND = doc(UNDERSTAND, ("r1", "reasoning"), ("v1", "verifier"), ("c1", "classifier"))


def understood(*, group_failed=False, problems=(), name="u1", text="it prints y"):
    """An understanding as the review tool saves it: one group with one difference."""
    answer = understanding_lib.Answer("now", text, ({"path": "a.py", "version": "after", "start_line": 1, "end_line": 1},), True, (), 1, "")
    group = understanding_lib.GroupResult(number=1, files=("a.py",), failed=group_failed)
    group.differences.append(understanding_lib.DifferenceEntry(1, answer, None, None))
    group.problems = list(problems)
    return files.understanding_section(understanding_lib.UnderstandingReview(reviewer=name, groups=[group]))


class TheUnderstandStage(Base):
    def understanding(self, section):
        """A `before` hook that answers the understand session with `section`."""
        def before(request, stop):
            if request.stage != "understand":
                return None
            results = {"type": "understand", "review_id": request.review.review_id, "understanding": section}
            return RunResult(review_type="understand", stopped_by="completed", review_calls=1, results=[results])
        return before

    def test_it_runs_first_and_its_answers_reach_the_reasoning_and_verifier_sessions(self):
        outcome = self.run_it(WITH_UNDERSTAND, world=ONE_FINDING, before=self.understanding(understood()))
        self.assertEqual(self.sessions.stages_run(), ["understand", "reasoning", "verifier", "classifier"])
        given = {request.stage: request.understanding_file for request in self.sessions.requests}
        saved = self.findings_dir / "change-6" / "run-1" / "understanding.json"
        self.assertEqual(given, {"understand": None, "reasoning": saved, "verifier": saved, "classifier": None})
        self.assertIsNone(self.sessions.requests[0].findings_file)
        self.assertEqual(files.read_understanding_file(str(saved)).difference_count, 1)
        self.assertEqual(outcome.reviews[0].understanding, understood())
        self.assertEqual(outcome.status, "complete")
        sessions = (self.findings_dir / "change-6" / "run-1" / "sessions").glob("*.json")
        requests = [json.loads(path.read_text(encoding="utf-8"))["request"] for path in sessions]
        self.assertEqual({request["stage"]: request["understanding_file"] for request in requests},
                         {stage: None if path is None else str(path) for stage, path in given.items()})

    def test_an_answer_it_could_not_give_is_a_warning_and_the_review_is_complete(self):
        outcome = self.run_it(WITH_UNDERSTAND, world=ONE_FINDING,
                              before=self.understanding(understood(problems=("intended: no answer was saved",))))
        stage = outcome.reviews[0].stage("understand")
        self.assertEqual(stage.problems, ())
        self.assertIn("intended: no answer was saved", stage.warnings)
        self.assertTrue(outcome.reviews[0].complete)

    def test_a_stage_that_understood_nothing_is_failed_and_the_review_goes_on_without_it(self):
        outcome = self.run_it(WITH_UNDERSTAND, world=ONE_FINDING, before=self.understanding(understood(group_failed=True)))
        self.assertEqual(self.sessions.stages_run(), ["understand", "reasoning", "verifier", "classifier"])
        self.assertEqual({request.understanding_file for request in self.sessions.requests}, {None})
        review = outcome.reviews[0]
        self.assertEqual(review.stage("understand").outcome, combine.NO_USABLE_REVIEWER)
        self.assertEqual(review.stage("reasoning").outcome, combine.COMBINED)
        self.assertIsNone(review.understanding)
        self.assertEqual(outcome.status, "incomplete")

    def test_two_reviewers_are_merged_in_the_reviewers_files_order(self):
        both = doc(UNDERSTAND, ("u2", "understand", {}), ("r1", "reasoning"), ("v1", "verifier"),
                   ("c1", "classifier"))
        outcome = self.run_it(both, world=ONE_FINDING,
                              before=self.understanding_by_reviewer(u1=understood(), u2=understood(name="u2", text="y is printed")))
        self.assertEqual(self.sessions.stages_run(), ["understand", "understand", "reasoning", "verifier", "classifier"])
        saved = files.read_understanding_file(str(self.findings_dir / "change-6" / "run-1" / "understanding.json"))
        self.assertEqual(saved.reviewers, ("u1", "u2"))
        entry = saved.groups[0].differences[0]
        self.assertEqual(entry.given_by, ("u1", "u2"))
        self.assertEqual([a.answer for a in (entry.now, *entry.now.also)], ["it prints y", "y is printed"])
        self.assertEqual(outcome.status, "complete")

    def test_one_of_two_failing_leaves_the_others_answers_and_the_review_complete(self):
        both = doc(UNDERSTAND, ("u2", "understand", {}), ("r1", "reasoning"), ("v1", "verifier"),
                   ("c1", "classifier"))
        outcome = self.run_it(both, world=ONE_FINDING, before=self.understanding_by_reviewer(
            u1=understood(group_failed=True), u2=understood(name="u2")))
        review = outcome.reviews[0]
        self.assertEqual(review.stage("understand").outcome, combine.COMBINED)
        self.assertEqual(review.understanding["reviewers"], ["u1", "u2"])
        self.assertEqual(outcome.status, "complete")

    def test_the_merge_is_the_review_tools_for_the_same_answers(self):
        """The tool merges the reviews it holds in memory; the pipeline judges and reads what the sessions saved first."""
        def part(number, path, **kw):
            said = understanding_lib.Answer("now", f"about {path}", ({"path": path, "version": "after", "start_line": 1},), difference=1)
            return understanding_lib.GroupResult(number, (path,), differences=[understanding_lib.DifferenceEntry(1, said)], **kw)

        def by(name, *groups, problems=()):
            return understanding_lib.UnderstandingReview(reviewer=name, groups=list(groups), problems=list(problems))

        blank = understanding_lib.Answer("before", "", (), False, ("'answer' must be a non-empty text",))
        whole = understanding_lib.GroupResult(1, ("a.py", "b.py"), failed=True, problems=["group 1 before: down"])
        good = by("u2", part(1, "a.py"), part(2, "b.py"))
        cases = {
            "both usable": by("u1", part(1, "a.py"), part(2, "b.py")),
            "every group failed": by("u1", whole, problems=whole.problems),
            "no groups": by("u1", problems=["reviewer 'u1': the overview request failed"]),
            "an answer with no text": by("u1", part(1, "a.py", before=blank), part(2, "b.py")),
        }
        both = doc(UNDERSTAND, ("u2", "understand", {}), ("r1", "reasoning"))
        for number, (name, first) in enumerate(cases.items()):
            with self.subTest(name):
                sections = {review.reviewer: files.understanding_section(review) for review in (first, good)}
                outcome = self.run_it(both, reviews=(f"case-{number}/run-1",), world=ONE_FINDING,
                                      before=self.understanding_by_reviewer(**sections))
                self.assertEqual(outcome.reviews[0].understanding, files.understanding_section(merge_understandings([first, good])))

    def test_with_two_reviewers_each_warning_names_its_own(self):
        both = doc(UNDERSTAND, ("u2", "understand", {}), ("r1", "reasoning"))
        line = "group 1: no answer was saved"
        outcome = self.run_it(both, world=ONE_FINDING, before=self.understanding_by_reviewer(
            u1=understood(problems=(line,)), u2=understood(name="u2", problems=(line,))))
        self.assertEqual(outcome.reviews[0].stage("understand").warnings,
                         tuple(f"reviewer '{name}' (its own numbering): {line}" for name in ("u1", "u2")))

    def understanding_by_reviewer(self, **sections):
        """A `before` hook that answers each understand session with its reviewer's section."""
        def before(request, stop):
            if request.stage != "understand":
                return None
            results = {"type": "understand", "review_id": request.review.review_id, "understanding": sections[request.reviewer]}
            return RunResult(review_type="understand", stopped_by="completed", review_calls=1, results=[results])
        return before

    def test_it_is_given_no_rubric(self):
        self.run_it(WITH_UNDERSTAND, world=ONE_FINDING, before=self.understanding(understood()))
        self.assertEqual(self.sessions.requests[0].reviewers["rubric"], [])

    def test_it_needs_the_reasoning_stage(self):
        with self.assertRaisesRegex(ValueError, "needs the reasoning stage"):
            self.run_it(doc(UNDERSTAND, ("v1", "verifier")), supplied=lambda review: supplied_findings("x = 1"))


if __name__ == "__main__":
    unittest.main()
