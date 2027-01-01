"""The harness orchestrator's commands (`harness/orchestrator/orchestrate.py`) from end to end.

REAL: the config loader, run control, the model driver, the pipeline, the report, the reviewer database, the cache
and `git`, with a temporary repository in place of the public ones. FAKE: LM Studio, `docker`, and the Pi session,
which reads the findings file it is given as a container would, writes its record into the database and returns results
in the review tool's shape. No network, Docker or LM Studio.
"""

import contextlib
import inspect
import io
import json
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _directory in (TESTS_DIR, REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator", REPO_ROOT / "harness" / "pi",
                   REPO_ROOT / "harness" / "orchestrator" / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import change_set_lib as changesets  # noqa: E402
import fake_lmstudio_harness as fake  # noqa: E402
import orchestrate  # noqa: E402
import codebase_reviewer_control_lib as control  # noqa: E402
import orchestrator_report as reports  # noqa: E402
import pi_driver  # noqa: E402
import pi_session_lib  # noqa: E402
import reviewer_db_lib  # noqa: E402
import shared_db_check  # noqa: E402
from reasoning_reviewer_lib import Finding  # noqa: E402
from reviewer_files_lib import finding_to_dict, findings_document, read_findings_file  # noqa: E402

# How long a test waits for another thread before it fails rather than hang.
WAIT_SECONDS = 20
# The file every change of the fixture edits, the line its defect is on and one it is not on.
FILE, BUG_LINE, OTHER_LINE = "src/version.py", 35, 30
FILE_LINES = 600
ADDRESS = "https://example.invalid/public"  # what the fixture's change list names; `Docker` sends git to the folder instead
CLAIM = "The success test is inverted, so a real result is thrown away."


def file_text(changed: str = "") -> str:
    return "".join(f"line {number}{changed}\n" for number in range(1, FILE_LINES + 1))


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@example.com", "-c", "user.name=t",
                    "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                          check=True, capture_output=True, text=True, timeout=60)
    return done.stdout.strip()


def make_public(repo: Path) -> dict:
    """A repository in place of the public ones: a base, and on it `change-02` (with a defect, which the next commit fixes) and
    `change-06` (clean). Returns its change list, as the file holds it."""
    (repo / FILE).parent.mkdir(parents=True)
    git(repo, "init", "-q")

    def commit(message: str) -> str:
        (repo / FILE).write_text(file_text(f" {message}"), encoding="utf-8")
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", message)
        return git(repo, "rev-parse", "HEAD")

    base, bug, fix = commit("base"), commit("change-02"), commit("fix")
    git(repo, "checkout", "-q", "--detach", base)
    clean = commit("change-06")
    defect = {"id": "F1", "claim": CLAIM, "fix": fix, "message": "Keep the result", "lines": {FILE: [str(BUG_LINE)]}}
    entry = {"repository": ADDRESS, "licence": "MIT"}
    return {"changes": [{"id": "change-02", **entry, "commit": bug, "defects": [defect]},
                        {"id": "change-06", **entry, "commit": clean, "clean": True, "defects": []}]}


def raised(line: int, claim: str) -> Finding:
    """A finding on `change-02`, quoting a line that is in the file."""
    return Finding(file=FILE, line_start=line, line_end=line, cls="logic", claim=claim,
                   failing_input="any", reviewers=("general",), quote=f"line {line} change-02")


HIT = raised(BUG_LINE, "the real bug")
ALARM = raised(OTHER_LINE, "the false alarm")
# A fixed finding whose quoted code is in no file, which grounding has to drop.
WRONG = Finding(file=FILE, line_start=BUG_LINE, line_end=BUG_LINE, cls="logic", claim="the wrong quote",
                failing_input="any", reviewers=("general",), quote="no such line anywhere")


class Docker:
    """`docker`, as a `subprocess.run`; `git` is really run, with `public` in place of the address a change list names."""

    def __init__(self, public: Path):
        self.public = public
        self.containers: list = []
        self.down = False
        self.has_image = True
        self.commands: list = []

    def __call__(self, command, **kwargs):
        if command[0] != "docker":
            command = [str(self.public) if part == ADDRESS else part for part in command]
            return subprocess.run(command, **kwargs)  # noqa: PLW1510  (the caller says whether to check)
        self.commands.append(command[1:])

        def done(code=0, out="", err=""):
            return subprocess.CompletedProcess(command, code, out, err)

        if self.down:
            return done(1, err="Cannot connect to the Docker daemon")
        if command[1] == "version":
            return done(out="29.0.0\n")
        if command[1:3] == ["image", "inspect"]:
            return done(out="sha256:abc\n") if self.has_image else done(1, err="No such image")
        if command[1] == "ps":
            return done(out="".join(f"{name}\n" for name in self.containers))
        raise AssertionError(f"unexpected docker command: {command}")


class Sessions:
    """`pi_driver.run_session`. `findings` is what each reasoning reviewer raises; the verifier rejects the claims in
    `rejected`. `during(spec, stop)` runs first and may return a result to use instead."""

    def __init__(self, database: Path):
        self.database = database
        self.findings = {"general": [HIT, ALARM], "second": []}
        self.rejected = {"the false alarm"}
        self.ungrounded: set = set()  # the claims a verifier session drops as ungrounded
        self.probability = lambda spec: 0.9  # what a classifier session answers for every finding and entry
        self.during = None
        self.specs: list = []
        self.spawns: list = []
        self.given: list = []  # the text of each findings file a session was given
        self.not_offered: list = []  # what each session in turn says of the config's MCP servers, [] after the last

    def __call__(self, spec, *, stop=None, spawn=None):
        self.specs.append(spec)
        self.spawns.append(spawn)
        instead = self.during(spec, stop) if self.during else None
        if instead is not None:
            return instead
        name = spec.reviewers["reviewers"][0]["name"]
        counts = {"name": name, "requests": 1, "replies": 1, "readable": 1}
        section: dict = {"errors": [], "warnings": []}
        if spec.review_type == "reasoning":
            section["chunks"] = 1
            section["reviewers"] = [{**counts, "chunks": 1,
                                     "findings": [finding_to_dict(item) for item in self.findings[name]]}]
        else:
            self.given.append(Path(spec.findings_file).read_text(encoding="utf-8"))
            supplied = read_findings_file(str(spec.findings_file), spec.review_type)
            listed = [finding_to_dict(item) for item in supplied.findings]
            if spec.review_type == "verifier":
                grounded = [item for item in supplied.findings if item.claim not in self.ungrounded]
                section.update(
                    findings=[finding_to_dict(item) for item in grounded],
                    ungrounded=[{"finding": finding_to_dict(item), "reason": "its quote is not there"}
                                for item in supplied.findings if item.claim in self.ungrounded],
                    reviewers=[{**counts, "gave_up": [], "decisions": [
                        {"finding": position, "verdict": "rejected" if item.claim in self.rejected else "confirmed",
                         "failing_input": "x", "wrong_result": "y", "reasoning": "because"}
                        for position, item in enumerate(grounded)]}])
            else:
                section["findings"] = [{**item, "verification": status}
                                       for item, status in zip(listed, supplied.statuses, strict=True)]
                rubric = [entry["name"] for entry in spec.reviewers["rubric"]]
                section["reviewers"] = [{**counts, "answers": [
                    {"finding": position, "probabilities": [{"entry": entry, "probability": self.probability(spec)}
                                                          for entry in rubric]}
                    for position in range(len(listed))]}]
        run_id = f"run-{len(self.specs)}"
        with contextlib.closing(reviewer_db_lib.connect(self.database)) as connection:
            connection.execute(
                "INSERT INTO runs (id, source, review_type, started_at, ended_at, wall_s, outcome, settings) "
                "VALUES (?, 'mcp', ?, 0, 1, 1, 'finished', ?)",
                (run_id, spec.review_type, json.dumps({"review_id": spec.review_id})))
            connection.commit()
        return pi_driver.HarnessResult(
            change=spec.change, review_type=spec.review_type, review_id=spec.review_id, stopped_by="completed",
            review_calls=1, elapsed_seconds=2.0,
            servers_not_offered=self.not_offered.pop(0) if self.not_offered else [],
            results=[{"type": spec.review_type, "run_id": run_id, "review_id": spec.review_id,
                      spec.review_type: section}])


REVIEWERS = [("general", "gemma", "reasoning"), ("second", "llama", "reasoning"), ("verifier", "deepseek", "verifier"),
             ("classifier", "llama", "classifier")]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.public = Path(folder.name).resolve() / "public"
        cls.change_list = cls.public.with_name("change_set.json")
        cls.change_list.write_text(json.dumps(make_public(cls.public)), encoding="utf-8")
        cls.cache = cls.public.with_name("cache")
        for change in changesets.load_change_set(cls.change_list):
            changesets.fetch_change(cls.cache, change, run=Docker(cls.public))

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.lm = fake.FakeLMStudio(fake.EXAMPLE_SIZES)
        self.docker = Docker(self.public)
        self.database = self.root / "logs" / "db" / pi_session_lib.DB_FILE_NAME
        self.sessions = Sessions(self.database)
        self.said: list = []
        self.checked_models: list = []
        (self.root / "configs").mkdir()
        self.config("three")

    def config(self, name, testing=None, stages=("reasoning", "verifier", "classifier"), reviewers=REVIEWERS):
        data = fake.reviewers_data(reviewers)
        data["stages"] = list(stages)
        data["testing"] = {"caller": {"model": "gemma"}, "changes": ["change-02"], **(testing or {})}
        path = self.root / "configs" / f"{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def setup(self, **over):
        values = dict(
            configs_dir=self.root / "configs", logs_dir=self.root / "logs", database=self.database,
            cache=self.cache, change_list=self.change_list, lock_path=self.root / "harness.lock", lmstudio_url=fake.URL, env={}, http=self.lm,
            findings_dir=self.root / "findings",
            which=lambda name: None, system="Darwin", machine="arm64", process=self.docker, session=self.sessions,
            checker=lambda model, need: self.checked_models.append(model), out=self.said.append)
        values.update(over)
        return orchestrate.Setup(**values)

    def run_command(self, *argv, **over):
        return orchestrate.main(list(argv), self.setup(**over))

    def run_config(self, *argv, **over):
        return self.run_command("run", *(argv or ("three",)), "--memory-gb", "64", **over)

    def text(self):
        return "\n".join(self.said)

    def run_folder(self):
        found = [path for path in (self.root / "logs").iterdir() if path.name != "db"]
        self.assertEqual(len(found), 1, found)
        return found[0]

    def report(self):
        return json.loads((self.run_folder() / "report.json").read_text(encoding="utf-8"))

    def markdown(self):
        return (self.run_folder() / "report.md").read_text(encoding="utf-8")

    def assert_ran_cleanly(self, still_loaded=()):
        self.assertEqual(self.lm.violations, [])
        self.assertEqual(self.lm.loaded_ids(), set(still_loaded))
        self.assertFalse(control.MachineLock(self.root / "harness.lock").held())


class CompleteRunTests(Base):
    def test_three_stages_with_several_reviewers_end_to_end(self):
        self.assertEqual(self.run_config(), 0, self.text())
        report = self.report()
        self.assertEqual((report["run"]["status"], report["run"]["exit_code"]), ("complete", 0))
        self.assertEqual([spec.review_type for spec in self.sessions.specs],
                         ["reasoning", "reasoning", "verifier", "classifier"])
        scores = report["reviews"][0]["scores"]
        # What each stage raised and kept, as counts: nothing says what a finding found.
        self.assertEqual((scores["before"]["claims"], scores["after"]["claims"]), (2, 1))
        self.assertEqual(scores["reviewers"]["general"]["claims"], 2)
        self.assertEqual(scores["reviewers"]["second"]["claims"], 0)
        for count in (scores["before"], scores["after"], *scores["reviewers"].values()):
            for gone in ("found", "missed"):
                self.assertNotIn(gone, count)
        self.assertTrue(report["totals"]["after"]["scored"])
        result = report["reviews"][0]["result"]
        self.assertEqual([row["status"] for row in result["verification"]].count("rejected"), 1)
        self.assertEqual([row["finding"]["claim"] for row in result["classification"]], ["the real bug"])
        counts = report["counts"]
        self.assertEqual((counts["sessions"], counts["sessions_usable"], counts["findings"], counts["rejected"]),
                         (4, 4, 2, 1))
        rows = {(row["stage"], row["reviewer"]): row for row in report["reviewers"]}
        self.assertEqual([rows[key]["usable"] for key in rows], [1, 1, 1, 1])
        self.assertEqual((rows[("verifier", "verifier")]["requests"], rows[("verifier", "verifier")]["readable"],
                          rows[("verifier", "verifier")]["seconds"]), (1, 1, 2.0))
        self.assertTrue(report["database"]["read"])
        self.assertEqual((report["database"]["integrity"], {r["status"] for r in report["database"]["records"]}),
                         ("ok", {"recorded"}))
        self.assertEqual((report["models"]["loaded_before"], report["models"]["loaded_after"]), ([], []))
        self.assertGreater(report["models"]["planned"]["loads"], 0)
        self.assertIn("loaded", [event["event"] for event in report["models"]["actual"]])
        self.assertEqual(report["baselines"], {"compared": False, "why": "the config has no baselines file"})
        self.assertEqual(sorted(set(self.checked_models)), ["deepseek", "gemma", "llama"])
        text = self.markdown()
        for words in ("**complete** (exit 0)", "After verification", "the real bug", "## Reviewers", "## Database",
                      "Counts: 2 combined finding(s) from reasoning; 0 dropped as ungrounded",
                      "claims verified: 1 confirmed, 0 disputed, 0 unchecked, 1 rejected"):
            self.assertIn(words, text)
        self.assertIn("report: ", self.text())
        self.assertIn("unloaded at the end: ", self.text())
        self.assert_ran_cleanly()

    def test_each_session_is_bound_to_its_change_and_review(self):
        self.assertEqual(self.run_command("run", "three", "--memory-gb", "64", "--timeout", "45"), 0, self.text())
        folder = self.run_folder()
        for spec, spawn in zip(self.sessions.specs, self.sessions.spawns, strict=True):
            self.assertIs(spawn, pi_session_lib.spawn_isolated)
            self.assertEqual((spec.model, spec.change, spec.timeout, spec.cache),
                             ("gemma", "change-02", 45, self.cache))
            self.assertEqual(spec.review_id, f"{folder.name}-change-02-r1")
            self.assertEqual(spec.lmstudio_url, pi_session_lib.container_url(fake.URL))
            self.assertEqual(spec.context_length, 16384)
            self.assertTrue(spec.keep_events)  # so a session that fails can be explained
            self.assertEqual(len(spec.reviewers["reviewers"]), 1)
            self.assertFalse(spec.reviewers["reviewers"][0]["loadOnDemand"])
        self.assertIsNone(self.sessions.specs[0].findings_file)
        self.assertTrue(Path(self.sessions.specs[2].findings_file).is_relative_to(folder))

    def test_a_configs_caller_context_is_what_the_model_is_loaded_with_and_each_session_is_told(self):
        # More than any reviewer on the same model asks for, so the number can only have come from `testing.caller`.
        self.config("wide", {"caller": {"model": "gemma", "contextLength": 32768}})
        self.assertEqual(self.run_config("wide"), 0, self.text())
        self.assertEqual({context for kind, model, *rest in self.lm.history if kind == "load" and model == "gemma"
                          for context in rest}, {32768})
        self.assertEqual({spec.context_length for spec in self.sessions.specs}, {32768})

    def test_a_configs_caller_prompt_is_what_each_session_is_told_and_the_report_names_it(self):
        (self.root / "configs" / "caller.md").write_text("type={type} params={params}", encoding="utf-8")
        self.config("prompted", {"caller": {"model": "gemma", "promptFile": "caller.md"}})
        self.assertEqual(self.run_config("prompted"), 0, self.text())
        for spec in self.sessions.specs:
            self.assertEqual(spec.prompt, pi_session_lib.caller_prompt("type={type} params={params}", spec.review_type))
        self.assertEqual(self.report()["run"]["caller_prompt"]["file"], "caller.md")
        self.assertIn("Caller prompt: caller.md (sha256 ", self.markdown())

    def test_without_a_caller_prompt_sessions_get_the_drivers_own(self):
        self.assertEqual(self.run_config(), 0, self.text())
        self.assertEqual({spec.prompt for spec in self.sessions.specs}, {None})
        self.assertIsNone(self.report()["run"]["caller_prompt"])
        self.assertNotIn("Caller prompt:", self.markdown())

    def test_a_configs_caller_temperature_reaches_each_session_and_the_report_names_it(self):
        self.config("warm", {"caller": {"model": "gemma", "temperature": 0.4}})
        self.assertEqual(self.run_config("warm"), 0, self.text())
        self.assertEqual({spec.caller_temperature for spec in self.sessions.specs}, {0.4})
        self.assertEqual(self.report()["run"]["caller_temperature"], 0.4)
        self.assertIn("Calling model: gemma (temperature 0.4).", self.markdown())

    def test_without_a_caller_temperature_none_is_passed_and_the_report_says_default(self):
        self.assertEqual(self.run_config(), 0, self.text())
        self.assertEqual({spec.caller_temperature for spec in self.sessions.specs}, {None})
        self.assertIsNone(self.report()["run"]["caller_temperature"])
        self.assertIn("Calling model: gemma (temperature default).", self.markdown())

    def test_a_configs_sampling_settings_reach_each_session_and_the_report_names_them(self):
        path = self.config("tuned", {"caller": {"model": "gemma", "topK": 20, "topP": 0.95}})
        data = json.loads(path.read_text(encoding="utf-8"))
        tuned = data["reviewers"][0]
        tuned["repeatPenalty"] = 1.1
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.run_config("tuned"), 0, self.text())
        self.assertEqual([dict(spec.caller_sampling) for spec in self.sessions.specs],
                         [{"top_k": 20, "top_p": 0.95}] * len(self.sessions.specs))
        report = self.report()
        self.assertEqual(report["run"]["caller_sampling"], {"topK": 20, "topP": 0.95})
        self.assertEqual({row["reviewer"]: row["sampling"] for row in report["reviewers"]},
                         {entry["name"]: {"repeatPenalty": 1.1} if entry["name"] == tuned["name"] else {}
                          for entry in data["reviewers"]})
        self.assertIn("Calling model: gemma (temperature default, topK: 20, topP: 0.95).", self.markdown())
        self.assertIn(f"Sampling settings:\n- {tuned['type'][0]} {tuned['name']}: repeatPenalty: 1.1", self.markdown())

    def test_with_no_sampling_settings_the_report_says_nothing_of_them(self):
        self.assertEqual(self.run_config(), 0, self.text())
        self.assertEqual(self.report()["run"]["caller_sampling"], {})
        self.assertNotIn("Sampling settings", self.markdown())

    def test_the_report_names_the_thinking_settings_of_the_reviewers_that_set_one(self):
        path = self.config("quiet")
        data = json.loads(path.read_text(encoding="utf-8"))
        quiet = data["reviewers"][0]
        quiet["thinking"] = False
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.run_config("quiet"), 0, self.text())
        self.assertEqual({row["reviewer"]: row["thinking"] for row in self.report()["reviewers"]},
                         {entry["name"]: {"thinking": False} if entry["name"] == quiet["name"] else {}
                          for entry in data["reviewers"]})
        self.assertIn(f"Thinking settings:\n- {quiet['type'][0]} {quiet['name']}: thinking: false", self.markdown())

    def test_the_report_names_the_output_limits_of_the_reviewers_that_set_one_but_no_classifiers(self):
        path = self.config("capped")
        data = json.loads(path.read_text(encoding="utf-8"))
        for entry in data["reviewers"]:
            entry["maxOutputTokens"] = 5000
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.run_config("capped"), 0, self.text())
        rows = {(row["stage"], row["reviewer"]): row["max_output_tokens"] for row in self.report()["reviewers"]}
        self.assertIn("classifier", {stage for stage, _ in rows})
        self.assertEqual(rows, {key: None if key[0] == "classifier" else 5000 for key in rows})
        listed = self.markdown().split("Output limits:\n", 1)[1].split("\n\n", 1)[0].splitlines()
        self.assertEqual(listed, [f"- {stage} {name}: maxOutputTokens: 5000" for stage, name in rows if stage != "classifier"])

    def test_with_no_output_limit_the_report_says_nothing_of_one(self):
        self.assertEqual(self.run_config(), 0, self.text())
        self.assertEqual({row["max_output_tokens"] for row in self.report()["reviewers"]}, {None})
        self.assertNotIn("Output limits", self.markdown())

    def test_a_callers_thinking_settings_reach_each_session_and_its_check_and_the_report_names_them(self):
        path = self.config("hush", {"caller": {"model": "gemma", "thinking": False, "topK": 20}})
        self.assertEqual(self.run_config("hush"), 0, self.text())
        self.assertEqual([dict(spec.caller_sampling) for spec in self.sessions.specs],
                         [{"top_k": 20, "reasoning_effort": "none"}] * len(self.sessions.specs))
        loaded = orchestrate.configs.load(path, change_list=None)
        self.assertEqual(loaded.demand().needs["gemma"].efforts[0], ("caller", "none"))
        report = self.report()["run"]
        self.assertEqual((report["caller_thinking"], report["caller_sampling"]), ({"thinking": False}, {"topK": 20}))
        self.assertIn("Calling model: gemma (temperature default, topK: 20, thinking: false).", self.markdown())

    def test_the_callers_mcp_servers_reach_each_session_and_the_report_says_which_never_reached_the_model(self):
        servers = {"notes": {"command": "npx", "env": {"TOKEN": "s3cret"}}, "gone": {"command": "no-such-program"}}
        self.config("more", {"caller": {"model": "gemma", "mcpServers": servers}})
        self.sessions.not_offered = [["gone"], None, ["gone"]]
        self.assertEqual(self.run_config("more"), 0, self.text())  # a server that is missing does not fail the run
        ran = len(self.sessions.specs)
        self.assertEqual([spec.mcp_servers for spec in self.sessions.specs], [servers] * ran)
        rows = self.report()["run"]["caller_mcp_servers"]
        self.assertEqual(rows, [{"server": "notes", "sessions": ran, "not_offered": 0, "unknown": 1},
                                {"server": "gone", "sessions": ran, "not_offered": 2, "unknown": 1}])
        said = self.markdown()
        self.assertIn("Calling model: gemma (temperature default, MCP servers: notes, gone).", said)
        self.assertIn(f"- MCP server 'gone': none of its tools reached the calling model in 2 of {ran} session(s) (not known for 1)", said)
        self.assertIn(f"- MCP server 'notes': whether its tools reached the calling model is not known for 1 of {ran} session(s)", said)
        self.assertNotIn("MCP server 'notes': none", said)
        self.assertNotIn("s3cret", said + json.dumps(self.report()))

    def test_a_server_no_session_could_tell_about_is_said_not_passed_over(self):
        self.config("blind", {"caller": {"model": "gemma", "mcpServers": {"notes": {"command": "x"}}}})
        self.sessions.not_offered = [None] * 10
        self.assertEqual(self.run_config("blind"), 0, self.text())
        ran = len(self.sessions.specs)
        self.assertIn(f"- MCP server 'notes': whether its tools reached the calling model is not known for {ran} of {ran} session(s)",
                      self.markdown())

    def test_a_report_from_before_a_config_could_name_servers_still_renders(self):
        self.config("plain")
        self.assertEqual(self.run_config("plain"), 0, self.text())
        report = self.report()
        self.assertEqual(report["run"].pop("caller_mcp_servers"), [])
        self.assertEqual(orchestrate.reports.render(report).strip(), self.markdown().strip())
        self.assertNotIn("MCP server", self.markdown())

    def test_the_report_names_the_temperature_of_each_reviewer(self):
        path = self.config("mixed")
        data = json.loads(path.read_text(encoding="utf-8"))
        warm = data["reviewers"][0]
        warm["temperature"] = 0.7
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.run_config("mixed"), 0, self.text())
        rows = self.report()["reviewers"]
        self.assertEqual({row["reviewer"]: row["temperature"] for row in rows},
                         {entry["name"]: entry.get("temperature", 0) for entry in data["reviewers"]})
        cells = [line.split("|")[4].strip() for line in self.markdown().splitlines() if f"| {warm['name']} |" in line]
        self.assertEqual(cells, ["0.7"])

    def test_several_changes_and_runs_with_a_budget_that_does_not_hold_every_model(self):
        self.config("three", {"changes": ["change-02", "change-06"], "runs": 2})
        self.sessions.findings["general"] = []
        self.assertEqual(self.run_command("run", "three", "--memory-gb", "30"), 0, self.text())
        report = self.report()
        self.assertFalse(report["models"]["planned"]["all_fit"])
        self.assertEqual([item["key"] for item in report["reviews"]],
                         ["change-02/run-1", "change-02/run-2", "change-06/run-1", "change-06/run-2"])
        self.assertEqual(report["totals"]["before"]["runs"], 2)
        self.assert_ran_cleanly()

    def test_a_model_loaded_by_hand_stays(self):
        self.lm.load_by_hand("llama", 8192)
        self.assertEqual(self.run_config(), 0, self.text())
        self.assertEqual(self.report()["models"]["loaded_after"], ["llama"])
        self.assert_ran_cleanly(still_loaded=["llama"])

    def test_a_classifier_with_no_verifier_has_no_after_score_and_no_verification(self):
        self.config("two", stages=("reasoning", "classifier"))
        self.assertEqual(self.run_config("two"), 0, self.text())
        item = self.report()["reviews"][0]
        self.assertIsNone(item["scores"]["after"])
        self.assertIsNone(item["result"]["verification"])
        self.assertEqual(len(item["result"]["classification"]), 2)  # grounded against the change's own files
        self.assertIsNone(self.report()["totals"]["after"])
        self.assertNotIn("After verification", self.markdown())

    def test_nothing_found_is_a_counted_empty_result(self):
        self.sessions.findings = {"general": [], "second": []}
        self.assertEqual(self.run_config(), 0, self.text())
        scores = self.report()["reviews"][0]["scores"]
        self.assertEqual((scores["after"]["scored"], scores["after"]["claims"]), (True, 0))
        self.assertEqual(len(self.sessions.specs), 2)

    def test_a_baselines_file_beside_the_config_is_read_and_a_bar_that_counted_found_bugs_is_refused(self):
        listed = json.loads(self.change_list.read_text(encoding="utf-8"))["changes"]
        metadata = {"changes": [change for change in listed if change["id"] == "change-02"]}
        (self.root / "configs" / "three.baselines.json").write_text(json.dumps(
            {"measured": "2026-11-28", "model": "m", "runType": "live", "metadata": metadata,
             "expect": {"min_diff_found": 2}}), encoding="utf-8")
        self.assertEqual(self.run_config(), 0, self.text())  # a baselines file never changes how the run ended
        baselines = self.report()["baselines"]
        self.assertFalse(baselines["compared"])
        self.assertIn("min_diff_found", baselines["why"])
        self.assertIn("not a live bar", baselines["why"])


class NotCleanRunTests(Base):
    def test_a_failed_reviewer_is_reported_and_never_counted_as_nothing_found(self):
        def during(spec, stop):
            if spec.reviewers["reviewers"][0]["name"] == "second":
                return pi_session_lib.RunResult(stopped_by="timeout", record=record, relay_counts={"requests": 6, "replies": 5})

        record = "".join(json.dumps(line) + "\n" for number in range(6) for line in (
            {"at": 100.0 + number, "event": "request", "id": number, "path": "/api/v0/chat/completions", "body": "{}"},
            {"at": 100.5 + number, "event": "reply", "id": number, "status": 200 if number < 5 else 500, "body": "{}"}))
        self.sessions.during = during
        self.assertEqual(self.run_config(), 0, self.text())
        report = self.report()
        (added,) = report["database"]["recovered"]
        self.assertEqual((added["reviewer"], added["requests"]), ("second", 6))
        self.assertIn("Added from the relay's record:", self.markdown())
        with contextlib.closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute("SELECT base_ref, head_ref, branch FROM runs WHERE id = ?", (added["run_id"],)).fetchall()
        self.assertEqual(rows, [(changesets.BASE_REF, changesets.HEAD_REF, changesets.HEAD_REF)])
        self.assertTrue((self.database.parent / pi_session_lib.METRICS_FILE_NAME).is_file())
        (timed_out,) = [row for row in report["reviewers"] if row["reviewer"] == "second"]
        self.assertEqual((timed_out["requests"], timed_out["replies"], timed_out["readable"], timed_out["uncounted"]),
                         (6, 5, None, {"readable": 1}))
        self.assertIn("| 6 | 5 | - |", self.markdown())
        self.assertIn(f"Sessions with counts that are not known ({timed_out['stage']} second: 1)", self.markdown())
        (path,) = self.run_folder().glob("findings/*/run-*/sessions/*second.requests.jsonl")
        self.assertEqual(path.read_text(encoding="utf-8"), record)
        self.assertNotIn("record", json.loads(path.with_name(path.name.replace(".requests.jsonl", ".json"))
                                              .read_text(encoding="utf-8"))["result"])
        scores = report["reviews"][0]["scores"]
        self.assertFalse(scores["reviewers"]["second"]["scored"])
        self.assertTrue(scores["before"]["partial"])
        self.assertFalse(report["baselines"]["compared"])
        text = self.markdown()
        self.assertIn("not counted", text)
        # This reviewer failed with a saved session, so nothing is said about unsaved ones; a row that has one says so.
        self.assertNotIn("Failures with no saved session", text)
        row = {**report["reviewers"][0], "unsaved": 1}
        self.assertIn(f"Failures with no saved session ({row['stage']} {row['reviewer']}: 1)",
                      reports.render({**report, "reviewers": [row]}))
        # The error is listed under a reviewer, so the report has to say first which model calls the tool.
        who = f"Every session runs on the calling model ({report['run']['caller']}), which calls the review tool."
        self.assertIn(who, text)
        self.assertLess(text.index(who), text.index("problem:"))
        self.assertIn("| Reviewer model |", text)
        self.assert_ran_cleanly()

    def test_every_reasoning_reviewer_failing_counts_nothing(self):
        self.sessions.during = lambda spec, stop: pi_session_lib.RunResult(stopped_by="error")
        self.assertEqual(self.run_config(), 1, self.text())
        report = self.report()
        for score in (report["reviews"][0]["scores"]["before"], report["reviews"][0]["scores"]["after"],
                      report["totals"]["before"], report["totals"]["after"]):
            self.assertFalse(score["scored"])
        self.assertNotIn("0 finding(s)", self.markdown())

    def test_an_unconfirmed_container_leaves_the_database_unread(self):
        def during(spec, stop):
            if spec.review_type == "classifier":
                return pi_session_lib.RunResult(stopped_by="error", container_unconfirmed=True)

        self.sessions.during = during
        self.assertEqual(self.run_config(), 1, self.text())
        self.assertFalse(self.report()["database"]["read"])
        self.assertIn("the database was not read", self.markdown())

    def test_a_report_that_cannot_be_written_is_not_a_clean_run(self):
        with mock.patch.object(reports, "write", side_effect=OSError("disk full")), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_config(), 1)
        self.assertIn("the report could not be made", self.text())
        self.assertIn("the run is incomplete (exit 1)", self.text())
        # What `stop` reads from another terminal must not still call it complete.
        state = control.read_state(self.run_folder()) or {}
        self.assertEqual(state.get("status"), control.INCOMPLETE)
        self.assertIn("the report could not be made", state.get("error", ""))
        self.assertEqual(state.get("left"), {})
        self.assert_ran_cleanly()

    def test_failed_model_checks_could_not_start_and_still_leave_a_report(self):
        self.assertEqual(self.run_config(checker=lambda model, need: f"{model} cannot end a turn"), 2, self.text())
        report = self.report()
        self.assertEqual((report["run"]["status"], self.sessions.specs), ("could-not-start", []))
        self.assertEqual(len(report["check_failures"]), 3)
        self.assertFalse(report["reviews"][0]["scores"]["before"]["scored"])
        self.assertIn("cannot end a turn", self.markdown())
        self.assert_ran_cleanly()

    def test_an_unexpected_error_still_leaves_a_report_with_what_was_saved(self):
        seen = []

        def out(line):
            self.said.append(line)

        def tell_breaks(self_, message):
            if message.endswith("usable") and not seen:
                seen.append(message)
                raise RuntimeError("the progress broke")
            return original(self_, message)

        original = control.Progress.__call__
        with mock.patch.object(control.Progress, "__call__", tell_breaks), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_config(out=out), 1, self.text())
        report = self.report()
        self.assertIn("the progress broke", report["error"])
        self.assertEqual(len(report["sessions"]), 1)
        self.assertFalse(report["totals"]["before"]["scored"])
        self.assert_ran_cleanly()


class StoppedRunTests(Base):
    def assert_stopped(self, still_loaded=()):
        report = self.report()
        self.assertEqual((report["run"]["status"], report["run"]["exit_code"]), ("stopped", 3))
        self.assertFalse(report["totals"]["before"]["scored"])
        self.assert_ran_cleanly(still_loaded)

    def test_the_stop_command_from_elsewhere_stops_the_run_and_says_what_it_unloaded(self):
        self.lm.load_by_hand("llama", 8192)
        said: list = []
        codes: list = []
        stopper = threading.Thread(target=lambda: codes.append(
            orchestrate.main(["stop"], self.setup(out=said.append))))

        def during(spec, stop):
            stopper.start()
            self.assertTrue(stop.wait(WAIT_SECONDS), "the stop never reached the session")
            return pi_session_lib.RunResult(stopped_by="stopped")

        self.sessions.during = during
        self.assertEqual(self.run_config(), 3, self.text())
        stopper.join(WAIT_SECONDS)
        self.assertFalse(stopper.is_alive())
        self.assertEqual(codes, [0], said)
        heard = "\n".join(said)
        self.assertIn("the run ended: stopped", heard)
        self.assertIn("unloaded at the end: ", heard)
        self.assertIn("gemma", heard)
        self.assertNotIn("llama", heard.split("unloaded at the end: ")[1].splitlines()[0])
        self.assertIn("no harness container is left", heard)
        self.assertEqual(len(self.sessions.specs), 1)
        self.assert_stopped(still_loaded=["llama"])

    def test_stop_reports_a_container_that_is_still_there(self):
        said: list = []
        codes: list = []
        stopper = threading.Thread(target=lambda: codes.append(
            orchestrate.main(["stop"], self.setup(out=said.append))))

        def during(spec, stop):
            self.docker.containers = ["claude-runway-pi-1"]
            stopper.start()
            self.assertTrue(stop.wait(WAIT_SECONDS))
            return pi_session_lib.RunResult(stopped_by="stopped", container_unconfirmed=True)

        self.sessions.during = during
        self.run_config()
        stopper.join(WAIT_SECONDS)
        self.assertEqual(codes, [1])
        self.assertIn("claude-runway-pi-1", "\n".join(said))

    def test_ctrl_c_during_a_session(self):
        def during(spec, stop):
            signal.raise_signal(signal.SIGINT)
            self.assertTrue(stop.wait(WAIT_SECONDS))
            return pi_session_lib.RunResult(stopped_by="stopped")

        self.sessions.during = during
        self.assertEqual(self.run_config(), 3, self.text())
        self.assert_stopped()

    def test_a_ctrl_c_while_the_report_is_written_does_not_lose_it(self):
        write = reports.write

        def interrupted(folder, report):
            signal.raise_signal(signal.SIGINT)
            return write(folder, report)

        with mock.patch.object(reports, "write", interrupted):
            self.assertEqual(self.run_config(), 0, self.text())
        self.assertEqual(self.report()["run"]["status"], "complete")


class StandaloneRunTests(Base):
    """Runs with no reasoning stage: fixed findings in, checks of the code out."""

    def setUp(self):
        super().setUp()
        self.findings_file("verifier", findings_document([HIT, ALARM, WRONG]))
        self.findings_file("classifier", findings_document([HIT, ALARM], ["confirmed", "unchecked"]))
        (self.root / "findings" / "expected.json").write_text(
            json.dumps({"verifier": {"change-02": [WRONG.claim]}}), encoding="utf-8")
        self.config("verify", stages=("verifier",), reviewers=[("verifier", "deepseek", "verifier")])
        self.config("classify", testing={"runs": 2}, stages=("classifier",),
                    reviewers=[("classifier", "llama", "classifier")])

    def findings_file(self, stage, data):
        path = self.root / "findings" / stage / "change-02.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def checks(self):
        return {check["check"]: check["passed"] for check in self.report()["checks"]}

    def assert_failed(self, code, check, *words):
        self.assertEqual(code, 1, self.text())
        report = self.report()
        self.assertEqual((report["run"]["status"], report["run"]["exit_code"]), ("incomplete", 1))
        self.assertEqual(control.read_state(self.run_folder())["status"], "incomplete")
        self.assertIs(self.checks()[check], False)
        self.assertIn(f"check FAILED: {check}", self.text())
        self.assertIn("the run is incomplete (exit 1)", self.text())
        for word in words:
            self.assertIn(word, self.markdown())

    def test_a_verifier_run_that_drops_what_it_should(self):
        self.sessions.ungrounded = {WRONG.claim}
        self.assertEqual(self.run_config("verify"), 0, self.text())
        self.assertEqual([spec.review_type for spec in self.sessions.specs], ["verifier"])
        self.assertEqual(self.checks(), {reports.NO_STAGE_ERRORS: True, reports.QUOTES: True})
        report = self.report()
        scores = report["reviews"][0]["scores"]
        self.assertIsNone(scores["before"])
        self.assertEqual(scores["after"]["claims"], 1)
        self.assertIsNone(report["totals"]["before"])
        self.assertTrue(report["totals"]["after"]["scored"])
        markdown = self.markdown()
        self.assertIn("## Checks", markdown)
        self.assertIn("3 fixed finding(s) given", markdown)
        self.assertNotIn("Before verification", markdown)
        self.assert_ran_cleanly()

    def test_a_wrong_quote_that_is_not_dropped_fails_the_run(self):
        self.assert_failed(self.run_config("verify"), reports.QUOTES, "not dropped, although its quote is wrong")

    def test_a_valid_quote_that_is_dropped_fails_the_run(self):
        self.sessions.ungrounded = {WRONG.claim, HIT.claim}
        self.assert_failed(self.run_config("verify"), reports.QUOTES, "dropped (its quote is not there): the real bug")

    def test_a_session_that_fails_fails_the_checks(self):
        self.sessions.during = lambda spec, stop: pi_session_lib.RunResult(review_type=spec.review_type, stopped_by="error")
        self.assert_failed(self.run_config("verify"), reports.NO_STAGE_ERRORS, "there is no verification result")

    def test_a_classifier_run_twice(self):
        self.assertEqual(self.run_config("classify"), 0, self.text())
        self.assertEqual([spec.review_type for spec in self.sessions.specs], ["classifier", "classifier"])
        self.assertEqual(self.checks(), {reports.NO_STAGE_ERRORS: True, reports.ANSWERS: True, reports.REPEATS: True})
        report = self.report()
        self.assertEqual([(item["scores"]["before"], item["scores"]["after"]) for item in report["reviews"]],
                         [(None, None), (None, None)])
        self.assertEqual((report["totals"]["before"], report["totals"]["after"]), (None, None))
        self.assertFalse(report["baselines"]["compared"])
        self.assertNotIn("verification: ", self.text())  # there is no score line to print
        self.assertIn("Classified:", self.markdown())
        self.assert_ran_cleanly()

    def test_one_run_says_the_repeat_was_not_checked(self):
        self.assertEqual(self.run_config("classify", "--runs", "1"), 0, self.text())
        self.assertEqual(len(self.sessions.specs), 1)
        self.assertIsNone(self.checks()[reports.REPEATS])
        self.assertIn(f"not checked: {reports.REPEATS}", self.markdown())

    def test_averages_that_move_between_runs_fail_the_run(self):
        self.sessions.probability = lambda spec: 0.9 if len(self.sessions.specs) == 1 else 0.7
        self.assert_failed(self.run_config("classify"), reports.REPEATS, "0.9000, 0.7000")

    def test_averages_within_the_tolerance_pass(self):
        self.sessions.probability = lambda spec: 0.9 if len(self.sessions.specs) == 1 else 0.85
        self.assertEqual(self.run_config("classify"), 0, self.text())


class TheLastLineOfARunTests(Base):
    """What a watcher of the output waits for: every `run` ends with it, however it ends."""

    def assert_ends(self, code, got):
        self.assertEqual(got, code, self.text())
        self.assertEqual(self.said[-1], f"run ended (exit {code})")
        self.assertEqual(sum(line.startswith("run ended ") for line in self.said), 1)

    def test_a_run_that_completes_and_one_that_only_plans(self):
        self.assert_ends(0, self.run_config())
        self.said.clear()
        self.assert_ends(0, self.run_command("run", "three", "--plan-only", "--memory-gb", "30"))

    def test_a_run_that_cannot_start(self):
        self.assert_ends(2, self.run_config("nope"))
        self.said.clear()
        self.docker.down = True
        self.assert_ends(2, self.run_config())

    def test_an_error_before_the_run(self):
        def down(*request):
            raise OSError("refused")

        self.assert_ends(2, self.run_command("run", "three", "--plan-only", http=down))

    def test_an_interrupt_before_the_run(self):
        with mock.patch.object(orchestrate, "precheck", side_effect=KeyboardInterrupt):
            self.assert_ends(3, self.run_config())

    def test_an_error_nobody_expected_still_ends_with_it(self):
        with mock.patch.object(orchestrate, "precheck", side_effect=RuntimeError("boom")), self.assertRaises(RuntimeError):
            self.run_config()
        self.assertEqual(self.said[-1], "run ended on an unexpected error")

    def test_the_other_commands_do_not_print_it(self):
        for command in ("list", "precheck", "stop"):
            with self.subTest(command):
                self.run_command(command)
                self.assertFalse(any(line.startswith("run ended ") for line in self.said), self.text())


class SessionLimitTests(Base):
    ENV = "CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS"

    def limits(self, *argv, testing=None, env=None):
        """The session limit every session of a run was given, and what the report says it was."""
        self.config("three", testing)
        self.assertEqual(self.run_config("three", *argv, env=env or {}), 0, self.text())
        run = self.report()["run"]
        given = {spec.timeout for spec in self.sessions.specs}
        self.assertEqual(given, {run["session_timeout_seconds"]}, self.text())
        self.assertIn(f"session limit: {run['session_timeout_seconds']:g} s (from {run['session_timeout_source']})", self.said)
        self.assertIn(f"Session limit: {run['session_timeout_seconds']:g} s (from {run['session_timeout_source']}).",
                      self.markdown())
        return run["session_timeout_seconds"], run["session_timeout_source"]

    def test_with_nothing_set_it_is_600(self):
        self.assertEqual(self.limits(), (600, "the default"))

    def test_the_reviewers_request_timeout_is_used_when_neither_the_command_nor_the_config_names_one(self):
        self.assertEqual(self.limits(env={self.ENV: "450"}), (450, self.ENV))

    def test_the_command_lines_limit_is_used_when_the_config_names_none(self):
        self.assertEqual(self.limits("--timeout", "700", env={self.ENV: "450"}), (700, "--timeout"))

    def test_the_configs_limit_wins_over_the_variable(self):
        self.assertEqual(self.limits(testing={"sessionTimeoutSeconds": 900}, env={self.ENV: "450"}),
                         (900, "the config's testing.sessionTimeoutSeconds"))

    def test_the_configs_limit_wins_over_the_command_line(self):
        self.assertEqual(self.limits("--timeout", "700", testing={"sessionTimeoutSeconds": 900}, env={self.ENV: "450"}),
                         (900, "the config's testing.sessionTimeoutSeconds"))

    def test_a_variable_that_is_no_number_refuses_the_run(self):
        self.assertEqual(self.run_config("three", "--timeout", "900", env={self.ENV: "soon"}), 2, self.text())
        self.assertIn(self.ENV, self.text())
        self.assertEqual((self.sessions.specs, self.lm.requested), ([], []))

    def test_a_reviewer_whose_request_limit_the_session_cannot_reach_is_warned_about_before_anything_loads(self):
        data = fake.reviewers_data(REVIEWERS + [("off", "gemma", "reasoning")])
        by_name = {entry["name"]: entry for entry in data["reviewers"]}
        by_name["general"]["timeoutSeconds"] = 300  # equal
        by_name["second"]["timeoutSeconds"] = 299  # shorter
        by_name["classifier"]["timeoutSeconds"] = 301  # longer, but its stage is not run
        by_name["off"].update(timeoutSeconds=999, active=False)
        data["stages"] = ["reasoning", "verifier"]
        data["testing"] = {"caller": {"model": "gemma"}, "changes": ["change-02"], "sessionTimeoutSeconds": 300}
        (self.root / "configs" / "warned.json").write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.run_command("run", "warned", "--plan-only", "--memory-gb", "64"), 0, self.text())
        warned = [line for line in self.said if line.startswith("WARNING: reviewer")]
        self.assertEqual(len(warned), 1, self.text())
        for word in ("'general'", "timeoutSeconds 300", "limit of 300 s"):
            self.assertIn(word, warned[0])
        self.assertEqual(self.lm.requested, [])
        self.said.clear()
        self.assertEqual(self.run_config("warned"), 0, self.text())  # a warning: the run goes on
        self.assertLess(self.said.index(warned[0]), self.said.index("precheck:"))


class RunsOverrideTests(Base):
    def test_runs_from_the_command_line_replace_the_configs(self):
        self.assertEqual(self.run_config("three", "--runs", "2"), 0, self.text())
        report = self.report()
        self.assertEqual((report["run"]["runs"], [item["key"] for item in report["reviews"]]),
                         (2, ["change-02/run-1", "change-02/run-2"]))
        self.assertEqual(report["checks"], [])  # a run with a reasoning stage has none

    def test_runs_must_be_1_or_more(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            self.run_config("three", "--runs", "0")
        self.assertEqual(caught.exception.code, 2)


class CouldNotStartTests(Base):
    def assert_nothing_ran(self, code, *words):
        self.assertEqual(code, 2, self.text())
        for word in words:
            self.assertIn(word, self.text())
        self.assertEqual((self.sessions.specs, self.lm.requested), ([], []))
        logs = self.root / "logs"
        self.assertEqual([p for p in logs.iterdir() if p.name != "db"] if logs.exists() else [], [])

    def test_a_config_that_cannot_run(self):
        self.config("bad", stages=("verifier",))  # no fixed findings are there for it
        self.assert_nothing_ran(self.run_config("bad"), "fixed findings for change-02")

    def test_no_such_config(self):
        self.assert_nothing_ran(self.run_config("nope"), "no config named")

    def test_another_run_holds_the_lock(self):
        with control.MachineLock(self.root / "harness.lock"):
            self.assert_nothing_ran(self.run_config(), "another review run")
        self.assertEqual(self.docker.commands, [])

    def test_a_leftover_container_refuses_the_run_and_leaves_the_database_alone(self):
        self.docker.containers = ["claude-runway-pi-9"]
        self.assert_nothing_ran(self.run_config(), "claude-runway-pi-9", "cannot start")
        self.assertFalse(self.database.exists())
        self.assertNotIn("rm", [command[0] for command in self.docker.commands])

    def test_docker_down_and_a_missing_image(self):
        self.docker.down = True
        self.assert_nothing_ran(self.run_config(), "Docker is not answering")
        self.assertFalse(self.database.exists())
        self.docker.down, self.docker.has_image = False, False
        self.said.clear()
        self.assert_nothing_ran(self.run_config(), "docker build -t")

    def test_a_refused_plan(self):
        self.assert_nothing_ran(self.run_command("run", "three", "--memory-gb", "13"), "refused", "does not fit")

    def test_a_calling_model_without_tool_use_is_refused_by_name_before_anything_loads(self):
        for capabilities in ([], None):  # none listed, and no `capabilities` key at all
            with self.subTest(capabilities=capabilities):
                self.lm.capabilities["gemma"] = capabilities
                self.said.clear()
                self.assert_nothing_ran(self.run_config(), "refused", "the calling model 'gemma' (testing.caller.model", "tool_use")
                self.said.clear()
                self.assert_nothing_ran(self.run_command("run", "three", "--plan-only", "--memory-gb", "64"),
                                        "the calling model 'gemma' (testing.caller.model")

    def test_a_calling_model_that_reports_tool_use_is_not_refused(self):
        self.lm.capabilities["gemma"] = ["tool_use"]
        self.assertEqual(self.run_command("run", "three", "--plan-only", "--memory-gb", "64"), 0, self.text())

    def test_a_budget_or_timeout_that_is_no_use(self):
        self.assert_nothing_ran(self.run_command("run", "three", "--memory-gb", "-1"), "--memory-gb")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            self.run_command("run", "three", "--timeout", "0")
        self.assertEqual(caught.exception.code, 2)

    def test_lm_studio_not_answering(self):
        def down(*request):
            raise OSError("refused")

        self.assert_nothing_ran(self.run_config(http=down), "cannot list LM Studio's models")


class PlanOnlyTests(Base):
    def test_it_shows_the_plan_and_touches_nothing(self):
        with control.MachineLock(self.root / "harness.lock"):  # needs no lock, so a run may be going on
            code = self.run_command("run", "three", "--plan-only", "--memory-gb", "30")
        self.assertEqual(code, 0, self.text())
        for words in ("budget: 30.00 GiB (--memory-gb)", "plan (", "sessions for 1 review(s)", "nothing was loaded"):
            self.assertIn(words, self.text())
        self.assertEqual((self.docker.commands, self.lm.requested, self.lm.chats), ([], [], []))
        self.assertFalse((self.root / "logs").exists())

    def test_the_detected_budget_is_shown_with_its_source(self):
        def run(command, timeout):
            return subprocess.CompletedProcess(command, 0, str(48 * fake.GIB) + "\n", "")

        self.assertEqual(self.run_command("run", "three", "--plan-only", run_command=run), 0, self.text())
        self.assertIn("detected: 2/3 of 48.00 GiB", self.text())


class ListTests(Base):
    def test_each_config_is_runnable_or_says_why(self):
        self.config("no-reasoning", stages=("verifier",))
        self.config("missing", reviewers=[("general", "nobody", "reasoning")], stages=("reasoning",))
        self.assertEqual(self.run_command("list", env={"CLAUDE_RUNWAY_REVIEW_MODEL_MEMORY_GB": "64"}), 0)
        text = self.text()
        self.assertIn("runnable      three", text)
        self.assertIn("    stages: reasoning, verifier, classifier; changes: change-02; runs: 1; caller: gemma", text)
        self.assertIn("not runnable  no-reasoning", text)
        self.assertIn("nobody is not downloaded", text)
        self.assertIn("1 of 3 config(s) runnable", text)
        self.assertEqual((self.lm.requested, self.docker.commands), ([], []))

    def test_a_calling_model_without_tool_use_is_not_runnable_and_the_line_names_it(self):
        self.config("other-caller", testing={"caller": {"model": "llama"}})
        self.lm.capabilities["gemma"] = []
        self.assertEqual(self.run_command("list", env={"CLAUDE_RUNWAY_REVIEW_MODEL_MEMORY_GB": "64"}), 0)
        text = self.text()
        self.assertIn("not runnable  three", text)
        self.assertIn("the calling model 'gemma' (testing.caller.model, or --caller of plan_check.py) does not report 'tool_use'", text)
        self.assertIn("runnable      other-caller", text)  # its caller still reports it
        self.assertIn("1 of 2 config(s) runnable", text)
        self.assertEqual((self.lm.requested, self.docker.commands), ([], []))

    def test_a_calling_model_that_is_not_downloaded_gets_only_that_problem(self):
        self.config("gone", testing={"caller": {"model": "nobody"}})
        self.assertEqual(self.run_command("list", env={"CLAUDE_RUNWAY_REVIEW_MODEL_MEMORY_GB": "64"}), 0)
        text = self.text()
        self.assertIn("nobody is not downloaded", text)
        self.assertNotIn("the calling model 'nobody'", text)

    def test_without_lm_studio_it_says_the_models_were_not_checked(self):
        def down(*request):
            raise OSError("refused")

        self.assertEqual(self.run_command("list", http=down), 0)
        self.assertIn("model checks skipped", self.text())
        self.assertIn("runnable      three (models not checked)", self.text())

    def test_every_config_in_the_repository_gets_an_answer(self):
        self.assertEqual(self.run_command("list", configs_dir=REPO_ROOT / "harness" / "live-tests" / "configs",
                                          findings_dir=None), 0)
        self.assertIn("config(s) runnable", self.said[-1])


class PrecheckTests(Base):
    def check(self, **over):
        return self.run_command("precheck", "--memory-gb", "64", **over)

    def test_all_well_and_the_database_is_made(self):
        self.assertEqual(self.check(), 0, self.text())
        self.assertIn("a run could start", self.text())
        self.assertTrue(self.database.is_file())
        self.assertFalse(control.MachineLock(self.root / "harness.lock").held())

    def test_a_database_that_is_there_is_not_opened(self):
        self.database.parent.mkdir(parents=True)
        self.database.write_bytes(b"untouched")
        self.assertEqual(self.check(), 0, self.text())
        self.assertEqual(self.database.read_bytes(), b"untouched")

    def test_missing_changes_are_fetched_once(self):
        cache = self.root / "cache"
        self.assertEqual(self.check(cache=cache), 0, self.text())
        self.assertIn("2 change(s) of the change set are in the cache (2 fetched now)", self.text())
        self.assertEqual(len(list(cache.iterdir())), 2)
        self.said.clear()
        self.assertEqual(self.check(cache=cache), 0, self.text())
        self.assertIn("2 change(s) of the change set are in the cache\n", self.text())

    def test_a_run_fetches_only_the_changes_it_reviews(self):
        cache = self.root / "cache"
        self.assertEqual(self.run_config("three", cache=cache), 0, self.text())
        self.assertEqual([path.name.rsplit("-", 1)[0] for path in cache.iterdir()], ["change-02"])

    def test_changes_that_cannot_be_fetched_are_each_named_and_nothing_runs(self):
        self.docker.public = self.root / "gone"
        self.assertEqual(self.check(cache=self.root / "cache"), 2)
        self.assertIn("git fetch failed for change-02", self.text())
        self.assertIn("git fetch failed for change-06", self.text())
        self.assertIn("1 check(s) failed", self.text())
        self.assertEqual(self.run_config("three", cache=self.root / "cache"), 2)
        self.assertEqual(self.sessions.specs, [])

    def test_a_change_list_that_cannot_be_read_fails_the_check(self):
        self.assertEqual(self.check(change_list=self.root / "no-list.json"), 2)
        self.assertIn("no-list.json", self.text())

    def test_the_containers_looked_for_are_the_ones_the_harness_names(self):
        session, trial = orchestrate.CONTAINER_PREFIXES
        self.assertEqual((session, trial), ("claude-runway-pi-", "claude-runway-db-check-"))
        self.assertIn('name = f"{spec.name_prefix}-{', inspect.getsource(inspect.unwrap(pi_session_lib.prepared_session)))
        self.assertIn('name = f"{CONTAINER_NAME_PREFIX}-{', inspect.getsource(shared_db_check.run_trial))

    def test_every_failure_is_reported_at_once(self):
        self.docker.has_image = False
        self.docker.containers = ["claude-runway-db-check-1"]

        def down(*request):
            raise OSError("refused")

        self.assertEqual(self.run_command("precheck", http=down, env={"CLAUDE_RUNWAY_REVIEW_MODEL_MEMORY_GB": "x"}), 2)
        self.assertIn("4 check(s) failed", self.text())

    def test_what_a_killed_run_left_is_named_and_not_unloaded(self):
        dead = self.root / "logs" / "dead-run"
        dead.mkdir(parents=True)
        control.write_state(dead, control.RUNNING)
        (dead / control.RECORD_FILE).write_text(json.dumps({"event": "loaded", "model": "llama"}) + "\n",
                                                encoding="utf-8")
        self.lm.load_by_hand("llama", 8192)
        self.assertEqual(self.check(), 0, self.text())
        self.assertIn("dead-run never ended; may have left loaded: llama", self.text())
        self.assertEqual(self.lm.loaded_ids(), {"llama"})

    def test_it_refuses_while_a_run_is_active_and_looks_at_nothing(self):
        with control.MachineLock(self.root / "harness.lock"):
            self.assertEqual(self.check(), 2)
        self.assertEqual(self.docker.commands, [])
        self.assertFalse(self.database.exists())


class StopCommandTests(Base):
    def test_no_run(self):
        self.assertEqual(self.run_command("stop"), 0)
        self.assertIn("no harness run is active", self.text())

    def test_during_a_precheck(self):
        with control.MachineLock(self.root / "harness.lock"):
            self.assertEqual(self.run_command("stop"), 1)
        self.assertIn("precheck is under way", self.text())

    def test_another_run_seen_afterwards_is_named_and_its_containers_are_not_blamed_on_the_asked_one(self):
        asked, another = self.root / "asked", self.root / "another"
        found = control.StopReport(control.ENDED, asked, {"status": "stopped", "unloaded": ["m"], "left": {}}, another)
        self.docker.containers = ["claude-runway-pi-of-the-other-run"]
        with mock.patch.object(control, "stop_run", return_value=found):
            self.assertEqual(self.run_command("stop"), 1)
        self.assertIn(f"another run holds the lock now ({another}): it was NOT asked to stop", self.text())
        self.assertNotIn("claude-runway-pi-of-the-other-run", self.text())
        self.assertEqual(self.docker.commands, [])


    def test_a_judge_that_was_asked_to_stop_is_said_to_have_ended_and_no_run_state_or_container_is_looked_at(self):
        folder = self.root / "judged"
        found = control.StopReport(control.ENDED, folder, {"status": "complete"}, None, control.JUDGE_KIND)
        with mock.patch.object(control, "stop_run", return_value=found):
            self.assertEqual(self.run_command("stop"), 0)
        self.assertIn(f"the judge of {folder} ended", self.text())
        self.assertNotIn("the run ended", self.text())
        self.assertEqual(self.docker.commands, [])


class JudgeBase(Base):
    """A finished run and a fake judge for it."""

    def setUp(self):
        super().setUp()
        self.lm.sizes["judge"] = fake.gib(6)
        self.asked: list = []
        self.limits: list = []  # `(context length, max reply tokens or 0)` each asker was made with
        self.temperatures: list = []  # the temperature each asker was made with
        self.samplings: list = []  # the sampling settings each asker was made with
        self.replies: dict = {}  # a claim's words -> the reply; anything else is "none"

    def asker(self, url, model, timeout, context_length, max_reply_tokens, temperature, sampling):
        self.limits.append((context_length, max_reply_tokens))
        self.temperatures.append(temperature)
        self.samplings.append(dict(sampling))

        def ask(system, content):
            self.asked.append((model, timeout, content))
            for words, reply in self.replies.items():
                if words in content:
                    return reply
            return "MATCH: none\nREASON: nothing like it"
        return ask

    def judge_node(self, model="judge", prompt="the judge prompt\n", **over):
        """A complete `testing.judge`, with its prompt file written."""
        (self.root / "prompts").mkdir(exist_ok=True)
        (self.root / "prompts" / "judge.md").write_text(prompt, encoding="utf-8")
        node = {"model": model, "contextLength": CONTEXT, "promptFile": "../prompts/judge.md"}
        node.update(over)
        return node

    def full_run(self, judge="judge", stages=("reasoning", "verifier", "classifier"), prompt="the judge prompt\n", **over):
        testing = {"judge": self.judge_node(judge, prompt, **over)} if judge else None
        self.config("three", testing=testing, stages=stages)
        self.assertEqual(self.run_config(), 0, self.text())
        self.said.clear()
        return self.run_folder()

    def judge(self, folder, *argv, **over):
        return self.run_command("judge", str(folder), *argv, judge_asker=self.asker, **over)

    def judged(self, folder):
        return json.loads((folder / "judge.json").read_text(encoding="utf-8"))


class JudgeCommandTests(JudgeBase):
    """`orchestrate.py judge`: the judge is loaded for its own step after a finished full-pipeline run, and unloaded."""

    def test_the_config_names_the_model_which_is_loaded_for_the_step_and_unloaded_after_it(self):
        folder = self.full_run()
        before = (folder / "report.json").read_bytes()
        self.replies = {"the real bug": "MATCH: F1\nREASON: it is the inverted test"}
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual([(model, content.count("Claim: ")) for model, _timeout, content in self.asked],
                         [("judge", 1)] * 2)
        self.assertIn(("load", "judge", CONTEXT), self.lm.history)  # the config's contextLength
        self.assertEqual(self.limits, [(CONTEXT, 0)])  # and no maxReplyTokens: each reply's limit is worked out
        self.assertEqual(self.lm.history[-1], ("unload", "judge"))
        self.assertEqual(self.lm.loaded_ids(), set())
        result = self.judged(folder)
        self.assertEqual((result["model"], result["counts"]["findings"], result["counts"]["not_judged"]), ("judge", 2, 0))
        outcomes = {row["finding"]["claim"]: (row["outcome"], row["judge"]["match"]) for row in result["findings"]}
        self.assertEqual(outcomes["the real bug"], ("classified", "F1"))
        self.assertEqual([row["outcome"] for row in result["findings"]].count("rejected by verification"), 1)
        self.assertTrue((folder / "judge.md").is_file())
        self.assertEqual((folder / "report.json").read_bytes(), before)  # the run's own report is not touched
        self.assertIn("judged 2 finding(s): 1 give the fix's reason, 0 a different reason on a changed line, 1 unrelated", self.text())
        self.assertIn("defects: 1 of 1 found (F1)", self.text())
        self.assertIn("the rubric: ", self.text())
        self.assertIn("judge: ", self.text())
        self.assert_ran_cleanly()

    def test_the_last_line_says_how_it_ended_whatever_happened_and_is_printed_once(self):
        folder = self.full_run()
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual(self.said[-1], "judge ended (exit 0)")
        self.said.clear()
        self.assertEqual(self.run_command("judge", "no-such-run", judge_asker=self.asker), 2)  # it could not start
        self.assertEqual(self.said[-1], "judge ended (exit 2)")
        self.said.clear()
        with mock.patch.object(orchestrate.judging, "read_report", side_effect=RuntimeError("boom")), \
                self.assertRaises(RuntimeError):
            self.judge(folder)
        self.assertEqual(self.said[-1], "judge ended on an unexpected error")
        self.assertEqual(sum(line.startswith("judge ended ") for line in self.said), 1)

    def test_a_run_prints_no_judge_line_and_the_other_commands_neither(self):
        self.assertEqual(self.run_config(), 0, self.text())
        for command in ("list", "precheck", "stop"):
            self.run_command(command)
        self.assertFalse(any(line.startswith("judge ended ") for line in self.said), self.text())

    def test_a_second_judge_of_the_same_run_says_it_replaces_the_first_and_names_its_model(self):
        folder = self.full_run(judge="seed-coder")
        self.lm.sizes["seed-coder"] = fake.gib(6)
        self.lm.sizes["other"] = fake.gib(6)
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertNotIn("is replaced", self.text())  # nothing was there
        self.said.clear()
        self.assertEqual(self.judge(folder, "--judge-model", "other"), 0, self.text())
        self.assertIn("earlier judge result (judged by seed-coder) is replaced", self.text())
        self.assertEqual(self.judged(folder)["model"], "other")

    def test_the_run_can_be_named_by_its_folder_name_and_a_wrong_name_is_said(self):
        folder = self.full_run()
        self.assertEqual(self.run_command("judge", folder.name, judge_asker=self.asker), 0, self.text())
        self.said.clear()
        self.assertEqual(self.run_command("judge", "no-such-run", judge_asker=self.asker), 2)
        self.assertIn("there is no run folder 'no-such-run'", self.text())

    def test_judge_model_on_the_command_line_replaces_the_configs(self):
        folder = self.full_run(judge="seed-coder")
        self.lm.sizes["other"] = fake.gib(6)
        self.assertEqual(self.judge(folder, "--judge-model", "other"), 0, self.text())
        self.assertEqual({model for model, _t, _c in self.asked}, {"other"})
        self.assertEqual(self.judged(folder)["model"], "other")

    def test_the_model_is_given_the_prompt_file_as_its_system_text_and_the_result_names_the_file(self):
        systems: list = []

        def asker(url, model, timeout, context_length, max_reply_tokens, temperature, sampling):
            return lambda system, content: systems.append(system) or "MATCH: none\nREASON: x"
        folder = self.full_run(prompt="Reply with MATCH and REASON.\n")
        self.assertEqual(self.run_command("judge", str(folder), judge_asker=asker), 0, self.text())
        self.assertEqual(set(systems), {"Reply with MATCH and REASON.\n"})
        self.assertEqual(self.judged(folder)["prompt"]["file"], "../prompts/judge.md")
        self.assertIn("`../prompts/judge.md` (sha256 ", (folder / "judge.md").read_text(encoding="utf-8"))

    def test_a_config_with_no_judge_is_refused_even_with_a_model_on_the_command_line_and_nothing_is_loaded(self):
        folder = self.full_run(judge=None)
        for argv in ((), ("--judge-model", "judge")):
            with self.subTest(argv=argv):
                self.said.clear()
                self.assertEqual(self.judge(folder, *argv), 2)
                self.assertIn("no judge settings", self.text())
                self.assertNotIn(("load", "judge", CONTEXT), self.lm.history)
                self.assertFalse((folder / "judge.json").exists())

    def test_the_judge_is_asked_at_its_configs_temperature_and_the_result_names_it(self):
        folder = self.full_run(temperature=0.5)
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual(self.temperatures, [0.5])
        self.assertEqual(self.judged(folder)["temperature"], 0.5)
        self.assertIn("at temperature 0.5 with the prompt", (folder / "judge.md").read_text(encoding="utf-8"))

    def test_a_judge_with_no_temperature_is_asked_at_0(self):
        folder = self.full_run()
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual(self.temperatures, [0])
        self.assertEqual(self.judged(folder)["temperature"], 0)

    def test_the_judges_request_carries_its_temperature(self):
        import openai_lib
        done = mock.Mock(return_value="MATCH: none\nREASON: x")
        with mock.patch.object(openai_lib, "complete", done), mock.patch.object(openai_lib, "take_cut_off", return_value=None):
            orchestrate.make_judge_ask("http://x", "judge", 5, 8192)("s", "c")
            orchestrate.make_judge_ask("http://x", "judge", 5, 8192, temperature=0.5)("s", "c")
        self.assertEqual([call.kwargs["temperature"] for call in done.call_args_list], [0, 0.5])

    def test_the_judge_is_asked_with_its_configs_sampling_settings_and_the_result_names_them(self):
        folder = self.full_run(topK=20, repeatPenalty=1.1)
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual(self.samplings, [{"top_k": 20, "repeat_penalty": 1.1}])
        self.assertEqual(self.judged(folder)["sampling"], {"topK": 20, "repeatPenalty": 1.1})
        self.assertIn("at temperature 0, topK: 20, repeatPenalty: 1.1 with the prompt",
                      (folder / "judge.md").read_text(encoding="utf-8"))

    def test_the_judges_request_carries_its_sampling_settings(self):
        import openai_lib
        done = mock.Mock(return_value="MATCH: none\nREASON: x")
        with mock.patch.object(openai_lib, "complete", done), mock.patch.object(openai_lib, "take_cut_off", return_value=None):
            orchestrate.make_judge_ask("http://x", "judge", 5, 8192, sampling={"top_k": 20})("s", "c")
            orchestrate.make_judge_ask("http://x", "judge", 5, 8192)("s", "c")
        self.assertEqual(done.call_args_list[0].kwargs["top_k"], 20)
        self.assertNotIn("top_k", done.call_args_list[1].kwargs)

    def test_the_judge_is_asked_with_its_configs_reasoning_effort_and_the_result_names_the_setting(self):
        folder = self.full_run(reasoningEffort="low")
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual(self.samplings, [{"reasoning_effort": "low"}])
        self.assertEqual(self.judged(folder)["thinking"], {"reasoningEffort": "low"})
        self.assertIn("at temperature 0, reasoningEffort: low with the prompt", (folder / "judge.md").read_text(encoding="utf-8"))

    def test_each_configs_own_numbers_are_used(self):
        folder = self.full_run(contextLength=3000, maxReplyTokens=REPLY_TOKENS)
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertIn(("load", "judge", 3000), self.lm.history)
        self.assertEqual(self.limits, [(3000, REPLY_TOKENS)])

    def test_the_time_one_request_may_take_is_the_command_lines_else_the_configs_else_the_commands_own(self):
        import shutil
        default = orchestrate.judging.REQUEST_TIMEOUT_SECONDS
        # `(timeoutSeconds in the config, --timeout, the seconds a request is given)`. `full_run` wants one run folder.
        for config_says, line_says, expected in ((None, None, default), (90, None, 90), (90, 30, 30), (None, 30, 30)):
            with self.subTest(config=config_says, command_line=line_says):
                self.asked.clear()
                folder = self.full_run(**({"timeoutSeconds": config_says} if config_says else {}))
                self.assertEqual(self.judge(folder, *(("--timeout", str(line_says)) if line_says else ())), 0, self.text())
                self.assertEqual({timeout for _model, timeout, _content in self.asked}, {expected})
                shutil.rmtree(folder)

    def test_a_request_that_ran_out_of_time_says_the_limit_and_which_settings_change_it(self):
        import openai_lib
        with mock.patch.object(openai_lib, "complete", mock.Mock(return_value=None)), \
                mock.patch.object(openai_lib, "take_failure", return_value=("timeout", "read timed out")):
            ask = orchestrate.make_judge_ask("http://x", "judge", 90, 8192)
            with self.assertRaises(orchestrate.judging.AskFailed) as caught:
                ask("system", "content")
        self.assertIn("90-second limit", str(caught.exception))
        self.assertIn("testing.judge.timeoutSeconds", str(caught.exception))
        self.assertIn("--timeout", str(caught.exception))

    def test_a_reply_limit_is_the_rooms_the_context_has_left_so_that_a_thinking_model_is_not_cut_off_early(self):
        import openai_lib
        from reasoning_reviewer_lib import output_limit_for
        context, system, content = 8192, "s" * 700, "c" * 2300
        done = mock.Mock(return_value="MATCH: none\nREASON: x")
        with mock.patch.object(openai_lib, "complete", done), mock.patch.object(openai_lib, "take_cut_off", return_value=None):
            orchestrate.make_judge_ask("http://x", "judge", 5, context)(system, content)
        limit = done.call_args.kwargs["max_tokens"]
        self.assertEqual(limit, output_limit_for(context, len(system) + len(content)))
        # A thinking model spent about 3000 tokens on one finding: that must fit, with the room the request leaves to spare.
        self.assertGreater(limit, 3000)
        self.assertLessEqual(limit, context)

    def test_the_limit_follows_each_request_and_never_falls_under_a_quarter_of_the_context(self):
        import openai_lib
        done = mock.Mock(return_value="MATCH: none\nREASON: x")
        with mock.patch.object(openai_lib, "complete", done), mock.patch.object(openai_lib, "take_cut_off", return_value=None):
            ask = orchestrate.make_judge_ask("http://x", "judge", 5, 4096)
            ask("s", "c" * 400)
            ask("s", "c" * 4000)
            ask("s", "c" * 100000)  # more than the context holds
        short, long, huge = (call.kwargs["max_tokens"] for call in done.call_args_list)
        self.assertGreater(short, long)
        self.assertEqual(huge, 4096 // 4)

    def test_a_reply_cut_off_at_the_limit_is_unjudged_and_the_message_says_how_much_was_thinking_and_what_to_raise(self):
        import openai_lib
        cut = mock.Mock(return_value="MATCH: F1\nREASON: partial")
        with mock.patch.object(openai_lib, "complete", cut), \
                mock.patch.object(openai_lib, "take_cut_off", return_value=openai_lib.CutOff(7000, 6990)):
            ask = orchestrate.make_judge_ask("http://x", "judge", 5, 8192)
            with self.assertRaises(orchestrate.judging.AskFailed) as caught:
                ask("system", "content")
        limit = cut.call_args.kwargs["max_tokens"]
        self.assertIn(f"{limit}-token limit", str(caught.exception))
        self.assertIn("6990 of those tokens were thinking", str(caught.exception))
        self.assertIn("testing.judge.contextLength", str(caught.exception))
        self.assertNotIn("maxReplyTokens", str(caught.exception))

    def test_a_reply_a_full_context_stopped_is_unjudged_and_the_message_says_the_context_was_full(self):
        import openai_lib
        with mock.patch.object(openai_lib, "complete", mock.Mock(return_value="MATCH: F1")), \
                mock.patch.object(openai_lib, "take_cut_off", return_value=openai_lib.CutOff(None, 3000, 4000)):
            ask = orchestrate.make_judge_ask("http://x", "judge", 5, 8192)
            with self.assertRaises(orchestrate.judging.AskFailed) as caught:
                ask("system", "content")
        self.assertIn("the context was full", str(caught.exception))
        self.assertIn("(3000 of its 4000 output tokens were thinking)", str(caught.exception))
        self.assertNotIn("-token limit", str(caught.exception))

    def test_a_maxreplytokens_in_the_config_replaces_the_limit_and_the_message_names_it(self):
        import openai_lib
        cut = mock.Mock(return_value="MATCH: F1\nREASON: partial")
        with mock.patch.object(openai_lib, "complete", cut), \
                mock.patch.object(openai_lib, "take_cut_off", return_value=openai_lib.CutOff(900)):
            ask = orchestrate.make_judge_ask("http://x", "judge", 5, 8192, 900)
            with self.assertRaises(orchestrate.judging.AskFailed) as caught:
                ask("system", "content")
        self.assertEqual(cut.call_args.kwargs["max_tokens"], 900)
        self.assertIn("900-token limit", str(caught.exception))
        self.assertIn("testing.judge.maxReplyTokens", str(caught.exception))
        self.assertNotIn("thinking", str(caught.exception))

    def test_a_model_that_made_the_run_is_refused_unless_it_is_allowed(self):
        folder = self.full_run()
        self.assertEqual(self.judge(folder, "--judge-model", "llama"), 2)
        self.assertIn("grade its own work", self.text())
        self.assertEqual(self.asked, [])
        self.said.clear()
        self.assertEqual(self.judge(folder, "--judge-model", "llama", "--allow-same-model"), 0, self.text())
        self.assertEqual({model for model, _t, _c in self.asked}, {"llama"})

    def test_the_calling_model_is_not_refused_as_judge_because_it_writes_no_finding(self):
        self.lm.sizes["caller-only"] = fake.gib(6)
        testing = {"caller": {"model": "caller-only"}, "judge": self.judge_node("caller-only")}
        self.config("three", testing=testing, stages=("reasoning", "verifier", "classifier"))
        self.assertEqual(self.run_config(), 0, self.text())
        folder = self.run_folder()
        self.assertEqual(json.loads((folder / "report.json").read_text(encoding="utf-8"))["run"]["caller"], "caller-only")
        self.said.clear()
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertNotIn("grade its own work", self.text())
        self.assertEqual({model for model, _t, _c in self.asked}, {"caller-only"})

    def test_a_model_that_is_not_downloaded_is_said_and_nothing_is_asked(self):
        folder = self.full_run(judge="not-here")
        self.assertEqual(self.judge(folder), 2)
        self.assertIn("not-here is not downloaded", self.text())
        self.assertEqual(self.asked, [])

    def test_a_run_with_no_classifier_stage_is_judged_and_nothing_is_said_of_a_rubric(self):
        folder = self.full_run(stages=("reasoning", "verifier"))
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual(sorted(row["outcome"] for row in self.judged(folder)["findings"]), ["kept", "rejected by verification"])
        self.assertIn("defects: 0 of 1 found", self.text())
        self.assertNotIn("the rubric", self.text())

    def fixed_run(self, **over):
        """A finished classifier-only run, which starts from the fixed findings of change-02 (the real bug and nothing else)."""
        path = self.root / "findings" / "classifier" / "change-02.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(findings_document([HIT], ["unchecked"])), encoding="utf-8")
        return self.full_run(stages=("classifier",), **over)

    def test_a_run_with_no_reasoning_stage_is_judged_over_every_defect_with_none_called_expected(self):
        folder = self.fixed_run()
        self.replies = {"the real bug": "MATCH: F1\nREASON: it is the inverted test"}
        self.assertEqual(self.judge(folder), 0, self.text())
        result = self.judged(folder)
        self.assertEqual((result["counts"]["findings"], result["counts"]["not_judged"], result["expected"]), (1, 0, None))
        self.assertEqual([(d["id"], d["found"]) for d in result["defects"]], [("F1", 1)])
        self.assertIn("defects: 1 of 1 found (F1)", self.text())
        self.assertTrue((folder / "judge.md").is_file())
        self.assert_ran_cleanly()

    def test_all_says_every_known_defect_is_expected_and_a_missed_one_is_reported_with_exit_0(self):
        folder = self.fixed_run(findings="all")
        self.replies = {"the real bug": "MATCH: none\nREASON: it says something else"}
        self.assertEqual(self.judge(folder), 0, self.text())  # a defect that was not found is a result, not a problem
        result = self.judged(folder)
        self.assertEqual(result["expected"], "all")
        self.assertEqual([(d["id"], d["found"], d["missed"]) for d in result["defects"]], [("F1", 0, 1)])
        self.assertIn("defects: 0 of 1 expected defects found", self.text())
        self.assertIn("## The expected defects", (folder / "judge.md").read_text(encoding="utf-8"))

    def test_a_list_judges_only_the_listed_changes(self):
        folder = self.fixed_run(findings=[{"key": "change-02"}])
        self.replies = {"the real bug": "MATCH: F1\nREASON: it is the inverted test"}
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual(self.judged(folder)["expected"], {"change-02": ["F1"]})
        self.assertIn("defects: 1 of 1 expected defects found (F1)", self.text())

    def test_the_expectation_is_checked_against_the_change_list_before_anything_is_loaded(self):
        folder = self.fixed_run()
        config = Path(json.loads((folder / "report.json").read_text(encoding="utf-8"))["run"]["config_path"])
        data = json.loads(config.read_text(encoding="utf-8"))
        data["testing"]["judge"]["findings"] = [{"key": "change-02", "defects": ["F9"]}]
        config.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.judge(folder), 2)
        self.assertIn("no defect 'F9'", self.text())
        self.assertEqual(self.asked, [])
        self.assertEqual(self.lm.loaded_ids(), set())

    def test_a_finding_the_judge_cannot_be_read_for_makes_the_exit_code_1_and_the_model_is_still_unloaded(self):
        folder = self.full_run()
        self.replies = {"the real bug": "I think it is F1"}
        self.assertEqual(self.judge(folder), 1, self.text())
        self.assertEqual(self.judged(folder)["counts"]["not_judged"], 1)
        self.assertEqual(self.lm.loaded_ids(), set())

    def test_a_model_someone_loaded_is_used_and_left_loaded(self):
        folder = self.full_run()
        self.lm.load_by_hand("judge")
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual(self.lm.loaded_ids(), {"judge"})
        self.assertNotIn(("unload", "judge"), self.lm.history)

    def test_ctrl_c_during_the_step_stops_it_and_unloads_the_model(self):
        folder = self.full_run()

        def interrupted(url, model, timeout, context_length, max_reply_tokens, temperature, sampling):
            def ask(system, content):
                raise KeyboardInterrupt
            return ask

        self.assertEqual(self.run_command("judge", str(folder), judge_asker=interrupted), orchestrate.EXIT_STOPPED)
        self.assertEqual(self.lm.loaded_ids(), set())
        self.assertFalse((folder / "judge.json").exists())

    def test_stop_asks_a_running_judge_to_stop_between_two_findings_and_it_unloads_and_writes_nothing(self):
        folder = self.full_run()
        lock = control.MachineLock(self.root / "harness.lock")
        seen: list = []
        asked: list = []

        def stopping(url, model, timeout, context_length, max_reply_tokens, temperature, sampling):
            def ask(system, content):
                asked.append(content)
                seen.append(lock.active())
                control.request_stop(folder)  # what `stop` writes
                return "MATCH: none\nREASON: nothing like it"
            return ask

        self.assertEqual(self.run_command("judge", str(folder), judge_asker=stopping), orchestrate.EXIT_STOPPED, self.text())
        self.assertEqual(len(asked), 1)
        self.assertEqual(seen, [(folder.resolve(), control.JUDGE_KIND)])
        self.assertIn("asked to stop: nothing was written", self.text())
        self.assertEqual(self.lm.loaded_ids(), set())
        self.assertFalse((folder / "judge.json").exists())
        self.assertFalse(control.stop_requested(folder))
        self.assertFalse(lock.held())

    def test_the_result_is_written_while_the_judge_still_holds_the_lock(self):
        folder = self.full_run()
        held: list = []
        real = orchestrate.judging.write

        def spy(where, result):
            held.append(control.MachineLock(self.root / "harness.lock").held())
            return real(where, result)

        with mock.patch.object(orchestrate.judging, "write", spy):
            self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual(held, [True])

    def test_a_stop_request_left_in_the_folder_does_not_stop_the_next_judge(self):
        folder = self.full_run()
        control.request_stop(folder)
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertTrue((folder / "judge.json").exists())
        self.assertFalse(control.stop_requested(folder))

    def test_a_model_that_will_not_load_is_said_not_a_traceback(self):
        folder = self.full_run()
        self.lm.load_faults["judge"] = ["refuse"]
        self.assertEqual(self.judge(folder), 2)
        self.assertIn("could not be loaded", self.text())

    def test_list_shows_each_configs_judge_model_and_warns_when_it_is_not_downloaded(self):
        self.config("three", testing={"judge": self.judge_node("judge")})
        self.config("gone", testing={"judge": self.judge_node("not-here")})
        self.assertEqual(self.run_command("list"), 0)
        text = self.text()
        self.assertIn("judge: judge\n", text + "\n")
        self.assertIn("judge: not-here (NOT DOWNLOADED", text)


CONTEXT = 4096  # what the judge tests' configs give as `testing.judge.contextLength`
REPLY_TOKENS = 777  # what a test gives as `testing.judge.maxReplyTokens`, which the configs of these tests leave out


class BaselinesCommandTests(JudgeBase):
    """`record` writes a config's baselines file from a judged run, and `judge` sets a later run beside it."""

    FOUND = {"the real bug": "MATCH: F1\nREASON: it is the inverted test"}

    def lms(self, command, timeout):
        listed = [{"modelKey": "gemma", "format": "safetensors", "quantization": {"name": "4bit"}, "publisher": "google"}]
        return subprocess.CompletedProcess(command, 0, json.dumps(listed), "")

    def record(self, folder, **over):
        return self.run_command("record", str(folder), which=lambda name: "/bin/lms", run_command=self.lms, **over)

    def baselines_file(self, name="three"):
        return self.root / "configs" / f"{name}.baselines.json"

    def recorded(self):
        folder = self.full_run()
        self.replies = dict(self.FOUND)
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual(self.record(folder), 0, self.text())
        self.said.clear()
        return folder

    def edit(self, path, change):
        data = json.loads(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_record_writes_what_the_judge_counted_with_the_judge_and_the_builds(self):
        self.recorded()
        data = json.loads(self.baselines_file().read_text(encoding="utf-8"))
        self.assertEqual(data["defects"], {"F1": {"found": 1, "reviews": 1}})
        self.assertEqual((data["runType"], data["runs"], data["machine"]), ("live", 1, "Darwin arm64"))
        self.assertEqual([entry["id"] for entry in data["metadata"]["changes"]], ["change-02"])
        self.assertEqual(sorted(data["judge"]), ["model", "promptSha256", "sampling", "temperature", "thinking"])
        self.assertEqual(data["builds"]["gemma"], "safetensors 4bit, google")
        self.assertEqual(data["builds"]["llama"], "unknown")
        self.assertNotIn("expect", data)  # no clean change was reviewed, so there is no bar on one

    def test_judge_gives_both_counts_and_both_runs_models_and_a_lower_one_is_not_a_fault(self):
        folder = self.recorded()
        self.replies = {}
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertIn("F1 (change-02): found in 0 of 1 review(s); baseline 1 of 1", self.text())
        self.assertIn("models of this run: ", self.text())
        self.assertIn("models of the baseline: ", self.text())
        self.assertEqual(self.judged(folder)["baselines"]["defects"][0]["found"], 0)
        self.assertIn("## Against the baseline", (folder / "judge.md").read_text(encoding="utf-8"))

    def test_another_configs_file_is_compared_when_it_is_named(self):
        folder = self.recorded()
        other = self.baselines_file("other")
        self.baselines_file().rename(other)
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertIn("not compared (the config has no baselines file)", self.text())
        self.said.clear()
        self.assertEqual(self.judge(folder, "--baselines", str(other)), 0, self.text())
        self.assertIn("against other.baselines.json", self.text())

    def test_a_named_file_that_is_not_there_stops_it_before_anything_is_loaded(self):
        folder = self.full_run()
        self.assertEqual(self.judge(folder, "--baselines", str(self.root / "no.json")), 2)
        self.assertEqual((self.asked, self.lm.loaded_ids()), ([], set()))

    def test_each_reason_for_not_comparing(self):
        folder = self.recorded()
        path, report = self.baselines_file(), folder / "report.json"
        kept, kept_report = path.read_bytes(), report.read_bytes()
        cases = [
            ("holds no defect counts", path, lambda data: data.pop("defects")),
            ("needs, for each defect", path, lambda data: data.update(defects={"F1": {"found": "1"}})),
            ("commits or defects differ", path,
             lambda data: data["metadata"]["changes"][0]["defects"][0].update(claim="something else")),
            ("counted by another judge (not the same model)", path, lambda data: data["judge"].update(model="other")),
            ("not the same temperature", path, lambda data: data["judge"].update(temperature=1)),
            ("not the same sampling", path, lambda data: data["judge"].update(sampling={"topK": 1})),
            ("not the same thinking", path, lambda data: data["judge"].update(thinking={"thinking": "off"})),
            ("not the same promptSha256", path, lambda data: data["judge"].update(promptSha256="0")),
            ("testing.judge.findings differs", path, lambda data: data.update(findings="all")),
            ("counts F9", path, lambda data: data.update(defects={"F9": {"found": 1, "reviews": 1}})),
            ("the run is incomplete, not complete", report, lambda data: data["run"].update(status="incomplete")),
        ]
        for why, file, change in cases:
            with self.subTest(why=why):
                path.write_bytes(kept)
                report.write_bytes(kept_report)
                self.edit(file, change)
                self.said.clear()
                self.assertEqual(self.judge(folder), 0, self.text())
                self.assertFalse(self.judged(folder)["baselines"]["compared"])
                self.assertIn(why, self.judged(folder)["baselines"]["why"])

    def test_a_defect_that_is_not_known_is_neither_compared_nor_recorded(self):
        folder = self.recorded()
        kept = self.baselines_file().read_bytes()
        self.replies = {"the real bug": "no idea"}
        self.assertEqual(self.judge(folder), 1, self.text())
        self.assertIn("is not known", self.judged(folder)["baselines"]["why"])
        self.assertEqual(self.record(folder), 2)
        self.assertIn("not recorded: whether F1 was found is not known", self.text())
        self.assertEqual(self.baselines_file().read_bytes(), kept)

    def test_a_run_with_no_finding_loads_no_judge_and_counts_every_defect_as_missed(self):
        folder = self.recorded()

        def nothing_raised(data):
            for item in data["reviews"]:
                item["result"].update(findings=[], verification=[], classification=[], ungrounded=[])

        self.edit(folder / "report.json", nothing_raised)
        self.lm.history.clear()
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertNotIn(("load", "judge", CONTEXT), self.lm.history)
        self.assertIn("F1 (change-02): found in 0 of 1 review(s); baseline 1 of 1", self.text())

    def test_record_refuses_a_run_that_was_not_judged_or_did_not_complete(self):
        folder = self.full_run()
        self.assertEqual(self.record(folder), 2)
        self.assertIn("run `judge` first", self.text())
        self.edit(folder / "report.json", lambda data: data["run"].update(status="incomplete"))
        self.assertEqual(self.record(folder), 2)
        self.assertIn("the run is incomplete, not complete", self.text())
        self.assertFalse(self.baselines_file().exists())

    def clean_list(self):
        """The change list with change-02 made clean."""
        listed = json.loads(self.change_list.read_text(encoding="utf-8"))
        next(entry for entry in listed["changes"] if entry["id"] == "change-02").update(clean=True, defects=[])
        path = self.root / "clean_set.json"
        path.write_text(json.dumps(listed), encoding="utf-8")
        return path

    def clean_run(self, name="three", reviewers=REVIEWERS, findings="None", runs="1"):
        """A finished run of a config on a clean change; returns its folder."""
        judge = self.judge_node(findings=findings)
        self.config(name, testing={"judge": judge}, reviewers=reviewers)
        before = set((self.root / "logs").iterdir()) if (self.root / "logs").exists() else set()
        self.assertEqual(self.run_config(name, "--runs", runs, change_list=self.clean_list()), 0, self.text())
        self.said.clear()
        return next(path for path in set((self.root / "logs").iterdir()) - before if path.name != "db")

    def test_a_clean_change_is_recorded_without_a_judge_and_its_limit_is_compared_by_the_next_run(self):
        folder = self.clean_run()
        self.assertEqual(self.record(folder, change_list=self.clean_list()), 0, self.text())
        data = json.loads(self.baselines_file().read_text(encoding="utf-8"))
        self.assertIn("max_clean_false_positives", data["expect"])
        self.assertNotIn("defects", data)
        self.assertNotIn("judge", data)
        shutil.rmtree(folder)
        self.clean_run()
        baselines = json.loads((self.run_folder() / "report.json").read_text(encoding="utf-8"))["baselines"]
        self.assertEqual((baselines["compared"], baselines.get("passed")), (True, True), baselines)

    def test_judge_compares_a_clean_change_for_a_copy_with_another_model_and_names_both(self):
        clean = {"change_list": self.clean_list()}
        self.assertEqual(self.record(self.clean_run(), **clean), 0, self.text())
        self.said.clear()
        swapped = [("general", "llama", "reasoning"), *REVIEWERS[1:]]
        folder = self.clean_run("copy", reviewers=swapped)
        self.assertEqual(self.judge(folder, "--baselines", str(self.baselines_file()), **clean), 0, self.text())
        self.assertIn("clean change: ", self.text())
        self.assertIn("models of this run: reasoning: llama, llama; verifier: deepseek", self.text())
        self.assertIn("models of the baseline: reasoning: gemma, llama; verifier: deepseek", self.text())
        self.assertIn("defects: no defect is expected", self.text())
        self.assertTrue(self.judged(folder)["baselines"]["clean"]["met"])

    def test_the_limit_on_a_clean_change_is_the_run_that_raised_the_most(self):
        folder = self.clean_run(runs="3")

        def uneven(data):  # one finding stands in the first run, none in the others
            data["totals"]["after"].update(clean_false_positives=1 / 3, clean_false_positives_max=1)

        self.edit(folder / "report.json", uneven)
        self.assertEqual(self.record(folder, change_list=self.clean_list()), 0, self.text())
        data = json.loads(self.baselines_file().read_text(encoding="utf-8"))
        self.assertEqual(data["expect"], {"max_clean_false_positives": 1})

    def test_each_reason_a_clean_change_is_not_compared(self):
        clean = {"change_list": self.clean_list()}
        folder = self.clean_run()
        self.assertEqual(self.record(folder, **clean), 0, self.text())
        path, report = self.baselines_file(), folder / "report.json"
        kept, kept_report = path.read_bytes(), report.read_bytes()
        cases = [
            ("holds no limit on the findings on a clean change", path, lambda data: data["expect"].pop("max_clean_false_positives")),
            ("this run has no count of the findings on a clean change", report,
             lambda data: data["totals"].update(after={"scored": False, "why": "short"}, before={"scored": False, "why": "short"})),
            ("may be short", report, lambda data: data["totals"]["after"].update(partial=True)),
        ]
        for why, file, change in cases:
            with self.subTest(why=why):
                path.write_bytes(kept)
                report.write_bytes(kept_report)
                self.edit(file, change)
                self.said.clear()
                self.assertEqual(self.judge(folder, **clean), 0, self.text())
                self.assertFalse(self.judged(folder)["baselines"]["compared"])
                self.assertIn(why, self.judged(folder)["baselines"]["why"])

    def test_a_run_whose_changes_the_expectation_leaves_out_has_nothing_to_compare(self):
        # `testing.judge.findings` cannot name a change the run did not review, so the judge's result is edited to.
        clean = {"change_list": self.clean_list()}
        folder = self.clean_run()
        self.assertEqual(self.record(folder, **clean), 0, self.text())
        self.assertEqual(self.judge(folder, **clean), 0, self.text())
        result = self.judged(folder)
        result["expected"] = {"change-09": []}
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        got = orchestrate.baselines.compare(self.baselines_file(), report, result, changesets.load_change_set(clean["change_list"]))
        self.assertFalse(got["compared"])
        self.assertIn("no change the run reviewed is covered", got["why"])

    def test_a_clean_change_counted_in_a_run_that_lost_a_reviewer_is_not_recorded(self):
        folder = self.clean_run()
        self.edit(folder / "report.json", lambda data: data["totals"]["after"].update(partial=True))
        self.assertEqual(self.record(folder, change_list=self.clean_list()), 2)
        self.assertIn("not recorded: the count of the findings on a clean change may be short", self.text())
        self.assertFalse(self.baselines_file().exists())

    def test_a_judge_of_findings_on_a_clean_change_alone_loads_no_model(self):
        folder = self.clean_run()
        self.lm.history.clear()
        self.assertEqual(self.judge(folder, change_list=self.clean_list()), 0, self.text())
        self.assertNotIn(("load", "judge", CONTEXT), self.lm.history)

    def test_a_change_list_whose_defects_changed_since_the_judge_is_not_recorded(self):
        folder = self.full_run()
        self.replies = dict(self.FOUND)
        self.assertEqual(self.judge(folder), 0, self.text())
        listed = json.loads(self.change_list.read_text(encoding="utf-8"))
        extra = dict(listed["changes"][0]["defects"][0], id="F2", claim="another bug")
        listed["changes"][0]["defects"].append(extra)
        edited = self.root / "edited_set.json"
        edited.write_text(json.dumps(listed), encoding="utf-8")
        self.assertEqual(self.record(folder, change_list=edited), 2)
        self.assertIn("are not the ones the run was judged on (F2 of change-02): run `judge` again", self.text())
        self.assertFalse(self.baselines_file().exists())

    def test_a_defect_added_after_a_judge_that_expected_only_some_is_not_recorded(self):
        # The judge is shown every known defect of a change, expected or not, so the count of F1 is not the same measurement
        # once the change has another one.
        folder = self.full_run(findings=[{"key": "change-02", "defects": ["F1"]}])
        self.replies = dict(self.FOUND)
        self.assertEqual(self.judge(folder), 0, self.text())
        self.assertEqual(self.judged(folder)["expected"], {"change-02": ["F1"]})
        listed = json.loads(self.change_list.read_text(encoding="utf-8"))
        extra = dict(listed["changes"][0]["defects"][0], id="F2", claim="another bug")
        listed["changes"][0]["defects"].append(extra)
        edited = self.root / "edited_set.json"
        edited.write_text(json.dumps(listed), encoding="utf-8")
        self.assertEqual(self.record(folder, change_list=edited), 2)
        self.assertIn("are not the ones the run was judged on (what the judge read of change-02): run `judge` again", self.text())
        self.assertFalse(self.baselines_file().exists())

    def test_a_change_of_what_the_judge_reads_of_a_defect_but_not_its_claim_is_not_recorded(self):
        folder = self.full_run()
        self.replies = dict(self.FOUND)
        self.assertEqual(self.judge(folder), 0, self.text())
        listed = json.loads(self.change_list.read_text(encoding="utf-8"))
        listed["changes"][0]["defects"][0]["message"] = "a different message of the fix"
        edited = self.root / "edited_set.json"
        edited.write_text(json.dumps(listed), encoding="utf-8")
        self.assertEqual(self.record(folder, change_list=edited), 2)
        self.assertIn("(what the judge read of change-02): run `judge` again", self.text())
        self.assertFalse(self.baselines_file().exists())

    def test_a_judge_result_that_does_not_say_what_the_judge_read_is_not_recorded(self):
        folder = self.full_run()
        self.replies = dict(self.FOUND)
        self.assertEqual(self.judge(folder), 0, self.text())
        self.edit(folder / "judge.json", lambda data: data.pop("shown"))
        self.assertEqual(self.record(folder), 2)
        self.assertIn("does not say what it read of the known defects: run `judge` again", self.text())
        self.assertFalse(self.baselines_file().exists())

    def test_a_run_of_commits_the_change_list_no_longer_has_is_neither_recorded_nor_compared(self):
        folder = self.recorded()
        kept = self.baselines_file().read_bytes()
        for why, change in (("no longer has the commit the run reviewed for change-02",
                             lambda data: data["run"]["commits"].update({"change-02": "0" * 40})),
                            ("does not say which commits it reviewed", lambda data: data["run"].pop("commits"))):
            with self.subTest(why=why):
                self.edit(folder / "report.json", change)
                self.said.clear()
                self.assertEqual(self.judge(folder), 0, self.text())
                self.assertIn(why, self.judged(folder)["baselines"]["why"])
                self.assertEqual(self.record(folder), 2)
                self.assertIn("not recorded: ", self.text())
                self.assertEqual(self.baselines_file().read_bytes(), kept)

    def test_a_file_that_cannot_be_written_is_said_and_ends_the_command_with_2(self):
        folder = self.full_run()
        self.assertEqual(self.judge(folder), 0, self.text())
        self.edit(folder / "report.json", lambda data: data["run"].update(config_path=str(self.root / "gone" / "three.json")))
        self.assertEqual(self.record(folder), 2)
        self.assertIn("cannot be written", self.text())

    def test_the_runs_report_says_a_file_of_defect_counts_is_the_judges_to_compare(self):
        self.recorded()
        for child in (self.root / "logs").iterdir():
            if child.name != "db":
                shutil.rmtree(child)
        self.assertEqual(self.run_config(), 0, self.text())
        self.assertIn("which `orchestrate.py judge` compares", self.report()["baselines"]["why"])


class WhatAContainerCanSeeTests(Base):
    """No file a container can see holds the change list or a report."""

    def test_the_default_run_folders_are_outside_the_one_folder_a_session_can_write(self):
        setup = orchestrate.Setup()
        database_folder = pi_driver.harness_db_dir(REPO_ROOT)
        self.assertEqual(setup.database.parent, database_folder)
        run_folder = setup.logs_dir / "20261128-000000-x"
        self.assertFalse(run_folder.is_relative_to(database_folder))
        self.assertFalse(database_folder.is_relative_to(run_folder))

    def test_nothing_given_to_a_session_holds_an_answer(self):
        self.assertEqual(self.run_config(), 0, self.text())
        self.assertIn(CLAIM, self.change_list.read_text(encoding="utf-8"))
        given = [*self.sessions.given, *(json.dumps(spec.reviewers) for spec in self.sessions.specs),
                 *(str(spec.prompt) for spec in self.sessions.specs)]
        self.assertTrue(self.sessions.given)
        for text in given:
            for word in (CLAIM, '"defects"', '"found"', '"missed"'):
                self.assertNotIn(word, text)
        # The database folder, which every container can write, holds no report either.
        self.assertEqual(sorted(p.name for p in self.database.parent.glob("report*")), [])


class UnderstandStageCommandTests(Base):
    """The understand stage at the command line: `--no-understand` and the files each session is given."""

    def test_the_stage_is_left_out_of_the_plan_when_asked(self):
        self.lm.sizes["gpt"] = fake.gib(4)
        reader = ("reads", "gpt", "understand",
                  {"contextLength": 32768, "contextShare": 0.6})
        self.config("reads", stages=("understand", "reasoning", "verifier", "classifier"), reviewers=[*REVIEWERS, reader])
        self.assertEqual(self.run_command("run", "reads", "--plan-only", "--memory-gb", "64"), 0, self.text())
        self.assertIn("gpt", self.text())
        self.said.clear()
        self.assertEqual(self.run_command("run", "reads", "--plan-only", "--memory-gb", "64", "--no-understand"), 0, self.text())
        self.assertNotIn("gpt", self.text())

    def test_each_session_is_given_the_files_of_its_stage(self):
        specs: list = []
        context = self.root / "context.json"
        test = SimpleNamespace(caller="gemma", contexts={"change-02": context}, caller_prompt="{type} {params}",
                               caller_temperature=None, caller_sampling={}, caller_effort=None, caller_mcp_servers={})
        demand = SimpleNamespace(needs={"gemma": SimpleNamespace(context=8192)})
        run = orchestrate.session_runner(self.setup(session=lambda spec, **_how: specs.append(spec)), test, demand, 60)
        saved = self.root / "understanding.json"
        for stage, understanding in (("understand", None), ("reasoning", saved), ("classifier", None), ("verifier", saved),
                                     ("verifier", None)):
            run(SimpleNamespace(stage=stage, reviewers={}, findings_file=None, understanding_file=understanding,
                                review=SimpleNamespace(key="change-02/run-1", review_id="r")), threading.Event())
        self.assertEqual([(spec.context_file, spec.understanding_file) for spec in specs],
                         [(context, None), (context, saved), (None, None), (context, saved), (None, None)])
        self.assertIn("context_file", specs[0].prompt)
        self.assertIn("understanding_file", specs[1].prompt)
        self.assertNotIn("context_file", specs[2].prompt)


if __name__ == "__main__":
    unittest.main()
