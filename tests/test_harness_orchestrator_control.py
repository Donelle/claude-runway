"""Tests of the harness orchestrator's run control (`harness/orchestrator/orchestrator_control.py`).

A whole run uses the REAL model driver and pipeline over a fake LM Studio, with a fake session runner that writes its
record into a real reviewer database, as a container would. Docker is a function. The lock is tested with a second real
process. No network, Docker or LM Studio.
"""

import contextlib
import inspect
import io
import json
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _directory in (TESTS_DIR, REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator", REPO_ROOT / "harness" / "pi"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import fake_lmstudio_harness as fake  # noqa: E402
import orchestrator_control as control  # noqa: E402
import orchestrator_memory as memory  # noqa: E402
import orchestrator_pipeline as pipeline  # noqa: E402
import pi_driver  # noqa: E402
import pi_session_lib  # noqa: E402
import reviewer_db_lib  # noqa: E402
import shared_db_check  # noqa: E402

# How long a test waits for another thread or process before it fails rather than hang.
WAIT_SECONDS = 20


def no_containers():
    return [], ""


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.said: list = []

    def tell(self, line):
        self.said.append(line)

    def heard(self, text):
        return any(text in line for line in self.said)


def add_record(database: Path, run_id: str, review_id: str) -> None:
    """One row of `runs`, in the reviewer's real schema: what a session's container leaves."""
    with contextlib.closing(reviewer_db_lib.connect(database)) as connection:
        connection.execute(
            "INSERT INTO runs (id, source, review_type, started_at, ended_at, wall_s, outcome, settings) "
            "VALUES (?, 'mcp', 'reasoning', 0, 1, 1, 'finished', ?)",
            (run_id, json.dumps({"review_id": review_id})))
        connection.commit()


# ---------------------------------------------------------------------------
# the lock
# ---------------------------------------------------------------------------

# Takes the lock, optionally leaves a child running, says it is ready and then waits to be killed.
HOLDER = textwrap.dedent("""
    import subprocess, sys, time
    sys.path.insert(0, sys.argv[1])
    import orchestrator_control as control
    lock = control.MachineLock(sys.argv[2])
    lock.acquire()
    lock.name_run(sys.argv[3])
    child = ""
    if sys.argv[4] == "child":
        child = str(subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"]).pid)
    print("ready " + child, flush=True)
    time.sleep(60)
""")

# The interpreter that runs HOLDER, and so its child too. In a Windows venv, `sys.executable` is a launcher that runs the
# real interpreter as a second process. Killing what was started then ends the launcher alone, and it is reaped before the
# process that holds the lock has gone. So on Windows the holder gets the real interpreter; it needs the standard library
# only. Elsewhere nothing changes.
HOLDER_PYTHON = (getattr(sys, "_base_executable", None) or sys.executable) if sys.platform == "win32" else sys.executable


class MachineLockTests(Base):
    def setUp(self):
        super().setUp()
        self.path = self.root / "locks" / "harness.lock"

    def holder(self, folder, child=""):
        process = subprocess.Popen(
            [HOLDER_PYTHON, "-I", "-c", HOLDER, str(REPO_ROOT / "harness" / "orchestrator"), str(self.path), str(folder), child],
            stdout=subprocess.PIPE, text=True)
        self.addCleanup(self.end, process)
        assert process.stdout is not None
        line = process.stdout.readline().split()
        self.assertEqual(line[:1], ["ready"], "the holder process did not take the lock")
        return process, (int(line[1]) if len(line) > 1 else None)

    def end_child(self, pid):
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)

    def end(self, process):
        process.kill()
        process.wait(timeout=WAIT_SECONDS)
        if process.stdout:
            process.stdout.close()

    def assert_freed(self, lock):
        """The lock of a killed holder is free: at once, except that Windows does not promise it the moment the process has
        gone, so there it may take a little while. That wait is far shorter than the 60 s the holder's child sleeps, so a
        lock the child kept would still fail."""
        if sys.platform != "win32":
            self.assertFalse(lock.held())
            return
        deadline = time.monotonic() + 5
        while lock.held():
            self.assertLess(time.monotonic(), deadline, "the lock was still held 5 s after its holder was killed")
            time.sleep(0.05)

    def test_a_second_holder_is_refused_until_the_first_lets_go(self):
        first, second = control.MachineLock(self.path), control.MachineLock(self.path)
        with first:
            self.assertTrue(second.held())
            with self.assertRaises(control.LockBusy):
                second.acquire()
        self.assertFalse(second.held())
        with second:
            self.assertTrue(first.held())

    def test_the_run_is_named_while_held_and_forgotten_when_released(self):
        lock = control.MachineLock(self.path)
        with lock:
            self.assertIsNone(lock.active_run())
            lock.name_run(self.root / "run-1")
            self.assertEqual(control.MachineLock(self.path).active_run(), self.root / "run-1")
        self.assertIsNone(lock.active_run())

    def test_the_kind_that_holds_the_lock_is_a_run_unless_it_says_it_is_a_judge(self):
        lock = control.MachineLock(self.path)
        with lock:
            lock.name_run(self.root / "run-1")
            self.assertEqual(lock.active()[1], control.RUN_KIND)
            lock.name_run(self.root / "run-1", control.JUDGE_KIND)
            self.assertEqual(control.MachineLock(self.path).active()[1], control.JUDGE_KIND)
        self.assertEqual(lock.active(), (None, control.RUN_KIND))

    def test_a_stop_request_can_be_cleared_and_clearing_none_is_fine(self):
        control.request_stop(self.root)
        control.clear_stop_request(self.root)
        self.assertFalse(control.stop_requested(self.root))
        control.clear_stop_request(self.root)

    def test_asking_whether_it_is_held_leaves_the_runs_name_alone(self):
        self.path.parent.mkdir(parents=True)
        lock = control.MachineLock(self.path)
        lock.sidecar.write_text(json.dumps({"run_folder": "/somewhere"}), encoding="utf-8")
        self.assertFalse(lock.held())
        self.assertEqual(lock.active_run(), Path("/somewhere"))

    def test_only_the_holder_can_name_the_run(self):
        with self.assertRaises(control.ControlError):
            control.MachineLock(self.path).name_run(self.root)

    def test_another_process_holds_it_and_a_killed_one_lets_it_go(self):
        process, _ = self.holder(self.root / "dead-run")
        lock = control.MachineLock(self.path)
        with self.assertRaises(control.LockBusy):
            lock.acquire()
        self.end(process)
        self.assert_freed(lock)
        self.assertEqual(lock.active_run(), self.root / "dead-run")  # left behind by the kill
        with lock:
            self.assertIsNone(lock.active_run(), "a new holder must forget the dead run")

    def test_a_child_that_outlives_a_killed_holder_does_not_keep_the_lock(self):
        # A `docker` client can outlive an orchestrator that is killed outright.
        process, child = self.holder(self.root / "run", child="child")
        assert child is not None
        self.addCleanup(self.end_child, child)
        self.end(process)
        self.assert_freed(control.MachineLock(self.path))


# ---------------------------------------------------------------------------
# the run's folder, progress
# ---------------------------------------------------------------------------


class RunFolderTests(Base):
    def test_each_run_gets_a_new_folder_with_a_safe_name(self):
        now = datetime(2026, 11, 28, 21, 30, 5)
        first = control.make_run_folder(self.root / "logs", "my config/../x", now=now)
        second = control.make_run_folder(self.root / "logs", "my config/../x", now=now)
        self.assertEqual(first.name, "20261128-213005-my-config-..-x")
        self.assertEqual(second.name, first.name + "-2")
        self.assertEqual(first.parent, second.parent)
        self.assertEqual(control.make_run_folder(self.root / "logs", "a" * 300, now=now).name, "20261128-213005-" + "a" * 80)

    def test_the_longest_review_id_a_folder_can_give_is_one_the_review_tool_takes(self):
        folder = control.make_run_folder(self.root, "a" * 300)
        review_id = f"{folder.name}-999-change-6-r999"
        self.assertEqual(pi_session_lib.read_settings({"REVIEW_ID": review_id}).review_id, review_id)

    def test_state_keeps_what_was_written_before_and_knows_when_it_is_final(self):
        control.write_state(self.root, control.RUNNING, pid=7)
        self.assertFalse(control.is_final(control.read_state(self.root)))
        control.write_state(self.root, control.STOPPED, left={})
        state = control.read_state(self.root)
        assert state is not None
        self.assertEqual((state["status"], state["pid"], state["left"]), ("stopped", 7, {}))
        self.assertTrue(control.is_final(state))
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_a_missing_or_broken_state_is_not_final(self):
        self.assertFalse(control.is_final(control.read_state(self.root)))
        (self.root / control.STATE_FILE).write_text("{", encoding="utf-8")
        self.assertFalse(control.is_final(control.read_state(self.root)))

    def test_every_status_has_its_exit_code(self):
        self.assertEqual(control.EXIT_CODES, {"complete": 0, "incomplete": 1, "could-not-start": 2, "stopped": 3})


class ProgressTests(Base):
    def progress(self, out):
        return control.Progress(out, clock=lambda: 5.0)

    def test_an_event_is_one_printable_line(self):
        self.progress(self.tell)("one\ntwo\r\n\x1b[31mred\x07")
        self.assertEqual(self.said, ["[    0.0s] one two  [31mred "])

    def test_it_never_raises_when_the_output_has_gone(self):
        for error in (OSError("the terminal has gone"), ValueError("I/O operation on closed file")):
            def broken(line, error=error):
                raise error

            self.progress(broken)("unloaded x")

    def test_a_console_that_cannot_print_a_character_still_gets_the_line(self):
        def narrow(line):
            line.encode("ascii")
            self.said.append(line)

        self.progress(narrow)("finding → here")
        self.assertEqual(self.said, ["[    0.0s] finding \\u2192 here"])

    def test_lines_from_several_threads_do_not_mix(self):
        pieces: list = []

        def slow(line):
            pieces.append(("start", line))
            time.sleep(0.001)
            pieces.append(("end", line))

        progress = self.progress(slow)
        threads = [threading.Thread(target=lambda n=n: [progress(f"{n}-{i}") for i in range(10)]) for n in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(WAIT_SECONDS)
        self.assertEqual(len(pieces), 80)
        for start, end in zip(pieces[::2], pieces[1::2], strict=True):
            self.assertEqual((start[0], end[0], start[1]), ("start", "end", end[1]))


# ---------------------------------------------------------------------------
# the worker thread and the stop signal
# ---------------------------------------------------------------------------


class RunControlledTests(Base):
    def setUp(self):
        super().setUp()
        self.stop = threading.Event()

    def run_it(self, work):
        return control.run_controlled(work, self.root, self.stop, self.tell, poll=0.01)

    def waits_for_stop(self, then=lambda: None):
        def work():
            then()
            self.assertTrue(self.stop.wait(WAIT_SECONDS), "stop was never set")
            return "stopped"

        return work

    def test_the_work_runs_in_another_thread_and_its_result_comes_back(self):
        self.assertNotEqual(self.run_it(threading.get_ident), threading.get_ident())
        self.assertFalse(self.stop.is_set())

    def test_what_the_work_raises_is_raised_here(self):
        for error in (RuntimeError("broke"), SystemExit(4)):
            def work(error=error):
                raise error

            with self.assertRaises(type(error)):
                self.run_it(work)

    def test_a_stop_request_in_the_folder_sets_stop(self):
        self.assertEqual(self.run_it(self.waits_for_stop(lambda: control.request_stop(self.root))), "stopped")
        self.assertTrue(self.heard("(`stop`)"))

    def test_a_request_that_is_already_there_is_seen_before_any_work_starts(self):
        control.request_stop(self.root)
        self.assertTrue(self.run_it(self.stop.is_set))

    def test_ctrl_c_sets_stop_and_a_second_one_does_not_interrupt(self):
        before = signal.getsignal(signal.SIGINT)
        finished = []

        def work():
            signal.raise_signal(signal.SIGINT)
            self.assertTrue(self.stop.wait(WAIT_SECONDS))
            signal.raise_signal(signal.SIGINT)
            deadline = time.monotonic() + WAIT_SECONDS
            while not self.heard("already stopping") and time.monotonic() < deadline:
                time.sleep(0.01)
            finished.append("cleanup")

        self.run_it(work)
        self.assertEqual(finished, ["cleanup"])
        self.assertTrue(self.heard("Ctrl+C"))
        self.assertTrue(self.heard("already stopping"))
        self.assertIs(signal.getsignal(signal.SIGINT), before)

    @unittest.skipIf(sys.platform == "win32", "POSIX signals")
    def test_a_terminate_or_a_hangup_stops_the_run_too(self):
        for number in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signal=number):
                self.stop.clear()
                previous = signal.signal(number, signal.SIG_DFL)
                try:
                    self.assertEqual(self.run_it(self.waits_for_stop(lambda n=number: signal.raise_signal(n))), "stopped")
                finally:
                    signal.signal(number, previous)

    @unittest.skipIf(sys.platform == "win32", "POSIX signals")
    def test_a_signal_that_was_ignored_stays_ignored(self):
        previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)  # as under nohup
        try:
            self.assertIs(self.run_it(lambda: signal.getsignal(signal.SIGHUP) == signal.SIG_IGN), True)
        finally:
            signal.signal(signal.SIGHUP, previous)

    def test_a_failure_in_the_watching_thread_stops_the_work_and_waits_for_it(self):
        finished = []

        def work():
            control.request_stop(self.root)
            self.assertTrue(self.stop.wait(WAIT_SECONDS))
            time.sleep(0.05)
            finished.append("cleanup")

        def broken_stop_check(folder):
            if control.Path(folder, control.STOP_FILE).exists():
                raise RuntimeError("cannot look")
            return False

        with mock.patch.object(control, "stop_requested", broken_stop_check), self.assertRaises(RuntimeError):
            self.run_it(work)
        self.assertEqual(finished, ["cleanup"])


# ---------------------------------------------------------------------------
# sessions, containers, the database
# ---------------------------------------------------------------------------


def request(reviewer="general", key="change-6/run-1", review_id="rid-1", stage="reasoning"):
    return pipeline.SessionRequest(pipeline.Review(key, review_id), stage, reviewer, "m", 1, {}, None)


class SessionLedgerTests(Base):
    def run_one(self, runner):
        ledger = control.SessionLedger(runner)
        try:
            ledger(request(), threading.Event())
        except BaseException:
            pass
        return ledger

    def test_a_session_that_confirms_its_container_gone_leaves_no_doubt(self):
        ledger = self.run_one(lambda r, s: pi_session_lib.RunResult(results=[{"run_id": "a"}, {"no": "id"}, "junk"]))
        self.assertEqual(ledger.doubts(), [])
        self.assertEqual(ledger.notes[0].run_ids, ("a",))
        self.assertTrue(ledger.started_any)

    def test_an_unconfirmed_container_is_a_doubt(self):
        ledger = self.run_one(lambda r, s: pi_session_lib.RunResult(container_unconfirmed=True))
        self.assertIn("could not be confirmed gone", ledger.doubts()[0])

    def test_a_result_that_does_not_say_is_a_doubt(self):
        self.assertEqual(len(self.run_one(lambda r, s: object()).doubts()), 1)

    def test_a_session_that_never_started_leaves_nothing(self):
        for error in (pi_session_lib.SessionError("no tags"), pi_session_lib.LaunchError("no docker"), pi_driver.ChangeRepoError("x")):
            def runner(r, s, error=error):
                raise error

            ledger = self.run_one(runner)
            self.assertEqual((ledger.doubts(), ledger.started_any, ledger.notes[0].started), ([], False, False))

    def test_any_other_exception_is_a_doubt_because_no_result_came_back(self):
        # The driver's cleanup can fail on the way out of an exception, and then no result carries that.
        for error in (OSError("cannot delete the scratch folder"), RuntimeError("x"), KeyboardInterrupt()):
            def runner(r, s, error=error):
                raise error

            ledger = self.run_one(runner)
            self.assertIn(type(error).__name__, ledger.doubts()[0])

    def test_the_exception_still_reaches_the_caller(self):
        def runner(r, s):
            raise RuntimeError("x")

        with self.assertRaises(RuntimeError):
            control.SessionLedger(runner)(request(), threading.Event())

    def test_a_session_still_running_is_a_doubt(self):
        ledger = None

        def runner(r, s):
            assert ledger is not None
            self.assertIn("still running", ledger.doubts()[0])
            self.assertTrue(ledger.started_any)
            return pi_session_lib.RunResult()

        ledger = control.SessionLedger(runner)
        ledger(request(), threading.Event())
        self.assertEqual(ledger.doubts(), [])


class ContainerListTests(Base):
    def listing(self, stdout="", returncode=0, stderr="", raises=None):
        calls = []

        def run(command, **kwargs):
            calls.append((command, kwargs))
            if raises:
                raise raises
            return subprocess.CompletedProcess(command, returncode, stdout, stderr)

        return control.list_harness_containers("docker", run=run), calls

    def test_every_harness_container_is_asked_for_running_or_not_outside_the_terminals_group(self):
        (names, problem), calls = self.listing("claude-runway-pi-1\n\nclaude-runway-db-check-2\n")
        self.assertEqual((names, problem), (["claude-runway-pi-1", "claude-runway-db-check-2"], ""))
        command, kwargs = calls[0]
        self.assertIn("--all", command)
        for prefix in control.CONTAINER_PREFIXES:
            self.assertIn(f"name={prefix}", command)
        for name, value in pi_session_lib.own_process_group().items():
            self.assertEqual(kwargs[name], value)

    def test_a_docker_that_cannot_say_is_never_an_empty_list(self):
        for answer in ({"returncode": 1, "stderr": "no daemon"}, {"raises": OSError("no docker")},
                       {"raises": subprocess.TimeoutExpired("docker", 1)}):
            (names, problem), _ = self.listing(**answer)
            self.assertIsNone(names, answer)
            self.assertIn("cannot be listed", problem)

    def test_the_prefixes_are_the_ones_the_containers_are_named_with(self):
        session, trial = control.CONTAINER_PREFIXES
        self.assertEqual(session, f"{pi_driver.CONTAINER_NAME_PREFIX}-")
        self.assertIn('name = f"{spec.name_prefix}-{', inspect.getsource(inspect.unwrap(pi_session_lib.prepared_session)))
        self.assertIn(f'name = f"{trial}{{', inspect.getsource(shared_db_check.run_trial))


class DatabaseCheckTests(Base):
    def setUp(self):
        super().setUp()
        self.database = self.root / "a db" / "codebase-reviewer.db"

    def note(self, run_ids=("r1",), review_id="rid-1", **over):
        return control.SessionNote("change-6/run-1", review_id, "reasoning", "general", run_ids=run_ids, **over)

    def check(self, notes=(), doubts=(), containers=no_containers):
        return control.check_database(self.database, notes, list(doubts), containers)

    def test_each_session_is_matched_by_its_run_id_and_review_id(self):
        add_record(self.database, "r1", "rid-1")
        add_record(self.database, "r2", "someone-else")
        checked = self.check([self.note(("r1",)), self.note(("r2",)), self.note(("r3",)), self.note(()),
                              self.note((), started=False)])
        self.assertEqual((checked.read, checked.integrity), (True, "ok"))
        self.assertEqual([record.status for record in checked.records],
                         [control.RECORDED, control.WRONG_REVIEW, control.MISSING, control.UNCONFIRMED])
        self.assertEqual(len(checked.problems), 2)  # an unconfirmed session is not a database problem

    def test_all_recorded_is_no_problem(self):
        add_record(self.database, "r1", "rid-1")
        self.assertEqual(self.check([self.note()]).problems, ())

    def test_each_reason_for_doubt_alone_keeps_it_unread(self):
        add_record(self.database, "r1", "rid-1")
        cases = {
            "a doubt": {"doubts": ["a session: unsure"]},
            "a container listed": {"containers": lambda: (["claude-runway-pi-9"], "")},
            "no listing": {"containers": lambda: (None, "docker is not answering")},
        }
        for name, arguments in cases.items():
            with self.subTest(name), mock.patch.object(control.sqlite3, "connect") as opened:
                checked = self.check([self.note()], **arguments)
                self.assertEqual((checked.read, checked.records), (False, ()))
                self.assertIn("not read", checked.problems[0])
                opened.assert_not_called()

    def test_a_missing_database_is_not_created(self):
        checked = self.check([self.note()])
        self.assertFalse(checked.read)
        self.assertFalse(self.database.exists())

    def test_a_database_that_goes_after_the_look_for_it_is_not_created_either(self):
        self.database.parent.mkdir()
        with mock.patch.object(control.Path, "is_file", return_value=True):
            checked = self.check([self.note()])
        self.assertFalse(checked.read)
        self.assertFalse(self.database.exists())

    def test_a_damaged_database_is_reported_not_raised(self):
        self.database.parent.mkdir()
        self.database.write_bytes(b"this is not a database" * 100)
        checked = self.check([self.note()])
        self.assertFalse(checked.read)
        self.assertIn("cannot be read", checked.problems[0])

    def test_a_failed_integrity_check_is_a_problem(self):
        self.assertIn("integrity", control.DatabaseCheck(True, integrity="row 1 missing from index").problems[0])

    def test_reading_adds_no_record(self):
        add_record(self.database, "r1", "rid-1")
        self.check([self.note()])
        with contextlib.closing(sqlite3.connect(self.database)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 1)


class KilledSessionsTests(Base):
    """Adding a killed session's requests to the database, when it cannot be done."""

    def setUp(self):
        super().setUp()
        sessions = self.root / "findings" / "sessions"
        sessions.mkdir(parents=True)
        for name, result in (("killed", {"results": [], "relay_counts": {"requests": 2}}), ("written", {"results": [{}]})):
            (sessions / f"{name}.json").write_text(json.dumps({"result": result}), encoding="utf-8")

    def add(self, checked):
        return control._recover(self.root / "findings", self.root / "db", "http://127.0.0.1:1234/v1", checked)

    def test_a_session_left_out_because_of_the_database_is_said(self):
        for checked in (control.DatabaseCheck(False, ("unsure",)), control.DatabaseCheck(True, integrity="row 1 missing")):
            added, problems = self.add(checked)
            self.assertEqual((added, len(problems)), ((), 1))
            self.assertIn("killed.json", problems[0])

    def test_a_failure_to_add_is_said_and_does_not_raise(self):
        with mock.patch.object(control.recovery, "recover", side_effect=RuntimeError("boom")):
            added, problems = self.add(control.DatabaseCheck(True, integrity="ok"))
        self.assertEqual((added, len(problems)), ((), 1))
        self.assertIn("boom", problems[0])


class FinalStatusTests(Base):
    CLEAN = control.DatabaseCheck(True, integrity="ok")
    UNREAD = control.DatabaseCheck(False, ("unsure",))

    def test_complete_means_clean(self):
        self.assertEqual(control.final_status("complete", {}, self.CLEAN), ("complete", ()))
        for left, database in (({"m": "it would not unload"}, self.CLEAN), ({}, self.UNREAD)):
            status, reasons = control.final_status("complete", left, database)
            self.assertEqual((status, len(reasons)), ("incomplete", 1))

    def test_other_statuses_stay_and_still_give_their_reasons(self):
        for status in ("incomplete", "stopped", "could-not-start"):
            got, reasons = control.final_status(status, {"m": "why"}, self.UNREAD)
            self.assertEqual((got, len(reasons)), (status, 2))


# ---------------------------------------------------------------------------
# a whole run
# ---------------------------------------------------------------------------

REVIEWERS = [("general", "gemma", "reasoning"), ("second", "llama", "reasoning")]


class Sessions:
    """Stands in for a Pi session: one reasoning reviewer that reads the diff and finds nothing. It leaves a record in the
    database, as the container would. `during(request, stop)` runs first and may return a result to use instead."""

    def __init__(self, database):
        self.database = database
        self.during = None
        self.requests: list = []
        self.record = True

    def __call__(self, request, stop):
        self.requests.append(request)
        instead = self.during(request, stop) if self.during else None
        if instead is not None:
            return instead
        run_id = f"run-{len(self.requests)}"
        if self.record:
            add_record(self.database, run_id, request.review.review_id)
        section = {"chunks": 1, "errors": [], "warnings": [],
                   "reviewers": [{"name": request.reviewer, "requests": 1, "readable": 1, "findings": []}]}
        return pi_session_lib.RunResult(
            review_type=request.stage, stopped_by="completed", review_calls=1,
            results=[{"type": request.stage, "run_id": run_id, "review_id": request.review.review_id,
                      request.stage: section}])


class RunReviewTests(Base):
    def setUp(self):
        super().setUp()
        self.lm = fake.FakeLMStudio(fake.EXAMPLE_SIZES)
        self.stop = threading.Event()
        self.database = self.root / "db" / "codebase-reviewer.db"
        reviewer_db_lib.connect(self.database).close()
        self.sessions = Sessions(self.database)
        self.folder = control.make_run_folder(self.root / "logs", "test")

    def inventory(self, budget=32):
        demand = memory.demand_from_config(fake.config(REVIEWERS), fake.CALLER, ("reasoning",))
        return memory.survey(demand, memory.Budget(fake.gib(budget), "test"), memory.list_models(fake.URL, self.lm),
                             fake.estimator)

    def arguments(self, **over):
        values = dict(
            reviews=[pipeline.Review("change-6/run-1", "rid-1")], reviewers_doc=fake.reviewers_data(REVIEWERS),
            inventory=self.inventory(), base_url=fake.URL, estimator=fake.estimator, run_session=self.sessions,
            database=self.database, containers=no_containers, stop=self.stop, tell=self.tell, http=self.lm)
        values.update(over)
        return values

    def run_it(self, **over):
        return control.run_review(self.folder, **self.arguments(**over))

    def assert_cleaned_up(self, result, still_loaded=()):
        self.assertEqual(self.lm.violations, [])
        self.assertEqual(self.lm.loaded_ids(), set(still_loaded))
        state = control.read_state(self.folder)
        assert state is not None
        self.assertEqual(state["status"], result.status)

    def test_a_clean_run_is_complete_and_leaves_nothing_loaded(self):
        result = self.run_it()
        self.assertEqual((result.status, result.exit_code, result.reasons, result.error), ("complete", 0, (), ""))
        self.assertEqual([record.status for record in result.database.records], ["recorded", "recorded"])
        self.assertEqual((result.loaded_before, result.loaded_after, result.left), ((), (), {}))
        self.assertEqual(sorted(result.unloaded), ["gemma", "llama"])
        self.assertEqual(len(list((self.folder / "findings" / "change-6" / "run-1" / "sessions").glob("*.json"))), 2)
        self.assertTrue((self.folder / control.RECORD_FILE).is_file())
        self.assert_cleaned_up(result)

    def test_a_model_loaded_beforehand_is_left_loaded(self):
        self.lm.load_by_hand("llama", 8192)
        result = self.run_it()
        self.assertEqual((result.status, result.loaded_before, result.loaded_after), ("complete", ("llama",), ("llama",)))
        self.assert_cleaned_up(result, still_loaded=["llama"])

    def test_a_missing_record_makes_a_complete_run_incomplete(self):
        self.sessions.record = False
        result = self.run_it()
        self.assertEqual((result.status, result.exit_code), ("incomplete", 1))
        self.assertIn("no record", result.reasons[0])
        self.assertEqual(result.outcome.status, "complete")  # pyright: ignore[reportOptionalMemberAccess]

    def test_a_model_that_would_not_unload_makes_a_complete_run_incomplete(self):
        self.lm.unload_faults.add("llama")
        result = self.run_it()
        self.assertEqual(result.status, "incomplete")
        self.assertIn("llama", result.left)
        self.assert_cleaned_up(result, still_loaded=["llama"])

    def test_an_unconfirmed_container_keeps_the_database_unread(self):
        def during(request, stop):
            return pi_session_lib.RunResult(stopped_by="error", container_unconfirmed=True)

        self.sessions.during = during
        result = self.run_it()
        self.assertEqual((result.status, result.database.read), ("incomplete", False))
        self.assert_cleaned_up(result)

    def test_a_session_that_raises_keeps_the_database_unread(self):
        def during(request, stop):
            raise OSError("cannot delete the scratch folder")

        self.sessions.during = during
        result = self.run_it()
        self.assertEqual((result.status, result.database.read), ("incomplete", False))
        self.assert_cleaned_up(result)

    def test_sessions_that_cannot_start_leave_the_database_readable(self):
        def during(request, stop):
            raise pi_session_lib.SessionError("no tags")

        self.sessions.during = during
        result = self.run_it()
        self.assertEqual((result.status, result.database.read), ("incomplete", True))

    def test_a_failed_model_check_means_nothing_ran(self):
        self.lm.finish_reasons["llama"] = "length"
        result = self.run_it()
        self.assertEqual((result.status, result.exit_code, result.outcome), ("could-not-start", 2, None))
        self.assertIn("llama", result.check_failures[0])
        self.assertEqual(self.sessions.requests, [])
        self.assert_cleaned_up(result)

    def test_a_stop_before_it_starts_loads_nothing(self):
        self.stop.set()
        result = self.run_it()
        self.assertEqual((result.status, result.exit_code), ("stopped", 3))
        self.assertEqual((self.lm.requested, self.sessions.requests), ([], []))
        self.assert_cleaned_up(result)

    def test_a_stop_during_a_load_takes_effect_when_it_returns_and_unloads_it(self):
        self.lm.after_load = lambda model: self.stop.set()
        result = self.run_it()
        self.assertEqual(result.status, "stopped")
        self.assertEqual(len(self.lm.requested), 1, "nothing more is loaded after a stop")
        self.assertEqual(self.sessions.requests, [])
        self.assert_cleaned_up(result)

    def test_a_stop_request_during_a_session_stops_the_run(self):
        self.lm.load_by_hand("llama", 8192)

        def during(request, stop):
            control.request_stop(self.folder)
            self.assertTrue(stop.wait(WAIT_SECONDS))
            return pi_session_lib.RunResult(stopped_by="stopped")

        self.sessions.during = during
        arguments = self.arguments()
        result = control.run_controlled(lambda: control.run_review(self.folder, **arguments), self.folder, self.stop,
                                        self.tell, poll=0.01)
        assert isinstance(result, control.ReviewRun)
        self.assertEqual((result.status, result.exit_code, len(self.sessions.requests)), ("stopped", 3, 1))
        self.assert_cleaned_up(result, still_loaded=["llama"])

    def test_the_model_driver_is_only_called_from_the_worker_thread(self):
        callers = set()
        self.lm.before_request = lambda *request: callers.add(threading.get_ident())
        arguments = self.arguments()
        callers.clear()  # the survey above was this thread's
        control.run_controlled(lambda: control.run_review(self.folder, **arguments), self.folder, self.stop, self.tell,
                               poll=0.01)
        self.assertEqual(len(callers), 1)
        self.assertNotIn(threading.get_ident(), callers)

    def test_an_unexpected_error_is_reported_and_the_models_are_still_unloaded(self):
        raised = []

        def tell(line):
            self.tell(line)
            if line.endswith("started") and not raised:
                raised.append(line)
                raise RuntimeError("the progress callback broke")

        with contextlib.redirect_stderr(io.StringIO()):
            result = self.run_it(tell=tell)
        self.assertEqual((result.status, result.outcome), ("could-not-start", None))
        self.assertIn("the progress callback broke", result.error)
        self.assert_cleaned_up(result)

    def test_an_unexpected_error_after_a_session_ran_is_incomplete(self):
        raised = []

        def tell(line):
            if line.endswith("usable") and not raised:
                raised.append(line)
                raise RuntimeError("broke later")

        with contextlib.redirect_stderr(io.StringIO()):
            result = self.run_it(tell=tell)
        self.assertEqual((result.status, result.exit_code), ("incomplete", 1))
        self.assert_cleaned_up(result)

    def test_a_save_that_fails_ends_the_run_as_incomplete(self):
        sessions = self.folder / "findings" / "change-6" / "run-1" / "sessions"
        (sessions / "reasoning-01-general.json").mkdir(parents=True)
        result = self.run_it()
        self.assertEqual(result.status, "incomplete")
        self.assertIn("cannot save", result.error)
        self.assertEqual(len(self.sessions.requests), 1, "no further session starts")
        self.assert_cleaned_up(result)


# ---------------------------------------------------------------------------
# from outside a run
# ---------------------------------------------------------------------------


class DeadRunTests(Base):
    def run_folder(self, name, status, events):
        folder = self.root / name
        folder.mkdir()
        control.write_state(folder, status)
        lines = "".join(json.dumps({"event": event, "model": model}) + "\n" for event, model in events)
        (folder / control.RECORD_FILE).write_text(lines, encoding="utf-8")
        return folder

    def test_only_a_run_that_never_ended_is_reported_and_only_for_models_loaded_now(self):
        dead = self.run_folder("a-dead", control.RUNNING, [("loaded", "x"), ("loading", "y"), ("loaded", "gone"),
                                                           ("loaded", "z"), ("unloaded", "z")])
        self.run_folder("b-ended", "stopped", [("loaded", "x")])
        self.run_folder("c-dead-but-clean", control.RUNNING, [("loaded", "z"), ("unloaded", "z")])
        (self.root / "db").mkdir()  # the database folder sits beside the run folders
        self.assertEqual(control.dead_runs(self.root, {"x", "y", "z"}), [control.DeadRun(dead, ("x", "y"))])

    def test_no_runs_folder_is_no_dead_run(self):
        self.assertEqual(control.dead_runs(self.root / "none", {"x"}), [])


class StopRunTests(Base):
    def setUp(self):
        super().setUp()
        self.lock = control.MachineLock(self.root / "harness.lock")

    def folder(self, name):
        folder = self.root / name
        folder.mkdir()
        control.write_state(folder, control.RUNNING)
        return folder

    def stop_it(self, during, **over):
        """`stop_run` with `during(number)` run in place of each of its waits."""
        waits = []

        def sleep(seconds):
            waits.append(seconds)
            self.assertLess(len(waits), 50, "stop never returned")
            during(len(waits))

        return control.stop_run(control.MachineLock(self.lock.path), self.tell, sleep=sleep, **over)

    def test_no_run(self):
        self.assertEqual(self.stop_it(lambda n: None).result, control.NO_RUN)

    def test_a_precheck_has_nothing_to_ask(self):
        with self.lock:
            self.assertEqual(self.stop_it(lambda n: None).result, control.IN_PRECHECK)

    def test_it_asks_the_named_run_and_waits_for_the_lock(self):
        folder = self.folder("run")
        self.lock.acquire()
        self.lock.name_run(folder)
        self.addCleanup(self.lock.release)

        def during(number):
            self.assertTrue(control.stop_requested(folder))
            if number == 3:
                control.write_state(folder, "stopped", unloaded=["m"], left={})
                self.lock.release()

        report = self.stop_it(during)
        self.assertEqual((report.result, report.folder), (control.ENDED, folder))
        assert report.state is not None
        self.assertEqual((report.state["status"], report.state["unloaded"]), ("stopped", ["m"]))

    def test_it_asks_the_judge_of_a_finished_run_and_says_it_was_the_judge(self):
        folder = self.folder("run")
        control.write_state(folder, "complete")
        self.lock.acquire()
        self.lock.name_run(folder, control.JUDGE_KIND)
        self.addCleanup(self.lock.release)

        def during(number):
            self.assertTrue(control.stop_requested(folder))
            if number == 2:
                self.lock.release()

        report = self.stop_it(during)
        self.assertEqual((report.result, report.folder, report.kind), (control.ENDED, folder, control.JUDGE_KIND))
        self.assertTrue(self.heard("asked the judge in"))

    def test_a_judge_that_ends_as_soon_as_it_is_asked_is_still_reported_as_the_judge(self):
        folder = self.folder("run")
        self.lock.acquire()
        self.lock.name_run(folder, control.JUDGE_KIND)
        self.addCleanup(self.lock.release)
        ask = control.request_stop

        def ask_and_end(target):
            ask(target)
            self.lock.release()  # the judge's name is gone before `stop` looks again

        with mock.patch.object(control, "request_stop", ask_and_end):
            report = self.stop_it(lambda n: None)

        self.assertEqual((report.result, report.folder, report.kind), (control.ENDED, folder, control.JUDGE_KIND))
        self.assertTrue(self.heard("asked the judge in"))

    def test_the_folder_and_the_kind_are_those_of_one_holder(self):
        run, judged = self.folder("run"), self.folder("judged")
        first = self.lock
        first.acquire()
        first.name_run(run)
        self.addCleanup(first.release)
        second = control.MachineLock(self.lock.path)
        self.addCleanup(second.release)
        read = control._read_json

        def read_then_hand_over(path):
            data = read(path)
            if first._fd is not None:  # the run ends and a judge takes the lock right after `stop`'s first read
                first.release()
                second.acquire()
                second.name_run(judged, control.JUDGE_KIND)
            return data

        with mock.patch.object(control, "_read_json", read_then_hand_over):
            report = self.stop_it(lambda n: None)

        self.assertEqual((report.folder, report.kind, report.another), (run, control.RUN_KIND, judged.resolve()))

    def test_a_run_that_started_after_the_asked_one_ended_is_not_stopped(self):
        first, second = self.folder("first"), self.folder("second")
        self.lock.acquire()
        self.lock.name_run(first)
        self.addCleanup(self.lock.release)

        def during(number):
            control.write_state(first, "stopped")
            self.lock.name_run(second)  # a new run, which holds the lock again

        report = self.stop_it(during)
        self.assertEqual((report.result, report.folder, report.another), (control.ENDED, first, second))
        self.assertFalse(control.stop_requested(second))

    def test_a_new_run_after_the_asked_one_is_killed_mid_stop_is_not_stopped_either(self):
        killed, later = self.folder("killed"), self.folder("later")
        self.lock.acquire()
        self.lock.name_run(killed)
        self.addCleanup(self.lock.release)

        def during(number):
            if number == 2:
                self.lock.name_run(later)  # `killed` never wrote a final state

        report = self.stop_it(during)
        self.assertEqual((report.result, report.folder, report.another), (control.ENDED, killed, later))
        self.assertFalse(control.is_final(report.state))
        self.assertFalse(control.stop_requested(later))
        self.assertEqual([line for line in self.said if "asked the run" in line and str(later) in line], [])

    def test_it_says_it_is_still_waiting(self):
        folder = self.folder("run")
        self.lock.acquire()
        self.lock.name_run(folder)
        self.addCleanup(self.lock.release)
        times = iter(range(0, 10_000, 20))
        self.stop_it(lambda n: n == 4 and self.lock.release(), clock=lambda: next(times))
        self.assertTrue(self.heard("still waiting"))


if __name__ == "__main__":
    unittest.main()
