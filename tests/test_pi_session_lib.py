#!/usr/bin/env python3
"""Tests for libs/pi_session_lib.py: one review in Pi, in a container, with caps.

No Docker, no LM Studio, no network: the process a session starts is replaced by a fake that plays back canned Pi events, and
the container kill by a recorder (`fake_pi_session`). What this proves is the library's own logic (reading Pi's stream,
counting, stopping, and which host folders the container can see); that Pi, Docker and the MCP server work together is checked
by hand. What the harness adds is tested in `test_harness_pi_driver.py`.

Stdlib-only (unittest, no pytest).

    .venv/bin/python -m unittest discover -s tests
"""

import contextlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from fake_pi_session import (BASE, HEAD, FakeClock, FakeContainer, FakeDocker, FakeProcess, Recorder, command_for, event,
                             final_message, mount_source, review_args, review_call, run, turn)

LIBS = Path(__file__).resolve().parent.parent / "libs"
if str(LIBS) not in sys.path:
    sys.path.insert(0, str(LIBS))

import pi_session_lib as lib  # noqa: E402
import reviewer_db_lib  # noqa: E402

SECRET = "SECRET-4f9d1c"


def mounts_in(root: Path) -> lib.Mounts:
    """Mounts on folders under `root`, as a caller with no folder of its own to hide has them."""
    paths = {name: root / name for name in ("libs", "mcpservers", "repo", "config", "agent", "results", "db")}
    for path in paths.values():
        path.mkdir()
    return lib.Mounts(**paths)


class LineSplitterTests(unittest.TestCase):
    def test_splits_on_lf_and_strips_a_cr(self):
        self.assertEqual(lib.LineSplitter().feed(b'{"a":1}\r\n{"b":2}\n'), ['{"a":1}', '{"b":2}'])

    def test_a_record_split_across_chunks_is_joined(self):
        splitter = lib.LineSplitter()
        self.assertEqual(splitter.feed(b'{"a":'), [])
        self.assertEqual(splitter.feed(b'1}\n'), ['{"a":1}'])

    def test_a_multibyte_character_split_across_chunks_is_not_corrupted(self):
        record = '{"t":"é"}\n'.encode("utf-8")
        cut = record.index("é".encode("utf-8")) + 1  # between the two bytes of é
        splitter = lib.LineSplitter()
        self.assertEqual(splitter.feed(record[:cut]), [])
        self.assertEqual(splitter.feed(record[cut:]), ['{"t":"é"}'])

    def test_unicode_line_separators_inside_a_string_do_not_split_the_record(self):
        # U+2028 and U+2029 are legal inside a JSON string. str.splitlines() would cut this record in three. The characters
        # are built with chr() because they are invisible and a file write once stripped them from the source, which left
        # a test that passed for any splitter; the assertions below fail if they are ever missing again.
        value = f"a{chr(0x2028)}b{chr(0x2029)}c"
        record = json.dumps({"t": value}, ensure_ascii=False)
        self.assertIn(chr(0x2028), record)
        self.assertIn(chr(0x2029), record)
        self.assertEqual(len(record.splitlines()), 3)  # what a splitlines-based reader would have made of it
        lines = lib.LineSplitter().feed((record + "\n").encode("utf-8"))
        self.assertEqual(lines, [record])
        self.assertEqual(lib.parse_event(lines[0]), {"t": value})

    def test_flush_returns_a_last_record_with_no_lf(self):
        splitter = lib.LineSplitter()
        splitter.feed(b'{"a":1}')
        self.assertEqual(splitter.flush(), ['{"a":1}'])
        self.assertEqual(splitter.flush(), [])


class ParseEventTests(unittest.TestCase):
    def test_blank_non_json_and_non_object_lines_are_not_events(self):
        for line in ("", "   ", "not json", "[1, 2]", "3", '"text"'):
            self.assertIsNone(lib.parse_event(line), line)

    def test_an_object_is_an_event(self):
        self.assertEqual(lib.parse_event('{"type":"turn_start"}'), {"type": "turn_start"})

    def test_message_text_joins_the_text_blocks_of_an_assistant_message_only(self):
        content = [{"type": "text", "text": "a"}, {"type": "toolCall"}, {"type": "text", "text": "b"}]
        self.assertEqual(lib.message_text({"message": {"role": "assistant", "content": content}}), "ab")
        self.assertEqual(lib.message_text({"message": {"role": "user", "content": "hi"}}), "")
        self.assertEqual(lib.message_text({"message": {"role": "assistant", "content": "plain"}}), "plain")
        self.assertEqual(lib.message_text({}), "")


class CapTrackerTests(unittest.TestCase):
    def test_finishing_in_the_last_allowed_turn_is_not_a_cap(self):
        tracker = lib.CapTracker(2, 600, FakeClock())
        for _ in range(2):
            self.assertIsNone(tracker.observe({"type": "turn_start"}))
            tracker.observe({"type": "turn_end"})
        self.assertEqual((tracker.turns_started, tracker.turns), (2, 2))

    def test_the_turn_after_the_limit_trips_it(self):
        tracker = lib.CapTracker(2, 600, FakeClock())
        reasons = [tracker.observe({"type": "turn_start"}) for _ in range(3)]
        self.assertEqual(reasons, [None, None, "turns"])

    def test_tool_calls_are_counted_and_have_no_limit(self):
        tracker = lib.CapTracker(10, 600, FakeClock())
        tracker.observe({"type": "turn_start"})
        reasons = {tracker.observe({"type": "tool_execution_start", "toolName": "read"}) for _ in range(500)}
        self.assertEqual((reasons, tracker.tool_calls, tracker.turns_started), ({None}, 500, 1))

    def test_the_clock_runs_out_without_any_event(self):
        clock = FakeClock()
        tracker = lib.CapTracker(10, 60, clock)
        self.assertFalse(tracker.out_of_time())
        clock.now = 61
        self.assertTrue(tracker.out_of_time())

    def test_review_calls_and_errors_are_counted_by_the_reviewer_tool_name(self):
        tracker = lib.CapTracker(10, 600, FakeClock())
        tracker.observe({"type": "tool_execution_start", "toolName": "read"})
        tracker.observe({"type": "tool_execution_start", "toolName": lib.REVIEW_TOOL})
        tracker.observe({"type": "tool_execution_end", "toolName": lib.REVIEW_TOOL, "isError": True})
        tracker.observe({"type": "tool_execution_end", "toolName": "read", "isError": True})
        self.assertEqual((tracker.tool_calls, tracker.review_calls, tracker.review_errors), (2, 1, 1))

    def test_the_last_assistant_text_is_kept_and_agent_settled_is_noted(self):
        tracker = lib.CapTracker(10, 600, FakeClock())
        tracker.observe(json.loads(final_message("first")))
        tracker.observe(json.loads(final_message("last")))
        tracker.observe({"type": "agent_settled", "aborted": False})
        self.assertEqual((tracker.final_text, tracker.settled), ("last", True))


class RunCappedTests(unittest.TestCase):
    def test_a_run_that_calls_the_reviewer_and_settles_completes(self):
        chunks = [turn([lib.REVIEW_TOOL]), final_message("two findings"), event("agent_settled", aborted=False)]
        result, kill, _ = run(chunks)
        self.assertEqual(result.stopped_by, "completed")
        self.assertEqual((result.turns, result.tool_calls, result.review_calls), (1, 1, 1))
        self.assertEqual(result.final_text, "two findings")
        self.assertEqual(kill.calls, 0)
        self.assertEqual(result.exit_status(), 0)

    def test_an_aborted_settle_is_not_a_completed_run(self):
        # Pi settles with aborted=true when the run was cut short; whatever the container's exit code, that is not a pass.
        for container_exit in (0, 1, 130):
            result, _, tracker = run([turn([lib.REVIEW_TOOL]), event("agent_settled", aborted=True)], returncode=container_exit)
            self.assertTrue(tracker.settled and tracker.aborted)
            self.assertEqual((result.stopped_by, result.exit_status()), ("aborted", 1), container_exit)

    def test_a_settle_followed_by_a_failing_container_is_an_error_not_a_pass(self):
        # Pi settles before it shuts its MCP server down, so an OOM kill (137) or a crash in that shutdown ends nonzero after a
        # clean settle: the run must not read as success, as the docs say a failed container is exit 1.
        for container_exit in (1, 137):
            result, _, tracker = run([turn([lib.REVIEW_TOOL]), event("agent_settled", aborted=False)], returncode=container_exit)
            self.assertTrue(tracker.settled)
            self.assertEqual((result.stopped_by, result.exit_status()), ("error", 1), container_exit)

    def test_a_settle_that_is_not_aborted_still_completes(self):
        result, _, tracker = run([turn([lib.REVIEW_TOOL]), event("agent_settled", aborted=False)])
        self.assertFalse(tracker.aborted)
        self.assertEqual((result.stopped_by, result.exit_status()), ("completed", 0))

    def test_a_run_that_never_calls_the_reviewer_is_not_a_pass(self):
        result, _, _ = run([turn(["read"]), event("agent_settled", aborted=False)])
        self.assertEqual(result.stopped_by, "completed")
        self.assertEqual(result.exit_status(), 1)

    def test_the_turn_cap_kills_the_container(self):
        result, kill, _ = run([turn() * 5], max_turns=2)
        self.assertEqual(result.stopped_by, "turns")
        self.assertEqual(kill.calls, 1)
        self.assertEqual(result.exit_status(), 3)

    def test_a_silent_pi_is_stopped_by_the_wall_clock(self):
        # No bytes ever arrive, so only the clock can stop it. The clock is already past the limit.
        clock = FakeClock()
        clock.now = 1000
        tracker = lib.CapTracker(10, 600, clock)
        tracker._started = 0  # started long ago, so the 600 s are used up
        process = FakeProcess([], hang=True)
        recorder = Recorder(process)
        with tempfile.TemporaryDirectory() as tmp:
            result = lib.run_capped(["docker"], tracker, spawn=lambda command, stderr: process, kill_container=recorder,
                                  stderr_path=Path(tmp) / "e.log")
        self.assertEqual((result.stopped_by, recorder.calls, result.exit_status()), ("timeout", 1, 3))

    def test_a_stream_that_ends_without_a_settle_is_an_error_and_the_container_is_stopped(self):
        # The output of a `docker` client that was killed or crashed ends while its container goes on running with no caps, so
        # a stream that ends without a clean finish is followed by a `docker kill` (a no-op if the container already exited).
        result, kill, _ = run([turn()], returncode=137)
        self.assertEqual((result.stopped_by, kill.calls, result.exit_status()), ("error", 1, 1))
        # A clean container exit does not make it a finished run: without a settle, Pi never said it was done.
        result, kill, _ = run([turn()], returncode=0)
        self.assertEqual((result.stopped_by, kill.calls, result.exit_status()), ("error", 1, 1))

    def test_a_settle_followed_by_a_failing_container_also_stops_it(self):
        result, kill, _ = run([turn(), event("agent_settled", aborted=False)], returncode=137)
        self.assertEqual((result.stopped_by, kill.calls), ("error", 1))

    def test_an_interrupt_stops_the_client_before_the_container(self):
        # If the daemon has not created the container yet `docker kill` fails, so the client must already be dead by then or it
        # goes on to create the container.
        order = []

        class Process(FakeProcess):
            def kill(self):
                order.append("client")
                super().kill()

        process = Process([turn()], hang=True)
        recorder = Recorder(process)

        def kill_container():
            order.append("container")
            recorder()

        def interrupt(_event):
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(KeyboardInterrupt):
            lib.run_capped(["docker"], lib.CapTracker(10, 600, FakeClock()), spawn=lambda c, e: process,
                         kill_container=kill_container, stderr_path=Path(tmp) / "e.log", on_event=interrupt)
        self.assertEqual(order, ["client", "container"])

    def test_an_interrupt_straight_after_the_client_starts_is_covered_too(self):
        process = FakeProcess([turn()], hang=True)
        recorder = Recorder(process)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(lib.threading, "Thread", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            lib.run_capped(["docker"], lib.CapTracker(10, 600, FakeClock()), spawn=lambda c, e: process,
                         kill_container=recorder, stderr_path=Path(tmp) / "e.log")
        self.assertEqual((recorder.calls, process.killed), (1, True))

    def test_noise_between_events_is_ignored(self):
        chunks = [b"warning: something\n", b"\n", turn([lib.REVIEW_TOOL]), b"{broken\n", event("agent_settled", aborted=False)]
        result, _, _ = run(chunks)
        self.assertEqual((result.stopped_by, result.review_calls), ("completed", 1))

    def test_events_split_across_reads_are_still_counted(self):
        whole = turn([lib.REVIEW_TOOL]) + event("agent_settled", aborted=False)
        result, _, _ = run([whole[:17], whole[17:60], whole[60:]])
        self.assertEqual((result.turns, result.review_calls, result.stopped_by), (1, 1, "completed"))

    def test_the_reviewers_own_result_is_returned_beside_the_callers_summary(self):
        end = event("tool_execution_end", toolName=lib.REVIEW_TOOL, isError=False,
                    result={"content": [{"type": "text", "text": "2 finding(s)\n- backup.py:6-8 shell injection"}]})
        result, _, _ = run([event("turn_start"), event("tool_execution_start", toolName=lib.REVIEW_TOOL), end,
                            final_message("injection, off by one"), event("agent_settled", aborted=False)])
        self.assertEqual(result.final_text, "injection, off by one")
        self.assertEqual(result.review_text, "2 finding(s)\n- backup.py:6-8 shell injection")

    def test_a_refusal_the_review_tool_returns_as_text_counts_as_a_review_error(self):
        # The tool answers a refused review with ordinary text starting "Error:" and isError false (a bad reviewers file,
        # nothing to run). Without this the run would exit 0.
        for text in ("Error: no active reasoning reviewer is configured; nothing to run", "  Error: Reviewers file 'x' is invalid"):
            end = event("tool_execution_end", toolName=lib.REVIEW_TOOL, isError=False, result={"content": [{"type": "text", "text": text}]})
            result, _, _ = run([event("turn_start"), event("tool_execution_start", toolName=lib.REVIEW_TOOL), end,
                                event("agent_settled", aborted=False)])
            self.assertEqual((result.review_calls, result.review_errors, result.exit_status()), (1, 1, 1), text)

    def test_a_result_that_only_mentions_an_error_later_is_not_a_refusal(self):
        text = "Reasoning review: 1 finding(s)\n## error-handling (1)\n- a.py:3 Error: swallowed exception"
        end = event("tool_execution_end", toolName=lib.REVIEW_TOOL, isError=False, result={"content": [{"type": "text", "text": text}]})
        result, _, _ = run([event("turn_start"), event("tool_execution_start", toolName=lib.REVIEW_TOOL), end,
                            event("agent_settled", aborted=False)])
        self.assertEqual((result.review_errors, result.exit_status()), (0, 0))

    def test_a_long_reviewer_result_is_returned_whole(self):
        # It was once cut at 4,000 characters with no marker, which would have passed for the whole result.
        text = "finding " * 2000
        end = event("tool_execution_end", toolName=lib.REVIEW_TOOL, isError=False, result={"content": [{"type": "text", "text": text}]})
        result, _, _ = run([event("turn_start"), end, event("agent_settled", aborted=False)])
        self.assertEqual(result.review_text, text)

    def test_when_every_review_call_errored_the_run_is_not_a_pass(self):
        errored = lib.RunResult(stopped_by="completed", review_calls=2, review_errors=2)
        mixed = lib.RunResult(stopped_by="completed", review_calls=2, review_errors=1)
        self.assertEqual((errored.exit_status(), mixed.exit_status()), (1, 0))

    def test_another_tools_result_is_not_taken_for_the_reviewers(self):
        end = event("tool_execution_end", toolName="read", isError=False, result={"content": [{"type": "text", "text": "file text"}]})
        result, _, _ = run([event("turn_start"), end, event("agent_settled", aborted=False)])
        self.assertEqual(result.review_text, "")

    def test_an_event_is_counted_before_it_is_reported(self):
        # The progress line says "turn N": N must already include the turn that has just started (it once printed turn 0).
        seen = []
        tracker = lib.CapTracker(10, 600, FakeClock())
        process = FakeProcess([turn() + turn() + event("agent_settled", aborted=False)])
        with tempfile.TemporaryDirectory() as tmp:
            lib.run_capped(["docker"], tracker, spawn=lambda command, stderr: process, kill_container=Recorder(process),
                         stderr_path=Path(tmp) / "e.log",
                         on_event=lambda e: seen.append(tracker.turns_started) if e.get("type") == "turn_start" else None)
        self.assertEqual(seen, [1, 2])

    def test_an_exception_while_reading_still_stops_the_container(self):
        # A failed log write, say: without this the container would go on, uncapped, while its folders are deleted.
        process = FakeProcess([turn(), event("agent_settled", aborted=False)])
        recorder = Recorder(process)

        def explode(_event):
            raise OSError("log write failed")

        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(OSError):
            lib.run_capped(["docker"], lib.CapTracker(10, 600, FakeClock()), spawn=lambda c, e: process,
                         kill_container=recorder, stderr_path=Path(tmp) / "e.log", on_event=explode)
        self.assertEqual(recorder.calls, 1)

    def test_ctrl_c_while_waiting_for_the_client_after_the_stream_ended_still_stops_the_container(self):
        # The stream has drained and the read loop's cleanup has finished; the interrupt lands in the final wait.
        class InterruptedWait(FakeProcess):
            def wait(self, timeout=None):
                raise KeyboardInterrupt

        process = InterruptedWait([turn(), event("agent_settled", aborted=False)])
        recorder = Recorder(process)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(KeyboardInterrupt):
            lib.run_capped(["docker"], lib.CapTracker(10, 600, FakeClock()), spawn=lambda c, e: process,
                         kill_container=recorder, stderr_path=Path(tmp) / "e.log")
        self.assertEqual((recorder.calls, process.killed), (1, True))

    def test_ctrl_c_while_reading_still_stops_the_container(self):
        process = FakeProcess([turn()], hang=True)
        recorder = Recorder(process)

        def interrupt(_event):
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(KeyboardInterrupt):
            lib.run_capped(["docker"], lib.CapTracker(10, 600, FakeClock()), spawn=lambda c, e: process,
                         kill_container=recorder, stderr_path=Path(tmp) / "e.log", on_event=interrupt)
        self.assertEqual(recorder.calls, 1)

    def test_a_client_that_will_not_end_has_its_container_stopped_and_not_only_the_client(self):
        process = FakeProcess([event("agent_settled", aborted=False)], wait_times_out=True)
        recorder = Recorder(process)
        with tempfile.TemporaryDirectory() as tmp:
            result = lib.run_capped(["docker"], lib.CapTracker(10, 600, FakeClock()), spawn=lambda c, e: process,
                                  kill_container=recorder, stderr_path=Path(tmp) / "e.log")
        self.assertEqual((recorder.calls, process.killed), (1, True))
        self.assertEqual(result.stopped_by, "completed")

    def test_a_run_that_ends_by_itself_never_runs_docker_kill(self):
        result, kill, _ = run([turn([lib.REVIEW_TOOL]), event("agent_settled", aborted=False)])
        self.assertEqual((result.stopped_by, kill.calls), ("completed", 0))

    def test_the_stderr_tail_is_returned(self):
        process = FakeProcess([event("agent_settled", aborted=False)])
        tracker = lib.CapTracker(10, 600, FakeClock())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e.log"

            def spawn(command, stderr_file):
                stderr_file.write(b"reviewer: connected\n")
                stderr_file.flush()
                return process

            result = lib.run_capped(["docker"], tracker, spawn=spawn, kill_container=Recorder(process), stderr_path=path)
        self.assertEqual(result.stderr_tail, ["reviewer: connected"])


class ContainerUrlTests(unittest.TestCase):
    """The container cannot use `localhost` (that is itself), so a loopback URL has its host swapped and nothing else."""

    def test_localhost_becomes_the_container_alias_and_the_port_and_path_are_kept(self):
        self.assertEqual(lib.container_url("http://localhost:1234/v1"), "http://host.docker.internal:1234/v1")

    def test_another_port_is_not_overwritten_with_a_default(self):
        self.assertEqual(lib.container_url("http://localhost:5555/v1"), "http://host.docker.internal:5555/v1")

    def test_every_loopback_spelling_is_swapped(self):
        for host in ("localhost", "LOCALHOST", "127.0.0.1", "0.0.0.0", "[::1]"):
            self.assertEqual(lib.container_url(f"http://{host}:8/x"), "http://host.docker.internal:8/x", host)

    def test_a_url_with_no_port_gets_none_added(self):
        self.assertEqual(lib.container_url("https://localhost/v1"), "https://host.docker.internal/v1")

    def test_a_host_the_container_can_already_reach_is_left_alone(self):
        for url in ("http://192.168.1.20:1234/v1", "http://my-box.lan:1234/v1", "http://host.docker.internal:1234/v1"):
            self.assertEqual(lib.container_url(url), url)

    def test_credentials_in_the_url_are_kept(self):
        self.assertEqual(lib.container_url("http://user:pw@localhost:1234/v1"), "http://user:pw@host.docker.internal:1234/v1")

    def test_a_different_alias_can_be_given(self):
        self.assertEqual(lib.container_url("http://localhost:1/v1", alias="host.containers.internal"), "http://host.containers.internal:1/v1")

    def test_a_port_that_is_not_a_number_is_an_error(self):
        with self.assertRaises(ValueError):
            lib.container_url("http://localhost:abc/v1")


class ExpectedCallTests(unittest.TestCase):

    def mismatches(self, args, role="reasoning", findings=None):
        return lib.ExpectedCall(role, BASE, HEAD, findings).mismatches(args)

    def test_the_sessions_call_has_no_mismatch(self):
        self.assertEqual(self.mismatches(review_args()), [])
        self.assertEqual(self.mismatches(review_args("verifier", findings=lib.C_FINDINGS_FILE), "verifier", lib.C_FINDINGS_FILE), [])

    def test_a_wrong_type_is_one(self):
        (problem,) = self.mismatches(review_args("verifier"))
        self.assertIn("type was 'verifier', not 'reasoning'", problem)

    def test_swapped_refs_are_caught(self):
        problems = self.mismatches(review_args(base_ref=HEAD, head_ref=BASE))
        self.assertEqual([p.split()[0] for p in problems], ["base_ref", "head_ref"])

    def test_another_repository_is_caught_and_a_trailing_slash_is_not_another(self):
        self.assertTrue(self.mismatches(review_args(repo_path="/work")))
        self.assertTrue(self.mismatches(review_args(repo_path=None)))
        self.assertEqual(self.mismatches(review_args(repo_path=lib.C_REPO + "/")), [])

    def test_head_ref_may_be_left_out_or_be_head_because_the_change_is_checked_out(self):
        args = review_args()
        del args["params"]["head_ref"]
        self.assertEqual(self.mismatches(args), [])
        self.assertEqual(self.mismatches(review_args(head_ref="HEAD")), [])
        self.assertTrue(self.mismatches(review_args(head_ref=None)))
        self.assertTrue(self.mismatches(review_args(head_ref="harness/other")))

    def test_the_findings_file_must_be_exactly_the_sessions(self):
        good = lib.C_FINDINGS_FILE
        self.assertTrue(self.mismatches(review_args("verifier"), "verifier", good))  # left out: the earlier stages would run
        self.assertTrue(self.mismatches(review_args("verifier", findings="/findings/other.json"), "verifier", good))
        self.assertTrue(self.mismatches(review_args(findings=good)))  # a reasoning session takes none
        self.assertTrue(self.mismatches(review_args(findings="")))

    def test_other_params_are_the_callers_choice(self):
        self.assertEqual(self.mismatches(review_args(context_lines=5, chunk_chars=900)), [])

    def test_arguments_that_are_not_objects_are_mismatches_not_a_crash(self):
        for args in (None, "text", [], {"type": "reasoning"}, {"type": "reasoning", "params": "{}"}):
            with self.subTest(args=args):
                self.assertTrue(self.mismatches(args))

    def test_a_long_value_from_the_model_is_cut_in_the_message(self):
        (problem,) = self.mismatches(review_args(repo_path="x" * 5000))
        self.assertLess(len(problem), 300)


class CallCheckTests(unittest.TestCase):
    """Which `review` calls are judged: the ones that RAN, which only the end record's `durationMs` tells."""

    def tracked(self, *chunks):
        tracker = lib.CapTracker(10, 600, FakeClock(), lib.ExpectedCall("reasoning", BASE, HEAD))
        for line in b"".join(chunks).decode("utf-8").splitlines():
            tracker.observe(json.loads(line))
        return tracker

    def test_a_call_that_ran_with_the_sessions_arguments_is_good(self):
        tracker = self.tracked(review_call(review_args()))
        self.assertEqual((tracker.good_calls, tracker.call_errors), (1, []))

    def test_a_call_that_ran_with_another_type_is_an_error_even_when_a_good_one_follows(self):
        tracker = self.tracked(review_call(review_args("classifier"), call_id="a"), review_call(review_args(), call_id="b"))
        self.assertEqual((tracker.good_calls, len(tracker.call_errors)), (1, 1))
        self.assertIn("classifier", tracker.call_errors[0])

    def test_a_refused_tool_call_that_ran_with_a_wrong_findings_file_is_still_an_error(self):
        # The tool ran and answered "Error: ..." itself: it was asked for something this session is not.
        tracker = self.tracked(review_call(review_args(findings="/etc/passwd"), text="Error: not usable"))
        self.assertEqual((tracker.good_calls, len(tracker.call_errors)), (0, 1))

    def test_a_call_pi_refused_before_running_followed_by_a_good_retry_is_not_a_failure(self):
        refused = review_call({"type": "reasoning", "params": "{}"}, ran=False, text="Validation failed for tool", call_id="a")
        tracker = self.tracked(refused, review_call(review_args(), call_id="b"))
        self.assertEqual((tracker.good_calls, tracker.call_errors, tracker.review_calls, tracker.review_errors), (1, [], 2, 1))

    def test_a_right_call_that_errored_is_neither_good_nor_a_wrong_call(self):
        tracker = self.tracked(review_call(review_args(), text="Error: model 'x' is not loaded"))
        self.assertEqual((tracker.good_calls, tracker.call_errors), (0, []))

    def test_with_no_duration_on_any_call_nothing_counts_as_good_so_the_session_cannot_pass(self):
        # What a later Pi that dropped `durationMs` would look like: it fails closed.
        tracker = self.tracked(review_call(review_args(), ran=False))
        self.assertEqual(tracker.good_calls, 0)
        self.assertTrue(lib.session_failures(tracker, [{"type": "reasoning"}], "reasoning"))

    def test_an_end_with_no_start_has_unknown_arguments_and_is_an_error(self):
        end = event("tool_execution_end", toolCallId="z", toolName=lib.REVIEW_TOOL, isError=False, durationMs=3, result={})
        self.assertEqual(len(self.tracked(end).call_errors), 1)

    def test_calls_that_share_an_id_must_all_be_right(self):
        starts = event("tool_execution_start", toolCallId="s", toolName=lib.REVIEW_TOOL, args=review_args("verifier"))
        starts += event("tool_execution_start", toolCallId="s", toolName=lib.REVIEW_TOOL, args=review_args())
        end = event("tool_execution_end", toolCallId="s", toolName=lib.REVIEW_TOOL, isError=False, durationMs=3, result={})
        tracker = self.tracked(starts, end, end)
        self.assertTrue(tracker.call_errors)

    def test_a_refused_call_after_the_review_does_not_replace_its_text(self):
        # The session passes, so the text it reports has to be the review and not Pi's complaint about the extra call.
        tracker = self.tracked(review_call(review_args(), text="THE REVIEW", call_id="a"),
                               review_call({}, ran=False, text="Validation failed for tool", call_id="b"))
        self.assertEqual((tracker.good_calls, tracker.call_errors, tracker.review_text), (1, [], "THE REVIEW"))

    def test_the_review_text_is_the_last_call_that_ran(self):
        refused = review_call({}, ran=False, text="Validation failed for tool", call_id="a")
        first = review_call(review_args(), text="FIRST", call_id="b")
        second = review_call(review_args(), text="SECOND", call_id="c")
        self.assertEqual(self.tracked(refused, first).review_text, "FIRST")
        self.assertEqual(self.tracked(first, second).review_text, "SECOND")

    def test_when_no_call_ran_the_review_text_says_why_the_last_one_was_refused(self):
        tracker = self.tracked(review_call({}, ran=False, text="refused once", call_id="a"),
                               review_call({}, ran=False, text="refused again", call_id="b"))
        self.assertEqual(tracker.review_text, "refused again")

    def test_a_call_error_fails_a_run_that_otherwise_completed(self):
        self.assertEqual(lib.RunResult(stopped_by="completed", review_calls=1, call_errors=["x"]).exit_status(), 1)
        self.assertEqual(lib.RunResult(stopped_by="completed", review_calls=1, failures=["x"]).exit_status(), 1)
        self.assertEqual(lib.RunResult(stopped_by="timeout", review_calls=1, failures=["x"]).exit_status(), 3)


class EventKeeperTests(unittest.TestCase):
    def test_streamed_updates_are_left_out_and_the_rest_is_kept_in_order(self):
        keeper = lib.EventKeeper()
        for item in ({"type": "turn_start"}, {"type": "message_update", "delta": "a"}, {"type": "message_end", "n": 1},
                     {"type": "message_update", "delta": "b"}, {"type": "turn_end"}):
            keeper.add(item)
        self.assertEqual([e["type"] for e in keeper.kept()], ["turn_start", "message_end", "turn_end"])

    def test_past_the_limit_events_are_counted_and_the_list_ends_by_saying_how_many(self):
        sample = {"type": "message_end", "text": "x" * 40}
        keeper = lib.EventKeeper(limit=2 * len(json.dumps(sample)))
        for _ in range(5):
            keeper.add(sample)
        kept = keeper.kept()
        self.assertEqual([e["type"] for e in kept], ["message_end", "message_end", "events_left_out"])
        self.assertEqual(kept[-1]["count"], 3)

    def test_a_small_event_after_one_that_did_not_fit_is_left_out_too_so_the_list_has_no_holes(self):
        keeper = lib.EventKeeper(limit=300)
        for item in ({"type": "turn_start"}, {"type": "message_end", "text": "x" * 400}, {"type": "tool_execution_start"},
                     {"type": "turn_end"}):
            keeper.add(item)
        kept = keeper.kept()
        self.assertEqual([e["type"] for e in kept], ["turn_start", "events_left_out"])
        self.assertEqual(kept[-1]["count"], 3)

    def test_nothing_is_added_when_nothing_was_left_out(self):
        keeper = lib.EventKeeper(limit=10_000)
        keeper.add({"type": "turn_start"})
        self.assertEqual(keeper.kept(), [{"type": "turn_start"}])


class ProcessGroupTests(unittest.TestCase):
    """Who a terminal's Ctrl+C reaches: it signals the foreground process group."""

    @unittest.skipIf(sys.platform == "win32", "POSIX process groups")
    def test_an_isolated_child_is_in_a_group_of_its_own_and_the_default_one_is_not(self):
        command = [sys.executable, "-I", "-c", "import os; print(os.getpgrp())"]
        groups = {}
        for name, spawn in (("default", lib._spawn), ("isolated", lib.spawn_isolated)):
            with tempfile.TemporaryFile() as stderr_file:
                process = spawn(command, stderr_file)
                out, _ = process.communicate(timeout=60)
            groups[name] = int(out)
        self.assertEqual(groups["default"], os.getpgrp())
        self.assertNotEqual(groups["isolated"], os.getpgrp())

    def test_each_platform_gets_its_own_way_of_leaving_the_group(self):
        with mock.patch.object(lib.sys, "platform", "linux"):
            self.assertEqual(lib.own_process_group(), {"start_new_session": True})
        # The constant exists only on Windows, so it is made for the other systems.
        with mock.patch.object(lib.sys, "platform", "win32"), \
                mock.patch.object(lib.subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, create=True):
            self.assertEqual(lib.own_process_group(), {"creationflags": 0x200})

    def test_the_cleanup_commands_run_outside_the_terminals_group(self):
        with mock.patch.object(lib.subprocess, "run") as ran:
            lib._docker("docker", "kill", "box")
        for name, value in lib.own_process_group().items():
            self.assertEqual(ran.call_args.kwargs[name], value)

    def test_an_isolated_spawn_that_cannot_start_is_a_launch_error_too(self):
        with tempfile.TemporaryFile() as stderr_file, self.assertRaises(lib.LaunchError):
            lib.spawn_isolated([str(Path("no") / "such" / "docker")], stderr_file)


class CleanUpTests(unittest.TestCase):
    def stopped_run(self, process, order) -> "lib.RunResult":
        """A run stopped at its first event, with `order` recording the container's `kill` and `remove`."""
        stop = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            return lib.run_capped(["docker"], lib.CapTracker(10, 600, FakeClock()), spawn=lambda c, e: process,
                                kill_container=lambda: order.append("kill"), remove_container=lambda: order.append("remove"),
                                stderr_path=Path(tmp) / "e.log", stop=stop, on_event=lambda e: stop.set())

    def test_the_client_is_killed_and_has_exited_before_the_container_is_killed_then_removed(self):
        # `kill()` only asks. A client that is still alive could create the container after a removal found nothing.
        order = []

        class Process(FakeProcess):
            def kill(self):
                order.append("client killed")
                self.stdout.close_stream()

            def wait(self, timeout=None):
                order.append("client exited")
                return super().wait(timeout)

        result = self.stopped_run(Process([turn()], hang=True), order)
        self.assertEqual(order[:4], ["client killed", "client exited", "kill", "remove"])
        self.assertEqual((result.stopped_by, result.failures, result.container_unconfirmed), ("stopped", [], False))

    def test_a_client_that_does_not_exit_is_a_failure_and_its_container_is_still_removed(self):
        order = []

        class Process(FakeProcess):
            def kill(self):
                self.stdout.close_stream()

        with contextlib.redirect_stderr(io.StringIO()) as said:
            result = self.stopped_run(Process([turn()], hang=True, wait_times_out=True), order)
        self.assertEqual(order, ["kill", "remove"])
        (failure,) = result.failures
        self.assertIn("did not exit", failure)
        self.assertIn("docker ps -a", said.getvalue())
        self.assertTrue(result.container_unconfirmed)  # although the removal itself reported nothing

    def test_a_second_ctrl_c_while_waiting_for_the_client_still_kills_and_removes_the_container(self):
        order = []

        class Process(FakeProcess):
            def kill(self):
                self.stdout.close_stream()

            def wait(self, timeout=None):
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.stopped_run(Process([turn()], hang=True), order)
        self.assertEqual(order[:2], ["kill", "remove"])

    def test_a_clean_run_removes_nothing(self):
        removed = []
        process = FakeProcess([event("agent_settled", aborted=False)])
        with tempfile.TemporaryDirectory() as tmp:
            lib.run_capped(["docker"], lib.CapTracker(10, 600, FakeClock()), spawn=lambda c, e: process, kill_container=Recorder(process),
                         remove_container=lambda: removed.append(True), stderr_path=Path(tmp) / "e.log")
        self.assertEqual(removed, [])

    def test_an_exit_from_the_containers_own_timeout_is_a_timeout(self):
        result, _, _ = run([turn()], returncode=lib.TIMEOUT_EXIT_CODE)
        self.assertEqual((result.stopped_by, result.exit_status()), ("timeout", 3))

    def test_a_removal_is_checked_and_retried_until_the_container_is_gone(self):
        docker, waits = FakeDocker(listed=1), []
        with mock.patch.object(lib, "_docker", docker):
            self.assertIsNone(lib.remove_container("docker", "box", sleep=waits.append))
        self.assertEqual(([c[0] for c in docker.commands], len(waits)), (["rm", "ps", "rm", "ps"], 1))

    def test_a_docker_that_cannot_say_is_not_taken_as_gone(self):
        with mock.patch.object(lib, "_docker", return_value=None):
            self.assertIn("box", lib.remove_container("docker", "box", sleep=lambda s: None))


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name) / "db"

    def test_it_is_created_with_the_schema_and_no_record(self):
        path = lib.ensure_db(self.folder)
        with contextlib.closing(sqlite3.connect(path)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM runs").fetchone(), (0,))

    def test_one_that_is_there_is_not_opened_at_all(self):
        # A container of another session may be writing it, and the host must then not touch it.
        self.folder.mkdir()
        path = self.folder / lib.DB_FILE_NAME
        path.write_bytes(b"not even a database")
        with mock.patch.object(reviewer_db_lib, "connect", side_effect=AssertionError("it was opened")), \
                mock.patch.object(lib.sqlite3, "connect", side_effect=AssertionError("it was opened")):
            self.assertEqual(lib.ensure_db(self.folder), path)
        self.assertEqual(path.read_bytes(), b"not even a database")

    def test_one_that_cannot_be_created_is_a_session_error(self):
        self.folder.write_text("a file where the folder goes", encoding="utf-8")
        with self.assertRaisesRegex(lib.SessionError, "cannot create the database"):
            lib.ensure_db(self.folder)


class ReadResultsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name) / "results"
        self.folder.mkdir()

    def test_finished_files_are_read_and_a_temporary_one_is_not(self):
        (self.folder / "reasoning-1.json").write_text('{"type": "reasoning"}', encoding="utf-8")
        (self.folder / ".reasoning-2.json.9.ab.tmp").write_text("{half", encoding="utf-8")
        self.assertEqual(lib.read_results(self.folder), ([{"type": "reasoning"}], []))

    def test_a_file_that_cannot_be_read_is_reported(self):
        (self.folder / "a.json").write_text("{half", encoding="utf-8")
        (self.folder / "b.json").write_text("[1]", encoding="utf-8")
        results, problems = lib.read_results(self.folder)
        self.assertEqual((results, len(problems)), ([], 2))

    def test_a_record_that_is_a_link_is_not_followed(self):
        outside = Path(self._tmp.name) / "outside.txt"
        outside.write_text(SECRET, encoding="utf-8")
        try:
            (self.folder / lib.RELAY_RECORD).symlink_to(outside)
        except OSError as error:
            self.skipTest(f"cannot create a symlink here: {error}")
        text, problem = lib.read_record(self.folder)
        self.assertIsNone(text)
        self.assertIn(lib.RELAY_RECORD, problem)

    def test_a_link_in_the_folder_is_not_followed(self):
        outside = Path(self._tmp.name) / "outside.json"
        outside.write_text(json.dumps({"type": "reasoning", "secret": SECRET}), encoding="utf-8")
        try:
            (self.folder / "reasoning-1.json").symlink_to(outside)
        except OSError as error:
            self.skipTest(f"cannot create a symlink here: {error}")
        results, problems = lib.read_results(self.folder)
        self.assertEqual((results, len(problems)), ([], 1))


class DockerCommandTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.mounts = mounts_in(Path(self._tmp.name))
        self.command = command_for(self.mounts)

    def mount_specs(self) -> list:
        return [self.command[i + 1] for i, part in enumerate(self.command) if part == "--mount"]

    def test_the_reviewer_code_the_repo_and_the_config_are_read_only_and_only_three_mounts_are_writable(self):
        specs = self.mount_specs()
        self.assertEqual(len(specs), 7)
        writable = [spec for spec in specs if not spec.endswith(",readonly")]
        self.assertEqual(sorted(re.search(r"target=([^,]+)", s).group(1) for s in writable), [lib.C_AGENT, lib.C_DB, lib.C_RESULTS])

    def test_a_findings_folder_is_one_more_mount_and_read_only(self):
        self.mounts.findings = Path(self._tmp.name) / "findings"
        self.command = command_for(self.mounts)
        specs = self.mount_specs()
        self.assertEqual(len(specs), 8)
        (spec,) = [s for s in specs if f"target={lib.C_FINDINGS}," in s]
        self.assertTrue(spec.endswith(",readonly"), spec)

    def test_mounts_use_the_mount_flag_never_v_so_a_windows_path_cannot_be_misread(self):
        self.assertNotIn("-v", self.command)
        self.assertNotIn("--volume", self.command)

    def test_the_resource_limits_the_environment_and_the_hardening_are_present(self):
        text = " ".join(self.command)
        for expected in ("--memory 4g", "--cpus 2", "--pids-limit 256", "--cap-drop ALL", "no-new-privileges", "--init",
                         f"PI_CODING_AGENT_DIR={lib.C_AGENT}", "PI_TELEMETRY=0", "PI_OFFLINE=1", "PI_SKIP_VERSION_CHECK=1", "--rm"):
            self.assertIn(expected, text)

    def test_pi_is_limited_to_read_only_tools_plus_the_reviewer_server(self):
        tools = self.command[self.command.index("--tools") + 1]
        self.assertEqual(tools, "read,grep,find,ls,mcp__reviewer__*")
        for forbidden in ("bash", "edit", "write"):
            self.assertNotIn(forbidden, tools.split(","))

    def test_the_prompt_is_one_argument_after_the_double_dash_not_text_in_a_shell_string(self):
        prompt = 'it\'s "quoted"; rm -rf /'
        command = lib.docker_run_command(docker="docker", image="img", name="n", mounts=self.mounts, model="m", prompt=prompt,
                                       memory="4g", cpus="2", pids_limit=1, time_limit_seconds=615)
        self.assertNotIn("sh", command[command.index("--entrypoint") + 1])  # no shell to splice it into...
        self.assertEqual(command.count(prompt), 1)
        self.assertEqual(command[-1], prompt)  # ...and handed over whole, as the last argument after "--"
        self.assertEqual(command[-2], "--")

    def test_the_mcp_file_registers_the_reviewer_with_the_scratch_database(self):
        server = lib.mcp_file("http://host.docker.internal:1234/v1")["mcpServers"][lib.MCP_SERVER_NAME]
        self.assertEqual(server["command"], lib.C_VENV_PYTHON)
        self.assertEqual(server["exposure"], "direct")
        self.assertEqual(server["env"]["CLAUDE_RUNWAY_CODEBASE_REVIEWER_DB"], f"{lib.C_DB}/codebase-reviewer.db")
        # In the mounted folder too, so the review's summary event outlives the container.
        self.assertEqual(server["env"]["CLAUDE_RUNWAY_METRICS_DB"], f"{lib.C_DB}/metrics.db")
        self.assertEqual(server["env"]["REVIEW_OUTPUT_DIR"], lib.C_RESULTS)
        self.assertEqual(server["env"]["REVIEWERS_FILE"], f"{lib.C_CONFIG}/reviewers.json")
        self.assertEqual(server["env"]["CLAUDE_RUNWAY_LMSTUDIO_URL"], "http://host.docker.internal:1234/v1")
        self.assertNotIn("REVIEW_ID", server["env"])
        server = lib.mcp_file("http://h:1234/v1", review_id="run-7")["mcpServers"][lib.MCP_SERVER_NAME]
        self.assertEqual(server["env"]["REVIEW_ID"], "run-7")

    def test_the_mcp_file_leaves_both_timeouts_to_their_own_defaults_unless_asked(self):
        server = lib.mcp_file("http://h:1234/v1")["mcpServers"][lib.MCP_SERVER_NAME]
        self.assertNotIn("timeout", server)
        self.assertNotIn("CLAUDE_RUNWAY_LMSTUDIO_TIMEOUT_SECONDS", server["env"])

    def test_each_timeout_goes_where_the_program_that_enforces_it_reads_it(self):
        # Pi reads `timeout` (seconds) off the server entry; the reviewer reads its own limit from its environment.
        server = lib.mcp_file("http://h:1234/v1", mcp_timeout=300)["mcpServers"][lib.MCP_SERVER_NAME]
        self.assertEqual(server["timeout"], 300)
        self.assertNotIn("CLAUDE_RUNWAY_LMSTUDIO_TIMEOUT_SECONDS", server["env"])
        server = lib.mcp_file("http://h:1234/v1", lmstudio_timeout=120)["mcpServers"][lib.MCP_SERVER_NAME]
        self.assertNotIn("timeout", server)
        self.assertEqual(server["env"]["CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS"], "120")

    def test_display_url_hides_a_user_name_and_password_and_nothing_else(self):
        self.assertEqual(lib.display_url("http://alice:s3cret@host.docker.internal:1234/v1"), "http://***@host.docker.internal:1234/v1")
        self.assertEqual(lib.display_url("http://alice@h:1/v1"), "http://***@h:1/v1")
        self.assertEqual(lib.display_url("http://h:1234/v1"), "http://h:1234/v1")

    def test_the_driver_source_spells_each_event_name_it_counts(self):
        # Only a spelling guard: it reads the driver's own source, so it cannot tell whether Pi uses these names. They come
        # from Pi's docs (json.md) and were seen in a real run's event log; the cap and counting tests above feed the same
        # names in, so a misspelling in the driver alone would make those fail.
        source = Path(lib.__file__).read_text(encoding="utf-8")
        for name in ("turn_start", "turn_end", "tool_execution_start", "tool_execution_end", "agent_settled", "message_end"):
            self.assertIn(f'"{name}"', source)


class AnyCallerTests(unittest.TestCase):
    """A session for a caller that is not the harness: its own repository, refs, folders, image and container name."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.home = self.root / "home"
        for name in ("home/.claude", "home/.pi", "code/libs", "code/mcpservers", "their-repo", "their-db"):
            (self.root / name).mkdir(parents=True)
        for patch in (mock.patch.object(lib.Path, "home", return_value=self.home), mock.patch.object(lib, "_docker", FakeDocker())):
            patch.start()
            self.addCleanup(patch.stop)

    def spec(self, **changes) -> lib.SessionSpec:
        reviewer = {"name": "r", "model": "m", "prompt": "p", "active": True, "type": "reasoning", "loadOnDemand": False}
        values = {"model": "caller", "reviewers": {"rubric": [], "reviewers": [reviewer]}, "lmstudio_url": "http://h:1/v1",
                  "repo": self.root / "their-repo", "base_ref": "origin/main", "head_ref": "topic", "code": self.root / "code",
                  "database": self.root / "their-db", "image": "their-image:1", "name_prefix": "their-review", **changes}
        return lib.SessionSpec(**values)

    def test_a_session_runs_on_what_the_caller_gave_and_leaves_its_repository_alone(self):
        container = FakeContainer([review_call(review_args(head="topic", base_ref="origin/main"))])
        result = lib.run_session(self.spec(), spawn=container)
        self.assertEqual((result.exit_status(), result.failures, result.call_errors), (0, [], []))
        command = container.command
        self.assertTrue(command[command.index("--name") + 1].startswith("their-review-"))
        self.assertIn("their-image:1", command)
        for target, folder in ((lib.C_REPO, "their-repo"), (lib.C_DB, "their-db"), (f"{lib.C_REVIEWER}/libs", "code/libs")):
            self.assertEqual(mount_source(command, target), self.root / folder)
        self.assertIn('"base_ref": "origin/main", "head_ref": "topic"', command[-1])
        self.assertTrue(container.database_existed)
        self.assertTrue((self.root / "their-repo").is_dir())
        self.assertFalse(container.scratch.exists())

    def offered(self, *names: str) -> str:
        body = json.dumps({"tools": [{"type": "function", "function": {"name": name}} for name in names]})
        return json.dumps({"event": "request", "id": 1, "path": "/caller/v1/chat/completions", "body": body}) + "\n"

    def test_a_server_whose_tools_never_reached_the_model_is_named_and_the_session_still_passes(self):
        servers = {"my-notes": {"command": "x"}, "gone": {"command": "y"}}
        for record, expected in ((self.offered("read", "mcp__my_notes__find"), ["gone"]), (None, None), ("", None)):
            with self.subTest(record=record):
                container = FakeContainer([review_call(review_args(head="topic", base_ref="origin/main"))], record=record)
                result = lib.run_session(self.spec(mcp_servers=servers), spawn=container)
                self.assertEqual((result.servers_not_offered, result.exit_status()), (expected, 0))
                self.assertEqual({name: entry.get("command") for name, entry in container.servers.items() if name != "reviewer"},
                                 {"my-notes": "x", "gone": "y"})
        self.assertIn("mcp__my_notes__*,mcp__gone__*", container.command[container.command.index("--tools") + 1])
        result = lib.run_session(self.spec(), spawn=FakeContainer([]))
        self.assertEqual(result.servers_not_offered, [])  # none asked for, so none is missing

    def test_a_record_the_relay_could_not_finish_says_nothing_about_the_servers(self):
        container = FakeContainer([review_call(review_args(head="topic", base_ref="origin/main"))], record=self.offered("read"))
        with mock.patch.object(lib, "relay_could_not_record", return_value=True):
            result = lib.run_session(self.spec(mcp_servers={"notes": {"command": "x"}}), spawn=container)
        self.assertIsNone(result.servers_not_offered)

    def test_a_tool_belongs_to_the_server_with_the_longest_name_it_starts_with(self):
        for tools, missing in ((["mcp__a__b__ping"], ["a", "a_"]), (["mcp__a___ping"], ["a", "a__b"]),
                               (["mcp__a__ping", "mcp__a__b__ping"], ["a_"]), (["mcp__reviewer__review"], ["a", "a__b", "a_"])):
            with self.subTest(tools=tools):
                self.assertEqual(lib.servers_without_a_tool(["a", "a__b", "a_"], tools), missing)

    def test_a_repository_that_is_not_an_absolute_folder_and_relative_paths_are_refused(self):
        for changes in ({"repo": Path("their-repo")}, {"repo": self.root / "nope"}, {"code": Path("code")},
                        {"database": Path("their-db")}):
            with self.subTest(changes=changes), self.assertRaisesRegex(lib.SessionError, "absolute"):
                lib.run_session(self.spec(**changes), spawn=self.fail)

    def test_the_database_exception_is_only_for_a_folder_inside_the_hidden_one(self):
        hidden = self.root / "work" / "hidden"
        for name in ("libs", "mcpservers", "db"):
            (hidden / name).mkdir(parents=True)
        for database in (hidden, hidden.parent):
            with self.subTest(database=database.name), self.assertRaisesRegex(lib.SessionError, "the folder a session must not see"):
                lib.run_session(self.spec(code=hidden, database=database, off_limits=hidden), spawn=self.fail)

    def test_a_link_on_the_way_to_the_database_is_seen_however_the_path_is_spelled(self):
        hidden = self.root / "work" / "hidden"
        for name in ("work/hidden/libs", "work/hidden/mcpservers", "elsewhere/db"):
            (self.root / name).mkdir(parents=True)
        try:
            (hidden / "linked").symlink_to(self.root / "elsewhere", target_is_directory=True)
            (self.root / "alias").symlink_to(self.root / "work", target_is_directory=True)
        except OSError as error:  # Windows without the symlink privilege
            self.skipTest(f"cannot create a symlink here: {error}")
        for database in (hidden / "linked" / "db", self.root / "alias" / "hidden" / "linked" / "db"):
            with self.subTest(database=str(database)), self.assertRaisesRegex(lib.SessionError, "own database folder"):
                lib.run_session(self.spec(code=hidden, database=database, off_limits=hidden), spawn=self.fail)

    def test_a_hidden_folder_inside_the_reviewers_code_hides_that_code_too(self):
        secret = self.root / "code" / "libs" / "secret"
        secret.mkdir()
        for hidden in (secret, secret.parent):
            with self.subTest(hidden=hidden.name), self.assertRaisesRegex(lib.SessionError, "the folder a session must not see"):
                lib.run_session(self.spec(off_limits=hidden), spawn=self.fail)

    def test_a_server_that_cannot_be_written_is_refused_before_anything_starts(self):
        with self.assertRaisesRegex(lib.SessionError, "mcp_servers: 'reviewer' is the review server's own name"):
            lib.run_session(self.spec(mcp_servers={"reviewer": {"command": "x"}}), spawn=self.fail)

    def test_a_review_of_other_refs_is_not_the_sessions(self):
        result = lib.run_session(self.spec(), spawn=FakeContainer([review_call(review_args())]))
        self.assertEqual(result.exit_status(), 1)
        self.assertIn("base_ref was 'harness/base', not 'origin/main'", result.call_errors[0])

    def test_what_has_no_default_has_to_be_given(self):
        # A caller that forgot one would otherwise run with another caller's folder, image or name.
        for name in ("repo", "base_ref", "head_ref", "code", "database", "image", "name_prefix"):
            values = {field: getattr(self.spec(), field) for field in self.spec().__dataclass_fields__ if field != name}
            with self.subTest(field=name), self.assertRaises(TypeError):
                lib.SessionSpec(**values)

    def test_the_home_folders_are_refused_with_no_folder_of_the_callers_to_hide(self):
        for name in (".claude", ".pi"):
            inside = self.home / name / "inside"
            inside.mkdir()
            for field in ("repo", "database"):
                with self.subTest(folder=name, field=field), self.assertRaisesRegex(lib.SessionError, f"overlaps ~/{name}"):
                    lib.run_session(self.spec(**{field: inside}), spawn=self.fail)

    def test_the_folder_the_caller_hides_is_refused_but_for_the_code_and_the_database_in_it(self):
        hidden = self.root / "hidden"
        for name in ("libs", "mcpservers", "db", "src"):
            (hidden / name).mkdir(parents=True)
        spec = self.spec(code=hidden, database=hidden / "db", off_limits=hidden)
        with lib.prepared_session(spec):
            pass
        for repo in (hidden, hidden / "src", self.root):
            with self.subTest(repo=repo.name), self.assertRaisesRegex(lib.SessionError, "the folder a session must not see"):
                lib.run_session(self.spec(code=hidden, database=hidden / "db", off_limits=hidden, repo=repo), spawn=self.fail)
        with lib.prepared_session(self.spec(repo=hidden / "src")):  # and with nothing to hide, the same folder is fine
            pass

    def test_a_prompt_file_in_the_hidden_folder_comes_from_a_prompt_folder_only(self):
        hidden = self.root / "hidden"
        for name in ("prompts/good.md", "notes/bad.md"):
            (hidden / name).parent.mkdir(parents=True)
            (hidden / name).write_text("text", encoding="utf-8")
        allowed = [hidden / "prompts"]
        self.assertIsNone(lib.prompt_file_problem(hidden / "prompts" / "good.md", self.home, hidden, allowed))
        self.assertIn("but not under prompts/", str(lib.prompt_file_problem(hidden / "notes" / "bad.md", self.home, hidden, allowed)))
        self.assertIn("no prompt from", str(lib.prompt_file_problem(hidden / "notes" / "bad.md", self.home, hidden)))
        self.assertIsNone(lib.prompt_file_problem(hidden / "notes" / "bad.md", self.home))


class McpServersTests(unittest.TestCase):
    """More MCP servers for the calling model, beside the reviewer's."""

    LOCAL = {"command": "/opt/venv/bin/python", "args": ["-c", "x"], "env": {"TOKEN": SECRET}}
    REMOTE = {"url": f"https://u:{SECRET}@host/mcp", "headers": {"Authorization": SECRET}, "type": "http"}

    def test_each_is_written_beside_the_reviewer_and_its_tools_are_declared_to_the_model(self):
        plain = lib.mcp_file("http://h:1/v1")
        got = lib.mcp_file("http://h:1/v1", mcp_servers={"my-notes": self.LOCAL, "far": {**self.REMOTE, "exposure": "deferred"}})
        self.assertEqual(got["mcpServers"].pop("reviewer"), plain["mcpServers"]["reviewer"])
        # Pi's own default declares none of a server's tools to the model; what the entry says itself is kept.
        self.assertEqual(got["mcpServers"], {"my-notes": {"exposure": "direct", **self.LOCAL}, "far": {**self.REMOTE, "exposure": "deferred"}})
        self.assertNotIn("exposure", self.LOCAL)
        tools = lib.pi_arguments("m", "p", ["my-notes", "far"])
        self.assertEqual(tools[tools.index("--tools") + 1], "read,grep,find,ls,mcp__reviewer__*,mcp__my_notes__*,mcp__far__*")

    def test_with_none_nothing_changes(self):
        self.assertEqual(lib.mcp_file("http://h:1/v1", mcp_servers={}), lib.mcp_file("http://h:1/v1"))
        self.assertEqual(lib.pi_arguments("m", "p", {}), lib.pi_arguments("m", "p"))
        self.assertEqual(lib.mcp_servers_problems({}), [])

    def test_what_pi_takes_has_no_problem(self):
        self.assertEqual(lib.mcp_servers_problems({"my-notes": self.LOCAL, "far": self.REMOTE, "Reviewer": {"command": "x", "other": 1}}), [])

    def test_each_mistake_is_one_line_that_names_the_server_and_repeats_no_value(self):
        for servers, words in (
                (None, "must be an object"), ([self.LOCAL], "must be an object"),
                ({"a b": self.LOCAL}, "'a b' is not a server name"), ({"": self.LOCAL}, "is not a server name"),
                ({"reviewer": self.LOCAL}, "'reviewer' is the review server's own name"),
                ({"a-b": self.LOCAL, "a_b": self.LOCAL}, "'a-b' and 'a_b' are one server"),
                ({"x": SECRET}, "'x' must be an object"), ({"x": {"env": {"TOKEN": SECRET}}}, "'x' must have either"),
                ({"x": {**self.LOCAL, **self.REMOTE}}, "not both"), ({"x": {"command": [SECRET]}}, "'x': command must be"),
                ({"x": {"url": " "}}, "'x': url must be"), ({"x": {"command": "c", "args": SECRET}}, "'x': args must be"),
                ({"x": {"command": "c", "args": [1]}}, "'x': args must be"), ({"x": {**self.REMOTE, "type": "sse"}}, "'x': type must be")):
            with self.subTest(words=words):
                (problem,) = lib.mcp_servers_problems(servers)
                self.assertIn(words, problem)
                self.assertNotIn(SECRET, problem)


class ReadConfigTests(unittest.TestCase):
    """A config file: the review tool's reviewers file and `stages`, and whatever else a caller reads itself."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()

    @staticmethod
    def reviewer(role: str = "reasoning", **changes) -> dict:
        return {"name": role, "model": f"{role}-model", "prompt": "p", "active": True, "type": role, "loadOnDemand": False, **changes}

    def read(self, data, **given) -> lib.ReviewConfig:
        path = self.folder / "config.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return lib.read_config(path, **given)

    def test_the_shared_keys_are_read_and_the_stages_are_those_of_the_active_reviewers(self):
        data = {"reviewers": [self.reviewer("verifier"), self.reviewer(), self.reviewer("classifier", active=False)],
                "stuckCheck": {"everyChars": 2000}}
        config = self.read(data)
        self.assertEqual((config.problems, config.stages, config.data), ((), ("reasoning", "verifier"), data))
        self.assertEqual(config.reviewers, {"rubric": [], "reviewers": data["reviewers"], "stuckCheck": {"everyChars": 2000}})
        self.assertEqual([r.name for r in config.settings.active_reviewers("verifier")], ["verifier"])

    def test_written_stages_are_taken_in_the_order_they_run(self):
        data = {"reviewers": [self.reviewer(), self.reviewer("verifier")], "stages": ["verifier", "reasoning"]}
        self.assertEqual(self.read(data).stages, ("reasoning", "verifier"))
        self.assertEqual(self.read({**data, "stages": ["reasoning"]}).stages, ("reasoning",))

    def test_a_key_of_the_callers_own_is_left_to_it_and_any_other_is_a_problem(self):
        data = {"reviewers": [self.reviewer()], "mine": {"anything": 1}, "stagse": ["reasoning"]}
        (problem,) = self.read(data, own_keys=("mine",)).problems
        self.assertIn("unknown key(s) 'stagse' (allowed: agents, reviewers, rubric, stuckCheck, stages, mine)", problem)
        self.assertIn("'mine', 'stagse'", self.read(data).problems[0])

    def test_every_problem_is_listed_and_not_raised(self):
        for data, words in (
                ({"reviewers": [self.reviewer()], "stages": []}, "stages must be a non-empty list"),
                ({"reviewers": [self.reviewer()], "stages": ["nope"]}, "unknown stage(s) 'nope'"),
                ({"reviewers": [self.reviewer()], "stages": ["reasoning", "reasoning"]}, "more than once"),
                ({"reviewers": [self.reviewer()], "stages": ["verifier"]}, "no active reviewer has that type"),
                ({"reviewers": [self.reviewer(active=False)]}, "has no active reviewer"),
                ({"reviewers": []}, "no 'reviewers' list"),
                ({"reviewers": [self.reviewer(translator="t.py")]}, "uses translator"),
                ({"reviewers": [{"name": "g"}]}, "invalid: ")):
            with self.subTest(words=words):
                self.assertIn(words, "\n".join(self.read(data).problems))
        both = self.read({"reviewers": [], "extra": 1, "stages": "x"})
        self.assertEqual((len(both.problems), both.reviewers, both.settings, both.stages), (3, None, None, ()))

    def test_a_prompt_file_is_made_absolute_from_the_configs_folder_and_checked(self):
        (self.folder / "p.md").write_text("text", encoding="utf-8")
        config = self.read({"reviewers": [self.reviewer(promptFile="p.md")]})
        self.assertEqual(config.reviewers["reviewers"][0]["promptFile"], str(self.folder / "p.md"))
        hidden = self.read({"reviewers": [self.reviewer(promptFile="p.md")]}, off_limits=self.folder)
        self.assertIn("a session may take no prompt from", hidden.problems[0])

    def test_the_calling_model_is_returned_and_left_out_of_what_a_session_is_given(self):
        (self.folder / "c.md").write_text("{type} {params}", encoding="utf-8")
        data = {"agents": {"pi": {"model": "m", "promptFile": "c.md"}}, "rubric": [], "reviewers": [self.reviewer()]}
        config = self.read(data)
        self.assertEqual((config.problems, config.pi.model, config.pi.prompt), ((), "m", "{type} {params}"))
        self.assertEqual(sorted(config.reviewers), ["reviewers", "rubric"])
        self.assertEqual(lib.calling_model_problems(config), [])
        self.assertEqual(lib.validate_reviewers(data, base_dir=self.folder).pi, config.pi)  # the review tool's reading of the same file

    def test_its_prompt_is_held_to_the_callers_folders(self):
        (self.folder / "c.md").write_text("{type} {params}", encoding="utf-8")
        data = {"agents": {"pi": {"model": "m", "promptFile": "c.md"}}, "reviewers": [self.reviewer()]}
        hidden = self.read(data, off_limits=self.folder)
        self.assertEqual(hidden.pi.prompt, "")
        self.assertIn("agents.pi.promptFile", hidden.problems[0])
        self.assertIn("a session may take no prompt from", hidden.problems[0])
        self.assertEqual(self.read(data, off_limits=self.folder, prompt_folders=(self.folder,)).problems, ())

    def test_what_could_be_read_of_it_is_returned_beside_its_problems(self):
        (self.folder / "c.md").write_text("{type} {params}", encoding="utf-8")
        config = self.read({"agents": {"pi": {"model": "m", "promptFile": "c.md", "topK": 0}}, "reviewers": [self.reviewer()]})
        self.assertEqual((len(config.problems), config.pi.prompt, dict(config.pi.sampling)), (1, "{type} {params}", {}))

    def test_its_problems_are_named_even_when_the_reviewers_cannot_be_read(self):
        said = "\n".join(self.read({"agents": {"pi": {"model": "m", "topK": 0}}, "reviewers": []}).problems)
        self.assertIn("'topK'", said)
        self.assertIn("no 'reviewers' list", said)

    def test_a_missing_calling_model_is_named_to_whoever_needs_one_and_a_wrong_one_is_not_named_twice(self):
        for agents in (None, {}, {"Pi": {"model": "m"}}):
            with self.subTest(agents=agents):
                config = self.read({"reviewers": [self.reviewer()], **({} if agents is None else {"agents": agents})})
                self.assertIn("agents.pi.model", lib.calling_model_problems(config)[0])
        for agents in ({"pi": {}}, [], {"pi": None}):
            with self.subTest(agents=agents):
                config = self.read({"reviewers": [self.reviewer()], "agents": agents})
                self.assertEqual((len(config.problems), lib.calling_model_problems(config)), (1, []))

    def test_a_file_with_no_content_to_judge_raises(self):
        for name, text, words in (("gone.json", None, "cannot read"), ("bad.json", "{", "cannot read"), ("list.json", "[]", "not a JSON object")):
            if text is not None:
                (self.folder / name).write_text(text, encoding="utf-8")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, words):
                lib.read_config(self.folder / name)
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            lib.read_config(self.folder)


class IndependenceTests(unittest.TestCase):
    def test_the_library_loads_with_nothing_but_libs_and_names_no_harness_folder(self):
        code = (f"import sys; sys.path.insert(0, {str(LIBS)!r}); import pi_session_lib\n"
                "print([m.__file__ for m in list(sys.modules.values()) if '/harness/' in str(getattr(m, '__file__', '')).replace(chr(92), '/')])")
        done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "[]"), done.stderr)
        for name in ("pi_session_lib.py", "pi_relay.py"):
            self.assertNotIn("harness", (LIBS / name).read_text(encoding="utf-8").lower(), name)


if __name__ == "__main__":
    unittest.main()
