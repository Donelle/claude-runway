"""Tests for harness/orchestrator/orchestrator_recover.py: a killed session's requests, from the relay's record into the
harness database. Temporary folders and databases only."""

import contextlib
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for _part in ("libs", "harness/pi", "harness/orchestrator"):
    sys.path.insert(0, str(REPO_ROOT / _part))

import orchestrator_recover as recovery  # noqa: E402
import pi_driver  # noqa: E402
import reviewer_db_lib  # noqa: E402

PATH = "/api/v0/chat/completions"
MACHINE = "http://gpu-box:1234/v1"
LOOKUP = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}
TOOLS = [{"type": "function", "function": {"name": "read_file"}}]


def asked(number: int, at: float, messages: list, **body) -> dict:
    return {"at": at, "event": "request", "id": number, "path": PATH,
            "body": json.dumps({"model": "m-1", "messages": messages, **body})}


def answered(number: int, at: float, message: dict) -> dict:
    return {"at": at, "event": "reply", "id": number, "status": 200, "body": json.dumps(
        {"choices": [{"message": message}], "usage": {"prompt_tokens": 7, "completion_tokens": 3},
         "stats": {"tokens_per_second": 10.0, "time_to_first_token": 0.5, "stop_reason": "toolCalls"}})}


FIRST = [{"role": "system", "content": "review"}, {"role": "user", "content": "the change"}]
SECOND = [*FIRST, {"role": "assistant", "content": None, "tool_calls": [LOOKUP]},
          {"role": "tool", "tool_call_id": "c1", "content": "line one"}]
RECORD = [asked(1, 100.0, FIRST, tools=TOOLS), answered(1, 130.0, {"content": "", "tool_calls": [LOOKUP]}),
          asked(2, 131.0, SECOND, tools=TOOLS)]


class RecoverTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.findings = Path(folder.name) / "findings"
        self.database = Path(folder.name) / "db" / "codebase-reviewer.db"
        self.database.parent.mkdir()
        reviewer_db_lib.connect(self.database).close()
        self.sessions = self.findings / "change-01" / "run-1" / "sessions"
        self.sessions.mkdir(parents=True)

    def save(self, name="reasoning-01-r1", record=RECORD, **result):
        values = {"results": [], "stopped_by": "timeout", "ended_at": 160.0, "relay_counts": {"requests": 2, "replies": 1},
                  **result}
        (self.sessions / f"{name}.json").write_text(json.dumps({
            "request": {"review": "change-01/run-1", "review_id": "run-change-01-r1", "stage": "reasoning", "reviewer": "r1",
                        "model": "m-1"},
            "result": values}), encoding="utf-8")
        (self.sessions / f"{name}.requests.jsonl").write_text("".join(json.dumps(line) + "\n" for line in record),
                                                              encoding="utf-8")

    def rows(self, sql: str) -> list:
        with contextlib.closing(sqlite3.connect(self.database)) as connection:
            return connection.execute(sql).fetchall()

    def recover(self) -> tuple:
        return recovery.recover(self.findings, self.database, MACHINE)

    def test_a_killed_sessions_requests_are_written_with_the_records_times(self):
        self.save()
        added, problems = self.recover()
        self.assertEqual(([(a.reviewer, a.requests) for a in added], problems), ([("r1", 2)], ()))
        self.assertEqual(self.rows("SELECT source, outcome, started_at, ended_at, timeouts, settings FROM runs"),
                         [("relay-record", "incomplete", 100.0, 160.0, 1, '{"review_id": "run-change-01-r1"}')])
        self.assertEqual(
            self.rows("SELECT reviewer, model, stage, outcome, started_at, wall_s, prompt_tokens, reply_tokens, ttft_ms, "
                      "tokens_per_second, stop_reason, need_round FROM requests ORDER BY started_at"),
            [("r1", "m-1", "reasoning", "answered", 100.0, 30.0, 7, 3, 500, 10.0, "toolCalls", 0),
             ("r1", "m-1", "reasoning", "timed_out", 131.0, 29.0, None, None, None, None, None, 1)])
        self.assertEqual(self.rows("SELECT round, tool, result_chars FROM tool_calls"), [(1, "read_file", 8)])
        self.assertEqual(self.rows("SELECT stage, wall_s FROM stages"), [("reasoning", 60.0)])
        self.assertEqual(self.rows("SELECT host FROM machines"), [("gpu-box",)])
        base, head = pi_driver.changesets.BASE_REF, pi_driver.changesets.HEAD_REF
        self.assertEqual(self.rows("SELECT repo, base_ref, head_ref, branch FROM runs"), [(pi_driver.C_REPO, base, head, head)])

    def test_its_event_goes_to_the_harness_metrics_and_the_setting_is_put_back(self):
        self.save()
        elsewhere = str(self.database.parent / "mine.db")
        with mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_METRICS_DB": elsewhere}):
            self.recover()
            self.assertEqual(os.environ["CLAUDE_RUNWAY_METRICS_DB"], elsewhere)
        self.assertTrue((self.database.parent / recovery.METRICS_FILE_NAME).is_file())
        self.assertFalse(Path(elsewhere).exists())

    def test_a_session_is_not_written_twice(self):
        self.save()
        self.recover()
        self.assertEqual(self.recover(), ((), ()))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM requests"), [(2,)])

    def test_only_a_session_with_no_result_and_counted_requests_is_written(self):
        self.save("a", results=[{"run_id": "x"}])
        self.save("b", relay_counts=None)
        self.save("c", relay_counts={"requests": 0, "replies": 0})
        self.assertEqual(self.recover(), ((), ()))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM runs"), [(0,)])

    def test_a_session_that_cannot_be_added_is_said_and_the_others_are_added(self):
        self.save("good")
        self.save("broken")
        (self.sessions / "broken.requests.jsonl").unlink()
        added, problems = self.recover()
        self.assertEqual(len(added), 1)
        self.assertIn("broken.json", problems[0])


if __name__ == "__main__":
    unittest.main()
