"""Tests for harness/orchestrator/orchestrator_recover.py: a killed session's requests, from the relay's record into the
harness database. Temporary folders and databases only."""

import contextlib
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for _part in ("tests", "libs", "harness/pi", "harness/orchestrator"):
    sys.path.insert(0, str(REPO_ROOT / _part))

import openai_lib  # noqa: E402
import orchestrator_recover as recovery  # noqa: E402
import pi_driver  # noqa: E402
import relay  # noqa: E402
import reviewer_db_lib  # noqa: E402
import reviewer_native_tools_lib as native  # noqa: E402
from classifier_reviewer_lib import classify_findings  # noqa: E402
from codebase_reviewer_config_lib import validate_reviewers  # noqa: E402
from fake_lmstudio import FakeLmStudio  # noqa: E402
from lmstudio_model_loader_lib import ModelLoader  # noqa: E402
from reasoning_reviewer_lib import Finding, run_reasoning_review  # noqa: E402
from reviewer_tools_lib import ToolResult  # noqa: E402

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
          {"role": "tool", "tool_call_id": "c1", "content": native._LABEL + "line one"}]
RECORD = [asked(1, 100.0, FIRST, tools=TOOLS), answered(1, 130.0, {"content": "", "tool_calls": [LOOKUP]}),
          asked(2, 131.0, SECOND, tools=TOOLS)]


def reviewers(stage: str = "reasoning", **over) -> dict:
    return {"rubric": [], "reviewers": [{"name": "r1", "model": "m-1", "type": [stage], "active": True,
                                         "prompt": "Find defects.", "loadOnDemand": False, "tools": ["read_file", "grep"], **over}]}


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

    def save(self, name="reasoning-01-r1", record=RECORD, stage="reasoning", doc=None, **result):
        values = {"results": [], "stopped_by": "timeout", "ended_at": 160.0, "relay_counts": {"requests": 2, "replies": 1},
                  **result}
        (self.sessions / f"{name}.json").write_text(json.dumps({
            "request": {"review": "change-01/run-1", "review_id": "run-change-01-r1", "stage": stage, "reviewer": "r1",
                        "model": "m-1", "reviewers": doc or reviewers(stage)},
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

    def test_a_watched_sessions_requests_are_recorded_under_the_stuck_checks_settings(self):
        folder = self.findings.parent
        for name in ("system.md", "message.md"):
            (folder / name).write_text("answer one number", encoding="utf-8")
        doc = reviewers()
        doc["stuckCheck"] = {"model": "checker", "promptFile": str(folder / "system.md"),
                             "messageFile": str(folder / "message.md"), "loadOnDemand": False}
        self.save(doc=doc)
        self.recover()
        self.assertEqual(self.rows("SELECT DISTINCT s.settings FROM requests r JOIN reviewer_setups s ON s.id = r.setup_id"),
                         [("stuckCheck: checker every 60s",)])

    def test_a_stream_that_carried_an_error_is_a_refused_request(self):
        error = {"error": {"message": "Model unloaded."}, "message": "Model unloaded."}
        record = [asked(1, 100.0, FIRST, stream=True),
                  {"at": 130.0, "event": "reply", "id": 1, "status": 200, "body": f"event: error\ndata: {json.dumps(error)}\n\n"}]
        self.save(record=record)
        self.recover()
        self.assertEqual(self.rows("SELECT outcome, reply_chars FROM requests"), [("refused", None)])

    def test_its_event_goes_to_the_harness_metrics_and_the_setting_is_put_back(self):
        self.save()
        elsewhere = str(self.database.parent / "mine.db")
        with mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_METRICS_DB": elsewhere}):
            self.recover()
            self.assertEqual(os.environ["CLAUDE_RUNWAY_METRICS_DB"], elsewhere)
        self.assertTrue((self.database.parent / recovery.METRICS_FILE_NAME).is_file())
        self.assertFalse(Path(elsewhere).exists())

    def test_answers_that_are_not_known_are_not_counted_in_the_metrics(self):
        self.save("understand-01-r1", stage="understand")
        self.recover()
        with contextlib.closing(sqlite3.connect(self.database.parent / recovery.METRICS_FILE_NAME)) as connection:
            tables = [name for name, in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            events = " ".join(str(row) for name in tables for row in connection.execute(f'SELECT * FROM "{name}"'))
        self.assertIn('"requests": 2', events)
        self.assertNotIn("understanding", events)

    def test_a_lookup_no_longer_offered_keeps_its_name_and_a_made_up_one_does_not(self):
        def calls(*names, first=1):
            return [{"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": "{}"}}
                    for n, name in enumerate(names, first)]

        def result(call):
            return {"role": "tool", "tool_call_id": call, "content": native._LABEL + "text"}

        read, recording = TOOLS[0], {"type": "function", "function": {"name": "record_answer"}}
        second = [*FIRST, {"role": "assistant", "content": None, "tool_calls": calls("read_file")}, result("c1")]
        later = calls("read_file", "made_up", first=2)
        third = [*second, {"role": "assistant", "content": None, "tool_calls": later}, result("c2"), result("c3")]
        self.save(record=[
            asked(1, 100.0, FIRST, tools=[read, recording]), answered(1, 101.0, {"content": "", "tool_calls": calls("read_file")}),
            asked(2, 102.0, second, tools=[recording]), answered(2, 103.0, {"content": "", "tool_calls": later}),
            asked(3, 104.0, third, tools=[recording])], stage="understand", relay_counts={"requests": 3, "replies": 2})
        self.recover()
        self.assertEqual(self.rows("SELECT tool FROM tool_calls ORDER BY id"),
                         [("read_file",), ("read_file",), (native.OFF_MENU,)])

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


class _Model(BaseHTTPRequestHandler):
    """A model that asks for two lookups and then answers. It keeps what the relay's record would hold."""

    server: "_ModelServer"

    def log_message(self, format, *args) -> None:
        pass

    def do_POST(self) -> None:
        number = len(self.server.record) // 2 + 1
        sent = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
        self.server.record.append({"at": time.time(), "event": "request", "id": number, "path": PATH, "body": sent})
        calls = [{"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": "{}"}}
                 for n, name in enumerate(("grep", "read_file"), start=1)]
        message = {"role": "assistant", "content": "", "tool_calls": calls} if number == 1 else \
            {"role": "assistant", "content": "NO DEFECTS"}
        reply = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m-1",
                            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}})
        self.server.record.append({"at": time.time(), "event": "reply", "id": number, "status": 200, "body": reply})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply.encode("utf-8"))))
        self.end_headers()
        self.wfile.write(reply.encode("utf-8"))


class _ModelServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, handler=_Model) -> None:
        self.record: list = []
        super().__init__(("127.0.0.1", 0), handler)


class _Lookups:
    def run(self, name: str, arguments: dict) -> ToolResult:
        if name == "grep":
            return ToolResult("no such file", error=True)
        return ToolResult("a line of the file\n" * 2000)  # more than the room for results, so it is cut


class SameRowsTests(unittest.TestCase):
    """What is loaded from a record against what the reviewer itself writes for the same conversation."""

    setUp = RecoverTests.setUp
    save = RecoverTests.save
    rows = RecoverTests.rows
    recover = RecoverTests.recover

    def test_a_loaded_session_reads_like_one_the_reviewer_wrote(self):
        server = _ModelServer()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        doc = reviewers(temperature=0.2, maxToolCalls=5, contextLength=8192, contextShare=0.4)
        metrics = str(self.database.parent / "own-metrics.db")
        with mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_METRICS_DB": metrics}):
            own = reviewer_db_lib.RunRecorder(source="mcp", review_type="reasoning", db_path=self.database,
                                              lmstudio_url=MACHINE, settings={"review_id": "another-review"})
            run_reasoning_review(
                validate_reviewers(json.loads(json.dumps(doc)), path="the test's reviewers"),
                ModelLoader("http://lm", http=FakeLmStudio(loaded=("m-1",), contexts={"m-1": 8192})),
                openai_lib.build_openai_client(f"http://127.0.0.1:{server.server_address[1]}/api/v0", "key", 10),
                "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n",
                self.database.parent, 1, recorder=own, executor=_Lookups())
            own.close()
        self.save(record=server.record, doc=doc, ended_at=time.time(), relay_counts={"requests": 2, "replies": 2})
        added, problems = self.recover()
        self.assertEqual((len(added), problems), (1, ()))
        requests = ("SELECT prompt_chars, reply_chars, prompt_tokens, reply_tokens, outcome, need_round, need_limit_hit, "
                    "setup_hash, reply_format, prompt_hash, s.settings FROM requests r JOIN reviewer_setups s "
                    "ON s.id = r.setup_id WHERE r.run_id = '{}' ORDER BY r.started_at")
        lookups = ("SELECT round, tool, result_chars, shown_chars, error, truncated FROM tool_calls "
                   "WHERE run_id = '{}' ORDER BY id")
        for query in (requests, lookups):
            self.assertEqual(self.rows(query.format(added[0].run_id)), self.rows(query.format(own.run_id)))
        failed, cut = self.rows(lookups.format(own.run_id))
        self.assertLess(cut[3], cut[2])  # the conversation did hold a cut result
        self.assertEqual(failed[4], 1)  # and a failed one


class _Classifier(BaseHTTPRequestHandler):
    """Answers the first yes/no question with probabilities and the second without. Keeps what the relay's record would
    hold."""

    server: "_ModelServer"

    def log_message(self, format, *args) -> None:
        pass

    def do_POST(self) -> None:
        number = len(self.server.record) // 2 + 1
        sent = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
        self.server.record.append({"at": time.time(), "event": "request", "id": number, "path": self.path, "body": sent})
        top = [{"token": "yes", "logprob": -0.1, "bytes": None}, {"token": "no", "logprob": -2.5, "bytes": None}]
        logprobs = {"content": [{"token": "yes", "logprob": -0.1, "bytes": None, "top_logprobs": top}]}
        reply = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m-1",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "yes"},
                                         "finish_reason": "length", "logprobs": logprobs if number == 1 else None}],
                            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}})
        self.server.record.append({"at": time.time(), "event": "reply", "id": number, "status": 200, "body": reply})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply.encode("utf-8"))))
        self.end_headers()
        self.wfile.write(reply.encode("utf-8"))


class SameClassifierRowsTests(unittest.TestCase):
    """The same comparison for a classifier, which asks on the OpenAI-compatible API and records a probability."""

    setUp = RecoverTests.setUp
    save = RecoverTests.save
    rows = RecoverTests.rows
    recover = RecoverTests.recover

    def test_a_loaded_session_reads_like_one_the_reviewer_wrote(self):
        server = _ModelServer(_Classifier)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        doc = reviewers("classifier", tools=[])
        doc["rubric"] = [{"name": name, "level": "high", "definition": f"The code {name}.", "score": 0.5}
                         for name in ("crashes", "leaks")]
        with mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_METRICS_DB": str(self.database.parent / "own-metrics.db")}):
            own = reviewer_db_lib.RunRecorder(source="mcp", review_type="classifier", db_path=self.database,
                                              lmstudio_url=MACHINE, settings={"review_id": "another-review"})
            classify_findings(
                validate_reviewers(json.loads(json.dumps(doc)), path="the test's reviewers"),
                ModelLoader("http://lm", http=FakeLmStudio(loaded=("m-1",))),
                openai_lib.build_openai_client(f"http://127.0.0.1:{server.server_address[1]}/v1", "key", 10),
                [Finding("a.py", 1, 1, "bug", "it fails", "x", ("r1",), (), "y")], 1, recorder=own)
            own.close()
        record = "".join(json.dumps(line) + "\n" for line in server.record)
        self.assertEqual(relay.reviewer_counts(record), {"requests": 2, "replies": 2})
        self.save(record=server.record, stage="classifier", doc=doc, ended_at=time.time(),
                  relay_counts=relay.reviewer_counts(record))
        added, problems = self.recover()
        self.assertEqual((len(added), problems), (1, ()))
        query = ("SELECT prompt_chars, reply_chars, prompt_tokens, reply_tokens, outcome, problems, setup_hash, reply_format, "
                 "prompt_hash, s.settings FROM requests r JOIN reviewer_setups s ON s.id = r.setup_id "
                 "WHERE r.run_id = '{}' ORDER BY r.started_at")
        mine = self.rows(query.format(own.run_id))
        self.assertEqual(self.rows(query.format(added[0].run_id)), mine)
        self.assertEqual([row[5] for row in mine], [0, 1])  # one probability read, one reply without any


class AStreamedReplyIsPutTogether(unittest.TestCase):
    def test_from_its_pieces(self):
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "hm"}}]},
            {"choices": [{"delta": {"content": "a"}}]},
            {"choices": [{"delta": {"content": "b", "tool_calls": [
                {"index": 0, "id": "c1", "function": {"name": "grep", "arguments": "{}"}}]}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 4}},
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        reply = recovery._reply(body)
        message = reply["choices"][0]["message"]
        self.assertEqual(message["content"], "ab")
        self.assertEqual(message["tool_calls"], [{"id": "c1", "function": {"name": "grep", "arguments": "{}"}}])
        self.assertEqual(reply["usage"]["completion_tokens"], 4)

    def test_a_whole_reply_is_read_as_it_is(self):
        self.assertEqual(recovery._reply('{"choices": []}'), {"choices": []})
        self.assertEqual(recovery._reply("not a reply"), {})


if __name__ == "__main__":
    unittest.main()
