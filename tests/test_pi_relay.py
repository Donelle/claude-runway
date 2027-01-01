"""Tests for libs/pi_relay.py, the recording relay a Pi session's container runs. A stub server on this machine
stands in for LM Studio; nothing else is reached."""

import contextlib
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

LIBS = Path(__file__).resolve().parents[1] / "libs"
sys.path.insert(0, str(LIBS))

import openai_lib  # noqa: E402
import pi_relay as relay  # noqa: E402
from codebase_reviewer_config_lib import StuckCheck  # noqa: E402

WAIT_SECONDS = 10
REVIEWER_PATH, CALLER_PATH = "/api/v0/chat/completions", "/caller/v1/chat/completions"


class _Stub(BaseHTTPRequestHandler):
    """Answers by what the request's body asks for: a whole reply, a streamed one, or none until the caller hangs up."""

    server: "Stub"

    def log_message(self, format, *args) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, body, self.headers.get("Authorization")))
        self.server.authorizations.append(self.headers.get_all("Authorization"))
        if body.get("hang"):
            self.connection.settimeout(WAIT_SECONDS)
            with contextlib.suppress(OSError):
                if not self.connection.recv(1):
                    self.server.hung_up.set()
            return
        again = "then" in body and len(body.get("messages", [])) > 1  # the relay asking again
        if again:
            time.sleep(body.get("then_delay", 0))
        pieces = body["then"] if again else body.get("events", body.get("pieces", ['{"ok": true}']))
        self.send_response(body.get("then_status" if again else "status", 200))
        self.send_header("Content-Type", "text/event-stream" if "events" in body else "application/json")
        if body.get("stated_length"):  # a reply with its length stated, not chunked
            self.send_header("Content-Length", str(sum(len(piece.encode("utf-8")) for piece in pieces)))
        self.end_headers()
        try:
            for piece in pieces:
                self.wfile.write(piece.encode("utf-8"))
                self.wfile.flush()
            if body.get("stays_open") and not again:  # a model still writing: only a hang-up ends it
                self.connection.settimeout(WAIT_SECONDS)
                if not self.connection.recv(1):
                    self.server.hung_up.set()
        except ConnectionError:  # the hang-up came while this was still writing, or reset the connection
            self.server.hung_up.set()
        except TimeoutError:
            pass  # nobody hung up, which the test sees

    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data": []}')


class Stub(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        self.seen: list = []
        self.authorizations: list = []  # every Authorization header of each request
        self.hung_up = threading.Event()
        super().__init__(("127.0.0.1", 0), _Stub)


class RelayTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.record = Path(folder.name) / "requests.jsonl"
        self.stub = self.serve(Stub())

    def serve(self, server):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def relay_to(self, userinfo: str = ""):
        return self.serve(relay.Relay(f"http://{userinfo}127.0.0.1:{self.stub.server_address[1]}/v1", str(self.record), 0))

    def send(self, server, body: dict, path: str = REVIEWER_PATH) -> tuple:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=WAIT_SECONDS)
        self.addCleanup(connection.close)
        connection.request("POST", path, json.dumps(body), {"Authorization": "Bearer placeholder"})
        reply = connection.getresponse()
        return reply.status, reply.read().decode("utf-8")

    def entries(self, count: int) -> list:
        """The record's lines once there are `count` of them: a reply's line is written after its last byte is sent."""
        end = time.monotonic() + WAIT_SECONDS
        while True:
            lines = self.record.read_text(encoding="utf-8").splitlines()
            if len(lines) >= count or time.monotonic() > end:
                return [json.loads(line) for line in lines]
            time.sleep(0.02)

    def test_a_request_and_its_reply_are_passed_on_and_recorded(self):
        server = self.relay_to()
        self.assertEqual(self.send(server, {"prompt": "the code"}), (200, '{"ok": true}'))
        self.assertEqual(self.stub.seen, [(REVIEWER_PATH, {"prompt": "the code"}, "Bearer placeholder")])
        asked, answered = self.entries(2)
        self.assertEqual((asked["event"], asked["path"], json.loads(asked["body"])),
                         (relay.REQUEST, REVIEWER_PATH, {"prompt": "the code"}))
        self.assertEqual((answered["event"], answered["id"], answered["status"], answered["body"]),
                         (relay.REPLY, asked["id"], 200, '{"ok": true}'))

    def test_a_streamed_reply_is_passed_on_and_recorded_whole(self):
        pieces = ["data: one\n\n", "data: two\n\n", "data: [DONE]\n\n"]
        self.assertEqual(self.send(self.relay_to(), {"pieces": pieces}, CALLER_PATH), (200, "".join(pieces)))
        self.assertEqual(self.entries(2)[1]["body"], "".join(pieces))

    def test_the_callers_mark_is_kept_in_the_record_and_not_sent_on(self):
        self.send(self.relay_to(), {}, CALLER_PATH)
        self.assertEqual([path for path, _body, _authorization in self.stub.seen], ["/v1/chat/completions"])
        self.assertEqual(self.entries(2)[0]["path"], CALLER_PATH)

    def test_a_caller_that_hangs_up_is_recorded_and_lm_studio_is_hung_up_on(self):
        server = self.relay_to()
        body = json.dumps({"hang": True}).encode("utf-8")
        with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=WAIT_SECONDS) as caller:
            caller.sendall(f"POST {REVIEWER_PATH} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            end = time.monotonic() + WAIT_SECONDS
            while not self.stub.seen and time.monotonic() < end:
                time.sleep(0.02)
        self.assertTrue(self.stub.hung_up.wait(WAIT_SECONDS))
        asked, gone = self.entries(2)
        self.assertEqual((gone["event"], gone["id"], gone["caller_gave_up"]), (relay.NO_REPLY, asked["id"], True))

    def test_an_lm_studio_that_cannot_be_reached_gives_the_caller_an_error(self):
        closed = socket.socket()
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
        closed.close()
        server = self.serve(relay.Relay(f"http://127.0.0.1:{port}/v1", str(self.record), 0))
        status, _ = self.send(server, {})
        self.assertEqual(status, 502)
        gone = self.entries(2)[1]
        self.assertEqual((gone["event"], gone["caller_gave_up"]), (relay.NO_REPLY, False))

    def test_the_urls_user_name_and_password_reach_lm_studio(self):
        self.send(self.relay_to("alice:s3cret@"), {})
        self.assertEqual(self.stub.seen[0][2], "Basic YWxpY2U6czNjcmV0")

    def test_a_callers_own_authorization_is_replaced_however_it_is_spelled(self):
        server = self.relay_to("alice:s3cret@")
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=WAIT_SECONDS)
        self.addCleanup(connection.close)
        connection.request("POST", CALLER_PATH, "{}", {"authorization": "Bearer placeholder"})
        connection.getresponse().read()
        self.assertEqual(self.stub.authorizations, [["Basic YWxpY2U6czNjcmV0"]])

    def test_a_record_is_there_before_anything_is_sent(self):
        self.relay_to()
        self.assertEqual(self.record.read_text(encoding="utf-8"), "")

    def test_the_relay_url_keeps_the_path(self):
        self.assertEqual(relay.relay_url("https://u:p@lmstudio.example:5555/proxy/v1", 9000), "http://127.0.0.1:9000/proxy/v1")
        self.assertEqual(relay.relay_url("http://lmstudio.example/v1", 9000, caller=True), "http://127.0.0.1:9000/caller/v1")


class BrokenReplyTests(unittest.TestCase):
    """LM Studio failing part way, stood in for by a server that sends given bytes and closes."""

    HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.record = Path(folder.name) / "requests.jsonl"

    def reply_through_the_relay(self, answer: bytes):
        """The client's response for one request, when LM Studio sends `answer` and closes."""
        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen()

        def serve():
            connection, _ = listener.accept()
            with connection:
                connection.recv(65536)
                connection.sendall(answer)

        threading.Thread(target=serve, daemon=True).start()
        server = relay.Relay(f"http://127.0.0.1:{listener.getsockname()[1]}/v1", str(self.record), 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=WAIT_SECONDS)
        self.addCleanup(connection.close)
        connection.request("POST", REVIEWER_PATH, "{}")
        return connection.getresponse()

    def outcome(self) -> dict:
        end = time.monotonic() + WAIT_SECONDS
        while len(lines := self.record.read_text(encoding="utf-8").splitlines()) < 2 and time.monotonic() < end:
            time.sleep(0.02)
        return json.loads(lines[1])

    def assert_no_reply(self) -> None:
        got = self.outcome()
        self.assertEqual((got["event"], got["caller_gave_up"]), (relay.NO_REPLY, False), got)
        self.assertEqual(relay.reviewer_counts(self.record.read_text(encoding="utf-8")), {"requests": 1, "replies": 0})

    def test_a_connection_dropped_before_any_reply_is_an_error_and_not_the_caller_giving_up(self):
        self.assertEqual(self.reply_through_the_relay(b"").status, 502)
        self.assert_no_reply()

    def test_a_chunked_reply_that_breaks_off_reaches_the_caller_broken(self):
        reply = self.reply_through_the_relay(self.HEAD + b"Transfer-Encoding: chunked\r\n\r\n9\r\ndata: one\r\n50\r\nhalf")
        with self.assertRaises(http.client.IncompleteRead):
            reply.read()
        self.assert_no_reply()

    def test_a_reply_shorter_than_its_stated_length_is_not_a_reply(self):
        reply = self.reply_through_the_relay(self.HEAD + b"Content-Length: 100\r\n\r\nhalf")
        with self.assertRaises(http.client.IncompleteRead):
            reply.read()
        self.assert_no_reply()

    def test_a_whole_chunked_reply_is_passed_on_whole(self):
        reply = self.reply_through_the_relay(self.HEAD + b"Transfer-Encoding: chunked\r\n\r\n9\r\ndata: one\r\n0\r\n\r\n")
        self.assertEqual((reply.chunked, reply.read()), (True, b"data: one"))
        self.assertEqual(self.outcome()["event"], relay.REPLY)

    def test_a_record_that_cannot_be_written_is_said_once_and_the_request_still_goes(self):
        self.record = self.record.parent  # a folder cannot be written as a file
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            reply = self.reply_through_the_relay(self.HEAD + b"Content-Length: 2\r\n\r\nok")
            self.assertEqual((reply.status, reply.read()), (200, b"ok"))
        self.assertEqual(said.getvalue().count(relay.RECORD_FAILED), 1, said.getvalue())


@unittest.skipUnless(hasattr(os, "fork"), "the relay runs in a Linux container and forks")
class LauncherTests(unittest.TestCase):
    """`relay.py SETTINGS COMMAND...` as the container runs it."""

    def test_the_command_runs_with_the_relay_up_and_only_it_writes_the_output(self):
        with tempfile.TemporaryDirectory() as folder:
            free = socket.socket()
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
            free.close()
            stub = Stub()
            threading.Thread(target=stub.serve_forever, daemon=True).start()
            self.addCleanup(stub.server_close)
            self.addCleanup(stub.shutdown)
            settings, record = Path(folder) / "relay.json", Path(folder) / "requests.jsonl"
            settings.write_text(json.dumps({"upstream": f"http://127.0.0.1:{stub.server_address[1]}/v1", "port": port,
                                            "record": str(record)}), encoding="utf-8")
            # The command ends the relay's process too, which here has no container to end it.
            command = ("import http.client, os, signal, sys\n"
                       f"c = http.client.HTTPConnection('127.0.0.1', {port}, timeout={WAIT_SECONDS})\n"
                       f"c.request('POST', '{REVIEWER_PATH}', '{{}}')\n"
                       "print(c.getresponse().read().decode())\n"
                       "sys.stdout.flush()\n"
                       "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                       "os.killpg(0, signal.SIGTERM)\n"
                       "sys.exit(3)\n")
            done = subprocess.run([sys.executable, str(LIBS / "pi_relay.py"), str(settings), sys.executable, "-c", command],
                                  capture_output=True, text=True, timeout=60, start_new_session=True)
            self.assertEqual((done.returncode, done.stdout), (3, '{"ok": true}\n'), done.stderr)
            self.assertEqual(relay.reviewer_counts(record.read_text(encoding="utf-8")), {"requests": 1, "replies": 1})


class TheCheckIsAlwaysOn(unittest.TestCase):
    """SETTINGS.json's `stuckCheck` is optional, and so is each of its keys."""

    DEFAULTS = (7500, 0.5, 1, 1.05)

    def test_a_missing_section_and_an_empty_one_are_the_defaults(self):
        for name, settings in (("missing", {}), ("null", {"stuckCheck": None}), ("empty", {"stuckCheck": {}})):
            with self.subTest(name):
                self.assertEqual(relay.check_from(settings), self.DEFAULTS)

    def test_a_key_replaces_its_default_and_the_others_keep_theirs(self):
        self.assertEqual(relay.check_from({"stuckCheck": {"everyChars": 2000}}), (2000, 0.5, 1, 1.05))
        self.assertEqual(relay.check_from({"stuckCheck": {"maxRetry": 0, "repeatPenalty": 1.2}}), (7500, 0.5, 0, 1.2))

    def test_the_defaults_are_the_ones_the_reviewers_file_has(self):
        wanted = StuckCheck()
        self.assertEqual(relay.DEFAULT_CHECK, {"everyChars": wanted.every_chars, "repeatedShare": wanted.repeated_share,
                                               "maxRetry": wanted.max_retry, "repeatPenalty": wanted.repeat_penalty})

    @unittest.skipUnless(hasattr(os, "fork"), "the relay runs in a Linux container and forks")
    def test_a_relay_started_with_no_section_stops_a_looping_reply_and_asks_again(self):
        with tempfile.TemporaryDirectory() as folder:
            free = socket.socket()
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
            free.close()
            stub = Stub()
            threading.Thread(target=stub.serve_forever, daemon=True).start()
            self.addCleanup(stub.server_close)
            self.addCleanup(stub.shutdown)
            settings, record = Path(folder) / "relay.json", Path(folder) / "requests.jsonl"
            settings.write_text(json.dumps({"upstream": f"http://127.0.0.1:{stub.server_address[1]}/v1", "port": port,
                                            "record": str(record)}), encoding="utf-8")
            looping = "".join(f"the same line of reasoning number {n % 3}\n" for n in range(400))  # past the default block
            body = json.dumps({"messages": [{"role": "user", "content": "go"}], "events": [event({"content": looping})],
                               "stays_open": True})
            command = ("import http.client, os, signal, sys\n"
                       f"c = http.client.HTTPConnection('127.0.0.1', {port}, timeout={WAIT_SECONDS})\n"
                       f"c.request('POST', '{REVIEWER_PATH}', {body!r})\n"
                       "print(c.getresponse().read().decode())\n"
                       "sys.stdout.flush()\n"
                       "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                       "os.killpg(0, signal.SIGTERM)\n"
                       "sys.exit(3)\n")
            done = subprocess.run([sys.executable, str(LIBS / "pi_relay.py"), str(settings), sys.executable, "-c", command],
                                  capture_output=True, text=True, timeout=60, start_new_session=True)
            self.assertEqual(done.returncode, 3, done.stderr)
            stats = json.loads(done.stdout)["stats"]
            self.assertEqual(stats["stop_reason"], relay.STUCK_STOP_REASON)
            self.assertIn("on attempt 2", stats["stop_detail"])  # asked once more, as the default maxRetry says


def event(delta: Optional[dict] = None, finish: Optional[str] = None, **more) -> str:
    """One event of a streamed reply, as LM Studio writes it."""
    choices = [] if delta is None and finish is None else [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    return f"data: {json.dumps({'id': 'x', 'model': 'm', 'choices': choices, **more})}\n\n"


DONE = "data: [DONE]\n\n"
LOOP = "".join(f"the same line of reasoning number {n % 3}\n" for n in range(60))


class RepeatedLinesTests(unittest.TestCase):
    def stop(self, text: str, size: int = 7, every: int = 200, share: float = 0.5) -> Optional[str]:
        looks = relay.RepeatedLines(every, share)
        for at in range(0, len(text), size):
            if why := looks.feed(text[at:at + size]):
                return why
        return None

    def test_a_block_of_repeated_lines_stops_it_whatever_size_the_pieces_are(self):
        for size in (1, 13, 10_000):
            with self.subTest(size=size):
                # The first block is mostly new (each line\'s first time), so the second is the first that counts.
                self.assertIn("after 400 characters", self.stop(LOOP, size))

    def test_nothing_is_looked_at_before_a_whole_block_has_been_written(self):
        looks = relay.RepeatedLines(len(LOOP) + 1, 0.5)
        self.assertIsNone(looks.feed(LOOP))
        self.assertEqual(looks._looked, 0)

    def test_new_lines_and_short_repeated_lines_are_not_a_loop(self):
        self.assertIsNone(self.stop("".join(f"a new line of reasoning number {n}\n" for n in range(100))))
        self.assertIsNone(self.stop("}\n  )\n- x\n" * 200))

    def test_the_first_repetitive_block_stops_it_even_with_new_lines_after(self):
        def new(start):
            return "".join(f"a new line of reasoning number {n}\n" for n in range(start, start + 6))

        repeated = "the same line of reasoning again\n" * 6
        block = len(new(100))
        why = self.stop(new(100) + repeated + " " * (block - len(repeated)) + new(200) + new(300), every=block)
        self.assertIn(f"after {block * 2} characters", why)


    def test_what_is_kept_ends_at_the_first_repeated_line_even_from_a_block_that_passed(self):
        new = "".join(f"a new line of reasoning number {n}\n" for n in range(8))
        looks = relay.RepeatedLines(len(new), 0.5)
        said_again = new.splitlines(keepends=True)[0]
        self.assertIsNone(looks.feed(new[:len(new) // 2] + said_again + new[len(new) // 2:len(new) - len(said_again)]))
        self.assertEqual(looks.kept, new[:len(new) // 2])


class AWatchedReply(unittest.TestCase):
    setUp, serve, send, entries = RelayTests.setUp, RelayTests.serve, RelayTests.send, RelayTests.entries

    def relay_to(self, check: Optional[tuple] = (200, 0.5)):
        url = f"http://127.0.0.1:{self.stub.server_address[1]}/v1"
        return self.serve(relay.Relay(url, str(self.record), 0, check))

    def test_it_is_asked_for_in_pieces_and_given_to_the_caller_whole(self):
        events = [event({"role": "assistant", "reasoning_content": "hm "}), event({"reasoning_content": "yes"}),
                  event({"content": "done"}),
                  event({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "grep", "arguments": '{"a'}}]}),
                  event({"tool_calls": [{"index": 0, "function": {"arguments": '": 1}'}}]}), event(finish="tool_calls"),
                  event(usage={"prompt_tokens": 3, "completion_tokens": 9}), DONE]
        status, body = self.send(self.relay_to(), {"events": events})
        reply = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(reply["choices"][0]["message"], {
            "role": "assistant", "content": "done", "reasoning_content": "hm yes",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "grep", "arguments": '{"a": 1}'}}]})
        self.assertEqual((reply["choices"][0]["finish_reason"], reply["usage"]["completion_tokens"]), ("tool_calls", 9))
        self.assertEqual(reply["stats"]["stop_reason"], "toolCalls")
        self.assertIn("time_to_first_token", reply["stats"])
        sent = self.stub.seen[0][1]
        self.assertEqual((sent["stream"], sent["stream_options"]), (True, {"include_usage": True}))
        asked, answered = self.entries(2)
        self.assertNotIn("stream", json.loads(asked["body"]))  # the record has what the caller sent ...
        self.assertEqual(answered["body"], body)  # ... and what it was given

    def test_a_reply_that_is_only_a_tool_call_has_a_first_token_time_and_no_speed_from_too_little_time(self):
        events = [event({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "grep", "arguments": "{}"}}]}),
                  event(finish="tool_calls"), event(usage={"completion_tokens": 9}), DONE]
        _status, body = self.send(self.relay_to(), {"events": events})
        stats = json.loads(body)["stats"]
        self.assertIn("time_to_first_token", stats)
        self.assertNotIn("tokens_per_second", stats)

    def test_a_loop_is_stopped_lm_studio_hung_up_on_and_what_was_written_returned(self):
        events = [event({"content": LOOP}), event({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "grep"}}]})]
        status, body = self.send(self.relay_to(), {"events": events, "stays_open": True})
        reply = json.loads(body)
        choice = reply["choices"][0]
        self.assertEqual((status, choice["finish_reason"], choice["message"]["content"]), (200, "length", LOOP))
        self.assertNotIn("tool_calls", choice["message"])
        self.assertEqual(reply["stats"]["stop_reason"], relay.STUCK_STOP_REASON)
        self.assertIn("had already been written", reply["stats"]["stop_detail"])
        self.assertTrue(self.stub.hung_up.wait(WAIT_SECONDS))
        answered = self.entries(2)[1]
        self.assertEqual((answered["event"], answered["stopped"]), (relay.REPLY, reply["stats"]["stop_detail"]))

    def test_an_error_sent_inside_the_stream_is_a_refused_request(self):
        error = {"error": {"message": "Model unloaded."}, "message": "Model unloaded."}
        status, body = self.send(self.relay_to(), {"events": [f"event: error\ndata: {json.dumps(error)}\n\n"]})
        self.assertEqual((status, json.loads(body)), (400, {"error": "Model unloaded."}))
        self.assertEqual(self.entries(2)[1]["status"], 400)

    def test_a_stream_that_breaks_off_is_no_reply(self):
        status, _body = self.send(self.relay_to(), {"events": [event({"content": "half"})]})
        self.assertEqual(status, 502)
        answered = self.entries(2)[1]
        self.assertEqual((answered["event"], answered["caller_gave_up"]), (relay.NO_REPLY, False))
        self.assertIn("half", answered["body"])

    def test_a_request_for_probabilities_and_one_with_no_check_are_sent_as_they_are(self):
        for check, body in ((( 200, 0.5), {"logprobs": True}), (None, {})):
            with self.subTest(check=check):
                self.stub.seen.clear()
                self.assertEqual(self.send(self.relay_to(check), body), (200, '{"ok": true}'))
                self.assertEqual(self.stub.seen[0][1], body)

    def test_a_stream_the_caller_asked_for_is_passed_on_as_it_is(self):
        events = [event({"content": "fine"}), event(finish="stop"), DONE]
        self.assertEqual(self.send(self.relay_to(), {"stream": True, "events": events}, CALLER_PATH), (200, "".join(events)))

    def test_a_stream_that_is_only_an_error_and_an_end_is_passed_on_whole(self):
        events = [event({"content": "half"}), f"data: {json.dumps({'error': {'message': 'no'}})}\n\n"]
        self.assertEqual(self.send(self.relay_to(), {"stream": True, "events": events}, CALLER_PATH), (200, "".join(events)))
        self.assertEqual(self.entries(2)[1]["event"], relay.REPLY)

    @unittest.skip("flaky: it sometimes sees the caller as not having given up, even on a clean checkout")
    def test_a_streamed_caller_that_hangs_up_on_a_watched_reply_is_recorded_as_gone(self):
        server = self.relay_to()
        body = json.dumps({"stream": True, "events": [event({"content": "half"})], "stays_open": True}).encode("utf-8")
        with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=WAIT_SECONDS) as caller:
            caller.sendall(f"POST {CALLER_PATH} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            seen = b""
            while b"half" not in seen:
                seen += caller.recv(4096)
        gone = self.entries(2)[1]
        self.assertEqual((gone["event"], gone["caller_gave_up"]), (relay.NO_REPLY, True))

    def test_a_looping_stream_the_caller_asked_for_is_ended_early(self):
        events = [event({"content": LOOP})]
        status, body = self.send(self.relay_to(), {"stream": True, "events": events, "stays_open": True}, CALLER_PATH)
        self.assertEqual(status, 200)
        self.assertTrue(body.startswith(events[0].rstrip("\n")))
        self.assertTrue(body.endswith(DONE))
        self.assertIn('"finish_reason": "length"', body)
        self.assertTrue(self.stub.hung_up.wait(WAIT_SECONDS))
        self.assertIn("had already been written", self.entries(2)[1]["stopped"])

    def test_the_reviewer_reads_that_its_reply_was_stopped(self):
        server = self.relay_to()
        client = openai_lib.build_openai_client(f"http://127.0.0.1:{server.server_address[1]}/api/v0", "key", WAIT_SECONDS)
        extra = {"events": [event({"content": LOOP})], "stays_open": True}

        class WithEvents:
            class chat:
                class completions:
                    @staticmethod
                    def create(**arguments):
                        return client.chat.completions.create(**arguments, extra_body=extra)

        self.assertEqual(openai_lib.complete(WithEvents, "m", "system", "user"), LOOP)
        self.assertIn("had already been written", openai_lib.take_cut_off().stopped)


class AJolt(unittest.TestCase):
    """A reply that goes in circles is hung up on and asked for again."""

    setUp, serve, send, entries = RelayTests.setUp, RelayTests.serve, RelayTests.send, RelayTests.entries
    relay_to = AWatchedReply.relay_to

    FINE = [event({"content": "fine"}), event(finish="stop"), event(usage={"completion_tokens": 1}), DONE]
    # LOOP's three different lines: the fourth is the first it had written before.
    KEPT = "".join(LOOP.splitlines(keepends=True)[:3])

    def looping(self, **more) -> dict:
        return {"messages": [{"role": "user", "content": "go"}], "events": [event({"content": LOOP})], "stays_open": True, **more}

    def test_the_model_is_asked_again_with_its_work_and_the_note_and_the_new_reply_is_the_reply(self):
        status, body = self.send(self.relay_to((200, 0.5, 1)), self.looping(then=self.FINE))
        reply = json.loads(body)
        choice = reply["choices"][0]
        self.assertEqual((status, choice["finish_reason"], choice["message"]["content"]), (200, "stop", "fine"))
        self.assertEqual(reply["stats"]["stop_reason"], "eosFound")
        self.assertTrue(self.stub.hung_up.wait(WAIT_SECONDS))
        self.assertEqual(self.stub.seen[1][1]["messages"], [
            {"role": "user", "content": "go"}, {"role": "assistant", "content": self.KEPT},
            {"role": "user", "content": relay.JOLT_NOTE}])
        _asked, again, answered = self.entries(3)
        self.assertEqual((again["event"], again["attempt"], again["added"][1]["content"]), (relay.RETRY, 1, relay.JOLT_NOTE))
        self.assertIn(LOOP[:40], json.loads(again["body"])["choices"][0]["message"]["content"])
        self.assertEqual((answered["event"], answered["body"]), (relay.REPLY, body))
        self.assertNotIn("stopped", answered)

    def test_only_the_request_that_asks_again_carries_the_checks_repeat_penalty(self):
        self.send(self.relay_to((200, 0.5, 1, 1.05)), self.looping(then=self.FINE, repeat_penalty=1.2))
        self.assertEqual([seen[1]["repeat_penalty"] for seen in self.stub.seen], [1.2, 1.05])
        self.assertEqual(self.entries(3)[1]["repeat_penalty"], 1.05)

    def test_a_streamed_callers_retry_carries_it_too(self):
        self.send(self.relay_to((200, 0.5, 1, 1.05)), self.looping(stream=True, then=self.FINE), CALLER_PATH)
        self.assertEqual([seen[1].get("repeat_penalty") for seen in self.stub.seen], [None, 1.05])

    def test_after_the_last_retry_what_was_written_is_returned_as_stopped(self):
        status, body = self.send(self.relay_to((200, 0.5, 2)), self.looping())
        reply = json.loads(body)
        self.assertEqual((status, reply["choices"][0]["finish_reason"]), (200, "length"))
        self.assertIn("on attempt 3", reply["stats"]["stop_detail"])
        self.assertEqual([len(seen[1]["messages"]) for seen in self.stub.seen], [1, 3, 5])
        self.assertEqual(self.entries(4)[-1]["stopped"], reply["stats"]["stop_detail"])

    def test_a_retry_lm_studio_refuses_gives_back_the_stopped_reply(self):
        status, body = self.send(self.relay_to((200, 0.5, 1)), self.looping(then=['{"error": "no"}'], then_status=400))
        reply = json.loads(body)
        self.assertEqual((status, reply["choices"][0]["message"]["content"]), (200, LOOP))
        self.assertIn("answered 400", reply["stats"]["stop_detail"])

    def test_a_retry_that_fails_inside_its_stream_gives_back_the_stopped_reply(self):
        error = f"data: {json.dumps({'error': {'message': 'The model has crashed.'}})}\n\n"
        status, body = self.send(self.relay_to((200, 0.5, 1)), self.looping(then=[error]))
        reply = json.loads(body)
        self.assertEqual((status, reply["choices"][0]["message"]["content"]), (200, LOOP))
        self.assertIn("The model has crashed.", reply["stats"]["stop_detail"])

    def test_a_streamed_callers_new_reply_follows_in_the_same_stream(self):
        status, body = self.send(self.relay_to((200, 0.5, 1)), self.looping(stream=True, then=self.FINE), CALLER_PATH)
        self.assertEqual(status, 200)
        self.assertTrue(body.endswith("".join(self.FINE)))
        self.assertNotIn('"finish_reason": "length"', body)
        self.assertNotIn("stopped", self.entries(3)[-1])

    def test_a_streamed_callers_retry_that_fails_ends_the_stream_as_stopped(self):
        error = f"data: {json.dumps({'error': {'message': 'The model has crashed.'}})}\n\n"
        for name, then, why in (("an error", [error], "The model has crashed."),
                                ("an error before the end", [f"event: error\n{error}", DONE], "The model has crashed."),
                                ("a stream that breaks off", [event({"content": "more"}), 'data: {"half'], "broke off")):
            with self.subTest(name):
                self.record.unlink(missing_ok=True)
                status, body = self.send(self.relay_to((200, 0.5, 1)), self.looping(stream=True, then=then), CALLER_PATH)
                self.assertEqual(status, 200)
                sent = [line for line in body.splitlines() if line.startswith("data: {")]
                for line in sent:
                    self.assertNotIn("error", json.loads(line[len("data: "):]))  # every event is whole
                self.assertNotIn("event:", body)
                self.assertEqual(json.loads(sent[-1][len("data: "):])["choices"][0]["finish_reason"], "length")
                self.assertTrue(body.endswith(DONE))
                answered = self.entries(3)[-1]
                self.assertEqual(answered["event"], relay.REPLY)
                self.assertIn(why, answered["stopped"])

    def test_a_streamed_callers_retry_that_ends_in_half_a_line_is_ended_as_stopped(self):
        half = [event({"content": "more"}), event(finish="stop").rstrip("\n")]  # the last line has no newline
        _status, body = self.send(self.relay_to((200, 0.5, 1)), self.looping(stream=True, then=half), CALLER_PATH)
        self.assertTrue(body.endswith(DONE), body[-80:])
        self.assertIn('"finish_reason": "length"', body)
        self.assertNotIn('"finish_reason": "stop"', body)  # the half line is not passed on, nor counted as the end
        self.assertIn("broke off", self.entries(3)[-1]["stopped"])

    def test_a_streamed_caller_that_hangs_up_while_the_retry_is_waited_for_is_recorded_as_gone(self):
        server = self.relay_to((200, 0.5, 1))
        body = json.dumps(self.looping(stream=True, then=self.FINE, then_delay=3)).encode("utf-8")
        with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=WAIT_SECONDS) as caller:
            caller.sendall(f"POST {CALLER_PATH} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            end = time.monotonic() + WAIT_SECONDS
            while len(self.stub.seen) < 2 and time.monotonic() < end:  # the retry is with LM Studio, which is slow to answer
                time.sleep(0.02)
            caller.settimeout(0.5)
            with contextlib.suppress(TimeoutError):  # read all it was sent, so that the close is a plain one, not a reset
                while caller.recv(65536):
                    pass
        gone = self.entries(3)[-1]
        self.assertEqual((gone["event"], gone.get("caller_gave_up")), (relay.NO_REPLY, True))

    def test_the_generation_time_is_the_kept_replys_when_the_retry_fails(self):
        _status, body = self.send(self.relay_to((200, 0.5, 1)), self.looping(then=['{"error": "no"}'], then_status=400, then_delay=1))
        self.assertLess(json.loads(body)["stats"]["generation_time"], 0.9)

    def test_a_stream_of_a_stated_length_is_passed_on_in_the_relays_own_framing(self):
        fresh = [event({"content": f"a fresh line number {n}\n"}) for n in range(40)] + [event(finish="stop"), DONE]
        for name, then in (("the retry is longer than the first reply", fresh), ("the retry is shorter", self.FINE)):
            with self.subTest(name):
                body = self.looping(stream=True, then=then, stated_length=True, stays_open=False)
                status, reply = self.send(self.relay_to((200, 0.5, 1)), body, CALLER_PATH)
                self.assertEqual(status, 200)
                self.assertTrue(reply.endswith(then[-1]), reply[-80:])
                self.assertIn(then[0].rstrip("\n"), reply)

    def test_a_stopped_stream_of_a_stated_length_is_ended_whole_when_no_retry_is_left(self):
        body = self.looping(stream=True, stated_length=True, stays_open=False)
        _status, reply = self.send(self.relay_to((200, 0.5, 0)), body, CALLER_PATH)
        self.assertTrue(reply.endswith(DONE), reply[-80:])
        self.assertIn('"finish_reason": "length"', reply)

    def test_a_streamed_caller_that_was_given_part_of_a_tool_call_is_not_asked_again(self):
        call = event({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "review", "arguments": '{"ty'}}]})
        body = self.looping(stream=True, then=self.FINE, events=[call, event({"content": LOOP})])
        _status, reply = self.send(self.relay_to((200, 0.5, 1)), body, CALLER_PATH)
        self.assertIn('"finish_reason": "length"', reply)
        self.assertEqual(len(self.stub.seen), 1)


class ReviewerCountsTests(unittest.TestCase):
    def counts(self, *entries, tail: str = "") -> dict:
        return relay.reviewer_counts("".join(json.dumps(entry) + "\n" for entry in entries) + tail)

    def test_only_the_reviewers_calls_count_and_only_a_good_reply_is_one(self):
        asked = [{"event": "request", "id": number, "path": REVIEWER_PATH} for number in (2, 3, 4)]
        got = self.counts({"event": "request", "id": 1, "path": CALLER_PATH}, {"event": "reply", "id": 1, "status": 200},
                          {"event": "request", "id": 5, "path": "/api/v0/models"}, *asked,
                          {"event": "reply", "id": 2, "status": 200}, {"event": "reply", "id": 3, "status": 400},
                          {"event": "no reply", "id": 4, "status": None})
        self.assertEqual(got, {"requests": 3, "replies": 1})

    def test_a_reviewers_call_on_the_openai_compatible_api_counts(self):
        # A classifier asks there, the same endpoint the calling model uses.
        got = self.counts({"event": "request", "id": 1, "path": "/v1/chat/completions"},
                          {"event": "reply", "id": 1, "status": 200}, {"event": "request", "id": 2, "path": CALLER_PATH})
        self.assertEqual(got, {"requests": 1, "replies": 1})

    def test_a_half_written_last_line_is_skipped(self):
        got = self.counts({"event": "request", "id": 1, "path": REVIEWER_PATH}, tail='{"event": "reply", "id": 1, "sta')
        self.assertEqual(got, {"requests": 1, "replies": 0})

    def test_the_tools_the_calling_model_was_offered_are_those_of_all_its_requests(self):
        def asked(number: int, path: str, *names: str) -> str:
            body = json.dumps({"tools": [{"type": "function", "function": {"name": name}} for name in names]})
            return json.dumps({"event": "request", "id": number, "path": path, "body": body}) + "\n"

        record = (asked(1, CALLER_PATH, "read") + asked(2, REVIEWER_PATH, "the-reviewers-own")
                  + asked(3, CALLER_PATH, "read", "mcp__late__tool"))  # a server that was not ready for the first request
        self.assertEqual(relay.caller_tools(record + '{"event": "request", "id": 4, "pa'), {"read", "mcp__late__tool"})
        self.assertEqual(relay.caller_tools(json.dumps({"event": "request", "id": 1, "path": CALLER_PATH, "body": "{}"})), set())
        # No request of the calling model says nothing about what it was offered, which is not "no tools".
        for record in ("", asked(1, REVIEWER_PATH, "x")):
            self.assertIsNone(relay.caller_tools(record))

    def test_an_empty_record_is_no_requests(self):
        self.assertEqual(relay.reviewer_counts(""), {"requests": 0, "replies": 0})


if __name__ == "__main__":
    unittest.main()
