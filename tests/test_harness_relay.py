"""Tests for harness/pi/relay.py, the recording relay a harness session's container runs. A stub server on this machine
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

PI_DIR = Path(__file__).resolve().parents[1] / "harness" / "pi"
sys.path.insert(0, str(PI_DIR))

import relay  # noqa: E402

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
        self.send_response(body.get("status", 200))
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        for piece in body.get("pieces", ['{"ok": true}']):
            self.wfile.write(piece.encode("utf-8"))
            self.wfile.flush()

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
            done = subprocess.run([sys.executable, str(PI_DIR / "relay.py"), str(settings), sys.executable, "-c", command],
                                  capture_output=True, text=True, timeout=60, start_new_session=True)
            self.assertEqual((done.returncode, done.stdout), (3, '{"ok": true}\n'), done.stderr)
            self.assertEqual(relay.reviewer_counts(record.read_text(encoding="utf-8")), {"requests": 1, "replies": 1})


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

    def test_an_empty_record_is_no_requests(self):
        self.assertEqual(relay.reviewer_counts(""), {"requests": 0, "replies": 0})


class TheChecksOfAWatchedReply(unittest.TestCase):
    @staticmethod
    def record(*bodies) -> str:
        return "\n".join(json.dumps({"event": relay.REQUEST, "id": number, "path": "/api/v0/chat/completions",
                                     "body": json.dumps(body)}) for number, body in enumerate(bodies, start=1))

    def test_beside_streamed_requests_the_ones_not_streamed_are_not_the_reviewers(self):
        calls = relay.reviewer_calls(self.record({"stream": True, "model": "a"}, {"model": "checker"}))
        self.assertEqual([request["id"] for request, _answer in calls], [1])

    def test_with_nothing_streamed_every_request_is(self):
        self.assertEqual(len(relay.reviewer_calls(self.record({"model": "a"}, {"model": "a"}))), 2)


if __name__ == "__main__":
    unittest.main()
