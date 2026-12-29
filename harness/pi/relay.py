"""A recording relay to LM Studio, run inside a session's container: `relay.py SETTINGS.json COMMAND...`.

Pi and the reviewer are pointed at it instead of at LM Studio. It forwards each request and appends a line to the record
for the request, and another for its reply (or for why none came), at the moment each happens. So what was sent and
answered is known even for a session that was killed, whose reviewer never saved a result.

Pi's URL on the relay starts its path with `CALLER_PREFIX`, which the relay takes off before forwarding. The record keeps
it, so a line says whose call it is: the reviewer and the calling model can use the same endpoint of LM Studio.

SETTINGS.json holds `upstream` (LM Studio's URL as the container sees it), `port` and `record`. It is a file, not
arguments, because the URL can carry a user name and password. The relay listens, then forks: the child serves, in its
own process, and the parent becomes COMMAND, so the port is open before the command can use it.

A record it cannot write does not stop the forwarding: it says `RECORD_FAILED` on stderr, and the driver then takes the
record as incomplete.

Standard library only: it runs on the container image's Python. The harness imports it on the host for `relay_url`,
`reviewer_calls` and `reviewer_counts`.
"""

import base64
import contextlib
import http.client
import itertools
import json
import os
import select
import socket
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

HOST = "127.0.0.1"
# The port inside the container, which has its own network, so nothing else can hold it.
DEFAULT_PORT = 8765
# The start of the calling model's path on the relay; the reviewer's requests have their path as LM Studio has it.
CALLER_PREFIX = "/caller"
# Headers that belong to one connection, so they are not passed on.
_ONE_CONNECTION = frozenset({"connection", "keep-alive", "transfer-encoding", "host", "accept-encoding"})
_WATCH_SECONDS = 0.2

REQUEST, REPLY, NO_REPLY = "request", "reply", "no reply"
RECORD_FAILED = "relay: the record could not be written"


def relay_url(upstream: str, port: int = DEFAULT_PORT, *, caller: bool = False) -> str:
    """The URL a client in the container uses in place of `upstream`: the same path, on the relay. `caller` is for the
    calling model, whose requests are then told apart from the reviewer's."""
    parts = urllib.parse.urlsplit(upstream)
    path = CALLER_PREFIX + parts.path if caller else parts.path
    return urllib.parse.urlunsplit(parts._replace(scheme="http", netloc=f"{HOST}:{port}", path=path))


def reviewer_calls(record: str) -> list:
    """The reviewer's calls in a record's text, in the order they were made: `(request, answer)` of the record's lines,
    `answer` being its `reply` or `no reply` line, or None when the container was killed before one was written.

    A chat completion whose path does not start with `CALLER_PREFIX` is the reviewer's, on whichever of LM Studio's APIs
    it was made. A session runs one reviewer, so every reviewer call is that reviewer's. A line that is not whole (the
    container was killed while it was written) is skipped.

    A reviewer whose replies are watched (`stuckCheck`) streams all its requests, and the checks of them, which are not
    streamed, are then left out."""
    asked: dict = {}
    answers: dict = {}
    for line in record.splitlines():
        try:
            entry = json.loads(line)
            event, number = entry["event"], entry["id"]
            if event == REQUEST:
                path = urllib.parse.urlsplit(entry["path"]).path
                if not path.startswith(CALLER_PREFIX + "/") and path.endswith("/chat/completions"):
                    asked[number] = entry
            elif event in (REPLY, NO_REPLY):
                answers[number] = entry
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    streamed = {number for number, request in asked.items() if _streamed(request)}
    return [(request, answers.get(number)) for number, request in asked.items() if not streamed or number in streamed]


def _streamed(request: dict) -> bool:
    try:
        return json.loads(request["body"]).get("stream") is True
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def reviewer_counts(record: str) -> dict:
    """`{"requests": n, "replies": n}` of the reviewer in a record's text."""
    calls = reviewer_calls(record)
    replies = sum(1 for _request, answer in calls
                  if answer is not None and answer["event"] == REPLY and answer.get("status") == 200)
    return {"requests": len(calls), "replies": replies}


class _Record:
    def __init__(self, path: str) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.failed = False
        # Made at the start, so a session that sent nothing leaves an empty record and not a missing one.
        self._write("")

    def _write(self, text: str) -> None:
        try:
            with self.lock, open(self.path, "a", encoding="utf-8") as handle:
                handle.write(text)
        except OSError as exc:
            if not self.failed:  # once: a full disk would otherwise say it for every line
                self.failed = True
                print(f"{RECORD_FAILED} ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)

    def add(self, **entry) -> None:
        self._write(json.dumps({"at": round(time.time(), 3), **entry}) + "\n")


class _CallerGone(Exception):
    """Writing to the caller failed: it has hung up."""


class _Handler(BaseHTTPRequestHandler):
    server: "Relay"
    # 1.1, so that a chunked reply can be passed on chunked: a caller then sees one that LM Studio broke off as broken.
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args) -> None:
        pass  # the record is the log, and this would go to the session's stderr

    def _send(self, data: bytes) -> None:
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except OSError as exc:
            raise _CallerGone from exc

    def _send_head(self, reply: http.client.HTTPResponse) -> None:
        try:
            self.send_response(reply.status)
            for key, value in reply.getheaders():
                if key.lower() not in _ONE_CONNECTION and key.lower() not in ("server", "date"):
                    self.send_header(key, value)
            if reply.chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
        except OSError as exc:
            raise _CallerGone from exc

    def _forward(self) -> None:
        self.close_connection = True
        number = next(self.server.numbers)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.record.add(event=REQUEST, id=number, method=self.command, path=self.path,
                               body=body.decode("utf-8", "replace"))
        upstream = self.server.upstream
        connect = http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
        # No timeout of its own: the caller has one, and when it gives up the watcher below hangs up here too.
        connection = connect(upstream.hostname or "", upstream.port)
        done, gave_up = threading.Event(), threading.Event()
        parts: list = []
        status: Optional[int] = None

        def watch(sock: socket.socket) -> None:
            """Hangs up on LM Studio when the caller hangs up, so it stops generating as it would with no relay."""
            try:
                while not done.is_set():
                    if select.select([self.connection], [], [], _WATCH_SECONDS)[0]:
                        if not self.connection.recv(1, socket.MSG_PEEK):
                            gave_up.set()
                            sock.shutdown(socket.SHUT_RDWR)
                        return
            except (OSError, ValueError):
                return  # the connection closed under the watcher: the request is over

        try:
            headers = {key: value for key, value in self.headers.items() if key.lower() not in _ONE_CONNECTION}
            headers["Accept-Encoding"] = "identity"  # a compressed reply could not be read in the record
            if upstream.username is not None:
                # A header name's case does not matter to the server, so the caller's is dropped however it is spelled.
                headers = {key: value for key, value in headers.items() if key.lower() != "authorization"}
                pair = f"{urllib.parse.unquote(upstream.username)}:{urllib.parse.unquote(upstream.password or '')}"
                headers["Authorization"] = "Basic " + base64.b64encode(pair.encode("utf-8")).decode("ascii")
            path = self.path.removeprefix(CALLER_PREFIX) if self.path.startswith(CALLER_PREFIX + "/") else self.path
            connection.request(self.command, path, body or None, headers)
            threading.Thread(target=watch, args=(connection.sock,), daemon=True).start()
            reply = connection.getresponse()
            status, chunked = reply.status, reply.chunked
            # Neither chunked nor of a stated length: only the close ends it, so a hang-up of our own would look the same.
            ends_at_close = not chunked and reply.length is None
            self._send_head(reply)
            while chunk := reply.read1(65536):  # as it arrives: a streamed reply must not be held back
                parts.append(chunk)
                self._send(b"%x\r\n%s\r\n" % (len(chunk), chunk) if chunked else chunk)
            if reply.length:  # a reply of a stated length that ended short raises nothing by itself
                raise http.client.IncompleteRead(b"", reply.length)
            if ends_at_close and gave_up.is_set():
                self._finish(number, status, parts, True, None)
                return
            # LM Studio's reply is whole, whatever the caller does from here on.
            self._finish(number, status, parts, False, None, whole=True)
            if chunked:
                with contextlib.suppress(_CallerGone):
                    self._send(b"0\r\n\r\n")
        except _CallerGone as exc:
            self._finish(number, status, parts, True, exc.__cause__)
        except (OSError, http.client.HTTPException) as exc:
            self._finish(number, status, parts, gave_up.is_set(), exc)
            # Once a head is sent, closing without the rest of the reply is what tells the caller it was cut off.
            if status is None and not gave_up.is_set():
                with contextlib.suppress(OSError):
                    self.send_error(502, f"the relay could not get a reply from LM Studio ({type(exc).__name__})")
        finally:
            done.set()
            connection.close()

    def _finish(self, number: int, status: Optional[int], parts: list, gave_up: bool, error: Optional[BaseException],
                *, whole: bool = False) -> None:
        body = b"".join(parts).decode("utf-8", "replace")
        if whole:
            self.server.record.add(event=REPLY, id=number, status=status, body=body)
        else:
            self.server.record.add(event=NO_REPLY, id=number, status=status, body=body, caller_gave_up=gave_up,
                                   error=None if error is None else type(error).__name__)

    do_GET = do_POST = _forward


class Relay(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, upstream: str, record: str, port: int = DEFAULT_PORT) -> None:
        self.upstream = urllib.parse.urlsplit(upstream)
        self.record = _Record(record)
        self.numbers = itertools.count(1)
        super().__init__((HOST, port), _Handler)


def main(argv: list) -> None:
    if len(argv) < 2:
        raise SystemExit("usage: relay.py SETTINGS.json COMMAND...")
    with open(argv[0], encoding="utf-8") as handle:
        settings = json.load(handle)
    server = Relay(settings["upstream"], settings["record"], settings["port"])
    command = argv[1:]
    if os.fork() == 0:
        # The command's standard output is the session's event stream, so nothing of the relay's may reach it.
        quiet = os.open(os.devnull, os.O_RDWR)
        os.dup2(quiet, 0)
        os.dup2(quiet, 1)
        server.serve_forever()
        os._exit(0)
    server.socket.close()
    os.execvp(command[0], command)


if __name__ == "__main__":
    main(sys.argv[1:])
