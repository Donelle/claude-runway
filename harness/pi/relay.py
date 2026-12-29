"""A recording relay to LM Studio, run inside a session's container: `relay.py SETTINGS.json COMMAND...`.

Pi and the reviewer are pointed at it instead of at LM Studio. It forwards each request and appends a line to the record
for the request, and another for its reply (or for why none came), at the moment each happens. So what was sent and
answered is known even for a session that was killed, whose reviewer never saved a result.

Pi's URL on the relay starts its path with `CALLER_PREFIX`, which the relay takes off before forwarding. The record keeps
it, so a line says whose call it is: the reviewer and the calling model can use the same endpoint of LM Studio.

It also stops a reply that goes in circles, when SETTINGS.json has a `stuckCheck`. It is the one place that sees a reply
while it is written: the reviewer asks for a whole one and learns nothing until the model has finished. So the relay asks
LM Studio for the reply piece by piece, counts the lines it has already seen (`RepeatedLines`), and hangs up when they
are too many. The caller still gets one whole reply, holding what was written and saying why it ends there. A caller that
asked for pieces itself (the calling model) has its stream ended early.

SETTINGS.json holds `upstream` (LM Studio's URL as the container sees it), `port`, `record` and optionally `stuckCheck`
(`everyChars` and `repeatedShare`). It is a file, not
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

# The `stats.stop_reason` of a reply the relay stopped, which the reviewer reads; `stats.stop_detail` says why.
STUCK_STOP_REASON = "stoppedByStuckCheck"
# How a reply is judged. A line shorter than this once stripped (a brace, a bullet) says nothing about going in circles;
# fewer lines than this in one look are too few to take a share of; and one bad look alone does not stop a reply.
_SHORTEST_LINE, _FEWEST_LINES, _LOOKS_IN_A_ROW = 15, 5, 2
_SHORTEST_TIMED_SECONDS = 0.1
# What LM Studio calls the ways a reply ends by itself.
_STOP_REASONS = {"stop": "eosFound", "tool_calls": "toolCalls"}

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
    container was killed while it was written) is skipped."""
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
    return [(request, answers.get(number)) for number, request in asked.items()]


def reviewer_counts(record: str) -> dict:
    """`{"requests": n, "replies": n}` of the reviewer in a record's text."""
    calls = reviewer_calls(record)
    replies = sum(1 for _request, answer in calls
                  if answer is not None and answer["event"] == REPLY and answer.get("status") == 200)
    return {"requests": len(calls), "replies": replies}


class RepeatedLines:
    """Watches one reply's text for going in circles. The text is only collected until there are `every_chars` more of it;
    then the lines that ended in that block are looked at, for the share the reply had already written. `repeated_share` or
    more, two blocks running, is a reply to stop. It depends on nothing but lines being equal, so it reads any language."""

    def __init__(self, every_chars: int, repeated_share: float) -> None:
        self.every, self.share = every_chars, repeated_share
        self._waiting: list = []  # pieces not yet looked at
        self._length = 0  # how many characters they hold
        self._looked = 0  # characters looked at
        self._unfinished = ""  # a line the last block broke off in
        self._seen: set = set()
        self._bad = 0

    def feed(self, piece: str) -> Optional[str]:
        """Takes the next piece and returns why the reply is to be stopped, or None to go on."""
        self._waiting.append(piece)
        self._length += len(piece)
        if self._length < self.every:
            return None
        text = "".join(self._waiting)
        while len(text) >= self.every:
            block, text = text[:self.every], text[self.every:]
            if why := self._look(block):
                return why
        self._waiting, self._length = [text], len(text)
        return None

    def _look(self, block: str) -> Optional[str]:
        self._looked += len(block)
        lines = (self._unfinished + block).splitlines(keepends=True)
        self._unfinished = lines.pop() if lines and lines[-1] == lines[-1].splitlines()[0] else ""
        repeats = []
        for line in lines:
            key = line.strip()
            if len(key) >= _SHORTEST_LINE:
                repeats.append(key in self._seen)
                self._seen.add(key)
        share = sum(repeats) / len(repeats) if len(repeats) >= _FEWEST_LINES else 0.0
        self._bad = self._bad + 1 if share >= self.share else 0
        if self._bad < _LOOKS_IN_A_ROW:
            return None
        return f"{share:.0%} of its latest lines had already been written, after {self._looked} characters"


class _Pieces:
    """What the events of a streamed reply add up to."""

    def __init__(self) -> None:
        self.head: dict = {}
        self.joined: dict = {}  # each text field of the message (the answer, the thinking), in the pieces it came in
        self.calls: dict = {}
        self.usage: Optional[dict] = None
        self.finish: Optional[str] = None
        self.error: Optional[str] = None
        self.done = False
        self.started = False  # the model has written something, a tool call included

    def take(self, line: bytes) -> str:
        """Adds one line of the stream and returns the text of the message it carried (tool calls aside)."""
        text = line.decode("utf-8", "replace").strip()
        if not text.startswith("data:"):
            return ""
        data = text[len("data:"):].strip()
        if data == "[DONE]":
            self.done = True
            return ""
        try:
            event = json.loads(data)
            if "error" in event:  # sent after a 200: the request was refused or dropped
                error = event["error"]
                self.error = str(error.get("message") if isinstance(error, dict) else error)
                return ""
            for key in ("id", "created", "model", "system_fingerprint"):
                if key in event:
                    self.head.setdefault(key, event[key])
            self.usage = event.get("usage") or self.usage
            found: list = []
            for choice in (event.get("choices") or [])[:1]:
                self.finish = choice.get("finish_reason") or self.finish
                delta = choice.get("delta") or {}
                self.started = self.started or bool(delta.get("tool_calls"))
                for key, value in delta.items():
                    if key not in ("role", "tool_calls") and isinstance(value, str) and value:
                        self.started = True
                        self.joined.setdefault(key, []).append(value)
                        found.append(value)
                for part in delta.get("tool_calls") or []:
                    call = self.calls.setdefault(part.get("index") or 0, {"id": None, "name": None, "arguments": []})
                    function = part.get("function") or {}
                    call["id"] = call["id"] or part.get("id")
                    call["name"] = call["name"] or function.get("name")
                    call["arguments"].append(function.get("arguments") or "")
            return "".join(found)
        except (ValueError, KeyError, TypeError, AttributeError):
            return ""  # not an event this reads; the caller of a passed-on stream still gets it

    def reply(self, stats: dict, stopped: str) -> dict:
        """The whole reply, in the shape LM Studio gives one that was not streamed. A stopped one holds no tool call, since
        the last may be half written, and ends "length", as any reply cut short does."""
        message: dict = {"role": "assistant", "content": ""}
        message.update({key: "".join(pieces) for key, pieces in self.joined.items()})
        if self.calls and not stopped:
            message["tool_calls"] = [
                {"id": call["id"], "type": "function",
                 "function": {"name": call["name"], "arguments": "".join(call["arguments"])}}
                for _index, call in sorted(self.calls.items())
            ]
        choice = {"index": 0, "message": message, "logprobs": None, "finish_reason": "length" if stopped else self.finish}
        return {**self.head, "object": "chat.completion", "choices": [choice], "usage": self.usage, "stats": stats}


def _stats(pieces: _Pieces, asked: dict, stopped: str, sent: float, first: Optional[float], ended: float) -> dict:
    """What LM Studio's `stats` would have held: a streamed reply carries none, so the times are measured here."""
    stats: dict = {}
    written = (pieces.usage or {}).get("completion_tokens")
    if first is not None:
        stats["time_to_first_token"] = first - sent
        stats["generation_time"] = ended - first
        # Pieces that arrived closer together than this (a reply of a token or two) say nothing about the speed.
        if isinstance(written, int) and ended - first >= _SHORTEST_TIMED_SECONDS:
            stats["tokens_per_second"] = written / (ended - first)
    if stopped:
        stats["stop_reason"], stats["stop_detail"] = STUCK_STOP_REASON, stopped
    elif pieces.finish == "length":
        limit = asked.get("max_tokens")
        limited = limit is not None and isinstance(written, int) and written >= limit
        stats["stop_reason"] = "maxPredictedTokensReached" if limited else "contextLengthReached"
    elif pieces.finish:
        stats["stop_reason"] = _STOP_REASONS.get(pieces.finish, pieces.finish)
    return stats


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
        asked = self._watched(body)
        collect = asked is not None and asked.get("stream") is not True
        if collect:  # the reply is asked for in pieces, and handed to the caller whole
            body = json.dumps({**asked, "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8")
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
            if collect:  # the body is not the caller's any more, so its length is not either
                headers = {key: value for key, value in headers.items() if key.lower() != "content-length"}
            if upstream.username is not None:
                # A header name's case does not matter to the server, so the caller's is dropped however it is spelled.
                headers = {key: value for key, value in headers.items() if key.lower() != "authorization"}
                pair = f"{urllib.parse.unquote(upstream.username)}:{urllib.parse.unquote(upstream.password or '')}"
                headers["Authorization"] = "Basic " + base64.b64encode(pair.encode("utf-8")).decode("ascii")
            path = self.path.removeprefix(CALLER_PREFIX) if self.path.startswith(CALLER_PREFIX + "/") else self.path
            sent = time.monotonic()
            connection.request(self.command, path, body or None, headers)
            sock = connection.sock
            threading.Thread(target=watch, args=(sock,), daemon=True).start()
            reply = connection.getresponse()
            status, chunked = reply.status, reply.chunked
            events = status == 200 and (reply.getheader("Content-Type") or "").startswith("text/event-stream")
            if asked is not None and events:
                if collect:
                    self._collect(number, reply, sock, asked, sent, done, gave_up)
                else:
                    self._pass_on_watched(number, reply, sock, done)
                return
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

    def _watched(self, body: bytes) -> Optional[dict]:
        """The request's body when its reply is one to watch: a chat completion, with a `stuckCheck`. Not one that asks for
        token probabilities (a classifier's three tokens), which a reply put together from pieces would not hold."""
        if self.server.check is None or self.command != "POST" or not urllib.parse.urlsplit(self.path).path.endswith(
                "/chat/completions"):
            return None
        try:
            asked = json.loads(body)
        except ValueError:
            return None
        return asked if isinstance(asked, dict) and not asked.get("logprobs") else None

    def _collect(self, number: int, reply: http.client.HTTPResponse, sock: socket.socket, asked: dict, sent: float,
                 done: threading.Event, gave_up: threading.Event) -> None:
        """Reads a reply asked for in pieces and gives the caller one whole one."""
        pieces, looks = _Pieces(), RepeatedLines(*self.server.check)
        first: Optional[float] = None
        stopped = ""
        try:
            while not stopped and pieces.error is None and (line := reply.readline()):
                text = pieces.take(line)
                if first is None and pieces.started:
                    first = time.monotonic()
                if text:
                    stopped = looks.feed(text) or ""
        except (OSError, http.client.HTTPException):
            pass  # a stream that broke off has no end, which is told below
        done.set()  # our own hang-up is not the caller's
        if stopped:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)  # what ends the generation
        status = 400 if pieces.error is not None else 200
        whole = pieces.error is not None or bool(stopped) or pieces.done or pieces.finish is not None
        answer: dict = {"error": pieces.error} if pieces.error is not None else pieces.reply(
            _stats(pieces, asked, stopped, sent, first, time.monotonic()), stopped)
        data = json.dumps(answer).encode("utf-8")
        if gave_up.is_set() or not whole:
            self._finish(number, 200, [data], gave_up.is_set(), None)
            if not gave_up.is_set():
                with contextlib.suppress(OSError):
                    self.send_error(502, "LM Studio's reply broke off before its end")
            return
        self._finish(number, status, [data], False, None, whole=True, stopped=stopped)
        with contextlib.suppress(OSError):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

    def _pass_on_watched(self, number: int, reply: http.client.HTTPResponse, sock: socket.socket,
                         done: threading.Event) -> None:
        """Passes a stream on line by line, and ends it early when its reply goes in circles. Raises what `_forward` expects
        of a stream that breaks or a caller that has gone."""
        pieces, looks = _Pieces(), RepeatedLines(*self.server.check)
        parts: list = []
        stopped = ""

        def give(data: bytes) -> None:
            parts.append(data)
            self._send(b"%x\r\n%s\r\n" % (len(data), data) if reply.chunked else data)

        try:
            self._send_head(reply)
            while not stopped and (line := reply.readline()):
                give(line)
                text = pieces.take(line)
                stopped = (looks.feed(text) or "") if text else ""
            if stopped:
                done.set()
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                last = {**pieces.head, "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
                give(f"\ndata: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            elif not pieces.done:
                raise http.client.IncompleteRead(b"")
            self._finish(number, reply.status, parts, False, None, whole=True, stopped=stopped)
            if reply.chunked:
                with contextlib.suppress(_CallerGone):
                    self._send(b"0\r\n\r\n")
        except _CallerGone as exc:
            self._finish(number, reply.status, parts, True, exc.__cause__)
        except (OSError, http.client.HTTPException) as exc:
            self._finish(number, reply.status, parts, False, exc)

    def _finish(self, number: int, status: Optional[int], parts: list, gave_up: bool, error: Optional[BaseException],
                *, whole: bool = False, stopped: str = "") -> None:
        body = b"".join(parts).decode("utf-8", "replace")
        if whole:
            why = {"stopped": stopped} if stopped else {}
            self.server.record.add(event=REPLY, id=number, status=status, body=body, **why)
        else:
            self.server.record.add(event=NO_REPLY, id=number, status=status, body=body, caller_gave_up=gave_up,
                                   error=None if error is None else type(error).__name__)

    do_GET = do_POST = _forward


class Relay(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, upstream: str, record: str, port: int = DEFAULT_PORT, check: Optional[tuple] = None) -> None:
        self.check = check  # (every_chars, repeated_share) of a `stuckCheck`, or None to watch nothing
        self.upstream = urllib.parse.urlsplit(upstream)
        self.record = _Record(record)
        self.numbers = itertools.count(1)
        super().__init__((HOST, port), _Handler)


def main(argv: list) -> None:
    if len(argv) < 2:
        raise SystemExit("usage: relay.py SETTINGS.json COMMAND...")
    with open(argv[0], encoding="utf-8") as handle:
        settings = json.load(handle)
    check = settings.get("stuckCheck")
    server = Relay(settings["upstream"], settings["record"], settings["port"],
                   None if check is None else (check["everyChars"], check["repeatedShare"]))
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
