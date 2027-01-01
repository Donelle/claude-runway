"""A recording relay to LM Studio, run inside a Pi session's container: `relay.py SETTINGS.json COMMAND...`.

Pi and the reviewer are pointed at it instead of at LM Studio. It forwards each request and appends a line to the record
for the request, and another for its reply (or for why none came), at the moment each happens. So what was sent and
answered is known even for a session that was killed, whose reviewer never saved a result.

Pi's URL on the relay starts its path with `CALLER_PREFIX`, which the relay takes off before forwarding. The record keeps
it, so a line says whose call it is: the reviewer and the calling model can use the same endpoint of LM Studio.

It also stops a reply that goes in circles, always: SETTINGS.json's optional `stuckCheck` changes the settings, and a key it
leaves out has its default (`DEFAULT_CHECK`). It is the one place that sees a reply
while it is written: the reviewer asks for a whole one and learns nothing until the model has finished. So the relay asks
LM Studio for the reply piece by piece, counts the lines it has already seen (`RepeatedLines`), and hangs up when they
are too many. It then jolts the model, up to `maxRetry` times: it asks again, with what the model had written before it
first repeated a line and a note (`JOLT_NOTE`) telling it to move on, and with `repeatPenalty` as its `repeat_penalty`. The caller gets the reply of the last
attempt, so its work goes on. When every attempt goes in circles, or LM Studio will not take one, the caller gets what was
written, saying why it ends there. A caller that asked for pieces itself (the calling model) gets the attempts in one
stream.

SETTINGS.json holds `upstream` (LM Studio's URL as the container sees it), `port`, `record` and optionally `stuckCheck`
(`everyChars`, `repeatedShare`, `maxRetry` and `repeatPenalty`, each optional). It is a file, not
arguments, because the URL can carry a user name and password. The relay listens, then forks: the child serves, in its
own process, and the parent becomes COMMAND, so the port is open before the command can use it.

A record it cannot write does not stop the forwarding: it says `RECORD_FAILED` on stderr, and `pi_session_lib` then
takes the record as incomplete.

Standard library only: it runs on the container image's Python. `pi_session_lib` copies it into each session
and imports it on the host for `relay_url` and for reading a record.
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
from typing import NamedTuple, Optional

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
# fewer lines than this in one look are too few to take a share of.
_SHORTEST_LINE, _FEWEST_LINES = 15, 5
_SHORTEST_TIMED_SECONDS = 0.1
# What LM Studio calls the ways a reply ends by itself.
_STOP_REASONS = {"stop": "eosFound", "tool_calls": "toolCalls"}
# What a model that is asked again is told.
# What a key of SETTINGS.json's `stuckCheck` is when it leaves the key out: the check is always on. These are the values of
# `StuckCheck` in `libs/codebase_reviewer_config_lib.py`, which this standard-library-only file cannot import; a test keeps
# the two the same.
DEFAULT_CHECK = {"everyChars": 7500, "repeatedShare": 0.5, "maxRetry": 1, "repeatPenalty": 1.05}

JOLT_NOTE = ("You have started repeating yourself. Do not go over it again: "
             "make your next tool call or give your answer now.")

# `retry` is the record's line for a reply that was stopped and asked for again.
REQUEST, REPLY, NO_REPLY, RETRY = "request", "reply", "no reply", "retry"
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


def caller_tools(record: str) -> Optional[set]:
    """The names of the tools the calling model was offered, over all its requests in a record's text: a server that starts late
    has its tools in the later ones only. None when the record holds no request of its."""
    names: Optional[set] = None
    for line in record.splitlines():
        try:
            entry = json.loads(line)
            path = urllib.parse.urlsplit(entry["path"]).path if entry["event"] == REQUEST else ""
            if not (path.startswith(CALLER_PREFIX + "/") and path.endswith("/chat/completions")):
                continue
            offered = {tool["function"]["name"] for tool in json.loads(entry["body"]).get("tools") or []}
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        names = (names or set()) | offered
    return names


def reviewer_counts(record: str) -> dict:
    """`{"requests": n, "replies": n}` of the reviewer in a record's text."""
    calls = reviewer_calls(record)
    replies = sum(1 for _request, answer in calls
                  if answer is not None and answer["event"] == REPLY and answer.get("status") == 200)
    return {"requests": len(calls), "replies": replies}


class Check(NamedTuple):
    """A `stuckCheck`: when a reply is stopped, and how often its model is then asked again."""

    every_chars: int
    repeated_share: float
    max_retry: int = 0
    repeat_penalty: Optional[float] = None  # None to leave the request's own


class RepeatedLines:
    """Watches one reply's text for going in circles. The text is only collected until there are `every_chars` more of it;
    then the lines that ended in that block are looked at, for the share the reply had already written. The first block with
    `repeated_share` or more stops the reply. It depends on nothing but lines being equal, so it reads any language."""

    def __init__(self, every_chars: int, repeated_share: float) -> None:
        self.every, self.share = every_chars, repeated_share
        self._waiting: list = []  # pieces not yet looked at
        self._length = 0  # how many characters they hold
        self._looked = 0  # characters looked at
        self._unfinished = ""  # a line the last block broke off in
        self._seen: set = set()
        self._passed: list = []  # the blocks looked at
        # What was written before the first line it had written before, however early that was: None until there is one.
        # A stopped reply's model is handed this back, so it is not handed the start of its own loop.
        self.kept: Optional[str] = None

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
        begun = self._unfinished
        lines = (begun + block).splitlines(keepends=True)
        self._unfinished = lines.pop() if lines and lines[-1] == lines[-1].splitlines()[0] else ""
        repeats = []
        for at, line in enumerate(lines):
            key = line.strip()
            if len(key) >= _SHORTEST_LINE:
                repeats.append(key in self._seen)
                if self.kept is None and repeats[-1]:
                    passed = "".join(self._passed)
                    self.kept = passed[:len(passed) - len(begun)] + "".join(lines[:at])
                self._seen.add(key)
        self._passed.append(block)
        share = sum(repeats) / len(repeats) if len(repeats) >= _FEWEST_LINES else 0.0
        if share < self.share:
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


class _Asked(NamedTuple):
    """One time LM Studio was asked: its reply, the socket it comes on, what tells the watcher of the caller to stop, and
    when the request was sent."""

    reply: http.client.HTTPResponse
    sock: socket.socket
    done: threading.Event
    sent: float

    def is_events(self) -> bool:
        return self.reply.status == 200 and (self.reply.getheader("Content-Type") or "").startswith("text/event-stream")

    def hang_up(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)


class _Handler(BaseHTTPRequestHandler):
    server: "Relay"  # pyright: ignore[reportIncompatibleVariableOverride]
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

    def _send_head(self, reply: http.client.HTTPResponse, *, chunked: bool = False) -> None:
        """Sends LM Studio's head. `chunked` sends the relay's own chunk framing in place of a stated length, for a reply
        that is not LM Studio's alone: what a retry adds would not fit the length of the first reply."""
        try:
            self.send_response(reply.status)
            for key, value in reply.getheaders():
                if key.lower() in _ONE_CONNECTION or key.lower() in ("server", "date"):
                    continue
                if not (chunked and key.lower() == "content-length"):
                    self.send_header(key, value)
            if reply.chunked or chunked:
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
        if asked is not None and collect:  # the reply is asked for in pieces, and handed to the caller whole
            body = json.dumps({**asked, "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8")
        upstream = self.server.upstream
        connect = http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
        gave_up = threading.Event()
        opened: list = []  # (connection, done) of each time LM Studio was asked
        parts: list = []
        status: Optional[int] = None

        def watch(sock: socket.socket, done: threading.Event) -> None:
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

        def ask(data: bytes) -> _Asked:
            """Sends `data` to LM Studio as the caller's request, and watches the caller while it is answered."""
            # No timeout of its own: the caller has one, and when it gives up the watcher hangs up here too.
            connection, done = connect(upstream.hostname or "", upstream.port), threading.Event()
            opened.append((connection, done))
            sent = time.monotonic()
            connection.request(self.command, path, data or None, headers)
            sock = connection.sock
            threading.Thread(target=watch, args=(sock, done), daemon=True).start()
            return _Asked(connection.getresponse(), sock, done, sent)

        try:
            # The body's length is left to `http.client`: it is not the caller's once the reply is asked for in pieces.
            headers = {key: value for key, value in self.headers.items()
                       if key.lower() not in _ONE_CONNECTION and key.lower() != "content-length"}
            headers["Accept-Encoding"] = "identity"  # a compressed reply could not be read in the record
            if upstream.username is not None:
                # A header name's case does not matter to the server, so the caller's is dropped however it is spelled.
                headers = {key: value for key, value in headers.items() if key.lower() != "authorization"}
                pair = f"{urllib.parse.unquote(upstream.username)}:{urllib.parse.unquote(upstream.password or '')}"
                headers["Authorization"] = "Basic " + base64.b64encode(pair.encode("utf-8")).decode("ascii")
            path = self.path.removeprefix(CALLER_PREFIX) if self.path.startswith(CALLER_PREFIX + "/") else self.path
            first_ask = ask(body)
            reply = first_ask.reply
            status, chunked = reply.status, reply.chunked
            if asked is not None and first_ask.is_events():
                if collect:
                    self._collect(number, first_ask, asked, gave_up, ask)
                else:
                    self._pass_on_watched(number, first_ask, asked, gave_up, ask)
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
            for connection, done in opened:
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

    def _check(self) -> Check:
        """The check, for a reply that is being watched, which is never done without one (`_watched`)."""
        assert self.server.check is not None
        return self.server.check

    def _read(self, asked: _Asked) -> "tuple[_Pieces, RepeatedLines, str, Optional[float], float]":
        """Reads a streamed reply to its end, or to where it goes in circles, and hangs up there. Returns what it added up
        to, the watcher of its lines, why it was stopped ("" when it was not), when its first piece came and when it ended."""
        check = self._check()
        pieces, looks = _Pieces(), RepeatedLines(check.every_chars, check.repeated_share)
        first: Optional[float] = None
        stopped = ""
        try:
            while not stopped and pieces.error is None and (line := asked.reply.readline()):
                text = pieces.take(line)
                if first is None and pieces.started:
                    first = time.monotonic()
                if text:
                    stopped = looks.feed(text) or ""
        except (OSError, http.client.HTTPException):
            pass  # a stream that broke off has no end, which the caller of this tells
        asked.done.set()  # our own hang-up is not the caller's
        if stopped:
            asked.hang_up()  # what ends the generation
        return pieces, looks, stopped, first, time.monotonic()

    def _jolt(self, number: int, attempt: int, request: dict, messages: list, kept: Optional[str], why: str,
              written: str) -> dict:
        """Records that a reply was stopped, and returns the request that asks for it again: the caller's, with the messages
        so far, what the model had written before its first repeated line, and the note, and with the check's repeat penalty."""
        added = [{"role": "assistant", "content": kept}, {"role": "user", "content": JOLT_NOTE}]
        messages.extend(added)
        penalty = self._check().repeat_penalty
        changed = {} if penalty is None else {"repeat_penalty": penalty}
        self.server.record.add(event=RETRY, id=number, attempt=attempt, why=why, body=written, added=added, **changed)
        return {**request, "messages": messages, **changed}

    def _collect(self, number: int, asked: _Asked, request: dict, gave_up: threading.Event, ask) -> None:
        """Reads a reply asked for in pieces, asks again while it goes in circles, and gives the caller one whole one."""
        pieces, looks, stopped, first, ended = self._read(asked)
        messages = list(request["messages"]) if isinstance(request.get("messages"), list) else None
        attempts, given_up_on = 0, ""
        while stopped and messages is not None and attempts < self._check().max_retry and not gave_up.is_set():
            attempts += 1
            written = json.dumps(pieces.reply(_stats(pieces, request, stopped, asked.sent, first, ended), stopped))
            again = self._jolt(number, attempts, request, messages, looks.kept, stopped, written)
            try:
                retried = ask(json.dumps({**again, "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8"))
                if not retried.is_events():
                    given_up_on = f"LM Studio answered {retried.reply.status} when it was asked again"
                    break
                new = self._read(retried)
            except (OSError, http.client.HTTPException) as exc:
                given_up_on = f"it could not be asked again ({type(exc).__name__})"
                break
            finished = new[2] or new[0].done or new[0].finish is not None
            if not gave_up.is_set() and (new[0].error is not None or not finished):
                given_up_on = new[0].error or "its second reply broke off"
                break
            asked, (pieces, looks, stopped, first, ended) = retried, new
        if stopped and attempts:
            stopped += f"; {given_up_on}" if given_up_on else f", on attempt {attempts + 1}"
        status = 400 if pieces.error is not None else 200
        whole = pieces.error is not None or bool(stopped) or pieces.done or pieces.finish is not None
        answer: dict = {"error": pieces.error} if pieces.error is not None else pieces.reply(
            _stats(pieces, request, stopped, asked.sent, first, ended), stopped)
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

    def _pass_on_watched(self, number: int, asked: _Asked, request: dict, gave_up: threading.Event, ask) -> None:
        """Passes a stream on line by line. A reply that goes in circles is hung up on and asked for again, and the new one
        follows in the same stream; with no attempt left, or a new one that fails, the stream is ended early. Raises what
        `_forward` expects of a first stream that breaks or a caller that has gone."""
        reply = asked.reply
        check = self._check()
        parts: list = []
        messages = list(request["messages"]) if isinstance(request.get("messages"), list) else None
        attempts, given_up_on = 0, ""
        why = ""  # why the attempt before this one was stopped
        head: dict = {}  # the stream's id and model, for the event that ends it early

        def give(data: bytes) -> None:
            parts.append(data)
            self._send(b"%x\r\n%s\r\n" % (len(data), data))  # always chunked: see `_send_head`

        try:
            self._send_head(reply, chunked=True)
            while True:
                pieces, looks = _Pieces(), RepeatedLines(check.every_chars, check.repeated_share)
                stopped = ""
                try:
                    while not stopped and (line := asked.reply.readline()):
                        # From a later attempt neither an error nor half a line is passed on, and no event name, which
                        # would only be an error's: what the caller has can still be ended as a stopped reply. Half a
                        # line is not read either, so that it does not count as the end of the reply.
                        if attempts and not line.endswith(b"\n"):
                            break
                        text = pieces.take(line)
                        if attempts:
                            if pieces.error is not None:
                                break
                            if line.startswith(b"event:"):
                                continue
                        give(line)
                        stopped = (looks.feed(text) or "") if text else ""
                except (OSError, http.client.HTTPException):
                    if not attempts:
                        raise
                head = {**pieces.head, **head}
                if not stopped:
                    ended = pieces.done or pieces.finish is not None
                    if attempts and not gave_up.is_set() and (pieces.error is not None or not ended):
                        stopped, given_up_on = why, pieces.error or "its second reply broke off"
                    elif not ended and pieces.error is None:
                        raise http.client.IncompleteRead(b"")
                    break
                asked.done.set()
                asked.hang_up()
                if gave_up.is_set():
                    raise http.client.IncompleteRead(b"")
                # A tool call already passed on could not be taken back, and the next one would be added to it.
                if messages is None or pieces.calls or attempts >= check.max_retry:
                    break
                attempts += 1
                why = stopped
                written = json.dumps(pieces.reply({}, stopped))
                again = self._jolt(number, attempts, request, messages, looks.kept, stopped, written)
                try:
                    retried = ask(json.dumps(again).encode("utf-8"))
                except (OSError, http.client.HTTPException) as exc:
                    given_up_on = f"it could not be asked again ({type(exc).__name__})"
                    break
                if not retried.is_events():
                    given_up_on = f"LM Studio answered {retried.reply.status} when it was asked again"
                    break
                asked = retried
                give(b"\n")  # ends the event the hang-up came after
            if stopped and gave_up.is_set():  # the caller left while the last attempt was waited for: no reply was given
                raise http.client.IncompleteRead(b"")
            if stopped:
                if attempts:
                    stopped += f"; {given_up_on}" if given_up_on else f", on attempt {attempts + 1}"
                last = {**head, "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
                give(f"\ndata: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self._finish(number, reply.status, parts, False, None, whole=True, stopped=stopped)
            with contextlib.suppress(_CallerGone):
                self._send(b"0\r\n\r\n")
        except _CallerGone as exc:
            self._finish(number, reply.status, parts, True, exc.__cause__)
        except (OSError, http.client.HTTPException) as exc:
            self._finish(number, reply.status, parts, gave_up.is_set(), exc)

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
        self.check = None if check is None else Check(*check)  # None to watch nothing: only for a caller that builds a Relay itself, `main` always watches
        self.upstream = urllib.parse.urlsplit(upstream)
        self.record = _Record(record)
        self.numbers = itertools.count(1)
        super().__init__((HOST, port), _Handler)


def check_from(settings: dict) -> tuple:
    """The check of SETTINGS.json: always on, with the default for each key its `stuckCheck` leaves out or has none at all."""
    check = {**DEFAULT_CHECK, **(settings.get("stuckCheck") or {})}
    return check["everyChars"], check["repeatedShare"], check["maxRetry"], check["repeatPenalty"]


def main(argv: list) -> None:
    if len(argv) < 2:
        raise SystemExit("usage: relay.py SETTINGS.json COMMAND...")
    with open(argv[0], encoding="utf-8") as handle:
        settings = json.load(handle)
    server = Relay(settings["upstream"], settings["record"], settings["port"], check_from(settings))
    command = argv[1:]
    if os.fork() == 0: # type: ignore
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
