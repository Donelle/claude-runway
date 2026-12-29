"""
Notices a reply that keeps going over the same ground while it is being written, and has it stopped.

A second model (the reviewers file's `stuckCheck`) reads what has been written so far every `intervalSeconds` and answers
with one number, from 0 (clearly making progress) to 1 (clearly stuck). Two answers in a row at or above the threshold stop
the reply (`openai_lib.complete`'s `watch`). Its system prompt and message are files.

A check never stops or fails a review on its own account: one that fails, or whose answer is not a single number, counts as
no answer. Those are counted, and `unanswered_note` says so, since a reply that was never checked looks like one that was.

Standard library only, apart from the sibling libs. The model call is passed in, so tests run with stubs.
"""

import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Optional, Sequence

import openai_lib
from codebase_reviewer_config_lib import StuckCheck, load_prompt
from credential_redaction_lib import display_safe
from reasoning_reviewer_lib import CHARS_PER_TOKEN_GUESS, REPLY_RESERVE_DIVISOR, output_limit_for

# How the message's slots are filled: the passage a check looks at most closely, how much of the reviewed request's system
# prompt says what the task is, and how many of its tool calls and results are listed, each cut to what names it.
RECENT_CHARS = 7500
TASK_CHARS = 4000
TOOL_ENTRIES = 40
TOOL_ENTRY_CHARS = 200

STOPS_IN_A_ROW = 2
# How much of an answer that is not a number is quoted back.
QUOTED_ANSWER_CHARS = 60

_NUMBER = re.compile(r"(0(\.\d+)?|1(\.0+)?|\.\d+)")
_THINKING = re.compile(r"(<think>.*?</think>|\[THINK\].*?\[/THINK\])", re.DOTALL)
_SLOT = re.compile(r"\{\{(\w+)\}\}")


def parse_score(reply: Optional[str]) -> Optional[float]:
    """The number a check answered, or None when its reply is anything but one number from 0 to 1. A thinking envelope the
    server left in the reply is not part of the answer."""
    if reply is None:
        return None
    found = _NUMBER.fullmatch(_THINKING.sub("", reply).strip())
    return float(found.group(0)) if found else None


def tool_records(history: Optional[Sequence[dict]]) -> str:
    """The tool calls and results of the conversation before the reply, the latest last."""
    entries = []
    for message in history or ():
        for call in message.get("tool_calls") or ():
            function = call.get("function") or {}
            entries.append(f"call: {function.get('name')} {str(function.get('arguments'))[:TOOL_ENTRY_CHARS]}")
        if message.get("role") == "tool":
            entries.append(f"result: {str(message.get('content') or '')[:TOOL_ENTRY_CHARS]}")
    return "\n".join(entries[-TOOL_ENTRIES:]) or "none recorded before this reply"


def build_message(template: str, task: str, written: str, records: str, room: int) -> str:
    """The message of one check: `template` with its slots filled, in at most about `room` characters.

    What was written is given as two passages, the earlier and the most recent, with nothing missing between them, so a cycle
    that crosses from one into the other can still be seen. When it does not all fit, the oldest is what is left out."""
    room = max(room - len(template), 0)
    recent = written[-min(RECENT_CHARS, room):] if room else ""
    room -= len(recent)
    records = records[-room:] if room else ""
    room -= len(records)
    task = task[: min(TASK_CHARS, room)]
    room -= len(task)
    before = written[: len(written) - len(recent)]
    earlier = before[-room:] if room else ""
    filled = {
        "task_or_unknown": task or "unknown",
        "previous_transcript_or_unknown": earlier or ("unknown" if before else "none: the reply began with the activity below"),
        "recent_transcript": recent,
        "tool_records_or_unknown": records or "unknown",
    }
    # One pass, so a slot name inside what was written is left as it is.
    return _SLOT.sub(lambda slot: filled.get(slot.group(1), slot.group(0)), template)


def _no_answer_reason(reply: Optional[str]) -> str:
    """Why a check whose request gave `reply` has no number. Reads this thread's failure reason."""
    if reply is None:
        kind, detail = openai_lib.take_failure()
        return f"the request failed ({kind or 'unknown'})" + (f": {detail}" if detail else "")
    return f"it answered {reply[:QUOTED_ANSWER_CHARS]!r}, which is not a number from 0 to 1"


class _Watch:
    """One reply being watched (`openai_lib.ReplyWatch`). A check runs on a worker thread while the reply goes on being read;
    its answer is taken up with the next piece."""

    def __init__(self, checker: "StuckChecker", system: str, history: Optional[Sequence[dict]]):
        self._checker = checker
        self._system = system
        self._history = list(history or ())
        self._pieces: list = []
        self._length = 0
        self._last = checker.clock()
        self._pending: Optional[Future] = None
        self._high: list = []

    def feed(self, piece: str) -> Optional[str]:
        check = self._checker.check
        self._pieces.append(piece)
        self._length += len(piece)
        if self._pending is not None and self._pending.done():
            score = self._pending.result()
            self._pending = None
            if score is not None and score >= check.threshold:
                self._high.append(score)
            else:
                self._high = []
            if len(self._high) >= STOPS_IN_A_ROW:
                answers = " and ".join(f"{value:.2f}" for value in self._high)
                return f"the stuck check answered {answers} after {self._length} characters"
        now = self._checker.clock()
        if self._pending is None and self._length >= check.min_chars and now - self._last >= check.interval_seconds:
            self._last = now
            self._pending = self._checker.submit(self._system, "".join(self._pieces), self._history)
        return None


class StuckChecker:
    """The stuck check of one run. `client` is what its requests go through and `context_tokens` the context its model has
    (`context_tokens_for`). Call `close` when the run is over."""

    def __init__(
        self,
        check: StuckCheck,
        client: object,
        context_tokens: int,
        *,
        complete: Optional[Callable[..., Optional[str]]] = None,
        workers: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.check = check
        self.clock = clock
        self._client = client
        self._context_tokens = context_tokens
        self._complete = complete or openai_lib.complete
        self._system = load_prompt(check.checker)
        with open(check.message_file, encoding="utf-8") as handle:
            self._template = handle.read()
        self._pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="stuck-check")
        # Checks run on the pool's threads, several at a time.
        self._lock = threading.Lock()
        self._made = 0
        self._unanswered = 0
        self._why = ""

    def watch(self, system: str, history: Optional[Sequence[dict]] = None) -> _Watch:
        """What watches the reply to one request with this system prompt and tool conversation."""
        return _Watch(self, system, history)

    def watching(self, complete: Callable[..., Optional[str]]) -> Callable[..., Optional[str]]:
        """`complete` with every reply watched."""

        def watched(client: object, model: str, system: str, content: str, **options: Any) -> Optional[str]:
            return complete(client, model, system, content, watch=self.watch(system, options.get("history")), **options)

        # What a stage records its request under: the times of watched requests are not pooled with those of unwatched ones.
        setattr(watched, "stuck_check", self.check)  # noqa: B010 -- Pyright refuses a plain assignment to a function
        return watched

    def submit(self, system: str, written: str, history: Sequence[dict]) -> Future:
        return self._pool.submit(self.score, system, written, history)

    def score(self, system: str, written: str, history: Sequence[dict]) -> Optional[float]:
        """One check of `written`: its number, or None for no answer. Never raises."""
        number, why = None, ""
        try:
            checker = self.check.checker
            reply_room = self._context_tokens // REPLY_RESERVE_DIVISOR
            room = (self._context_tokens - reply_room) * CHARS_PER_TOKEN_GUESS - len(self._system)
            message = build_message(self._template, system, written, tool_records(history), room)
            reply = self._complete(
                self._client, checker.model, self._system, message,
                max_tokens=output_limit_for(self._context_tokens, len(self._system) + len(message), checker.max_output_tokens),
                temperature=checker.temperature,
                **checker.request_options(),
            )
            number = parse_score(reply)
            if number is None:
                why = _no_answer_reason(reply)
        except Exception as exc:
            why = f"{type(exc).__name__}: {exc}"
        with self._lock:
            self._made += 1
            if number is None:
                self._unanswered += 1
                self._why = display_safe(why) or "unknown"
        return number

    def unanswered_note(self) -> Optional[str]:
        """What the review says about checks that gave no answer, or None when every check that ended gave one."""
        with self._lock:
            if not self._unanswered:
                return None
            return (
                f"the stuck check gave no answer {self._unanswered} of {self._made} time(s), so a reply going in circles may "
                f"not have been stopped; the last time: {self._why}"
            )

    def close(self) -> None:
        """Ends the checking without waiting for a check still being made: its answer can no longer stop anything. Unloading
        its model ends such a request at once, and a model that stays loaded just finishes it."""
        self._pool.shutdown(wait=False, cancel_futures=True)
