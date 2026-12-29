"""
Talking to an OpenAI-compatible chat-completions endpoint, with no knowledge of
which server is behind it (libs/lmstudio_client.py adds the LM Studio specifics).

Two halves, both importable without `openai` installed:
  - the request functions (`complete`, `yes_probability`) and their side
    channels (why the last request on this thread failed, its token counts,
    whether its output limit or a full context stopped a reply of `complete`, and
    the tool calls and thinking a reply carried).
    They take the client as an argument and only call
    `client.chat.completions.create(...)`, so they depend on no SDK. They live
    here, and not in libs/local_compress_lib.py, so the codebase-reviewer
    (libs/reasoning_reviewer_lib.py, libs/verifier_reviewer_lib.py,
    libs/classifier_reviewer_lib.py, the harness) can send a request without
    importing the compression library, and a change to a request setting here is
    a change to a model call, not to compression. Compression imports these too,
    so the reviewers and the compression tools read ONE failure state.
  - `build_openai_client`, which builds the bounded client. It imports
    `openai` inside the function, so importing this module never needs the SDK
    (a Qdrant-only install has none); only building a client does.

A reply is normally read once it has ended. `complete` given a `watch` streams it instead, so that it can be read while
it is being written and stopped (`_stream_reply`).
"""

import importlib
import math
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional, Protocol, Sequence, Tuple


# Every client built here is BOUNDED: a finite timeout and no retries. A
# non-streaming completion only returns once generation finishes, so the
# timeout is effectively the total budget for one request. Retries are off
# because a local server that timed out or refused will not be fixed by
# immediately asking again (it would only multiply the stall), and every caller
# already fails open on an error. The SDK's own defaults (a 600s read timeout
# plus 2 retries) let a hung server stall the synchronous PostToolUse hook for
# ~30 minutes.
CLIENT_MAX_RETRIES = 0


class CompletionTimeout(Exception):
    """A model request did not finish within its time budget.

    The neutral, library-owned stand-in for a client SDK's own timeout
    exception: whichever client the caller passes in must raise this (and
    only this) for a timeout, so the request functions below can tell "timed
    out" from "could not connect" without importing the SDK. The client built by
    `build_openai_client` does that translation for the `openai` SDK.
    """


def is_bounded_timeout(value: float) -> bool:
    """
    The single definition of a usable timeout, applied to BOTH the env var
    and an explicit `build_client(timeout=...)` argument
    (libs/lmstudio_client.py) so neither path can smuggle in an unbounded client: finite and > 0. The
    SDK would treat inf as no bound, and 0/negative/nan as broken or
    immediate-fail.
    """
    return math.isfinite(value) and value > 0


# Why the most recent complete() or yes_probability() call on THIS thread
# failed, as (kind, detail), or (None, None); take_failure() lists the kinds.
# Both functions deliberately keep their Optional return contract (many callers
# and tests rely on None meaning "the request failed"), so the reason travels on
# this side channel instead of widening the return type.
# Thread-local because the relevance classifier and the reviewer scheduler make
# requests from worker threads concurrently; read it with take_failure() (or
# peek_failure() to leave it in place) on the same thread that made the call.
_failure_state = threading.local()


def take_failure() -> Tuple[Optional[str], Optional[str]]:
    """Return and clear (kind, detail) for this thread's last complete() failure.

    kind:
    "timeout" -- the request exceeded the per-request timeout (LM Studio may
    be busy, e.g. its parallel-request slots are all taken and the request sat
    in its queue, or unreachable: the SDK's timeout error also covers a
    connection that never got established); "bad_request" -- LM Studio was
    reached and answered HTTP 400 (most often the chunk does not
    fit the loaded model's context window, so the server IS running and
    "check it's still running" is the wrong advice); "other" -- anything else
    (connection refused, model not found, ...); None -- no reason was
    recorded, e.g. complete() was replaced by a test stub, or nothing failed.
    Callers must treat None as "unknown" and fall back to the generic failure
    wording.

    detail: the server's own message for a "bad_request", EXACTLY as the server sent it (extracted by
    server_error_text, nothing removed or shortened), otherwise None; or, for "no_answer", the model's
    likeliest first tokens. This module does not decide what is safe to show: the text can echo the model's own
    input, including a credential, so whoever puts it in a message or a log passes it through
    credential_redaction_lib.display_safe first.

    Clearing on read means a stale reason can never leak into a later,
    unrelated failure.
    """
    kind = getattr(_failure_state, "kind", None)
    detail = getattr(_failure_state, "detail", None)
    _failure_state.kind = None
    _failure_state.detail = None
    return kind, detail


def peek_failure() -> Tuple[Optional[str], Optional[str]]:
    """Like take_failure(), but leaves the reason in place. For a caller that only RECORDS why a request
    failed (the codebase-reviewer's run database) and must not steal the reason from the code that words
    the user-facing message with take_failure()."""
    return getattr(_failure_state, "kind", None), getattr(_failure_state, "detail", None)


# The token counts of this thread's last successful complete(), on the same side channel as the failure
# reason and for the same reason: the return type stays the reply text. Cleared at the start of every call,
# so a stub that replaces complete() can never leave a previous call's counts behind.
_usage_state = threading.local()


def take_usage() -> Optional[dict]:
    """Return and clear the token counts and timing of this thread's last successful complete() call, or None
    when the server reported nothing. Keys (each an int, float, string or None):

      prompt_tokens, completion_tokens, reasoning_tokens   from the response's `usage`
      ttft_ms               time to first token, from `stats.time_to_first_token` (seconds on the wire)
      inter_token_ms        average time between tokens: 1000 / `stats.tokens_per_second`
      tokens_per_second     `stats.tokens_per_second`
      generation_ms         `stats.generation_time`. What it covers depends on the runtime: LM Studio's llama.cpp (GGUF)
                            runtime counts the first token's wait in it, its MLX runtime does not (checked live), so use
                            the measured latency for a total and `inter_token_ms` for the speed of generation
      stop_reason           `stats.stop_reason` ("eosFound", "maxPredictedTokensReached", ...)

    `completion_tokens` is what the server says it generated; whether that includes a reasoning model's
    thinking depends on the server (LM Studio's does), and `reasoning_tokens` is filled only when the response
    breaks it out. The `stats` half exists only on LM Studio's native `/api/v0/chat/completions`; its
    OpenAI-compatible `/v1` path returns an empty `stats`, so a client built on `/v1` gets the token counts only.

    A watched reply is streamed and carries no `stats`: `_stream_reply` fills the timing from its own clock and works out the
    stop reason. Its `ttft_ms` includes any wait in the server's queue, and a reply closed early has no token counts."""
    usage = getattr(_usage_state, "usage", None)
    _usage_state.usage = None
    return usage


def _usage_from(response) -> Optional[dict]:
    """The token counts and timing of an OpenAI-shaped response, or None. Duck-typed, never raises."""
    try:
        raw = getattr(response, "usage", None)
        stats = getattr(response, "stats", None)

        def field(obj, name):
            if obj is None:
                return None
            return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)

        def count(obj, name):
            value = field(obj, name)
            return value if isinstance(value, int) and not isinstance(value, bool) else None

        def number(obj, name):
            value = field(obj, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            return float(value) if math.isfinite(value) and value >= 0 else None

        ttft = number(stats, "time_to_first_token")
        generation = number(stats, "generation_time")
        rate = number(stats, "tokens_per_second")
        reason = field(stats, "stop_reason")
        usage = {
            "prompt_tokens": count(raw, "prompt_tokens"),
            "completion_tokens": count(raw, "completion_tokens"),
            "reasoning_tokens": count(field(raw, "completion_tokens_details"), "reasoning_tokens"),
            "ttft_ms": round(ttft * 1000) if ttft is not None else None,
            "inter_token_ms": round(1000.0 / rate, 2) if rate else None,
            "tokens_per_second": round(rate, 2) if rate is not None else None,
            "generation_ms": round(generation * 1000) if generation is not None else None,
            "stop_reason": reason[:60] if isinstance(reason, str) and reason else None,
        }
        return usage if any(v is not None for v in usage.values()) else None
    except Exception:
        return None


# The tool calls the last complete() reply on this thread made, on the same kind of side channel: the return type stays the
# reply text (empty when the model only called tools). Cleared at the start of every call, like the others.
_tool_state = threading.local()


@dataclass(frozen=True)
class ToolCall:
    """One native tool call a reply made: the server's id for it (the tool's result goes back under it), the tool's name and
    its arguments exactly as the model wrote them (a JSON text that may not be valid JSON)."""

    id: str
    name: str
    arguments: str


# The message keys looked at first for a reply's thinking, apart from the reply text (LM Studio uses either, by model). A reply
# with neither is read for any other text field the SDK does not know (`_thinking_from`).
THINKING_FIELDS = ("reasoning_content", "reasoning")


@dataclass(frozen=True)
class Thinking:
    """The thinking a reply carried apart from its text: the message key it came under and the text. A tool conversation sends
    it back under the same key."""

    field: str
    text: str


def take_thinking() -> Optional[Thinking]:
    """Return and clear the thinking of this thread's last complete() or yes_probability() reply, or None when it carried none
    (or the request was replaced by a test stub, or it failed)."""
    thinking = peek_thinking()
    _tool_state.thinking = None
    return thinking


def peek_thinking() -> Optional[Thinking]:
    """Like take_thinking(), but leaves it in place. For the recording of a request, which must not take the thinking from the
    tool conversation that sends it back."""
    return getattr(_tool_state, "thinking", None)


def _thinking_from(response) -> Optional[Thinking]:
    """The thinking of an OpenAI-shaped response, or None when there is none. Duck-typed, never raises.

    The text under one of THINKING_FIELDS; with neither, the first other text field of the message that the SDK does not know
    (`model_extra`: the standard fields, such as `content` and `refusal`, are never in it)."""
    try:
        message = response.choices[0].message
        named = [(field, getattr(message, field, None)) for field in THINKING_FIELDS]
        extra = getattr(message, "model_extra", None)
        for field, text in [*named, *(extra.items() if isinstance(extra, dict) else ())]:
            if isinstance(text, str) and text.strip():
                return Thinking(field, text)
    except Exception:
        return None
    return None


def take_tool_calls() -> Optional[Tuple[ToolCall, ...]]:
    """Return and clear the native tool calls of this thread's last complete() reply, or None when it made none (or complete()
    was replaced by a test stub, or the request failed)."""
    calls = getattr(_tool_state, "calls", None)
    _tool_state.calls = None
    return calls


def _tool_calls_from(response) -> Optional[Tuple[ToolCall, ...]]:
    """The tool calls of an OpenAI-shaped response, or None when there are none. Duck-typed, never raises. A call with no
    usable name is kept (as an empty name) so that it still gets an answer under its id: a model that sent one expects a result."""
    try:
        raw = getattr(response.choices[0].message, "tool_calls", None)
        if not raw:
            return None
        calls = []
        for number, item in enumerate(raw, start=1):
            function = getattr(item, "function", None)
            name = getattr(function, "name", None)
            arguments = getattr(function, "arguments", None)
            call_id = getattr(item, "id", None)
            calls.append(
                ToolCall(
                    id=call_id if isinstance(call_id, str) and call_id else f"call_{number}",
                    name=name if isinstance(name, str) else "",
                    arguments=arguments if isinstance(arguments, str) else "",
                )
            )
        return tuple(calls)
    except Exception:
        # A response shaped in a way this does not expect is read as having no tool calls: the reply text is still used, and
        # nothing about the request fails because of what a model or a runtime put in a field this only inspects.
        return None


def take_failure_kind() -> Optional[str]:
    """Return and clear why this thread's last complete() call failed (the
    kind half of take_failure(); see there for the values). Reading clears the
    detail too, so a caller that wants the detail uses take_failure()."""
    return take_failure()[0]


def server_error_text(exc: BaseException) -> Optional[str]:
    """The server's message for an HTTP error, as sent, or None if there is none.

    Source order: `exc.body` first (the OpenAI SDK parses the response JSON
    into it: LM Studio sends `{"error": "<text>"}`, which arrives as the bare
    string, while an OpenAI-shaped `{"error": {"message": ...}}` arrives as a
    dict), then `exc.message`/`str(exc)`. `.body` goes first because for
    LM Studio's string-shaped error the SDK's `.message` is the noisy
    "Error code: 400 - {'error': ...}" repr rather than the text itself.

    Not redacted, collapsed or truncated here: what is safe to show depends on where it is shown, and that is
    the caller's to decide (credential_redaction_lib.display_safe), not this module's.
    """
    body = getattr(exc, "body", None)
    text: Optional[str] = None
    if isinstance(body, str):
        text = body
    elif isinstance(body, dict):
        for candidate in (body.get("message"), body.get("error")):
            if isinstance(candidate, str):
                text = candidate
                break
            if isinstance(candidate, dict) and isinstance(candidate.get("message"), str):
                text = candidate["message"]
                break
    if not text:
        message = getattr(exc, "message", None)
        text = message if isinstance(message, str) and message else str(exc)
    return text if text.strip() else None


@dataclass(frozen=True)
class CutOff:
    """A reply that was stopped before the model finished. `limit` is the `max_tokens` that stopped it, or None when the
    context was full first. `thinking` is how many of its tokens were thinking and `output` how many it generated in all, each
    None when the server did not say. `stopped` is why the caller's `watch` closed the reply, "" when a limit ended it."""

    limit: Optional[int]
    thinking: Optional[int] = None
    output: Optional[int] = None
    stopped: str = ""


def take_cut_off() -> Optional[CutOff]:
    """Return and clear why this thread's last complete() reply was stopped early (its output limit, a full context, or the
    caller's `watch`), else None.

    A reply stopped this way is returned like any other, and may be empty (a reasoning model that never finished
    thinking) or half an answer, so a caller has to ask."""
    cut = getattr(_usage_state, "cut_off", None)
    _usage_state.cut_off = None
    return cut


def _cut_off_from(response, max_tokens: Optional[int], usage: Optional[dict]) -> Optional[CutOff]:
    """Whether `response` was stopped early, as take_cut_off() reports it. Duck-typed, never raises.

    LM Studio's native path says what stopped it (`stats.stop_reason`: "contextLengthReached" for a full context,
    "maxPredictedTokensReached" for the limit), and that is believed over `finish_reason`, which is "length" for both.
    A server with no stop reason has only the latter, and it is read as the limit when one was sent."""
    try:
        counts = usage or {}
        thinking, output = counts.get("reasoning_tokens"), counts.get("completion_tokens")
        stop_reason = counts.get("stop_reason")
        if stop_reason == "contextLengthReached":
            return CutOff(None, thinking, output)
        if max_tokens is None:
            return None
        if stop_reason:
            hit = stop_reason == "maxPredictedTokensReached"
        else:
            hit = getattr(response.choices[0], "finish_reason", None) == "length"
        return CutOff(max_tokens, thinking, output) if hit else None
    except Exception:
        return None


def _setting_args(top_k, top_p, repeat_penalty, presence_penalty, reasoning_effort) -> dict:
    """The request arguments for the settings that are set; with none, nothing is added to the request. The SDK has `top_p`
    and `presence_penalty` of its own; `top_k` and `repeat_penalty` are LM Studio's, so they go in `extra_body`, and so does
    `reasoning_effort`, whose values the server decides and not the SDK."""
    args = {name: value for name, value in (("top_p", top_p), ("presence_penalty", presence_penalty)) if value is not None}
    named = (("top_k", top_k), ("repeat_penalty", repeat_penalty), ("reasoning_effort", reasoning_effort))
    extra = {name: value for name, value in named if value is not None}
    return {**args, "extra_body": extra} if extra else args


class ReplyWatch(Protocol):
    """Reads a reply while it is being written. `feed` is given each new piece (thinking, answer and tool call arguments, in the
    order they came) and returns why the reply is to be stopped, or None to go on. It must not raise."""

    def feed(self, piece: str) -> Optional[str]: ...


def _pieces_of(delta, thinking: dict, content: list, calls: dict) -> str:
    """Adds one streamed delta to what has been collected and returns its text. The thinking of a delta is read from the same
    places as a whole reply's (`_thinking_from`)."""
    found = []
    text = getattr(delta, "content", None)
    if isinstance(text, str) and text:
        content.append(text)
        found.append(text)
    named = [(field, getattr(delta, field, None)) for field in THINKING_FIELDS]
    extra = getattr(delta, "model_extra", None)
    seen = set()
    for field, text in [*named, *(extra.items() if isinstance(extra, dict) else ())]:
        if field not in seen and isinstance(text, str) and text:
            seen.add(field)
            thinking.setdefault(field, []).append(text)
            found.append(text)
    for part in getattr(delta, "tool_calls", None) or ():
        call = calls.setdefault(getattr(part, "index", None) or 0, {"id": None, "name": None, "arguments": []})
        function = getattr(part, "function", None)
        call["id"] = call["id"] or getattr(part, "id", None)
        call["name"] = call["name"] or getattr(function, "name", None)
        arguments = getattr(function, "arguments", None)
        if isinstance(arguments, str) and arguments:
            call["arguments"].append(arguments)
            found.append(arguments)
    return "".join(found)


def _stream_reply(oai_client, arguments: dict, watch: ReplyWatch, limit_seconds: Optional[float], max_tokens: Optional[int]):
    """Sends the request streamed and puts the pieces together into `(response, stopped)`: a response of the shape a reply that
    was not streamed has, so it is read by the same code, and why `watch` closed it ("" when it ran to its end). Closing the
    connection is what ends the request: nothing can be sent to a model while it is writing.

    A streamed reply carries no `stats`, so the timing is measured here, and the stop reason is worked out: a reply `watch`
    closed was stopped by the stuck check, one that ended for length at `max_tokens` by that limit, and one that ended for
    length short of it by a full context. The client's own timeout only limits each wait for the next piece, so
    the request's time limit, `limit_seconds`, is checked here as well. Raises CompletionTimeout when it passes."""
    started = time.monotonic()
    stream = oai_client.chat.completions.create(**arguments, stream=True, stream_options={"include_usage": True})
    content: list = []
    thinking: dict = {}
    calls: dict = {}
    finish_reason = usage = first = None
    stopped = ""
    try:
        for chunk in stream:
            if limit_seconds is not None and time.monotonic() - started > limit_seconds:
                raise CompletionTimeout(f"the reply was not finished after {limit_seconds:g} seconds")
            usage = getattr(chunk, "usage", None) or usage
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            finish_reason = getattr(choices[0], "finish_reason", None) or finish_reason
            piece = _pieces_of(getattr(choices[0], "delta", None), thinking, content, calls)
            if not piece:
                continue
            if first is None:
                first = time.monotonic()
            stopped = watch.feed(piece) or ""
            if stopped:
                break
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()
    ended = time.monotonic()
    message = SimpleNamespace(
        content="".join(content),
        model_extra={field: "".join(pieces) for field, pieces in thinking.items()},
        tool_calls=[
            SimpleNamespace(id=call["id"], function=SimpleNamespace(name=call["name"], arguments="".join(call["arguments"])))
            for _index, call in sorted(calls.items())
        ],
    )
    written = getattr(usage, "completion_tokens", None)
    stats: dict = {}
    if first is not None:
        stats["time_to_first_token"] = first - started
        stats["generation_time"] = ended - first
        if isinstance(written, int) and ended > first:
            stats["tokens_per_second"] = written / (ended - first)
    if stopped:
        stats["stop_reason"] = "stoppedByStuckCheck"
    elif finish_reason == "length" and isinstance(written, int):
        limited = max_tokens is not None and written >= max_tokens
        stats["stop_reason"] = "maxPredictedTokensReached" if limited else "contextLengthReached"
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage, stats=stats), stopped


def complete(
    oai_client,
    model: str,
    system: str,
    content: str,
    max_tokens: Optional[int] = None,
    temperature: float = 0,
    *,
    tools: Optional[Sequence[dict]] = None,
    history: Optional[Sequence[dict]] = None,
    timeout: Optional[float] = None,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    repeat_penalty: Optional[float] = None,
    presence_penalty: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    watch: Optional[ReplyWatch] = None,
) -> Optional[str]:
    """Returns the completion text, or None if the request failed for any reason
    (connection error, model not found, timeout, HTTP 400, etc.) -- callers must
    check for None rather than assume the server is up because an earlier step
    (finding a model, building the client) succeeded: neither makes a request, so
    a dead server is only caught here, at the actual request.

    On failure the reason is also recorded for take_failure(): the client signals
    a timeout by raising CompletionTimeout (a timeout may subclass a connection
    error in the client's own SDK, so the client translates it explicitly rather
    than this function inferring it from "not a connection error"). `oai_client`
    is any object with an OpenAI-shaped `chat.completions.create(...)`; the
    caller builds it.

    `max_tokens` is the most the model may generate (LM Studio counts a reasoning
    model's thinking in it); left out, no limit is sent. A reply it stopped, or one
    a full context stopped, is reported by take_cut_off().

    `temperature` is sent as given; 0, the default, makes the model repeat itself. `top_k`, `top_p`, `repeat_penalty`,
    `presence_penalty` and `reasoning_effort` (how much a model thinks; "none" is not at all) are sent when given and left
    out of the request when not (`_setting_args`).

    `tools` (OpenAI function definitions) lets the model call them natively; without it no `tools` parameter is sent at all,
    so a caller that never passes it makes the request it always made. The calls a reply made are reported by
    take_tool_calls(), and the reply text is then usually empty; the thinking a reply carried beside its text is reported by
    take_thinking(). `history` is the conversation after the user message
    (the assistant's tool calls and the tool results that answer them), in OpenAI message form, for the next request of a
    tool conversation.

    `timeout` is this request's own time limit in seconds; left out, the client's timeout applies.

    `watch` streams the reply and lets it stop the request while it is being written (`_stream_reply`); what had been written
    is returned, and take_cut_off() says why it stopped. Left out, the request is not streamed."""
    _failure_state.kind = None
    _failure_state.detail = None
    _usage_state.usage = None
    _usage_state.cut_off = None
    _tool_state.calls = None
    _tool_state.thinking = None
    limit = {} if max_tokens is None else {"max_tokens": max_tokens}
    offered = {"tools": list(tools)} if tools else {}
    timed = {} if timeout is None else {"timeout": timeout}
    arguments = dict(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": content},
            *(history or ()),
        ],
        temperature=temperature,
        **_setting_args(top_k, top_p, repeat_penalty, presence_penalty, reasoning_effort),
        **limit,
        **offered,
        **timed,
    )
    stopped = ""
    try:
        if watch is None:
            response = oai_client.chat.completions.create(**arguments)
        else:
            limit_seconds = timeout if timeout is not None else getattr(oai_client, "timeout", None)
            if not isinstance(limit_seconds, (int, float)):
                limit_seconds = None
            response, stopped = _stream_reply(oai_client, arguments, watch, limit_seconds, max_tokens)
    except CompletionTimeout:
        _failure_state.kind = "timeout"
        return None
    except Exception as e:
        # An HTTP 400 means LM Studio was reached and refused THIS request
        # -- typically a chunk whose token count overflows the
        # loaded model's context window. Detected by duck-typing the
        # `status_code` the OpenAI SDK's status errors carry, because this
        # module never imports a client SDK. Everything else (connection
        # refused, a missing model's 404, ...) stays "other".
        #
        # A streamed request has been answered 200 before LM Studio can refuse or
        # drop it, so it says so in an error event inside the stream: the SDK
        # raises that with the server's message as the body and no status. The
        # same request not streamed is answered 400, so it is the same failure.
        status = getattr(e, "status_code", None)
        in_stream = watch is not None and status is None and getattr(e, "body", None) is not None
        if status == 400 or in_stream:
            _failure_state.kind = "bad_request"
            _failure_state.detail = server_error_text(e)
        else:
            _failure_state.kind = "other"
        return None
    usage = _usage_from(response)
    _usage_state.usage = usage
    if offered:
        _tool_state.calls = _tool_calls_from(response)
    _tool_state.thinking = _thinking_from(response)
    if stopped:
        counts = usage or {}
        _usage_state.cut_off = CutOff(None, counts.get("reasoning_tokens"), counts.get("completion_tokens"), stopped)
    else:
        _usage_state.cut_off = _cut_off_from(response, max_tokens, usage)
    return response.choices[0].message.content or ""


# The least share of the first token's probability that must sit on "yes" and "no" for yes_probability() to trust the
# split between them. A model that starts with some other word (a reasoning model's "<think>", a preamble) has put its
# probability somewhere this reading does not look.
MIN_ANSWER_MASS = 0.5
_TOP_LOGPROBS = 10


def yes_probability(
    oai_client, model: str, system: str, content: str, temperature: float = 0, *, timeout: Optional[float] = None,
    top_k: Optional[int] = None, top_p: Optional[float] = None, repeat_penalty: Optional[float] = None,
    presence_penalty: Optional[float] = None, reasoning_effort: Optional[str] = None,
) -> Optional[float]:
    """Asks one yes/no question and returns the model's probability of "yes", from 0 to 1, or None if there is none.

    The request is made at `temperature` (default 0) and asks for one token and its token probabilities; the answer is
    p(yes) / (p(yes) + p(no)) over the first token's top candidates (case and a leading space ignored), so it is the model's
    own split between the two answers, not a word it chose to write. At temperature 0 the same question gives the same number
    every time. None means no number could be read, and the reason is recorded for take_failure() as in complete(), with two
    kinds of its own: "no_probabilities" (the runtime or the model returned no token probabilities) and "no_answer"
    (the first token was something other than yes or no: less than MIN_ANSWER_MASS of its probability sat on them; the
    detail then names the likeliest first tokens and their shares)."""
    _failure_state.kind = None
    _failure_state.detail = None
    _usage_state.usage = None
    _tool_state.thinking = None
    try:
        response = oai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            temperature=temperature,
            **_setting_args(top_k, top_p, repeat_penalty, presence_penalty, reasoning_effort),
            # At least 3: LM Studio returns no token probabilities for a one-token reply.
            max_tokens=3,
            logprobs=True,
            top_logprobs=_TOP_LOGPROBS,
            **({} if timeout is None else {"timeout": timeout}),
        )
    except CompletionTimeout:
        _failure_state.kind = "timeout"
        return None
    except Exception as e:
        if getattr(e, "status_code", None) == 400:
            _failure_state.kind = "bad_request"
            _failure_state.detail = server_error_text(e)
        else:
            _failure_state.kind = "other"
        return None
    _usage_state.usage = _usage_from(response)
    _tool_state.thinking = _thinking_from(response)
    value, kind, detail = probability_from(response)
    if value is None:
        _failure_state.kind = kind
        _failure_state.detail = detail
    return value


def probability_from(response) -> Tuple[Optional[float], Optional[str], Optional[str]]:
    """`(probability of "yes", None, None)` of a reply to a yes_probability() request, or `(None, kind, detail)` for a
    reply no number can be read from (the kinds are yes_probability()'s own). For it, and for a reader of the replies."""
    try:
        candidates = response.choices[0].logprobs.content[0].top_logprobs
    except (AttributeError, IndexError, TypeError):
        candidates = None
    if not candidates:
        return None, "no_probabilities", None
    yes = no = 0.0
    for candidate in candidates:
        word = str(candidate.token).strip().lower()
        if word == "yes":
            yes += math.exp(candidate.logprob)
        elif word == "no":
            no += math.exp(candidate.logprob)
    if yes + no < MIN_ANSWER_MASS:
        likeliest = sorted(candidates, key=lambda c: c.logprob, reverse=True)[:3]
        return None, "no_answer", ", ".join(f"{str(c.token)!r} {math.exp(c.logprob):.0%}" for c in likeliest)
    return yes / (yes + no), None, None


class _Stream:
    """A streamed reply whose timeouts, raised while it is read, become CompletionTimeout like any other request's."""

    def __init__(self, inner, timeout_errors: tuple):
        self._inner = inner
        self._timeout_errors = timeout_errors

    def __iter__(self):
        try:
            yield from self._inner
        except self._timeout_errors as e:
            raise CompletionTimeout(str(e)) from e

    def close(self):
        self._inner.close()


class _Completions:
    def __init__(self, inner, timeout_error: "type[BaseException]", read_errors: tuple = ()):
        self._inner = inner
        self._timeout_error = timeout_error
        # What reading a streamed reply raises on a timeout, besides the above: the SDK lets its HTTP library's error through.
        self._read_errors = read_errors

    def create(self, *args, **kwargs):
        try:
            made = self._inner.create(*args, **kwargs)
            return _Stream(made, (self._timeout_error, *self._read_errors)) if kwargs.get("stream") else made
        except self._timeout_error as e:
            # The SDK's timeout error subclasses its connection error; only the
            # timeout becomes CompletionTimeout, everything else passes through
            # for the request functions' generic failure handling.
            raise CompletionTimeout(str(e)) from e


class _Chat:
    def __init__(self, inner, timeout_error: "type[BaseException]", read_errors: tuple = ()):
        self.completions = _Completions(inner.completions, timeout_error, read_errors)


class OpenAIClient:
    """An `openai.OpenAI` client whose chat completions raise CompletionTimeout
    on a timeout. Every other attribute (`timeout`, `max_retries`, `models`,
    ...) is the wrapped client's own."""

    def __init__(self, inner: Any, timeout_error: "type[BaseException]", read_errors: tuple = ()):
        self._inner = inner
        self.chat = _Chat(inner.chat, timeout_error, read_errors)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def build_openai_client(base_url: str, api_key: str, timeout: float) -> OpenAIClient:
    """
    Builds the bounded client: `timeout` seconds per request and no retries.
    Raises ValueError for a timeout that is not finite and > 0 (an unbounded
    client is the failure this module exists to prevent); callers resolve a
    usable one first. `openai` is imported here, not at the top of the module.
    """
    if not is_bounded_timeout(timeout):
        raise ValueError(f"timeout must be finite and > 0, got {timeout!r}")
    from openai import APITimeoutError, OpenAI

    return OpenAIClient(
        OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=CLIENT_MAX_RETRIES),
        APITimeoutError,
        _read_timeouts(),
    )


def _read_timeouts() -> tuple:
    """The timeout errors of the HTTP libraries an `openai` SDK may be built on: it lets theirs through while a streamed
    reply is read. Which one it uses depends on its version, so every one that is installed is taken."""
    found = []
    for name in ("httpx2", "httpx"):
        try:
            found.append(importlib.import_module(name).TimeoutException)
        except ImportError:
            pass
    return tuple(found)
