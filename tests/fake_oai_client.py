"""An OpenAI-shaped client for tests that need the real `openai_lib.complete` to run: it answers each request with a
`Reply` and records the keyword arguments of every request. Shaped like LM Studio's native `/api/v0` answer, where
`stats.stop_reason` says why generation stopped. No network."""

import json
import threading
import types
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class Reply:
    content: str = ""
    # LM Studio's own reason ("eosFound", "maxPredictedTokensReached", "contextLengthReached"); None leaves `stats` empty,
    # as on its OpenAI-compatible `/v1` path.
    stop_reason: Optional[str] = "eosFound"
    finish_reason: str = "stop"
    reasoning_tokens: Optional[int] = None
    # Native tool calls the reply makes, as (id, name, arguments text) triples.
    tool_calls: tuple = ()
    # Thinking carried apart from the text, and the message key it comes under, such as "reasoning_content" or "reasoning".
    thinking: str = ""
    thinking_field: str = "reasoning_content"

    @classmethod
    def calling(cls, *calls, content: str = "") -> "Reply":
        """A reply that calls tools: each call is a (name, arguments dict) pair, answered under the id `call_<n>`."""
        return cls(content, tool_calls=tuple((f"call_{n}", name, json.dumps(args)) for n, (name, args) in enumerate(calls, start=1)))

    @classmethod
    def cut_off(cls, content: str = "", reasoning_tokens: Optional[int] = None) -> "Reply":
        """A reply the request's `max_tokens` stopped."""
        return cls(content, "maxPredictedTokensReached", "length", reasoning_tokens)


class FakeOpenAIClient:
    def __init__(self, replies: Callable):
        """`replies(kwargs)` returns the `Reply` for a request, or a plain string for a normal one."""
        self._replies = replies
        self.calls: list = []
        self._lock = threading.Lock()
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
        answer = self._replies(kwargs)
        reply = Reply(answer) if isinstance(answer, str) else answer
        details = {"reasoning_tokens": reply.reasoning_tokens} if reply.reasoning_tokens is not None else None
        calls = [
            types.SimpleNamespace(id=call_id, type="function", function=types.SimpleNamespace(name=name, arguments=arguments))
            for call_id, name, arguments in reply.tool_calls
        ] or None
        message = types.SimpleNamespace(content=reply.content, tool_calls=calls)
        if reply.thinking:
            # The SDK keeps a field it does not know both as an attribute and in `model_extra`.
            setattr(message, reply.thinking_field, reply.thinking)
            message.model_extra = {reply.thinking_field: reply.thinking}
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message, finish_reason=reply.finish_reason)],
            usage={"prompt_tokens": 10, "completion_tokens": 20, "completion_tokens_details": details},
            stats={"stop_reason": reply.stop_reason} if reply.stop_reason else {},
        )
