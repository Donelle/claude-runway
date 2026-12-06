"""An OpenAI-shaped client for tests that need the real `openai_lib.complete` to run: it answers each request with a
`Reply` and records the keyword arguments of every request. Shaped like LM Studio's native `/api/v0` answer, where
`stats.stop_reason` says why generation stopped. No network."""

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
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=reply.content), finish_reason=reply.finish_reason)],
            usage={"prompt_tokens": 10, "completion_tokens": 20, "completion_tokens_details": details},
            stats={"stop_reason": reply.stop_reason} if reply.stop_reason else {},
        )
