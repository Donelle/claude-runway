"""Tests for libs/openai_lib.py: the OpenAI-shaped request functions and the bounded client builder, which the
codebase-reviewer and the compression tools share.

The request functions (`complete`, `yes_probability`) and their side channels are also exercised through the
reviewers in tests/test_reviewer_recording.py and tests/test_yes_probability.py, and through compression in
tests/test_local_compress_lib.py. This file holds what belongs to the module itself: the exact request sent, the
failure reasons, the timeout translation, and the layering guarantees (what imports what)."""

import ast
import asyncio
import json
import os
import subprocess
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBS = os.path.join(ROOT, "libs")
sys.path.insert(0, LIBS)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "harness", "orchestrator"))

import local_compress_lib  # noqa: E402
import openai_lib  # noqa: E402
from fake_oai_client import FakeOpenAIClient, Reply  # noqa: E402


def _response(text="hello"):
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))])


class RecordingClient:
    """An OpenAI-shaped client that records every create() call's keyword arguments and returns, or raises,
    what it is given."""

    def __init__(self, outcome=None):
        self.calls = []
        self._outcome = _response() if outcome is None else outcome

        def create(**kwargs):
            self.calls.append(kwargs)
            if isinstance(self._outcome, Exception):
                raise self._outcome
            return self._outcome

        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))


class HttpError(Exception):
    """Shaped like the SDK's status errors: a `status_code` and the parsed response `body`."""

    def __init__(self, status_code, body):
        super().__init__(f"Error code: {status_code}")
        self.status_code = status_code
        self.body = body


class CompleteSendsExactlyTheRequestItAlwaysSent(unittest.TestCase):
    """Moving `complete` must not change a request. Both the reviewers and the compression tools rely on it:
    a system message, a user message, `temperature=0` and nothing else."""

    def test_messages_and_temperature(self):
        client = RecordingClient()
        self.assertEqual(openai_lib.complete(client, "the-model", "be brief", "the content"), "hello")
        self.assertEqual(client.calls, [{
            "model": "the-model",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "the content"},
            ],
            "temperature": 0,
        }])

    def test_a_temperature_given_is_the_one_sent(self):
        client = RecordingClient()
        openai_lib.complete(client, "m", "s", "c", temperature=0.7)
        self.assertEqual(client.calls[0]["temperature"], 0.7)
        client = RecordingClient(types.SimpleNamespace(choices=[]))
        openai_lib.yes_probability(client, "m", "s", "q", temperature=0.7)
        self.assertEqual(client.calls[0]["temperature"], 0.7)

    def test_a_timeout_given_is_sent_with_the_request_and_one_left_out_is_not(self):
        for ask in (openai_lib.complete, openai_lib.yes_probability):
            with self.subTest(ask=ask.__name__):
                client = RecordingClient(_response("hello"))
                ask(client, "m", "s", "c", timeout=700)
                ask(client, "m", "s", "c")
                self.assertEqual(client.calls[0]["timeout"], 700)
                self.assertNotIn("timeout", client.calls[1])

    def test_a_reasoning_effort_is_sent_in_the_body_beside_the_other_settings_and_left_out_when_not_given(self):
        for ask in (openai_lib.complete, openai_lib.yes_probability):
            with self.subTest(ask=ask.__name__):
                client = RecordingClient(_response("hello"))
                ask(client, "m", "s", "c", reasoning_effort="none")
                ask(client, "m", "s", "c", reasoning_effort="low", top_k=20)
                ask(client, "m", "s", "c")
                off, low, plain = client.calls
                self.assertEqual(off["extra_body"], {"reasoning_effort": "none"})
                self.assertEqual(low["extra_body"], {"top_k": 20, "reasoning_effort": "low"})
                self.assertNotIn("extra_body", plain)

    def test_the_thinking_of_a_yes_no_reply_is_reported_and_the_next_request_clears_it(self):
        client = FakeOpenAIClient(lambda kwargs: Reply("", thinking="hmm"))
        openai_lib.yes_probability(client, "m", "s", "q")
        self.assertEqual(openai_lib.peek_thinking(), openai_lib.Thinking("reasoning_content", "hmm"))
        openai_lib.yes_probability(RecordingClient(OSError("down")), "m", "s", "q")
        self.assertIsNone(openai_lib.take_thinking())

    def test_each_sampling_setting_is_sent_where_the_server_reads_it_and_none_is_added_when_left_out(self):
        for ask in (openai_lib.complete, openai_lib.yes_probability):
            with self.subTest(ask=ask.__name__):
                client = RecordingClient(_response("hello"))
                ask(client, "m", "s", "c", top_k=20, top_p=0.95, repeat_penalty=1.1, presence_penalty=0.0)
                ask(client, "m", "s", "c", top_k=20)
                ask(client, "m", "s", "c", top_p=0.5)
                ask(client, "m", "s", "c")
                everything, only_k, only_p, plain = client.calls
                self.assertEqual((everything["top_p"], everything["presence_penalty"], everything["extra_body"]),
                                 (0.95, 0.0, {"top_k": 20, "repeat_penalty": 1.1}))
                self.assertEqual(only_k["extra_body"], {"top_k": 20})
                self.assertFalse({"top_p", "presence_penalty"} & set(only_k))
                self.assertEqual(only_p["top_p"], 0.5)
                self.assertNotIn("extra_body", only_p)
                self.assertFalse({"top_p", "presence_penalty", "extra_body"} & set(plain))

    def test_a_reply_with_no_content_is_an_empty_string_not_a_failure(self):
        self.assertEqual(openai_lib.complete(RecordingClient(_response(None)), "m", "s", "c"), "")
        self.assertEqual(openai_lib.take_failure(), (None, None))

    def test_compression_sends_that_same_request(self):
        """Not a second definition: compression binds the one function, and a compression run's own request has
        the same shape and temperature 0."""
        self.assertIs(local_compress_lib.complete, openai_lib.complete)
        self.assertIs(local_compress_lib.take_failure, openai_lib.take_failure)
        local_compress_lib.clear_compression_cache()  # a cached result would make no request at all
        self.addCleanup(local_compress_lib.clear_compression_cache)
        client = RecordingClient(_response("summary"))
        text = "line of build output\n" * 400
        asyncio.run(local_compress_lib.compress(text, model="m", client=client))
        self.assertTrue(client.calls, "compress made no model request")
        for call in client.calls:
            self.assertEqual(call["temperature"], 0)
            self.assertEqual([m["role"] for m in call["messages"]], ["system", "user"])
            self.assertEqual(set(call), {"model", "messages", "temperature"})

    def test_yes_probability_asks_for_three_tokens_with_probabilities(self):
        client = RecordingClient(types.SimpleNamespace(choices=[]))
        self.assertIsNone(openai_lib.yes_probability(client, "m", "s", "q"))
        call = client.calls[0]
        self.assertEqual(call["temperature"], 0)
        self.assertEqual((call["max_tokens"], call["logprobs"], call["top_logprobs"]), (3, True, 10))
        self.assertEqual(openai_lib.take_failure(), ("no_probabilities", None))


class CompleteOutputLimit(unittest.TestCase):
    """`max_tokens` is sent only when a caller asks, and a reply it stopped is reported on its own side channel."""

    def _ask(self, answer, max_tokens=500):
        client = FakeOpenAIClient(lambda kwargs: answer)
        reply = openai_lib.complete(client, "m", "s", "c", max_tokens=max_tokens)
        return client, reply, openai_lib.take_cut_off()

    def test_the_limit_is_sent_when_given_and_left_out_when_not(self):
        client, _, _ = self._ask("ok", max_tokens=500)
        self.assertEqual(client.calls[0]["max_tokens"], 500)
        client = RecordingClient()
        openai_lib.complete(client, "m", "s", "c")
        self.assertNotIn("max_tokens", client.calls[0])

    def test_a_reply_stopped_by_the_limit_is_reported_with_the_thinking_it_held(self):
        _, reply, cut = self._ask(Reply.cut_off("", reasoning_tokens=499), max_tokens=500)
        self.assertEqual(reply, "")  # still returned like any reply: a caller that passed a limit has to ask
        self.assertEqual(cut, openai_lib.CutOff(500, 499, 20))

    def test_a_server_that_does_not_break_out_thinking_gives_none_for_it(self):
        cut = self._ask(Reply.cut_off("half an answer"))[2]
        self.assertEqual((cut.limit, cut.thinking), (500, None))

    def test_reading_clears_it(self):
        self._ask(Reply.cut_off())
        self.assertIsNone(openai_lib.take_cut_off())

    def test_a_reply_that_ended_by_itself_is_not_cut_off(self):
        self.assertIsNone(self._ask("done")[2])

    def test_a_full_context_is_reported_as_that_and_not_as_the_limit(self):
        """LM Studio reports finish_reason "length" for this too; its own stop reason says it was the context."""
        cut = self._ask(Reply("", "contextLengthReached", "length", 120))[2]
        self.assertEqual(cut, openai_lib.CutOff(None, 120, 20))

    def test_a_full_context_is_reported_for_a_request_with_no_limit_too(self):
        openai_lib.complete(FakeOpenAIClient(lambda kwargs: Reply("", "contextLengthReached", "length")), "m", "s", "c")
        self.assertIsNone(openai_lib.take_cut_off().limit)

    def test_with_no_stop_reason_a_length_finish_is_the_limit(self):
        """LM Studio's /v1 path has no `stats`; the OpenAI finish_reason is all there is."""
        cut = self._ask(Reply("x", None, "length"))[2]
        self.assertEqual((cut.limit, cut.thinking), (500, None))
        self.assertIsNone(self._ask(Reply("x", None, "stop"))[2])

    def test_a_request_with_no_limit_is_never_reported_as_cut_off(self):
        client = FakeOpenAIClient(lambda kwargs: Reply.cut_off())
        openai_lib.complete(client, "m", "s", "c")
        self.assertIsNone(openai_lib.take_cut_off())

    def test_a_failed_request_clears_an_earlier_report(self):
        self._ask(Reply.cut_off())
        openai_lib.complete(FakeOpenAIClient(lambda kwargs: Reply.cut_off()), "m", "s", "c", max_tokens=5)
        openai_lib.complete(RecordingClient(OSError("down")), "m", "s", "c", max_tokens=5)
        self.assertIsNone(openai_lib.take_cut_off())


class FailureReasonsAreReportedFromTheSharedThreadLocal(unittest.TestCase):
    """A failed request keeps the `Optional[str]` contract (None) and records why, on one thread-local, for
    whoever reads it on that thread: the reviewers and the compression tools alike."""

    def test_timeout(self):
        self.assertIsNone(openai_lib.complete(RecordingClient(openai_lib.CompletionTimeout("slow")), "m", "s", "c"))
        self.assertEqual(openai_lib.take_failure(), ("timeout", None))

    def test_a_400_is_a_bad_request_carrying_the_servers_message_as_sent(self):
        error = HttpError(400, {"error": "context overflow"})
        self.assertIsNone(openai_lib.complete(RecordingClient(error), "m", "s", "c"))
        self.assertEqual(openai_lib.take_failure(), ("bad_request", "context overflow"))

    def test_anything_else_is_other(self):
        for error in (OSError("connection refused"), HttpError(404, {"error": "no such model"}), HttpError(500, None)):
            with self.subTest(error=error):
                self.assertIsNone(openai_lib.complete(RecordingClient(error), "m", "s", "c"))
                self.assertEqual(openai_lib.take_failure(), ("other", None))

    def test_reading_clears_and_peeking_does_not(self):
        openai_lib.complete(RecordingClient(openai_lib.CompletionTimeout("slow")), "m", "s", "c")
        self.assertEqual(openai_lib.peek_failure(), ("timeout", None))
        self.assertEqual(openai_lib.peek_failure(), ("timeout", None))
        self.assertEqual(openai_lib.take_failure_kind(), "timeout")
        self.assertEqual(openai_lib.take_failure(), (None, None))

    def test_a_success_clears_a_stale_reason(self):
        openai_lib.complete(RecordingClient(OSError("down")), "m", "s", "c")
        openai_lib.complete(RecordingClient(), "m", "s", "c")
        self.assertEqual(openai_lib.take_failure(), (None, None))

    def test_the_reason_is_per_thread(self):
        """The relevance classifier and the reviewer scheduler make requests from worker threads concurrently; a
        failure on one must not be read by another."""
        openai_lib.take_failure()
        seen = {}

        def worker():
            openai_lib.complete(RecordingClient(openai_lib.CompletionTimeout("slow")), "m", "s", "c")
            seen["worker"] = openai_lib.take_failure()

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        self.assertEqual(seen["worker"], ("timeout", None))
        self.assertEqual(openai_lib.take_failure(), (None, None))


class BuildOpenAIClientTranslatesTheSdksTimeout(unittest.TestCase):
    """The request functions tell a timeout from an outage by CompletionTimeout; the client built here is what
    turns the `openai` SDK's own timeout into it. (Moved from tests/test_lmstudio_client.py.)"""

    @staticmethod
    def _wrapped(exc, timeout_error):
        def create(**kwargs):
            raise exc

        inner = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)),
            timeout=3.0,
            max_retries=0,
        )
        return openai_lib.OpenAIClient(inner, timeout_error)

    @staticmethod
    def _request():
        import httpx
        return httpx.Request("POST", "http://localhost:1234/v1")

    def test_openai_timeout_becomes_completion_timeout(self):
        import openai
        c = self._wrapped(openai.APITimeoutError(request=self._request()), openai.APITimeoutError)
        with self.assertRaises(openai_lib.CompletionTimeout):
            c.chat.completions.create(model="m", messages=[])

    def test_connection_error_is_not_translated(self):
        import openai
        c = self._wrapped(openai.APIConnectionError(request=self._request()), openai.APITimeoutError)
        with self.assertRaises(openai.APIConnectionError) as ctx:
            c.chat.completions.create(model="m", messages=[])
        self.assertNotIsInstance(ctx.exception, openai_lib.CompletionTimeout)

    def test_the_built_client_is_bounded_and_otherwise_the_sdks_own(self):
        c = openai_lib.build_openai_client("http://localhost:1234/v1", "key", 2.5)
        self.assertEqual((c.timeout, c.max_retries), (2.5, openai_lib.CLIENT_MAX_RETRIES))
        self.assertEqual(openai_lib.CLIENT_MAX_RETRIES, 0)
        self.assertTrue(hasattr(c, "models"))

    def test_an_unbounded_timeout_is_refused_rather_than_built(self):
        for bad in (float("inf"), float("nan"), 0, -1):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                openai_lib.build_openai_client("http://localhost:1234/v1", "key", bad)


class TheServersTextIsKeptAsSentAndRedactedWhereItIsShown(unittest.TestCase):
    """`openai_lib` does not decide what is safe to show. The detail it records is the server's text,
    unmodified, and every place that puts it in a message passes it through
    credential_redaction_lib.display_safe. A 400's text can echo the prompt, credentials included."""

    SECRET = "sk-" + "a1B2c3D4" * 5

    def _seed_a_400(self, *, probability=False):
        error = HttpError(400, {"error": f"too long; the prompt held api_key={self.SECRET}\nand more"})
        call = openai_lib.yes_probability if probability else openai_lib.complete
        self.assertIsNone(call(RecordingClient(error), "m", "s", "c"))

    def _assert_safe(self, text):
        self.assertNotIn(self.SECRET, text)
        self.assertNotIn(self.SECRET[:20], text)
        self.assertIn("[REDACTED-CREDENTIAL]", text)
        self.assertNotIn("\n", text)

    def test_openai_lib_records_the_text_exactly_as_sent(self):
        self._seed_a_400()
        kind, detail = openai_lib.take_failure()
        self.assertEqual(kind, "bad_request")
        self.assertEqual(detail, f"too long; the prompt held api_key={self.SECRET}\nand more")

    def test_the_reasoning_reviewer_redacts_it(self):
        import reasoning_reviewer_lib
        self._seed_a_400()
        self._assert_safe(reasoning_reviewer_lib._failure_text())

    def test_the_verifier_redacts_it(self):
        import verifier_reviewer_lib
        self._seed_a_400()
        self._assert_safe(verifier_reviewer_lib._failure_text())

    def test_the_classifier_redacts_it(self):
        import classifier_reviewer_lib
        self._seed_a_400(probability=True)
        said, kept, log = classifier_reviewer_lib._failure_text("m")
        for text in (said, kept):
            self._assert_safe(text)
        self.assertNotIn(self.SECRET, log)

    def test_the_harness_classifier_check_redacts_it(self):
        import orchestrator_models
        error = HttpError(400, {"error": f"too long; the prompt held api_key={self.SECRET}"})
        with mock.patch("lmstudio_client.build_client", return_value=RecordingClient(error)):
            problem = orchestrator_models.check_yes_no("http://x/v1", "m")
        assert problem is not None
        self.assertNotIn(self.SECRET, problem)
        self.assertNotIn(self.SECRET[:20], problem)
        self.assertIn("[REDACTED-CREDENTIAL]", problem)


# The files on the reviewer side. None may import the compression library, so a request setting added
# for a reviewer is never a change to compression (and the reverse).
REVIEWER_SIDE = (
    "libs/reasoning_reviewer_lib.py",
    "libs/verifier_reviewer_lib.py",
    "libs/classifier_reviewer_lib.py",
    "mcpservers/codebase_reviewer_mcp_server.py",
)


def _reviewer_side_files():
    files = [os.path.join(ROOT, rel) for rel in REVIEWER_SIDE]
    for folder, _dirs, names in os.walk(os.path.join(ROOT, "harness")):
        files += [os.path.join(folder, n) for n in sorted(names) if n.endswith(".py")]
    return files


def _imported_modules(path):
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), path)
    names = set()
    for node in ast.walk(tree):  # walk, not iter_child_nodes: the harness imports inside functions
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


class ReviewersDoNotImportCompression(unittest.TestCase):
    def test_no_reviewer_side_file_imports_local_compress_lib(self):
        files = _reviewer_side_files()
        self.assertGreater(len(files), len(REVIEWER_SIDE), "the harness's .py files were not found")
        for path in files:
            with self.subTest(file=os.path.relpath(path, ROOT)):
                self.assertNotIn("local_compress_lib", _imported_modules(path))

    def test_importing_the_reviewers_does_not_load_it_transitively_either(self):
        """A direct import is not the only way in: a reviewer module could reach compression through something it
        imports. Import each in a fresh interpreter and check what got loaded."""
        # orchestrate.py is the harness's command line: importing it imports the rest of the harness it runs.
        for rel in REVIEWER_SIDE + ("harness/live-tests/orchestrate.py",):
            name = os.path.splitext(os.path.basename(rel))[0]
            with self.subTest(module=rel):
                code = (
                    "import sys\n"
                    f"sys.path[:0] = [{LIBS!r}, {os.path.join(ROOT, 'harness', 'live-tests')!r}, {os.path.join(ROOT, 'mcpservers')!r}]\n"
                    f"import {name}\n"
                    "assert 'local_compress_lib' not in sys.modules, 'local_compress_lib was loaded'\n"
                )
                r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0, r.stderr[-1500:])

    def test_compression_and_the_reviewers_read_one_failure_state(self):
        """The thread-local is defined once, in openai_lib: a reason recorded during a real compression run is the
        one a reviewer reading `openai_lib.take_failure()` would see. Driven through the compression library's own
        request path (its `complete` binding and its own take_failure() read), not by calling complete() directly."""
        self.assertIs(local_compress_lib.take_failure, openai_lib.take_failure)
        openai_lib.take_failure()
        local_compress_lib.clear_compression_cache()  # an earlier test compressed similar text; force real requests
        self.addCleanup(local_compress_lib.clear_compression_cache)
        seen = []
        real_take = local_compress_lib.take_failure

        def spy():
            # Peek at the shared state as compression reads it, then let compression consume it as it would.
            seen.append(openai_lib.peek_failure())
            return real_take()

        text = "line of build output\n" * 400
        with mock.patch.object(local_compress_lib, "take_failure", spy):
            out = asyncio.run(local_compress_lib.compress(
                text, model="m", client=RecordingClient(openai_lib.CompletionTimeout("slow")),
            ))
        self.assertIn(("timeout", None), seen)
        self.assertIn("timed out", out)


def _chunk(content=None, thinking=None, field="reasoning_content", calls=None, finish=None, usage=None):
    """One piece of a streamed reply, shaped like the SDK's: the thinking field is one the SDK does not know."""
    delta = types.SimpleNamespace(content=content, tool_calls=calls, model_extra={field: thinking} if thinking else {})
    if thinking:
        setattr(delta, field, thinking)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=delta, finish_reason=finish)], usage=usage)


def _usage(prompt, completion):
    counts = types.SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, completion_tokens_details=None)
    return types.SimpleNamespace(choices=[], usage=counts)


def _call_part(index, call_id=None, name=None, arguments=None):
    return types.SimpleNamespace(index=index, id=call_id, function=types.SimpleNamespace(name=name, arguments=arguments))


class Stream:
    def __init__(self, chunks):
        self.chunks, self.read, self.closed = chunks, 0, False

    def __iter__(self):
        for chunk in self.chunks:
            self.read += 1
            yield chunk

    def close(self):
        self.closed = True


class Watch:
    def __init__(self, stop_at=None, why="going in circles"):
        self.pieces, self.stop_at, self.why = [], stop_at, why

    def feed(self, piece):
        self.pieces.append(piece)
        return self.why if len(self.pieces) == self.stop_at else None


class AWatchedReplyIsStreamed(unittest.TestCase):
    def ask(self, stream, watch=None, **options):
        client = RecordingClient(stream)
        reply = openai_lib.complete(client, "m", "system", "user", watch=watch or Watch(), **options)
        return client, reply

    def test_an_unwatched_request_is_not_streamed(self):
        client = RecordingClient()
        openai_lib.complete(client, "m", "system", "user")
        self.assertNotIn("stream", client.calls[0])
        self.assertNotIn("stream_options", client.calls[0])

    def test_the_pieces_are_read_like_a_whole_reply(self):
        stream = Stream([
            _chunk(thinking="hm "), _chunk(thinking="yes"), _chunk(content="all "), _chunk(content="done"),
            _chunk(calls=[_call_part(0, "c1", "grep", '{"pat')]), _chunk(calls=[_call_part(0, arguments='tern": "x"}')]),
            _chunk(finish="tool_calls"), _usage(11, 22),
        ])
        watch = Watch()
        client, reply = self.ask(stream, watch, tools=[{"type": "function"}])
        self.assertEqual(client.calls[0]["stream"], True)
        self.assertEqual(client.calls[0]["stream_options"], {"include_usage": True})
        self.assertEqual(reply, "all done")
        self.assertEqual(openai_lib.take_thinking(), openai_lib.Thinking("reasoning_content", "hm yes"))
        self.assertEqual(openai_lib.take_tool_calls(), (openai_lib.ToolCall("c1", "grep", '{"pattern": "x"}'),))
        usage = openai_lib.take_usage()
        self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"]), (11, 22))
        self.assertIsNotNone(usage["ttft_ms"])
        self.assertIsNone(openai_lib.take_cut_off())
        self.assertTrue(stream.closed)
        # The watch sees the thinking, the answer and the tool call's arguments, in the order they came.
        self.assertEqual("".join(watch.pieces), 'hm yesall done{"pattern": "x"}')

    def test_thinking_under_either_field_is_read(self):
        _client, reply = self.ask(Stream([_chunk(thinking="t", field="reasoning"), _chunk(content="a", finish="stop")]))
        self.assertEqual(reply, "a")
        self.assertEqual(openai_lib.take_thinking(), openai_lib.Thinking("reasoning", "t"))

    def test_the_watch_stops_the_reply_and_closes_the_connection(self):
        stream = Stream([_chunk(content="a"), _chunk(content="b"), _chunk(content="c")])
        _client, reply = self.ask(stream, Watch(stop_at=2))
        self.assertEqual(reply, "ab")
        self.assertEqual((stream.read, stream.closed), (2, True))
        self.assertEqual(openai_lib.take_cut_off(), openai_lib.CutOff(None, stopped="going in circles"))
        self.assertEqual(openai_lib.take_failure(), (None, None))
        self.assertEqual(openai_lib.take_usage()["stop_reason"], "stoppedByStuckCheck")

    def test_the_output_limit_is_still_reported(self):
        self.ask(Stream([_chunk(content="a", finish="length"), _usage(5, 30)]), max_tokens=30)
        self.assertEqual(openai_lib.take_cut_off(), openai_lib.CutOff(30, None, 30))
        self.assertEqual(openai_lib.take_usage()["stop_reason"], "maxPredictedTokensReached")

    def test_a_reply_that_ended_for_length_short_of_the_limit_filled_the_context(self):
        self.ask(Stream([_chunk(content="a", finish="length"), _usage(5, 12)]), max_tokens=30)
        self.assertEqual(openai_lib.take_cut_off(), openai_lib.CutOff(None, None, 12))
        self.assertEqual(openai_lib.take_usage()["stop_reason"], "contextLengthReached")

    def test_the_whole_requests_time_limit_holds_while_pieces_keep_coming(self):
        stream = Stream([_chunk(content="a"), _chunk(content="b")])
        with mock.patch.object(openai_lib.time, "monotonic", side_effect=[0.0, 1.0, 1.0, 9.0, 9.0]):
            client = RecordingClient(stream)
            reply = openai_lib.complete(client, "m", "system", "user", watch=Watch(), timeout=5)
        self.assertIsNone(reply)
        self.assertEqual(openai_lib.take_failure(), ("timeout", None))
        self.assertTrue(stream.closed)

    def test_a_timeout_raised_while_reading_is_a_timeout(self):
        class Timeout(Exception):
            pass

        class Broken(Stream):
            def __iter__(self):
                raise Timeout("read timed out")
                yield

        inner = types.SimpleNamespace(create=lambda **kwargs: Broken([]))
        completions = openai_lib._Completions(inner, KeyError, (Timeout,))
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))
        self.assertIsNone(openai_lib.complete(client, "m", "system", "user", watch=Watch()))
        self.assertEqual(openai_lib.take_failure(), ("timeout", None))


class TheRealSdksTimeoutWhileAStreamIsRead(unittest.TestCase):
    """Against the installed `openai` SDK and a server on this machine that stops part-way through a reply."""

    def test_a_reply_that_stops_arriving_is_a_timeout(self):
        release = threading.Event()

        class Stalls(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                piece = {"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m",
                         "choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(piece)}\n\n".encode())
                self.wfile.flush()
                release.wait(10)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Stalls)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(release.set)
        client = openai_lib.build_openai_client(f"http://127.0.0.1:{server.server_address[1]}/v1", "key", 0.5)
        watch = Watch()
        self.assertIsNone(openai_lib.complete(client, "m", "system", "user", watch=watch))
        self.assertEqual(watch.pieces, ["a"])
        self.assertEqual(openai_lib.take_failure(), ("timeout", None))

    def test_an_error_sent_inside_the_stream_is_a_refused_request_with_the_servers_message(self):
        class Refuses(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                error = {"error": {"message": "Model unloaded."}, "message": "Model unloaded."}
                self.wfile.write(f"event: error\ndata: {json.dumps(error)}\n\n".encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Refuses)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        client = openai_lib.build_openai_client(f"http://127.0.0.1:{server.server_address[1]}/v1", "key", 10)
        self.assertIsNone(openai_lib.complete(client, "m", "system", "user", watch=Watch()))
        self.assertEqual(openai_lib.take_failure(), ("bad_request", "Model unloaded."))


if __name__ == "__main__":
    unittest.main()
