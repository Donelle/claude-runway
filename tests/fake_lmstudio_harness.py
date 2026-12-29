"""A stand-in for LM Studio's REST API, for the harness orchestrator's tests. It tracks what is loaded, so that the tests
run the REAL `ModelLoader` against it, and it can be told to fail. Not a test module itself.

It also watches for the things the model driver must never do: unload an instance the driver did not load, send a chat
request to a model that is not loaded (real LM Studio would silently load it with its own settings), and ask again for a
model while an earlier request for it has had no answer.
"""

import io
import itertools
import sys
import urllib.error
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _directory in (REPO_ROOT / "libs", REPO_ROOT / "harness" / "orchestrator"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import orchestrator_memory as memory  # noqa: E402
from codebase_reviewer_config_lib import validate_reviewers  # noqa: E402

GIB = memory.GIB
URL = "http://localhost:1234/v1"


def gib(value: float) -> int:
    return int(value * GIB)


def http_error(status: int, body: bytes = b"") -> urllib.error.HTTPError:
    """A new one each time: its body can be read only once."""
    return urllib.error.HTTPError(URL, status, "error", {}, io.BytesIO(body))  # pyright: ignore[reportArgumentType]


class FakeLMStudio:
    """`sizes` is `{model id: bytes}`: every downloaded model. Call it as the `http` function."""

    def __init__(self, sizes: dict):
        self.sizes = dict(sizes)
        self.loaded: dict = {}  # model -> {"context": int, "instance": str, "ours": bool}
        self.history: list = []  # ("load", model, context) and ("unload", model)
        self.requested: list = []  # every load request, whatever became of it
        self.pending: dict = {}  # model -> context: asked for, never answered and not loaded (yet): see `finish_load`
        self.chats: list = []  # (model, max_tokens)
        self.violations: list = []
        self.load_faults: dict = {}  # model -> a list, one entry used per attempt: see `_load`
        self.unload_faults: set = set()  # models whose unload fails
        self.finish_reasons: dict = {}  # model -> what a chat request's finish_reason is (default "stop")
        # model -> the `capabilities` its listing carries, or None for a listing with no such key. Default: ["tool_use"].
        self.capabilities: dict = {}
        self.before_request = lambda method, url, body: None
        self.after_load = lambda model: None
        self._instances = itertools.count(1)

    # -- what a test does to it -------------------------------------------------

    def load_by_hand(self, model: str, context: int = 4096) -> None:
        """Something other than the run loads `model`."""
        self.loaded[model] = {"context": context, "instance": f"{model}#hand{next(self._instances)}", "ours": False}

    def finish_load(self, model: str) -> None:
        """LM Studio carries out, late, a request it never answered. The run asked for it but was never told it has an
        instance, so unloading it would be a violation, and leaving it unreported would be a silent leftover."""
        context = self.pending.pop(model, None)
        if context is not None and model not in self.loaded:
            self.loaded[model] = {"context": context, "instance": f"{model}#late{next(self._instances)}", "ours": False,
                                  "requested": True}

    def drop(self, model: str) -> None:
        """`model` goes away without the run asking."""
        self.loaded.pop(model, None)

    # -- reading it ------------------------------------------------------------

    def loaded_ids(self) -> set:
        return set(self.loaded)

    def loads(self) -> list:
        return [entry[1] for entry in self.history if entry[0] == "load"]

    def unloads(self) -> list:
        return [entry[1] for entry in self.history if entry[0] == "unload"]

    def bytes_loaded(self) -> int:
        return sum(self.sizes[model] for model in self.loaded)

    # -- the API ---------------------------------------------------------------

    def __call__(self, method: str, url: str, body, timeout: float):
        self.before_request(method, url, body)
        if method == "GET" and url.endswith("/api/v0/models"):
            return {"data": [self._listing(model) for model in sorted(self.sizes)]}
        if method == "GET" and url.endswith("/api/v1/models"):
            return {"models": [{"key": model, "size_bytes": size} for model, size in sorted(self.sizes.items())]}
        if method == "POST" and url.endswith("/api/v1/models/load"):
            return self._load(body)
        if method == "POST" and url.endswith("/api/v1/models/unload"):
            return self._unload(body)
        if method == "POST" and url.endswith("/v1/chat/completions"):
            return self._chat(body)
        raise AssertionError(f"unexpected request: {method} {url}")

    def _listing(self, model: str) -> dict:
        entry = {"id": model, "type": "llm", "state": "loaded" if model in self.loaded else "not-loaded"}
        if model in self.loaded:
            entry["loaded_context_length"] = self.loaded[model]["context"]
        capabilities = self.capabilities.get(model, ["tool_use"])
        if capabilities is not None:
            entry["capabilities"] = list(capabilities)
        return entry

    def _load(self, body: dict) -> dict:
        """A fault is one of:
        "refuse"        LM Studio answers with an error; nothing is loaded
        a number        the same, with that HTTP status
        "no-answer"     the request times out; nothing is loaded now, and `finish_load` can load it later
        an exception    the same, raising that exception
        "loads-anyway"  the request times out, and the model is already loaded
        "interrupt"     Ctrl+C while the request is in flight"""
        model = body["model"]
        context = body.get("context_length") or 4096
        self.requested.append(model)
        if model in self.pending:
            self.violations.append(f"asked to load {model} again while an earlier request for it had no answer")
        queued = self.load_faults.get(model)
        fault = queued.pop(0) if queued else None
        if fault == "refuse" or isinstance(fault, int):
            raise http_error(500 if fault == "refuse" else fault, b"insufficient system resources")
        if fault == "no-answer" or isinstance(fault, BaseException):
            self.pending[model] = context
            raise fault if isinstance(fault, BaseException) else TimeoutError("timed out")
        if fault == "interrupt":
            raise KeyboardInterrupt
        if model in self.loaded:
            self.violations.append(f"asked to load {model}, which is already loaded")
        instance = f"{model}#{next(self._instances)}"
        # An instance the run is never told of is not one it may unload.
        self.loaded[model] = {"context": context, "instance": instance, "ours": fault != "loads-anyway", "requested": True}
        self.history.append(("load", model, body.get("context_length")))
        self.after_load(model)
        if fault == "loads-anyway":
            raise TimeoutError("timed out")
        return {"instance_id": instance}

    def _unload(self, body: dict) -> dict:
        instance = body["instance_id"]
        for model, held in list(self.loaded.items()):
            if held["instance"] == instance:
                if not held["ours"]:
                    self.violations.append(f"unloaded {model}, which the run did not load")
                if model in self.unload_faults:
                    raise OSError("the model is busy")
                del self.loaded[model]
                self.history.append(("unload", model))
                return {}
        raise OSError(f"no instance {instance!r}")

    def _chat(self, body: dict) -> dict:
        model = body["model"]
        if model not in self.loaded:
            self.violations.append(f"sent a chat request to {model}, which is not loaded")
        self.chats.append((model, body["max_tokens"]))
        return {"choices": [{"finish_reason": self.finish_reasons.get(model, "stop"), "message": {"content": "ok"}}]}


def estimator(model: str, context, size_bytes):
    """An estimate that is simply the fake's file size, so a test's numbers are the plan's numbers."""
    if not size_bytes:
        raise memory.EstimateError(f"cannot estimate the memory of {model!r}")
    return memory.Estimate(size_bytes, "fake")


def reviewers_data(reviewers: list) -> dict:
    """A reviewers file's content. `reviewers` is a list of `(name, model, role)` or `(name, model, role, extra dict)`."""
    entries = []
    for item in reviewers:
        name, model, role, *extra = item
        entry = {"name": name, "model": model, "prompt": "review", "active": True, "type": [role],
                 "loadOnDemand": True, "contextLength": 8192}
        entry.update(extra[0] if extra else {})
        entries.append(entry)
    rubric = [{"name": "wrong-result", "level": "moderate", "score": 0.5, "definition": "Wrong data for valid input."}]
    return {"rubric": rubric, "reviewers": entries}


def config(reviewers: list):
    return validate_reviewers(reviewers_data(reviewers))


# The ticket's worked example: `gemma` calls and is also a reasoning reviewer; `llama` is a reasoning reviewer AND the
# classifier; `deepseek` is the verifier.
CALLER = "gemma"
EXAMPLE_SIZES = {"gemma": gib(8.95), "llama": gib(11.14), "deepseek": gib(10.57)}
EXAMPLE_REVIEWERS = [
    ("general", "gemma", "reasoning"),
    ("second", "llama", "reasoning"),
    ("verifier", "deepseek", "verifier"),
    ("classifier", "llama", "classifier"),
]
