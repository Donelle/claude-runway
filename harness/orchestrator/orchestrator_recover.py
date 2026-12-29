"""Adds to the harness database what a killed session's reviewer could not: its requests, from the relay's record.

A reviewer holds its requests in memory and writes them when its run closes, so a session that was timed out or stopped
leaves the database with nothing. Its record (`harness/pi/relay.py`) has every request and reply. This writes them with
the reviewer's own writer, at the record's times, as one run whose `source` is `SOURCE`, filed under the repository,
diff range and branch every harness session reviews.

What the record cannot say is left empty: which chunk a request was for, how long each lookup took, the findings, the
understand stage's answers (and its figures in the metrics store), whether a reply could be read, why a saved answer was
refused and whether the model was asked again. A lookup that cut its own result is not marked as cut, and a result there
was no room to show was never sent, so it has size 0 and is not marked as an error.

Only call it when no session's container is left: a write from the host while a container writes the database has
damaged it.
"""

import contextlib
import copy
import json
import os
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, Optional

_HARNESS = Path(__file__).resolve().parents[1]
for _directory in (_HARNESS.parent / "libs", _HARNESS / "pi"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import openai_lib  # noqa: E402
import pi_driver  # noqa: E402
import relay  # noqa: E402
import reviewer_db_lib  # noqa: E402
from classifier_reviewer_lib import _probability  # noqa: E402
from codebase_reviewer_config_lib import STAGE_CLASSIFIER, STAGE_REASONING, STAGE_VERIFIER, ConfigError, validate_reviewers  # noqa: E402
from orchestrator_pipeline import RECORD_SUFFIX  # noqa: E402
from reasoning_reviewer_lib import prompt_hash_of  # noqa: E402
from reviewer_native_tools_lib import OFF_MENU, read_sent_result, sent_chars  # noqa: E402

SOURCE = "relay-record"  # `runs.source` of a run written here
METRICS_FILE_NAME = "metrics.db"  # beside the harness database, where the containers write their reviews' events too
_METRICS_ENV_VAR = "CLAUDE_RUNWAY_METRICS_DB"


@dataclass(frozen=True)
class Recovered:
    review: str
    stage: str
    reviewer: str
    requests: int
    run_id: str


def _object(text: object) -> dict:
    try:
        data = json.loads(str(text or ""))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _reply(body: object) -> Optional[dict]:
    """The reply a record's body holds. A streamed one is put together from its pieces; None for a stream LM Studio ended
    with an error event, which it sends after answering 200."""
    whole = _object(body)
    pieces = [line[len("data:"):].strip() for line in body.splitlines() if line.startswith("data:")] if isinstance(body, str) else []
    if whole or not pieces:
        return whole
    content: list = []
    thinking: dict = {}
    calls: dict = {}
    usage = finish = None
    for line in pieces:
        piece = _object(line)
        if "error" in piece:
            return None
        usage = piece.get("usage") or usage
        choices = piece.get("choices")
        if not choices:
            continue
        finish = choices[0].get("finish_reason") or finish
        delta = json.loads(json.dumps(choices[0].get("delta") or {}), object_hook=lambda fields: SimpleNamespace(**fields))
        openai_lib._pieces_of(delta, thinking, content, calls)
    tool_calls = [{"id": call["id"], "function": {"name": call["name"], "arguments": "".join(call["arguments"])}}
                  for _index, call in sorted(calls.items())]
    message = {"content": "".join(content), "tool_calls": tool_calls}
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage}


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _messages(body: dict) -> list:
    return [m for m in body.get("messages") or [] if isinstance(m, dict)]


def _calls(message: dict) -> list:
    return [c for c in message.get("tool_calls") or [] if isinstance(c, dict) and isinstance(c.get("function"), dict)]


def _setup(asked_for: dict, tools_sent: bool) -> tuple:
    """The session's reviewer, and what its requests are recorded under, as its own stage passes it: a report groups times
    by these, so a request loaded here joins the ones the reviewer wrote itself."""
    config = validate_reviewers(copy.deepcopy(asked_for["reviewers"]), path="the session's reviewers")
    reviewer = config.reviewers[0]
    stage = asked_for["stage"]
    check = None if stage == STAGE_CLASSIFIER else config.stuck_check
    reasoning = stage == STAGE_REASONING
    reply_format = reviewer.reply_format if reasoning else {STAGE_VERIFIER: "json", STAGE_CLASSIFIER: "probability"}.get(stage)
    return reviewer, {"reply_format": reply_format, "translator": reviewer.translator if reasoning else None,
                      "prompt_hash": prompt_hash_of(reviewer, tools_sent and stage != STAGE_CLASSIFIER),
                      "settings": reviewer.settings_text(check)}


def _menus(bodies: list) -> list:
    """For each request, the tools its conversation was ever offered. The reviewer records a call by its name when the tool
    is on that menu, also on a request that no longer offers it (the lookups are used up)."""
    def conversation(body: dict) -> str:
        opening = []
        for message in _messages(body):
            if message.get("role") == "assistant":
                break
            opening.append(message)
        return json.dumps(opening, sort_keys=True)

    menus: dict = {}
    keys = [conversation(body) for body in bodies]
    for key, body in zip(keys, bodies, strict=True):
        menus.setdefault(key, set()).update(
            _text((t.get("function") or {}).get("name")) for t in body.get("tools") or [] if isinstance(t, dict))
    return [menus[key] for key in keys]


def _finish(request, reply: dict, message: dict, stage: str) -> None:
    """Closes a recorded request as its stage does: a classifier records the probability it read, or that there was none,
    and every other stage the reply's text."""
    response = json.loads(json.dumps(reply), object_hook=lambda fields: SimpleNamespace(**fields))
    usage = openai_lib._usage_from(SimpleNamespace(usage=reply.get("usage"), stats=reply.get("stats")))
    if stage != STAGE_CLASSIFIER:
        request.finish(_text(message.get("content")), usage=usage)
        return
    value, kind, _detail = openai_lib.probability_from(response)
    if value is None:
        request.finish(None, failure_kind=kind, usage=usage)
        request.problem("the reply gave no probability")
    else:
        request.finish(_probability(value), usage=usage)


def _already_written(database: Path, review_id: str, stage: str, reviewer: str) -> bool:
    """True when the reviewer wrote this session's requests itself (its run closed, and the session failed after that)."""
    with contextlib.closing(sqlite3.connect(database.resolve().as_uri() + "?mode=rw", uri=True)) as connection:
        rows = connection.execute("SELECT DISTINCT runs.settings FROM requests JOIN runs ON runs.id = requests.run_id "
                                  "WHERE requests.reviewer = ? AND requests.stage = ?", (reviewer, stage)).fetchall()
    return any(_object(settings).get("review_id") == review_id for (settings,) in rows)


@contextlib.contextmanager
def _harness_metrics(database: Path) -> Iterator[None]:
    """A closing run also adds an event to the metrics store: the harness's, never the person's own under `~/.claude`."""
    before = os.environ.get(_METRICS_ENV_VAR)
    os.environ[_METRICS_ENV_VAR] = str(database.parent / METRICS_FILE_NAME)
    try:
        yield
    finally:
        if before is None:
            del os.environ[_METRICS_ENV_VAR]
        else:
            os.environ[_METRICS_ENV_VAR] = before


def _write(database: Path, machine_url: str, asked_for: dict, result: dict, calls: list) -> Optional[str]:
    """Writes one session's run; its ID, or None when the database did not take it."""
    stage, reviewer = asked_for["stage"], asked_for["reviewer"]
    started = calls[0][0]["at"]
    lines = [line for pair in calls for line in pair if line is not None]
    ended = max(result.get("ended_at") or 0.0, *(line["at"] for line in lines))
    now = [started]  # the recorder reads the time from here, so each row has the time the record gives it
    recorder = reviewer_db_lib.RunRecorder(source=SOURCE, review_type=stage, settings={"review_id": asked_for["review_id"]},
                                           repo=pi_driver.C_REPO, base_ref=pi_driver.changesets.BASE_REF,
                                           head_ref=pi_driver.changesets.HEAD_REF,
                                           branch=pi_driver.changesets.HEAD_REF,  # what git calls a checked-out tag
                                           lmstudio_url=machine_url, db_path=database, clock=lambda: now[0],
                                           count_understanding=False)
    bodies = [_object(request.get("body")) for request, _answer in calls]
    tools_sent = any(body.get("tools") for body in bodies)
    configured, setup = _setup(asked_for, tools_sent)
    # What came back from each lookup: it is sent to the model in a later request.
    results = {m.get("tool_call_id"): _text(m.get("content")) for body in bodies for m in _messages(body) if m.get("role") == "tool"}
    for (asked, answer), body, menu in zip(calls, bodies, _menus(bodies), strict=True):
        messages = _messages(body)
        rounds = sum(1 for m in messages if m.get("role") == "assistant" and _calls(m))
        now[0] = asked["at"]
        request = recorder.request(reviewer=reviewer, role=stage, model=_text(body.get("model")) or asked_for["model"],
                                   prompt_chars=sent_chars(messages, body.get("tools")), **setup)
        offered = {_text((t.get("function") or {}).get("name")) for t in body.get("tools") or [] if isinstance(t, dict)}
        if offered or rounds:  # the request that had to answer is sent no tools
            request.tool_round(rounds, limit_hit=bool(rounds) and not offered)
        now[0] = ended if answer is None else answer["at"]
        reply = _reply(answer.get("body")) if answer and answer["event"] == relay.REPLY and answer.get("status") == 200 else None
        if reply is None:
            gave_up = result.get("stopped_by") == "timeout" if answer is None else answer.get("caller_gave_up")
            # A 200 with no reply to read is a stream that carried an error: the request was refused or dropped.
            refused = answer is not None and answer["event"] == relay.REPLY and answer.get("status") in (200, 400)
            request.finish(None, failure_kind="bad_request" if refused else "timeout" if gave_up else None)
            continue
        choices = reply.get("choices") or [{}]
        message = choices[0].get("message") or {}
        for call in _calls(message):
            if call.get("id") in results:
                size, shown, error = read_sent_result(results[call["id"]], configured.max_tool_calls)
                name = _text(call["function"].get("name"))
                request.tool_call(name if name in menu else OFF_MENU, size, error=error, round_number=rounds + 1,
                                  shown_chars=shown)
        _finish(request, reply, message, stage)
    recorder.add_stage(stage, started, ended, (asked_for["model"],))
    now[0] = ended
    how = _text(result.get("stopped_by")) or "unknown"
    with _harness_metrics(database):
        recorder.close(reviewer_db_lib.INCOMPLETE,
                       error=f"the session ended ({how}) before the reviewer saved its run; added from the relay's record")
    with contextlib.closing(sqlite3.connect(database.resolve().as_uri() + "?mode=rw", uri=True)) as connection:
        written = connection.execute("SELECT 1 FROM runs WHERE id = ?", (recorder.run_id,)).fetchone()
    return recorder.run_id if written else None


def _to_add(result: object) -> bool:
    """A session with no review result whose record holds requests. No counts: nothing is known to have been sent, or the
    record is not complete."""
    return isinstance(result, dict) and not result.get("results") and bool((result.get("relay_counts") or {}).get("requests"))


def _sessions(findings: Path) -> list:
    return sorted(Path(findings).glob("**/sessions/*.json"))


def waiting(findings: Path) -> tuple:
    """The file names of the sessions whose requests `recover` would look to add. A file that cannot be read is one of them."""
    names = []
    for path in _sessions(findings):
        try:
            needed = _to_add(json.loads(path.read_text(encoding="utf-8"))["result"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            needed = True
        if needed:
            names.append(path.name)
    return tuple(names)


def recover(findings: Path, database: Path, machine_url: str) -> tuple:
    """`(added, problems)` for the sessions saved under `findings` that have no review result and whose record holds
    requests the database does not. `machine_url` is LM Studio as the containers reach it, which says which machine ran
    the models. One session that cannot be added is a problem and the others still are."""
    added: list = []
    problems: list = []
    database = Path(database)
    for path in _sessions(findings):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            asked_for, result = data["request"], data["result"]
            if not _to_add(result):
                continue
            calls = relay.reviewer_calls(path.with_suffix(RECORD_SUFFIX).read_text(encoding="utf-8"))
            who = (asked_for["review"], asked_for["stage"], asked_for["reviewer"])
            if not calls or _already_written(database, asked_for["review_id"], who[1], who[2]):
                continue
            run_id = _write(database, machine_url, asked_for, result, calls)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, sqlite3.Error, ConfigError) as exc:
            problems.append(f"{path.name}: its requests were not added to the database ({type(exc).__name__}: {exc})")
            continue
        if run_id is None:
            problems.append(f"{path.name}: the database did not take its requests")
        else:
            added.append(Recovered(*who, len(calls), run_id))
    return tuple(added), tuple(problems)
