"""Adds to the harness database what a killed session's reviewer could not: its requests, from the relay's record.

A reviewer holds its requests in memory and writes them when its run closes, so a session that was timed out or stopped
leaves the database with nothing. Its record (`harness/pi/relay.py`) has every request and reply. This writes them with
the reviewer's own writer, at the record's times, as one run whose `source` is `SOURCE`, filed under the repository,
diff range and branch every harness session reviews.

What the record cannot say is left empty: which chunk a request was for, how long each lookup took, the findings, the
understand stage's answers, and whether a reply could be read.

Only call it when no session's container is left: a write from the host while a container writes the database has
damaged it.
"""

import contextlib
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
from orchestrator_pipeline import RECORD_SUFFIX  # noqa: E402
from reviewer_native_tools_lib import OFF_MENU  # noqa: E402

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


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _messages(body: dict) -> list:
    return [m for m in body.get("messages") or [] if isinstance(m, dict)]


def _calls(message: dict) -> list:
    return [c for c in message.get("tool_calls") or [] if isinstance(c, dict) and isinstance(c.get("function"), dict)]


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
                                           lmstudio_url=machine_url, db_path=database, clock=lambda: now[0])
    bodies = [_object(request.get("body")) for request, _answer in calls]
    # What came back from each lookup: it is sent to the model in a later request.
    results = {m.get("tool_call_id"): _text(m.get("content")) for body in bodies for m in _messages(body) if m.get("role") == "tool"}
    for (asked, answer), body in zip(calls, bodies, strict=True):
        messages = _messages(body)
        rounds = sum(1 for m in messages if m.get("role") == "assistant" and _calls(m))
        chars = sum(len(_text(m.get("content"))) + sum(len(_text(c["function"].get("arguments"))) for c in _calls(m))
                    for m in messages)
        now[0] = asked["at"]
        request = recorder.request(reviewer=reviewer, role=stage, model=_text(body.get("model")) or asked_for["model"],
                                   prompt_chars=chars)
        offered = {_text((t.get("function") or {}).get("name")) for t in body.get("tools") or [] if isinstance(t, dict)}
        if offered or rounds:  # the request that had to answer is sent no tools
            request.tool_round(rounds, limit_hit=bool(rounds) and not offered)
        now[0] = ended if answer is None else answer["at"]
        reply = _object(answer.get("body")) if answer and answer["event"] == relay.REPLY and answer.get("status") == 200 else None
        if reply is None:
            gave_up = result.get("stopped_by") == "timeout" if answer is None else answer.get("caller_gave_up")
            refused = answer is not None and answer.get("status") == 400
            request.finish(None, failure_kind="bad_request" if refused else "timeout" if gave_up else None)
            continue
        choices = reply.get("choices") or [{}]
        message = choices[0].get("message") or {}
        for call in _calls(message):
            if call.get("id") in results:
                content = results[call["id"]]
                name = _text(call["function"].get("name"))
                request.tool_call(name if name in offered else OFF_MENU, len(content), error=content.startswith("error:"),
                                  round_number=rounds + 1, shown_chars=len(content))
        usage = openai_lib._usage_from(SimpleNamespace(usage=reply.get("usage"), stats=reply.get("stats")))
        request.finish(_text(message.get("content")), usage=usage)
    recorder.add_stage(stage, started, ended, (asked_for["model"],))
    now[0] = ended
    how = _text(result.get("stopped_by")) or "unknown"
    with _harness_metrics(database):
        recorder.close(reviewer_db_lib.INCOMPLETE,
                       error=f"the session ended ({how}) before the reviewer saved its run; added from the relay's record")
    with contextlib.closing(sqlite3.connect(database.resolve().as_uri() + "?mode=rw", uri=True)) as connection:
        written = connection.execute("SELECT 1 FROM runs WHERE id = ?", (recorder.run_id,)).fetchone()
    return recorder.run_id if written else None


def recover(findings: Path, database: Path, machine_url: str) -> tuple:
    """`(added, problems)` for the sessions saved under `findings` that have no review result and whose record holds
    requests the database does not. `machine_url` is LM Studio as the containers reach it, which says which machine ran
    the models. One session that cannot be added is a problem and the others still are."""
    added: list = []
    problems: list = []
    database = Path(database)
    for path in sorted(Path(findings).glob("**/sessions/*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            asked_for, result = data["request"], data["result"]
            # No counts: nothing is known to have been sent, or the record is not complete.
            if not isinstance(result, dict) or result.get("results") or not (result.get("relay_counts") or {}).get("requests"):
                continue
            calls = relay.reviewer_calls(path.with_suffix(RECORD_SUFFIX).read_text(encoding="utf-8"))
            who = (asked_for["review"], asked_for["stage"], asked_for["reviewer"])
            if not calls or _already_written(database, asked_for["review_id"], who[1], who[2]):
                continue
            run_id = _write(database, machine_url, asked_for, result, calls)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, sqlite3.Error) as exc:
            problems.append(f"{path.name}: its requests were not added to the database ({type(exc).__name__}: {exc})")
            continue
        if run_id is None:
            problems.append(f"{path.name}: the database did not take its requests")
        else:
            added.append(Recovered(*who, len(calls), run_id))
    return tuple(added), tuple(problems)
