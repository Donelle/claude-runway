"""
Passive, append-only usage log for memory-bank's `recall`/`remember` calls
-- a dedicated `~/.claude/claude-runway/memory-events.db`,
deliberately SEPARATE from `libs/savings_ledger.py`'s `savings.db`. That
file's schema is built around session-level TOKEN aggregates (a different
concern); this one is per-POINT access tracking (which memories get
recalled, how often, how soon after creation) -- mixing the two would couple
unrelated metric domains into one file/schema.

`forget` is deliberately NOT tracked here (see the issue) -- tracking it
would only matter alongside an autonomous-removal feature that doesn't exist
yet; today `forget` always requires explicit human confirm=True, so there's
nothing passive to observe.

There is also a SEPARATE, much simpler counter alongside the above:
`record_memory_metric()` below writes a plain per-call-attempt tally
(`metric_id="memory-bank"`, `event_type` in `("recall", "remember",
"forget")`) into `libs/metrics_lib.py`'s shared, generic `metrics.db` --
unlike this module's own rich per-point `memory_events` table, it carries no
`point_id`/`repo`/`kind`/`turn` detail, just "how many times was each tool
called." This is why `forget` DOES get counted there even though it's
excluded from `record_memory_event`/`memory-events.db` above: a plain call
count for `forget` costs nothing extra (no autonomous-removal feature is
needed to justify it, unlike the rich per-point log this module already
argues against for `forget`), and answering "how often is forget called"
is exactly what that counter exists to give `/cr-metrics`'s `memory-bank`
branch real data to read.

Why append-only INSERT, not an in-place counter on the Qdrant point itself:
mutating a point's payload (read-current-count, increment, write-back) is a
read-then-write race under concurrent access -- multiple projects/sessions
on the same machine can hit the shared memory-bank collection at close to
the same moment, and the read-modify-write cycle can lose updates. An
INSERT-per-event log has no such race: every write is independent, and any
rollup (most-recalled memories, memories never recalled, retrieval trend
over time) is computed later via GROUP BY, not maintained in place.

Session identity -- a real constraint, not a shortcut: this file is written
from `mcpservers/memory_bank_mcp_server.py`, an MCP server, which (unlike a hook)
has NO access to Claude Code's actual session_id -- see
`mcpservers/compress_mcp_server.py`'s `_attach_savings_metrics` docstring, which
documents the identical limitation for the local-compress server. A stdio
MCP server subprocess is spawned fresh per Claude Code session (one process
per session -- see `libs/qdrant_collection_hints.py`'s docstring for the
same observation), so the caller resolves one process-lifetime UUID at
import time via `libs/session_id_lib.py`'s `SessionIdStrategy.PROXY`
(rather than minting its own `uuid.uuid4().hex` inline)
and passes it in as `session_id` on every call here -- a documented proxy
for "this session," not Claude Code's own internal id.

`turn` is likewise caller-maintained (a plain in-process counter), not
computed in this module -- see the caller (`mcpservers/memory_bank_mcp_server.py`)
for why it increments once per tool CALL, not once per event row.

Follows this repo's small, function-based, dependency-light interface over
SQLite (same shape as `libs/cache_db.py`/`libs/qdrant_collection_hints.py`)
rather than an ORM -- swapping the backend later only touches this file.
`point_id` is stored in ONE canonical form: a lowercase, dashed
8-4-4-4-12 UUID. The same memory used to be logged two ways -- remember_point
mints `uuid.uuid4().hex` (32 hex characters, no dashes) while Qdrant returns
every point id dashed, which is what a recall row carries -- so a plain
`remember.point_id = recall.point_id` join matched nothing. `record_memory_event`
now normalizes at write time (`canonical_point_id`), in this one place so that
every caller is covered, including `transfer_memories`/`copy_memories`, which
mint dashed `uuid5` ids of their own. A file written before that is rewritten
once by `_connect()` (see `_POINT_ID_FORMAT_VERSION`). A reader that opens the
db read-only (`libs/memory_bank_report_lib.py`) never runs that rewrite, so it
still normalizes ids in its own SQL as a safety net for a file not yet migrated.

This is still a small v1 table with no general migration scaffold (unlike
`savings_ledger.py`); the single one-time rewrite above is gated by
`PRAGMA user_version` rather than a migrations map. Add that map (SCHEMA_VERSION
+ `_run_migrations`, following `savings_ledger.py`'s pattern) the first time a
second change is needed.
"""

import os
import re
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

import metrics_lib
from runway_defaults import UTC_TIMESTAMP_FORMAT


def tracking_enabled() -> bool:
    """
    Defaults to ON, unlike `savings_ledger.tracking_enabled()` (default OFF)
    -- deliberately different defaults for two different tradeoffs. The
    savings tracker's opt-in-only sibling variable
    (`CLAUDE_RUNWAY_PARSE_TRANSCRIPT_TOKENS`) parses full session
    transcripts, a real privacy/cost consideration; this log only ever
    stores ids/timestamps/kind/repo -- never a memory's `summary` or
    `description` text -- and costs one local SQLite INSERT, no network, no
    model call, no token cost. Still exposes an explicit opt-out for anyone
    who wants zero local telemetry from this server: set
    `CLAUDE_RUNWAY_TRACK_MEMORY_EVENTS` to a falsy value to disable.
    """
    raw = os.environ.get("CLAUDE_RUNWAY_TRACK_MEMORY_EVENTS")
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "false", "no")


def resolve_db_path() -> Path:
    """
    Same convention as `savings_ledger.resolve_db_path()`/
    `cache_db.resolve_cache_db_path()`: `CLAUDE_RUNWAY_MEMORY_EVENTS_DB` env
    var (absolute path) if set, else `~/.claude/claude-runway/memory-events.db`.
    A relative override is anchored to the home directory rather than left
    ambiguous against whichever process's cwd happened to be current --
    same reasoning as those two functions.
    """
    override = os.environ.get("CLAUDE_RUNWAY_MEMORY_EVENTS_DB")
    if override:
        path = Path(override).expanduser()
        if not path.is_absolute():
            path = Path.home() / path
        return path
    return Path.home() / ".claude" / "claude-runway" / "memory-events.db"


_VALID_EVENT_TYPES = ("recall", "remember")

# The simple metrics.db counter covers all THREE memory-bank
# tools (unlike _VALID_EVENT_TYPES above, which deliberately excludes
# "forget" for the rich memory_events table -- see this module's docstring
# for why the two lists differ).
_VALID_METRIC_EVENT_TYPES = ("recall", "remember", "forget")

# The two spellings of one UUID this log has ever carried: 32 hex
# characters with no dashes (what remember_point mints) and the dashed 8-4-4-4-12
# form (what Qdrant returns). Anchored with fullmatch, and deliberately NOT
# bare `uuid.UUID(...)`, which also accepts '{...}' and 'urn:uuid:' forms no
# path here produces -- and the one-time backfill in _connect() has to match
# exactly the set this recognizes, no more.
_HEX32_RE = re.compile(r"[0-9a-fA-F]{32}")
_DASHED_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")

# SQLite GLOB spelling of _HEX32_RE, for the backfill: 32 hex-digit classes.
_HEX32_GLOB = "[0-9a-fA-F]" * 32

# `PRAGMA user_version` value that means "point_id values have been rewritten
# to the canonical form". 0 (a file never versioned, or a brand-new one) runs
# the rewrite once; every connection after that skips it, so the per-event
# cost stays one integer read instead of a table scan (the point_id index
# cannot serve a length()/GLOB predicate).
_POINT_ID_FORMAT_VERSION = 1


def canonical_point_id(point_id) -> Optional[str]:
    """
    The one stored spelling of a point id: `None` stays `None`; a
    32-hex or dashed UUID, in either case, becomes the lowercase dashed form;
    anything else (an integer point id, or a short id that is not a memory)
    comes back as plain `str(point_id)`, unchanged. Never raises.
    """
    if point_id is None:
        return None
    text = str(point_id)
    if _HEX32_RE.fullmatch(text) or _DASHED_UUID_RE.fullmatch(text):
        return str(uuid.UUID(text))
    return text


def _connect() -> sqlite3.Connection:
    """
    Opens the db file and ensures its schema exists. If schema/index
    creation fails partway through (a locked/corrupt db file -- realistic
    here since every single event call re-runs these `CREATE TABLE IF NOT
    EXISTS`/`CREATE INDEX IF NOT EXISTS` statements), the connection this
    function already opened is explicitly closed before the error
    propagates -- otherwise a caller whose `try` only
    wraps the call to `_connect()` itself (as `record_memory_event` below
    does) would never get a handle back to close, leaking the open
    connection/file descriptor on every failed call.
    """
    db_path = resolve_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                point_id TEXT,
                repo TEXT,
                kind TEXT,
                summary_created_at REAL,
                event_timestamp TEXT NOT NULL,
                turn INTEGER NOT NULL,
                session_id TEXT NOT NULL,
                project TEXT
            )
            """
        )
        # Supports the "most-recalled memories"/"memories never recalled"
        # rollups the issue describes (GROUP BY point_id) and per-project/repo
        # aggregation -- created eagerly rather than waiting for a later
        # surfacing feature to add them, since ALTER-ing indexes onto a table
        # that may already hold rows is strictly more disruptive than creating
        # them alongside the table from day one.
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memory_events_point_id ON memory_events (point_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memory_events_repo ON memory_events (repo)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memory_events_event_type ON memory_events (event_type)")
        # One-time rewrite of rows logged before point_id was canonicalized at
        # write time: undashed 32-hex ids become lowercase dashed.
        # Only values that are EXACTLY 32 hex characters are touched, so other
        # tests'/fixtures' short non-UUID ids are left alone. The rewrite and
        # the version bump share one transaction (`with conn:` commits both or
        # rolls both back), and the UPDATE is idempotent, so two sessions
        # migrating at once, or a re-run after an interrupted one, is harmless.
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version < _POINT_ID_FORMAT_VERSION:
            with conn:
                conn.execute(
                    "UPDATE memory_events SET point_id = LOWER("
                    "SUBSTR(point_id, 1, 8) || '-' || SUBSTR(point_id, 9, 4) || '-' || "
                    "SUBSTR(point_id, 13, 4) || '-' || SUBSTR(point_id, 17, 4) || '-' || "
                    "SUBSTR(point_id, 21)) "
                    "WHERE LENGTH(point_id) = 32 AND point_id GLOB ?",
                    (_HEX32_GLOB,),
                )
                conn.execute(f"PRAGMA user_version = {_POINT_ID_FORMAT_VERSION}")
    except sqlite3.Error:
        conn.close()
        raise
    return conn


def record_memory_event(
    event_type: str,
    point_id: Optional[str],
    repo: Optional[str],
    kind: Optional[str],
    summary_created_at: Optional[float],
    session_id: str,
    project: Optional[str],
    turn: int,
) -> None:
    """
    Append one row, with `point_id` stored in its canonical spelling
    (`canonical_point_id`). Raises ValueError for an event_type outside
    ("recall", "remember") -- that's always a caller bug (this module is
    only ever invoked by this repo's own two call sites), not a runtime
    condition worth failing open over.

    Everything else fails OPEN: a write failure here (unwritable/locked/
    corrupt db file) is caught and logged to stderr, never raised -- by the
    time this runs, the actual `remember`/`recall` operation this event
    describes has already succeeded, and a broken passive usage log must
    never turn that into a reported tool failure. Same fail-open philosophy
    as `libs/qdrant_collection_hints.py`'s `set_cached_description`.
    """
    if event_type not in _VALID_EVENT_TYPES:
        raise ValueError(f"Unknown event_type {event_type!r}. Valid values: {_VALID_EVENT_TYPES}.")
    # `conn` is closed in a `finally`, not just after a
    # successful `with conn:` block -- `with conn:` only manages the
    # transaction (commit/rollback), it does NOT close the connection
    # itself, and a failure INSIDE that block (e.g. "database is locked"
    # mid-insert) re-raises past a bare post-block conn.close() line,
    # leaking the connection exactly like an unclosed _connect() failure
    # would.
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _connect()
        with conn:
            conn.execute(
                "INSERT INTO memory_events "
                "(event_type, point_id, repo, kind, summary_created_at, event_timestamp, turn, session_id, project) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event_type,
                    canonical_point_id(point_id),
                    repo,
                    kind,
                    summary_created_at,
                    time.strftime(UTC_TIMESTAMP_FORMAT, time.gmtime()),
                    turn,
                    session_id,
                    project,
                ),
            )
    except (sqlite3.Error, OSError) as e:
        print(f"[claude-runway] could not log memory event ({event_type}): {e}", file=sys.stderr)
    finally:
        if conn is not None:
            conn.close()


def record_memory_metric(event_type: str, session_id: Optional[str] = None) -> None:
    """
    Append a plain per-call-attempt tally into `metrics.db` (via
    `libs/metrics_lib.py`'s shared `MetricsStore`) -- `metric_id="memory-bank"`,
    this `event_type`, `value=1`, no metadata. Deliberately separate from
    `record_memory_event`/`memory-events.db` above (see this module's
    docstring): this is a plain call-count for `/cr-metrics`'s `memory-bank`
    branch to read, not the rich per-point access log that function
    already provides.

    event_type must be one of `_VALID_METRIC_EVENT_TYPES` ("recall",
    "remember", "forget") -- raises ValueError otherwise, same fail-loud-on-
    caller-bug convention as `record_memory_event`'s own `_VALID_EVENT_TYPES`
    check (this module is only ever invoked by this repo's own three call
    sites in mcpservers/memory_bank_mcp_server.py). Note this set is intentionally
    WIDER than `_VALID_EVENT_TYPES` -- "forget" is valid here even though
    `record_memory_event` rejects it, because a plain call count carries none
    of the "autonomous removal" concern that excludes forget from the richer
    per-point log.

    Counts every CALL ATTEMPT, not just a successful remember/recall/forget
    -- callers must invoke this unconditionally for every tool invocation
    (including one that goes on to hit a validation error, an embedding
    mismatch, or returns zero results), matching the existing `turn`
    counter's philosophy in mcpservers/memory_bank_mcp_server.py: a counter meant
    to answer "how often is this called" undercounts if it silently skips
    failed attempts.

    Does NOT self-gate on `tracking_enabled()` -- same convention
    `record_memory_event` above already establishes: the caller (which
    already resolves `tracking_enabled()` once per call, into a local
    `tracking`/`turn` pair) is responsible for only calling this when
    tracking is enabled. This is what "shares the existing
    CLAUDE_RUNWAY_TRACK_MEMORY_EVENTS opt-out, no separate switch" means in
    practice -- there is no second env var to check here.

    Fails OPEN on any underlying write failure -- `MetricsStore.increment()`
    (really `MetricsStore.record()`) already catches every write failure
    itself (unwritable/locked/corrupt db file, non-finite value) and logs to
    stderr, returning False rather than raising (see libs/metrics_lib.py's
    own docstring) -- so there is nothing further to catch here; a broken
    metrics.db must never turn into a reported failure for the actual
    remember/recall/forget call this tally describes.
    """
    if event_type not in _VALID_METRIC_EVENT_TYPES:
        raise ValueError(
            f"Unknown event_type {event_type!r}. Valid values: {_VALID_METRIC_EVENT_TYPES}."
        )
    metrics_lib.MetricsStore().increment(
        metric_id="memory-bank", event_type=event_type, session_id=session_id
    )
