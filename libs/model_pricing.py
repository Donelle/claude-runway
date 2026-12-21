"""
Anthropic's per-token API rates, for the savings tracker's reference rate card
and its model comparison (libs/savings_ledger.py).

No rate is written in this file. They are read from Anthropic's pricing page and
kept in the cache database (libs/cache_db.py): `current_rates` returns the
cached copy and first reads the page again when that copy is more than
REFRESH_AFTER_DAYS old. With no copy and no way to read the page there are no
rates, and the views say so instead of showing figures from anywhere else.

The rates are only ever shown as they are, or used to form a ratio between two
models. Nothing here returns what a session or a day cost: a Claude subscription
is not billed per token, and an API account may have its own terms, so a total
would claim a bill that may not exist.
"""

import os
import re
import time
from typing import NamedTuple, Optional

# Sibling libs module, see savings_ledger's imports. cache_db and urllib are
# imported where they are used: savings_ledger imports this module, and the
# compress hook imports savings_ledger on every tool call.
from runway_defaults import UTC_TIMESTAMP_FORMAT

RATES_SOURCE = "Anthropic API"
RATES_URL = "https://platform.claude.com/docs/en/about-claude/pricing"
# The same page as markdown, which is what gets parsed.
RATES_MARKDOWN_URL = RATES_URL + ".md"

# Set to 0, false or no to stop the pricing page being read; a cached copy is
# still used.
FETCH_RATES_ENV = "CLAUDE_RUNWAY_FETCH_RATES"

REFRESH_AFTER_DAYS = 7
# After a failed read, wait this long before trying again, so an offline machine
# does not wait for the network on every view.
RETRY_AFTER_SECONDS = 3600
FETCH_TIMEOUT_SECONDS = 10
_MAX_PAGE_BYTES = 2_000_000

# A request whose whole prompt (fresh input + cache reads + cache writes) is over
# this is priced at a model's long-context tier, when it has one. It stays in code
# because requests are sorted into the two sizes when a session is recorded, which
# may be before any rates have been read. A page tier with another threshold is
# not used (see parse_pricing_page).
LONG_CONTEXT_TOKENS = 100_000

# The four counters of a transcript's `message.usage`, under the short names the
# savings tracker uses. They add up to the tokens processed.
TOKEN_FIELDS = ("input", "output", "cache_read", "cache_write")

# A "bucket" is a dict with TOKEN_FIELDS plus "cache_write_1h": the part of
# "cache_write" written to the one-hour cache, which has its own rate (the rest
# is five-minute). For the part of each that came from long-context requests it
# has the same keys prefixed "long_".
BUCKET_FIELDS = TOKEN_FIELDS + ("cache_write_1h",)


class Rates(NamedTuple):
    """USD per 1M tokens."""
    input: float
    cache_read: float
    cache_write_5m: float
    cache_write_1h: float
    output: float


class RateCard(NamedTuple):
    """The cached rates. `rates` is in the page's order; `long_rates` holds the
    models with a second tier; `unlisted` the models the page marks retired or
    limited-availability; `fetched` the date the page was read."""
    rates: dict
    long_rates: dict
    unlisted: frozenset
    fetched: str


_DATE_SUFFIX = re.compile(r"-\d{8}$")
_CONTEXT_TAG = re.compile(r"\[[^\]]*\]$")


def normalize_model(model: Optional[str]) -> str:
    """A transcript's `message.model` reduced to its base model: lowercase, a
    trailing context-window tag ("[1m]") and a trailing -YYYYMMDD snapshot date
    removed. "" for a missing name."""
    if not isinstance(model, str):
        return ""
    name = _CONTEXT_TAG.sub("", model.strip().lower())
    return _DATE_SUFFIX.sub("", name)


# ---------------------------------------------------------------------------
# Reading the pricing page
# ---------------------------------------------------------------------------

# The table's column headers, lowercased. Columns are found by name, so a
# reordered table still reads correctly and a renamed one is refused.
_MODEL_HEADER = "model"
_RATE_HEADERS = {
    "input": "base input tokens",
    "cache_read": "cache hits and refreshes",
    "cache_write_5m": "5m cache writes",
    "cache_write_1h": "1h cache writes",
    "output": "output tokens",
}
_PRICE = re.compile(r"^\$(\d+(?:\.\d+)?)\s*/\s*MTok(?:\s*<sup>\d+</sup>)?$")
_TIER = re.compile(r"\(for prompts (up to|over) ([\d,]+) tokens\)", re.IGNORECASE)


def _cells(line: str) -> list:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_pricing_page(text: str) -> Optional[list]:
    """
    The rows of the "Model pricing" table as (model, tier, Rates, listed), tier
    "default" or "long", in page order. None unless every row of the table reads
    as a model with five positive prices: a half-understood table must not
    replace a good cached one. A long tier whose threshold is not
    LONG_CONTEXT_TOKENS leaves its whole model out, so it shows as unpriced.
    """
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip().lower() == "## model pricing")
        head = next(i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("|"))
    except StopIteration:
        return None
    headers = [h.lower() for h in _cells(lines[head])]
    try:
        model_at = headers.index(_MODEL_HEADER)
        columns = {field: headers.index(name) for field, name in _RATE_HEADERS.items()}
    except ValueError:
        return None

    rows: list = []
    unusable: set = set()
    seen: set = set()
    for line in lines[head + 2:]:  # +2 skips the header and its separator
        if not line.lstrip().startswith("|"):
            break
        cells = _cells(line)
        if len(cells) != len(headers):
            return None
        label = cells[model_at]
        name = label.split(" (")[0].strip()
        if not name.startswith("Claude "):
            return None
        model = re.sub(r"[\s.]+", "-", name.lower())
        tier = "default"
        size = _TIER.search(label)
        if size:
            if int(size.group(2).replace(",", "")) != LONG_CONTEXT_TOKENS:
                unusable.add(model)
            if size.group(1).lower() == "over":
                tier = "long"
        prices = {}
        for field, at in columns.items():
            match = _PRICE.match(cells[at])
            if not match or float(match.group(1)) <= 0:
                return None
            prices[field] = float(match.group(1))
        if (model, tier) in seen:
            return None
        seen.add((model, tier))
        note = label.lower()
        listed = "retired" not in note and "limited availability" not in note
        rows.append((model, tier, Rates(**prices), listed))
    rows = [r for r in rows if r[0] not in unusable]
    return rows if len({r[0] for r in rows}) >= 3 else None


def _fetch_page() -> Optional[str]:
    """The pricing page's markdown, or None. Never raises."""
    try:
        import urllib.request

        request = urllib.request.Request(RATES_MARKDOWN_URL, headers={"User-Agent": "claude-runway"})
        with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_SECONDS) as response:
            declared = response.headers.get("Content-Length")
            body = response.read(_MAX_PAGE_BYTES + 1)
        # A sized read returns a short body without raising when the connection
        # drops, and a table cut off between rows would still parse.
        if declared is not None and len(body) != int(declared):
            return None
        return body.decode("utf-8") if len(body) <= _MAX_PAGE_BYTES else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------

_RATES_DDL = """
    CREATE TABLE IF NOT EXISTS model_rates (
        model TEXT NOT NULL,
        tier TEXT NOT NULL,
        position INTEGER NOT NULL,
        input REAL NOT NULL,
        cache_read REAL NOT NULL,
        cache_write_5m REAL NOT NULL,
        cache_write_1h REAL NOT NULL,
        output REAL NOT NULL,
        listed INTEGER NOT NULL,
        PRIMARY KEY (model, tier)
    )
"""
# One row: when the cached rates were read, and when a read was last tried.
_FETCH_DDL = """
    CREATE TABLE IF NOT EXISTS model_rates_fetch (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        fetched_at TEXT,
        attempted_at REAL NOT NULL DEFAULT 0
    )
"""


def _connect():
    import cache_db

    conn = cache_db.connect()
    conn.execute(_RATES_DDL)
    conn.execute(_FETCH_DDL)
    return conn


def _read(conn) -> tuple:
    """(RateCard or None, fetched_at, attempted_at), from one read transaction so
    the rates and their date belong together."""
    conn.execute("BEGIN")
    try:
        meta = conn.execute("SELECT fetched_at, attempted_at FROM model_rates_fetch WHERE id = 1").fetchone()
        found = conn.execute(
            "SELECT model, tier, input, cache_read, cache_write_5m, cache_write_1h, output, listed "
            "FROM model_rates ORDER BY position"
        ).fetchall()
    finally:
        conn.execute("COMMIT")
    fetched_at, attempted_at = meta or (None, 0)
    if not found or not fetched_at:
        return None, fetched_at, attempted_at
    rates, long_rates, unlisted = {}, {}, set()
    for model, tier, *prices, listed in found:
        (long_rates if tier == "long" else rates)[model] = Rates(*prices)
        if not listed:
            unlisted.add(model)
    return RateCard(rates, long_rates, frozenset(unlisted), fetched_at[:10]), fetched_at, attempted_at


def _store(conn, rows: list, fetched_at: str) -> None:
    with conn:
        conn.execute("DELETE FROM model_rates")
        for position, (model, tier, rates, listed) in enumerate(rows):
            conn.execute(
                "INSERT INTO model_rates (model, tier, position, input, cache_read, cache_write_5m, "
                "cache_write_1h, output, listed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (model, tier, position, *rates, int(listed)),
            )
        conn.execute("UPDATE model_rates_fetch SET fetched_at = ? WHERE id = 1", (fetched_at,))


def _age_days(fetched_at: str, now: float) -> float:
    import calendar

    return (now - calendar.timegm(time.strptime(fetched_at, UTC_TIMESTAMP_FORMAT))) / 86400


def _fetch_allowed() -> bool:
    return os.environ.get(FETCH_RATES_ENV, "").strip().lower() not in ("0", "false", "no")


def current_rates(now: Optional[float] = None) -> Optional[RateCard]:
    """
    The cached rate card, reading the pricing page first when there is none or it
    is older than REFRESH_AFTER_DAYS (at most one attempt per
    RETRY_AFTER_SECONDS). A read that fails or does not parse keeps the cached
    copy, however old: its date says how old. None when there are no rates at
    all. Never raises -- the savings views work without rates.
    """
    now = time.time() if now is None else now
    try:
        conn = _connect()
        try:
            card, fetched_at, attempted_at = _read(conn)
            stale = card is None or _age_days(fetched_at, now) > REFRESH_AFTER_DAYS
            if not stale or not _fetch_allowed() or 0 <= now - attempted_at < RETRY_AFTER_SECONDS:
                return card
            try:
                with conn:
                    conn.execute("INSERT OR IGNORE INTO model_rates_fetch (id) VALUES (1)")
                    conn.execute("UPDATE model_rates_fetch SET attempted_at = ? WHERE id = 1", (now,))
                text = _fetch_page()
                rows = parse_pricing_page(text) if text else None
                if not rows:
                    return card
                _store(conn, rows, time.strftime(UTC_TIMESTAMP_FORMAT, time.gmtime(now)))
                return _read(conn)[0]
            except Exception:
                return card  # e.g. another writer holds the database
        finally:
            conn.close()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------

def bucket_tokens(bucket: dict) -> int:
    """All the tokens in a bucket. The "long_" and "cache_write_1h" keys are
    parts of the plain ones, so they are not added again."""
    return sum(int(bucket.get(f, 0) or 0) for f in TOKEN_FIELDS)


def _cost(tokens: dict, rates: Rates) -> float:
    one_hour = tokens["cache_write_1h"]
    return (tokens["input"] * rates.input + tokens["output"] * rates.output
            + tokens["cache_read"] * rates.cache_read
            + (tokens["cache_write"] - one_hour) * rates.cache_write_5m + one_hour * rates.cache_write_1h)


def _weight(bucket: dict, model: str, card: RateCard) -> float:
    """A bucket's tokens weighted by `model`'s rates, each part at its tier. Only
    meaningful divided by another weight -- see compare_models."""
    normal = card.rates[model]
    long_tier = card.long_rates.get(model, normal)
    long = {f: int(bucket.get("long_" + f, 0) or 0) for f in BUCKET_FIELDS}
    short = {f: int(bucket.get(f, 0) or 0) - long[f] for f in BUCKET_FIELDS}
    return _cost(short, normal) + _cost(long, long_tier)


def shown_models(card: RateCard, rows: list) -> list:
    """The card's models that the views list, in card order. One the pricing page
    marks retired or limited-availability is listed only when it ran."""
    ran = {r["model"] for r in rows}
    return [m for m in card.rates if m not in card.unlisted or m in ran]


def compare_models(rows: list, card: RateCard) -> dict:
    """What the same tokens would cost on each priced model, relative to what they
    cost on the models that actually ran. `rows` are buckets with a "model" key.

    Returns {"ratios": {model: ratio or None}, "unpriced_models": [...],
    "unpriced_tokens": n}. Rows of a model with no rate are left out of both
    sides of every ratio, because their actual cost is unknown, and are reported.
    A ratio is None when nothing priced is left to compare."""
    priced = [r for r in rows if r["model"] in card.rates]
    unpriced = [r for r in rows if r["model"] not in card.rates]
    actual = sum(_weight(r, r["model"], card) for r in priced)
    return {
        "ratios": {m: (sum(_weight(r, m, card) for r in priced) / actual if actual else None) for m in card.rates},
        "unpriced_models": sorted(r["model"] for r in unpriced),
        "unpriced_tokens": sum(bucket_tokens(r) for r in unpriced),
    }
