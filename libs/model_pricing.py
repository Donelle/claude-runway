"""
Published per-token rates for Anthropic models, for the savings tracker's
reference rate card and its model comparison (libs/savings_ledger.py).

The rates are GitHub Copilot's, in USD per 1M tokens. They are a dated snapshot,
not a live feed: when Copilot publishes new ones, edit RATES / LONG_RATES and
RATES_AS_OF here and nowhere else. A model with no row is reported as unpriced,
never guessed at.

The rates are only ever shown as they are, or used to form a ratio between two
models. Nothing here returns what a session or a day cost: these are not the
rates a Claude Code user is billed at, so a total would claim a bill that does
not exist.
"""

import re
from typing import NamedTuple, Optional

RATES_SOURCE = "GitHub Copilot"
RATES_AS_OF = "2026-12-21"
RATES_URL = "https://docs.github.com/en/copilot/reference/copilot-billing/models-and-pricing"

# A request whose whole prompt (fresh input + cache reads + cache writes) is over
# this is priced at a model's long-context tier, when it has one. Copilot's page
# heads the threshold "input tokens" and does not say whether cached ones count.
# Anthropic's pricing page, whose Haiku 5.5 tiers match Copilot's, says a
# request's prompt length includes its cache reads and writes:
# https://platform.claude.com/docs/en/about-claude/pricing
LONG_CONTEXT_TOKENS = 100_000

# The four counters of a transcript's `message.usage`, under the short names the
# savings tracker uses. A "bucket" is a dict with these keys and, for the part of
# each that came from long-context requests, the same keys prefixed "long_".
TOKEN_FIELDS = ("input", "output", "cache_read", "cache_write")


class Rates(NamedTuple):
    """USD per 1M tokens."""
    input: float
    cache_read: float
    cache_write: float
    output: float


RATES: dict = {
    "claude-haiku-4-5":  Rates(1.00,  0.10, 1.25,  5.00),
    "claude-haiku-5-5":  Rates(0.10,  0.01, 0.125, 0.50),
    "claude-sonnet-4":   Rates(3.00,  0.30, 3.75,  15.00),
    "claude-sonnet-4-6": Rates(3.00,  0.30, 3.75,  15.00),
    "claude-opus-4-8":   Rates(5.00,  0.50, 6.25,  25.00),
    "claude-opus-5-5":   Rates(4.00,  0.20, 5.00,  20.00),
    "claude-sonnet-5":   Rates(2.00,  0.20, 2.50,  10.00),
    "claude-sonnet-5-5": Rates(2.00,  0.10, 2.50,  10.00),
    "claude-fable-5-1":  Rates(10.00, 0.25, 12.50, 50.00),
    "claude-fable-5-2":  Rates(8.00,  0.20, 10.00, 40.00),
}

# Models with a second tier for requests over LONG_CONTEXT_TOKENS.
LONG_RATES: dict = {
    "claude-haiku-5-5": Rates(0.50, 0.05, 0.625, 2.50),
}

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


def rates_for(model: str, long_context: bool = False) -> Optional[Rates]:
    """The rates of a normalized model name, or None when it has no row. With
    `long_context`, a model without a long tier keeps its ordinary rates."""
    base = RATES.get(model)
    if base is None or not long_context:
        return base
    return LONG_RATES.get(model, base)


def bucket_tokens(bucket: dict) -> int:
    """All the tokens in a bucket. The "long_" keys are a part of the plain ones,
    so they are not added again."""
    return sum(int(bucket.get(f, 0) or 0) for f in TOKEN_FIELDS)


def _weight(bucket: dict, model: str) -> float:
    """A bucket's tokens weighted by `model`'s rates, each part at its tier. Only
    meaningful divided by another weight -- see compare_models."""
    normal = RATES[model]
    long = LONG_RATES.get(model, normal)
    total = 0.0
    for field in TOKEN_FIELDS:
        all_tokens = int(bucket.get(field, 0) or 0)
        long_tokens = int(bucket.get("long_" + field, 0) or 0)
        total += (all_tokens - long_tokens) * getattr(normal, field) + long_tokens * getattr(long, field)
    return total


def compare_models(rows: list) -> dict:
    """What the same tokens would cost on each priced model, relative to what they
    cost on the models that actually ran. `rows` are buckets with a "model" key.

    Returns {"ratios": {model: ratio or None}, "unpriced_models": [...],
    "unpriced_tokens": n}. Rows of a model with no rate are left out of both
    sides of every ratio, because their actual cost is unknown, and are reported.
    A ratio is None when nothing priced is left to compare."""
    priced = [r for r in rows if r["model"] in RATES]
    unpriced = [r for r in rows if r["model"] not in RATES]
    actual = sum(_weight(r, r["model"]) for r in priced)
    return {
        "ratios": {m: (sum(_weight(r, m) for r in priced) / actual if actual else None) for m in RATES},
        "unpriced_models": sorted(r["model"] for r in unpriced),
        "unpriced_tokens": sum(bucket_tokens(r) for r in unpriced),
    }
