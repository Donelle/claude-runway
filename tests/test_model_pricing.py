"""
Tests for libs/model_pricing.py: model-name normalization, reading the pricing
page, the cached copy, and the model comparison. No network: the page is a
made-up one and the fetch is replaced. The prices are made up too.
"""

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libs"))

import model_pricing as P  # noqa: E402

PAGE = """# Pricing

## Model pricing

The following table shows pricing:

| Model | Base input tokens | 5m cache writes | 1h cache writes | Cache hits and refreshes | Output tokens |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Claude Opus 5.5 | $4 / MTok | $5 / MTok | $8 / MTok | $1 / MTok<sup>2</sup> | $20 / MTok |
| Claude Sonnet 5.5 | $2 / MTok | $2.50 / MTok | $4 / MTok | $0.50 / MTok | $10 / MTok |
| Claude Opus 4 ([retired, except elsewhere](https://example.invalid)) | $15 / MTok | $18 / MTok | $30 / MTok | $1.50 / MTok | $75 / MTok |
| Claude Haiku 5.5 (for prompts up to 100,000 tokens) | $0.10 / MTok | $0.125 / MTok | $0.20 / MTok | $0.01 / MTok | $0.50 / MTok |
| Claude Haiku 5.5 (for prompts over 100,000 tokens) | $0.50 / MTok | $0.625 / MTok | $1 / MTok | $0.05 / MTok | $2.50 / MTok |

## Another section

| Model | Base input tokens |
| :---- | :---- |
| Claude Elsewhere 1 | $999 / MTok |
"""


def card(rows=None):
    rates, long_rates, unlisted = {}, {}, set()
    for model, tier, prices, listed in rows or P.parse_pricing_page(PAGE):
        (long_rates if tier == "long" else rates)[model] = prices
        if not listed:
            unlisted.add(model)
    return P.RateCard(rates, long_rates, frozenset(unlisted), "2000-01-02")


def bucket(model, inp=0, out=0, cr=0, cw=0, **long):
    row = {"model": model, "input": inp, "output": out, "cache_read": cr, "cache_write": cw}
    row["cache_write_1h"] = long.get("cache_write_1h", 0)
    row.update({"long_" + field: long.get("long_" + field, 0) for field in P.BUCKET_FIELDS})
    return row


class NormalizeModel(unittest.TestCase):
    def test_date_and_context_tag_are_dropped(self):
        self.assertEqual(P.normalize_model("claude-haiku-4-5-20251001"), "claude-haiku-4-5")
        self.assertEqual(P.normalize_model("claude-opus-5-5[1m]"), "claude-opus-5-5")
        self.assertEqual(P.normalize_model("Claude-Sonnet-5-5-20260101[1m]"), "claude-sonnet-5-5")

    def test_missing_name_is_empty(self):
        for value in (None, "", 5):
            self.assertEqual(P.normalize_model(value), "")


class ParsePricingPage(unittest.TestCase):
    def test_reads_the_model_table_by_column_name(self):
        rows = P.parse_pricing_page(PAGE)
        self.assertEqual([(m, t) for m, t, _, _ in rows], [
            ("claude-opus-5-5", "default"), ("claude-sonnet-5-5", "default"), ("claude-opus-4", "default"),
            ("claude-haiku-5-5", "default"), ("claude-haiku-5-5", "long")])
        self.assertEqual(rows[0][2], P.Rates(input=4, cache_read=1, cache_write_5m=5, cache_write_1h=8, output=20))
        self.assertEqual([listed for _, _, _, listed in rows], [True, True, False, True, True])

    def test_a_table_it_cannot_read_whole_is_refused(self):
        for broken in (
            PAGE.replace("1h cache writes", "Hourly cache writes"),
            PAGE.replace("$20 / MTok", "Contact sales"),
            PAGE.replace("$20 / MTok", "$0 / MTok"),
            PAGE.replace("## Model pricing", "## Prices"),
            PAGE.replace("Claude Sonnet 5.5 |", "Claude Opus 5.5 |"),  # the same model twice
            "<html>down for maintenance</html>",
        ):
            self.assertIsNone(P.parse_pricing_page(broken))

    def test_a_tier_at_another_threshold_leaves_that_model_unpriced(self):
        rows = P.parse_pricing_page(PAGE.replace("100,000", "200,000"))
        self.assertNotIn("claude-haiku-5-5", [m for m, _, _, _ in rows])
        self.assertEqual(len(rows), 3)


class FetchPage(unittest.TestCase):
    def _fetch(self, body, headers):
        response = mock.MagicMock(headers=headers)
        response.__enter__.return_value = response
        response.read.return_value = body
        with mock.patch("urllib.request.urlopen", return_value=response):
            return P._fetch_page()

    def test_a_download_shorter_than_announced_is_refused(self):
        self.assertIsNone(self._fetch(b"| cut", {"Content-Length": "500"}))

    def test_a_whole_download_is_returned_with_or_without_a_length(self):
        self.assertEqual(self._fetch(b"page", {"Content-Length": "4"}), "page")
        self.assertEqual(self._fetch(b"page", {}), "page")


class CurrentRates(unittest.TestCase):
    NOW = 1_000_000_000.0  # 2001-09-09

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_CACHE_DB": str(Path(tmp.name) / "cache.db")})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(P.FETCH_RATES_ENV, None)

    def _at(self, days=0.0, page=PAGE, hours=0.0):
        with mock.patch.object(P, "_fetch_page", return_value=page) as fetch:
            result = P.current_rates(now=self.NOW + days * 86400 + hours * 3600)
        return result, fetch.call_count

    def test_first_read_fetches_and_later_reads_use_the_cache(self):
        first, calls = self._at()
        self.assertEqual((calls, first.fetched), (1, "2001-09-09"))
        self.assertEqual(first.rates["claude-opus-5-5"].output, 20)
        self.assertEqual(first.long_rates["claude-haiku-5-5"].input, 0.5)
        self.assertEqual(first.unlisted, frozenset({"claude-opus-4"}))
        again, calls = self._at(days=6)
        self.assertEqual((calls, again), (0, first))

    def test_a_copy_over_a_week_old_is_replaced(self):
        self._at()
        new, calls = self._at(days=8, page=PAGE.replace("$20 / MTok", "$21 / MTok"))
        self.assertEqual((calls, new.rates["claude-opus-5-5"].output, new.fetched), (1, 21, "2001-09-17"))

    def test_a_failed_or_unreadable_fetch_keeps_the_old_copy_and_waits(self):
        old, _ = self._at()
        for page in (None, "nonsense"):
            kept, calls = self._at(days=8, hours=0 if page is None else 2, page=page)
            self.assertEqual((calls, kept), (1, old))
        kept, calls = self._at(days=8, hours=2.5, page=PAGE)  # within the retry wait
        self.assertEqual((calls, kept), (0, old))

    def test_a_store_that_fails_keeps_the_old_copy(self):
        old, _ = self._at()
        with mock.patch.object(P, "_store", side_effect=sqlite3.OperationalError("database is locked")):
            self.assertEqual(self._at(days=8), (old, 1))

    def test_no_copy_and_no_fetch_means_no_rates(self):
        self.assertEqual(self._at(page=None), (None, 1))

    def test_fetching_can_be_turned_off(self):
        os.environ[P.FETCH_RATES_ENV] = "0"
        self.assertEqual(self._at(), (None, 0))

    def test_an_unusable_cache_is_no_rates_not_an_error(self):
        with mock.patch.object(P, "_connect", side_effect=OSError("disk")):
            self.assertIsNone(P.current_rates())


class CompareModels(unittest.TestCase):
    def ratios(self, rows):
        return P.compare_models(rows, card())["ratios"]

    def test_the_model_that_ran_alone_is_one(self):
        result = P.compare_models([bucket("claude-opus-5-5", inp=10, out=5, cr=200, cw=30)], card())
        self.assertAlmostEqual(result["ratios"]["claude-opus-5-5"], 1.0)
        self.assertEqual((result["unpriced_models"], result["unpriced_tokens"]), ([], 0))

    def test_ratio_follows_the_token_mix(self):
        self.assertAlmostEqual(self.ratios([bucket("claude-opus-5-5", cr=1000)])["claude-sonnet-5-5"], 0.5)
        self.assertAlmostEqual(self.ratios([bucket("claude-opus-5-5", out=1000)])["claude-opus-4"], 75 / 20)

    def test_one_hour_writes_use_their_own_rate(self):
        five = [bucket("claude-opus-5-5", cw=100)]
        hour = [bucket("claude-opus-5-5", cw=100, cache_write_1h=100)]
        self.assertAlmostEqual(self.ratios(five)["claude-opus-4"], 18 / 5)
        self.assertAlmostEqual(self.ratios(hour)["claude-opus-4"], 30 / 8)

    def test_long_requests_use_the_long_tier_of_the_target(self):
        rows = [bucket("claude-opus-5-5", inp=100, long_input=100)]
        self.assertAlmostEqual(self.ratios(rows)["claude-haiku-5-5"], 0.50 / 4)
        self.assertAlmostEqual(self.ratios([bucket("claude-opus-5-5", inp=100)])["claude-haiku-5-5"], 0.10 / 4)

    def test_unpriced_models_are_left_out_of_both_sides_and_reported(self):
        rows = [bucket("claude-opus-5-5", out=10), bucket("claude-opus-9", out=1000)]
        result = P.compare_models(rows, card())
        self.assertAlmostEqual(result["ratios"]["claude-opus-5-5"], 1.0)
        self.assertEqual((result["unpriced_models"], result["unpriced_tokens"]), (["claude-opus-9"], 1000))

    def test_nothing_priced_gives_no_ratio(self):
        self.assertTrue(all(r is None for r in self.ratios([bucket("claude-opus-9", out=1000)]).values()))
        self.assertTrue(all(r is None for r in self.ratios([]).values()))


if __name__ == "__main__":
    unittest.main()
