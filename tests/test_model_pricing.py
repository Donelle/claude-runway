"""
Tests for libs/model_pricing.py: model-name normalization, the rate card lookup
and the model comparison. No network, no model.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libs"))

import model_pricing as P  # noqa: E402


def bucket(model, inp=0, out=0, cr=0, cw=0, **long):
    row = {"model": model, "input": inp, "output": out, "cache_read": cr, "cache_write": cw}
    row.update({"long_" + field: long.get("long_" + field, 0) for field in P.TOKEN_FIELDS})
    return row


class NormalizeModel(unittest.TestCase):
    def test_date_and_context_tag_are_dropped(self):
        self.assertEqual(P.normalize_model("claude-haiku-4-5-20251001"), "claude-haiku-4-5")
        self.assertEqual(P.normalize_model("claude-opus-5-5[1m]"), "claude-opus-5-5")
        self.assertEqual(P.normalize_model("Claude-Sonnet-5-5-20260101[1m]"), "claude-sonnet-5-5")

    def test_missing_name_is_empty(self):
        for value in (None, "", 5):
            self.assertEqual(P.normalize_model(value), "")

    def test_every_rate_key_is_already_normalized(self):
        for model in P.RATES:
            self.assertEqual(P.normalize_model(model), model)
        self.assertLessEqual(set(P.LONG_RATES), set(P.RATES))


class RatesFor(unittest.TestCase):
    def test_unknown_and_fast_models_have_no_rates(self):
        self.assertIsNone(P.rates_for("claude-opus-9"))
        self.assertIsNone(P.rates_for("claude-opus-5-5-fast"))
        self.assertIsNone(P.rates_for("claude-opus-5-5-fast", long_context=True))

    def test_long_tier_only_where_published(self):
        self.assertEqual(P.rates_for("claude-haiku-5-5", long_context=True), P.LONG_RATES["claude-haiku-5-5"])
        self.assertEqual(P.rates_for("claude-opus-5-5", long_context=True), P.RATES["claude-opus-5-5"])


class CompareModels(unittest.TestCase):
    def test_the_model_that_ran_alone_is_one(self):
        result = P.compare_models([bucket("claude-opus-5-5", inp=10, out=5, cr=200, cw=30)])
        self.assertAlmostEqual(result["ratios"]["claude-opus-5-5"], 1.0)
        self.assertEqual(result["unpriced_models"], [])
        self.assertEqual(result["unpriced_tokens"], 0)

    def test_ratio_follows_the_token_mix(self):
        # Cache reads only: Sonnet 5.5 reads at 0.10 against Opus 5.5's 0.20.
        result = P.compare_models([bucket("claude-opus-5-5", cr=1000)])
        self.assertAlmostEqual(result["ratios"]["claude-sonnet-5-5"], 0.5)
        # Output only: 10.00 against 20.00.
        result = P.compare_models([bucket("claude-opus-5-5", out=1000)])
        self.assertAlmostEqual(result["ratios"]["claude-fable-5-1"], 2.5)

    def test_long_requests_use_the_long_tier_of_the_target(self):
        rows = [bucket("claude-opus-5-5", inp=100, long_input=100)]
        self.assertAlmostEqual(P.compare_models(rows)["ratios"]["claude-haiku-5-5"], 0.50 / 4.00)
        rows = [bucket("claude-opus-5-5", inp=100)]
        self.assertAlmostEqual(P.compare_models(rows)["ratios"]["claude-haiku-5-5"], 0.10 / 4.00)

    def test_unpriced_models_are_left_out_of_both_sides_and_reported(self):
        rows = [bucket("claude-opus-5-5", out=10), bucket("claude-opus-9", out=1000)]
        result = P.compare_models(rows)
        self.assertAlmostEqual(result["ratios"]["claude-opus-5-5"], 1.0)
        self.assertEqual(result["unpriced_models"], ["claude-opus-9"])
        self.assertEqual(result["unpriced_tokens"], 1000)

    def test_nothing_priced_gives_no_ratio(self):
        result = P.compare_models([bucket("claude-opus-9", out=1000)])
        self.assertTrue(all(r is None for r in result["ratios"].values()))
        self.assertTrue(all(r is None for r in P.compare_models([])["ratios"].values()))


if __name__ == "__main__":
    unittest.main()
