"""Tests for render.py pure functions."""

import unittest

from opencode_pulse.aggregator import MetricsAggregator
from opencode_pulse.domain import (
    LlmCallCompleted,
    LlmCallStarted,
    LlmTokenChunkReceived,
)
from opencode_pulse.render import (
    FRACTIONAL_BAR_CHARS,
    SPARKLINE_CHARS,
    classify_verdict,
    count_red_metrics,
    render_fractional_bar,
    render_sparkline,
)


def _full_call(agg, call_id, base, ttft, latency, chars=80):
    """helper:模擬完整 call(注意 chars 默認 80 > READABLE_THRESHOLD_CHARS=60)。"""
    agg.handle(LlmCallStarted(call_id, "s1", at=base))
    agg.handle(LlmTokenChunkReceived(call_id, "s1", at=base + ttft, char_count=chars))
    agg.handle(LlmCallCompleted(call_id, "s1", at=base + latency))


class TestSparkline(unittest.TestCase):
    def test_empty_list_returns_padded_space(self):
        self.assertEqual(render_sparkline([], width=10), "          ")

    def test_constant_values_use_lowest_char(self):
        self.assertEqual(render_sparkline([5.0, 5.0, 5.0]), SPARKLINE_CHARS[0] * 3)

    def test_increasing_values_show_ascending_pattern(self):
        result = render_sparkline([0.0, 0.5, 1.0])
        self.assertEqual(result[0], SPARKLINE_CHARS[0])
        self.assertEqual(result[-1], SPARKLINE_CHARS[-1])

    def test_width_caps_at_specified_value(self):
        result = render_sparkline(list(range(100)), width=10)
        self.assertEqual(len(result), 10)


class TestFractionalBar(unittest.TestCase):
    def test_zero_percent_empty(self):
        self.assertEqual(render_fractional_bar(0, width=10), "")

    def test_hundred_percent_full(self):
        self.assertEqual(render_fractional_bar(100, width=10), "█" * 10)

    def test_fifty_percent_half(self):
        self.assertEqual(render_fractional_bar(50, width=10), "█" * 5)

    def test_fractional_appends_partial(self):
        result = render_fractional_bar(55, width=10)
        self.assertTrue(result.startswith("█" * 5))
        self.assertIn(result[-1], FRACTIONAL_BAR_CHARS)


class TestVerdict(unittest.TestCase):
    def test_no_data_verdict(self):
        agg = MetricsAggregator()
        verdict = classify_verdict(agg.snapshot(now=100.0))
        self.assertEqual(verdict.label, "NO DATA")
        self.assertEqual(verdict.red_count, 0)

    def test_good_when_all_metrics_fast(self):
        agg = MetricsAggregator()
        _full_call(agg, "c1", base=100, ttft=0.3, latency=2.0)
        verdict = classify_verdict(agg.snapshot(now=200.0))
        self.assertEqual(verdict.label, "GOOD")
        self.assertEqual(verdict.red_count, 0)

    def test_terrible_when_two_or_more_red(self):
        agg = MetricsAggregator()
        # ttft=20s(painful walk index 4)
        # latency=100s(walk index 4)
        # readable 也會在 walk 區
        _full_call(agg, "c1", base=100, ttft=20.0, latency=100.0)
        verdict = classify_verdict(agg.snapshot(now=300.0))
        self.assertEqual(verdict.label, "TERRIBLE")
        self.assertGreaterEqual(verdict.red_count, 2)

    def test_poor_when_exactly_one_red(self):
        agg = MetricsAggregator()
        # 只讓 latency 紅(60s+),其他在綠/青
        # ttft=0.3 → jet, readable 0.3s → jet, latency=70s → walk
        _full_call(agg, "c1", base=100, ttft=0.3, latency=70.0)
        verdict = classify_verdict(agg.snapshot(now=300.0))
        self.assertEqual(verdict.label, "POOR")
        self.assertEqual(verdict.red_count, 1)


class TestCountRedMetrics(unittest.TestCase):
    def test_no_metrics_returns_zero(self):
        agg = MetricsAggregator()
        self.assertEqual(count_red_metrics(agg.snapshot(now=100.0)), 0)

    def test_only_latency_red(self):
        agg = MetricsAggregator()
        _full_call(agg, "c1", base=100, ttft=0.3, latency=70.0)
        self.assertEqual(count_red_metrics(agg.snapshot(now=300.0)), 1)


if __name__ == "__main__":
    unittest.main()
