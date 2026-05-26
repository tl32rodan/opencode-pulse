"""Tests for domain.parse_timestamp."""

import unittest

from opencode_pulse.domain import parse_timestamp


class TestParseTimestamp(unittest.TestCase):
    def test_none_returns_none(self):
        self.assertIsNone(parse_timestamp(None))

    def test_zero_returns_none(self):
        """0 是合法 epoch 但實務上代表「沒值」。"""
        self.assertIsNone(parse_timestamp(0))

    def test_negative_returns_none(self):
        self.assertIsNone(parse_timestamp(-1))

    def test_seconds_as_int(self):
        # 1700000000 = 2023-11-14
        self.assertEqual(parse_timestamp(1700000000), 1700000000.0)

    def test_seconds_as_float(self):
        self.assertAlmostEqual(parse_timestamp(1700000000.5), 1700000000.5, places=3)

    def test_milliseconds_int(self):
        # 1700000000000 ms = 1700000000 s
        self.assertAlmostEqual(parse_timestamp(1700000000000), 1700000000.0, places=3)

    def test_milliseconds_with_fractional(self):
        # 1700000000500 ms = 1700000000.5 s
        self.assertAlmostEqual(parse_timestamp(1700000000500), 1700000000.5, places=3)

    def test_iso_string_with_z(self):
        # 2025-01-15T10:30:00Z
        result = parse_timestamp("2025-01-15T10:30:00Z")
        self.assertIsNotNone(result)
        # 應該約 1736937000(2025-01-15 10:30:00 UTC)
        self.assertAlmostEqual(result, 1736937000.0, delta=86400)  # 寬一點容忍 timezone

    def test_numeric_string_seconds(self):
        self.assertEqual(parse_timestamp("1700000000"), 1700000000.0)

    def test_numeric_string_milliseconds(self):
        self.assertAlmostEqual(parse_timestamp("1700000000000"), 1700000000.0, places=3)

    def test_invalid_string_returns_none(self):
        self.assertIsNone(parse_timestamp("not a date"))

    def test_dict_returns_none(self):
        self.assertIsNone(parse_timestamp({"x": 1}))


class TestDisplayWidth(unittest.TestCase):
    """display_width 是 cli 對齊的關鍵 helper。"""

    def setUp(self):
        from opencode_pulse.domain import display_width
        self.dw = display_width

    def test_pure_ascii_matches_len(self):
        self.assertEqual(self.dw("hello"), 5)
        self.assertEqual(self.dw(""), 0)

    def test_jet_emoji_is_narrow(self):
        # ✈ 是 Unicode narrow emoji
        self.assertEqual(self.dw("✈"), 1)
        self.assertEqual(self.dw("✈ jet"), 5)

    def test_wide_emojis_count_as_two(self):
        for emoji in ("🚄", "🚗", "🚲", "🚶", "🐢"):
            with self.subTest(emoji=emoji):
                self.assertEqual(self.dw(emoji), 2)

    def test_mixed_string(self):
        # "🐢 turtle" = 2 + 1 (space) + 6 (turtle) = 9
        self.assertEqual(self.dw("🐢 turtle"), 9)

    def test_unknown_char_treated_as_narrow(self):
        # 中文字、未在表內的 emoji 都當 1(保守估計;CJK 實際是 2,
        # 但我們在 dashboard 場景不會出現中文,先簡化)
        self.assertEqual(self.dw("a"), 1)


class TestMetricBucketConfig(unittest.TestCase):
    def setUp(self):
        from opencode_pulse.domain import MetricBucketConfig
        self.cfg = MetricBucketConfig(
            name="test", display_name="Test", subtitle="—",
            thresholds=(1.0, 3.0, 10.0, 30.0, 100.0),
            bucket_labels=("a", "b", "c", "d", "e", "f"),
        )

    def test_bucket_index_low_value(self):
        self.assertEqual(self.cfg.bucket_index(0.5), 0)

    def test_bucket_index_at_threshold(self):
        """半開區間 [low, high) — 1.0 落在 [1.0, 3.0) 桶 1。"""
        self.assertEqual(self.cfg.bucket_index(1.0), 1)

    def test_bucket_index_high_value(self):
        self.assertEqual(self.cfg.bucket_index(200.0), 5)

    def test_is_red_at_painful_threshold(self):
        """painful_index default=4,所以落在 bucket 4 起算紅。"""
        # threshold[3]=30 開始 bucket 4
        self.assertFalse(self.cfg.is_red(20.0))  # bucket 3
        self.assertTrue(self.cfg.is_red(50.0))   # bucket 4
        self.assertTrue(self.cfg.is_red(200.0))  # bucket 5

    def test_is_red_handles_none(self):
        self.assertFalse(self.cfg.is_red(None))

    def test_invalid_label_count_raises(self):
        from opencode_pulse.domain import MetricBucketConfig
        with self.assertRaises(ValueError):
            MetricBucketConfig(
                name="bad", display_name="—", subtitle="—",
                thresholds=(1.0, 2.0),
                bucket_labels=("only", "two"),  # 應該要 3 個
            )

    def test_color_for_none_is_dim(self):
        self.assertEqual(self.cfg.color_for(None), "2")

    def test_color_for_value_uses_bucket_color(self):
        from opencode_pulse.domain import BUCKET_COLOR_CODES
        self.assertEqual(self.cfg.color_for(0.5), BUCKET_COLOR_CODES[0])
        self.assertEqual(self.cfg.color_for(200.0), BUCKET_COLOR_CODES[5])

    def test_transport_for_value(self):
        self.assertEqual(self.cfg.transport_for(0.5), "jet")
        self.assertEqual(self.cfg.transport_for(200.0), "turtle")


class TestDefaultMetricConfigs(unittest.TestCase):
    """確保預設 4 個 config 是健康的。"""

    def test_all_have_six_buckets(self):
        from opencode_pulse.domain import METRIC_CONFIGS
        for name, cfg in METRIC_CONFIGS.items():
            self.assertEqual(cfg.n_buckets, 6,
                             f"{name} should have 6 buckets")

    def test_thresholds_ascending(self):
        from opencode_pulse.domain import METRIC_CONFIGS
        for name, cfg in METRIC_CONFIGS.items():
            for i in range(len(cfg.thresholds) - 1):
                self.assertLess(cfg.thresholds[i], cfg.thresholds[i + 1],
                                f"{name} thresholds not ascending")


if __name__ == "__main__":
    unittest.main()
