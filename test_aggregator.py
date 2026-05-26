"""
Tests for MetricsAggregator with new metrics (max gap, time-to-readable).

執行:python3 -m unittest test_aggregator.py -v
"""

import unittest

from opencode_pulse.aggregator import MetricsAggregator
from opencode_pulse.domain import (
    METRIC_CONFIGS,
    READABLE_THRESHOLD_CHARS,
    LlmCallCompleted,
    LlmCallStarted,
    LlmTokenChunkReceived,
)


# 縮短 helper:模擬一個 chunk
def _chunk(call_id, at, n_chars=5, session="s1"):
    return LlmTokenChunkReceived(
        call_id=call_id, session_id=session, at=at, char_count=n_chars,
    )


class TestEmptyState(unittest.TestCase):
    def test_empty_snapshot_all_none(self):
        snap = MetricsAggregator().snapshot()
        self.assertIsNone(snap.latest_ttft)
        self.assertIsNone(snap.latest_latency)
        self.assertIsNone(snap.latest_max_gap)
        self.assertIsNone(snap.latest_time_to_readable)
        self.assertEqual(snap.active_calls, 0)
        self.assertEqual(snap.total_completed, 0)


class TestSingleCallLifecycle(unittest.TestCase):
    def setUp(self):
        self.agg = MetricsAggregator()

    def test_started_only_no_metrics(self):
        self.agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        snap = self.agg.snapshot()
        self.assertEqual(snap.active_calls, 1)
        self.assertIsNone(snap.latest_ttft)

    def test_chunk_sets_first_token(self):
        self.agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        self.agg.handle(_chunk("c1", at=100.5, n_chars=5))
        snap = self.agg.snapshot()
        self.assertEqual(snap.latest_ttft, 0.5)

    def test_complete_full_lifecycle(self):
        self.agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        self.agg.handle(_chunk("c1", at=100.5, n_chars=5))
        self.agg.handle(LlmCallCompleted("c1", "s1", at=103.0))
        snap = self.agg.snapshot()
        self.assertEqual(snap.latest_ttft, 0.5)
        self.assertEqual(snap.latest_latency, 3.0)
        self.assertEqual(snap.total_completed, 1)

    def test_call_without_chunks_still_has_latency(self):
        """tool-only call:沒文字輸出,但有 latency。"""
        self.agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        self.agg.handle(LlmCallCompleted("c1", "s1", at=102.0))
        snap = self.agg.snapshot()
        self.assertEqual(snap.latest_latency, 2.0)
        self.assertIsNone(snap.latest_ttft)


class TestInterTokenGap(unittest.TestCase):
    """主指標:抓 streaming 中途卡頓。"""

    def test_single_chunk_no_gap(self):
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(_chunk("c1", at=100.5))
        agg.handle(LlmCallCompleted("c1", "s1", at=101.0))
        snap = agg.snapshot()
        # 只有 1 個 chunk → 沒 gap 可算
        self.assertIsNone(snap.latest_max_gap)

    def test_two_chunks_gap_recorded(self):
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(_chunk("c1", at=100.5))
        agg.handle(_chunk("c1", at=101.5))   # gap = 1.0
        agg.handle(LlmCallCompleted("c1", "s1", at=102.0))
        snap = agg.snapshot()
        self.assertAlmostEqual(snap.latest_max_gap, 1.0, places=3)

    def test_max_gap_takes_largest(self):
        """三個 chunk 中最大的 gap 才是 max_gap。"""
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(_chunk("c1", at=100.5))
        agg.handle(_chunk("c1", at=100.7))   # gap = 0.2
        agg.handle(_chunk("c1", at=103.7))   # gap = 3.0 ← max
        agg.handle(_chunk("c1", at=104.0))   # gap = 0.3
        agg.handle(LlmCallCompleted("c1", "s1", at=105.0))
        snap = agg.snapshot()
        self.assertAlmostEqual(snap.latest_max_gap, 3.0, places=3)


class TestTimeToReadable(unittest.TestCase):
    """累積到門檻字元數的時間。"""

    def test_under_threshold_no_readable(self):
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        # 累積不到門檻
        agg.handle(_chunk("c1", at=100.5, n_chars=10))
        agg.handle(_chunk("c1", at=101.0, n_chars=10))
        agg.handle(LlmCallCompleted("c1", "s1", at=102.0))
        snap = agg.snapshot()
        # 20 chars < 60(default threshold)
        self.assertIsNone(snap.latest_time_to_readable)

    def test_exact_threshold_marks_readable(self):
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        # 第三個 chunk 累積到 60 chars(=門檻)
        agg.handle(_chunk("c1", at=100.5, n_chars=20))
        agg.handle(_chunk("c1", at=101.0, n_chars=20))
        agg.handle(_chunk("c1", at=102.0, n_chars=20))  # 累積 60 → 此刻 readable
        agg.handle(LlmCallCompleted("c1", "s1", at=103.0))
        snap = agg.snapshot()
        self.assertAlmostEqual(snap.latest_time_to_readable, 2.0, places=3)

    def test_readable_only_set_once(self):
        """跨過門檻後不再更新——time_to_readable 是「第一次達到」的時刻。"""
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(_chunk("c1", at=100.5, n_chars=70))  # 一次就過門檻
        agg.handle(_chunk("c1", at=105.0, n_chars=100))  # 大幅後續累積
        agg.handle(LlmCallCompleted("c1", "s1", at=106.0))
        snap = agg.snapshot()
        # 應該停在 100.5,不會被 105.0 覆蓋
        self.assertAlmostEqual(snap.latest_time_to_readable, 0.5, places=3)


class TestMultipleCalls(unittest.TestCase):
    """模擬一個 turn 多 message 的情境。"""

    def _full_call(self, agg, call_id, base, ttft=0.5, latency=2.0,
                   chunks_after_first=None, total_chars=80):
        """helper:建立一個完整 call。"""
        agg.handle(LlmCallStarted(call_id, "s1", at=base))
        # 第一個 chunk
        agg.handle(_chunk(call_id, at=base + ttft, n_chars=total_chars))
        # 後續 chunks(如果有)
        if chunks_after_first:
            for offset, n_chars in chunks_after_first:
                agg.handle(_chunk(call_id, at=base + ttft + offset, n_chars=n_chars))
        agg.handle(LlmCallCompleted(call_id, "s1", at=base + latency))

    def test_three_sequential_calls_recorded(self):
        agg = MetricsAggregator()
        self._full_call(agg, "c1", base=100, ttft=0.5, latency=2.0)
        self._full_call(agg, "c2", base=200, ttft=0.8, latency=3.0)
        self._full_call(agg, "c3", base=300, ttft=0.3, latency=1.5)
        snap = agg.snapshot()
        self.assertEqual(snap.total_completed, 3)
        # latest 是最新完成的
        self.assertAlmostEqual(snap.latest_ttft, 0.3, places=3)
        self.assertAlmostEqual(snap.latest_latency, 1.5, places=3)

    def test_p95_of_max_gaps(self):
        agg = MetricsAggregator()
        # 100 個 call,gap 從 0.1 到 10
        for i in range(100):
            base = i * 1000.0
            agg.handle(LlmCallStarted(f"c{i}", "s1", at=base))
            agg.handle(_chunk(f"c{i}", at=base + 0.5, n_chars=10))
            # gap = (i+1) / 10  →  0.1 ~ 10.0
            agg.handle(_chunk(f"c{i}", at=base + 0.5 + (i + 1) / 10, n_chars=10))
            agg.handle(LlmCallCompleted(f"c{i}", "s1", at=base + 20))
        snap = agg.snapshot()
        # p95 of 0.1..10.0 應該 ≈ 9.5
        self.assertAlmostEqual(snap.p95_max_gap, 9.5, delta=0.2)


class TestEventOrderingResilience(unittest.TestCase):
    def test_chunk_before_started_ignored(self):
        agg = MetricsAggregator()
        agg.handle(_chunk("c1", at=99.0))   # 沒對應的 active call
        # 不該爆炸,且不該產生紀錄
        snap = agg.snapshot()
        self.assertEqual(snap.active_calls, 0)
        self.assertIsNone(snap.latest_ttft)

    def test_duplicate_started_keeps_first(self):
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(LlmCallStarted("c1", "s1", at=100.5))
        agg.handle(LlmCallCompleted("c1", "s1", at=105.0))
        snap = agg.snapshot()
        self.assertEqual(snap.total_completed, 1)
        self.assertEqual(snap.latest_latency, 5.0)

    def test_completed_for_unknown_call_ignored(self):
        agg = MetricsAggregator()
        agg.handle(LlmCallCompleted("ghost", "s1", at=100.0))
        snap = agg.snapshot()
        self.assertEqual(snap.total_completed, 0)


class TestRecentSeries(unittest.TestCase):
    def test_recent_max_gaps_returns_ordered_completed(self):
        agg = MetricsAggregator()
        for i in range(5):
            base = i * 100
            agg.handle(LlmCallStarted(f"c{i}", "s1", at=base))
            agg.handle(_chunk(f"c{i}", at=base + 0.5))
            agg.handle(_chunk(f"c{i}", at=base + 0.5 + (i + 1) * 0.2))
            agg.handle(LlmCallCompleted(f"c{i}", "s1", at=base + 5))
        gaps = agg.recent_max_gaps()
        self.assertEqual(len(gaps), 5)
        # 應該 ascending(因為我們刻意讓 gap 越來越大)
        self.assertLess(gaps[0], gaps[-1])


class TestMetricConfigsConsistent(unittest.TestCase):
    """每個 metric config 的 thresholds 跟 labels 必須對齊。"""

    def test_all_configs_well_formed(self):
        # __post_init__ 已經會檢查,這裡只是確保 import 跑得起來
        for name, config in METRIC_CONFIGS.items():
            self.assertEqual(len(config.bucket_labels), config.n_buckets)
            self.assertGreaterEqual(config.painful_index, 0)
            self.assertLess(config.painful_index, config.n_buckets)


class TestSilentTime(unittest.TestCase):
    """seconds_since_last_token:即時體感指標。
    
    跟 max_gap 不同——這個值不需要新事件就會變,因為它依賴 `now`。
    """

    def test_no_active_call_means_no_silent_time(self):
        agg = MetricsAggregator()
        snap = agg.snapshot(now=100.0)
        self.assertIsNone(snap.seconds_since_last_token)

    def test_active_call_without_chunks_returns_none(self):
        """active call 但還沒收到任何 chunk → 還沒「開始 streaming」,silent time 不適用。"""
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        snap = agg.snapshot(now=105.0)
        self.assertIsNone(snap.seconds_since_last_token)

    def test_active_call_with_one_chunk_computes_silent_time(self):
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(_chunk("c1", at=100.5))
        snap = agg.snapshot(now=103.0)
        # 102.5 since last token (chunk at 100.5, now 103.0)
        self.assertAlmostEqual(snap.seconds_since_last_token, 2.5, places=3)

    def test_silent_time_grows_without_new_events(self):
        """關鍵特性:不需要新事件,now 變大數字就變大。"""
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(_chunk("c1", at=100.5))
        snap1 = agg.snapshot(now=101.0)
        snap2 = agg.snapshot(now=105.0)
        self.assertAlmostEqual(snap1.seconds_since_last_token, 0.5, places=3)
        self.assertAlmostEqual(snap2.seconds_since_last_token, 4.5, places=3)

    def test_completed_call_does_not_count(self):
        """call 已結束 → silent time 無意義(使用者沒在等)。"""
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(_chunk("c1", at=100.5))
        agg.handle(LlmCallCompleted("c1", "s1", at=102.0))
        snap = agg.snapshot(now=110.0)
        self.assertIsNone(snap.seconds_since_last_token)

    def test_multiple_active_calls_returns_most_recent(self):
        """多個 active call,看「最 recent 那個」的 silent time(代表使用者最後看到的東西)。"""
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(_chunk("c1", at=100.5))
        agg.handle(LlmCallStarted("c2", "s1", at=101.0))
        agg.handle(_chunk("c2", at=101.5))  # 比較新
        snap = agg.snapshot(now=103.0)
        # c2 last token at 101.5, now 103.0 → 1.5s
        self.assertAlmostEqual(snap.seconds_since_last_token, 1.5, places=3)


class TestLatestMaxGapIncludesActive(unittest.TestCase):
    """latest_max_gap 應該包含「active call 的 running max」,
    不只是已完成 call 的最後一個。"""

    def test_running_max_gap_visible_before_call_completes(self):
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(_chunk("c1", at=100.5))
        agg.handle(_chunk("c1", at=102.5))  # gap = 2.0
        snap = agg.snapshot(now=103.0)
        # call 還沒 complete,但 max_gap 已經有 2.0 了
        self.assertAlmostEqual(snap.latest_max_gap, 2.0, places=3)

    def test_completed_call_max_gap_still_visible(self):
        """call 結束後 max_gap 依然以該 call 為主(已是 latest)。"""
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(_chunk("c1", at=100.5))
        agg.handle(_chunk("c1", at=101.5))  # gap = 1.0
        agg.handle(LlmCallCompleted("c1", "s1", at=102.0))
        snap = agg.snapshot(now=103.0)
        self.assertAlmostEqual(snap.latest_max_gap, 1.0, places=3)

    def test_active_running_max_takes_priority_over_old_completed(self):
        """active call 的 running max 比舊的已完成 call 更 recent。"""
        agg = MetricsAggregator()
        # 舊的完成 call,max_gap = 0.5
        agg.handle(LlmCallStarted("old", "s1", at=100.0))
        agg.handle(_chunk("old", at=100.5))
        agg.handle(_chunk("old", at=101.0))  # gap = 0.5
        agg.handle(LlmCallCompleted("old", "s1", at=102.0))

        # 新的 active call,running max = 3.0
        agg.handle(LlmCallStarted("new", "s1", at=200.0))
        agg.handle(_chunk("new", at=200.5))
        agg.handle(_chunk("new", at=203.5))  # gap = 3.0

        snap = agg.snapshot(now=204.0)
        # latest 應該是 active 那個的 3.0,不是舊的 0.5
        self.assertAlmostEqual(snap.latest_max_gap, 3.0, places=3)


class TestSnapshotAcceptsNowParameter(unittest.TestCase):
    """snapshot(now=...) 應該接受顯式 now,而不是強制用 time.time()。"""

    def test_snapshot_uses_provided_now(self):
        agg = MetricsAggregator()
        agg.handle(LlmCallStarted("c1", "s1", at=100.0))
        agg.handle(_chunk("c1", at=100.5))
        snap_at_101 = agg.snapshot(now=101.0)
        snap_at_200 = agg.snapshot(now=200.0)
        # 同樣的 state、不同 now → silent time 不同
        self.assertNotEqual(
            snap_at_101.seconds_since_last_token,
            snap_at_200.seconds_since_last_token,
        )


if __name__ == "__main__":
    unittest.main()
