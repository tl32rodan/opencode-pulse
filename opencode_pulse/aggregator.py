"""
MetricsAggregator:接收 DomainEvent,維護 LLM call 狀態,產生 Snapshot。

責任分界:
  - 不負責「偵測 LLM call 邊界」——SSE Layer 的事
  - 不負責「序列化 snapshot」——Web/CLI Layer 的事
  - 只負責:event → state → snapshot

支援的指標:
  - TTFT(輔助):第一個 token 抵達時間
  - End-to-end latency:整段 LLM 工作時間
  - Max inter-token gap(主):一段內最大的「卡頓」時間
  - Time-to-readable:累積到 READABLE_THRESHOLD_CHARS 字元的時間
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict

from opencode_pulse.domain import (
    METRIC_CONFIGS,
    READABLE_THRESHOLD_CHARS,
    BucketedHistogram,
    DomainEvent,
    LlmCallCompleted,
    LlmCallRecord,
    LlmCallStarted,
    LlmTokenChunkReceived,
    MetricBucketConfig,
    Snapshot,
)

logger = logging.getLogger(__name__)

# 視窗上限:超過這個數量的「已完成 call」會被丟最舊的
DEFAULT_HISTORY_LIMIT = 1000


class MetricsAggregator:
    """單一執行緒使用。Web 層要多執行緒讀,自己加 lock。"""

    def __init__(self, history_limit: int = DEFAULT_HISTORY_LIMIT):
        self._active: dict[str, LlmCallRecord] = {}
        self._completed: OrderedDict[str, LlmCallRecord] = OrderedDict()
        self._history_limit = history_limit

    # ----- Public API ------------------------------------------------------

    def handle(self, event: DomainEvent) -> None:
        """Dispatch by event type。"""
        if isinstance(event, LlmCallStarted):
            self._on_started(event)
        elif isinstance(event, LlmTokenChunkReceived):
            self._on_chunk(event)
        elif isinstance(event, LlmCallCompleted):
            self._on_completed(event)
        else:
            logger.warning("unknown event type: %r", type(event))

    def snapshot(self, now: float | None = None) -> Snapshot:
        """產生即時快照。

        Args:
            now: 顯式時鐘(主要為 test 用)。None 則用 time.time()。
                 silent_time 等即時指標依賴 now。
        """
        if now is None:
            now = time.time()

        completed = list(self._completed.values())

        ttfts = [c.ttft_seconds for c in completed
                 if c.ttft_seconds is not None and c.ttft_seconds >= 0]
        latencies = [c.latency_seconds for c in completed
                     if c.latency_seconds is not None]
        gaps = [c.max_inter_token_gap for c in completed
                if c.max_inter_token_gap > 0]
        readables = [c.time_to_readable for c in completed
                     if c.time_to_readable is not None]

        return Snapshot(
            latest_ttft=self._latest_ttft_including_active(),
            p50_ttft=_percentile(ttfts, 50),
            p95_ttft=_percentile(ttfts, 95),
            ttft_histogram=_bucketize(ttfts, METRIC_CONFIGS["ttft"]),

            latest_latency=completed[-1].latency_seconds if completed else None,
            p50_latency=_percentile(latencies, 50),
            p95_latency=_percentile(latencies, 95),
            latency_histogram=_bucketize(latencies, METRIC_CONFIGS["latency"]),

            latest_max_gap=self._latest_max_gap_including_active(),
            p50_max_gap=_percentile(gaps, 50),
            p95_max_gap=_percentile(gaps, 95),
            max_gap_histogram=_bucketize(gaps, METRIC_CONFIGS["max_gap"]),

            seconds_since_last_token=self._silent_time(now),

            latest_time_to_readable=completed[-1].time_to_readable if completed else None,
            p50_time_to_readable=_percentile(readables, 50),
            p95_time_to_readable=_percentile(readables, 95),
            time_to_readable_histogram=_bucketize(readables, METRIC_CONFIGS["time_to_readable"]),

            active_calls=len(self._active),
            total_completed=len(self._completed),
        )

    def _latest_max_gap_including_active(self) -> float | None:
        """最新觀察到的 max_gap,包含尚未完成的 active call 的 running max。

        策略:看 active(running max)跟 completed 兩邊,挑「last_token_at 最大」的那筆。
        因為 last_token_at 越大代表越 recent 看到的卡頓。
        """
        candidates: list[LlmCallRecord] = []
        # active 中 max_inter_token_gap > 0 的(代表至少有兩個 chunk)
        for record in self._active.values():
            if record.max_inter_token_gap > 0:
                candidates.append(record)
        for record in self._completed.values():
            if record.max_inter_token_gap > 0:
                candidates.append(record)
        if not candidates:
            return None
        latest = max(candidates, key=lambda r: r.last_token_at or 0.0)
        return latest.max_inter_token_gap

    def _silent_time(self, now: float) -> float | None:
        """目前最 recent 的 active call 沉默了多久。

        None 代表「沒有 active call 在 streaming」(包括沒 active call、
        或 active call 還沒收到 chunk)。
        """
        candidates: list[LlmCallRecord] = []
        for record in self._active.values():
            if record.last_token_at is not None:
                candidates.append(record)
        if not candidates:
            return None
        latest = max(candidates, key=lambda r: r.last_token_at or 0.0)
        gap = now - (latest.last_token_at or 0.0)
        return max(0.0, gap)  # 防衛:不返回負數

    def _latest_ttft_including_active(self) -> float | None:
        """最新觀察到的 TTFT,包含尚未完成的 call。"""
        candidates: list[LlmCallRecord] = []
        for record in self._active.values():
            if record.first_token_at is not None:
                candidates.append(record)
        for record in self._completed.values():
            if record.first_token_at is not None:
                candidates.append(record)
        if not candidates:
            return None
        latest = max(candidates, key=lambda r: r.first_token_at or 0.0)
        return latest.ttft_seconds

    def recent_ttfts(self, n: int = 20) -> list[float]:
        result = [r.ttft_seconds for r in self._completed.values()
                  if r.ttft_seconds is not None and r.ttft_seconds >= 0]
        return result[-n:]

    def recent_latencies(self, n: int = 20) -> list[float]:
        result = [r.latency_seconds for r in self._completed.values()
                  if r.latency_seconds is not None]
        return result[-n:]

    def recent_max_gaps(self, n: int = 20) -> list[float]:
        """給 sparkline 用的近期 max gap 序列。"""
        result = [r.max_inter_token_gap for r in self._completed.values()
                  if r.max_inter_token_gap > 0]
        return result[-n:]

    # ----- Event handlers --------------------------------------------------

    def _on_started(self, event: LlmCallStarted) -> None:
        existing = self._active.get(event.call_id)
        if existing is not None:
            logger.debug(
                "duplicate LlmCallStarted for %s; keeping existing",
                event.call_id,
            )
            return
        if event.call_id in self._completed:
            logger.warning(
                "LlmCallStarted for already-completed call %s; ignoring",
                event.call_id,
            )
            return
        self._active[event.call_id] = LlmCallRecord(
            call_id=event.call_id,
            session_id=event.session_id,
            started_at=event.at,
        )
        logger.info("LLM call started: %s @ %.3f", event.call_id, event.at)

    def _on_chunk(self, event: LlmTokenChunkReceived) -> None:
        """處理一個 token chunk:
        - 第一個 chunk → 設 first_token_at
        - 累積 chars
        - 達到 readable 門檻 → 設 time_to_readable
        - 跟上個 chunk 比 → 更新 max_inter_token_gap
        """
        record = self._active.get(event.call_id)
        if record is None:
            logger.debug(
                "LlmTokenChunkReceived for unknown active call %s; ignoring",
                event.call_id,
            )
            return

        # 防衛:chunk 不該早於 started
        chunk_time = max(event.at, record.started_at)

        # First token
        if record.first_token_at is None:
            record.first_token_at = chunk_time
            logger.info(
                "first token: %s TTFT=%.3fs",
                event.call_id, chunk_time - record.started_at,
            )

        # Inter-token gap
        if record.last_token_at is not None:
            gap = chunk_time - record.last_token_at
            if gap > record.max_inter_token_gap:
                record.max_inter_token_gap = gap
        record.last_token_at = chunk_time

        # Chars + time-to-readable
        record.chars_accumulated += event.char_count
        if (record.time_to_readable is None
                and record.chars_accumulated >= READABLE_THRESHOLD_CHARS):
            record.time_to_readable = chunk_time - record.started_at
            logger.info(
                "readable: %s @ %.3fs (chars=%d)",
                event.call_id, record.time_to_readable, record.chars_accumulated,
            )

    def _on_completed(self, event: LlmCallCompleted) -> None:
        record = self._active.pop(event.call_id, None)
        if record is None:
            logger.debug(
                "LlmCallCompleted for unknown call %s; ignoring",
                event.call_id,
            )
            return
        # 防衛:completed 不該早於 started
        if event.at < record.started_at:
            logger.warning(
                "completed (%.3f) earlier than started (%.3f) for %s; clamping",
                event.at, record.started_at, event.call_id,
            )
            record.completed_at = record.started_at
        else:
            record.completed_at = event.at
        self._completed[event.call_id] = record
        # 滾動淘汰
        while len(self._completed) > self._history_limit:
            self._completed.popitem(last=False)
        logger.info(
            "LLM call completed: %s latency=%.3fs max_gap=%.3fs chars=%d",
            event.call_id,
            record.latency_seconds,
            record.max_inter_token_gap,
            record.chars_accumulated,
        )


# ----- Pure helpers --------------------------------------------------------


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def _bucketize(values: list[float], config: MetricBucketConfig) -> BucketedHistogram:
    """根據 config 把 values 分桶。"""
    counts = [0] * config.n_buckets
    for v in values:
        counts[config.bucket_index(v)] += 1
    return BucketedHistogram(counts=tuple(counts), config=config)
