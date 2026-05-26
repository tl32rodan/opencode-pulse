"""
Domain model for OpenCode latency monitoring.

設計原則:
  - 純資料類別,零依賴(no FastAPI, no httpx, no SSE)
  - Domain Events 描述「LLM call 生命週期」,不洩漏 OpenCode SSE 細節
  - 不可變(frozen dataclass),避免 aggregator 內部狀態被亂改

責任:
  - 定義「什麼是一次 LLM call」
  - 定義「指標 snapshot 長怎樣」
  - 不負責偵測、不負責聚合、不負責序列化
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


# ---------------------------------------------------------------------------
# Per-metric bucket configuration
#
# 6 階「交通工具」比喻:從最快到最慢
#   jet ✈  : 飛快(綠)
#   train 🚄: 順(青)
#   car 🚗 : 還行
#   bike 🚲: 開始煩(黃)
#   walk 🚶: 真的慢(紅)
#   turtle 🐢: 災難級(亮紅)
#
# 紅字判定 = walk 或 turtle(index ≥ 4)。
# 不同指標有不同合理範圍,所以各自有自己的門檻。
# ---------------------------------------------------------------------------

TRANSPORT_LABELS = ("jet", "train", "car", "bike", "walk", "turtle")
TRANSPORT_EMOJI = ("✈", "🚄", "🚗", "🚲", "🚶", "🐢")

# Emoji 在 terminal 的實際顯示寬度(cell 數)。
# Python 的 len() 數的是 code point,不等於螢幕寬度——大部分 emoji 佔 2 cells,
# 但有些「narrow but feels wide」的例外(像 U+2708 ✈)。
#
# 我們硬編碼用到的 emoji 寬度,避免依賴 wcwidth 套件。
# 如果某個 terminal 字體把 ✈ 渲染成 2 cells,改下面的值即可。
EMOJI_DISPLAY_WIDTH: dict[str, int] = {
    "✈": 1,    # U+2708 PLANE — Unicode 規範 narrow
    "🚄": 2,   # U+1F684 HIGH-SPEED TRAIN
    "🚗": 2,   # U+1F697 AUTOMOBILE
    "🚲": 2,   # U+1F6B2 BICYCLE
    "🚶": 2,   # U+1F6B6 PEDESTRIAN
    "🐢": 2,   # U+1F422 TURTLE
}


def display_width(s: str) -> int:
    """字串在 terminal 的實際顯示寬度,考量 emoji wide chars。

    給 cli.py 用來精準對齊。len() 不夠用——
    "✈ jet"  → len 是 5,但實際渲染寬度也是 5(✈ 是 narrow)
    "🚗 car" → len 是 5,但實際渲染寬度是 6(🚗 佔 2 cells)
    """
    width = 0
    for ch in s:
        width += EMOJI_DISPLAY_WIDTH.get(ch, 1)
    return width


# ANSI 顏色碼,跟 TRANSPORT_LABELS 對齊
# 32=綠 36=青 32=綠(略暗) 33=黃 31=紅 91=亮紅
BUCKET_COLOR_CODES = ("32", "36", "32", "33", "31", "91")


@dataclass(frozen=True)
class MetricBucketConfig:
    """單一指標的 bucket 設定。

    thresholds 切出 N+1 個 bucket,半開區間 [low, high):
      thresholds=[0.5, 1, 3, 10, 30] → 6 buckets
    """
    name: str               # 內部 key, e.g. "ttft"
    display_name: str       # 顯示用, e.g. "TTFT"
    subtitle: str           # 副標解釋, e.g. "Time to first token"
    thresholds: tuple[float, ...]   # N 個切點 → N+1 個 buckets
    bucket_labels: tuple[str, ...]  # N+1 個 bucket 範圍標籤
    painful_index: int = 4          # >= 此 index 視為紅字(預設 walk 起算)

    def __post_init__(self) -> None:
        expected = len(self.thresholds) + 1
        if len(self.bucket_labels) != expected:
            raise ValueError(
                f"{self.name}: expected {expected} bucket_labels, got {len(self.bucket_labels)}"
            )

    @property
    def n_buckets(self) -> int:
        return len(self.thresholds) + 1

    def bucket_index(self, value: float) -> int:
        """value 落在第幾個 bucket(0 為最快)。"""
        for i, threshold in enumerate(self.thresholds):
            if value < threshold:
                return i
        return len(self.thresholds)

    def color_for(self, value: float | None) -> str:
        """value 對應的 ANSI 顏色碼。None → dim。"""
        if value is None:
            return "2"
        return BUCKET_COLOR_CODES[self.bucket_index(value)]

    def transport_for(self, value: float | None) -> str:
        """value 對應的交通工具名稱。None → '—'。"""
        if value is None:
            return "—"
        return TRANSPORT_LABELS[self.bucket_index(value)]

    def emoji_for(self, value: float | None) -> str:
        if value is None:
            return " "
        return TRANSPORT_EMOJI[self.bucket_index(value)]

    def is_red(self, value: float | None) -> bool:
        if value is None:
            return False
        return self.bucket_index(value) >= self.painful_index


# 預設 4 指標的 buckets——基於對 TSMC 內部環境的判斷
METRIC_CONFIGS: dict[str, MetricBucketConfig] = {
    "ttft": MetricBucketConfig(
        name="ttft",
        display_name="TTFT",
        subtitle="Time to first token",
        thresholds=(0.5, 1.0, 3.0, 10.0, 30.0),
        bucket_labels=("<0.5s", "0.5-1s", "1-3s", "3-10s", "10-30s", ">30s"),
    ),
    "max_gap": MetricBucketConfig(
        name="max_gap",
        display_name="Max Gap",
        subtitle="Longest pause mid-stream",
        thresholds=(0.3, 1.0, 3.0, 5.0, 10.0),
        bucket_labels=("<0.3s", "0.3-1s", "1-3s", "3-5s", "5-10s", ">10s"),
    ),
    "time_to_readable": MetricBucketConfig(
        name="time_to_readable",
        display_name="Readable",
        subtitle="Time to a complete thought",
        thresholds=(2.0, 5.0, 10.0, 30.0, 60.0),
        bucket_labels=("<2s", "2-5s", "5-10s", "10-30s", "30-60s", ">60s"),
    ),
    "latency": MetricBucketConfig(
        name="latency",
        display_name="Latency",
        subtitle="End-to-end LLM time",
        thresholds=(5.0, 15.0, 30.0, 60.0, 120.0),
        bucket_labels=("<5s", "5-15s", "15-30s", "30-60s", "60-120s", ">120s"),
    ),
}


# 「可讀」門檻
READABLE_THRESHOLD_CHARS = 60


# ---------------------------------------------------------------------------
# Timestamp parsing
# OpenCode 的 time 欄位可能是多種格式:
#   - Unix epoch seconds (float)
#   - Unix epoch milliseconds (int, 通常 13 位數)
#   - ISO 8601 string (e.g. "2025-01-15T10:30:00Z")
# 我們嘗試自動偵測。
# ---------------------------------------------------------------------------

# 區分秒 vs 毫秒的閾值
# Unix epoch seconds 在 2001 後是 10 位數(~10^9)
# 毫秒則是 13 位數(~10^12)
# 切點選 10^11(約西元 5138 年的秒數,或 1973 年的毫秒)
EPOCH_MS_THRESHOLD = 1e11


def parse_timestamp(value) -> float | None:
    """把 OpenCode 的 time 值轉成 wall-clock epoch seconds (float)。

    支援:
      - int/float 數值(自動偵測秒 vs 毫秒)
      - ISO 8601 字串
      - None 或無效輸入回 None
    """
    if value is None:
        return None
    # 數值:秒或毫秒
    if isinstance(value, (int, float)):
        if value <= 0:
            return None
        if value >= EPOCH_MS_THRESHOLD:
            return value / 1000.0
        return float(value)
    # 字串:嘗試 ISO 8601 或數字字串
    if isinstance(value, str):
        # 純數字字串(防 JSON 把大數字當字串)
        try:
            return parse_timestamp(float(value))
        except ValueError:
            pass
        # ISO 8601
        try:
            from datetime import datetime
            # 處理 "Z" 結尾
            normalized = value.rstrip("Z")
            if normalized.endswith("+00:00") or "T" in normalized:
                dt = datetime.fromisoformat(normalized)
                return dt.timestamp()
        except (ValueError, AttributeError):
            pass
    return None


# ----- Domain Events: 「LLM call 生命週期」 ----------------------------------
# 這些是從 SSE Layer 翻譯出來的,Metrics Layer 只認這些事件,
# 跟 OpenCode SSE 內部細節解耦。


@dataclass(frozen=True)
class LlmCallStarted:
    """一輪 LLM call 開始(SSE Layer 偵測到 assistant message 出現)。"""
    call_id: str       # 用 messageID,跨事件追蹤
    session_id: str
    at: float          # wall-clock seconds (time.time())


@dataclass(frozen=True)
class LlmTokenChunkReceived:
    """LLM 吐出一個 text/reasoning chunk。

    這個事件每 delta 都會 emit,所以可能一個 call 內出現幾十次。
    Aggregator 用它算 inter-token gap、time-to-readable。
    """
    call_id: str
    session_id: str
    at: float
    char_count: int    # 這個 chunk 的字元數(直接 len(delta_string))


@dataclass(frozen=True)
class LlmCallCompleted:
    """這輪 LLM call 結束(SSE Layer 偵測到 session.idle 或下一個 message 開始)。"""
    call_id: str
    session_id: str
    at: float


# Union 給 type checker / IDE 用
DomainEvent = LlmCallStarted | LlmTokenChunkReceived | LlmCallCompleted


# ----- Records: 一個 LLM call 的完整生命 ------------------------------------


@dataclass
class LlmCallRecord:
    """單一 LLM call 的時序紀錄。可變,因為事件會分批抵達。"""
    call_id: str
    session_id: str
    started_at: float
    first_token_at: float | None = None
    completed_at: float | None = None

    # Inter-token gap tracking
    last_token_at: float | None = None  # 用來算下個 gap
    max_inter_token_gap: float = 0.0    # 此 call 內最大 token 間隔

    # Time-to-readable tracking
    chars_accumulated: int = 0
    time_to_readable: float | None = None  # 達到 READABLE_THRESHOLD_CHARS 那刻 - started_at

    @property
    def ttft_seconds(self) -> float | None:
        """Time To First Token。沒有 first token 就回 None。"""
        if self.first_token_at is None:
            return None
        return self.first_token_at - self.started_at

    @property
    def latency_seconds(self) -> float | None:
        """End-to-end LLM latency。沒結束就回 None。"""
        if self.completed_at is None:
            return None
        return self.completed_at - self.started_at

    @property
    def is_complete(self) -> bool:
        return self.completed_at is not None


# ----- Snapshot: 給 dashboard 拉的「當下狀態」 ------------------------------


@dataclass(frozen=True)
class BucketedHistogram:
    """指標分佈直方圖。可變長度,配合 per-metric bucket config。

    counts[i] 對應 config.bucket_labels[i]。
    """
    counts: tuple[int, ...]
    config: MetricBucketConfig

    @property
    def total(self) -> int:
        return sum(self.counts)

    @property
    def percentages(self) -> tuple[float, ...]:
        t = self.total
        if t == 0:
            return tuple(0.0 for _ in self.counts)
        return tuple(c / t * 100 for c in self.counts)


# 向後相容別名 — 之前叫 LatencyHistogram,現在用 BucketedHistogram
LatencyHistogram = BucketedHistogram


@dataclass(frozen=True)
class Snapshot:
    """給 dashboard 拉,代表「當下」的指標狀態。

    None 欄位代表「還沒有足夠資料」,前端應顯示 "—" 而非 0。
    """
    # --- TTFT(輔助指標)---
    latest_ttft: float | None
    p50_ttft: float | None
    p95_ttft: float | None
    ttft_histogram: BucketedHistogram

    # --- End-to-end latency ---
    latest_latency: float | None
    p50_latency: float | None
    p95_latency: float | None
    latency_histogram: BucketedHistogram

    # --- Max inter-token gap(主指標:抓「中途卡頓」)---
    # latest_max_gap 包含「active call 進行中」的 running max gap,
    # 不只是已完成 call 的最後一個
    latest_max_gap: float | None
    p50_max_gap: float | None
    p95_max_gap: float | None
    max_gap_histogram: BucketedHistogram

    # --- Silent time(即時體感:「現在沉默多久了」)---
    # 對 active call 即時計算:now - last_token_at
    # None 代表「目前沒有 active call 在 streaming」
    seconds_since_last_token: float | None

    # --- Time-to-readable(看到一段話的時間)---
    latest_time_to_readable: float | None
    p50_time_to_readable: float | None
    p95_time_to_readable: float | None
    time_to_readable_histogram: BucketedHistogram

    # --- 整體狀態 ---
    active_calls: int        # 目前還沒結束的 LLM call 數
    total_completed: int     # 統計視窗內已完成的 call 總數
