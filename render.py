"""
Pure rendering helpers for the CLI.

抽出來的純函式集合,讓 cli.py 專注做「整合 + 主迴圈」。
這些函式:
  - 不碰 I/O
  - 不維護全域狀態
  - 給定相同輸入永遠回相同輸出 → 完全可測

設計原則:
  - 一個函式做一件事(SRP)
  - 顏色 / 標籤決定全部走 MetricBucketConfig,本檔不重複定義
"""

from __future__ import annotations

from dataclasses import dataclass

from opencode_pulse.domain import METRIC_CONFIGS, Snapshot


# ---------------------------------------------------------------------------
# Sparkline
# ---------------------------------------------------------------------------

SPARKLINE_CHARS = "▁▂▃▄▅▆▇█"


def render_sparkline(values: list[float], width: int = 20) -> str:
    if not values:
        return " " * width

    recent = values[-width:]
    lo = min(recent)
    hi = max(recent)

    if hi == lo:
        return SPARKLINE_CHARS[0] * len(recent)

    out = []
    n_chars = len(SPARKLINE_CHARS)
    for v in recent:
        ratio = (v - lo) / (hi - lo)
        idx = min(int(ratio * n_chars), n_chars - 1)
        out.append(SPARKLINE_CHARS[idx])
    return "".join(out)


# ---------------------------------------------------------------------------
# Fractional bar
# ---------------------------------------------------------------------------

FRACTIONAL_BAR_CHARS = "▏▎▍▌▋▊▉█"


def render_fractional_bar(percentage: float, width: int) -> str:
    if percentage <= 0:
        return ""
    if percentage >= 100:
        return "█" * width

    total_eighths = percentage / 100 * width * 8
    full_blocks = int(total_eighths // 8)
    remainder = int(total_eighths % 8)

    bar = "█" * full_blocks
    if remainder > 0:
        bar += FRACTIONAL_BAR_CHARS[remainder - 1]
    return bar


# ---------------------------------------------------------------------------
# Verdict — 整體體驗評估
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Verdict:
    label: str           # "GOOD" / "POOR" / "TERRIBLE" / "NO DATA"
    color_code: str
    one_liner: str
    red_count: int       # 紅字指標數


def count_red_metrics(snap: Snapshot) -> int:
    """數一下當下 4 個指標有幾個落在 walk 或 turtle bucket。"""
    red = 0
    pairs = [
        ("ttft", snap.latest_ttft),
        ("max_gap", snap.latest_max_gap),
        ("time_to_readable", snap.latest_time_to_readable),
        ("latency", snap.latest_latency),
    ]
    for metric_name, value in pairs:
        config = METRIC_CONFIGS[metric_name]
        if config.is_red(value):
            red += 1
    return red


def classify_verdict(snap: Snapshot) -> Verdict:
    """根據紅字數量決定 verdict。

    沒資料 → NO DATA
    0 紅   → GOOD
    1 紅   → POOR
    2+ 紅  → TERRIBLE
    """
    # 至少要有一個指標有當前值才算「有資料」
    has_any_value = any(
        v is not None
        for v in (snap.latest_ttft, snap.latest_max_gap,
                  snap.latest_time_to_readable, snap.latest_latency)
    )
    if not has_any_value:
        return Verdict(
            label="NO DATA", color_code="2",
            one_liner="waiting for first LLM call...", red_count=0,
        )

    red = count_red_metrics(snap)
    if red == 0:
        return Verdict(
            label="GOOD", color_code="32",
            one_liner="all metrics within comfortable range",
            red_count=0,
        )
    if red == 1:
        return Verdict(
            label="POOR", color_code="33",
            one_liner=f"{red} metric on walk or turtle",
            red_count=red,
        )
    return Verdict(
        label="TERRIBLE", color_code="91",
        one_liner=f"{red} metrics on walk or turtle",
        red_count=red,
    )
