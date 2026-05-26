#!/usr/bin/env python3
"""
OpenCode Latency Monitor — CLI dashboard.

EE 老闆瞄一眼就有感的 terminal dashboard。

跑法:
  python3 -m opencode_pulse.cli
  python3 -m opencode_pulse.cli --dry-run -v
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
import urllib.request

from opencode_pulse.aggregator import MetricsAggregator
from opencode_pulse.domain import METRIC_CONFIGS, MetricBucketConfig, Snapshot
from opencode_pulse.render import (
    classify_verdict,
    render_fractional_bar,
    render_sparkline,
)
from opencode_pulse.sse_listener import run_listener


# ---------------------------------------------------------------------------
# ANSI
# ---------------------------------------------------------------------------

class Ansi:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    CLEAR_SCREEN = "\033[2J\033[H"

    @staticmethod
    def color(code: str) -> str:
        return f"\033[{code}m"

    @classmethod
    def colored(cls, text: str, code: str, bold: bool = False) -> str:
        prefix = cls.color(code)
        if bold:
            prefix = cls.BOLD + prefix
        return f"{prefix}{text}{cls.RESET}"


# Emoji 用不用看環境
# 預設關掉,因為 air-gap terminal font 可能不支援
USE_EMOJI = os.environ.get("OPENCODE_PULSE_EMOJI", "0") == "1"


BAR_WIDTH = 22
SPARKLINE_WIDTH = 24
BOX_WIDTH = 18    # 每個 compact 框寬度
N_BOXES = 4       # 4 個並排框

# Histogram block 整體寬度(label + bar + count + pct + transport + 間距)
HISTOGRAM_BLOCK_WIDTH = 56
HISTOGRAM_GAP = 4   # 兩個並排 block 之間的空格


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_value(v: float | None, suffix: str = "s") -> str:
    if v is None:
        return "—"
    return f"{v:.2f}{suffix}"


def transport_display(config: MetricBucketConfig, value: float | None) -> str:
    """顯示交通工具:有 emoji 就 emoji + 名稱,否則純名稱。"""
    name = config.transport_for(value)
    if value is None:
        return name
    if USE_EMOJI:
        return f"{config.emoji_for(value)} {name}"
    return name


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------

def render_header(snap: Snapshot) -> str:
    title = "OpenCode LLM Latency Monitor"
    stats = f"active:{snap.active_calls}  done:{snap.total_completed}"
    width = 80
    padding = max(0, width - len(title) - len(stats) - 4)
    title_styled = Ansi.colored(title, "37", bold=True)
    stats_styled = Ansi.colored(stats, "2")
    return f"  {title_styled}{' ' * padding}{stats_styled}"


def render_silent_line(snap: Snapshot) -> str:
    """Silent for 一行。"""
    silent = snap.seconds_since_last_token
    # silent 用 max_gap 的 config 上色(同樣是「LLM 沒回應」的範疇)
    color = METRIC_CONFIGS["max_gap"].color_for(silent)
    label = Ansi.colored("Silent for:", "2")
    value = Ansi.colored(format_value(silent), color, bold=True)
    return f"  {label}  {value}"


def render_metric_boxes(snap: Snapshot) -> list[str]:
    """4 個並排 compact 框。

    每框 5 行(含上下邊框):
      ┌─ TTFT ──────────┐
      │                 │
      │     0.82s       │
      │     ✈ jet       │
      └─────────────────┘
    """
    metrics = [
        ("ttft", snap.latest_ttft),
        ("max_gap", snap.latest_max_gap),
        ("time_to_readable", snap.latest_time_to_readable),
        ("latency", snap.latest_latency),
    ]

    box_lines: list[list[str]] = [[] for _ in range(5)]   # 5 行

    for metric_name, value in metrics:
        config = METRIC_CONFIGS[metric_name]
        inner = BOX_WIDTH - 2
        color = config.color_for(value)

        # 上邊框含標題
        title = config.display_name
        title_str = f" {title} "
        bar_left = "─" * 2
        bar_right = "─" * (inner - len(title_str) - len(bar_left))
        top = f"┌{bar_left}{title_str}{bar_right}┐"

        # 第二行:空
        blank = f"│{' ' * inner}│"

        # 第三行:數值置中(無 emoji,用普通 center 沒問題)
        value_str = format_value(value)
        value_padded = value_str.center(inner)
        value_colored = Ansi.colored(value_padded, color, bold=True)
        value_line = f"│{value_colored}│"

        # 第四行:交通工具(可能有 emoji,用 _center_to_width)
        transport = transport_display(config, value)
        transport_padded = _center_to_width(transport, inner)
        transport_colored = Ansi.colored(transport_padded, color)
        transport_line = f"│{transport_colored}│"

        # 下邊框
        bottom = f"└{'─' * inner}┘"

        box_lines[0].append(top)
        box_lines[1].append(blank)
        box_lines[2].append(value_line)
        box_lines[3].append(transport_line)
        box_lines[4].append(bottom)

    # 用空格接起來
    return ["  " + " ".join(line) for line in box_lines]


def render_verdict_line(snap: Snapshot) -> str:
    verdict = classify_verdict(snap)
    indicator = Ansi.colored("●", verdict.color_code, bold=True)
    label = Ansi.colored(verdict.label, verdict.color_code, bold=True)
    one_liner = Ansi.colored(verdict.one_liner, "2")
    return f"  VERDICT  {indicator}  {label}    {one_liner}"


def _visible_len(s: str) -> int:
    """字串去掉 ANSI escape 後的螢幕渲染寬度。

    用於 ANSI 文字的對齊——考量 emoji wide chars。
    """
    import re
    from opencode_pulse.domain import display_width
    stripped = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", s)
    return display_width(stripped)


def _pad_to_width(s: str, width: int) -> str:
    """補空格到目標可見寬度(ANSI 不算,emoji 算 2)。"""
    pad = width - _visible_len(s)
    if pad <= 0:
        return s
    return s + " " * pad


def _center_to_width(s: str, width: int) -> str:
    """把字串居中到目標可見寬度。考量 emoji。

    str.center() 用 len() 算,emoji 在的時候會錯位。
    """
    visible = _visible_len(s)
    if visible >= width:
        return s
    total_pad = width - visible
    left = total_pad // 2
    right = total_pad - left
    return " " * left + s + " " * right


def render_histogram_block(
    metric_name: str,
    p50: float | None,
    p95: float | None,
    histogram,
) -> list[str]:
    """單一指標的 histogram 區塊。每行寬度固定 = HISTOGRAM_BLOCK_WIDTH。"""
    config = METRIC_CONFIGS[metric_name]
    title = Ansi.colored(config.display_name.upper(), "37", bold=True)
    subtitle = Ansi.colored(f"— {config.subtitle}", "2")
    p50_color = config.color_for(p50)
    p95_color = config.color_for(p95)
    p50_styled = Ansi.colored(format_value(p50), p50_color)
    p95_styled = Ansi.colored(format_value(p95), p95_color)

    header = (
        f"{title} {subtitle}  "
        f"{Ansi.colored('p50', '2')} {p50_styled}  "
        f"{Ansi.colored('p95', '2')} {p95_styled}"
    )

    lines = [_pad_to_width(header, HISTOGRAM_BLOCK_WIDTH)]

    pcts = histogram.percentages
    for i, label in enumerate(config.bucket_labels):
        count = histogram.counts[i]
        pct = pcts[i]
        from opencode_pulse.domain import BUCKET_COLOR_CODES, TRANSPORT_LABELS
        bucket_color = BUCKET_COLOR_CODES[i]
        transport_name = TRANSPORT_LABELS[i]
        bar = render_fractional_bar(pct, BAR_WIDTH)
        bar_colored = Ansi.colored(bar.ljust(BAR_WIDTH), bucket_color)
        transport_styled = Ansi.colored(transport_name, "2")
        row = f"{label:>8}  {bar_colored}  {count:>3}  ({pct:5.1f}%)  {transport_styled}"
        lines.append(_pad_to_width(row, HISTOGRAM_BLOCK_WIDTH))

    return lines


def pair_blocks(left: list[str], right: list[str]) -> list[str]:
    """把兩個高度可能不同的 block 並排接起來。

    短的那個會被空行 pad 到一樣高。
    """
    gap = " " * HISTOGRAM_GAP
    height = max(len(left), len(right))
    left_padded = left + [""] * (height - len(left))
    right_padded = right + [""] * (height - len(right))
    return [
        f"  {_pad_to_width(l, HISTOGRAM_BLOCK_WIDTH)}{gap}{r}"
        for l, r in zip(left_padded, right_padded)
    ]


def render_footer(refresh: float) -> str:
    return Ansi.colored(
        f"  Updates every {refresh:.0f}s · Ctrl-C to quit"
        + ("  · emoji ON" if USE_EMOJI else "  · emoji OFF (set OPENCODE_PULSE_EMOJI=1)"),
        "2",
    )


def render_full_dashboard(snap: Snapshot, refresh: float) -> str:
    parts: list[str] = [Ansi.CLEAR_SCREEN]
    parts.append(render_header(snap))
    parts.append("")
    parts.append(render_silent_line(snap))
    parts.append("")
    parts.extend(render_metric_boxes(snap))
    parts.append("")
    parts.append(render_verdict_line(snap))
    parts.append("")

    # 2x2 histogram layout
    ttft_block = render_histogram_block(
        "ttft", snap.p50_ttft, snap.p95_ttft, snap.ttft_histogram,
    )
    max_gap_block = render_histogram_block(
        "max_gap", snap.p50_max_gap, snap.p95_max_gap, snap.max_gap_histogram,
    )
    readable_block = render_histogram_block(
        "time_to_readable",
        snap.p50_time_to_readable, snap.p95_time_to_readable,
        snap.time_to_readable_histogram,
    )
    latency_block = render_histogram_block(
        "latency", snap.p50_latency, snap.p95_latency, snap.latency_histogram,
    )

    # Row 1: TTFT | Max Gap
    parts.extend(pair_blocks(ttft_block, max_gap_block))
    parts.append("")
    # Row 2: Readable | Latency
    parts.extend(pair_blocks(readable_block, latency_block))
    parts.append("")
    parts.append(render_footer(refresh))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def discover_directory(base_url: str) -> str:
    url = f"{base_url.rstrip('/')}/session"
    with urllib.request.urlopen(url, timeout=10) as resp:
        sessions = json.loads(resp.read())
    if not isinstance(sessions, list) or not sessions:
        sys.exit("[FATAL] No sessions found.")
    for s in sessions:
        for key in ("directory", "projectPath", "cwd", "path"):
            if key in s and s[key]:
                return s[key]
    sys.exit(f"[FATAL] Cannot find directory in keys: {list(sessions[0].keys())}")


def run_dashboard(aggregator: MetricsAggregator, refresh: float) -> None:
    try:
        while True:
            snap = aggregator.snapshot()
            output = render_full_dashboard(snap, refresh)
            sys.stdout.write(output)
            sys.stdout.flush()
            time.sleep(refresh)
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:4096")
    parser.add_argument("--directory")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--refresh", type=float, default=1.0)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    directory = args.directory or discover_directory(args.url)
    print(f"Monitoring directory: {directory}", file=sys.stderr)
    print(f"Filter: only counting LLM calls started after this moment.",
          file=sys.stderr)

    if args.dry_run:
        print("=== DRY-RUN ===", file=sys.stderr)

        def on_event(event):
            print(f"  → {type(event).__name__}: {event}", file=sys.stderr)

        run_listener(args.url, directory, aggregator=None, on_translated=on_event)
        return

    aggregator = MetricsAggregator()
    listener_thread = threading.Thread(
        target=run_listener,
        args=(args.url, directory, aggregator),
        daemon=True,
    )
    listener_thread.start()
    run_dashboard(aggregator, args.refresh)


if __name__ == "__main__":
    main()
