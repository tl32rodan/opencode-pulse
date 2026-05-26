"""Visual smoke test for the new dashboard layout."""

import random
import sys

from opencode_pulse.aggregator import MetricsAggregator
from opencode_pulse.cli import render_full_dashboard
from opencode_pulse.domain import (
    LlmCallCompleted,
    LlmCallStarted,
    LlmTokenChunkReceived,
)


def simulate_call(agg, call_id, base, ttft, latency, num_chunks=20, max_gap=None, chars_per_chunk=15):
    agg.handle(LlmCallStarted(call_id, "s1", at=base))
    agg.handle(LlmTokenChunkReceived(call_id, "s1", at=base + ttft, char_count=chars_per_chunk))
    t = base + ttft
    remaining_time = latency - ttft
    avg_gap = remaining_time / max(num_chunks, 1)
    for i in range(num_chunks - 1):
        gap = avg_gap
        if max_gap and i == num_chunks // 2:
            gap = max_gap
        t += gap
        agg.handle(LlmTokenChunkReceived(call_id, "s1", at=t, char_count=chars_per_chunk))
    agg.handle(LlmCallCompleted(call_id, "s1", at=base + latency))


def main():
    agg = MetricsAggregator()
    random.seed(42)

    for i in range(40):
        base = i * 300.0
        roll = random.random()
        if roll < 0.5:
            simulate_call(agg, f"c{i}", base, ttft=random.uniform(0.3, 0.8),
                          latency=random.uniform(2, 8))
        elif roll < 0.8:
            simulate_call(agg, f"c{i}", base, ttft=random.uniform(1, 3),
                          latency=random.uniform(10, 30),
                          max_gap=random.uniform(1, 3))
        elif roll < 0.95:
            simulate_call(agg, f"c{i}", base, ttft=random.uniform(3, 10),
                          latency=random.uniform(30, 90),
                          max_gap=random.uniform(3, 10))
        else:
            simulate_call(agg, f"c{i}", base, ttft=random.uniform(15, 30),
                          latency=random.uniform(150, 250),
                          max_gap=random.uniform(10, 30))

    active_base = 50000.0
    agg.handle(LlmCallStarted("c-active", "s1", at=active_base))
    agg.handle(LlmTokenChunkReceived("c-active", "s1", at=active_base + 0.5, char_count=10))

    snap = agg.snapshot(now=active_base + 12.5)
    output = render_full_dashboard(snap, refresh=1.0)
    sys.stdout.write(output)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
