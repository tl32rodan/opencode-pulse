# opencode-pulse

> Watch your OpenCode latency travel from ✈ jet to 🐢 turtle.

A terminal dashboard that monitors LLM response latency for [OpenCode](https://opencode.ai) sessions. Built for engineers (and their managers) who need to *feel* whether an AI coding agent is performing well, not parse numbers.

## What it shows

Four latency metrics — each visualized with a transport-speed metaphor that anyone can read at a glance:

| Metric | What it answers |
|---|---|
| **TTFT** | How long before the LLM starts responding? |
| **Max Gap** | What's the longest mid-stream pause? |
| **Readable** | How long until I can read a complete thought? |
| **Latency** | End-to-end LLM working time |

Each metric maps to one of six transport tiers, fast to slow:

```
✈ jet  →  🚄 train  →  🚗 car  →  🚲 bike  →  🚶 walk  →  🐢 turtle
```

A `VERDICT` line in the dashboard tells you the overall experience in one word — `GOOD` / `POOR` / `TERRIBLE` — based on how many metrics are at `walk` or worse.

## Why it exists

LLM dashboards usually show numbers (`p95 = 8.2s`). Numbers are great for engineers, but useless for the EE manager who just wants to know *"is the AI fast enough to be worth it?"*

opencode-pulse translates numbers into a metaphor anyone can read:

> "Max gap is on **walk** today. Latency is on **turtle**. Verdict: TERRIBLE."

You don't need to know what 8.2 seconds means. You know what walking and turtles mean.

## Install

Requires Python 3.10+ and a running [OpenCode](https://opencode.ai) server (default `localhost:4096`).

```bash
git clone https://github.com/YOUR_USERNAME/opencode-pulse
cd opencode-pulse
pip install -e .
```

`pip install -e .` registers the `opencode-pulse` command on your `PATH` so you can launch the dashboard from any directory. The install is editable — code changes take effect immediately, no reinstall needed. Zero runtime dependencies (pure stdlib); pip is only used to wire up the entry point.

If you'd rather skip pip entirely, you can still run it as a module from the repo root — see the next section.

## Run

```bash
# Make sure `opencode serve` is running, then (from any directory):
opencode-pulse

# Show emojis (some terminals/fonts may misalign):
OPENCODE_PULSE_EMOJI=1 opencode-pulse

# Verify event translation without running the dashboard:
opencode-pulse --dry-run -v

# Or, without installing, from the repo root:
python3 -m opencode_pulse.cli
```

## What it looks like

```
  OpenCode LLM Latency Monitor                            active:1  done:42

  Silent for:  2.30s

  ┌── TTFT ────────┐ ┌── Max Gap ─────┐ ┌── Readable ────┐ ┌── Latency ─────┐
  │                │ │                │ │                │ │                │
  │     0.82s      │ │     1.50s      │ │     5.42s      │ │     27.45s     │
  │     train      │ │      car       │ │      car       │ │      car       │
  └────────────────┘ └────────────────┘ └────────────────┘ └────────────────┘

  VERDICT  ●  GOOD    all metrics within comfortable range

  TTFT — Time to first token  p50 0.94s  p95 2.81s        MAX GAP — Longest pause mid-stream  p50 0.62s  p95 4.30s
     <0.5s  ███████████████          26  ( 65.0%)  jet       <0.3s  ██████████████          24  ( 60.0%)  jet
    0.5-1s  ████                      8  ( 20.0%)  train    0.3-1s  ██████                  10  ( 25.0%)  train
      1-3s  ██                        4  ( 10.0%)  car        1-3s  ██                       4  ( 10.0%)  car
     3-10s  █                         2  (  5.0%)  bike       3-5s                            0  (  0.0%)  bike
    10-30s                            0  (  0.0%)  walk      5-10s  █                         2  (  5.0%)  walk
      >30s                            0  (  0.0%)  turtle     >10s                            0  (  0.0%)  turtle

  ... (Readable and Latency histograms below, same structure)
```

Colors map to the same tier scale: green → cyan → green-dim → yellow → red → bright-red.

## How it works

```
OpenCode HTTP API (SSE /event)
        ↓ subscribe
  ┌──────────────────────────┐
  │  sse_listener.py         │  ← Parse SSE, translate to DomainEvent
  └─────────────┬────────────┘
                ↓
  ┌──────────────────────────┐
  │  aggregator.py           │  ← Build LlmCallRecord, compute Snapshot
  └─────────────┬────────────┘
                ↓
  ┌──────────────────────────┐
  │  cli.py + render.py      │  ← ANSI dashboard, refresh every 1s
  └──────────────────────────┘
```

Key design decisions:

- **Per-metric buckets**: TTFT and Latency have very different "normal" ranges, so each metric defines its own thresholds. See `METRIC_CONFIGS` in `opencode_pulse/domain.py`.
- **Historical message filter**: Only messages created *after* the listener starts are counted. Stops your dashboard from being polluted by ancient sessions.
- **OpenCode's clock, not ours**: `started_at` / `completed_at` come from OpenCode's own timestamps (`info.time.created/completed`), not from wall-clock-on-SSE-arrival. This is what lets the dashboard survive connection blips.

## Project structure

```
opencode_pulse/
├── domain.py         # Pure data types: bucket configs, records, snapshots
├── aggregator.py     # Event → state → snapshot (pure, testable)
├── sse_listener.py   # OpenCode SSE → DomainEvent translator
├── cli.py            # ANSI dashboard, entry point
└── render.py         # Pure rendering helpers (sparkline, bars, verdict)

test_*.py             # 92 unit tests
demo_render.py        # Render the dashboard with fake data (no OpenCode needed)
```

## Tweaking thresholds

The default thresholds reflect what I consider "normal" for an enterprise air-gapped LLM environment, where >10s latency is common. If your setup is faster (or even slower), edit `METRIC_CONFIGS` in `opencode_pulse/domain.py`:

```python
"latency": MetricBucketConfig(
    name="latency",
    display_name="Latency",
    subtitle="End-to-end LLM time",
    thresholds=(5.0, 15.0, 30.0, 60.0, 120.0),  # ← adjust these
    bucket_labels=("<5s", "5-15s", "15-30s", "30-60s", "60-120s", ">120s"),
),
```

## Limitations

- Counts **only** LLM calls that started after `opencode-pulse` connected. Historical messages are ignored on purpose — see code comments for why.
- The `✈` emoji renders as 1 cell in most fonts but some fonts render it as 2 cells, which breaks alignment. Workaround: edit `EMOJI_DISPLAY_WIDTH["✈"] = 2` in `domain.py`.
- The dashboard ignores `chunk` field types other than `text` / `reasoning`. Tool argument streaming doesn't contribute to "LLM working time" — by design.

## Acknowledgement

Built on top of OpenCode's HTTP/SSE API. The name shares ground with [fetep/opencode-pulse](https://github.com/fetep/opencode-pulse) (which monitors session attention/permissions); we focus on latency. Functions complement each other.

## License

MIT.
