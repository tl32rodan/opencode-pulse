#!/usr/bin/env python3
"""
OpenCode SSE Probe v3
=====================

重大修正:OpenCode 的 /event endpoint 需要 ?directory=<project_path>。
v1/v2 沒帶這個參數,所以 SSE 連得上但收不到 project 內的事件,
這就是你看到「JSON 是空的 {}」的根因。

v3 流程:
  1. 先打 GET /session 列出 sessions,拿到 project directory
  2. 用 directory 訂閱 /event?directory=...
  3. 同時也訂閱 /global/event 做對照
  4. 印出每種事件的真實結構

跑法:python3 probe_sse_v3.py
如果有多個 project,會用第一個。要指定的話用 --directory <path>
"""

import argparse
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from typing import Any


def fetch_json(url: str) -> Any:
    """GET 一個 JSON endpoint,純 stdlib。"""
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def discover_directory(base_url: str, explicit: str | None) -> str:
    """從 /session 列表找出第一個 project directory。"""
    if explicit:
        print(f"[INFO] Using explicit directory: {explicit}")
        return explicit

    sessions_url = f"{base_url.rstrip('/')}/session"
    print(f"[INFO] Discovering directory from {sessions_url}")
    try:
        sessions = fetch_json(sessions_url)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"[FATAL] Cannot list sessions: {type(e).__name__}: {e}")

    if not isinstance(sessions, list) or not sessions:
        sys.exit("[FATAL] No sessions found. Create one in OpenCode first.")

    # 印出 session 結構,幫助診斷
    print(f"[INFO] Found {len(sessions)} session(s). First session keys: {list(sessions[0].keys())}")

    # 找 directory 欄位(可能叫 directory / projectPath / cwd / projectID)
    candidate_fields = ["directory", "projectPath", "cwd", "path"]
    for session in sessions:
        for field in candidate_fields:
            if field in session and session[field]:
                directory = session[field]
                print(f"[INFO] Found directory via field '{field}': {directory}")
                return directory

    # 都找不到,印出 session 完整結構讓使用者人工判斷
    print("\n[WARN] Could not auto-detect directory. First session full content:")
    print(json.dumps(sessions[0], indent=2, ensure_ascii=False))
    sys.exit("\n[FATAL] Please re-run with --directory <path>")


def summarize(obj: Any, depth: int = 0, max_depth: int = 3) -> Any:
    """巢狀物件折疊。"""
    if depth >= max_depth:
        if isinstance(obj, dict):
            return f"{{...{len(obj)} keys: {list(obj.keys())[:5]}}}"
        if isinstance(obj, list):
            return f"[...{len(obj)} items]"
        if isinstance(obj, str) and len(obj) > 80:
            return obj[:60] + f"...({len(obj)} chars)"
        return obj

    if isinstance(obj, dict):
        return {k: summarize(v, depth + 1, max_depth) for k, v in obj.items()}
    if isinstance(obj, list):
        if len(obj) > 3:
            return [summarize(x, depth + 1, max_depth) for x in obj[:3]] + [
                f"...({len(obj) - 3} more)"
            ]
        return [summarize(x, depth + 1, max_depth) for x in obj]
    if isinstance(obj, str) and len(obj) > 200:
        return obj[:150] + f"...({len(obj)} chars)"
    return obj


class EventStream:
    """訂閱單一 SSE endpoint 並做統計。"""

    def __init__(self, label: str, url: str):
        self.label = label
        self.url = url
        self.counter: Counter[str] = Counter()
        self.sizes: defaultdict[str, list[int]] = defaultdict(list)
        self.shown: set[str] = set()
        self.delta_count = 0
        self.stopped = False

    def run(self, timeout: float) -> None:
        print(f"[{self.label}] Connecting: {self.url}")
        req = urllib.request.Request(self.url, headers={"Accept": "text/event-stream"})
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                buffer = ""
                for raw_line in resp:
                    if self.stopped or time.monotonic() - start > timeout:
                        return
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\n")
                    if line.startswith("data:"):
                        buffer += line[5:].lstrip()
                    elif line == "":
                        if buffer:
                            self._handle(buffer)
                            buffer = ""
        except Exception as e:  # noqa: BLE001
            print(f"[{self.label}] ERROR: {type(e).__name__}: {e}")

    def _handle(self, raw: str) -> None:
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            print(f"[{self.label}] non-JSON: {raw[:100]}")
            return

        event_type = event.get("type", "<no-type>")
        properties = event.get("properties", {})

        self.counter[event_type] += 1
        self.sizes[event_type].append(len(raw))

        if event_type == "message.part.updated":
            self._handle_delta(properties)
            return

        if event_type not in self.shown:
            self.shown.add(event_type)
            print(f"\n[{self.label}] === First sighting: {event_type} === ({len(raw)} bytes)")
            print(f"  properties keys: {list(properties.keys()) if isinstance(properties, dict) else 'N/A'}")
            print("  Summary:")
            for line in json.dumps(summarize(event), indent=2, ensure_ascii=False).split("\n"):
                print(f"  {line}")

    def _handle_delta(self, properties: dict) -> None:
        self.delta_count += 1
        if not isinstance(properties, dict):
            return
        part = properties.get("part", {})
        delta = properties.get("delta", "")

        if self.delta_count <= 3:
            print(f"\n[{self.label}] === message.part.updated #{self.delta_count} ===")
            print(f"  delta: {delta!r}")
            if isinstance(part, dict):
                print(f"  part keys: {list(part.keys())}")
                for key in ("type", "id", "messageID", "sessionID", "tokens", "usage", "time", "cost"):
                    if key in part:
                        print(f"  part.{key}: {part[key]}")
        elif self.delta_count == 4:
            print(f"\n[{self.label}] ... further deltas counted silently")
        else:
            print(".", end="", flush=True)

    def summary(self) -> None:
        print(f"\n=== [{self.label}] SUMMARY ===")
        if not self.counter:
            print("  (no events)")
            return
        for event_type, count in self.counter.most_common():
            avg = sum(self.sizes[event_type]) / len(self.sizes[event_type])
            print(f"  {count:>5}  avg {avg:>6.0f}B  {event_type}")
        print(f"  message.part.updated total: {self.delta_count}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:4096")
    parser.add_argument("--directory", help="Project directory (auto-detected if omitted)")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    base = args.url.rstrip("/")
    directory = discover_directory(base, args.directory)

    # 雙路訂閱
    project_url = f"{base}/event?directory={urllib.parse.quote(directory, safe='/')}"
    global_url = f"{base}/global/event"

    project_stream = EventStream("PROJECT", project_url)
    global_stream = EventStream("GLOBAL", global_url)

    print(f"\n[INFO] Listening for {args.timeout}s on both endpoints.")
    print("[INFO] Trigger an OpenCode prompt (or wait if one is already running).\n")

    threads = [
        threading.Thread(target=project_stream.run, args=(args.timeout,), daemon=True),
        threading.Thread(target=global_stream.run, args=(args.timeout,), daemon=True),
    ]
    for t in threads:
        t.start()

    try:
        for t in threads:
            t.join(timeout=args.timeout + 5)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted")
        project_stream.stopped = True
        global_stream.stopped = True

    print("\n" + "=" * 70)
    project_stream.summary()
    global_stream.summary()


if __name__ == "__main__":
    main()
