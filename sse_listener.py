"""
SSE Listener: 訂閱 OpenCode /event,翻譯成 DomainEvent,餵給 aggregator。

設計原則:
  - 「翻譯」邏輯獨立成 EventTranslator 類別,可單獨測試
  - 連線、重連、JSON 解析跟翻譯分開
  - 提供 dry-run 模式:只印事件,不算指標(用於驗證 mapping)

OpenCode 的「一個 turn 多 message」模型:
  user prompt 觸發 agent loop,每個 LLM 「段落」獨立成 assistant message
  - 中間 message 沒有 time.completed,但下一個 message 出現代表前一個結束
  - 整個 turn 結束時 session 從 working 切到 idle,兜底所有 active call
"""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field

from opencode_pulse.aggregator import MetricsAggregator
from opencode_pulse.domain import (
    DomainEvent,
    LlmCallCompleted,
    LlmCallStarted,
    LlmTokenChunkReceived,
    parse_timestamp,
)

logger = logging.getLogger(__name__)


# 我們認定為「LLM 在工作」的 part field
# - text:LLM 在吐文字給人看
# - reasoning:LLM 在 reasoning(推理模型)
# 其他 field(像 tool result)不算 LLM 工作時間
MEANINGFUL_DELTA_FIELDS = {"text", "reasoning"}


# ---------------------------------------------------------------------------
# Raw SSE event:從 wire format 解出來的中間表示
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawSseEvent:
    """OpenCode SSE 的標準包裝 {type, properties}。"""
    type: str
    properties: dict

    @classmethod
    def from_json(cls, raw: str) -> "RawSseEvent | None":
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            logger.debug("non-JSON SSE line: %s", raw[:100])
            return None
        if not isinstance(obj, dict):
            return None
        return cls(
            type=obj.get("type", "<no-type>"),
            properties=obj.get("properties", {}) if isinstance(obj.get("properties"), dict) else {},
        )


# ---------------------------------------------------------------------------
# Translator:RawSseEvent → DomainEvent
# 這是最容易對應錯的層,所以做成可獨立測試的純物件
# ---------------------------------------------------------------------------


@dataclass
class EventTranslator:
    """翻譯 OpenCode SSE → DomainEvent。

    用 OpenCode 自己的時鐘(info.time.created / completed)當 started_at / completed_at,
    不用 wall-clock。理由:listener 中途接上時,SSE 可能 replay 歷史事件,
    我們不能用「收到 SSE 的瞬間」當 LLM call 的 started_at。

    過濾策略:
      listener_started_at 之前的 message 全部忽略,連帶的 part event 也丟掉。
      這保證統計只反映 listener 啟動後的新流量。

    狀態:
      - _started: 已 emit 過 Started 的 messageID
      - _completed: 已 emit 過 Completed 的 messageID
      - _active_assistant_message_ids: 順序保留的 active 清單
      - _ignored: 被過濾掉的 messageID(歷史 message),連帶 part event 要丟
    """
    listener_started_at: float = 0.0   # epoch seconds; 0 = 不過濾
    _started: set[str] = field(default_factory=set)
    _completed: set[str] = field(default_factory=set)
    _active_assistant_message_ids: list[str] = field(default_factory=list)
    _ignored: set[str] = field(default_factory=set)

    def translate(self, raw: RawSseEvent) -> Iterator[DomainEvent]:
        """一個 SSE event 可能產生 0 或多個 domain event。"""
        now = time.time()
        props = raw.properties
        t = raw.type

        if t == "message.updated":
            yield from self._handle_message_updated(props, now)
        elif t == "message.part.delta":
            yield from self._handle_part_delta(props, now)
        elif t == "message.part.updated":
            # part.updated 可能含累積後的 part 物件,目前不從這裡 emit chunk
            # (chunk 來源以 .delta 為準,避免雙倍計算)
            yield from self._handle_part_updated(props, now)
        elif t == "session.updated":
            # session 狀態變化:如果從 working → idle,兜底所有 active call
            yield from self._handle_session_updated(props, now)
        # 其他事件忽略

    # --- handlers ---------------------------------------------------------

    def _handle_message_updated(self, props: dict, now: float) -> Iterator[DomainEvent]:
        info = props.get("info") or {}
        if not isinstance(info, dict):
            return

        msg_id = info.get("id")
        session_id = info.get("sessionID") or info.get("sessionId") or ""
        role = info.get("role", "")

        if role != "assistant" or not msg_id:
            return

        # 已被過濾的歷史 message,完全忽略
        if msg_id in self._ignored:
            return

        # 從 OpenCode 自己的時鐘拿 started_at
        time_obj = info.get("time") if isinstance(info.get("time"), dict) else {}
        created_ts = parse_timestamp(time_obj.get("created"))

        # 「下一個 message 出現 → 前一個 complete」邏輯
        if msg_id not in self._started:
            # 沒有 created 時間戳就不能判斷是否歷史 message → 保守起見也忽略
            if created_ts is None:
                logger.debug("message %s has no time.created; ignoring", msg_id)
                self._ignored.add(msg_id)
                return

            # 過濾歷史 message(在 listener 啟動前就存在的)
            if created_ts < self.listener_started_at:
                logger.debug(
                    "message %s is historical (created=%.3f < listener_started=%.3f); ignoring",
                    msg_id, created_ts, self.listener_started_at,
                )
                self._ignored.add(msg_id)
                return

            # 在 emit 這個 Started 之前,先 complete 所有「之前的」 active assistant message
            # 用「新 message 的 created_ts」當前一個的 completion——這比 now 精確
            yield from self._complete_previous(session_id, created_ts)

            self._started.add(msg_id)
            self._active_assistant_message_ids.append(msg_id)
            logger.info("→ LlmCallStarted: msg=%s at=%.3f", msg_id, created_ts)
            yield LlmCallStarted(call_id=msg_id, session_id=session_id, at=created_ts)

        # 顯式 completed
        if msg_id not in self._completed:
            completed_ts = parse_timestamp(time_obj.get("completed"))
            if completed_ts is not None:
                yield from self._emit_completed(msg_id, session_id, completed_ts)

    def _handle_part_delta(self, props: dict, now: float) -> Iterator[DomainEvent]:
        """每個 text/reasoning delta emit 一個 chunk。

        如果 message 沒先看過 Started(可能因為被過濾,或還沒到),就丟棄這個 chunk。
        chunk 時間戳用 wall-clock now,因為 part.delta 沒帶可靠的時間欄位。
        """
        message_id = props.get("messageID") or props.get("messageId")
        session_id = props.get("sessionID") or props.get("sessionId") or ""
        field_name = props.get("field") or ""
        delta = props.get("delta") or ""

        if not message_id or field_name not in MEANINGFUL_DELTA_FIELDS:
            return

        # 被過濾的歷史 message,連帶 part event 丟掉
        if message_id in self._ignored:
            return

        # 沒看過 Started → 等 message.updated 來再處理
        # (跟舊版的「隱式 Started」不同——現在 Started 必須帶 OpenCode 時間戳)
        if message_id not in self._started:
            logger.debug(
                "part.delta for msg=%s before its Started event; dropping chunk",
                message_id,
            )
            return

        char_count = len(delta) if isinstance(delta, str) else 0
        if char_count == 0:
            return

        yield LlmTokenChunkReceived(
            call_id=message_id,
            session_id=session_id,
            at=now,
            char_count=char_count,
        )

    def _handle_part_updated(self, props: dict, now: float) -> Iterator[DomainEvent]:
        """part.updated 不再用來補 Started——保留純 noop。"""
        # 之前這裡有「隱式 Started」邏輯,但現在我們要求 Started 必須帶
        # OpenCode 時間戳,而 part.updated 的 part 物件不保證有時間戳,
        # 所以 part.updated 不再 emit Started。
        return
        yield  # 為了讓函式維持 generator type

    def _handle_session_updated(self, props: dict, now: float) -> Iterator[DomainEvent]:
        """session 狀態變化:回到 idle 兜底 complete 所有 active call。

        completed_at 優先用 info.time.completed,沒有就用 now。
        """
        info = props.get("info") or {}
        if not isinstance(info, dict):
            return

        time_obj = info.get("time") if isinstance(info.get("time"), dict) else {}
        completed_ts = parse_timestamp(time_obj.get("completed"))

        is_idle = (
            completed_ts is not None
            or info.get("status") == "idle"
            or info.get("idle")
        )

        if not is_idle:
            return

        session_id = info.get("id") or info.get("sessionID") or ""
        # 沒拿到精確 completed_ts 就用 now(SSE 抵達瞬間)
        completion_time = completed_ts if completed_ts is not None else now

        for msg_id in list(self._active_assistant_message_ids):
            if msg_id not in self._completed:
                yield from self._emit_completed(msg_id, session_id, completion_time)

    # --- helpers ---------------------------------------------------------

    def _complete_previous(self, session_id: str, now: float) -> Iterator[DomainEvent]:
        """新 message 出現時,把前面還在 active 的全部 complete。

        對「一個 turn 多 message」場景:
          msg A active → msg B 出現 → A complete + B start
        """
        for prev_id in list(self._active_assistant_message_ids):
            if prev_id not in self._completed:
                yield from self._emit_completed(prev_id, session_id, now)

    def _emit_completed(self, msg_id: str, session_id: str, at: float) -> Iterator[DomainEvent]:
        self._completed.add(msg_id)
        if msg_id in self._active_assistant_message_ids:
            self._active_assistant_message_ids.remove(msg_id)
        logger.info("→ LlmCallCompleted: msg=%s at=%.3f", msg_id, at)
        yield LlmCallCompleted(call_id=msg_id, session_id=session_id, at=at)


# ---------------------------------------------------------------------------
# SSE Stream Reader
# ---------------------------------------------------------------------------


def stream_raw_events(base_url: str, directory: str) -> Iterator[RawSseEvent]:
    """生成器:訂閱 /event,逐筆 yield RawSseEvent。

    斷線時會丟 exception 給 caller 處理重連。
    """
    url = f"{base_url.rstrip('/')}/event?directory={urllib.parse.quote(directory, safe='/')}"
    logger.info("Connecting SSE: %s", url)

    req = urllib.request.Request(url, headers={"Accept": "text/event-stream"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        buffer = ""
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\n")
            if line.startswith("data:"):
                buffer += line[5:].lstrip()
            elif line == "":
                if buffer:
                    event = RawSseEvent.from_json(buffer)
                    buffer = ""
                    if event is not None:
                        yield event


def run_listener(
    base_url: str,
    directory: str,
    aggregator: MetricsAggregator | None = None,
    on_translated=None,
    reconnect: bool = True,
) -> None:
    """主迴圈:接 SSE,翻譯,餵 aggregator。

    Args:
        aggregator: None 代表 dry-run(只翻譯印 log,不維護狀態)
        on_translated: callback(domain_event)—— 翻譯出來後呼叫,給 web 層轉播用
        reconnect: 斷線是否重連
    """
    translator = EventTranslator(listener_started_at=time.time())
    logger.info("Listener filter: ignoring messages created before %.3f", translator.listener_started_at)
    backoff = 1.0

    while True:
        try:
            for raw in stream_raw_events(base_url, directory):
                logger.debug("raw event: type=%s", raw.type)
                for domain_event in translator.translate(raw):
                    if aggregator is not None:
                        aggregator.handle(domain_event)
                    if on_translated is not None:
                        on_translated(domain_event)
            # 正常結束(server 主動關),也走重連邏輯
            logger.warning("SSE stream ended; will reconnect")
        except KeyboardInterrupt:
            logger.info("Interrupted by user, exiting")
            return
        except Exception as e:  # noqa: BLE001
            logger.error("SSE connection error: %s: %s", type(e).__name__, e)

        if not reconnect:
            return

        logger.info("Reconnecting in %.1fs...", backoff)
        time.sleep(backoff)
        backoff = min(backoff * 2, 30.0)
