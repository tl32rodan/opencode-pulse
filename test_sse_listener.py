"""
Tests for EventTranslator.

關鍵新增覆蓋:「一個 turn 多 message」場景 + 歷史 message 過濾。
"""

import unittest

from opencode_pulse.domain import (
    LlmCallCompleted,
    LlmCallStarted,
    LlmTokenChunkReceived,
)
from opencode_pulse.sse_listener import EventTranslator, RawSseEvent


# 預設 created 時間,所有 helper 用同一個 base,方便 test 算對應 latency
T_BASE = 1700000000.0


def _msg_updated(msg_id: str, role: str = "assistant",
                 created: float | None = T_BASE,
                 completed: float | None = None) -> RawSseEvent:
    info = {"id": msg_id, "sessionID": "sess-1", "role": role}
    time_obj = {}
    if created is not None:
        time_obj["created"] = created
    if completed is not None:
        time_obj["completed"] = completed
    if time_obj:
        info["time"] = time_obj
    return RawSseEvent(type="message.updated", properties={"info": info})


def _part_delta(msg_id: str, field: str = "text", delta: str = "Hello") -> RawSseEvent:
    return RawSseEvent(
        type="message.part.delta",
        properties={
            "sessionID": "sess-1",
            "messageID": msg_id,
            "partID": "p1",
            "field": field,
            "delta": delta,
        },
    )


def _session_idle(session_id: str = "sess-1", completed_at: float = T_BASE + 100) -> RawSseEvent:
    """模擬 session 結束(整個 turn 完)。"""
    return RawSseEvent(
        type="session.updated",
        properties={"info": {"id": session_id, "time": {"completed": completed_at}}},
    )


def _make_translator() -> EventTranslator:
    """建一個不過濾歷史的 translator(listener_started_at=0)。"""
    return EventTranslator(listener_started_at=0.0)


class TestStartedDetection(unittest.TestCase):
    def test_assistant_message_emits_started(self):
        t = _make_translator()
        events = list(t.translate(_msg_updated("m1")))
        self.assertEqual(len(events), 1)
        self.assertIsInstance(events[0], LlmCallStarted)
        self.assertEqual(events[0].call_id, "m1")
        # 用 OpenCode time.created 當 at
        self.assertEqual(events[0].at, T_BASE)

    def test_user_message_ignored(self):
        t = _make_translator()
        events = list(t.translate(_msg_updated("m1", role="user")))
        self.assertEqual(events, [])

    def test_duplicate_started_emits_once(self):
        t = _make_translator()
        list(t.translate(_msg_updated("m1")))
        events = list(t.translate(_msg_updated("m1")))
        self.assertEqual(events, [])

    def test_message_without_time_created_ignored(self):
        """沒有 time.created 的 message → 不能判斷是否歷史,保守丟棄。"""
        t = _make_translator()
        events = list(t.translate(_msg_updated("m1", created=None)))
        self.assertEqual(events, [])


class TestHistoricalMessageFiltering(unittest.TestCase):
    """關鍵新功能:過濾 listener 啟動前的歷史 message。"""

    def test_message_created_before_listener_start_ignored(self):
        t = EventTranslator(listener_started_at=T_BASE + 100)
        # message created at T_BASE,在 listener 啟動之前
        events = list(t.translate(_msg_updated("m_old", created=T_BASE)))
        self.assertEqual(events, [])

    def test_message_created_after_listener_start_processed(self):
        t = EventTranslator(listener_started_at=T_BASE)
        events = list(t.translate(_msg_updated("m_new", created=T_BASE + 10)))
        self.assertEqual(len(events), 1)
        self.assertIsInstance(events[0], LlmCallStarted)
        self.assertEqual(events[0].at, T_BASE + 10)

    def test_part_delta_for_ignored_message_dropped(self):
        """歷史 message 的 part event 不該變成 chunk(也不該補 implicit started)。"""
        t = EventTranslator(listener_started_at=T_BASE + 100)
        list(t.translate(_msg_updated("m_old", created=T_BASE)))   # 被忽略
        events = list(t.translate(_part_delta("m_old", delta="hi")))
        self.assertEqual(events, [])

    def test_orphan_part_delta_without_started_dropped(self):
        """如果 listener 啟動後就收到 part delta(沒看到對應 Started),
        舊版會補 implicit Started,新版要丟棄。"""
        t = _make_translator()
        events = list(t.translate(_part_delta("m_orphan", delta="hi")))
        self.assertEqual(events, [])


class TestChunkEmission(unittest.TestCase):
    def test_text_delta_emits_chunk(self):
        t = _make_translator()
        list(t.translate(_msg_updated("m1")))
        events = list(t.translate(_part_delta("m1", delta="Hello")))
        chunks = [e for e in events if isinstance(e, LlmTokenChunkReceived)]
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].char_count, 5)

    def test_multiple_deltas_emit_multiple_chunks(self):
        t = _make_translator()
        list(t.translate(_msg_updated("m1")))
        all_chunks = []
        for delta in ["Hel", "lo ", "world"]:
            events = list(t.translate(_part_delta("m1", delta=delta)))
            chunks = [e for e in events if isinstance(e, LlmTokenChunkReceived)]
            all_chunks.extend(chunks)
        self.assertEqual([c.char_count for c in all_chunks], [3, 3, 5])

    def test_reasoning_field_emits_chunk(self):
        t = _make_translator()
        list(t.translate(_msg_updated("m1")))
        events = list(t.translate(_part_delta("m1", field="reasoning", delta="thinking...")))
        chunks = [e for e in events if isinstance(e, LlmTokenChunkReceived)]
        self.assertEqual(len(chunks), 1)

    def test_tool_field_does_not_emit_chunk(self):
        t = _make_translator()
        list(t.translate(_msg_updated("m1")))
        events = list(t.translate(_part_delta("m1", field="tool", delta='{"a":1}')))
        chunks = [e for e in events if isinstance(e, LlmTokenChunkReceived)]
        self.assertEqual(chunks, [])

    def test_empty_delta_does_not_emit_chunk(self):
        t = _make_translator()
        list(t.translate(_msg_updated("m1")))
        events = list(t.translate(_part_delta("m1", delta="")))
        chunks = [e for e in events if isinstance(e, LlmTokenChunkReceived)]
        self.assertEqual(chunks, [])


class TestMultiMessageTurn(unittest.TestCase):
    """「一個 turn 多 message」場景:OpenCode 真實行為。"""

    def test_second_message_triggers_first_completion(self):
        t = _make_translator()
        events_a = list(t.translate(_msg_updated("mA", created=T_BASE)))
        self.assertEqual(len(events_a), 1)
        self.assertIsInstance(events_a[0], LlmCallStarted)

        # msg B 出現 → A complete(用 B 的 created_at)+ B start
        events_b = list(t.translate(_msg_updated("mB", created=T_BASE + 5)))
        self.assertEqual(len(events_b), 2)
        self.assertIsInstance(events_b[0], LlmCallCompleted)
        self.assertEqual(events_b[0].call_id, "mA")
        self.assertEqual(events_b[0].at, T_BASE + 5)   # 用 B 的 created
        self.assertIsInstance(events_b[1], LlmCallStarted)
        self.assertEqual(events_b[1].call_id, "mB")
        self.assertEqual(events_b[1].at, T_BASE + 5)

    def test_session_idle_completes_remaining_active(self):
        t = _make_translator()
        list(t.translate(_msg_updated("mA", created=T_BASE)))
        list(t.translate(_msg_updated("mB", created=T_BASE + 5)))

        events = list(t.translate(_session_idle(completed_at=T_BASE + 10)))
        completed = [e for e in events if isinstance(e, LlmCallCompleted)]
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0].call_id, "mB")
        self.assertEqual(completed[0].at, T_BASE + 10)

    def test_three_message_turn_full_lifecycle(self):
        t = _make_translator()
        all_events = []
        all_events.extend(t.translate(_msg_updated("mA", created=T_BASE)))
        all_events.extend(t.translate(_part_delta("mA", delta="hello")))
        all_events.extend(t.translate(_msg_updated("mB", created=T_BASE + 5)))
        all_events.extend(t.translate(_part_delta("mB", delta="world")))
        all_events.extend(t.translate(_msg_updated("mC", created=T_BASE + 10)))
        all_events.extend(t.translate(_part_delta("mC", delta="done")))
        all_events.extend(t.translate(_session_idle(completed_at=T_BASE + 15)))

        started = [e for e in all_events if isinstance(e, LlmCallStarted)]
        completed = [e for e in all_events if isinstance(e, LlmCallCompleted)]
        chunks = [e for e in all_events if isinstance(e, LlmTokenChunkReceived)]

        self.assertEqual([s.call_id for s in started], ["mA", "mB", "mC"])
        self.assertEqual(sorted(c.call_id for c in completed), ["mA", "mB", "mC"])
        self.assertEqual(len(chunks), 3)

    def test_explicit_completed_does_not_double_complete(self):
        t = _make_translator()
        list(t.translate(_msg_updated("mA", created=T_BASE)))
        events_a_done = list(t.translate(_msg_updated("mA", created=T_BASE, completed=T_BASE + 3)))
        events_b = list(t.translate(_msg_updated("mB", created=T_BASE + 5)))

        completed_a_count = sum(
            1 for e in events_a_done + events_b
            if isinstance(e, LlmCallCompleted) and e.call_id == "mA"
        )
        self.assertEqual(completed_a_count, 1)


class TestNoiseEventsIgnored(unittest.TestCase):
    def test_server_heartbeat_ignored(self):
        t = _make_translator()
        raw = RawSseEvent(type="server.heartbeat", properties={})
        self.assertEqual(list(t.translate(raw)), [])

    def test_session_diff_ignored(self):
        t = _make_translator()
        raw = RawSseEvent(type="session.diff", properties={"changes": []})
        self.assertEqual(list(t.translate(raw)), [])


class TestMalformedInputResilience(unittest.TestCase):
    def test_missing_properties_does_not_crash(self):
        t = _make_translator()
        raw = RawSseEvent(type="message.updated", properties={})
        self.assertEqual(list(t.translate(raw)), [])

    def test_message_without_id_ignored(self):
        t = _make_translator()
        raw = RawSseEvent(
            type="message.updated",
            properties={"info": {"role": "assistant"}},
        )
        self.assertEqual(list(t.translate(raw)), [])

    def test_invalid_json_returns_none(self):
        self.assertIsNone(RawSseEvent.from_json("not json"))
        self.assertIsNone(RawSseEvent.from_json(""))


if __name__ == "__main__":
    unittest.main()
