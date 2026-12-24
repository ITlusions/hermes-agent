"""Automatic recall across turns: what the model can already see, and why a turn recalled nothing.

A prefetched recall block rides the user row's ``api_content`` and is replayed on every later request
while that row stays in context, so re-injecting an unchanged recalled line next turn pays for it
twice and tells the model nothing new. Once compression drops the row the line may come back, and a
changed (corrected) line always shows. Each prefetch also leaves a content-free reason code per
provider, so an empty recall can be told apart from a timeout or a provider failure.
"""

from __future__ import annotations

import logging
import threading
import types
from unittest.mock import patch

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider, RecallOutcome
from agent.agent_runtime_helpers import repair_message_sequence_with_cursor
from agent.turn_context import build_api_messages, compose_user_api_content
from agent.turn_iteration_prep import _reanchor
from tests.agent.test_turn_context import _FakeAgent, _build


class _ScriptedProvider(MemoryProvider):
    """External provider whose prefetch returns, blocks on, or raises what the test scripts."""

    def __init__(self, recall: str = "", *, raises: bool = False, gate: threading.Event | None = None):
        self.recall, self.raises, self.gate = recall, raises, gate

    @property
    def name(self) -> str:
        return "scripted"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        pass

    def get_tool_schemas(self):
        return []

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if self.gate is not None:
            self.gate.wait(10)
        if self.raises:
            raise RuntimeError("backend exploded: SECRET-QUERY-ECHO")
        return self.recall


def _manager(provider: MemoryProvider, **kwargs) -> MemoryManager:
    with patch("hermes_cli.config.load_config", return_value={"memory": {}}):
        mgr = MemoryManager(**kwargs)
        mgr.add_provider(provider)
    return mgr


RECALL_V1 = "## Device notes\n- router-7 drops Wi-Fi after firmware 2.1\n- verified fix: pin channel 36"


def _prior_turn(recall: str) -> list[dict]:
    """A history whose last user row carries ``recall`` in its replayed api_content, as turn N stamped it."""
    ask = "router-7 keeps dropping again"
    return [
        {"role": "user", "content": ask, "api_content": compose_user_api_content(ask, recall, "")},
        {"role": "assistant", "content": "Pinning channel 36 fixed it last time."},
    ]


def _turn(history: list[dict] | None, recall: str) -> str:
    agent = _FakeAgent()
    agent._memory_manager = _manager(_ScriptedProvider(recall))
    return _build(agent, user_message="router-7 is flaky again today", conversation_history=history).ext_prefetch_cache


def test_unchanged_recall_still_in_context_is_not_injected_again_and_returns_once_it_leaves():
    # Visible in the previous turn's replayed block: nothing new to inject.
    assert _turn(_prior_turn(RECALL_V1), RECALL_V1) == ""
    # A corrected line is new text and shows at once; the unchanged line stays out.
    corrected = RECALL_V1.replace("pin channel 36", "pin channel 149")
    injected = _turn(_prior_turn(RECALL_V1), corrected)
    assert "pin channel 149" in injected
    assert "drops Wi-Fi after firmware 2.1" not in injected
    # Compression dropped that row: the same recall is injected in full again.
    assert _turn([{"role": "user", "content": "[summary of earlier turns]"}], RECALL_V1) == RECALL_V1
    # Beside new lines, a bullet carrying continuation lines (provenance) is never dropped: its
    # provenance would otherwise read as belonging to whatever bullet comes before it.
    with_provenance = "- router-7 drops Wi-Fi after firmware 2.1\n  (logged 12 Jan)"
    grown = with_provenance + "\n- router-7 replaced on 3 Feb"
    assert _turn(_prior_turn(with_provenance), grown) == grown


@pytest.mark.parametrize(("recall", "raises", "blocked", "expected"), [
    (RECALL_V1, False, False, RecallOutcome.RECALLED),
    ("   ", False, False, RecallOutcome.NO_MATCH),
    ("", True, False, RecallOutcome.FAILED),
    (RECALL_V1, False, True, RecallOutcome.TIMED_OUT),
])
def test_each_prefetch_records_a_content_free_reason_per_provider(recall, raises, blocked, expected, caplog):
    gate = threading.Event() if blocked else None
    provider = _ScriptedProvider(recall, raises=raises, gate=gate)
    mgr = _manager(provider, external_prefetch_timeout=0.2)
    try:
        with caplog.at_level(logging.INFO, logger="agent.memory_manager"):
            mgr.prefetch_all("what about SECRET-QUERY-ECHO on router-7", session_id="s")
    finally:
        if gate is not None:
            gate.set()
            for thread in threading.enumerate():
                if thread.name == "memory-prefetch-scripted":
                    thread.join(10)
    assert mgr.recall_outcomes() == {"scripted": expected}
    trace = [r.getMessage() for r in caplog.records if "recall outcome" in r.getMessage()]
    assert trace == [f"Memory recall outcome: scripted={expected.value}"]
    # The next prefetch replaces the record rather than keeping a stale one.
    provider.raises, provider.gate, provider.recall = False, None, ""
    mgr.prefetch_all("next question", session_id="s")
    assert mgr.recall_outcomes() == {"scripted": RecallOutcome.NO_MATCH}


def test_a_refused_caller_records_refused_and_reaches_no_provider():
    provider = _ScriptedProvider(RECALL_V1, raises=True)
    mgr = _manager(provider)
    with patch.object(MemoryManager, "_owner_allows", lambda self, hook: False):
        assert mgr.prefetch_all("router-7", session_id="s") == ""
    assert mgr.recall_outcomes() == {"scripted": RecallOutcome.REFUSED}


ASK = "router-7 is flaky again today"
CH36 = "## Device notes\n- router-7 drops Wi-Fi after firmware 2.1\n- verified fix: pin channel 36"
CH149 = CH36.replace("pin channel 36", "pin channel 149")


def _send(history: list[dict], ask: str, recall: str) -> tuple[str, list[dict], list[dict]]:
    """One real turn: the prologue stamps this turn's row, then the request is built from it.

    Returns ``(injected, transcript after the turn, the user messages the provider received)``."""
    agent = _FakeAgent()
    agent._memory_manager = _manager(_ScriptedProvider(recall))
    ctx = _build(agent, user_message=ask, conversation_history=[dict(m) for m in history])
    # The iteration repairs role alternation (and re-anchors this turn) before building the request.
    agent._last_flushed_db_idx = 0
    current = ctx.current_turn_user_idx
    if repair_message_sequence_with_cursor(agent, ctx.messages):
        current = _reanchor(agent, ctx.messages, ask)
    send_agent = types.SimpleNamespace(
        api_mode="chat_completions", ephemeral_system_prompt=None, _compression_warning=None,
        _current_turn_timestamp=agent._current_turn_timestamp, session_id=agent.session_id,
        _copy_reasoning_content_for_api=lambda _s, _t: None, _should_sanitize_tool_calls=lambda: False,
    )
    wire, _ = build_api_messages(
        send_agent, ctx.messages, current_turn_user_idx=current,
        ext_prefetch_cache=ctx.ext_prefetch_cache, plugin_user_context="", active_system_prompt="",
    )
    transcript = ctx.messages + [{"role": "assistant", "content": "ok"}]
    return ctx.ext_prefetch_cache, transcript, [m for m in wire if m.get("role") == "user"]


def _latest_sent(user_msgs: list[dict], prefix: str) -> str | None:
    """The newest recalled line starting with ``prefix`` in the request — what the model reads as current."""
    found = None
    for msg in user_msgs:
        for line in str(msg.get("content", "")).split("\n"):
            if line.startswith(prefix):
                found = line
    return found


def test_a_value_changed_back_is_injected_again_so_the_request_ends_on_it():
    # Recall 36, then 149, then 36 again while both earlier rows are still sent.
    injected, h, wire = _send([], ASK, CH36)
    assert injected == CH36
    injected, h, wire = _send(h, ASK, CH36)
    assert injected == ""                                     # unchanged and visible: nothing new
    assert sum("firmware 2.1" in m["content"] for m in wire) == 1
    injected, h, wire = _send(h, ASK, CH149)
    assert "pin channel 149" in injected and "firmware 2.1" not in injected
    assert _latest_sent(wire, "- verified fix") == "- verified fix: pin channel 149"
    injected, h, wire = _send(h, ASK, CH36)
    assert "- verified fix: pin channel 36" in injected
    assert _latest_sent(wire, "- verified fix") == "- verified fix: pin channel 36"
    assert _latest_sent(wire, "- router-7") == "- router-7 drops Wi-Fi after firmware 2.1"


@pytest.mark.parametrize(("earlier", "now"), [
    ("Router A:\n- channel 149", "Router B:\n- channel 149"),
    ("## Router A\n- channel 149", "## Router B\n- channel 149"),
])
def test_the_same_bullet_under_another_heading_is_a_new_fact(earlier, now):
    _, h, _ = _send([], ASK, earlier)
    injected, _, wire = _send(h, ASK, now)
    assert injected == now
    assert any(now in m["content"] for m in wire)


def test_a_block_the_request_no_longer_replays_is_not_counted_as_visible():
    # Replay redacts an expired dangerous confirmation, dropping that row's recall from the wire.
    ask = "confirm reboot router-7 now"
    injected, h, _ = _send([], ask, CH36)
    assert injected == CH36
    h[0]["timestamp"] -= 3600
    injected, _, wire = _send(h, ASK, CH36)
    assert injected == CH36
    assert sum("firmware 2.1" in m["content"] for m in wire) == 1


@pytest.mark.parametrize("between", [[], [{"role": "user", "content": "[IMPORTANT: Background process proc_9 exited]",
                                           "display_kind": "internal_notification"}]])
def test_a_turn_with_no_reply_merges_into_the_next_prompt_so_its_recall_is_sent_again(between):
    # An interrupted turn leaves its row without a reply (a notice may join it); the iteration's
    # alternation repair merges it into this prompt and drops its sidecar, recall block included.
    _, h, _ = _send([], ASK, CH36)
    injected, _, wire = _send(h[:-1] + between, ASK, CH36)
    assert injected == CH36
    assert sum("firmware 2.1" in str(m["content"]) for m in wire) == 1
    assert _latest_sent(wire, "- verified fix") == "- verified fix: pin channel 36"


def test_a_trivial_turn_records_skipped_without_asking_a_provider(caplog):
    provider = _ScriptedProvider(RECALL_V1, raises=True)
    agent = _FakeAgent()
    agent._memory_manager = _manager(provider)
    agent._memory_manager._recall_outcomes = {"scripted": RecallOutcome.RECALLED}
    with caplog.at_level(logging.INFO, logger="agent.memory_manager"):
        ctx = _build(agent, user_message="thanks", conversation_history=_prior_turn(RECALL_V1))
    assert ctx.ext_prefetch_cache == ""
    assert agent._memory_manager.recall_outcomes() == {"scripted": RecallOutcome.SKIPPED}
    assert [r.getMessage() for r in caplog.records if "recall outcome" in r.getMessage()] == [
        "Memory recall outcome: scripted=skipped"]
