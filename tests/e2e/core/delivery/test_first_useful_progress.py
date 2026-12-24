"""First useful progress on a messaging platform, through the REAL gateway.

A deterministic tool-first replay (terminal ``sleep`` then a streamed answer) is timed from the
inbound message to: the first acknowledgement, the first VISIBLE evidence of this turn's work, the
model finishing, and the final answer becoming visible. See ``_progress_timeline`` for the rules.

Contracts:

* a typing indicator or a generic heartbeat is acknowledgement, never evidence, even when it is the
  only thing visible for seconds;
* a final send the platform stalls is reported as delivery stall, apart from generation time.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.e2e.core.delivery._fake_platform import read_jsonl, wait_until
from tests.e2e.core.delivery._progress_timeline import ProgressTimeline, Replay, ReplayBench, run_fixtures, timeline

pytestmark = pytest.mark.platforms("posix")  # POSIX process-group gateway harness


@pytest.fixture(scope="module")
def report(tmp_path_factory) -> dict[str, ProgressTimeline]:
    return {t.fixture: t for t in run_fixtures(tmp_path_factory.mktemp("progress-gw"))}


@pytest.mark.parametrize("fixture", ["cold", "warm", "reconnect"])
def test_tool_progress_is_evidence_and_typing_is_only_acknowledgement(report, fixture):
    t = report[fixture]
    assert t.ack_kind == "typing", t
    assert t.ack_ms is not None and t.evidence_ms is not None and t.generation_ms is not None, t
    # The tool line naming the scripted command is the first evidence: it lands while the tool runs,
    # after the typing indicator and before the model has written the answer.
    assert t.ack_ms < t.evidence_ms < t.generation_ms <= (t.final_ms or 0), t
    assert t.delivery_stall_ms is not None and t.delivery_stall_ms < 1500, t
    # done_t marks the answer's last text chunk, written before the gateway could show it.
    assert t.delivery_stall_raw_ms is not None and t.delivery_stall_raw_ms >= 0, t


def test_heartbeat_boilerplate_never_counts_as_evidence_and_a_stalled_send_is_not_generation(report):
    beat = report["boilerplate-heartbeat"]
    # Tool progress is off here, so the only early message is the generic heartbeat.
    assert beat.boilerplate_before_evidence >= 1, beat
    assert beat.ack_ms is not None and beat.evidence_ms is not None and beat.ack_ms < beat.evidence_ms, beat
    assert beat.evidence_ms == beat.final_ms, beat

    stalled = report["stalled-final-send"]
    assert stalled.generation_ms is not None and stalled.final_ms is not None, stalled
    assert stalled.delivery_stall_ms is not None and stalled.delivery_stall_ms >= 2000, stalled
    assert stalled.generation_ms <= stalled.final_ms - 2000, stalled


@pytest.mark.parametrize(("final_after_done", "stall", "raw"), [(0.040, 40, 40), (-0.050, 0, -50)])
def test_delivery_stall_keeps_its_sign_beside_the_floored_value(tmp_path, final_after_done, stall, raw):
    # Journals for one finished turn: inbound at t0, the model done at t0+2 s, the answer shown
    # final_after_done later. A negative gap is a clock or log offset; only the raw value shows it.
    replay = Replay("tok", "sleep 1", "ANSWER-TEXT for the stall check")
    t0 = 1_000.0
    (tmp_path / "platform.jsonl").write_text(json.dumps(
        {"kind": "post", "platform": "fk", "chat_id": "c", "message_id": "m1", "t": t0 + 2 + final_after_done,
         "text": replay.answer}) + "\n")
    gw = SimpleNamespace(spool=tmp_path, ops=lambda: [
        {"op": "inbound", "platform": "fk", "chat_id": "c", "message_id": "in1", "t": t0}])
    llm = SimpleNamespace(requests=[{"replay_token": "tok", "done_t": t0 + 2}])
    t = timeline(gw, llm, replay, fixture="pure", platform="fk", chat_id="c", message_id="in1")
    assert (t.generation_ms, t.delivery_stall_ms, t.delivery_stall_raw_ms) == (2000, stall, raw), t


REVIEW_PROMPT = "Review the conversation above"


def _last_user(body: dict) -> str:
    users = [m for m in body.get("messages", []) if m.get("role") == "user"]
    content = users[-1].get("content") if users else ""
    return content if isinstance(content, str) else str(content)


def test_a_background_review_fork_in_the_same_session_never_moves_the_turns_timing(tmp_path):
    # The memory review runs after every turn here: an auxiliary agent with the turn's session id
    # whose request carries the whole conversation, the user's [in:<token>] message included. Only
    # the turn's own answer may supply its generation time; the review's later completion must not.
    with ReplayBench(tmp_path, extra_config="memory:\n  nudge_interval: 1\n") as bench:
        first = bench.turn("review", "fk_ne", "c-review")
        forks = wait_until(lambda: [r for r in list(bench.llm.requests)
                                    if r["body"] and REVIEW_PROMPT in _last_user(r["body"])],
                           "the background review's model request", proc=bench.gw.proc, log=bench.gw.log)
        token = bench.turns["review"][0].token
        assert any(f"[in:{token}]" in json.dumps(r["body"]) for r in forks), "review never saw the turn"
        wait_until(lambda: all("response" in r for r in forks), "review request answered")
        again = bench.retime("review")
    answers = [r for r in bench.llm.requests if r.get("replay_token") == token and "done_t" in r]
    assert [r.get("replay_token") for r in forks] == [None] * len(forks)
    assert len(answers) == 1, [r["body"]["messages"][-1].get("role") for r in answers]
    assert again == first, (first, again)


def test_a_follow_up_queued_behind_a_slow_turn_is_timed_from_its_own_receipt(tmp_path):
    # Learned case queued-followup-total-loses-receipt: B arrives while A's 3 s tool still runs and
    # waits behind it (busy_input_mode queue). B's clock starts when the platform received B, so its
    # final answer includes the wait behind A; generation is B's own completion, never A's.
    with ReplayBench(tmp_path, extra_config="  busy_input_mode: queue\n") as bench:
        a = bench.send("slow-a", "fk_ne", "c-q", sleep_s=3)
        wait_until(lambda: any(r.get("replay_token") is None and f"[in:{a.token}]" in json.dumps(r["body"])
                               for r in list(bench.llm.requests)),
                   "A's tool call requested", proc=bench.gw.proc, log=bench.gw.log)
        bench.send("queued-b", "fk_ne", "c-q", sleep_s=0.2)
        ta, tb = bench.settle("slow-a", "queued-b")
        ops = bench.gw.ops()
        t_in = {o["message_id"]: o["t"] for o in ops if o["op"] == "inbound"}
        journal = [r for r in read_jsonl(bench.gw.spool / "platform.jsonl") if r["kind"] in ("post", "edit")]
    a_final = min(r["t"] for r in journal if a.answer in r["text"])
    waited_ms = round((a_final - t_in["m-r2"]) * 1000)
    assert waited_ms > 1000, waited_ms  # B really waited behind A
    print("OBSERVED " + json.dumps({"a": ta.__dict__, "b": tb.__dict__, "b_waited_behind_a_ms": waited_ms}))
    # Typing while A still works carries no turn id and is A's: B's acknowledgement is its own, after
    # A's answer is shown, and A's answer post is never B's boilerplate.
    assert tb.ack_kind == "typing" and tb.ack_ms is not None and tb.ack_ms >= waited_ms, (tb, waited_ms)
    assert tb.boilerplate_before_evidence == 0, tb
    assert tb.final_ms is not None and tb.final_ms >= waited_ms, (tb, waited_ms)
    assert tb.generation_ms is not None and tb.generation_ms >= waited_ms, (tb, waited_ms)
    assert tb.evidence_ms is not None and tb.evidence_ms >= waited_ms, (tb, waited_ms)


def test_a_turn_answered_twice_takes_its_latest_completion(tmp_path):
    # A retried answer request logs the same replay token again: generation is the latest done_t.
    replay = Replay("tok", "sleep 1", "ANSWER-TEXT for the retry check")
    t0 = 1_000.0
    (tmp_path / "platform.jsonl").write_text(json.dumps(
        {"kind": "post", "platform": "fk", "chat_id": "c", "message_id": "m1", "t": t0 + 12.05,
         "text": replay.answer}) + "\n")
    gw = SimpleNamespace(spool=tmp_path, ops=lambda: [
        {"op": "inbound", "platform": "fk", "chat_id": "c", "message_id": "in1", "t": t0}])
    llm = SimpleNamespace(requests=[{"replay_token": "tok", "done_t": t0 + 2}, {"replay_token": "other", "done_t": t0 + 13},
                                    {"replay_token": "tok", "done_t": t0 + 12}])
    t = timeline(gw, llm, replay, fixture="pure", platform="fk", chat_id="c", message_id="in1")
    assert (t.generation_ms, t.final_ms, t.delivery_stall_raw_ms) == (12000, 12050, 50), t
