from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from habitus.conversation.source import ConversationSourceEnvelope, conversation_source_request_digest
from habitus.foresight import ForesightError
from habitus.foundation.integrity import canonical_digest
from habitus.foundation.observability import ObservationEvent
from habitus.pre.conversation import ConversationAdapterContext, ConversationAdapterRegistry
from habitus.runtime.foresight_feedback import RETENTION
from habitus.runtime.foresight_outlet import OPTIONS, ClaimedReminder, OpenRequest, ReminderOutlet
from habitus.runtime.foresight_outlet_store import OutletStore
from habitus.runtime.foresight_said import SaidLine, SaidLog

CST = timezone(timedelta(hours=8))
FORMED = datetime(2026, 10, 22, 14, 0, tzinfo=CST)
ASKED = FORMED + timedelta(minutes=100)
TEXT = "周四下午你一般会写周报，这周的还没写。"
SESSION = "codex-thread-1"


class Recorder:
    def __init__(self) -> None:
        self.events: list[ObservationEvent] = []

    def record(self, event: ObservationEvent) -> None:
        self.events.append(event)


class Clock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment


def request(identity: str = "e1", *, kind: str = "s-k0002", deadline_hours: int = 4) -> OpenRequest:
    return OpenRequest(
        identity, kind, TEXT, FORMED + timedelta(hours=deadline_hours), FORMED, 1, FORMED.date(), "session"
    )


def said_log(tmp_path: Path, lane: str = "session") -> SaidLog:
    return SaidLog(tmp_path / lane, lane=lane)


def outlet(tmp_path, **overrides):  # type: ignore[no-untyped-def]
    recorder = Recorder()
    values = dict(
        lease=timedelta(minutes=30),
        claim_limit=3,
        kind_labels={"session": lambda token: {"s-k0002": "写周报"}.get(token)},
        observer=recorder,
        said={"session": said_log(tmp_path)},
        clock=Clock(ASKED),
    )
    values.update(overrides)
    return ReminderOutlet({"session": OutletStore(tmp_path / "outlet")}, **values), recorder


def take(run: ReminderOutlet, session: str, at: datetime, *, server: datetime | None = None, host: str = "codex"):  # type: ignore[no-untyped-def]

    run.clock.moment = at if server is None else server  # type: ignore[attr-defined]
    return run.claim(host, session, at, 3)


def ask_in_claude(
    run: ReminderOutlet,
    session: str,
    text: str,
    asked_at: datetime,
    *,
    answer: str = "知道了",
    call_id: str = "call_1",
    server: datetime | None = None,
) -> int:
    answered_at = asked_at + timedelta(seconds=1)
    records = [
        {
            "type": "user",
            "timestamp": (asked_at - timedelta(seconds=1)).isoformat(),
            "message": {"role": "user", "content": "帮我看看"},
        },
        {
            "type": "assistant",
            "timestamp": asked_at.isoformat(),
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": call_id,
                        "name": "AskUserQuestion",
                        "input": {"questions": [{"question": text, "options": [{"label": opt} for opt in OPTIONS]}]},
                    }
                ],
            },
        },
        {
            "type": "user",
            "timestamp": answered_at.isoformat(),
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": f'Your questions have been answered: "{text}"="{answer}"',
                    }
                ],
            },
        },
        {
            "type": "assistant",
            "timestamp": (answered_at + timedelta(seconds=1)).isoformat(),
            "message": {"role": "assistant", "content": [{"type": "text", "text": "好的。"}]},
        },
    ]
    registry = ConversationAdapterRegistry.with_builtins()
    adapted = registry.adapt("claude_code", {"records": records}, ConversationAdapterContext(session, 0, asked_at))
    digest = conversation_source_request_digest(
        conversation_id=session,
        started_on=asked_at.date(),
        protocol="claude_code",
        batch=adapted.batch,
        after_turn=adapted.after_turn,
        omit_tool_call_ids=frozenset(),
    )
    envelope = ConversationSourceEnvelope.create(
        conversation_id=session,
        started_on=asked_at.date(),
        protocol="claude_code",
        batch=adapted.batch,
        after_turn=adapted.after_turn,
        omit_tool_call_ids=frozenset(),
        delivery_id=canonical_digest(f"{session}:{call_id}:{asked_at.isoformat()}"),
        request_digest=digest,
        recorded_at=answered_at,
    )
    run.clock.moment = answered_at if server is None else server  # type: ignore[attr-defined]
    return run.observe_envelope(envelope, registry=registry)


def said_lines(tmp_path: Path) -> tuple[SaidLine, ...]:
    read = said_log(tmp_path).read(FORMED.date())
    assert read.unreadable == 0
    return read.lines


def ids(given: tuple[ClaimedReminder, ...]) -> list[str]:
    return [item.request_id for item in given]


def test_claims_hand_out_open_requests_by_deadline_with_a_lease(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    rows = [request(f"e{i}", kind=f"s-k000{i}", deadline_hours=h) for i, h in ((1, 4), (2, 3), (3, 5), (4, 6))]
    now = ASKED + timedelta(minutes=10)
    assert run.publish("session", rows, now=now) == 4
    given = take(run, SESSION, now)
    assert ids(given) == ["e2", "e1", "e3"]
    assert (
        given[0].options == OPTIONS and given[0].kind == "写周报" and given[1].kind == "s-k0001"
    )
    assert given[0].lease_until == now + timedelta(minutes=30) and given[0].claimed_at == now
    other = take(run, "claude-s2", now + timedelta(minutes=5), host="claude-code")
    assert ids(other) == ["e4"]
    again = take(run, SESSION, now + timedelta(minutes=6))
    assert [(item.request_id, item.claimed_at) for item in again] == [(i.request_id, now) for i in given]
    assert take(run, "pi-s1", now + timedelta(minutes=5), host="pi") == ()
    with pytest.raises(ForesightError, match="limit"):
        run.claim("codex", SESSION, now, 4)
    with pytest.raises(ForesightError, match="timezone"):
        run.claim("codex", SESSION, now.replace(tzinfo=None), 1)


def test_new_requests_are_not_starved_by_existing_claims_at_limit_one_and_three(tmp_path) -> None:
    run_one, _ = outlet(tmp_path / "one", claim_limit=1)
    t0 = ASKED + timedelta(minutes=10)
    rows_one = [request("e1", kind="s-k0001", deadline_hours=3), request("e2", kind="s-k0002", deadline_hours=4)]
    run_one.publish("session", rows_one, now=t0)
    run_one.clock.moment = t0  # type: ignore[attr-defined]
    (first,) = run_one.claim("codex", SESSION, t0, 1)
    assert (first.request_id, first.claimed_at) == ("e1", t0)
    t1 = t0 + timedelta(minutes=35)
    run_one.clock.moment = t1  # type: ignore[attr-defined]
    (second,) = run_one.claim("codex", SESSION, t1, 1)
    assert (second.request_id, second.claimed_at) == ("e2", t1)
    e1_claim = run_one.store.claims()["e1"]
    assert e1_claim["holder"] is None and len(e1_claim["history"]) == 1
    t2 = t1 + timedelta(minutes=1)
    run_one.clock.moment = t2  # type: ignore[attr-defined]
    (fallback,) = run_one.claim("codex", SESSION, t2, 1)
    assert (fallback.request_id, fallback.claimed_at) == ("e1", t2)
    e1_after = run_one.store.claims()["e1"]
    assert e1_after["holder"]["claimed_at"] == t2.isoformat() and len(e1_after["history"]) == 1

    run, _ = outlet(tmp_path / "three")
    rows = [request(f"e{i}", kind=f"s-k000{i}", deadline_hours=h) for i, h in ((1, 2), (2, 3), (3, 4))]
    run.publish("session", rows, now=t0)
    first_batch = take(run, SESSION, t0)
    assert ids(first_batch) == ["e1", "e2", "e3"]
    run.publish("session", [*rows, request("e4", kind="s-k0004", deadline_hours=5)], now=t0 + timedelta(minutes=5))
    next_batch = take(run, SESSION, t0 + timedelta(minutes=5))
    assert [(item.request_id, item.claimed_at) for item in next_batch] == [
        ("e4", t0 + timedelta(minutes=5)),
        ("e1", t0),
        ("e2", t0),
    ]


def test_asked_said_failure_recovers_idempotently_on_next_sweep_or_claim(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, recorder = outlet(tmp_path)
    log = run.said["session"]
    real_append = log.append
    tripped = False

    def fail_once(line: SaidLine) -> None:
        nonlocal tripped
        if not tripped:
            tripped = True
            raise OSError("disk full on said")
        real_append(line)

    monkeypatch.setattr(log, "append", fail_once)
    t0 = ASKED + timedelta(minutes=10)
    e1 = request("e1", kind="s-k0001", deadline_hours=2)
    e2 = request("e2", kind="s-k0002", deadline_hours=3)
    run.publish("session", [e1, e2], now=t0)
    assert ids(take(run, SESSION, t0, host="claude-code")) == ["e1", "e2"]
    assert said_lines(tmp_path) == ()

    assert ask_in_claude(run, SESSION, TEXT, t0 + timedelta(minutes=1), call_id="c1") == 0

    run2, rec2 = outlet(tmp_path / "unique")
    log2 = run2.said["session"]
    real_append2 = log2.append
    tripped2 = False

    def fail_once2(line: SaidLine) -> None:
        nonlocal tripped2
        if not tripped2:
            tripped2 = True
            raise OSError("disk full on e1")
        real_append2(line)

    monkeypatch.setattr(log2, "append", fail_once2)
    u1 = OpenRequest("u1", "s-k0001", "该写周报了", FORMED + timedelta(hours=4), FORMED, 1, FORMED.date(), "session")
    run2.publish("session", [u1], now=t0)
    take(run2, SESSION, t0, host="claude-code")
    asked_at = t0 + timedelta(minutes=1)
    assert ask_in_claude(run2, SESSION, "该写周报了", asked_at, call_id="cu1") == 1
    assert run2.store.claims()["u1"]["asked"]["said_projected"] is False
    assert said_log(tmp_path / "unique").read(FORMED.date()).lines == ()
    assert any(event.operation == "outlet_settle" and event.status.value == "failure" for event in rec2.events)

    run2.sweep(t0 + timedelta(minutes=2))
    assert run2.store.claims()["u1"]["asked"]["said_projected"] is True
    assert said_log(tmp_path / "unique").read(FORMED.date()).lines == (
        SaidLine("u1", "s-k0001", FORMED.date(), FORMED, asked_at),
    )
    run2.sweep(t0 + timedelta(minutes=3))
    assert len(said_log(tmp_path / "unique").read(FORMED.date()).lines) == 1
    assert recorder.events is not None


def test_unreadable_said_bucket_is_isolated_without_blocking_healthy_buckets(tmp_path) -> None:
    bad_day = FORMED.date()
    good_day = bad_day + timedelta(days=1)
    run, recorder = outlet(tmp_path / "days")
    log = run.said["session"]
    log.directory.mkdir(parents=True, exist_ok=True)
    log.path(bad_day).symlink_to(tmp_path / "missing-target.jsonl")
    now = ASKED + timedelta(minutes=10)
    bad_req = OpenRequest("bad1", "s-k0001", TEXT, now + timedelta(hours=2), FORMED, 1, bad_day, "session")
    good_req = OpenRequest("good1", "s-k0002", TEXT, now + timedelta(hours=3), FORMED, 1, good_day, "session")
    run.publish("session", [bad_req, good_req], now=now)
    given = take(run, SESSION, now)
    assert ids(given) == ["good1"]
    assert log.read(good_day).lines == ()
    (failed,) = [event for event in recorder.events if event.operation == "outlet_said_read"]
    assert failed.status.value == "failure" and failed.attributes["failed_buckets"] == 1

    stores = {"session": OutletStore(tmp_path / "lanes" / "s"), "physical": OutletStore(tmp_path / "lanes" / "p")}
    said = {"session": said_log(tmp_path / "lanes", "session"), "physical": said_log(tmp_path / "lanes", "physical")}
    said["physical"].root.mkdir(parents=True, exist_ok=True)
    said["physical"].directory.write_text("not a dir", encoding="utf-8")
    rec2 = Recorder()
    multi = ReminderOutlet(
        stores, lease=timedelta(minutes=30), claim_limit=3, said=said, clock=Clock(now), observer=rec2
    )
    multi.publish(
        "physical",
        [OpenRequest("p1", "p-k0001", TEXT, now + timedelta(hours=2), FORMED, 1, bad_day, "physical")],
        now=now,
    )
    multi.publish("session", [request("s1", kind="s-k0002", deadline_hours=4)], now=now)
    assert ids(multi.claim("codex", SESSION, now, 3)) == ["s1"]
    assert any(event.operation == "outlet_said_read" and event.status.value == "failure" for event in rec2.events)


def test_a_republished_request_with_another_day_reads_the_bucket_of_its_old_claim(tmp_path) -> None:
    old_day = FORMED.date()
    new_day = old_day + timedelta(days=1)
    run, recorder = outlet(tmp_path)
    log = run.said["session"]
    now = ASKED + timedelta(minutes=10)
    deadline = now + timedelta(hours=3)
    first = OpenRequest("r1", "s-k0001", TEXT, deadline, FORMED, 1, old_day, "session")
    run.publish("session", [first], now=now)
    assert ids(take(run, SESSION, now)) == ["r1"]
    log.directory.mkdir(parents=True, exist_ok=True)
    log.path(old_day).symlink_to(tmp_path / "missing-target.jsonl")

    moved = OpenRequest("r1", "s-k0001", TEXT, deadline, FORMED, 1, new_day, "session")
    healthy = OpenRequest("g1", "s-k0002", TEXT, deadline + timedelta(minutes=5), FORMED, 1, new_day, "session")
    run.publish("session", [moved, healthy], now=now + timedelta(minutes=1))
    given = take(run, SESSION, now + timedelta(minutes=2))

    assert ids(given) == ["g1"]
    assert run.store.claims()["r1"]["request"]["day"] == old_day.isoformat()
    (failed,) = [event for event in recorder.events if event.operation == "outlet_said_read"]
    assert failed.attributes["failed_buckets"] == 1


def test_swept_broken_claim_with_existing_said_is_skipped_and_never_reassigned(tmp_path) -> None:
    run, recorder = outlet(tmp_path)
    now = ASKED + timedelta(minutes=10)
    e1 = request("e1", kind="s-k0001", deadline_hours=3)
    e2 = request("e2", kind="s-k0002", deadline_hours=4)
    run.publish("session", [e1], now=now)
    assert ids(take(run, SESSION, now, host="claude-code")) == ["e1"]
    assert ask_in_claude(run, SESSION, TEXT, now + timedelta(seconds=10)) == 1
    (tmp_path / "outlet" / "claims" / "e1.json").write_text("{broken", encoding="utf-8")
    run.publish("session", [e1, e2], now=now + timedelta(minutes=1))

    other = take(run, "codex-thread-2", now + timedelta(minutes=2))
    assert ids(other) == ["e2"]
    assert "e1" not in run.store.claims()
    assert take(run, SESSION, now + timedelta(minutes=3)) == ()
    assert len(said_lines(tmp_path)) == 1
    orphans = [event for event in recorder.events if event.operation == "outlet_claim_orphan_said"]
    assert len(orphans) == 2 and all(event.attributes["skipped"] == 1 for event in orphans)


def test_nothing_published_means_nothing_to_claim(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    assert take(run, SESSION, ASKED) == ()
    run.publish("session", [request()], now=ASKED)
    run.publish("session", [], now=ASKED)
    assert take(run, SESSION, ASKED) == ()
    assert not said_log(tmp_path).directory.exists()


def test_the_first_claim_writes_the_claim_record_and_only_asked_writes_said(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [request()], now=now)
    host_at = now + timedelta(seconds=3)
    (got,) = take(run, SESSION, host_at, server=now, host="claude-code")
    assert got.claimed_at == host_at and got.lease_until == now + timedelta(minutes=30)
    assert (tmp_path / "outlet" / "claims" / "e1.json").is_file()
    assert said_lines(tmp_path) == ()
    asked_at = now + timedelta(seconds=20)
    assert ask_in_claude(run, SESSION, TEXT, asked_at) == 1
    assert said_lines(tmp_path) == (SaidLine("e1", "s-k0002", FORMED.date(), FORMED, asked_at),)


def test_reclaiming_in_the_same_session_never_adds_a_second_said_line(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [request()], now=now)
    (first,) = take(run, SESSION, now, host="claude-code")
    (within,) = take(run, SESSION, now + timedelta(minutes=5), host="claude-code")
    reclaimed_at = now + timedelta(minutes=31)
    (renewed,) = take(run, SESSION, reclaimed_at, host="claude-code")
    assert within == first
    assert renewed.claimed_at == reclaimed_at and renewed.claimed_at != first.claimed_at
    assert renewed.lease_until == now + timedelta(minutes=61)
    claim_raw = run.store.claims()["e1"]
    assert len(claim_raw["history"]) == 1 and claim_raw["history"][0]["claimed_at"] == now.isoformat()
    assert said_lines(tmp_path) == ()
    asked_at = now + timedelta(minutes=32)
    assert ask_in_claude(run, SESSION, TEXT, asked_at) == 1
    assert ask_in_claude(run, SESSION, TEXT, asked_at) == 0
    assert said_lines(tmp_path) == (SaidLine("e1", "s-k0002", FORMED.date(), FORMED, asked_at),)
    assert take(run, SESSION, now + timedelta(minutes=33), host="claude-code") == ()


def test_active_lease_blocks_other_sessions_while_expired_lease_allows_cross_host_claim(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    item = request()
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [item], now=now)
    assert take(run, SESSION, now)
    assert take(run, "codex-thread-2", now + timedelta(minutes=29)) == ()
    t_cross = now + timedelta(minutes=31)
    (cross,) = take(run, "claude-s3", t_cross, host="claude-code")
    assert cross.request_id == "e1" and cross.claimed_at == t_cross
    claim_after = run.store.claims()["e1"]
    assert len(claim_after["history"]) == 1 and claim_after["history"][0]["session"] == SESSION
    assert take(run, SESSION, t_cross + timedelta(minutes=5)) == ()
    assert take(run, "codex-thread-2", t_cross + timedelta(minutes=5)) == ()
    asked_at = t_cross + timedelta(minutes=1)
    assert ask_in_claude(run, "claude-s3", TEXT, asked_at) == 1
    assert said_lines(tmp_path) == (SaidLine("e1", "s-k0002", FORMED.date(), FORMED, asked_at),)
    assert take(run, "claude-s3", item.deadline, host="claude-code") == ()
    assert "e1" in run.store.claims() and run.store.claims()["e1"]["holder"] is None
    run.sweep(item.deadline + RETENTION)
    assert run.store.claims() == {}


def test_expired_lease_same_session_reclaim_issues_fresh_claimed_at_and_never_pops_history(tmp_path) -> None:
    from habitus.runtime.foresight_feedback import FeedbackLog

    run, _ = outlet(tmp_path)
    t0 = ASKED + timedelta(minutes=10)
    req = OpenRequest("r1", "s-k0002", "该写周报了", FORMED + timedelta(hours=6), FORMED, 1, FORMED.date(), "session", 1)
    run.publish("session", [req], now=t0)
    (first,) = take(run, SESSION, t0, host="codex")
    assert first.claimed_at == t0

    t1 = t0 + timedelta(minutes=35)
    (second,) = take(run, SESSION, t1, host="codex")
    assert second.claimed_at == t1 and second.claimed_at != t0
    raw1 = run.store.claims()["r1"]
    assert len(raw1["history"]) == 1 and raw1["history"][0]["ended"] == "expired"
    assert raw1["history"][0]["claimed_at"] == t0.isoformat()

    t2 = t1 + timedelta(minutes=35)
    (third,) = take(run, "claude-b", t2, host="claude-code")
    assert third.claimed_at == t2
    raw2 = run.store.claims()["r1"]
    assert len(raw2["history"]) == 2
    assert [entry["claimed_at"] for entry in raw2["history"]] == [t0.isoformat(), t1.isoformat()]
    fb_ids = FeedbackLog(tmp_path / "session", lane="session").event_ids(FORMED.date())
    assert {"r1:claimed:1", "r1:claimed:2", "r1:claimed:3"} <= fb_ids


def test_two_sessions_claiming_at_the_same_instant_never_both_get_the_request(tmp_path) -> None:
    import threading

    run, _ = outlet(tmp_path)
    for round_number in range(20):
        now = ASKED + timedelta(minutes=10, seconds=round_number)
        run.clock.moment = now  # type: ignore[attr-defined]
        run.publish("session", [request(f"e{round_number}", kind=f"s-k{round_number:04d}")], now=now)
        barrier = threading.Barrier(2)
        got: dict[str, tuple[str, ...]] = {}

        def grab(session: str, barrier=barrier, got=got, now=now) -> None:  # type: ignore[no-untyped-def]
            barrier.wait()
            got[session] = tuple(r.request_id for r in run.claim("codex", session, now, 3))

        threads = [threading.Thread(target=grab, args=(f"s-{k}",)) for k in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(got["s-0"]) + len(got["s-1"]) == 1, (round_number, got)
    assert len(run.store.claims()) == 20 and said_lines(tmp_path) == ()


def test_a_slow_host_clock_cannot_claim_a_request_whose_deadline_passed_on_the_server(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    item = request(deadline_hours=10)
    run.publish("session", [item], now=ASKED)
    midnight = item.deadline + timedelta(minutes=1)
    assert take(run, SESSION, item.deadline - timedelta(minutes=2), server=midnight) == ()
    assert not said_log(tmp_path).directory.exists()
    run.publish("session", [item], now=ASKED)
    assert take(run, SESSION, item.deadline - timedelta(minutes=10), server=item.deadline - timedelta(minutes=5))
    assert take(run, SESSION, item.deadline - timedelta(minutes=2), server=midnight) == ()
    assert run.store.claims()["e1"]["holder"] is None
    run.sweep(item.deadline + RETENTION)
    assert run.store.claims() == {}


def test_a_fast_host_clock_neither_shortens_the_lease_nor_passes_the_deadline(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    item = request()
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [item], now=now)
    (first,) = take(run, SESSION, now + timedelta(minutes=40), server=now)
    assert first.lease_until == now + timedelta(minutes=30) and first.claimed_at == now + timedelta(minutes=40)
    (again,) = take(run, SESSION, now + timedelta(minutes=50), server=now + timedelta(minutes=10))
    assert again == first
    claim = run.store.claims()["e1"]
    assert claim["holder"] is not None and claim["history"] == []
    (late,) = take(run, SESSION, item.deadline + timedelta(minutes=5), server=item.deadline - timedelta(minutes=5))
    assert late.request_id == "e1" and late.lease_until == item.deadline


def test_sweeping_uses_the_server_clock_inside_a_claim(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [request("e1"), request("e2", kind="s-k0003")], now=now)
    take(run, SESSION, now)
    run.publish("session", [request("e2", kind="s-k0003")], now=now)
    take(run, SESSION, now + timedelta(minutes=45), server=now + timedelta(minutes=5))
    holder = run.store.claims()["e1"]["holder"]
    assert holder is not None and holder["lease_until"] == (now + timedelta(minutes=30)).isoformat()


def test_a_claim_retracted_from_open_still_records_late_asked_evidence(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [request()], now=now)
    take(run, SESSION, now, host="claude-code")
    run.publish("session", [], now=now + timedelta(minutes=1))
    assert take(run, SESSION, now + timedelta(minutes=2), host="claude-code") == ()
    assert take(run, "codex-thread-2", now + timedelta(minutes=2)) == ()
    assert said_lines(tmp_path) == ()
    asked_at = now + timedelta(minutes=3)
    assert ask_in_claude(run, SESSION, TEXT, asked_at) == 1
    assert said_lines(tmp_path) == (SaidLine("e1", "s-k0002", FORMED.date(), FORMED, asked_at),)


def test_said_lines_go_to_the_day_of_the_request_not_the_day_of_the_ask(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    item = request(deadline_hours=12)
    run.publish("session", [item], now=ASKED)
    after_midnight = datetime(2026, 10, 23, 0, 30, tzinfo=CST)
    take(run, SESSION, after_midnight, host="claude-code")
    assert ask_in_claude(run, SESSION, TEXT, after_midnight + timedelta(seconds=5)) == 1
    assert [line.day for line in said_lines(tmp_path)] == [FORMED.date()]
    assert not said_log(tmp_path).path(after_midnight.date()).exists()


def test_late_transcript_after_midnight_still_attributes_within_retention(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    item = request(deadline_hours=10)
    run.publish("session", [item], now=ASKED)
    first_at = datetime(2026, 10, 22, 23, 55, tzinfo=CST)
    take(run, SESSION, first_at, host="claude-code")
    asked_at = datetime(2026, 10, 22, 23, 59, tzinfo=CST)
    delivered_at = datetime(2026, 10, 23, 0, 5, tzinfo=CST)
    assert ask_in_claude(run, SESSION, TEXT, asked_at, server=delivered_at) == 1
    assert said_lines(tmp_path) == (SaidLine("e1", "s-k0002", FORMED.date(), FORMED, asked_at),)
    assert not said_log(tmp_path).path(FORMED.date() + timedelta(days=1)).exists()


def test_the_outlet_checks_its_inputs(tmp_path) -> None:
    store = OutletStore(tmp_path / "outlet")
    said = {"session": said_log(tmp_path)}
    clock = Clock(ASKED)
    with pytest.raises(ValueError):
        ReminderOutlet({"session": store}, lease=timedelta(0), claim_limit=1, said=said, clock=clock)
    with pytest.raises(ValueError):
        ReminderOutlet({"session": store}, lease=timedelta(minutes=1), claim_limit=0, said=said, clock=clock)
    with pytest.raises(ValueError):
        ReminderOutlet({}, lease=timedelta(minutes=1), claim_limit=1, said={}, clock=clock)
    with pytest.raises(ValueError, match="said"):
        ReminderOutlet({"session": store}, lease=timedelta(minutes=1), claim_limit=1, said={}, clock=clock)
    with pytest.raises(ForesightError, match="request_id"):
        OpenRequest("", "s-k0002", TEXT, ASKED, ASKED, 1, ASKED.date(), "session")
    with pytest.raises(ForesightError, match="safe file name"):
        store.write_claim("../x", {})
    run = ReminderOutlet({"session": store}, lease=timedelta(minutes=1), claim_limit=1, said=said, clock=clock)
    with pytest.raises(ForesightError, match="own requests"):
        run.publish(
            "session", [OpenRequest("e1", "s-k0002", TEXT, ASKED, ASKED, 1, ASKED.date(), "physical")], now=ASKED
        )


def test_an_unreadable_claim_is_swept_away_and_counted(tmp_path) -> None:
    run, recorder = outlet(tmp_path)
    run.publish("session", [request()], now=ASKED)
    take(run, SESSION, ASKED + timedelta(minutes=11), host="claude-code")
    claim = tmp_path / "outlet" / "claims" / "e1.json"
    claim.write_text('{"request": ', encoding="utf-8")
    assert run.store.claims() == {} and run.store.broken_claims() == ("e1",)
    run.sweep(ASKED + timedelta(minutes=12))
    assert not claim.exists()
    (event,) = [found for found in recorder.events if found.operation == "outlet_sweep"]
    assert event.attributes["broken_removed"] == 1 and event.attributes["unreadable"] >= 1


def test_confidence_codec_round_trip_legacy_compat_and_validation() -> None:
    from habitus.runtime.foresight_claims import decode_claim, decode_request, encode_request

    scored = OpenRequest(
        "e1", "s-k0005", TEXT, FORMED + timedelta(hours=4), FORMED, 1, FORMED.date(), "session", 1, 0.85
    )
    raw = encode_request(scored)
    assert raw["confidence"] == 0.85
    assert decode_request(raw) == scored

    legacy = OpenRequest("e2", "s-k0002", TEXT, FORMED + timedelta(hours=4), FORMED, 1, FORMED.date(), "session")
    legacy_raw = encode_request(legacy)
    assert "confidence" not in legacy_raw
    assert decode_request(legacy_raw) == legacy
    assert decode_request(legacy_raw).confidence is None

    for bad in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01, True):
        with pytest.raises(ForesightError, match="confidence"):
            OpenRequest("e3", "s-k0002", TEXT, FORMED + timedelta(hours=4), FORMED, 1, FORMED.date(), "session", 1, bad)

    for bad_raw in ("0.5", True, -0.5, 1.5, float("nan")):
        with pytest.raises(ForesightError, match="confidence"):
            decode_request({**legacy_raw, "confidence": bad_raw})

    assert decode_claim({"record": "claim", "request": {**legacy_raw, "confidence": "bad"}, "kind": "写周报"}) is None


def test_score_init_orders_by_deadline_confidence_formed_at_and_stable_day_hash(tmp_path: Path) -> None:
    import hashlib

    run, _ = outlet(tmp_path, claim_limit=3)
    now = ASKED + timedelta(minutes=10)
    same_deadline = FORMED + timedelta(hours=6)
    earlier_deadline = FORMED + timedelta(hours=3)
    d = FORMED.date()

    r_early = OpenRequest(
        "session.20261022.s-k0010.r1", "s-k0010", TEXT, earlier_deadline, FORMED, 1, d, "session", 1, 0.56
    )
    r_low = OpenRequest("session.20261022.s-k0001.r1", "s-k0001", TEXT, same_deadline, FORMED, 1, d, "session", 1, 0.60)
    r_high = OpenRequest(
        "session.20261022.s-k0099.r1",
        "s-k0099",
        TEXT,
        same_deadline,
        FORMED + timedelta(minutes=20),
        1,
        d,
        "session",
        1,
        0.91,
    )
    r_mid_late = OpenRequest(
        "session.20261022.s-k0002.r1",
        "s-k0002",
        TEXT,
        same_deadline,
        FORMED + timedelta(minutes=10),
        1,
        d,
        "session",
        1,
        0.80,
    )
    r_mid_early = OpenRequest(
        "session.20261022.s-k0050.r1", "s-k0050", TEXT, same_deadline, FORMED, 1, d, "session", 1, 0.80
    )

    assert run.publish("session", [r_low, r_mid_late, r_high, r_early, r_mid_early], now=now) == 5
    open_ids = [row["request_id"] for row in run.store.of("session").read_open()]
    assert open_ids == [
        r_early.request_id,
        r_high.request_id,
        r_mid_early.request_id,
        r_mid_late.request_id,
        r_low.request_id,
    ]
    assert ids(take(run, SESSION, now)) == [r_early.request_id, r_high.request_id, r_mid_early.request_id]

    run_tie, _ = outlet(tmp_path / "tie", claim_limit=3)
    cands = [f"s-k{i:04d}" for i in range(1, 9)]
    day1 = d
    day2 = d + timedelta(days=1)
    dl1 = FORMED + timedelta(hours=6)
    dl2 = dl1 + timedelta(days=1)
    for cur_day, cur_dl, cur_formed, cur_now in (
        (day1, dl1, FORMED, now),
        (day2, dl2, FORMED + timedelta(days=1), now + timedelta(days=1)),
    ):
        rows = [
            OpenRequest(
                f"session.{cur_day:%Y%m%d}.{tok}.r1", tok, TEXT, cur_dl, cur_formed, 1, cur_day, "session", 1, 0.75
            )
            for tok in cands
        ]
        run_tie.publish("session", rows, now=cur_now)
        got_ids = [row["request_id"] for row in run_tie.store.of("session").read_open()]
        expected = sorted(
            (row.request_id for row in rows),
            key=lambda rid: hashlib.sha256(f"{cur_day.isoformat()}|{rid}".encode()).hexdigest(),
        )
        assert got_ids == expected
        assert got_ids != [row.request_id for row in rows]


def test_confidence_none_preserves_legacy_order_and_ranks_after_scored(tmp_path: Path) -> None:
    run, _ = outlet(tmp_path, claim_limit=3)
    now = ASKED + timedelta(minutes=10)
    dl = FORMED + timedelta(hours=4)
    d = FORMED.date()
    none_a = OpenRequest("a1", "s-k0001", TEXT, dl, FORMED, 1, d, "session")
    none_b = OpenRequest("b1", "s-k0002", TEXT, dl, FORMED, 1, d, "session")
    scored = OpenRequest("z9", "s-k0099", TEXT, dl, FORMED, 1, d, "session", 1, 0.60)

    run.publish("session", [none_b, none_a], now=now)
    assert [row["request_id"] for row in run.store.of("session").read_open()] == ["a1", "b1"]

    run.publish("session", [none_b, none_a, scored], now=now)
    assert [row["request_id"] for row in run.store.of("session").read_open()] == ["z9", "a1", "b1"]


def test_three_tier_priority_never_starves_fresh_and_sorts_by_confidence_within_tiers(tmp_path: Path) -> None:
    run, _ = outlet(tmp_path, claim_limit=1)
    t0 = ASKED + timedelta(minutes=10)
    dl = FORMED + timedelta(hours=6)
    d = FORMED.date()

    exp_low = OpenRequest("s-k0001", "s-k0001", TEXT, dl, FORMED, 1, d, "session", 1, 0.65)
    exp_high = OpenRequest("s-k0099", "s-k0099", TEXT, dl, FORMED, 1, d, "session", 1, 0.92)
    run.publish("session", [exp_low, exp_high], now=t0)
    run.clock.moment = t0
    assert run.claim("codex", SESSION, t0, 1)[0].request_id == "s-k0099"
    assert run.claim("codex", "other-s", t0, 1)[0].request_id == "s-k0001"

    t1 = t0 + timedelta(minutes=35)
    act_high = OpenRequest("s-k0088", "s-k0088", TEXT, dl, FORMED, 1, d, "session", 1, 0.98)
    act_low = OpenRequest("s-k0002", "s-k0002", TEXT, dl, FORMED, 1, d, "session", 1, 0.70)
    run.publish("session", [act_low, act_high], now=t1)
    run.clock.moment = t1
    assert run.claim("codex", SESSION, t1, 1)[0].request_id == "s-k0088"
    run.publish("session", [act_low], now=t1 + timedelta(seconds=1))
    run.clock.moment = t1 + timedelta(seconds=1)
    assert run.claim("codex", SESSION, t1 + timedelta(seconds=1), 1)[0].request_id == "s-k0002"

    fresh_low = OpenRequest("s-k0050", "s-k0050", TEXT, dl, FORMED, 1, d, "session", 1, 0.56)
    t2 = t1 + timedelta(minutes=1)
    run.publish("session", [exp_low, exp_high, act_low, act_high, fresh_low], now=t2)
    run.clock.moment = t2

    assert run.claim("codex", SESSION, t2, 1)[0].request_id == "s-k0050"
    t3 = t2 + timedelta(seconds=1)
    run.clock.moment = t3
    assert run.claim("codex", SESSION, t3, 1)[0].request_id == "s-k0099"
    t4 = t3 + timedelta(seconds=1)
    run.clock.moment = t4
    assert run.claim("codex", SESSION, t4, 1)[0].request_id == "s-k0001"
    t5 = t4 + timedelta(seconds=1)
    run.clock.moment = t5
    assert run.claim("codex", SESSION, t5, 1)[0].request_id == "s-k0088"
