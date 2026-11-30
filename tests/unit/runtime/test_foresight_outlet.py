"""提醒出口的传输（裁定 64）：重写可取清单、按最晚时限取、租约、同一会话重取与续租、过期、时限后取不到、坏的取走记录清扫掉。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from habitus.foresight import ForesightError
from habitus.foundation.observability import ObservationEvent
from habitus.runtime.foresight_outlet import OPTIONS, OpenRequest, ReminderOutlet
from habitus.runtime.foresight_outlet_store import OutletStore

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


def request(identity: str = "e1", *, kind: str = "s-k0002", deadline_hours: int = 4) -> OpenRequest:
    return OpenRequest(
        identity, kind, TEXT, FORMED + timedelta(hours=deadline_hours), FORMED, 1, FORMED.date(), "session"
    )


def outlet(tmp_path, **overrides):  # type: ignore[no-untyped-def]
    recorder = Recorder()
    values = dict(
        lease=timedelta(minutes=30),
        claim_limit=3,
        kind_labels={"session": lambda token: {"s-k0002": "写周报"}.get(token)},
        observer=recorder,
    )
    values.update(overrides)
    return ReminderOutlet({"session": OutletStore(tmp_path / "outlet")}, **values), recorder


def test_claims_hand_out_open_requests_by_deadline_with_a_lease(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    rows = [request(f"e{i}", kind=f"s-k000{i}", deadline_hours=h) for i, h in ((1, 4), (2, 3), (3, 5), (4, 6))]
    now = ASKED + timedelta(minutes=10)
    assert run.publish("session", rows, now=now) == 4
    given = run.claim("codex", SESSION, now, 3)
    assert [item.request_id for item in given] == ["e2", "e1", "e3"]  # 按最晚时限由近到远，最多 3 条
    assert (
        given[0].options == OPTIONS and given[0].kind == "写周报" and given[1].kind == "s-k0001"
    )  # 词表没有类名的给编号
    assert given[0].lease_until == now + timedelta(minutes=30) and given[0].claimed_at == now
    # 同一会话租约内重取：拿回自己手里那几条（claimed_at 不变，宿主据此不重注入），不另发第四条
    again = run.claim("codex", SESSION, now + timedelta(minutes=5), 3)
    assert [(item.request_id, item.claimed_at) for item in again] == [(i.request_id, now) for i in given]
    # 别的会话这时只拿得到没被租着的那一条
    other = run.claim("claude-code", "claude-s2", now + timedelta(minutes=5), 3)
    assert [item.request_id for item in other] == ["e4"]
    # 没有提问工具的宿主问不了他：不给
    assert run.claim("pi", "pi-s1", now + timedelta(minutes=5), 3) == ()
    with pytest.raises(ForesightError, match="limit"):
        run.claim("codex", SESSION, now, 4)
    with pytest.raises(ForesightError, match="timezone"):
        run.claim("codex", SESSION, now.replace(tzinfo=None), 1)


def test_nothing_published_means_nothing_to_claim(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    assert run.claim("codex", SESSION, ASKED, 3) == ()
    run.publish("session", [request()], now=ASKED)
    run.publish("session", [], now=ASKED)  # 重写成空清单
    assert run.claim("codex", SESSION, ASKED, 3) == ()


def test_an_expired_lease_frees_the_request_for_another_session(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    item = request()
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [item], now=now)
    assert run.claim("codex", SESSION, now, 3)
    assert run.claim("codex", "codex-thread-2", now + timedelta(minutes=29), 3) == ()
    later = run.claim("codex", "codex-thread-2", now + timedelta(minutes=31), 3)
    assert [found.request_id for found in later] == ["e1"]
    # 过了最晚时限谁都取不到，取走记录也清掉
    assert run.claim("codex", "codex-thread-3", item.deadline, 3) == ()
    assert run.store.claims() == {}


def test_the_same_session_reclaiming_after_its_lease_expired_keeps_the_claimed_at(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [request()], now=now)
    (first,) = run.claim("codex", SESSION, now, 3)
    (again,) = run.claim("codex", SESSION, now + timedelta(minutes=31), 3)
    assert again.claimed_at == first.claimed_at == now  # 续租：宿主按它判是同一次，不再注入
    assert again.lease_until == now + timedelta(minutes=61)


def test_two_sessions_claiming_at_the_same_instant_never_both_get_the_request(tmp_path) -> None:
    import threading

    run, _ = outlet(tmp_path)
    for round_number in range(20):
        now = ASKED + timedelta(minutes=10, seconds=round_number)
        run.publish("session", [request(f"e{round_number}", kind=f"s-k{round_number:04d}")], now=now)
        barrier = threading.Barrier(2)
        got: dict[str, tuple[str, ...]] = {}

        def take(session: str, barrier=barrier, got=got, now=now) -> None:  # type: ignore[no-untyped-def]
            barrier.wait()
            got[session] = tuple(r.request_id for r in run.claim("codex", session, now, 3))

        threads = [threading.Thread(target=take, args=(f"s-{k}",)) for k in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(got["s-0"]) + len(got["s-1"]) == 1, (round_number, got)


def test_the_outlet_checks_its_inputs(tmp_path) -> None:
    store = OutletStore(tmp_path / "outlet")
    with pytest.raises(ValueError):
        ReminderOutlet({"session": store}, lease=timedelta(0), claim_limit=1)
    with pytest.raises(ValueError):
        ReminderOutlet({"session": store}, lease=timedelta(minutes=1), claim_limit=0)
    with pytest.raises(ValueError):
        ReminderOutlet({}, lease=timedelta(minutes=1), claim_limit=1)
    with pytest.raises(ForesightError, match="request_id"):
        OpenRequest("", "s-k0002", TEXT, ASKED, ASKED, 1, ASKED.date(), "session")
    with pytest.raises(ForesightError, match="safe file name"):
        store.write_claim("../x", {})
    run = ReminderOutlet({"session": store}, lease=timedelta(minutes=1), claim_limit=1)
    with pytest.raises(ForesightError, match="own requests"):
        run.publish("session", [OpenRequest("e1", "s-k0002", TEXT, ASKED, ASKED, 1, ASKED.date(), "physical")], now=ASKED)


def test_an_unreadable_claim_is_swept_away_and_counted(tmp_path) -> None:
    """读不出来的取走记录对 ``claims()`` 与清扫都不可见，原来永远留在盘上、也不进观测；清扫时与形状不对的同样删掉（不知道
    它的最晚时限），计入观测。"""

    run, recorder = outlet(tmp_path)
    run.publish("session", [request()], now=ASKED)
    run.claim("claude-code", SESSION, ASKED + timedelta(minutes=11), 1)
    claim = tmp_path / "outlet" / "claims" / "e1.json"
    claim.write_text('{"request": ', encoding="utf-8")
    assert run.store.claims() == {} and run.store.broken_claims() == ("e1",)
    run.sweep(ASKED + timedelta(minutes=12))
    assert not claim.exists()
    (event,) = [found for found in recorder.events if found.operation == "outlet_sweep"]
    assert event.attributes["broken_removed"] == 1 and event.attributes["unreadable"] >= 1
