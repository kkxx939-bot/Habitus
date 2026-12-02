"""提醒出口的传输（裁定 64、129）：重写可取清单、按最晚时限取、租约、同一会话重取与续租、取走过的不再给别的会话、时限和租约
按服务端的钟、取走时先写取走记录再按身份补"说了"的流水、时限后取不到、坏的取走记录清扫掉。

出口的钟（服务端）由测试注入；``claim`` 的 ``at`` 是宿主的钟，只当取走时刻存下、抄进流水。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from habitus.foresight import ForesightError
from habitus.foundation.observability import ObservationEvent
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
    """服务端的钟：测试拨它。"""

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
    """宿主在 ``at``（它的钟）来取；服务端的钟此刻是 ``server``（不给就和宿主一样）。"""

    run.clock.moment = at if server is None else server  # type: ignore[attr-defined]
    return run.claim(host, session, at, 3)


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
    assert ids(given) == ["e2", "e1", "e3"]  # 按最晚时限由近到远，最多 3 条
    assert (
        given[0].options == OPTIONS and given[0].kind == "写周报" and given[1].kind == "s-k0001"
    )  # 词表没有类名的给编号
    assert given[0].lease_until == now + timedelta(minutes=30) and given[0].claimed_at == now
    # 同一会话租约内重取：拿回自己手里那几条（claimed_at 不变，宿主据此不重注入），不另发第四条
    again = take(run, SESSION, now + timedelta(minutes=5))
    assert [(item.request_id, item.claimed_at) for item in again] == [(i.request_id, now) for i in given]
    # 别的会话这时只拿得到没被取走过的那一条
    other = take(run, "claude-s2", now + timedelta(minutes=5), host="claude-code")
    assert ids(other) == ["e4"]
    # 没有提问工具的宿主问不了他：不给
    assert take(run, "pi-s1", now + timedelta(minutes=5), host="pi") == ()
    with pytest.raises(ForesightError, match="limit"):
        run.claim("codex", SESSION, now, 4)
    with pytest.raises(ForesightError, match="timezone"):
        run.claim("codex", SESSION, now.replace(tzinfo=None), 1)


def test_nothing_published_means_nothing_to_claim(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    assert take(run, SESSION, ASKED) == ()
    run.publish("session", [request()], now=ASKED)
    run.publish("session", [], now=ASKED)  # 重写成空清单
    assert take(run, SESSION, ASKED) == ()
    assert not said_log(tmp_path).directory.exists()


# ── 取走过的不再给别的会话；取走时记"说了" ─────────────────────────────


def test_the_first_claim_writes_the_claim_record_and_one_said_line(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [request()], now=now)
    host_at = now + timedelta(seconds=3)
    (got,) = take(run, SESSION, host_at, server=now)
    assert got.claimed_at == host_at and got.lease_until == now + timedelta(minutes=30)
    assert (tmp_path / "outlet" / "claims" / "e1.json").is_file()
    assert said_lines(tmp_path) == (SaidLine("e1", "s-k0002", FORMED.date(), FORMED, host_at),)


def test_reclaiming_in_the_same_session_never_adds_a_second_said_line(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [request()], now=now)
    (first,) = take(run, SESSION, now)
    (within,) = take(run, SESSION, now + timedelta(minutes=5))  # 租约内：原样再给
    (renewed,) = take(run, SESSION, now + timedelta(minutes=31))  # 租约过期：续租
    assert within == first
    assert renewed.claimed_at == first.claimed_at == now  # 续租：宿主按它判是同一次，不再注入
    assert renewed.lease_until == now + timedelta(minutes=61)
    assert said_lines(tmp_path) == (SaidLine("e1", "s-k0002", FORMED.date(), FORMED, now),)


def test_a_claimed_request_is_never_handed_to_another_session(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    item = request()
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [item], now=now)
    assert take(run, SESSION, now)
    assert take(run, "codex-thread-2", now + timedelta(minutes=29)) == ()  # 租约内
    assert take(run, "codex-thread-2", now + timedelta(minutes=31)) == ()  # 租约过期以后也不给
    assert take(run, "claude-s3", now + timedelta(hours=1), host="claude-code") == ()
    assert ids(take(run, SESSION, now + timedelta(hours=1))) == ["e1"]  # 原来的会话续租照旧
    assert len(said_lines(tmp_path)) == 1
    # 过了最晚时限谁都取不到，取走记录也清掉；流水留着
    assert take(run, SESSION, item.deadline) == ()
    assert run.store.claims() == {} and len(said_lines(tmp_path)) == 1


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
    assert len(said_lines(tmp_path)) == 20


# ── 时限、清扫、租约用服务端的钟 ───────────────────────────────────


def test_a_slow_host_clock_cannot_claim_a_request_whose_deadline_passed_on_the_server(tmp_path) -> None:
    """时限是那一天结束：服务端已过零点、宿主的钟还在前一天 23:58，取不到前一天的；取走记录也按服务端的钟清掉。"""

    run, _ = outlet(tmp_path)
    item = request(deadline_hours=10)  # 2026-10-23 00:00
    run.publish("session", [item], now=ASKED)
    midnight = item.deadline + timedelta(minutes=1)
    assert take(run, SESSION, item.deadline - timedelta(minutes=2), server=midnight) == ()
    assert not said_log(tmp_path).directory.exists()
    run.publish("session", [item], now=ASKED)
    assert take(run, SESSION, item.deadline - timedelta(minutes=10), server=item.deadline - timedelta(minutes=5))
    assert take(run, SESSION, item.deadline - timedelta(minutes=2), server=midnight) == ()
    assert run.store.claims() == {}


def test_a_fast_host_clock_neither_shortens_the_lease_nor_passes_the_deadline(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    item = request()
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [item], now=now)
    # 宿主的钟快 40 分钟：租约仍按服务端的钟算，到 now + 30
    (first,) = take(run, SESSION, now + timedelta(minutes=40), server=now)
    assert first.lease_until == now + timedelta(minutes=30) and first.claimed_at == now + timedelta(minutes=40)
    # 服务端 +10 分钟、宿主 +50 分钟：租约还没过（不因为宿主的钟提前放掉、不续租）
    (again,) = take(run, SESSION, now + timedelta(minutes=50), server=now + timedelta(minutes=10))
    assert again == first
    claim = run.store.claims()["e1"]
    assert claim["holder"] is not None and claim["history"] == []
    # 宿主的钟已过最晚时限、服务端还没过：照给
    (late,) = take(run, SESSION, item.deadline + timedelta(minutes=5), server=item.deadline - timedelta(minutes=5))
    assert late.request_id == "e1" and late.lease_until == item.deadline


def test_sweeping_uses_the_server_clock_inside_a_claim(tmp_path) -> None:
    """清扫在取里按服务端的钟：宿主的钟快到过了租约，租约也不在这一刻被放掉。"""

    run, _ = outlet(tmp_path)
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [request("e1"), request("e2", kind="s-k0003")], now=now)
    take(run, SESSION, now)
    run.publish("session", [request("e2", kind="s-k0003")], now=now)  # e1 不在清单里了，取走记录留着
    take(run, SESSION, now + timedelta(minutes=45), server=now + timedelta(minutes=5))
    holder = run.store.claims()["e1"]["holder"]
    assert holder is not None and holder["lease_until"] == (now + timedelta(minutes=30)).isoformat()


# ── 取走记录和流水之间出错 ──────────────────────────────────────────


def test_a_failed_said_write_fails_the_claim_and_the_same_session_fills_the_line_in_next_time(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _ = outlet(tmp_path)
    log = run.said["session"]
    real = log.append
    failures: list[SaidLine] = []

    def once(line: SaidLine) -> None:
        if not failures:
            failures.append(line)
            raise OSError("disk full")
        real(line)

    monkeypatch.setattr(log, "append", once)
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [request()], now=now)
    with pytest.raises(OSError):
        take(run, SESSION, now)
    assert (tmp_path / "outlet" / "claims" / "e1.json").is_file()  # 取走记录先写了
    assert said_log(tmp_path).read(FORMED.date()).lines == ()
    assert take(run, "codex-thread-2", now + timedelta(minutes=1)) == ()  # 别的会话拿不到
    (got,) = take(run, SESSION, now + timedelta(minutes=2))  # 同一会话下一句：拿回原样、补上流水
    assert got.claimed_at == now
    assert said_lines(tmp_path) == (SaidLine("e1", "s-k0002", FORMED.date(), FORMED, now),)
    take(run, SESSION, now + timedelta(minutes=3))
    assert len(said_lines(tmp_path)) == 1


def test_a_claim_written_through_but_lost_on_the_way_is_said_and_gone_once_the_list_is_rewritten(tmp_path) -> None:
    """两样都写了、宿主没收到：流水有这一行；口下一轮整份重写清单不带它，谁再来取都拿不到（记了说了、人没被问到）。"""

    run, _ = outlet(tmp_path)
    now = ASKED + timedelta(minutes=10)
    run.publish("session", [request()], now=now)
    take(run, SESSION, now)
    run.publish("session", [], now=now + timedelta(minutes=1))
    assert take(run, SESSION, now + timedelta(minutes=2)) == ()
    assert take(run, "codex-thread-2", now + timedelta(minutes=2)) == ()
    assert len(said_lines(tmp_path)) == 1


def test_said_lines_go_to_the_day_of_the_request_not_the_day_of_the_claim(tmp_path) -> None:
    run, _ = outlet(tmp_path)
    item = request(deadline_hours=12)  # 时限在第二天 02:00（只为造这一种情形）
    run.publish("session", [item], now=ASKED)
    after_midnight = datetime(2026, 10, 23, 0, 30, tzinfo=CST)
    take(run, SESSION, after_midnight)
    assert [line.day for line in said_lines(tmp_path)] == [FORMED.date()]
    assert not said_log(tmp_path).path(after_midnight.date()).exists()


def test_checking_for_a_said_line_reads_the_requests_day_even_after_the_server_passed_midnight(tmp_path) -> None:
    """请求的那一天是 D：服务端 D 23:55 第一次取，流水进 D 的文件；同一会话在服务端仍是 D、已过零点（租约内）、租约过期续租时
    再取，查"记过没有"读的都是 D 的文件，流水不多出第二行。"""

    run, _ = outlet(tmp_path)
    item = request(deadline_hours=12)  # 时限在 D+1 02:00（只为造这一种情形）
    run.publish("session", [item], now=ASKED)
    first_at = datetime(2026, 10, 22, 23, 55, tzinfo=CST)
    take(run, SESSION, first_at)
    for moment in (first_at + timedelta(minutes=3), first_at + timedelta(minutes=15), first_at + timedelta(minutes=40)):
        (got,) = take(run, SESSION, moment)
        assert got.claimed_at == first_at
    assert said_lines(tmp_path) == (SaidLine("e1", "s-k0002", FORMED.date(), FORMED, first_at),)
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
        run.publish("session", [OpenRequest("e1", "s-k0002", TEXT, ASKED, ASKED, 1, ASKED.date(), "physical")], now=ASKED)


def test_an_unreadable_claim_is_swept_away_and_counted(tmp_path) -> None:
    """读不出来的取走记录对 ``claims()`` 与清扫都不可见，原来永远留在盘上、也不进观测；清扫时与形状不对的同样删掉（不知道
    它的最晚时限），计入观测。"""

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
