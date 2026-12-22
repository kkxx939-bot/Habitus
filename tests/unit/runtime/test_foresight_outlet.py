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
    # 别的会话这时只拿得到没被取走过的那一条
    other = take(run, "claude-s2", now + timedelta(minutes=5), host="claude-code")
    assert ids(other) == ["e4"]
    # 同一会话租约内重取（已无新单）：拿回自己手里那几条（claimed_at 不变，宿主据此不重注入）
    again = take(run, SESSION, now + timedelta(minutes=6))
    assert [(item.request_id, item.claimed_at) for item in again] == [(i.request_id, now) for i in given]
    # 没有提问工具的宿主问不了他：不给
    assert take(run, "pi-s1", now + timedelta(minutes=5), host="pi") == ()
    with pytest.raises(ForesightError, match="limit"):
        run.claim("codex", SESSION, now, 4)
    with pytest.raises(ForesightError, match="timezone"):
        run.claim("codex", SESSION, now.replace(tzinfo=None), 1)


def test_new_requests_are_not_starved_by_existing_claims_at_limit_one_and_three(tmp_path) -> None:
    """A1：同一会话手里已有旧单时，新单（档 2）优先于本会话已记流水的旧单（档 3），不会在 limit=1 或 limit=3 满槽时被饿死。"""

    # limit=1（租约内与租约过期两种情形）
    run_one, _ = outlet(tmp_path / "one", claim_limit=1)
    t0 = ASKED + timedelta(minutes=10)
    rows_one = [request("e1", kind="s-k0001", deadline_hours=3), request("e2", kind="s-k0002", deadline_hours=4)]
    run_one.publish("session", rows_one, now=t0)
    run_one.clock.moment = t0  # type: ignore[attr-defined]
    (first,) = run_one.claim("codex", SESSION, t0, 1)
    assert (first.request_id, first.claimed_at) == ("e1", t0)
    # 租约过期后 e1 排在更前面但已在 said 中（档 3），e2 是新单（档 2）→ 优先发 e2，且未中选的 e1 不被意外续租
    t1 = t0 + timedelta(minutes=35)
    run_one.clock.moment = t1  # type: ignore[attr-defined]
    (second,) = run_one.claim("codex", SESSION, t1, 1)
    assert (second.request_id, second.claimed_at) == ("e2", t1)
    e1_claim = run_one.store.claims()["e1"]
    assert e1_claim["holder"] is None and len(e1_claim["history"]) == 1
    # 无新单后兜底重取 e1（档 3 续租，claimed_at 保持 t0）
    t2 = t1 + timedelta(minutes=1)
    run_one.clock.moment = t2  # type: ignore[attr-defined]
    (fallback,) = run_one.claim("codex", SESSION, t2, 1)
    assert (fallback.request_id, fallback.claimed_at) == ("e1", t0)

    # limit=3 满槽：旧 3 条占满后新来 e4，下一轮优先发 e4 并用旧单补足至 3 条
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


def test_half_batch_said_failure_recovers_missing_said_first_and_keeps_fallback_reclaim(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """半批写流水失败后：档 1（已有 claim 缺流水）> 档 2（新单）> 档 3（已有 claim 且有流水）；且同桶只读盘一次。"""

    run, _ = outlet(tmp_path)
    log = run.said["session"]
    real_append, real_read = log.append, log.read
    appended: list[str] = []
    reads = 0

    def fail_second(line: SaidLine) -> None:
        if line.request_id == "e2" and "e2" not in appended:
            appended.append("e2")
            raise OSError("disk full on second line")
        real_append(line)

    def counted_read(day):  # type: ignore[no-untyped-def]
        nonlocal reads
        reads += 1
        return real_read(day)

    monkeypatch.setattr(log, "append", fail_second)
    monkeypatch.setattr(log, "read", counted_read)
    t0 = ASKED + timedelta(minutes=10)
    e1 = request("e1", kind="s-k0001", deadline_hours=2)
    e2 = request("e2", kind="s-k0002", deadline_hours=3)
    e3 = request("e3", kind="s-k0003", deadline_hours=4)
    run.publish("session", [e1, e2], now=t0)
    with pytest.raises(OSError, match="disk full"):
        take(run, SESSION, t0)
    assert set(run.store.claims()) == {"e1", "e2"}
    assert [line.request_id for line in said_lines(tmp_path)] == ["e1"]

    # 恢复后同批有 e1(档 3)、e2(档 1)、e3(档 2)：先用 limit=1 验证档 1 最优先
    t1 = t0 + timedelta(minutes=2)
    run.publish("session", [e1, e2, e3], now=t1)
    reads = 0
    run.clock.moment = t1  # type: ignore[attr-defined]
    (recovered,) = run.claim("codex", SESSION, t1, 1)
    assert (recovered.request_id, recovered.claimed_at) == ("e2", t0)
    assert reads == 1  # 分流与 _record_said 共用缓存，同桶只读一次
    assert [line.request_id for line in said_lines(tmp_path)] == ["e1", "e2"]

    # 再造半批失败，用 limit=3 一次验齐 档 1 -> 档 2 -> 档 3 的完整顺序
    run2, _ = outlet(tmp_path / "full")
    log2 = run2.said["session"]
    real_append2 = log2.append
    tripped = False

    def fail_b(line: SaidLine) -> None:
        nonlocal tripped
        if line.request_id == "b" and not tripped:
            tripped = True
            raise OSError("disk full on b")
        real_append2(line)

    monkeypatch.setattr(log2, "append", fail_b)
    ra = request("a", kind="s-k0001", deadline_hours=2)
    rb = request("b", kind="s-k0002", deadline_hours=3)
    rc = request("c", kind="s-k0003", deadline_hours=4)
    run2.publish("session", [ra, rb], now=t0)
    with pytest.raises(OSError, match="disk full on b"):
        take(run2, SESSION, t0)
    run2.publish("session", [ra, rb, rc], now=t1)
    batch = take(run2, SESSION, t1)
    assert [(item.request_id, item.claimed_at) for item in batch] == [("b", t0), ("c", t1), ("a", t0)]
    assert [line.request_id for line in said_log(tmp_path / "full").read(FORMED.date()).lines] == ["a", "b", "c"]


def test_unreadable_said_bucket_is_isolated_without_blocking_healthy_buckets(tmp_path) -> None:
    """某个 (lane, day) 的流水读盘抛 OSError 时只隔离该坏桶并记观测，不拖垮健康日或另一支。"""

    # 同支两日：bad_day 的 said 是悬空链接，good_day 健康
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
    assert [line.request_id for line in log.read(good_day).lines] == ["good1"]
    (failed,) = [event for event in recorder.events if event.operation == "outlet_said_read"]
    assert failed.status.value == "failure" and failed.attributes["failed_buckets"] == 1

    # 两支隔离：physical 的 said 目录被文件挡路，session 照常发放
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
    """同一 ``request_id`` 已被本会话取走（流水在旧那一天），又以另一天重发：分档读旧取走记录那一天的桶；那一桶坏了只隔离
    这一条，同批健康的新单照常发、不抛。"""

    old_day = FORMED.date()
    new_day = old_day + timedelta(days=1)
    run, recorder = outlet(tmp_path)
    log = run.said["session"]
    now = ASKED + timedelta(minutes=10)
    deadline = now + timedelta(hours=3)
    first = OpenRequest("r1", "s-k0001", TEXT, deadline, FORMED, 1, old_day, "session")
    run.publish("session", [first], now=now)
    assert ids(take(run, SESSION, now)) == ["r1"]
    log.path(old_day).unlink()
    log.path(old_day).symlink_to(tmp_path / "missing-target.jsonl")  # 旧那一天的流水坏了

    moved = OpenRequest("r1", "s-k0001", TEXT, deadline, FORMED, 1, new_day, "session")
    healthy = OpenRequest("g1", "s-k0002", TEXT, deadline + timedelta(minutes=5), FORMED, 1, new_day, "session")
    run.publish("session", [moved, healthy], now=now + timedelta(minutes=1))
    given = take(run, SESSION, now + timedelta(minutes=2))

    assert ids(given) == ["g1"]
    assert [line.request_id for line in log.read(new_day).lines] == ["g1"]
    assert run.store.claims()["r1"]["request"]["day"] == old_day.isoformat()
    (failed,) = [event for event in recorder.events if event.operation == "outlet_said_read"]
    assert failed.attributes["failed_buckets"] == 1


def test_swept_broken_claim_with_existing_said_is_skipped_and_never_reassigned(tmp_path) -> None:
    """坏取走记录被 sweep 删掉、但流水里已有该 request_id 时：归属未知，跳过并记观测，不发给别的会话也不重造 claimed_at。"""

    run, recorder = outlet(tmp_path)
    now = ASKED + timedelta(minutes=10)
    e1 = request("e1", kind="s-k0001", deadline_hours=3)
    e2 = request("e2", kind="s-k0002", deadline_hours=4)
    run.publish("session", [e1], now=now)
    assert ids(take(run, SESSION, now)) == ["e1"]
    (tmp_path / "outlet" / "claims" / "e1.json").write_text("{broken", encoding="utf-8")
    run.publish("session", [e1, e2], now=now + timedelta(minutes=1))

    # 别的会话拿不到 e1（只拿到健康新单 e2）
    other = take(run, "codex-thread-2", now + timedelta(minutes=2))
    assert ids(other) == ["e2"]
    assert "e1" not in run.store.claims()
    # 原会话也拿不到被清扫后归属未知的 e1（防止重造新 claimed_at）
    assert take(run, SESSION, now + timedelta(minutes=3)) == ()
    assert len(said_lines(tmp_path)) == 2
    orphans = [event for event in recorder.events if event.operation == "outlet_claim_orphan_said"]
    assert len(orphans) == 2 and all(event.attributes["skipped"] == 1 for event in orphans)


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
        run.publish(
            "session", [OpenRequest("e1", "s-k0002", TEXT, ASKED, ASKED, 1, ASKED.date(), "physical")], now=ASKED
        )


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
