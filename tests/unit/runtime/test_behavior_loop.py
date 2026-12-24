"""一支的归约循环（``runtime/behavior_loop.py``，裁定 121）：每一轮固定三步 ① 量空当 → ② 归约 → ③ 看一眼换代；③ 只看 ① 有没有抛；
一轮结束统一定 ``last_error``（① > ② > 归约报的 bugs）；等下一轮分小段，墙上的钟到点或单调钟满一个间隔，哪个先到算哪个。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from habitus.behavior.reduction import BehaviorReductionBusyError
from habitus.runtime.behavior_loop import BehaviorLoop

T0 = datetime(2026, 4, 14, 8, 0, tzinfo=UTC)


@dataclass
class Report:
    bugs: tuple[str, ...] = ()


class Steps:
    """三步的替身：按先后记下做了什么；``fail`` 里点名的那一步抛 / 归约报什么。"""

    def __init__(self) -> None:
        self.done: list[str] = []
        self.fail: dict[str, BaseException] = {}
        self.bugs: tuple[str, ...] = ()
        self.finished: list[datetime | None] = []

    def measure(self, finished: datetime | None) -> None:
        self.done.append("gauge")
        self.finished.append(finished)
        if "gauge" in self.fail:
            raise self.fail["gauge"]

    async def run_once(self) -> Report:
        self.done.append("reduce")
        if "reduce" in self.fail:
            raise self.fail["reduce"]
        return Report(self.bugs)

    async def attempt(self) -> None:
        self.done.append("generation")


class Wall:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


class Monotonic:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def loop_of(
    steps: Steps, *, gauge: bool = True, generation: bool = True, wall: Any = None, mono: Any = None, **kw: Any
) -> BehaviorLoop:
    return BehaviorLoop(
        steps,  # type: ignore[arg-type]
        lane="session",
        gauge=steps if gauge else None,
        generation=steps if generation else None,  # type: ignore[arg-type]
        interval_seconds=kw.pop("interval_seconds", 300.0),
        shutdown_timeout_seconds=1.0,
        clock=wall or Wall(),
        monotonic=mono or Monotonic(),
        **kw,
    )


def test_a_round_measures_then_reduces_then_looks_at_the_generation() -> None:
    steps = Steps()
    asyncio.run(loop_of(steps).run_once())
    assert steps.done == ["gauge", "reduce", "generation"]


def test_a_branch_without_gauge_or_generation_only_reduces() -> None:
    steps = Steps()
    loop = loop_of(steps, gauge=False, generation=False)
    asyncio.run(loop.run_once())
    assert steps.done == ["reduce"] and loop.last_error is None


def test_a_failed_measurement_still_reduces_skips_the_generation_and_stays_reported() -> None:
    steps = Steps()
    error = OSError("gap not written")
    steps.fail["gauge"] = error
    loop = loop_of(steps)
    asyncio.run(loop.run_once())
    assert steps.done == ["gauge", "reduce"]
    assert loop.last_error is error  # 归约成了也不清掉
    del steps.fail["gauge"]
    asyncio.run(loop.run_once())
    assert loop.last_error is None


@pytest.mark.parametrize(
    ("failure", "expected"),
    [("error", "error"), ("busy", None), ("bugs", "bugs")],
)
def test_a_reduction_that_did_not_succeed_still_looks_at_the_generation(failure: str, expected: str | None) -> None:
    steps = Steps()
    error = RuntimeError("reduction broke")
    if failure == "error":
        steps.fail["reduce"] = error
    elif failure == "busy":
        steps.fail["reduce"] = BehaviorReductionBusyError("held")
    else:
        steps.bugs = ("a chain became an error",)
    loop = loop_of(steps)
    asyncio.run(loop.run_once())
    assert steps.done == ["gauge", "reduce", "generation"]
    if expected is None:
        assert loop.last_error is None
    elif expected == "error":
        assert loop.last_error is error
    else:
        assert loop.last_error is not None and "a chain became an error" in str(loop.last_error)


def test_the_errors_of_a_round_rank_measurement_then_reduction_then_bugs() -> None:
    steps = Steps()
    gauge, reduce = OSError("gauge"), RuntimeError("reduce")
    steps.fail = {"gauge": gauge, "reduce": reduce}
    loop = loop_of(steps)
    asyncio.run(loop.run_once())
    assert loop.last_error is gauge
    steps.fail = {"reduce": reduce}
    steps.bugs = ("bug",)
    asyncio.run(loop.run_once())
    assert loop.last_error is reduce
    steps.fail = {}
    asyncio.run(loop.run_once())
    assert loop.last_error is not None and "bug" in str(loop.last_error)


def test_each_measurement_gets_when_this_process_last_finished_a_round() -> None:
    steps = Steps()
    wall = Wall()
    loop = loop_of(steps, wall=wall)
    asyncio.run(loop.run_once())
    wall.now = T0 + timedelta(minutes=5)
    asyncio.run(loop.run_once())
    assert steps.finished == [None, T0]


def test_failed_round_never_overwrites_finished_preserving_overnight_unwatched_gap(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-20：量空当或归约失败时不更新 _finished，避免合盖醒来首轮失败后抹除整段夜间 unwatched 空白。"""

    from habitus.behavior.fusion.lanes.session import SessionUnwatchedRecorder
    from habitus.runtime.session_lane import UnwatchedGauge, UnwatchedMark
    from tests.unit.behavior.session_fixtures import SUBJECT, ZONE, Stores

    # 1) 替身验证：gauge 失败 / reduce 失败均保留上次成功的 _finished；lock_busy 正常更新
    steps, wall = Steps(), Wall()
    loop = loop_of(steps, wall=wall)
    steps.fail["gauge"] = OSError("first round failed")
    asyncio.run(loop.run_once())
    assert steps.finished == [None] and loop._finished is None

    del steps.fail["gauge"]
    asyncio.run(loop.run_once())
    assert loop._finished == T0

    # 合盖 10 小时醒来，首轮量空当失败：_finished 仍为 T0（绝不覆写成 T0+10h）
    woke = T0 + timedelta(hours=10)
    wall.now = woke
    steps.fail["gauge"] = OSError("disk waking")
    asyncio.run(loop.run_once())
    assert loop._finished == T0

    # 5 分钟后恢复：量空当仍拿到 finished=T0，随后健康推进更新为 woke + 5m
    del steps.fail["gauge"]
    wall.now = woke + timedelta(minutes=5)
    asyncio.run(loop.run_once())
    assert steps.finished[-1] == T0 and loop._finished == woke + timedelta(minutes=5)

    # reduce 失败也不推进 _finished；BehaviorReductionBusyError 让路照常推进
    wall.now = woke + timedelta(minutes=10)
    steps.fail["reduce"] = RuntimeError("reduce failed")
    asyncio.run(loop.run_once())
    assert loop._finished == woke + timedelta(minutes=5)

    wall.now = woke + timedelta(minutes=15)
    steps.fail["reduce"] = BehaviorReductionBusyError("lock busy")
    asyncio.run(loop.run_once())
    assert loop._finished == woke + timedelta(minutes=15)

    # 2) 接真实 UnwatchedGauge 端到端：22:00 正常 → 合盖 10h 醒来 08:00 complete() 失败 → 08:05 恢复，完整写出夜间未观测空白
    stores = Stores(tmp_path)
    t_night = datetime(2026, 4, 13, 22, 0, tzinfo=ZONE)
    now = [t_night]
    recorder = SessionUnwatchedRecorder(
        observations=stores.observations,
        judgements=stores.judgements,
        receipts=stores.receipts,
        coverage=stores.coverage,
        primary_subject=SUBJECT,
        zone=ZONE,
        clock=lambda: now[0],
    )
    mark = UnwatchedMark(tmp_path)
    gauge = UnwatchedGauge(recorder, mark, tolerance=timedelta(minutes=30))
    real_steps = Steps()
    real_loop = BehaviorLoop(
        real_steps,  # type: ignore[arg-type]
        lane="session",
        gauge=gauge,
        generation=None,
        interval_seconds=300.0,
        shutdown_timeout_seconds=1.0,
        clock=lambda: now[0],
    )
    asyncio.run(real_loop.run_once())
    assert mark.read() == t_night

    now[0] = t_night + timedelta(hours=10)
    with monkeypatch.context() as patch:
        patch.setattr(recorder, "complete", lambda: (_ for _ in ()).throw(OSError("transient io")))
        asyncio.run(real_loop.run_once())
    assert real_loop.last_error is not None and real_loop._finished == t_night

    recovered_at = t_night + timedelta(hours=10, minutes=5)
    now[0] = recovered_at
    asyncio.run(real_loop.run_once())
    assert real_loop.last_error is None
    spans = [
        (datetime.fromisoformat(p["started_at"]), datetime.fromisoformat(p["last_observed_at"]))
        for p in stores.judgements.list()
    ]
    assert spans == [(t_night, recovered_at)]
    assert mark.read() == recovered_at


# ── 等下一轮 ──


async def _rounds_after(loop: BehaviorLoop, steps: Steps, change: Any, *, within: float) -> int:
    """循环起来、跑完第一轮后做 ``change``，``within`` 秒（真实）里又跑了几轮。"""

    await loop.start()
    for _ in range(200):
        if steps.done.count("reduce") >= 1:
            break
        await asyncio.sleep(0.001)
    before = steps.done.count("reduce")
    change()
    await asyncio.sleep(within)
    after = steps.done.count("reduce")
    await loop.stop()
    return after - before


def test_waking_after_the_lid_was_closed_runs_within_one_slice() -> None:
    steps, wall = Steps(), Wall()
    loop = loop_of(steps, wall=wall, wait_slice_seconds=0.01)

    def jump() -> None:
        wall.now = T0 + timedelta(hours=8)

    assert asyncio.run(_rounds_after(loop, steps, jump, within=0.05)) >= 1


def test_a_wall_clock_set_back_does_not_wait_longer_than_one_interval() -> None:
    steps, wall, mono = Steps(), Wall(), Monotonic()
    loop = loop_of(steps, wall=wall, mono=mono, wait_slice_seconds=0.01)

    def back() -> None:
        wall.now = T0 - timedelta(hours=1)
        mono.now += 300.0

    assert asyncio.run(_rounds_after(loop, steps, back, within=0.05)) >= 1


def test_neither_clock_reaching_the_interval_keeps_waiting() -> None:
    steps = Steps()
    loop = loop_of(steps, wait_slice_seconds=0.01)
    assert asyncio.run(_rounds_after(loop, steps, lambda: None, within=0.05)) == 0


def test_wake_and_stop_cut_the_wait_short() -> None:
    steps = Steps()
    loop = loop_of(steps, wait_slice_seconds=30.0)
    assert asyncio.run(_rounds_after(loop, steps, loop.wake, within=0.05)) >= 1

    async def stopped() -> float:
        await loop.start()
        await asyncio.sleep(0.01)
        started = asyncio.get_running_loop().time()
        await loop.stop()
        return asyncio.get_running_loop().time() - started

    assert asyncio.run(stopped()) < 0.5
