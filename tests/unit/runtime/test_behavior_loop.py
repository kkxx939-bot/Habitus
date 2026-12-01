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
