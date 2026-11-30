"""预测层的常驻 worker：拍点对齐槽边界跑那一拍（实时化方案第 5 节）、失败记下来不死、停得下来。"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from zoneinfo import ZoneInfo

import pytest

from habitus.foresight import ForesightError
from habitus.foundation.observability import ObservationEvent, ObservationStatus
from habitus.runtime.foresight_tick import ForesightTick
from habitus.runtime.foresight_worker import ForesightWorker, SlotBranch
from habitus.runtime.generation_watermark import TickTrack, TickWatermarkStore
from tests.unit.runtime.test_foresight_tick import TODAY, Picking
from tests.unit.scene.fixtures import at


class Recorder:
    def __init__(self) -> None:
        self.events: list[ObservationEvent] = []

    def record(self, event: ObservationEvent) -> None:
        self.events.append(event)


def worker(tmp_path, *, broken: bool = False, recorder: Recorder | None = None) -> ForesightWorker:  # type: ignore[no-untyped-def]
    picking = Picking()
    track = TickTrack(TickWatermarkStore(tmp_path / "foresight"), slot=timedelta(minutes=15), tolerance_slots=2)
    tick = ForesightTick(picking, zone=ZoneInfo("Asia/Shanghai"), clock=lambda: at(TODAY, 10, 15), track=track)
    if broken:  # 那一拍抛了（选词那一步的存储读不了）

        async def unreadable(*, until: object) -> None:
            raise ForesightError("judgement store cannot be read")

        picking.prepare = unreadable  # type: ignore[method-assign,assignment]
    # 时钟停在 10:15，正好是一个槽边界：起来这一拍就跑，下一拍等 10:30
    return ForesightWorker(
        (SlotBranch("session", tick=tick),),
        interval_seconds=900.0,
        shutdown_timeout_seconds=5.0,
        zone=ZoneInfo("Asia/Shanghai"),
        observer=recorder,
        clock=lambda: at(TODAY, 10, 15),
    )


def test_the_loop_runs_a_tick_then_waits_and_stops(tmp_path) -> None:
    recorder = Recorder()
    run = worker(tmp_path, recorder=recorder)

    async def scenario() -> None:
        await run.start()
        await asyncio.sleep(0.05)
        assert run.running and run.last_error is None
        with pytest.raises(RuntimeError):
            await run.run_once()
        await run.stop()
        assert not run.running

    asyncio.run(scenario())
    loops = [event for event in recorder.events if event.operation == "tick_loop"]
    assert loops and loops[0].status is ObservationStatus.SUCCESS and loops[0].attributes["skipped"] == ""
    assert asyncio.run(run.run_once())["session"].skipped is None  # 手动再跑一拍


def test_a_failing_tick_is_recorded_and_the_loop_survives(tmp_path) -> None:
    recorder = Recorder()
    run = worker(tmp_path, broken=True, recorder=recorder)

    async def scenario() -> None:
        await run.start()
        await asyncio.sleep(0.05)
        assert run.running and run.last_error is not None
        await run.stop()

    asyncio.run(scenario())
    assert [event.status for event in recorder.events if event.operation == "tick_loop"] == [ObservationStatus.FAILURE]
    with pytest.raises(ValueError):
        ForesightWorker(run.branches, interval_seconds=0.0, shutdown_timeout_seconds=1.0, zone=ZoneInfo("Asia/Shanghai"))
    assert timedelta(seconds=run.interval_seconds) == timedelta(minutes=15)


def test_ticks_start_on_slot_boundaries_and_skip_the_ones_already_passed(tmp_path) -> None:
    """E12：拍点是当地零点起每一槽的边界；一拍拖过了几个边界，下一拍从此刻之后的边界接着走（不补跑）。"""

    run = worker(tmp_path)
    assert run.next_boundary(at(TODAY, 10, 16), inclusive=True) == at(TODAY, 10, 30)
    assert run.next_boundary(at(TODAY, 10, 30), inclusive=True) == at(TODAY, 10, 30)
    assert run.next_boundary(at(TODAY, 10, 30), inclusive=False) == at(TODAY, 10, 45)
    assert run.next_boundary(at(TODAY, 23, 50), inclusive=True) == at(TODAY + timedelta(days=1), 0, 0)
