from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.runtime.behavior_loop import BehaviorLoop
from habitus.runtime.model_queue_worker import DrainFailed, ModelQueueWorker
from tests.unit.physical_downstream.site import MEDICINE


@dataclass
class _Report:
    bugs: tuple[str, ...] = ()


class _Runner:
    def __init__(self, lane: str, *, broken: bool = False) -> None:
        self.lane = lane
        self.broken = broken
        self.runs = 0

    async def run_once(self) -> _Report:
        self.runs += 1
        if self.broken:
            raise RuntimeError(f"{self.lane} reduction broke")
        return _Report()


@pytest.mark.parametrize("broken", ["session", "physical"])
def test_a_branch_whose_loop_raises_does_not_stop_the_other_branch(broken: str) -> None:
    runners = {lane: _Runner(lane, broken=lane == broken) for lane in ("session", "physical")}
    loops = [
        BehaviorLoop(
            runners[lane],  # type: ignore[arg-type]
            lane=lane,
            gauge=None,
            generation=None,
            interval_seconds=300.0,
            shutdown_timeout_seconds=1.0,
        )
        for lane in ("session", "physical")
    ]
    for loop in loops:
        asyncio.run(loop.run_once())
    healthy = "physical" if broken == "session" else "session"
    errors = {loop.lane: loop.last_error for loop in loops}
    assert errors[healthy] is None and isinstance(errors[broken], RuntimeError)
    assert runners["session"].runs == runners["physical"].runs == 1


class _Queue:
    def __init__(self, lane: str, *, broken: bool = False, wait: float = 30.0) -> None:
        self.lane = lane
        self.broken = broken
        self.wait = wait
        self.drains = 0

    async def drain(self, *, stop: Any = None) -> Any:
        self.drains += 1
        if self.broken:
            raise RuntimeError(f"{self.lane} queue broke")
        return f"{self.lane} drained"

    def wait_seconds(self) -> float:
        return self.wait


@pytest.mark.parametrize("broken", ["session", "physical"])
def test_a_branch_whose_queue_raises_does_not_stop_the_other_branchs_queue(broken: str) -> None:
    queues = {lane: _Queue(lane, broken=lane == broken) for lane in ("session", "physical")}
    worker = ModelQueueWorker(
        (queues["session"], queues["physical"]),  # type: ignore[arg-type]
        shutdown_timeout_seconds=1.0,
    )
    with pytest.raises(DrainFailed) as caught:
        asyncio.run(worker.drain())
    healthy = "physical" if broken == "session" else "session"
    assert set(caught.value.failures) == {broken}
    assert caught.value.reports == {healthy: f"{healthy} drained"}
    assert queues["session"].drains == queues["physical"].drains == 1


def test_a_branch_backing_off_does_not_make_the_queue_worker_wait_for_the_other_branch() -> None:
    worker = ModelQueueWorker(
        (_Queue("session", wait=30.0), _Queue("physical", wait=600.0)),  # type: ignore[arg-type]
        shutdown_timeout_seconds=1.0,
    )
    assert worker.wait_seconds() == 30.0


def test_a_physical_request_is_kept_and_claimed_in_the_physical_outlet(tmp_path: Path) -> None:
    from habitus.runtime.foresight_outlet import OpenRequest, ReminderOutlet
    from habitus.runtime.foresight_outlet_store import OutletStore
    from habitus.runtime.foresight_said import SaidLog
    from tests.unit.runtime.test_foresight_outlet import ASKED, FORMED, TEXT

    run = ReminderOutlet(
        {lane: OutletStore(tmp_path / lane / "outlet") for lane in ("session", "physical")},
        lease=timedelta(minutes=30),
        claim_limit=3,
        said={lane: SaidLog(tmp_path / lane, lane=lane) for lane in ("session", "physical")},
        clock=lambda: ASKED + timedelta(minutes=1),
    )
    row = OpenRequest("pill", MEDICINE, TEXT, FORMED + timedelta(hours=4), FORMED, 1, FORMED.date(), "physical")
    run.publish("physical", [row], now=ASKED)
    assert [got.request_id for got in run.claim("claude-code", "claude-s1", ASKED + timedelta(minutes=1), 3)] == ["pill"]
    assert (tmp_path / "physical" / "outlet" / "claims" / "pill.json").is_file()
    assert not (tmp_path / "session" / "outlet" / "claims").exists()
    assert run.store.of("session").read_open() == ()
