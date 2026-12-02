"""第二步丙二阶段 C 补的几条（撤回即失败时没有测试变红的那几处）：一支的归约循环抛了不挡另一支（裁定 121 起两支各一个循环，
原来"两支共用一个预测 worker"那条改成这样；预测根租约那条随租约删掉）、模型队列一支抛了不挡另一支、一支退避不拖另一支，
物理一支同一个行为同一刻只放一条请求（S5 的物理那一面）。

循环与队列用替身（只认 ``run_once`` / ``drain``、``wait_seconds``）；经真实组合根的"两支互不连累"在 ``test_unwatched_rounds.py``。
"""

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
    """归约替身：记下跑了几次；``broken`` 时每次都抛。"""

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
        asyncio.run(loop.run_once())  # 一支抛了只记在它自己身上，不往外抛
    healthy = "physical" if broken == "session" else "session"
    errors = {loop.lane: loop.last_error for loop in loops}
    assert errors[healthy] is None and isinstance(errors[broken], RuntimeError)
    assert runners["session"].runs == runners["physical"].runs == 1


class _Queue:
    """模型队列替身：``broken`` 时每趟都抛；``wait`` 是它说的下一次最早隔多久再看。"""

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
    """物理一支整体退避（下一次 600 秒后再看）：会话一支照它自己的间隔（30 秒）再看。"""

    worker = ModelQueueWorker(
        (_Queue("session", wait=30.0), _Queue("physical", wait=600.0)),  # type: ignore[arg-type]
        shutdown_timeout_seconds=1.0,
    )
    assert worker.wait_seconds() == 30.0


# ── 出口两支：可取清单与取走记录都按请求所属那一支存 ─────────────────────────────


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
