from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from habitus.behavior.kinds.ids import Lane
from habitus.behavior.reduction import BehaviorReductionBusyError, BehaviorReductionReport
from habitus.behavior.retry import (
    Attempt,
    Reduction,
    RetryBacklogStore,
    RetryBranch,
    RetryCause,
    RetryItem,
    RetryKind,
    RetryStage,
    retry_id,
)
from habitus.model_client import ModelQuotaError, ModelTransportError, ModelUnreachable
from habitus.runtime.behavior import _reduce, retry_stage_of
from habitus.runtime.generation_result import (
    DONE,
    RETRY,
)
from tests.unit.runtime.test_generation import TODAY, generate, wired


def _branch(run_once, **extra):  # type: ignore[no-untyped-def]
    return SimpleNamespace(lane=Lane.SESSION, reduction_runner=SimpleNamespace(run_once=run_once), **extra)


def reporting(unavailable: int):  # type: ignore[no-untyped-def]
    async def run_once() -> BehaviorReductionReport:
        return BehaviorReductionReport(0, 0, 0, 0, (), unavailable=unavailable)

    return run_once


def raising(exc: BaseException):  # type: ignore[no-untyped-def]
    async def run_once() -> BehaviorReductionReport:
        raise exc

    return run_once


def test_the_retry_reduction_is_done_busy_unreachable_or_raises_a_bug() -> None:
    assert asyncio.run(_reduce(_branch(reporting(0)))()) is Reduction.DONE  # type: ignore[arg-type]
    assert asyncio.run(_reduce(_branch(reporting(2)))()) is Reduction.UNREACHABLE  # type: ignore[arg-type]
    busy = raising(BehaviorReductionBusyError("sweep lock held"))
    assert asyncio.run(_reduce(_branch(busy))()) is Reduction.BUSY  # type: ignore[arg-type]
    for down in (ModelUnreachable("down"), ModelQuotaError("quota"), ModelTransportError("read timed out")):
        assert asyncio.run(_reduce(_branch(raising(down)))()) is Reduction.UNREACHABLE  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        asyncio.run(_reduce(_branch(raising(KeyError("verdicts"))))())  # type: ignore[arg-type]


def test_the_retry_stage_of_the_runtime_wires_each_branch_to_its_own_three_way_reduction(tmp_path: Path) -> None:
    branch = _branch(
        raising(BehaviorReductionBusyError("sweep lock held")),
        retry_backlog=RetryBacklogStore(tmp_path, max_items=10),
        fusion=object(),
    )
    branch.reduction_runner.failed_chains = object()
    stage = retry_stage_of([branch])  # type: ignore[list-item]
    assert stage is not None
    (wired_branch,) = stage.branches
    assert asyncio.run(wired_branch.reduce()) is Reduction.BUSY


class _Chains:
    async def attempt(self, item: RetryItem) -> Attempt:
        return Attempt.RESTORED

    def recovered(self, item: RetryItem) -> bool:
        return False

    def abandon(self, item: RetryItem) -> None:
        pass


def _stage_with_one_chain(tmp_path: Path, run_once) -> RetryStage:  # type: ignore[no-untyped-def]
    backlog = RetryBacklogStore(tmp_path / "backlog", max_items=10)
    yesterday = TODAY - timedelta(days=1)
    backlog.put(
        RetryItem(
            retry_id(RetryKind.CHAIN, "链一"),
            RetryKind.CHAIN,
            RetryCause.UNAVAILABLE,
            yesterday,
            datetime(2026, 8, 17, 12, 0, tzinfo=UTC),
            {"records": [{"name": "链一"}]},
        )
    )
    return RetryStage([RetryBranch("session", backlog, {RetryKind.CHAIN: _Chains()}, _reduce(_branch(run_once)))])  # type: ignore[arg-type]


def test_a_busy_retry_reduction_keeps_the_branch_waiting_and_the_item_in_the_backlog(tmp_path: Path) -> None:
    stage = _stage_with_one_chain(tmp_path, raising(BehaviorReductionBusyError("sweep lock held")))
    report = asyncio.run(stage.run_once(through=TODAY))
    assert report.waiting == ("session",) and not report.ready and not report.unreachable
    assert stage.branches[0].backlog.count() == 1


@pytest.mark.parametrize(
    ("run_once", "unreachable"),
    [(reporting(1), True), (raising(ModelUnreachable("down")), True), (raising(KeyError("verdicts")), False)],
    ids=["reported-unavailable", "model-unreachable", "bug"],
)
def test_an_unreachable_retry_reduction_keeps_the_item_and_a_bug_is_raised(
    tmp_path: Path,
    run_once,  # type: ignore[no-untyped-def]
    unreachable: bool,
) -> None:
    stage = _stage_with_one_chain(tmp_path, run_once)
    if unreachable:
        report = asyncio.run(stage.run_once(through=TODAY))
        assert report.unreachable and report.reduction_unreachable and report.unavailable == 1
    else:
        with pytest.raises(KeyError):
            asyncio.run(stage.run_once(through=TODAY))
    assert stage.branches[0].backlog.count() == 1


def test_the_generations_retry_closing_runs_no_reduction(tmp_path: Path) -> None:
    order: list[str] = []
    run = wired(tmp_path, order)
    stage = _stage_with_one_chain(tmp_path, raising(AssertionError("the closing must not run a reduction")))
    run.retry = stage  # type: ignore[assignment]
    result = generate(run)
    assert result.complete and result.held is None and run.marks.finished(TODAY) is True
    retry = result.step(RETRY)
    assert retry is not None and retry.outcome == DONE and retry.report["retry"]["unavailable"] == 1  # type: ignore[index]
    assert stage.branches[0].backlog.count() == 0


def test_a_written_retry_still_to_be_reduced_is_left_alone_without_degrading_the_generation(tmp_path: Path) -> None:
    order: list[str] = []
    run = wired(tmp_path, order)

    async def run_once() -> BehaviorReductionReport:
        raise BehaviorReductionBusyError("sweep lock held")

    stage = _stage_with_one_chain(tmp_path, run_once)
    run.retry = stage  # type: ignore[assignment]
    assert not asyncio.run(stage.run_once(through=TODAY)).ready
    result = generate(run)
    assert result.complete and result.held is None and run.marks.finished(TODAY) is True
    retry = result.step(RETRY)
    assert retry is not None and retry.outcome == DONE and retry.reason is None
    assert stage.branches[0].backlog.count() == 1 and stage.branches[0].backlog.through() is None
