from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from habitus.runtime.generation_marks import GenerationMark
from habitus.runtime.health import _generation_state_checks
from tests.unit.runtime.test_generation import NOW, TODAY, wired
from tests.unit.runtime.test_generation_runner import worker_for

LONDON = ZoneInfo("Europe/London")


def names(worker) -> set[str]:  # type: ignore[no-untyped-def]
    return {item.name for item in _generation_state_checks(worker)}


def test_a_failure_is_no_longer_reported_once_todays_generation_has_its_mark(tmp_path) -> None:
    run = wired(tmp_path, [])

    def unreadable(*, cutoff):  # type: ignore[no-untyped-def]
        raise OSError("behaviour tree")

    run.series.read = unreadable  # type: ignore[method-assign]  # 读序列（必须成）没成
    worker = worker_for(run, tmp_path)
    failed = asyncio.run(worker.look())
    assert failed is not None and not failed.complete
    assert "generation" in names(worker) and worker.last_error is not None
    run.marks.write(GenerationMark(day=TODAY, finished_at=NOW))
    assert asyncio.run(worker.look()) is None
    assert "generation" not in names(worker) and worker.last_error is None


def test_a_local_date_before_the_latest_generation_waits_without_failing_and_is_reported(tmp_path) -> None:
    order: list[str] = []
    clock = [NOW]
    run = wired(tmp_path, order, clock=lambda: clock[0])
    worker = worker_for(run, tmp_path)
    worker._clock = lambda: clock[0]  # type: ignore[method-assign]
    assert asyncio.run(worker.look()).complete  # type: ignore[union-attr]
    order.clear()
    run.zone = LONDON
    yesterday = TODAY - timedelta(days=1)
    assert run.today() == yesterday
    for _ in range(3):
        assert asyncio.run(worker.look()) is None
        clock[0] += timedelta(minutes=5)
    assert order == [] and worker.retry_at is None and worker.last_result is not None and worker.last_result.complete
    check = {item.name: item for item in _generation_state_checks(worker)}["generation_rewound"]
    assert str(yesterday) in check.detail and str(TODAY) in check.detail and check.critical is False
    clock[0] = datetime.combine(TODAY, datetime.min.time(), tzinfo=LONDON) + timedelta(minutes=5)
    assert asyncio.run(worker.look()) is None and order == []
    assert "generation_rewound" not in names(worker)
