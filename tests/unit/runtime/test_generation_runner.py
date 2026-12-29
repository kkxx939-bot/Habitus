from __future__ import annotations

import asyncio
from datetime import timedelta

from habitus.foundation.observability import ObservationEvent
from habitus.foundation.tracing import SpanRecord
from habitus.infrastructure.observability import MetricRegistry
from habitus.runtime.generation_report import GenerationReports
from habitus.runtime.generation_result import DEGRADED, STEPS
from habitus.runtime.generation_runner import GenerationRunner
from habitus.runtime.generation_trace import GENERATION_SPAN, SpanSink
from tests.unit.runtime.test_generation import TODAY, StubRetry, wired


class Recorder:
    def __init__(self) -> None:
        self.events: list[ObservationEvent] = []

    def record(self, event: ObservationEvent) -> None:
        self.events.append(event)


class RecordingSink(SpanSink):
    def __init__(self) -> None:
        super().__init__()
        self.finished_spans: list[SpanRecord] = []

    def finished(self, record: SpanRecord, handle: object) -> None:
        super().finished(record, handle)
        self.finished_spans.append(record)


def worker_for(run, tmp_path, *, observer=None):  # type: ignore[no-untyped-def]
    root = tmp_path / "scene" / "generation"
    return GenerationRunner(
        run,
        reports=GenerationReports(root / "reports", artifact_root=tmp_path),
        spans=RecordingSink(),
        observer=observer,
    )


def test_a_day_done_by_one_look_is_not_done_again_and_leftovers_are_cleaned_once_per_process(tmp_path) -> None:
    order: list[str] = []
    run = wired(tmp_path, order)
    first, second = worker_for(run, tmp_path), worker_for(run, tmp_path)
    assert asyncio.run(first.look()) is not None and order.count("语义树") == 1
    assert asyncio.run(second.look()) is None and order.count("语义树") == 1
    assert asyncio.run(first.look()) is None
    retry = run.retry
    assert isinstance(retry, StubRetry) and retry.cleaned == 2
    asyncio.run(first.look())
    asyncio.run(second.look())
    assert retry.cleaned == 2


def test_a_stuck_day_is_reported_at_the_first_look_that_sees_it(tmp_path) -> None:
    order: list[str] = []
    yesterday = TODAY - timedelta(days=1)
    run = wired(tmp_path, order, closed_days=lambda: (yesterday - timedelta(days=2), yesterday))
    worker = worker_for(run, tmp_path)
    asyncio.run(worker.look())
    assert worker.stuck == yesterday - timedelta(days=1)
    asyncio.run(worker.look())
    assert worker.stuck == yesterday - timedelta(days=1)


def test_each_step_is_a_child_span_in_order_and_a_fallback_is_its_outcome_only(tmp_path) -> None:
    order: list[str] = []
    run = wired(tmp_path, order)

    def stale_calendar() -> None:
        raise OSError("holidays")

    run.refresh_calendar = stale_calendar
    registry = MetricRegistry()
    recorder = Recorder()

    class Both:
        def record(self, event: ObservationEvent) -> None:
            registry.record(event)
            recorder.record(event)

    worker = worker_for(run, tmp_path, observer=Both())
    result = asyncio.run(worker.look())
    assert result is not None and result.complete and worker.last_error is not None
    spans = worker.spans.finished_spans  # type: ignore[union-attr]
    (parent,) = [item for item in spans if item.name == GENERATION_SPAN]
    children = [item for item in spans if item.parent_id == parent.span_id]
    assert [item.name for item in children] == [f"generation.{step}" for step in STEPS]
    assert [item.started_at for item in children] == sorted(item.started_at for item in children)
    assert parent.attributes["outcome.calendar"] == DEGRADED
    assert not [key for key in parent.attributes if key.startswith("fallback")]
    report = worker.reports.read(TODAY)  # type: ignore[union-attr]
    assert report is not None and report["complete"] is True and "fallbacks" not in report
    assert report["steps"]["calendar"]["outcome"] == DEGRADED  # type: ignore[index]
    snapshot = registry.snapshot()
    assert not [key for key in snapshot.counters if key.startswith("generation_fallbacks")]
    assert snapshot.counters["generation_step_outcomes_total[step=calendar,outcome=degraded]"] == 1
    assert snapshot.counters["generation_runs_total[outcome=complete]"] == 1
    assert not [event for event in recorder.events if event.operation == "fallback"]
    assert any(key.startswith("generation_step_duration_seconds[step=scene]") for key in snapshot.duration_seconds)


def test_a_failed_must_step_is_retried_the_same_day_with_a_bounded_backoff_and_a_busy_lock_is_not(tmp_path) -> None:
    from habitus.runtime.health import _generation_state_checks
    from tests.unit.runtime.test_generation import NOW

    order: list[str] = []
    clock = [NOW]
    run = wired(tmp_path, order, clock=lambda: clock[0])
    stale = [True]
    read = run.series.read

    def series(*, cutoff):  # type: ignore[no-untyped-def]
        if stale[0]:
            raise OSError("behaviour tree")
        return read(cutoff=cutoff)

    run.series.read = series  # type: ignore[method-assign]  # 读序列（必须成）没成
    worker = worker_for(run, tmp_path)
    worker._clock = lambda: clock[0]  # type: ignore[method-assign]
    first = asyncio.run(worker.look())
    assert first is not None and first.failed == "series"
    assert worker.retry_at == NOW + timedelta(seconds=300)
    (check,) = [item for item in _generation_state_checks(worker) if item.name == "generation"]
    assert "next retry at" in check.detail
    order.clear()
    assert asyncio.run(worker.look()) is None and order == []
    clock[0] = NOW + timedelta(seconds=301)
    assert asyncio.run(worker.look()) is not None
    assert worker.retry_at == clock[0] + timedelta(seconds=600)
    stale[0] = False
    clock[0] += timedelta(seconds=601)
    done = asyncio.run(worker.look())
    assert done is not None and done.complete and worker.retry_at is None


def test_a_held_generation_does_not_back_off(tmp_path) -> None:
    from habitus.runtime.lease import LeaseBusyError

    order: list[str] = []
    run = wired(tmp_path, order)
    busy = [True]
    scene = run.scene.generate

    async def generate(**kwargs):  # type: ignore[no-untyped-def]  # 语义树写锁被另一进程拿着：还没准备好
        if busy[0]:
            raise LeaseBusyError("scene write lock held")
        return await scene(**kwargs)

    run.scene.generate = generate  # type: ignore[method-assign]
    worker = worker_for(run, tmp_path)
    held = asyncio.run(worker.look())
    assert held is not None and held.held == "scene" and worker.retry_at is None and worker.last_error is None
    busy[0] = False
    assert asyncio.run(worker.look()) is not None and run.marks.finished(TODAY) is True
