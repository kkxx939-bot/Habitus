"""换代的那一眼（实时化方案第 3、9、10 节；不是常驻 worker，裁定 121 起由各支的归约循环每一轮调）：完成标记在就
同一天只做一次、进程起来第一眼撤回剩下的重试项、看到定稿日不连续就报卡住的那一天、每代一份报告、各步子 span 按先后挂在
``generation.run`` 下、指标有每步耗时；走了退路的那一步只记结局 ``degraded``，不再另记"退路几次"（裁定 122）。"""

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
    """交 span 的那一处，另外记下结束了的每个 span（不落盘，测试自己看父子与先后）。"""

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
    """E10（裁定 121 起没有预测根租约，"同一天只换一次"由完成标记加 HTTP 服务的实例锁保证）：先后两眼（同一个进程、或前一个
    进程做完以后另一个进程起来）同一天只做一次；每个进程起来第一眼撤回剩下的重试项，只撤一次。"""

    order: list[str] = []
    run = wired(tmp_path, order)
    first, second = worker_for(run, tmp_path), worker_for(run, tmp_path)
    assert asyncio.run(first.look()) is not None and order.count("语义树") == 1
    assert asyncio.run(second.look()) is None and order.count("语义树") == 1  # 完成标记在：不再做
    assert asyncio.run(first.look()) is None
    retry = run.retry
    assert isinstance(retry, StubRetry) and retry.cleaned == 2  # 两个进程各撤一次
    asyncio.run(first.look())
    asyncio.run(second.look())
    assert retry.cleaned == 2


def test_a_stuck_day_is_reported_at_the_first_look_that_sees_it(tmp_path) -> None:
    """裁定 122：看到就报（不数连着几眼），一直不连续就一直报。"""

    order: list[str] = []
    yesterday = TODAY - timedelta(days=1)
    run = wired(tmp_path, order, closed_days=lambda: (yesterday - timedelta(days=2), yesterday))
    worker = worker_for(run, tmp_path)
    asyncio.run(worker.look())
    assert worker.stuck == yesterday - timedelta(days=1)
    asyncio.run(worker.look())
    assert worker.stuck == yesterday - timedelta(days=1)


def test_each_step_is_a_child_span_in_order_and_a_fallback_is_its_outcome_only(tmp_path) -> None:
    """E17 / 观测验收：每步一个子 span、按先后挂在 ``generation.run`` 下；每代一份报告；指标有每步耗时。走了退路的那一步在
    span、报告、指标里都是结局 ``degraded``，没有"退路几次"（裁定 122）。"""

    order: list[str] = []
    run = wired(tmp_path, order)

    def stale_calendar() -> None:
        raise OSError("holidays")

    run.refresh_calendar = stale_calendar  # 放假数据重读失败：照用上一次的（一个退路）
    registry = MetricRegistry()
    recorder = Recorder()

    class Both:
        def record(self, event: ObservationEvent) -> None:
            registry.record(event)
            recorder.record(event)

    worker = worker_for(run, tmp_path, observer=Both())
    result = asyncio.run(worker.look())
    assert result is not None and result.complete and worker.last_error is not None  # 退路照样报到健康面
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
    """F3（用户 11-10 失败重试第 2 条）：必须成的那一步没成，同一天按退避一直重试（5 分钟起、逐次加倍、封顶 1 小时、不放弃），
    不再每一眼从头重做整代；健康面报出下一次重试的时刻。锁被占（还没准备好）不算失败、不退避。写成了清零。"""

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
    assert asyncio.run(worker.look()) is None and order == []  # 还没到点：这一眼不做
    clock[0] = NOW + timedelta(seconds=301)
    assert asyncio.run(worker.look()) is not None
    assert worker.retry_at == clock[0] + timedelta(seconds=600)  # 逐次加倍
    stale[0] = False
    clock[0] += timedelta(seconds=601)
    done = asyncio.run(worker.look())
    assert done is not None and done.complete and worker.retry_at is None


def test_a_held_generation_does_not_back_off(tmp_path) -> None:
    from habitus.runtime.generation_lease import LeaseBusyError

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
    assert asyncio.run(worker.look()) is not None and run.marks.finished(TODAY) is True  # 下一眼从头做、写成
