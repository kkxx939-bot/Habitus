"""一支的归约循环（裁定 121）：每支一个常驻循环，每一轮固定三步——

1. 量空当（只有会话一支）：把系统没在跑的那一段写成「未观测」（``runtime.session_lane.UnwatchedGauge``，这里只认 ``GapGauge``
   这个只收普通值的口）；
2. 归约 ``run_once``；
3. 看一眼换代（只有装了换代的那一支，``GenerationRunner.attempt``）。

③ 只看 ① 有没有抛：② 抛了错、sweep 锁被占、归约报了 ``bugs`` 都照样看——"换代读序列时空白已经在树上"由换代触发的条件
（没有开头早于今天、还没归约的空判断）保证，先后只是让空白当轮落树、换代当轮就做。三步各自接住自己的错，一轮结束时统一定
``last_error``：① 的错 > ② 的错 > 归约报的 bugs；①、② 都没出错才清掉上一次的错。③ 的错记在换代那一眼自己身上。

等下一轮分小段等（每段不超过 ``wait_slice_seconds``）：墙上的钟到点、或单调钟满一个间隔，哪个先到就结束等待——Mac 合盖时
单调钟不走，醒来以后不把剩下的等完；墙上的钟被往回拨时也不多等。``wake()`` 与停机立刻打断等待。

模型队列就近重试里的归约（``runtime.behavior._reduce``）只调 ② 那个 runner，不量空当、不看换代。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, datetime
from typing import Protocol

from habitus.behavior.reduction import BehaviorReductionBusyError, BehaviorReductionRunner
from habitus.config import HabitusConfig
from habitus.foundation.observability import ObservationStatus, Observer, SpanController
from habitus.runtime.behavior import BehaviorBranches, LaneObserver
from habitus.runtime.generation_runner import GenerationRunner
from habitus.runtime.pipeline import ScenePipeline
from habitus.runtime.resident import ResidentWorker

#: 等下一轮时最多一次等这么久就照两个钟重看一次。
WAIT_SLICE_SECONDS = 30.0


class GapGauge(Protocol):
    """量空当的口：收这个进程上一轮跑完的时刻（刚起来是 None），没有返回值，没成就抛。同步的文件读写，循环放线程里调。"""

    def measure(self, finished: datetime | None) -> None: ...


class BehaviorLoop(ResidentWorker):
    """一支的归约循环。正确性在各步里，这里只管先后、报错与节奏。"""

    _task_name = "habitus-behavior-reduction"
    _observation_category = "behavior"

    def __init__(
        self,
        runner: BehaviorReductionRunner,
        *,
        lane: str,
        gauge: GapGauge | None,
        generation: GenerationRunner | None,
        interval_seconds: float,
        shutdown_timeout_seconds: float,
        clock: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        wait_slice_seconds: float = WAIT_SLICE_SECONDS,
        observer: Observer | None = None,
        span_controller: SpanController | None = None,
    ) -> None:
        super().__init__(shutdown_timeout_seconds=shutdown_timeout_seconds, observer=observer)
        if not lane:
            raise ValueError("a behavior loop needs its lane")
        if interval_seconds <= 0 or wait_slice_seconds <= 0:
            raise ValueError("a behavior loop needs a positive interval and wait slice")
        self.runner = runner
        self.lane = lane
        self.gauge = gauge
        self.generation = generation
        self.interval_seconds = float(interval_seconds)
        self.wait_slice_seconds = float(wait_slice_seconds)
        self.span_controller = span_controller
        self._clock = clock if clock is not None else _utc_now
        self._monotonic = monotonic
        #: 这个进程上一轮跑完的时刻（三步都做完的那一刻）；刚起来是 None。
        self._finished: datetime | None = None

    async def run_once(self) -> None:
        """跑完一轮三步（常驻循环与测试同一个入口）；各步的错收齐以后定 ``last_error``，不往外抛。取消原样抛。"""

        gauge_error = await self._measure()
        reduce_error, bugs = await self._reduce()
        if self.generation is not None and gauge_error is None:
            await self.generation.attempt()
        if gauge_error is None and reduce_error is None:
            self._finished = self._clock()
            self._succeeded()
        self.last_error = gauge_error or reduce_error or (RuntimeError("; ".join(bugs)[:1_000]) if bugs else None)

    async def _measure(self) -> BaseException | None:
        if self.gauge is None:
            return None
        started = time.monotonic()
        try:
            await asyncio.to_thread(self.gauge.measure, self._finished)
        except Exception as exc:  # noqa: BLE001 - 量空当没成：这一轮照常归约、不看换代，错进 last_error
            self._observe(
                "unwatched_gauge", ObservationStatus.FAILURE, {"error_type": type(exc).__name__}, started=started
            )
            return exc
        return None

    async def _reduce(self) -> tuple[BaseException | None, tuple[str, ...]]:
        started = time.monotonic()
        try:
            # 一轮 sweep 一条 trace：成链、封口、定类型（含模型调用）、发布都挂在下面。
            with _span(self.span_controller, "reduction_sweep"):
                report = await self.runner.run_once()
        except BehaviorReductionBusyError:
            # sweep 锁被另一持有者占用：多实例场景的正常让路，跳过这一轮的归约即可。
            self._observe("reduction_sweep", ObservationStatus.SUCCESS, {"skipped": "lock_busy"})
            return None, ()
        except Exception as exc:  # noqa: BLE001 - 常驻循环必须活过基础设施抖动
            self._observe(
                "reduction_sweep", ObservationStatus.FAILURE, {"error_type": type(exc).__name__}, started=started
            )
            return exc, ()
        # 归约拦住了我们自己的 bug（这批链已换成「错误」、那天照常定稿）：挂到健康面（裁定 94）
        return None, tuple(report.bugs)

    async def _run_loop(self) -> None:
        while not self._stop_requested.is_set():
            await self.run_once()
            await self._rest()

    async def _rest(self) -> None:
        """等下一轮：墙上的钟到点、或单调钟满一个间隔，哪个先到算哪个；``wake()`` 与停机立刻结束。"""

        wall, steady = self._clock(), self._monotonic()
        while not self._stop_requested.is_set():
            remaining = min(
                self.interval_seconds - (self._clock() - wall).total_seconds(),
                self.interval_seconds - (self._monotonic() - steady),
            )
            if remaining <= 0:
                return
            await self._wait(min(remaining, self.wait_slice_seconds))
            if self._wake_event.is_set():
                return


def build_behavior_loops(
    config: HabitusConfig,
    behavior: BehaviorBranches | None,
    pipelines: tuple[ScenePipeline, ...],
    *,
    gauge: GapGauge | None,
    observer: Observer | None = None,
    span_controller: SpanController | None = None,
) -> tuple[BehaviorLoop, ...]:
    """各支的归约循环（会话在前）：会话一支带量空当 ``gauge``（组合根造好交进来），物理一支不带（在没在看是上游的事，
    裁定 43）；装了换代的那一支带它的换代那一眼（语义树没开就都不带）。行为侧没开是空的。"""

    if behavior is None:
        return ()
    settings = config.behavior
    loops = []
    for branch in behavior:
        lane = branch.lane
        lane_observer = None if observer is None else LaneObserver(observer, lane)
        pipeline = next((item for item in pipelines if item.behavior is branch), None)
        loops.append(
            BehaviorLoop(
                branch.reduction_runner,
                lane=lane.value,
                gauge=gauge if branch is behavior.session else None,
                generation=None if pipeline is None else pipeline.generation,
                interval_seconds=settings.reduction_sweep_interval_seconds,
                shutdown_timeout_seconds=settings.worker_shutdown_timeout_seconds,
                observer=lane_observer,
                span_controller=span_controller,
            )
        )
    return tuple(loops)


def _span(controller: SpanController | None, operation: str) -> AbstractContextManager[object]:
    """归约那一步的根 span；未配置追踪时是空上下文。作业身份等属性由 runner 的事件带上同一个 span。"""

    if controller is None:
        return nullcontext()
    return controller.start_span("behavior", operation)


def _utc_now() -> datetime:
    return datetime.now(UTC)


__all__ = ["WAIT_SLICE_SECONDS", "BehaviorLoop", "GapGauge", "build_behavior_loops"]
