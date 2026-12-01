"""模型队列各类活的欠账（``runtime.model_queue``）：每一类从盘上现读"还欠不欠"，给出这一轮能做的项，顺带把还欠几项记到
``ModelQueueState``。``DayWork`` 是不读序列的那一类（出错重试），``SceneWork`` 是语义树的一类（记下同步到的词表版本），
读序列、概念集从盘上现取。
"""

from __future__ import annotations

import asyncio
from datetime import date

from habitus.behavior.retry import RetryStage
from habitus.runtime.generation_marks import GenerationMarkError, GenerationMarks
from habitus.runtime.generation_summary import retry_summary
from habitus.runtime.model_queue_state import (
    DONE,
    RETRY,
    SYNC,
    UNFINISHED,
    UNREACHABLE,
    WAITING,
    Item,
    ModelQueueState,
    Round,
)
from habitus.runtime.scene_step import SceneStep
from habitus.series import EventSeries
from habitus.series.reader import SeriesReader


class DayWork:
    def __init__(self, *, state: ModelQueueState, retry: RetryStage | None) -> None:
        self.state = state
        self.retry = retry

    async def retries(self, current: Round) -> list[Item]:
        retry = self.retry
        if retry is None:
            self.state.record(RETRY, 0, current.now)
            return []
        due = await asyncio.to_thread(retry.due, through=current.today)
        self.state.record(RETRY, len(due), current.now, min((item.entered_at for item in due), default=None))
        if not due:
            return []

        async def run(detail: dict[str, object], signals: list[str]) -> str:
            report = await retry.run_once(through=current.today)
            detail.update(retry_summary(report))
            if report.unreachable:
                return UNREACHABLE  # 模型此刻用不了：项留在堆里、仍算欠着，下一轮再试（熔断开着时等试探）
            # 一项都没有定论（都被别处占着在试、或锁被占）不算进展：下一轮再来
            return DONE if report.ready and report.recovered + report.invalid + report.deterministic else WAITING

        return [Item(RETRY, None, run)]


class SceneWork:
    def __init__(
        self,
        *,
        state: ModelQueueState,
        scene: SceneStep,
        reader: SeriesReader,
        marks: GenerationMarks | None = None,
    ) -> None:
        self.state = state
        self.scene = scene
        #: 完成标记（"今天这一代做完了没有"；没接就不等）。
        self.marks = marks
        #: 队列自己的序列读者（按天缓存行为树文档；读者名与换代的不同，各记各的脏日水位）。
        self.reader = reader

    async def series(self, current: Round, through: date) -> EventSeries:
        """这一轮的序列（截止到 ``through``），读一次。"""

        if current.series is None:
            current.series = await asyncio.to_thread(self.reader.read, cutoff=through)
        return current.series

    def generated(self, current: Round) -> bool:
        """今天这一代做完了没有（没接完成标记就不等）。记同步到的版本在今天这一代完成之后才算欠着。"""

        if current.generated is None:
            current.generated = self._generated(current.today)
        return current.generated

    async def sync(self, current: Round, through: date, series: EventSeries) -> list[Item]:
        """记下同步到的词表版本（这一代之后在用状态的修订号还没记、却没有要写的概念时）。概念不在这里写：在用的词的行为概念
        由换代的同步词表生成，所以要等换代把这一版的概念写完（计划里没有要写的概念）才轮到它。"""

        syncing = self.scene.syncing
        plan = await syncing.plan(current.now)
        owed = not plan.write and syncing.owed(plan)
        self.state.record(SYNC, int(owed), current.now)
        if not owed:
            return []

        async def run(detail: dict[str, object], signals: list[str]) -> str:
            synced = await syncing.run(series, current.now, signals)
            detail.update({"version": synced.version, "concepts": len(synced.concepts)})
            return UNFINISHED if syncing.owed(await syncing.plan(current.now)) else DONE

        return [Item(SYNC, f"sync:{through.isoformat()}", run, through)]

    def _generated(self, day: date) -> bool:
        if self.marks is None:
            return True
        try:
            return self.marks.finished(day) is True
        except GenerationMarkError:
            return False


async def owed(daily: DayWork, sealed: SceneWork, category: str, current: Round) -> list[Item]:
    """这一类此刻欠着的、这一轮能做的项；顺带把"还欠几项"记到状态上。已封口的日子的活在还不能做时不看（队列的一轮里跳过）。"""

    through = current.sealed_day
    if category == RETRY:
        return await daily.retries(current)
    assert through is not None
    assert category == SYNC
    # 记同步到的版本是今天这一代完成之后的活：这一代还没做完就不看，原来的数留着
    if not sealed.generated(current):
        return []
    return await sealed.sync(current, through, await sealed.series(current, through))


__all__ = ["DayWork", "SceneWork", "owed"]
