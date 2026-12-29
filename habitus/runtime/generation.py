"""换代：一天定稿之后，把"截至昨天的历史"算好（语义树、权重表、提醒表、关系卡片、习惯卡片）。"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextlib import AbstractAsyncContextManager, nullcontext
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from habitus.behavior.retry import RetryStage
from habitus.behavior.tree import BehaviorTree
from habitus.foundation.tracing import set_attributes, span
from habitus.runtime import generation_steps as steps
from habitus.runtime.generation_gate import LaneGate
from habitus.runtime.generation_marks import GenerationMarkError, GenerationMarks
from habitus.runtime.generation_result import (
    ACTIVE,
    ALREADY_DONE,
    CALENDAR,
    DEGRADED,
    DONE,
    FAILED,
    GATE,
    HABITS,
    HELD,
    LABELS,
    MARK,
    MODEL_UNREACHABLE,
    MUST,
    RELATION_CARDS,
    RETRY,
    REWOUND,
    SCENE,
    SERIES,
    SKIPPED,
    UNREACHABLE_ERRORS,
    WEIGHTS,
    Degrade,
    GenerationResult,
    MustFailed,
    NotReady,
    Readiness,
    Skip,
    StepOutcome,
    generation_attributes,
)
from habitus.runtime.generation_summary import flatten, reason_code
from habitus.runtime.generation_trace import GENERATION_SPAN, STEP_SPAN_PREFIX
from habitus.runtime.generation_vocabulary import Counted, VocabularyCounter
from habitus.runtime.generation_weights import LaneWeights
from habitus.runtime.habit_cards import HabitCards
from habitus.runtime.relation_cards import RelationCards
from habitus.runtime.scene_lock import SceneWriteLock
from habitus.runtime.scene_step import SceneStep, SceneStepReport
from habitus.scene.weights import WeightTable
from habitus.series import EventSeries
from habitus.series.reader import SeriesReader


class Generation:
    def __init__(
        self,
        *,
        behavior_tree: BehaviorTree,
        scene: SceneStep,
        zone: ZoneInfo,
        closed_days: Callable[[], Iterable[date]],
        vocabulary: VocabularyCounter,
        marks: GenerationMarks,
        clock: Callable[[], datetime] | None = None,
        refresh_calendar: Callable[[], object] | None = None,
        series: SeriesReader | None = None,
        retry: RetryStage | None = None,
        queue_owed: Callable[[], Mapping[str, int]] | None = None,
        scene_lock: SceneWriteLock | None = None,
        generating: Callable[[bool], None] | None = None,
        closed_at: Callable[[date], datetime | None] | None = None,
        unreduced_gaps: Callable[[date], int] | None = None,
        habits: HabitCards | None = None,
        weights: LaneWeights | None = None,
        relation_cards: RelationCards | None = None,
        gate: LaneGate | None = None,
        lane: str = "",
    ) -> None:
        _require_wired(behavior_tree, scene, series)
        self.behavior_tree = behavior_tree
        #: 这一代是哪一支的（span、报告、健康面读；两支各一个 ``Generation``）。
        self.lane = lane
        #: 常驻的序列读者：按天缓存行为树文档，跨代复用。
        self.series = series if series is not None else SeriesReader(behavior_tree, name="generation")
        self.scene = scene
        self.zone = zone
        self.closed_days = closed_days
        self.vocabulary = vocabulary  # 数在用的词、读在用状态（这一支）
        self.marks = marks
        self.retry = retry
        self.refresh_calendar = refresh_calendar
        #: 同一进程的模型队列各类此刻还欠着几项。没接是 None。
        self.queue_owed = queue_owed
        #: 语义树写锁（语义树一步整步持有）、换代开始 / 做完时立撤的标志（模型队列看它）；没接都是 None。
        self.scene_lock, self.generating = scene_lock, generating
        #: 某一天什么时候定的稿（归约的定稿日账：量"从昨天定稿到今天这一代写出"）；截止日之前还没归约的空判断条数（触发的
        #: 第四条与报告都读它）。
        self.closed_at, self.unreduced_gaps = closed_at, unreduced_gaps
        self.habits = habits  # 这一支的习惯卡片（只做记录）；没接是 None
        #: 这一支的权重表、关系卡片（只做记录）；没接是 None。
        self.weights, self.relation_cards = weights, relation_cards
        self.gate = gate  # 这一支的提醒表；没接是 None
        self.clock: Callable[[], datetime] = clock if clock is not None else lambda: datetime.now(UTC)

    def today(self) -> date:
        """主体所在地的"今天"（``zone``）。按进程默认时区算会差一天，每个数字看起来都还是对的。"""

        return self.clock().astimezone(self.zone).date()

    def ready(self) -> Readiness:
        """现在能不能做今天这一代（见模块文档串的触发条件）。"""

        today = self.today()
        try:
            if self.marks.exists(today):
                return Readiness(None, ALREADY_DONE)
        except GenerationMarkError:
            pass  # 今天的标记坏了：不当已做（重做时整份重写），健康面另报读不了
        readiness = self._sealed(today)
        if readiness.day is not None and self.unreduced_gaps is not None:
            held = self.unreduced_gaps(today)
            if held:
                # 昨天及以前还有空判断没落树：读序列会漏掉它
                return Readiness(None, f"还有 {held} 条开头早于今天的空判断没归约")
        return readiness

    def sealed_day(self) -> date | None:
        """已封口的日子的活现在可以做了的那一天（今天）：日期没有回退、连续定稿到昨天；否则 None。"""

        return self._sealed(self.today()).day

    def _sealed(self, today: date) -> Readiness:
        try:
            latest = max(self.marks.days(), default=None)
        except GenerationMarkError:
            latest = None  # 标记目录读不了：健康面另报
        if latest is not None and today < latest:
            return Readiness(None, f"{REWOUND}（今天 {today}，最晚 {latest}）", rewound=(today, latest))
        yesterday = today - timedelta(days=1)
        # 只看昨天及以前的定稿日：今天不会定稿，也不能拿它顶昨天
        closed = frozenset(day for day in self.closed_days() if day <= yesterday)
        if not closed:
            return Readiness(None, "一天都还没定稿到昨天")
        # 从最早的定稿日往后找第一个还没定稿的日子；它之后还有已定稿的，就是定稿日不连续（卡在它）
        day = min(closed)
        while day in closed:
            day += timedelta(days=1)
        stuck = day if day < yesterday and any(item > day for item in closed) else None
        if day <= yesterday:
            return Readiness(None, f"{day} 还没定稿", stuck)
        return Readiness(today, "")

    def clean_leftovers(self) -> int:
        """进程起来后第一眼调：上一次中途被杀剩下的重试项撤回、删掉。"""

        return 0 if self.retry is None else self.retry.clean_leftovers()

    async def run(self, day: date) -> GenerationResult:
        """做第 ``day`` 代（``day`` 是今天，序列截止到它、含昨天）。必须成的那一步没成时结果的 ``failed`` 是它。"""

        result = GenerationResult(day, self.clock())
        if self.queue_owed is not None:
            result.queue_owed = dict(self.queue_owed())
        if self.generating is not None:
            self.generating(True)
        try:
            with span(GENERATION_SPAN, {"day": day.isoformat(), "lane": self.lane}) as attributes:
                try:
                    await self._run(result)
                except MustFailed:
                    pass  # 必须成的那一步没成、或还没准备好：这一代到此为止

                set_attributes(attributes, generation_attributes(result))
        finally:
            if self.generating is not None:
                self.generating(False)
        return result

    async def _run(self, result: GenerationResult) -> None:
        day = result.day
        await self._step(result, CALENDAR, lambda report: steps.calendar_step(self, report))
        await self._step(result, RETRY, lambda report: steps.retry_step(self, report, day))
        holder: list[EventSeries] = []
        await self._step(result, SERIES, lambda report: steps.series_step(self, report, day, result, holder))
        series = holder[0]
        # 数词表在"没东西可算"之前：序列里一条记录都没有，候选照样按日子退出、删掉（从没被选中过的从写出它那天算）
        words: list[Counted] = []
        await self._step(result, ACTIVE, lambda report: steps.active_step(self, report, series, day, result, words))
        scene: list[SceneStepReport] = []
        if result.nothing is None:
            await self._step(result, SCENE, lambda report: steps.scene_step(self, report, series, words, result, scene))
            tables: list[WeightTable] = []
            await self._step(
                result, WEIGHTS, lambda report: steps.weights_step(self, report, series, scene, result, tables)
            )
            await self._step(result, GATE, lambda report: steps.gate_step(self, report, series, scene, result))
            await self._step(result, RELATION_CARDS, lambda report: steps.relation_cards_step(self, report, tables))
        await self._step(result, HABITS, lambda report: steps.habits_step(self, report, series, scene))
        await self._step(result, MARK, lambda report: steps.mark_step(self, report, result))

    async def _step(
        self, result: GenerationResult, name: str, body: Callable[[dict[str, object]], Awaitable[None]]
    ) -> None:
        report: dict[str, object] = {}
        started_at, started = self.clock(), time.monotonic()
        outcome, reason = DONE, None
        with span(f"{STEP_SPAN_PREFIX}{name}", {"day": result.day.isoformat()}) as attributes:
            try:
                await body(report)
            except Skip as skip:
                outcome, reason = SKIPPED, skip.reason
            except NotReady as held:
                outcome, reason = HELD, held.reason
            except Degrade as degrade:
                outcome, reason = (FAILED if name in MUST else DEGRADED), degrade.reason
            except UNREACHABLE_ERRORS as exc:
                outcome, reason = (FAILED if name in MUST else DEGRADED), f"{MODEL_UNREACHABLE}: {exc}"
            except Exception as exc:  # noqa: BLE001 - 一步抛了：必须成的这一代不成，尽力的报出、走退路、接着做
                outcome, reason = (FAILED if name in MUST else DEGRADED), f"{LABELS[name]}出错: {type(exc).__name__}"
            set_attributes(attributes, {"outcome": outcome, "reason": reason_code(reason), **flatten(report)})
        result.steps.append(
            StepOutcome(name, outcome, reason, started_at, self.clock(), max(0.0, time.monotonic() - started), report)
        )
        if outcome == HELD:
            result.held, result.held_reason = name, reason
            raise MustFailed
        if outcome == FAILED:
            result.failed, result.reason = name, reason
            raise MustFailed

    def scene_writes(self) -> AbstractAsyncContextManager[object]:
        """语义树一步持语义树写锁（没接就不持）。"""

        return self.scene_lock.held() if self.scene_lock is not None else nullcontext()


def _require_wired(behavior_tree: BehaviorTree, scene: SceneStep, series: SeriesReader | None) -> None:
    if scene.behavior_tree is not behavior_tree:
        raise ValueError("the scene run must read the same behaviour tree")
    if series is not None and series.tree is not behavior_tree:
        raise ValueError("the series reader must read the same behaviour tree")


__all__ = ["Generation"]
