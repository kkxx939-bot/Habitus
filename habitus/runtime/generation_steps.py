"""换代各步的做法（``runtime.generation`` 按先后调它们）：每步拿换代本身（``gen``）取它要的部件，把这一步的读数写进 ``report``；
这一代不做它抛 ``Skip``、没做成但不是异常抛 ``Degrade``，退路计数记进 ``result.fallbacks``。必须成与尽力而为由 ``Generation``
按 ``MUST`` 判，这里不判。"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from typing import TYPE_CHECKING

from habitus.runtime.generation_lease import LeaseBusyError
from habitus.runtime.generation_marks import GenerationMark
from habitus.runtime.generation_result import (
    FALLBACK_ACTIVE,
    FALLBACK_CALENDAR,
    FALLBACK_CROSSINGS,
    FALLBACK_HABITS,
    FALLBACK_RELATION_CARDS,
    FALLBACK_SCENE,
    FALLBACK_WEIGHTS,
    LOCK_BUSY,
    MODEL_UNREACHABLE,
    NO_EARLIER_TABLE,
    NO_MATERIALS,
    NO_RECORDS,
    NO_TABLE,
    UNREACHABLE_ERRORS,
    Degrade,
    GenerationResult,
    NotReady,
    Skip,
    retry_report,
)
from habitus.runtime.generation_summary import kept_errors, pending_by_branch, retry_summary, scene_summary
from habitus.runtime.generation_vocabulary import Counted
from habitus.runtime.habit_cards import HabitSync
from habitus.runtime.relation_cards import LeftoverCardDirectories, RelationSync
from habitus.runtime.scene_night import NightReport
from habitus.scene.habits import habit_numbers
from habitus.scene.weights import WeightTable
from habitus.series import EventSeries, GapKind

if TYPE_CHECKING:
    from habitus.runtime.generation import Generation

# ── 1–2：重读放假数据、重试收尾 ─────────────────────────────────────


async def calendar_step(gen: Generation, report: dict[str, object], result: GenerationResult) -> None:
    """重读放假数据。读不了的年份日历自己跳过；再有别的失败照用上一次读到的日历。"""

    if gen.refresh_calendar is None:
        raise Skip("没接放假数据")
    try:
        await asyncio.to_thread(gen.refresh_calendar)
    except Exception:
        result.fallbacks[FALLBACK_CALENDAR] += 1
        raise
    report["refreshed"] = True


async def retry_step(gen: Generation, report: dict[str, object], day: date) -> None:
    """重试收尾（through = 昨天，裁定 96 第 4 条、97 第 5 条）：不试——能重试的由模型队列就近试过了；这里只把"重试到哪一天"推到昨天，那一天
    及以前还在堆里的丢弃、写到一半的撤回、按类计数（``RetryStage.close``，不调模型、不跑归约）。"""

    if gen.retry is None:
        raise Skip("没接重试")
    through = day - timedelta(days=1)
    report["through"] = through.isoformat()
    report["pending"] = await asyncio.to_thread(pending_by_branch, gen.retry, through)
    closed = await asyncio.to_thread(gen.retry.close, through=through)
    report["retry"] = retry_summary(closed)


# ── 3：读序列 ───────────────────────────────────────────────────────────


async def series_step(
    gen: Generation, report: dict[str, object], day: date, result: GenerationResult, holder: list[EventSeries]
) -> None:
    """读序列，截止到今天（触发已保证连续定稿到昨天）。树上的编号落树之后不改（词表没有迁移），读的时候不用看词表。"""

    if gen.unreduced_gaps is not None:
        result.unreduced_gaps = await asyncio.to_thread(gen.unreduced_gaps, day)
        report["unreduced_gaps"] = result.unreduced_gaps
    # 全量扫行为树是同步 IO：下沉到线程，不卡归约循环与同一个事件循环上的在线请求
    series = await asyncio.to_thread(gen.series.read, cutoff=day)
    holder.append(series)
    result.series_cutoff = series.cutoff
    yesterday = day - timedelta(days=1)
    result.unwatched = [
        (gap.started_at, gap.ended_at)
        for gap in series.gaps
        if gap.kind is GapKind.UNOBSERVED and gap.started_at.date() == yesterday
    ]
    report.update(
        {
            "series_cutoff": series.cutoff.isoformat(),
            "records": len(series.records),
            "unwatched_spans": len(result.unwatched),
            "unwatched_minutes": round(sum((end - start).total_seconds() for start, end in result.unwatched) / 60, 1),
        }
    )
    if not series.records:
        # 只有观测空白、一条记录都没有（上游刚接入）：没有可量的东西，这一代照样算做完
        result.nothing = NO_RECORDS
        report["skipped"] = NO_RECORDS


# ── 4：数词表 ─────────────────────────────────────────────────────


async def active_step(
    gen: Generation, report: dict[str, object], series: EventSeries, day: date, result: GenerationResult,
    holder: list[Counted],
) -> None:  # fmt: skip
    """数词表（裁定 101）：按这一代的序列先退出、删掉久没被选中的，再转在用，词表状态落盘，在用的集合
    交给这一代的语义树。纯计数、不调模型。没做成走退路：语义树按盘上已有的在用状态（下一代重数补上）。"""

    try:
        counted = await asyncio.to_thread(gen.vocabulary.count, series, day)
    except BaseException:
        result.fallbacks[FALLBACK_ACTIVE] += 1
        raise
    holder.append(counted)
    result.vocabulary_version = counted.words.version
    result.active_words, result.waiting_words = len(counted.words.words), counted.waiting
    result.deleted_words, result.exited_words = counted.deleted, counted.exited
    result.candidate_words = counted.candidates
    report.update(
        {
            "vocabulary_version": counted.words.version,
            "active_words": len(counted.words.words),
            "added_words": counted.added,
            "waiting_words": counted.waiting,
            "deleted_words": counted.deleted,
            "exited_words": counted.exited,
            "candidate_words": counted.candidates,
        }
    )


# ── 5：语义树 ───────────────────────────────────────────────────────────


async def scene_step(
    gen: Generation,
    report: dict[str, object],
    series: EventSeries,
    counted: list[Counted],
    result: GenerationResult,
    holder: list[NightReport],
) -> None:
    """语义树那一步（``SceneNightlyRun.generate``，没有模型调用）尽力而为：同步词表没做成的走退路，材料照样交给习惯卡片。"""

    failures: list[tuple[str, BaseException]] = []
    # 这一代在用的词：数出来的那一份；数没做成就按盘上已有的在用状态
    words = counted[0].words if counted else await asyncio.to_thread(gen.scene.syncing.catalog.current)
    if not counted:
        result.vocabulary_version, result.active_words = words.version, len(words.words)
    try:
        # 整步持语义树写锁：模型队列的落盘等这一步做完，这里读到的语义树是一份停住的样子
        async with gen.scene_writes():
            night = await gen.scene.generate(series=series, words=words, now=gen.clock(), failures=failures)
    except LeaseBusyError as exc:
        raise NotReady(LOCK_BUSY) from exc  # 另一个进程的队列正写着、等了一个租期还没放：下一轮再看
    holder.append(night)
    report.update(scene_summary(night))
    if failures:
        result.fallbacks[FALLBACK_SCENE] += len(failures)
        report["failed_steps"] = [step for step, _exc in failures]
        raise Degrade(
            "; ".join(
                f"{step}: {MODEL_UNREACHABLE}"
                if isinstance(exc, UNREACHABLE_ERRORS)
                else f"{step}: {type(exc).__name__}"
                for step, exc in failures
            )
        )


# ── 6–8：算权重表、昨天的过线、关系卡片 ─────────────────────────────────


async def weights_step(
    gen: Generation,
    report: dict[str, object],
    series: EventSeries,
    scene: list[NightReport],
    result: GenerationResult,
    holder: list[WeightTable],
) -> None:
    """算权重表（尽力而为）：这一代的序列、语义树一步交出的概念集（上下级）、当地日历 → 截至昨天的表，整张写盘，同一份交给
    关系卡片。没做成：盘上最晚的一张照旧。不在语义树写锁里，概念集不再读盘，用语义树一步交出的那一份。"""

    if gen.weights is None:
        raise Skip("没接权重表")
    weights = gen.weights
    materials = scene[0].materials if scene else None
    if materials is None:
        result.fallbacks[FALLBACK_WEIGHTS] += 1
        raise Degrade(NO_MATERIALS)
    through = result.day - timedelta(days=1)
    try:
        table = await asyncio.to_thread(
            weights.refresh, series, materials.concepts, gen.scene.calendar, through=through
        )
    except BaseException:
        result.fallbacks[FALLBACK_WEIGHTS] += 1
        raise
    holder.append(table)
    report.update(
        {
            "through": through.isoformat(),
            "words": len(table.words),
            "signals": sum(len(entry.weights) for entry in table.words.values()),
        }
    )


async def crossings_step(
    gen: Generation, report: dict[str, object], series: EventSeries, scene: list[NightReport], result: GenerationResult
) -> None:
    """昨天的过线（裁定 118，尽力而为）：漏掉的日子起到昨天，每一天用截止日早于它的最晚一张表、整天切段，算出每一段第一次
    过线，一天一份写盘；报告里只有数。没做成：下一代从盘上最晚一份的后一天补起。一天都没算成（盘上还没有截止日早于那几天的
    表，例如第一代）是跳过。"""

    if gen.crossings is None:
        raise Skip("没接昨天的过线")
    crossings = gen.crossings
    materials = scene[0].materials if scene else None
    if materials is None:
        result.fallbacks[FALLBACK_CROSSINGS] += 1
        raise Degrade(NO_MATERIALS)
    yesterday = result.day - timedelta(days=1)
    try:
        run = await asyncio.to_thread(
            crossings.refresh, series, materials.concepts, gen.scene.calendar, yesterday=yesterday
        )
    except BaseException:
        result.fallbacks[FALLBACK_CROSSINGS] += 1
        raise
    report.update(run.report())
    if not run.days:
        raise Skip(NO_EARLIER_TABLE)


async def relation_cards_step(
    gen: Generation, report: dict[str, object], tables: list[WeightTable], result: GenerationResult
) -> None:
    """关系卡片（只做记录，生产代码不读）尽力而为：拿这一代的权重表把这一支的卡片整份对一遍。这一代没有表就不对，盘上原有的
    卡片不动。目录里有旧写法留下的子目录：不读、不删，这一步降级并点名它们。"""

    if gen.relation_cards is None:
        raise Skip("没接关系卡片")
    if not tables:
        raise Skip(NO_TABLE)
    cards, table = gen.relation_cards, tables[0]

    def sync() -> RelationSync:
        return cards.sync(table, gen.vocabulary.store.read(), now=gen.clock())

    try:
        synced = await asyncio.to_thread(sync)
    except LeftoverCardDirectories as exc:
        result.fallbacks[FALLBACK_RELATION_CARDS] += 1
        raise Degrade(f"关系卡片目录里有旧写法留下的子目录（要手工删）：{', '.join(exc.directories)}") from exc
    except BaseException:
        result.fallbacks[FALLBACK_RELATION_CARDS] += 1
        raise
    report.update({"written": synced.written, "deleted": synced.deleted})


# ── 9–10：习惯卡片、完成标记 ───────────────────────────────────────────


async def habits_step(
    gen: Generation, report: dict[str, object], series: EventSeries, scene: list[NightReport], result: GenerationResult
) -> None:
    """习惯卡片（裁定 113，只做记录、预测不读）尽力而为：按词表此刻的状态对一遍这一支的卡片，数取这一代语义树一步算出的复现
    （没有就只对停用与删除、不清数）。写的是 habitus 树，不在语义树写锁里；同一支的换代在这一支的归约循环里一轮一轮串行，同一支不会有两个在写。"""

    if gen.habits is None:
        raise Skip("没接习惯卡片")
    habits = gen.habits
    materials = scene[0].materials if scene else None

    def sync() -> HabitSync:
        numbers = None if materials is None else habit_numbers(series, materials.recurrences)
        return habits.sync(gen.vocabulary.store.read(), numbers, now=gen.clock())

    try:
        synced = await asyncio.to_thread(sync)
    except BaseException:
        result.fallbacks[FALLBACK_HABITS] += 1
        raise
    report.update({"written": synced.written, "deleted": synced.deleted, "waiting": synced.waiting})


async def mark_step(gen: Generation, report: dict[str, object], result: GenerationResult) -> None:
    """写"这一天换代完成"的标记（必须成）：它在，这一天就不再做。"""

    problems = [f"错误·看不到：{kept}"] if (kept := kept_errors(retry_report(result))) is not None else []
    problems.extend(f"{item.step}: {item.reason}" for item in result.degraded if item.reason)
    result.problems = problems
    finished = gen.clock()
    mark = GenerationMark(
        day=result.day,
        finished_at=finished,
        series_cutoff=result.series_cutoff,
        vocabulary_version=result.vocabulary_version,
        steps={item.step: {"outcome": item.outcome, "reason": item.reason} for item in result.steps},
        fallbacks={kind: count for kind, count in result.fallbacks.items() if count},
        problems=tuple(item[:500] for item in problems),
    )
    await asyncio.to_thread(gen.marks.write, mark)
    result.finished_at = finished
    closed = None if gen.closed_at is None else gen.closed_at(result.day - timedelta(days=1))
    if closed is not None:
        result.lag_seconds = max(0.0, (finished - closed).total_seconds())
    report.update({"finished_at": finished.isoformat(), "problems": len(problems)})
