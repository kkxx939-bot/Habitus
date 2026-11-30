"""白天实时记过线（裁定 119，只记不说）：会话一支每记下一轮，当场看一遍表里每个词还开着的那一段现在有没有第一次过线，过了
线、这一段今天还没记过就落一行（``runtime.daytime_log``）。不说、不提醒、不往出口里放任何东西。

那一刻怎么算（"那一天"是这一轮开口那一刻换成本地时区以后的日子）：
1. 选上的不是真的词（「表外」「待定」「续话」「非事件」）：什么都不做。
2. 读盘上最晚的一张权重表；没有，或者表的截止日不早于那一天：什么都不做。有表可用时，那一天的记录文件不存在就先建一个空的
   （口在跑、一条都没记到的日子，对账照样数得出事后过线而白天没记到的段）。
3. 拼出这一支那一天和前一天的事：先读还没落树的判断（桥 ``worded``），再读树（``SeriesReader.read_days``，不走缓存）；
   ``chain_digest`` 在树上已经有的判断丢掉（树上的为准），在转成序列记录之前丢。读的时候出错（正赶上归约在删判断）整个重来
   一次。上下级用盘上的概念集，和换代同一个 ``parents_of``。
4. 每个词还开着的那一段（``scene.weights.open_segments``），第一次过线用片 4a 的 ``first_crossing``。
5. 这一段（那一天、词、段号）今天已经记过就不再记；"记过哪些段"在进程里，某一天第一次用到时从那一天的文件里读回来。

等它做完再处理下一轮：进程内一把 ``asyncio.Lock`` 在事件循环上等，拿到以后才把读盘和计算放进线程；这把锁护着"记过哪些段"和
表、概念集的缓存（盘上最晚一张表的日子变了才一起重读）。它出任何 ``Exception`` 都只写一条 warning 日志，不连累这一轮；被杀、
取消照常往上走。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo
from typing import Protocol

from habitus.behavior.kinds.ids import is_word
from habitus.behavior.kinds.store import BehaviorKindStore
from habitus.behavior.tree import BehaviorTree
from habitus.conditions import DayTypeCalendar
from habitus.config import HabitusConfig
from habitus.runtime.daytime_log import DaytimeLog, daytime_log_of
from habitus.runtime.generation_weights import parents_of
from habitus.runtime.scene_vocabulary import kind_resolution
from habitus.scene.concepts.store import ConceptStore
from habitus.scene.weights import Event, WeightsConfig, WeightTable, day_calendar, events_of, open_segments
from habitus.scene.weights.crossings import CrossingRule, first_crossing
from habitus.scene.weights.daytime import DaytimeLine
from habitus.scene.weights.store import WeightStore
from habitus.series import EventSeries
from habitus.series.reader import SeriesReader, unsealed_records

logger = logging.getLogger("habitus.daytime_crossings")


class WordedJudgements(Protocol):
    """还没落树、带着词的判断从哪读（``runtime.unsealed.WordedFromJudgements``：判断存储 + 消费账本）。"""

    def worded(self) -> tuple[dict[str, object], ...]: ...


def today_events(
    rows: Sequence[Mapping[str, object]],
    tree: EventSeries,
    chains: Collection[str],
    *,
    resolve: Callable[[str], str] | None,
    parents: Mapping[str, Collection[str]],
    days: Collection[date],
) -> tuple[Event, ...]:
    """树上读出的记录加还没落树的判断（``chain_digest`` 在树上已经有的先丢掉），只留 ``days`` 这几天的，转成片 1 的事。"""

    fresh = [row for row in rows if row.get("chain_digest") not in chains]
    records = [item for item in (*tree.records, *unsealed_records(fresh, resolve=resolve)) if item.day in days]
    return events_of(records, parents=parents)


@dataclass(frozen=True)
class _Material:
    """缓存的表与上下级：``marker`` 是读它们时盘上最晚一张表的日子。"""

    marker: date | None
    table: WeightTable | None
    parents: Mapping[str, Collection[str]]


class DaytimeCrossings:
    """会话 lane "这一轮记下来了"那个口的实现（按结构对上行为层的接口，不 import 它）。"""

    def __init__(
        self,
        *,
        unsealed: WordedJudgements,
        reader: SeriesReader,
        weights: WeightStore,
        concepts: ConceptStore,
        calendar: DayTypeCalendar,
        config: WeightsConfig,
        rule: CrossingRule,
        log: DaytimeLog,
        zone: tzinfo,
        clock: Callable[[], datetime],
    ) -> None:
        self.unsealed, self.reader, self.weights, self.concepts = unsealed, reader, weights, concepts
        self.calendar, self.config, self.rule, self.log = calendar, config, rule, log
        self.zone, self.clock = zone, clock
        self._lock = asyncio.Lock()
        self._material: _Material | None = None
        #: 那一天 → 已经记过的（词, 段号）；只留那一天和前一天。
        self._recorded: dict[date, set[tuple[str, int]]] = {}

    async def recorded(
        self,
        *,
        key: str,
        conversation: str,
        kind_token: str,
        instructed_at: datetime,
        completed_at: datetime,
        judgement_id: str,
    ) -> None:
        try:
            if not is_word(kind_token):
                return
            day = instructed_at.astimezone(self.zone).date()
            async with self._lock:
                await asyncio.to_thread(self._look, key, judgement_id, day)
        except Exception:
            logger.warning("daytime crossings were not looked at for turn %s", key, exc_info=True)

    def _look(self, key: str, judgement_id: str, day: date) -> None:
        table, parents = self._table_and_parents()
        if table is None or table.through >= day:
            return
        done = self._done(day)
        segments = open_segments(table, self._events(day, parents), day_calendar(day, self.calendar), self.config)
        seen_at = self.clock()
        for word in sorted(segments):
            segment = segments[word]
            crossing = first_crossing(table.words[word], segment, self.rule)
            if crossing is None or (word, segment.number) in done:
                continue
            self.log.append(
                DaytimeLine(
                    seen_at=seen_at,
                    key=key,
                    judgement_id=judgement_id,
                    word=word,
                    day=day,
                    segment=segment.number,
                    crossed_at=crossing.at,
                    kind=crossing.kind,
                    confidence=crossing.confidence,
                    without_new=crossing.without_new,
                    new=crossing.new,
                    enough=crossing.enough,
                    table_through=table.through,
                )
            )
            done.add((word, segment.number))

    def _table_and_parents(self) -> tuple[WeightTable | None, Mapping[str, Collection[str]]]:
        days = self.weights.days()
        marker = days[-1] if days else None
        if self._material is None or self._material.marker != marker:
            table = self.weights.latest()
            parents = {} if table is None else parents_of(self.concepts.read_all())
            self._material = _Material(marker, table, parents)
        return self._material.table, self._material.parents

    def _events(self, day: date, parents: Mapping[str, Collection[str]]) -> tuple[Event, ...]:
        days = (day - timedelta(days=1), day)
        try:
            rows, (tree, chains) = self.unsealed.worded(), self.reader.read_days(days)
        except Exception:
            # 正赶上归约在删判断（列目录时判断消失、账本条目消失）：先读没落树的、再读树，整个重来一次
            rows, (tree, chains) = self.unsealed.worded(), self.reader.read_days(days)
        resolve = None if self.reader.kinds is None else self.reader.kinds()
        return today_events(rows, tree, chains, resolve=resolve, parents=parents, days=days)

    def _done(self, day: date) -> set[tuple[str, int]]:
        if day not in self._recorded:
            self._recorded = {kept: found for kept, found in self._recorded.items() if kept >= day - timedelta(days=1)}
            read = self.log.read(day)
            if not read.found:
                self.log.start(day)
            self._recorded[day] = {(line.word, line.segment) for line in read.lines}
        return self._recorded[day]


def build_daytime_crossings(
    config: HabitusConfig,
    calendar: DayTypeCalendar | None,
    *,
    tree: BehaviorTree,
    kinds: BehaviorKindStore,
    unsealed: WordedJudgements,
    clock: Callable[[], datetime],
) -> DaytimeCrossings | None:
    """会话一支的口（行为侧装这一支时造）：预测层和语义树都开着才有，否则是 None（lane 用什么都不做的默认实现）。这一支的树、
    词表换算口、权重表与概念集（语义树根下）、预测根下的记录文件；线与门槛从 ``scene.weights`` 抄，日历是组合根两支共用的那一份，
    时钟是这一支记判断用的那一个。"""

    if calendar is None or not (config.scene.enabled and config.foresight.enabled):
        return None
    # 调用时才 import：语义树一侧的装配（``runtime.scene``）import 行为侧的装配，行为侧装会话一支时又要调这里
    from habitus.runtime.scene import scene_branch_root, weights_config

    lane = kinds.lane.value
    root = scene_branch_root(config, lane)
    weights = config.scene.weights
    return DaytimeCrossings(
        unsealed=unsealed,
        reader=SeriesReader(tree, (), name="daytime", kinds=kind_resolution(kinds)),
        weights=WeightStore(root, lane=lane, fallback_generations=config.lifecycle.fallback_generations),
        concepts=ConceptStore(root),
        calendar=calendar,
        config=weights_config(config),
        rule=CrossingRule(line=float(weights.line), min_occurrences=weights.min_occurrences),
        log=daytime_log_of(config, lane),
        zone=config.locale.zone(),
        clock=clock,
    )


__all__ = ["DaytimeCrossings", "WordedJudgements", "build_daytime_crossings", "today_events"]
