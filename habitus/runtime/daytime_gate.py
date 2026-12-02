"""白天记到线（裁定 119、128，只记不说）：会话一支每记下一轮，当场看一遍表里每个词还开着的那一段现在有没有第一次到线，到了
线、这一段今天还没记过就落一行（``runtime.daytime_log``）。不判"说 / 第几关"、不提醒、不往出口里放任何东西。

那一刻怎么算（"那一天"是这一轮开口那一刻换成本地时区以后的日子）：
1. 选上的不是真的词（「表外」「待定」「续话」「非事件」）：什么都不做。
2. 读盘上最晚的一张权重表；没有，或者表的截止日不早于那一天：什么都不做。有表可用时，那一天的记录文件不存在就先建一个空的
   （口在跑、一条都没记到的日子，对账照样数得出晚上到线而白天没记到的段）。线取日子早于那一天的最晚一份读得出的提醒表记录
   当晚算完的线（日子不早于那一天的那份是算完那一天以后的线，不能拿来判那一天）；一份都没有用起步的线。
3. 拼出这一支那一天和前一天的事：先读还没落树的判断（桥 ``worded``），再读树（``SeriesReader.read_days``，不走缓存）；
   ``chain_digest`` 在树上已经有的判断丢掉（树上的为准），在转成序列记录之前丢。读的时候出错（正赶上归约在删判断）整个重来
   一次。上下级用盘上的概念集，和换代同一个 ``parents_of``。
4. 每个词还开着的那一段（``scene.weights.open_segments``），每个时刻的把握和晚上同一个口（``gate_facts.gate_moments``），第一次
   到线用门禁的 ``first_reach``；"过没过第 1 关"按 ``scene.gate.min_occurrences`` 记下，不挡这一行。
5. 这一段（那一天、词、段号）今天已经记过就不再记；"记过哪些段"在进程里，某一天第一次用到时从那一天的文件里读回来。

等它做完再处理下一轮：进程内一把 ``asyncio.Lock`` 在事件循环上等，拿到以后才把读盘和计算放进线程；这把锁护着"记过哪些段"和
权重表、概念集、提醒表的缓存（记号是盘上最晚一张权重表的日子、最晚一份提醒表记录的日子和那一天，任何一样变了才一起重读）。它出任何 ``Exception`` 都只写一条 warning 日志，不连累这一轮；被杀、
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
from habitus.runtime.generation_weights import gate_rules, parents_of, scene_branch_root, weights_config
from habitus.runtime.scene_vocabulary import kind_resolution
from habitus.scene.concepts.store import ConceptStore
from habitus.scene.weights import Event, WeightsConfig, WeightTable, day_calendar, events_of, open_segments
from habitus.scene.weights.daytime import DaytimeLine
from habitus.scene.weights.gate import first_reach
from habitus.scene.weights.gate_facts import gate_moments
from habitus.scene.weights.gate_model import GateRules, GateTable, starting_table
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.store import WeightStore
from habitus.series import EventSeries
from habitus.series.reader import SeriesReader, unsealed_records

logger = logging.getLogger("habitus.daytime_gate")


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
    """缓存的权重表、上下级与提醒表：``marker`` 是读它们时（盘上最晚一张权重表的日子，最晚一份提醒表记录的日子，那一天）；
    ``gate_day`` 是用的那份提醒表记录的日子（起步表是 ``None``）。"""

    marker: tuple[date | None, date | None, date]
    table: WeightTable | None
    parents: Mapping[str, Collection[str]]
    gate: GateTable
    gate_day: date | None


class DaytimeGate:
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
        rules: GateRules,
        gate: GateStore,
        log: DaytimeLog,
        zone: tzinfo,
        clock: Callable[[], datetime],
    ) -> None:
        self.unsealed, self.reader, self.weights, self.concepts = unsealed, reader, weights, concepts
        self.calendar, self.config, self.rules, self.gate, self.log = calendar, config, rules, gate, log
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
            logger.warning("daytime gate lines were not looked at for turn %s", key, exc_info=True)

    def _look(self, key: str, judgement_id: str, day: date) -> None:
        material = self._material_of(day)
        table = material.table
        if table is None or table.through >= day:
            return
        done = self._done(day)
        segments = open_segments(
            table, self._events(day, material.parents), day_calendar(day, self.calendar), self.config
        )
        seen_at = self.clock()
        for word in sorted(segments):
            segment, entry = segments[word], table.words[word]
            reached = first_reach(gate_moments(entry, segment), material.gate.line)
            if reached is None or (word, segment.number) in done:
                continue
            self.log.append(
                DaytimeLine(
                    seen_at=seen_at,
                    key=key,
                    judgement_id=judgement_id,
                    word=word,
                    day=day,
                    segment=segment.number,
                    reached_at=reached[0],
                    confidence=reached[1],
                    enough=entry.natural_count >= self.rules.min_occurrences,
                    table_through=table.through,
                    gate_day=material.gate_day,
                )
            )
            done.add((word, segment.number))

    def _material_of(self, day: date) -> _Material:
        weights, gates = self.weights.days(), self.gate.days()
        marker = (weights[-1] if weights else None, gates[-1] if gates else None, day)
        if self._material is None or self._material.marker != marker:
            table = self.weights.latest()
            parents = {} if table is None else parents_of(self.concepts.read_all())
            found = self.gate.latest(before=day)
            gate = starting_table(self.rules) if found is None else found.table
            self._material = _Material(marker, table, parents, gate, None if found is None else found.day)
        return self._material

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


def build_daytime_gate(
    config: HabitusConfig,
    calendar: DayTypeCalendar | None,
    *,
    tree: BehaviorTree,
    kinds: BehaviorKindStore,
    unsealed: WordedJudgements,
    clock: Callable[[], datetime],
) -> DaytimeGate | None:
    """会话一支的口（行为侧装这一支时造）：预测层和语义树都开着才有，否则是 None（lane 用什么都不做的默认实现）。这一支的树、
    词表换算口、权重表、概念集与提醒表记录（语义树根下，只读）、预测根下的记录文件；门禁的规矩从 ``scene.gate`` 抄，日历是组合根
    两支共用的那一份，时钟是这一支记判断用的那一个。"""

    if calendar is None or not (config.scene.enabled and config.foresight.enabled):
        return None
    lane = kinds.lane.value
    root = scene_branch_root(config, lane)
    return DaytimeGate(
        unsealed=unsealed,
        reader=SeriesReader(tree, (), name="daytime", kinds=kind_resolution(kinds)),
        weights=WeightStore(root, lane=lane, fallback_generations=config.lifecycle.fallback_generations),
        concepts=ConceptStore(root),
        calendar=calendar,
        config=weights_config(config),
        rules=gate_rules(config),
        gate=GateStore(root, lane=lane),
        log=daytime_log_of(config, lane),
        zone=config.locale.zone(),
        clock=clock,
    )


__all__ = ["DaytimeGate", "WordedJudgements", "build_daytime_gate", "today_events"]
