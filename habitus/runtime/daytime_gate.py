"""白天判（裁定 119、128、129）：会话一支每记下一轮，当场看一遍表里每个词还开着的那一段此刻在不在线上；在线上、他又没在
做这件事，就用门禁判（``judge_open_segment``），这一段今天还没记过就落一行（``runtime.daytime_log``，带判定）；判成"说"的
整份写进提醒出口。

那一刻怎么算（"那一天"是这一轮开口那一刻换成本地时区以后的日子）：
1. 选上的不是真的词（「表外」「待定」「续话」「非事件」）：什么都不做。
2. 读盘上最晚的一张权重表；没有，或者表的截止日不早于那一天：什么都不做（也不碰出口）。有表可用时，那一天的记录文件不存在
   就先建一个空的（口在跑、一条都没记到的日子，对账照样数得出晚上到线而白天没记到的段）。线和每件事的状态取日子早于那一天
   的最晚一份读得出的提醒表记录当晚算完的那张表（日子不早于那一天的那份是算完那一天以后的，不能拿来判那一天）；一份都没有
   用起步的表（起步的线、全是"提醒"）。
3. 拼出这一支那一天和前一天的事：先读还没落树的判断（桥 ``worded``），再读树（``SeriesReader.read_days``，不走缓存）；
   ``chain_digest`` 在树上已经有的判断丢掉（树上的为准），在转成序列记录之前丢。读的时候出错（正赶上归约在删判断）整个重来
   一次。上下级用盘上的概念集，和换代同一个 ``parents_of``。
4. 每个词还开着的那一段（``scene.weights.open_segments``），每个时刻的把握和晚上同一个口（``gate_facts.gate_moments``）。此刻
   在线上才算到线：只拿这一段最后一个时刻交给门禁的 ``first_reach``（第 1 关不过的段 ``judge_open_segment`` 不给到线时刻，所以
   先找），更早的时刻到过线不算；不在线上这个词什么都不做。他正在做的也什么都不做：这个词自己或它的下级在那两天的事里有一条
   开始在此刻往前 ``merge_window_seconds`` 秒之内（``gate.doing_now``）。剩下的就判：自然做过几次取表里的，"今天已经占了
   几次"是这一支"说了"的流水里那一天、这个词的行数（挂在出口里没被取走的不数）。
5. 这一段（那一天、词、段号）今天已经记过就不再记；"记过哪些段"在进程里，某一天第一次用到时从那一天的文件里读回来。一行的
   到线时刻、把握和判定是这一段第一次被看到此刻在线上（他又没在做）那一轮的，不是"写没写进出口"。
6. 这一支此刻该挂着的全部：判成"说"、流水里没有一行落进这一段（到线时刻不早于这一段的开段）、词表里取得到这个活着的词的，
   各出一条——身份 ``<lane>.<那一天 YYYYMMDD>.<词>.<今天第几条>``（流水里已有的行数 + 1）、话是现成的提醒句
   ``reminder_sentence``、时限是那一天结束（下一天本地零点）、形成时刻是这一段最后一个时刻。整份交给 ``ReminderOutlet.publish``，
   一条都没有也发一份空的（收回上一轮挂着、这一轮不该挂的）。口的钟换成本地日子不是那一天（前一天晚到的一轮）时不发。流水
   在出口的锁外读：读到 0 以后那一条刚被取走、口又发出同一个身份时，取走记录认得它，别的会话拿不到，下一轮读到 1 就收回。

等它做完再处理下一轮：进程内一把 ``asyncio.Lock`` 在事件循环上等，拿到以后才把读盘和计算放进线程；这把锁护着"记过哪些段"和
权重表、概念集、提醒表的缓存（记号是盘上最晚一张权重表的日子、最晚一份提醒表记录的日子和那一天，任何一样变了才一起重读）。它出任何 ``Exception`` 都只写一条 warning 日志，不连累这一轮（这一轮不发清单，上一轮的留着）；被杀、
取消照常往上走。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, tzinfo
from typing import Protocol

from habitus.behavior.kinds.ids import ClassId, is_word
from habitus.behavior.kinds.model import reminder_sentence
from habitus.behavior.kinds.store import BehaviorKindStore
from habitus.behavior.tree import BehaviorTree
from habitus.conditions import DayTypeCalendar
from habitus.config import HabitusConfig
from habitus.runtime.daytime_log import DaytimeLog, daytime_log_of
from habitus.runtime.foresight_outlet import OpenRequest, ReminderOutlet
from habitus.runtime.foresight_said import SaidLine, SaidLog, said_log_of
from habitus.runtime.generation_weights import gate_rules, parents_of, scene_branch_root, weights_config
from habitus.runtime.scene_vocabulary import kind_resolution
from habitus.scene.concepts.store import ConceptStore
from habitus.scene.weights import Event, WeightsConfig, WeightTable, day_calendar, events_of, open_segments
from habitus.scene.weights.daytime import DaytimeLine
from habitus.scene.weights.gate import doing_now, first_reach, judge_open_segment
from habitus.scene.weights.gate_facts import gate_moments
from habitus.scene.weights.gate_model import GateRules, GateTable, Verdict, starting_table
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
class _Say:
    """这一轮判成"说"、要挂进出口的一条：词、今天第几条、到线的那一刻（这一段最后一个时刻）。"""

    word: str
    number: int
    reached_at: datetime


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
        outlet: ReminderOutlet,
        said: SaidLog,
        kinds: BehaviorKindStore,
        zone: tzinfo,
        clock: Callable[[], datetime],
    ) -> None:
        self.unsealed, self.reader, self.weights, self.concepts = unsealed, reader, weights, concepts
        self.calendar, self.config, self.rules, self.gate, self.log = calendar, config, rules, gate, log
        #: 组合根造的那一个提醒出口（取口用的同一个实例）、这一支"说了"的流水（只读）、这一支的词表状态（只读，取提醒句）。
        self.outlet, self.said, self.kinds = outlet, said, kinds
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
        events = self._events(day, material.parents)
        segments = open_segments(table, events, day_calendar(day, self.calendar), self.config)
        said = self.said.read(day).lines
        seen_at = self.clock()
        says: list[_Say] = []
        for word in sorted(segments):
            segment, entry = segments[word], table.words[word]
            # 此刻在线上才算到线：只看这一段最后一个时刻
            moments = gate_moments(entry, segment)[-1:]
            reached = first_reach(moments, material.gate.line)
            if reached is None or doing_now(events, word, seen_at, self.config.merge_window_seconds):
                continue
            taken = [line for line in said if line.word == word]
            verdict = judge_open_segment(
                self.rules, material.gate, word, entry.natural_count, moments, len(taken)
            ).verdict
            if (word, segment.number) not in done:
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
                        verdict=verdict,
                        table_through=table.through,
                        gate_day=material.gate_day,
                    )
                )
                done.add((word, segment.number))
            if verdict is Verdict.SAY and not _said_in(taken, segment.started_at):
                says.append(_Say(word, len(taken) + 1, reached[0]))
        if seen_at.astimezone(self.zone).date() == day:
            # 前一天晚到的一轮不发：整份重写会用前一天的段清掉今天挂着的
            self.outlet.publish(self.said.lane, self._requests(day, says), now=seen_at)

    def _requests(self, day: date, says: Sequence[_Say]) -> list[OpenRequest]:
        """这一轮该挂着的全部：每一条的话是这一支词表里这个活着的词的提醒句（裁定 101），取不到（词删了）的这一条不挂。"""

        if not says:
            return []
        vocabulary = self.kinds.read()
        deadline = datetime.combine(day + timedelta(days=1), time(0), tzinfo=self.zone)
        lane = self.said.lane
        rows: list[OpenRequest] = []
        for say in says:
            word_id = ClassId.parse(say.word)
            if word_id not in vocabulary:
                continue
            rows.append(
                OpenRequest(
                    request_id=f"{lane}.{day:%Y%m%d}.{say.word}.{say.number}",
                    kind_token=say.word,
                    text=reminder_sentence(vocabulary.get(word_id)),
                    deadline=deadline,
                    formed_at=say.reached_at,
                    level=1,
                    day=day,
                    lane=lane,
                )
            )
        return rows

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


def _said_in(taken: Sequence[SaidLine], opened_at: datetime) -> bool:
    """流水里这件事有一行落进这一段（到线时刻不早于开段；晚上 ``landing`` 会把它落进的就是这一段）：这一段已经说过。"""

    return any(line.reached_at >= opened_at for line in taken)


def build_daytime_gate(
    config: HabitusConfig,
    calendar: DayTypeCalendar | None,
    *,
    tree: BehaviorTree,
    kinds: BehaviorKindStore,
    unsealed: WordedJudgements,
    outlet: ReminderOutlet | None,
    clock: Callable[[], datetime],
) -> DaytimeGate | None:
    """会话一支的口（行为侧装这一支时造）：有提醒出口（预测层开着才有，开预测层必须开语义树）、有当地日历才有，否则是 None
    （lane 用什么都不做的默认实现）。这一支的树、词表状态（换算口、提醒句）、权重表、概念集与提醒表记录（语义树根下，只读）、
    预测根下的记录文件与"说了"的流水（只读）；出口是组合根造的那一个；门禁的规矩从 ``scene.gate`` 抄，日历是组合根两支共用的
    那一份，时钟是这一支记判断用的那一个。"""

    if calendar is None or outlet is None:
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
        outlet=outlet,
        said=said_log_of(config, lane),
        kinds=kinds,
        zone=config.locale.zone(),
        clock=clock,
    )


__all__ = ["DaytimeGate", "WordedJudgements", "build_daytime_gate", "today_events"]
