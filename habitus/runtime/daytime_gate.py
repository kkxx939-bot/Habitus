"""白天判（裁定 119、128、129、131）：会话一支每记下一轮，当场看一遍表里每个词还开着的那一段此刻在不在线上；在线上、他又没在
做这件事，就用门禁判（``judge_open_segment``），这一段今天还没记过就落一行（``runtime.daytime_log``，带判定）；判成"说"的
整份写进提醒出口。

那一刻怎么算（"那一天"是这一轮开口那一刻换成本地时区以后的日子）：
1. 凡经会话 lane 正常描述、选词、记成并回调的轮次（词、「表外」「待定」「续话」「非事件」）都进入刷新；若本轮是「续话」且
   所续目标为本支的词，先在查表早退前登记短期活跃区间（仅用于 ``doing_now``，不进入事件序列与切段；同一个词只留最后所见
   最晚的一条，最多留 ``_MAX_ACTIVE_SPANS`` 个词；原子落盘到 ``DaytimeLog`` 目录下的 ``_active_spans.json`` 以便重启保留，
   无盘目录时降级纯内存；对 ``<= 60s`` 的轻微未来时钟抖动安全夹回 ``seen_utc``）。
2. 读盘上最晚的一张权重表；没有，或者表的截止日不早于那一天：什么都不做（也不碰出口）。有表可用时，那一天的记录文件不存在
   就先建一个空的（口在跑、一条都没记到的日子，对账照样数得出晚上到线而白天没记到的段）。线和每件事的状态取日子早于那一天
   的最晚一份读得出的提醒表记录当晚算完的那张表（日子不早于那一天的那份是算完那一天以后的，不能拿来判那一天）；一份都没有
   用起步的表（校准基准线、零偏移、无冷却）。
3. 拼出这一支那一天和前一天的事：先读还没落树的判断（桥 ``worded``），再读树（``SeriesReader.read_days``，不走缓存）；
   ``chain_digest`` 在树上已经有的判断丢掉（树上的为准），在转成序列记录之前丢。读的时候出错（正赶上归约在删判断）整个重来
   一次。上下级用盘上的概念集，和换代同一个 ``parents_of``（含还没有自己概念、只挂在上级 ``classes`` 里的下级），事件与
   续话活跃区间共用。一轮只取一次词表换算，树上的事、还没落树的判断和续话活跃区间共用。
4. 每个词还开着的那一段（``scene.weights.open_segments``），按此刻真实本地时间经 ``entry.confidence`` 计算含全段尾生存的实时把握
   （仅同日推进至 ``seen.at``，跨午夜晚到轮保持 ``last.at`` 所在桶，同时保留形成时刻 ``last.at`` 供出口锚定）。此刻
   在线上才算到线：只拿这一段最后一个时刻交给门禁的 ``first_reach``（第 1 关不过的段 ``judge_open_segment`` 不给到线时刻，所以
   先找），更早的时刻到过线不算；不在线上这个词什么都不做。他正在做的也什么都不做：这个词自己或它的下级在那两天的事或短期
   续话活跃区间里有一条已开始且最后所见在此刻往前 ``doing_now_seconds`` 秒之内（``gate.doing_now``，独立于历史合并窗口
   ``temporal.merge_window_seconds``，默认 ``foresight.doing_now_minutes = 15``）。剩下的就判：自然做过
   几次取表里的，"今天已经占了几次"是这一支"说了"的流水里那一天、这个词的行数（挂在出口里没被取走的不数）。
5. 这一段（那一天、词、段号）今天已经记过就不再记；"记过哪些段"在进程里，某一天第一次用到时从那一天的文件里读回来。一行的
   到线时刻、把握和判定是这一段第一次被看到此刻在线上（他又没在做）那一轮的，不是"写没写进出口"。
6. 这一支此刻该挂着的全部：判成"说"、流水里没有一行落进这一段（到线时刻不早于这一段的开段）、词表里取得到这个活着的词的，
   各出一条机会（带开段时刻、到线时刻、当日上限）交给 ``ReminderOutlet.publish_opportunities``（裁定 133）：由出口在锁内按
   ``formed_at >= segment_started_at`` 锚定稳定身份（``<lane>.<YYYYMMDD>.<词>.r<序号>`` 或沿用既有领取身份）并按当日名额把关；
   一条都没有也发一份空的（收回上一轮挂着、这一轮不该挂的）。口的钟换成本地日子不是那一天（前一天晚到的一轮）时不发。

等它做完再处理下一轮：外层 ``asyncio.Lock`` 在事件循环上排队，线程内再用 ``threading.RLock`` 串起状态读写、缓存更新与
``outlet.publish``（避免任务取消后两次线程重叠执行）；权重表、概念集、提醒表的缓存记号除日期外纳入盘上相关文件指纹，同日
重写后下一轮立刻重读。它出任何 ``Exception`` 都只写一条 warning 日志，不连累这一轮（这一轮不发清单，上一轮的留着）；被杀、
取消照常往上走。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from pathlib import Path
from typing import Protocol

from habitus.behavior.kinds.ids import ClassId, Lane, continued_token, is_word, lane_of_token
from habitus.behavior.kinds.model import reminder_sentence
from habitus.behavior.kinds.store import BehaviorKindStore
from habitus.behavior.tree import BehaviorTree
from habitus.conditions import DayTypeCalendar
from habitus.config import HabitusConfig
from habitus.infrastructure.store.filesystem import (
    DurablePathIntegrityError,
    atomic_replace_bytes,
    durable_unlink,
    read_regular_bytes,
)
from habitus.runtime.daytime_log import DaytimeLog, daytime_log_of
from habitus.runtime.foresight_outlet import OpenOpportunity, ReminderOutlet
from habitus.runtime.foresight_said import SaidLine, SaidLog, said_log_of
from habitus.runtime.generation_weights import gate_rules, parents_of, scene_branch_root, weights_config
from habitus.runtime.scene_vocabulary import kind_resolution
from habitus.scene.concepts.store import SYNCED_FILENAME, ConceptStore
from habitus.scene.weights import Event, Segment, WeightsConfig, WeightTable, day_calendar, events_of, open_segments
from habitus.scene.weights.daytime import DaytimeLine
from habitus.scene.weights.gate import ActiveSpan, doing_now, first_reach, judge_open_segment
from habitus.scene.weights.gate_model import GateRules, GateTable, Verdict, starting_table
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.store import WeightStore
from habitus.series import EventSeries
from habitus.series.reader import SeriesReader, unsealed_records

logger = logging.getLogger("habitus.daytime_gate")

#: 短期续话活跃区间的容量保护闸：最多留几个不同的词（同一个词只占一条）。
_MAX_ACTIVE_SPANS = 256
#: 宿主与服务时钟存在微小正向抖动时的容差：不超此值安全夹回 ``seen_utc``，超过则拒收并写 warning。
_ACTIVE_FUTURE_SLACK = timedelta(seconds=60)
_ACTIVE_FILENAME = "_active_spans.json"
_ACTIVE_MAX_BYTES = 64 * 1024
_FileFingerprint = tuple[str, int, int, int]
_MaterialMarker = tuple[
    date, tuple[_FileFingerprint, ...], tuple[_FileFingerprint, ...], tuple[_FileFingerprint, ...] | None
]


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
    """这一轮判成"说"、要挂进出口的一条机会：词、到线的那一刻、这一段开段的时刻、此刻把握。"""

    word: str
    reached_at: datetime
    segment_started_at: datetime
    confidence: float


@dataclass(frozen=True)
class _Seen:
    """这一轮的身份、那一天和读完表以后的此刻：判他正在做、写白天那一行、发清单都用这一刻。"""

    key: str
    judgement_id: str
    day: date
    at: datetime


@dataclass(frozen=True)
class _ActiveRecord:
    """一段「续话」活跃区间（原始词编号与起止时刻，持久化到 ``_active_spans.json`` 供重启后 ``doing_now`` 复用）。"""

    word: str
    started_at: datetime
    last_seen: datetime


@dataclass(frozen=True)
class _Material:
    """缓存的权重表、上下级（``parents``，事件与续话活跃区间共用）与提醒表及文件指纹记号。"""

    marker: _MaterialMarker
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
        doing_now_seconds: int | None = None,
    ) -> None:
        self.unsealed, self.reader, self.weights, self.concepts = unsealed, reader, weights, concepts
        self.calendar, self.config, self.rules, self.gate, self.log = calendar, config, rules, gate, log
        #: 组合根造的那一个提醒出口（取口用的同一个实例）、这一支"说了"的流水（只读）、这一支的词表状态（只读，取提醒句）。
        self.outlet, self.said, self.kinds = outlet, said, kinds
        self.zone, self.clock = zone, clock
        #: 白天"正在做"防打扰与续话活跃窗口（秒），默认取自 ``foresight.doing_now_minutes``（独立于历史切段合并窗口）。
        self.doing_now_seconds = config.merge_window_seconds if doing_now_seconds is None else doing_now_seconds
        self._lock = asyncio.Lock()
        #: 线程内串行锁：包住状态读写、缓存更新与 ``outlet.publish``，防止任务取消后两次 ``_look`` 线程重叠。
        self._state_lock = threading.RLock()
        self._material: _Material | None = None
        #: 那一天 → 已经记过的（词, 段号）；只留那一天和前一天。
        self._recorded: dict[date, set[tuple[str, int]]] = {}
        #: 短期「续话」活跃区间（重启从 ``_active_spans.json`` 水化，只供 ``doing_now`` 使用）。
        self._active: list[_ActiveRecord] = _load_active(self.log, lane=self.said.lane)
        self._continued = continued_token(Lane(self.said.lane))

    async def recorded(
        self,
        *,
        key: str,
        conversation: str,
        kind_token: str,
        instructed_at: datetime,
        completed_at: datetime,
        judgement_id: str,
        continued_token: str | None = None,
    ) -> None:
        try:
            day = instructed_at.astimezone(self.zone).date()
            async with self._lock:
                await asyncio.to_thread(
                    self._look, key, judgement_id, day, kind_token, instructed_at, completed_at, continued_token
                )
        except Exception:
            logger.warning("daytime gate lines were not looked at for turn %s", key, exc_info=True)

    def _look(
        self,
        key: str,
        judgement_id: str,
        day: date,
        kind_token: str,
        instructed_at: datetime,
        completed_at: datetime,
        continued: str | None,
    ) -> None:
        with self._state_lock:
            # 在查表早退前登记本轮续话活跃区间，避免临时无表吞掉短期活跃态
            self._note_active(key, kind_token, continued, instructed_at, completed_at, self.clock())
            material = self._material_of(day)
            table = material.table
            if table is None or table.through >= day:
                return
            done = self._done(day)
            # 一轮只取一次词表换算：树上的事、还没落树的判断和续话活跃区间对同一个词用同一版
            resolve = None if self.reader.kinds is None else self.reader.kinds()
            events = self._events(day, material.parents, resolve=resolve)
            # 读完表再看一次钟：读盘期间跨过午夜时按新的此刻判，不发前一天的清单
            seen = _Seen(key, judgement_id, day, self.clock())
            # 切段只消费截至此刻（含 <=60s 轻微正向时钟抖动）已完成的事件，防止真正未来完成时刻进入 reached_at；
            # doing_now 同时将轻微正向时钟抖动事件夹回 seen_utc 纳入活跃区间，避免刚做完该词就立即误提醒
            if seen.at.utcoffset() is not None:
                seen_utc = seen.at.astimezone(UTC)
                slack_utc = seen_utc + _ACTIVE_FUTURE_SLACK
                completed = tuple(event for event in events if event.last_seen.astimezone(UTC) <= slack_utc)
                skewed = _skewed_active_spans(events, seen_utc, slack_utc)
            else:
                completed, skewed = events, ()
            segments = open_segments(table, completed, day_calendar(day, self.calendar), self.config)
            said = self.said.read(day).lines
            self._prune_active(seen.at)
            active = (*_active_spans(self._active, material.parents, resolve=resolve, lane=self.said.lane), *skewed)
            says = self._judge(seen, table, material, segments, events, said, active, done)
            if seen.at.astimezone(self.zone).date() == day:
                # 前一天晚到的一轮不发：整份重写会用前一天的段清掉今天挂着的
                opportunities = _opportunities(self.kinds, self.said.lane, self.zone, day, says, self.rules.daily_limit)
                self.outlet.publish_opportunities(self.said.lane, opportunities, now=seen.at)

    def _judge(
        self,
        seen: _Seen,
        table: WeightTable,
        material: _Material,
        segments: Mapping[str, Segment],
        events: Sequence[Event],
        said: Sequence[SaidLine],
        active: Sequence[ActiveSpan],
        done: set[tuple[str, int]],
    ) -> list[_Say]:
        """逐个词看还开着的那一段：此刻在线上、他又没在做的用门禁判，这一段今天没记过就记一行；判成"说"、这一段还没说过的交回。"""
        says: list[_Say] = []
        local_seen = seen.at.astimezone(self.zone)
        local_seen_utc = local_seen.astimezone(UTC)
        for word in sorted(segments):
            segment, entry = segments[word], table.words[word]
            last = segment.moments[-1]
            local_last = last.at.astimezone(self.zone)
            eval_at = local_seen if local_seen.date() == seen.day and local_seen_utc > last.at.astimezone(UTC) else local_last
            live_confidence = entry.confidence(
                last.present, at=eval_at, day=seen.day, segment_number=segment.number, survival_beta=table.survival_beta
            )
            moments = ((last.at, live_confidence),)
            threshold = material.gate.threshold_of(word, ceiling=self.rules.ceiling)
            reached = first_reach(moments, threshold)
            if reached is None or doing_now(events, word, seen.at, self.doing_now_seconds, active=active):
                continue
            taken = [line for line in said if line.word == word]
            verdict = judge_open_segment(
                self.rules, material.gate, word, entry.natural_count, moments, len(taken), day=seen.day
            ).verdict
            if (word, segment.number) not in done:
                self.log.append(
                    DaytimeLine(
                        seen.at, seen.key, seen.judgement_id, word, seen.day, segment.number,
                        reached[0], reached[1], verdict, table.through, material.gate_day,
                    )
                )  # fmt: skip
                done.add((word, segment.number))
            if verdict is Verdict.SAY and not any(line.reached_at.astimezone(UTC) >= segment.started_at.astimezone(UTC) for line in taken):
                says.append(_Say(word, reached[0], segment.started_at, reached[1]))
        return says

    def _note_active(
        self,
        key: str,
        kind_token: str,
        continued: str | None,
        instructed_at: datetime,
        completed_at: datetime,
        seen_at: datetime,
    ) -> None:
        """按 UTC 窗口清理过期续话活跃区间，本轮是合法本支词的「续话」时登记（同一个词只留一条）并落盘。"""
        before = list(self._active)
        if not self._prune_active(seen_at, persist=False):
            logger.warning("ignored active span maintenance with naive seen_at for turn %s", key)
            return
        if kind_token == self._continued and continued is not None:
            record = _continued_record(
                key, continued, instructed_at, completed_at, seen_at, lane=self.said.lane, window=self.doing_now_seconds
            )
            if record is not None:
                self._active = _remembered(self._active, record)
        if self._active != before:
            _save_active(self.log, self._active)

    def _prune_active(self, seen_at: datetime, *, persist: bool = True) -> bool:
        """按 UTC 窗口清掉最后所见早于 ``seen_at`` 往前一个窗口的续话活跃区间；``seen_at`` 没带时区时不动、返回 False。"""
        if seen_at.utcoffset() is None:
            return False
        cutoff = seen_at.astimezone(UTC) - timedelta(seconds=self.doing_now_seconds)
        kept = [item for item in self._active if item.last_seen.astimezone(UTC) >= cutoff]
        changed = len(kept) != len(self._active)
        self._active = kept
        if persist and changed:
            _save_active(self.log, self._active)
        return True

    def _material_of(self, day: date) -> _Material:
        weights, gates = self.weights.days(), self.gate.days()
        earlier_gates = [item for item in gates if item < day]
        # 最新一份坏了会往前退：盘上每一份都进记号，退到的那份被重写也认得出
        weight_prints = tuple(_file_fingerprint(self.weights.path(item)) for item in weights)
        gate_prints = tuple(_file_fingerprint(self.gate.path(item)) for item in earlier_gates)
        concepts_print = _concepts_fingerprint(self.concepts.directory) if weights else ()
        marker: _MaterialMarker = (day, weight_prints, gate_prints, concepts_print)
        # 指纹取不到（stat 失败、目录读异常）时这一轮不信缓存
        trusted = concepts_print is not None and all(item[1] != -1 for item in (*weight_prints, *gate_prints))
        if not trusted or self._material is None or self._material.marker != marker:
            table = self.weights.latest()
            parents: Mapping[str, Collection[str]] = {}
            if table is not None:
                parents = parents_of(self.concepts.read_all())
            found = self.gate.latest(before=day)
            gate = starting_table(self.rules) if found is None else found.table
            self._material = _Material(marker, table, parents, gate, None if found is None else found.day)
        return self._material

    def _events(
        self, day: date, parents: Mapping[str, Collection[str]], *, resolve: Callable[[str], str] | None
    ) -> tuple[Event, ...]:
        days = (day - timedelta(days=1), day)
        try:
            rows, (tree, chains) = self.unsealed.worded(), self.reader.read_days(days, resolve=resolve)
        except Exception:
            # 正赶上归约在删判断（列目录时判断消失、账本条目消失）：先读没落树的、再读树，整个重来一次
            rows, (tree, chains) = self.unsealed.worded(), self.reader.read_days(days, resolve=resolve)
        return today_events(rows, tree, chains, resolve=resolve, parents=parents, days=days)

    def _done(self, day: date) -> set[tuple[str, int]]:
        if day not in self._recorded:
            self._recorded = {kept: found for kept, found in self._recorded.items() if kept >= day - timedelta(days=1)}
            read = self.log.read(day)
            if not read.found:
                self.log.start(day)
            self._recorded[day] = {(line.word, line.segment) for line in read.lines}
        return self._recorded[day]


def _continued_record(
    key: str, word: str, instructed_at: datetime, completed_at: datetime, seen_at: datetime, *, lane: str, window: int
) -> _ActiveRecord | None:
    """「续话」所续的是本支的词、起止时刻带时区且不超前 ``seen_at`` 超过容差（轻微前倾 ``<= 60s`` 安全夹回 ``seen_utc``）、
    结束还在窗口内时给出要登记的活跃区间；不是本支的词、已过窗口给 ``None``，时刻不对另写一条 warning。"""
    if not is_word(word) or lane_of_token(word).value != lane:
        return None
    if instructed_at.utcoffset() is None or completed_at.utcoffset() is None:
        logger.warning("ignored active span with naive timestamp for turn %s", key)
        return None
    seen_utc = seen_at.astimezone(UTC)
    max_utc = seen_utc + _ACTIVE_FUTURE_SLACK
    start_utc, end_utc = instructed_at.astimezone(UTC), completed_at.astimezone(UTC)
    if end_utc < start_utc or start_utc > max_utc or end_utc > max_utc:
        logger.warning(
            "ignored active span with invalid timestamps for turn %s (start=%s, end=%s, seen=%s)",
            key, instructed_at.isoformat(), completed_at.isoformat(), seen_at.isoformat(),
        )  # fmt: skip
        return None
    if end_utc < seen_utc - timedelta(seconds=window):
        return None
    return _ActiveRecord(
        word, seen_utc if start_utc > seen_utc else instructed_at, seen_utc if end_utc > seen_utc else completed_at
    )


def _active_location(log: object) -> tuple[Path, Path] | None:
    root, directory = getattr(log, "root", None), getattr(log, "directory", None)
    if isinstance(root, (str, Path)) and isinstance(directory, (str, Path)):
        return Path(root), Path(directory) / _ACTIVE_FILENAME
    return None


def _decode_active(entry: object, *, lane: str) -> _ActiveRecord | None:
    if not isinstance(entry, dict):
        return None
    word, start_raw, end_raw = entry.get("word"), entry.get("started_at"), entry.get("last_seen")
    if not (isinstance(word, str) and isinstance(start_raw, str) and isinstance(end_raw, str)):
        return None
    if not is_word(word) or lane_of_token(word).value != lane:
        return None
    try:
        started, ended = datetime.fromisoformat(start_raw), datetime.fromisoformat(end_raw)
    except ValueError:
        return None
    if started.utcoffset() is None or ended.utcoffset() is None or ended.astimezone(UTC) < started.astimezone(UTC):
        return None
    return _ActiveRecord(word, started, ended)


def _load_active(log: object, *, lane: str) -> list[_ActiveRecord]:
    if (location := _active_location(log)) is None:
        return []
    root, path = location
    try:
        raw = json.loads(read_regular_bytes(path, artifact_root=root, max_bytes=_ACTIVE_MAX_BYTES).decode("utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError, UnicodeDecodeError, DurablePathIntegrityError) as exc:
        logger.warning("ignored unreadable active spans %s: %s", path, exc)
        return []
    items = raw.get("spans") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        logger.warning("ignored malformed active spans %s", path)
        return []
    loaded: list[_ActiveRecord] = []
    for entry in items:
        if (record := _decode_active(entry, lane=lane)) is None:
            logger.warning("ignored malformed active span entry in %s", path)
        else:
            loaded = _remembered(loaded, record)
    return loaded


def _save_active(log: object, active: Sequence[_ActiveRecord]) -> None:
    if (location := _active_location(log)) is None:
        return
    root, path = location
    try:
        if not active:
            durable_unlink(path, artifact_root=root)
            return
        spans = [{"word": x.word, "started_at": x.started_at.isoformat(), "last_seen": x.last_seen.isoformat()} for x in active]  # fmt: skip
        encoded = (json.dumps({"spans": spans}, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        atomic_replace_bytes(path, encoded, artifact_root=root)
    except (OSError, DurablePathIntegrityError) as exc:
        logger.warning("active spans %s were not saved: %s", path, exc)


def _remembered(active: Sequence[_ActiveRecord], record: _ActiveRecord) -> list[_ActiveRecord]:
    """登记一段续话活跃区间：同一个原始词只留一条（最后所见更晚的；一样晚留开始更早的），最多留 ``_MAX_ACTIVE_SPANS`` 个词。"""
    kept: dict[str, _ActiveRecord] = {}
    for item in (*active, record):
        held = kept.get(item.word)
        if held is None or _fresher(item, held):
            kept[item.word] = item
    return sorted(kept.values(), key=lambda item: item.last_seen.astimezone(UTC))[-_MAX_ACTIVE_SPANS:]


def _fresher(item: _ActiveRecord, held: _ActiveRecord) -> bool:
    seen, held_seen = item.last_seen.astimezone(UTC), held.last_seen.astimezone(UTC)
    return seen > held_seen if seen != held_seen else item.started_at.astimezone(UTC) < held.started_at.astimezone(UTC)


def _skewed_active_spans(events: Sequence[Event], seen_utc: datetime, slack_utc: datetime) -> tuple[ActiveSpan, ...]:
    """把落在 ``(seen_utc, seen_utc + 60s]`` 轻微正向时钟抖动内的有词事件夹回 ``seen_utc``，供 ``doing_now`` 拦截。"""
    return tuple(
        ActiveSpan(ev.word, seen_utc, seen_utc, ev.parents)
        for ev in events
        if ev.word is not None
        and seen_utc < ev.started_at.astimezone(UTC) <= slack_utc
        and ev.last_seen.astimezone(UTC) <= slack_utc
    )


def _active_spans(
    active: Sequence[_ActiveRecord],
    parents: Mapping[str, Collection[str]],
    *,
    resolve: Callable[[str], str] | None,
    lane: str,
) -> tuple[ActiveSpan, ...]:
    """把有效续话活跃区间按这一轮的词表换算成活着的上级词，构造成只供 ``doing_now`` 使用的 ``ActiveSpan``。"""
    spans: list[ActiveSpan] = []
    for item in active:
        word = item.word if resolve is None else resolve(item.word)
        if not is_word(word) or lane_of_token(word).value != lane:
            continue
        above = tuple(sorted({parent for parent in parents.get(word, ()) if parent and parent != word}))
        spans.append(ActiveSpan(word, item.started_at, item.last_seen, above))
    return tuple(spans)


def _opportunities(
    kinds: BehaviorKindStore, lane: str, zone: tzinfo, day: date, says: Sequence[_Say], daily_limit: int | None
) -> list[OpenOpportunity]:
    """这一轮该挂着的全部机会：每一条的话是这一支词表里这个活着的词的提醒句（裁定 101），取不到（词删了）的不挂；
    请求身份交给出口在锁内按段锚定并分配（裁定 133）。"""
    if not says:
        return []
    vocabulary = kinds.read()
    deadline = datetime.combine(day + timedelta(days=1), time(0), tzinfo=zone)
    rows: list[OpenOpportunity] = []
    for say in says:
        if (word_id := ClassId.parse(say.word)) not in vocabulary:
            continue
        rows.append(
            OpenOpportunity(
                lane, day, say.word, reminder_sentence(vocabulary.get(word_id)), deadline,
                say.reached_at, say.segment_started_at, daily_limit, 1, say.confidence,
            )
        )  # fmt: skip
    return rows


def _file_fingerprint(path: Path) -> _FileFingerprint:
    """盘上文件的轻量指纹：``(文件名, st_mtime_ns, st_size, st_ino)``，捕获同日原子替换与原地改写。"""
    try:
        stat = os.lstat(path)
    except OSError:
        return (path.name, -1, -1, -1)
    return (path.name, stat.st_mtime_ns, stat.st_size, stat.st_ino)


def _concepts_fingerprint(directory: Path) -> tuple[_FileFingerprint, ...] | None:
    """概念目录下全部概念文件与 ``.vocabulary-version`` 的轻量指纹；目录不存在返回空元组，读异常返回 ``None`` 触发重读。"""
    try:
        entries = list(os.scandir(directory))
    except FileNotFoundError:
        return ()
    except OSError:
        return None
    found: list[_FileFingerprint] = []
    for entry in entries:
        if entry.name != SYNCED_FILENAME and not entry.name.endswith(".md"):
            continue
        try:
            stat = entry.stat(follow_symlinks=False)
        except OSError:
            return None
        found.append((entry.name, stat.st_mtime_ns, stat.st_size, stat.st_ino))
    found.sort()
    return tuple(found)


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
        doing_now_seconds=config.foresight.doing_now_seconds,
    )


__all__ = ["DaytimeGate", "WordedJudgements", "build_daytime_gate", "today_events"]
