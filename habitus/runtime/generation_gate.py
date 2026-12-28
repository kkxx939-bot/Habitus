"""换代里"提醒表"那一步要的材料怎么搬（裁定 128）：这一代的序列、语义树一步交出的概念集（上下级）、当地日历、盘上的权重表
和提醒表记录 → ``scene.weights`` 算出每一天的账和当晚的提醒表 → 一天一份写盘。算法全在 ``scene.weights``，这里只取材料、调用、
落盘。

- 算哪几天：盘上最晚一份读得出的记录的后一天起到昨天，每一天一份（漏掉的日子在这里补上）；一份都没有、或最晚一份就是昨天，
  只算昨天（同一天重算整份盖掉）。
- 上一晚的表：日子严格早于要算的第一天的最晚一份读得出的记录；一份都没有用起步表。之后每算成一天，下一天接它。
- 某一天用哪张权重表：盘上截止日早于那一天的最晚一张；没有就那一天不算、不写，数进"没有表的日子"，线和状态原样带到下一天；
  截止日不是前一天的照算，数进"用了更早的表的日子"。
- 规矩（``rules``）由组合根按启动时读到的配置给一份，这一次补算的每一天都用它。
- "说了"（裁定 129、130）：接了这一支的流水（``said``，组合根注入，只读）就用和算权重表一步同一份读法（``runtime.said_days``）
  只读这一代要算的那几天：切段用的事按它标出被提醒才做的（``lane_history``；某一天哪一次被标只看那一天的事和那一天的
  "说了"，``settle_day`` 只切开始在要算那一天的那些次，所以这几天的流水就够，标出的和算权重表一步同一批），要算的那一天的
  ``{词: [(到线时刻, 取走时刻), …]}`` 交给 ``settle_day``；补算几天每天用各自那一天的；没接、或那一天没有文件就是空的；要算的
  某一天整份读不了也按空的算、照算照写（别的日子不受影响），天数进报告 ``said.failed_days``——不然一个坏文件会让这一步每一代
  停在同一天。要算的那几天里读不出的行数进报告 ``said.unreadable``；没有能用的权重表、那一天不算的，那一天流水里读得出的
  行数进 ``said.no_table``（不回头补算）。
- 晚到显式反馈回放（P7a）：出口允许时限后 24 小时补证，换代在 ``FEEDBACK_REPLAY_DAYS = 2`` 回望窗内探测已结算日的终结显式反馈
  （``正`` / ``负`` / ``已做``），按原结算权重表严格检验是否改变了段级裁决结果或缺失「负」冷却/偏移；若确由晚到反馈引发变化，
  自动从最早受影响日顺推重算并向后传播状态（无新反馈或仅配置变更时不误重写）；若回放日反馈文件读盘失败（``OSError``），记入
  ``said.failed_days`` 并保留原记录不以空反馈覆写。
- 对账：算出的每一天顺带读那一天白天判的文件（``daytime``，组合根注入；没接、或那一天没有白天的文件，数都是 0），按落在
  晚上算的哪一段对，几天的数加在一起进这一步的报告（``daytime``）；白天的文件不改写。
- 按天数清：白天的文件和提醒表记录一起清（``prune``），由换代在这一代写成以后调（``runtime.generation_runner``），这一步不清；
  "说了"的流水不清（标记每晚要全部历史的，裁定 130）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from habitus.conditions import DayTypeCalendar
from habitus.runtime.daytime_log import DaytimeLog
from habitus.runtime.foresight_feedback import FeedbackLog
from habitus.runtime.foresight_said import SaidLog
from habitus.runtime.generation_weights import parents_of
from habitus.runtime.said_days import read_said
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.weights import LaneHistory, WeightsConfig, day_calendar, lane_history
from habitus.scene.weights.daytime import add_reconciliation, empty_reconciliation, reconcile
from habitus.scene.weights.gate_day import GateDay, SettledDay, settle_day, tally
from habitus.scene.weights.gate_facts import gate_facts_of_day
from habitus.scene.weights.gate_model import (
    CLOSING_POLARITIES,
    GateRules,
    GateTable,
    SaidFeedback,
    SaidMoment,
    resolve_feedback,
    starting_table,
)
from habitus.scene.weights.gate_store import GateStore, GateStoreError
from habitus.scene.weights.model import Answer
from habitus.scene.weights.moments import cut_day
from habitus.scene.weights.store import WeightStore, WeightStoreError
from habitus.series import EventSeries


@dataclass(frozen=True)
class GateRun:
    """这一代算出来的：算了的每一天、没有表的日子、用了更早的表的日子，这几天白天记的到线对账的数，"说了"的流水里读不出的
    行数、没算的日子里的行数和要算的日子里整份读不了的天数。"""

    days: tuple[SettledDay, ...]
    no_table_days: tuple[date, ...]
    earlier_table_days: tuple[date, ...]
    daytime: dict[str, Any] = field(default_factory=empty_reconciliation)
    said_unreadable: int = 0
    said_no_table: int = 0
    said_failed_days: int = 0

    def report(self) -> dict[str, object]:
        """这一步的报告：只有数与日子，不带词和信息的文字（进本地报告，也压平进 span）。"""

        computed = [item.record.day for item in self.days]
        counted = tally(self.days)
        said = {
            **counted["said"],
            "unreadable": self.said_unreadable,
            "failed_days": self.said_failed_days,
            "no_table": self.said_no_table,
        }
        return {
            "days": {
                "count": len(computed),
                "first": computed[0].isoformat() if computed else None,
                "last": computed[-1].isoformat() if computed else None,
            },
            "no_table_days": len(self.no_table_days),
            "earlier_table_days": len(self.earlier_table_days),
            **counted,
            "said": said,
            "daytime": self.daytime,
        }


#: 出口补证窗口（24h）对应的已结算日回望天数：发现新到达显式反馈改变既有结算结果时，从受影响最早一天顺推重算。
FEEDBACK_REPLAY_DAYS = 2


class LaneGate:
    """一支的提醒表：``weights`` 是这一支的权重表存储（只读），``store`` 是提醒表记录的存储，数值与规矩由组合根抄好；
    ``daytime`` 是这一支白天判的文件、``said`` 是这一支"说了"的流水、``feedback`` 是审计反馈流水（都只读；没接是 None）。"""

    def __init__(
        self,
        weights: WeightStore,
        store: GateStore,
        config: WeightsConfig,
        rules: GateRules,
        daytime: DaytimeLog | None = None,
        said: SaidLog | None = None,
        feedback: FeedbackLog | None = None,
    ) -> None:
        if weights.lane != store.lane:
            raise ValueError("the weight tables and the gate records must belong to the same lane")
        self.weights, self.store, self.config, self.rules = weights, store, config, rules
        self.daytime = daytime
        self.said = said
        self.feedback = feedback

    def refresh(
        self, series: EventSeries, concepts: ConceptSet, calendar: DayTypeCalendar, *, yesterday: date
    ) -> GateRun:
        # TODO(BHV-PHYSICAL-LATE-001): 某一天的提醒表算完以后才送到的物理数据不会让那一天的记录重算。
        latest = self.store.latest()
        original_first = yesterday if latest is None else min(latest.day + timedelta(days=1), yesterday)
        first, probe_failed = self._replay_first(series, concepts, calendar, original_first, yesterday)
        days = [first + timedelta(days=offset) for offset in range((yesterday - first).days + 1)]
        said = read_said(self.said, days, feedback=self.feedback)
        history = lane_history(
            series, lane=self.store.lane, parents=parents_of(concepts), calendar=calendar,
            said=said.moments, window_seconds=self.config.merge_window_seconds, feedback=said.feedback,
        )  # fmt: skip
        found = self.store.latest(before=first)
        last, previous = (starting_table(self.rules), None) if found is None else (found.table, found.day)
        settled: list[SettledDay] = []
        missing: list[date] = []
        earlier: list[date] = []
        reconciled, no_table = empty_reconciliation(), 0
        failed_io = set(said.failed) | set(said.feedback_failed)
        for day in days:
            if day < original_first and day in failed_io and (preserved := self._preserved_record(day)) is not None:
                last, previous = preserved.table, day
                continue
            one = self._settle(
                history, calendar, day, last, previous, earlier, said.of(day),
                feedback=said.feedback_of(day), prefer_existing_table=day < original_first,
            )  # fmt: skip
            if one is None:
                missing.append(day)
                no_table += sum(len(moments) for moments in said.of(day).values())
            else:
                settled.append(one)
                reconciled = add_reconciliation(reconciled, self._reconcile(one.record))
                last, previous = one.record.table, day
        return GateRun(
            tuple(settled), tuple(missing), tuple(earlier), reconciled,
            said.unreadable_on(days), no_table, len(failed_io | probe_failed),
        )  # fmt: skip

    def _preserved_record(self, day: date) -> GateDay | None:
        try:
            return self.store.read(day)
        except GateStoreError:
            return None

    def _replay_first(
        self,
        series: EventSeries,
        concepts: ConceptSet,
        calendar: DayTypeCalendar,
        first: date,
        yesterday: date,
    ) -> tuple[date, set[date]]:
        """检查补证回望窗内已结算的日子：仅在终结显式反馈改变了结算结果时回拨起始日，并汇总探测阶段读盘错误。"""

        if self.feedback is None or self.said is None:
            return first, set()
        floor = yesterday - timedelta(days=FEEDBACK_REPLAY_DAYS)
        candidates = [day for day in self.store.days() if floor <= day < first]
        if not candidates:
            return first, set()
        probe_said = read_said(self.said, candidates, feedback=self.feedback)
        probe_failed = set(probe_said.failed) | set(probe_said.feedback_failed)
        active = [
            day
            for day in candidates
            if day not in probe_failed
            and any(
                item.polarity in CLOSING_POLARITIES
                for responses in probe_said.feedback_of(day).values()
                for group in responses
                for item in group
            )
        ]
        if not active:
            return first, probe_failed
        history = lane_history(
            series,
            lane=self.store.lane,
            parents=parents_of(concepts),
            calendar=calendar,
            said=probe_said.moments,
            window_seconds=self.config.merge_window_seconds,
            feedback=probe_said.feedback,
        )
        for day in active:
            if self._day_changed_by_feedback(history, calendar, day, probe_said):
                return day, probe_failed
        return first, probe_failed

    def _day_changed_by_feedback(
        self, history: LaneHistory, calendar: DayTypeCalendar, day: date, probe_said: Any
    ) -> bool:
        existing = self._preserved_record(day)
        if existing is None:
            return False
        try:
            table = self.weights.read(existing.table_through)
        except WeightStoreError:
            return False
        prev = self.store.latest(before=day)
        last_table, prev_day = (starting_table(self.rules), None) if prev is None else (prev.table, prev.day)
        events = [event for event in history.events if abs((event.day - day).days) <= 1]
        day_cal = day_calendar(day, calendar)
        day_said, day_fb = probe_said.of(day), probe_said.feedback_of(day)
        recomputed = settle_day(
            table, events, day_cal, history.unseen, self.config, self.rules, last_table, prev_day, day_said, feedback=day_fb
        ).record
        if _feedback_segment_signature(recomputed) != _feedback_segment_signature(existing):
            return True
        facts = gate_facts_of_day(table, cut_day(table, events, day_cal, history.unseen, self.config), day_said, feedback=day_fb)
        return _missing_reject_effect(existing, recomputed, last_table, facts, day, self.rules)

    def _settle(
        self,
        history: LaneHistory,
        calendar: DayTypeCalendar,
        day: date,
        last: GateTable,
        previous: date | None,
        earlier: list[date],
        said: Mapping[str, Sequence[SaidMoment]],
        *,
        feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]] | None = None,
        prefer_existing_table: bool = False,
    ) -> SettledDay | None:
        """算一天、写盘；那一天没有能用的权重表是 None（不算不写）。"""

        table = None
        if prefer_existing_table:
            existing = self._preserved_record(day)
            if existing is not None:
                try:
                    table = self.weights.read(existing.table_through)
                except WeightStoreError:
                    table = None
        if table is None:
            table = self.weights.latest(before=day)
        if table is None:
            return None
        if table.through != day - timedelta(days=1):
            earlier.append(day)
        events = [event for event in history.events if abs((event.day - day).days) <= 1]
        settled = settle_day(
            table,
            events,
            day_calendar(day, calendar),
            history.unseen,
            self.config,
            self.rules,
            last,
            previous,
            said,
            feedback=feedback,
        )
        self.store.write(settled.record)
        return settled

    def prune(self, yesterday: date, kept_days: int) -> None:
        """提醒表记录、白天的文件里早于 ``yesterday − kept_days`` 的删掉（最晚一份读得出的提醒表记录不删）；"说了"的流水
        不清（裁定 130）。"""

        self.store.prune(yesterday, kept_days)
        if self.daytime is not None:
            self.daytime.prune(yesterday, kept_days)

    def _reconcile(self, record: GateDay) -> dict[str, Any]:
        if self.daytime is None:
            return empty_reconciliation()
        read = self.daytime.read(record.day)
        return reconcile(read.lines, read.unreadable, record) if read.found else empty_reconciliation()


def _feedback_segment_signature(record: GateDay) -> list[tuple[object, ...]]:
    """段级反馈敏感签名（独立于 target / offset_step / offset_cap 变更，仅捕捉反馈驱动的结果与计分变化）。"""

    return [(s.word, s.number, s.result, s.counted, s.said_after_start) for s in record.segments]


def _missing_reject_effect(
    existing: GateDay, recomputed: GateDay, last_table: GateTable, facts: Any, day: date, rules: GateRules
) -> bool:
    """检查是否存在有效「负」反馈（挂段或未挂段）在旧记录中尚未体现冷却或偏移抬升。"""

    rejected_words: set[str] = set()
    for seg in facts.segments:
        if not seg.said or (seg.answer is Answer.DONE and seg.said_after_start):
            continue
        eff = resolve_feedback(seg.feedback, behavior_done=seg.answer, ended_at=seg.ended_at)
        if eff is not None and eff.polarity == "负":
            rejected_words.add(seg.word)
    for word, responses in facts.unplaced_feedback:
        eff = resolve_feedback(responses, behavior_done=Answer.UNKNOWN, ended_at=None)
        if eff is not None and eff.polarity == "负":
            rejected_words.add(word)
    for word in rejected_words:
        ex_gate = existing.table.gate_of(word)
        if rules.reject_cooldown_days > 0:
            want_until = day + timedelta(days=rules.reject_cooldown_days)
            if ex_gate.muted_until is None or ex_gate.muted_until < want_until:
                return True
        elif recomputed.table.gate_of(word).offset > ex_gate.offset and ex_gate.offset <= last_table.gate_of(word).offset:
            return True
    return False


__all__ = ["FEEDBACK_REPLAY_DAYS", "GateRun", "LaneGate"]
