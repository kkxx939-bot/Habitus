"""换代里"提醒表"那一步要的材料怎么搬：这一代的序列、语义树一步交出的概念集（上下级）、当地日历、盘上的权重表和提醒表记录 → ``scene.weights`` 算出每一天的账和当晚的提醒表 → 一天一份写盘。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, timedelta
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
from habitus.scene.weights.gate_model import (
    CLOSING_POLARITIES,
    GateRules,
    GateTable,
    SaidFeedback,
    SaidMoment,
    WordGate,
    starting_table,
)
from habitus.scene.weights.gate_store import GateStore, GateStoreError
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
        first, probe_failed = self._replay_first(original_first, yesterday)
        days = [first + timedelta(days=offset) for offset in range((yesterday - first).days + 1)]
        said = read_said(self.said, days, feedback=self.feedback)
        history = lane_history(
            series, lane=self.store.lane, parents=parents_of(concepts), calendar=calendar,
            said=said.moments, window_seconds=self.config.merge_window_seconds, feedback=said.feedback,
        )  # fmt: skip
        found = self.store.latest(before=first)
        last, previous = (starting_table(self.rules), None) if found is None else (found.table, found.day)
        old_tables: dict[date, GateTable] = {} if found is None else {found.day: found.table}
        for day in days:
            if (existing := self._preserved_record(day)) is not None:
                old_tables[day] = existing.table
        settled: list[SettledDay] = []
        missing: list[date] = []
        earlier: list[date] = []
        reconciled, no_table = empty_reconciliation(), 0
        failed_io = set(said.failed) | set(said.feedback_failed)
        for day in days:
            if day in failed_io and (preserved := self._preserved_record(day)) is not None:
                old_prev = self._old_previous_table(preserved, old_tables)
                last = _merge_preserved_table(last, preserved.table, old_prev, day, self.rules)
                previous = day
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

    def _old_previous_table(self, preserved: GateDay, old_tables: Mapping[date, GateTable]) -> GateTable:
        if preserved.previous is None:
            return starting_table(self.rules)
        if preserved.previous in old_tables:
            return old_tables[preserved.previous]
        prior = self._preserved_record(preserved.previous)
        return starting_table(self.rules) if prior is None else prior.table

    def _replay_first(self, first: date, yesterday: date) -> tuple[date, set[date]]:
        """检查补证回望窗内已结算的日子：仅在"说了"或终结显式反馈指纹变化且基线完整时回拨起始日，并汇总探测阶段读盘错误。"""

        if self.feedback is None or self.said is None:
            return first, set()
        floor = yesterday - timedelta(days=FEEDBACK_REPLAY_DAYS)
        candidates = [day for day in self.store.days() if floor <= day < first]
        if not candidates:
            return first, set()
        probe_said = read_said(self.said, candidates, feedback=self.feedback)
        probe_failed = set(probe_said.failed) | set(probe_said.feedback_failed)
        for day in candidates:
            if day in probe_failed:
                continue
            existing = self._preserved_record(day)
            if existing is None or not self._can_replay(day, existing):
                continue
            if compute_said_digest(probe_said.of(day), probe_said.feedback_of(day)) != existing.said_digest:
                return day, probe_failed
        return first, probe_failed

    def _can_replay(self, day: date, existing: GateDay) -> bool:
        try:
            self.weights.read(existing.table_through)
        except WeightStoreError:
            return False
        if existing.previous is not None:
            prev = self.store.latest(before=day)
            if prev is None or prev.day != existing.previous:
                return False
        return True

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
            said_digest=compute_said_digest(said, feedback),
        )
        self.store.write(settled.record)
        return settled

    def prune(self, yesterday: date, kept_days: int) -> None:
        """提醒表记录、白天的文件里早于 ``yesterday − kept_days`` 的删掉（最晚一份读得出的提醒表记录不删；接了补证回放时
        提醒表至少留 ``FEEDBACK_REPLAY_DAYS + 1`` 天保住前序基线）；"说了"的流水不清。"""

        gate_kept = max(kept_days, FEEDBACK_REPLAY_DAYS + 1) if self.feedback is not None else kept_days
        self.store.prune(yesterday, gate_kept)
        if self.daytime is not None:
            self.daytime.prune(yesterday, kept_days)

    def _reconcile(self, record: GateDay) -> dict[str, Any]:
        if self.daytime is None:
            return empty_reconciliation()
        read = self.daytime.read(record.day)
        return reconcile(read.lines, read.unreadable, record) if read.found else empty_reconciliation()


def compute_said_digest(
    said: Mapping[str, Sequence[SaidMoment]],
    feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]] | None = None,
) -> str:
    """计算当日"说了"流水与终结显式反馈（正/负/已做）的规范 SHA-256 指纹，供补证回放精准判变（独立于规矩参数）。"""

    rows: list[list[object]] = []
    for word in sorted(said):
        moments = said[word]
        if not moments:
            continue
        word_fb = () if feedback is None else feedback.get(word, ())
        items: list[list[object]] = []
        for index, (reached, claimed) in enumerate(moments):
            raw_fb = word_fb[index] if index < len(word_fb) else ()
            closing = sorted(
                {
                    (item.polarity, item.source, item.at.astimezone(UTC).isoformat())
                    for item in raw_fb
                    if item.polarity in CLOSING_POLARITIES
                }
            )
            items.append([reached.astimezone(UTC).isoformat(), claimed.astimezone(UTC).isoformat(), closing])
        rows.append([word, items])
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _expired_word(state: WordGate, day: date, cap: float) -> WordGate:
    offset = min(state.offset, cap)
    muted = None if state.muted_until is not None and state.muted_until <= day else state.muted_until
    return WordGate(offset=offset, muted_until=muted)


def _merge_preserved_table(
    last: GateTable, preserved: GateTable, old_prev: GateTable, day: date, rules: GateRules
) -> GateTable:
    if last == old_prev:
        return preserved
    words: dict[str, WordGate] = {}
    for word in sorted(set(last.words) | set(preserved.words)):
        base = _expired_word(old_prev.gate_of(word), day, rules.offset_cap)
        cur = _expired_word(last.gate_of(word), day, rules.offset_cap)
        kept = _expired_word(preserved.gate_of(word), day, rules.offset_cap)
        if kept == base:
            chosen = cur
        elif cur == base:
            chosen = kept
        else:
            muted_candidates = [item for item in (cur.muted_until, kept.muted_until) if item is not None]
            chosen = WordGate(
                offset=min(rules.offset_cap, max(cur.offset, kept.offset)),
                muted_until=max(muted_candidates) if muted_candidates else None,
            )
        if chosen.offset > 0.0 or chosen.muted_until is not None:
            words[word] = chosen
    return GateTable(target=preserved.target, line=preserved.line, words=words)


__all__ = ["FEEDBACK_REPLAY_DAYS", "GateRun", "LaneGate"]
