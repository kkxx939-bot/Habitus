"""换代里"提醒表"那一步要的材料怎么搬：这一代的序列、语义树一步交出的概念集（上下级）、当地日历、盘上的权重表和提醒表记录 → ``scene.weights`` 算出每一天的账和当晚的提醒表 → 一天一份写盘。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import Any

from habitus.conditions import DayTypeCalendar
from habitus.runtime.daytime_log import DaytimeLog
from habitus.runtime.foresight_feedback import FeedbackLog
from habitus.runtime.foresight_said import SaidLog
from habitus.runtime.generation_gate_evidence import (
    GateCache,
    GateRun,
    compute_said_digest,
    compute_said_evidence,
    compute_table_digest,
)
from habitus.runtime.generation_gate_replay import (
    FEEDBACK_REPLAY_DAYS,
    MAX_PENDING_REPLAY_DAYS,
    read_replay_states,
    run_refresh,
)
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.weights import LaneHistory, WeightsConfig, day_calendar
from habitus.scene.weights.daytime import empty_reconciliation, reconcile
from habitus.scene.weights.gate_day import GateDay, SettledDay, settle_day
from habitus.scene.weights.gate_model import GateRules, GateTable, SaidFeedback, SaidMoment
from habitus.scene.weights.gate_store import GateStore, GateStoreError
from habitus.scene.weights.model import WeightTable
from habitus.scene.weights.store import WeightStore, WeightStoreError
from habitus.series import EventSeries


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
        self._cache: GateCache | None = None

    def refresh(
        self, series: EventSeries, concepts: ConceptSet, calendar: DayTypeCalendar, *, yesterday: date
    ) -> GateRun:
        # TODO(BHV-PHYSICAL-LATE-001): 某一天的提醒表算完以后才送到的物理数据不会让那一天的记录重算。
        cache = GateCache(self.store)
        self._cache = cache
        try:
            return run_refresh(self, series, concepts, calendar, yesterday=yesterday, cache=cache)
        finally:
            self._cache = None

    def _store_days(self) -> tuple[date, ...]:
        return self.store.days() if self._cache is None else self._cache.days()

    def _preserved_record(self, day: date) -> GateDay | None:
        if self._cache is not None:
            return self._cache.read(day)
        try:
            return self.store.read(day)
        except (GateStoreError, OSError):
            return None

    def _latest_preserved(self, *, before: date | None = None) -> GateDay | None:
        for day in reversed(self._store_days()):
            if before is not None and day >= before:
                continue
            record = self._preserved_record(day)
            if record is not None:
                return record
        return None

    def _latest_weight(self, *, before: date) -> WeightTable | None:
        for day in reversed(self.weights.days()):
            if day >= before:
                continue
            try:
                return self.weights.read(day)
            except (WeightStoreError, OSError):
                continue
        return None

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
        carried_input: GateTable | None = None,
        bypassed_digest: str | None = None,
        previous_evidence_counts: tuple[int, int] | None = None,
    ) -> SettledDay | None:
        table = None
        if prefer_existing_table:
            existing = self._preserved_record(day)
            if existing is not None:
                try:
                    table = self.weights.read(existing.table_through)
                except (WeightStoreError, OSError):
                    table = None
        if table is None:
            table = self._latest_weight(before=day)
        if table is None:
            return None
        if table.through != day - timedelta(days=1):
            earlier.append(day)
        events = [event for event in history.events if abs((event.day - day).days) <= 1]
        said_digest, said_count, closing_count = compute_said_evidence(said, feedback)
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
            said_digest=said_digest,
            previous_digest=None if previous is None else compute_table_digest(last),
            carried_input=carried_input,
            bypassed_digest=bypassed_digest,
            evidence_counts=(said_count, closing_count) if said_count > 0 else None,
            previous_evidence_counts=None if previous is None else previous_evidence_counts,
        )
        self.store.write(settled.record)
        if self._cache is not None:
            self._cache.put(settled.record)
        return settled

    def prune(self, yesterday: date, kept_days: int) -> None:
        """提醒表记录、白天的文件里早于 ``yesterday − kept_days`` 的删掉（最晚一份读得出的提醒表记录不删；接了补证回放时
        提醒表至少留 ``FEEDBACK_REPLAY_DAYS + 1`` 天保住前序基线，存在未完成或不可读回放检查点时按上限保盘）；"说了"的流水不清。"""

        gate_kept = max(kept_days, FEEDBACK_REPLAY_DAYS + 1) if self.feedback is not None else kept_days
        states, corrupt_replay, io_error_replay = read_replay_states(self.store)
        raw_pending = states[0] if states else None
        if corrupt_replay or io_error_replay:
            gate_kept = max(gate_kept, MAX_PENDING_REPLAY_DAYS)
        elif raw_pending is not None and raw_pending.from_day <= yesterday:
            gate_kept = max(gate_kept, min((yesterday - raw_pending.from_day).days, MAX_PENDING_REPLAY_DAYS))
        self.store.prune(yesterday, gate_kept)
        if self.daytime is not None:
            self.daytime.prune(yesterday, kept_days)

    def _reconcile(self, record: GateDay) -> dict[str, Any]:
        if self.daytime is None:
            return empty_reconciliation()
        read = self.daytime.read(record.day)
        return reconcile(read.lines, read.unreadable, record) if read.found else empty_reconciliation()


__all__ = [
    "FEEDBACK_REPLAY_DAYS",
    "MAX_PENDING_REPLAY_DAYS",
    "GateRun",
    "LaneGate",
    "compute_said_digest",
    "compute_said_evidence",
    "compute_table_digest",
]
