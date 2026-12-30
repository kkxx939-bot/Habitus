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
from habitus.scene.weights.gate_day import EMPTY_SAID_DIGEST, GateDay, GateReplayState, SettledDay, settle_day, tally
from habitus.scene.weights.gate_model import (
    CLOSING_POLARITIES,
    GateRules,
    GateTable,
    Result,
    SaidFeedback,
    SaidMoment,
    WordGate,
    starting_table,
)
from habitus.scene.weights.gate_store import GateStore, GateStoreError
from habitus.scene.weights.model import Answer, WeightTable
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
#: 存在未解决的读盘失败检查点时，门禁裁剪最多额外保护的天数上限（防止永久坏目录导致历史无限膨胀）。
MAX_PENDING_REPLAY_DAYS = 30


class _GateCache:
    """单次 ``refresh()`` 内的门禁记录快照缓存：每个日期最多读盘一次，避免同一次刷新中途出现瞬时 EIO 导致前序/后继凭空消失。"""

    def __init__(self, store: GateStore) -> None:
        self.store = store
        self._days: tuple[date, ...] | None = None
        self._records: dict[date, GateDay | None] = {}
        self.io_error_days: set[date] = set()

    def days(self) -> tuple[date, ...]:
        if self._days is None:
            self._days = self.store.days()
        return self._days

    def read(self, day: date) -> GateDay | None:
        if day not in self._records:
            try:
                self._records[day] = self.store.read(day)
            except GateStoreError:
                self._records[day] = None
            except OSError:
                self._records[day] = None
                self.io_error_days.add(day)
        return self._records[day]

    def put(self, record: GateDay) -> None:
        self._records[record.day] = record
        self.io_error_days.discard(record.day)
        if self._days is not None and record.day not in self._days:
            self._days = tuple(sorted((*self._days, record.day)))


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
        self._cache: _GateCache | None = None

    def refresh(
        self, series: EventSeries, concepts: ConceptSet, calendar: DayTypeCalendar, *, yesterday: date
    ) -> GateRun:
        # TODO(BHV-PHYSICAL-LATE-001): 某一天的提醒表算完以后才送到的物理数据不会让那一天的记录重算。
        cache = _GateCache(self.store)
        self._cache = cache
        try:
            return self._refresh_cached(series, concepts, calendar, yesterday=yesterday, cache=cache)
        finally:
            self._cache = None

    def _refresh_cached(
        self,
        series: EventSeries,
        concepts: ConceptSet,
        calendar: DayTypeCalendar,
        *,
        yesterday: date,
        cache: _GateCache,
    ) -> GateRun:
        stored_all = self._store_days()
        latest = self._latest_preserved()
        replay_enabled = self.said is not None and self.feedback is not None
        replay_states, corrupt_replay, io_error_replay = (
            self._read_replay_states() if replay_enabled else ((), False, False)
        )
        active_replays = [state for state in replay_states if state.from_day <= yesterday]
        future_replays = [state for state in replay_states if state.from_day > yesterday]
        pending = active_replays[0] if active_replays else None
        future_pending = bool(future_replays)
        preserve_primary = io_error_replay or future_pending
        blocked_newest = [day for day in cache.io_error_days if latest is None or day > latest.day]
        if blocked_newest:
            # 盘上比最新可读记录更新的门禁文件遇瞬时读盘 EIO（非字节损坏）：未知最新门禁基线，严禁凭空起步或覆写；
            # 同步将回放窗内最早已存或可结算/有流水日钉入检查点，避免因提前返回跳过窗口探测而漏掉窗边迟到反馈
            newest = max(blocked_newest)
            window_floor = yesterday - timedelta(days=FEEDBACK_REPLAY_DAYS)
            pin_day = self._earliest_window_pin(newest, window_floor, stored_all)
            if replay_enabled and (pending is None or pin_day < pending.from_day):
                newest_anchor = self._latest_preserved(before=pin_day)
                pin_existing = self._preserved_record(pin_day)
                state = GateReplayState(
                    lane=self.store.lane,
                    from_day=pin_day,
                    base_day=None if newest_anchor is None else newest_anchor.day,
                    base_table=starting_table(self.rules) if newest_anchor is None else newest_anchor.table,
                    old_base_table=None if newest_anchor is None else newest_anchor.table,
                    old_from_table=None if pin_existing is None else pin_existing.table,
                )
                self._persist_checkpoint(state, preserve_primary=preserve_primary)
            return GateRun(
                (),
                (),
                (),
                empty_reconciliation(),
                0,
                0,
                len(cache.io_error_days) + int(corrupt_replay or io_error_replay),
            )
        original_first = yesterday if latest is None else min(latest.day + timedelta(days=1), yesterday)
        replay_first, probe_failed = (
            self._replay_first(original_first, yesterday, pending=pending)
            if replay_enabled
            else (original_first, set())
        )
        first = min(replay_first, pending.from_day) if pending is not None else replay_first
        if pending is None:
            first = self._walk_back_stale_predecessor(first)
        days = [first + timedelta(days=offset) for offset in range((yesterday - first).days + 1)]
        said = read_said(self.said, days, feedback=self.feedback)
        history = lane_history(
            series, lane=self.store.lane, parents=parents_of(concepts), calendar=calendar,
            said=said.moments, window_seconds=self.config.merge_window_seconds, feedback=said.feedback,
        )  # fmt: skip
        old_tables: dict[date, GateTable] = {}
        prev_evidence_counts: tuple[int, int] | None = None
        if pending is not None and first == pending.from_day:
            last, previous = pending.base_table, pending.base_day
            first_rec = self._preserved_record(first)
            if first_rec is not None and first_rec.previous is not None and pending.base_day != first_rec.previous:
                restored_prev = self._preserved_record(first_rec.previous)
                if restored_prev is not None:
                    last, previous = restored_prev.table, restored_prev.day
                    prev_evidence_counts = restored_prev.evidence_counts
                    old_tables[restored_prev.day] = restored_prev.table
            if pending.base_day is not None:
                base_rec = self._preserved_record(pending.base_day)
                if base_rec is None and pending.base_day in cache.io_error_days:
                    # 检查点依赖的前序门禁文件遇瞬时 EIO：无法确认盘上前序是否已前进，暂停本轮回放避免回滚覆盖；
                    # 同时把更早的探测失败日与该前序日钉入检查点，防止次日离窗丢反馈与提前裁权重
                    early_candidates = [pending.base_day, *(d for d in probe_failed if d < original_first)]
                    pin_day = min(early_candidates)
                    if replay_enabled and pin_day < pending.from_day:
                        pin_anchor = self._latest_preserved(before=pin_day)
                        pin_existing = self._preserved_record(pin_day)
                        self._persist_checkpoint(
                            GateReplayState(
                                lane=self.store.lane,
                                from_day=pin_day,
                                base_day=None if pin_anchor is None else pin_anchor.day,
                                base_table=starting_table(self.rules) if pin_anchor is None else pin_anchor.table,
                                old_base_table=None if pin_anchor is None else pin_anchor.table,
                                old_from_table=None if pin_existing is None else pin_existing.table,
                            ),
                            preserve_primary=preserve_primary,
                        )
                    return GateRun(
                        (),
                        (),
                        (),
                        empty_reconciliation(),
                        0,
                        0,
                        len(cache.io_error_days | probe_failed) + int(corrupt_replay or io_error_replay),
                    )
                if base_rec is not None:
                    old_tables[pending.base_day] = base_rec.table
                    if previous == pending.base_day:
                        prev_evidence_counts = base_rec.evidence_counts
                        # 若检查点记录的前序日盘上已前进（例如上次检查点遇 EIO 未读到、前序日已被重算更新），
                        # 必须采用盘上较新前序表而非用过期检查点基线回滚覆盖已确认冷却
                        if base_rec.table != pending.base_table and (
                            pending.old_base_table is None or base_rec.table != pending.old_base_table
                        ):
                            last = base_rec.table
        else:
            found = self._latest_preserved(before=first)
            last, previous = (starting_table(self.rules), None) if found is None else (found.table, found.day)
            if found is not None:
                old_tables[found.day] = found.table
                prev_evidence_counts = found.evidence_counts
        for day in days:
            if (existing := self._preserved_record(day)) is not None:
                old_tables[day] = existing.table
        # 优先使用持久化检查点记录的覆盖前旧基线，避免上次写完 GateDay 后推进检查点崩溃时丢掉覆盖前旧表
        if pending is not None:
            if pending.base_day is not None and pending.old_base_table is not None:
                old_tables[pending.base_day] = pending.old_base_table
            if pending.old_from_table is not None:
                old_tables[pending.from_day] = pending.old_from_table
        replaying = replay_enabled and (first < original_first or pending is not None)
        # 探测失败日必须先于写盘持久化检查点；原 .replay.json 确认字节损坏时用新恢复点覆盖，
        # 若原 .replay.json 遇瞬时读盘 EIO（盘上可能存有更早或更晚的断点日），写入旁路 .replay.fallback.json
        # 保留两份并由 read_replay() 取更早断点日，既不覆盖原检查点也不漏掉新窗边失败日
        failed_probes = sorted(day for day in probe_failed if day < original_first) if replay_enabled else []
        probe_checkpoint: GateReplayState | None = None
        if failed_probes and failed_probes[0] < first and (pending is None or failed_probes[0] < pending.from_day):
            probe_day = failed_probes[0]
            probe_existing = self._preserved_record(probe_day)
            anchor: GateDay | None = None
            anchor_day: date | None = None
            anchor_table = starting_table(self.rules)
            if probe_existing is not None and probe_existing.previous is not None:
                direct_prev = self._preserved_record(probe_existing.previous)
                if direct_prev is not None:
                    anchor = direct_prev
                    anchor_day = direct_prev.day
                    anchor_table = direct_prev.table
                    if self._has_matching_carried_input(probe_existing, compute_table_digest(direct_prev.table)):
                        assert probe_existing.carried_input is not None
                        anchor_table = probe_existing.carried_input
                elif probe_existing.carried_input is not None:
                    anchor_day = probe_existing.previous
                    anchor_table = probe_existing.carried_input
                else:
                    # 直接前序文件暂时缺失：检查点必须回落到缺失前序日，禁止把 probe_day 错挂到更早祖先
                    probe_day = self._walk_back_stale_predecessor(probe_existing.previous)
                    probe_existing = None
                    anchor = self._latest_preserved(before=probe_day)
                    anchor_day = None if anchor is None else anchor.day
                    anchor_table = starting_table(self.rules) if anchor is None else anchor.table
            else:
                probe_day = self._walk_back_stale_predecessor(probe_day)
                anchor = self._latest_preserved(before=probe_day)
                anchor_day = None if anchor is None else anchor.day
                anchor_table = starting_table(self.rules) if anchor is None else anchor.table
            probe_checkpoint = GateReplayState(
                lane=self.store.lane,
                from_day=probe_day,
                base_day=anchor_day,
                base_table=anchor_table,
                old_base_table=anchor_table,
                old_from_table=None if probe_existing is None else probe_existing.table,
            )
            self._persist_checkpoint(probe_checkpoint, preserve_primary=preserve_primary)
        elif replaying and (pending is None or first < pending.from_day):
            self._persist_checkpoint(
                GateReplayState(
                    lane=self.store.lane,
                    from_day=first,
                    base_day=previous,
                    base_table=last,
                    old_base_table=None if previous is None else old_tables.get(previous),
                    old_from_table=old_tables.get(first),
                ),
                preserve_primary=preserve_primary or corrupt_replay,
            )
        settled: list[SettledDay] = []
        settled_days: set[date] = set()
        missing: list[date] = []
        earlier: list[date] = []
        reconciled, no_table = empty_reconciliation(), 0
        failed_io = set(said.failed) | set(said.feedback_failed)
        missing_evidence_days: set[date] = set()
        unreplayable_evidence_days: set[date] = set()
        unresolved: GateReplayState | None = probe_checkpoint
        for index, day in enumerate(days):
            preserved = self._preserved_record(day)
            preserved_bypass: tuple[GateTable, str] | None = None
            missing_previous = (
                preserved is not None
                and preserved.previous is not None
                and preserved.previous != previous
                and self._preserved_record(preserved.previous) is None
            )
            if (
                missing_previous
                and preserved is not None
                and preserved.carried_input is not None
                and preserved.bypassed_digest is not None
                and (previous is None or previous not in settled_days)
            ):
                last = preserved.carried_input
                previous = preserved.previous
                prev_evidence_counts = preserved.previous_evidence_counts
                preserved_bypass = (preserved.carried_input, preserved.bypassed_digest)
            elif (
                preserved is not None
                and previous is not None
                and previous not in settled_days
                and preserved.previous == previous
                and self._has_matching_carried_input(preserved, compute_table_digest(last))
            ):
                assert preserved.carried_input is not None
                last = preserved.carried_input
            old_prev_for_check = None if preserved is None else self._old_previous_table(preserved, old_tables)
            if (
                preserved is not None
                and old_prev_for_check is not None
                and preserved.carried_input is not None
                and self._has_matching_carried_input(preserved, compute_table_digest(old_prev_for_check))
            ):
                old_prev_for_check = preserved.carried_input
            missing_evidence = (
                preserved is not None
                and old_prev_for_check is not None
                and replay_enabled
                and day not in failed_io
                and self._missing_evidence(day, preserved, old_prev_for_check, said.of(day), said.feedback_of(day))
            )
            if missing_evidence:
                missing_evidence_days.add(day)
            transient_io = preserved is not None and (day in failed_io or missing_evidence)
            detached_evidence = (
                preserved is not None
                and not replay_enabled
                and preserved.said_digest != compute_said_digest(said.of(day), said.feedback_of(day))
            )
            unreplayable = (
                preserved is not None
                and not transient_io
                and not detached_evidence
                and (
                    (missing_previous and preserved_bypass is None)
                    or (day < original_first and not self._can_replay(day, preserved, known_previous=previous))
                )
            )
            if preserved is not None and (transient_io or detached_evidence or unreplayable):
                assert old_prev_for_check is not None
                old_prev = old_prev_for_check
                unapplied_evidence = (
                    unreplayable
                    and replay_enabled
                    and day not in failed_io
                    and compute_said_digest(said.of(day), said.feedback_of(day)) != preserved.said_digest
                    and (yesterday - day).days < MAX_PENDING_REPLAY_DAYS
                )
                if unapplied_evidence:
                    unreplayable_evidence_days.add(day)
                # 仅对可恢复的瞬时读盘失败、尚未落地的证据变更或末尾不可重算日钉住检查点；
                # 权重表已永久删除且无新证据变更、后继已吸收保守合并的旧日不再无限钉住检查点，防止裁剪永久泄漏
                if (
                    unresolved is None
                    and replaying
                    and (
                        transient_io
                        or unapplied_evidence
                        or (not corrupt_replay and not preserve_primary and index == len(days) - 1)
                    )
                ):
                    unresolved = GateReplayState(
                        lane=self.store.lane,
                        from_day=day,
                        base_day=previous,
                        base_table=last,
                        old_base_table=old_prev,
                        old_from_table=preserved.table,
                    )
                    self._persist_checkpoint(unresolved, preserve_primary=preserve_primary)
                last = _merge_preserved_table(
                    last,
                    preserved.table,
                    old_prev,
                    day,
                    self.rules,
                    preserved_previous_digest=preserved.previous_digest,
                )
                previous = day
                prev_evidence_counts = preserved.evidence_counts
                continue
            carried_input: GateTable | None = None
            bypassed_digest: str | None = None
            if preserved_bypass is not None:
                carried_input, bypassed_digest = preserved_bypass
            elif previous is not None:
                disk_prev = self._preserved_record(previous)
                if disk_prev is not None:
                    disk_prev_digest = compute_table_digest(disk_prev.table)
                    if disk_prev_digest != compute_table_digest(last):
                        carried_input = last
                        bypassed_digest = disk_prev_digest
            if (
                preserved is not None
                and day < original_first
                and day not in failed_io
                and preserved.previous == previous
                and (
                    previous is None
                    or (
                        preserved.previous_digest is not None
                        and preserved.previous_digest == compute_table_digest(last)
                    )
                )
                and preserved.carried_input == carried_input
                and preserved.bypassed_digest == bypassed_digest
                and preserved.previous_evidence_counts == prev_evidence_counts
                and preserved.said_digest == compute_said_digest(said.of(day), said.feedback_of(day))
            ):
                last, previous = preserved.table, day
                prev_evidence_counts = preserved.evidence_counts
                if (
                    unresolved is None
                    and replaying
                    and not corrupt_replay
                    and not preserve_primary
                    and index + 1 < len(days)
                ):
                    next_day = days[index + 1]
                    self.store.write_replay(
                        GateReplayState(
                            lane=self.store.lane,
                            from_day=next_day,
                            base_day=day,
                            base_table=last,
                            old_base_table=old_tables.get(day),
                            old_from_table=old_tables.get(next_day),
                        )
                    )
                continue
            is_historical = day < original_first or any(stored_day > day for stored_day in stored_all)
            if preserved is None and day in cache.io_error_days:
                if unresolved is None and replay_enabled:
                    unresolved = GateReplayState(
                        lane=self.store.lane,
                        from_day=day,
                        base_day=previous,
                        base_table=last,
                        old_base_table=None if previous is None else old_tables.get(previous),
                        old_from_table=None,
                    )
                    self._persist_checkpoint(unresolved, preserve_primary=preserve_primary)
                continue
            if preserved is None and is_historical and replay_enabled and day not in failed_io:
                later_days = sorted(
                    set(days[index + 1 :]) | {stored_day for stored_day in stored_all if stored_day > day}
                )
                if self._successor_proves_missing_evidence(day, later_days, last, said.of(day), said.feedback_of(day)):
                    missing_evidence_days.add(day)
                    if unresolved is None:
                        unresolved = GateReplayState(
                            lane=self.store.lane,
                            from_day=day,
                            base_day=previous,
                            base_table=last,
                            old_base_table=None if previous is None else old_tables.get(previous),
                            old_from_table=None,
                        )
                        self._persist_checkpoint(unresolved, preserve_primary=preserve_primary)
                    continue
            if preserved is None and day in failed_io and replay_enabled:
                if unresolved is None:
                    # 当天盘上旧记录缺失/损坏且流水 I/O 失败：先钉住检查点，防止次日离窗永久丢反馈
                    unresolved = GateReplayState(
                        lane=self.store.lane,
                        from_day=day,
                        base_day=previous,
                        base_table=last,
                        old_base_table=None if previous is None else old_tables.get(previous),
                        old_from_table=None,
                    )
                    self._persist_checkpoint(unresolved, preserve_primary=preserve_primary)
                if is_historical:
                    # 历史日盘上文件已损坏且流水 I/O 失败：禁止用残缺证据覆盖该日导致冲掉后继完好冷却
                    continue
            one = self._settle(
                history, calendar, day, last, previous, earlier, said.of(day),
                feedback=said.feedback_of(day), prefer_existing_table=is_historical,
                carried_input=carried_input, bypassed_digest=bypassed_digest,
                previous_evidence_counts=prev_evidence_counts,
            )  # fmt: skip
            if one is None:
                missing.append(day)
                no_table += sum(len(moments) for moments in said.of(day).values())
                if unresolved is None and replaying and (yesterday - day).days < MAX_PENDING_REPLAY_DAYS:
                    # 当日因权重快照暂时不可读未能结算：立即钉住检查点，防止后继日继续推进覆盖掉断点日
                    unresolved = GateReplayState(
                        lane=self.store.lane,
                        from_day=day,
                        base_day=previous,
                        base_table=last,
                        old_base_table=None if previous is None else old_tables.get(previous),
                        old_from_table=None if preserved is None else preserved.table,
                    )
                    self._persist_checkpoint(unresolved, preserve_primary=preserve_primary)
            else:
                settled.append(one)
                settled_days.add(day)
                reconciled = add_reconciliation(reconciled, self._reconcile(one.record))
                last, previous = one.record.table, day
                prev_evidence_counts = one.record.evidence_counts
                if (
                    unresolved is None
                    and replaying
                    and not corrupt_replay
                    and not preserve_primary
                    and index + 1 < len(days)
                ):
                    next_day = days[index + 1]
                    self.store.write_replay(
                        GateReplayState(
                            lane=self.store.lane,
                            from_day=next_day,
                            base_day=day,
                            base_table=last,
                            old_base_table=old_tables.get(day),
                            old_from_table=old_tables.get(next_day),
                        )
                    )
        if future_replays and settled and not corrupt_replay and not io_error_replay:
            # 倒退日期刷新若重写了未来检查点依赖的前序日，原地同步刷新各未来检查点基线，避免未来恢复时丢新冷却
            settled_by_day = {item.record.day: item.record.table for item in settled}
            for future_state in future_replays:
                if future_state.base_day is not None and future_state.base_day in settled_by_day:
                    self.store.update_replay_checkpoint(
                        GateReplayState(
                            lane=future_state.lane,
                            from_day=future_state.from_day,
                            base_day=future_state.base_day,
                            base_table=settled_by_day[future_state.base_day],
                            old_base_table=future_state.old_base_table,
                            old_from_table=future_state.old_from_table,
                        )
                    )
        if replaying:
            if unresolved is not None:
                self._persist_checkpoint(unresolved, preserve_primary=preserve_primary)
            elif not missing:
                self.store.clear_readable_replays(not_before=first, not_after=yesterday)
        return GateRun(
            tuple(settled), tuple(missing), tuple(earlier), reconciled,
            said.unreadable_on(days), no_table,
            len(failed_io | probe_failed | missing_evidence_days | unreplayable_evidence_days | cache.io_error_days)
            + int(corrupt_replay or io_error_replay),
        )  # fmt: skip

    def _has_settleable_or_evidenced_day(self, day: date) -> bool:
        try:
            weight_days = self.weights.days()
        except (WeightStoreError, OSError):
            return True
        if any(weight_day < day for weight_day in weight_days):
            return True
        if self.said is not None:
            try:
                said_path = self.said.path(day)
                if said_path.exists() or said_path.is_symlink():
                    return True
            except OSError:
                return True
        if self.feedback is not None:
            try:
                fb_path = self.feedback.path(day)
                if fb_path.exists() or fb_path.is_symlink():
                    return True
            except OSError:
                return True
        return False

    def _earliest_window_pin(self, ceiling: date, window_floor: date, stored_all: tuple[date, ...]) -> date:
        in_window = [d for d in stored_all if window_floor <= d <= ceiling]
        pin_day = in_window[0] if in_window else ceiling
        candidate = window_floor
        while candidate < pin_day:
            if self._has_settleable_or_evidenced_day(candidate):
                return candidate
            candidate += timedelta(days=1)
        return pin_day

    def _persist_checkpoint(self, state: GateReplayState, *, preserve_primary: bool) -> None:
        if preserve_primary:
            self.store.add_replay_checkpoint(state)
        else:
            self.store.write_replay(state)

    def _read_replay_states(self) -> tuple[tuple[GateReplayState, ...], bool, bool]:
        try:
            return self.store.read_replay_states()
        except GateStoreError:
            return (), True, False
        except OSError:
            return (), False, True

    def _read_raw_replay(self) -> tuple[GateReplayState | None, bool, bool]:
        states, corrupt, io_err = self._read_replay_states()
        return (states[0] if states else None), corrupt, io_err

    def _pending_replay(self, yesterday: date) -> GateReplayState | None:
        state, _corrupt, _io_err = self._read_raw_replay()
        if state is None or state.from_day > yesterday:
            return None
        return state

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

    def _old_previous_table(self, preserved: GateDay, old_tables: Mapping[date, GateTable]) -> GateTable:
        if preserved.previous is None:
            return starting_table(self.rules)
        if preserved.previous in old_tables:
            return old_tables[preserved.previous]
        prior = self._preserved_record(preserved.previous)
        return starting_table(self.rules) if prior is None else prior.table

    def _has_matching_carried_input(self, record: GateDay, prev_digest: str) -> bool:
        return (
            record.carried_input is not None
            and record.bypassed_digest is not None
            and record.previous_digest is not None
            and prev_digest == record.bypassed_digest
            and compute_table_digest(record.carried_input) == record.previous_digest
        )

    def _missing_evidence(
        self,
        day: date,
        preserved: GateDay,
        old_prev: GateTable,
        day_said: Mapping[str, Sequence[SaidMoment]],
        day_feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]],
    ) -> bool:
        """判别追加写流水（said/feedback）相对已结算记录是否出现临时缺失、截断或回退，避免回放时抹除或误复活冷却。"""

        full_digest, current_said, current_closing = compute_said_evidence(day_said, day_feedback)
        if full_digest == preserved.said_digest:
            return False
        if preserved.said_digest == EMPTY_SAID_DIGEST:
            return False
        if preserved.evidence_counts is not None:
            old_said, old_closing = preserved.evidence_counts
            return not (
                current_said >= old_said
                and current_closing >= old_closing
                and (current_said > old_said or current_closing > old_closing)
            )
        if full_digest == EMPTY_SAID_DIGEST:
            return True
        preserved_said = sum(1 for item in preserved.segments if item.said)
        if current_said < preserved_said:
            return True
        if current_closing == 0 and current_said <= preserved_said:
            return True
        neg_counts: dict[str, int] = {
            word: sum(1 for group in groups if any(item.polarity == "负" for item in group))
            for word, groups in day_feedback.items()
        }
        done_wrong_counts: dict[str, int] = {}
        for item in preserved.segments:
            if item.said and item.answer is Answer.DONE and item.result is Result.WRONG:
                done_wrong_counts[item.word] = done_wrong_counts.get(item.word, 0) + 1
        for word, needed in done_wrong_counts.items():
            if neg_counts.get(word, 0) < needed:
                return True
        if self.rules.reject_cooldown_days > 0:
            day_cooldown = day + timedelta(days=self.rules.reject_cooldown_days)
            for word, state in preserved.table.words.items():
                if state.muted_until == day_cooldown and old_prev.gate_of(word).muted_until != day_cooldown:
                    if neg_counts.get(word, 0) < 1:
                        return True
        return False

    def _successor_proves_missing_evidence(
        self,
        day: date,
        later_days: Sequence[date],
        base: GateTable,
        day_said: Mapping[str, Sequence[SaidMoment]],
        day_feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]],
    ) -> bool:
        """当 ``day`` 自身盘上门禁文件损坏/缺失需要重建时，借助完好后继记录的 ``previous_evidence_counts``（单调追加计数）
        或仅可能由 ``day`` 产生的冷却判定当前流水是否出现截断/缺失。"""

        _full_digest, current_said, current_closing = compute_said_evidence(day_said, day_feedback)
        for later_day in later_days:
            succ = self._preserved_record(later_day)
            if succ is None:
                if self._cache is not None and later_day in self._cache.io_error_days:
                    return True
                continue
            if succ.previous == day and succ.previous_evidence_counts is not None:
                old_said, old_closing = succ.previous_evidence_counts
                if current_said < old_said or current_closing < old_closing:
                    return True
            if self.rules.reject_cooldown_days > 0:
                day_cooldown = day + timedelta(days=self.rules.reject_cooldown_days)
                if later_day < day_cooldown:
                    for word, state in succ.table.words.items():
                        if state.muted_until == day_cooldown and base.gate_of(word).muted_until != day_cooldown:
                            has_neg = any(
                                item.polarity == "负" for group in day_feedback.get(word, ()) for item in group
                            )
                            if not has_neg:
                                return True
            break
        return False

    def _walk_back_stale_predecessor(self, first: date) -> date:
        """若 ``first`` 的前序链上存在未跨接吸收的过期不可重算日（例如后继文件刚被损坏重算），回退到最早过期日走保守合并。"""

        target = first
        cur = self._latest_preserved(before=first)
        while cur is not None and cur.previous is not None and cur.previous_digest is not None:
            prev = self._preserved_record(cur.previous)
            if prev is None:
                break
            prev_digest = compute_table_digest(prev.table)
            if self._has_matching_carried_input(cur, prev_digest):
                break
            if prev_digest != cur.previous_digest:
                target = cur.day
            cur = prev
        return target

    def _replay_first(
        self,
        first: date,
        yesterday: date,
        *,
        pending: GateReplayState | None = None,
    ) -> tuple[date, set[date]]:
        """检查补证回望窗内已结算的日子与前序门禁链完整性：
        - 在 ``FEEDBACK_REPLAY_DAYS`` 内若“说了”或终结显式反馈指纹变化且基线完整，从最早变动日回拨；若权重或前序暂时不可重算，记入待补探失败集立检查点；
        - 扫描全量已保留历史日，当盘上前序表指纹与 ``previous_digest`` 不一致、且不属于已记录跨接前序（``bypassed_digest``）时，从该可重算日补齐。
        """

        all_stored = self._store_days()
        if not all_stored:
            return first, set()
        stored_days = [day for day in all_stored if day < first]
        feedback_floor = yesterday - timedelta(days=FEEDBACK_REPLAY_DAYS)
        feedback_days = (
            [day for day in stored_days if day >= feedback_floor]
            if self.feedback is not None and self.said is not None
            else []
        )
        chain_days = [day for day in stored_days if pending is None or day < pending.from_day]
        candidates = sorted(set(feedback_days) | set(chain_days))
        probe_said = (
            read_said(self.said, feedback_days, feedback=self.feedback)
            if feedback_days and self.said is not None
            else None
        )
        probe_failed = set() if probe_said is None else (set(probe_said.failed) | set(probe_said.feedback_failed))
        feedback_set = set(feedback_days)
        chain_set = set(chain_days)
        records: dict[date, GateDay | None] = {}
        digests: dict[date, str] = {}

        def _record_of(target: date) -> GateDay | None:
            if target not in records:
                records[target] = self._preserved_record(target)
            return records[target]

        def _digest_of(target: date, rec: GateDay) -> str:
            if target not in digests:
                digests[target] = compute_table_digest(rec.table)
            return digests[target]

        stored_set = set(stored_days)
        if self.feedback is not None and self.said is not None:
            for day in all_stored:
                if day <= feedback_floor:
                    continue
                rec = _record_of(day)
                if (
                    rec is not None
                    and rec.previous is not None
                    and feedback_floor <= rec.previous < first
                    and rec.previous not in stored_set
                ):
                    probe_failed.add(rec.previous)
            unreadable_window: set[date] = set()
            for day in sorted(feedback_set | {d for d in probe_failed if feedback_floor <= d < first}):
                if _record_of(day) is None:
                    probe_failed.add(day)
                    unreadable_window.add(day)
            for day in sorted(unreadable_window):
                gap = feedback_floor
                while gap < day:
                    if gap not in stored_set and self._has_settleable_or_evidenced_day(gap):
                        probe_failed.add(gap)
                        break
                    gap += timedelta(days=1)

        if not candidates:
            return first, probe_failed

        for day in candidates:
            if day in probe_failed:
                continue
            existing = _record_of(day)
            if existing is None:
                if day in feedback_set:
                    probe_failed.add(day)
                continue
            if (
                probe_said is not None
                and day in feedback_set
                and compute_said_digest(probe_said.of(day), probe_said.feedback_of(day)) != existing.said_digest
            ):
                old_prev = self._old_previous_table(existing, {})
                if existing.carried_input is not None and self._has_matching_carried_input(
                    existing, compute_table_digest(old_prev)
                ):
                    old_prev = existing.carried_input
                if self._missing_evidence(day, existing, old_prev, probe_said.of(day), probe_said.feedback_of(day)):
                    probe_failed.add(day)
                    continue
                if self._can_replay(day, existing):
                    return day, probe_failed
                probe_failed.add(day)
                continue
            if day in chain_set and existing.previous is not None and existing.previous_digest is not None:
                prev = _record_of(existing.previous)
                if prev is not None:
                    prev_digest = _digest_of(existing.previous, prev)
                    if (
                        prev_digest != existing.previous_digest
                        and not self._has_matching_carried_input(existing, prev_digest)
                        and self._can_replay(day, existing)
                    ):
                        return day, probe_failed
        return first, probe_failed

    def _can_replay(self, day: date, existing: GateDay, *, known_previous: date | None = None) -> bool:
        try:
            self.weights.read(existing.table_through)
        except (WeightStoreError, OSError):
            return False
        if existing.previous is not None and existing.previous != known_previous:
            prev = self._latest_preserved(before=day)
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
        raw_pending, corrupt_replay, io_error_replay = self._read_raw_replay()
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


def compute_said_evidence(
    said: Mapping[str, Sequence[SaidMoment]],
    feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]] | None = None,
) -> tuple[str, int, int]:
    """计算当日"说了"流水与终结显式反馈（正/负/已做）的规范 SHA-256 指纹及单调计数 ``(digest, said_count, closing_count)``。"""

    rows: list[list[object]] = []
    said_count = 0
    closing_count = 0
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
            said_count += 1
            closing_count += len(closing)
            items.append([reached.astimezone(UTC).isoformat(), claimed.astimezone(UTC).isoformat(), closing])
        rows.append([word, items])
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), said_count, closing_count


def compute_said_digest(
    said: Mapping[str, Sequence[SaidMoment]],
    feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]] | None = None,
) -> str:
    """计算当日"说了"流水与终结显式反馈（正/负/已做）的规范 SHA-256 指纹，供补证回放精准判变（独立于规矩参数）。"""

    digest, _said_count, _closing_count = compute_said_evidence(said, feedback)
    return digest


def compute_table_digest(table: GateTable) -> str:
    """计算提醒表快照的规范 SHA-256 指纹，供补证回放校验前序门禁状态链是否完整。"""

    body = {
        "target": float(table.target),
        "line": float(table.line),
        "words": {
            word: {
                "offset": float(state.offset),
                "muted_until": None if state.muted_until is None else state.muted_until.isoformat(),
            }
            for word, state in sorted(table.words.items())
        },
    }
    payload = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _expired_word(state: WordGate, day: date, cap: float) -> WordGate:
    offset = min(state.offset, cap)
    muted = None if state.muted_until is not None and state.muted_until <= day else state.muted_until
    return WordGate(offset=offset, muted_until=muted)


def _merge_preserved_table(
    last: GateTable,
    preserved: GateTable,
    old_prev: GateTable,
    day: date,
    rules: GateRules,
    *,
    preserved_previous_digest: str | None = None,
) -> GateTable:
    stale_old_prev = (
        preserved_previous_digest is not None and compute_table_digest(old_prev) != preserved_previous_digest
    )
    if not stale_old_prev and last == old_prev:
        return preserved
    words: dict[str, WordGate] = {}
    for word in sorted(set(last.words) | set(preserved.words)):
        cur = _expired_word(last.gate_of(word), day, rules.offset_cap)
        kept = _expired_word(preserved.gate_of(word), day, rules.offset_cap)
        if stale_old_prev:
            muted_candidates = [item for item in (cur.muted_until, kept.muted_until) if item is not None]
            chosen = WordGate(
                offset=min(rules.offset_cap, max(cur.offset, kept.offset)),
                muted_until=max(muted_candidates) if muted_candidates else None,
            )
        else:
            base = _expired_word(old_prev.gate_of(word), day, rules.offset_cap)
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


__all__ = ["FEEDBACK_REPLAY_DAYS", "GateRun", "LaneGate", "compute_table_digest"]
