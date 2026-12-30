"""提醒表补证回放的窗口探测、断链前序回溯与可重算性判定。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, timedelta
from typing import TYPE_CHECKING

from habitus.runtime.generation_gate_evidence import (
    compute_said_digest,
    compute_table_digest,
    has_matching_carried_input,
    missing_evidence,
)
from habitus.runtime.said_days import SaidDays, read_said
from habitus.scene.weights.gate_day import GateDay, GateReplayState
from habitus.scene.weights.gate_model import GateTable, starting_table
from habitus.scene.weights.store import WeightStoreError

if TYPE_CHECKING:
    from habitus.runtime.generation_gate import LaneGate

#: 出口补证窗口（24h）对应的已结算日回望天数：发现新到达显式反馈改变既有结算结果时，从受影响最早一天顺推重算。
FEEDBACK_REPLAY_DAYS = 2
#: 存在未解决的读盘失败检查点时，门禁裁剪最多额外保护的天数上限（防止永久坏目录导致历史无限膨胀）。
MAX_PENDING_REPLAY_DAYS = 30


def has_settleable_or_evidenced_day(lane: LaneGate, day: date) -> bool:
    try:
        weight_days = lane.weights.days()
    except (WeightStoreError, OSError):
        return True
    if any(weight_day < day for weight_day in weight_days):
        return True
    for log in (lane.said, lane.feedback):
        if log is None:
            continue
        try:
            path = log.path(day)
            if path.exists() or path.is_symlink():
                return True
        except OSError:
            return True
    return False


def earliest_window_pin(lane: LaneGate, ceiling: date, window_floor: date, stored_all: tuple[date, ...]) -> date:
    in_window = [d for d in stored_all if window_floor <= d <= ceiling]
    pin_day = in_window[0] if in_window else ceiling
    candidate = window_floor
    while candidate < pin_day:
        if has_settleable_or_evidenced_day(lane, candidate):
            return candidate
        candidate += timedelta(days=1)
    return pin_day


def walk_back_stale_predecessor(lane: LaneGate, first: date) -> date:
    target = first
    cur = lane._latest_preserved(before=first)
    while cur is not None and cur.previous is not None and cur.previous_digest is not None:
        prev = lane._preserved_record(cur.previous)
        if prev is None:
            break
        prev_digest = compute_table_digest(prev.table)
        if has_matching_carried_input(cur, prev_digest):
            break
        if prev_digest != cur.previous_digest:
            target = cur.day
        cur = prev
    return target


def old_previous_table(lane: LaneGate, preserved: GateDay, old_tables: Mapping[date, GateTable]) -> GateTable:
    if preserved.previous is None:
        return starting_table(lane.rules)
    if preserved.previous in old_tables:
        return old_tables[preserved.previous]
    prior = lane._preserved_record(preserved.previous)
    return starting_table(lane.rules) if prior is None else prior.table


def can_replay(lane: LaneGate, day: date, existing: GateDay, *, known_previous: date | None = None) -> bool:
    try:
        lane.weights.read(existing.table_through)
    except (WeightStoreError, OSError):
        return False
    if existing.previous is not None and existing.previous != known_previous:
        prev = lane._latest_preserved(before=day)
        if prev is None or prev.day != existing.previous:
            return False
    return True


def _scan_missing_window(
    lane: LaneGate,
    all_stored: tuple[date, ...],
    stored_set: set[date],
    feedback_set: set[date],
    feedback_floor: date,
    first: date,
    probe_failed: set[date],
    records: dict[date, GateDay | None],
) -> None:
    def _record_of(target: date) -> GateDay | None:
        if target not in records:
            records[target] = lane._preserved_record(target)
        return records[target]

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
    unreadable: set[date] = set()
    for day in sorted(feedback_set | {d for d in probe_failed if feedback_floor <= d < first}):
        if _record_of(day) is None:
            probe_failed.add(day)
            unreadable.add(day)
    for day in sorted(unreadable):
        gap = feedback_floor
        while gap < day:
            if gap not in stored_set and has_settleable_or_evidenced_day(lane, gap):
                probe_failed.add(gap)
                break
            gap += timedelta(days=1)


def _earliest_changed_day(
    lane: LaneGate,
    first: date,
    candidates: list[date],
    feedback_set: set[date],
    chain_set: set[date],
    probe_said: SaidDays | None,
    probe_failed: set[date],
    records: dict[date, GateDay | None],
) -> tuple[date, set[date]]:
    digests: dict[date, str] = {}

    def _record_of(target: date) -> GateDay | None:
        if target not in records:
            records[target] = lane._preserved_record(target)
        return records[target]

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
            old_prev = old_previous_table(lane, existing, {})
            if existing.carried_input is not None and has_matching_carried_input(
                existing, compute_table_digest(old_prev)
            ):
                old_prev = existing.carried_input
            if missing_evidence(day, existing, old_prev, probe_said.of(day), probe_said.feedback_of(day), lane.rules):
                probe_failed.add(day)
                continue
            if can_replay(lane, day, existing):
                return day, probe_failed
            probe_failed.add(day)
            continue
        if day in chain_set and existing.previous is not None and existing.previous_digest is not None:
            prev = _record_of(existing.previous)
            if prev is not None:
                prev_digest = digests.setdefault(existing.previous, compute_table_digest(prev.table))
                if (
                    prev_digest != existing.previous_digest
                    and not has_matching_carried_input(existing, prev_digest)
                    and can_replay(lane, day, existing)
                ):
                    return day, probe_failed
    return first, probe_failed


def find_replay_first(
    lane: LaneGate,
    first: date,
    yesterday: date,
    *,
    pending: GateReplayState | None = None,
) -> tuple[date, set[date]]:
    all_stored = lane._store_days()
    if not all_stored:
        return first, set()
    stored_days = [day for day in all_stored if day < first]
    feedback_floor = yesterday - timedelta(days=FEEDBACK_REPLAY_DAYS)
    feedback_days = (
        [day for day in stored_days if day >= feedback_floor]
        if lane.feedback is not None and lane.said is not None
        else []
    )
    chain_days = [day for day in stored_days if pending is None or day < pending.from_day]
    candidates = sorted(set(feedback_days) | set(chain_days))
    probe_said = (
        read_said(lane.said, feedback_days, feedback=lane.feedback) if feedback_days and lane.said is not None else None
    )
    probe_failed = set() if probe_said is None else (set(probe_said.failed) | set(probe_said.feedback_failed))
    records: dict[date, GateDay | None] = {}
    feedback_set, chain_set = set(feedback_days), set(chain_days)
    if lane.feedback is not None and lane.said is not None:
        _scan_missing_window(
            lane, all_stored, set(stored_days), feedback_set, feedback_floor, first, probe_failed, records
        )
    if not candidates:
        return first, probe_failed
    return _earliest_changed_day(lane, first, candidates, feedback_set, chain_set, probe_said, probe_failed, records)


def build_probe_checkpoint(lane: LaneGate, probe_day: date) -> GateReplayState:
    probe_existing = lane._preserved_record(probe_day)
    anchor_day: date | None = None
    anchor_table = starting_table(lane.rules)
    if probe_existing is not None and probe_existing.previous is not None:
        direct_prev = lane._preserved_record(probe_existing.previous)
        if direct_prev is not None:
            anchor_day, anchor_table = direct_prev.day, direct_prev.table
            if has_matching_carried_input(probe_existing, compute_table_digest(direct_prev.table)):
                assert probe_existing.carried_input is not None
                anchor_table = probe_existing.carried_input
        elif probe_existing.carried_input is not None:
            anchor_day, anchor_table = probe_existing.previous, probe_existing.carried_input
        else:
            probe_day = walk_back_stale_predecessor(lane, probe_existing.previous)
            probe_existing = None
            anchor = lane._latest_preserved(before=probe_day)
            anchor_day = None if anchor is None else anchor.day
            anchor_table = starting_table(lane.rules) if anchor is None else anchor.table
    else:
        probe_day = walk_back_stale_predecessor(lane, probe_day)
        anchor = lane._latest_preserved(before=probe_day)
        anchor_day = None if anchor is None else anchor.day
        anchor_table = starting_table(lane.rules) if anchor is None else anchor.table
    return GateReplayState(
        lane=lane.store.lane,
        from_day=probe_day,
        base_day=anchor_day,
        base_table=anchor_table,
        old_base_table=anchor_table,
        old_from_table=None if probe_existing is None else probe_existing.table,
    )


__all__ = [
    "FEEDBACK_REPLAY_DAYS",
    "MAX_PENDING_REPLAY_DAYS",
    "build_probe_checkpoint",
    "can_replay",
    "earliest_window_pin",
    "find_replay_first",
    "has_settleable_or_evidenced_day",
    "old_previous_table",
    "walk_back_stale_predecessor",
]
