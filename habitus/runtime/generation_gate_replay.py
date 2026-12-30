"""提醒表换代的补证回放编排、检查点管理与逐日结算状态推进。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any

from habitus.conditions import DayTypeCalendar
from habitus.runtime.generation_gate_evidence import (
    GateCache,
    GateRun,
    compute_said_digest,
    compute_table_digest,
    has_matching_carried_input,
    merge_preserved_table,
    missing_evidence,
    successor_proves_missing_evidence,
)
from habitus.runtime.generation_gate_probe import (
    FEEDBACK_REPLAY_DAYS,
    MAX_PENDING_REPLAY_DAYS,
    build_probe_checkpoint,
    can_replay,
    earliest_window_pin,
    find_replay_first,
    old_previous_table,
    walk_back_stale_predecessor,
)
from habitus.runtime.generation_weights import parents_of
from habitus.runtime.said_days import SaidDays, read_said
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.weights import LaneHistory, lane_history
from habitus.scene.weights.daytime import add_reconciliation, empty_reconciliation
from habitus.scene.weights.gate_day import GateDay, GateReplayState, SettledDay
from habitus.scene.weights.gate_model import GateTable, starting_table
from habitus.scene.weights.gate_store import GateStore, GateStoreError
from habitus.series import EventSeries

if TYPE_CHECKING:
    from habitus.runtime.generation_gate import LaneGate


@dataclass(frozen=True)
class _ReplayContext:
    lane: LaneGate
    cache: GateCache
    yesterday: date
    stored_all: tuple[date, ...]
    latest: GateDay | None
    replay_enabled: bool
    active_replays: tuple[GateReplayState, ...]
    future_replays: tuple[GateReplayState, ...]
    pending: GateReplayState | None
    corrupt_replay: bool
    io_error_replay: bool
    preserve_primary: bool


@dataclass
class _LoopState:
    first: date
    original_first: date
    replaying: bool
    last: GateTable
    previous: date | None
    prev_evidence_counts: tuple[int, int] | None
    old_tables: dict[date, GateTable]
    said: SaidDays
    history: LaneHistory
    calendar: DayTypeCalendar
    failed_io: set[date]
    unresolved: GateReplayState | None
    settled: list[SettledDay] = field(default_factory=list)
    settled_days: set[date] = field(default_factory=set)
    missing: list[date] = field(default_factory=list)
    earlier: list[date] = field(default_factory=list)
    reconciled: dict[str, Any] = field(default_factory=empty_reconciliation)
    no_table: int = 0
    missing_evidence_days: set[date] = field(default_factory=set)
    unreplayable_evidence_days: set[date] = field(default_factory=set)


def persist_checkpoint(store: GateStore, state: GateReplayState, *, preserve_primary: bool) -> None:
    if preserve_primary:
        store.add_replay_checkpoint(state)
    else:
        store.write_replay(state)


def read_replay_states(store: GateStore) -> tuple[tuple[GateReplayState, ...], bool, bool]:
    try:
        return store.read_replay_states()
    except GateStoreError:
        return (), True, False
    except OSError:
        return (), False, True


def _load_context(lane: LaneGate, cache: GateCache, yesterday: date) -> _ReplayContext:
    stored_all = lane._store_days()
    latest = lane._latest_preserved()
    replay_enabled = lane.said is not None and lane.feedback is not None
    replay_states, corrupt_replay, io_error_replay = (
        read_replay_states(lane.store) if replay_enabled else ((), False, False)
    )
    active = tuple(state for state in replay_states if state.from_day <= yesterday)
    future = tuple(state for state in replay_states if state.from_day > yesterday)
    return _ReplayContext(
        lane=lane,
        cache=cache,
        yesterday=yesterday,
        stored_all=stored_all,
        latest=latest,
        replay_enabled=replay_enabled,
        active_replays=active,
        future_replays=future,
        pending=active[0] if active else None,
        corrupt_replay=corrupt_replay,
        io_error_replay=io_error_replay,
        preserve_primary=io_error_replay or bool(future),
    )


def _blocked_newest_run(ctx: _ReplayContext) -> GateRun | None:
    blocked = [day for day in ctx.cache.io_error_days if ctx.latest is None or day > ctx.latest.day]
    if not blocked:
        return None
    newest = max(blocked)
    window_floor = ctx.yesterday - timedelta(days=FEEDBACK_REPLAY_DAYS)
    pin_day = earliest_window_pin(ctx.lane, newest, window_floor, ctx.stored_all)
    if ctx.replay_enabled and (ctx.pending is None or pin_day < ctx.pending.from_day):
        anchor = ctx.lane._latest_preserved(before=pin_day)
        existing = ctx.lane._preserved_record(pin_day)
        state = GateReplayState(
            lane=ctx.lane.store.lane,
            from_day=pin_day,
            base_day=None if anchor is None else anchor.day,
            base_table=starting_table(ctx.lane.rules) if anchor is None else anchor.table,
            old_base_table=None if anchor is None else anchor.table,
            old_from_table=None if existing is None else existing.table,
        )
        persist_checkpoint(ctx.lane.store, state, preserve_primary=ctx.preserve_primary)
    return GateRun(
        (),
        (),
        (),
        empty_reconciliation(),
        0,
        0,
        len(ctx.cache.io_error_days) + int(ctx.corrupt_replay or ctx.io_error_replay),
    )


def _pin_blocked_base(ctx: _ReplayContext, original_first: date, probe_failed: set[date]) -> GateRun:
    assert ctx.pending is not None and ctx.pending.base_day is not None
    early_candidates = [ctx.pending.base_day, *(d for d in probe_failed if d < original_first)]
    pin_day = min(early_candidates)
    if ctx.replay_enabled and pin_day < ctx.pending.from_day:
        anchor = ctx.lane._latest_preserved(before=pin_day)
        existing = ctx.lane._preserved_record(pin_day)
        persist_checkpoint(
            ctx.lane.store,
            GateReplayState(
                lane=ctx.lane.store.lane,
                from_day=pin_day,
                base_day=None if anchor is None else anchor.day,
                base_table=starting_table(ctx.lane.rules) if anchor is None else anchor.table,
                old_base_table=None if anchor is None else anchor.table,
                old_from_table=None if existing is None else existing.table,
            ),
            preserve_primary=ctx.preserve_primary,
        )
    return GateRun(
        (),
        (),
        (),
        empty_reconciliation(),
        0,
        0,
        len(ctx.cache.io_error_days | probe_failed) + int(ctx.corrupt_replay or ctx.io_error_replay),
    )


def _resolve_baseline(
    ctx: _ReplayContext, first: date, original_first: date, probe_failed: set[date], days: list[date]
) -> tuple[GateTable, date | None, tuple[int, int] | None, dict[date, GateTable], GateRun | None]:
    old_tables: dict[date, GateTable] = {}
    prev_counts: tuple[int, int] | None = None
    pending = ctx.pending
    if pending is not None and first == pending.from_day:
        last, previous = pending.base_table, pending.base_day
        first_rec = ctx.lane._preserved_record(first)
        if first_rec is not None and first_rec.previous is not None and pending.base_day != first_rec.previous:
            restored_prev = ctx.lane._preserved_record(first_rec.previous)
            if restored_prev is not None:
                last, previous = restored_prev.table, restored_prev.day
                prev_counts = restored_prev.evidence_counts
                old_tables[restored_prev.day] = restored_prev.table
        if pending.base_day is not None:
            base_rec = ctx.lane._preserved_record(pending.base_day)
            if base_rec is None and pending.base_day in ctx.cache.io_error_days:
                return last, previous, prev_counts, old_tables, _pin_blocked_base(ctx, original_first, probe_failed)
            if base_rec is not None:
                old_tables[pending.base_day] = base_rec.table
                if previous == pending.base_day:
                    prev_counts = base_rec.evidence_counts
                    if base_rec.table != pending.base_table and (
                        pending.old_base_table is None or base_rec.table != pending.old_base_table
                    ):
                        last = base_rec.table
    else:
        found = ctx.lane._latest_preserved(before=first)
        last, previous = (starting_table(ctx.lane.rules), None) if found is None else (found.table, found.day)
        if found is not None:
            old_tables[found.day] = found.table
            prev_counts = found.evidence_counts
    for day in days:
        if (existing := ctx.lane._preserved_record(day)) is not None:
            old_tables[day] = existing.table
    if pending is not None:
        if pending.base_day is not None and pending.old_base_table is not None:
            old_tables[pending.base_day] = pending.old_base_table
        if pending.old_from_table is not None:
            old_tables[pending.from_day] = pending.old_from_table
    return last, previous, prev_counts, old_tables, None


def _persist_initial_checkpoint(
    ctx: _ReplayContext,
    first: date,
    original_first: date,
    replaying: bool,
    probe_failed: set[date],
    previous: date | None,
    last: GateTable,
    old_tables: Mapping[date, GateTable],
) -> GateReplayState | None:
    failed_probes = sorted(day for day in probe_failed if day < original_first) if ctx.replay_enabled else []
    if failed_probes and failed_probes[0] < first and (ctx.pending is None or failed_probes[0] < ctx.pending.from_day):
        checkpoint = build_probe_checkpoint(ctx.lane, failed_probes[0])
        persist_checkpoint(ctx.lane.store, checkpoint, preserve_primary=ctx.preserve_primary)
        return checkpoint
    if replaying and (ctx.pending is None or first < ctx.pending.from_day):
        persist_checkpoint(
            ctx.lane.store,
            GateReplayState(
                lane=ctx.lane.store.lane,
                from_day=first,
                base_day=previous,
                base_table=last,
                old_base_table=None if previous is None else old_tables.get(previous),
                old_from_table=old_tables.get(first),
            ),
            preserve_primary=ctx.preserve_primary or ctx.corrupt_replay,
        )
    return None


def _advance_checkpoint(ctx: _ReplayContext, state: _LoopState, index: int, day: date, days: list[date]) -> None:
    if (
        state.unresolved is None
        and state.replaying
        and not ctx.corrupt_replay
        and not ctx.preserve_primary
        and index + 1 < len(days)
    ):
        next_day = days[index + 1]
        ctx.lane.store.write_replay(
            GateReplayState(
                lane=ctx.lane.store.lane,
                from_day=next_day,
                base_day=day,
                base_table=state.last,
                old_base_table=state.old_tables.get(day),
                old_from_table=state.old_tables.get(next_day),
            )
        )


def _pin_unresolved(
    ctx: _ReplayContext,
    state: _LoopState,
    day: date,
    *,
    old_base: GateTable | None,
    old_from: GateTable | None,
) -> None:
    state.unresolved = GateReplayState(
        lane=ctx.lane.store.lane,
        from_day=day,
        base_day=state.previous,
        base_table=state.last,
        old_base_table=old_base,
        old_from_table=old_from,
    )
    persist_checkpoint(ctx.lane.store, state.unresolved, preserve_primary=ctx.preserve_primary)


def _sync_carried_input(
    ctx: _ReplayContext, state: _LoopState, preserved: GateDay
) -> tuple[bool, tuple[GateTable, str] | None, GateTable]:
    preserved_bypass: tuple[GateTable, str] | None = None
    missing_previous = (
        preserved.previous is not None
        and preserved.previous != state.previous
        and ctx.lane._preserved_record(preserved.previous) is None
    )
    if (
        missing_previous
        and preserved.carried_input is not None
        and preserved.bypassed_digest is not None
        and (state.previous is None or state.previous not in state.settled_days)
    ):
        state.last = preserved.carried_input
        state.previous = preserved.previous
        state.prev_evidence_counts = preserved.previous_evidence_counts
        preserved_bypass = (preserved.carried_input, preserved.bypassed_digest)
    elif (
        state.previous is not None
        and state.previous not in state.settled_days
        and preserved.previous == state.previous
        and has_matching_carried_input(preserved, compute_table_digest(state.last))
    ):
        assert preserved.carried_input is not None
        state.last = preserved.carried_input
    old_prev = old_previous_table(ctx.lane, preserved, state.old_tables)
    if preserved.carried_input is not None and has_matching_carried_input(preserved, compute_table_digest(old_prev)):
        old_prev = preserved.carried_input
    return missing_previous, preserved_bypass, old_prev


def _try_preserve_existing_day(
    ctx: _ReplayContext, state: _LoopState, index: int, day: date, days: list[date], preserved: GateDay
) -> tuple[bool, tuple[GateTable, str] | None]:
    missing_previous, preserved_bypass, old_prev = _sync_carried_input(ctx, state, preserved)
    is_missing_ev = (
        ctx.replay_enabled
        and day not in state.failed_io
        and missing_evidence(day, preserved, old_prev, state.said.of(day), state.said.feedback_of(day), ctx.lane.rules)
    )
    if is_missing_ev:
        state.missing_evidence_days.add(day)
    transient_io = day in state.failed_io or is_missing_ev
    detached = not ctx.replay_enabled and preserved.said_digest != compute_said_digest(
        state.said.of(day), state.said.feedback_of(day)
    )
    unreplayable = (
        not transient_io
        and not detached
        and (
            (missing_previous and preserved_bypass is None)
            or (day < state.original_first and not can_replay(ctx.lane, day, preserved, known_previous=state.previous))
        )
    )
    if not (transient_io or detached or unreplayable):
        return False, preserved_bypass
    unapplied = (
        unreplayable
        and ctx.replay_enabled
        and day not in state.failed_io
        and compute_said_digest(state.said.of(day), state.said.feedback_of(day)) != preserved.said_digest
        and (ctx.yesterday - day).days < MAX_PENDING_REPLAY_DAYS
    )
    if unapplied:
        state.unreplayable_evidence_days.add(day)
    tail_pin = not ctx.corrupt_replay and not ctx.preserve_primary and index == len(days) - 1
    if state.unresolved is None and state.replaying and (transient_io or unapplied or tail_pin):
        _pin_unresolved(ctx, state, day, old_base=old_prev, old_from=preserved.table)
    state.last = merge_preserved_table(
        state.last, preserved.table, old_prev, day, ctx.lane.rules, preserved_previous_digest=preserved.previous_digest
    )
    state.previous = day
    state.prev_evidence_counts = preserved.evidence_counts
    return True, preserved_bypass


def _can_fast_path_preserved(
    state: _LoopState,
    day: date,
    preserved: GateDay,
    carried_input: GateTable | None,
    bypassed_digest: str | None,
) -> bool:
    return (
        day < state.original_first
        and day not in state.failed_io
        and preserved.previous == state.previous
        and (
            state.previous is None
            or (preserved.previous_digest is not None and preserved.previous_digest == compute_table_digest(state.last))
        )
        and preserved.carried_input == carried_input
        and preserved.bypassed_digest == bypassed_digest
        and preserved.previous_evidence_counts == state.prev_evidence_counts
        and preserved.said_digest == compute_said_digest(state.said.of(day), state.said.feedback_of(day))
    )


def _should_skip_missing_record(
    ctx: _ReplayContext, state: _LoopState, index: int, day: date, days: list[date], *, is_historical: bool
) -> bool:
    old_base = None if state.previous is None else state.old_tables.get(state.previous)
    if day in ctx.cache.io_error_days:
        if state.unresolved is None and ctx.replay_enabled:
            _pin_unresolved(ctx, state, day, old_base=old_base, old_from=None)
        return True
    if is_historical and ctx.replay_enabled and day not in state.failed_io:
        later_days = sorted(set(days[index + 1 :]) | {d for d in ctx.stored_all if d > day})
        if successor_proves_missing_evidence(
            day,
            later_days,
            state.last,
            state.said.of(day),
            state.said.feedback_of(day),
            ctx.lane.rules,
            ctx.lane._preserved_record,
            ctx.cache.io_error_days,
        ):
            state.missing_evidence_days.add(day)
            if state.unresolved is None:
                _pin_unresolved(ctx, state, day, old_base=old_base, old_from=None)
            return True
    if day in state.failed_io and ctx.replay_enabled:
        if state.unresolved is None:
            _pin_unresolved(ctx, state, day, old_base=old_base, old_from=None)
        if is_historical:
            return True
    return False


def _resolve_bypass_pair(
    lane: LaneGate, state: _LoopState, preserved_bypass: tuple[GateTable, str] | None
) -> tuple[GateTable | None, str | None]:
    if preserved_bypass is not None:
        return preserved_bypass
    if state.previous is None:
        return None, None
    disk_prev = lane._preserved_record(state.previous)
    if disk_prev is None:
        return None, None
    disk_prev_digest = compute_table_digest(disk_prev.table)
    if disk_prev_digest != compute_table_digest(state.last):
        return state.last, disk_prev_digest
    return None, None


def _step_day(ctx: _ReplayContext, state: _LoopState, index: int, day: date, days: list[date]) -> None:
    preserved = ctx.lane._preserved_record(day)
    preserved_bypass: tuple[GateTable, str] | None = None
    if preserved is not None:
        skipped, preserved_bypass = _try_preserve_existing_day(ctx, state, index, day, days, preserved)
        if skipped:
            return
    carried_input, bypassed_digest = _resolve_bypass_pair(ctx.lane, state, preserved_bypass)
    if preserved is not None and _can_fast_path_preserved(state, day, preserved, carried_input, bypassed_digest):
        state.last, state.previous = preserved.table, day
        state.prev_evidence_counts = preserved.evidence_counts
        _advance_checkpoint(ctx, state, index, day, days)
        return
    is_historical = day < state.original_first or any(stored_day > day for stored_day in ctx.stored_all)
    if preserved is None and _should_skip_missing_record(ctx, state, index, day, days, is_historical=is_historical):
        return
    one = ctx.lane._settle(
        state.history, state.calendar, day, state.last, state.previous, state.earlier, state.said.of(day),
        feedback=state.said.feedback_of(day), prefer_existing_table=is_historical,
        carried_input=carried_input, bypassed_digest=bypassed_digest,
        previous_evidence_counts=state.prev_evidence_counts,
    )  # fmt: skip
    if one is None:
        state.missing.append(day)
        state.no_table += sum(len(moments) for moments in state.said.of(day).values())
        if state.unresolved is None and state.replaying and (ctx.yesterday - day).days < MAX_PENDING_REPLAY_DAYS:
            old_base = None if state.previous is None else state.old_tables.get(state.previous)
            _pin_unresolved(ctx, state, day, old_base=old_base, old_from=None if preserved is None else preserved.table)
        return
    state.settled.append(one)
    state.settled_days.add(day)
    state.reconciled = add_reconciliation(state.reconciled, ctx.lane._reconcile(one.record))
    state.last, state.previous = one.record.table, day
    state.prev_evidence_counts = one.record.evidence_counts
    _advance_checkpoint(ctx, state, index, day, days)


def _finalize_replays(ctx: _ReplayContext, state: _LoopState, days: list[date], probe_failed: set[date]) -> GateRun:
    if ctx.future_replays and state.settled and not ctx.corrupt_replay and not ctx.io_error_replay:
        settled_by_day = {item.record.day: item.record.table for item in state.settled}
        for future_state in ctx.future_replays:
            if future_state.base_day is not None and future_state.base_day in settled_by_day:
                ctx.lane.store.update_replay_checkpoint(
                    GateReplayState(
                        lane=future_state.lane,
                        from_day=future_state.from_day,
                        base_day=future_state.base_day,
                        base_table=settled_by_day[future_state.base_day],
                        old_base_table=future_state.old_base_table,
                        old_from_table=future_state.old_from_table,
                    )
                )
    if state.replaying:
        if state.unresolved is not None:
            persist_checkpoint(ctx.lane.store, state.unresolved, preserve_primary=ctx.preserve_primary)
        elif not state.missing:
            ctx.lane.store.clear_readable_replays(not_before=state.first, not_after=ctx.yesterday)
    failed_days = (
        state.failed_io
        | probe_failed
        | state.missing_evidence_days
        | state.unreplayable_evidence_days
        | ctx.cache.io_error_days
    )
    return GateRun(
        tuple(state.settled), tuple(state.missing), tuple(state.earlier), state.reconciled,
        state.said.unreadable_on(days), state.no_table, len(failed_days) + int(ctx.corrupt_replay or ctx.io_error_replay),
    )  # fmt: skip


def run_refresh(
    lane: LaneGate,
    series: EventSeries,
    concepts: ConceptSet,
    calendar: DayTypeCalendar,
    *,
    yesterday: date,
    cache: GateCache,
) -> GateRun:
    ctx = _load_context(lane, cache, yesterday)
    if (blocked := _blocked_newest_run(ctx)) is not None:
        return blocked
    original_first = yesterday if ctx.latest is None else min(ctx.latest.day + timedelta(days=1), yesterday)
    replay_first, probe_failed = (
        find_replay_first(lane, original_first, yesterday, pending=ctx.pending)
        if ctx.replay_enabled
        else (original_first, set())
    )
    first = min(replay_first, ctx.pending.from_day) if ctx.pending is not None else replay_first
    if ctx.pending is None:
        first = walk_back_stale_predecessor(lane, first)
    days = [first + timedelta(days=offset) for offset in range((yesterday - first).days + 1)]
    said = read_said(lane.said, days, feedback=lane.feedback)
    history = lane_history(
        series, lane=lane.store.lane, parents=parents_of(concepts), calendar=calendar,
        said=said.moments, window_seconds=lane.config.merge_window_seconds, feedback=said.feedback,
    )  # fmt: skip
    last, previous, prev_counts, old_tables, blocked_base = _resolve_baseline(
        ctx, first, original_first, probe_failed, days
    )
    if blocked_base is not None:
        return blocked_base
    replaying = ctx.replay_enabled and (first < original_first or ctx.pending is not None)
    probe_checkpoint = _persist_initial_checkpoint(
        ctx, first, original_first, replaying, probe_failed, previous, last, old_tables
    )
    state = _LoopState(
        first=first,
        original_first=original_first,
        replaying=replaying,
        last=last,
        previous=previous,
        prev_evidence_counts=prev_counts,
        old_tables=old_tables,
        said=said,
        history=history,
        calendar=calendar,
        failed_io=set(said.failed) | set(said.feedback_failed),
        unresolved=probe_checkpoint,
    )
    for index, day in enumerate(days):
        _step_day(ctx, state, index, day, days)
    return _finalize_replays(ctx, state, days, probe_failed)


__all__ = [
    "FEEDBACK_REPLAY_DAYS",
    "MAX_PENDING_REPLAY_DAYS",
    "read_replay_states",
    "run_refresh",
]
