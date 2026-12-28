"""单会话物理序号工作区账本的数据模型、严格编解码、区间归并、缺口隔离与退休裁剪。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from habitus.foundation.ids import canonical_path_identity
from habitus.foundation.workspace import (
    BatchWorkspaceRecord,
    ScopePolicy,
    WorkspaceEntryState,
    WorkspaceScopeMode,
    format_workspace_scope,
    is_valid_card_scope,
    normalize_workspace_key,
)
from habitus.memory.conversation.layout import ConversationAddress
from habitus.memory.conversation.messages import ConversationWriteConflictError
from habitus.pre.conversation.messages.model import ConversationBatch

_LEDGER_SCHEMA = "conversation_workspace_ledger_v1"


class ConversationWorkspaceError(ValueError):
    """会话工作区账本损坏或不满足契约。"""


class ConversationWorkspaceConflictError(ConversationWriteConflictError):
    """重叠物理序号携带与既有账本冲突的工作区归属。"""


@dataclass(frozen=True)
class WorkspaceInterval:
    start_sequence: int
    end_sequence: int
    state: WorkspaceEntryState
    workspace: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "start_sequence": self.start_sequence,
            "end_sequence": self.end_sequence,
            "state": self.state.value,
        }
        if self.workspace is not None:
            data["workspace"] = self.workspace
        return data


@dataclass(frozen=True)
class RangeScopeVerdict:
    allowed: bool
    workspace: str | None
    revision: int
    degraded: bool = False


@dataclass(frozen=True)
class ConversationWorkspaceLedger:
    conversation_id: str
    started_on: date
    revision: int
    carry_state: WorkspaceEntryState
    carry_workspace: str | None
    pruned_through_sequence: int | None
    overflowed: bool
    delivery_ids: tuple[str, ...]
    intervals: tuple[WorkspaceInterval, ...]
    known_workspaces_history: tuple[str, ...] = ()
    retired_had_foreign_or_unscoped: bool = False
    known_workspaces_truncated: bool = False

    def tail_state(self) -> tuple[WorkspaceEntryState, str | None]:
        if self.intervals:
            last = self.intervals[-1]
            return last.state, last.workspace
        return self.carry_state, self.carry_workspace

    def known_workspaces(self) -> set[str]:
        found: set[str] = set(self.known_workspaces_history)
        if self.carry_workspace is not None:
            found.add(self.carry_workspace)
        for item in self.intervals:
            if item.workspace is not None:
                found.add(item.workspace)
        return found

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema_version": _LEDGER_SCHEMA,
            "conversation_id": self.conversation_id,
            "started_on": self.started_on.isoformat(),
            "revision": self.revision,
            "carry_state": self.carry_state.value,
            "carry_workspace": self.carry_workspace,
            "pruned_through_sequence": self.pruned_through_sequence,
            "overflowed": self.overflowed,
            "delivery_ids": list(self.delivery_ids),
            "intervals": [item.to_dict() for item in self.intervals],
        }
        if self.known_workspaces_history:
            data["known_workspaces_history"] = list(self.known_workspaces_history)
        if self.retired_had_foreign_or_unscoped:
            data["retired_had_foreign_or_unscoped"] = True
        if self.known_workspaces_truncated:
            data["known_workspaces_truncated"] = True
        return data


def _decode_state(value: object) -> WorkspaceEntryState:
    if not isinstance(value, str):
        raise ConversationWorkspaceError("workspace ledger state must be string")
    try:
        return WorkspaceEntryState(value)
    except ValueError as exc:
        raise ConversationWorkspaceError("workspace ledger state is invalid") from exc


def _decode_workspace(state: WorkspaceEntryState, value: object) -> str | None:
    if state is WorkspaceEntryState.EXPLICIT_WORKSPACE:
        if not isinstance(value, str) or not is_valid_card_scope(format_workspace_scope(value)):
            raise ConversationWorkspaceError("explicit workspace state requires canonical workspace path")
        return normalize_workspace_key(value)
    if value is not None:
        raise ConversationWorkspaceError("non-workspace state cannot carry workspace path")
    return None


def _decode_interval(raw: object) -> WorkspaceInterval:
    if not isinstance(raw, Mapping):
        raise ConversationWorkspaceError("workspace interval must be an object")
    start, end = raw.get("start_sequence"), raw.get("end_sequence")
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ConversationWorkspaceError("interval start_sequence must be non-negative int")
    if isinstance(end, bool) or not isinstance(end, int) or end < start:
        raise ConversationWorkspaceError("interval end_sequence must be >= start_sequence")
    state = _decode_state(raw.get("state"))
    return WorkspaceInterval(start, end, state, _decode_workspace(state, raw.get("workspace")))


def _validate_intervals(intervals: tuple[WorkspaceInterval, ...], pruned: int | None) -> None:
    prev_end = -1
    for item in intervals:
        if pruned is not None and item.start_sequence <= pruned:
            raise ConversationWorkspaceError("interval overlaps pruned_through_sequence")
        if item.start_sequence <= prev_end:
            raise ConversationWorkspaceError("workspace ledger intervals must be strictly ordered and non-overlapping")
        prev_end = item.end_sequence


def decode_ledger(encoded: bytes, *, expected: ConversationAddress | None = None) -> ConversationWorkspaceLedger:
    try:
        raw = json.loads(encoded.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConversationWorkspaceError("workspace ledger JSON is corrupt") from exc
    if not isinstance(raw, Mapping) or raw.get("schema_version") != _LEDGER_SCHEMA:
        raise ConversationWorkspaceError("workspace ledger schema is invalid")
    cid, started_raw, rev = raw.get("conversation_id"), raw.get("started_on"), raw.get("revision")
    if not isinstance(cid, str) or not cid or not isinstance(started_raw, str):
        raise ConversationWorkspaceError("workspace ledger identity is invalid")
    if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
        raise ConversationWorkspaceError("workspace ledger revision is invalid")
    try:
        started_on = date.fromisoformat(started_raw)
    except ValueError as exc:
        raise ConversationWorkspaceError("workspace ledger started_on is invalid") from exc
    if expected is not None:
        if canonical_path_identity(cid, "conversation_id") != expected.identity or started_on != expected.started_on:
            raise ConversationWorkspaceError("workspace ledger address does not match requested conversation")
    carry_state = _decode_state(raw.get("carry_state"))
    carry_ws = _decode_workspace(carry_state, raw.get("carry_workspace"))
    pruned = raw.get("pruned_through_sequence")
    if pruned is not None and (isinstance(pruned, bool) or not isinstance(pruned, int) or pruned < 0):
        raise ConversationWorkspaceError("workspace ledger pruned_through_sequence is invalid")
    overflowed = raw.get("overflowed")
    if not isinstance(overflowed, bool):
        raise ConversationWorkspaceError("workspace ledger overflowed must be boolean")
    dids_raw = raw.get("delivery_ids")
    if not isinstance(dids_raw, list) or not all(isinstance(x, str) and x for x in dids_raw):
        raise ConversationWorkspaceError("workspace ledger delivery_ids is invalid")
    ints_raw = raw.get("intervals")
    if not isinstance(ints_raw, list):
        raise ConversationWorkspaceError("workspace ledger intervals must be list")
    intervals = tuple(_decode_interval(item) for item in ints_raw)
    _validate_intervals(intervals, pruned)
    hist_raw = raw.get("known_workspaces_history", [])
    if not isinstance(hist_raw, list) or not all(
        isinstance(x, str) and is_valid_card_scope(format_workspace_scope(x)) for x in hist_raw
    ):
        raise ConversationWorkspaceError("workspace ledger known_workspaces_history is invalid")
    retired_flag = raw.get("retired_had_foreign_or_unscoped", False)
    if not isinstance(retired_flag, bool):
        raise ConversationWorkspaceError("workspace ledger retired_had_foreign_or_unscoped must be boolean")
    known_truncated = raw.get("known_workspaces_truncated", False)
    if not isinstance(known_truncated, bool):
        raise ConversationWorkspaceError("workspace ledger known_workspaces_truncated must be boolean")
    return ConversationWorkspaceLedger(
        conversation_id=cid,
        started_on=started_on,
        revision=rev,
        carry_state=carry_state,
        carry_workspace=carry_ws,
        pruned_through_sequence=pruned,
        overflowed=overflowed,
        delivery_ids=tuple(dids_raw),
        intervals=intervals,
        known_workspaces_history=tuple(dict.fromkeys(normalize_workspace_key(x) for x in hist_raw)),
        retired_had_foreign_or_unscoped=retired_flag,
        known_workspaces_truncated=known_truncated,
    )


def merge_intervals(intervals: list[WorkspaceInterval]) -> tuple[WorkspaceInterval, ...]:
    if not intervals:
        return ()
    ordered = sorted(intervals, key=lambda item: (item.start_sequence, item.end_sequence))
    merged: list[WorkspaceInterval] = [ordered[0]]
    for item in ordered[1:]:
        prev = merged[-1]
        if (
            item.start_sequence == prev.end_sequence + 1
            and item.state is prev.state
            and item.workspace == prev.workspace
        ):
            merged[-1] = WorkspaceInterval(prev.start_sequence, item.end_sequence, prev.state, prev.workspace)
        else:
            merged.append(item)
    return tuple(merged)


def state_at_sequence(ledger: ConversationWorkspaceLedger, seq: int) -> tuple[WorkspaceEntryState, str | None] | None:
    for item in ledger.intervals:
        if item.start_sequence <= seq <= item.end_sequence:
            return item.state, item.workspace
    return None


def _inherit_from_predecessor(
    ledger: ConversationWorkspaceLedger,
    seq: int,
    prev_resolved: tuple[int, WorkspaceEntryState, str | None] | None,
) -> tuple[WorkspaceEntryState, str | None]:
    if seq <= 0:
        return WorkspaceEntryState.EXPLICIT_UNSCOPED, None
    pred = seq - 1
    if prev_resolved is not None and prev_resolved[0] == pred:
        return prev_resolved[1], prev_resolved[2]
    stored = state_at_sequence(ledger, pred)
    if stored is not None:
        return stored
    if ledger.pruned_through_sequence is not None and pred == ledger.pruned_through_sequence and not ledger.overflowed:
        return ledger.carry_state, ledger.carry_workspace
    if ledger.intervals or ledger.pruned_through_sequence is not None or ledger.overflowed:
        raise ConversationWorkspaceConflictError(
            f"cannot inherit workspace at sequence {seq} across unresolved predecessor {pred}"
        )
    return WorkspaceEntryState.EXPLICIT_UNSCOPED, None


def resolve_batch_entries(
    ledger: ConversationWorkspaceLedger,
    fitted: ConversationBatch,
    batch_workspaces: BatchWorkspaceRecord | None,
) -> list[tuple[int, WorkspaceEntryState, str | None]]:
    active_override: tuple[WorkspaceEntryState, str | None] | None = None
    per_msg: dict[str, tuple[WorkspaceEntryState, str | None]] = {}
    if batch_workspaces is not None:
        if batch_workspaces.batch_state is not WorkspaceEntryState.INHERIT:
            bw = batch_workspaces.batch_workspace
            active_override = (
                batch_workspaces.batch_state,
                None if bw is None else normalize_workspace_key(bw),
            )
        per_msg = {
            item.logical_message_id: (
                item.state,
                None if item.workspace is None else normalize_workspace_key(item.workspace),
            )
            for item in batch_workspaces.messages
        }
    resolved: list[tuple[int, WorkspaceEntryState, str | None]] = []
    prev_resolved: tuple[int, WorkspaceEntryState, str | None] | None = None
    for msg in fitted.messages:
        logical_id = msg.logical_message_id or msg.message_id
        override = per_msg.get(logical_id)
        if override is not None and override[0] is not WorkspaceEntryState.INHERIT:
            active_override = override
        if active_override is not None:
            cur_state, cur_ws = active_override
        else:
            cur_state, cur_ws = _inherit_from_predecessor(ledger, msg.sequence, prev_resolved)
        entry = (msg.sequence, cur_state, cur_ws)
        resolved.append(entry)
        prev_resolved = entry
    return resolved


def check_conflicts(
    current: ConversationWorkspaceLedger,
    resolved: list[tuple[int, WorkspaceEntryState, str | None]],
) -> list[WorkspaceInterval]:
    additions: list[WorkspaceInterval] = []
    for seq, state, ws in resolved:
        existing_pair = state_at_sequence(current, seq)
        if existing_pair is not None:
            if existing_pair != (state, ws):
                raise ConversationWorkspaceConflictError(
                    f"workspace conflict at sequence {seq}: existing={existing_pair} vs incoming={(state, ws)}"
                )
            continue
        if current.pruned_through_sequence is not None and seq <= current.pruned_through_sequence:
            if (
                seq == current.pruned_through_sequence
                and not current.known_workspaces_truncated
                and (state, ws) != (current.carry_state, current.carry_workspace)
            ):
                raise ConversationWorkspaceConflictError(f"workspace conflict at pruned boundary sequence {seq}")
            if (
                not current.known_workspaces_truncated
                and state is WorkspaceEntryState.EXPLICIT_WORKSPACE
                and ws not in current.known_workspaces()
            ):
                raise ConversationWorkspaceConflictError(f"workspace conflict at pruned sequence {seq}")
            continue
        additions.append(WorkspaceInterval(seq, seq, state, ws))
    return additions


def prune_ledger(current: ConversationWorkspaceLedger, min_alive_sequence: int) -> ConversationWorkspaceLedger:
    carry_state, carry_ws = current.carry_state, current.carry_workspace
    kept: list[WorkspaceInterval] = []
    pruned_end = current.pruned_through_sequence
    retired_workspaces: set[str] = set(current.known_workspaces_history)
    if current.carry_workspace is not None:
        retired_workspaces.add(current.carry_workspace)
    had_unscoped_or_multi = current.retired_had_foreign_or_unscoped
    for item in current.intervals:
        if item.end_sequence < min_alive_sequence:
            carry_state, carry_ws = item.state, item.workspace
            pruned_end = item.end_sequence if pruned_end is None else max(pruned_end, item.end_sequence)
            if item.workspace is not None:
                retired_workspaces.add(item.workspace)
            else:
                had_unscoped_or_multi = True
        elif item.start_sequence < min_alive_sequence:
            carry_state, carry_ws = item.state, item.workspace
            pruned_end = min_alive_sequence - 1 if pruned_end is None else max(pruned_end, min_alive_sequence - 1)
            if item.workspace is not None:
                retired_workspaces.add(item.workspace)
            else:
                had_unscoped_or_multi = True
            kept.append(WorkspaceInterval(min_alive_sequence, item.end_sequence, item.state, item.workspace))
        else:
            kept.append(item)
    if len(retired_workspaces) > 1:
        had_unscoped_or_multi = True
    return ConversationWorkspaceLedger(
        conversation_id=current.conversation_id,
        started_on=current.started_on,
        revision=current.revision + 1,
        carry_state=carry_state,
        carry_workspace=carry_ws,
        pruned_through_sequence=pruned_end,
        overflowed=current.overflowed,
        delivery_ids=current.delivery_ids,
        intervals=tuple(kept),
        known_workspaces_history=tuple(sorted(retired_workspaces | {i.workspace for i in kept if i.workspace})),
        retired_had_foreign_or_unscoped=had_unscoped_or_multi,
        known_workspaces_truncated=current.known_workspaces_truncated,
    )


def single_workspace_for_range(ledger: ConversationWorkspaceLedger, start_seq: int, end_seq: int) -> str | None:
    if end_seq < start_seq:
        return None
    cursor = start_seq
    found_ws: str | None = None
    for item in ledger.intervals:
        if item.end_sequence < cursor:
            continue
        if item.start_sequence > cursor:
            return None
        if item.state is not WorkspaceEntryState.EXPLICIT_WORKSPACE or item.workspace is None:
            return None
        if found_ws is None:
            found_ws = item.workspace
        elif found_ws != item.workspace:
            return None
        cursor = item.end_sequence + 1
        if cursor > end_seq:
            return found_ws
    return None


def overflow_affects_policy(ledger: ConversationWorkspaceLedger, policy: ScopePolicy) -> bool:
    """溢出账本仅当仓名表自身已截断或包含当前策略仓库时才影响该仓；完整他仓溢出绝不连坐。"""

    return ledger.known_workspaces_truncated or (
        policy.workspace is not None and policy.workspace in ledger.known_workspaces()
    )


def verify_range_from_ledger(
    ledger: ConversationWorkspaceLedger, start_seq: int, end_seq: int, policy: ScopePolicy
) -> RangeScopeVerdict:
    """基于单个不可变账本快照校验 ``[start_seq, end_seq]`` 作用域归属与降级状态。"""

    if policy.mode is WorkspaceScopeMode.UNSCOPED:
        return RangeScopeVerdict(True, None, ledger.revision, False)
    if policy.mode is WorkspaceScopeMode.GLOBAL_ONLY:
        return RangeScopeVerdict(False, None, ledger.revision, False)
    if ledger.overflowed:
        return RangeScopeVerdict(False, None, ledger.revision, overflow_affects_policy(ledger, policy))
    if any(state_at_sequence(ledger, seq) is None for seq in range(start_seq, end_seq + 1)):
        return RangeScopeVerdict(False, None, ledger.revision, True)
    ws = single_workspace_for_range(ledger, start_seq, end_seq)
    allowed = ws is not None and ws == policy.workspace
    return RangeScopeVerdict(allowed, ws if allowed else None, ledger.revision, False)


__all__ = [
    "ConversationWorkspaceConflictError",
    "ConversationWorkspaceError",
    "ConversationWorkspaceLedger",
    "RangeScopeVerdict",
    "WorkspaceInterval",
    "check_conflicts",
    "decode_ledger",
    "merge_intervals",
    "overflow_affects_policy",
    "prune_ledger",
    "resolve_batch_entries",
    "single_workspace_for_range",
    "state_at_sequence",
    "verify_range_from_ledger",
]
