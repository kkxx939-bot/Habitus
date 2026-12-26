"""将协议转写与显式 HTTP cwd 规范化为附着在 ConversationSourceEnvelope 上的三态工作区记录。"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from habitus.conversation import ConversationSourceEnvelope, conversation_source_request_digest
from habitus.foundation.workspace import (
    BatchWorkspaceRecord,
    MessageWorkspaceAssignment,
    WorkspaceEntryState,
    canonicalize_strict_workspace,
)
from habitus.memory.conversation import ConversationAddress, ConversationIngressRequest
from habitus.pre.conversation import (
    ConversationAdaptation,
    ConversationAdapterContext,
    ConversationAdapterRegistry,
    ConversationBatch,
)
from habitus.pre.conversation.workspaces import BatchWorkspaces, extract_batch_workspaces


def build_protocol_ingress(
    adapters: ConversationAdapterRegistry,
    address: ConversationAddress,
    *,
    protocol: str,
    payload: object,
    start_sequence: int,
    occurred_at: datetime,
    after_turn: bool | None,
    omit_tool_call_ids: frozenset[str],
    delivery_id: str | None,
    cwd: str | None,
) -> tuple[ConversationAdaptation, bool, ConversationIngressRequest | None, BatchWorkspaceRecord | None]:
    """适配协议载荷、计算规范 request_digest 与批次工作区事实。"""

    context = ConversationAdapterContext(
        conversation_id=address.conversation_id,
        start_sequence=start_sequence,
        occurred_at=occurred_at,
    )
    adaptation = adapters.adapt(protocol, payload, context)
    resolved_after_turn = adaptation.after_turn if after_turn is None else after_turn
    batch_ws = build_batch_workspace_record(protocol, payload, adaptation.batch, explicit_cwd=cwd)
    request_digest = conversation_source_request_digest(
        conversation_id=address.conversation_id,
        started_on=address.started_on,
        protocol=protocol,
        batch=adaptation.batch,
        after_turn=resolved_after_turn,
        omit_tool_call_ids=omit_tool_call_ids,
        batch_workspaces=batch_ws,
    )
    ingress = None if delivery_id is None else ConversationIngressRequest(delivery_id, request_digest)
    return adaptation, resolved_after_turn, ingress, batch_ws


def build_source_envelope(
    address: ConversationAddress,
    batch: ConversationBatch,
    *,
    protocol: str,
    after_turn: bool,
    omit_tool_call_ids: frozenset[str],
    ingress: ConversationIngressRequest | None,
    batch_workspaces: BatchWorkspaceRecord | None,
) -> ConversationSourceEnvelope:
    """构造不可变 ConversationSourceEnvelope，无显式工作区时保持与历史格式逐字节一致。"""

    request_digest = conversation_source_request_digest(
        conversation_id=address.conversation_id,
        started_on=address.started_on,
        protocol=protocol,
        batch=batch,
        after_turn=after_turn,
        omit_tool_call_ids=omit_tool_call_ids,
        batch_workspaces=batch_workspaces,
    )
    delivery_id = request_digest if ingress is None else ingress.delivery_id
    request_digest = request_digest if ingress is None else ingress.request_digest
    return ConversationSourceEnvelope.create(
        conversation_id=address.conversation_id,
        started_on=address.started_on,
        protocol=protocol,
        batch=batch,
        after_turn=after_turn,
        omit_tool_call_ids=omit_tool_call_ids,
        delivery_id=delivery_id,
        request_digest=request_digest,
        recorded_at=datetime.now(UTC),
        batch_workspaces=batch_workspaces,
    )


def build_batch_workspace_record(
    protocol: str,
    payload: object,
    batch: ConversationBatch,
    *,
    explicit_cwd: str | None = None,
    home: Path | None = None,
) -> BatchWorkspaceRecord | None:
    """在 _after_interruption / chunking 之前，按 logical_message_id 锚定每条消息的工作区归属。

    - 避免把单一 HTTP `explicit_cwd` 盲目倒灌到包含多仓历史补采轮次的整批消息上；
    - 无任何显式工作区事实时返回 ``None``，保持存量 13 键 v2 信封逐字节兼容。
    """

    extracted = extract_batch_workspaces(protocol, payload, batch)
    if _session_contradicts_explicit(extracted, explicit_cwd=explicit_cwd, home=home):
        return BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_UNSCOPED, batch_workspace=None)
    by_seq = {msg.sequence: (msg.logical_message_id or msg.message_id) for msg in batch.messages}
    assignments, prompt_states = _prompt_assignments(extracted, by_seq, home=home)
    batch_state, batch_ws = _batch_level_state(extracted, prompt_states, explicit_cwd=explicit_cwd, home=home)
    record = BatchWorkspaceRecord(batch_state=batch_state, batch_workspace=batch_ws, messages=assignments)
    return None if record.is_pure_inherit else record


def has_session_workspace_contradiction(
    protocol: str,
    payload: object,
    batch: ConversationBatch,
    *,
    explicit_cwd: str | None,
    home: Path | None = None,
) -> bool:
    """判定显式会话头目录与显式 HTTP ``cwd`` 是否冲突。"""

    return _session_contradicts_explicit(
        extract_batch_workspaces(protocol, payload, batch), explicit_cwd=explicit_cwd, home=home
    )


def _session_contradicts_explicit(extracted: BatchWorkspaces, *, explicit_cwd: str | None, home: Path | None) -> bool:
    if not extracted.session_explicit or explicit_cwd is None:
        return False
    return _to_state(extracted.session_cwd, given=True, home=home) != _to_state(explicit_cwd, given=True, home=home)


def _to_state(raw_cwd: str | None, *, given: bool, home: Path | None) -> tuple[WorkspaceEntryState, str | None]:
    if not given:
        return WorkspaceEntryState.INHERIT, None
    strict_ws = canonicalize_strict_workspace(raw_cwd, home=home)
    if strict_ws is not None:
        return WorkspaceEntryState.EXPLICIT_WORKSPACE, strict_ws
    return WorkspaceEntryState.EXPLICIT_UNSCOPED, None


def _prompt_assignments(
    extracted: BatchWorkspaces,
    by_seq: dict[int, str],
    *,
    home: Path | None,
) -> tuple[tuple[MessageWorkspaceAssignment, ...], set[tuple[WorkspaceEntryState, str | None]]]:
    items: list[MessageWorkspaceAssignment] = []
    seen_ids: set[str] = set()
    states: set[tuple[WorkspaceEntryState, str | None]] = set()
    for seq, raw_cwd, given in extracted.prompt_cwds:
        if not given:
            continue
        logical_id = by_seq.get(seq)
        if logical_id is None or logical_id in seen_ids:
            continue
        state, ws = _to_state(raw_cwd, given=True, home=home)
        seen_ids.add(logical_id)
        states.add((state, ws))
        items.append(MessageWorkspaceAssignment(logical_id, state, ws))
    return tuple(items), states


def _batch_level_state(
    extracted: BatchWorkspaces,
    prompt_states: set[tuple[WorkspaceEntryState, str | None]],
    *,
    explicit_cwd: str | None,
    home: Path | None,
) -> tuple[WorkspaceEntryState, str | None]:
    if extracted.session_explicit:
        sess_state, sess_ws = _to_state(extracted.session_cwd, given=True, home=home)
        if explicit_cwd is None:
            return sess_state, sess_ws
        exp_state, exp_ws = _to_state(explicit_cwd, given=True, home=home)
        if (exp_state, exp_ws) == (sess_state, sess_ws):
            return sess_state, sess_ws
        # 显式 HTTP cwd 与转写会话头矛盾时宁标未知、不误标单仓
        return WorkspaceEntryState.EXPLICIT_UNSCOPED, None
    if prompt_states:
        # 无显式会话头但批次内存在逐条 prompt 工作区锚点：保持 batch 级 INHERIT，
        # 让前置续接消息继续继承上一序号真实工作区，新 prompt 在其精确物理序号处切仓
        return WorkspaceEntryState.INHERIT, None
    if extracted.session_cwd is not None:
        sess_state, sess_ws = _to_state(extracted.session_cwd, given=True, home=home)
        if explicit_cwd is None:
            return sess_state, sess_ws
        exp_state, exp_ws = _to_state(explicit_cwd, given=True, home=home)
        return (
            (sess_state, sess_ws)
            if (exp_state, exp_ws) == (sess_state, sess_ws)
            else (
                WorkspaceEntryState.EXPLICIT_UNSCOPED,
                None,
            )
        )
    if explicit_cwd is not None:
        return _to_state(explicit_cwd, given=True, home=home)
    return WorkspaceEntryState.INHERIT, None


__all__ = [
    "build_batch_workspace_record",
    "build_protocol_ingress",
    "build_source_envelope",
    "has_session_workspace_contradiction",
]
