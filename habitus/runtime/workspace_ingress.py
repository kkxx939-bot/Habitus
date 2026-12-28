"""将协议转写与显式 HTTP cwd 规范化为附着在 ConversationSourceEnvelope 上的三态工作区记录。"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from habitus.conversation import ConversationSourceEnvelope, conversation_source_request_digest
from habitus.conversation.source.model import equivalent_request_digests
from habitus.foundation.workspace import (
    BatchWorkspaceRecord,
    MessageWorkspaceAssignment,
    WorkspaceEntryState,
    canonicalize_strict_workspace,
    canonicalize_workspace,
)
from habitus.memory.conversation import ConversationAddress, ConversationIngressRequest
from habitus.pre.conversation import (
    ConversationAdaptation,
    ConversationAdapterContext,
    ConversationAdapterRegistry,
    ConversationBatch,
)
from habitus.pre.conversation.messages import ConversationMessageRole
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
    compat_digests = equivalent_request_digests(
        conversation_id=address.conversation_id,
        started_on=address.started_on,
        protocol=protocol,
        batch=adaptation.batch,
        after_turn=resolved_after_turn,
        omit_tool_call_ids=omit_tool_call_ids,
        batch_workspaces=batch_ws,
    )
    ingress = (
        None
        if delivery_id is None
        else ConversationIngressRequest(delivery_id, request_digest, compatible_request_digests=compat_digests)
    )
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
    if _batch_contradicts_explicit(extracted, explicit_cwd=explicit_cwd, home=home):
        return BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_UNSCOPED, batch_workspace=None)
    by_seq = {msg.sequence: (msg.logical_message_id or msg.message_id) for msg in batch.messages}
    assignments, prompt_states = _prompt_assignments(extracted, by_seq, explicit_cwd=explicit_cwd, home=home)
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


def _normalized_raw_path(raw: str | None) -> Path | None:
    if raw is None or not raw or raw != raw.strip():
        return None
    if any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in raw):
        return None
    try:
        path = Path(raw).expanduser()
        return path.resolve(strict=False) if path.is_absolute() else None
    except (OSError, RuntimeError, ValueError):
        return None


def _same_workspace(raw_a: str | None, raw_b: str | None, *, home: Path | None) -> bool:
    """判断两个原始目录是否指向同一工作区/目录：严格 git 仓优先，其次普通规范目录，最后规范绝对路径，杜绝不同非 git 目录误判相等。"""

    strict_a = canonicalize_strict_workspace(raw_a, home=home)
    strict_b = canonicalize_strict_workspace(raw_b, home=home)
    if strict_a is not None or strict_b is not None:
        return strict_a == strict_b
    canon_a = canonicalize_workspace(raw_a, home=home)
    canon_b = canonicalize_workspace(raw_b, home=home)
    if canon_a is not None or canon_b is not None:
        return canon_a == canon_b
    path_a, path_b = _normalized_raw_path(raw_a), _normalized_raw_path(raw_b)
    return path_a is not None and path_a == path_b


def _switched_to_explicit(extracted: BatchWorkspaces, *, explicit_cwd: str | None, home: Path | None) -> bool:
    """判断批内逐轮工作区是否合法从会话头切到了 ``explicit_cwd``（如 Codex ``turn_context`` 换仓，含切仓后无持久化 PROMPT 的轮）。"""

    if not extracted.session_explicit or explicit_cwd is None:
        return False
    if _same_workspace(extracted.session_cwd, explicit_cwd, home=home):
        return False
    if extracted.latest_explicit:
        return _same_workspace(extracted.latest_cwd, explicit_cwd, home=home)
    explicit_cwds = [raw_cwd for _seq, raw_cwd, given in (extracted.message_cwds or extracted.prompt_cwds) if given]
    if not explicit_cwds:
        return False
    return _same_workspace(explicit_cwds[-1], explicit_cwd, home=home)


def _session_contradicts_explicit(extracted: BatchWorkspaces, *, explicit_cwd: str | None, home: Path | None) -> bool:
    if not extracted.session_explicit or explicit_cwd is None:
        return False
    if _same_workspace(extracted.session_cwd, explicit_cwd, home=home):
        return False
    return not _switched_to_explicit(extracted, explicit_cwd=explicit_cwd, home=home)


def _batch_contradicts_explicit(extracted: BatchWorkspaces, *, explicit_cwd: str | None, home: Path | None) -> bool:
    """判定整批最终显式转写目录是否与显式 HTTP ``cwd`` 矛盾（覆盖带会话头与无会话头的全部协议）。"""

    if explicit_cwd is None:
        return False
    if extracted.session_explicit:
        return _session_contradicts_explicit(extracted, explicit_cwd=explicit_cwd, home=home)
    if extracted.latest_explicit:
        return not _same_workspace(extracted.latest_cwd, explicit_cwd, home=home)
    entries = extracted.message_cwds or extracted.prompt_cwds
    if entries and entries[-1][2]:
        return not _same_workspace(entries[-1][1], explicit_cwd, home=home)
    return False


def unscoped_behavior_batch(batch: ConversationBatch) -> BatchWorkspaces:
    """按本批实际起止序号生成行为层明确无仓标记，防止跨批次冲突写成序号 0 被前批更高序号旧仓覆盖。"""

    seqs = tuple(m.sequence for m in batch.messages if m.role is ConversationMessageRole.PROMPT)
    if not seqs and batch.messages:
        seqs = (batch.messages[0].sequence,)
    first_seq = seqs[0] if seqs else 0
    return BatchWorkspaces(None, tuple((seq, None, True) for seq in seqs), first_seq == 0)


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
    explicit_cwd: str | None = None,
    home: Path | None,
) -> tuple[tuple[MessageWorkspaceAssignment, ...], set[tuple[WorkspaceEntryState, str | None]]]:
    entries = extracted.message_cwds or extracted.prompt_cwds
    last_given_idx = max((i for i, (_seq, _cwd, given) in enumerate(entries) if given), default=-1)
    tail_contradicts = (
        last_given_idx >= 0
        and explicit_cwd is not None
        and not _same_workspace(entries[last_given_idx][1], explicit_cwd, home=home)
    )
    items: list[MessageWorkspaceAssignment] = []
    seen_ids: set[str] = set()
    states: set[tuple[WorkspaceEntryState, str | None]] = set()
    for idx, (seq, raw_cwd, given) in enumerate(entries):
        if not given:
            if not (tail_contradicts and idx > last_given_idx):
                continue
            state, ws = WorkspaceEntryState.EXPLICIT_UNSCOPED, None
        else:
            state, ws = _to_state(raw_cwd, given=True, home=home)
        logical_id = by_seq.get(seq)
        if logical_id is None or logical_id in seen_ids:
            continue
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
        if _same_workspace(extracted.session_cwd, explicit_cwd, home=home) or _switched_to_explicit(
            extracted, explicit_cwd=explicit_cwd, home=home
        ):
            return sess_state, sess_ws
        # 显式 HTTP cwd 与转写会话头矛盾时宁标未知、不误标单仓
        return WorkspaceEntryState.EXPLICIT_UNSCOPED, None
    if prompt_states:
        # 无显式会话头但批次内存在逐条工作区锚点：保持 batch 级 INHERIT，
        # 让前置续接消息继续继承上一序号真实工作区，新锚点在其精确物理序号处切仓
        return WorkspaceEntryState.INHERIT, None
    if extracted.session_cwd is not None:
        sess_state, sess_ws = _to_state(extracted.session_cwd, given=True, home=home)
        if explicit_cwd is None:
            return sess_state, sess_ws
        return (
            (sess_state, sess_ws)
            if _same_workspace(extracted.session_cwd, explicit_cwd, home=home)
            else (
                WorkspaceEntryState.EXPLICIT_UNSCOPED,
                None,
            )
        )
    if explicit_cwd is not None:
        return _to_state(explicit_cwd, given=True, home=home)
    return WorkspaceEntryState.INHERIT, None


def resolve_behavior_workspaces(
    protocol: str,
    payload: object,
    batch: ConversationBatch,
    *,
    explicit_cwd: str | None = None,
    home: Path | None = None,
) -> BatchWorkspaces:
    """按与记忆层完全一致的冲突与尾轮换仓口径，生成行为层 WorkspaceLog 暂存用的 BatchWorkspaces。"""

    extracted = extract_batch_workspaces(protocol, payload, batch)
    if _batch_contradicts_explicit(extracted, explicit_cwd=explicit_cwd, home=home):
        return unscoped_behavior_batch(batch)
    entries = extracted.message_cwds or extracted.prompt_cwds
    if not entries:
        if extracted.session_cwd is not None and explicit_cwd is not None:
            if not _same_workspace(extracted.session_cwd, explicit_cwd, home=home):
                return unscoped_behavior_batch(batch)
        if extracted.empty and explicit_cwd is not None and batch.messages:
            return BatchWorkspaces(None, ((batch.messages[0].sequence, explicit_cwd, True),), False)
        return extracted
    last_given_idx = max((i for i, (_seq, _cwd, given) in enumerate(entries) if given), default=-1)
    tail_contradicts = (
        last_given_idx >= 0
        and explicit_cwd is not None
        and not _same_workspace(entries[last_given_idx][1], explicit_cwd, home=home)
    )
    if not tail_contradicts:
        if last_given_idx < 0 and explicit_cwd is not None:
            return BatchWorkspaces(
                extracted.session_cwd,
                tuple((seq, explicit_cwd, True) for seq, _cwd, _given in entries),
                extracted.session_explicit,
            )
        return extracted
    adjusted = tuple(
        (seq, None, True) if (not given and idx > last_given_idx) else (seq, raw_cwd, given)
        for idx, (seq, raw_cwd, given) in enumerate(entries)
    )
    if extracted.message_cwds:
        return BatchWorkspaces(
            extracted.session_cwd,
            extracted.prompt_cwds,
            extracted.session_explicit,
            extracted.latest_cwd,
            extracted.latest_explicit,
            adjusted,
        )
    return BatchWorkspaces(extracted.session_cwd, adjusted, extracted.session_explicit)


__all__ = [
    "build_batch_workspace_record",
    "build_protocol_ingress",
    "build_source_envelope",
    "has_session_workspace_contradiction",
    "resolve_behavior_workspaces",
    "unscoped_behavior_batch",
]
