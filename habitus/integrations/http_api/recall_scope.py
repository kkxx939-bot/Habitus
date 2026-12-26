"""HTTP /memory/recall 工作区作用域策略解析与三态响应装配。"""

from __future__ import annotations

from habitus.foundation.workspace import ScopePolicy, WorkspaceScopeMode, canonicalize_strict_workspace
from habitus.integrations.http_api.schemas import (
    RecallDegradationResult,
    RecallMemoryResult,
    RecallRecordResult,
    RecallResult,
    RecallSummaryResult,
    RememberResult,
)
from habitus.memory.conversation import ConversationAddress
from habitus.memory.retrieval import MemorySearchResult


def resolve_recall_scope(
    cwd: str | None,
    *,
    scope_mode: str | None = None,
    include_profile: bool = True,
) -> ScopePolicy:
    """区分缺省 ``cwd``（历史无作用域兼容）、显式 ``cwd`` 与显式 ``scope_mode`` 契约。"""

    if scope_mode is None:
        if cwd is None:
            return ScopePolicy.unscoped(include_profile=include_profile)
        return ScopePolicy.from_raw_cwd(cwd, strict=True, include_profile=include_profile)
    if scope_mode == WorkspaceScopeMode.UNSCOPED.value:
        if cwd is not None:
            raise ValueError("scope_mode='unscoped' cannot be combined with cwd")
        return ScopePolicy.unscoped(include_profile=include_profile)
    if scope_mode == WorkspaceScopeMode.GLOBAL_ONLY.value:
        return ScopePolicy(
            mode=WorkspaceScopeMode.GLOBAL_ONLY,
            workspace=None,
            include_profile=include_profile,
            exclude_tools=True,
        )
    if scope_mode == WorkspaceScopeMode.STRICT_WORKSPACE.value:
        if cwd is None:
            raise ValueError("scope_mode='strict_workspace' requires a valid cwd")
        canon = canonicalize_strict_workspace(cwd)
        if canon is None:
            raise ValueError("scope_mode='strict_workspace' requires cwd to resolve to a valid git repository root")
        return ScopePolicy(
            mode=WorkspaceScopeMode.STRICT_WORKSPACE,
            workspace=canon,
            include_profile=include_profile,
            exclude_tools=True,
        )
    raise ValueError(f"unsupported scope_mode: {scope_mode!r}")


def build_recall_result(result: MemorySearchResult) -> RecallResult:
    """将领域 ``MemorySearchResult`` 映射为包含三态 ``outcome`` 与 ``safe_to_use`` 的 HTTP 响应。"""

    return RecallResult(
        query=result.query,
        context=result.context,
        memories=[RecallMemoryResult(uri=str(memory.uri)) for memory in result.memories],
        records=[RecallRecordResult(address=record.address) for record in result.records],
        summaries=[RecallSummaryResult(reference=match.reference.identity) for match in result.summaries],
        notes=list(result.notes),
        degradations=[
            RecallDegradationResult(stage=item.stage.value, error_type=item.error_type) for item in result.degradations
        ],
        budget_exhausted=result.budget_exhausted,
        timed_out=result.timed_out,
        outcome=result.outcome,
        safe_to_use=result.safe_to_use,
    )


async def zero_advance_remember(
    runtime: object,
    address: ConversationAddress,
    *,
    after_turn: bool | None,
    ignored_items: int,
) -> RememberResult:
    """Pi 整批记录均被 habitus_recall_workspace 双层剥离时返回零推进幂等回执。"""

    next_seq = await runtime.conversation_cursor(address)  # type: ignore[attr-defined]
    return RememberResult(
        ignored_items=ignored_items,
        after_turn=bool(after_turn),
        next_sequence=next_seq,
        jobs=[],
        consistency=[],
    )


__all__ = ["build_recall_result", "resolve_recall_scope", "zero_advance_remember"]
