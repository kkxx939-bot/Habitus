"""检索阶段的严格工作区过滤、L2 权威二次复验、摘要序号核验与安全裁决（M1）。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import replace

from habitus.foundation.workspace import ScopePolicy, WorkspaceScopeMode
from habitus.memory.conversation import ConversationWorkspaceStore
from habitus.memory.conversation.summary_reference import ConversationSummaryMatch
from habitus.memory.document import MemoryDocument
from habitus.memory.model import MemoryKind
from habitus.memory.recall import MemoryRecallTarget, MemoryTemperature
from habitus.memory.retrieval.model import (
    MemoryMatchedMemory,
    MemorySearchDegradationStage,
    MemorySearchOutcome,
)
from habitus.memory.snapshot import MemorySnapshotReader
from habitus.memory.uri import MemoryURI


def document_matches_policy(document: MemoryDocument, policy: ScopePolicy) -> bool:
    """按 L2 权威字段判断文档是否满足当前检索作用域策略。"""

    if not policy.is_scoped:
        return True
    raw_scope = document.fields.get("scope")
    scope = raw_scope if type(raw_scope) is str else None
    return policy.allows_card(document.kind.value, scope)


def kinds_for_policy(kinds: tuple[MemoryKind, ...], policy: ScopePolicy) -> tuple[MemoryKind, ...]:
    """按作用域策略排除不许暴露的卡片类（严格模式默认排除 tools/；任意模式遵守 include_profile）。"""

    if not policy.is_scoped and policy.include_profile:
        return kinds
    base = kinds if kinds else tuple(MemoryKind)
    filtered = tuple(
        kind
        for kind in base
        if not (policy.is_scoped and kind is MemoryKind.TOOL and policy.exclude_tools)
        and not (kind is MemoryKind.PROFILE and not policy.include_profile)
    )
    return filtered


def verify_l2_document(
    document: MemoryDocument,
    expected_target: MemoryRecallTarget | None,
    policy: ScopePolicy,
) -> str | None:
    """L2 权威复验：严格作用域模式下核对作用域以及 ``(created_at, revision)`` 围栏，不通过时返回错误码。"""

    if not policy.is_scoped:
        return None
    if not document_matches_policy(document, policy):
        return "ScopeMismatch"
    if expected_target is not None:
        if (
            document.metadata.created_at != expected_target.document_created_at
            or document.metadata.revision != expected_target.document_revision
        ):
            return "RevisionMismatch"
    return None


def verify_relations_scoped(
    memories: tuple[MemoryMatchedMemory, ...],
    policy: ScopePolicy,
) -> tuple[tuple[MemoryMatchedMemory, ...], bool]:
    """一跳关系展开后复验全部邻居文档均满足 ``policy``；若发现越权邻居则剥离并标错。"""

    if not policy.is_scoped or not memories:
        return memories, False
    leaked = False
    cleaned: list[MemoryMatchedMemory] = []
    for memory in memories:
        if not memory.related:
            cleaned.append(memory)
            continue
        allowed_related = []
        for item in memory.related:
            if document_matches_policy(item.document, policy):
                allowed_related.append(item)
            else:
                leaked = True
        cleaned.append(replace(memory, related=tuple(allowed_related)))
    return tuple(cleaned), leaked


def verify_summary_match_scoped(
    match: ConversationSummaryMatch,
    workspace_store: ConversationWorkspaceStore | None,
    policy: ScopePolicy,
) -> tuple[bool, bool]:
    """用会话工作区账本校验摘要精确物理序号区间 ``[start_sequence, end_sequence]``。

    返回 ``(allowed, degraded)``：正常按作用域排除返 ``(False, False)``；账本缺失或损坏在严格模式下标降级。
    """

    if not policy.is_scoped:
        return True, False
    if policy.mode is WorkspaceScopeMode.GLOBAL_ONLY:
        return False, False
    if workspace_store is None:
        return False, True
    verdict = workspace_store.verify_range(
        match.reference.address,
        match.summary.start_sequence,
        match.summary.end_sequence,
        policy,
    )
    return verdict.allowed, verdict.degraded


def verify_post_accounting_memories(
    memories: tuple[MemoryMatchedMemory, ...],
    targets: Mapping[MemoryURI, MemoryRecallTarget],
    temperatures: Mapping[MemoryURI, MemoryTemperature | None],
    policy: ScopePolicy,
    *,
    fail_closed: bool = False,
    expected_fields: Mapping[MemoryURI, Mapping[str, object]] | None = None,
    pinned_neighbors: Mapping[MemoryURI, MemoryRecallTarget] | None = None,
    disk_neighbors: Mapping[MemoryURI, MemoryRecallTarget] | None = None,
    drop_all_neighbors: bool = False,
    disk_main: Mapping[MemoryURI, MemoryRecallTarget] | None = None,
    drop_all_mains: bool = False,
) -> tuple[tuple[MemoryMatchedMemory, ...], str | None]:
    """记账前后复核全部交付主卡与一跳邻居的作用域、身份、盘面版本与 COLD_2 字段围栏。"""

    if (not policy.is_scoped and not fail_closed) or not memories:
        return memories, None
    if drop_all_mains:
        return (), "PostAccountingMainReadError"
    error: str | None = None
    kept: list[MemoryMatchedMemory] = []
    for memory in memories:
        main_err = _verify_main_memory(memory, targets, temperatures, policy, expected_fields, disk_main)
        if main_err is not None:
            error = main_err
            continue
        if drop_all_neighbors:
            kept.append(replace(memory, related=()))
            continue
        clean_related, rel_err = _verify_related_neighbors(
            memory, targets, temperatures, policy, expected_fields, pinned_neighbors, disk_neighbors
        )
        if rel_err is not None:
            error = rel_err
        kept.append(replace(memory, related=clean_related))
    return tuple(kept), error


def _verify_main_memory(
    memory: MemoryMatchedMemory,
    targets: Mapping[MemoryURI, MemoryRecallTarget],
    temperatures: Mapping[MemoryURI, MemoryTemperature | None],
    policy: ScopePolicy,
    expected_fields: Mapping[MemoryURI, Mapping[str, object]] | None,
    disk_main: Mapping[MemoryURI, MemoryRecallTarget] | None,
) -> str | None:
    if policy.is_scoped and not document_matches_policy(memory.document, policy):
        return "PostAccountingScopeViolation"
    expected = targets.get(memory.uri)
    if expected is not None:
        if memory.document.metadata.created_at != expected.document_created_at:
            return "PostAccountingIdentityMismatch"
        is_cold = temperatures.get(memory.uri) is MemoryTemperature.COLD_2
        allowed_revs = (
            {expected.document_revision, expected.document_revision + 1} if is_cold else {expected.document_revision}
        )
        if memory.document.metadata.revision not in allowed_revs:
            return "PostAccountingRevisionMismatch"
        if is_cold and expected_fields is not None and memory.uri in expected_fields:
            if memory.document.fields != expected_fields[memory.uri]:
                return "PostAccountingColdFieldsMismatch"
    if disk_main is not None:
        disk_t = disk_main.get(memory.uri)
        if (
            disk_t is None
            or memory.document.metadata.created_at != disk_t.document_created_at
            or memory.document.metadata.revision != disk_t.document_revision
        ):
            return "PostAccountingMainDiskMismatch"
    return None


def _verify_related_neighbors(
    memory: MemoryMatchedMemory,
    targets: Mapping[MemoryURI, MemoryRecallTarget],
    temperatures: Mapping[MemoryURI, MemoryTemperature | None],
    policy: ScopePolicy,
    expected_fields: Mapping[MemoryURI, Mapping[str, object]] | None,
    pinned_neighbors: Mapping[MemoryURI, MemoryRecallTarget] | None,
    disk_neighbors: Mapping[MemoryURI, MemoryRecallTarget] | None,
) -> tuple[tuple, str | None]:
    error: str | None = None
    clean_related = []
    for item in memory.related:
        if policy.is_scoped and not document_matches_policy(item.document, policy):
            error = "PostAccountingNeighborScopeViolation"
            continue
        nb_uri = MemoryURI.from_address(item.document.address)
        # 若该邻居同时是本次直接命中的 COLD_2 主卡且已完成字段校验恢复，允许其 rev+1
        cold_restored = (
            nb_uri in targets
            and temperatures.get(nb_uri) is MemoryTemperature.COLD_2
            and expected_fields is not None
            and nb_uri in expected_fields
            and item.document.fields == expected_fields[nb_uri]
        )
        if _neighbor_target_mismatch(
            item.document, pinned_neighbors, nb_uri, allow_plus_one=cold_restored
        ) or _neighbor_target_mismatch(item.document, disk_neighbors, nb_uri, require_present=True):
            error = "PostAccountingNeighborRevisionMismatch"
            continue
        clean_related.append(item)
    return tuple(clean_related), error


def _neighbor_target_mismatch(
    document: MemoryDocument,
    targets: Mapping[MemoryURI, MemoryRecallTarget] | None,
    uri: MemoryURI,
    *,
    allow_plus_one: bool = False,
    require_present: bool = False,
) -> bool:
    if targets is None:
        return False
    expected = targets.get(uri)
    if expected is None:
        return require_present
    if document.metadata.created_at != expected.document_created_at:
        return True
    allowed = (
        {expected.document_revision, expected.document_revision + 1} if allow_plus_one else {expected.document_revision}
    )
    return document.metadata.revision not in allowed


def classify_search_outcome(
    *,
    has_evidence: bool,
    read_degraded: bool,
) -> tuple[MemorySearchOutcome, bool]:
    """由读阶段完整度与最终交付证据显式计算三态 ``outcome`` 与 ``safe_to_use``（绝不凭 notes 误判 grounded）。"""

    if read_degraded:
        return "degraded", False
    if has_evidence:
        return "grounded", True
    return "empty", True


def pin_neighbor_targets(memories: tuple[MemoryMatchedMemory, ...]) -> dict[MemoryURI, MemoryRecallTarget]:
    """在一跳关系展开后、记账前固定全部邻居的版本目标。"""

    targets: dict[MemoryURI, MemoryRecallTarget] = {}
    for mem in memories:
        for rel in mem.related:
            n_uri = MemoryURI.from_address(rel.document.address)
            targets[n_uri] = MemoryRecallTarget(n_uri, rel.document.metadata.revision, rel.document.metadata.created_at)
    return targets


def read_neighbor_targets(
    snapshot_reader: MemorySnapshotReader,
    memories: tuple[MemoryMatchedMemory, ...],
    *,
    policy: ScopePolicy | None = None,
) -> tuple[dict[MemoryURI, MemoryRecallTarget] | None, str | BaseException | None]:
    """在 fail_closed / 严格作用域复验中读取全部一跳邻居的最新版本目标与作用域；逐条剔除缺失或越权邻居。"""

    uris = tuple(dict.fromkeys(MemoryURI.from_address(rel.document.address) for mem in memories for rel in mem.related))
    return _read_disk_targets(
        snapshot_reader,
        uris,
        policy=policy,
        missing_err="PostAccountingNeighborMissing",
        scope_err="PostAccountingNeighborScopeViolation",
    )


def read_main_targets(
    snapshot_reader: MemorySnapshotReader,
    memories: tuple[MemoryMatchedMemory, ...],
    *,
    policy: ScopePolicy | None = None,
) -> tuple[dict[MemoryURI, MemoryRecallTarget] | None, str | BaseException | None]:
    """在记账前后复验全部主交付卡片的最新版本目标与作用域；逐条记录有效目标并报告首个缺失或越权错误。"""

    uris = tuple(dict.fromkeys(mem.uri for mem in memories))
    return _read_disk_targets(
        snapshot_reader,
        uris,
        policy=policy,
        missing_err="PreAccountingMainMissing",
        scope_err="PreAccountingMainScopeViolation",
    )


def _read_disk_targets(
    snapshot_reader: MemorySnapshotReader,
    uris: tuple[MemoryURI, ...],
    *,
    policy: ScopePolicy | None,
    missing_err: str,
    scope_err: str,
) -> tuple[dict[MemoryURI, MemoryRecallTarget] | None, str | BaseException | None]:
    if not uris:
        return None, None
    try:
        batch = snapshot_reader.read_many(uris)
    except Exception as exc:
        return None, exc
    targets: dict[MemoryURI, MemoryRecallTarget] = {}
    first_err: str | None = None
    for uri in uris:
        snap = batch.get(str(uri))
        if snap is None or not snap.exists or snap.value is None:
            first_err = first_err or missing_err
            continue
        if policy is not None and policy.is_scoped and not document_matches_policy(snap.value, policy):
            first_err = first_err or scope_err
            continue
        targets[uri] = MemoryRecallTarget(uri, snap.value.metadata.revision, snap.value.metadata.created_at)
    return targets, first_err


def collect_fence_neighbors(
    memories: tuple[MemoryMatchedMemory, ...], neighbor_targets: Mapping[MemoryURI, MemoryRecallTarget]
) -> tuple[MemoryRecallTarget, ...]:
    """从待交付主卡中收集所有一跳邻居的已固定版本目标，去重保序供原子记账锁定。"""

    return tuple(
        dict.fromkeys(
            neighbor_targets[MemoryURI.from_address(rel.document.address)]
            for mem in memories
            for rel in mem.related
            if MemoryURI.from_address(rel.document.address) in neighbor_targets
        )
    )


async def verify_disk_memories(
    snapshot_reader: MemorySnapshotReader,
    memories: tuple[MemoryMatchedMemory, ...],
    *,
    card_targets: Mapping[MemoryURI, MemoryRecallTarget],
    card_temperatures: Mapping[MemoryURI, MemoryTemperature | None],
    card_fields: Mapping[MemoryURI, Mapping[str, object]],
    neighbor_targets: Mapping[MemoryURI, MemoryRecallTarget],
    degrade: Callable[[MemorySearchDegradationStage, BaseException | str], None],
    policy: ScopePolicy,
    fail_closed: bool,
) -> tuple[MemoryMatchedMemory, ...]:
    """记账前后统一对主卡与一跳邻居做盘面版本、作用域与 COLD_2 字段围栏复验。"""

    if (not policy.is_scoped and not fail_closed) or not memories:
        return memories
    disk_main, main_err = await asyncio.to_thread(read_main_targets, snapshot_reader, memories, policy=policy)
    if main_err is not None:
        degrade(MemorySearchDegradationStage.VERIFICATION, main_err)
    disk_neighbors, nb_err = await asyncio.to_thread(read_neighbor_targets, snapshot_reader, memories, policy=policy)
    if nb_err is not None:
        degrade(MemorySearchDegradationStage.VERIFICATION, nb_err)
    verified, post_error = verify_post_accounting_memories(
        memories, card_targets, card_temperatures, policy, fail_closed=fail_closed, expected_fields=card_fields,
        pinned_neighbors=neighbor_targets, disk_neighbors=disk_neighbors,
        drop_all_neighbors=disk_neighbors is None and nb_err is not None,
        disk_main=disk_main, drop_all_mains=disk_main is None and main_err is not None,
    )  # fmt: skip
    if post_error is not None:
        degrade(MemorySearchDegradationStage.VERIFICATION, post_error)
    return verified


__all__ = [
    "classify_search_outcome",
    "collect_fence_neighbors",
    "document_matches_policy",
    "kinds_for_policy",
    "pin_neighbor_targets",
    "read_main_targets",
    "read_neighbor_targets",
    "verify_disk_memories",
    "verify_l2_document",
    "verify_post_accounting_memories",
    "verify_relations_scoped",
    "verify_summary_match_scoped",
]
