"""最终交出的卡片记一次"被用到"，整个记账限在留出的时间里。

拿不到锁或到点了就跳过这一次记账并写观测，卡片照常交出：插件到点就断，拿到空的比少记一次热度更糟。
失去版本围栏的卡片（记账时发现内容已经变了）不交出。
"""

from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Protocol

from habitus.foundation.observability import ObservationEvent, ObservationStatus
from habitus.foundation.workspace import ScopePolicy
from habitus.memory.conversation.summary_reference import ConversationSummaryMatch
from habitus.memory.document import MemoryDocument
from habitus.memory.recall import (
    MemoryRecallLifecycle,
    MemoryRecallRetiredError,
    MemoryRecallStorageError,
    MemoryRecallTarget,
)
from habitus.memory.retrieval.assembler import MemoryContextAssembler, MemoryContextAssembly
from habitus.memory.retrieval.model import MemoryMatchedMemory, MemoryRelatedMemory, MemorySearchResult
from habitus.memory.retrieval.records import BehaviorRecord
from habitus.memory.retrieval.scoping import document_matches_policy
from habitus.memory.snapshot import MemorySnapshotReader
from habitus.memory.uri import MemoryURI


class MemoryContextUseReceipt(Protocol):
    @property
    def documents(self) -> tuple[MemoryDocument, ...]: ...

    @property
    def rejected_uris(self) -> tuple[MemoryURI, ...]: ...

    @property
    def skipped_uris(self) -> tuple[MemoryURI, ...]: ...


class MemoryColdProbeExpander(Protocol):
    """展开压缩过的卡片的活动基线，并在交出前完成 L2 恢复与使用确认（``MemoryLifecycleManager`` 满足它）。"""

    def expand_for_probe(self, document: MemoryDocument) -> MemoryDocument: ...

    async def record_context_use(
        self,
        targets: tuple[MemoryRecallTarget, ...],
        *,
        used_at: datetime | None = None,
        lock_wait_seconds: float = 5.0,
    ) -> MemoryContextUseReceipt: ...


@dataclass(frozen=True)
class UseAccounting:
    """记账之后要交出的卡片，以及这一次没记上账的张数（拿不到锁、到点或出错）与围栏拒收张数。"""

    memories: tuple[MemoryMatchedMemory, ...]
    skipped: int
    error_type: str | None = None
    rejected: int = 0


async def account_use(
    memories: tuple[MemoryMatchedMemory, ...],
    *,
    targets: dict[MemoryURI, MemoryRecallTarget],
    used_at: datetime,
    seconds: float,
    recall_lifecycle: MemoryRecallLifecycle,
    expander: MemoryColdProbeExpander | None,
    atomic: bool = False,
    fence_targets: tuple[MemoryRecallTarget, ...] = (),
    snapshot_reader: MemorySnapshotReader | None = None,
    policy: ScopePolicy | None = None,
) -> UseAccounting:
    """在 ``seconds`` 之内给交出的卡片记账；超时或出错时原样交出并报告没记上的张数。"""

    owned = tuple(targets[memory.uri] for memory in memories if memory.uri in targets)
    if not owned:
        return UseAccounting(memories, 0)
    if expander is None:
        return await _account_without_expander(
            memories,
            owned=owned,
            used_at=used_at,
            seconds=seconds,
            recall_lifecycle=recall_lifecycle,
            atomic=atomic,
            fence_targets=fence_targets,
            snapshot_reader=snapshot_reader,
            policy=policy,
        )
    try:
        record_fn: Any = expander.record_context_use
        params = inspect.signature(record_fn).parameters
        kwargs: dict[str, Any] = {"used_at": used_at, "lock_wait_seconds": max(0.0, seconds * 0.8)}
        if atomic and "atomic" in params:
            kwargs["atomic"] = True
        if fence_targets and "fence_targets" in params:
            kwargs["fence_targets"] = fence_targets
        receipt = await asyncio.wait_for(record_fn(owned, **kwargs), timeout=seconds)
    except Exception as exc:
        if atomic:
            return UseAccounting((), 0, type(exc).__name__, rejected=len(owned))
        return UseAccounting(memories, len(owned), type(exc).__name__)
    rejected = set(receipt.rejected_uris)
    confirmed = {MemoryURI.from_address(document.address): document for document in receipt.documents}
    kept = tuple(
        replace(
            memory,
            document=confirmed.get(memory.uri, memory.document),
            related=_reconcile_related(memory, rejected, confirmed),
        )
        for memory in memories
        if memory.uri not in rejected
    )
    return UseAccounting(
        kept,
        len(receipt.skipped_uris),
        (getattr(receipt, "skipped_error_type", None) or "TimeoutError") if receipt.skipped_uris else None,
        rejected=len(rejected),
    )


async def _account_without_expander(
    memories: tuple[MemoryMatchedMemory, ...],
    *,
    owned: tuple[MemoryRecallTarget, ...],
    used_at: datetime,
    seconds: float,
    recall_lifecycle: MemoryRecallLifecycle,
    atomic: bool,
    fence_targets: tuple[MemoryRecallTarget, ...],
    snapshot_reader: MemorySnapshotReader | None,
    policy: ScopePolicy | None,
) -> UseAccounting:
    """无 expander 路径：围栏校验异常一律拒收（不混入 benign skipped），仅已验齐后的纯写账失败才记 skipped。"""

    pre_rejected = 0
    if snapshot_reader is not None and (atomic or (policy is not None and policy.is_scoped)):
        try:
            failed_uris = await asyncio.to_thread(_check_disk_fences, snapshot_reader, owned, fence_targets, policy)
        except Exception as exc:
            return UseAccounting((), 0, type(exc).__name__, rejected=len(owned))
        if failed_uris:
            if atomic:
                return UseAccounting((), 0, "DiskFenceMismatch", rejected=len(owned))
            memories = tuple(
                replace(mem, related=_reconcile_related(mem, failed_uris, {}))
                for mem in memories
                if mem.uri not in failed_uris
            )
            owned = tuple(t for t in owned if t.uri not in failed_uris)
            pre_rejected = len(failed_uris)
            if not owned:
                return UseAccounting(memories, 0, "DiskFenceMismatch", rejected=pre_rejected)
    try:
        await asyncio.wait_for(asyncio.to_thread(recall_lifecycle.record_use, owned, used_at=used_at), timeout=seconds)
        return UseAccounting(memories, 0, rejected=pre_rejected)
    except MemoryRecallRetiredError:
        return UseAccounting((), 0, "MemoryRecallRetiredError", rejected=len(owned) + pre_rejected)
    except (MemoryRecallStorageError, TimeoutError, OSError) as exc:
        return UseAccounting(memories, len(owned), type(exc).__name__, rejected=pre_rejected)
    except Exception as exc:
        if atomic:
            return UseAccounting((), 0, type(exc).__name__, rejected=len(owned) + pre_rejected)
        return UseAccounting(memories, len(owned), type(exc).__name__, rejected=pre_rejected)


def _check_disk_fences(
    snapshot_reader: MemorySnapshotReader,
    owned: tuple[MemoryRecallTarget, ...],
    fence_targets: tuple[MemoryRecallTarget, ...],
    policy: ScopePolicy | None,
) -> set[MemoryURI]:
    """复核全部主卡与一跳邻居盘面版本与作用域，返回不通过的 URI 集合；读盘异常向外抛出以便 fail-closed 拒收。"""

    all_targets = tuple({item.uri: item for item in (*owned, *fence_targets)}.values())
    if not all_targets:
        return set()
    batch = snapshot_reader.read_many(tuple(item.uri for item in all_targets))
    failed: set[MemoryURI] = set()
    for target in all_targets:
        snap = batch.get(str(target.uri))
        if snap is None or not snap.exists or snap.value is None:
            failed.add(target.uri)
            continue
        if (
            snap.value.metadata.created_at != target.document_created_at
            or snap.value.metadata.revision != target.document_revision
        ):
            failed.add(target.uri)
            continue
        if policy is not None and policy.is_scoped and not document_matches_policy(snap.value, policy):
            failed.add(target.uri)
    return failed


def _reconcile_related(
    memory: MemoryMatchedMemory,
    rejected: set[MemoryURI],
    confirmed: dict[MemoryURI, MemoryDocument],
) -> tuple[MemoryRelatedMemory, ...]:
    """剔除指向已拒收卡片的关联项，并将已同步恢复的关联邻居更新为最新文档。"""

    if not memory.related:
        return ()
    cleaned = []
    for item in memory.related:
        neighbor = item.relation.to_uri if item.relation.from_uri == memory.uri else item.relation.from_uri
        if neighbor in rejected:
            continue
        cleaned.append(replace(item, document=confirmed[neighbor]) if neighbor in confirmed else item)
    return tuple(cleaned)


async def assemble_and_account(
    memories: tuple[MemoryMatchedMemory, ...],
    *,
    records: tuple[BehaviorRecord, ...],
    summaries: tuple[ConversationSummaryMatch, ...],
    notes: tuple[str, ...],
    assembler: MemoryContextAssembler,
    targets: dict[MemoryURI, MemoryRecallTarget],
    used_at: datetime,
    seconds: float,
    recall_lifecycle: MemoryRecallLifecycle,
    expander: MemoryColdProbeExpander | None,
    atomic: bool = False,
    fence_targets: tuple[MemoryRecallTarget, ...] = (),
    snapshot_reader: MemorySnapshotReader | None = None,
    policy: ScopePolicy | None = None,
) -> tuple[MemoryContextAssembly, UseAccounting]:
    """先按上下文预算试装配，再只对实际留下的卡片记账；若记账拒收或更新了卡片则按结果重装。"""

    assembly = assembler.assemble(memories, records=records, summaries=summaries, notes=notes, now=used_at)
    accounting = await account_use(
        assembly.memories,
        targets=targets,
        used_at=used_at,
        seconds=seconds,
        recall_lifecycle=recall_lifecycle,
        expander=expander,
        atomic=atomic,
        fence_targets=fence_targets,
        snapshot_reader=snapshot_reader,
        policy=policy,
    )
    if accounting.memories != assembly.memories:
        rebuilt = assembler.assemble(
            accounting.memories, records=records, summaries=summaries, notes=notes, now=used_at
        )
        orig_related = {item.uri: len(item.related) for item in memories}
        cards_trimmed = len(assembly.memories) < len(memories) or any(
            len(item.related) < orig_related.get(item.uri, 0) for item in assembly.memories
        )
        assembly = (
            replace(rebuilt, budget_exhausted=True) if cards_trimmed and not rebuilt.budget_exhausted else rebuilt
        )
    return assembly, accounting


def skipped_accounting_event(skipped: int, error_type: str | None) -> ObservationEvent:
    return ObservationEvent(
        category="retrieval",
        operation="use_accounting",
        status=ObservationStatus.DEGRADED,
        duration_seconds=0.0,
        attributes={"skipped": skipped, "error_type": error_type or "TimeoutError"},
    )


def search_observation_event(result: MemorySearchResult, started: float) -> ObservationEvent:
    return ObservationEvent(
        category="retrieval",
        operation="search",
        status=ObservationStatus.DEGRADED if result.degradations else ObservationStatus.SUCCESS,
        duration_seconds=max(0.0, time.monotonic() - started),
        attributes={
            "rounds": result.rounds,
            "memories": len(result.memories),
            "records": len(result.records),
            "summaries": len(result.summaries),
            "timed_out": result.timed_out,
            "degradations": len(result.degradations),
            "result_count": len(result.memories) + len(result.records) + len(result.summaries),
        },
    )


__all__ = [
    "MemoryColdProbeExpander",
    "MemoryContextUseReceipt",
    "UseAccounting",
    "account_use",
    "assemble_and_account",
    "search_observation_event",
    "skipped_accounting_event",
]
