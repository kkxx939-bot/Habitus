"""原子批量 L2 使用确认与只读邻居围栏锁定辅助实现。

按严格无环锁序（Tier 1: ``memory-lifecycle-operation`` 字典序 → Tier 2: ``memory-document`` 字典序）
同时锁定全部主卡与一跳邻居围栏，并用 ``PathLock.fenced`` 在提交前核验全部租约所有权。
含 COLD_2 的原子批采用两阶段提交：Phase 1 在单个 Tier-1 锁内一次完成校验、L2 写盘并直接落盘
``DERIVED_PENDING``（全程不暴露 ``PREPARED``/``L2_COMMITTED`` 给维护线程或取消路径），Phase 2 持全量
Tier-1 + Tier-2 锁一次验齐（含 SQLite 陈旧状态预检）后用单事务 ``record_use`` 原子提交全部卡片。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from contextlib import ExitStack
from datetime import datetime
from typing import TYPE_CHECKING

from habitus.infrastructure.store.contracts import LeaseGuard
from habitus.memory.compaction.lifecycle_fences import (
    matches_operation_source,
    matches_target,
)
from habitus.memory.compaction.operation import (
    MemoryLifecycleOperation,
    MemoryLifecycleOperationKind,
    MemoryLifecycleOperationPhase,
    MemoryLifecycleOperationStore,
)
from habitus.memory.document import MemoryDocument
from habitus.memory.recall import MemoryRecallRetiredError, MemoryRecallStorageError, MemoryRecallTarget
from habitus.memory.snapshot import MemorySnapshot, MemorySnapshotReader
from habitus.memory.tree.lock_key import MemoryDocumentLockKeyspace
from habitus.memory.uri import MemoryURI

if TYPE_CHECKING:
    from habitus.memory.compaction.context_use import MemoryContextUseAcknowledger, MemoryContextUseResult

_LOGGER = logging.getLogger(__name__)


class RevisionFenceLostError(RuntimeError):
    """L2 文档版本、生命周期态或只读邻居围栏在记账前已漂移或校验出错。"""


def preflight_targets(
    ack: MemoryContextUseAcknowledger,
    targets: tuple[MemoryRecallTarget, ...],
    *,
    require_cold_baseline: bool = True,
) -> tuple[MemoryURI, ...]:
    """只读预检目标的版本围栏、生命周期挂起操作、退休态与（主卡）COLD_2 基线；任何读盘/损坏异常一律拒收。"""

    failed: list[MemoryURI] = []
    for target in targets:
        try:
            if not _preflight_one(ack, target, require_cold_baseline=require_cold_baseline):
                failed.append(target.uri)
        except Exception:
            failed.append(target.uri)
    return tuple(failed)


def _preflight_one(
    ack: MemoryContextUseAcknowledger, target: MemoryRecallTarget, *, require_cold_baseline: bool
) -> bool:
    snapshot = ack.snapshot_reader.read(target.uri)
    if not matches_target(snapshot, target):
        return False
    pending = ack.operation_store.try_read(target.uri)
    if pending is not None:
        stale_retire = pending.kind is MemoryLifecycleOperationKind.RETIRE and not matches_operation_source(
            snapshot, pending
        )
        derived_restore = (
            pending.kind is MemoryLifecycleOperationKind.RESTORE
            and pending.phase is MemoryLifecycleOperationPhase.DERIVED_PENDING
        )
        if not stale_retire and not derived_restore:
            return False
    state = ack._state_for(target.uri)
    same_doc = (
        state is not None
        and state.document_revision == target.document_revision
        and state.document_created_at == target.document_created_at
    )
    active_recovery = ack.recovery_store.for_compacted(snapshot)
    if (
        state is not None
        and state.document_created_at == target.document_created_at
        and state.retired_at is not None
        and (same_doc or active_recovery is not None)
    ):
        return False
    return not (
        require_cold_baseline
        and state is not None
        and same_doc
        and state.compacted_at is not None
        and active_recovery is None
    )


def abort_prepared_restore(
    snapshot_reader: MemorySnapshotReader,
    operation_store: MemoryLifecycleOperationStore,
    uri: MemoryURI,
    *,
    source_revision: int,
    source_created_at: datetime,
    operation: MemoryLifecycleOperation | None = None,
) -> None:
    """在 Tier-1 锁内等待任何在途 L2 写盘结束后，仅当操作仍处 PREPARED 且盘面未改写时撤回（即使 prepare 期间被取消也能清理）。"""

    try:
        with operation_store.acquire(uri, wait_timeout_seconds=5.0):
            current = operation_store.try_read(uri)
            if current is None or current.phase is not MemoryLifecycleOperationPhase.PREPARED:
                return
            if operation is not None:
                if current.operation_id != operation.operation_id:
                    return
            elif (
                current.kind is not MemoryLifecycleOperationKind.RESTORE
                or current.source_revision != source_revision
                or current.source_created_at != source_created_at
            ):
                return
            snapshot = snapshot_reader.read(uri)
            if matches_operation_source(snapshot, current):
                operation_store.complete_owned(current)
    except Exception:
        return


async def acknowledge_atomic_batch(
    ack: MemoryContextUseAcknowledger,
    targets: tuple[MemoryRecallTarget, ...],
    fence_targets: tuple[MemoryRecallTarget, ...],
    timestamp: datetime,
    lock_wait_seconds: float,
) -> MemoryContextUseResult:
    """严格原子批记账：主卡与邻居围栏按无环锁序一次验齐；任一校验/超时/冷恢复失败一律整批拒收。"""

    from habitus.memory.compaction.context_use import MemoryContextUseResult

    all_target_uris = tuple(t.uri for t in targets)
    deadline = time.monotonic() + max(0.0, lock_wait_seconds)
    try:
        reg_docs, cold_targets, reg_targets, reg_skipped, skip_err = await asyncio.to_thread(
            _prepare_locked_batch, ack, targets, fence_targets, timestamp, deadline
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        return MemoryContextUseResult((), all_target_uris, ())
    if not cold_targets:
        return MemoryContextUseResult(reg_docs, (), reg_skipped, skip_err)
    return await _acknowledge_cold_then_regular(
        ack, targets, cold_targets, reg_targets, fence_targets, timestamp, deadline
    )


async def _acknowledge_cold_then_regular(
    ack: MemoryContextUseAcknowledger,
    all_targets: tuple[MemoryRecallTarget, ...],
    cold_targets: tuple[MemoryRecallTarget, ...],
    regular_targets: tuple[MemoryRecallTarget, ...],
    fence_targets: tuple[MemoryRecallTarget, ...],
    timestamp: datetime,
    deadline: float,
) -> MemoryContextUseResult:
    from habitus.memory.compaction.context_use import MemoryContextUseResult

    all_uris = tuple(t.uri for t in all_targets)
    restored_ops: dict[MemoryURI, str] = {}
    restored_targets: list[MemoryRecallTarget] = []
    expected_fields: dict[MemoryURI, Mapping[str, object]] = {}
    try:
        for target in cold_targets:
            if fence_targets:
                failed_f = await asyncio.to_thread(preflight_targets, ack, fence_targets, require_cold_baseline=False)
                if failed_f:
                    return MemoryContextUseResult((), all_uris, ())
            if regular_targets:
                failed_r = await asyncio.to_thread(preflight_targets, ack, regular_targets, require_cold_baseline=True)
                if failed_r:
                    return MemoryContextUseResult((), all_uris, ())
            op_id, restored_target, fields = await asyncio.to_thread(
                _restore_cold_to_derived_pending_locked, ack, target, timestamp, deadline
            )
            restored_ops[restored_target.uri] = op_id
            restored_targets.append(restored_target)
            expected_fields[restored_target.uri] = fields
        docs = await asyncio.to_thread(
            _commit_phase2_mixed_batch,
            ack,
            tuple(restored_targets),
            regular_targets,
            fence_targets,
            restored_ops,
            expected_fields,
            timestamp,
            deadline,
        )
        return MemoryContextUseResult(docs, (), ())
    except asyncio.CancelledError:
        raise
    except Exception:
        return MemoryContextUseResult((), all_uris, ())


def _restore_cold_to_derived_pending_locked(
    ack: MemoryContextUseAcknowledger, target: MemoryRecallTarget, timestamp: datetime, deadline: float
) -> tuple[str, MemoryRecallTarget, Mapping[str, object]]:
    """Phase 1：在单个 Tier-1 锁内一次完成冷卡校验、L2 写盘与直接落盘 DERIVED_PENDING，杜绝 PREPARED 暴露窗口。"""

    rem = max(0.0, deadline - time.monotonic())
    with ack.operation_store.acquire(target.uri, wait_timeout_seconds=rem):
        snapshot, state, detailed = _validate_cold_under_tier1(ack, target)
        ack.operation_runner.restore_steps.committer.replace_fields(snapshot, detailed.fields)
        restored = ack.snapshot_reader.read(target.uri)
        if (
            not restored.exists
            or restored.value is None
            or restored.value.metadata.created_at != target.document_created_at
            or restored.value.metadata.revision != target.document_revision + 1
            or restored.value.fields != detailed.fields
        ):
            raise RevisionFenceLostError("restored L2 fingerprint mismatch before DERIVED_PENDING write")
        try:
            op = ack.operation_store.record_derived_pending_owned(
                MemoryLifecycleOperationKind.RESTORE,
                snapshot,
                restored,
                planned_fields=detailed.fields,
                expected_state_version=0 if state is None else state.version,
                prepared_at=timestamp,
            )
        except Exception:
            try:
                ack.recovery_store.delete(target.uri)
            except Exception:
                _LOGGER.warning("best-effort recovery delete failed after DERIVED_PENDING write error", exc_info=True)
            raise
    return (
        op.operation_id,
        MemoryRecallTarget(target.uri, restored.value.metadata.revision, target.document_created_at),
        detailed.fields,
    )


def _validate_cold_under_tier1(ack: MemoryContextUseAcknowledger, target: MemoryRecallTarget):
    pending = ack.operation_store.try_read(target.uri)
    snapshot = ack.snapshot_reader.read(target.uri)
    if not matches_target(snapshot, target):
        raise RevisionFenceLostError("COLD_2 target changed before Phase 1 restore")
    if (
        pending is not None
        and pending.kind is MemoryLifecycleOperationKind.RETIRE
        and not matches_operation_source(snapshot, pending)
    ):
        _discard_stale_retirement_fenced(ack, target, pending)
        pending = None
    allowed_restore = (
        pending is not None
        and pending.kind is MemoryLifecycleOperationKind.RESTORE
        and pending.phase is MemoryLifecycleOperationPhase.DERIVED_PENDING
    )
    if pending is not None and not allowed_restore:
        raise RevisionFenceLostError("unfinished lifecycle operation before Phase 1 restore")
    state = ack._state_for(target.uri)
    same_doc = (
        state is not None
        and state.document_revision == target.document_revision
        and state.document_created_at == target.document_created_at
    )
    active_recovery = ack.recovery_store.for_compacted(snapshot)
    if (
        state is not None
        and state.document_created_at == target.document_created_at
        and state.retired_at is not None
        and (same_doc or active_recovery is not None)
    ):
        raise RevisionFenceLostError("COLD_2 target entered retirement before Phase 1 restore")
    if active_recovery is None:
        raise RevisionFenceLostError("COLD_2 recovery baseline missing before Phase 1 restore")
    detailed = ack.recovery_store.restore(
        target.uri, created_at=target.document_created_at, compacted_snapshot=snapshot
    )
    return snapshot, state, detailed


def _commit_phase2_mixed_batch(
    ack: MemoryContextUseAcknowledger,
    restored_targets: tuple[MemoryRecallTarget, ...],
    regular_targets: tuple[MemoryRecallTarget, ...],
    fence_targets: tuple[MemoryRecallTarget, ...],
    restored_ops: Mapping[MemoryURI, str],
    expected_fields: Mapping[MemoryURI, Mapping[str, object]],
    timestamp: datetime,
    deadline: float,
) -> tuple[MemoryDocument, ...]:
    all_commit = (*restored_targets, *regular_targets)
    all_uris = sorted({*(t.uri for t in all_commit), *(f.uri for f in fence_targets)}, key=str)
    doc_keys = MemoryDocumentLockKeyspace(ack.operation_store.tree.root)
    stale_scan_clears: list[MemoryURI] = []
    with ExitStack() as stack:
        guards = _acquire_two_tier_locks(stack, ack, all_uris, doc_keys, deadline)
        with ack.operation_store.path_lock.fenced(guards):
            if preflight_targets(ack, regular_targets, require_cold_baseline=True) or preflight_targets(
                ack, fence_targets, require_cold_baseline=False
            ):
                raise RevisionFenceLostError("phase-2 preflight failed under lock")
            regular_ready, nested_cold, stale_scan_clears = _classify_locked_targets(ack, regular_targets)
            if nested_cold:
                raise RevisionFenceLostError("regular target became COLD_2 before phase-2 commit")
            restored_docs = _verify_restored_targets(ack, restored_targets, restored_ops, expected_fields)
            _assert_no_stale_recall_states(ack, all_commit)
            states = ack.recall_lifecycle.record_use(all_commit, used_at=timestamp)
            _assert_recorded_states(ack, all_commit, states)
            reg_docs = _finalize_regular_docs(ack, regular_ready, best_effort_cleanup=True)
    _clear_scan_failures_best_effort(ack, stale_scan_clears)
    return (*restored_docs, *reg_docs)


def _verify_restored_targets(
    ack: MemoryContextUseAcknowledger,
    restored_targets: tuple[MemoryRecallTarget, ...],
    restored_ops: Mapping[MemoryURI, str],
    expected_fields: Mapping[MemoryURI, Mapping[str, object]],
) -> tuple[MemoryDocument, ...]:
    docs: list[MemoryDocument] = []
    for target in restored_targets:
        op_id = restored_ops[target.uri]
        current_op = ack.operation_store.try_read(target.uri)
        # 允许 Phase 1 的 DERIVED_PENDING 或已被 maintain() 刷完派生后正常清理为 None
        if current_op is not None and not (
            current_op.operation_id == op_id
            and current_op.kind is MemoryLifecycleOperationKind.RESTORE
            and current_op.phase is MemoryLifecycleOperationPhase.DERIVED_PENDING
        ):
            raise RevisionFenceLostError("RESTORE operation changed before phase-2 commit")
        snap = ack.snapshot_reader.read(target.uri)
        if not matches_target(snap, target) or snap.value is None or snap.value.fields != expected_fields[target.uri]:
            raise RevisionFenceLostError("restored COLD_2 card changed before phase-2 commit")
        docs.append(snap.value)
    return tuple(docs)


def _acquire_two_tier_locks(
    stack: ExitStack,
    ack: MemoryContextUseAcknowledger,
    all_uris: list[MemoryURI],
    doc_keys: MemoryDocumentLockKeyspace,
    deadline: float,
) -> tuple[LeaseGuard, ...]:
    guards: list[LeaseGuard] = []
    for uri in all_uris:
        guards.append(
            stack.enter_context(
                ack.operation_store.acquire(uri, wait_timeout_seconds=max(0.0, deadline - time.monotonic()))
            )
        )
    for uri in all_uris:
        guards.append(
            stack.enter_context(
                ack.operation_store.path_lock.acquire(
                    doc_keys.key(uri), wait_timeout_seconds=max(0.0, deadline - time.monotonic())
                )
            )
        )
    return tuple(guards)


def _prepare_locked_batch(
    ack: MemoryContextUseAcknowledger,
    targets: tuple[MemoryRecallTarget, ...],
    fence_targets: tuple[MemoryRecallTarget, ...],
    timestamp: datetime,
    deadline: float,
) -> tuple[
    tuple[MemoryDocument, ...],
    tuple[MemoryRecallTarget, ...],
    tuple[MemoryRecallTarget, ...],
    tuple[MemoryURI, ...],
    str | None,
]:
    all_uris = sorted({*(t.uri for t in targets), *(f.uri for f in fence_targets)}, key=str)
    doc_keys = MemoryDocumentLockKeyspace(ack.operation_store.tree.root)
    stale_scan_clears: list[MemoryURI] = []
    with ExitStack() as stack:
        guards = _acquire_two_tier_locks(stack, ack, all_uris, doc_keys, deadline)
        with ack.operation_store.path_lock.fenced(guards):
            if preflight_targets(ack, targets, require_cold_baseline=True) or preflight_targets(
                ack, fence_targets, require_cold_baseline=False
            ):
                raise RevisionFenceLostError("atomic preflight failed under lock")
            regular_ready, cold_targets, stale_scan_clears = _classify_locked_targets(ack, targets)
            if cold_targets:
                result: tuple[
                    tuple[MemoryDocument, ...],
                    tuple[MemoryRecallTarget, ...],
                    tuple[MemoryRecallTarget, ...],
                    tuple[MemoryURI, ...],
                    str | None,
                ] = ((), cold_targets, tuple(item[0] for item in regular_ready), (), None)
            else:
                result = _commit_locked_regular_batch(ack, regular_ready, timestamp)
    # 退出 fenced 后尽力清 scan_store 旧失败记录：绝不阻塞 SQLite 锁库，也不因清理报错反悔已提交批次
    _clear_scan_failures_best_effort(ack, stale_scan_clears)
    return result


def _classify_locked_targets(
    ack: MemoryContextUseAcknowledger, targets: tuple[MemoryRecallTarget, ...]
) -> tuple[list[tuple[MemoryRecallTarget, MemorySnapshot, bool]], tuple[MemoryRecallTarget, ...], list[MemoryURI]]:
    regular_ready: list[tuple[MemoryRecallTarget, MemorySnapshot, bool]] = []
    cold_targets: list[MemoryRecallTarget] = []
    stale_scan_clears: list[MemoryURI] = []
    for target in targets:
        pending = ack.operation_store.try_read(target.uri)
        snapshot = ack.snapshot_reader.read(target.uri)
        if not matches_target(snapshot, target):
            raise RevisionFenceLostError("target changed under lock")
        if (
            pending is not None
            and pending.kind is MemoryLifecycleOperationKind.RETIRE
            and not matches_operation_source(snapshot, pending)
        ):
            _discard_stale_retirement_fenced(ack, target, pending)
            stale_scan_clears.append(target.uri)
            pending = None
        allowed_restore = (
            pending is not None
            and pending.kind is MemoryLifecycleOperationKind.RESTORE
            and pending.phase is MemoryLifecycleOperationPhase.DERIVED_PENDING
        )
        if pending is not None and not allowed_restore:
            raise RevisionFenceLostError("unfinished lifecycle operation under lock")
        state = ack._state_for(target.uri)
        same_doc = (
            state is not None
            and state.document_revision == target.document_revision
            and state.document_created_at == target.document_created_at
        )
        active_recovery = ack.recovery_store.for_compacted(snapshot)
        if (state is not None and same_doc and state.compacted_at is not None) or active_recovery is not None:
            cold_targets.append(target)
        else:
            regular_ready.append((target, snapshot, allowed_restore))
    return regular_ready, tuple(cold_targets), stale_scan_clears


def _discard_stale_retirement_fenced(
    ack: MemoryContextUseAcknowledger, target: MemoryRecallTarget, pending: MemoryLifecycleOperation
) -> None:
    stale_state = ack._state_for(target.uri)
    if (
        stale_state is not None
        and stale_state.document_revision == pending.source_revision
        and stale_state.document_created_at == pending.source_created_at
    ):
        ack.recall_lifecycle.forget((target.uri,))
    ack.recovery_store.delete(target.uri)
    ack.operation_store.complete_owned(pending)


def _clear_scan_failures_best_effort(ack: MemoryContextUseAcknowledger, uris: list[MemoryURI]) -> None:
    for uri in uris:
        try:
            ack.scan_store.clear_failure(uri)
        except Exception:
            _LOGGER.warning("best-effort scan failure cleanup failed for %s", uri, exc_info=True)


def _assert_no_stale_recall_states(ack: MemoryContextUseAcknowledger, targets: tuple[MemoryRecallTarget, ...]) -> None:
    """写 SQLite 前预检任一目标在热度库中是否已有更新版本或退休态，避免多卡批在 SQLite 内出现部分跳过/部分提交。"""

    if not ack.recall_lifecycle.config.enabled:
        return
    for target in targets:
        st = ack._state_for(target.uri)
        if st is None:
            continue
        if st.document_created_at > target.document_created_at or (
            st.document_created_at == target.document_created_at and st.document_revision > target.document_revision
        ):
            raise RevisionFenceLostError("stale target detected in recall store before record_use")
        if (
            st.document_created_at == target.document_created_at
            and st.document_revision == target.document_revision
            and st.retired_at is not None
        ):
            raise RevisionFenceLostError("retiring target detected in recall store before record_use")


def _commit_locked_regular_batch(
    ack: MemoryContextUseAcknowledger,
    regular_ready: list[tuple[MemoryRecallTarget, MemorySnapshot, bool]],
    timestamp: datetime,
) -> tuple[
    tuple[MemoryDocument, ...],
    tuple[MemoryRecallTarget, ...],
    tuple[MemoryRecallTarget, ...],
    tuple[MemoryURI, ...],
    str | None,
]:
    if not regular_ready:
        return (), (), (), (), None
    regular_targets = tuple(item[0] for item in regular_ready)
    _assert_no_stale_recall_states(ack, regular_targets)
    try:
        states = ack.recall_lifecycle.record_use(regular_targets, used_at=timestamp)
    except MemoryRecallRetiredError as exc:
        raise RevisionFenceLostError("target entered retirement before record_use") from exc
    except (MemoryRecallStorageError, TimeoutError, OSError) as exc:
        docs = tuple(snapshot.value for _t, snapshot, _a in regular_ready if isinstance(snapshot.value, MemoryDocument))
        return docs, (), (), tuple(t.uri for t in regular_targets), type(exc).__name__
    _assert_recorded_states(ack, regular_targets, states)
    return _finalize_regular_docs(ack, regular_ready, best_effort_cleanup=True), (), (), (), None


def _assert_recorded_states(
    ack: MemoryContextUseAcknowledger, targets: tuple[MemoryRecallTarget, ...], states: tuple
) -> None:
    if not ack.recall_lifecycle.config.enabled:
        return
    by_uri = {state.uri: state for state in states}
    for target in targets:
        st = by_uri.get(target.uri)
        if (
            st is None
            or st.document_revision != target.document_revision
            or st.document_created_at != target.document_created_at
        ):
            raise RevisionFenceLostError("batch record_use lost its revision fence")


def _finalize_regular_docs(
    ack: MemoryContextUseAcknowledger,
    regular_ready: list[tuple[MemoryRecallTarget, MemorySnapshot, bool]],
    *,
    best_effort_cleanup: bool = False,
) -> tuple[MemoryDocument, ...]:
    docs_out: list[MemoryDocument] = []
    for target, snapshot, allowed_restore in regular_ready:
        assert isinstance(snapshot.value, MemoryDocument)
        if not allowed_restore:
            try:
                ack.recovery_store.delete(target.uri)
            except Exception:
                if not best_effort_cleanup:
                    raise
                _LOGGER.warning(
                    "best-effort recovery cleanup failed after record_use for %s", target.uri, exc_info=True
                )
        docs_out.append(snapshot.value)
    return tuple(docs_out)


__all__ = ["RevisionFenceLostError", "abort_prepared_restore", "acknowledge_atomic_batch", "preflight_targets"]
