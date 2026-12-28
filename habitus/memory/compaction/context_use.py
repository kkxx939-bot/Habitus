"""最终模型可见 Context 的 L2 使用确认与 COLD_2 同步恢复。

只有真正进入最终 Context 的 L2 才计一次成功使用；已压缩（COLD_2）的节点必须先经耐久 RESTORE operation 恢复
完整字段，再把恢复后的文档交给调用方。另提供只为 Context 预算临时展开活动基线的只读入口。
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime

from habitus.memory.compaction.context_use_atomic import (
    RevisionFenceLostError as _RevisionFenceLostError,
)
from habitus.memory.compaction.context_use_atomic import (
    abort_prepared_restore,
    acknowledge_atomic_batch,
    preflight_targets,
)
from habitus.memory.compaction.lifecycle_fences import (
    lifecycle_state,
    lifecycle_timestamp,
    matches_operation_source,
    matches_target,
)
from habitus.memory.compaction.operation import (
    MemoryLifecycleOperation,
    MemoryLifecycleOperationKind,
    MemoryLifecycleOperationPhase,
    MemoryLifecycleOperationStore,
)
from habitus.memory.compaction.operation_runner import MemoryLifecycleOperationRunner
from habitus.memory.compaction.recovery import MemoryRecoveryStore
from habitus.memory.compaction.scan import MemoryLifecycleScanStore
from habitus.memory.document import MemoryDocument
from habitus.memory.recall import (
    MemoryRecallLifecycle,
    MemoryRecallRetiredError,
    MemoryRecallState,
    MemoryRecallStorageError,
    MemoryRecallTarget,
)
from habitus.memory.snapshot import MemorySnapshot, MemorySnapshotReader
from habitus.memory.uri import MemoryURI

_LOGGER = logging.getLogger(__name__)


class _RecordUseStorageError(RuntimeError):
    """L2 版本围栏已通过，仅 recall_lifecycle.record_use 写盘出错（保留已验证文档、记 skipped 而非 rejected）。"""

    def __init__(self, document: MemoryDocument, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.document = document
        self.cause = cause


@dataclass(frozen=True)
class MemoryContextUseResult:
    """``documents`` 是确认过的（COLD_2 已恢复）；``rejected_uris`` 失去了版本围栏，不能交出；
    ``skipped_uris`` 只是这一次没拿到锁、没记账，卡片本身照常可用。"""

    documents: tuple[MemoryDocument, ...]
    rejected_uris: tuple[MemoryURI, ...]
    skipped_uris: tuple[MemoryURI, ...] = ()
    skipped_error_type: str | None = None


class MemoryContextUseAcknowledger:
    """确认最终 Context 使用；COLD_2 目标交给耐久 RESTORE operation 同步恢复。"""

    def __init__(
        self,
        snapshot_reader: MemorySnapshotReader,
        recall_lifecycle: MemoryRecallLifecycle,
        recovery_store: MemoryRecoveryStore,
        operation_store: MemoryLifecycleOperationStore,
        scan_store: MemoryLifecycleScanStore,
        operation_runner: MemoryLifecycleOperationRunner,
        *,
        clock: Callable[[], datetime],
    ) -> None:
        self.snapshot_reader = snapshot_reader
        self.recall_lifecycle = recall_lifecycle
        self.recovery_store = recovery_store
        self.operation_store = operation_store
        self.scan_store = scan_store
        self.operation_runner = operation_runner
        self.clock = clock

    async def record_context_use(
        self,
        targets: tuple[MemoryRecallTarget, ...],
        *,
        used_at: datetime | None = None,
        lock_wait_seconds: float = 5.0,
        atomic: bool = False,
        fence_targets: tuple[MemoryRecallTarget, ...] = (),
    ) -> MemoryContextUseResult:
        """最终模型可见 Context 的 L2 才计成功；COLD_2 必须先同步恢复。拿不到锁的跳过这一次记账。"""

        if len({item.uri for item in targets}) != len(targets):
            raise ValueError("context use targets must be unique")
        timestamp = lifecycle_timestamp(self.clock() if used_at is None else used_at)
        unique_fences = tuple(
            {item.uri: item for item in fence_targets if item.uri not in {t.uri for t in targets}}.values()
        )
        if atomic and (targets or unique_fences):
            failed_main = await asyncio.to_thread(preflight_targets, self, targets, require_cold_baseline=True)
            failed_fences = await asyncio.to_thread(preflight_targets, self, unique_fences, require_cold_baseline=False)
            if failed_main or failed_fences:
                return MemoryContextUseResult((), tuple(t.uri for t in targets), ())
        if atomic and targets:
            return await acknowledge_atomic_batch(self, targets, unique_fences, timestamp, lock_wait_seconds)
        documents: list[MemoryDocument] = []
        rejected: list[MemoryURI] = []
        skipped: list[MemoryURI] = []
        skipped_err: str | None = None
        if unique_fences:
            failed_non_atomic_fences = await asyncio.to_thread(
                preflight_targets, self, unique_fences, require_cold_baseline=False
            )
            rejected.extend(failed_non_atomic_fences)
        for target in targets:
            try:
                documents.append(await self._acknowledge(target, timestamp, lock_wait_seconds))
            except asyncio.CancelledError:
                raise
            except _RecordUseStorageError as exc:
                documents.append(exc.document)
                skipped.append(target.uri)
                skipped_err = skipped_err or type(exc.cause).__name__
            except TimeoutError:
                skipped.append(target.uri)
                skipped_err = skipped_err or "TimeoutError"
            except Exception:
                rejected.append(target.uri)
        return MemoryContextUseResult(tuple(documents), tuple(dict.fromkeys(rejected)), tuple(skipped), skipped_err)

    async def _acknowledge(
        self, target: MemoryRecallTarget, timestamp: datetime, lock_wait_seconds: float
    ) -> MemoryDocument:
        snapshot, state, detailed = await asyncio.to_thread(
            self._prepare_context_use,
            target,
            timestamp,
            lock_wait_seconds,
        )
        if detailed is None:
            assert isinstance(snapshot.value, MemoryDocument)
            return snapshot.value
        return await _restore_cold_non_atomic(
            self,
            target,
            snapshot,
            state,
            detailed,
            timestamp,
            lock_wait_seconds,
        )

    def _prepare_context_use(
        self,
        target: MemoryRecallTarget,
        timestamp: datetime,
        lock_wait_seconds: float,
    ) -> tuple[MemorySnapshot, MemoryRecallState | None, MemoryDocument | None]:
        """在 operation URI 锁内提交普通 use，或冻结待恢复的精确来源；等锁超时抛 ``TimeoutError``。"""

        with self.operation_store.acquire(target.uri, wait_timeout_seconds=lock_wait_seconds):
            pending = self.operation_store.try_read(target.uri)
            snapshot = self.snapshot_reader.read(target.uri)
            if not matches_target(snapshot, target):
                raise RuntimeError("final Context target changed before use acknowledgement")
            if (
                pending is not None
                and pending.kind is MemoryLifecycleOperationKind.RETIRE
                and not matches_operation_source(snapshot, pending)
            ):
                self._discard_stale_retirement(target, pending)
                pending = None
            allowed_pending_restore = (
                pending is not None
                and pending.kind is MemoryLifecycleOperationKind.RESTORE
                and pending.phase is MemoryLifecycleOperationPhase.DERIVED_PENDING
            )
            if pending is not None and not allowed_pending_restore:
                raise RuntimeError("memory has an unfinished lifecycle operation")
            state = self._state_for(target.uri)
            same_state_document = (
                state is not None
                and state.document_revision == target.document_revision
                and state.document_created_at == target.document_created_at
            )
            active_recovery = self.recovery_store.for_compacted(snapshot)
            if (
                state is not None
                and state.document_created_at == target.document_created_at
                and state.retired_at is not None
                and (same_state_document or active_recovery is not None)
            ):
                raise RuntimeError("final Context target entered retirement")
            if (state is not None and same_state_document and state.compacted_at is not None) or (
                active_recovery is not None
            ):
                if active_recovery is None:
                    raise RuntimeError("COLD_2 recovery baseline is missing or stale")
                detailed = self.recovery_store.restore(
                    target.uri,
                    created_at=target.document_created_at,
                    compacted_snapshot=snapshot,
                )
                return snapshot, state, detailed
            self._commit_regular_use(snapshot, target, timestamp, allowed_pending_restore=allowed_pending_restore)
            return snapshot, state, None

    def _commit_regular_use(
        self,
        snapshot: MemorySnapshot,
        target: MemoryRecallTarget,
        timestamp: datetime,
        *,
        allowed_pending_restore: bool,
    ) -> None:
        assert isinstance(snapshot.value, MemoryDocument)
        try:
            self._record_use(target, timestamp)
        except (_RevisionFenceLostError, TimeoutError):
            raise
        except MemoryRecallRetiredError as exc:
            raise _RevisionFenceLostError("final Context target entered retirement") from exc
        except (MemoryRecallStorageError, OSError) as exc:
            raise _RecordUseStorageError(snapshot.value, exc) from exc
        if not allowed_pending_restore:
            self.recovery_store.delete(target.uri)

    def _discard_stale_retirement(
        self,
        target: MemoryRecallTarget,
        pending: MemoryLifecycleOperation,
    ) -> None:
        """同址已写入新文档时，旧 RETIRE operation 只清理它自己的旧状态与恢复基线（调用方已持锁）。"""

        stale_state = self._state_for(target.uri)
        if (
            stale_state is not None
            and stale_state.document_revision == pending.source_revision
            and stale_state.document_created_at == pending.source_created_at
        ):
            self.recall_lifecycle.forget((target.uri,))
        self.recovery_store.delete(target.uri)
        self.operation_store.complete_owned(pending)
        self.scan_store.clear_failure(target.uri)

    def _record_use(self, target: MemoryRecallTarget, timestamp: datetime) -> None:
        states = self.recall_lifecycle.record_use((target,), used_at=timestamp)
        if self.recall_lifecycle.config.enabled and (
            not states
            or states[0].document_revision != target.document_revision
            or states[0].document_created_at != target.document_created_at
        ):
            raise _RevisionFenceLostError("final Context use acknowledgement lost its revision fence")

    def expand_for_probe(self, document: MemoryDocument, *, strict: bool = False) -> MemoryDocument:
        """只为最终 Context 预算或编辑器读取临时展开活动基线，不修改 L2 或热度，保留当前盘上关联与元数据。"""

        uri = MemoryURI.from_address(document.address)
        try:
            snapshot = self.snapshot_reader.read(uri)
            if not snapshot.exists or snapshot.value != document:
                return document
            active = self.recovery_store.for_compacted(snapshot)
            if active is None:
                return document
            state = self._state_for(uri)
            if (
                state is not None
                and state.document_created_at == document.metadata.created_at
                and state.retired_at is not None
            ):
                return document
            restored = self.recovery_store.restore(
                uri,
                created_at=document.metadata.created_at,
                compacted_snapshot=snapshot,
            )
            return replace(document, fields=restored.fields, markdown_body=restored.markdown_body)
        except Exception:
            if strict:
                raise
            _LOGGER.warning("failed to expand COLD_2 probe baseline for %s, falling back to L2", uri, exc_info=True)
            return document

    def _state_for(self, uri: MemoryURI) -> MemoryRecallState | None:
        return lifecycle_state(self.recall_lifecycle, uri)


def _prepare_restore_cancellable(
    operation_store: MemoryLifecycleOperationStore,
    uri: MemoryURI,
    snapshot: MemorySnapshot,
    *,
    planned_fields: Mapping[str, object],
    expected_state_version: int,
    prepared_at: datetime,
    lock_wait_seconds: float,
    cancelled: threading.Event,
) -> MemoryLifecycleOperation | None:
    """在 Tier-1 锁内协调取消信号与 PREPARED 落盘，杜绝取消清理返回后工作线程仍写入 PREPARED。"""

    with operation_store.acquire(uri, wait_timeout_seconds=lock_wait_seconds):
        if cancelled.is_set():
            return None
        existed = operation_store.try_read(uri) is not None
        operation = operation_store.prepare_owned(
            MemoryLifecycleOperationKind.RESTORE,
            snapshot,
            planned_fields=planned_fields,
            expected_state_version=expected_state_version,
            prepared_at=prepared_at,
        )
        if cancelled.is_set() and not existed:
            operation_store.complete_owned(operation)
            return None
        return operation


async def _restore_cold_non_atomic(
    ack: MemoryContextUseAcknowledger,
    target: MemoryRecallTarget,
    snapshot: MemorySnapshot,
    state: MemoryRecallState | None,
    detailed: MemoryDocument,
    timestamp: datetime,
    lock_wait_seconds: float,
) -> MemoryDocument:
    cancelled = threading.Event()
    operation: MemoryLifecycleOperation | None = None
    try:
        operation = await asyncio.to_thread(
            _prepare_restore_cancellable,
            ack.operation_store,
            target.uri,
            snapshot,
            planned_fields=detailed.fields,
            expected_state_version=0 if state is None else state.version,
            prepared_at=timestamp,
            lock_wait_seconds=lock_wait_seconds,
            cancelled=cancelled,
        )
        if operation is None:
            raise asyncio.CancelledError()
        await ack.operation_runner.resume(operation, finish_derived=False)
    except BaseException:
        cancelled.set()
        abort_prepared_restore(
            ack.snapshot_reader,
            ack.operation_store,
            target.uri,
            source_revision=target.document_revision,
            source_created_at=target.document_created_at,
            operation=operation,
        )
        raise
    current = await asyncio.to_thread(ack.snapshot_reader.read, target.uri)
    if not current.exists or current.value is None:
        raise RuntimeError("restored final Context memory disappeared")
    if (
        current.value.metadata.created_at != target.document_created_at
        or current.value.metadata.revision != target.document_revision + 1
        or current.value.fields != detailed.fields
    ):
        raise _RevisionFenceLostError("restored final Context memory changed concurrently")
    return current.value


__all__ = ["MemoryContextUseAcknowledger", "MemoryContextUseResult"]
