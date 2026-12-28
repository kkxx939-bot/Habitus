from __future__ import annotations

import asyncio
import json
import threading
from datetime import UTC, datetime, timedelta

import pytest

from habitus.foundation.integrity import text_digest
from habitus.infrastructure.store.contracts import PathLock
from habitus.infrastructure.tree.metadata import DocumentMetadata
from habitus.memory.compaction import (
    MemoryFieldCompactor,
    MemoryLifecycleCommitter,
    MemoryLifecycleMaintenanceConfig,
    MemoryLifecycleManager,
    MemoryLifecycleOperation,
    MemoryLifecycleOperationKind,
    MemoryLifecycleOperationPhase,
    MemoryLifecycleOperationStore,
    MemoryLifecycleScanStore,
    MemoryRecoveryRecord,
    MemoryRecoveryStore,
)
from habitus.memory.compaction.scan import MemoryCompactionKeep, MemoryLifecycleScanStateError
from habitus.memory.editor import MemoryCommitWriter
from habitus.memory.model import MemoryKind
from habitus.memory.recall import (
    MemoryRecallLifecycle,
    MemoryRecallLifecycleConfig,
    SQLiteMemoryRecallLifecycleStore,
)
from habitus.memory.snapshot import MemorySnapshotReader
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI
from tests.helpers import codec, document
from tests.lock_store import ProcessLocalLockStore
from tests.unit.conversation.test_summary_generation import RecordingProvider, structured

NOW = datetime(2026, 8, 3, 8, 0, tzinfo=UTC)


def manager(tmp_path, responses, *, maintenance_config=None, recall_config=None):
    current = [NOW]
    tree = MemoryTree(tmp_path / "memory", document_codec=codec())
    reader = MemorySnapshotReader(tree)
    path_lock = PathLock(ProcessLocalLockStore())
    workflow_root = tmp_path / "workflow"
    writer = MemoryCommitWriter(tree, reader, path_lock, clock=lambda: current[0])
    config = recall_config or MemoryRecallLifecycleConfig(
        preference_half_life_days=1,
        preference_retire_days=30,
        retire_candidate_grace_days=1,
    )
    recall = MemoryRecallLifecycle(
        SQLiteMemoryRecallLifecycleStore(tmp_path / "workflow" / "recall.sqlite3", config=config),
        config=config,
    )
    provider = RecordingProvider(responses)
    refreshed = []

    async def refresh(uris):
        refreshed.append(uris)

    value = MemoryLifecycleManager(
        tree,
        reader,
        recall,
        MemoryFieldCompactor(structured(provider)),
        MemoryRecoveryStore(tree, workflow_root),
        MemoryLifecycleCommitter(writer, reader),
        MemoryLifecycleOperationStore(tree, path_lock, workflow_root),
        MemoryLifecycleScanStore(tree, path_lock, workflow_root),
        config=maintenance_config,
        clock=lambda: current[0],
        derived_refresh=refresh,
    )
    return value, recall, current, refreshed


def test_cold2_compaction_keeps_recovery_and_actual_use_restores_detailed_l2(tmp_path) -> None:
    value, recall, current, refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 偏好简洁回答",
                    }
                ]
            }
        ],
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={
            "topic": "回答风格",
            "content": "- 偏好简洁回答\n- 回答开头先给出明确结论\n- 涉及代码时保留精确文件路径",
        },
        timestamp=NOW - timedelta(days=10),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)

    compacted = asyncio.run(value.maintain())
    compact_document = value.tree.read(detailed.address)
    assert compacted.compacted == (uri,)
    assert compact_document.metadata.revision == 2
    assert compact_document.fields["content"] == "- 偏好简洁回答"
    assert value.expand_for_probe(compact_document).fields == detailed.fields
    assert recall.store.read_many((uri,))[0].compacted_at == NOW
    assert refreshed == [(uri,)]

    current[0] = NOW + timedelta(days=1)
    context_use = asyncio.run(
        value.record_context_use(
            (value._target(compact_document),),
            used_at=current[0],
        )
    )
    assert context_use.rejected_uris == ()
    assert context_use.documents[0].fields == detailed.fields
    restored = value.tree.read(detailed.address)
    state = recall.store.read_many((uri,))[0]
    assert restored.metadata.revision == 3
    assert restored.fields == detailed.fields
    assert state.useful_recall_count == 1
    assert state.compacted_at is None
    assert refreshed == [(uri,)]
    assert value.operation_store.pending()[0].phase.value == "derived_pending"
    asyncio.run(value.maintain())
    assert refreshed == [(uri,), (uri,)]


def test_cold2_retires_after_retire_window_from_last_activity_and_grace(tmp_path) -> None:
    value, recall, current, refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 偏好简洁回答",
                    }
                ]
            }
        ],
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 偏好简洁回答\n- 回答开头先给结论"},
        timestamp=NOW - timedelta(days=20),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    asyncio.run(value.maintain())
    current[0] = NOW + timedelta(days=10)
    candidate = asyncio.run(value.maintain())
    assert candidate.retired == ()
    current[0] = NOW + timedelta(days=12)
    retired = asyncio.run(value.maintain())

    assert retired.retired == (uri,)
    assert value.tree.list_addresses() == ()
    assert recall.store.read_many((uri,)) == ()
    assert value.recovery_store.latest(uri, created_at=detailed.metadata.created_at) is None
    assert refreshed == [(uri,), (uri,)]


def test_actual_use_does_not_restore_stale_recovery_over_newer_semantic_update(tmp_path) -> None:
    value, recall, current, refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 偏好简洁回答",
                    }
                ]
            }
        ],
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 偏好简洁回答\n- 开头先给结论"},
        timestamp=NOW - timedelta(days=10),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    asyncio.run(value.maintain())
    updated, _commit = value.committer.replace_fields(
        value.snapshot_reader.read(uri),
        {"topic": "回答风格", "content": "- 用户最新要求改为详细解释"},
    )

    assert value.expand_for_probe(updated) == updated
    current[0] = NOW + timedelta(days=1)
    asyncio.run(value.record_context_use((value._target(updated),), used_at=current[0]))

    retained = value.tree.read(detailed.address)
    state = recall.store.read_many((uri,))[0]
    assert retained.fields["content"] == "- 用户最新要求改为详细解释"
    assert state.document_revision == retained.metadata.revision
    assert state.compacted_at is None
    assert refreshed == [(uri,)]


def test_retired_marker_retries_delete_after_interruption(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value, recall, current, refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 偏好简洁回答",
                    }
                ]
            }
        ],
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 偏好简洁回答\n- 开头先给结论"},
        timestamp=NOW - timedelta(days=20),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    asyncio.run(value.maintain())
    current[0] = NOW + timedelta(days=10)
    first = asyncio.run(value.maintain())
    assert first.retired == ()
    current[0] = NOW + timedelta(days=12)
    delete = value.committer.delete

    def interrupted(_uri):
        raise RuntimeError("interrupted before delete commit")

    monkeypatch.setattr(value.committer, "delete", interrupted)
    failed = asyncio.run(value.maintain())
    assert failed.retired == ()
    assert tuple(item.error_type for item in failed.failures) == ("RuntimeError",)
    assert recall.store.read_many((uri,))[0].retired_at == current[0]
    assert value.tree.read(detailed.address)

    monkeypatch.setattr(value.committer, "delete", delete)
    current[0] = NOW + timedelta(days=13)
    retired = asyncio.run(value.maintain())
    assert retired.retired == (uri,)
    assert value.tree.list_addresses() == ()
    assert recall.store.read_many((uri,)) == ()
    assert refreshed == [(uri,), (uri,)]


def test_lifecycle_scan_cursor_rotates_beyond_first_bounded_page(tmp_path) -> None:
    response = {
        "operations": [
            {
                "field": "content",
                "operation": "update",
                "content": "- 压缩后的偏好",
            }
        ]
    }
    value, _recall, _current, refreshed = manager(
        tmp_path,
        [response],
        maintenance_config=MemoryLifecycleMaintenanceConfig(max_scan_items=1),
    )
    detailed = tuple(
        document(
            MemoryKind.PREFERENCE,
            fields={"topic": topic, "content": f"- {topic} 的详细偏好\n- 保留额外约束"},
            timestamp=NOW - timedelta(days=10),
        )
        for topic in ("a", "b")
    )
    for item in detailed:
        value.tree.write(item)

    first = asyncio.run(value.maintain())
    restarted, _recall2, _current2, restarted_refreshed = manager(
        tmp_path,
        [response],
        maintenance_config=MemoryLifecycleMaintenanceConfig(max_scan_items=1),
    )
    second = asyncio.run(restarted.maintain())

    expected = {MemoryURI.from_address(item.address) for item in detailed}
    assert set((*first.compacted, *second.compacted)) == expected
    assert first.scanned == second.scanned == 1
    assert {uris[0] for uris in (*refreshed, *restarted_refreshed)} == expected


def test_compaction_discards_model_plan_when_l2_changes_during_model_call(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value, recall, _current, refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 旧计划压缩结果",
                    }
                ]
            }
        ],
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 原始详细偏好\n- 必须保留约束"},
        timestamp=NOW - timedelta(days=10),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    compact = value.field_compactor.compact

    async def compact_after_concurrent_update(source):
        result = await compact(source)
        value.committer.replace_fields(
            value.snapshot_reader.read(uri),
            {"topic": "回答风格", "content": "- 并发写入的新偏好"},
        )
        return result

    monkeypatch.setattr(value.field_compactor, "compact", compact_after_concurrent_update)
    result = asyncio.run(value.maintain())

    retained = value.tree.read(detailed.address)
    assert result.compacted == ()
    assert retained.metadata.revision == 2
    assert retained.fields["content"] == "- 并发写入的新偏好"
    assert value.recovery_store.latest(uri, created_at=detailed.metadata.created_at) is None
    assert value.operation_store.pending() == ()
    assert recall.store.read_many((uri,)) == ()
    assert refreshed == []


def test_derived_failure_leaves_durable_operation_and_retries_without_reapplying_l2(
    tmp_path,
) -> None:
    value, recall, current, _refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 压缩后的偏好",
                    }
                ]
            }
        ],
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 压缩后的偏好\n- 额外详细约束"},
        timestamp=NOW - timedelta(days=10),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    attempts = []

    async def flaky_refresh(uris):
        attempts.append(uris)
        if len(attempts) == 1:
            raise RuntimeError("derived refresh unavailable")

    value.operation_runner.derived_refresh = flaky_refresh
    failed = asyncio.run(value.maintain())
    compacted = value.tree.read(detailed.address)
    assert failed.compacted == ()
    assert tuple(item.error_type for item in failed.failures) == ("RuntimeError",)
    assert compacted.metadata.revision == 2
    assert recall.store.read_many((uri,))[0].compacted_at == NOW
    assert value.operation_store.pending()[0].phase.value == "derived_pending"

    deferred = asyncio.run(value.maintain())
    assert deferred.compacted == ()
    assert attempts == [(uri,)]
    assert value.operation_store.pending()

    current[0] += timedelta(seconds=61)
    resumed = asyncio.run(value.maintain())
    assert resumed.compacted == (uri,)
    assert value.tree.read(detailed.address).metadata.revision == 2
    assert value.operation_store.pending() == ()
    assert attempts == [(uri,), (uri,)]


def test_compaction_activation_failure_resumes_from_prepared_without_losing_baseline(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value, recall, current, _refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 压缩后的偏好",
                    }
                ]
            }
        ],
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 压缩后的偏好\n- 额外详细约束"},
        timestamp=NOW - timedelta(days=10),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    activate = value.recovery_store.activate
    attempts = []

    def interrupted_activation(record, compacted):
        attempts.append(compacted.revision)
        raise RuntimeError("interrupted before recovery activation")

    monkeypatch.setattr(value.recovery_store, "activate", interrupted_activation)
    failed = asyncio.run(value.maintain())

    assert failed.compacted == ()
    assert value.tree.read(detailed.address).metadata.revision == 2
    assert value.operation_store.pending()[0].phase.value == "prepared"
    baseline = value.recovery_store.latest(uri, created_at=detailed.metadata.created_at)
    assert baseline is not None and not baseline.active

    monkeypatch.setattr(value.recovery_store, "activate", activate)
    current[0] += timedelta(seconds=61)
    resumed = asyncio.run(value.maintain())
    assert resumed.compacted == (uri,)
    assert value.operation_store.pending() == ()
    assert value.recovery_store.for_compacted(value.snapshot_reader.read(uri)) is not None
    assert recall.store.read_many((uri,))[0].compacted_at == NOW
    assert attempts == [2]


def test_context_use_uri_lock_prevents_compaction_from_committing_across_use_state(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value, recall, _current, _refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 压缩后的偏好",
                    }
                ]
            }
        ],
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 详细偏好\n- 额外约束"},
        timestamp=NOW - timedelta(days=10),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    entered = threading.Event()
    release = threading.Event()
    record_use = recall.store.record_use

    def blocked_record_use(targets, *, used_at):
        entered.set()
        assert release.wait(timeout=5)
        return record_use(targets, used_at=used_at)

    monkeypatch.setattr(recall.store, "record_use", blocked_record_use)

    async def race():
        context = asyncio.create_task(value.record_context_use((value._target(detailed),), used_at=NOW))
        assert await asyncio.to_thread(entered.wait, 5)
        maintenance = asyncio.create_task(value.maintain())
        await asyncio.sleep(0.05)
        release.set()
        return await context, await maintenance

    context_result, maintenance_result = asyncio.run(race())
    state = recall.store.read_many((uri,))[0]
    assert context_result.rejected_uris == ()
    assert maintenance_result.compacted == ()
    assert value.tree.read(detailed.address).metadata.revision == 1
    assert state.document_revision == 1
    assert state.useful_recall_count == 1
    assert value.operation_store.pending() == ()
    assert value.recovery_store.latest(uri, created_at=detailed.metadata.created_at) is None


def test_new_semantic_revision_cancels_stale_retirement_and_clears_old_state(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value, recall, current, _refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 压缩后的偏好",
                    }
                ]
            }
        ],
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 详细偏好\n- 额外约束"},
        timestamp=NOW - timedelta(days=20),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    asyncio.run(value.maintain())
    current[0] = NOW + timedelta(days=10)
    asyncio.run(value.maintain())
    current[0] = NOW + timedelta(days=12)
    delete = value.committer.delete

    def interrupted_delete(_snapshot):
        raise RuntimeError("interrupted before retirement delete")

    monkeypatch.setattr(value.committer, "delete", interrupted_delete)
    failed = asyncio.run(value.maintain())
    assert failed.retired == ()
    assert recall.store.read_many((uri,))[0].retired_at == current[0]
    assert value.operation_store.pending()[0].kind.value == "retire"

    value.committer.replace_fields(
        value.snapshot_reader.read(uri),
        {"topic": "回答风格", "content": "- 并发写入的新偏好"},
    )
    current_document = value.tree.read(detailed.address)
    context_use = asyncio.run(value.record_context_use((value._target(current_document),), used_at=current[0]))
    assert context_use.rejected_uris == ()
    assert value.operation_store.pending() == ()
    revised_state = recall.store.read_many((uri,))[0]
    assert revised_state.document_revision == current_document.metadata.revision
    assert revised_state.retired_at is None

    monkeypatch.setattr(value.committer, "delete", delete)
    current[0] = NOW + timedelta(days=13)
    resumed = asyncio.run(value.maintain())

    assert resumed.retired == ()
    assert current_document.fields["content"] == "- 并发写入的新偏好"
    assert value.operation_store.pending() == ()
    assert value.recovery_store.latest(uri, created_at=detailed.metadata.created_at) is None


def test_stale_retirement_worker_and_new_revision_context_use_share_operation_lock(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value, recall, current, _refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 压缩后的偏好",
                    }
                ]
            }
        ],
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 详细偏好\n- 额外约束"},
        timestamp=NOW - timedelta(days=20),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    asyncio.run(value.maintain())
    current[0] = NOW + timedelta(days=10)
    asyncio.run(value.maintain())
    current[0] = NOW + timedelta(days=12)
    delete = value.committer.delete

    def interrupted_delete(_snapshot):
        raise RuntimeError("interrupted before retirement delete")

    monkeypatch.setattr(value.committer, "delete", interrupted_delete)
    failed = asyncio.run(value.maintain())
    assert failed.failures
    assert value.operation_store.pending()[0].kind.value == "retire"

    value.committer.replace_fields(
        value.snapshot_reader.read(uri),
        {"topic": "回答风格", "content": "- 并发写入的新偏好"},
    )
    current_document = value.tree.read(detailed.address)
    monkeypatch.setattr(value.committer, "delete", delete)
    current[0] += timedelta(seconds=61)
    read = value.snapshot_reader.read
    entered = threading.Event()
    release = threading.Event()
    call_guard = threading.Lock()

    def blocked_first_read(identity):
        snapshot = read(identity)
        with call_guard:
            should_block = not entered.is_set()
            if should_block:
                entered.set()
        if should_block:
            assert release.wait(timeout=5)
        return snapshot

    monkeypatch.setattr(value.snapshot_reader, "read", blocked_first_read)

    async def race():
        maintenance = asyncio.create_task(value.maintain())
        assert await asyncio.to_thread(entered.wait, 5)
        context = asyncio.create_task(value.record_context_use((value._target(current_document),), used_at=current[0]))
        await asyncio.sleep(0.05)
        release.set()
        return await maintenance, await context

    maintenance_result, context_result = asyncio.run(race())

    assert maintenance_result.failures == ()
    assert context_result.rejected_uris == ()
    assert value.operation_store.pending() == ()
    revised_state = recall.store.read_many((uri,))[0]
    assert revised_state.document_revision == current_document.metadata.revision
    assert revised_state.retired_at is None
    assert value.scan_store.eligible(uri, now=current[0])


def test_l2_committed_stale_retirement_advance_does_not_recreate_scan_failure(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value, recall, current, _refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 压缩后的偏好",
                    }
                ]
            }
        ],
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 详细偏好\n- 额外约束"},
        timestamp=NOW - timedelta(days=20),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    asyncio.run(value.maintain())
    current[0] = NOW + timedelta(days=10)
    asyncio.run(value.maintain())
    current[0] = NOW + timedelta(days=12)
    advance_owned = value.operation_store.advance_owned

    def interrupted_after_l2(operation, phase, **kwargs):
        advanced = advance_owned(operation, phase, **kwargs)
        if phase is MemoryLifecycleOperationPhase.L2_COMMITTED:
            raise RuntimeError("interrupted after L2 retirement commit")
        return advanced

    monkeypatch.setattr(value.operation_store, "advance_owned", interrupted_after_l2)
    failed = asyncio.run(value.maintain())
    assert failed.failures
    assert not value.tree.exists(detailed.address)
    assert value.operation_store.pending()[0].phase is MemoryLifecycleOperationPhase.L2_COMMITTED

    replacement = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 重新创建的新偏好"},
        timestamp=current[0] + timedelta(seconds=1),
    )
    value.tree.write(replacement)
    monkeypatch.setattr(value.operation_store, "advance_owned", advance_owned)
    current[0] += timedelta(seconds=61)
    advance_retire = value.operation_runner.retire_steps._advance_retire_if_current
    entered = threading.Event()
    release = threading.Event()

    def blocked_advance(operation, phase, now):
        entered.set()
        assert release.wait(timeout=5)
        return advance_retire(operation, phase, now)

    monkeypatch.setattr(value.operation_runner.retire_steps, "_advance_retire_if_current", blocked_advance)

    async def race():
        maintenance = asyncio.create_task(value.maintain())
        assert await asyncio.to_thread(entered.wait, 5)
        context = await value.record_context_use(
            (value._target(replacement),),
            used_at=current[0],
        )
        release.set()
        return await maintenance, context

    maintenance_result, context_result = asyncio.run(race())

    assert maintenance_result.failures == ()
    assert context_result.rejected_uris == ()
    assert value.operation_store.pending() == ()
    revised_state = recall.store.read_many((uri,))[0]
    assert revised_state.document_revision == replacement.metadata.revision
    assert revised_state.document_created_at == replacement.metadata.created_at
    assert revised_state.retired_at is None
    assert value.scan_store.eligible(uri, now=current[0])


def test_one_poison_l2_node_does_not_starve_later_scan_candidates(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = {
        "operations": [
            {
                "field": "content",
                "operation": "update",
                "content": "- 有效压缩结果",
            }
        ]
    }
    value, _recall, _current, _refreshed = manager(
        tmp_path,
        [response],
        maintenance_config=MemoryLifecycleMaintenanceConfig(
            max_scan_items=2,
            max_compactions_per_cycle=2,
        ),
    )
    poisoned = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "a", "content": "- a 的详细偏好\n- 额外约束"},
        timestamp=NOW - timedelta(days=10),
    )
    healthy = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "b", "content": "- b 的详细偏好\n- 额外约束"},
        timestamp=NOW - timedelta(days=10),
    )
    value.tree.write(poisoned)
    value.tree.write(healthy)
    compact = value.field_compactor.compact

    async def fail_one(source):
        if source.address == poisoned.address:
            raise RuntimeError("poisoned memory")
        return await compact(source)

    monkeypatch.setattr(value.field_compactor, "compact", fail_one)
    result = asyncio.run(value.maintain())

    assert tuple(item.uri for item in result.failures) == (MemoryURI.from_address(poisoned.address),)
    assert result.compacted == (MemoryURI.from_address(healthy.address),)
    assert value.tree.read(poisoned.address).metadata.revision == 1
    assert value.tree.read(healthy.address).metadata.revision == 2


@pytest.mark.parametrize(
    ("kind", "fields", "field", "compact_text"),
    [
        (
            MemoryKind.ENTITY,
            {
                "category": "项目",
                "name": "Habitus",
                "summary": "Habitus 是用户正在重构的记忆系统，用 Python 写，分行为层与记忆层，计划插件交付。",
            },
            "summary",
            "Habitus 是用户在重构的记忆系统。",
        ),
    ],
)
def test_compaction_of_l2_without_optional_fields_commits_and_stays_usable(
    tmp_path,
    kind,
    fields,
    field,
    compact_text,
) -> None:
    value, _recall, current, _refreshed = manager(
        tmp_path,
        [{"operations": [{"field": field, "operation": "update", "content": compact_text}]}],
    )
    detailed = document(kind, fields=fields, timestamp=NOW - timedelta(days=200))
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)

    result = asyncio.run(value.maintain())

    compact_document = value.tree.read(detailed.address)
    assert result.failures == ()
    assert result.compacted == (uri,)
    assert value.operation_store.pending() == ()
    assert set(compact_document.fields) == set(fields)
    assert compact_document.fields[field] == compact_text
    current[0] = NOW + timedelta(days=1)
    context_use = asyncio.run(
        value.record_context_use((value._target(compact_document),), used_at=current[0]),
    )
    assert context_use.rejected_uris == ()
    assert tuple(item.fields for item in context_use.documents) == (detailed.fields,)


def test_compacted_l2_rewritten_by_editor_recompacts_when_cold_again_and_retires(tmp_path) -> None:
    responses = [
        {"operations": [{"field": "content", "operation": "update", "content": "- 简洁"}]},
        {"operations": [{"field": "content", "operation": "update", "content": "- 详细解释"}]},
    ]
    value, _recall, current, _refreshed = manager(tmp_path, responses)
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 偏好简洁回答\n- 开头先给结论\n- 保留路径"},
        timestamp=NOW - timedelta(days=10),
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    assert asyncio.run(value.maintain()).compacted == (uri,)
    rewritten, _commit = value.committer.replace_fields(
        value.snapshot_reader.read(uri),
        {"topic": "回答风格", "content": "- 用户改口：要详细解释\n- 每步给出理由\n- 附上命令"},
    )
    assert value.recovery_store.for_compacted(value.snapshot_reader.read(uri)) is None

    current[0] = NOW + timedelta(days=3)
    recompacted = asyncio.run(value.maintain())
    assert recompacted.failures == ()
    assert recompacted.compacted == (uri,)
    assert responses == []
    compact_document = value.tree.read(detailed.address)
    assert compact_document.fields["content"] == "- 详细解释"
    assert value.expand_for_probe(compact_document).fields == rewritten.fields

    current[0] = NOW + timedelta(days=4)
    assert asyncio.run(value.maintain()) == type(recompacted)(1, (), ())
    retired = None
    for day in range(5, 40):
        current[0] = NOW + timedelta(days=day)
        cycle = asyncio.run(value.maintain())
        assert cycle.failures == ()
        if cycle.retired:
            retired = cycle.retired
            break
    assert retired == (uri,)
    assert value.tree.list_addresses() == ()


@pytest.mark.parametrize(
    ("recall_config", "step_days"),
    [
        (
            MemoryRecallLifecycleConfig(
                preference_half_life_days=1,
                preference_retire_days=5,
                retire_candidate_grace_days=1,
            ),
            0.5,
        ),
        (MemoryRecallLifecycleConfig(), 5.0),
    ],
    ids=["short-window", "default-config"],
)
def test_compaction_write_back_does_not_reset_retirement_clock(
    tmp_path,
    recall_config,
    step_days,
) -> None:
    value, recall, current, _refreshed = manager(
        tmp_path,
        [{"operations": [{"field": "content", "operation": "update", "content": "- 简洁"}]}],
        recall_config=recall_config,
    )
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 偏好简洁回答\n- 开头先给结论\n- 保留路径"},
        timestamp=NOW,
    )
    value.tree.write(detailed)
    uri = MemoryURI.from_address(detailed.address)
    compacted_at = None
    for step in range(1, 1_000):
        current[0] = NOW + timedelta(days=step * step_days)
        if asyncio.run(value.maintain()).compacted == (uri,):
            compacted_at = current[0]
            break
    assert compacted_at is not None
    compacted_document = value.tree.read(detailed.address)
    assert compacted_document.metadata.revision == 2
    assert compacted_document.metadata.updated_at == compacted_at
    last_activity = detailed.metadata.updated_at
    retire = timedelta(days=recall_config.preference_retire_days)
    grace = timedelta(days=recall_config.retire_candidate_grace_days)

    def run_at(moment):
        current[0] = moment
        result = asyncio.run(value.maintain())
        assert result.failures == ()
        state = recall.store.read_many((uri,))
        return result, state[0] if state else None

    _result, before = run_at(last_activity + retire - timedelta(hours=1))
    assert before is not None and before.retire_candidate_at is None
    _result, marked = run_at(last_activity + retire)
    assert marked is not None and marked.retire_candidate_at == last_activity + retire
    within_grace, _state = run_at(last_activity + retire + grace / 2)
    assert within_grace.retired == ()
    assert value.tree.list_addresses() == (detailed.address,)
    after_grace, _state = run_at(last_activity + retire + grace)
    assert after_grace.retired == (uri,)
    assert value.tree.list_addresses() == ()


_KEEP_SUMMARY = {"operations": [{"field": "summary", "operation": "keep"}]}


_COLD_ENTITY_CONFIG = MemoryRecallLifecycleConfig(entity_half_life_days=14.0, entity_retire_days=180.0)
"""实体用与原事件样本相同的半衰期与退休天数，保持各测试的关键时刻不变。"""


def _run_until_deleted(value, recall, current, uri, *, start, limit_days, hourly_near):
    """推进真实维护循环直到删除，记录标候选与删除的时刻。

    关键时刻前后一天逐小时推进，其余每 12 小时一轮，控制单测耗时。
    """

    seen: dict[str, datetime] = {}
    moment = start
    while moment <= start + timedelta(days=limit_days):
        current[0] = moment
        result = asyncio.run(value.maintain())
        state = recall.store.read_many((uri,))
        if state and state[0].retire_candidate_at is not None:
            seen.setdefault("candidate", moment)
        if result.retired == (uri,):
            seen["deleted"] = moment
            return seen
        near = any(abs(moment - point) <= timedelta(days=1) for point in hourly_near)
        moment += timedelta(hours=1 if near else 12)
    return seen


def test_cold_entity_answered_keep_is_asked_once_and_still_retires_on_schedule(tmp_path) -> None:
    responses = [dict(_KEEP_SUMMARY) for _ in range(10)]
    config = _COLD_ENTITY_CONFIG
    value, recall, current, _refreshed = manager(tmp_path, responses, recall_config=config)
    event = document(MemoryKind.ENTITY, timestamp=NOW)
    value.tree.write(event)
    uri = MemoryURI.from_address(event.address)

    retire = timedelta(days=config.entity_retire_days)
    grace = timedelta(days=config.retire_candidate_grace_days)
    seen = _run_until_deleted(
        value,
        recall,
        current,
        uri,
        start=NOW,
        limit_days=240,
        hourly_near=(NOW + timedelta(days=37), NOW + retire, NOW + retire + grace),
    )

    assert len(responses) == 9
    assert value.tree.list_addresses() == ()
    assert seen == {"candidate": NOW + retire, "deleted": NOW + retire + grace}


def test_keep_verdict_is_not_reasked_until_the_memory_is_used_and_cools_again(tmp_path) -> None:
    responses = [dict(_KEEP_SUMMARY) for _ in range(10)]
    value, _recall, current, _refreshed = manager(tmp_path, responses, recall_config=_COLD_ENTITY_CONFIG)
    event = document(MemoryKind.ENTITY, timestamp=NOW - timedelta(days=40))
    value.tree.write(event)
    for hour in range(5):
        current[0] = NOW + timedelta(hours=hour)
        result = asyncio.run(value.maintain())
        assert result.failures == ()
        assert result.compacted == ()
    assert len(responses) == 9

    current[0] = NOW + timedelta(days=1)
    use = asyncio.run(value.record_context_use((value._target(event),), used_at=current[0]))
    assert use.rejected_uris == ()
    current[0] = NOW + timedelta(days=30)
    asyncio.run(value.maintain())
    assert len(responses) == 9
    current[0] = NOW + timedelta(days=60)
    asyncio.run(value.maintain())
    asyncio.run(value.maintain())
    assert len(responses) == 8


def test_retirement_does_not_wait_for_a_compaction_model_that_keeps_failing(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _COLD_ENTITY_CONFIG
    value, recall, current, _refreshed = manager(tmp_path, [], recall_config=config)
    event = document(MemoryKind.ENTITY, timestamp=NOW)
    value.tree.write(event)
    uri = MemoryURI.from_address(event.address)
    calls = []

    async def unavailable(source):
        calls.append(source.address)
        raise RuntimeError("compaction model unavailable")

    monkeypatch.setattr(value.field_compactor, "compact", unavailable)

    retire = timedelta(days=config.entity_retire_days)
    grace = timedelta(days=config.retire_candidate_grace_days)
    seen = _run_until_deleted(
        value,
        recall,
        current,
        uri,
        start=NOW,
        limit_days=240,
        hourly_near=(NOW + timedelta(days=37), NOW + retire, NOW + retire + grace),
    )

    assert calls
    assert value.tree.list_addresses() == ()
    backoff_cap = timedelta(seconds=value.scan_store.max_retry_seconds)
    assert NOW + retire <= seen["candidate"] <= NOW + retire + backoff_cap
    assert seen["deleted"] == seen["candidate"] + grace


def test_compaction_quota_counts_model_attempts_not_successes(tmp_path) -> None:
    responses = [dict(_KEEP_SUMMARY) for _ in range(20)]
    value, _recall, current, _refreshed = manager(tmp_path, responses, recall_config=_COLD_ENTITY_CONFIG)
    for index in range(10):
        value.tree.write(
            document(
                MemoryKind.ENTITY,
                fields={
                    "category": "项目",
                    "name": f"项目{index}",
                    "summary": f"第 {index} 个项目的经过",
                },
                timestamp=NOW - timedelta(days=40),
            )
        )
    assert len(value.tree.list_addresses()) == 10

    asked = []
    for hour in range(4):
        current[0] = NOW + timedelta(hours=hour)
        before = len(responses)
        result = asyncio.run(value.maintain())
        assert result.failures == ()
        asked.append(before - len(responses))

    assert asked == [4, 4, 2, 0]


def test_compaction_keep_ledger_matches_exact_version_and_stays_bounded(tmp_path) -> None:
    tree = MemoryTree(tmp_path / "memory", document_codec=codec())
    store = MemoryLifecycleScanStore(
        tree,
        PathLock(ProcessLocalLockStore()),
        tmp_path / "workflow",
        max_compaction_keeps=2,
    )
    store.initialize()
    uris = [MemoryURI.parse(f"habitus://preferences/p{index}.md") for index in range(3)]
    versions = [
        MemoryCompactionKeep(uri, 1, "a" * 64, None, NOW + timedelta(hours=index)) for index, uri in enumerate(uris)
    ]
    store.record_compaction_keep(versions[0])
    assert store.compaction_kept(versions[0])
    assert not store.compaction_kept(MemoryCompactionKeep(uris[0], 2, "a" * 64, None, NOW))
    assert not store.compaction_kept(MemoryCompactionKeep(uris[0], 1, "b" * 64, None, NOW))
    assert not store.compaction_kept(MemoryCompactionKeep(uris[0], 1, "a" * 64, NOW, NOW))

    store.record_compaction_keep(versions[1])
    store.record_compaction_keep(versions[2])
    assert [store.compaction_kept(item) for item in versions] == [False, True, True]


@pytest.mark.parametrize(
    "content",
    [
        b'{"after_uri":null,"failures":[],"schema":"memory_lifecycle_scan_v1"}\n',
        b'{"after_uri":null,"compaction_keeps":[],"failures":[],"schema":"memory_lifecycle_scan_v1"}\n',
    ],
)
def test_scan_state_of_another_schema_fails_the_plain_read_check_and_is_left_untouched(
    tmp_path, content: bytes
) -> None:
    tree = MemoryTree(tmp_path / "memory", document_codec=codec())
    state_path = tmp_path / "workflow" / "lifecycle" / "l2_scan_state.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_bytes(content)
    store = MemoryLifecycleScanStore(tree, PathLock(ProcessLocalLockStore()), tmp_path / "workflow")

    with pytest.raises(MemoryLifecycleScanStateError) as raised:
        store.initialize()

    assert str(raised.value) == "failed to read L2 lifecycle scan state"
    assert state_path.read_bytes() == content


def _operation_dict() -> dict[str, object]:
    return MemoryLifecycleOperation(
        operation_id="a" * 64,
        kind=MemoryLifecycleOperationKind.COMPACT,
        uri=MemoryURI.parse("habitus://preferences/p.md"),
        source_revision=1,
        source_digest="b" * 64,
        source_created_at=NOW,
        expected_state_version=0,
        planned_fields=None,
        phase=MemoryLifecycleOperationPhase.PREPARED,
        target_revision=None,
        target_digest=None,
        prepared_at=NOW,
        updated_at=NOW,
    ).to_dict()


@pytest.mark.parametrize(
    ("field", "bad", "error", "message"),
    [
        ("operation_id", 1, ValueError, "operation_id must be SHA-256"),
        ("uri", 1, TypeError, "memory URI must be a string"),
        ("source_revision", "1", ValueError, "source_revision must be positive"),
        ("source_revision", True, ValueError, "source_revision must be positive"),
        ("source_digest", None, ValueError, "source_digest must be lowercase SHA-256"),
        ("expected_state_version", 0.0, ValueError, "expected_state_version must be non-negative"),
        ("planned_fields", ["field"], TypeError, "planned_fields must be a mapping or None"),
        ("target_revision", "2", ValueError, "target_revision must advance source_revision"),
        ("target_digest", 1, ValueError, "target_digest must be lowercase SHA-256"),
    ],
)
def test_lifecycle_operation_decoder_rejects_wrongly_typed_disk_fields(
    field: str, bad: object, error: type[Exception], message: str
) -> None:
    """磁盘读回的生命周期操作字段类型错时在 ``from_dict`` 就被拒（W16：类型检查在边界）。"""

    value = _operation_dict()
    value[field] = bad
    with pytest.raises(error, match=message):
        MemoryLifecycleOperation.from_dict(value)


def _recovery_dict() -> dict[str, object]:
    return MemoryRecoveryRecord(
        uri=MemoryURI.parse("habitus://preferences/p.md"),
        source_revision=1,
        source_created_at=NOW,
        source_digest=text_digest("原文"),
        encoded_document="原文",
        saved_at=NOW,
    ).to_dict()


@pytest.mark.parametrize(
    ("field", "bad", "error", "message"),
    [
        ("uri", None, TypeError, "memory URI must be a string"),
        ("source_revision", "1", ValueError, "source_revision must be positive"),
        ("source_digest", 1, ValueError, "source_digest must be SHA-256"),
        ("encoded_document", ["原文"], ValueError, "encoded_document must be non-empty"),
        ("compacted_revision", "2", ValueError, "compacted_revision must advance source_revision"),
        ("compacted_digest", 2, ValueError, "compacted_digest must be SHA-256"),
    ],
)
def test_recovery_record_decoder_rejects_wrongly_typed_disk_fields(
    field: str, bad: object, error: type[Exception], message: str
) -> None:
    value = _recovery_dict()
    value[field] = bad
    with pytest.raises(error, match=message):
        MemoryRecoveryRecord.from_dict(value)


@pytest.mark.parametrize(
    ("section", "field", "bad", "message"),
    [
        (None, "after_uri", 1, "memory URI must be a string"),
        ("failures", "uri", 1, "memory URI must be a string"),
        ("failures", "attempts", "1", "memory lifecycle failure attempts must be positive"),
        ("failures", "error_type", 1, "memory lifecycle failure error_type must be non-empty"),
        ("failures", "message", None, "memory lifecycle failure message must be non-empty"),
        ("compaction_keeps", "uri", None, "memory URI must be a string"),
        ("compaction_keeps", "revision", True, "memory compaction keep revision must be positive"),
        ("compaction_keeps", "source_digest", 1, "memory compaction keep source_digest must be non-empty"),
    ],
)
def test_scan_state_with_wrongly_typed_fields_is_rejected_when_read_back(
    tmp_path, section: str | None, field: str, bad: object, message: str
) -> None:
    tree = MemoryTree(tmp_path / "memory", document_codec=codec())
    state_path = tmp_path / "workflow" / "lifecycle" / "l2_scan_state.json"
    state_path.parent.mkdir(parents=True)
    uri = "habitus://preferences/p.md"
    state: dict[str, object] = {
        "schema": "memory_lifecycle_scan_v2",
        "after_uri": uri,
        "failures": [
            {"uri": uri, "attempts": 1, "retry_at": "2026-08-03T08:00:00Z", "error_type": "E", "message": "m"}
        ],
        "compaction_keeps": [
            {
                "uri": uri,
                "revision": 1,
                "source_digest": "a" * 64,
                "last_used_at": None,
                "judged_at": "2026-08-03T08:00:00Z",
            }
        ],
    }
    if section is None:
        state[field] = bad
    else:
        records = state[section]
        assert isinstance(records, list)
        records[0][field] = bad
    state_path.write_text(json.dumps(state), encoding="utf-8")
    store = MemoryLifecycleScanStore(tree, PathLock(ProcessLocalLockStore()), tmp_path / "workflow")

    with pytest.raises(MemoryLifecycleScanStateError, match="failed to read L2 lifecycle scan state") as raised:
        store.initialize()
    assert message in str(raised.value.__cause__)


def test_retirement_interrupted_after_neighbour_write_finishes_on_rerun(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """退休一张卡片先清邻居的关联再删它（阶段 3 裁定）；删之前中断，邻居已经写成、卡片还在，留下一条只有一边的关联。
    再跑一次时这条单边关联被跳过，卡片删掉、邻居上不留悬空关联。"""

    from habitus.memory.document import MemoryLinkType, MemoryStoredLink
    from habitus.memory.editor import MemoryCommitError

    value, _recall, _current, _refreshed = manager(tmp_path, [])
    metadata = DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW)
    retired_fields = {"topic": "旧偏好", "content": "- 偏好旧格式"}
    neighbour_fields = {"topic": "新偏好", "content": "- 偏好新格式"}
    retired_uri = MemoryURI.from_address(document(MemoryKind.PREFERENCE, fields=retired_fields).address)
    neighbour_uri = MemoryURI.from_address(document(MemoryKind.PREFERENCE, fields=neighbour_fields).address)
    link = MemoryStoredLink(from_uri=retired_uri, to_uri=neighbour_uri, link_type=MemoryLinkType.DERIVED_FROM)
    value.tree.write(codec().build(MemoryKind.PREFERENCE, retired_fields, metadata=metadata, links=(link,)))
    value.tree.write(codec().build(MemoryKind.PREFERENCE, neighbour_fields, metadata=metadata, backlinks=(link,)))

    original_delete = value.tree.delete

    def interrupted(_address):
        raise RuntimeError("interrupted before delete")

    monkeypatch.setattr(value.tree, "delete", interrupted)
    with pytest.raises(MemoryCommitError, match="part-way"):
        value.committer.delete(value.snapshot_reader.read(retired_uri))
    assert value.tree.read(neighbour_uri.to_address()).backlinks == ()
    assert value.tree.read(retired_uri.to_address()).links == (link,)

    monkeypatch.setattr(value.tree, "delete", original_delete)
    value.committer.delete(value.snapshot_reader.read(retired_uri))
    assert not value.tree.exists(retired_uri.to_address())
    neighbour = value.tree.read(neighbour_uri.to_address())
    assert (neighbour.links, neighbour.backlinks) == ((), ())


def test_bug12a_relation_only_neighbour_write_preserves_cold2_recovery_and_compaction_state(tmp_path) -> None:
    """BUG-12a 回归：邻居 B 写入指向已压缩 COLD_2 卡片 A 的关联时，A 仅改关联不改内容，
    恢复基线与冷热压缩态同步重绑，不误打回 WARM，后续使用确认仍无损恢复原稿且保留新关联；
    而 A 自身发生内容更新时，绝不错误重绑旧基线。"""

    from habitus.infrastructure.editor.snapshot import SnapshotBatch
    from habitus.memory.compaction.lifecycle_fences import recall_candidate
    from habitus.memory.document import MemoryLinkType
    from habitus.memory.editor import (
        MemoryCandidate,
        MemoryCommitPlan,
        MemoryFinalIdentity,
        MemoryFinalIdentityMap,
        MemoryMutation,
        MemoryMutationAction,
        MemoryMutationPlan,
        MemoryMutationReadSet,
        MemoryNodeDisposition,
        MemoryNodeMatch,
        MemoryNodeMatchStatus,
        MemoryRelationAction,
        MemoryRelationPlanner,
        MemoryRelationReadSet,
        MemoryResolvedRelation,
    )
    from habitus.memory.recall import MemoryTemperature
    from habitus.runtime.memory_assembly import _relation_only_rebinder

    value, recall, current, _refreshed = manager(
        tmp_path,
        [
            {
                "operations": [
                    {
                        "field": "content",
                        "operation": "update",
                        "content": "- 偏好简洁回答",
                    }
                ]
            }
        ],
    )
    value.committer.writer.on_relation_only_write = _relation_only_rebinder(value.recovery_store, recall)

    card_a = document(
        MemoryKind.PREFERENCE,
        fields={
            "topic": "回答风格",
            "content": "- 偏好简洁回答\n- 开头先给结论\n- 涉及代码时保留精确路径与行号",
        },
        timestamp=NOW - timedelta(days=10),
    )
    card_b = document(
        MemoryKind.ENTITY,
        fields={"category": "项目", "name": "Habitus", "summary": "长期记忆系统。"},
        timestamp=NOW,
    )
    value.tree.write(card_a)
    value.tree.write(card_b)
    uri_a = MemoryURI.from_address(card_a.address)
    uri_b = MemoryURI.from_address(card_b.address)

    # 1) A 压缩为 COLD_2（revision=2）并激活恢复基线
    compacted = asyncio.run(value.maintain())
    assert compacted.compacted == (uri_a,)
    snap_a_rev2 = value.snapshot_reader.read(uri_a)
    assert snap_a_rev2.revision == 2
    state_before = recall.store.read_many((uri_a,))[0]
    assert state_before.compacted_at == NOW
    assert state_before.lifecycle_activity_at == card_a.metadata.updated_at

    # 2) 卡片 B 更新内容并新增一条指向 A 的关系（A 只是 relation-only 邻居，content_changed=False）
    current[0] = NOW + timedelta(hours=1)
    snap_b_rev1 = value.snapshot_reader.read(uri_b)
    b_candidate = MemoryCandidate(
        page_id=1,
        kind=MemoryKind.ENTITY,
        fields={"category": "项目", "name": "Habitus", "summary": "支持冷热压缩的长期记忆系统。"},
    )
    old_batch = SnapshotBatch(
        tuple(sorted((snap_a_rev2, snap_b_rev1), key=lambda item: item.identity)),
        snap_a_rev2.size_bytes + snap_b_rev1.size_bytes,
    )
    target_batch = SnapshotBatch((snap_b_rev1,), snap_b_rev1.size_bytes)
    mutation_plan = MemoryMutationPlan(
        MemoryMutationReadSet(old_batch, target_batch),
        (
            MemoryMutation(
                MemoryNodeMatch(b_candidate, uri_b, MemoryNodeMatchStatus.EXISTING, snap_b_rev1),
                MemoryMutationAction.UPDATE,
                b_candidate.fields,
                ("summary",),
            ),
        ),
    )
    identities = MemoryFinalIdentityMap(
        (
            MemoryFinalIdentity(1, MemoryNodeDisposition.UPDATE, uri_b, uri_b),
            MemoryFinalIdentity(2, MemoryNodeDisposition.NOOP, uri_a, uri_a),
        )
    )
    op = MemoryResolvedRelation(MemoryRelationAction.ADD, uri_b, uri_a, MemoryLinkType.RELATED_TO)
    rel_read_set = MemoryRelationReadSet.build(old_batch, identities, (op,))
    rel_plan = MemoryRelationPlanner().plan(identities, (op,), rel_read_set)
    value.committer.writer.commit(MemoryCommitPlan.build(mutation_plan, identities, rel_plan))

    # 3) A 推进到 revision=3、带新 backlink，但仍保持压缩态与活动恢复基线，不误复位为 WARM
    snap_a_rev3 = value.snapshot_reader.read(uri_a)
    assert snap_a_rev3.revision == 3
    assert snap_a_rev3.value is not None
    assert snap_a_rev3.value.fields["content"] == "- 偏好简洁回答"
    assert snap_a_rev3.value.backlinks == (op.to_stored(),)
    assert value.recovery_store.for_compacted(snap_a_rev3) is not None
    state_after = recall.store.read_many((uri_a,))[0]
    assert state_after.document_revision == 3
    assert state_after.version == state_before.version + 1
    assert state_after.compacted_at == state_before.compacted_at
    assert state_after.lifecycle_activity_at == state_before.lifecycle_activity_at
    ranking = recall.rank((recall_candidate(snap_a_rev3.value),), now=current[0])[0]
    assert ranking.temperature is MemoryTemperature.COLD_2
    assert ranking.state.compacted_at == state_before.compacted_at
    assert value.expand_for_probe(snap_a_rev3.value).fields == card_a.fields

    # 4) 随后使用确认仍能无损还原 A 的完整字段，同时保留 B->A 的新 backlink
    current[0] = NOW + timedelta(hours=2)
    used = asyncio.run(value.record_context_use((value._target(snap_a_rev3.value),), used_at=current[0]))
    assert used.rejected_uris == ()
    assert used.documents[0].fields == card_a.fields
    assert used.documents[0].backlinks == (op.to_stored(),)
    restored = value.tree.read(uri_a.to_address())
    assert restored.metadata.revision == 4
    assert restored.fields == card_a.fields
    assert restored.backlinks == (op.to_stored(),)


def test_bug12a_content_update_does_not_rebind_old_baseline_and_hook_error_is_non_fatal(
    tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    """内容更新（content_changed=True）不触发只改关联重绑；回调抛异常只记 warning 不破坏已落盘 commit。"""

    import logging

    from habitus.infrastructure.editor.snapshot import SnapshotBatch
    from habitus.memory.document import MemoryLinkType
    from habitus.memory.editor import (
        MemoryCommitPlan,
        MemoryFinalIdentity,
        MemoryFinalIdentityMap,
        MemoryMutationPlan,
        MemoryMutationReadSet,
        MemoryNodeDisposition,
        MemoryRelationAction,
        MemoryRelationPlanner,
        MemoryRelationReadSet,
        MemoryResolvedRelation,
    )
    from habitus.runtime.memory_assembly import _relation_only_rebinder

    value, recall, current, _refreshed = manager(
        tmp_path,
        [{"operations": [{"field": "content", "operation": "update", "content": "- 偏好简洁回答"}]}],
    )
    value.committer.writer.on_relation_only_write = _relation_only_rebinder(value.recovery_store, recall)
    card_a = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答风格", "content": "- 偏好简洁回答\n- 保留精确路径"},
        timestamp=NOW - timedelta(days=10),
    )
    card_b = document(MemoryKind.ENTITY, timestamp=NOW)
    value.tree.write(card_a)
    value.tree.write(card_b)
    uri_a = MemoryURI.from_address(card_a.address)
    uri_b = MemoryURI.from_address(card_b.address)
    assert asyncio.run(value.maintain()).compacted == (uri_a,)

    # 内容更新（replace_fields -> content_changed=True）绝不重绑旧基线
    updated, _ = value.committer.replace_fields(
        value.snapshot_reader.read(uri_a),
        {"topic": "回答风格", "content": "- 改成详细说明"},
    )
    snap_updated = value.snapshot_reader.read(uri_a)
    assert updated.metadata.revision == 3
    assert value.recovery_store.for_compacted(snap_updated) is None
    assert recall.store.read_many((uri_a,))[0].document_revision == 2

    # 回调抛异常只记 warning，不让已成功落盘的 relation-only commit 崩溃
    def failing_hook(_before, _written) -> None:
        raise RuntimeError("hook boom")

    value.committer.writer.on_relation_only_write = failing_hook
    snap_a = value.snapshot_reader.read(uri_a)
    snap_b = value.snapshot_reader.read(uri_b)
    old_batch = SnapshotBatch(
        tuple(sorted((snap_a, snap_b), key=lambda item: item.identity)),
        snap_a.size_bytes + snap_b.size_bytes,
    )
    identities = MemoryFinalIdentityMap(
        (
            MemoryFinalIdentity(1, MemoryNodeDisposition.NOOP, uri_a, uri_a),
            MemoryFinalIdentity(2, MemoryNodeDisposition.NOOP, uri_b, uri_b),
        )
    )
    op = MemoryResolvedRelation(MemoryRelationAction.ADD, uri_b, uri_a, MemoryLinkType.RELATED_TO)
    rel_read = MemoryRelationReadSet.build(old_batch, identities, (op,))
    rel_plan = MemoryRelationPlanner().plan(identities, (op,), rel_read)
    empty = SnapshotBatch((), 0)
    plan = MemoryCommitPlan.build(MemoryMutationPlan(MemoryMutationReadSet(old_batch, empty), ()), identities, rel_plan)
    with caplog.at_level(logging.WARNING):
        result = value.committer.writer.commit(plan)
    assert result.added_relations == (op.to_stored(),)
    assert value.tree.read(uri_a.to_address()).backlinks == (op.to_stored(),)
    assert "relation-only write callback failed" in caplog.text


def test_mf1_and_mf2_half_failure_preserves_baseline_and_probe_preserves_new_backlinks(
    tmp_path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MF-1 & MF-2 回归：
    1) _relation_only_rebinder 半失败（active.json 已重绑到 rev=3 而 SQLite 停在 rev=2）时，
       expand_for_probe 与 record_context_use 绝不删掉恢复基线，仍无损自愈恢复并保住新 backlinks；
    2) 反向半失败（rebind_compacted 抛错）不阻止第 2 步 rebind_relation_revision；
    3) expand_for_probe 保留压缩后新增的 backlinks，且并发 TOCTOU 异常时打 warning 安全降级回 L2。"""

    import logging

    from habitus.infrastructure.editor.snapshot import SnapshotBatch
    from habitus.memory.compaction.recovery import MemoryRecoveryError
    from habitus.memory.document import MemoryLinkType
    from habitus.memory.editor import (
        MemoryCommitPlan,
        MemoryFinalIdentity,
        MemoryFinalIdentityMap,
        MemoryMutationPlan,
        MemoryMutationReadSet,
        MemoryNodeDisposition,
        MemoryRelationAction,
        MemoryRelationPlanner,
        MemoryRelationReadSet,
        MemoryResolvedRelation,
    )
    from habitus.memory.recall import MemoryRecallTarget
    from habitus.runtime.memory_assembly import _relation_only_rebinder

    value, recall, current, _refreshed = manager(
        tmp_path,
        [{"operations": [{"field": "content", "operation": "update", "content": "- 压缩摘要"}]}],
    )
    card_a = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "写文档风格", "content": "- 压缩摘要\n- 完整细节：保留全部代码行号"},
        timestamp=NOW - timedelta(days=10),
    )
    card_b = document(
        MemoryKind.ENTITY,
        fields={"category": "项目", "name": "Habitus", "summary": "主项目。"},
        timestamp=NOW,
    )
    value.tree.write(card_a)
    value.tree.write(card_b)
    uri_a, uri_b = MemoryURI.from_address(card_a.address), MemoryURI.from_address(card_b.address)
    assert asyncio.run(value.maintain()).compacted == (uri_a,)

    # 1) 模拟第 2 步 SQLite BUSY 失败：active.json 重绑到 rev=3，SQLite 滞留在 rev=2
    orig_rebind_recall = recall.rebind_relation_revision
    monkeypatch.setattr(
        recall, "rebind_relation_revision", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("busy"))
    )
    value.committer.writer.on_relation_only_write = _relation_only_rebinder(value.recovery_store, recall)

    snap_a = value.snapshot_reader.read(uri_a)
    snap_b = value.snapshot_reader.read(uri_b)
    old_batch = SnapshotBatch(
        tuple(sorted((snap_a, snap_b), key=lambda item: item.identity)),
        snap_a.size_bytes + snap_b.size_bytes,
    )
    identities = MemoryFinalIdentityMap(
        (
            MemoryFinalIdentity(1, MemoryNodeDisposition.NOOP, uri_a, uri_a),
            MemoryFinalIdentity(2, MemoryNodeDisposition.NOOP, uri_b, uri_b),
        )
    )
    op = MemoryResolvedRelation(MemoryRelationAction.ADD, uri_b, uri_a, MemoryLinkType.RELATED_TO)
    rel_read = MemoryRelationReadSet.build(old_batch, identities, (op,))
    rel_plan = MemoryRelationPlanner().plan(identities, (op,), rel_read)
    empty = SnapshotBatch((), 0)
    plan = MemoryCommitPlan.build(MemoryMutationPlan(MemoryMutationReadSet(old_batch, empty), ()), identities, rel_plan)
    with caplog.at_level(logging.WARNING):
        value.committer.writer.commit(plan)
    assert "failed to rebind recall revision" in caplog.text

    snap_a_rev3 = value.snapshot_reader.read(uri_a)
    assert snap_a_rev3.revision == 3 and snap_a_rev3.value is not None
    assert value.recovery_store.for_compacted(snap_a_rev3) is not None
    assert recall.store.read_many((uri_a,))[0].document_revision == 2

    # MF-2: expand_for_probe 展开完整字段，同时保留 rev=3 新增的 backlinks 与 metadata
    probed = value.context_use.expand_for_probe(snap_a_rev3.value)
    assert "完整细节：保留全部代码行号" in probed.fields["content"]
    assert probed.backlinks == (op.to_stored(),)
    assert probed.metadata == snap_a_rev3.value.metadata

    # MF-2: 并发 TOCTOU 抛 MemoryRecoveryError 时安全降级回 L2 文档
    orig_restore = value.recovery_store.restore
    monkeypatch.setattr(
        value.recovery_store,
        "restore",
        lambda *_a, **_kw: (_ for _ in ()).throw(MemoryRecoveryError("concurrent restore")),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        fallback = value.context_use.expand_for_probe(snap_a_rev3.value)
    assert fallback == snap_a_rev3.value
    assert "failed to expand COLD_2 probe baseline" in caplog.text
    monkeypatch.setattr(value.recovery_store, "restore", orig_restore)

    # MF-1: 随后 record_context_use 走自愈 RESTORE（不误删 active.json），恢复完整原稿并保住新 backlinks
    monkeypatch.setattr(recall, "rebind_relation_revision", orig_rebind_recall)
    current[0] = NOW + timedelta(hours=2)
    target = MemoryRecallTarget(uri_a, 3, snap_a_rev3.value.metadata.created_at)
    ack = asyncio.run(value.context_use.record_context_use((target,), used_at=current[0]))
    assert ack.rejected_uris == ()
    assert len(ack.documents) == 1
    assert "完整细节：保留全部代码行号" in ack.documents[0].fields["content"]
    assert ack.documents[0].backlinks == (op.to_stored(),)
    assert recall.store.read_many((uri_a,))[0].document_revision == ack.documents[0].metadata.revision

    # MF-1 反向半失败：rebind_compacted 抛错不跳过 rebind_relation_revision
    called: list[int] = []
    monkeypatch.setattr(
        value.recovery_store,
        "rebind_compacted",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("disk hiccup")),
    )
    monkeypatch.setattr(
        recall,
        "rebind_relation_revision",
        lambda _u, **kw: called.append(int(kw["to_revision"])) or None,
    )
    _relation_only_rebinder(value.recovery_store, recall)(snap_a, snap_a_rev3)
    assert called == [3]


def test_atomic_record_context_use_with_neighbor_fences_and_mixed_cold_batch(tmp_path) -> None:
    """S3 原子记账围栏回归：
    1) 一跳只读邻居漂移时 atomic 批记账原子拒收全部主卡且不涨主卡热度；
    2) 邻居未漂移（哪怕只读邻居为缺失恢复基线的 COLD_2）时主卡正常记账、邻居不记账；
    3) COLD_2 + 普通卡混合原子批中冷卡恢复失败时，普通卡不被提前记账且双双拒收；
    4) COLD_2 + 普通卡混合原子批均健康时，冷卡恢复 + 普通卡记账均成功、邻居仍为 0 次。
    """

    value, recall, current, _refreshed = manager(
        tmp_path,
        [
            {"operations": [{"field": "content", "operation": "update", "content": "- 冷卡摘要"}]},
            {"operations": [{"field": "content", "operation": "update", "content": "- 邻居摘要"}]},
        ],
    )
    main_doc = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "主卡偏好", "content": "- 保持简洁"},
        timestamp=NOW,
    )
    cold_doc = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "冷卡偏好", "content": "- 冷卡完整细节 A\n- 冷卡完整细节 B\n- 冷卡完整细节 C"},
        timestamp=NOW - timedelta(days=10),
    )
    neighbor_doc = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "邻居偏好", "content": "- 邻居完整细节 A\n- 邻居完整细节 B\n- 邻居完整细节 C"},
        timestamp=NOW - timedelta(days=10),
    )
    value.tree.write(main_doc)
    value.tree.write(cold_doc)
    value.tree.write(neighbor_doc)

    # 压缩 cold_doc 与 neighbor_doc 为 COLD_2；删除只读邻居的恢复基线以验证只读围栏不误杀 COLD_2 邻居
    asyncio.run(value.maintain())
    cold_compacted = value.tree.read(cold_doc.address)
    neighbor_compacted = value.tree.read(neighbor_doc.address)
    assert cold_compacted.metadata.revision == 2
    assert neighbor_compacted.metadata.revision == 2
    neighbor_uri = MemoryURI.from_address(neighbor_doc.address)
    main_uri = MemoryURI.from_address(main_doc.address)
    cold_uri = MemoryURI.from_address(cold_doc.address)
    value.recovery_store.delete(neighbor_uri)

    # 1) 邻居版本漂移：stale fence (rev=1) 必须原子拒收 main_doc 且不涨热度
    stale_neighbor_fence = value._target(neighbor_doc)  # rev=1, 盘上已是 rev=2
    current[0] = NOW + timedelta(hours=1)
    rejected_ack = asyncio.run(
        value.record_context_use(
            (value._target(main_doc),),
            used_at=current[0],
            atomic=True,
            fence_targets=(stale_neighbor_fence,),
        )
    )
    assert rejected_ack.documents == ()
    assert rejected_ack.rejected_uris == (main_uri,)
    assert recall.store.read_many((main_uri,)) == ()

    # 2) 混合 COLD_2 + 普通卡原子批：若冷卡恢复中途抛错，普通卡不得被提前记账、两者均拒收，且无残留操作供维护误补记
    fresh_neighbor_fence = value._target(neighbor_compacted)
    orig_replace = value.operation_runner.restore_steps.committer.replace_fields

    def boom_replace(*_a, **_kw):
        raise RuntimeError("simulated cold restore failure")

    value.operation_runner.restore_steps.committer.replace_fields = boom_replace  # type: ignore[method-assign]
    failed_mix = asyncio.run(
        value.record_context_use(
            (value._target(cold_compacted), value._target(main_doc)),
            used_at=current[0],
            atomic=True,
            fence_targets=(fresh_neighbor_fence,),
        )
    )
    value.operation_runner.restore_steps.committer.replace_fields = orig_replace  # type: ignore[method-assign]
    assert failed_mix.documents == ()
    assert failed_mix.rejected_uris == (cold_uri, main_uri)
    assert recall.store.read_many((main_uri,)) == ()
    assert value.operation_store.try_read(cold_uri) is None

    # 2b) Codex P0-2: 编辑器持 memory-document 锁时，原子批记账等待超时必须整批拒收而非绕过围栏提交
    from habitus.memory.tree.lock_key import MemoryDocumentLockKeyspace

    doc_keys = MemoryDocumentLockKeyspace(value.tree.root)
    with value.operation_store.path_lock.acquire(doc_keys.key(main_uri), ttl_seconds=10):
        locked_ack = asyncio.run(
            value.record_context_use(
                (value._target(main_doc),),
                used_at=current[0],
                lock_wait_seconds=0.05,
                atomic=True,
                fence_targets=(fresh_neighbor_fence,),
            )
        )
    assert locked_ack.documents == ()
    assert locked_ack.rejected_uris == (main_uri,)
    assert locked_ack.skipped_uris == ()
    assert recall.store.read_many((main_uri,)) == ()

    # 2c) Codex P0-3 + Carbon P1-3: SQLite record_use 抛出退休拒收时绝不归入 skipped，必须原子拒收
    from habitus.memory.recall import MemoryRecallRetiredError

    orig_record_use = recall.record_use

    def retiring_record_use(*_a, **_kw):
        raise MemoryRecallRetiredError("cannot record use for a retiring memory")

    recall.record_use = retiring_record_use  # type: ignore[method-assign]
    retiring_ack = asyncio.run(
        value.record_context_use(
            (value._target(main_doc),),
            used_at=current[0],
            atomic=True,
            fence_targets=(fresh_neighbor_fence,),
        )
    )
    recall.record_use = orig_record_use  # type: ignore[method-assign]
    assert retiring_ack.documents == ()
    assert retiring_ack.rejected_uris == (main_uri,)
    assert retiring_ack.skipped_uris == ()

    # 3) 邻居未漂移（哪怕只读 COLD_2 邻居无恢复基线）：冷卡恢复 + 普通卡记账双双成功，邻居热度保持 0
    current[0] = NOW + timedelta(hours=2)
    ok_mix = asyncio.run(
        value.record_context_use(
            (value._target(cold_compacted), value._target(main_doc)),
            used_at=current[0],
            atomic=True,
            fence_targets=(fresh_neighbor_fence,),
        )
    )
    assert ok_mix.rejected_uris == ()
    assert ok_mix.skipped_uris == ()
    assert {MemoryURI.from_address(d.address) for d in ok_mix.documents} == {cold_uri, main_uri}
    assert recall.store.read_many((main_uri,))[0].useful_recall_count == 1
    assert recall.store.read_many((cold_uri,))[0].useful_recall_count == 1
    assert recall.store.read_many((neighbor_uri,))[0].useful_recall_count == 0


def test_atomic_batch_r2_codex_p1_2pc_abort_sqlite_stale_retire_and_error_classification(tmp_path) -> None:
    """Codex R2/R3 + Carbon R3 专项回归：
    1) 混合 COLD_2 + 普通卡 Phase 2 普通卡锁超时时，双卡热度均为 0，且冷卡停在 DERIVED_PENDING；
       随后维护任务运行会触发 derived_refresh 刷新 .overview.md 并收尾操作，但仍不误补记热度（Carbon R3 P1-1 & Codex R3 P1-1）；
    2) CancelledError 清理未写盘 PREPARED 操作；若 L2 已写入 rev+1 后 advance_owned 抛 OSError，则保留 PREPARED 供维护续跑；
    3) 真实 SQLiteLockStore 下清理过期 RETIRE 操作不发生 fenced BEGIN IMMEDIATE 自阻塞；
    4) 底层 store._write 抛意外 RuntimeError 包装为普通 MemoryRecallLifecycleError 并在 atomic=True 下拒收，
       仅底层 sqlite3.OperationalError（MemoryRecallStorageError）才记 skipped 且保留真实错误名。
    """
    import sqlite3

    from habitus.infrastructure.store.sqlite import SQLiteLockStore
    from habitus.memory.recall import MemoryRecallTarget
    from habitus.memory.tree.lock_key import MemoryDocumentLockKeyspace

    # 1) 混合 COLD_2 + 普通卡 2PC：Phase 1 写 L2 并直接推至 DERIVED_PENDING，Phase 2 锁超时拒收 ->
    #    双卡热度均为 0，且 maintain() 刷新派生层(.overview.md)后收尾 op，依然不误涨热度！
    val1, rec1, cur1, refreshed1 = manager(
        tmp_path / "p1_2pc",
        [{"operations": [{"field": "content", "operation": "update", "content": "- 冷摘要"}]}],
    )
    cold1 = document(MemoryKind.PREFERENCE, fields={"topic": "c1", "content": "- 完整A\n- 完整B\n- 完整C"}, timestamp=NOW - timedelta(days=10))
    reg1 = document(MemoryKind.PREFERENCE, fields={"topic": "r1", "content": "- 普通"}, timestamp=NOW)
    val1.tree.write(cold1)
    val1.tree.write(reg1)
    asyncio.run(val1.maintain())
    refreshed1.clear()
    cold1_c = val1.tree.read(cold1.address)
    cold1_uri, reg1_uri = MemoryURI.from_address(cold1.address), MemoryURI.from_address(reg1.address)
    doc_keys1 = MemoryDocumentLockKeyspace(val1.tree.root)
    orig_dp1 = val1.operation_store.record_derived_pending_owned
    held_cm: list[object] = []

    def dp_then_lock_reg(*args, **kwargs):
        out = orig_dp1(*args, **kwargs)
        cm = val1.operation_store.path_lock.acquire(doc_keys1.key(reg1_uri), ttl_seconds=10)
        cm.__enter__()
        held_cm.append(cm)
        return out

    val1.operation_store.record_derived_pending_owned = dp_then_lock_reg  # type: ignore[method-assign]
    cur1[0] = NOW + timedelta(hours=1)
    try:
        res_2pc = asyncio.run(
            val1.record_context_use(
                (val1._target(cold1_c), val1._target(reg1)), used_at=cur1[0], lock_wait_seconds=0.05, atomic=True
            )
        )
    finally:
        val1.operation_store.record_derived_pending_owned = orig_dp1  # type: ignore[method-assign]
        for cm in held_cm:
            cm.__exit__(None, None, None)  # type: ignore[attr-defined]
    assert res_2pc.documents == () and res_2pc.rejected_uris == (cold1_uri, reg1_uri)
    assert rec1.store.read_many((cold1_uri,))[0].useful_recall_count == 0
    assert rec1.store.read_many((reg1_uri,)) == ()
    aborted_op = val1.operation_store.try_read(cold1_uri)
    assert aborted_op is not None and aborted_op.phase is MemoryLifecycleOperationPhase.DERIVED_PENDING
    # Carbon R3 P1-1 + Codex R3 P1-1: 随后 maintain() 刷新派生层(.overview.md)并完成 op，但绝不补记被拒收的使用！
    asyncio.run(val1.maintain())
    assert val1.operation_store.try_read(cold1_uri) is None
    assert (cold1_uri,) in refreshed1
    assert rec1.store.read_many((cold1_uri,))[0].useful_recall_count == 0

    # 2) Codex R4 P1-1 & P1-2: 2PC record_derived_pending_owned 抛 OSError 后无 PREPARED 残留、maintain() 不误加计数；
    #    非原子路径 prepare 后 CancelledError 仍能按 (uri, rev, created_at) 精确清理 PREPARED 操作
    val2, rec2, cur2, _ = manager(
        tmp_path / "p2_abort",
        [{"operations": [{"field": "content", "operation": "update", "content": "- 冷摘要2"}]}],
    )
    cold2 = document(MemoryKind.PREFERENCE, fields={"topic": "c2", "content": "- 详1\n- 详2\n- 详3"}, timestamp=NOW - timedelta(days=10))
    val2.tree.write(cold2)
    asyncio.run(val2.maintain())
    cold2_c = val2.tree.read(cold2.address)
    cold2_uri = MemoryURI.from_address(cold2.address)
    cur2[0] = NOW + timedelta(hours=1)
    orig_dp2 = val2.operation_store.record_derived_pending_owned
    val2.operation_store.record_derived_pending_owned = lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full"))  # type: ignore[method-assign]
    res_dp_err = asyncio.run(val2.record_context_use((val2._target(cold2_c),), used_at=cur2[0], atomic=True))
    val2.operation_store.record_derived_pending_owned = orig_dp2  # type: ignore[method-assign]
    assert res_dp_err.documents == () and val2.operation_store.try_read(cold2_uri) is None
    asyncio.run(val2.maintain())
    assert rec2.store.read_many((cold2_uri,))[0].useful_recall_count == 0

    # 非原子路径：prepare 工作线程在拿锁前被取消，abort_prepared_restore 先返回后工作线程恢复也不得再写入 PREPARED
    val2b, rec2b, cur2b, _ = manager(
        tmp_path / "p2b_cancel",
        [{"operations": [{"field": "content", "operation": "update", "content": "- 冷摘要2b"}]}],
    )
    cold2b = document(MemoryKind.PREFERENCE, fields={"topic": "c2b", "content": "- 详1\n- 详2\n- 详3"}, timestamp=NOW - timedelta(days=10))
    val2b.tree.write(cold2b)
    asyncio.run(val2b.maintain())
    cold2b_c = val2b.tree.read(cold2b.address)
    cold2b_uri = MemoryURI.from_address(cold2b.address)
    cur2b[0] = NOW + timedelta(hours=1)
    orig_acquire = val2b.operation_store.acquire
    worker_paused = threading.Event()
    worker_release = threading.Event()
    worker_done = threading.Event()
    acq_calls = 0

    def acquire_pause_second(uri, *, wait_timeout_seconds: float = 0.0):
        nonlocal acq_calls
        acq_calls += 1
        # 第 1 次是 _prepare_context_use，第 2 次是 _prepare_restore_cancellable 工作线程拿锁前
        if acq_calls == 2:
            worker_paused.set()
            assert worker_release.wait(timeout=3.0)
            try:
                return orig_acquire(uri, wait_timeout_seconds=wait_timeout_seconds)
            finally:
                worker_done.set()
        return orig_acquire(uri, wait_timeout_seconds=wait_timeout_seconds)

    val2b.operation_store.acquire = acquire_pause_second  # type: ignore[method-assign]

    async def cancel_before_prepare_lock() -> None:
        task = asyncio.create_task(val2b.record_context_use((val2b._target(cold2b_c),), used_at=cur2b[0], atomic=False))
        assert await asyncio.to_thread(worker_paused.wait, 3.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert val2b.operation_store.try_read(cold2b_uri) is None
        worker_release.set()
        assert await asyncio.to_thread(worker_done.wait, 3.0)
        # 再进一次锁确保工作线程已完全退出 with 块
        with orig_acquire(cold2b_uri, wait_timeout_seconds=3.0):
            assert val2b.operation_store.try_read(cold2b_uri) is None

    asyncio.run(cancel_before_prepare_lock())
    val2b.operation_store.acquire = orig_acquire  # type: ignore[method-assign]
    asyncio.run(val2b.maintain())
    assert rec2b.store.read_many((cold2b_uri,))[0].useful_recall_count == 0

    # 且若在 prepare_owned 写盘之后、resume 之前取消，abort_prepared_restore 仍准确撤回 PREPARED
    orig_prep_owned = val2b.operation_store.prepare_owned

    def prep_owned_then_cancel(*args, **kwargs):
        op = orig_prep_owned(*args, **kwargs)
        raise asyncio.CancelledError() if op else RuntimeError("unreachable")

    val2b.operation_store.prepare_owned = prep_owned_then_cancel  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(val2b.record_context_use((val2b._target(cold2b_c),), used_at=cur2b[0], atomic=False))
    val2b.operation_store.prepare_owned = orig_prep_owned  # type: ignore[method-assign]
    assert val2b.operation_store.try_read(cold2b_uri) is None
    asyncio.run(val2b.maintain())
    assert rec2b.store.read_many((cold2b_uri,))[0].useful_recall_count == 0

    # 3) 真实 SQLiteLockStore 下清理过期 RETIRE 不发生 fenced 自阻塞；且 scan_store.clear_failure 抛 OSError 不反悔已提交批次
    sql_root = tmp_path / "p3_sqlite_lock"
    tree3 = MemoryTree(sql_root / "memory", document_codec=codec())
    reader3 = MemorySnapshotReader(tree3)
    lock3 = PathLock(SQLiteLockStore(sql_root / "locks.sqlite3"))
    wf3 = sql_root / "workflow"
    writer3 = MemoryCommitWriter(tree3, reader3, lock3, clock=lambda: NOW)
    cfg3 = MemoryRecallLifecycleConfig(preference_half_life_days=1, preference_retire_days=30, retire_candidate_grace_days=1)
    rec3 = MemoryRecallLifecycle(SQLiteMemoryRecallLifecycleStore(wf3 / "recall.sqlite3", config=cfg3), config=cfg3)
    op_store3 = MemoryLifecycleOperationStore(tree3, lock3, wf3)
    scan_store3 = MemoryLifecycleScanStore(tree3, lock3, wf3)
    val3 = MemoryLifecycleManager(
        tree3, reader3, rec3, MemoryFieldCompactor(structured(RecordingProvider([]))),
        MemoryRecoveryStore(tree3, wf3), MemoryLifecycleCommitter(writer3, reader3),
        op_store3, scan_store3, clock=lambda: NOW,
    )
    doc3_v1 = document(MemoryKind.PREFERENCE, fields={"topic": "s3", "content": "- 旧版"}, timestamp=NOW)
    tree3.write(doc3_v1)
    uri3 = MemoryURI.from_address(doc3_v1.address)
    op_store3.prepare(MemoryLifecycleOperationKind.RETIRE, reader3.read(uri3), planned_fields=None, expected_state_version=0, prepared_at=NOW)
    scan_store3.record_failure(uri3, RuntimeError("old failure"), failed_at=NOW)
    doc3_v2 = document(MemoryKind.PREFERENCE, fields={"topic": "s3", "content": "- 新版"}, timestamp=NOW)
    doc3_v2 = doc3_v2.__class__(doc3_v2.kind, doc3_v2.address, DocumentMetadata(revision=2, created_at=NOW, updated_at=NOW + timedelta(seconds=1)), doc3_v2.fields, doc3_v2.markdown_body)
    tree3.write(doc3_v2)
    orig_clear3 = scan_store3.clear_failure
    scan_store3.clear_failure = lambda *_a, **_kw: (_ for _ in ()).throw(OSError("scan cleanup failed"))  # type: ignore[method-assign]
    ack3 = asyncio.run(val3.record_context_use((val3._target(doc3_v2),), used_at=NOW + timedelta(hours=1), atomic=True))
    scan_store3.clear_failure = orig_clear3  # type: ignore[method-assign]
    assert ack3.rejected_uris == () and ack3.skipped_uris == () and len(ack3.documents) == 1
    assert op_store3.try_read(uri3) is None

    # 3b) Codex R4 P1-1: 多卡批中 SQLite 已有更新版本状态时预检整批拒收，不得出现部分提交
    doc3_peer = document(MemoryKind.PREFERENCE, fields={"topic": "s3_peer", "content": "- 伴卡"}, timestamp=NOW)
    tree3.write(doc3_peer)
    peer_uri = MemoryURI.from_address(doc3_peer.address)
    rec3.record_use((MemoryRecallTarget(peer_uri, 9, NOW),), used_at=NOW + timedelta(minutes=1))
    before_u3 = rec3.store.read_many((uri3,))[0].useful_recall_count
    ack_stale_sql = asyncio.run(
        val3.record_context_use((val3._target(doc3_v2), val3._target(doc3_peer)), used_at=NOW + timedelta(hours=2), atomic=True)
    )
    assert ack_stale_sql.documents == () and ack_stale_sql.rejected_uris == (uri3, peer_uri)
    assert rec3.store.read_many((uri3,))[0].useful_recall_count == before_u3

    # 4) Codex R3 P1-4: 底层 store._write 抛意外 RuntimeError 经 _update_targets 包装后在 atomic=True 下仍必须拒收；
    #    底层 sqlite3.OperationalError（转为 MemoryRecallStorageError）才记 skipped 且保留真实错误名！
    orig_write3 = rec3.store._write
    rec3.store._write = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("unexpected write invariant bug"))  # type: ignore[method-assign]
    ack_bug = asyncio.run(val3.record_context_use((val3._target(doc3_v2),), used_at=NOW + timedelta(hours=2), atomic=True))
    assert ack_bug.documents == () and ack_bug.rejected_uris == (uri3,) and ack_bug.skipped_uris == ()
    rec3.store._write = lambda *_a, **_kw: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked"))  # type: ignore[method-assign]
    ack_busy = asyncio.run(val3.record_context_use((val3._target(doc3_v2),), used_at=NOW + timedelta(hours=2), atomic=True))
    rec3.store._write = orig_write3  # type: ignore[method-assign]
    assert len(ack_busy.documents) == 1 and ack_busy.skipped_uris == (uri3,) and ack_busy.skipped_error_type == "MemoryRecallStorageError"
