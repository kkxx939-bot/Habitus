from __future__ import annotations

from datetime import UTC, datetime

import pytest

from habitus.memory.compaction import MemoryRecoveryError, MemoryRecoveryStore
from habitus.memory.model import MemoryKind
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI
from tests.helpers import document, memory_snapshot


def test_recovery_store_round_trips_immutable_detailed_document_and_deletes_terminally(tmp_path) -> None:
    tree = MemoryTree(tmp_path / "memory")
    item = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答结构", "content": "- 先给结论\n- 保留精确路径和日期"},
    )
    store = MemoryRecoveryStore(tree, tmp_path / "workflow")
    saved_at = datetime(2026, 8, 3, 8, 0, tzinfo=UTC)

    first = store.save(item, saved_at=saved_at)
    replay = store.save(item, saved_at=saved_at.replace(hour=9))
    assert replay == first
    assert replay.saved_at == saved_at
    assert store.restore(first.uri, created_at=item.metadata.created_at) == item
    assert store.delete(first.uri) == 1
    assert store.delete(first.uri) == 0
    with pytest.raises(MemoryRecoveryError, match="does not exist"):
        store.restore(first.uri, created_at=item.metadata.created_at)


def test_recovery_store_selects_latest_revision_within_one_content_generation(tmp_path) -> None:
    tree = MemoryTree(tmp_path / "memory")
    first = document(MemoryKind.PREFERENCE, revision=1)
    second = document(
        MemoryKind.PREFERENCE,
        revision=2,
        timestamp=first.metadata.updated_at,
    )
    uri = MemoryURI.from_address(first.address)
    assert first.metadata.created_at == second.metadata.created_at
    store = MemoryRecoveryStore(tree, tmp_path / "workflow")
    saved_at = datetime(2026, 8, 3, 8, 0, tzinfo=UTC)
    store.save(first, saved_at=saved_at)
    store.save(second, saved_at=saved_at)

    assert store.latest(uri, created_at=first.metadata.created_at).source_revision == 2
    assert store.restore(uri, created_at=first.metadata.created_at) == second


def test_active_baseline_is_protected_only_while_its_compacted_revision_is_current(tmp_path) -> None:
    tree = MemoryTree(tmp_path / "memory")
    detailed = document(MemoryKind.PREFERENCE, fields={"topic": "回答结构", "content": "- 先给结论\n- 保留路径"})
    compacted = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答结构", "content": "- 先给结论"},
        revision=2,
        timestamp=detailed.metadata.created_at,
    )
    rewritten = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答结构", "content": "- 详细解释\n- 附上命令"},
        revision=3,
        timestamp=detailed.metadata.created_at,
    )
    store = MemoryRecoveryStore(tree, tmp_path / "workflow")
    saved_at = datetime(2026, 8, 3, 8, 0, tzinfo=UTC)
    store.activate(store.save(detailed, saved_at=saved_at), memory_snapshot(compacted))

    with pytest.raises(MemoryRecoveryError, match="cannot be overwritten"):
        store.save(compacted, saved_at=saved_at)
    assert store.for_compacted(memory_snapshot(compacted)) is not None

    replaced = store.save(rewritten, saved_at=saved_at)
    assert replaced.source_revision == 3
    assert not replaced.active
    assert store.for_compacted(memory_snapshot(compacted)) is None
    assert store.restore(replaced.uri, created_at=detailed.metadata.created_at) == rewritten


def test_rebind_compacted_tracks_relation_only_revision_and_ignores_mismatches(tmp_path) -> None:
    from dataclasses import replace

    from habitus.infrastructure.editor.snapshot import VersionedSnapshot
    from habitus.memory.document import MemoryLinkType, MemoryStoredLink
    from tests.helpers import codec

    tree = MemoryTree(tmp_path / "memory")
    detailed = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答结构", "content": "- 先给结论\n- 保留路径和日期"},
    )
    uri = MemoryURI.from_address(detailed.address)
    peer_uri = MemoryURI.from_address(document(MemoryKind.ENTITY).address)
    compacted = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答结构", "content": "- 先给结论"},
        revision=2,
        timestamp=detailed.metadata.created_at,
    )
    relation = MemoryStoredLink(peer_uri, uri, MemoryLinkType.RELATED_TO)
    relinked = codec().build(
        compacted.kind,
        compacted.fields,
        metadata=compacted.metadata.next_revision(compacted.metadata.updated_at),
        backlinks=(relation,),
    )
    compacted_snap = replace(memory_snapshot(compacted), source_digest="a" * 64)
    relinked_snap = replace(memory_snapshot(relinked), source_digest="b" * 64)
    assert compacted_snap.revision is not None and compacted_snap.source_digest is not None
    store = MemoryRecoveryStore(tree, tmp_path / "workflow")
    saved_at = datetime(2026, 8, 3, 8, 0, tzinfo=UTC)

    # 未保存基线（目录也不存在）安全返回 None
    assert (
        store.rebind_compacted(
            uri,
            from_revision=compacted_snap.revision,
            from_digest=compacted_snap.source_digest,
            to_snapshot=relinked_snap,
        )
        is None
    )

    # 未激活基线不重绑
    saved = store.save(detailed, saved_at=saved_at)
    assert (
        store.rebind_compacted(
            uri,
            from_revision=compacted_snap.revision,
            from_digest=compacted_snap.source_digest,
            to_snapshot=relinked_snap,
        )
        is None
    )

    store.activate(saved, compacted_snap)

    # 修订号、摘要、创建世代、缺失快照不匹配时一律什么都不做返回 None
    assert (
        store.rebind_compacted(
            uri,
            from_revision=compacted_snap.revision + 9,
            from_digest=compacted_snap.source_digest,
            to_snapshot=relinked_snap,
        )
        is None
    )
    assert (
        store.rebind_compacted(
            uri,
            from_revision=compacted_snap.revision,
            from_digest="0" * 64,
            to_snapshot=relinked_snap,
        )
        is None
    )
    recreated = document(
        MemoryKind.PREFERENCE,
        fields={"topic": "回答结构", "content": "- 先给结论"},
        revision=3,
        timestamp=datetime(2026, 9, 1, 0, 0, tzinfo=UTC),
    )
    assert (
        store.rebind_compacted(
            uri,
            from_revision=compacted_snap.revision,
            from_digest=compacted_snap.source_digest,
            to_snapshot=memory_snapshot(recreated),
        )
        is None
    )
    assert (
        store.rebind_compacted(
            uri,
            from_revision=compacted_snap.revision,
            from_digest=compacted_snap.source_digest,
            to_snapshot=VersionedSnapshot.missing(str(uri)),
        )
        is None
    )
    assert store.for_compacted(compacted_snap) is not None

    # 精确匹配时重绑到新压缩指纹，恢复仍无损还原原稿
    rebound = store.rebind_compacted(
        uri,
        from_revision=compacted_snap.revision,
        from_digest=compacted_snap.source_digest,
        to_snapshot=relinked_snap,
    )
    assert rebound is not None
    assert rebound.compacted_revision == relinked_snap.revision
    assert rebound.compacted_digest == relinked_snap.source_digest
    assert store.for_compacted(compacted_snap) is None
    assert store.for_compacted(relinked_snap) == rebound
    assert store.restore(uri, created_at=detailed.metadata.created_at, compacted_snapshot=relinked_snap) == detailed
