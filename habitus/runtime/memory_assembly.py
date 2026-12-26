"""组合根里长期记忆一侧的组装：记忆树、编辑器、语义刷新、冷热维护，以及助手检索。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass

from habitus.config import HabitusConfig
from habitus.foundation.observability import Observer
from habitus.infrastructure.store.contracts import PathLock
from habitus.memory.browse import MemoryBrowser
from habitus.memory.compaction import (
    MemoryFieldCompactor,
    MemoryLifecycleCommitter,
    MemoryLifecycleManager,
    MemoryLifecycleOperationStore,
    MemoryLifecycleScanStore,
    MemoryRecoveryStore,
)
from habitus.memory.conversation import ConversationWorkspaceStore
from habitus.memory.document import MemoryDocument, MemoryDocumentCodec
from habitus.memory.editor import (
    MemoryCommitWriter,
    MemoryEditor,
    MemoryExtractionLoop,
    MemoryIdentityPlanner,
    MemoryRelatedRetriever,
)
from habitus.memory.recall import MemoryRecallLifecycle, SQLiteMemoryRecallLifecycleStore
from habitus.memory.retrieval import MemoryCatalogReader, NoBehaviorRecords, SearchService
from habitus.memory.schema import MemorySchemaRegistry
from habitus.memory.semantic import MemorySemanticRefresher
from habitus.memory.snapshot import MemorySnapshot, MemorySnapshotReader
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI
from habitus.model_client import StructuredChatClient
from habitus.runtime.behavior import BehaviorBranches
from habitus.runtime.behavior_records import BehaviorTreeRecords
from habitus.runtime.components import RuntimeMemory
from habitus.runtime.conversation_assembly import ConversationParts


@dataclass(frozen=True)
class MemoryParts:
    """长期记忆一侧建好的部件；检索要等行为侧建好之后再装（``build_memory_search``）。"""

    schema_registry: MemorySchemaRegistry
    tree: MemoryTree
    snapshot_reader: MemorySnapshotReader
    recall_lifecycle: MemoryRecallLifecycle
    editor: MemoryEditor
    semantic_refresher: MemorySemanticRefresher
    lifecycle: MemoryLifecycleManager


def _recall_lifecycle(config: HabitusConfig) -> MemoryRecallLifecycle:
    memory_config = config.memory
    return MemoryRecallLifecycle(  # 提取时搜内容要剔退休卡片，所以在检索器之前建
        SQLiteMemoryRecallLifecycleStore(
            config.workflow_root / "memory_recall_lifecycle.sqlite3",
            config=memory_config.recall_lifecycle,
            initialize=False,
        ),
        config=memory_config.recall_lifecycle,
    )


def build_memory(
    config: HabitusConfig,
    path_lock: PathLock,
    structured_chat: StructuredChatClient,
    *,
    workspace_store: ConversationWorkspaceStore | None = None,
) -> MemoryParts:
    memory_config = config.memory
    schema_registry = MemorySchemaRegistry.load_default()
    tree = MemoryTree(
        config.tree_root,
        document_codec=MemoryDocumentCodec(schema_registry),
        document_config=memory_config.document,
        tree_config=memory_config.tree,
    )
    snapshot_reader = MemorySnapshotReader(tree, config=memory_config.snapshot)
    recall_lifecycle = _recall_lifecycle(config)
    recovery_store = MemoryRecoveryStore(tree, config.workflow_root)
    writer = MemoryCommitWriter(
        tree,
        snapshot_reader,
        path_lock,
        config=memory_config.commit,
        on_relation_only_write=_relation_only_rebinder(recovery_store, recall_lifecycle),
    )
    semantic_refresher = MemorySemanticRefresher(tree, schema_registry, path_lock, config=memory_config.semantic)
    lifecycle = _lifecycle(
        config,
        tree,
        schema_registry,
        snapshot_reader,
        recall_lifecycle,
        recovery_store,
        writer,
        semantic_refresher,
        path_lock,
        structured_chat,
    )
    editor = _editor(
        config,
        schema_registry,
        snapshot_reader,
        recall_lifecycle,
        writer,
        structured_chat,
        cold_expander=lifecycle.context_use.expand_for_probe,
        workspace_store=workspace_store,
    )
    return MemoryParts(
        schema_registry=schema_registry,
        tree=tree,
        snapshot_reader=snapshot_reader,
        recall_lifecycle=recall_lifecycle,
        editor=editor,
        semantic_refresher=semantic_refresher,
        lifecycle=lifecycle,
    )


def _lifecycle(
    config: HabitusConfig,
    tree: MemoryTree,
    schema_registry: MemorySchemaRegistry,
    snapshot_reader: MemorySnapshotReader,
    recall_lifecycle: MemoryRecallLifecycle,
    recovery_store: MemoryRecoveryStore,
    writer: MemoryCommitWriter,
    semantic_refresher: MemorySemanticRefresher,
    path_lock: PathLock,
    structured_chat: StructuredChatClient,
) -> MemoryLifecycleManager:
    memory_config = config.memory

    async def refresh_lifecycle_derivatives(uris):
        addresses = tuple(uri.to_address() for uri in uris)
        await asyncio.to_thread(semantic_refresher.refresh_for_many, addresses)

    return MemoryLifecycleManager(
        tree,
        snapshot_reader,
        recall_lifecycle,
        MemoryFieldCompactor(structured_chat, registry=schema_registry, config=memory_config.field_compaction),
        recovery_store,
        MemoryLifecycleCommitter(writer, snapshot_reader),
        MemoryLifecycleOperationStore(tree, path_lock, config.workflow_root),
        MemoryLifecycleScanStore(tree, path_lock, config.workflow_root),
        config=memory_config.lifecycle_maintenance,
        derived_refresh=refresh_lifecycle_derivatives,
    )


_LOGGER = logging.getLogger(__name__)


def _relation_only_rebinder(
    recovery_store: MemoryRecoveryStore,
    recall_lifecycle: MemoryRecallLifecycle,
) -> Callable[[MemorySnapshot, MemorySnapshot], None]:
    """邻居只改关联时同步重绑活动恢复基线与冷热修订号，保留 COLD_2 压缩态与原稿。"""

    def rebind(before: MemorySnapshot, written: MemorySnapshot) -> None:
        if (
            not before.exists
            or before.value is None
            or before.revision is None
            or before.source_digest is None
            or not written.exists
            or written.value is None
            or written.revision is None
            or written.value.metadata.created_at != before.value.metadata.created_at
        ):
            return
        uri = MemoryURI.parse(before.identity)
        try:
            recovery_store.rebind_compacted(
                uri,
                from_revision=before.revision,
                from_digest=before.source_digest,
                to_snapshot=written,
            )
        except Exception:
            _LOGGER.warning("failed to rebind recovery baseline after relation-only write for %s", uri, exc_info=True)
        try:
            recall_lifecycle.rebind_relation_revision(
                uri,
                created_at=before.value.metadata.created_at,
                from_revision=before.revision,
                to_revision=written.revision,
            )
        except Exception:
            _LOGGER.warning("failed to rebind recall revision after relation-only write for %s", uri, exc_info=True)

    return rebind


def _editor(
    config: HabitusConfig,
    schema_registry: MemorySchemaRegistry,
    snapshot_reader: MemorySnapshotReader,
    recall_lifecycle: MemoryRecallLifecycle,
    writer: MemoryCommitWriter,
    structured_chat: StructuredChatClient,
    *,
    cold_expander: Callable[[MemoryDocument], MemoryDocument] | None = None,
    workspace_store: ConversationWorkspaceStore | None = None,
) -> MemoryEditor:
    memory_config = config.memory
    retriever = MemoryRelatedRetriever(
        schema_registry=schema_registry,
        snapshot_reader=snapshot_reader,
        config=memory_config.editor_retrieval,
        recall_lifecycle=recall_lifecycle,
    )
    extraction_loop = MemoryExtractionLoop(
        client=structured_chat,
        retriever=retriever,
        zone=config.locale.zone(),
        config=memory_config.extraction,
        cold_expander=cold_expander,
        workspace_store=workspace_store,
    )
    return MemoryEditor(
        extraction_loop=extraction_loop,
        identity_planner=MemoryIdentityPlanner(schema_registry),
        writer=writer,
    )


def build_memory_search(
    config: HabitusConfig,
    memory: MemoryParts,
    conversation: ConversationParts,
    behavior: BehaviorBranches | None,
    structured_chat: StructuredChatClient,
    observer: Observer,
) -> RuntimeMemory:
    """检索在行为组件之后建：它要读两支行为树里每一轮的记录（行为侧没开就没有这一处来源）。"""

    memory_config = config.memory
    search = SearchService(
        catalog=MemoryCatalogReader(
            memory.tree,
            memory.schema_registry,
            memory.recall_lifecycle,
            max_catalog_chars=memory_config.search_service.max_catalog_chars,
            overview_max_bytes=memory_config.semantic.max_overview_chars * 4 + 4,
            max_unlisted_scan=memory_config.search_service.max_unlisted_scan,
        ),
        snapshot_reader=memory.snapshot_reader,
        client=structured_chat,
        recall_lifecycle=memory.recall_lifecycle,
        conversation_context=conversation.search_context_reader,
        summaries=conversation.summary_reader,
        records=(
            NoBehaviorRecords() if behavior is None else BehaviorTreeRecords(tuple(branch.tree for branch in behavior))
        ),
        zone=config.locale.zone(),
        config=memory_config.search_service,
        cold_probe_expander=memory.lifecycle,
        summary_use_recorder=conversation.summary_use,
        summary_expander=conversation.summary_expander,
        workspace_store=conversation.workspace_store,
        observer=observer,
    )
    return RuntimeMemory(
        tree=memory.tree,
        search=search,
        editor=memory.editor,
        semantic_refresher=memory.semantic_refresher,
        lifecycle=memory.lifecycle,
        browser=MemoryBrowser(memory.tree),
    )


__all__ = ["MemoryParts", "build_memory", "build_memory_search"]
