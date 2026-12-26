"""提取记忆时读取固定旧卡片，并给出偏好主题与实体名字清单。

不靠向量搜索：档案和按本段真实工具名对应的工具卡片固定直读；偏好与实体靠名字清单定位，清单放进第一轮输入，
清单里出现过的地址模型可以要求读。名字取自记忆树目录本身（完整），说明取自模板概览（读不到就只给名字）。
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable

from habitus.memory.document import MemoryDocument
from habitus.memory.editor.retrieval.model import (
    MemoryNameEntry,
    MemoryRelatedContext,
    MemoryRetrievalConfig,
    MemoryRetrievalError,
)
from habitus.memory.editor.retrieval.search import MemorySearchHit, memory_content_search
from habitus.memory.lookup import parse_overview_cards
from habitus.memory.model import MemoryAddress, MemoryDirectory
from habitus.memory.recall import MemoryRecallLifecycle
from habitus.memory.schema import MemorySchemaRegistry
from habitus.memory.snapshot import MemorySnapshotReader
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI
from habitus.pre.conversation import ConversationMessageRole, ConversationSegment

_LISTED_DIRECTORIES = (MemoryDirectory(("preferences",)), MemoryDirectory(("entities",)))
_OVERVIEW_MAX_BYTES = 4 * 1024 * 1024


class MemoryRelatedRetriever:
    """固定节点直读、名字清单有界列出。"""

    def __init__(
        self,
        *,
        schema_registry: MemorySchemaRegistry,
        snapshot_reader: MemorySnapshotReader,
        config: MemoryRetrievalConfig | None = None,
        recall_lifecycle: MemoryRecallLifecycle | None = None,
    ) -> None:
        self.schema_registry = schema_registry
        self.recall_lifecycle = recall_lifecycle  # 搜内容时剔掉退休的卡片
        self.snapshot_reader = snapshot_reader
        self.config = config or MemoryRetrievalConfig()
        if 1 + self.config.max_tool_uris > self.snapshot_reader.config.max_items:
            raise ValueError("fixed old-memory reads can exceed the snapshot reader item limit")

    @property
    def tree(self) -> MemoryTree:
        return self.snapshot_reader.tree

    async def retrieve(
        self,
        segment: ConversationSegment,
        *,
        uri_filter: Callable[[MemoryURI], bool] | None = None,
    ) -> MemoryRelatedContext:
        """读档案与本段工具卡片的完整快照，并列出偏好主题与实体名字；读盘放到线程里，不堵事件循环。"""

        return await asyncio.to_thread(self._retrieve, segment, uri_filter)

    def _retrieve(
        self,
        segment: ConversationSegment,
        uri_filter: Callable[[MemoryURI], bool] | None = None,
    ) -> MemoryRelatedContext:
        fixed = (MemoryURI.from_address(MemoryAddress.profile()), *self._tool_uris(segment))
        snapshots = self.snapshot_reader.read_many(tuple(sorted({str(uri) for uri in fixed})))
        directories: list[MemoryDirectory] = []
        for directory in _LISTED_DIRECTORIES:
            if not self.tree.directory_exists(directory):
                continue
            directories.append(directory)
            directories.extend(self.tree.child_directories(directory))
        entries = memory_directories_round_robin(self.tree, directories)
        if uri_filter is not None:
            entries = tuple(entry for entry in entries if uri_filter(entry.uri))
        kept = entries[: self.config.max_listing_entries]
        dropped = entries[self.config.max_listing_entries :]
        return MemoryRelatedContext(
            conversation_id=segment.conversation_id,
            segment_id=segment.segment_id,
            source_segment_digest=segment.digest,
            listing=kept,
            snapshots=snapshots,
            omitted_listing_entries=len(dropped),
            omitted_by_directory=_count_by_directory(dropped),
        )

    def search(
        self,
        keywords: tuple[str, ...],
        directory: MemoryDirectory | None,
        *,
        limit: int,
        document_filter: Callable[[MemoryDocument], bool] | None = None,
    ) -> tuple[MemorySearchHit, ...]:
        """按关键词在卡片字段文字里字面查找（同步读盘，调用方放进线程）。"""

        return memory_content_search(
            self.tree,
            self.recall_lifecycle,
            keywords=keywords,
            directory=directory,
            limit=limit,
            document_filter=document_filter,
        )

    def _tool_uris(self, segment: ConversationSegment) -> tuple[MemoryURI, ...]:
        names: set[str] = set()
        for message in segment.messages:
            if message.role is not ConversationMessageRole.TOOL_CALL:
                continue
            assert message.tool_name is not None
            names.add(message.tool_name)
            if len(names) > self.config.max_tool_uris:
                raise MemoryRetrievalError("conversation segment contains too many distinct tool names")
        try:
            return tuple(sorted((MemoryURI.from_address(MemoryAddress.tool(name)) for name in names), key=str))
        except (TypeError, ValueError) as exc:
            raise MemoryRetrievalError(
                "conversation tool name cannot map exactly to the confirmed memory tree"
            ) from exc


def memory_directory_listing(tree: MemoryTree, directory: MemoryDirectory) -> tuple[MemoryNameEntry, ...]:
    """一个目录里直接的卡片：名字取目录本身（完整），说明取模板概览；最近更新的在前，没有概览的按名字。"""

    return _directory_listing_ranked(tree, directory)[1]


def memory_directories_round_robin(
    tree: MemoryTree, directories: Iterable[MemoryDirectory]
) -> tuple[MemoryNameEntry, ...]:
    """多个目录按最新更新降序、目录名升序排好后跨目录轮询交错，避免单类大目录饿死其他类别。"""

    groups: list[tuple[float, str, tuple[MemoryNameEntry, ...]]] = []
    for directory in dict.fromkeys(directories):
        latest_updated, entries = _directory_listing_ranked(tree, directory)
        if entries:
            groups.append((-latest_updated, str(MemoryURI.from_directory(directory)), entries))
    groups.sort(key=lambda item: (item[0], item[1]))
    ordered: list[MemoryNameEntry] = []
    max_len = max((len(group) for _, _, group in groups), default=0)
    for index in range(max_len):
        for _neg_updated, _dir_uri, group in groups:
            if index < len(group):
                ordered.append(group[index])
    return tuple(ordered)


def _directory_listing_ranked(
    tree: MemoryTree, directory: MemoryDirectory
) -> tuple[float, tuple[MemoryNameEntry, ...]]:
    if not tree.directory_exists(directory):
        return 0.0, ()
    descriptions: dict[str, tuple[str, float]] = {}
    overview = parse_overview_cards(tree, directory, max_bytes=_OVERVIEW_MAX_BYTES)
    if overview is not None:
        descriptions = {card.filename: (card.description, card.updated_at.timestamp()) for card in overview.cards}
    entries = []
    for address in tree.direct_addresses(directory):
        filename = tree.path_for(address).name
        description, updated = descriptions.get(filename, ("", 0.0))
        entries.append((-updated, filename, MemoryNameEntry(MemoryURI.from_address(address), description)))
    entries.sort(key=lambda item: (item[0], item[1]))
    if not entries:
        return 0.0, ()
    return -entries[0][0], tuple(entry for _updated, _filename, entry in entries)


def _count_by_directory(entries: Iterable[MemoryNameEntry]) -> tuple[tuple[str, int], ...]:
    counts: dict[str, int] = {}
    for entry in entries:
        directory = str(entry.uri.parent) if entry.uri.parent is not None else str(MemoryURI.root())
        counts[directory] = counts.get(directory, 0) + 1
    return tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


__all__ = ["MemoryRelatedRetriever", "memory_directories_round_robin", "memory_directory_listing"]
