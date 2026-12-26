"""受控 ReAct 使用的完整旧记忆上下文和只读动作执行器。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from habitus.foundation.integrity import canonical_json
from habitus.infrastructure.editor.snapshot import SnapshotBatch, VersionedSnapshot
from habitus.memory.document import MemoryDocument, MemoryStoredLink
from habitus.memory.editor.extraction.config import MemoryExtractionConfig
from habitus.memory.editor.extraction.model import (
    MemoryExtractionCapacityError,
    MemoryExtractionError,
    MemoryRetrievalAction,
    MemoryRetrievalDecision,
    MemoryRetrievalObservation,
)
from habitus.memory.editor.page_id import EXISTING_PAGE_ID_MAX, MemoryPageIdMap
from habitus.memory.editor.retrieval import (
    MemoryNameEntry,
    MemoryRelatedContext,
    MemorySearchHit,
    memory_content_search,
    memory_directory_listing,
)
from habitus.memory.editor.retrieval.retriever import memory_directories_round_robin
from habitus.memory.model import MemoryDirectory
from habitus.memory.snapshot import MemorySnapshotBatch, MemorySnapshotReader
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI, MemoryURINodeType
from habitus.model_client import estimate_text_tokens, estimate_utf8_bytes_tokens

_LISTABLE_ROOTS = ("preferences", "entities", "tools")
MemorySearcher = Callable[[tuple[str, ...], MemoryDirectory | None, int], tuple[MemorySearchHit, ...]]


_LOGGER = logging.getLogger(__name__)


class MemoryExtractionContext:
    """累计完整快照；每轮只允许列一个目录、按词搜一次卡片内容，或读若干个已经暴露过的地址。"""

    def __init__(
        self,
        initial: MemoryRelatedContext,
        *,
        snapshot_reader: MemorySnapshotReader,
        config: MemoryExtractionConfig,
        searcher: MemorySearcher | None = None,
        document_filter: Callable[[MemoryDocument], bool] | None = None,
        uri_filter: Callable[[MemoryURI], bool] | None = None,
    ) -> None:
        if config.max_old_memory_items > snapshot_reader.config.max_items:
            raise ValueError("extraction item limit cannot exceed the snapshot reader item limit")
        if config.max_old_memory_bytes > snapshot_reader.config.max_total_bytes:
            raise ValueError("extraction byte limit cannot exceed the snapshot reader total-byte limit")

        self.initial = initial
        self.snapshot_reader = snapshot_reader
        self.config = config
        self.document_filter = document_filter
        self.uri_filter = uri_filter
        self._snapshots: dict[str, VersionedSnapshot[MemoryDocument]] = {}
        self._total_bytes = 0
        self._total_tokens = 0
        self._page_ids = MemoryPageIdMap()
        self._allowed_read_uris: set[str] = set()
        self._listed: dict[str, tuple[MemoryNameEntry, ...]] = {}
        self._listed_results: dict[str, tuple[str, ...]] = {}
        self._searched: dict[str, tuple[MemorySearchHit, ...]] = {}
        self._searcher = searcher or _tree_searcher(snapshot_reader)
        self._relation_neighbor_uris: set[str] = set()
        self._expanded_relation_seeds: set[str] = set()
        self._relationship_expectations: dict[str, list[tuple[str, MemoryStoredLink, bool]]] = {}

        self.ingest(initial.snapshots)
        self._allowed_read_uris.update(self._snapshots)
        self.shown_listing, self.omitted_listing, self.omitted_by_directory = _fit_listing(
            initial, config.max_listing_tokens
        )
        self._allowed_read_uris.update(str(entry.uri) for entry in self.shown_listing)
        self._expand_relation_seeds(
            tuple(snapshot.identity for snapshot in initial.snapshots.snapshots if snapshot.exists)
        )

    @property
    def snapshots(self) -> MemorySnapshotBatch:
        """返回当前解析周期已经完整读取的稳定快照批次。"""

        values = tuple(self._snapshots[identity] for identity in sorted(self._snapshots))
        return SnapshotBatch(snapshots=values, total_bytes=sum(item.size_bytes for item in values))

    @property
    def page_ids(self) -> MemoryPageIdMap:
        """返回当前稳定的旧节点临时编号副本。"""

        return self._page_ids.copy()

    @property
    def allowed_read_uris(self) -> tuple[str, ...]:
        """返回模型可以请求读取的已发现 L2 URI。"""

        return tuple(sorted(self._allowed_read_uris))

    async def execute(
        self,
        decision: MemoryRetrievalDecision,
        *,
        iteration: int,
    ) -> MemoryRetrievalObservation:
        """执行 Grader 选择的一个只读动作。"""

        if decision.action is MemoryRetrievalAction.FINISH:
            raise ValueError("finish does not execute a retrieval action")
        if decision.action is MemoryRetrievalAction.LIST:
            assert decision.directory is not None
            observation = await asyncio.to_thread(self._list, decision.directory, iteration=iteration)
        elif decision.action is MemoryRetrievalAction.SEARCH:
            observation = await asyncio.to_thread(self._search, decision, iteration=iteration)
        else:
            observation = self._read(decision.uris[: self.config.max_reads_per_action], iteration=iteration)
        if len(canonical_json(observation.to_dict())) > self.config.max_observation_chars:
            raise MemoryExtractionError("retrieval observation exceeds its configured limit")
        return observation

    @property
    def listed_directories(self) -> dict[str, tuple[MemoryNameEntry, ...]]:
        return dict(self._listed)  # 列过的目录内容（地址与说明），给下一轮的模型看

    @property
    def searched(self) -> dict[str, tuple[MemorySearchHit, ...]]:
        return dict(self._searched)  # 搜过的词与命中的卡片（地址、名字、片段），给下一轮的模型看

    def _search(self, decision: MemoryRetrievalDecision, *, iteration: int) -> MemoryRetrievalObservation:
        directory = None if decision.directory is None else _directory(decision.directory, "memory_search")
        inputs = (*(() if directory is None else (str(MemoryURI.from_directory(directory)),)), *decision.keywords)
        key = " ".join(inputs)
        hits = self._searched.get(key)
        cached = hits is not None
        if hits is None:
            hits = self._searcher(decision.keywords, directory, self.config.max_search_results)
            self._searched[key] = hits
            self._allowed_read_uris.update(str(hit.uri) for hit in hits)
        return _seen(iteration, MemoryRetrievalAction.SEARCH, inputs, tuple(str(hit.uri) for hit in hits), cached)

    def _list(self, directory: str, *, iteration: int) -> MemoryRetrievalObservation:
        target = _directory(directory, "memory_list")
        identity = str(MemoryURI.from_directory(target))
        if identity in self._listed:
            return _seen(iteration, MemoryRetrievalAction.LIST, (identity,), self._listed_results[identity], True)
        entries, results = _list_directory(
            self.snapshot_reader.tree,
            target,
            identity,
            iteration,
            self.config.max_observation_chars,
            uri_filter=self.uri_filter,
        )
        self._listed[identity] = entries
        self._listed_results[identity] = results
        self._allowed_read_uris.update(str(entry.uri) for entry in entries)
        return _seen(iteration, MemoryRetrievalAction.LIST, (identity,), results)

    def _read(self, uris: tuple[str, ...], *, iteration: int) -> MemoryRetrievalObservation:
        identities: list[str] = []
        for uri in uris:
            try:
                parsed = MemoryURI.parse(uri)
                parsed.to_address()
            except (TypeError, ValueError) as exc:
                raise MemoryExtractionError("memory_read requires valid L2 memory URIs") from exc
            identity = str(parsed)
            if identity not in self._allowed_read_uris:
                raise MemoryExtractionError(
                    "memory_read URI was not exposed by the name listing, a directory listing, a content search, "
                    "or one-hop relations"
                )
            identities.append(identity)
        unread = tuple(identity for identity in dict.fromkeys(identities) if identity not in self._snapshots)
        if not unread:
            return _seen(iteration, MemoryRetrievalAction.READ, tuple(identities), tuple(identities), True)
        batch, _ = _filter_visible_batch(self.snapshot_reader.read_many(unread), self.document_filter)
        added = self.ingest(batch)
        for identity in unread:
            _validate_relationship_neighbor(self._snapshots, self._relationship_expectations, identity)
        relation_uris = self._expand_relation_seeds(
            tuple(identity for identity in unread if identity in self._snapshots)
        )
        return MemoryRetrievalObservation(
            iteration=iteration,
            action=MemoryRetrievalAction.READ,
            inputs=tuple(identities),
            result_uris=tuple(identities),
            added_uris=added,
            relation_expanded_uris=relation_uris,
        )

    def _expand_relation_seeds(self, seed_uris: tuple[str, ...]) -> tuple[str, ...]:
        selected_neighbors = _select_relation_neighbors(
            seed_uris,
            snapshots=self._snapshots,
            expanded_seeds=self._expanded_relation_seeds,
            relation_neighbors=self._relation_neighbor_uris,
            allowed_read_uris=self._allowed_read_uris,
            expectations=self._relationship_expectations,
            config=self.config,
            uri_filter=self.uri_filter,
        )
        unread = tuple(sorted(uri for uri in selected_neighbors if uri not in self._snapshots))
        if unread:
            batch, hidden = _filter_visible_batch(self.snapshot_reader.read_many(unread), self.document_filter)
            selected_neighbors -= hidden
            self._allowed_read_uris -= hidden
            self._relation_neighbor_uris -= hidden
            if batch.snapshots:
                self.ingest(batch)
        for neighbor_uri in sorted(selected_neighbors):
            _validate_relationship_neighbor(self._snapshots, self._relationship_expectations, neighbor_uri)
        return tuple(sorted(selected_neighbors))

    def ingest(self, batch: MemorySnapshotBatch) -> tuple[str, ...]:
        pending: list[VersionedSnapshot[MemoryDocument]] = []
        for snapshot in batch.snapshots:
            current = self._snapshots.get(snapshot.identity)
            if current is not None:
                if current != snapshot:
                    raise MemoryExtractionError(f"old memory changed during extraction: {snapshot.identity}")
                continue
            if snapshot.exists:
                if snapshot.value is None:
                    raise MemoryExtractionError("old-memory snapshot contains an invalid document")
                expected = str(MemoryURI.from_address(snapshot.value.address))
                if expected != snapshot.identity:
                    raise MemoryExtractionError("old-memory snapshot identity does not match its document")
            pending.append(snapshot)

        item_count = len(self._snapshots) + len(pending)
        byte_count = self._total_bytes + sum(snapshot.size_bytes for snapshot in pending)
        found_count = sum(snapshot.exists for snapshot in self._snapshots.values()) + sum(
            snapshot.exists for snapshot in pending
        )
        if item_count > self.config.max_old_memory_items:
            raise MemoryExtractionCapacityError("old-memory context exceeds its item limit")
        if byte_count > self.config.max_old_memory_bytes:
            raise MemoryExtractionCapacityError("old-memory context exceeds its byte limit")
        token_count = self._total_tokens + sum(estimate_utf8_bytes_tokens(snapshot.size_bytes) for snapshot in pending)
        if token_count > self.config.max_old_memory_tokens:
            raise MemoryExtractionCapacityError("old-memory context exceeds its token limit")
        if found_count > EXISTING_PAGE_ID_MAX:
            raise MemoryExtractionCapacityError("old-memory context exhausts the existing page_id range")

        for snapshot in pending:
            self._snapshots[snapshot.identity] = snapshot
            self._total_bytes += snapshot.size_bytes
            self._total_tokens += estimate_utf8_bytes_tokens(snapshot.size_bytes)
            self._allowed_read_uris.add(snapshot.identity)
            if snapshot.exists:
                self._page_ids.register_existing(snapshot.identity)
        return tuple(snapshot.identity for snapshot in pending)


def _filter_visible_batch(
    batch: MemorySnapshotBatch,
    document_filter: Callable[[MemoryDocument], bool] | None,
) -> tuple[MemorySnapshotBatch, set[str]]:
    if document_filter is None:
        return batch, set()
    kept = tuple(
        snap for snap in batch.snapshots if not snap.exists or (snap.value is not None and document_filter(snap.value))
    )
    hidden = {snap.identity for snap in batch.snapshots} - {snap.identity for snap in kept}
    return SnapshotBatch(snapshots=kept, total_bytes=sum(item.size_bytes for item in kept)), hidden


def _select_relation_neighbors(
    seed_uris: tuple[str, ...],
    *,
    snapshots: dict[str, VersionedSnapshot[MemoryDocument]],
    expanded_seeds: set[str],
    relation_neighbors: set[str],
    allowed_read_uris: set[str],
    expectations: dict[str, list[tuple[str, MemoryStoredLink, bool]]],
    config: MemoryExtractionConfig,
    uri_filter: Callable[[MemoryURI], bool] | None = None,
) -> set[str]:
    selected_neighbors: set[str] = set()
    unread_selected: set[str] = set()
    remaining_item_slots = config.max_old_memory_items - len(snapshots)
    for seed_uri in sorted(set(seed_uris)):
        if seed_uri in expanded_seeds:
            continue
        expanded_seeds.add(seed_uri)
        snapshot = snapshots.get(seed_uri)
        if snapshot is None or not snapshot.exists:
            continue
        assert isinstance(snapshot.value, MemoryDocument)
        grouped: dict[str, list[tuple[MemoryStoredLink, bool]]] = {}
        for link in snapshot.value.links:
            if uri_filter is None or uri_filter(link.to_uri):
                grouped.setdefault(str(link.to_uri), []).append((link, True))
        for backlink in snapshot.value.backlinks:
            if uri_filter is None or uri_filter(backlink.from_uri):
                grouped.setdefault(str(backlink.from_uri), []).append((backlink, False))

        selected_for_seed = 0
        for neighbor_uri in sorted(grouped):
            if selected_for_seed >= config.max_relation_neighbors_per_seed:
                break
            if (
                neighbor_uri not in relation_neighbors
                and len(relation_neighbors) >= config.max_relation_neighbors_total
            ):
                continue
            if (
                neighbor_uri not in snapshots
                and neighbor_uri not in unread_selected
                and len(unread_selected) >= remaining_item_slots
            ):
                continue
            selected_for_seed += 1
            selected_neighbors.add(neighbor_uri)
            if neighbor_uri not in snapshots:
                unread_selected.add(neighbor_uri)
            relation_neighbors.add(neighbor_uri)
            allowed_read_uris.add(neighbor_uri)
            target_expectations = expectations.setdefault(neighbor_uri, [])
            for link, expect_backlink in grouped[neighbor_uri]:
                expectation = (seed_uri, link, expect_backlink)
                if expectation not in target_expectations:
                    target_expectations.append(expectation)
    return selected_neighbors


def _seen(
    iteration: int,
    action: MemoryRetrievalAction,
    inputs: tuple[str, ...],
    results: tuple[str, ...],
    cached: bool = False,
) -> MemoryRetrievalObservation:
    """没有新读进快照的一次动作结果（列目录、搜内容、读已读过的地址）。"""

    return MemoryRetrievalObservation(
        iteration=iteration,
        action=action,
        inputs=inputs,
        result_uris=results,
        added_uris=(),
        relation_expanded_uris=(),
        cached=cached,
    )


def _tree_searcher(reader: MemorySnapshotReader) -> MemorySearcher:
    """没有注入搜索时直接在记忆树上搜（不剔退休卡片，只给单测与不接冷热的场合用）。"""

    def search(keywords: tuple[str, ...], directory: MemoryDirectory | None, limit: int) -> tuple[MemorySearchHit, ...]:
        return memory_content_search(reader.tree, None, keywords=keywords, directory=directory, limit=limit)

    return search


def _directory(value: str, action: str) -> MemoryDirectory:
    """列目录、搜内容时给的目录：必须是 preferences、entities、tools 或它们下面的目录。"""

    try:
        parsed = MemoryURI.parse(value)
    except (TypeError, ValueError) as exc:
        raise MemoryExtractionError(f"{action} requires a valid habitus:// directory URI") from exc
    if parsed.node_type is not MemoryURINodeType.DIRECTORY:
        raise MemoryExtractionError(f"{action} requires a directory URI")
    target = parsed.to_directory()
    if not target.parts or target.parts[0] not in _LISTABLE_ROOTS:
        raise MemoryExtractionError(f"{action} only lists or searches preferences, entities or tools")
    return target


def _validate_relationship_neighbor(
    snapshots: dict[str, VersionedSnapshot[MemoryDocument]],
    expectations: dict[str, list[tuple[str, MemoryStoredLink, bool]]],
    identity: str,
) -> None:
    """关联指向不存在的文件、或另一边没有记这条关联：不算错，记一条日志跳过（裁定 111，两边分开写）。"""

    snapshot = snapshots.get(identity)
    document = None if snapshot is None else snapshot.value
    for seed_uri, link, expect_backlink in expectations.get(identity, []):
        if document is None or link not in (document.backlinks if expect_backlink else document.links):
            _LOGGER.warning("one-hop relation between %s and %s is missing or one-sided, skipped", seed_uri, identity)


def _list_directory(
    tree: MemoryTree,
    target: MemoryDirectory,
    identity: str,
    iteration: int,
    max_observation_chars: int,
    *,
    uri_filter: Callable[[MemoryURI], bool] | None = None,
) -> tuple[tuple[MemoryNameEntry, ...], tuple[str, ...]]:
    entries = memory_directory_listing(tree, target)
    if uri_filter is not None:
        entries = tuple(entry for entry in entries if uri_filter(entry.uri))
    children = tree.child_directories(target) if tree.directory_exists(target) else ()
    child_uris = tuple(str(MemoryURI.from_directory(child)) for child in children)
    if not entries and children:
        candidates = memory_directories_round_robin(tree, children)
        if uri_filter is not None:
            candidates = tuple(entry for entry in candidates if uri_filter(entry.uri))
        entries = _fit_child_listing(identity, iteration, child_uris, candidates, max_observation_chars)
    results = (*(str(entry.uri) for entry in entries), *child_uris)
    return entries, results


def _fit_child_listing(
    identity: str,
    iteration: int,
    child_uris: tuple[str, ...],
    candidates: tuple[MemoryNameEntry, ...],
    max_observation_chars: int,
) -> tuple[MemoryNameEntry, ...]:
    """父目录只有子目录时按观测字符上限有界展开子目录卡片，避免大树撑爆观测上限。"""

    base_obs = _seen(iteration, MemoryRetrievalAction.LIST, (identity,), child_uris)
    used = len(canonical_json(base_obs.to_dict()))
    if used >= max_observation_chars:
        return ()
    kept: list[MemoryNameEntry] = []
    for entry in candidates:
        extra = len(canonical_json(str(entry.uri))) + (1 if child_uris or kept else 0)
        if used + extra > max_observation_chars:
            break
        used += extra
        kept.append(entry)
    return tuple(kept)


def _fit_listing(
    initial: MemoryRelatedContext, max_tokens: int
) -> tuple[tuple[MemoryNameEntry, ...], int, tuple[tuple[str, int], ...]]:
    """名字清单在 ``max_listing_tokens`` 之内放得下的前缀、没给模型看到的张数，以及按目录聚合的省略明细。

    只有给模型看到的名字算暴露过；按输入预算截掉的那部分要先列目录才能读。
    """

    entries, used = initial.listing, 0
    cutoff = len(entries)
    for index, entry in enumerate(entries):
        used += estimate_text_tokens(entry.line()) + 1
        if used > max_tokens:
            cutoff = index
            break
    shown = entries[:cutoff]
    truncated = entries[cutoff:]
    counts: dict[str, int] = dict(initial.omitted_by_directory)
    for entry in truncated:
        directory = str(entry.uri.parent) if entry.uri.parent is not None else str(MemoryURI.root())
        counts[directory] = counts.get(directory, 0) + 1
    omitted_by_directory = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    return shown, len(truncated) + initial.omitted_listing_entries, omitted_by_directory


__all__ = ["MemoryExtractionContext"]
