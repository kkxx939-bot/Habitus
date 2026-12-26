"""检索第 1 步"清单"：从各目录的模板概览读出卡片清单，配上冷热，不调模型。

最冷一档的卡片不混进普通清单，单列一组只给名字；退休的卡片不出现。清单太长或目录概览本身截断时，没列出的
卡片记下来，留给"挑"那一步给的关键词在名字和说明里匹配。每一行的 ``updated_at``、``revision`` 只给系统算冷热，
不给模型看。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime

from habitus.foundation.workspace import ScopePolicy
from habitus.infrastructure.tree.address import PREFIX
from habitus.infrastructure.tree.overview import Overview, OverviewCard
from habitus.memory.lookup import search_l2_cards
from habitus.memory.model import MEMORY_DIRECTORIES, MemoryAddress, MemoryDirectory, MemoryKind, MemoryLevel
from habitus.memory.recall import (
    MemoryRecallCandidate,
    MemoryRecallLifecycle,
    MemoryRecallTarget,
    MemoryTemperature,
)
from habitus.memory.retrieval.records import keyword_hits
from habitus.memory.retrieval.scoping import document_matches_policy, kinds_for_policy
from habitus.memory.schema import MemorySchemaRegistry
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI

_SECTION_TITLES = {
    MemoryKind.PROFILE: "档案",
    MemoryKind.PREFERENCE: "偏好（preferences/）",
    MemoryKind.ENTITY: "人和项目（entities/，按类别分两层）",
    MemoryKind.TOOL: "工具（tools/）",
}


@dataclass(frozen=True)
class CatalogCard:
    """清单里的一张卡片。``path`` 是给模型看、也让模型照抄回来的相对路径。"""

    uri: MemoryURI
    path: str
    name: str
    description: str
    kind: MemoryKind
    target: MemoryRecallTarget
    updated_at: datetime
    hotness: float | None = None
    temperature: MemoryTemperature | None = None
    scope: str | None = None

    def line(self) -> str:
        return f"- {self.path} — {self.description}" if self.description else f"- {self.path}"


@dataclass(frozen=True)
class MemoryCatalog:
    """一次查询的卡片清单。"""

    cards: tuple[CatalogCard, ...]
    cold: tuple[CatalogCard, ...]
    hidden: tuple[CatalogCard, ...] = ()
    overview_omitted: tuple[tuple[MemoryDirectory, int], ...] = ()
    notes: tuple[str, ...] = field(default=())

    def find(self, path: str) -> CatalogCard | None:
        """按模型照抄回来的路径找卡片（普通清单、最冷一组都算）；不在清单里的找不到。"""

        normalized = path.strip().removeprefix(PREFIX).strip("/")
        for card in (*self.cards, *self.cold):
            if card.path == normalized:
                return card
        return None

    @property
    def unlisted_count(self) -> int:
        return len(self.hidden) + sum(count for _directory, count in self.overview_omitted)

    def render(self) -> str:
        if not self.cards and not self.cold:
            return "（没有卡片）"
        blocks: list[str] = []
        for kind in MemoryKind:
            lines = [card.line() for card in self.cards if card.kind is kind]
            if lines:
                blocks.append(f"## {_SECTION_TITLES[kind]}\n" + "\n".join(lines))
        if self.unlisted_count:
            blocks.append(
                f"（还有 {self.unlisted_count} 张卡片没有列出；需要时在 card_keywords 里给词，系统按卡片正文和说明字面查找）"
            )
        if self.cold:
            blocks.append(
                "## 很久没用到的卡片（只给名字；有用时可以挑，每次最多一张）\n"
                + "\n".join(f"- {card.path}" for card in self.cold)
            )
        return "\n\n".join(blocks)


class MemoryCatalogReader:
    """读模板概览、算冷热、按字数上限截出给模型看的清单。"""

    def __init__(
        self,
        tree: MemoryTree,
        schema_registry: MemorySchemaRegistry,
        recall_lifecycle: MemoryRecallLifecycle,
        *,
        max_catalog_chars: int,
        overview_max_bytes: int,
        max_unlisted_scan: int,
    ) -> None:
        self.tree = tree
        self.schema_registry = schema_registry
        self.recall_lifecycle = recall_lifecycle
        self.max_catalog_chars = max_catalog_chars
        self.overview_max_bytes = overview_max_bytes
        self.max_unlisted_scan = max_unlisted_scan

    def read(
        self,
        *,
        kinds: tuple[MemoryKind, ...],
        now: datetime,
        on_recall_failure: Callable[[BaseException], None],
        scope_policy: ScopePolicy | None = None,
        on_verification_failure: Callable[[BaseException], None] | None = None,
    ) -> MemoryCatalog:
        """读全部目录概览。"""

        policy = scope_policy or ScopePolicy.unscoped()
        effective_kinds = kinds_for_policy(kinds, policy)
        if kinds and not effective_kinds:
            return MemoryCatalog((), ())
        cards: list[CatalogCard] = []
        omitted: list[tuple[MemoryDirectory, int]] = []
        notes: list[str] = []
        pending = [MemoryDirectory.root()]
        while pending:
            directory = pending.pop(0)
            if policy.is_scoped and directory.parts == ("tools",) and policy.exclude_tools:
                continue
            if not self.tree.layer_exists(directory, MemoryLevel.OVERVIEW):
                if self.tree.direct_addresses(directory) or self.tree.child_directories(directory):
                    notes.append(f"{directory.label} 还没有概览，这次没有列出它的卡片")
                    if policy.is_scoped and on_verification_failure is not None:
                        on_verification_failure(FileNotFoundError(directory.label))
                continue
            overview = Overview.parse(
                directory.label,
                self.tree.read_layer_bounded(directory, MemoryLevel.OVERVIEW, max_bytes=self.overview_max_bytes),
            )
            for row in overview.cards:
                card = _scoped_catalog_card(self.tree, directory, row, policy, on_verification_failure)
                if card is not None:
                    cards.append(card)
            if overview.omitted_cards:
                omitted.append((directory, overview.omitted_cards))
            # 只往卡片的目录里走：树根下还有事件与空白的目录，它们不归清单（裁定 112），不靠根概览刚好没列出它们
            pending.extend(
                MemoryDirectory((*directory.parts, child.name))
                for child in overview.children
                if directory.parts or child.name in MEMORY_DIRECTORIES
            )
        if effective_kinds:
            cards = [card for card in cards if card.kind in effective_kinds]
            omitted = [
                (directory, count) for directory, count in omitted if _directory_kind(directory) in effective_kinds
            ]
        normal, cold = self._temperatures(tuple(cards), now=now, on_failure=on_recall_failure)
        shown, shown_cold, hidden = self._fit(normal, cold)
        return MemoryCatalog(tuple(shown), tuple(shown_cold), tuple(hidden), tuple(omitted), tuple(notes))

    def match_unlisted(
        self,
        catalog: MemoryCatalog,
        keywords: tuple[str, ...],
        limit: int,
        *,
        now: datetime,
        scope_policy: ScopePolicy | None = None,
        on_recall_failure: Callable[[BaseException], None] | None = None,
    ) -> tuple[CatalogCard, ...]:
        """没列出的卡片里，命中关键词的（命中词多的在前）；概览本身截掉的要读文件（同时搜完整正文），读的张数有上限。
        读出来的卡片照样算冷热：退休的剔掉，最冷的带上温度，由调用方算进"每次最多一张"。"""

        policy = scope_policy or ScopePolicy.unscoped()
        scanned, scanned_bodies = _scan_omitted_cards(
            self.tree, self.schema_registry, catalog, max_scan=self.max_unlisted_scan, policy=policy
        )
        normal, cold = self._temperatures(
            tuple(scanned), now=now, on_failure=on_recall_failure or (lambda _error: None)
        )
        candidates = (*catalog.hidden, *normal, *cold)
        scored = [
            (
                keyword_hits(
                    f"{card.name}\n{card.description}\n{scanned_bodies[card.uri]}"
                    if card.uri in scanned_bodies
                    else f"{card.name}\n{card.description}",
                    keywords,
                ),
                card,
            )
            for card in candidates
        ]
        matched = sorted((item for item in scored if item[0]), key=lambda item: (-item[0], item[1].path))
        return tuple(card for _hits, card in matched[:limit])

    def match_cards(
        self,
        catalog: MemoryCatalog,
        keywords: tuple[str, ...],
        limit: int,
        *,
        kinds: tuple[MemoryKind, ...] = (),
        exclude: frozenset[MemoryURI] = frozenset(),
        now: datetime,
        scope_policy: ScopePolicy | None = None,
        on_recall_failure: Callable[[BaseException], None] | None = None,
    ) -> tuple[CatalogCard, ...]:
        """复用共享 L2 字面查找在所有未退休卡片字段与正文里搜词；支持 ``max_unlisted_scan=0`` 内存兜底，
        且优先保留活跃卡片避免多张 COLD_2 挤掉热门命中。"""

        if not keywords or limit <= 0:
            return ()
        policy = scope_policy or ScopePolicy.unscoped()
        effective_kinds = kinds_for_policy(kinds, policy)
        if kinds and not effective_kinds:
            return ()
        doc_filter = (
            None
            if (not policy.is_scoped and policy.include_profile)
            else (lambda doc: document_matches_policy(doc, policy))
        )
        known = {card.uri: card for card in (*catalog.cards, *catalog.cold, *catalog.hidden)}
        hits = (
            search_l2_cards(
                self.tree,
                self.recall_lifecycle,
                keywords=keywords,
                kinds=effective_kinds,
                limit=limit + len(exclude) + 8,
                max_scan=self.max_unlisted_scan,
                now=now,
                document_filter=doc_filter,
                on_recall_error=on_recall_failure,
            )
            if self.max_unlisted_scan > 0
            else ()
        )
        unseen_cards, ordered_uris = _collect_unseen_hits(hits, known, exclude, self.schema_registry)
        if unseen_cards:
            normal, cold = self._temperatures(
                tuple(unseen_cards), now=now, on_failure=on_recall_failure or (lambda _error: None)
            )
            known.update({card.uri: card for card in (*normal, *cold)})
        disk_cards = [known[uri] for uri in ordered_uris if uri in known]
        seen_uris = {card.uri for card in disk_cards} | set(exclude)
        mem_cards = _match_catalog_in_memory(catalog, keywords, kinds=effective_kinds, exclude=seen_uris, policy=policy)
        return _prioritize_non_cold((*disk_cards, *mem_cards), limit=limit)

    def _card(self, directory: MemoryDirectory, row: OverviewCard) -> CatalogCard:
        address = _address(directory, row.name)
        uri = MemoryURI.from_address(address)
        return CatalogCard(
            uri=uri,
            path=uri.full_path,
            name=row.name,
            description=row.description,
            kind=address.kind,
            target=MemoryRecallTarget(uri, row.revision, row.created_at),
            updated_at=row.updated_at,
        )

    def _temperatures(
        self,
        cards: tuple[CatalogCard, ...],
        *,
        now: datetime,
        on_failure: Callable[[BaseException], None],
    ) -> tuple[tuple[CatalogCard, ...], tuple[CatalogCard, ...]]:
        """按热度从高到低；退休的剔掉，最冷一档单列。冷热读不出时不分档，照清单顺序给。"""

        if not cards:
            return (), ()
        batch = self.recall_lifecycle.config.max_batch_size
        by_uri = {card.uri: card for card in cards}
        try:
            rankings = [
                ranking
                for start in range(0, len(cards), batch)
                for ranking in self.recall_lifecycle.rank(
                    tuple(
                        MemoryRecallCandidate(card.target, card.kind, card.updated_at)
                        for card in cards[start : start + batch]
                    ),
                    now=now,
                )
            ]
        except Exception as exc:
            on_failure(exc)
            return cards, ()
        rankings.sort(key=lambda item: (-(item.hotness or 0.0), str(item.candidate.uri)))
        normal: list[CatalogCard] = []
        cold: list[CatalogCard] = []
        for ranking in rankings:
            if ranking.state.retired_at is not None:
                continue
            card = by_uri[ranking.candidate.uri]
            ranked = replace(card, hotness=ranking.hotness, temperature=ranking.temperature)
            (cold if ranking.temperature is MemoryTemperature.COLD_2 else normal).append(ranked)
        return tuple(normal), tuple(cold)

    def _fit(
        self,
        normal: tuple[CatalogCard, ...],
        cold: tuple[CatalogCard, ...],
    ) -> tuple[list[CatalogCard], list[CatalogCard], list[CatalogCard]]:
        """按热度从高到低放进清单，直到字数上限，普通卡片先放、最冷的后放；放不下的记作没列出。"""

        used = 400
        shown: list[CatalogCard] = []
        shown_cold: list[CatalogCard] = []
        hidden: list[CatalogCard] = []
        for card in cold:
            normal_cost = sum(len(item.line()) + 1 for item in normal)
            cost = len(card.path) + 3
            if used + normal_cost + cost > self.max_catalog_chars:
                hidden.append(card)
                continue
            shown_cold.append(card)
            used += cost
        for card in normal:
            cost = len(card.line()) + 1
            if used + cost > self.max_catalog_chars:
                hidden.append(card)
                continue
            shown.append(card)
            used += cost
        order = {card.uri: index for index, card in enumerate(normal)}
        shown.sort(key=lambda card: (card.path.rsplit("/", 1)[0], order[card.uri]))
        return shown, shown_cold, hidden


def _scoped_catalog_card(
    tree: MemoryTree,
    directory: MemoryDirectory,
    row: OverviewCard,
    policy: ScopePolicy,
    on_verification_failure: Callable[[BaseException], None] | None,
) -> CatalogCard | None:
    address = _address(directory, row.name)
    scope = row.scope
    if policy.is_scoped:
        if address.kind is MemoryKind.TOOL and policy.exclude_tools:
            return None
        if address.kind is MemoryKind.PROFILE and not policy.include_profile:
            return None
        if address.kind in {MemoryKind.PREFERENCE, MemoryKind.ENTITY}:
            if scope is None:
                try:
                    doc = tree.read(address)
                except Exception as exc:
                    if on_verification_failure is not None:
                        on_verification_failure(exc)
                    return None
                raw_scope = doc.fields.get("scope")
                scope = raw_scope if type(raw_scope) is str else None
            if not policy.allows_card(address.kind.value, scope):
                return None
    uri = MemoryURI.from_address(address)
    return CatalogCard(
        uri=uri,
        path=uri.full_path,
        name=row.name,
        description=row.description,
        kind=address.kind,
        target=MemoryRecallTarget(uri, row.revision, row.created_at),
        updated_at=row.updated_at,
        scope=scope,
    )


def _scan_omitted_cards(
    tree: MemoryTree,
    schema_registry: MemorySchemaRegistry,
    catalog: MemoryCatalog,
    *,
    max_scan: int,
    policy: ScopePolicy,
) -> tuple[list[CatalogCard], dict[MemoryURI, str]]:
    scanned: list[CatalogCard] = []
    scanned_bodies: dict[MemoryURI, str] = {}
    listed = {card.uri for card in (*catalog.cards, *catalog.cold, *catalog.hidden)}
    budget = max_scan
    for directory, _count in catalog.overview_omitted:
        for address in tree.direct_addresses(directory):
            uri = MemoryURI.from_address(address)
            if uri in listed or budget <= 0:
                continue
            budget -= 1
            document = tree.read(address)
            if policy.is_scoped and not document_matches_policy(document, policy):
                continue
            raw_scope = document.fields.get("scope")
            scanned_bodies[uri] = document.markdown_body
            scanned.append(
                CatalogCard(
                    uri=uri,
                    path=uri.full_path,
                    name=tree.path_for(address).name.removesuffix(".md"),
                    description=schema_registry.get(document.kind).overview_line(document.fields),
                    kind=document.kind,
                    target=MemoryRecallTarget(uri, document.metadata.revision, document.metadata.created_at),
                    updated_at=document.metadata.updated_at,
                    scope=raw_scope if type(raw_scope) is str else None,
                )
            )
    return scanned, scanned_bodies


def _collect_unseen_hits(
    hits,
    known: dict[MemoryURI, CatalogCard],
    exclude: frozenset[MemoryURI],
    schema_registry: MemorySchemaRegistry,
) -> tuple[list[CatalogCard], list[MemoryURI]]:
    unseen_cards: list[CatalogCard] = []
    ordered_uris: list[MemoryURI] = []
    for hit in hits:
        if hit.uri in exclude:
            continue
        ordered_uris.append(hit.uri)
        if hit.uri not in known:
            doc = hit.document
            raw_scope = doc.fields.get("scope")
            unseen_cards.append(
                CatalogCard(
                    uri=hit.uri,
                    path=hit.uri.full_path,
                    name=hit.name,
                    description=schema_registry.get(doc.kind).overview_line(doc.fields),
                    kind=doc.kind,
                    target=MemoryRecallTarget(hit.uri, doc.metadata.revision, doc.metadata.created_at),
                    updated_at=doc.metadata.updated_at,
                    scope=raw_scope if type(raw_scope) is str else None,
                )
            )
    return unseen_cards, ordered_uris


def _match_catalog_in_memory(
    catalog: MemoryCatalog,
    keywords: tuple[str, ...],
    *,
    kinds: tuple[MemoryKind, ...],
    exclude: set[MemoryURI],
    policy: ScopePolicy | None = None,
) -> tuple[CatalogCard, ...]:
    kind_filter = frozenset(kinds)
    scoped = policy if policy is not None and policy.is_scoped else None
    candidates = [
        card
        for card in (*catalog.cards, *catalog.hidden, *catalog.cold)
        if card.uri not in exclude
        and (not kind_filter or card.kind in kind_filter)
        and (scoped is None or scoped.allows_card(card.kind.value, card.scope))
    ]
    scored = [(keyword_hits(f"{card.name}\n{card.description}", keywords), card) for card in candidates]
    matched = sorted(
        (item for item in scored if item[0]), key=lambda item: (-item[0], -item[1].updated_at.timestamp(), item[1].path)
    )
    return tuple(card for _hits, card in matched)


def _prioritize_non_cold(cards: tuple[CatalogCard, ...], *, limit: int) -> tuple[CatalogCard, ...]:
    """优先保留活跃/温卡片，不让多张 COLD_2 挤掉热门命中，并严格遵守 ``limit`` 上限。"""

    non_cold = [card for card in cards if card.temperature is not MemoryTemperature.COLD_2]
    cold = [card for card in cards if card.temperature is MemoryTemperature.COLD_2]
    return tuple((*non_cold, *cold))[:limit]


def _address(directory: MemoryDirectory, name: str) -> MemoryAddress:
    parts = directory.parts
    if not parts:
        return MemoryAddress.profile()
    if parts == ("preferences",):
        return MemoryAddress.preference(name)
    if parts == ("tools",):
        return MemoryAddress.tool(name)
    if parts[0] == "entities" and len(parts) == 2:
        return MemoryAddress.entity(parts[1], name)
    raise ValueError(f"memory overview of {directory.label} lists a card where no card can live")


def _directory_kind(directory: MemoryDirectory) -> MemoryKind:
    parts = directory.parts
    if not parts:
        return MemoryKind.PROFILE
    return {"preferences": MemoryKind.PREFERENCE, "tools": MemoryKind.TOOL}.get(parts[0], MemoryKind.ENTITY)


__all__ = ["CatalogCard", "MemoryCatalog", "MemoryCatalogReader"]
