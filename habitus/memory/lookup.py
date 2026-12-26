"""提取侧与召回侧共用的 L2 卡片只读查询原语。

统一收口：
- 退休卡片过滤（批量与单卡两种入口，冷热库异常时不误删）；
- 目录 L1 模板概览安全解析；
- L2 卡片字面关键词搜索（支持目录/类型限定与有界扫描，命中词数优先、最近更新次之）；
- 一跳双向关联一致性校验；
- COLD_2 卡片透明展开包装。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from habitus.infrastructure.tree.overview import Overview
from habitus.memory.document import MemoryDocument, MemoryStoredLink
from habitus.memory.model import MemoryAddress, MemoryDirectory, MemoryKind, MemoryLevel
from habitus.memory.recall import MemoryRecallCandidate, MemoryRecallLifecycle, MemoryRecallTarget
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI

_LOGGER = logging.getLogger(__name__)
_SEARCH_ROOTS = (MemoryDirectory(("preferences",)), MemoryDirectory(("entities",)), MemoryDirectory(("tools",)))
_SNIPPET_BEFORE = 40
_SNIPPET_AFTER = 80


@dataclass(frozen=True)
class L2CardHit:
    """字面关键词搜索命中的一张 L2 卡片及其命中片段与完整文档。"""

    uri: MemoryURI
    name: str
    snippet: str
    document: MemoryDocument


def parse_overview_cards(tree: MemoryTree, directory: MemoryDirectory, *, max_bytes: int) -> Overview | None:
    """安全解析一个目录的 L1 模板概览；不存在或格式损坏时返回 ``None``。"""

    if not tree.layer_exists(directory, MemoryLevel.OVERVIEW):
        return None
    try:
        return Overview.parse(
            directory.label, tree.read_layer_bounded(directory, MemoryLevel.OVERVIEW, max_bytes=max_bytes)
        )
    except ValueError:
        return None


def retired_uris(
    recall_lifecycle: MemoryRecallLifecycle | None,
    documents: tuple[MemoryDocument, ...],
    *,
    now: datetime | None = None,
    on_error: Callable[[BaseException], None] | None = None,
) -> frozenset[str]:
    """返回 ``documents`` 中已退休的卡片 URI 集合；冷热库未开启或读失败时不剔除。"""

    if recall_lifecycle is None or not recall_lifecycle.config.enabled or not documents:
        return frozenset()
    candidates = tuple(
        MemoryRecallCandidate(
            MemoryRecallTarget(
                MemoryURI.from_address(document.address), document.metadata.revision, document.metadata.created_at
            ),
            document.kind,
            document.metadata.updated_at,
        )
        for document in documents
    )
    batch = recall_lifecycle.config.max_batch_size
    current = datetime.now(UTC) if now is None else now
    try:
        rankings = [
            ranking
            for start in range(0, len(candidates), batch)
            for ranking in recall_lifecycle.rank(candidates[start : start + batch], now=current)
        ]
    except Exception as exc:
        if on_error is not None:
            on_error(exc)
        return frozenset()
    return frozenset(str(ranking.candidate.uri) for ranking in rankings if ranking.state.retired_at is not None)


def is_document_retired(
    recall_lifecycle: MemoryRecallLifecycle | None,
    uri: MemoryURI,
    document: MemoryDocument,
    *,
    on_error: Callable[[BaseException], None] | None = None,
) -> bool:
    """单张卡片精确校验是否处于已退休状态（匹配 revision 与 created_at 围栏）。"""

    if recall_lifecycle is None or not recall_lifecycle.config.enabled:
        return False
    try:
        states = recall_lifecycle.store.read_many((uri,))
    except Exception as exc:
        if on_error is not None:
            on_error(exc)
        else:
            _LOGGER.warning("failed to read recall lifecycle state for %s (%s), allowing", uri, type(exc).__name__)
        return False
    return any(
        state.uri == uri
        and state.document_revision == document.metadata.revision
        and state.document_created_at == document.metadata.created_at
        and state.retired_at is not None
        for state in states
    )


def search_l2_cards(
    tree: MemoryTree,
    recall_lifecycle: MemoryRecallLifecycle | None,
    *,
    keywords: tuple[str, ...],
    directory: MemoryDirectory | None = None,
    kinds: tuple[MemoryKind, ...] = (),
    limit: int,
    max_scan: int | None = None,
    now: datetime | None = None,
    document_filter: Callable[[MemoryDocument], bool] | None = None,
    on_recall_error: Callable[[BaseException], None] | None = None,
) -> tuple[L2CardHit, ...]:
    """在 L2 卡片字段文字与正文里做大小写无关的字面查找。

    命中检索词个数多的在前，同数时最近更新的在前；退休卡片不返回；``max_scan`` 限制最多读盘卡片数。
    """

    folded = tuple(keyword.casefold() for keyword in keywords if keyword)
    if not folded or limit <= 0:
        return ()
    kind_filter = frozenset(kinds)
    scored: list[tuple[int, datetime, MemoryDocument, str]] = []
    scanned = 0
    for address in _iter_addresses(tree, directory, kind_filter):
        if max_scan is not None and scanned >= max_scan:
            break
        scanned += 1
        document = tree.read(address)
        if document_filter is not None and not document_filter(document):
            continue
        field_text = _field_text(document)
        searchable = f"{field_text}\n{document.markdown_body}".casefold()
        hits = sum(1 for keyword in folded if keyword in searchable)
        if hits:
            scored.append((hits, document.metadata.updated_at, document, field_text))
    retired = retired_uris(recall_lifecycle, tuple(item[2] for item in scored), now=now, on_error=on_recall_error)
    scored = [item for item in scored if str(MemoryURI.from_address(item[2].address)) not in retired]
    scored.sort(key=lambda item: (-item[0], -item[1].timestamp(), str(MemoryURI.from_address(item[2].address))))
    return tuple(
        L2CardHit(
            uri=MemoryURI.from_address(document.address),
            name=tree.path_for(document.address).name.removesuffix(".md"),
            snippet=_snippet(
                field_text if any(k in field_text.casefold() for k in folded) else document.markdown_body, folded
            ),
            document=document,
        )
        for _hits, _updated, document, field_text in scored[:limit]
    )


def is_reciprocal_relation(
    seed: MemoryDocument,
    neighbor: MemoryDocument,
    relation: MemoryStoredLink,
) -> bool:
    """校验双向关联在两端文档均存在；端点不匹配时抛 ``ValueError``。"""

    seed_uri = MemoryURI.from_address(seed.address)
    neighbor_uri = MemoryURI.from_address(neighbor.address)
    if {seed_uri, neighbor_uri} != {relation.from_uri, relation.to_uri}:
        raise ValueError("memory relation endpoint does not match the loaded documents")
    if relation.from_uri == seed_uri:
        return relation in seed.links and relation in neighbor.backlinks
    return relation in seed.backlinks and relation in neighbor.links


def expand_cold_document(
    document: MemoryDocument,
    expander: Callable[[MemoryDocument], MemoryDocument] | None,
) -> MemoryDocument:
    """若注入了冷卡展开器则透明展开完整字段与正文，并保留当前盘上的元数据与双向关联。"""

    if expander is None:
        return document
    expanded = expander(document)
    if expanded == document or expanded.kind is not document.kind or expanded.address != document.address:
        return document
    return replace(document, fields=expanded.fields, markdown_body=expanded.markdown_body)


def _iter_addresses(
    tree: MemoryTree,
    directory: MemoryDirectory | None,
    kinds: frozenset[MemoryKind],
) -> tuple[MemoryAddress, ...]:
    """跨目录轮询交错枚举 L2 卡片地址，避免在 ``max_scan`` 上限下单个大目录饿死其他类别。"""

    groups: list[tuple[MemoryAddress, ...]] = []
    if directory is None and (not kinds or MemoryKind.PROFILE in kinds) and tree.exists(MemoryAddress.profile()):
        groups.append((MemoryAddress.profile(),))
    roots = _SEARCH_ROOTS if directory is None else (directory,)
    for root in roots:
        if kinds and _root_kind(root) not in kinds:
            continue
        if not tree.directory_exists(root):
            continue
        for child in (root, *tree.child_directories(root)):
            addresses = tuple(tree.direct_addresses(child))
            if addresses:
                groups.append(addresses)
    ordered: list[MemoryAddress] = []
    max_len = max((len(group) for group in groups), default=0)
    for index in range(max_len):
        for group in groups:
            if index < len(group):
                ordered.append(group[index])
    return tuple(ordered)


def _root_kind(directory: MemoryDirectory) -> MemoryKind:
    if not directory.parts:
        return MemoryKind.PROFILE
    return {"preferences": MemoryKind.PREFERENCE, "tools": MemoryKind.TOOL}.get(directory.parts[0], MemoryKind.ENTITY)


def _field_text(document: MemoryDocument) -> str:
    """业务字段逐个摊平成"字段名: 值"，列表与嵌套值按出现顺序连起来。"""

    def flatten(value: object) -> str:
        if isinstance(value, dict):
            return " ".join(flatten(item) for item in value.values())
        if isinstance(value, list | tuple):
            return " ".join(flatten(item) for item in value)
        return "" if value is None else str(value)

    return "\n".join(f"{name}: {flatten(value)}" for name, value in document.fields.items())


def _snippet(text: str, folded: tuple[str, ...]) -> str:
    lowered = text.casefold()
    positions = [position for keyword in folded if (position := lowered.find(keyword)) >= 0]
    start = min(positions) if positions else 0
    left = max(0, start - _SNIPPET_BEFORE)
    right = min(len(text), start + _SNIPPET_AFTER)
    piece = " ".join(text[left:right].split())
    return ("…" if left else "") + piece + ("…" if right < len(text) else "")


__all__ = [
    "L2CardHit",
    "expand_cold_document",
    "is_document_retired",
    "is_reciprocal_relation",
    "parse_overview_cards",
    "retired_uris",
    "search_l2_cards",
]
