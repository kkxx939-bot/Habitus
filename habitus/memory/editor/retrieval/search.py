"""记忆提取阶段的只读字面搜索动作（复用共享 L2 字面查找原语）。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from habitus.memory.document import MemoryDocument
from habitus.memory.lookup import search_l2_cards
from habitus.memory.model import MemoryDirectory
from habitus.memory.recall import MemoryRecallLifecycle
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI


@dataclass(frozen=True)
class MemorySearchHit:
    """一张命中的卡片：地址、名字（文件名）和命中的那一小段字段文字。"""

    uri: MemoryURI
    name: str
    snippet: str

    def line(self) -> str:
        return f"- {self.uri}（{self.name}）：{self.snippet}"


def memory_content_search(
    tree: MemoryTree,
    recall_lifecycle: MemoryRecallLifecycle | None,
    *,
    keywords: tuple[str, ...],
    directory: MemoryDirectory | None,
    limit: int,
    document_filter: Callable[[MemoryDocument], bool] | None = None,
) -> tuple[MemorySearchHit, ...]:
    """在档案和三类集合目录（或只在 ``directory`` 及其子目录）的卡片字段里找这些词，返回至多 ``limit`` 条。"""

    hits = search_l2_cards(
        tree,
        recall_lifecycle,
        keywords=keywords,
        directory=directory,
        limit=limit,
        document_filter=document_filter,
    )
    return tuple(MemorySearchHit(uri=hit.uri, name=hit.name, snippet=hit.snippet) for hit in hits)


__all__ = ["MemorySearchHit", "memory_content_search"]
