"""词表注入口：语义树从基础词表要的东西。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class CatalogWord:
    """一个在用的词。``below`` 是它全部活着的下级（下级的下级也算）的编号，不含自己。"""

    id: str
    name: str
    definition: str
    lane: str
    below: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for label in ("id", "name", "definition", "lane"):
            value = getattr(self, label)
            if not value.strip():
                raise ValueError(f"catalog word {label} must be non-empty text")
        object.__setattr__(self, "below", tuple(self.below))
        if self.id in self.below or len(set(self.below)) != len(self.below):
            raise ValueError(f"catalog word {self.id} lists itself or a descendant twice")


@dataclass(frozen=True)
class CatalogWords:
    """某一版在用的词：``version`` 是在用状态的修订号。"""

    version: int
    words: tuple[CatalogWord, ...]

    def __post_init__(self) -> None:
        if self.version < 0:
            raise ValueError("catalog version must be a non-negative integer")
        if len({word.id for word in self.words}) != len(self.words):
            raise ValueError("catalog words must not repeat")


@runtime_checkable
class ClassCatalog(Protocol):
    def current(self) -> CatalogWords:
        """盘上此刻的在用状态（只在换代里变）。"""
        ...


__all__ = ["CatalogWord", "CatalogWords", "ClassCatalog"]
