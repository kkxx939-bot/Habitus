"""同步词表（换代的语义树一步）：让行为概念跟上在用的词。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime

from habitus.scene.concepts.catalog import CatalogWord, CatalogWords
from habitus.scene.concepts.model import (
    ConceptDefinition,
    ConceptError,
    ConceptOrigin,
    ConceptRole,
    ConceptSet,
    ConceptSource,
)


@dataclass(frozen=True)
class SyncPlan:
    """一次同步要做的事。"""

    version: int
    #: 新生成或要更新的行为概念。
    write: tuple[ConceptDefinition, ...] = ()
    #: 写进去会让概念集不自洽（与在用的概念撞了显示名）而没写的，连同理由；换代报出来，盘上不留这份。
    rejected: tuple[tuple[ConceptDefinition, str], ...] = ()


def base_concept(item: CatalogWord, *, now: datetime) -> ConceptDefinition:
    """一个在用的词的行为概念。"""

    return ConceptDefinition(
        name=item.id,
        definition=item.definition,
        role=ConceptRole.BEHAVIOR,
        source=ConceptSource(ConceptOrigin.VOCABULARY),
        created_at=now,
        classes=(item.id, *item.below),
        lane=item.lane,
        title=item.name,
    )


def plan_sync(existing: ConceptSet, words: CatalogWords, *, now: datetime) -> SyncPlan:
    write = tuple(item for item in (_reconcile(existing, word, now=now) for word in words.words) if item is not None)
    write += _retire(existing, words)
    accepted, rejected = _consistent(existing, write)
    return SyncPlan(version=words.version, write=accepted, rejected=rejected)


def _consistent(
    existing: ConceptSet, write: tuple[ConceptDefinition, ...]
) -> tuple[tuple[ConceptDefinition, ...], tuple[tuple[ConceptDefinition, str], ...]]:
    def compose(items: Iterable[ConceptDefinition]) -> ConceptSet:
        merged = dict(existing.items())
        merged.update((item.identity, item) for item in items)
        return ConceptSet(merged.values())

    try:
        compose(write)
    except ConceptError:
        # 整批不自洽不是错：落到下面逐份加入，挑出加不进去的那几份
        pass
    else:
        return write, ()
    accepted: list[ConceptDefinition] = []
    rejected: list[tuple[ConceptDefinition, str]] = []
    for item in write:
        try:
            compose((*accepted, item))
        except ConceptError as exc:
            rejected.append((item, str(exc)))
        else:
            accepted.append(item)
    return tuple(accepted), tuple(rejected)


def _reconcile(existing: ConceptSet, item: CatalogWord, *, now: datetime) -> ConceptDefinition | None:
    identity = existing.base_for(item.id)
    if identity is None:
        return base_concept(item, now=now)
    current = existing[identity]
    classes = (item.id, *item.below)
    if (current.title, current.definition, current.classes, current.retired) == (
        item.name,
        item.definition,
        classes,
        False,
    ):
        return None
    return replace(current, title=item.name, definition=item.definition, classes=classes, retired=False)


def _retire(existing: ConceptSet, words: CatalogWords) -> tuple[ConceptDefinition, ...]:
    in_use = {word.id for word in words.words}
    return tuple(
        replace(existing[identity], retired=True)
        for identity in existing.behaviors()
        if not existing[identity].retired and existing[identity].classes[0] not in in_use
    )


__all__ = ["SyncPlan", "base_concept", "plan_sync"]
