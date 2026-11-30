"""同步词表（换代的语义树一步，裁定 20）：让行为概念跟上在用的词。

纯规划，不落盘：输入是现有概念集与这一代在用的词（裁定 101）；输出是要写的行为概念。
落盘由换代按这份计划做。

- 每个在用的词恰好一个在用的行为概念：身份 = 词编号，显示名 = 词名，定义 = 词的定义，管的编号 = 自己 + 全部活着的下级。
  没有的生成；名字、定义、下级变了的跟着改（身份是编号）；停用过、又在用了的改回来。不在用的词（从没在用过的没有概念）：
  退出在用、被删掉的那些，它的行为概念标成停用（裁定 101）。这一条按全部在用的词核对，所以中途丢了一次同步也会被补上。
- 写盘前整体核对：计划写完的概念集必须自洽。会与在用概念撞显示名的那几份不写、连同理由交给换代报出来，其余照常
  （这里不替词表改名）。
"""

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
    """写盘之前整体核一遍：计划写完的概念集要自洽。不自洽时按计划顺序一份一份加，加进去不自洽的那份不写。

    撞名（词与在用概念同一个显示名）不替它改名，只是不写、报出来：已有的概念照旧，其余照常同步。
    """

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
    """这个词的行为概念要不要写：没有就生成；名字、定义、下级变了、或盘上标着停用就更新（保留出处与生成时刻）。"""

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
    """不在这一代在用集合里、还没停用的行为概念：标成停用（它的词退出了在用或被删了）。"""

    in_use = {word.id for word in words.words}
    return tuple(
        replace(existing[identity], retired=True)
        for identity in existing.behaviors()
        if not existing[identity].retired and existing[identity].classes[0] not in in_use
    )


__all__ = ["SyncPlan", "base_concept", "plan_sync"]
