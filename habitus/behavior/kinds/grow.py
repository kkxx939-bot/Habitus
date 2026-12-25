"""模型选完词以后，代码怎么收它写的新节点（裁定 101、102）。纯函数，不落盘。

按 first、second 的顺序一格一格收；一格没建成，后面的格不建，记录挂在已经建成（或复用到）的最深一层；一格都没建成就挂在
选中的词上。每一格依次查：

| 检查 | 不过 |
|---|---|
| 名字（去掉首尾空白）超过 ``max_name_chars`` 个字 | 不建 |
| 建了以后层数超过 ``max_level`` | 不建 |
| 和同一个上级下面一个活着的节点同名 | 不新建，挂到那个上，接着收下一格 |
| 和词表里别处一个活着的节点同名 | 不建（一条 lane 里活着的节点名字不重复） |
| 这个上级下面的纯候选已有 ``candidate_slots`` 个 | 先挤同本地日杂词再挤跨本地日保护词（同档按最后露面 UTC 时刻、编号），只挤无活下级者；带在用后代的结构父节点不占候选位；都挤不掉就不建 |

记录最终挂的节点是自己长的，就记下它这一刻被直接选中（按 UTC 比较，比已记的更晚才改，不受夏令时回拨影响）。
模型选中的词在它作答期间已被删掉（换代同时在数）：落到它最近的活着的上级，新节点不建、不复活它。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, tzinfo

from habitus.behavior.kinds.config import BehaviorKindConfig
from habitus.behavior.kinds.ids import ClassId
from habitus.behavior.kinds.model import Vocabulary, Word, WordOrigin


@dataclass(frozen=True)
class Proposal:
    """模型写的一格：名字与一句定义（原样，首尾空白收的时候去掉）。"""

    name: str
    definition: str


def settle(
    vocabulary: Vocabulary,
    picked: ClassId,
    proposals: Sequence[Proposal],
    *,
    at: datetime,
    config: BehaviorKindConfig,
    zone: tzinfo | None = None,
) -> tuple[Vocabulary, ClassId]:
    """收一轮的选词结果：返回收完的词表（没有变化时原样返回同一份）与记录最终挂的节点。"""

    if picked not in vocabulary:
        return vocabulary, vocabulary.resolve(picked)
    effective_zone = at.tzinfo if zone is None else zone
    current = picked
    for proposal in proposals:
        name, definition = proposal.name.strip(), proposal.definition.strip()
        parent = vocabulary.get(current)
        if len(name) > config.max_name_chars or parent.level + 1 > config.max_level:
            break
        same = vocabulary.named(name)
        if same is not None:
            if same.parent != current:
                break
            current = same.id
            continue
        room = _make_room(vocabulary, current, config=config, on=at, zone=effective_zone)
        if room is None:
            break
        word = Word(
            id=room.next_id(),
            level=parent.level + 1,
            name=name,
            parent=current,
            definition=definition,
            domain=parent.domain,
            origin=WordOrigin.GROWN,
            created_at=at,
        )
        vocabulary = room.with_word(word)
        current = word.id
    final = vocabulary.get(current)
    # "最后被选中"按 UTC 时刻取最晚的那一次：重试补回的旧一轮或秋冬季 DST 回拨小时内都不会倒拨
    if final.grown and (final.last_picked is None or final.last_picked.astimezone(UTC) < at.astimezone(UTC)):
        vocabulary = vocabulary.with_word(replace(final, last_picked=at))
    return vocabulary, current


def _make_room(
    vocabulary: Vocabulary,
    parent: ClassId,
    *,
    config: BehaviorKindConfig,
    on: datetime,
    zone: tzinfo | None,
) -> Vocabulary | None:
    """候选位置满了就挤：先挤同本地日杂词（tier 0），再挤跨本地日保护词（tier 1），同档按 (seen_utc, id) 升序。

    下面带有在用后代的结构父节点不占候选位、绝不驱逐（避免 (L2, L3) 转正后 L2 永占槽锁死，BUG-10）；
    纯候选若全部仍有活下级，则返回 None（守住裁定 101）。
    """

    deleted_on = _local_date(on, zone)
    while True:
        slots = [word for word in vocabulary.candidates(parent) if not _has_active_subtree(vocabulary, word.id)]
        if len(slots) < config.candidate_slots:
            return vocabulary
        evictable = [word for word in slots if not vocabulary.children(word.id)]
        if not evictable:
            return None
        victim = min(evictable, key=lambda word: (_evict_tier(word, zone), _seen_utc(word), word.id))
        vocabulary = vocabulary.without(victim.id, on=deleted_on)


def _evict_tier(word: Word, zone: tzinfo | None) -> int:
    """B2_tier 两档抗噪：0 = 同本地日（含 1-hit 杂词），1 = 跨本地日保护词（seen_day > created_day）。"""

    if word.created_at is None or word.seen is None:
        return 0
    return 1 if _local_date(word.seen, zone) > _local_date(word.created_at, zone) else 0


def _has_active_subtree(vocabulary: Vocabulary, word_id: ClassId) -> bool:
    """该节点的活后代里是否有任意一个已经在用。"""

    stack = list(vocabulary.children(word_id))
    while stack:
        child = stack.pop()
        if child.id in vocabulary.active:
            return True
        stack.extend(vocabulary.children(child.id))
    return False


def _seen_utc(word: Word) -> datetime:
    assert word.seen is not None
    return word.seen.astimezone(UTC)


def _local_date(moment: datetime, zone: tzinfo | None) -> date:
    return moment.date() if zone is None else moment.astimezone(zone).date()


__all__ = ["Proposal", "settle"]
