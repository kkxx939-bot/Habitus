"""模型选完词以后，代码怎么收它写的新节点。"""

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
    if word.created_at is None or word.seen is None:
        return 0
    return 1 if _local_date(word.seen, zone) > _local_date(word.created_at, zone) else 0


def _has_active_subtree(vocabulary: Vocabulary, word_id: ClassId) -> bool:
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
