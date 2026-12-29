"""数在用的词（换代里，纯计数、不调模型）。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, tzinfo

from habitus.behavior.kinds.ids import ClassId, KindIdError, Lane
from habitus.behavior.kinds.model import BehaviorKindError, Vocabulary


@dataclass(frozen=True)
class ActiveCount:
    """数一遍的结果：数完的词表（在用集合变了修订号加一）、这一代转在用的、够条件却因满额等着的、删掉的、退出在用的。"""

    vocabulary: Vocabulary
    waiting: tuple[ClassId, ...]
    added: tuple[ClassId, ...]
    deleted: tuple[ClassId, ...] = ()
    exited: tuple[ClassId, ...] = ()


@dataclass(frozen=True)
class _Horizon:
    retire_days: int
    active_retire_days: int
    active_min_span_days: int
    zone: tzinfo | None


def count_active(
    vocabulary: Vocabulary,
    picks: Iterable[tuple[str, date]],
    *,
    today: date,
    min_days: int,
    cap: int,
    retire_days: int,
    active_retire_days: int | None = None,
    active_min_span_days: int = 5,
    zone: tzinfo | None = None,
) -> ActiveCount:
    """``picks`` 是序列里算数的记录：（原始未换算的 ``kind_token``, 本地日）。不是这条 lane 的词编号的（标记、别的 lane）不算；
    已删节点的编号按词表换算到最近的活着的上级，而自身直选跨度与直选判定只看活词字面命中。"""

    horizon = _Horizon(
        retire_days=retire_days,
        active_retire_days=retire_days if active_retire_days is None else active_retire_days,
        active_min_span_days=active_min_span_days,
        zone=zone,
    )
    before = vocabulary
    parsed = _parse_picks(tuple(picks), vocabulary.lane)
    own_days = _own_direct_days(vocabulary, parsed)
    vocabulary, deleted, exited, direct = _retire_pass(vocabulary, parsed, own_days, today=today, horizon=horizon)
    entering = _entering_days(vocabulary, direct)
    ready = _ready_words(vocabulary, entering, direct, own_days, today=today, min_days=min_days, horizon=horizon)
    room = max(0, cap - len(vocabulary.active))
    added = tuple(word_id for _day, word_id in ready[:room])
    waiting = tuple(word_id for _day, word_id in ready[room:])
    vocabulary = vocabulary.with_active(
        {**vocabulary.active, **dict.fromkeys(added, today)},
        {key: value for key, value in vocabulary.exited.items() if key not in added},
    )
    # 修订号是在用状态的版本：这一代在用集合变了只加一次
    revision = before.revision + (dict(vocabulary.active) != dict(before.active))
    if vocabulary.revision != revision:
        vocabulary = Vocabulary(
            vocabulary.lane,
            vocabulary.words,
            vocabulary.active,
            revision,
            vocabulary.deleted,
            vocabulary.exited,
            vocabulary.last_exited,
        )
    return ActiveCount(vocabulary, waiting, added, deleted, exited)


def _retire_pass(
    vocabulary: Vocabulary,
    parsed: tuple[tuple[ClassId, date], ...],
    own_days: Mapping[ClassId, set[date]],
    *,
    today: date,
    horizon: _Horizon,
) -> tuple[Vocabulary, tuple[ClassId, ...], tuple[ClassId, ...], dict[ClassId, set[date]]]:
    deleted: list[ClassId] = []
    exited: list[ClassId] = []
    days = _days(vocabulary, parsed)
    last_deleted = 0
    for level in sorted({word.level for word in vocabulary.words}, reverse=True):
        if len(deleted) != last_deleted:
            days = _days(vocabulary, parsed)
            last_deleted = len(deleted)
        for word in [word for word in vocabulary.words if word.level == level]:
            if not _overdue(vocabulary, word.id, days, own_days, today=today, horizon=horizon):
                continue
            if word.grown and not vocabulary.children(word.id):
                vocabulary = vocabulary.without(word.id, on=today)
                deleted.append(word.id)
            elif word.id in vocabulary.active:
                active = {key: value for key, value in vocabulary.active.items() if key != word.id}
                vocabulary = vocabulary.with_active(active, {**vocabulary.exited, word.id: today})
                exited.append(word.id)
    if len(deleted) != last_deleted:
        days = _days(vocabulary, parsed)
    return vocabulary, tuple(deleted), tuple(exited), days


def _ready_words(
    vocabulary: Vocabulary,
    entering: Mapping[ClassId, set[date]],
    direct: Mapping[ClassId, set[date]],
    own_days: Mapping[ClassId, set[date]],
    *,
    today: date,
    min_days: int,
    horizon: _Horizon,
) -> list[tuple[date, ClassId]]:
    floor = vocabulary.last_exited
    return sorted(
        (counted[min_days - 1], word_id)
        for word_id, seen in entering.items()
        if word_id not in vocabulary.active
        and len(counted := sorted(day for day in seen if word_id not in floor or day > floor[word_id])) >= min_days
        and not _overdue(vocabulary, word_id, direct, own_days, today=today, horizon=horizon)
    )


def _overdue(
    vocabulary: Vocabulary,
    word_id: ClassId,
    days: Mapping[ClassId, set[date]],
    own_days: Mapping[ClassId, set[date]],
    *,
    today: date,
    horizon: _Horizon,
) -> bool:
    own_post = _own_post_days(vocabulary, word_id, own_days, horizon.zone)
    last = _last_seen(vocabulary, word_id, days, own_post, horizon.zone)
    if last is None:
        return False
    limit = _retire_horizon(vocabulary, word_id, own_post, horizon)
    return (today - last).days >= limit


def _retire_horizon(
    vocabulary: Vocabulary,
    word_id: ClassId,
    own_post: Sequence[date],
    horizon: _Horizon,
) -> int:
    if word_id in vocabulary.active and own_post and (own_post[-1] - own_post[0]).days >= horizon.active_min_span_days:
        return horizon.active_retire_days
    return horizon.retire_days


def _own_post_days(
    vocabulary: Vocabulary,
    word_id: ClassId,
    own_days: Mapping[ClassId, set[date]],
    zone: tzinfo | None,
) -> list[date]:
    word = vocabulary.get(word_id)
    own_all = set(own_days.get(word_id, ()))
    if word.last_picked is not None:
        own_all.add(_local_date(word.last_picked, zone))
    floor = vocabulary.last_exited.get(word_id)
    if floor is None:
        return sorted(own_all)
    return sorted(day for day in own_all if day > floor)


def _last_seen(
    vocabulary: Vocabulary,
    word_id: ClassId,
    days: Mapping[ClassId, set[date]],
    own_post: Sequence[date],
    zone: tzinfo | None,
) -> date | None:
    word = vocabulary.get(word_id)
    floor = vocabulary.last_exited.get(word_id)
    all_direct: set[date] = set(days.get(word_id, ()))
    if word.last_picked is not None:
        all_direct.add(_local_date(word.last_picked, zone))
    if word.grown and word.created_at is not None:
        all_direct.add(_local_date(word.created_at, zone))
    direct_post = [day for day in all_direct if floor is None or day > floor]
    if own_post:
        return max(direct_post)
    if word_id in vocabulary.active:
        return max([*direct_post, vocabulary.active[word_id]])
    if word.grown:
        return max(direct_post) if direct_post else max(all_direct, default=None)
    return max(direct_post, default=None)


def _entering_days(
    vocabulary: Vocabulary,
    direct_days: Mapping[ClassId, set[date]],
) -> dict[ClassId, set[date]]:
    days = {word_id: set(seen) for word_id, seen in direct_days.items()}
    last_exited = vocabulary.last_exited
    for word_id, seen in direct_days.items():
        word = vocabulary.get(word_id)
        if not word.grown:
            continue
        since, child_left = vocabulary.active.get(word_id), last_exited.get(word_id)
        lent = {day for day in seen if (since is None or day < since) and (child_left is None or day > child_left)}
        if not lent:
            continue
        upward = word.parent
        while upward is not None and _candidate(vocabulary, upward):
            upward = vocabulary.get(upward).parent
        if upward is not None:
            parent_left = last_exited.get(upward)
            filtered = lent if parent_left is None else {day for day in lent if day > parent_left}
            if filtered:
                days.setdefault(upward, set()).update(filtered)
    return days


def _candidate(vocabulary: Vocabulary, word_id: ClassId) -> bool:
    word = vocabulary.get(word_id)
    return word.grown and word_id not in vocabulary.active


def _parse_picks(picks: tuple[tuple[str, date], ...], lane: Lane) -> tuple[tuple[ClassId, date], ...]:
    cache: dict[str, ClassId | None] = {}
    parsed: list[tuple[ClassId, date]] = []
    for token, day in picks:
        if token in cache:
            word_id = cache[token]
        else:
            try:
                candidate = ClassId.parse(token)
                word_id = candidate if candidate.lane is lane else None
            except KindIdError:
                word_id = None
            cache[token] = word_id
        if word_id is not None:
            parsed.append((word_id, day))
    return tuple(parsed)


def _own_direct_days(
    vocabulary: Vocabulary,
    parsed: tuple[tuple[ClassId, date], ...],
) -> dict[ClassId, set[date]]:
    days: dict[ClassId, set[date]] = {}
    for word_id, day in parsed:
        if word_id in vocabulary:
            days.setdefault(word_id, set()).add(day)
    return days


def _days(vocabulary: Vocabulary, parsed: tuple[tuple[ClassId, date], ...]) -> dict[ClassId, set[date]]:
    days: dict[ClassId, set[date]] = {}
    resolved: dict[ClassId, ClassId | None] = {}
    for word_id, day in parsed:
        if word_id in resolved:
            target = resolved[word_id]
        elif word_id in vocabulary:
            target = word_id
            resolved[word_id] = target
        else:
            try:
                target = vocabulary.resolve(word_id)
            except BehaviorKindError:
                target = None
            resolved[word_id] = target
        if target is not None:
            days.setdefault(target, set()).add(day)
    return days


def _local_date(moment: datetime, zone: tzinfo | None) -> date:
    return moment.date() if zone is None else moment.astimezone(zone).date()


__all__ = ["ActiveCount", "count_active"]
