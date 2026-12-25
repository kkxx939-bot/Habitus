"""数在用的词（换代里，纯计数、不调模型；裁定 101）。每一代先退出、后转在用：

1. 退出：一个词到期 = 这一代的日子减去最后一次被直接选中的日子 ≥ 淘汰期（候选、短突发或借日入场词用 ``retire_days``；
   已在用且退出后自身直选跨度 ≥ ``active_min_span_days`` 天的老词用 ``active_retire_days``）。先数第 3 层、再数第 2 层、
   再第 1 层：下级这一代删掉以后，上级在同一代里就算没有下级了。

   | 词 | 到了 |
   |---|---|
   | 自己长的，下面没有活着的下级 | 删掉（不管在不在用），留"已删"的记号 |
   | 自己长的，下面还有活着的下级 | 不删；在用的话退出在用，回到候选 |
   | 初始词，在用 | 退出在用 |
   | 初始词，不在用 | 没有变化 |

   退出在用的词记下退出那天（``exited`` 重入后清掉，``last_exited`` 持久保留），退出之前的日子作废，以后只数退出那天之后的日子。
2. 转在用：一个词在 ``min_days`` 个不同的本地日被直接选中（记录的 ``kind_token`` 换算以后就是它；同一天两次不算，
   不要求相邻），这一代起在用，记"哪一天转的在用"= 这一代的日子。上级不因下级被选中而在用；被删节点的旧记录换算到上级，
   算上级的。例外一条：记录挂在候选（自己长的、不在用；在用以前的那些日子也算）上时，
   这一天也算给它最近的不是候选的上级（初始词，或自己长的、在用的；上级也是候选就接着往上找），借日同时按子词与父词的
   ``last_exited`` 过滤，且只算"转在用"的日子；退出、删除、"最后被选中"仍只看直接记录。上级靠下级的日子转了在用、自己退出后
   没有自身直选记录的，以转在用那天兜底（不因历史墓碑倒退，根治 BUG-27）。日子够数、但按第 1 条现在就该退出的词，这一代不转在用，
   也不算等着的；之后再被直接选中一次，攒下的日子照算。每条 lane 在用的词最多 ``cap`` 个：满了够条件的词等着、不挤别人；
   等着的按"凑够天数的那一天"先后进，同一天按编号。
"""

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
    """这一代算不算到期：退出和转在用用同一套口径（老词宽限仅对已在用且跨度达标的词生效）。"""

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
    """退出后的自身字面直选日：不含 ``created_at``、活子词借日或已删子词墓碑上卷。"""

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
    """四分支最后一次被直接选中的日子（B_CleanBase）：

    1. 退出后有自身直选（``own_post`` 非空）→ ``max(direct_post)``（严守 R3）；
    2. 无 ``own_post`` 且在用 → ``max([*direct_post, active[word_id]])``（根治 BUG-27，且不混活子词）；
    3. 无 ``own_post``、不在用、自长词 → ``max(direct_post)`` 为空时回退 ``max(all_direct)``（杜绝退后 L2 永生僵尸）；
    4. 无 ``own_post``、不在用、初始词 → ``max(direct_post, default=None)``（守住 R10b/R12 且不被旧墓碑卡重入）。
    """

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
    """数"转在用"用的日子：直接选中的日子加上候选向最近非候选上级的借日（借日同时按子词与父词 ``last_exited`` 过滤）。"""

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
    """仅活词自身的字面直接命中日期（不含已删子词上卷、活子词借日与 ``created_at``）。"""

    days: dict[ClassId, set[date]] = {}
    for word_id, day in parsed:
        if word_id in vocabulary:
            days.setdefault(word_id, set()).add(day)
    return days


def _days(vocabulary: Vocabulary, parsed: tuple[tuple[ClassId, date], ...]) -> dict[ClassId, set[date]]:
    """每个活着的词被直接选中的本地日（已删子词的编号先按词表换算到最近的活着的上级）。"""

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
