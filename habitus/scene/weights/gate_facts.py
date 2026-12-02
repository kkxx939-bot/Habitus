"""切出来的段 + 那天的权重表 → 门禁"一段的事实"（裁定 128）。全仓库只有这一处做这个转换。

- 表里有的词每一段出一条事实：自然做过几次取这张表的；每个时刻的把握 = ``entry.confidence(那一刻在场的)``，全部时刻、不压缩；
  答案原样用 ``Segment.answer``。表里没有的词只数段数。
- "说了"从外面给进来：``{词: [到线时刻, …]}``。每个时刻落到这件事"开段不晚于它的最后一段"（``landing``）；落不进任何一段、
  落进一开段就结束的段、同一段落进的第二条起，都不挂到段上，数进 ``unplaced``。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from habitus.scene.weights.gate_model import GateMoment, GateSegment
from habitus.scene.weights.model import Segment, WeightTable, WordEntry


@dataclass(frozen=True)
class DayFacts:
    """一天的事实：表里有的词的每一段（按词、段号排），表里没有的词的段数，挂不到段上的"说了"条数。"""

    segments: tuple[GateSegment, ...]
    unlisted: int
    unplaced: int


def gate_moments(entry: WordEntry, segment: Segment) -> tuple[GateMoment, ...]:
    """这一段每个时刻和那一刻的把握（和训练、读表同一个算把握的口）。"""

    return tuple((moment.at, entry.confidence(moment.present)) for moment in segment.moments)


def landing(spans: Iterable[tuple[int, datetime]], at: datetime) -> int | None:
    """``spans`` 是一件事这一天各段的 (段号, 开段)；开段不晚于 ``at`` 的最后一段的段号，没有是 ``None``。"""

    opened = [number for number, opened_at in spans if opened_at <= at]
    return max(opened) if opened else None


def _fact(entry: WordEntry, segment: Segment) -> GateSegment:
    assert segment.ended_at is not None and segment.answer is not None
    return GateSegment(
        word=segment.word,
        day=segment.day,
        number=segment.number,
        opened_at=segment.started_at,
        ended_at=segment.ended_at,
        answer=segment.answer,
        natural_count=entry.natural_count,
        moments=gate_moments(entry, segment),
        said=False,
    )


def _place(facts: Sequence[GateSegment], moments: Sequence[datetime]) -> tuple[set[int], int]:
    """一件事的"说了"落到哪几段（段号），和挂不上的条数。"""

    by_number = {item.number: item for item in facts}
    spans = [(item.number, item.opened_at) for item in facts]
    placed: set[int] = set()
    unplaced = 0
    for at in moments:
        number = landing(spans, at)
        if number is None or number in placed or by_number[number].opened_at >= by_number[number].ended_at:
            unplaced += 1
            continue
        placed.add(number)
    return placed, unplaced


def gate_facts_of_day(
    table: WeightTable, cut: Mapping[str, Sequence[Segment]], said: Mapping[str, Sequence[datetime]]
) -> DayFacts:
    """``cut`` 是 ``cut_day`` 用这张表切出的那一天；``said`` 是这一天每件事"说了"的到线时刻。"""

    by_word: dict[str, list[GateSegment]] = {}
    unlisted = 0
    for word, segments in cut.items():
        entry = table.words.get(word)
        if entry is None:
            unlisted += len(segments)
            continue
        by_word[word] = sorted((_fact(entry, segment) for segment in segments), key=lambda item: item.number)
    unplaced = 0
    for word, moments in said.items():
        placed, missed = _place(by_word.get(word, ()), moments)
        unplaced += missed
        by_word[word] = [replace(item, said=item.number in placed) for item in by_word.get(word, ())]
    ordered = sorted((item for items in by_word.values() for item in items), key=lambda item: (item.word, item.number))
    return DayFacts(tuple(ordered), unlisted, unplaced)


__all__ = ["DayFacts", "gate_facts_of_day", "gate_moments", "landing"]
