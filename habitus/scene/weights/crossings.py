"""昨天的过线（事后算）：某一天完整的事加那一天白天该用的权重表 → 表里有的词每一段第一次过线的那一刻，和汇总里的数。

- 切段用 ``cut_day``；表里没有的词切出来的段不出把握、不列，只数段数。
- 一段按先后看每个时刻的把握，第一个不低于线的时刻是这一段的"第一次过线"，之后的不看；一段可以没有过线。
- 三类只看两样：过线的是不是这一段的第一个时刻、开这一段时今天切没切过段。
- loss：做了 −ln p，没做 −ln(1−p)，p 先夹在 [0.0001, 0.9999]；不知道的没有 loss。
- 猜到：答案是做了，而且过线那一刻早于这一段结束。够不够多：这个词在表里自然做过的次数不少于门槛。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum

from habitus.scene.weights.config import WeightsConfig
from habitus.scene.weights.model import (
    Answer,
    DayCalendar,
    Event,
    Segment,
    Signal,
    Unseen,
    WeightsError,
    WeightTable,
    WordEntry,
)
from habitus.scene.weights.moments import cut_day

_FLOOR, _CEILING = 0.0001, 0.9999


class Kind(str, Enum):
    """第一次过线是哪一类。"""

    DAY_START = "一天刚开始就过线"
    AFTER_OWN = "这个词刚做完就过线"
    AFTER_OTHER = "别的事做完才推过线"


#: 汇总里各类、各答案的键（只有固定的字，进报告与 span）。
KIND_CODES = {Kind.DAY_START: "day_start", Kind.AFTER_OWN: "after_own", Kind.AFTER_OTHER: "after_other"}
ANSWER_CODES = {Answer.DONE: "done", Answer.NOT_DONE: "not_done", Answer.UNKNOWN: "unknown"}


@dataclass(frozen=True)
class CrossingRule:
    """线（把握不低于它算过线）与"够不够多"的门槛（自然做过几次）。"""

    line: float
    min_occurrences: int

    def __post_init__(self) -> None:
        if not 0.0 < self.line < 1.0:
            raise WeightsError("the line must be above 0 and below 1")
        if self.min_occurrences < 1:
            raise WeightsError("min_occurrences must be a positive integer")


@dataclass(frozen=True)
class Crossing:
    """一段的第一次过线：那一刻、哪一类、把握、去掉这一刻新出现的信息以后的把握、这一刻新出现的信息、够不够多、loss。"""

    at: datetime
    kind: Kind
    confidence: float
    without_new: float
    new: tuple[Signal, ...]
    enough: bool
    loss: float | None


@dataclass(frozen=True)
class SegmentCrossing:
    """一段和它的第一次过线（没过线是 ``None``）。"""

    word: str
    number: int
    started_at: datetime
    ended_at: datetime
    answer: Answer
    done_before: int
    crossing: Crossing | None

    @property
    def guessed(self) -> bool:
        return self.crossing is not None and self.answer is Answer.DONE and self.crossing.at < self.ended_at


@dataclass(frozen=True)
class DayCrossings:
    """一条 lane 一天的过线记录：用的表的截止日、线、门槛，和表里有的词的每一段（按词、段号排）。"""

    lane: str
    day: date
    table_through: date
    line: float
    min_occurrences: int
    segments: tuple[SegmentCrossing, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "segments", tuple(self.segments))
        if self.table_through >= self.day:
            raise WeightsError("a day is crossed with a table that ends before it")


@dataclass(frozen=True)
class CrossedDay:
    """一天算出来的：记录本身，和表里没有的词切出来的段数（不进记录）。"""

    record: DayCrossings
    unlisted: int


def first_crossing(entry: WordEntry, segment: Segment, rule: CrossingRule) -> Crossing | None:
    """这一段第一个把握不低于线的时刻；没有是 ``None``。"""

    for index, moment in enumerate(segment.moments):
        confidence = entry.confidence(moment.present)
        if confidence < rule.line:
            continue
        if index > 0:
            kind = Kind.AFTER_OTHER
        else:
            kind = Kind.DAY_START if segment.done_before == 0 else Kind.AFTER_OWN
        return Crossing(
            at=moment.at,
            kind=kind,
            confidence=confidence,
            without_new=entry.confidence(moment.without_new),
            new=moment.new,
            enough=entry.natural_count >= rule.min_occurrences,
            loss=_loss(confidence, segment.answer),
        )
    return None


def _loss(confidence: float, answer: Answer | None) -> float | None:
    p = min(max(confidence, _FLOOR), _CEILING)
    if answer is Answer.DONE:
        return -math.log(p)
    if answer is Answer.NOT_DONE:
        return -math.log(1.0 - p)
    return None


def crossings_of_day(
    table: WeightTable,
    events: Sequence[Event],
    calendar: DayCalendar,
    unseen: Sequence[Unseen],
    config: WeightsConfig,
    rule: CrossingRule,
) -> CrossedDay:
    """``events`` 是这条 lane 前一天、这一天、后一天的事；``table`` 是这一天白天该用的那张（截止日早于这一天）。"""

    cut: Mapping[str, tuple[Segment, ...]] = cut_day(table, events, calendar, unseen, config)
    listed: list[SegmentCrossing] = []
    unlisted = 0
    for word, segments in cut.items():
        entry = table.words.get(word)
        if entry is None:
            unlisted += len(segments)
            continue
        for segment in segments:
            assert segment.ended_at is not None and segment.answer is not None
            listed.append(
                SegmentCrossing(
                    word=word,
                    number=segment.number,
                    started_at=segment.started_at,
                    ended_at=segment.ended_at,
                    answer=segment.answer,
                    done_before=segment.done_before,
                    crossing=first_crossing(entry, segment, rule),
                )
            )
    listed.sort(key=lambda item: (item.word, item.number))
    record = DayCrossings(
        lane=table.lane,
        day=calendar.day,
        table_through=table.through,
        line=rule.line,
        min_occurrences=rule.min_occurrences,
        segments=tuple(listed),
    )
    return CrossedDay(record, unlisted)


def tally(records: Sequence[DayCrossings], *, unlisted: int = 0) -> dict[str, object]:
    """几天的数加在一起：段数按答案、第一次过线按"类 × 答案"、其中够多的同样分、猜到的段数、有 loss 的段数与 loss 之和。"""

    def grid() -> dict[str, dict[str, int]]:
        return {code: dict.fromkeys(ANSWER_CODES.values(), 0) for code in KIND_CODES.values()}

    segments = dict.fromkeys(ANSWER_CODES.values(), 0)
    crossed, enough = grid(), grid()
    guessed = loss_segments = 0
    loss_sum = 0.0
    for record in records:
        for item in record.segments:
            answer = ANSWER_CODES[item.answer]
            segments[answer] += 1
            crossing = item.crossing
            if crossing is None:
                continue
            kind = KIND_CODES[crossing.kind]
            crossed[kind][answer] += 1
            if crossing.enough:
                enough[kind][answer] += 1
            guessed += int(item.guessed)
            if crossing.loss is not None:
                loss_segments += 1
                loss_sum += crossing.loss
    return {
        "segments": segments,
        "unlisted_segments": unlisted,
        "crossed": crossed,
        "enough": enough,
        "guessed": guessed,
        "loss_segments": loss_segments,
        "loss_sum": loss_sum,
    }


__all__ = [
    "ANSWER_CODES",
    "KIND_CODES",
    "CrossedDay",
    "Crossing",
    "CrossingRule",
    "DayCrossings",
    "Kind",
    "SegmentCrossing",
    "crossings_of_day",
    "first_crossing",
    "tally",
]
