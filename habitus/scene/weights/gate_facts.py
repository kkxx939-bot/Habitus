"""切出来的段 + 那天的权重表 → 门禁"一段的事实"（裁定 128）。全仓库只有这一处做这个转换。

- 表里有的词每一段出一条事实：自然做过几次取这张表的；每个时刻的把握 = ``entry.confidence(那一刻在场的)``，全部时刻、不压缩；
  答案：段上的事实 ``Segment.reminded`` 为真（他被提醒才做了）给"做了"，不看开关；否则原样用 ``Segment.answer``（裁定 130）。
  表里没有的词只数段数。
- "说了"从外面给进来：``{词: [(到线时刻, 被取走的时刻), …]}``。落段只看到线时刻：落到这件事"开段不晚于它的最后一段"
  （``landing``）；落不进任何一段、落进一开段就结束的段、同一段落进的第二条起，都不挂到段上，数进 ``unplaced``
  （``place_said``，标"被提醒才做的"用同一份）。
- 被取走的时刻只用来定"说了的时候他已经开始做了"（裁定 129）：落进的那一段答案是做了、取走的时刻不早于这一段的结束（他开始
  做的那一刻）。两个时刻同一台机器的钟，只在这里比；门禁的算法只收这个事实。
- 挂上了的每一段交出落进来的那条的到线时刻（``reached``），一天怎么算拿它和晚上算出的到线时刻比。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from habitus.scene.weights.gate_model import GateMoment, GateSegment, SaidFeedback, SaidMoment
from habitus.scene.weights.model import Answer, Segment, WeightTable, WordEntry


@dataclass(frozen=True)
class DayFacts:
    """一天的事实：表里有的词的每一段（按词、段号排），表里没有的词的段数，挂不到段上的"说了"条数，挂上了的每一段
    （词, 段号）落进来的那条的到线时刻。"""

    segments: tuple[GateSegment, ...]
    unlisted: int
    unplaced: int
    reached: Mapping[tuple[str, int], datetime]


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
        answer=Answer.DONE if segment.reminded else segment.answer,
        natural_count=entry.natural_count,
        moments=gate_moments(entry, segment),
        said=False,
    )


def place_said_indexed(
    spans: Sequence[tuple[int, datetime, datetime]], said: Sequence[SaidMoment]
) -> tuple[dict[int, tuple[int, SaidMoment]], int]:
    """一件事的"说了"按到线时刻落到哪几段（段号 → (在 ``said`` 里的下标, 落进来的那一条)），和挂不上的条数。"""

    ends = {number: (opened_at, ended_at) for number, opened_at, ended_at in spans}
    opened = [(number, opened_at) for number, opened_at, _ in spans]
    placed: dict[int, tuple[int, SaidMoment]] = {}
    unplaced = 0
    for index, moment in enumerate(said):
        number = landing(opened, moment[0])
        if number is None or number in placed or ends[number][0] >= ends[number][1]:
            unplaced += 1
            continue
        placed[number] = (index, moment)
    return placed, unplaced


def place_said(
    spans: Sequence[tuple[int, datetime, datetime]], said: Sequence[SaidMoment]
) -> tuple[dict[int, SaidMoment], int]:
    """一件事的"说了"按到线时刻落到哪几段（段号 → 落进来的那一条），和挂不上的条数。``spans`` 是这件事这一天已结束的
    各段 (段号, 开段, 结束)；``said`` 按流水的先后。晚上算账和标"被提醒才做的"（``reminded``）都只用这一份。"""

    placed, unplaced = place_said_indexed(spans, said)
    return {number: moment for number, (_, moment) in placed.items()}, unplaced


def _with_said(fact: GateSegment, moment: SaidMoment | None, feedback: Sequence[SaidFeedback] = ()) -> GateSegment:
    """挂上"说了"与显式反馈：取走的时刻不早于这一段的结束、答案是做了，就是说了的时候他已经开始做了。"""

    if moment is None:
        return replace(fact, said=False, feedback=())
    after_start = fact.answer is Answer.DONE and moment[1].astimezone(UTC) >= fact.ended_at.astimezone(UTC)
    return replace(fact, said=True, said_after_start=after_start, feedback=tuple(feedback))


def gate_facts_of_day(
    table: WeightTable,
    cut: Mapping[str, Sequence[Segment]],
    said: Mapping[str, Sequence[SaidMoment]],
    *,
    feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]] | None = None,
) -> DayFacts:
    """``cut`` 是 ``cut_day`` 用这张表切出的那一天；``said`` 是这一天每件事"说了"的（到线时刻, 被取走的时刻）；
    ``feedback`` 可选，与 ``said`` 同词同下标对齐的显式用户反馈列表。"""

    by_word: dict[str, list[GateSegment]] = {}
    unlisted = 0
    for word, segments in cut.items():
        entry = table.words.get(word)
        if entry is None:
            unlisted += len(segments)
            continue
        by_word[word] = sorted((_fact(entry, segment) for segment in segments), key=lambda item: item.number)
    unplaced = 0
    reached: dict[tuple[str, int], datetime] = {}
    for word, moments in said.items():
        spans = [(item.number, item.opened_at, item.ended_at) for item in by_word.get(word, ())]
        placed, missed = place_said_indexed(spans, moments)
        unplaced += missed
        reached.update({(word, number): moment[0] for number, (_, moment) in placed.items()})
        word_fb = () if feedback is None else feedback.get(word, ())
        updated: list[GateSegment] = []
        for item in by_word.get(word, ()):
            hit = placed.get(item.number)
            if hit is None:
                updated.append(_with_said(item, None))
            else:
                index, moment = hit
                responses = word_fb[index] if index < len(word_fb) else ()
                updated.append(_with_said(item, moment, responses))
        by_word[word] = updated
    ordered = sorted((item for items in by_word.values() for item in items), key=lambda item: (item.word, item.number))
    return DayFacts(tuple(ordered), unlisted, unplaced, reached)


__all__ = ["DayFacts", "gate_facts_of_day", "gate_moments", "landing", "place_said", "place_said_indexed"]
