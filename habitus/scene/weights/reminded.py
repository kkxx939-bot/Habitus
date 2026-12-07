"""哪一次算"被提醒才做的"（裁定 130，纯函数）：一条 lane 的事 + 每天每件事"说了"的（到线时刻, 被取走的时刻）→ 标好的事。

一件事 W 某一天：
1. 这一天 W 的每条"说了"按到线时刻落到 W 这一天的段上，落法和晚上算账同一份（``gate_facts.place_said``：开段不晚于到线
   时刻的最后一段；每段只认先落进来的那条；一开段就结束的段不挂）。段和 ``cut_word_day`` 切的同一种：W 自己、它的下级用
   并好的一次，下级做了也结束 W 的一段；这里没有权重表，不做"第一次自然发生那天"的丢段。
2. 落进的那一段如果被 W 自己直接的一次（并好的一次）结束，而且被取走的时刻早于这一次开始，这一次就是被提醒才做的。
3. 标打在并好的那一次的第一条上（并好的一次只看第一条的标记）；别的事一律不标，进来的标记不留。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime

from habitus.scene.weights.gate_facts import place_said
from habitus.scene.weights.gate_model import SaidMoment
from habitus.scene.weights.model import Event
from habitus.scene.weights.moments import Occurrence, day_order, ends_segment, finish_moments, merge_events, word_day

#: 每天 → 每件事 → 这件事那一天"说了"的（到线时刻, 被取走的时刻），按流水的先后。
SaidByDay = Mapping[date, Mapping[str, Sequence[SaidMoment]]]


def word_segments(word: str, ordered: Sequence[Occurrence]) -> list[tuple[datetime, datetime, Occurrence | None]]:
    """``word`` 这一天的段 (开段, 结束, 结束它的那一次)，段号从 1 起按先后；最后一段到当天结束、没有结束它的那一次。

    ``ordered`` 是这一天并好的事、已按当天的顺序排（和 ``cut_word_day`` 收的同一份）。"""

    chain = word_day(word, ordered)
    found: list[tuple[datetime, datetime, Occurrence | None]] = []
    opened = chain[0].started_at
    for item, finish in zip(chain, finish_moments(chain), strict=True):
        if item.word is not None and ends_segment(word, item):
            found.append((opened, item.started_at, item))
            opened = finish
    found.append((opened, max(item.last_seen for item in chain), None))
    return found


def reminded_occurrences(word: str, ordered: Sequence[Occurrence], said: Sequence[SaidMoment]) -> list[Occurrence]:
    """``word`` 这一天被提醒才做的那几次（并好的）。"""

    segments = word_segments(word, ordered)
    spans = [(number, opened, ended) for number, (opened, ended, _) in enumerate(segments, start=1)]
    placed, _ = place_said(spans, said)
    found = []
    for number, (_, taken) in placed.items():
        closer = segments[number - 1][2]
        if closer is not None and closer.word == word and taken < closer.started_at:
            found.append(closer)
    return found


def mark_reminded(events: Sequence[Event], said: SaidByDay, *, window_seconds: int) -> tuple[Event, ...]:
    """``events`` 是这条 lane 的事（全部历史，跨午夜并成一次要用前后的）；``window_seconds`` 是并成一次的窗口。

    出去的事和进来的一一对应、顺序不变，只有 ``reminded`` 按上面的规矩重定。"""

    by_day: dict[date, list[Occurrence]] = {}
    for item in merge_events(events, window_seconds=window_seconds):
        by_day.setdefault(item.day, []).append(item)
    firsts: set[tuple[str | None, datetime, datetime]] = set()
    for day, words in said.items():
        if day not in by_day:
            continue
        ordered = day_order(by_day[day])
        for word, moments in words.items():
            for closer in reminded_occurrences(word, ordered, moments):
                first = closer.members[0]
                firsts.add((first.word, first.started_at, first.last_seen))
    marked: set[int] = set()
    for index, event in enumerate(events):
        key = (event.word, event.started_at, event.last_seen)
        if key in firsts:
            firsts.discard(key)
            marked.add(index)
    return tuple(replace(event, reminded=index in marked) for index, event in enumerate(events))


__all__ = ["SaidByDay", "mark_reminded", "reminded_occurrences", "word_segments"]
