"""哪一次算"被提醒才做的"（裁定 130，纯函数）：一条 lane 的事 + 每天每件事"说了"的（到线时刻, 被取走的时刻）→ 标好的事。

一件事 W 某一天：
1. 这一天 W 的每条"说了"按到线时刻落到 W 这一天的段上，落法和晚上算账同一份（``gate_facts.place_said_indexed``：开段不晚于到线
   时刻的最后一段；每段只认先落进来的那条；一开段就结束的段不挂）。段和 ``cut_word_day`` 切的同一种：W 自己、它的下级用
   并好的一次，下级做了也结束 W 的一段；这里没有权重表，不做"第一次自然发生那天"的丢段。
2. 落进的那一段如果被 W 自己直接的一次（并好的一次）结束，而且被取走的时刻早于这一次开始，这一次就是被提醒才做的。
3. 标打在并好的那一次的第一条上（并好的一次只看第一条的标记）；别的事一律不标，进来的标记不留。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime

from habitus.scene.weights.gate_facts import landing, place_said_indexed
from habitus.scene.weights.gate_model import SaidFeedback, SaidMoment, resolve_feedback
from habitus.scene.weights.model import Answer, Event
from habitus.scene.weights.moments import Occurrence, day_order, ends_segment, merge_events, word_day

#: 每天 → 每件事 → 这件事那一天"说了"的（到线时刻, 被取走的时刻），按流水的先后。
SaidByDay = Mapping[date, Mapping[str, Sequence[SaidMoment]]]
#: 每天 → 每件事 → 与 ``SaidByDay`` 同下标对齐的显式反馈序列。
FeedbackByDay = Mapping[date, Mapping[str, Sequence[Sequence[SaidFeedback]]]]


def word_segments(word: str, ordered: Sequence[Occurrence]) -> list[tuple[datetime, datetime, Occurrence | None]]:
    """``word`` 这一天的段 (开段, 结束, 结束它的那一次)，段号从 1 起按先后；最后一段到当天结束、没有结束它的那一次。

    ``ordered`` 是这一天并好的事、已按当天的顺序排（与 ``cut_word_day`` 的 ``NoLeak_B`` 因果边界严格一致）。"""

    chain = word_day(word, ordered)
    if not chain:
        return []
    targets = sorted(
        (item for item in chain if item.word is not None and ends_segment(word, item)),
        key=lambda item: (item.started_at.astimezone(UTC), item.last_seen.astimezone(UTC), item.word or ""),
    )
    opened = min(chain, key=lambda item: item.started_at.astimezone(UTC)).started_at
    day_end = max(chain, key=lambda item: item.last_seen.astimezone(UTC)).last_seen
    found: list[tuple[datetime, datetime, Occurrence | None]] = []
    count = len(targets)
    for index, target in enumerate(targets):
        found.append((opened, target.started_at, target))
        if index + 1 < count:
            next_start = targets[index + 1].started_at
            raw_next = (
                target.last_seen if target.last_seen.astimezone(UTC) <= next_start.astimezone(UTC) else next_start
            )
        else:
            raw_next = target.last_seen
        opened = raw_next if raw_next.astimezone(UTC) >= opened.astimezone(UTC) else opened
    found.append((opened, day_end, None))
    return found


def reminded_occurrences(
    word: str,
    ordered: Sequence[Occurrence],
    said: Sequence[SaidMoment],
    *,
    feedback: Sequence[Sequence[SaidFeedback]] | None = None,
) -> list[Occurrence]:
    """``word`` 这一天被提醒才做的那几次（并好的）。收到有效「负」或「已做」反馈的提醒不标被提醒（还给自然率）。"""

    segments = word_segments(word, ordered)
    spans = [(number, opened, ended) for number, (opened, ended, _) in enumerate(segments, start=1)]
    placed, _ = place_said_indexed(spans, said)
    found = []
    for number, (index, (_, taken)) in placed.items():
        closer = segments[number - 1][2]
        if closer is None or closer.word != word or taken.astimezone(UTC) >= closer.started_at.astimezone(UTC):
            continue
        responses = feedback[index] if feedback is not None and index < len(feedback) else ()
        effective = resolve_feedback(responses, behavior_done=Answer.DONE, ended_at=closer.started_at)
        if effective is not None and effective.polarity in ("负", "已做"):
            continue
        found.append(closer)
    return found


def already_done_segments(
    events: Sequence[Event],
    said: SaidByDay,
    feedback: FeedbackByDay,
    *,
    window_seconds: int,
) -> frozenset[tuple[date, str, int]]:
    """收到有效「已做」反馈（且未发生取走撞车，含 0 宽末段）的 ``(日子, 词, 段号)`` 集合，供训练侧将对应段答案屏蔽为 ``UNKNOWN``。"""

    by_day: dict[date, list[Occurrence]] = {}
    for item in merge_events(events, window_seconds=window_seconds):
        by_day.setdefault(item.day, []).append(item)
    found: set[tuple[date, str, int]] = set()
    for day, words in said.items():
        if day not in by_day:
            continue
        ordered = day_order(by_day[day])
        day_fb = feedback.get(day, {})
        for word, moments in words.items():
            word_fb = day_fb.get(word, ())
            if not word_fb:
                continue
            segments = word_segments(word, ordered)
            opened = [(number, start) for number, (start, _, _) in enumerate(segments, start=1)]
            for index, (reached, taken) in enumerate(moments):
                if index >= len(word_fb) or not word_fb[index]:
                    continue
                number = landing(opened, reached)
                if number is None:
                    continue
                _, ended, closer = segments[number - 1]
                if closer is not None and closer.word == word:
                    if taken.astimezone(UTC) >= closer.started_at.astimezone(UTC):
                        continue
                    answer = Answer.DONE
                else:
                    answer = Answer.UNKNOWN if closer is not None else Answer.NOT_DONE
                effective = resolve_feedback(word_fb[index], behavior_done=answer, ended_at=ended)
                if effective is not None and effective.polarity == "已做":
                    found.add((day, word, number))
    return frozenset(found)


def mark_reminded(
    events: Sequence[Event],
    said: SaidByDay,
    *,
    window_seconds: int,
    feedback: FeedbackByDay | None = None,
) -> tuple[Event, ...]:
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
        day_fb = None if feedback is None else feedback.get(day)
        for word, moments in words.items():
            word_fb = None if day_fb is None else day_fb.get(word)
            for closer in reminded_occurrences(word, ordered, moments, feedback=word_fb):
                first = closer.members[0]
                firsts.add((first.word, first.started_at.astimezone(UTC), first.last_seen.astimezone(UTC)))
    marked: set[int] = set()
    for index, event in enumerate(events):
        key = (event.word, event.started_at.astimezone(UTC), event.last_seen.astimezone(UTC))
        if key in firsts:
            firsts.discard(key)
            marked.add(index)
    return tuple(replace(event, reminded=index in marked) for index, event in enumerate(events))


__all__ = [
    "FeedbackByDay",
    "SaidByDay",
    "already_done_segments",
    "mark_reminded",
    "reminded_occurrences",
    "word_segments",
]
