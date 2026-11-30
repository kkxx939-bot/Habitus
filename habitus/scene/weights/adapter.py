"""把事件序列、日历、上下级转成这个包的纯值。包里只有这一处认识 ``SeriesRecord``、``SeriesGap``。

- 「表外」「待定」（``classified`` 为假）是没选上词的事：词是 ``None``，不带上级、不算被提醒。
- 上下级由调用方以普通映射给：词 → 它在用的上级们（停用的上级调用方已经去掉）。
- ``SeriesGap`` 没有 lane（哪条都看不见），给要的那条 lane 抄一份；三种空白一样扣。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import date

from habitus.conditions import DayTypeCalendar
from habitus.scene.weights.model import DayCalendar, Event, LaneHistory, Unseen
from habitus.series.model import EventSeries, SeriesGap, SeriesRecord


def events_of(records: Sequence[SeriesRecord], *, parents: Mapping[str, Collection[str]]) -> tuple[Event, ...]:
    found = []
    for record in records:
        word = record.kind_token if record.classified else None
        above = () if word is None else tuple(sorted({item for item in parents.get(word, ()) if item != word}))
        found.append(
            Event(
                word=word,
                lane=record.lane,
                day=record.day,
                started_at=record.started_at,
                last_seen=record.last_observed_at,
                reminded=record.reminded and word is not None,
                parents=above,
            )
        )
    return tuple(found)


def unseen_of(gaps: Sequence[SeriesGap], *, lane: str) -> tuple[Unseen, ...]:
    return tuple(Unseen(lane=lane, started_at=gap.started_at, ended_at=gap.ended_at) for gap in gaps)


def day_calendar(day: date, calendar: DayTypeCalendar) -> DayCalendar:
    kind = calendar.day_type(day)
    return DayCalendar(day=day, day_type=None if kind is None else kind.value)


def lane_history(
    series: EventSeries, *, lane: str, parents: Mapping[str, Collection[str]], calendar: DayTypeCalendar
) -> LaneHistory:
    """一份序列里一条 lane 的历史；有事的日子各取一份日历。"""

    events = events_of([record for record in series.records if record.lane == lane], parents=parents)
    days = sorted({event.day for event in events})
    return LaneHistory(
        lane=lane,
        events=events,
        unseen=unseen_of(series.gaps, lane=lane),
        calendars={day: day_calendar(day, calendar) for day in days},
    )


__all__ = ["day_calendar", "events_of", "lane_history", "unseen_of"]
