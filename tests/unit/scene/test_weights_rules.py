from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, timedelta

import pytest

from habitus.conditions import LocalCalendar
from habitus.scene.weights import (
    Answer,
    DayCalendar,
    Event,
    LaneHistory,
    Segment,
    WeightsConfig,
    WeightsError,
    cut_day,
    day_calendar,
    events_of,
    lane_segments,
    open_segments,
    read_moment,
    train_table,
    unseen_of,
)
from habitus.scene.weights.moments import finish_moments, merge_events
from habitus.series.model import SeriesGap, SeriesRecord
from tests.unit.temporal.fixtures import LANE, at, gap, record, series

D1 = date(2026, 3, 2)
D0 = D1 - timedelta(days=1)
DONE, NOT_DONE, UNKNOWN = Answer.DONE, Answer.NOT_DONE, Answer.UNKNOWN
CONFIG = WeightsConfig(
    merge_window_seconds=2700,
    gap_bands=(1, 8, 17, 33),
    learn_reminded=False,
)
D1_OPENING = [("自己昨天做过",), ("自己离上次", "昨天"), ("周几", "周一"), ("日型", "工作日")]
REACHED = ("自己今天做过", "已经到了平时")


def T(clock: str, day: date = D1) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return at(day, hour, minute)


def E(word: str | None, start: str, end: str | None = None, *, day: date = D1, reminded: bool = False) -> SeriesRecord:
    begin, finish = T(start, day), T(end or start, day)
    if finish < begin:
        finish += timedelta(days=1)
    minutes = int((finish - begin).total_seconds() // 60)
    if word is not None:
        return record(begin, word, reminded=reminded, minutes=minutes)
    return SeriesRecord(
        uri=f"occ:s-表外/{begin.isoformat()}",
        name="表外",
        day=begin.date(),
        started_at=begin,
        last_observed_at=finish,
        kind_token="s-表外",
        lane=LANE,
        classified=False,
        reminded=False,
        summary="表外",
    )


def lane(
    records: Sequence[SeriesRecord],
    *,
    gaps: Sequence[SeriesGap] = (),
    parents: Mapping[str, Sequence[str]] | None = None,
    day_type: str | None = "工作日",
) -> LaneHistory:
    cutoff = max(item.day for item in records) + timedelta(days=1)
    found = series(list(records), cutoff=cutoff, gaps=list(gaps))
    events = tuple(
        replace(event, reminded=item.reminded and item.classified)
        for event, item in zip(events_of(found.records, parents=parents or {}), found.records, strict=True)
    )
    days = {event.day for event in events}
    return LaneHistory(
        lane=LANE,
        events=events,
        unseen=unseen_of(found.gaps, lane=LANE),
        calendars={day: DayCalendar(day=day, day_type=day_type) for day in days},
    )


def did_before(*records: SeriesRecord, word: str = "w") -> list[SeriesRecord]:
    return [E(word, "9:00", day=D0), *records]


def raw_lane(events: Sequence[Event]) -> LaneHistory:
    return LaneHistory(
        lane=LANE,
        events=tuple(events),
        unseen=(),
        calendars={event.day: DayCalendar(day=event.day, day_type="工作日") for event in events},
    )


def event(word: str, start: str, *, parents: tuple[str, ...] = ()) -> Event:
    moment = T(start)
    return Event(word=word, lane=LANE, day=D1, started_at=moment, last_seen=moment, parents=parents)


def cut(history: LaneHistory, word: str, day: date) -> list[Segment]:
    through = max(history.calendars)
    return [segment for segment in lane_segments(history, CONFIG, through=through).get(word, ()) if segment.day == day]


def clock(moment: datetime | None) -> str:
    assert moment is not None
    return moment.strftime("%H:%M")


def shape(segments: Sequence[Segment]) -> list[tuple]:
    return [
        (
            item.number,
            item.answer,
            clock(item.started_at),
            clock(item.ended_at),
            [(clock(moment.at), list(moment.new)) for moment in item.moments],
        )
        for item in segments
    ]


def test_merging_chains_by_start_within_the_window() -> None:
    history = lane([E("w", "9:00", "9:05"), E("w", "9:40", "9:41"), E("w", "10:20", "10:30"), E("w", "11:10")])
    found = merge_events(history.events, window_seconds=2700)
    assert [(clock(item.started_at), clock(item.last_seen)) for item in found] == [
        ("09:00", "10:30"),
        ("11:10", "11:10"),
    ]


def test_merging_runs_across_midnight_and_belongs_to_the_start_day() -> None:
    d2 = D1 + timedelta(days=1)
    history = lane(did_before(E("A", "23:00"), E("w", "23:50"), E("w", "0:20", day=d2), E("A", "8:00", day=d2)))
    assert shape(cut(history, "w", D1)) == [
        (1, DONE, "23:00", "23:50", [("23:00", D1_OPENING), ("23:00", [("今天做过", "A")])]),
        (2, NOT_DONE, "00:20", "00:20", [("00:20", [("自己今天做过", "已经到了平时")])]),
    ]
    second = cut(history, "w", d2)
    assert [(item.number, item.answer, len(item.moments)) for item in second] == [(1, NOT_DONE, 2)]
    assert ("自己昨天做过",) in second[0].moments[0].new


def test_merging_ignores_reminders_and_follows_the_first_record() -> None:
    first = merge_events(lane([E("w", "9:00", reminded=True), E("w", "9:30")]).events, window_seconds=2700)
    second = merge_events(lane([E("w", "9:00"), E("w", "9:30", reminded=True)]).events, window_seconds=2700)
    assert [(clock(item.last_seen), item.reminded) for item in first] == [("09:30", True)]
    assert [(clock(item.last_seen), item.reminded) for item in second] == [("09:30", False)]


def test_overlapped_non_target_events_finish_at_their_own_last_seen_in_monotonic_order() -> None:
    history = lane(did_before(E("A", "9:00", "9:30"), E("B", "9:10", "9:20"), E("w", "10:00", "10:05")))
    assert shape(cut(history, "w", D1)) == [
        (
            1,
            DONE,
            "09:00",
            "10:00",
            [("09:00", D1_OPENING), ("09:20", [("今天做过", "B")]), ("09:30", [("今天做过", "A")])],
        ),
        (2, NOT_DONE, "10:05", "10:05", [("10:05", [("自己今天做过", "已经到了平时")])]),
    ]


def test_another_word_appears_once_per_segment_and_a_new_segment_starts_clean() -> None:
    history = lane(did_before(E("A", "8:00"), E("A", "9:00"), E("w", "10:00"), E("A", "11:00"), E("B", "12:00")))
    segments = cut(history, "w", D1)
    assert shape(segments) == [
        (1, DONE, "08:00", "10:00", [("08:00", D1_OPENING), ("08:00", [("今天做过", "A")])]),
        (
            2,
            NOT_DONE,
            "10:00",
            "12:00",
            [
                ("10:00", [("自己今天做过", "已经到了平时")]),
                ("11:00", [("今天做过", "A")]),
                ("12:00", [("今天做过", "B")]),
            ],
        ),
    ]
    assert segments[1].moments[1].present == (("自己今天做过", "已经到了平时"), ("今天做过", "A"))


def test_two_events_finishing_at_the_same_instant_are_two_moments() -> None:
    history = lane(did_before(E("A", "9:00"), E("B", "9:00"), E("w", "9:30")))
    assert shape(cut(history, "w", D1))[0][4] == [
        ("09:00", D1_OPENING),
        ("09:00", [("今天做过", "A")]),
        ("09:00", [("今天做过", "B")]),
    ]


def test_events_without_a_word_bound_the_day_but_are_neither_cut_nor_signals() -> None:
    history = lane(
        did_before(
            E(None, "7:30", "7:40"), E("A", "9:00", "9:30"), E(None, "9:10"), E("w", "10:00"), E(None, "12:00", "12:30")
        )
    )
    assert shape(cut(history, "w", D1)) == [
        (1, DONE, "07:30", "10:00", [("07:30", D1_OPENING), ("09:30", [("今天做过", "A")])]),
        (2, NOT_DONE, "10:00", "12:30", [("10:00", [("自己今天做过", "已经到了平时")])]),
    ]
    assert cut(lane([E(None, "7:30", "7:40"), E("A", "9:00")]), "w", D1) == []


def test_when_the_last_event_is_the_word_an_empty_last_segment_is_not_done() -> None:
    history = lane(did_before(E("A", "9:00"), E("w", "10:00", "10:05")))
    assert shape(cut(history, "w", D1)) == [
        (1, DONE, "09:00", "10:00", [("09:00", D1_OPENING), ("09:00", [("今天做过", "A")])]),
        (2, NOT_DONE, "10:05", "10:05", [("10:05", [("自己今天做过", "已经到了平时")])]),
    ]


UNKNOWN_SECOND_SEGMENT_PRESENCE = {
    ("自己昨天做过",): (1, 1),
    ("自己离上次", "昨天"): (1, 1),
    ("周几", "周一"): (1, 1),
    ("日型", "工作日"): (1, 1),
    ("自己今天做过", "已经到了平时"): (2, 0),
    ("今天做过", "B"): (1, 0),
}


def test_a_reminded_occurrence_makes_the_segment_unknown_and_still_counts() -> None:
    history = lane(did_before(E("w", "8:00"), E("A", "9:00"), E("w", "10:00", reminded=True), E("B", "11:00")))
    segments = cut(history, "w", D1)
    assert shape(segments) == [
        (1, DONE, "08:00", "08:00", [("08:00", D1_OPENING)]),
        (
            2,
            UNKNOWN,
            "08:00",
            "10:00",
            [("08:00", [("自己今天做过", "已经到了平时")]), ("09:00", [("今天做过", "A")])],
        ),
        (
            3,
            NOT_DONE,
            "10:00",
            "11:00",
            [("10:00", [("自己今天做过", "已经到了平时")]), ("11:00", [("今天做过", "B")])],
        ),
    ]
    assert [item.done_before for item in segments] == [0, 1, 2]
    table = train_table(history, CONFIG, through=D1)
    assert (table.words["w"].usual_per_day, table.words["w"].last_day, table.words["w"].natural_count) == (1.5, D1, 2)
    assert dict(table.words["w"].presence) == UNKNOWN_SECOND_SEGMENT_PRESENCE


def test_a_child_occurrence_makes_the_parent_segment_unknown_and_is_not_a_signal_for_it() -> None:
    records = [E("w", "7:00", day=D0), E("x", "7:30", day=D0)]
    records += [E("w", "8:00"), E("A", "9:00"), E("x", "10:00"), E("B", "12:00")]
    history = lane(records, parents={"x": ["w"]})
    assert shape(cut(history, "w", D1)) == [
        (1, DONE, "08:00", "08:00", [("08:00", D1_OPENING)]),
        (
            2,
            UNKNOWN,
            "08:00",
            "10:00",
            [("08:00", [("自己今天做过", "还没到平时")]), ("09:00", [("今天做过", "A")])],
        ),
        (
            3,
            NOT_DONE,
            "10:00",
            "12:00",
            [("10:00", [("自己今天做过", "已经到了平时")]), ("12:00", [("今天做过", "B")])],
        ),
    ]
    table = train_table(history, CONFIG, through=D1)
    assert table.words["w"].usual_per_day == 2.0
    assert table.words["w"].recent_days == (D0, D1)
    assert dict(table.words["w"].presence) == UNKNOWN_SECOND_SEGMENT_PRESENCE
    x = cut(history, "x", D1)
    assert shape(x)[0][4] == [
        ("08:00", D1_OPENING),
        ("08:00", [("今天做过", "w")]),
        ("09:00", [("今天做过", "A")]),
    ]
    assert [item.answer for item in x] == [DONE, NOT_DONE]


def test_only_active_parents_collect_child_occurrences() -> None:
    records = [E("运动", "7:00", day=D0), E("健身", "7:30", day=D0)]
    records += [E("运动", "8:00"), E("健身", "8:30"), E("跑步", "9:00"), E("A", "10:00")]
    history = lane(records, parents={"跑步": ["运动", "跑步"]})
    assert [event.parents for event in history.events if event.word == "跑步"] == [("运动",)]
    assert [item.answer for item in cut(history, "运动", D1)] == [DONE, UNKNOWN, NOT_DONE]
    fitness = cut(history, "健身", D1)
    assert [item.answer for item in fitness] == [DONE, NOT_DONE]
    assert ("今天做过", "跑步") in fitness[1].signals


def test_no_segments_before_the_first_natural_occurrence() -> None:
    d2, d3, d4 = D1 + timedelta(days=1), D1 + timedelta(days=2), D1 + timedelta(days=3)
    records = [
        E("w", "9:00", reminded=True),
        E("A", "10:00"),
        E("A", "9:00", day=d2),
        E("A", "8:00", day=d3),
        E("w", "9:00", day=d3),
        E("A", "8:00", day=d4),
        E("w", "9:00", day=d4),
    ]
    history = lane(records)
    segments = lane_segments(history, CONFIG, through=d4)["w"]
    assert [(item.day, item.number, item.answer) for item in segments] == [
        (d3, 2, NOT_DONE),
        (d4, 1, DONE),
        (d4, 2, NOT_DONE),
    ]
    assert list(segments[1].moments[0].new) == [
        ("自己昨天做过",),
        ("自己前2–7天做过",),
        ("自己离上次", "昨天"),
        ("周几", "周四"),
        ("日型", "工作日"),
    ]


def test_on_the_first_natural_day_segments_start_after_the_first_own_occurrence() -> None:
    d3, d4 = D1 + timedelta(days=2), D1 + timedelta(days=3)
    records = [
        E("w", "9:00", reminded=True),
        E("w", "8:00", day=d3, reminded=True),
        E("A", "8:30", day=d3),
        E("w", "9:00", day=d3),
        E("A", "10:00", day=d3),
        E("A", "8:00", day=d4),
        E("w", "9:00", day=d4),
    ]
    history = lane(records)
    segments = lane_segments(history, CONFIG, through=d4)["w"]
    assert [(item.day, item.number, item.answer, item.done_before) for item in segments] == [
        (d3, 3, NOT_DONE, 2),
        (d4, 1, DONE, 0),
        (d4, 2, NOT_DONE, 1),
    ]
    assert shape(cut(history, "w", d3)) == [
        (3, NOT_DONE, "09:00", "10:00", [("09:00", [REACHED]), ("10:00", [("今天做过", "A")])]),
    ]
    assert shape(cut(lane([E("w", "9:00"), E("A", "10:00")]), "w", D1)) == [
        (2, NOT_DONE, "09:00", "10:00", [("09:00", [REACHED]), ("10:00", [("今天做过", "A")])]),
    ]


def test_daytime_reading_on_the_first_natural_day_waits_for_the_first_own_occurrence() -> None:
    d2 = D1 + timedelta(days=1)
    history = lane(
        [E("w", "9:00", reminded=True), E("A", "8:00", day=d2), E("w", "9:00", day=d2), E("A", "10:00", day=d2)]
    )
    table = train_table(history, CONFIG, through=D1)
    assert table.words["w"].first_natural is None
    today = DayCalendar(day=d2, day_type="工作日")
    for until in ("8:00", "8:59"):
        upto = [item for item in history.events if item.day == d2 and item.started_at <= T(until, d2)]
        assert read_moment(table, upto, today, CONFIG, "w") is None
    after = read_moment(table, [item for item in history.events if item.day == d2], today, CONFIG, "w")
    assert after is not None and after.segment_number == 2
    assert after.present == (REACHED, ("今天做过", "A"))
    assert [item.number for item in cut_day(table, history.events, today, (), CONFIG)["w"]] == [2]


def test_another_word_counts_each_record_while_the_word_itself_stays_merged() -> None:
    history = lane([E("A", "9:00"), E("w", "9:20"), E("A", "9:40"), E("A", "10:20")])
    assert shape(cut(history, "w", D1)) == [
        (2, NOT_DONE, "09:20", "10:20", [("09:20", [REACHED]), ("09:40", [("今天做过", "A")])]),
    ]
    history = lane([E("w", "9:00"), E("A", "9:10"), E("w", "9:30"), E("A", "11:00")])
    assert shape(cut(history, "w", D1)) == [
        (2, NOT_DONE, "09:30", "11:00", [("09:30", [REACHED]), ("11:00", [("今天做过", "A")])]),
    ]
    assert train_table(history, CONFIG, through=D1).words["w"].usual_per_day == 1.0


def test_a_child_record_follows_the_parents_of_its_merged_occurrence() -> None:
    history = raw_lane(
        [event("w", "8:00"), event("x", "9:00", parents=("w",)), event("x", "9:20"), event("B", "12:00")]
    )
    assert shape(cut(history, "w", D1)) == [
        (2, UNKNOWN, "08:00", "09:00", [("08:00", [REACHED])]),
        (3, NOT_DONE, "09:20", "12:00", [("09:20", [REACHED]), ("12:00", [("今天做过", "B")])]),
    ]


def test_an_unknown_day_type_leaves_out_the_day_type_signal() -> None:
    history = lane(did_before(E("w", "9:00")), day_type=None)
    assert list(cut(history, "w", D1)[0].moments[0].new) == [
        ("自己昨天做过",),
        ("自己离上次", "昨天"),
        ("周几", "周一"),
    ]
    assert day_calendar(D1, LocalCalendar()) == DayCalendar(day=D1, day_type=None)


def test_gap_bands_and_the_days_before() -> None:
    assert [CONFIG.band_of(days) for days in (None, 1, 2, 8, 9, 17, 18, 33, 34)] == [
        "从没做过",
        "昨天",
        "2–8 天",
        "2–8 天",
        "9–17 天",
        "9–17 天",
        "18–33 天",
        "18–33 天",
        "更久",
    ]
    days = [D1 + timedelta(days=offset) for offset in range(4)]
    history = lane(
        [
            E("w", "9:00", day=days[0]),
            E("A", "9:00", day=days[1]),
            E("w", "9:00", day=days[2]),
            E("A", "9:00", day=days[3]),
        ]
    )
    assert list(cut(history, "w", days[3])[0].moments[0].new)[:3] == [
        ("自己昨天做过",),
        ("自己前2–7天做过",),
        ("自己离上次", "昨天"),
    ]


def test_reaching_the_usual_count_uses_the_median_of_earlier_days() -> None:
    days = [D1 + timedelta(days=offset) for offset in range(4)]
    records = [
        E("w", "8:00", day=days[0]),
        E("w", "10:00", day=days[0]),
        E("A", "8:00", day=days[1]),
        *(E("w", clock_, day=days[2]) for clock_ in ("8:00", "10:00", "12:00")),
        *(E("w", clock_, day=days[3]) for clock_ in ("8:00", "10:00", "12:00")),
    ]
    history = lane(records)
    assert train_table(history, CONFIG, through=days[0]).words["w"].usual_per_day == 2.0
    assert train_table(history, CONFIG, through=days[2]).words["w"].usual_per_day == 2.5
    first_day = cut(history, "w", days[0])
    assert first_day[0].number == 2 and first_day[0].moments[0].new == (("自己今天做过", "已经到了平时"),)
    assert [item.moments[0].new[-1] for item in cut(history, "w", days[3])[1:]] == [
        ("自己今天做过", "还没到平时"),
        ("自己今天做过", "还没到平时"),
        ("自己今天做过", "已经到了平时"),
    ]


def test_unseen_time_is_taken_out_of_the_last_segment() -> None:
    records = did_before(E("w", "8:00"), E("A", "9:00", "9:10"), E("B", "11:00"))
    assert [item.answer for item in cut(lane(records, gaps=[gap(T("9:30"), T("10:00"))]), "w", D1)] == [DONE, NOT_DONE]
    records = did_before(E("C", "9:30", "11:00"), E("w", "10:00"))
    gaps = [gap(T("10:00"), T("10:30")), gap(T("10:20"), T("11:30"))]
    found = cut(lane(records, gaps=gaps), "w", D1)
    assert [(item.answer, clock(item.started_at), clock(item.ended_at)) for item in found] == [
        (DONE, "09:30", "10:00"),
        (UNKNOWN, "10:00", "11:00"),
    ]
    overlapping = [gap(T("10:00"), T("10:40")), gap(T("10:10"), T("10:50"))]
    assert [item.answer for item in cut(lane(records, gaps=overlapping), "w", D1)] == [DONE, NOT_DONE]
    history = lane(records, gaps=gaps)
    assert {span.lane for span in history.unseen} == {LANE}
    other = LaneHistory(
        lane=LANE,
        events=history.events,
        unseen=(),
        calendars=history.calendars,
    )
    assert [item.answer for item in cut(other, "w", D1)] == [DONE, NOT_DONE]


def test_daytime_reading_uses_the_same_cut_and_skips_words_never_done_naturally() -> None:
    d2 = D1 + timedelta(days=1)
    history = lane(
        [E("w", "8:00"), E("A", "9:00"), E("v", "9:30", reminded=True), E("A", "8:00", day=d2), E("w", "9:00", day=d2)]
    )
    table = train_table(history, CONFIG, through=D1)
    today = DayCalendar(day=d2, day_type="工作日")
    morning = [event for event in history.events if event.day == d2 and event.started_at <= T("8:00", d2)]
    reading = read_moment(table, morning, today, CONFIG, "w")
    entry = table.words["w"]
    assert reading is not None and reading.segment_number == 1 and reading.new == (("今天做过", "A"),)
    assert reading.without_new == entry.confidence(
        reading.present[:-1], at=reading.at, day=d2, segment_number=1, survival_beta=table.survival_beta
    )
    assert reading.confidence == entry.confidence(
        reading.present, at=reading.at, day=d2, segment_number=1, survival_beta=table.survival_beta
    )
    after = read_moment(table, history.events, today, CONFIG, "w")
    assert after is not None and after.segment_number == 2 and after.new == after.present
    assert after.present == (("自己今天做过", "已经到了平时"),)
    assert after.without_new == entry.confidence(
        (), at=after.at, day=d2, segment_number=2, survival_beta=table.survival_beta
    )
    assert read_moment(table, history.events, today, CONFIG, "v") is None
    assert read_moment(table, history.events, today, CONFIG, "不在表里") is None
    assert cut_day(table, history.events, today, (), CONFIG)["w"] == tuple(cut(history, "w", d2))
    with pytest.raises(WeightsError):
        read_moment(table, history.events, DayCalendar(day=D1, day_type="工作日"), CONFIG, "w")


def test_a_table_never_looks_at_its_cutoff_day_or_later() -> None:
    days = [D1 + timedelta(days=offset) for offset in range(5)]
    records = [
        E(word, clock_, day=day) for day in days for word, clock_ in (("A", "8:00"), ("w", "9:00"), ("B", "21:00"))
    ]
    records += [E("w", "23:50", day=days[2]), E("w", "0:10", day=days[3])]
    full = lane(records)
    for through in days[:-1]:
        early = lane([item for item in records if item.day <= through])
        assert train_table(full, CONFIG, through=through) == train_table(early, CONFIG, through=through)


def test_config_rejects_bad_values() -> None:
    for bad in (
        {"l2": 0.0},
        {"bias_l2": -0.1},
        {"decay_gamma": 0.0},
        {"decay_gamma": 1.1},
        {"ccd_sweeps": 0},
        {"merge_window_seconds": -1},
        {"gap_bands": ()},
        {"gap_bands": (2, 8)},
        {"gap_bands": (1, 8, 8)},
        {"survival_buckets": 0},
        {"survival_beta": -0.1},
        {"survival_prior_strength": -0.1},
        {"survival_dirichlet_eps": 0.0},
    ):
        values: dict[str, object] = {
            "l2": 4.0,
            "bias_l2": 0.25,
            "decay_gamma": 0.93,
            "ccd_sweeps": 30,
            "merge_window_seconds": 2700,
            "gap_bands": (1, 8, 17, 33),
            "survival_buckets": 6,
            "survival_beta": 0.6,
            "survival_prior_strength": 5.0,
            "survival_dirichlet_eps": 0.05,
            "learn_reminded": False,
        } | bad
        with pytest.raises(WeightsError):
            WeightsConfig(**values)  # type: ignore[arg-type]
    other = replace(CONFIG, ccd_sweeps=1, merge_window_seconds=0, gap_bands=(1, 6, 7))
    assert other.band_of(7) == "7 天"
    assert replace(CONFIG, survival_beta=0.0).survival_beta == 0.0


def test_parallel_overlapping_turns_have_zero_future_leakage() -> None:
    base_history = lane(did_before(E("A", "9:00", "9:30"), E("w", "10:00", "10:05")))
    table = train_table(base_history, CONFIG, through=D0)
    calendar = DayCalendar(day=D1, day_type="工作日")
    base_events = [item for item in base_history.events if item.day == D1]
    base_prefix = [
        (moment.at, moment.present)
        for moment in cut_day(table, base_events, calendar, (), CONFIG)["w"][0].moments
        if moment.at <= T("9:30")
    ]
    assert base_prefix == [
        (T("9:00"), tuple(D1_OPENING)),
        (T("9:30"), (*D1_OPENING, ("今天做过", "A"))),
    ]

    mutated = lane(
        did_before(
            E("A", "9:00", "9:30"),
            E("B", "9:10", "9:45"),
            E(None, "9:15", "9:50"),
            E("C", "9:20", "11:00"),
            E("w", "10:00", "10:05"),
        )
    )
    mut_events = [item for item in mutated.events if item.day == D1]
    mut_prefix = [
        (moment.at, moment.present)
        for moment in cut_day(table, mut_events, calendar, (), CONFIG)["w"][0].moments
        if moment.at <= T("9:30")
    ]
    assert mut_prefix == base_prefix

    daytime_930 = open_segments(table, [item for item in mut_events if item.last_seen <= T("9:30")], calendar, CONFIG)
    assert [(m.at, m.present) for m in daytime_930["w"].moments] == base_prefix
    reading_930 = read_moment(
        table, [item for item in mut_events if item.last_seen <= T("9:30")], calendar, CONFIG, "w"
    )
    assert reading_930 is not None and (reading_930.at, reading_930.present) == base_prefix[-1]


def test_noleak_b_blocks_cross_segment_stale_overlap_from_injecting_today_did() -> None:
    history = lane(
        did_before(
            E("A", "9:00", "10:00"),
            E("w", "9:30", "9:31"),
            E("C", "9:31", "9:40"),
            E("B", "10:15", "10:16"),
        )
    )
    segments = cut(history, "w", D1)
    assert shape(segments) == [
        (1, DONE, "09:00", "09:30", [("09:00", D1_OPENING)]),
        (
            2,
            NOT_DONE,
            "09:31",
            "10:16",
            [
                ("09:31", [REACHED]),
                ("09:40", [("今天做过", "C")]),
                ("10:16", [("今天做过", "B")]),
            ],
        ),
    ]
    assert ("今天做过", "A") not in segments[0].signals
    assert ("今天做过", "A") not in segments[1].signals

    table = train_table(history, CONFIG, through=D0)
    calendar = DayCalendar(day=D1, day_type="工作日")
    day_events = [item for item in history.events if item.day == D1]
    assert cut_day(table, day_events, calendar, (), CONFIG)["w"] == tuple(segments)
    live = read_moment(table, [item for item in day_events if item.last_seen <= T("10:00")], calendar, CONFIG, "w")
    assert live is not None and ("今天做过", "A") not in live.present and ("今天做过", "C") in live.present


def test_overlapping_targets_close_a_zero_width_monotonic_segment() -> None:
    records = [E("w", "7:00", day=D0), E("x", "7:30", day=D0)]
    records += [
        E("O", "8:00", "8:05"),
        E("w", "9:00", "9:30"),
        E("A", "9:05", "9:08"),
        E("x", "9:10", "9:20"),
        E("B", "9:40", "9:45"),
    ]
    segments = cut(lane(records, parents={"x": ["w"]}), "w", D1)
    assert shape(segments) == [
        (1, DONE, "08:00", "09:00", [("08:00", D1_OPENING), ("08:05", [("今天做过", "O")])]),
        (2, UNKNOWN, "09:10", "09:10", [("09:10", [("自己今天做过", "还没到平时")])]),
        (3, NOT_DONE, "09:20", "09:45", [("09:20", [REACHED]), ("09:45", [("今天做过", "B")])]),
    ]


def test_v3_feature_set_drops_day_of_month_and_keeps_finish_moments_export() -> None:
    history = lane(did_before(E("A", "8:00", "8:05"), E("w", "9:00", "9:05"), E("B", "10:00", "10:05")))
    table = train_table(history, CONFIG, through=D1)
    kinds = {signal[0] for signal in table.words["w"].presence}
    assert kinds >= {
        "自己昨天做过",
        "自己离上次",
        "周几",
        "日型",
        "今天做过",
        "自己今天做过",
    }
    assert "几号" not in kinds and "今天过了" not in kinds
    ordered = merge_events(history.events, window_seconds=CONFIG.merge_window_seconds)
    assert len(finish_moments(ordered)) == len(ordered)
