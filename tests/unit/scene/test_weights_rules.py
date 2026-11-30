"""一个词的一天怎么切成段和时刻：每条规矩一个最小的例子（并成一次、交叠、一天开始与当天结束、被提醒、下级做了、
第一次自然发生之前、日型答不出、离上次的档、平时的次数、看不到的时段、停用的上级），外加白天读和"不看当天及以后"。

每个例子写清进来的事（钟点 +08:00）、应得的段（段号、答案、起、止）和每个时刻（钟点、新出现的信息）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta

import pytest

from habitus.conditions import LocalCalendar
from habitus.scene.weights import (
    Answer,
    DayCalendar,
    LaneHistory,
    Segment,
    WeightsConfig,
    WeightsError,
    cut_day,
    day_calendar,
    events_of,
    lane_segments,
    read_moment,
    train_table,
    unseen_of,
)
from habitus.scene.weights.moments import merge_events
from habitus.series.model import SeriesGap, SeriesRecord
from tests.unit.temporal.fixtures import LANE, at, gap, record, series

D1 = date(2026, 3, 2)  # 周一
DONE, NOT_DONE, UNKNOWN = Answer.DONE, Answer.NOT_DONE, Answer.UNKNOWN
CONFIG = WeightsConfig(step=0.1, passes=10, merge_window_seconds=2700, gap_bands=(1, 8, 17, 33))
FIRST_DAY_OPENING = [("自己离上次", "从没做过"), ("周几", "周一"), ("日型", "工作日"), ("几号", "2")]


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
    events = events_of(found.records, parents=parents or {})
    days = {event.day for event in events}
    return LaneHistory(
        lane=LANE,
        events=events,
        unseen=unseen_of(found.gaps, lane=LANE),
        calendars={day: DayCalendar(day=day, day_type=day_type) for day in days},
    )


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


# ── 并成一次 ──


def test_merging_chains_by_start_within_the_window() -> None:
    # 9:00、9:40、10:20（相邻都差 40 分钟）是一次；11:10 和 10:20 差 50 分钟，另一次
    history = lane([E("w", "9:00", "9:05"), E("w", "9:40", "9:41"), E("w", "10:20", "10:30"), E("w", "11:10")])
    found = merge_events(history.events, window_seconds=2700)
    assert [(clock(item.started_at), clock(item.last_seen)) for item in found] == [
        ("09:00", "10:30"),
        ("11:10", "11:10"),
    ]


def test_merging_runs_across_midnight_and_belongs_to_the_start_day() -> None:
    d2 = D1 + timedelta(days=1)
    history = lane([E("A", "23:00"), E("w", "23:50"), E("w", "0:20", day=d2), E("A", "8:00", day=d2)])
    # 第一天：w 那一次的最后所见到了第二天 0:20，当天结束也就是 0:20
    assert shape(cut(history, "w", D1)) == [
        (1, DONE, "23:00", "23:50", [("23:00", FIRST_DAY_OPENING), ("23:00", [("今天做过", "A")])]),
        (2, NOT_DONE, "00:20", "00:20", [("00:20", [("自己今天做过", "已经到了平时")])]),
    ]
    # 第二天：0:20 那条已经并进前一天，第二天没有 w，一段到底，开头看到"昨天做过"
    second = cut(history, "w", d2)
    assert [(item.number, item.answer, len(item.moments)) for item in second] == [(1, NOT_DONE, 2)]
    assert ("自己昨天做过",) in second[0].moments[0].new


def test_merging_ignores_reminders_and_follows_the_first_record() -> None:
    first = merge_events(lane([E("w", "9:00", reminded=True), E("w", "9:30")]).events, window_seconds=2700)
    second = merge_events(lane([E("w", "9:00"), E("w", "9:30", reminded=True)]).events, window_seconds=2700)
    assert [(clock(item.last_seen), item.reminded) for item in first] == [("09:30", True)]
    assert [(clock(item.last_seen), item.reminded) for item in second] == [("09:30", False)]


# ── 做完的那一刻、一天开始、"今天做过 X" ──


def test_an_overlapped_event_finishes_at_its_own_start() -> None:
    # A 9:00–9:30 和 B 9:10–9:20 交叠：A 做完那一刻取 A 的开始 9:00；B 9:20 做完（不晚于 w 10:00 开始）
    history = lane([E("A", "9:00", "9:30"), E("B", "9:10", "9:20"), E("w", "10:00", "10:05")])
    assert shape(cut(history, "w", D1)) == [
        (
            1,
            DONE,
            "09:00",
            "10:00",
            [("09:00", FIRST_DAY_OPENING), ("09:00", [("今天做过", "A")]), ("09:20", [("今天做过", "B")])],
        ),
        (2, NOT_DONE, "10:05", "10:05", [("10:05", [("自己今天做过", "已经到了平时")])]),
    ]


def test_another_word_appears_once_per_segment_and_a_new_segment_starts_clean() -> None:
    history = lane([E("A", "8:00"), E("A", "9:00"), E("w", "10:00"), E("A", "11:00"), E("B", "12:00")])
    segments = cut(history, "w", D1)
    assert shape(segments) == [
        (1, DONE, "08:00", "10:00", [("08:00", FIRST_DAY_OPENING), ("08:00", [("今天做过", "A")])]),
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
    history = lane([E("A", "9:00"), E("B", "9:00"), E("w", "9:30")])
    assert shape(cut(history, "w", D1))[0][4] == [
        ("09:00", FIRST_DAY_OPENING),
        ("09:00", [("今天做过", "A")]),
        ("09:00", [("今天做过", "B")]),
    ]


def test_events_without_a_word_bound_the_day_but_are_neither_cut_nor_signals() -> None:
    history = lane(
        [E(None, "7:30", "7:40"), E("A", "9:00", "9:30"), E(None, "9:10"), E("w", "10:00"), E(None, "12:00", "12:30")]
    )
    # 一天从没选上词的 7:30 开始、到它的 12:30 结束；A 和没选上词的 9:10 交叠，A 做完取它自己的开始 9:00
    assert shape(cut(history, "w", D1)) == [
        (1, DONE, "07:30", "10:00", [("07:30", FIRST_DAY_OPENING), ("09:00", [("今天做过", "A")])]),
        (2, NOT_DONE, "10:00", "12:30", [("10:00", [("自己今天做过", "已经到了平时")])]),
    ]
    # w 从没自然发生的日子不切
    assert cut(lane([E(None, "7:30", "7:40"), E("A", "9:00")]), "w", D1) == []


def test_when_the_last_event_is_the_word_an_empty_last_segment_is_not_done() -> None:
    history = lane([E("A", "9:00"), E("w", "10:00", "10:05")])
    assert shape(cut(history, "w", D1)) == [
        (1, DONE, "09:00", "10:00", [("09:00", FIRST_DAY_OPENING), ("09:00", [("今天做过", "A")])]),
        (2, NOT_DONE, "10:05", "10:05", [("10:05", [("自己今天做过", "已经到了平时")])]),
    ]


# ── 被提醒、下级做了 ──

# 下面两个例子里 w 的第 2 段都是不知道：第 1 段做了、第 3 段没做才算进去
UNKNOWN_SECOND_SEGMENT_PRESENCE = {
    ("自己离上次", "从没做过"): (1, 1),
    ("周几", "周一"): (1, 1),
    ("日型", "工作日"): (1, 1),
    ("几号", "2"): (1, 1),
    ("自己今天做过", "已经到了平时"): (1, 0),
    ("今天做过", "B"): (1, 0),
}


def test_a_reminded_occurrence_makes_the_segment_unknown_and_still_counts() -> None:
    history = lane([E("w", "8:00"), E("A", "9:00"), E("w", "10:00", reminded=True), E("B", "11:00")])
    segments = cut(history, "w", D1)
    assert shape(segments) == [
        (1, DONE, "08:00", "08:00", [("08:00", FIRST_DAY_OPENING)]),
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
    # 被提醒的也算做过、也算进当天几次；自然做过只数一次
    assert (table.words["w"].usual_per_day, table.words["w"].last_day, table.words["w"].natural_count) == (2.0, D1, 1)
    # 不知道的那一段不算进"在场过几段"：今天做过 A 只在第 2 段出现过，自己今天做过只数第 3 段
    assert dict(table.words["w"].presence) == UNKNOWN_SECOND_SEGMENT_PRESENCE


def test_a_child_occurrence_makes_the_parent_segment_unknown_and_is_not_a_signal_for_it() -> None:
    records = [E("w", "8:00"), E("A", "9:00"), E("x", "10:00"), E("B", "12:00")]
    history = lane(records, parents={"x": ["w"]})
    assert shape(cut(history, "w", D1)) == [
        (1, DONE, "08:00", "08:00", [("08:00", FIRST_DAY_OPENING)]),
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
            "12:00",
            [("10:00", [("自己今天做过", "已经到了平时")]), ("12:00", [("今天做过", "B")])],
        ),
    ]
    table = train_table(history, CONFIG, through=D1)
    assert table.words["w"].usual_per_day == 2.0  # 次数照加
    assert table.words["w"].recent_days == (D1,)  # "做过"只算 w 自己
    assert dict(table.words["w"].presence) == UNKNOWN_SECOND_SEGMENT_PRESENCE
    # 下级自己照常：x 的段里 w 是普通信息
    x = cut(history, "x", D1)
    assert shape(x)[0][4] == [
        ("08:00", FIRST_DAY_OPENING),
        ("08:00", [("今天做过", "w")]),
        ("09:00", [("今天做过", "A")]),
    ]
    assert [item.answer for item in x] == [DONE, NOT_DONE]


def test_only_active_parents_collect_child_occurrences() -> None:
    # 调用方只给在用的上级：健身停用了，跑步只对运动算"下级做了"；跑步是它自己的上级这种写法丢掉
    records = [E("运动", "8:00"), E("健身", "8:30"), E("跑步", "9:00"), E("A", "10:00")]
    history = lane(records, parents={"跑步": ["运动", "跑步"]})
    assert [event.parents for event in history.events if event.word == "跑步"] == [("运动",)]
    assert [item.answer for item in cut(history, "运动", D1)] == [DONE, UNKNOWN, NOT_DONE]
    fitness = cut(history, "健身", D1)
    assert [item.answer for item in fitness] == [DONE, NOT_DONE]
    assert ("今天做过", "跑步") in fitness[1].signals


# ── 第一次自然发生之前 ──


def test_no_segments_before_the_first_natural_occurrence() -> None:
    d2, d3 = D1 + timedelta(days=1), D1 + timedelta(days=2)
    records = [
        E("w", "9:00", reminded=True),
        E("A", "10:00"),
        E("A", "9:00", day=d2),
        E("A", "8:00", day=d3),
        E("w", "9:00", day=d3),
    ]
    history = lane(records)
    segments = lane_segments(history, CONFIG, through=d3)["w"]
    assert [(item.day, item.number, item.answer) for item in segments] == [(d3, 1, DONE), (d3, 2, NOT_DONE)]
    # 那一天的第 1 段开头：前 2–7 天做过（D1 那次被提醒的也算做过），离上次 2 天
    assert list(segments[0].moments[0].new) == [
        ("自己前2–7天做过",),
        ("自己离上次", "2–8 天"),
        ("周几", "周三"),
        ("日型", "工作日"),
        ("几号", "4"),
    ]


# ── 一天开始就有的那几样 ──


def test_an_unknown_day_type_leaves_out_the_day_type_signal() -> None:
    history = lane([E("w", "9:00")], day_type=None)
    assert list(cut(history, "w", D1)[0].moments[0].new) == [
        ("自己离上次", "从没做过"),
        ("周几", "周一"),
        ("几号", "2"),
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
    # 第 4 天：昨天做过、前 2–7 天做过、离上次 1 天
    assert list(cut(history, "w", days[3])[0].moments[0].new)[:3] == [
        ("自己昨天做过",),
        ("自己前2–7天做过",),
        ("自己离上次", "昨天"),
    ]


def test_reaching_the_usual_count_uses_the_median_of_earlier_days() -> None:
    days = [D1 + timedelta(days=offset) for offset in range(4)]
    records = [
        E("w", "8:00", day=days[0]),
        E("w", "10:00", day=days[0]),  # 第 1 天 2 次
        E("A", "8:00", day=days[1]),  # 第 2 天 0 次（不算进中位数）
        *(E("w", clock_, day=days[2]) for clock_ in ("8:00", "10:00", "12:00")),  # 第 3 天 3 次
        *(E("w", clock_, day=days[3]) for clock_ in ("8:00", "10:00", "12:00")),
    ]
    history = lane(records)
    assert train_table(history, CONFIG, through=days[0]).words["w"].usual_per_day == 2.0
    assert train_table(history, CONFIG, through=days[2]).words["w"].usual_per_day == 2.5  # 中位数(2, 3)
    first_day = cut(history, "w", days[0])
    assert first_day[1].moments[0].new == (("自己今天做过", "已经到了平时"),)  # 还没有做过的日子时平时取 1
    assert [item.moments[0].new[-1] for item in cut(history, "w", days[3])[1:]] == [
        ("自己今天做过", "还没到平时"),
        ("自己今天做过", "还没到平时"),
        ("自己今天做过", "已经到了平时"),
    ]  # r = 1、2、3


# ── 看不到的时段 ──


def test_unseen_time_is_taken_out_of_the_last_segment() -> None:
    # w 第 2 段 8:00–11:00，中间 9:30–10:00 看不到；扣完还有在场的时间 → 没做
    records = [E("w", "8:00"), E("A", "9:00", "9:10"), E("B", "11:00")]
    assert [item.answer for item in cut(lane(records, gaps=[gap(T("9:30"), T("10:00"))]), "w", D1)] == [DONE, NOT_DONE]
    # 第 2 段 10:00–11:00 整段看不到（两段交叠的看不到先并起来再扣）→ 不知道
    records = [E("C", "9:30", "11:00"), E("w", "10:00")]
    gaps = [gap(T("10:00"), T("10:30")), gap(T("10:20"), T("11:30"))]
    found = cut(lane(records, gaps=gaps), "w", D1)
    assert [(item.answer, clock(item.started_at), clock(item.ended_at)) for item in found] == [
        (DONE, "09:30", "10:00"),
        (UNKNOWN, "10:00", "11:00"),
    ]
    # 两段看不到的交叠（10:00–10:40、10:10–10:50）并起来只盖 50 分钟，还剩 10 分钟在场 → 没做（分开加会是 80 分钟）
    overlapping = [gap(T("10:00"), T("10:40")), gap(T("10:10"), T("10:50"))]
    assert [item.answer for item in cut(lane(records, gaps=overlapping), "w", D1)] == [DONE, NOT_DONE]
    # 一段看不到的时段每条 lane 都抄一份；别的 lane 的不算
    history = lane(records, gaps=gaps)
    assert {span.lane for span in history.unseen} == {LANE}
    other = LaneHistory(
        lane=LANE,
        events=history.events,
        unseen=(),
        calendars=history.calendars,
    )
    assert [item.answer for item in cut(other, "w", D1)] == [DONE, NOT_DONE]


# ── 白天读、切某一天、不看当天及以后 ──


def test_daytime_reading_uses_the_same_cut_and_skips_words_never_done_naturally() -> None:
    d2 = D1 + timedelta(days=1)
    history = lane(
        [E("w", "8:00"), E("A", "9:00"), E("v", "9:30", reminded=True), E("A", "8:00", day=d2), E("w", "9:00", day=d2)]
    )
    table = train_table(history, CONFIG, through=D1)
    today = DayCalendar(day=d2, day_type="工作日")
    morning = [event for event in history.events if event.day == d2 and event.started_at <= T("8:00", d2)]
    reading = read_moment(table, morning, today, CONFIG, "w")
    # 这一刻是 A 做完：新出现的只有"今天做过 A"，去掉它剩一天开始那几样
    entry = table.words["w"]
    assert reading is not None and reading.segment_number == 1 and reading.new == (("今天做过", "A"),)
    assert reading.without_new == entry.confidence(reading.present[:-1])
    assert reading.confidence == entry.confidence(reading.present)
    # w 刚做完、开了第 2 段：这一段开头那一样是新的，去掉以后只剩常数项
    after = read_moment(table, history.events, today, CONFIG, "w")
    assert after is not None and after.segment_number == 2 and after.new == after.present
    assert after.present == (("自己今天做过", "已经到了平时"),)
    assert after.without_new == entry.confidence(())
    # v 只被提醒做过：没自然发生过、今天也还没有，不出把握
    assert read_moment(table, history.events, today, CONFIG, "v") is None
    assert read_moment(table, history.events, today, CONFIG, "不在表里") is None
    # 切某一天和训练切出来的一样
    assert cut_day(table, history.events, today, (), CONFIG)["w"] == tuple(cut(history, "w", d2))
    with pytest.raises(WeightsError):
        read_moment(table, history.events, DayCalendar(day=D1, day_type="工作日"), CONFIG, "w")


def test_a_table_never_looks_at_its_cutoff_day_or_later() -> None:
    days = [D1 + timedelta(days=offset) for offset in range(5)]
    records = [
        E(word, clock_, day=day) for day in days for word, clock_ in (("A", "8:00"), ("w", "9:00"), ("B", "21:00"))
    ]
    records += [E("w", "23:50", day=days[2]), E("w", "0:10", day=days[3])]  # 跨午夜那一次的后半截在截止日之后
    full = lane(records)
    for through in days[:-1]:
        early = lane([item for item in records if item.day <= through])
        assert train_table(full, CONFIG, through=through) == train_table(early, CONFIG, through=through)


def test_config_rejects_bad_values() -> None:
    for bad in (
        {"step": 0.0},
        {"passes": 0},
        {"merge_window_seconds": -1},
        {"gap_bands": ()},
        {"gap_bands": (2, 8)},
        {"gap_bands": (1, 8, 8)},
    ):
        values = {"step": 0.1, "passes": 10, "merge_window_seconds": 2700, "gap_bands": (1, 8, 17, 33)} | bad
        with pytest.raises(WeightsError):
            WeightsConfig(**values)  # type: ignore[arg-type]
    assert WeightsConfig(step=0.1, passes=1, merge_window_seconds=0, gap_bands=(1, 6, 7)).band_of(7) == "7 天"
