"""一个词的一天怎么切成段和时刻：每条规矩一个最小的例子（并成一次、交叠、一天开始与当天结束、被提醒、下级做了、
第一次自然发生之前与那一天第一次自己做完之前、别的词按没并的每一条、日型答不出、离上次的档、平时的次数、看不到的时段、
停用的上级），外加白天读和"不看当天及以后"。

每个例子写清进来的事（钟点 +08:00）、应得的段（段号、答案、起、止）和每个时刻（钟点、新出现的信息）。
第一次自然发生那天、到第一次自己做完为止没有段；要看一天从开始切的例子，在被看的那天前面加一天（``D0``）这个词自己做过一次。
"""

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

D1 = date(2026, 3, 2)  # 周一
D0 = D1 - timedelta(days=1)
DONE, NOT_DONE, UNKNOWN = Answer.DONE, Answer.NOT_DONE, Answer.UNKNOWN
CONFIG = WeightsConfig(
    merge_window_seconds=2700,
    gap_bands=(1, 8, 17, 33),
    learn_reminded=False,
)
#: 前一天（``D0``）自己做过一次时 D1 一天开始那几样（已移除高维稀疏特征「几号」）。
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
    # 生产上序列记录的 reminded 不进事（裁定 130，由 lane_history 按"说了"现标）；这里直接抄到事上，测切段的规矩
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
    """被看的那天前面加一天（``D0`` 9:00）``word`` 自己做过一次：D1 不是它第一次自然发生的那天。"""

    return [E(word, "9:00", day=D0), *records]


def raw_lane(events: Sequence[Event]) -> LaneHistory:
    """直接拿事造一条 lane 的历史（同一个词几条各带不同的上级时用）。"""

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
    history = lane(did_before(E("A", "23:00"), E("w", "23:50"), E("w", "0:20", day=d2), E("A", "8:00", day=d2)))
    # 第一天：w 那一次的最后所见到了第二天 0:20，当天结束也就是 0:20
    assert shape(cut(history, "w", D1)) == [
        (1, DONE, "23:00", "23:50", [("23:00", D1_OPENING), ("23:00", [("今天做过", "A")])]),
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


def test_overlapped_non_target_events_finish_at_their_own_last_seen_in_monotonic_order() -> None:
    # A 9:00–9:30 和 B 9:10–9:20 交叠：因果切段不偷看后续非目标开始，B 先在 9:20 做完、A 后在 9:30 做完，单调不倒流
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
    # 一天从没选上词的 7:30 开始、到它的 12:30 结束；因果切段下 A 不因没选上词的 9:10 交叠而回退，照常在 9:30 完成
    assert shape(cut(history, "w", D1)) == [
        (1, DONE, "07:30", "10:00", [("07:30", D1_OPENING), ("09:30", [("今天做过", "A")])]),
        (2, NOT_DONE, "10:00", "12:30", [("10:00", [("自己今天做过", "已经到了平时")])]),
    ]
    # w 从没自然发生的日子不切
    assert cut(lane([E(None, "7:30", "7:40"), E("A", "9:00")]), "w", D1) == []


def test_when_the_last_event_is_the_word_an_empty_last_segment_is_not_done() -> None:
    history = lane(did_before(E("A", "9:00"), E("w", "10:00", "10:05")))
    assert shape(cut(history, "w", D1)) == [
        (1, DONE, "09:00", "10:00", [("09:00", D1_OPENING), ("09:00", [("今天做过", "A")])]),
        (2, NOT_DONE, "10:05", "10:05", [("10:05", [("自己今天做过", "已经到了平时")])]),
    ]


# ── 被提醒、下级做了 ──

# 下面两个例子里 w 在 D1 的第 2 段都是不知道：第 1 段做了、第 3 段没做才算进去；D0（w 第一次自然发生那天）只剩做完以后
# 那一段（没做，开头是"自己今天做过"）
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
    # 被提醒的也算做过、也算进当天几次（D1 2 次、D0 1 次，中位数 1.5）；自然做过不数被提醒的那一次（D0、D1 各一次）
    assert (table.words["w"].usual_per_day, table.words["w"].last_day, table.words["w"].natural_count) == (1.5, D1, 2)
    # 不知道的那一段不算进"在场过几段"：今天做过 A 只在第 2 段出现过，自己今天做过只数第 3 段
    assert dict(table.words["w"].presence) == UNKNOWN_SECOND_SEGMENT_PRESENCE


def test_a_child_occurrence_makes_the_parent_segment_unknown_and_is_not_a_signal_for_it() -> None:
    # D0：w、x 各做过一次（x 那次也算 w 当天几次：w 平时一天 2 次）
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
    assert table.words["w"].usual_per_day == 2.0  # 次数照加：D0、D1 各是 w 一次加 x 一次
    assert table.words["w"].recent_days == (D0, D1)  # "做过"只算 w 自己
    assert dict(table.words["w"].presence) == UNKNOWN_SECOND_SEGMENT_PRESENCE
    # 下级自己照常：x 的段里 w 是普通信息
    x = cut(history, "x", D1)
    assert shape(x)[0][4] == [
        ("08:00", D1_OPENING),
        ("08:00", [("今天做过", "w")]),
        ("09:00", [("今天做过", "A")]),
    ]
    assert [item.answer for item in x] == [DONE, NOT_DONE]


def test_only_active_parents_collect_child_occurrences() -> None:
    # 调用方只给在用的上级：健身停用了，跑步只对运动算"下级做了"；跑步是它自己的上级这种写法丢掉
    records = [E("运动", "7:00", day=D0), E("健身", "7:30", day=D0)]
    records += [E("运动", "8:00"), E("健身", "8:30"), E("跑步", "9:00"), E("A", "10:00")]
    history = lane(records, parents={"跑步": ["运动", "跑步"]})
    assert [event.parents for event in history.events if event.word == "跑步"] == [("运动",)]
    assert [item.answer for item in cut(history, "运动", D1)] == [DONE, UNKNOWN, NOT_DONE]
    fitness = cut(history, "健身", D1)
    assert [item.answer for item in fitness] == [DONE, NOT_DONE]
    assert ("今天做过", "跑步") in fitness[1].signals


# ── 第一次自然发生之前 ──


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
    # D1、d2 不切；d3（第一次自然发生）只剩第一次自己做完以后的那一段
    assert [(item.day, item.number, item.answer) for item in segments] == [
        (d3, 2, NOT_DONE),
        (d4, 1, DONE),
        (d4, 2, NOT_DONE),
    ]
    # d4 的第 1 段开头：前 2–7 天做过（只有 D1 那次被提醒的落在前 2–7 天里：被提醒的也算做过），昨天做过，离上次 1 天
    assert list(segments[1].moments[0].new) == [
        ("自己昨天做过",),
        ("自己前2–7天做过",),
        ("自己离上次", "昨天"),
        ("周几", "周四"),
        ("日型", "工作日"),
    ]


# ── 第一次自然发生那天：到第一次自己做完为止不要 ──


def test_on_the_first_natural_day_segments_start_after_the_first_own_occurrence() -> None:
    d3, d4 = D1 + timedelta(days=2), D1 + timedelta(days=3)
    # D1 只有一次被提醒才做的 w；d3 8:00 被提醒做了一次 w、9:00 才第一次自己做；d4 照常从一天开始切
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
    # 段号、"今天已经做了几次"不重排
    assert [(item.day, item.number, item.answer, item.done_before) for item in segments] == [
        (d3, 3, NOT_DONE, 2),
        (d4, 1, DONE, 0),
        (d4, 2, NOT_DONE, 1),
    ]
    assert shape(cut(history, "w", d3)) == [
        (3, NOT_DONE, "09:00", "10:00", [("09:00", [REACHED]), ("10:00", [("今天做过", "A")])]),
    ]
    # 当天第一件事就是第一次自己做：只剩它做完以后的那一段
    assert shape(cut(lane([E("w", "9:00"), E("A", "10:00")]), "w", D1)) == [
        (2, NOT_DONE, "09:00", "10:00", [("09:00", [REACHED]), ("10:00", [("今天做过", "A")])]),
    ]


def test_daytime_reading_on_the_first_natural_day_waits_for_the_first_own_occurrence() -> None:
    d2 = D1 + timedelta(days=1)
    # 表里有 w（D1 只被提醒做过），它今天才第一次自己做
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
    # 切某一天和白天读同一套：今天的段也只从第一次自己做完起
    assert [item.number for item in cut_day(table, history.events, today, (), CONFIG)["w"]] == [2]


# ── 别的词当"今天做过 X"按没并的每一条；这个词自己、它的下级照旧并 ──


def test_another_word_counts_each_record_while_the_word_itself_stays_merged() -> None:
    # A 9:00、9:40、10:20 并起来是 9:00 开始的一次；w 9:20 做完以后 A 还在做：第 2 段 9:40 那一刻有"今天做过 A"
    history = lane([E("A", "9:00"), E("w", "9:20"), E("A", "9:40"), E("A", "10:20")])
    assert shape(cut(history, "w", D1)) == [
        (2, NOT_DONE, "09:20", "10:20", [("09:20", [REACHED]), ("09:40", [("今天做过", "A")])]),
    ]
    # w 9:00、9:30 并成一次（9:00–9:30）：因果切段不偷看非目标 A 9:10，新段开在 w 真实完成 9:30；A 9:10 落于 w 进行中不进第 2 段
    history = lane([E("w", "9:00"), E("A", "9:10"), E("w", "9:30"), E("A", "11:00")])
    assert shape(cut(history, "w", D1)) == [
        (2, NOT_DONE, "09:30", "11:00", [("09:30", [REACHED]), ("11:00", [("今天做过", "A")])]),
    ]
    assert train_table(history, CONFIG, through=D1).words["w"].usual_per_day == 1.0  # w 当天一次，不是两次


def test_a_child_record_follows_the_parents_of_its_merged_occurrence() -> None:
    # x 9:00 带上级 w、x 9:20 不带：两条并成一次，这一次算 w 的下级；两条都不当 w 的"今天做过 x"
    history = raw_lane(
        [event("w", "8:00"), event("x", "9:00", parents=("w",)), event("x", "9:20"), event("B", "12:00")]
    )
    assert shape(cut(history, "w", D1)) == [
        (2, UNKNOWN, "08:00", "09:00", [("08:00", [REACHED])]),
        (3, NOT_DONE, "09:20", "12:00", [("09:20", [REACHED]), ("12:00", [("今天做过", "B")])]),
    ]


# ── 一天开始就有的那几样 ──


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
    # 第一次自然发生那天：第 1 段不要，第 2 段开头已经做了 1 次——还没有做过的日子时平时取 1
    assert first_day[0].number == 2 and first_day[0].moments[0].new == (("自己今天做过", "已经到了平时"),)
    assert [item.moments[0].new[-1] for item in cut(history, "w", days[3])[1:]] == [
        ("自己今天做过", "还没到平时"),
        ("自己今天做过", "还没到平时"),
        ("自己今天做过", "已经到了平时"),
    ]  # r = 1、2、3


# ── 看不到的时段 ──


def test_unseen_time_is_taken_out_of_the_last_segment() -> None:
    # w 第 2 段 8:00–11:00，中间 9:30–10:00 看不到；扣完还有在场的时间 → 没做
    records = did_before(E("w", "8:00"), E("A", "9:00", "9:10"), E("B", "11:00"))
    assert [item.answer for item in cut(lane(records, gaps=[gap(T("9:30"), T("10:00"))]), "w", D1)] == [DONE, NOT_DONE]
    # 第 2 段 10:00–11:00 整段看不到（两段交叠的看不到先并起来再扣）→ 不知道
    records = did_before(E("C", "9:30", "11:00"), E("w", "10:00"))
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
    assert reading.without_new == entry.confidence(
        reading.present[:-1], at=reading.at, day=d2, segment_number=1, survival_beta=table.survival_beta
    )
    assert reading.confidence == entry.confidence(
        reading.present, at=reading.at, day=d2, segment_number=1, survival_beta=table.survival_beta
    )
    # w 刚做完、开了第 2 段：这一段开头那一样是新的，去掉以后只剩常数项（及第 2 段该刻尾生存项）
    after = read_moment(table, history.events, today, CONFIG, "w")
    assert after is not None and after.segment_number == 2 and after.new == after.present
    assert after.present == (("自己今天做过", "已经到了平时"),)
    assert after.without_new == entry.confidence(
        (), at=after.at, day=d2, segment_number=2, survival_beta=table.survival_beta
    )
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


# ── 因果切段（NoLeak_B）：零未来泄露、跨段陈旧交叠阻断、M0 兼容 ──


def test_parallel_overlapping_turns_have_zero_future_leakage() -> None:
    """并行重叠轮零未来泄露：新增或修改后续非目标事件绝不改变此前任意时刻的 ``Moment.at`` 与 ``present``。"""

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

    # 在 A 进行中插入多个后续完成的非目标事件（有词 / 没选上词），A 的完成时刻与在场信号必须丝毫不变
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

    # 白天读在 9:30（仅 A 已完成）与夜间整天切到 9:30 为止的时刻前缀严格一致
    daytime_930 = open_segments(table, [item for item in mut_events if item.last_seen <= T("9:30")], calendar, CONFIG)
    assert [(m.at, m.present) for m in daytime_930["w"].moments] == base_prefix
    reading_930 = read_moment(
        table, [item for item in mut_events if item.last_seen <= T("9:30")], calendar, CONFIG, "w"
    )
    assert reading_930 is not None and (reading_930.at, reading_930.present) == base_prefix[-1]


def test_noleak_b_blocks_cross_segment_stale_overlap_from_injecting_today_did() -> None:
    """``NoLeak_B``：A 在第 1 段开始（9:00）、跨过目标 w（9:30–9:31）到第 2 段才结束（10:00）：
    第 1 段未完成不进第 1 段；第 2 段因 A 开始早于段起（9:31）绝不注入 ``今天做过 A``，只让新起于段内的事件注入。"""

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

    # 白天读与夜间切段同样不注入陈旧交叠事件 A
    table = train_table(history, CONFIG, through=D0)
    calendar = DayCalendar(day=D1, day_type="工作日")
    day_events = [item for item in history.events if item.day == D1]
    assert cut_day(table, day_events, calendar, (), CONFIG)["w"] == tuple(segments)
    live = read_moment(table, [item for item in day_events if item.last_seen <= T("10:00")], calendar, CONFIG, "w")
    assert live is not None and ("今天做过", "A") not in live.present and ("今天做过", "C") in live.present


def test_overlapping_targets_close_a_zero_width_monotonic_segment() -> None:
    """两个目标/下级交叠（w 9:00–9:30 与下级 x 9:10–9:20）：第 2 段收口为 0 宽段 9:10–9:10，不倒流且不把 w 进行中的 A 塞进第 2 段。"""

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
    """v3 特征体系剔除高维稀疏特征「几号」与旧「今天过了」，保留全部有效特征与 ``finish_moments`` 公开导出。"""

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
