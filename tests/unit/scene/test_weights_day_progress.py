"""权重表的"今天过了多少"：三样信息（今天过了一半 / 四分之三 / 九成）。边界是截止日（含）以前这一支全部的事"做完的钟点"的
分位，有事的日子不到 ``day_progress_min_days`` 个时没有边界；边界存在表里，训练、事后切、白天读都只从那张表取。
一段里到此为止各时刻钟点的最大值不低于某条边界，那样信息就在这一刻新出现，挂在已有的时刻上，不新开时刻。

钟点一律 +08:00，"时:分"。两种造法：
- 均匀的：第 k 天（从 0 起）一件 w（7:00）和一件 A（8+k 点）；14 天的做完钟点是 14 个 7 和 8…21，分位 0.5 / 0.75 / 0.9 =
  7.5 / 14.25 / 18.3；
- 全在 12 点的：每天 A 8:00 开始、12:00 最后所见，w 12:00；三条边界都是 12.0。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from habitus.scene.weights import (
    Answer,
    DayCalendar,
    Event,
    LaneHistory,
    Segment,
    Signal,
    WeightsConfig,
    WeightTable,
    cut_day,
    lane_segments,
    open_segments,
    read_moment,
    train_table,
)
from habitus.scene.weights.moments import WordPrior, cut_word_day, day_occurrences
from habitus.scene.weights.progress import DAY_PASSED, day_progress_bounds, finish_hour, hour_of, quantile

CST = timezone(timedelta(hours=8))
LANE = "session"
D1 = date(2026, 3, 2)
CONFIG = WeightsConfig(
    step=0.1,
    passes=10,
    merge_window_seconds=2700,
    gap_bands=(1, 8, 17, 33),
    day_progress=True,
    day_progress_quantiles=(0.5, 0.75, 0.9),
    day_progress_min_days=14,
    learn_reminded=True,
)
HALF, THREE_QUARTERS, NINE_TENTHS = (DAY_PASSED, "一半"), (DAY_PASSED, "四分之三"), (DAY_PASSED, "九成")
THREE = [HALF, THREE_QUARTERS, NINE_TENTHS]


def nth(k: int) -> date:
    return D1 + timedelta(days=k)


def T(clock: str, day: date) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=CST)


def E(word: str | None, start: str, end: str | None = None, *, day: date) -> Event:
    begin, finish = T(start, day), T(end or start, day)
    if finish < begin:
        finish += timedelta(days=1)
    return Event(word=word, lane=LANE, day=day, started_at=begin, last_seen=finish)


def history(events: Sequence[Event]) -> LaneHistory:
    days = sorted({event.day for event in events})
    calendars = {nth(k): DayCalendar(nth(k), "工作日") for k in range((days[-1] - D1).days + 2)}
    return LaneHistory(lane=LANE, events=tuple(events), unseen=(), calendars=calendars)


def uniform(n: int) -> list[Event]:
    return [item for k in range(n) for item in (E("w", "7:00", day=nth(k)), E("A", f"{8 + k}:00", day=nth(k)))]


def all_at_noon(n: int) -> list[Event]:
    return [item for k in range(n) for item in (E("A", "8:00", "12:00", day=nth(k)), E("w", "12:00", day=nth(k)))]


def passed(segments: Sequence[Segment]) -> list[list[tuple[str, list[str]]]]:
    """每段每个时刻：(钟点, 这一刻新出现的"今天过了…")。"""

    return [
        [
            (moment.at.strftime("%H:%M"), [signal[1] for signal in moment.new if signal[0] == DAY_PASSED])
            for moment in segment.moments
        ]
        for segment in segments
    ]


def hours(table: WeightTable) -> list[float]:
    assert table.day_progress_bounds is not None
    return [value for _, value in table.day_progress_bounds]


# ── c 有事的日子：正好 13 个没有边界，正好 14 个有 ──


def test_thirteen_days_with_events_give_no_bounds_and_fourteen_do() -> None:
    thirteen = history([*uniform(13), E("B", "20:00", day=nth(12))])  # 同一天多几件不多算日子
    table = train_table(thirteen, CONFIG, through=nth(12))
    assert table.day_progress_bounds is None
    assert not any(signal[0] == DAY_PASSED for entry in table.words.values() for signal in entry.weights)
    assert day_progress_bounds(thirteen.events, nth(12), CONFIG) is None

    fourteen = history(uniform(14))
    table = train_table(fourteen, CONFIG, through=nth(13))
    assert table.day_progress_bounds is not None
    assert [signal for signal, _ in table.day_progress_bounds] == THREE
    assert hours(table)[:2] == [7.5, 14.25] and abs(hours(table)[2] - 18.3) < 1e-9
    assert any(HALF in segment.signals for segment in lane_segments(fourteen, CONFIG, through=nth(13))["A"])
    # 截止日当天没有事：和最后一个有事的日子那一代相同
    assert train_table(fourteen, CONFIG, through=nth(16)).day_progress_bounds == table.day_progress_bounds
    # 截止日之后的事不算
    later = history([*uniform(14), E("B", "23:00", day=nth(14))])
    assert train_table(later, CONFIG, through=nth(13)).day_progress_bounds == table.day_progress_bounds


def test_switched_off_there_are_no_bounds_and_nothing_appears() -> None:
    off = replace(CONFIG, day_progress=False)
    table = train_table(history(uniform(16)), off, through=nth(15))
    assert table.day_progress_bounds is None
    assert not any(signal[0] == DAY_PASSED for entry in table.words.values() for signal in entry.presence)


def test_the_minimum_number_of_days_comes_from_the_config() -> None:
    table = train_table(history(uniform(5)), replace(CONFIG, day_progress_min_days=5), through=nth(4))
    assert table.day_progress_bounds is not None
    assert (
        train_table(history(uniform(5)), replace(CONFIG, day_progress_min_days=6), through=nth(4)).day_progress_bounds
        is None
    )


def test_the_quantiles_come_from_the_config() -> None:
    table = train_table(history(uniform(14)), replace(CONFIG, day_progress_quantiles=(0.0, 1.0)), through=nth(13))
    assert hours(table) == [7.0, 21.0]
    assert [signal for signal, _ in table.day_progress_bounds or ()] == [(DAY_PASSED, "0"), (DAY_PASSED, "1")]


# ── d 钟点正好等于边界：算过了 ──


def test_a_moment_exactly_at_a_bound_counts_as_past_it() -> None:
    events = [
        *all_at_noon(14),
        E("B", "11:59", day=nth(14)),
        E("C", "12:00", day=nth(14)),
        E("w", "13:00", day=nth(14)),
    ]
    table = train_table(history(events), CONFIG, through=nth(13))
    assert hours(table) == [12.0, 12.0, 12.0]
    cut = cut_day(table, events, DayCalendar(nth(14), "工作日"), (), CONFIG)
    assert passed(cut["w"])[0] == [("11:59", []), ("11:59", []), ("12:00", ["一半", "四分之三", "九成"])]


# ── e 跨过午夜：算边界时按它自己的日子（< 24），段里时刻按段的日子（> 24） ──


def test_an_event_across_midnight_counts_its_own_day_for_bounds_and_the_segment_day_for_moments() -> None:
    tail = E("w", "0:20", day=nth(15))
    events = [*all_at_noon(14), E("A", "23:00", day=nth(14)), E("w", "23:50", day=nth(14)), tail]
    assert abs(finish_hour(tail) - 1 / 3) < 1e-12
    assert abs(hour_of(T("0:20", nth(15)), nth(14)) - (24 + 1 / 3)) < 1e-12
    finished = sorted(finish_hour(event) for event in events)
    whole = train_table(history(events), CONFIG, through=nth(15))
    assert hours(whole) == [quantile(finished, p) for p in (0.5, 0.75, 0.9)]
    assert finished[0] == finish_hour(tail)  # 0.33 排最前，不是 24.33

    table = train_table(history(events), CONFIG, through=nth(13))
    segments = cut_day(table, events, DayCalendar(nth(14), "工作日"), (), CONFIG)["w"]
    assert [(segment.number, segment.answer) for segment in segments] == [(1, Answer.DONE), (2, Answer.NOT_DONE)]
    # 第 1 段第 1 个时刻（一天开始 23:00）就过了三条：和开头那几样一起新出现，排在它们后面
    first = segments[0].moments[0].new
    assert list(first[-3:]) == THREE and not set(first[:-3]) & set(THREE)
    assert passed(segments) == [
        [("23:00", ["一半", "四分之三", "九成"]), ("23:00", [])],
        [("00:20", ["一半", "四分之三", "九成"])],
    ]
    assert list(segments[1].moments[0].new) == [("自己今天做过", "已经到了平时"), *THREE]


# ── f 同一天几段：每段各自从头判；不为它新开时刻 ──


def test_each_segment_of_a_day_starts_over_and_no_moment_is_added() -> None:
    today = [
        E("B", "9:00", day=nth(14)),
        E("C", "12:30", day=nth(14)),
        E("w", "12:45", day=nth(14)),
        E("D", "13:00", day=nth(14)),
        E("w", "14:00", day=nth(14)),
        E("C", "15:00", day=nth(14)),
    ]
    events = [*all_at_noon(14), *today]
    table = train_table(history(events), CONFIG, through=nth(13))
    calendar = DayCalendar(nth(14), "工作日")
    segments = cut_day(table, events, calendar, (), CONFIG)["w"]
    assert passed(segments) == [
        [("09:00", []), ("09:00", []), ("12:30", ["一半", "四分之三", "九成"])],
        [("12:45", ["一半", "四分之三", "九成"]), ("13:00", [])],
        [("14:00", ["一半", "四分之三", "九成"]), ("15:00", [])],
    ]
    plain = cut_day(replace(table, day_progress_bounds=None), events, calendar, (), CONFIG)["w"]
    assert [len(segment.moments) for segment in segments] == [len(segment.moments) for segment in plain]
    assert [[moment.at for moment in segment.moments] for segment in segments] == [
        [moment.at for moment in segment.moments] for segment in plain
    ]


# ── g 白天读：中途的时刻带上该带的；去掉新的不含刚出现的 ──


def test_reading_during_the_day_carries_what_has_passed_so_far() -> None:
    table = train_table(history(uniform(14)), CONFIG, through=nth(13))
    calendar = DayCalendar(nth(14), "工作日")
    today = [
        E("A", "7:00", day=nth(14)),
        E("B", "9:00", day=nth(14)),
        E("C", "14:00", day=nth(14)),
        E("D", "16:00", day=nth(14)),
    ]
    early = read_moment(table, today[:3], calendar, CONFIG, "w")
    assert early is not None
    assert HALF in early.present and THREE_QUARTERS not in early.present and NINE_TENTHS not in early.present
    assert early.new == (("今天做过", "C"),)
    later = read_moment(table, today, calendar, CONFIG, "w")
    assert later is not None
    assert later.new == (("今天做过", "D"), THREE_QUARTERS) and NINE_TENTHS not in later.present
    entry = table.words["w"]
    kept: list[Signal] = [signal for signal in later.present if signal not in later.new]
    assert HALF in kept and THREE_QUARTERS not in kept
    assert later.without_new == entry.confidence(kept)


def test_reading_takes_the_bounds_only_from_the_table_and_not_from_the_switch() -> None:
    calendar = DayCalendar(nth(14), "工作日")
    today = [E("A", "7:00", day=nth(14)), E("B", "9:00", day=nth(14)), E("D", "16:00", day=nth(14))]
    with_bounds = train_table(history(uniform(14)), CONFIG, through=nth(13))
    off = replace(CONFIG, day_progress=False)
    reading = read_moment(with_bounds, today, calendar, off, "w")
    assert reading is not None and HALF in reading.present and THREE_QUARTERS in reading.present
    without = train_table(history(uniform(14)), off, through=nth(13))
    reading = read_moment(without, today, calendar, CONFIG, "w")
    assert reading is not None and not any(signal[0] == DAY_PASSED for signal in reading.present)


# ── 训练：历史里每一天都用这张表自己的边界 ──


def test_training_marks_every_day_of_the_history_with_the_table_s_own_bounds() -> None:
    whole = history(uniform(16))
    segments = lane_segments(whole, CONFIG, through=nth(15))["A"]
    early = [segment for segment in segments if segment.day == nth(1)]
    # 第 2 天那一代还没有边界，但用截止日第 16 天这张表的 7.5 来标：A 9:00 做完开的第 2 段一开头就过了一半
    assert [segment.number for segment in early] == [1, 2]
    assert HALF not in early[0].signals and early[1].moments[0].new[-1] == HALF
    table = train_table(whole, CONFIG, through=nth(15))
    assert HALF in table.words["A"].presence and HALF in table.words["A"].weights


# ── 分位：线性插值，照 numpy.quantile 默认的次序 ──


def test_the_quantile_interpolates_linearly() -> None:
    assert quantile([3.0, 1.0, 2.0, 4.0], 0.5) == 2.5
    assert quantile([5.0], 0.9) == 5.0
    assert quantile([1.0, 2.0, 3.0], 0.0) == 1.0 and quantile([1.0, 2.0, 3.0], 1.0) == 3.0
    assert quantile([0.0, 10.0], 0.75) == 7.5
    with pytest.raises(ValueError):
        quantile([], 0.5)


# ── P3_ord_serveOnly：训练严格关闭纯拨钟，日间推理与夜间结算严格同构开启 ──


def test_p3_serve_only_keeps_training_free_of_clock_moments_and_advances_identically_day_and_night() -> None:
    """训练端（``lane_segments`` / ``train_table``）零纯时钟刻插入，绝不稀释 ``1 / len(s.moments)``；
    日间推理（``open_segments`` / ``read_moment``）与夜间 ``cut_day`` 在重复旧词或表外事跨过新边界时同步拨钟，日夜完全同构。"""

    day15 = nth(14)
    # 边界来自 uniform(14)：7.5（一半）、14.25（四分之三）、18.3（九成）；含 day15 训练时一半约 10.0，11:00 均已过一半
    today = [
        E("A", "11:00", "11:05", day=day15),  # 11:00 已过一半，11:05 出现 今天做过 A
        E("A", "15:00", "15:05", day=day15),  # 重复旧词 A，跨过四分之三（14.25）
        E("A", "16:00", "16:05", day=day15),  # 重复旧词 A，未跨新边界（< 18.3），不加多余时刻
        E(None, "19:00", "19:05", day=day15),  # 表外事，跨过九成（18.3）
        E("w", "20:00", "20:05", day=day15),
    ]
    whole = history([*uniform(14), *today])
    table = train_table(whole, CONFIG, through=nth(13))
    calendar = DayCalendar(day15, "工作日")

    # 1. 训练端：lane_segments 显式关闭纯拨钟，第 1 段仅有 11:00（开段）与 11:05（A）两个时刻，和关掉 day_progress 时刻数相同
    trained_on = [s for s in lane_segments(whole, CONFIG, through=day15)["w"] if s.day == day15]
    trained_off = [
        s for s in lane_segments(whole, replace(CONFIG, day_progress=False), through=day15)["w"] if s.day == day15
    ]
    assert [len(s.moments) for s in trained_on] == [len(s.moments) for s in trained_off] == [2, 1]
    assert passed(trained_on)[0] == [("11:00", ["一半"]), ("11:05", [])]
    assert THREE_QUARTERS not in trained_on[0].signals and NINE_TENTHS not in trained_on[0].signals

    # 2. 夜间 cut_day：在 15:05（重复 A）补记四分之三、16:05 不补、19:05（表外事）补记九成
    nightly = cut_day(table, today, calendar, (), CONFIG)["w"]
    assert passed(nightly)[0] == [
        ("11:00", ["一半"]),
        ("11:05", []),
        ("15:05", ["四分之三"]),
        ("19:05", ["九成"]),
    ]
    assert nightly[0].moments[2].new == (THREE_QUARTERS,)
    assert nightly[0].moments[3].new == (NINE_TENTHS,)

    # 3. 日间 open_segments / read_moment：每个检查点与夜间 cut_day 对应前缀 100% 同构
    entry = table.words["w"]
    for upto_count, expected_moments in ((2, 3), (3, 3), (4, 4)):
        prefix_events = today[:upto_count]
        seg_live = open_segments(table, prefix_events, calendar, CONFIG)["w"]
        assert seg_live.moments == nightly[0].moments[:expected_moments]
        reading = read_moment(table, prefix_events, calendar, CONFIG, "w")
        assert reading is not None
        last = seg_live.moments[-1]
        assert (reading.at, reading.new, reading.present) == (last.at, last.new, last.present)
        assert reading.confidence == entry.confidence(last.present)
        assert reading.without_new == entry.confidence(last.without_new)

    # 4. 边界为空时即使 advance_progress=True 也不新增任何纯时钟刻
    no_bounds_table = replace(table, day_progress_bounds=None)
    assert len(cut_day(no_bounds_table, today, calendar, (), CONFIG)["w"][0].moments) == 2
    assert len(open_segments(no_bounds_table, today[:4], calendar, CONFIG)["w"].moments) == 2


def test_p3_stale_cross_segment_overlap_ticks_clock_without_injecting_today_did() -> None:
    """``NoLeak_B + P3_ord_serveOnly``：跨段陈旧交叠事件 ``LONG_X``（9:00–10:30）在第 2 段（9:32 开）完成时，
    绝不注入 ``今天做过 LONG_X``；训练端不拨钟，推理端与夜间 ``cut_day`` 照常推进 ``DAY_PASSED``。"""

    day15 = nth(14)
    base_table = train_table(history(uniform(14)), CONFIG, through=nth(13))
    custom_bounds = ((HALF, 9.75), (THREE_QUARTERS, 10.25))
    table = replace(base_table, day_progress_bounds=custom_bounds)
    calendar = DayCalendar(day15, "工作日")
    today = [
        E("LONG_X", "9:00", "10:30", day=day15),
        E("w", "9:30", "9:32", day=day15),
    ]
    ordered = day_occurrences(LANE, today, day15, CONFIG)
    prior = WordPrior.of(table.words["w"])

    # 训练端（advance_progress=False）：第 2 段只有开段时刻 9:32，无 LONG_X 也无新进度刻
    train_seg2 = cut_word_day(
        "w", ordered, prior, calendar, (), CONFIG, closed=True, bounds=custom_bounds, advance_progress=False
    )[1]
    assert len(train_seg2.moments) == 1
    assert ("今天做过", "LONG_X") not in train_seg2.signals
    assert HALF not in train_seg2.signals and THREE_QUARTERS not in train_seg2.signals

    # 夜间 cut_day 与日间 open_segments / read_moment：不注入 LONG_X，但 10:30 补记一半与四分之三
    night_seg2 = cut_day(table, today, calendar, (), CONFIG)["w"][1]
    live_seg2 = open_segments(table, today, calendar, CONFIG)["w"]
    reading = read_moment(table, today, calendar, CONFIG, "w")
    assert live_seg2.moments == night_seg2.moments
    assert passed([night_seg2]) == [[("09:32", []), ("10:30", ["一半", "四分之三"])]]
    assert ("今天做过", "LONG_X") not in night_seg2.signals
    assert (
        reading is not None and reading.new == (HALF, THREE_QUARTERS) and ("今天做过", "LONG_X") not in reading.present
    )


def test_p3_same_instant_new_word_and_clock_event_share_one_moment() -> None:
    """同一完成时刻既有新词 ``B`` 又有重复旧词 / 表外事跨过边界时，只记新词那一条（顺带挂上新边界），不重复补纯时钟刻。"""

    day15 = nth(14)
    table = train_table(history(uniform(14)), CONFIG, through=nth(13))
    calendar = DayCalendar(day15, "工作日")
    today = [
        E("A", "8:00", "8:05", day=day15),
        E("A", "14:50", "15:00", day=day15),
        E(None, "14:55", "15:00", day=day15),
        E("B", "14:58", "15:00", day=day15),
    ]
    seg = cut_day(table, today, calendar, (), CONFIG)["w"][0]
    assert passed([seg]) == [[("08:00", ["一半"]), ("08:05", []), ("15:00", ["四分之三"])]]
    assert seg.moments[-1].new == (("今天做过", "B"), THREE_QUARTERS)
    assert open_segments(table, today, calendar, CONFIG)["w"].moments == seg.moments
