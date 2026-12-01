"""间隔按日历日；跨空白的按漏看概率加权不剔除；被提醒结尾的截尾；常见间隔取加权下中位数。"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from habitus.temporal import (
    coverage_of,
    day_intervals,
    episodes_of,
    median_days,
    occurrence_days,
)
from tests.unit.temporal.fixtures import at, gap, record, series, with_sessions

WED = date(2026, 1, 7)
WINDOW = 2700


def _intervals(records, *, cutoff, gaps=None, share=None):
    days = occurrence_days(episodes_of(records, window_seconds=WINDOW))
    coverage = coverage_of(
        series(with_sessions(records, cutoff=cutoff), cutoff=cutoff, gaps=gaps), "session", slot_minutes=15
    )
    return days, day_intervals(days, coverage, profile=None, occurrence_day_share=share)


def _weekly(gaps_in_days, *, reminded_at=()):
    day, found = WED, [record(at(WED, 17, 0))]
    for index, gap_days in enumerate(gaps_in_days, start=1):
        day += timedelta(days=gap_days)
        found.append(record(at(day, 17, 0), reminded=index in reminded_at))
    return found, day


def test_interval_is_counted_in_calendar_days() -> None:
    records = [record(at(WED, 17, 0)), record(at(WED + timedelta(days=7), 16, 59))]  # 6.99 天
    _days, found = _intervals(records, cutoff=WED + timedelta(days=8))
    assert [item.days for item in found] == [7]


def test_an_interval_across_a_gap_is_kept_with_its_seen_weight() -> None:
    records, last = _weekly([7, 7])
    blank = [gap(at(WED + timedelta(days=9), 0, 0), at(WED + timedelta(days=10), 0, 0))]  # 第二段中间整天没在看
    _days, found = _intervals(records, cutoff=last + timedelta(days=1), gaps=blank, share=0.2)
    assert len(found) == 2  # 不剔除
    assert found[0].seen == 1.0 and found[1].seen == pytest.approx(0.8)


def test_reminded_ending_is_censored() -> None:
    records, last = _weekly([7, 7, 7], reminded_at={2})
    _days, found = _intervals(records, cutoff=last + timedelta(days=1))
    assert [item.censored for item in found] == [False, True, False]
    assert median_days(found) == 7.0


def test_the_weighted_median_of_two_equal_intervals_is_the_lower_one() -> None:
    """两个没截尾、看全了的间隔 2 天与 4 天：加权中位数取下中位数 2（累积权重恰好到一半就停）。"""

    records = [record(at(WED, 17)), record(at(WED + timedelta(days=2), 17)), record(at(WED + timedelta(days=6), 17))]
    _days, intervals = _intervals(records, cutoff=WED + timedelta(days=7))
    assert sorted(item.days for item in intervals) == [2, 4] and all(item.seen == 1.0 for item in intervals)
    assert median_days(intervals) == 2.0
