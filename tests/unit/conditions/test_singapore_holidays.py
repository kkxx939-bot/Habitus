from __future__ import annotations

from datetime import date

import pytest

from habitus.conditions import DayType
from habitus.conditions.calendar_data import bundled_holiday_directory, load_holiday_table


@pytest.fixture(scope="module")
def singapore():
    directory = bundled_holiday_directory("SG")
    assert directory is not None
    return load_holiday_table("SG", directory)


@pytest.fixture(scope="module")
def mainland():
    directory = bundled_holiday_directory("CN")
    assert directory is not None
    return load_holiday_table("CN", directory)


def test_the_bundled_singapore_years_load_strictly_and_cite_the_ministry_of_manpower(singapore) -> None:
    assert sorted(singapore.years) == [2025, 2026]
    for year in singapore.years.values():
        assert "mom.gov.sg/employment-practices/public-holidays" in year.source
        assert year.weekend == frozenset({5, 6})
        assert year.makeup_workdays == frozenset()
    assert len(singapore.years[2025].holidays) == 12
    assert len(singapore.years[2026].holidays) == 14


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2025, 1, 1), DayType.HOLIDAY),
        (date(2025, 1, 29), DayType.HOLIDAY),
        (date(2025, 5, 3), DayType.HOLIDAY),
        (date(2025, 8, 9), DayType.HOLIDAY),
        (date(2026, 1, 1), DayType.HOLIDAY),
        (date(2026, 2, 17), DayType.HOLIDAY),
        (date(2026, 2, 18), DayType.HOLIDAY),
        (date(2026, 8, 9), DayType.HOLIDAY),
        (date(2026, 8, 10), DayType.HOLIDAY),
        (date(2026, 6, 1), DayType.HOLIDAY),
        (date(2026, 11, 9), DayType.HOLIDAY),
        (date(2026, 3, 10), DayType.WORKDAY),
        (date(2026, 3, 14), DayType.WEEKEND),
        (date(2025, 10, 1), DayType.WORKDAY),
    ],
)
def test_singapore_day_types_follow_the_published_holidays(singapore, day: date, expected: DayType) -> None:
    assert singapore.day_type(day) is expected


def test_observed_mondays_say_they_are_observed(singapore) -> None:
    for day in (date(2026, 6, 1), date(2026, 8, 10), date(2026, 11, 9)):
        name = singapore.holiday_name(day)
        assert name is not None and "observed" in name


def test_the_same_day_differs_between_singapore_and_mainland_china(singapore, mainland) -> None:
    assert mainland.day_type(date(2026, 1, 4)) is DayType.MAKEUP_WORKDAY
    assert singapore.day_type(date(2026, 1, 4)) is DayType.WEEKEND
    assert mainland.day_type(date(2026, 10, 1)) is DayType.HOLIDAY
    assert singapore.day_type(date(2026, 10, 1)) is DayType.WORKDAY


def test_a_singapore_year_without_data_is_unknown_not_a_workday(singapore) -> None:
    assert singapore.day_type(date(2027, 3, 9)) is None
    assert singapore.day_type(date(2024, 3, 12)) is None
