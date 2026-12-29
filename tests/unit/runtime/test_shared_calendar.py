from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from habitus.conditions import DayType, DayTypeCalendar
from habitus.conditions.calendar_data import bundled_holiday_directory, load_holiday_table
from habitus.config.locale import LocaleConfig
from habitus.runtime.conditions import SharedCalendar, local_calendar


def _year(year: int) -> dict[str, object]:
    return {
        "region": "CN",
        "year": year,
        "source": "测试用的假想安排",
        "version": "t1",
        "weekend": [5, 6],
        "holidays": {f"{year}-01-01": "元旦"},
        "makeup_workdays": [],
    }


def test_a_year_added_later_is_picked_up_by_the_generation_refresh(tmp_path: Path) -> None:
    calendar = SharedCalendar("CN", str(tmp_path))
    assert isinstance(calendar, DayTypeCalendar)
    new_year = date(2099, 1, 1)
    assert calendar.day_type(new_year) is None and calendar.problems == ()
    (tmp_path / "2099.json").write_text(json.dumps(_year(2099)), encoding="utf-8")
    assert calendar.refresh() is True
    assert calendar.day_type(new_year) is DayType.HOLIDAY
    assert calendar.version.endswith("2099@t1") and calendar.refresh() is False
    (tmp_path / "2100.json").write_text("{", encoding="utf-8")
    calendar.refresh()
    assert calendar.day_type(new_year) is DayType.HOLIDAY and len(calendar.problems) == 1


def test_each_day_is_labelled_by_where_he_was_that_day(tmp_path: Path) -> None:
    (tmp_path / "2099.json").write_text(json.dumps(_year(2099)), encoding="utf-8")
    moved = date(2099, 6, 1)
    calendar = SharedCalendar("CN", str(tmp_path), region_on=lambda day: "CN" if day < moved else "US")
    assert calendar.day_type(date(2099, 1, 1)) is DayType.HOLIDAY
    later = date(2099, 10, 1)
    assert calendar.day_type(later) is None


def test_the_bundled_mainland_data_follows_the_state_council_notices() -> None:
    directory = bundled_holiday_directory("CN")
    assert directory is not None
    table = load_holiday_table("CN", directory)
    assert sorted(table.years) == [2025, 2026]
    first, second = table.years[2025], table.years[2026]
    assert "国办发明电〔2024〕12号" in first.source and "国办发明电〔2025〕7号" in second.source
    assert (len(first.holidays), len(first.makeup_workdays)) == (28, 5)
    assert (len(second.holidays), len(second.makeup_workdays)) == (33, 6)
    assert (
        table.day_type(date(2025, 10, 8)) is DayType.HOLIDAY
        and table.holiday_name(date(2025, 10, 8)) == "国庆节、中秋节"
    )
    assert table.day_type(date(2025, 10, 11)) is DayType.MAKEUP_WORKDAY
    assert (
        table.day_type(date(2025, 1, 26)) is DayType.MAKEUP_WORKDAY
        and table.day_type(date(2025, 2, 4)) is DayType.HOLIDAY
    )
    assert (
        table.day_type(date(2026, 2, 23)) is DayType.HOLIDAY
        and table.day_type(date(2026, 2, 28)) is DayType.MAKEUP_WORKDAY
    )
    assert table.day_type(date(2026, 10, 10)) is DayType.MAKEUP_WORKDAY
    assert table.day_type(date(2026, 10, 8)) is DayType.WORKDAY
    assert bundled_holiday_directory("US") is None


def test_the_calendar_reads_the_bundled_data_unless_a_directory_is_configured(tmp_path: Path) -> None:
    national_day = date(2026, 10, 1)
    default = local_calendar(SimpleNamespace(locale=LocaleConfig(region="CN")))  # type: ignore[arg-type]
    assert default.day_type(national_day) is DayType.HOLIDAY and default.problems == ()
    assert default.version.endswith("CN2025@2024-11-12+CN2026@2025-11-04")
    singapore = local_calendar(SimpleNamespace(locale=LocaleConfig()))  # type: ignore[arg-type]
    assert singapore.version.endswith("SG2025@2026-06-19+SG2026@2026-06-19") and singapore.problems == ()
    assert singapore.day_type(national_day) is DayType.WORKDAY
    (tmp_path / "2026.json").write_text(json.dumps(_year(2026)), encoding="utf-8")
    configured = local_calendar(SimpleNamespace(locale=LocaleConfig(region="CN", calendar_path=str(tmp_path))))  # type: ignore[arg-type]
    assert configured.day_type(national_day) is DayType.WORKDAY
    assert configured.day_type(date(2026, 1, 1)) is DayType.HOLIDAY and configured.day_type(date(2025, 1, 1)) is None
    elsewhere = local_calendar(SimpleNamespace(locale=LocaleConfig(region="US")))  # type: ignore[arg-type]
    assert elsewhere.day_type(national_day) is None
