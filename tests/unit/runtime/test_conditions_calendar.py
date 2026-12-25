"""``SharedCalendar`` 年份覆盖元信息（BUG-26 支撑）。"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from habitus.conditions import DayType
from habitus.config.locale import LocaleConfig
from habitus.runtime.conditions import SharedCalendar, local_calendar


def _year(region: str, year: int) -> dict[str, object]:
    return {
        "region": region,
        "year": year,
        "source": "测试用放假安排",
        "version": "t1",
        "weekend": [5, 6],
        "holidays": {f"{year}-01-01": "元旦"},
        "makeup_workdays": [],
    }


def test_shared_calendar_exposes_covered_years_and_updates_on_refresh(tmp_path: Path) -> None:
    cn = local_calendar(SimpleNamespace(locale=LocaleConfig(region="CN")))  # type: ignore[arg-type]
    sg = local_calendar(SimpleNamespace(locale=LocaleConfig(region="SG")))  # type: ignore[arg-type]
    us = local_calendar(SimpleNamespace(locale=LocaleConfig(region="US")))  # type: ignore[arg-type]

    assert cn.years == (2025, 2026)
    assert sg.years == (2025, 2026)
    assert us.years == ()

    (tmp_path / "2026.json").write_text(json.dumps(_year("CN", 2026)), encoding="utf-8")
    custom = SharedCalendar("CN", tmp_path)
    assert custom.years == (2026,)
    assert custom.day_type(date(2027, 1, 1)) is None

    (tmp_path / "2027.json").write_text(json.dumps(_year("CN", 2027)), encoding="utf-8")
    assert custom.refresh() is True
    assert custom.years == (2026, 2027)
    assert custom.day_type(date(2027, 1, 1)) is DayType.HOLIDAY
