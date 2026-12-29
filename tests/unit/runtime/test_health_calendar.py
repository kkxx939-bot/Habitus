from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from habitus.config.locale import LocaleConfig
from habitus.runtime.conditions import SharedCalendar, local_calendar
from habitus.runtime.health import (
    RuntimeHealthCheck,
    RuntimeHealthService,
    RuntimeHealthStatus,
    calendar_checks,
)


def _year_doc(region: str, year: int) -> dict[str, object]:
    return {
        "region": region,
        "year": year,
        "source": "测试用放假安排",
        "version": "t1",
        "weekend": [5, 6],
        "holidays": {f"{year}-01-01": "元旦"},
        "makeup_workdays": [],
    }


def _health_service(calendar: object, *, zone: ZoneInfo, now: datetime) -> RuntimeHealthService:
    pipeline = SimpleNamespace(
        lane="session",
        scene=SimpleNamespace(calendar=calendar),
        generation=SimpleNamespace(
            last_result=None,
            retry_at=None,
            stuck=None,
            look_error=None,
            rewound=None,
            generation=SimpleNamespace(marks=SimpleNamespace(latest=lambda: None)),
        ),
        queue=SimpleNamespace(state=None, settings=None),
    )
    components = SimpleNamespace(pipelines=(pipeline,), model_queue=None)
    return RuntimeHealthService(components, zone=zone, clock=lambda: now)  # type: ignore[arg-type]


def test_2026_covered_calendar_is_healthy_until_30_day_year_end_window() -> None:
    cn = local_calendar(SimpleNamespace(locale=LocaleConfig(region="CN")))  # type: ignore[arg-type]
    sg = local_calendar(SimpleNamespace(locale=LocaleConfig(region="SG")))  # type: ignore[arg-type]

    assert calendar_checks(cn, date(2026, 6, 15)) == []
    assert calendar_checks(sg, date(2026, 12, 1)) == []


def test_year_end_within_30_days_without_next_year_emits_degraded_advance_warning() -> None:
    cn = local_calendar(SimpleNamespace(locale=LocaleConfig(region="CN")))  # type: ignore[arg-type]

    for day in (date(2026, 12, 2), date(2026, 12, 24)):
        (check,) = calendar_checks(cn, day)
        assert check.name == "calendar"
        assert check.status is RuntimeHealthStatus.DEGRADED
        assert check.critical is False
        assert "2027" in check.detail
        assert "CN" in check.detail
        assert "locale.calendar_path" in check.detail


def test_crossing_into_2027_without_holiday_data_reports_calendar_degraded(monkeypatch) -> None:
    sg = local_calendar(SimpleNamespace(locale=LocaleConfig(region="SG")))  # type: ignore[arg-type]
    monkeypatch.setattr("habitus.runtime.health._model_queue_checks", lambda _q: [])

    service = _health_service(sg, zone=ZoneInfo("Asia/Singapore"), now=datetime(2026, 12, 31, 16, 30, tzinfo=UTC))
    checks = {item.name: item for item in service._generation_checks("running")}
    check = checks["calendar"]
    assert check.status is RuntimeHealthStatus.DEGRADED
    assert check.critical is False
    assert "missing 2027" in check.detail
    assert "SG" in check.detail
    assert "locale.calendar_path" in check.detail

    utc_service = _health_service(sg, zone=ZoneInfo("UTC"), now=datetime(2026, 12, 31, 16, 30, tzinfo=UTC))
    utc_check = {item.name: item for item in utc_service._generation_checks("running")}["calendar"]
    assert utc_check.status is RuntimeHealthStatus.DEGRADED and "upcoming 2027" in utc_check.detail


def test_custom_2027_calendar_path_and_live_refresh_recover_to_healthy(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "2026.json").write_text(json.dumps(_year_doc("CN", 2026)), encoding="utf-8")
    cal = local_calendar(SimpleNamespace(locale=LocaleConfig(region="CN", calendar_path=str(tmp_path))))  # type: ignore[arg-type]

    assert len(calendar_checks(cal, date(2027, 1, 1))) == 1
    assert len(calendar_checks(cal, date(2026, 12, 24))) == 1

    (tmp_path / "2027.json").write_text(json.dumps(_year_doc("CN", 2027)), encoding="utf-8")
    assert cal.refresh() is True
    assert calendar_checks(cal, date(2026, 12, 24)) == []
    assert calendar_checks(cal, date(2027, 1, 1)) == []
    assert calendar_checks(cal, date(2027, 6, 15)) == []

    async def healthy_queue() -> RuntimeHealthCheck:
        return RuntimeHealthCheck("memory_queue", RuntimeHealthStatus.HEALTHY, "empty")

    service = _health_service(cal, zone=ZoneInfo("Asia/Shanghai"), now=datetime(2027, 1, 1, 1, 0, tzinfo=UTC))
    for name in (
        "_runtime_check",
        "_lifecycle_storage_check",
        "_memory_worker_check",
        "_lifecycle_check",
        "_lifecycle_capacity_check",
        "_observability_check",
    ):
        monkeypatch.setattr(
            service, name, lambda *_args, name=name: RuntimeHealthCheck(name, RuntimeHealthStatus.HEALTHY, "")
        )
    monkeypatch.setattr(service, "_behavior_checks", lambda *_args: [])
    monkeypatch.setattr(service, "_queue_check", healthy_queue)
    monkeypatch.setattr("habitus.runtime.health._model_queue_checks", lambda _q: [])
    monkeypatch.setattr("habitus.runtime.health.model_checks", lambda _c: [])
    report = asyncio.run(service.report("running"))
    assert report.status is RuntimeHealthStatus.HEALTHY
    assert "calendar" not in {item.name for item in report.checks}


def test_unbundled_region_corrupt_files_and_stub_calendars(tmp_path: Path) -> None:
    us = local_calendar(SimpleNamespace(locale=LocaleConfig(region="US")))  # type: ignore[arg-type]
    (us_check,) = calendar_checks(us, date(2026, 6, 15))
    assert us_check.status is RuntimeHealthStatus.DEGRADED and "2026" in us_check.detail and "US" in us_check.detail

    (tmp_path / "2027.json").write_text("{broken", encoding="utf-8")
    broken = SharedCalendar("CN", tmp_path)
    (broken_check,) = calendar_checks(broken, date(2027, 1, 1))
    assert "2027.json" in broken_check.detail and "missing 2027" in broken_check.detail
    assert len(broken_check.detail) <= 500

    assert calendar_checks(None, date(2027, 1, 1)) == []
    assert calendar_checks(SimpleNamespace(problems=()), date(2027, 1, 1)) == []
