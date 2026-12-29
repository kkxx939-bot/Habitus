from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from habitus.runtime.health import RuntimeHealthCheck, RuntimeHealthStatus, timezone_checks

PLUS_EIGHT = timezone(timedelta(hours=8))
NOW = datetime(2026, 4, 28, 2, 0, tzinfo=PLUS_EIGHT)


def test_a_system_offset_other_than_the_configured_one_is_reported() -> None:
    [check] = timezone_checks(ZoneInfo("Europe/London"), NOW)
    assert check.name == "timezone" and check.status is RuntimeHealthStatus.DEGRADED and check.critical is False
    assert "+0800" in check.detail and "Europe/London +0100" in check.detail


def test_the_same_offset_under_another_name_is_not_reported() -> None:
    for name in ("Asia/Shanghai", "Asia/Singapore"):
        assert timezone_checks(ZoneInfo(name), NOW) == [], name


def test_the_service_compares_the_configured_zone_even_without_a_generation(monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace

    from habitus.runtime.health import RuntimeHealthService

    async def none_check(*_args):  # type: ignore[no-untyped-def]
        return RuntimeHealthCheck("stub", RuntimeHealthStatus.HEALTHY, "")

    local_offset = datetime.now().astimezone().utcoffset()
    configured = "Etc/GMT-14" if local_offset == timedelta(hours=-12) else "Etc/GMT+12"
    service = RuntimeHealthService(
        SimpleNamespace(
            pipelines=(),
            model_queue=None,
        ),
        zone=ZoneInfo(configured),
    )  # type: ignore[arg-type]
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
    monkeypatch.setattr(service, "_queue_check", lambda: none_check())
    monkeypatch.setattr("habitus.runtime.health.model_checks", lambda _components: [])
    report = asyncio.run(service.report("running"))
    found = {item.name: item for item in report.checks}
    assert found["generation"].detail == "disabled"
    assert found["timezone"].status is RuntimeHealthStatus.DEGRADED and configured in found["timezone"].detail
    service.zone = None
    assert "timezone" not in {item.name for item in asyncio.run(service.report("running")).checks}
