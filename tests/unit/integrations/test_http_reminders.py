from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from habitus.integrations.http_api import create_http_app
from habitus.integrations.http_api.handlers import RuntimeHTTPHandlers
from habitus.runtime import Runtime
from habitus.runtime.foresight_outlet import OPTIONS, ClaimedReminder

CST = timezone(timedelta(hours=8))
AT = datetime(2026, 10, 22, 15, 52, 10, tzinfo=CST)


def _runtime(claimed: tuple[ClaimedReminder, ...], *, enabled: bool = True) -> Runtime:
    runtime = object.__new__(Runtime)
    runtime.reminders_enabled = lambda: enabled  # type: ignore[method-assign]
    runtime.claim_reminders = AsyncMock(return_value=claimed)  # type: ignore[method-assign]
    runtime.conversation_protocols = lambda: ("codex_rollout", "claude_code")  # type: ignore[method-assign]
    runtime.start = AsyncMock()  # type: ignore[method-assign]
    runtime.close = AsyncMock()  # type: ignore[method-assign]
    return runtime


def test_the_claim_route_returns_the_outlet_shape_and_advertises_the_feature() -> None:
    claimed = (
        ClaimedReminder(
            "e1",
            "写周报",
            "周四下午你一般会写周报，这周的还没写。",
            OPTIONS,
            AT.replace(hour=18, minute=0, second=0),
            AT + timedelta(minutes=30),
            AT,
        ),
    )
    runtime = _runtime(claimed)
    handlers = RuntimeHTTPHandlers(runtime)
    assert "reminders_v1" in handlers.capabilities().features
    app = create_http_app(runtime)
    body = {"host": "codex", "session": "codex-thread-1", "at": AT.isoformat(), "limit": 3}
    with TestClient(app, base_url="http://127.0.0.1:8787", raise_server_exceptions=False) as client:
        response = client.post("/api/v1/reminders/claim", json=body)
        assert response.status_code == 200, response.text
        (reminder,) = response.json()["result"]["reminders"]
        assert reminder == {
            "request_id": "e1",
            "kind": "写周报",
            "text": "周四下午你一般会写周报，这周的还没写。",
            "options": list(OPTIONS),
            "deadline": "2026-10-22T18:00:00+08:00",
            "lease_until": "2026-10-22T16:22:10+08:00",
            "claimed_at": "2026-10-22T15:52:10+08:00",
        }
        runtime.claim_reminders.assert_awaited_once_with(host="codex", session="codex-thread-1", at=AT, limit=3)  # type: ignore[attr-defined]
        for bad in (
            {**body, "host": "Codex Desktop"},
            {**body, "at": "2026-10-22T15:52:10"},
            {**body, "limit": 0},
            {**body, "limit": 21},
            {**body, "limit": True},
            {**body, "extra": 1},
            {**body, "session": " codex-thread-1"},
        ):
            assert client.post("/api/v1/reminders/claim", json=bad).status_code == 400, bad
        runtime.claim_reminders.return_value = ()  # type: ignore[attr-defined]
        assert client.post("/api/v1/reminders/claim", json=body).json()["result"] == {"reminders": []}
    with TestClient(app, base_url="http://example.com", raise_server_exceptions=False) as client:
        assert client.post("/api/v1/reminders/claim", json=body).status_code == 400


def test_the_feature_is_advertised_only_while_the_foresight_layer_carries_an_outlet() -> None:
    from types import SimpleNamespace

    runtime = object.__new__(Runtime)
    runtime.conversation_protocols = lambda: ("codex_rollout",)  # type: ignore[method-assign]
    runtime.start = AsyncMock()  # type: ignore[method-assign]
    runtime.close = AsyncMock()  # type: ignore[method-assign]
    for outlet, advertised in ((None, False), (object(), True)):
        runtime.components = SimpleNamespace(outlet=outlet)  # type: ignore[assignment]
        assert runtime.reminders_enabled() is advertised
        with TestClient(create_http_app(runtime), base_url="http://127.0.0.1:8787") as client:
            features = client.get("/api/v1/capabilities").json()["result"]["features"]
        assert ("reminders_v1" in features) is advertised


def test_the_runtime_refuses_a_non_positive_limit_and_a_naive_moment() -> None:
    import asyncio
    from types import SimpleNamespace

    from habitus.config.foresight import ForesightConfig

    runtime = object.__new__(Runtime)
    runtime._state = __import__("habitus.runtime.runtime", fromlist=["RuntimeState"]).RuntimeState.READY  # type: ignore[attr-defined]
    runtime.config = SimpleNamespace(foresight=ForesightConfig(enabled=False))  # type: ignore[assignment]
    runtime.components = SimpleNamespace(outlet=None)  # type: ignore[assignment]
    assert asyncio.run(runtime.claim_reminders(host="codex", session="s", at=AT, limit=3)) == ()
    for bad in (0, -1):
        with pytest.raises(ValueError, match="limit"):
            asyncio.run(runtime.claim_reminders(host="codex", session="s", at=AT, limit=bad))
    with pytest.raises(ValueError, match="timezone"):
        asyncio.run(runtime.claim_reminders(host="codex", session="s", at=datetime(2026, 10, 22, 15), limit=1))
    assert datetime.now(UTC).tzinfo is UTC


def test_a_limit_above_the_configured_cap_is_claimed_up_to_the_cap() -> None:
    from types import SimpleNamespace

    from habitus.config.foresight import ForesightConfig

    asked: list[int] = []

    class Outlet:
        def claim(
            self, host: str, session: str, at: datetime, limit: int, *, hold: object = None
        ) -> tuple[ClaimedReminder, ...]:
            asked.append(limit)
            return tuple(
                ClaimedReminder(f"e{index}", "写周报", "周报还没写。", OPTIONS, AT + timedelta(hours=1), AT + timedelta(minutes=30), AT)
                for index in range(limit)
            )

    runtime = object.__new__(Runtime)
    runtime._state = __import__("habitus.runtime.runtime", fromlist=["RuntimeState"]).RuntimeState.READY  # type: ignore[attr-defined]
    runtime.config = SimpleNamespace(foresight=ForesightConfig())  # type: ignore[assignment]
    never_hold = SimpleNamespace(for_one_claim=lambda: lambda request, at: False)
    runtime.components = SimpleNamespace(outlet=Outlet(), claim_check=never_hold)  # type: ignore[assignment]
    runtime.conversation_protocols = lambda: ("codex_rollout",)  # type: ignore[method-assign]
    runtime.start = AsyncMock()  # type: ignore[method-assign]
    runtime.close = AsyncMock()  # type: ignore[method-assign]
    cap = ForesightConfig().outlet_claim_limit
    with TestClient(create_http_app(runtime), base_url="http://127.0.0.1:8787") as client:
        for limit, expected in ((1, 1), (cap, cap), (cap + 1, cap), (20, cap)):
            body = {"host": "codex", "session": "codex-thread-1", "at": AT.isoformat(), "limit": limit}
            response = client.post("/api/v1/reminders/claim", json=body)
            assert response.status_code == 200, response.text
            assert len(response.json()["result"]["reminders"]) == expected, limit
    assert asked == [1, cap, cap, cap]


def test_the_reminder_report_route_and_its_feature_are_gone() -> None:
    from types import SimpleNamespace

    runtime = object.__new__(Runtime)
    runtime.conversation_protocols = lambda: ("codex_rollout",)  # type: ignore[method-assign]
    runtime.start = AsyncMock()  # type: ignore[method-assign]
    runtime.close = AsyncMock()  # type: ignore[method-assign]
    runtime.components = SimpleNamespace(outlet=object())  # type: ignore[assignment]
    with TestClient(create_http_app(runtime), base_url="http://127.0.0.1:8787", raise_server_exceptions=False) as client:
        features = client.get("/api/v1/capabilities").json()["result"]["features"]
        assert "reminders_v1" in features and "reminders_report_v1" not in features
        assert client.get("/api/v1/reminders").status_code == 404
