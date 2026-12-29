from __future__ import annotations

import asyncio
from datetime import date, timedelta
from pathlib import Path

import pytest

from habitus.behavior.fusion.lanes.physical.model import PhysicalDeliveryError
from habitus.runtime.health import RuntimeHealthStatus
from tests.unit.physical_downstream.site import (
    MEDICINE,
    RUN,
    WEEKLY,
    Named,
    World,
    at,
    day_delivery,
    delivery,
)

D13 = date(2026, 4, 13)


def test_s2_no_physical_record_the_session_branch_generates_and_the_physical_one_costs_nothing(tmp_path: Path) -> None:
    world = World(tmp_path, start=at(D13, 0))
    try:
        world.router.pick_default = Named("写周报")
        for offset in range(3):
            day = D13 + timedelta(days=offset)
            world.set_clock(at(day, 9, 2))
            world.turn("conv", at(day, 9), "帮我写本周周报")
            calls = len(world.router.calls)
            world.generation_hours(day + timedelta(days=1))
            assert [call.kind for call in world.router.calls[calls:] if call.kind == "pick"] == []
        assert world.marks("session") == ["2026-04-14", "2026-04-15", "2026-04-16"]
        assert world.router.physical_calls() == []
        assert not [errors for errors in world.slots if any(error is not None for error in errors.values())]
        assert world.tokens("session") and all(token == WEEKLY for token in world.tokens("session").values())
        health = asyncio.run(world.runtime.health())
        flagged = [
            check
            for check in health.checks
            if check.status is not RuntimeHealthStatus.HEALTHY and "generation" in check.name
        ]
        assert flagged == []
    finally:
        world.close()


def test_s4_the_physical_entry_fusion_and_reduction_land_records_and_pick_at_the_reduction(tmp_path: Path) -> None:
    world = World(tmp_path, start=at(D13, 0))
    try:
        payload = delivery(
            "d-1",
            [("吃药", at(D13, 8), at(D13, 8, 10)), ("跑步", at(D13, 18), at(D13, 18, 30))],
            [(at(D13, 0), at(D13, 20), "observing"), (at(D13, 20), at(D13 + timedelta(days=1), 0), "not_worn")],
            sent_at=at(D13 + timedelta(days=1), 0),
        )
        outcomes = world.deliver(payload, now=at(D13 + timedelta(days=1), 0, 5))
        assert len(outcomes) == 3
        assert world.router.physical_calls() == []
        again = world.deliver(payload)
        assert [item.disposition.value for item in again] != [item.disposition.value for item in outcomes]
        world.set_clock(at(D13 + timedelta(days=1), 1, 30))
        world.reduce()
        assert len(world.router.physical_calls()) == 2
        assert sorted(world.tokens("physical").values()) == sorted([MEDICINE, RUN])
        assert len(world.gaps("physical")) == 1
        with pytest.raises(PhysicalDeliveryError):
            world.deliver(day_delivery(D13 - timedelta(days=30), [("吃药", 8, 0, 10)]))
    finally:
        world.close()
