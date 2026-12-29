from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

from tests.unit.physical_downstream.site import (
    MEDICINE,
    Named,
    World,
    at,
    day_delivery,
    delivery,
)

D13 = date(2026, 4, 13)
MORNING = [("吃药", 8, 0, 10)]


def _session(world: World) -> None:
    world.router.pick_default = Named("写周报")


def test_c8_a_physical_word_picked_on_two_days_is_in_use_next_generation_with_a_concept(tmp_path: Path) -> None:
    world = World(tmp_path, start=at(D13, 0))
    try:
        world.physical_days(D13, [MORNING, MORNING, []])
        assert MEDICINE in world.in_use("physical")
        assert (world.scene("physical") / "concepts" / f"{MEDICINE}.md").is_file()
    finally:
        world.close()


def _due(world: World, lane: str, identity: str, kind: str, day: date) -> None:
    world.use(lane, kind)
    world.earn(lane, kind, at(day, 0))
    world.expect(lane, identity, kind, window=(at(day, 9), at(day, 9, 30)), deadline=at(day, 23, 59))


def _spoken_pill(world: World, day: date) -> None:
    world.use("physical", MEDICINE)
    item = world.expect("physical", "pill", MEDICINE, window=(at(day, 7, 30), at(day, 8)), deadline=at(day, 10))
    world.spoken("physical", item, at(day, 8))


def _unsealed_today(world: World) -> date:
    world.physical_days(D13, [MORNING, MORNING])
    today = D13 + timedelta(days=2)
    assert today.isoformat() in world.marks("physical"), "the physical branch has no generation today"
    world.deliver(
        delivery("late", [("吃药", at(today, 10), at(today, 10, 10))],
                 [(at(today, 0), at(today, 10, 15), "observing")], sent_at=at(today, 10, 15)),
        now=at(today, 10, 15),
    )
    return today


def _unsealed_before_generation(world: World) -> date:
    world.physical_days(D13, [MORNING])
    yesterday = D13 + timedelta(days=1)
    today = yesterday + timedelta(days=1)
    world.deliver(day_delivery(yesterday, MORNING), now=at(today, 0, 5))
    world.slots_between(at(today, 0), at(today, 0, 45))
    world.set_clock(at(today, 1))
    world.deliver(
        delivery("late", [("吃药", at(today, 0, 40), at(today, 0, 50))],
                 [(at(today, 0), at(today, 1), "observing")], sent_at=at(today, 1)),
    )
    world.reduce()
    pipeline = world.runtime.components.pipeline("physical")
    assert pipeline is not None
    assert pipeline.generation.generation.sealed_day() == today, pipeline.generation.generation.ready()
    assert today.isoformat() not in world.marks("physical")
    return today


def _until_sealed(world: World, start: datetime, end: datetime) -> None:
    moment = start
    while moment <= end:
        world.slot(moment)
        world.drain(moment)
        moment += timedelta(minutes=15)


def test_c15_after_todays_generation_an_unsealed_physical_judgement_is_asked_once_when_it_is_sealed(
    tmp_path: Path,
) -> None:
    world = World(tmp_path, start=at(D13, 0))
    try:
        today = _unsealed_today(world)
        before = len(world.router.physical_calls())
        world.drain(at(today, 10, 20))
        world.slots_between(at(today, 10, 30), at(today, 10, 45))
        world.drain(at(today, 10, 50))
        assert len(world.router.physical_calls()) == before
        _until_sealed(world, at(today, 11), at(today, 13))
        assert len(world.router.physical_calls()) == before + 1
        assert world.tokens("physical")[f"{at(today, 10).isoformat(timespec='microseconds')} 吃药"] == MEDICINE
    finally:
        world.close()


def test_c16_before_todays_generation_the_queue_does_not_ask_for_an_unsealed_physical_judgement(
    tmp_path: Path,
) -> None:
    world = World(tmp_path, start=at(D13, 0))
    try:
        today = _unsealed_before_generation(world)
        before = len(world.router.physical_calls())
        report = world.drain(at(today, 1))
        assert report["physical"].done == () and set(report["physical"].owed) == {"retry", "sync"}, report
        world.slot(at(today, 1))
        assert today.isoformat() in world.marks("physical")
        assert len(world.router.physical_calls()) == before
        _until_sealed(world, at(today, 1, 15), at(today, 3))
        assert len(world.router.physical_calls()) == before + 1
        assert world.tokens("physical")[f"{at(today, 0, 40).isoformat(timespec='microseconds')} 吃药"] == MEDICINE
    finally:
        world.close()


def test_c17_an_upstream_not_watching_day_is_unobserved(
    tmp_path: Path,
) -> None:
    world = World(tmp_path, start=at(D13, 0))
    try:
        world.physical_days(D13, [MORNING])
        day = D13 + timedelta(days=1)
        world.use("physical", MEDICINE)
        world.deliver(day_delivery(day, [], state="not_worn"), now=at(day + timedelta(days=1), 0, 5))
        world.generation_hours(day + timedelta(days=1))
        world.physical_days(day + timedelta(days=1), [MORNING])
        assert any(day.isoformat() in str(gap.get("started_at")) for gap in world.gaps("physical"))
    finally:
        world.close()
