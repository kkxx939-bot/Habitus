from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from habitus.behavior.fusion.judgement import BehaviorClaim, BehaviorJudgement, JudgementStatusBasis
from habitus.behavior.fusion.lanes.session.protocol import SESSION_PROTOCOL
from habitus.behavior.fusion.lanes.session.recorder import session_observer
from habitus.behavior.fusion.writing import FusionVersions, publish_judgement
from habitus.behavior.observation import BehaviorObservation, BehaviorObservationBatch, BehaviorObservationEnvelope
from habitus.behavior.reduction import BehaviorReductionBusyError
from tests.unit.physical_downstream.site import WEEKLY, FrozenDatetime, Named, World, at

D = date(2026, 4, 13)
D1 = D + timedelta(days=1)
D2 = D + timedelta(days=2)
UNWATCHED = "未观测"


def world_of(tmp_path: Path, start: datetime, edit: Callable[[dict[str, Any]], None] | None = None) -> World:
    world = World(tmp_path, start=start, edit=edit, ticking=True)
    world.router.pick_default = Named("写周报")
    return world


def evening(world: World, day: date = D, *, last: tuple[int, int] = (22, 0)) -> None:
    world.round(at(day, 21))
    world.set_clock(at(day, 21, 7))
    world.turn("conv", at(day, 21, 5), "帮我写本周周报")
    moment = at(day, 21, 20)
    while moment <= at(day, *last):
        world.round(moment)
        moment += timedelta(minutes=20)


def unwatched(world: World) -> list[tuple[datetime, datetime]]:
    return sorted(
        (datetime.fromisoformat(item["started_at"]), datetime.fromisoformat(item["ended_at"]))
        for item in world.gaps("session")
        if item["gap_kind"] == UNWATCHED
    )


def near(value: datetime, wanted: datetime) -> bool:
    return abs((value - wanted).total_seconds()) < 1


def report(world: World, day: date, lane: str = "session") -> dict[str, Any]:
    path = world.scene(lane) / "generation" / "reports" / f"{day.isoformat()}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def closed(world: World, lane: str = "session") -> set[date]:
    return set(world.branch(lane).reduction_runner.closed_days())


def failing_once(error: BaseException, real: Callable[..., Any], times: int = 1) -> Callable[..., Any]:
    left = [times]

    def call(*args: Any, **kwargs: Any) -> Any:
        if left[0] > 0:
            left[0] -= 1
            raise error
        return real(*args, **kwargs)

    return call


def assert_would_generate(world: World, day: date) -> None:
    assert day - timedelta(days=1) in closed(world)
    assert day.isoformat() not in world.marks("session")


def test_closing_the_lid_over_midnight_lands_the_gap_seals_and_generates_in_one_round(tmp_path: Path) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        assert near(world.watched_until(), at(D, 22))
        errors = world.round(at(D1, 8))
        assert errors == {"session": None, "physical": None}
        (gap,) = unwatched(world)
        assert near(gap[0], at(D, 22)) and near(gap[1], at(D1, 8))
        assert D in closed(world)
        assert D1.isoformat() in world.marks("session")
        spans = [(item["started_at"], item["ended_at"]) for item in report(world, D1)["unwatched"]]
        assert any(near(datetime.fromisoformat(start), at(D, 22)) for start, _end in spans)
        assert near(world.watched_until(), at(D1, 8))
    finally:
        world.close()


def test_the_queue_sealing_first_does_not_stop_the_gap_landing_in_the_same_round(tmp_path: Path) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        world.set_clock(at(D1, 7, 59))
        asyncio.run(world.session.reduction_runner.run_once())
        assert D in closed(world) and D1.isoformat() not in world.marks("session")
        world.round(at(D1, 8))
        (gap,) = unwatched(world)
        assert near(gap[0], at(D, 22)) and near(gap[1], at(D1, 8))
        assert D1.isoformat() in world.marks("session")
        starts = [datetime.fromisoformat(item["started_at"]) for item in report(world, D1)["unwatched"]]
        assert any(near(start, at(D, 22)) for start in starts)
    finally:
        world.close()


def _blocker(world: World, available: datetime) -> BehaviorObservationEnvelope:
    observer = session_observer("conv-blocker")
    store = world.session.observations

    def mark(edge: str) -> BehaviorObservation:
        return BehaviorObservation.create(
            observer_id=observer,
            occurred_at=available,
            available_at=available,
            modality="session",
            semantics=f"挡住视界的一份{edge}",
            participants=[world.config.behavior.primary_subject],
            knowledge_state="observed",
            confidence=1.0,
            evidence_refs=[f"blocker#{edge}"],
            config=store.config,
        )

    envelope = BehaviorObservationEnvelope.create(
        observer_id=observer,
        protocol=SESSION_PROTOCOL,
        batch=BehaviorObservationBatch(observer_id=observer, observations=(mark("开始"), mark("结束"))),
        delivery_id="b" * 64,
        recorded_at=available,
        config=store.config,
    )
    store.put(envelope)
    return envelope


def _finish_blocker(world: World, envelope: BehaviorObservationEnvelope, at_: datetime) -> None:
    branch = world.session
    publish_judgement(
        observations=branch.observations,
        judgements=branch.judgements,
        receipts=branch.receipts,
        coverage=branch.coverage,
        envelope=envelope,
        judgement=BehaviorJudgement(
            judgement_no=1,
            covers=(1, 2),
            subjects=(),
            claim=BehaviorClaim(behavior=None, goal=None, summary=None, basis=()),
            status=None,
            status_basis=JudgementStatusBasis.UNOBSERVED,
        ),
        versions=FusionVersions("test_blocker_v1", "test_blocker_rule_v1"),
        judged_at=at_,
        validation_attempts=1,
        primary_subject=world.config.behavior.primary_subject,
    )


def test_a_gap_held_back_by_a_pinned_horizon_stops_the_generation_until_it_lands(tmp_path: Path) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        world.set_clock(at(D1, 7, 58))
        asyncio.run(world.session.reduction_runner.run_once())
        assert D in closed(world)
        envelope = _blocker(world, at(D1, 7, 59))
        world.round(at(D1, 8))
        assert unwatched(world) == []
        assert D1.isoformat() not in world.marks("session")
        _finish_blocker(world, envelope, at(D1, 8, 1))
        world.round(at(D1, 8, 5))
        (gap,) = [span for span in unwatched(world) if near(span[0], at(D, 22))]
        assert near(gap[1], at(D1, 8))
        assert D1.isoformat() in world.marks("session")
        starts = [datetime.fromisoformat(item["started_at"]) for item in report(world, D1)["unwatched"]]
        assert any(near(start, at(D, 22)) for start in starts)
    finally:
        world.close()


def test_staying_on_across_midnight_writes_no_gap_and_generates_at_the_first_round_from_one(tmp_path: Path) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world, last=(23, 40))
        moment = at(D, 23, 45)
        while moment <= at(D1, 1, 10):
            world.round(moment)
            generated = D1.isoformat() in world.marks("session")
            if moment < at(D1, 1):
                assert not generated, moment
            elif moment == at(D1, 1):
                assert generated and D in closed(world)
            moment += timedelta(minutes=5)
        assert unwatched(world) == []
    finally:
        world.close()


def test_several_days_off_lands_one_gap_seals_every_day_and_generates_only_today(tmp_path: Path) -> None:
    before = D - timedelta(days=1)
    world = world_of(tmp_path, at(before - timedelta(days=1), 21))
    try:
        world.use("session", WEEKLY, since=before - timedelta(days=30))
        evening(world, before - timedelta(days=1), last=(23, 40))
        world.rounds(at(before, 0), at(before, 1, 20), every=timedelta(minutes=20))
        evening(world, before, last=(23, 40))
        world.rounds(at(D, 0), at(D, 20), every=timedelta(minutes=20))
        assert world.marks("session")[-1] == D.isoformat()
        back = D + timedelta(days=4)
        world.round(at(back, 9))
        gaps = unwatched(world)
        assert near(gaps[-1][0], at(D, 20)) and near(gaps[-1][1], at(back, 9))
        assert {D + timedelta(days=n) for n in range(4)} <= closed(world)
        assert [mark for mark in world.marks("session") if mark > D.isoformat()] == [back.isoformat()]
        gate = world.scene("session") / "gate" / "session"
        for n in range(4):
            body = json.loads((gate / f"{(D + timedelta(days=n)).isoformat()}.json").read_text(encoding="utf-8"))
            assert body["table_through"] == before.isoformat()
            assert body["previous"] == (D + timedelta(days=n - 1)).isoformat()
    finally:
        world.close()


def test_a_restart_writes_the_time_it_was_down_and_does_not_generate_again(tmp_path: Path) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        world.round(at(D1, 9))
        assert D1.isoformat() in world.marks("session") and near(world.watched_until(), at(D1, 9))
    finally:
        world.close()
    world = world_of(tmp_path, at(D1, 10))
    try:
        generation = world.runtime.components.pipeline("session").generation.generation
        calls: list[int] = []
        real = generation.clean_leftovers

        def counted() -> int:
            calls.append(1)
            return real()

        generation.clean_leftovers = counted  # type: ignore[method-assign]
        world.round(at(D1, 10))
        assert any(near(start, at(D1, 9)) and near(end, at(D1, 10)) for start, end in unwatched(world))
        report_before = report(world, D1)
        world.round(at(D1, 10, 5))
        assert calls == [1]
        assert report(world, D1) == report_before
    finally:
        world.close()


def _write_mark(world: World, moment: datetime) -> None:
    world.mark_path.parent.mkdir(parents=True, exist_ok=True)
    world.mark_path.write_text(json.dumps({"watched_until": moment.isoformat()}), encoding="utf-8")


def test_the_first_start_writes_no_gap_and_leaves_a_mark(tmp_path: Path) -> None:
    world = world_of(tmp_path, at(D, 10))
    try:
        assert not world.mark_path.exists()
        world.round(at(D, 10))
        assert unwatched(world) == [] and near(world.watched_until(), at(D, 10))
    finally:
        world.close()


@pytest.mark.parametrize(
    ("now", "written"),
    [
        (at(D, 10, 20), False),
        (at(D, 10, 30), False),
        (at(D, 10, 30) + timedelta(microseconds=1), True),
    ],
)
def test_a_new_process_writes_only_a_stretch_longer_than_the_tolerance(
    tmp_path: Path, now: datetime, written: bool
) -> None:
    world = world_of(tmp_path, now)
    try:
        _write_mark(world, at(D, 10))
        world.round(now)
        assert bool(unwatched(world)) is written
        assert near(world.watched_until(), now)
    finally:
        world.close()


def test_a_clock_moved_back_a_little_writes_nothing_and_keeps_the_mark(tmp_path: Path) -> None:
    world = world_of(tmp_path, at(D, 10))
    try:
        _write_mark(world, at(D, 10, 0) + timedelta(seconds=2))
        world.round(at(D, 10))
        assert unwatched(world) == []
        assert world.watched_until() == at(D, 10) + timedelta(seconds=2)
    finally:
        world.close()


SEAMS = ("observations.put", "judgements.put_payload", "receipts.put", "coverage.record")


def _break(world: World, monkeypatch: pytest.MonkeyPatch, seam: str, times: int = 1) -> OSError:
    store_name, method = seam.split(".")
    store = getattr(world.session, store_name)
    error = OSError(f"disk hiccup at {seam}")
    monkeypatch.setattr(store, method, failing_once(error, getattr(store, method), times))
    return error


@pytest.mark.parametrize("seam", SEAMS)
def test_a_gap_broken_half_way_is_completed_next_round_as_the_same_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seam: str
) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        error = _break(world, monkeypatch, seam)
        world.round(at(D1, 8))
        loop = world.loop("session")
        assert loop.last_error is error
        assert D1.isoformat() not in world.marks("session")
        assert near(world.watched_until(), at(D, 22))
        if seam in ("observations.put", "judgements.put_payload"):
            assert D in closed(world)
        world.round(at(D1, 8, 5))
        assert loop.last_error is None
        gaps = unwatched(world)
        assert len(gaps) == 1
        assert near(gaps[0][0], at(D, 22)) and near(gaps[0][1], at(D1, 8))
        assert D1.isoformat() in world.marks("session")
        starts = [datetime.fromisoformat(item["started_at"]) for item in report(world, D1)["unwatched"]]
        assert any(near(start, at(D, 22)) for start in starts)
        world.rounds(at(D1, 21), at(D1, 21, 20), every=timedelta(minutes=20))
        world.rounds(at(D2, 1, 5), at(D2, 1, 5))
        assert D1 in closed(world) and D2.isoformat() in world.marks("session")
    finally:
        world.close()


def test_failing_rounds_in_a_row_write_only_the_first_stretch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        _break(world, monkeypatch, "observations.put", times=3)
        for minute in (0, 5, 10, 15):
            world.round(at(D1, 8, minute))
        (gap,) = unwatched(world)
        assert near(gap[0], at(D, 22)) and near(gap[1], at(D1, 8))
    finally:
        world.close()


def test_a_process_killed_half_way_completes_that_stretch_and_then_the_downtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        _break(world, monkeypatch, "judgements.put_payload")
        world.round(at(D1, 8))
    finally:
        world.close()
    monkeypatch.undo()
    world = world_of(tmp_path, at(D1, 11))
    try:
        world.round(at(D1, 11))
        first, second = unwatched(world)
        assert near(first[0], at(D, 22)) and near(first[1], at(D1, 8))
        assert second[0] == first[1] and near(second[1], at(D1, 11))
    finally:
        world.close()


def test_a_process_killed_half_way_and_restarted_in_another_zone_completes_the_stored_stretch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        _break(world, monkeypatch, "judgements.put_payload")
        world.round(at(D1, 8))
    finally:
        world.close()
    monkeypatch.undo()

    def tokyo(raw: dict[str, Any]) -> None:
        raw["locale"] = {**raw.get("locale", {}), "timezone": "Asia/Tokyo"}

    world = world_of(tmp_path, at(D1, 11), edit=tokyo)
    try:
        errors = world.round(at(D1, 11))
        assert errors["session"] is None
        first, _second = unwatched(world)
        assert near(first[0], at(D, 22)) and near(first[1], at(D1, 8))
        tz = ZoneInfo("Asia/Tokyo")
        world.round(datetime(D2.year, D2.month, D2.day, 1, 5, tzinfo=tz))
        assert world.loop("session").last_error is None
        assert D1 in closed(world)
    finally:
        world.close()


def test_a_gap_written_but_the_mark_not_pushed_is_not_written_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        mark = world.loop("session").gauge.mark
        error = OSError("mark write failed")
        monkeypatch.setattr(mark, "write", failing_once(error, mark.write))
        world.round(at(D1, 8))
        assert world.loop("session").last_error is error
        assert D1.isoformat() not in world.marks("session")
        world.round(at(D1, 8, 5))
        (gap,) = unwatched(world)
        assert near(gap[0], at(D, 22)) and near(gap[1], at(D1, 8))
        assert near(world.watched_until(), at(D1, 8, 5))
        assert D1.isoformat() in world.marks("session")
    finally:
        world.close()


def test_a_mark_that_cannot_be_written_for_forty_minutes_loses_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_of(tmp_path, at(D, 10))
    try:
        world.round(at(D, 10))
        mark = world.loop("session").gauge.mark
        monkeypatch.setattr(mark, "write", failing_once(OSError("mark write failed"), mark.write, times=8))
        world.rounds(at(D, 10, 5), at(D, 10, 40))
        assert world.loop("session").last_error is not None
        world.round(at(D, 10, 45))
        assert unwatched(world) == []
        assert near(world.watched_until(), at(D, 10, 45))
    finally:
        world.close()


def test_a_round_that_takes_long_is_not_counted_as_unwatched(tmp_path: Path) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        generation = world.runtime.components.pipeline("session").generation.generation
        real = generation.run

        async def slow(day: date) -> Any:
            result = await real(day)
            FrozenDatetime.moment = FrozenDatetime.moment + timedelta(minutes=40)
            return result

        generation.run = slow  # type: ignore[method-assign]
        world.round(at(D1, 8))
        assert D1.isoformat() in world.marks("session")
        world.round(at(D1, 8, 45))
        (gap,) = unwatched(world)
        assert near(gap[1], at(D1, 8))
    finally:
        world.close()


GOOD = at(D, 22).isoformat()
BAD_MARKS = {
    "truncated": '{"watched_until": "' + GOOD[:10],
    "not_json": "hello",
    "missing_field": "{}",
    "extra_field": json.dumps({"watched_until": GOOD, "pending": None}),
    "naive_time": json.dumps({"watched_until": GOOD[:19]}),
    "an_hour_ahead": json.dumps({"watched_until": at(D1, 9).isoformat()}),
}


@pytest.mark.parametrize("bad", sorted(BAD_MARKS))
def test_a_broken_mark_in_a_new_process_is_reported_and_replaced_without_a_gap(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, bad: str
) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
    finally:
        world.close()
    world = world_of(tmp_path, at(D1, 8))
    try:
        world.mark_path.write_text(BAD_MARKS[bad], encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            errors = world.round(at(D1, 8))
        assert errors["session"] is None
        assert unwatched(world) == []
        assert near(world.watched_until(), at(D1, 8))
        assert D in closed(world)
        assert [record for record in caplog.records if record.levelno == logging.WARNING and "mark" in record.message]
        events = world.runtime.components.infrastructure.observability.snapshot().recent_events
        assert [event for event in events if event.operation == "unwatched_mark"]
    finally:
        world.close()


@pytest.mark.parametrize("bad", sorted(BAD_MARKS))
def test_a_broken_mark_in_a_running_process_loses_nothing(tmp_path: Path, bad: str) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        world.mark_path.write_text(BAD_MARKS[bad], encoding="utf-8")
        world.round(at(D1, 8))
        (gap,) = unwatched(world)
        assert near(gap[0], at(D, 22)) and near(gap[1], at(D1, 8))
    finally:
        world.close()


def test_a_broken_mark_does_not_stop_completing_a_stored_half_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        evening(world)
        _break(world, monkeypatch, "judgements.put_payload")
        world.round(at(D1, 8))
    finally:
        world.close()
    monkeypatch.undo()
    world = world_of(tmp_path, at(D1, 11))
    try:
        world.mark_path.write_text("hello", encoding="utf-8")
        world.round(at(D1, 11))
        first, second = unwatched(world)
        assert near(first[0], at(D, 22)) and near(first[1], at(D1, 8))
        assert second[0] == first[1]
    finally:
        world.close()


def _midnight_without_generation(world: World) -> None:
    evening(world, last=(23, 40))
    world.rounds(at(D, 23, 50), at(D1, 0, 50), every=timedelta(minutes=10))
    world.set_clock(at(D1, 1))
    asyncio.run(world.session.reduction_runner.run_once())
    assert_would_generate(world, D1)


@pytest.mark.parametrize("failure", ["error", "busy"])
def test_a_failed_reduction_does_not_stop_the_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        _midnight_without_generation(world)
        runner = world.session.reduction_runner
        error: BaseException = RuntimeError("reduction broke") if failure == "error" else BehaviorReductionBusyError("x")
        monkeypatch.setattr(runner, "run_once", failing_once(error, runner.run_once))
        world.round(at(D1, 1, 5))
        assert D1.isoformat() in world.marks("session")
        assert world.loop("session").last_error is (error if failure == "error" else None)
    finally:
        world.close()


def test_one_branch_failing_does_not_stop_the_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = world_of(tmp_path, at(D, 21))
    try:
        _midnight_without_generation(world)
        physical = world.physical.reduction_runner
        monkeypatch.setattr(physical, "run_once", failing_once(RuntimeError("physical broke"), physical.run_once))
        errors = world.round(at(D1, 1, 5), lanes=("physical", "session"))
        assert errors["session"] is None and errors["physical"] is not None
        assert D1.isoformat() in world.marks("session")
    finally:
        world.close()


def _behavior_only(raw: dict[str, Any]) -> None:
    raw["foresight"] = {"enabled": False}
    raw["scene"] = {"enabled": False}


def _behavior_and_scene(raw: dict[str, Any]) -> None:
    raw["foresight"] = {"enabled": False}


@pytest.mark.parametrize(
    ("name", "edit", "generates"),
    [("behavior", _behavior_only, False), ("scene", _behavior_and_scene, True), ("all", None, True)],
)
def test_every_setup_writes_unwatched_on_the_session_branch_only(
    tmp_path: Path, name: str, edit: Callable[[dict[str, Any]], None] | None, generates: bool
) -> None:
    world = world_of(tmp_path, at(D, 21), edit=edit)
    try:
        session, physical = world.loop("session"), world.loop("physical")
        assert session.gauge is not None and physical.gauge is None
        assert (session.generation is not None) is generates and (physical.generation is not None) is generates
        evening(world)
        world.round(at(D1, 8))
        (gap,) = unwatched(world)
        assert near(gap[0], at(D, 22))
        assert world.mark_path.is_file()
        assert not (world.config.behavior_root / "physical" / world.mark_path.name).exists()
        assert [item for item in world.gaps("physical") if item["gap_kind"] == UNWATCHED] == []
        assert (D1.isoformat() in world.marks("session")) is generates
        if name == "all":
            assert world.config.foresight.enabled
    finally:
        world.close()
