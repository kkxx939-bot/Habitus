from __future__ import annotations

import asyncio
import dataclasses
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.kinds.ids import ClassId
from habitus.runtime.foresight_feedback import RETENTION, FeedbackLog
from habitus.runtime.foresight_said import SaidLine, SaidLog
from habitus.runtime.generation_weights import scene_branch_root
from habitus.scene.weights import WeightTable, WordEntry
from habitus.scene.weights.gate_day import GateDay
from habitus.scene.weights.gate_model import GateTable, WordGate
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.moments import TODAY_DID
from habitus.scene.weights.store import WeightStore
from tests.unit.runtime.daytime_site import DaytimeSite
from tests.unit.word_pick.site import CST

START = date(2026, 4, 6)
WEEKLY, OTHER = "s-k0002", "s-k0003"
SENTENCE = "该写周报了"
TARGET, BASE_LINE = 0.2, 0.70


def at(day: date, clock: str) -> datetime:
    hour, minute, *second = map(int, clock.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, *second, tzinfo=CST)


def day_of(index: int) -> date:
    return START + timedelta(days=index)


def request_id(day: date, number: int = 1) -> str:
    return f"session.{day:%Y%m%d}.{WEEKLY}.r{number}"


class World:
    def __init__(self, tmp_path: Path, **options: Any) -> None:
        self.site = DaytimeSite(tmp_path, **options)
        self.config = self.site.config
        self.trained: dict[date, WeightTable] = {}
        self.root = scene_branch_root(self.config, "session")
        branch = self.site.session
        branch.kind_store.update(
            lambda current: current.with_active(
                {
                    **current.active,
                    ClassId.parse(WEEKLY): START - timedelta(30),
                    ClassId.parse(OTHER): START - timedelta(30),
                }
            )
        )
        self.table(START - timedelta(days=1))
        GateStore(self.root, lane="session").write(
            GateDay(
                "session",
                START - timedelta(days=1),
                START - timedelta(days=2),
                None,
                BASE_LINE,
                (),
                GateTable(TARGET, BASE_LINE),
            )
        )

    def table(self, through: date) -> None:
        entry = WordEntry(WEEKLY, -1.0, {(TODAY_DID, OTHER): 2.0}, {}, 7, 1.0, None, (), START - timedelta(60))
        table = WeightTable("session", through, 4.0, 0.25, 0.93, 30, 6, 0.6, {WEEKLY: entry})
        WeightStore(self.root, lane="session", fallback_generations=self.config.lifecycle.fallback_generations).write(
            table
        )

    def turn(self, day: date, start: str, end: str, word: str, conversation: str = "c1") -> None:
        self.site.record(at(day, start), at(day, end), word, conversation=f"{conversation}-{day.isoformat()}")

    def claim(self, day: date, host_clock: str, conversation: str = "c1", server: str | None = None) -> Any:
        moment = at(day, host_clock)
        return self.site.claim(
            f"{conversation}-{day.isoformat()}", moment, server=None if server is None else at(day, server)
        )

    def ask(
        self, day: date, asked_clock: str, conversation: str = "c1", *, answer: str = "知道了", server: str | None = None
    ) -> int:
        moment = at(day, asked_clock)
        return self.site.ask(
            f"{conversation}-{day.isoformat()}",
            SENTENCE,
            moment,
            answer=answer,
            server=None if server is None else at(day, server),
        )

    def night(self, today: date, clock: str = "1:00") -> Any:
        self.site.reduce()
        generation = self.site.runtime.components.pipeline("session").generation.generation
        moment = at(today, clock)
        generation.clock = lambda: moment
        result = asyncio.run(generation.run(today))
        store = WeightStore(self.root, lane="session", fallback_generations=self.config.lifecycle.fallback_generations)
        if today - timedelta(days=1) in store.days():
            self.trained[today - timedelta(days=1)] = store.read(today - timedelta(days=1))
        self.table(today - timedelta(days=1))
        return result

    def record(self, day: date) -> GateDay:
        return GateStore(self.root, lane="session").read(day)

    def said_report(self, result: Any) -> dict[str, int]:
        step = next(item for item in result.steps if item.step == "gate")
        return dict(step.report["said"])

    def daytime(self, result: Any) -> dict[str, Any]:
        step = next(item for item in result.steps if item.step == "gate")
        return dict(step.report["daytime"])

    def verdicts(self, day: date) -> list[tuple[int, str, str | None]]:
        return [(line["segment"], line["verdict"], line["gate_day"]) for line in self.site.of(WEEKLY, day)]

    def close(self) -> None:
        self.site.close()


@pytest.fixture
def world(tmp_path: Path) -> Any:
    built = World(tmp_path)
    yield built
    built.close()


def _first(record: GateDay) -> Any:
    return next(item for item in record.segments if item.word == WEEKLY and item.number == 1)


def test_one_day_moment_by_moment_said_right_and_said_after_he_started(world: World) -> None:
    d, e = day_of(0), day_of(1)
    world.turn(d, "8:30", "9:00", OTHER)
    assert world.verdicts(d) == [(1, "说", (d - timedelta(1)).isoformat())]
    assert world.site.rows() == [
        {
            "request_id": request_id(d),
            "kind_token": WEEKLY,
            "text": SENTENCE,
            "deadline": at(d + timedelta(days=1), "0:00").isoformat(),
            "formed_at": at(d, "9:00").isoformat(),
            "level": 1,
            "day": d.isoformat(),
            "lane": "session",
            "daily_limit": 1,
            "confidence": pytest.approx(1.0 / (1.0 + math.exp(-1.0))),
        }
    ]
    (got,) = world.claim(d, "9:05:03")
    assert (got.request_id, got.text, got.claimed_at) == (request_id(d), SENTENCE, at(d, "9:05:03"))
    assert world.site.said(d) == []
    assert world.ask(d, "9:05:10") == 1
    assert world.site.said(d) == [
        {
            "schema": "habitus.said/v1",
            "request_id": request_id(d),
            "word": WEEKLY,
            "day": d.isoformat(),
            "reached_at": at(d, "9:00").isoformat(),
            "claimed_at": at(d, "9:05:10").isoformat(),
        }
    ]
    world.turn(d, "9:05", "9:19", OTHER)
    assert world.site.rows() == []
    world.turn(d, "10:00", "10:40", WEEKLY)
    assert world.claim(d, "10:10", conversation="c2") == ()

    first = world.night(e)
    record = world.record(d)
    segment = _first(record)
    assert (segment.said, segment.bucket.value, segment.result.value, segment.counted) == (True, "说了", "说对", True)
    assert record.table.line == BASE_LINE
    assert record.table.gate_of(WEEKLY) == WordGate(0.0, None)
    assert world.said_report(first) == {
        "unplaced": 0, "mismatched": 0, "after_start": 0, "shifted": 0, "unreadable": 0, "failed_days": 0, "no_table": 0,
    }

    world.turn(e, "14:00", "14:15", OTHER)
    (got,) = world.claim(e, "14:25:00")
    assert got.request_id == request_id(e)
    assert world.ask(e, "14:35:00") == 1
    world.turn(e, "14:30", "14:50", WEEKLY)
    second = world.night(e + timedelta(days=1))
    record = world.record(e)
    segment = _first(record)
    assert (segment.said, segment.bucket.value, segment.result.value, segment.counted) == (True, "说了", "不算", False)
    assert record.table.gate_of(WEEKLY) == WordGate(0.0, None)
    assert world.said_report(second)["after_start"] == 1


def test_several_days_soft_offset_step_up_and_natural_pre_action_recovery(world: World) -> None:
    d0, d1, d2, d3 = (day_of(i) for i in range(4))

    world.turn(d0, "8:30", "9:00", OTHER)
    assert [item.text for item in world.claim(d0, "9:05:03")] == [SENTENCE]
    assert world.ask(d0, "9:05:10") == 1
    world.turn(d0, "15:00", "15:30", WEEKLY)
    world.night(d1)
    assert world.record(d0).table.gate_of(WEEKLY) == WordGate(0.0, None)

    world.turn(d1, "8:30", "9:00", OTHER)
    assert [item.text for item in world.claim(d1, "9:05:03")] == [SENTENCE]
    assert world.ask(d1, "9:05:10") == 1
    world.turn(d1, "11:00", "11:10", OTHER, conversation="c2")
    world.night(d2)
    assert world.record(d1).table.gate_of(WEEKLY) == WordGate(0.08, None)

    world.turn(d2, "8:30", "9:00", OTHER)
    assert world.site.rows() == []
    assert world.verdicts(d2) == []
    world.turn(d2, "15:00", "15:30", WEEKLY)
    world.night(d3)
    seg2 = _first(world.record(d2))
    assert (seg2.bucket.value, seg2.said) == ("第2关", False)
    assert world.record(d2).table.gate_of(WEEKLY) == WordGate(0.0, None)

    world.turn(d3, "14:00", "14:15", OTHER)
    assert [row["request_id"] for row in world.site.rows()] == [request_id(d3)]
    assert [item.text for item in world.claim(d3, "14:30:03")] == [SENTENCE]
    assert world.ask(d3, "14:30:10") == 1
    world.turn(d3, "14:30", "14:50", WEEKLY)
    res3 = world.night(day_of(4))
    assert (_first(world.record(d3)).result.value, world.said_report(res3)["after_start"]) == ("不算", 1)


def test_a_late_morning_uses_the_older_record_then_the_new_one(world: World) -> None:
    d0, d1, d2 = day_of(0), day_of(1), day_of(2)
    world.turn(d0, "8:30", "9:00", OTHER)
    assert len(world.claim(d0, "9:05:03")) == 1
    assert world.ask(d0, "9:05:10") == 1
    world.site.reduce()

    world.turn(d1, "8:58", "9:00", OTHER)
    assert world.verdicts(d1) == [(1, "说", (START - timedelta(1)).isoformat())]
    assert [item.request_id for item in world.claim(d1, "9:05:03")] == [request_id(d1)]
    assert world.ask(d1, "9:05:10") == 1
    world.night(d1, "9:15")
    assert world.record(d0).table.gate_of(WEEKLY) == WordGate(0.08, None)

    result = world.night(d2)
    record = world.record(d1)
    segment = _first(record)
    assert (segment.said, segment.bucket.value, segment.result.value, segment.counted) == (True, "说了", "说错", True)
    assert record.table.gate_of(WEEKLY) == WordGate(0.16, None)
    assert world.said_report(result)["mismatched"] == 1
    assert world.daytime(result)["other_gate"] == 1


def _two_days(world: World) -> tuple[Any, Any]:
    d, e = day_of(0), day_of(1)
    on = world.config.foresight.enabled
    log = SaidLog(world.config.foresight_root / "session", lane="session")
    world.turn(d, "7:00", "7:20", WEEKLY, conversation="c0")
    world.turn(d, "8:30", "9:00", OTHER)
    if on:
        assert [item.request_id for item in world.claim(d, "9:05:03")] == [request_id(d)]
        assert world.ask(d, "9:05:10") == 1
    else:
        log.append(SaidLine(request_id(d), WEEKLY, d, at(d, "9:00"), at(d, "9:05:10")))
    world.turn(d, "9:05", "9:19", OTHER)
    world.turn(d, "10:00", "10:40", WEEKLY)
    first = world.night(e)
    world.turn(e, "14:00", "14:15", OTHER)
    if on:
        assert [item.request_id for item in world.claim(e, "14:30:03")] == [request_id(e)]
        assert world.ask(e, "14:30:10") == 1
    else:
        log.append(SaidLine(request_id(e), WEEKLY, e, at(e, "14:15"), at(e, "14:30:10")))
    world.turn(e, "14:30", "14:50", WEEKLY)
    second = world.night(e + timedelta(days=1))
    return first, second


def _weights_report(result: Any) -> dict[str, Any]:
    return dict(next(item for item in result.steps if item.step == "weights").report)


def _said_segment(record: GateDay) -> Any:
    (segment,) = [item for item in record.segments if item.word == WEEKLY and item.said]
    return segment


@pytest.mark.parametrize("learn", [True, False])
def test_a_reminder_taken_before_he_starts_is_marked_through_the_real_runtime(tmp_path: Path, learn: bool) -> None:
    d, e = day_of(0), day_of(1)
    worlds = {
        "on": World(tmp_path / "on", weights={"learn_reminded": learn}),
        "off": World(tmp_path / "off", foresight=False, weights={"learn_reminded": learn}),
    }
    try:
        runs = {name: _two_days(world) for name, world in worlds.items()}
        on, off = worlds["on"], worlds["off"]
        assert [on.trained[day].words[WEEKLY].natural_count for day in (d, e)] == [1, 2]
        assert [off.trained[day].words[WEEKLY].natural_count for day in (d, e)] == [2, 3]
        for result in runs["on"]:
            report = _weights_report(result)
            assert (report["reminded"], report["said"]) == (1, {"unreadable": 0, "failed_days": 0})
        assert all({"reminded", "said"}.isdisjoint(_weights_report(result)) for result in runs["off"])
        first, second = _said_segment(on.record(d)), _said_segment(on.record(e))
        assert (first.answer.value, first.result.value, first.counted) == ("做了", "说对", True)
        assert (second.answer.value, second.result.value, second.counted) == ("做了", "不算", False)
        assert not [item for item in off.record(d).segments if item.said]
        table_on, table_off = on.trained[d].words[WEEKLY], off.trained[d].words[WEEKLY]
        seen_on = sum(seen for seen, _ in table_on.presence.values())
        seen_off = sum(seen for seen, _ in table_off.presence.values())
        if learn:
            assert dataclasses.replace(table_on, natural_count=0, survival=(), survival_repeat=()) == (
                dataclasses.replace(table_off, natural_count=0, survival=(), survival_repeat=())
            )
        else:
            assert seen_on < seen_off
    finally:
        for world in worlds.values():
            world.close()


def test_claimed_without_ask_writes_no_said_and_never_pollutes_night_gate(world: World) -> None:
    for index in range(2):
        d = day_of(index)
        if index:
            world.night(d)
        world.turn(d, "8:30", "9:00", OTHER)
        assert [item.request_id for item in world.claim(d, "9:05:03")] == [request_id(d)]
        assert world.site.said(d) == []
        result = world.night(d + timedelta(days=1))
        record = world.record(d)
        segment = _first(record)
        assert (segment.said, segment.bucket.value, segment.result.value) == (False, "提醒没说", "不算")
        assert record.table.gate_of(WEEKLY) == WordGate(0.0, None)
        assert _weights_report(result)["reminded"] == 0

    d2 = day_of(2)
    world.turn(d2, "8:30", "9:00", OTHER)
    assert [item.request_id for item in world.claim(d2, "9:05:03")] == [request_id(d2)]
    world.turn(d2, "10:00", "10:30", WEEKLY)
    res2 = world.night(day_of(3))
    assert world.site.said(d2) == []
    assert _first(world.record(d2)).said is False
    assert _weights_report(res2)["reminded"] == 0

    d0 = day_of(0)
    world.site.outlet.sweep(at(d0 + timedelta(days=1), "0:00") + RETENTION)
    fb_path = FeedbackLog(world.config.foresight_root / "session", lane="session").path(d0)
    events = [json.loads(line) for line in fb_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(ev["event"] == "expired" and ev["request_id"] == request_id(d0) for ev in events)


def test_full_runtime_p7a_reject_cooldown_already_done_and_live_survival(tmp_path: Path) -> None:
    world = World(tmp_path)
    try:
        def write_surv_table(through: date) -> None:
            entry = WordEntry(
                WEEKLY,
                0.0,
                {(TODAY_DID, OTHER): 2.0},
                {},
                7,
                1.0,
                None,
                (),
                START - timedelta(60),
                survival=(1.0, 1.0, 1.0, 0.8, 0.5, 0.1),
                survival_repeat=(1.0, 1.0, 1.0, 0.8, 0.5, 0.1),
            )
            tbl = WeightTable("session", through, 4.0, 0.25, 0.93, 30, 6, 0.6, {WEEKLY: entry})
            WeightStore(
                world.root, lane="session", fallback_generations=world.config.lifecycle.fallback_generations
            ).write(tbl)

        def night_with_surv(today: date) -> Any:
            res = world.night(today)
            write_surv_table(today - timedelta(days=1))
            return res

        write_surv_table(START - timedelta(days=1))

        d0 = day_of(0)
        world.turn(d0, "8:30", "9:00", OTHER)
        assert len(world.claim(d0, "9:05:00")) == 1
        assert world.ask(d0, "9:05:10", answer="已经做过了") == 1
        night_with_surv(day_of(1))
        assert (_first(world.record(d0)).result.value, world.record(d0).table.gate_of(WEEKLY)) == (
            "不算",
            WordGate(0.0, None),
        )

        d1 = day_of(1)
        world.turn(d1, "8:30", "9:00", OTHER)
        assert len(world.claim(d1, "9:05:00")) == 1
        assert world.ask(d1, "9:05:10", answer="这次不用") == 1
        world.turn(d1, "15:00", "15:20", WEEKLY)
        night_with_surv(day_of(2))
        until = d1 + timedelta(days=7)
        assert (_first(world.record(d1)).result.value, world.record(d1).table.gate_of(WEEKLY)) == (
            "说错",
            WordGate(0.08, until),
        )

        d2 = day_of(2)
        world.turn(d2, "8:30", "9:00", OTHER)
        assert world.site.rows() == []
        assert world.verdicts(d2) == [(1, "第3关", d1.isoformat())]
        world.turn(d2, "15:00", "15:20", WEEKLY)
        night_with_surv(day_of(3))
        assert world.record(d2).table.gate_of(WEEKLY) == WordGate(0.08, until)

        d9 = d1 + timedelta(days=8)
        world.turn(d9, "8:30", "9:00", OTHER)
        assert [row["request_id"] for row in world.site.rows()] == [request_id(d9)]
        assert world.verdicts(d9) == [(1, "说", d2.isoformat())]
    finally:
        world.close()
