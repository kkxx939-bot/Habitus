from __future__ import annotations

import asyncio
import json
from datetime import datetime, time, timedelta
from pathlib import Path

from habitus.runtime.generation_weights import scene_branch_root
from habitus.scene.weights.gate_store import GateStore
from tests.unit.runtime.daytime_site import DAY, TODAY_DID, A, B, DaytimeSite, V, W, at, entry
from tests.unit.word_pick.site import CST

CLEAN = [
    (A, "8:00", "8:10"),
    (B, "9:00", "9:10"),
    (W, "10:00", "10:10"),
    (A, "11:00", "11:10"),
    (V, "12:00", "12:10"),
    (W, "13:00", "13:10"),
    (B, "14:00", "14:10"),
    (V, "15:00", "15:10"),
]


def _generate(site: DaytimeSite, day: object) -> dict[str, object]:
    generation = site.runtime.components.pipeline("session").generation.generation
    moment = datetime.combine(day, time(1), tzinfo=CST)  # type: ignore[arg-type]
    generation.clock = lambda: moment
    result = asyncio.run(generation.run(day))  # type: ignore[arg-type]
    (step,) = [item for item in result.steps if item.step == "gate"]
    assert step.outcome == "done", step
    return step.report


def test_a_clean_day_reconciles_exactly(tmp_path: Path) -> None:
    site = DaytimeSite(tmp_path)
    try:
        site.table(entry(W, bias=1.0), entry(V, weights={(TODAY_DID, A): 1.0}))
        for number, (word, start, end) in enumerate(CLEAN, start=1):
            site.record(at(start), at(end), word)
            if number % 3 == 0:
                site.reduce()
        site.reduce()
        recorded = site.lines()
        assert recorded

        report = _generate(site, DAY + timedelta(days=1))

        daytime = report["daytime"]
        assert isinstance(daytime, dict)
        post = GateStore(scene_branch_root(site.config, "session"), lane="session").read(DAY)
        reached = [item for item in post.segments if item.reached_at is not None]
        instant = sum(1 for item in reached if item.opened_at >= item.ended_at)
        assert daytime["recorded"] == len(recorded)
        assert daytime["landed_not_reached"] == 0
        assert daytime["extra_same_segment"] == 0
        assert daytime["missed"]["other"] == 0
        assert daytime["recorded"] == len(reached) - instant
        assert daytime["landed_reached"] == len(recorded)
        assert daytime["no_segment"] == 0 and daytime["other_table"] == 0 and daytime["unreadable"] == 0
        assert daytime["other_gate"] == 0 and post.previous is None
        json.dumps(report)
        assert site.lines() == recorded
    finally:
        site.close()


def test_without_daytime_records_the_reconciliation_is_all_zero(tmp_path: Path) -> None:
    site = DaytimeSite(tmp_path)
    try:
        site.record(at("8:00"), at("8:10"), A)
        site.reduce()
        site.table(entry(W, bias=1.0))

        report = _generate(site, DAY + timedelta(days=1))

        daytime = report["daytime"]
        assert isinstance(daytime, dict)
        assert daytime["recorded"] == 0 and daytime["missed"] == {"instant": 0, "other": 0}
        assert not site.path().exists()
    finally:
        site.close()


def test_a_day_the_hook_looked_at_but_recorded_nothing_counts_every_reached_segment_as_missed(tmp_path: Path) -> None:
    site = DaytimeSite(tmp_path)
    try:
        site.table(entry(W))
        for word, start, end in CLEAN[:4]:
            site.record(at(start), at(end), word)
        site.reduce()
        assert site.lines() == [] and site.path().exists()
        site.table(entry(W, bias=1.0))

        report = _generate(site, DAY + timedelta(days=1))

        daytime = report["daytime"]
        assert isinstance(daytime, dict)
        post = GateStore(scene_branch_root(site.config, "session"), lane="session").read(DAY)
        reached = [item for item in post.segments if item.reached_at is not None]
        assert reached
        assert daytime["recorded"] == 0
        assert daytime["missed"]["instant"] + daytime["missed"]["other"] == len(reached)
    finally:
        site.close()


def test_lines_made_with_another_gate_record_are_counted(tmp_path: Path) -> None:
    site = DaytimeSite(tmp_path)
    try:
        site.table(entry(W, bias=1.0), entry(V, weights={(TODAY_DID, B): 1.0}))
        site.gate(DAY - timedelta(days=2), 0.70)
        site.record(at("8:00"), at("8:10"), A)
        site.gate(DAY - timedelta(days=1), 0.70)
        site.record(at("14:00"), at("14:10"), B)
        site.reduce()
        assert [(line["word"], line["gate_day"]) for line in site.lines()] == [
            (W, (DAY - timedelta(days=2)).isoformat()),
            (V, (DAY - timedelta(days=1)).isoformat()),
        ]

        report = _generate(site, DAY + timedelta(days=1))

        daytime = report["daytime"]
        assert isinstance(daytime, dict)
        post = GateStore(scene_branch_root(site.config, "session"), lane="session").read(DAY)
        assert post.previous == DAY - timedelta(days=1)
        assert (daytime["recorded"], daytime["other_gate"], daytime["other_table"]) == (2, 1, 0)
    finally:
        site.close()
