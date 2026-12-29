from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path

import yaml

from habitus.behavior.reduction.payloads import UNOBSERVED_GAP_KIND, gap_kind_of
from habitus.behavior.reduction.pending import pending_judgements
from habitus.config import HabitusConfig
from habitus.infrastructure.store.contracts import PathLock
from habitus.runtime import build_runtime
from habitus.runtime.generation_result import MUST, STEPS
from tests.integration.test_runtime_assembly import REPOSITORY_ROOT, runtime_dependencies
from tests.lock_store import ProcessLocalLockStore
from tests.unit.physical_downstream.site import Clock
from tests.unit.scene.fixtures import CST, publish

START = date(2026, 4, 1)
TEN = ["calendar", "retry", "series", "active", "scene", "weights", "gate", "relation_cards", "habits", "mark"]
FIRST = {"gate": "skipped"}


def _runtime(tmp_path: Path):  # type: ignore[no-untyped-def]
    payload = yaml.safe_load((REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    payload["observability"]["tracing"]["enabled"] = False
    payload["models"]["chat"]["route"].update(provider="fake", adapter="fake_chat", credential_ref="")
    payload["behavior"] = {"primary_subject": "家庭成员A"}
    payload["scene"] = {"enabled": True}
    payload["foresight"] = {"enabled": True}
    config = HabitusConfig.from_mapping(payload)
    runtime = build_runtime(config, providers=runtime_dependencies(), path_lock=PathLock(ProcessLocalLockStore()))
    runtime.initialize()
    return runtime


def _at(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=CST)


def _generate(runtime, days: int) -> tuple[date, object]:  # type: ignore[no-untyped-def]

    tree = runtime.components.behavior.session.tree
    for offset in range(days):
        day = START + timedelta(days=offset)
        for name, token, hour, minute in (("看邮件", "s-k0043", 9, 0), ("回邮件", "s-k0046", 9, 30), ("写周报", "s-k0002", 10, 0)):
            publish(tree, day, name, hour, minute, kind=token)
    pipeline = runtime.components.pipeline("session")
    generation = pipeline.generation.generation
    today = START + timedelta(days=days)
    moment = _at(today, 1)
    generation.clock = lambda: moment
    return today, asyncio.run(generation.run(today))


def test_a_generation_runs_the_ten_steps_and_writes_a_v3_mark(tmp_path: Path) -> None:
    assert list(STEPS) == TEN
    assert MUST == frozenset({"series", "mark"})
    runtime = _runtime(tmp_path)
    try:
        today, result = _generate(runtime, 5)
        assert [(item.step, item.outcome) for item in result.steps] == [(step, FIRST.get(step, "done")) for step in TEN]  # type: ignore[attr-defined]
        mark = json.loads((runtime.config.scene_root / "session" / "generation" / f"{today}.json").read_text("utf-8"))
        assert mark["schema"] == "generation_mark_v4"
        assert "relation_nights" not in mark and "stamped_days" not in mark
        assert sorted(mark["steps"]) == sorted(TEN[:-1])
    finally:
        asyncio.run(runtime.close())


def test_two_rounds_forty_minutes_apart_write_unobserved_and_advance_the_mark_and_nothing_else(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path)
    clock = Clock(_at(START, 0))
    try:
        today, _result = _generate(runtime, 5)
        (loop,) = [item for item in runtime.components.behavior_loops if item.lane == "session"]
        clock.set(_at(today, 9, 0))
        asyncio.run(loop.run_once())
        clock.set(_at(today, 9, 40))
        asyncio.run(loop.run_once())

        session = runtime.components.behavior.session
        gaps = pending_judgements(session.judgements, session.reduction_runner.ledger).gaps
        assert [gap_kind_of(gap) for gap in gaps] == [UNOBSERVED_GAP_KIND]
        assert gaps[0].last_observed_at == _at(today, 9, 40)
        mark = json.loads((runtime.config.behavior_root / "session" / "unwatched_mark.json").read_text("utf-8"))
        assert datetime.fromisoformat(mark["watched_until"]) == _at(today, 9, 40)
        root = runtime.config.foresight_root / "session"
        assert not root.exists() or {path.name for path in root.iterdir()} <= {"outlet"}
        claimed = asyncio.run(
            runtime.claim_reminders(host="codex", session="codex-thread-1", at=_at(today, 9, 41), limit=3)
        )
        assert claimed == ()
        assert runtime.reminders_enabled()
    finally:
        asyncio.run(runtime.close())
        clock.close()
