from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import yaml

from habitus.behavior.kinds.ids import ClassId
from habitus.config import HabitusConfig
from habitus.infrastructure.store.contracts import PathLock
from habitus.runtime import build_runtime
from habitus.scene.concepts.store import ConceptStore
from habitus.scene.weights import WeightsConfig, lane_history, train_table
from habitus.scene.weights.store import WeightStore
from tests.integration.test_runtime_assembly import REPOSITORY_ROOT, runtime_dependencies
from tests.lock_store import ProcessLocalLockStore
from tests.series_helpers import read_series
from tests.unit.scene.fixtures import CST, publish

START = date(2026, 4, 1)
DAYS = 12
MIN_SEGMENTS = 4
MAIL, REPLY, WEEKLY, PLAN, WRITING = "s-k0043", "s-k0046", "s-k0002", "s-k0004", "s-k0001"
NAMES = {MAIL: "看邮件", REPLY: "回邮件", WEEKLY: "写周报", PLAN: "写方案"}


def _runtime(tmp_path: Path):  # type: ignore[no-untyped-def]
    payload = yaml.safe_load((REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    payload["observability"]["tracing"]["enabled"] = False
    payload["models"]["chat"]["route"].update(provider="fake", adapter="fake_chat", credential_ref="")
    payload["behavior"] = {"primary_subject": "家庭成员A"}
    payload["scene"] = {"enabled": True, "weights": {"card_min_segments": MIN_SEGMENTS}}
    payload["foresight"] = {"enabled": True}
    config = HabitusConfig.from_mapping(payload)
    runtime = build_runtime(config, providers=runtime_dependencies(), path_lock=PathLock(ProcessLocalLockStore()))
    runtime.initialize()
    return runtime


def _generate(runtime) -> tuple[date, Any]:  # type: ignore[no-untyped-def]

    branch = runtime.components.behavior.session
    tree = branch.tree
    branch.kind_store.update(
        lambda current: current.with_active({**current.active, **{ClassId.parse(token): START for token in (*NAMES, WRITING)}})
    )
    for offset in range(DAYS):
        day = START + timedelta(days=offset)
        rows = [(MAIL, 9, 0), (REPLY, 9, 30)]
        if offset % 2:
            rows.append((WEEKLY, 10, 0))
        if offset % 3 == 0:
            rows.append((PLAN, 15, 0))
        for token, hour, minute in rows:
            publish(tree, day, NAMES[token], hour, minute, kind=token)
    generation = runtime.components.pipeline("session").generation.generation
    today = START + timedelta(days=DAYS)
    moment = datetime.combine(today, time(1), tzinfo=CST)
    generation.clock = lambda: moment
    return today, asyncio.run(generation.run(today))


def _expected(runtime, today: date):  # type: ignore[no-untyped-def]

    config = runtime.config
    branch = config.scene_root / "session"
    concepts = ConceptStore(branch).read_all()
    parents = {
        concepts[identity].classes[0]: [concepts[above].classes[0] for above in concepts.above(concepts[identity].classes[0])]
        for identity in concepts.behaviors()
    }
    assert parents[WEEKLY] == [WRITING] and parents[PLAN] == [WRITING]
    series = read_series(runtime.components.behavior.session.tree, cutoff=today)
    calendar = runtime.components.pipeline("session").scene.calendar
    weights = config.scene.weights
    settings = WeightsConfig(
        l2=weights.l2,
        bias_l2=weights.bias_l2,
        decay_gamma=weights.decay_gamma,
        ccd_sweeps=weights.ccd_sweeps,
        merge_window_seconds=config.temporal.merge_window_seconds,
        gap_bands=weights.gap_bands,
        survival_buckets=weights.survival_buckets,
        survival_beta=weights.survival_beta,
        survival_prior_strength=weights.survival_prior_strength,
        survival_dirichlet_eps=weights.survival_dirichlet_eps,
        learn_reminded=weights.learn_reminded,
    )
    history = lane_history(
        series,
        lane="session",
        parents=parents,
        calendar=calendar,
        said={},
        window_seconds=config.temporal.merge_window_seconds,
    )
    return train_table(history, settings, through=today - timedelta(days=1))


def test_the_table_on_disk_is_the_table_trained_directly_and_the_cards_follow_it(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    try:
        today, result = _generate(runtime)
        assert [(item.step, item.outcome) for item in result.steps if item.step in ("weights", "relation_cards")] == [
            ("weights", "done"),
            ("relation_cards", "done"),
        ]
        yesterday = today - timedelta(days=1)
        branch = runtime.config.scene_root / "session"
        assert (branch / "weights" / "session" / f"{yesterday}.json").is_file()
        stored = WeightStore(branch, lane="session", fallback_generations=2).read(yesterday)
        assert stored == _expected(runtime, today)
        assert set(stored.words) == {*NAMES, WRITING} and stored.words[WRITING].natural_count == 0

        cards = runtime.config.tree_root / "relations" / "session"
        assert sorted(path.name for path in cards.iterdir()) == sorted(f"{word}.md" for word in NAMES)
        listed = 0
        for word in NAMES:
            text = (cards / f"{word}.md").read_text(encoding="utf-8")
            assert text.startswith(f"# {NAMES[word]}\n")
            fields = json.loads(text.split("HABITUS_FIELDS", 1)[1].split("\n", 1)[1].rsplit("\n-->", 1)[0])["fields"]
            entry = stored.words[word]
            for side in ("raising", "lowering"):
                for item in fields[side]:
                    assert item["segments"] >= MIN_SEGMENTS
                    listed += 1
            rare = [signal for signal, (seen, _done) in entry.presence.items() if seen < MIN_SEGMENTS]
            shown = {item["signal"] for side in ("raising", "lowering") for item in fields[side]}
            assert not {" ".join(signal) for signal in rare} & shown
        assert listed > 0
        assert "今天做过 看邮件" in (cards / f"{REPLY}.md").read_text(encoding="utf-8")
    finally:
        asyncio.run(runtime.close())


def test_entries_that_are_not_cards_are_left_alone_by_the_card_step(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    try:
        leftover = runtime.config.tree_root / "relations" / "session" / MAIL
        leftover.mkdir(parents=True)
        (leftover / f"{REPLY}--上午.md").write_text("一个子目录", encoding="utf-8")
        stranger = runtime.config.tree_root / "relations" / "session" / "notes.txt"
        stranger.write_text("不认识的文件", encoding="utf-8")
        today, result = _generate(runtime)
        step = result.step("relation_cards")
        assert step is not None and step.outcome == "done"
        assert result.step("weights").outcome == "done"
        assert result.complete
        branch = runtime.config.scene_root / "session"
        assert (branch / "weights" / "session" / f"{today - timedelta(days=1)}.json").is_file()
        mark = json.loads((branch / "generation" / f"{today}.json").read_text("utf-8"))
        assert mark["steps"]["relation_cards"]["outcome"] == "done"
        assert (leftover / f"{REPLY}--上午.md").read_text(encoding="utf-8") == "一个子目录"
        assert stranger.read_text(encoding="utf-8") == "不认识的文件"
    finally:
        asyncio.run(runtime.close())
