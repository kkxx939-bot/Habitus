"""经组合根装一份全开的运行时，会话一支写十来天记录，连跑两天的换代（预测重做片 4a）：

- 第二天那一代正好 10 步、按这个顺序、每步 ``done``，完成标记是 ``generation_mark_v4``；
- 盘上有第一天那一天的过线记录 ``<scene_root>/session/crossings/session/<那一天>.json``，读回来和"拿同一份序列、同一张表
  （截止日是那一天的前一天）、同一份上下级直接调纯函数"得到的逐项相同；
- 这一步报告里的数和这份文件数出来的一致，报告里没有词的编号和信息的文字；
- 默认配置下（裁定 123）一个词今天以前自然做过 5 次算够多、4 次不算，记录顶层的 ``min_occurrences`` 是 5。
"""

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
from habitus.runtime.generation_result import STEPS
from habitus.runtime.generation_summary import flatten
from habitus.runtime.generation_weights import parents_of, weights_config
from habitus.scene.concepts.store import ConceptStore
from habitus.scene.weights import day_calendar, events_of, unseen_of
from habitus.scene.weights.crossing_store import CrossingStore
from habitus.scene.weights.crossings import CrossingRule, crossings_of_day, tally
from habitus.scene.weights.store import WeightStore
from tests.integration.test_runtime_assembly import REPOSITORY_ROOT, runtime_dependencies
from tests.lock_store import ProcessLocalLockStore
from tests.series_helpers import read_series
from tests.unit.scene.fixtures import CST, publish

START = date(2026, 4, 1)
DAYS = 12
MAIL, REPLY, WEEKLY, PLAN, WRITING = "s-k0043", "s-k0046", "s-k0002", "s-k0004", "s-k0001"
NAMES = {MAIL: "看邮件", REPLY: "回邮件", WEEKLY: "写周报", PLAN: "写方案"}
TEN = [
    "calendar",
    "retry",
    "series",
    "active",
    "scene",
    "weights",
    "crossings",
    "relation_cards",
    "habits",
    "mark",
]


def _runtime(tmp_path: Path, scene: dict[str, Any] | None = None):  # type: ignore[no-untyped-def]
    payload = yaml.safe_load((REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    payload["observability"]["tracing"]["enabled"] = False
    payload["models"]["chat"]["route"].update(provider="fake", adapter="fake_chat", credential_ref="")
    payload["behavior"] = {"primary_subject": "家庭成员A"}
    payload["scene"] = scene if scene is not None else {"enabled": True, "weights": {"min_occurrences": 4, "line": 0.6}}
    payload["foresight"] = {"enabled": True}
    config = HabitusConfig.from_mapping(payload)
    runtime = build_runtime(config, providers=runtime_dependencies(), path_lock=PathLock(ProcessLocalLockStore()))
    runtime.initialize()
    return runtime


def _seed(tree: Any, day: date, offset: int) -> None:
    """每天 9:00 看邮件、9:30 回邮件；单数日 10:00 写周报，逢 3 的日子 15:00 写方案。"""

    rows = [(MAIL, 9, 0), (REPLY, 9, 30)]
    if offset % 2:
        rows.append((WEEKLY, 10, 0))
    if offset % 3 == 0:
        rows.append((PLAN, 15, 0))
    for token, hour, minute in rows:
        publish(tree, day, NAMES[token], hour, minute, kind=token)


def _two_generations(runtime: Any) -> tuple[date, Any, Any]:
    branch = runtime.components.behavior.session
    branch.kind_store.update(
        lambda current: current.with_active(
            {**current.active, **{ClassId.parse(token): START for token in (*NAMES, WRITING)}}
        )
    )
    for offset in range(DAYS - 1):
        _seed(branch.tree, START + timedelta(days=offset), offset)
    generation = runtime.components.pipeline("session").generation.generation
    results = []
    for today in (START + timedelta(days=DAYS - 1), START + timedelta(days=DAYS)):
        moment = datetime.combine(today, time(1), tzinfo=CST)
        generation.clock = lambda moment=moment: moment
        results.append(asyncio.run(generation.run(today)))
        if today == START + timedelta(days=DAYS - 1):
            _seed(branch.tree, today, DAYS - 1)  # 第二代之前补上第一代那天的记录
    return START + timedelta(days=DAYS), results[0], results[1]


def test_two_generations_write_yesterdays_crossings_equal_to_the_pure_function(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    try:
        today, first, second = _two_generations(runtime)
        assert list(STEPS) == TEN
        assert [(item.step, item.outcome) for item in second.steps] == [(name, "done") for name in TEN]
        assert next(item for item in first.steps if item.step == "crossings").outcome == "skipped"
        config = runtime.config
        branch_root = config.scene_root / "session"
        mark = json.loads((branch_root / "generation" / f"{today}.json").read_text(encoding="utf-8"))
        assert mark["schema"] == "generation_mark_v4" and sorted(mark["steps"]) == sorted(TEN[:-1])
        day = today - timedelta(days=1)
        stored = CrossingStore(branch_root, lane="session")
        assert stored.days() == (day,)
        record = stored.read(day)
        assert record.table_through == day - timedelta(days=1)
        assert record.segments and any(item.crossing is not None for item in record.segments)

        table = WeightStore(branch_root, lane="session", fallback_generations=2).read(day - timedelta(days=1))
        parents = parents_of(ConceptStore(branch_root).read_all())
        assert parents[WEEKLY] == (WRITING,)
        series = read_series(runtime.components.behavior.session.tree, cutoff=today)
        events = events_of([item for item in series.records if item.lane == "session"], parents=parents)
        rule = CrossingRule(line=0.6, min_occurrences=4)
        direct = crossings_of_day(
            table,
            [event for event in events if abs((event.day - day).days) <= 1],
            day_calendar(day, runtime.components.pipeline("session").scene.calendar),
            unseen_of(series.gaps, lane="session"),
            weights_config(config),
            rule,
        )
        assert record == direct.record

        report = next(item for item in second.steps if item.step == "crossings").report
        assert {key: report[key] for key in tally([record])} == tally([record], unlisted=direct.unlisted)
        assert report["days"] == {"count": 1, "first": day.isoformat(), "last": day.isoformat()}
        text = json.dumps(flatten(report), ensure_ascii=False)
        assert not any(token in text for token in (*NAMES, WRITING, "今天做过", "看邮件"))
    finally:
        asyncio.run(runtime.close())


def test_with_the_default_config_five_natural_occurrences_are_enough_and_four_are_not(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, {"enabled": True})
    try:
        branch = runtime.components.behavior.session
        branch.kind_store.update(
            lambda current: current.with_active(
                {**current.active, **{ClassId.parse(token): START for token in (*NAMES, WRITING)}}
            )
        )

        def seed(day: date, offset: int) -> None:
            """每天看邮件、回邮件；写周报最后 6 天、写方案最后 5 天（记录那一天之前各 5 次、4 次）。"""

            rows = [(MAIL, 9, 0), (REPLY, 9, 30)]
            rows += [(WEEKLY, 9, 40)] if offset >= DAYS - 6 else []
            rows += [(PLAN, 9, 50)] if offset >= DAYS - 5 else []
            for token, hour, minute in rows:
                publish(branch.tree, day, NAMES[token], hour, minute, kind=token)

        for offset in range(DAYS - 1):
            seed(START + timedelta(days=offset), offset)
        generation = runtime.components.pipeline("session").generation.generation
        day = START + timedelta(days=DAYS - 1)
        for today in (day, day + timedelta(days=1)):
            moment = datetime.combine(today, time(1), tzinfo=CST)
            generation.clock = lambda moment=moment: moment
            asyncio.run(generation.run(today))
            if today == day:
                seed(day, DAYS - 1)
        branch_root = runtime.config.scene_root / "session"
        record = CrossingStore(branch_root, lane="session").read(day)
        table = WeightStore(branch_root, lane="session", fallback_generations=2).read(record.table_through)
        assert (table.words[WEEKLY].natural_count, table.words[PLAN].natural_count) == (5, 4)
        assert record.min_occurrences == 5
        crossed = {item.word: item.crossing for item in record.segments if item.crossing is not None}
        assert crossed[WEEKLY].enough is True  # type: ignore[union-attr]
        assert crossed[PLAN].enough is False  # type: ignore[union-attr]
    finally:
        asyncio.run(runtime.close())
