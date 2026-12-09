"""经组合根装一份全开的运行时，会话一支写十来天记录，连跑三天的换代（裁定 128）：

- 换代正好 10 步、按这个顺序、每步 ``done``（第一代"提醒表"跳过），完成标记是 ``generation_mark_v4``；
- 盘上的提醒表记录 ``<scene_root>/session/gate/session/<那一天>.json`` 一天一份，读回来和"拿同一份序列、同一张表（截止日是那一天
  的前一天）、同一份上下级、上一晚那份表直接调 ``settle_day``"得到的逐项相同；第二份接第一份；
- 这一步报告里的数和这几份记录数出来的一致，报告里没有词的编号和信息的文字；
- 默认配置下一个词今天以前自然做过 5 次过门禁第 1 关、4 次卡在第 1 关（``scene.gate.min_occurrences``）。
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
from habitus.runtime.generation_weights import gate_rules, parents_of, weights_config
from habitus.scene.concepts.store import ConceptStore
from habitus.scene.weights import day_calendar, events_of, unseen_of
from habitus.scene.weights.gate_day import SettledDay, settle_day, tally
from habitus.scene.weights.gate_model import Bucket, starting_table
from habitus.scene.weights.gate_store import GateStore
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
    "gate",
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
    payload["scene"] = scene if scene is not None else {"enabled": True, "gate": {"min_occurrences": 4}}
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


def _generations(runtime: Any, count: int) -> list[Any]:
    """前 ``DAYS − 1`` 天的记录先写好；第 ``DAYS − 1`` 天起每天一代，每代之前补上前一天的记录。"""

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
    for index in range(count):
        today = START + timedelta(days=DAYS - 1 + index)
        if index:
            _seed(branch.tree, today - timedelta(days=1), DAYS - 2 + index)
        moment = datetime.combine(today, time(1), tzinfo=CST)
        generation.clock = lambda moment=moment: moment
        results.append(asyncio.run(generation.run(today)))
    return results


def _direct(runtime: Any, day: date, previous: date | None) -> SettledDay:
    """同一份序列、同一张表、同一份上下级、上一晚那份表直接调纯函数。"""

    config = runtime.config
    branch_root = config.scene_root / "session"
    store = GateStore(branch_root, lane="session")
    rules = gate_rules(config)
    last = starting_table(rules) if previous is None else store.read(previous).table
    table = WeightStore(branch_root, lane="session", fallback_generations=2).read(day - timedelta(days=1))
    parents = parents_of(ConceptStore(branch_root).read_all())
    series = read_series(runtime.components.behavior.session.tree, cutoff=day + timedelta(days=1))
    events = events_of([item for item in series.records if item.lane == "session"], parents=parents)
    return settle_day(
        table,
        [event for event in events if abs((event.day - day).days) <= 1],
        day_calendar(day, runtime.components.pipeline("session").scene.calendar),
        unseen_of(series.gaps, lane="session"),
        weights_config(config),
        rules,
        last,
        previous,
        {},
    )


def test_three_generations_write_gate_records_equal_to_the_pure_function(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    try:
        first, second, third = _generations(runtime, 3)
        assert list(STEPS) == TEN
        assert next(item for item in first.steps if item.step == "gate").outcome == "skipped"
        for result in (second, third):
            assert [(item.step, item.outcome) for item in result.steps] == [(name, "done") for name in TEN]
        branch_root = runtime.config.scene_root / "session"
        mark = json.loads((branch_root / "generation" / f"{third.day}.json").read_text(encoding="utf-8"))
        assert mark["schema"] == "generation_mark_v4" and sorted(mark["steps"]) == sorted(TEN[:-1])
        assert parents_of(ConceptStore(branch_root).read_all())[WEEKLY] == (WRITING,)
        store = GateStore(branch_root, lane="session")
        one, two = second.day - timedelta(days=1), third.day - timedelta(days=1)
        assert store.days() == (one, two)
        for result, day, previous in ((second, one, None), (third, two, one)):
            record = store.read(day)
            assert record.table_through == day - timedelta(days=1) and record.previous == previous
            assert record.segments and any(item.reached_at is not None for item in record.segments)
            direct = _direct(runtime, day, previous)
            assert record == direct.record
            report = next(item for item in result.steps if item.step == "gate").report
            counted = tally([direct])
            assert {key: report[key] for key in counted} == {
                **counted,
                "said": {**counted["said"], "unreadable": 0, "failed_days": 0, "no_table": 0},
            }
            assert report["days"] == {"count": 1, "first": day.isoformat(), "last": day.isoformat()}
            text = json.dumps(flatten(report), ensure_ascii=False)
            assert not any(token in text for token in (*NAMES, WRITING, "今天做过", "看邮件"))
        assert store.read(two).line == store.read(one).table.line
    finally:
        asyncio.run(runtime.close())


def test_with_the_default_config_five_natural_occurrences_pass_the_first_gate_and_four_do_not(tmp_path: Path) -> None:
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
        record = GateStore(branch_root, lane="session").read(day)
        table = WeightStore(branch_root, lane="session", fallback_generations=2).read(record.table_through)
        assert (table.words[WEEKLY].natural_count, table.words[PLAN].natural_count) == (5, 4)
        buckets = {item.word: item.bucket for item in record.segments if item.opened_at < item.ended_at}
        assert buckets[WEEKLY] is not Bucket.TOO_FEW
        assert buckets[PLAN] is Bucket.TOO_FEW
    finally:
        asyncio.run(runtime.close())
