"""旧预测层删掉以后（预测重做片 2a）经组合根装出来的样子：换代十步（旧的关系卡片一步片 2b 删了，片 3 加了算权重表与新的关系卡片两步，片 4a 加了昨天的过线）、完成标记新版本，
提醒出口取回空。

预测层开着（``foresight.enabled``）装一份全开的运行时，行为树里写几天记录，跑一代换代、会话一支的归约循环两轮：

- 换代正好 ``calendar → retry → series → active → scene → weights → crossings → relation_cards → habits → mark`` 十步、第一代"昨天的过线"跳过、别的都做成，必须成的只有 ``series`` 与 ``mark``；
  完成标记是 ``generation_mark_v3``、没有 ``relation_nights``、``stamped_days``；
- 两轮隔 40 分钟（容差 30 分钟）：中间那段写成会话一支的「未观测」，记号推到第二轮（裁定 121，原来是那一拍与水位）；
- 预测根下面没有东西（出口的传输状态只在有东西要传时才建）：不建预期、不写账、不写机会表与单元历史；
- 宿主来取：空清单。

归约循环带动换代、量空当的各种情形在 ``tests/unit/physical_downstream/test_unwatched_rounds.py``。
"""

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
TEN = ["calendar", "retry", "series", "active", "scene", "weights", "crossings", "relation_cards", "habits", "mark"]
#: 第一代盘上还没有截止日早于昨天的权重表："昨天的过线"跳过，别的都做成。
FIRST = {"crossings": "skipped"}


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
    """会话一支的行为树里写 ``days`` 天（每天 09:00 看邮件、09:30 回邮件、10:00 写周报），再做第 ``days`` 天那一代。"""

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
        assert mark["schema"] == "generation_mark_v3"
        assert "relation_nights" not in mark and "stamped_days" not in mark
        assert sorted(mark["steps"]) == sorted(TEN[:-1])  # 标记里记的是它之前的九步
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
        assert [gap_kind_of(gap) for gap in gaps] == [UNOBSERVED_GAP_KIND]  # 冻住的钟：这一轮写下、下一轮落树
        assert gaps[0].last_observed_at == _at(today, 9, 40)
        mark = json.loads((runtime.config.behavior_root / "session" / "unwatched_mark.json").read_text("utf-8"))
        assert datetime.fromisoformat(mark["watched_until"]) == _at(today, 9, 40)
        # 预测根下面没有东西：不建预期、不写账、不写机会表与单元历史（出口的传输状态有东西要传时才建）
        root = runtime.config.foresight_root / "session"
        assert not root.exists() or {path.name for path in root.iterdir()} <= {"outlet"}
        # 宿主来取：空清单
        claimed = asyncio.run(
            runtime.claim_reminders(host="codex", session="codex-thread-1", at=_at(today, 9, 41), limit=3)
        )
        assert claimed == ()
        assert runtime.reminders_enabled()
    finally:
        asyncio.run(runtime.close())
        clock.close()
