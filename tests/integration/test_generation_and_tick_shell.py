"""旧预测层删掉以后（预测重做片 2a）经组合根装出来的样子：换代十步（旧的关系卡片一步片 2b 删了，片 3 加了算权重表与新的关系卡片两步，片 4a 加了昨天的过线）、完成标记新版本，那一拍只剩空壳，
提醒出口取回空。

预测层开着（``foresight.enabled``）装一份全开的运行时，行为树里写几天记录，跑一代换代、两拍：

- 换代正好 ``calendar → retry → series → active → scene → weights → crossings → relation_cards → habits → mark`` 十步、第一代"昨天的过线"跳过、别的都做成，必须成的只有 ``series`` 与 ``mark``；
  完成标记是 ``generation_mark_v3``、没有 ``relation_nights``、``stamped_days``；
- 两拍隔 40 分钟（容差 2 槽 = 30 分钟）：中间那段写成会话一支的「未观测」，水位推到第二拍；
- 预测根下面只有水位文件（与出口的传输状态）：不建预期、不写账、不写机会表与单元历史；
- 宿主来取：空清单。

那一拍带动换代、物理一支选词由既有测试守着：``tests/unit/runtime/test_generation_slot.py``（换代并进那一拍）、
``tests/unit/physical_downstream/test_physical_flow.py``（今天这一代之后由那一拍选词）。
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


def test_two_ticks_forty_minutes_apart_write_unobserved_and_advance_the_watermark_and_nothing_else(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path)
    try:
        today, _result = _generate(runtime, 5)
        pipeline = runtime.components.pipeline("session")
        tick = pipeline.tick
        assert tick is not None
        clock = [_at(today, 9, 0)]
        tick._clock = lambda: clock[0]
        asyncio.run(tick.run_once())
        clock[0] = _at(today, 9, 40)
        report = asyncio.run(tick.run_once())

        assert report.unwatched is not None and report.unwatched[1] == _at(today, 9, 40)
        assert report.ticks_since_previous == 3
        mark = pipeline.foresight.watermark.read()
        assert mark.ticked_at == _at(today, 9, 40)
        session = runtime.components.behavior.session
        gaps = pending_judgements(session.judgements, session.reduction_runner.ledger).gaps
        assert [gap_kind_of(gap) for gap in gaps] == [UNOBSERVED_GAP_KIND]
        # 预测根下面只有水位（与出口的传输状态）：不建预期、不写账、不写机会表与单元历史
        root = runtime.config.foresight_root / "session"
        assert {path.name for path in root.iterdir()} <= {"tick_watermark.json", "outlet"}
        # 宿主来取：空清单
        claimed = asyncio.run(
            runtime.claim_reminders(host="codex", session="codex-thread-1", at=_at(today, 9, 41), limit=3)
        )
        assert claimed == ()
        assert runtime.reminders_enabled()
    finally:
        asyncio.run(runtime.close())
