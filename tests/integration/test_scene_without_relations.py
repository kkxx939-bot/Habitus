"""语义树里旧的关系检验那一套删掉以后（预测重做片 2b）经组合根装出来的样子。

预测层开着装一份全开的运行时，会话一支的行为树里写几天记录，跑一代换代：

- 换代正好 ``calendar → retry → series → active → scene → weights → crossings → relation_cards → habits → mark`` 十步、第一代"昨天的过线"跳过、别的都做成，必须成的只有 ``series`` 与 ``mark``；
- 完成标记是 ``generation_mark_v3``、没有 ``stamped_days``；盘上 v2 的标记读的时候报错、点名文件；
- 语义树那一步只同步词表、算复现：这一支的根下没有关系表、命中记录、先验缓存，``concepts/`` 下只有行为概念，
  概念文件里没有 ``situation`` 键；带这个键的旧概念文件读的时候报错、说出多了哪个字段；
- 模型队列只剩重试、未封口的选词、同步词表三类；
- 配置里写了被删掉的键（``scene.relations``、``foresight.half_life_opportunities``）按未知字段拒掉。
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

from habitus.config import ConfigError, HabitusConfig
from habitus.infrastructure.store.contracts import PathLock
from habitus.runtime import build_runtime
from habitus.runtime.generation_marks import GenerationMarkError
from habitus.runtime.generation_result import MUST, STEPS
from habitus.runtime.model_queue_state import CATEGORIES
from habitus.scene.concepts.store import ConceptStoreError
from tests.integration.test_runtime_assembly import REPOSITORY_ROOT, runtime_dependencies
from tests.lock_store import ProcessLocalLockStore
from tests.unit.scene.fixtures import CST, publish

START = date(2026, 4, 1)
TEN = ["calendar", "retry", "series", "active", "scene", "weights", "crossings", "relation_cards", "habits", "mark"]
#: 第一代盘上还没有截止日早于昨天的权重表："昨天的过线"跳过，别的都做成。
FIRST = {"crossings": "skipped"}


def _payload(tmp_path: Path) -> dict[str, Any]:
    payload = yaml.safe_load((REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    payload["observability"]["tracing"]["enabled"] = False
    payload["models"]["chat"]["route"].update(provider="fake", adapter="fake_chat", credential_ref="")
    payload["behavior"] = {"primary_subject": "家庭成员A"}
    payload["scene"] = {"enabled": True}
    payload["foresight"] = {"enabled": True}
    return payload


def _runtime(tmp_path: Path):  # type: ignore[no-untyped-def]
    config = HabitusConfig.from_mapping(_payload(tmp_path))
    runtime = build_runtime(config, providers=runtime_dependencies(), path_lock=PathLock(ProcessLocalLockStore()))
    runtime.initialize()
    return runtime


def _generate(runtime, days: int) -> tuple[date, Any]:  # type: ignore[no-untyped-def]
    """会话一支写 ``days`` 天（每天 09:00 看邮件、09:30 回邮件、10:00 写周报），再做第 ``days`` 天那一代。"""

    tree = runtime.components.behavior.session.tree
    for offset in range(days):
        day = START + timedelta(days=offset)
        for name, token, hour, minute in (("看邮件", "s-k0043", 9, 0), ("回邮件", "s-k0046", 9, 30), ("写周报", "s-k0002", 10, 0)):
            publish(tree, day, name, hour, minute, kind=token)
    generation = runtime.components.pipeline("session").generation.generation
    today = START + timedelta(days=days)
    moment = datetime.combine(today, time(1), tzinfo=CST)
    generation.clock = lambda: moment
    return today, asyncio.run(generation.run(today))


def test_a_generation_runs_ten_steps_and_writes_a_v3_mark_without_stamped_days(tmp_path: Path) -> None:
    assert list(STEPS) == TEN
    assert MUST == frozenset({"series", "mark"})
    runtime = _runtime(tmp_path)
    try:
        today, result = _generate(runtime, 5)
        assert [(item.step, item.outcome) for item in result.steps] == [(step, FIRST.get(step, "done")) for step in TEN]
        mark = json.loads((runtime.config.scene_root / "session" / "generation" / f"{today}.json").read_text("utf-8"))
        assert mark["schema"] == "generation_mark_v3"
        assert "stamped_days" not in mark
        assert sorted(mark["steps"]) == sorted(TEN[:-1])  # 标记里记的是它之前的九步
    finally:
        asyncio.run(runtime.close())


def test_a_v2_mark_left_on_disk_is_refused_and_names_its_file(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    try:
        pipeline = runtime.components.pipeline("session")
        assert pipeline is not None
        marks = pipeline.generation.generation.marks
        day = START
        path = marks.path(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        old = {
            "schema": "generation_mark_v2",
            "day": day.isoformat(),
            "finished_at": "2026-04-01T01:00:00+08:00",
            "series_cutoff": day.isoformat(),
            "vocabulary_version": 1,
            "stamped_days": 3,
            "steps": {},
            "fallbacks": {},
            "problems": [],
        }
        path.write_text(json.dumps(old, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
        with pytest.raises(GenerationMarkError) as raised:
            marks.read(day)
        assert str(path) in str(raised.value)
    finally:
        asyncio.run(runtime.close())


def test_the_scene_step_only_syncs_the_vocabulary_and_leaves_no_relation_or_calendar_files(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    try:
        result = _generate(runtime, 5)[1]
        assert result.step("scene").outcome == "done"
        branch = runtime.config.scene_root / "session"
        # 不封口、不写关系表、不问先验
        assert not {"relations", "occurrences", "advice"} & {path.name for path in branch.iterdir()}
        concepts = sorted((branch / "concepts").glob("*.md"))
        assert [path.stem for path in concepts] == ["s-k0002", "s-k0043", "s-k0046"]
        for path in concepts:
            payload = json.loads(path.read_text("utf-8").split("HABITUS_CONCEPT\n", 1)[1].rsplit("\n-->", 1)[0])
            assert payload["role"] == "behavior"
            assert "situation" not in payload
    finally:
        asyncio.run(runtime.close())


def test_an_old_concept_file_with_a_situation_key_is_refused_and_names_the_field(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    try:
        _generate(runtime, 5)
        pipeline = runtime.components.pipeline("session")
        assert pipeline is not None
        scene = pipeline.scene
        path = runtime.config.scene_root / "session" / "concepts" / "s-k0043.md"
        head, rest = path.read_text("utf-8").split("HABITUS_CONCEPT\n", 1)
        body, tail = rest.rsplit("\n-->", 1)
        payload = json.loads(body)
        payload["situation"] = None
        path.write_text(
            head + "HABITUS_CONCEPT\n" + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n-->" + tail,
            encoding="utf-8",
        )  # fmt: skip
        with pytest.raises(ConceptStoreError) as raised:
            scene.concepts.read_all()
        assert "situation" in str(raised.value)
        assert "s-k0043" in str(raised.value)
    finally:
        asyncio.run(runtime.close())


def test_the_model_queue_has_only_retry_unsealed_and_sync() -> None:
    assert CATEGORIES == ("retry", "unsealed", "sync")


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [("scene", "relations", {"fdr": 0.1}), ("foresight", "half_life_opportunities", 8.0)],
)
def test_config_keys_of_the_removed_relation_tests_are_refused(
    tmp_path: Path, section: str, key: str, value: object
) -> None:
    payload = _payload(tmp_path)
    payload[section] = {**payload[section], key: value}
    with pytest.raises(ConfigError) as raised:
        HabitusConfig.from_mapping(payload)
    assert key in str(raised.value)
