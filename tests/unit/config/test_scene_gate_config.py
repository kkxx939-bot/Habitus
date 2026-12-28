"""``scene.gate``：极简门禁（v2）的七个数。类型在 YAML 加载时按注解查（整数不收小数和布尔、数不收布尔），取值在
配置层查；不写这一组用默认值；``example.yaml`` 列出每一项；"一件事一天最多说几次"许 ``null``（不限）。旧版棘轮/连错静默键
均为未知字段。"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path

import pytest
import yaml

from habitus.config import ConfigError, HabitusConfig
from habitus.config.scene import SceneConfig, SceneGateConfig

EXAMPLE = Path(__file__).resolve().parents[3] / "habitus" / "config" / "example.yaml"


def test_without_the_group_the_defaults_apply() -> None:
    gate = SceneConfig.from_mapping({"enabled": True}).gate
    assert gate == SceneGateConfig()
    assert dataclasses.asdict(gate) == {
        "min_occurrences": 5,
        "target": 0.2,
        "ceiling": 0.95,
        "offset_step": 0.08,
        "offset_cap": 0.3,
        "reject_cooldown_days": 7,
        "daily_limit": 1,
    }
    loaded = SceneConfig.from_mapping({"gate": {"target": 0.25, "daily_limit": 3}}).gate
    assert (loaded.target, loaded.daily_limit, loaded.offset_step) == (0.25, 3, 0.08)


def test_daily_limit_may_be_null_for_no_limit() -> None:
    assert SceneConfig.from_mapping({"gate": {"daily_limit": None}}).gate.daily_limit is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("offset_step", True),
        ("offset_cap", False),
        ("ceiling", True),
        ("min_occurrences", 0.5),
        ("min_occurrences", 5.0),
        ("min_occurrences", False),
        ("min_occurrences", True),
        ("reject_cooldown_days", 7.0),
        ("reject_cooldown_days", True),
        ("daily_limit", 1.0),
        ("daily_limit", True),
    ],
)
def test_wrong_types_are_refused_when_the_yaml_is_loaded(field: str, value: object) -> None:
    with pytest.raises(ConfigError, match=f"scene.gate.{field}"):
        SceneConfig.from_mapping({"gate": {field: value}})


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"target": 0.3}, "target"),
        ({"ceiling": float("nan")}, "ceiling"),
        ({"offset_step": float("inf")}, "offset_step"),
        ({"ceiling": 0.69}, "ceiling"),  # 低于 target=0.2 对应基准线 0.70
        ({"target": 0.15, "ceiling": 0.74}, "ceiling"),  # 低于 target=0.15 对应基准线 0.75
        ({"ceiling": 1.0}, "ceiling"),
        ({"offset_step": -0.01}, "offset_step"),
        ({"offset_step": 1.0}, "offset_step"),
        ({"offset_cap": -0.01}, "offset_cap"),
        ({"offset_cap": 1.0}, "offset_cap"),
        ({"min_occurrences": -1}, "min_occurrences"),
        ({"reject_cooldown_days": -1}, "reject_cooldown_days"),
        ({"reject_cooldown_days": 366}, "reject_cooldown_days"),
        ({"daily_limit": 0}, "daily_limit"),
    ],
)
def test_bad_values_are_refused(changes: dict[str, object], field: str) -> None:
    with pytest.raises(ConfigError, match=f"scene.gate.{field}"):
        SceneConfig.from_mapping({"gate": changes})


@pytest.mark.parametrize("value", [0, 200_000])
def test_min_occurrences_takes_any_integer_from_zero_up(value: int) -> None:
    assert SceneConfig.from_mapping({"gate": {"min_occurrences": value}}).gate.min_occurrences == value


def test_min_occurrences_zero_loads_through_the_whole_config_and_reaches_the_gate_rules(tmp_path: Path) -> None:
    from habitus.runtime.generation_weights import gate_rules

    payload = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    payload["scene"] = {"gate": {"min_occurrences": 0}}
    assert gate_rules(HabitusConfig.from_mapping(payload)).min_occurrences == 0


def test_nan_and_infinity_from_yaml_are_refused() -> None:
    for text in ("offset_step: .nan", "offset_cap: .inf", "ceiling: -.inf"):
        with pytest.raises(ConfigError, match="scene.gate"):
            SceneConfig.from_mapping({"gate": yaml.safe_load(text)})


@pytest.mark.parametrize("key", ["line", "start", "floor", "step", "misses_to_silence", "hits_to_resume"])
def test_unknown_and_removed_legacy_gate_keys_are_refused(key: str) -> None:
    with pytest.raises(ConfigError, match="unknown"):
        SceneConfig.from_mapping({"gate": {key: 0.6}})


@pytest.mark.parametrize("key", ["line", "min_occurrences"])
def test_the_old_weights_keys_are_unknown(key: str) -> None:
    with pytest.raises(ConfigError, match="unknown"):
        SceneConfig.from_mapping({"weights": {key: 5}})


def test_the_example_yaml_lists_every_field_and_uncommented_it_loads_the_defaults(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    lines = text.splitlines()
    start = lines.index(next(line for line in lines if line.startswith("#   gate:")))
    block = [lines[start]]
    block += itertools.takewhile(lambda line: line.startswith("#     "), lines[start + 1 :])
    listed = yaml.safe_load("\n".join(line[2:] for line in block))["gate"]
    assert set(listed) == {field.name for field in dataclasses.fields(SceneGateConfig)}
    assert SceneConfig.from_mapping({"gate": listed}).gate == SceneGateConfig()
    payload = yaml.safe_load(text)
    payload["storage"]["root"] = str(tmp_path / "data")
    assert HabitusConfig.from_mapping(payload).scene.gate == SceneGateConfig()


def test_the_composition_root_copies_the_seven_keys_into_the_gate_rules(tmp_path: Path) -> None:
    from habitus.runtime.generation_weights import gate_rules

    payload = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    chosen = {
        "min_occurrences": 3,
        "target": 0.15,
        "ceiling": 0.9,
        "offset_step": 0.05,
        "offset_cap": 0.25,
        "reject_cooldown_days": 14,
        "daily_limit": None,
    }
    payload["scene"] = {"gate": chosen}
    rules = gate_rules(HabitusConfig.from_mapping(payload))
    assert dataclasses.asdict(rules) == chosen
    assert rules.base_threshold == 0.75
