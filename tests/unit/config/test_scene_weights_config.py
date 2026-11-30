"""``scene.weights``：权重表的步子、遍数、离上次的分档，关系卡片上两边各列几样、出现过几段才列。类型在 YAML 加载时查
（遍数只收整数、分档只收整数列表），取值在配置层查；不写这一组用默认值；``example.yaml`` 列出每一项。"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import yaml

from habitus.config import ConfigError, HabitusConfig
from habitus.config.scene import SceneConfig, SceneWeightsConfig

EXAMPLE = Path(__file__).resolve().parents[3] / "habitus" / "config" / "example.yaml"


def test_without_the_group_the_defaults_apply() -> None:
    weights = SceneConfig.from_mapping({"enabled": True}).weights
    assert weights == SceneWeightsConfig()
    assert (weights.step, weights.passes, weights.gap_bands, weights.card_signals, weights.min_occurrences) == (
        0.1,
        10,
        (1, 8, 17, 33),
        5,
        10,
    )
    loaded = SceneConfig.from_mapping({"weights": {"passes": 3, "gap_bands": [1, 6, 7]}}).weights
    assert (loaded.passes, loaded.gap_bands, loaded.step) == (3, (1, 6, 7), 0.1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("passes", 2.5),
        ("passes", True),
        ("passes", "10"),
        ("step", "0.1"),
        ("step", True),
        ("gap_bands", [1, 8.5]),
        ("gap_bands", "1,8"),
        ("card_signals", 5.0),
        ("min_occurrences", None),
    ],
)
def test_wrong_types_are_refused_when_the_yaml_is_loaded(field: str, value: object) -> None:
    with pytest.raises(ConfigError, match=f"scene.weights.{field}"):
        SceneConfig.from_mapping({"weights": {field: value}})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("step", 0),
        ("step", -0.1),
        ("passes", 0),
        ("gap_bands", [2, 8]),
        ("gap_bands", [1, 8, 8]),
        ("gap_bands", []),
        ("card_signals", 0),
        ("min_occurrences", 0),
    ],
)
def test_bad_values_are_refused(field: str, value: object) -> None:
    with pytest.raises(ConfigError, match=f"scene.weights.{field}"):
        SceneConfig.from_mapping({"weights": {field: value}})


def test_unknown_keys_are_refused() -> None:
    with pytest.raises(ConfigError, match="unknown"):
        SceneConfig.from_mapping({"weights": {"merge_window_seconds": 2700}})  # 窗口从 temporal 抄，不另设


def test_the_example_yaml_lists_every_field_of_the_group(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    assert "#   weights:" in text
    for field in dataclasses.fields(SceneWeightsConfig):
        assert f"#     {field.name}: " in text, field.name
    payload = yaml.safe_load(text)
    payload["storage"]["root"] = str(tmp_path / "data")
    assert HabitusConfig.from_mapping(payload).scene.weights == SceneWeightsConfig()


def test_the_line_defaults_to_two_thirds_and_takes_a_number_strictly_between_zero_and_one() -> None:
    assert SceneConfig.from_mapping({"enabled": True}).weights.line == 0.67
    assert SceneConfig.from_mapping({"weights": {"line": 0.8}}).weights.line == 0.8


@pytest.mark.parametrize("value", [0, 1, 1.5, -0.2, 0.0, 1.0])
def test_a_line_outside_zero_and_one_is_refused(value: object) -> None:
    with pytest.raises(ConfigError, match="scene.weights.line"):
        SceneConfig.from_mapping({"weights": {"line": value}})


@pytest.mark.parametrize("value", ["0.67", True, None, [0.67]])
def test_a_line_of_the_wrong_type_is_refused(value: object) -> None:
    with pytest.raises(ConfigError, match="scene.weights.line"):
        SceneConfig.from_mapping({"weights": {"line": value}})
