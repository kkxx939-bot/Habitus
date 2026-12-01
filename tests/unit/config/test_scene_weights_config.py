"""``scene.weights``：权重表的步子、遍数、离上次的分档，关系卡片上两边各列几样、出现过几段才列。类型在 YAML 加载时查
（遍数只收整数、分档只收整数列表），取值在配置层查；不写这一组用默认值；``example.yaml`` 列出每一项。"""

from __future__ import annotations

import dataclasses
import itertools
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
        5,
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
        ("day_progress", 1),
        ("day_progress", "true"),
        ("day_progress_quantiles", "0.5,0.75"),
        ("day_progress_quantiles", [0.5, "0.75"]),
        ("day_progress_min_days", 14.0),
        ("day_progress_min_days", True),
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
        ("day_progress_quantiles", []),
        ("day_progress_quantiles", [0.75, 0.5]),
        ("day_progress_quantiles", [0.5, 0.5]),
        ("day_progress_quantiles", [-0.1, 0.5]),
        ("day_progress_quantiles", [0.5, 1.5]),
        ("day_progress_min_days", 0),
        ("day_progress_min_days", -3),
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


def test_enough_defaults_to_five_and_the_card_threshold_is_its_own_key_defaulting_to_ten() -> None:
    """裁定 123：一个词自然做过几次才算"够多"（``min_occurrences``）和关系卡片上一样信息出现过几段才列
    （``card_min_segments``）是两个键。"""

    weights = SceneConfig.from_mapping({"enabled": True}).weights
    assert (weights.min_occurrences, weights.card_min_segments) == (5, 10)
    # 示例里注释掉的那一组原样解开注释、加载出来就是默认值
    lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    start = lines.index(next(line for line in lines if line.startswith("#   weights:")))
    block = [lines[start]]
    block += itertools.takewhile(lambda line: line.startswith("#     "), lines[start + 1 :])
    listed = yaml.safe_load("\n".join(line[2:] for line in block))["weights"]
    assert (listed["min_occurrences"], listed["card_min_segments"]) == (5, 10)
    assert SceneConfig.from_mapping({"weights": listed}).weights == SceneWeightsConfig()
    loaded = SceneConfig.from_mapping({"weights": {"min_occurrences": 3, "card_min_segments": 7}}).weights
    assert (loaded.min_occurrences, loaded.card_min_segments) == (3, 7)
    for value in (0, 2.5, "10", True, None):
        with pytest.raises(ConfigError, match="scene.weights.card_min_segments"):
            SceneConfig.from_mapping({"weights": {"card_min_segments": value}})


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


def test_the_day_progress_keys_default_to_on_the_half_three_quarters_nine_tenths_and_fourteen_days() -> None:
    weights = SceneConfig.from_mapping({"enabled": True}).weights
    assert (weights.day_progress, weights.day_progress_quantiles, weights.day_progress_min_days) == (
        True,
        (0.5, 0.75, 0.9),
        14,
    )
    loaded = SceneConfig.from_mapping(
        {"weights": {"day_progress": False, "day_progress_quantiles": [0, 0.6, 1], "day_progress_min_days": 3}}
    ).weights
    assert (loaded.day_progress, loaded.day_progress_quantiles, loaded.day_progress_min_days) == (False, (0, 0.6, 1), 3)


def test_the_composition_root_copies_the_day_progress_keys_into_the_weights_config(tmp_path: Path) -> None:
    from habitus.runtime.generation_weights import weights_config

    payload = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    payload.setdefault("scene", {})["weights"] = {
        "day_progress": False,
        "day_progress_quantiles": [0.25, 0.8],
        "day_progress_min_days": 20,
    }
    settings = weights_config(HabitusConfig.from_mapping(payload))
    assert (settings.day_progress, settings.day_progress_quantiles, settings.day_progress_min_days) == (
        False,
        (0.25, 0.8),
        20,
    )
