"""``scene.weights``：Batch Pure-L2 CCD、活跃日衰减、分档、6 桶尾生存曲线、关系卡片与被提醒段开关。类型在 YAML 加载时查，
取值在配置层查；不写这一组用默认值；``example.yaml`` 列出每一项。"""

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
    assert (
        weights.l2,
        weights.bias_l2,
        weights.decay_gamma,
        weights.ccd_sweeps,
        weights.gap_bands,
        weights.survival_buckets,
        weights.survival_beta,
        weights.survival_prior_strength,
        weights.survival_dirichlet_eps,
        weights.card_signals,
        weights.card_min_segments,
        weights.learn_reminded,
    ) == (4.0, 0.25, 0.93, 30, (1, 8, 17, 33), 6, 0.6, 5.0, 0.05, 5, 10, True)
    loaded = SceneConfig.from_mapping({"weights": {"ccd_sweeps": 15, "gap_bands": [1, 6, 7], "survival_beta": 0.5}}).weights
    assert (loaded.ccd_sweeps, loaded.gap_bands, loaded.survival_beta, loaded.l2) == (15, (1, 6, 7), 0.5, 4.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("l2", "4.0"),
        ("l2", True),
        ("bias_l2", False),
        ("decay_gamma", True),
        ("ccd_sweeps", 30.0),
        ("ccd_sweeps", True),
        ("ccd_sweeps", "30"),
        ("gap_bands", [1, 8.5]),
        ("gap_bands", "1,8"),
        ("survival_buckets", 6.0),
        ("survival_buckets", True),
        ("survival_beta", "0.6"),
        ("survival_beta", False),
        ("survival_prior_strength", True),
        ("survival_dirichlet_eps", "0.05"),
        ("card_signals", 5.0),
        ("card_min_segments", True),
        ("learn_reminded", 1),
        ("learn_reminded", "true"),
        ("learn_reminded", None),
    ],
)
def test_wrong_types_are_refused_when_the_yaml_is_loaded(field: str, value: object) -> None:
    with pytest.raises(ConfigError, match=f"scene.weights.{field}"):
        SceneConfig.from_mapping({"weights": {field: value}})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("l2", 0),
        ("l2", -1.0),
        ("l2", 1001.0),
        ("bias_l2", 0.0),
        ("bias_l2", -0.1),
        ("decay_gamma", 0.0),
        ("decay_gamma", 1.01),
        ("ccd_sweeps", 0),
        ("ccd_sweeps", 1001),
        ("gap_bands", [2, 8]),
        ("gap_bands", [1, 8, 8]),
        ("gap_bands", []),
        ("survival_buckets", 0),
        ("survival_buckets", 49),
        ("survival_beta", -0.1),
        ("survival_prior_strength", -1.0),
        ("survival_dirichlet_eps", 0.0),
        ("card_signals", 0),
        ("card_min_segments", 0),
    ],
)
def test_bad_values_are_refused(field: str, value: object) -> None:
    with pytest.raises(ConfigError, match=f"scene.weights.{field}"):
        SceneConfig.from_mapping({"weights": {field: value}})


def test_nan_and_infinity_from_yaml_are_refused() -> None:
    for text in ("l2: .nan", "decay_gamma: .inf", "survival_beta: -.inf"):
        with pytest.raises(ConfigError, match="scene.weights"):
            SceneConfig.from_mapping({"weights": yaml.safe_load(text)})


@pytest.mark.parametrize(
    "key",
    ["merge_window_seconds", "step", "passes", "day_progress", "day_progress_quantiles", "day_progress_min_days"],
)
def test_unknown_and_removed_legacy_keys_are_refused(key: str) -> None:
    with pytest.raises(ConfigError, match="unknown"):
        SceneConfig.from_mapping({"weights": {key: 1}})


def test_the_example_yaml_lists_every_field_of_the_group(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    assert "#   weights:" in text
    for field in dataclasses.fields(SceneWeightsConfig):
        assert f"#     {field.name}: " in text, field.name
    payload = yaml.safe_load(text)
    payload["storage"]["root"] = str(tmp_path / "data")
    assert HabitusConfig.from_mapping(payload).scene.weights == SceneWeightsConfig()


def test_the_gate_threshold_is_in_scene_gate_and_the_card_threshold_is_its_own_key_defaulting_to_ten() -> None:
    scene = SceneConfig.from_mapping({"enabled": True})
    assert (scene.gate.min_occurrences, scene.weights.card_min_segments) == (5, 10)
    assert not hasattr(scene.weights, "min_occurrences")
    lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    start = lines.index(next(line for line in lines if line.startswith("#   weights:")))
    block = [lines[start]]
    block += itertools.takewhile(lambda line: line.startswith("#     "), lines[start + 1 :])
    listed = yaml.safe_load("\n".join(line[2:] for line in block))["weights"]
    assert set(listed) == {field.name for field in dataclasses.fields(SceneWeightsConfig)}
    assert SceneConfig.from_mapping({"weights": listed}).weights == SceneWeightsConfig()
    loaded = SceneConfig.from_mapping({"weights": {"card_min_segments": 7}, "gate": {"min_occurrences": 3}})
    assert (loaded.gate.min_occurrences, loaded.weights.card_min_segments) == (3, 7)


def test_the_composition_root_copies_all_weight_parameters_into_weights_config(tmp_path: Path) -> None:
    from habitus.runtime.generation_weights import weights_config

    payload = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    payload.setdefault("scene", {})["weights"] = {
        "l2": 3.5,
        "bias_l2": 0.1,
        "decay_gamma": 0.9,
        "ccd_sweeps": 20,
        "gap_bands": [1, 7, 21],
        "survival_buckets": 8,
        "survival_beta": 0.5,
        "survival_prior_strength": 3.0,
        "survival_dirichlet_eps": 0.1,
        "learn_reminded": False,
    }
    settings = weights_config(HabitusConfig.from_mapping(payload))
    assert (
        settings.l2,
        settings.bias_l2,
        settings.decay_gamma,
        settings.ccd_sweeps,
        settings.gap_bands,
        settings.survival_buckets,
        settings.survival_beta,
        settings.survival_prior_strength,
        settings.survival_dirichlet_eps,
        settings.learn_reminded,
    ) == (3.5, 0.1, 0.9, 20, (1, 7, 21), 8, 0.5, 3.0, 0.1, False)
