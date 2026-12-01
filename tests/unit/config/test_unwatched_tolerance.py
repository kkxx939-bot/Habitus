"""那一拍删掉以后的配置（裁定 121）：预测层的四个键被点名拒掉；「未观测」的容差换成行为组的 ``unwatched_tolerance_seconds``。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from habitus.config import ConfigError, HabitusConfig
from habitus.config.behavior import BehaviorConfig

EXAMPLE = Path(__file__).resolve().parents[3] / "habitus" / "config" / "example.yaml"


def mapping(tmp_path: Path) -> dict[str, object]:
    payload = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    return payload


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("tick_interval_seconds", 900),
        ("unwatched_tolerance_slots", 2),
        ("generation_margin_slots", 2),
        ("worker_shutdown_timeout_seconds", 30),
    ],
)
def test_a_removed_foresight_key_is_named_with_the_ruling(tmp_path: Path, key: str, value: int) -> None:
    payload = mapping(tmp_path)
    payload["foresight"] = {"enabled": False, key: value}
    with pytest.raises(ConfigError) as error:
        HabitusConfig.from_mapping(payload)
    message = str(error.value)
    assert f"config.foresight.{key}" in message and "裁定 121" in message
    assert "did you mean" not in message
    if key == "unwatched_tolerance_slots":
        assert "behavior.unwatched_tolerance_seconds" in message


def test_the_tolerance_defaults_to_half_an_hour_and_is_in_the_example() -> None:
    assert BehaviorConfig().unwatched_tolerance_seconds == 1800.0
    assert "#   unwatched_tolerance_seconds: 1800" in EXAMPLE.read_text(encoding="utf-8")


@pytest.mark.parametrize("bad", [0, -1, 59, 86_401])
def test_the_tolerance_is_bounded(bad: int) -> None:
    with pytest.raises(ValueError, match="unwatched_tolerance_seconds"):
        BehaviorConfig(unwatched_tolerance_seconds=bad)


def test_the_tolerance_must_be_a_number(tmp_path: Path) -> None:
    payload = mapping(tmp_path)
    payload["behavior"] = {"unwatched_tolerance_seconds": "1800"}
    with pytest.raises(ConfigError, match="unwatched_tolerance_seconds"):
        HabitusConfig.from_mapping(payload)


@pytest.mark.parametrize("tolerance", [300, 200])
def test_the_tolerance_must_be_longer_than_one_reduction_round(tolerance: int) -> None:
    with pytest.raises(ValueError, match="unwatched_tolerance_seconds"):
        BehaviorConfig(unwatched_tolerance_seconds=tolerance, reduction_sweep_interval_seconds=300)


def test_the_tolerance_loads_from_yaml(tmp_path: Path) -> None:
    payload = mapping(tmp_path)
    payload["behavior"] = {"primary_subject": "家庭成员A", "unwatched_tolerance_seconds": 3600}
    assert HabitusConfig.from_mapping(payload).behavior.unwatched_tolerance_seconds == 3600
