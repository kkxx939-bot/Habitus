"""「未观测」的容差是行为组的 ``unwatched_tolerance_seconds``（裁定 121）；预测层里没有这四个键，写了按普通的未知字段拒。"""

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
def test_these_foresight_keys_are_plain_unknown_fields(tmp_path: Path, key: str, value: int) -> None:
    payload = mapping(tmp_path)
    payload["foresight"] = {"enabled": False, key: value}
    with pytest.raises(ConfigError) as error:
        HabitusConfig.from_mapping(payload)
    assert str(error.value) == f"unknown config field 'config.foresight.{key}'"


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
