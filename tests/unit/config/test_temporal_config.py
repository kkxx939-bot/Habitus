from __future__ import annotations

import pytest

from habitus.config import ConfigError, HabitusConfig, TemporalConfig
from tests.unit.config.test_config_loading import valid_mapping


def test_defaults_and_derived_rulers() -> None:
    config = TemporalConfig()
    assert (config.slot_minutes, config.merge_window_minutes, config.pool_half_width) == (15, 45, 3)
    assert config.merge_window_seconds == 2700


@pytest.mark.parametrize(
    "overrides",
    [
        {"slot_minutes": 7},
        {"merge_window_minutes": 40},
        {"pool_half_width": 0},
        {"shrink_slot_to_pool": -1.0},
    ],
)
def test_bad_rulers_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        TemporalConfig(**overrides)  # type: ignore[arg-type]


def test_the_prediction_section_is_gone_and_temporal_is_the_only_clock(tmp_path) -> None:
    payload = valid_mapping(tmp_path)
    payload["temporal"] = {"slot_minutes": 30, "merge_window_minutes": 90}
    assert HabitusConfig.from_mapping(payload).temporal.slot_minutes == 30
    payload["prediction"] = {"enabled": False}
    with pytest.raises(ConfigError, match="prediction"):
        HabitusConfig.from_mapping(payload)


def test_example_yaml_carries_the_temporal_section(tmp_path) -> None:
    config = HabitusConfig.from_mapping(valid_mapping(tmp_path))
    assert config.temporal == TemporalConfig()
    assert not hasattr(config.foresight, "half_life_opportunities")


def test_the_peak_floor_is_gone_and_naming_it_is_rejected(tmp_path) -> None:
    payload = valid_mapping(tmp_path)
    payload["temporal"] = {"min_peak_mass": 0.10}
    with pytest.raises(ConfigError, match="min_peak_mass"):
        HabitusConfig.from_mapping(payload)


def test_the_recurrence_window_is_a_temporal_setting_of_35_recent_days(tmp_path) -> None:
    assert TemporalConfig().recent_days == 35
    assert HabitusConfig.from_mapping(valid_mapping(tmp_path)).temporal.recent_days == 35
    payload = valid_mapping(tmp_path)
    payload["temporal"] = {"recent_days": 20}
    assert HabitusConfig.from_mapping(payload).temporal.recent_days == 20
    for bad in (0, -3, True, "35", 3.5):
        payload["temporal"] = {"recent_days": bad}
        with pytest.raises(ConfigError, match="temporal.recent_days"):
            HabitusConfig.from_mapping(payload)
