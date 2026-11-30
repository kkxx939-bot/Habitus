"""记内容新加的配置（共享说明第 2 段表第 9 条、第 3 段"配置"）：放在会话一支那组 ``session_*`` 旁边；类型不对、取值不对各自在
加载时被拒；不写用默认；``example.yaml`` 列全。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from habitus.behavior.fusion.lanes.session import SessionLaneConfig
from habitus.config import HabitusConfig
from habitus.config.loader import ConfigError
from tests.unit.word_pick.site import config as site_config

DEFAULTS = {
    "max_contents": 3,
    "max_quote_chars": 200,
    "max_content_chars": 120,
    "max_deadline_chars": 40,
    "max_content_words": 3,
    "content_repairs": 1,
    "contents_max_output_tokens": 1024,
}
EXAMPLE = Path(__file__).resolve().parents[3] / "habitus" / "config" / "example.yaml"


def test_the_defaults_are_the_agreed_numbers() -> None:
    config = SessionLaneConfig()
    assert {name: getattr(config, name) for name in DEFAULTS} == DEFAULTS


@pytest.mark.parametrize("name", sorted(DEFAULTS))
@pytest.mark.parametrize("bad", [0, -1])
def test_a_non_positive_value_is_refused(name: str, bad: int) -> None:
    with pytest.raises(ValueError):
        SessionLaneConfig(**{name: bad})  # type: ignore[arg-type]


@pytest.mark.parametrize("name", sorted(DEFAULTS))
@pytest.mark.parametrize("bad", ["3", 1.5, True])
def test_a_wrong_type_in_the_yaml_is_refused_at_load(tmp_path: Path, name: str, bad: object) -> None:
    with pytest.raises((ConfigError, TypeError, ValueError)):
        site_config(tmp_path, behavior={f"session_{name}": bad})


@pytest.mark.parametrize("name", sorted(DEFAULTS))
def test_null_or_absent_means_the_default(tmp_path: Path, name: str) -> None:
    """与已有的 ``session_*`` 键同一个约定：留空（null）或不写都取领域默认值。"""

    from habitus.runtime.behavior import behavior_domain_configs

    for behavior in ({f"session_{name}": None}, {}):
        loaded = site_config(tmp_path, behavior=behavior)
        assert getattr(behavior_domain_configs(loaded.behavior).session, name) == DEFAULTS[name]


@pytest.mark.parametrize("name", sorted(DEFAULTS))
def test_a_wrong_value_in_the_yaml_is_refused_when_the_runtime_is_built(tmp_path: Path, name: str) -> None:
    from habitus.runtime.behavior import behavior_domain_configs

    loaded: HabitusConfig = site_config(tmp_path, behavior={f"session_{name}": 0})
    with pytest.raises(ConfigError, match=f"config.behavior.session_{name}"):
        behavior_domain_configs(loaded.behavior)


@pytest.mark.parametrize("name", sorted(DEFAULTS))
def test_a_value_in_the_yaml_reaches_the_session_lane(tmp_path: Path, name: str) -> None:
    from habitus.runtime.behavior import behavior_domain_configs

    loaded = site_config(tmp_path, behavior={f"session_{name}": DEFAULTS[name] + 1})
    assert getattr(behavior_domain_configs(loaded.behavior).session, name) == DEFAULTS[name] + 1


def test_the_example_lists_every_new_key_with_its_default() -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    for name, value in DEFAULTS.items():
        assert f"#   session_{name}: {value} " in text, name
    yaml.safe_load(text)
