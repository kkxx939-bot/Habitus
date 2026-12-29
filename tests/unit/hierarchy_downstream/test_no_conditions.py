from __future__ import annotations

import re
from pathlib import Path

import pytest

from habitus.config import ConfigError, HabitusConfig
from tests.unit.runtime.concept_layer_site import SUBJECT, example_mapping

REPOSITORY = Path(__file__).resolve().parents[3]


def test_d5_the_condition_question_setting_is_refused_by_the_config(tmp_path: Path) -> None:
    payload = example_mapping(tmp_path)
    payload["behavior"] = {"primary_subject": SUBJECT}
    payload["scene"] = {"enabled": True, "relations": {"condition_ask_min_antecedents": 40}}
    with pytest.raises(ConfigError, match="relations"):
        HabitusConfig.from_mapping(payload)


def test_d6_the_proposal_names_are_gone_from_the_package() -> None:
    pattern = re.compile(r"\bPROPOSABLE\b|\bcompile_proposal\b|\bcandidates\.proposed\b")
    found = sorted(
        f"{path.relative_to(REPOSITORY).as_posix()}:{number}"
        for path in (REPOSITORY / "habitus").rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if pattern.search(line)
    )
    assert found == []
