from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from habitus.behavior.fusion.errors import BehaviorFusionError
from habitus.behavior.fusion.lanes.session import TurnDescription, split_turns
from tests.unit.behavior.session_fixtures import Stores, prompt, reply


def _turn():  # type: ignore[no-untyped-def]
    (turn,) = split_turns("c-1", (prompt(0, "统计一下行数"), reply(1, "好的", minutes=2)))
    return turn


def _description() -> TurnDescription:
    return TurnDescription(name="统计代码行数", summary="他问行数", goal=None, steps=("统计",))


def test_a_unit_that_cannot_be_derived_leaves_no_observation_behind(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    recorder = stores.recorder()
    with pytest.raises(BehaviorFusionError):
        recorder.record(
            _turn(), _description(), kind_token="s-k0001", validation_attempts=1, judged_at=datetime(2026, 7, 26, 18, 0)
        )
    assert list(stores.observations.list()) == [] and list(stores.judgements.list()) == []
