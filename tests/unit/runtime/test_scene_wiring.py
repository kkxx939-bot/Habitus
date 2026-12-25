"""语义关联层的组合根接线。

旧语义树（规律级树、关联刷新器）随 2026-09-26 的重构整块删掉，新树按功能分支重建、逐支接回组合根。
这一刀留下的只有跨域配置校验：语义层从行为树派生，行为侧没开就没有输入。
"""

from __future__ import annotations

import pytest
import yaml

from habitus.config import HabitusConfig
from habitus.config.loader import ConfigError
from tests.integration.test_runtime_assembly import REPOSITORY_ROOT


def test_scene_cannot_be_enabled_without_the_behaviour_side(tmp_path) -> None:
    raw = yaml.safe_load((REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8"))
    raw["storage"]["root"] = str(tmp_path / "data")
    raw["scene"] = {"enabled": True}
    with pytest.raises(ConfigError, match="config.scene is enabled"):
        HabitusConfig.from_mapping(raw)


def test_the_generation_runner_only_paces_the_generation_and_takes_no_stage_hooks() -> None:
    """换代是线性的：串法自己排先后（重试收尾 → 结算 → 语义树 → 机会表 → 日子预期，``runtime.generation``），
    看那一眼的只管什么时候做，不另开前置 / 后置钩子（原来预测树重建 worker 上的 ``after_rebuild`` 随它删了，裁定 59）。"""

    import inspect

    from habitus.runtime.generation_runner import GenerationRunner

    parameters = set(inspect.signature(GenerationRunner.__init__).parameters)
    assert not {name for name in parameters if name.startswith(("before", "after"))}


def test_lane_weights_and_lane_gate_wire_feedback_log_iff_foresight_wired(tmp_path) -> None:
    """仅当 ``foresight.enabled`` 且为 ``session`` 支时，向 ``LaneWeights`` 与 ``LaneGate`` 注入 ``FeedbackLog``。"""

    from habitus.runtime.foresight_feedback import FeedbackLog
    from habitus.runtime.scene import lane_gate, lane_weights

    raw = yaml.safe_load((REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8"))
    raw["storage"]["root"] = str(tmp_path / "data")
    raw["behavior"] = {"primary_subject": "家庭成员A"}
    raw["scene"] = {"enabled": True}
    raw["foresight"] = {"enabled": True}
    enabled = HabitusConfig.from_mapping(raw)

    session_weights = lane_weights(enabled, "session")
    session_gate = lane_gate(enabled, "session")
    assert session_weights.said is not None and isinstance(session_weights.feedback, FeedbackLog)
    assert session_weights.feedback.root == session_weights.said.root and session_weights.feedback.lane == "session"
    assert session_gate.said is not None and isinstance(session_gate.feedback, FeedbackLog)
    assert session_gate.feedback.root == session_gate.said.root and session_gate.feedback.lane == "session"

    physical_weights = lane_weights(enabled, "physical")
    physical_gate = lane_gate(enabled, "physical")
    assert physical_weights.said is None and physical_weights.feedback is None
    assert physical_gate.said is None and physical_gate.feedback is None

    raw["foresight"] = {"enabled": False}
    disabled = HabitusConfig.from_mapping(raw)
    assert lane_weights(disabled, "session").feedback is None
    assert lane_gate(disabled, "session").feedback is None
