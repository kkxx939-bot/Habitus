"""模型队列的类别（预期表 D4）：没有词表那一类；物理一支未封口判断的提前选词（原来的 ``unsealed`` 一类与那座桥）裁定 120
删了，物理一支只在归约封口时选一次词（``tests/unit/physical_downstream/test_physical_flow.py`` 的 C15、C16）。"""

from __future__ import annotations


def test_d4_the_model_queue_has_no_vocabulary_category() -> None:
    from habitus.runtime import model_queue_state

    assert model_queue_state.CATEGORIES == ("retry", "sync")  # 先验补问预测重做片 2b、提前选词裁定 120 删了
    assert not hasattr(model_queue_state, "VOCABULARY")
