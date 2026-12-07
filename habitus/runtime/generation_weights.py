"""换代里"算权重表"那一步要的材料怎么搬：这一代的序列、语义树一步交出的概念集（上下级）、当地日历 → ``scene.weights`` 训练出
这条 lane 的权重表 → 写盘。算法全在 ``scene.weights``，这里只取材料、调用、落盘。

一支的语义树根（``scene_branch_root``）、算权重表的数（``weights_config``）与门禁的规矩（``gate_rules``）也在这里：换代
（``runtime.scene``）和白天判的口（``runtime.daytime_gate``，行为侧装会话一支时造）都要，这个文件不 import 组合根的别处，两边
从它取不成环。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path

from habitus.conditions import DayTypeCalendar
from habitus.config import HabitusConfig
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.weights import WeightsConfig, WeightTable, lane_history, train_table
from habitus.scene.weights.gate_model import GateRules
from habitus.scene.weights.store import WeightStore
from habitus.series import EventSeries


def scene_branch_root(config: HabitusConfig, lane: str) -> Path:
    """一支的语义树根 ``<scene_root>/<lane>``（裁定 42）：这一支的概念集、完成标记、换代报告、模型队列流水与重试账
    都在它下面，锁与租约的键也由它派生。"""

    return config.scene_root / lane


def weights_config(config: HabitusConfig) -> WeightsConfig:
    """算权重表的数：步子、遍数、分档、"今天过了多少"的三个键、被提醒才做的段学不学从 ``scene.weights`` 抄，并成一次的窗口
    从 ``temporal`` 抄（和复现同一把尺子）。"""

    weights = config.scene.weights
    return WeightsConfig(
        step=float(weights.step),
        passes=weights.passes,
        merge_window_seconds=config.temporal.merge_window_seconds,
        gap_bands=weights.gap_bands,
        day_progress=weights.day_progress,
        day_progress_quantiles=weights.day_progress_quantiles,
        day_progress_min_days=weights.day_progress_min_days,
        learn_reminded=weights.learn_reminded,
    )


def gate_rules(config: HabitusConfig) -> GateRules:
    """门禁的规矩（裁定 128）：九个数从 ``scene.gate`` 一一照抄。"""

    gate = config.scene.gate
    return GateRules(
        min_occurrences=gate.min_occurrences,
        target=float(gate.target),
        start=float(gate.start),
        floor=float(gate.floor),
        ceiling=float(gate.ceiling),
        step=float(gate.step),
        misses_to_silence=gate.misses_to_silence,
        hits_to_resume=gate.hits_to_resume,
        daily_limit=gate.daily_limit,
    )


def parents_of(concepts: ConceptSet) -> dict[str, tuple[str, ...]]:
    """词的编号 → 管着它的在用上级的编号（``ConceptSet.above`` 给的是概念身份，换回它们自己的那个编号）。"""

    found: dict[str, tuple[str, ...]] = {}
    for identity in concepts.behaviors():
        word = concepts[identity].classes[0]
        above = tuple(concepts[item].classes[0] for item in concepts.above(word))
        if above:
            found[word] = above
    return found


class LaneWeights:
    """一支的权重表：``store`` 是这一支的存储（lane 由它定），``config`` 是组合根抄好的那几个数。"""

    def __init__(self, store: WeightStore, config: WeightsConfig) -> None:
        self.store, self.config = store, config

    def refresh(
        self, series: EventSeries, concepts: ConceptSet, calendar: DayTypeCalendar, *, through: date
    ) -> WeightTable:
        """用 ``through``（含）以前的全部历史从头训练出这一代的表，整张写盘。"""

        parents: Mapping[str, tuple[str, ...]] = parents_of(concepts)
        history = lane_history(
            series,
            lane=self.store.lane,
            parents=parents,
            calendar=calendar,
            said={},
            window_seconds=self.config.merge_window_seconds,
        )
        table = train_table(history, self.config, through=through)
        self.store.write(table)
        return table


__all__ = ["LaneWeights", "gate_rules", "parents_of", "scene_branch_root", "weights_config"]
