"""换代里"算权重表"那一步要的材料怎么搬：这一代的序列、语义树一步交出的概念集（上下级）、当地日历 → ``scene.weights`` 训练出这条 lane 的权重表 → 写盘。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from habitus.conditions import DayTypeCalendar
from habitus.config import HabitusConfig
from habitus.runtime.foresight_feedback import FeedbackLog
from habitus.runtime.foresight_said import SaidLog
from habitus.runtime.said_days import lane_days, read_said
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.weights import WeightsConfig, WeightTable, lane_history, train_table
from habitus.scene.weights.gate_model import GateRules
from habitus.scene.weights.gate_store import GateStore, GateStoreError
from habitus.scene.weights.store import WeightStore
from habitus.series import EventSeries

#: 存在未完成补证回放检查点时，权重表裁剪最多额外保留这么多天对应的历史权重快照（防止永久损坏目录无限占盘）。
_MAX_PENDING_WEIGHT_HOLD_DAYS = 30


def scene_branch_root(config: HabitusConfig, lane: str) -> Path:
    """一支的语义树根 ``<scene_root>/<lane>``：这一支的概念集、完成标记、换代报告、模型队列流水与重试账
    都在它下面，锁与租约的键也由它派生。"""

    return config.scene_root / lane


def weights_config(config: HabitusConfig) -> WeightsConfig:
    """算权重表的数：L2 正则、衰减、CCD 扫数、分档、6 桶尾生存参数、被提醒才做的段学不学从 ``scene.weights`` 抄，
    并成一次的窗口从 ``temporal`` 抄（和复现同一把尺子）。"""

    weights = config.scene.weights
    return WeightsConfig(
        l2=float(weights.l2),
        bias_l2=float(weights.bias_l2),
        decay_gamma=float(weights.decay_gamma),
        ccd_sweeps=weights.ccd_sweeps,
        merge_window_seconds=config.temporal.merge_window_seconds,
        gap_bands=weights.gap_bands,
        survival_buckets=weights.survival_buckets,
        survival_beta=float(weights.survival_beta),
        survival_prior_strength=float(weights.survival_prior_strength),
        survival_dirichlet_eps=float(weights.survival_dirichlet_eps),
        learn_reminded=weights.learn_reminded,
    )


def gate_rules(config: HabitusConfig) -> GateRules:
    """极简门禁的规矩（v2）：七个数从 ``scene.gate`` 一一照抄。"""

    gate = config.scene.gate
    return GateRules(
        min_occurrences=gate.min_occurrences,
        target=float(gate.target),
        ceiling=float(gate.ceiling),
        offset_step=float(gate.offset_step),
        offset_cap=float(gate.offset_cap),
        reject_cooldown_days=gate.reject_cooldown_days,
        daily_limit=gate.daily_limit,
    )


def parents_of(concepts: ConceptSet) -> dict[str, tuple[str, ...]]:
    """词的编号（含只挂在上级 ``classes`` 里的未在用/候选下级）→ 管着它的在用上级的编号（去重、确定顺序）。"""

    found: dict[str, tuple[str, ...]] = {}
    for identity in sorted(concepts.behaviors()):
        for item in concepts[identity].classes:
            if item in found:
                continue
            above = tuple(dict.fromkeys(concepts[name].classes[0] for name in concepts.above(item)))
            if above:
                found[item] = above
    return found


@dataclass(frozen=True)
class WeightsRun:
    """这一代训练出的表，标了几次被提醒才做的、读流水时读不出的行数、整份读不了（按没有算）的日子数；``wired`` 是接没接流水。"""

    table: WeightTable
    reminded: int
    said_unreadable: int
    said_failed_days: int
    wired: bool

    def report(self) -> dict[str, object]:
        """报告里多的数（只有数）：接了流水才有。"""

        if not self.wired:
            return {}
        said = {"unreadable": self.said_unreadable, "failed_days": self.said_failed_days}
        return {"reminded": self.reminded, "said": said}


class LaneWeights:
    """一支的权重表：``store`` 是这一支的存储（lane 由它定），``config`` 是组合根抄好的那几个数；``said`` 是这一支"说了"的
    流水，``feedback`` 是这一支显式反馈审计流水（都只读；没接是 None）。"""

    def __init__(
        self,
        store: WeightStore,
        config: WeightsConfig,
        said: SaidLog | None = None,
        feedback: FeedbackLog | None = None,
        gate: GateStore | None = None,
    ) -> None:
        self.store, self.config = store, config
        self.said = said
        self.feedback = feedback
        self.gate = gate

    def _replay_weight_floor(self, through: date) -> date | None:
        if self.gate is None:
            return None
        min_allowed = through - timedelta(days=_MAX_PENDING_WEIGHT_HOLD_DAYS)
        try:
            pending, has_corrupt, has_io_error = self.gate.read_replay_details()
        except (GateStoreError, OSError):
            return min_allowed
        if has_corrupt or has_io_error:
            # 任意检查点文件损坏或遇读盘 EIO 时保守按上限保盘，防止误裁待回放所需的历史权重快照
            return min_allowed
        if pending is None:
            return None
        needed = pending.from_day - timedelta(days=1)
        try:
            existing = self.gate.read(pending.from_day)
        except (GateStoreError, OSError):
            return min_allowed
        if existing is not None:
            needed = min(needed, existing.table_through)
        return max(needed, min_allowed)

    def refresh(
        self, series: EventSeries, concepts: ConceptSet, calendar: DayTypeCalendar, *, through: date
    ) -> WeightsRun:
        """用 ``through``（含）以前的全部历史从头训练出这一代的表，整张写盘。接了流水就读序列里这一支有记录的每一天的，
        标出被提醒才做的；某一天整份读不了那一天按没有算、计数，表照训照写（标记每晚从头重算，读得了以后
        下一晚就对了）。"""

        cutoff = through + timedelta(days=1)
        bounded = series.until(cutoff) if cutoff < series.cutoff else series
        said = read_said(self.said, lane_days(bounded, self.store.lane), feedback=self.feedback)
        parents: Mapping[str, tuple[str, ...]] = parents_of(concepts)
        history = lane_history(
            bounded,
            lane=self.store.lane,
            parents=parents,
            calendar=calendar,
            said=said.moments,
            window_seconds=self.config.merge_window_seconds,
            feedback=said.feedback,
        )
        table = train_table(history, self.config, through=through)
        self.store.write(table, preserve_from=self._replay_weight_floor(through))
        reminded = sum(1 for event in history.events if event.reminded)
        failed_days = len(set(said.failed) | set(said.feedback_failed))
        return WeightsRun(table, reminded, sum(said.unreadable.values()), failed_days, self.said is not None)


__all__ = ["LaneWeights", "WeightsRun", "gate_rules", "parents_of", "scene_branch_root", "weights_config"]
