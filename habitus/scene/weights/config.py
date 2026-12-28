"""权重表这一块自己的配置：Batch Pure-L2 CCD 优化器、活跃日指数衰减、并成一次的窗口、离上次隔多久的分档、6 桶经验贝叶斯
尾生存曲线与被提醒段开关。数值由组合根从配置里抄进来，这里只查取值。"""

from __future__ import annotations

import math
from dataclasses import dataclass

from habitus.scene.weights.model import WeightsError

#: 离上次隔多久，超出最后一档的叫法。
LONGER = "更久"
#: 这个词以前一次都没做过。
NEVER = "从没做过"


@dataclass(frozen=True)
class WeightsConfig:
    """``l2`` / ``bias_l2``：权重与常数项的 L2 正则系数；``decay_gamma``：按词活跃日指数衰减系数；``ccd_sweeps``：CCD 最大扫数。

    ``gap_bands`` 是每一档的天数上界（含），从 1 起严格递增；例如 (1, 8, 17, 33) 是 昨天 / 2–8 天 / 9–17 天 / 18–33 天 / 更久。

    ``survival_buckets`` / ``survival_beta`` / ``survival_prior_strength`` / ``survival_dirichlet_eps``：
    全段（第 1 段与第 2+ 段独立估计）经验贝叶斯尾生存曲线的桶数、对数尾生存系数 β、向用户先验收缩强度 α 与用户先验平滑 ε。

    ``learn_reminded``：被提醒才做的那一段答案给"做了"、照常学；假时给"不知道"、不学。段的边界、段号、段上的事实
    ``Segment.reminded`` 不随它变（裁定 130）。自然生存曲线始终只统计未被提醒的自然发生，避免提醒反馈环污染时间分布。
    """

    l2: float = 4.0
    bias_l2: float = 0.25
    decay_gamma: float = 0.93
    ccd_sweeps: int = 30
    merge_window_seconds: int = 2700
    gap_bands: tuple[int, ...] = (1, 8, 17, 33)
    survival_buckets: int = 6
    survival_beta: float = 0.6
    survival_prior_strength: float = 5.0
    survival_dirichlet_eps: float = 0.05
    learn_reminded: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "gap_bands", tuple(self.gap_bands))
        for name in (
            "l2",
            "bias_l2",
            "decay_gamma",
            "survival_beta",
            "survival_prior_strength",
            "survival_dirichlet_eps",
        ):
            if not math.isfinite(getattr(self, name)):
                raise WeightsError(f"{name} must be a finite number")
        if not self.l2 > 0.0:
            raise WeightsError("l2 must be positive")
        if not self.bias_l2 > 0.0:
            raise WeightsError("bias_l2 must be positive")
        if not 0.0 < self.decay_gamma <= 1.0:
            raise WeightsError("decay_gamma must be in (0, 1]")
        if self.ccd_sweeps < 1:
            raise WeightsError("ccd_sweeps must be a positive integer")
        if self.merge_window_seconds < 0:
            raise WeightsError("merge_window_seconds cannot be negative")
        bands = self.gap_bands
        if (
            not bands
            or bands[0] != 1
            or any(later <= earlier for earlier, later in zip(bands, bands[1:], strict=False))
        ):
            raise WeightsError("gap_bands must start at 1 and strictly increase")
        if self.survival_buckets < 1:
            raise WeightsError("survival_buckets must be a positive integer")
        if self.survival_beta < 0.0:
            raise WeightsError("survival_beta cannot be negative")
        if self.survival_prior_strength < 0.0:
            raise WeightsError("survival_prior_strength cannot be negative")
        if not self.survival_dirichlet_eps > 0.0:
            raise WeightsError("survival_dirichlet_eps must be positive")

    def band_of(self, days: int | None) -> str:
        """离上次做隔了几天 → 档名；``None`` 是从没做过。今天做过的不算"上次"，所以至少隔 1 天。"""

        if days is None:
            return NEVER
        if days < 1:
            raise WeightsError("the last time is at least one day back")
        low = 1
        for high in self.gap_bands:
            if days <= high:
                return _band_name(low, high)
            low = high + 1
        return LONGER


def _band_name(low: int, high: int) -> str:
    if high == 1:
        return "昨天"
    if low == high:
        return f"{low} 天"
    return f"{low}–{high} 天"


__all__ = ["LONGER", "NEVER", "WeightsConfig"]
