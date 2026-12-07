"""权重表这一块自己的配置：步子、遍数、并成一次的窗口、离上次隔多久的分档、"今天过了多少"。数值由组合根从配置里抄进来，
这里只查取值。"""

from __future__ import annotations

from dataclasses import dataclass

from habitus.scene.weights.model import WeightsError

#: 离上次隔多久，超出最后一档的叫法。
LONGER = "更久"
#: 这个词以前一次都没做过。
NEVER = "从没做过"


@dataclass(frozen=True)
class WeightsConfig:
    """``gap_bands`` 是每一档的天数上界（含），从 1 起严格递增；例如 (1, 8, 17, 33) 是 昨天 / 2–8 天 / 9–17 天 / 18–33 天 / 更久。

    ``day_progress`` 是"今天过了多少"的总开关；``day_progress_quantiles`` 是几条边界各取做完钟点的哪个分位（从小到大、不重复、
    都在 0 和 1 之间）；``day_progress_min_days`` 是截止日以前至少几个有事的日子才有边界（裁定 125）。

    ``learn_reminded``：被提醒才做的那一段答案给"做了"、照常学；假时给"不知道"、不学。段的边界、段号、段上的事实
    ``Segment.reminded`` 不随它变（裁定 130）。
    """

    step: float
    passes: int
    merge_window_seconds: int
    gap_bands: tuple[int, ...]
    day_progress: bool
    day_progress_quantiles: tuple[float, ...]
    day_progress_min_days: int
    learn_reminded: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "gap_bands", tuple(self.gap_bands))
        object.__setattr__(self, "day_progress_quantiles", tuple(float(item) for item in self.day_progress_quantiles))
        if not self.step > 0:
            raise WeightsError("step must be positive")
        if self.passes < 1:
            raise WeightsError("passes must be a positive integer")
        if self.merge_window_seconds < 0:
            raise WeightsError("merge_window_seconds cannot be negative")
        bands = self.gap_bands
        if (
            not bands
            or bands[0] != 1
            or any(later <= earlier for earlier, later in zip(bands, bands[1:], strict=False))
        ):
            raise WeightsError("gap_bands must start at 1 and strictly increase")
        fractions = self.day_progress_quantiles
        if (
            not fractions
            or not all(0.0 <= item <= 1.0 for item in fractions)
            or any(later <= earlier for earlier, later in zip(fractions, fractions[1:], strict=False))
        ):
            raise WeightsError("day_progress_quantiles must be distinct, increasing and between 0 and 1")
        if self.day_progress_min_days < 1:
            raise WeightsError("day_progress_min_days must be a positive integer")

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
