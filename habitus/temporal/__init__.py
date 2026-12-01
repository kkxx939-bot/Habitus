"""读行为记录的时间（裁定 59）：合并、间隔、观测覆盖、密度、日内分布。纯算法、不调模型。

只依赖 ``series.model``（行为记录的纯值）与标准库；语义树与预测层都从这里取，日历等外部条件在 ``habitus.conditions``。
"""

from habitus.temporal.coverage import Coverage, blind_days, coverage_of, day_coverage
from habitus.temporal.density import Density, density_of
from habitus.temporal.episodes import Episode, OccurrenceDay, episodes_of, occurrence_days
from habitus.temporal.intervals import DayInterval, day_intervals, median_days
from habitus.temporal.merge import merge_starts
from habitus.temporal.profile import DayProfile, day_profile
from habitus.temporal.reading import KindReading, Rulers, kind_reading
from habitus.temporal.slots import (
    MINUTES_PER_DAY,
    require_aware,
    require_slot_minutes,
    slot_index,
    slots_per_day,
)

__all__ = [
    "KindReading",
    "Rulers",
    "kind_reading",
    "MINUTES_PER_DAY",
    "Coverage",
    "DayInterval",
    "DayProfile",
    "Density",
    "Episode",
    "OccurrenceDay",
    "blind_days",
    "coverage_of",
    "day_coverage",
    "day_intervals",
    "day_profile",
    "density_of",
    "episodes_of",
    "median_days",
    "merge_starts",
    "occurrence_days",
    "require_aware",
    "require_slot_minutes",
    "slot_index",
    "slots_per_day",
]
