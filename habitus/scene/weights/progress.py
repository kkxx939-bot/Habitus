"""今天过了多少：三样信息"今天过了一半 / 四分之三 / 九成"的边界和钟点（裁定 125）。

- 边界：截止日（含）以前这一支没并的每一条事（含没选上词的）"做完的钟点"的几个分位；有事的日子不到
  ``day_progress_min_days`` 个、或开关关掉时没有边界。做完的钟点 = 原样的最后所见离这一条自己那天零点几小时，零点按最后所见
  自带的偏移取（跨午夜的后半截按它自己的日子，小于 24）。
- 一段里的时刻：钟点 = 这一刻离这一段那天零点几小时（可以大于 24）；到此为止各时刻钟点的最大值不低于某条边界，那样信息就在
  这一刻新出现（``moments._DayCutter.see``）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta

from habitus.scene.weights.config import WeightsConfig
from habitus.scene.weights.model import DayProgressBounds, Event, Signal, WeightsError

DAY_PASSED = "今天过了"
_NAMES = {0.5: "一半", 0.75: "四分之三", 0.9: "九成"}
_HOUR = timedelta(hours=1)


def progress_signal(fraction: float) -> Signal:
    """分位 → 信息：0.5、0.75、0.9 是 一半 / 四分之三 / 九成，别的分位用数字本身。"""

    return (DAY_PASSED, _NAMES.get(fraction, f"{fraction:g}"))


def hour_of(moment: datetime, day: date) -> float:
    """``moment`` 离 ``day`` 那天零点几小时；零点按 ``moment`` 自带的偏移取。"""

    return (moment - datetime.combine(day, time(), tzinfo=moment.tzinfo)) / _HOUR


def finish_hour(event: Event) -> float:
    """一条事做完的钟点：原样的最后所见，相对这一条自己的日子。"""

    return hour_of(event.last_seen, event.day)


def quantile(values: Sequence[float], fraction: float) -> float:
    """线性插值的分位，浮点运算的次序和 ``numpy.quantile`` 默认逐位相同。"""

    ordered = sorted(values)
    count = len(ordered)
    if not count:
        raise WeightsError("a quantile needs at least one value")
    position = (count - 1) * fraction
    if position >= count - 1:
        return ordered[-1]
    index = math.floor(position)
    share = position - index
    low, high = ordered[index], ordered[index + 1]
    gap = high - low
    return low + gap * share if share < 0.5 else high - gap * (1 - share)


def day_progress_bounds(events: Sequence[Event], through: date, config: WeightsConfig) -> DayProgressBounds | None:
    """截止日 ``through`` 那一代的边界，按分位从小到大；没有边界是 ``None``。"""

    if not config.day_progress:
        return None
    kept = [event for event in events if event.day <= through]
    if len({event.day for event in kept}) < config.day_progress_min_days:
        return None
    finished = [finish_hour(event) for event in kept]
    return tuple(
        (progress_signal(fraction), quantile(finished, fraction)) for fraction in config.day_progress_quantiles
    )


__all__ = ["DAY_PASSED", "day_progress_bounds", "finish_hour", "hour_of", "progress_signal", "quantile"]
