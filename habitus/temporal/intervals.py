"""间隔：合并以后相邻两个发生日隔几天，以及由它读出的常见间隔（裁定 59）。

- 单位：按发生的日子算（一类一天取第一次），相邻两个发生日之间隔几个本地日历日——6.99 天是 7 天，也不受时区与夏令时影响。
  一天之内的几次由合并与密度说明，这里不再细分。
- 被提醒之后才做：以它结尾的那段间隔是右截尾——不知道他自己会隔多久做，只知道"至少这么久还没自己做"：不进中位数。
- 跨了观测空白：不剔除（剔除会让长间隔更容易被剔、系统性压短）。算这段间隔里漏看一次的概率 q：空白那几天里，
  这一类在没看的那些槽本来会开始的占比（日内分布）× 它的发生日占比（密度）；``seen = 1 − q`` 当权重，进中位数。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

from habitus.temporal.coverage import Coverage
from habitus.temporal.episodes import OccurrenceDay
from habitus.temporal.profile import DayProfile
from habitus.temporal.slots import slots_per_day


@dataclass(frozen=True)
class DayInterval:
    """相邻两个发生日之间：隔几天、这段里没漏看的概率、结尾那天是不是只有被提醒之后才做（截尾）。"""

    previous: OccurrenceDay
    following: OccurrenceDay
    days: int
    seen: float
    censored: bool

    def __post_init__(self) -> None:
        if self.days < 1:
            raise ValueError("a day interval is at least one day")
        if not 0.0 <= self.seen <= 1.0:
            raise ValueError("seen must lie in [0, 1]")


def day_intervals(
    days: Sequence[OccurrenceDay],
    coverage: Coverage,
    *,
    profile: DayProfile | None,
    occurrence_day_share: float | None,
) -> tuple[DayInterval, ...]:
    """按天的发生 → 相邻的间隔。``profile`` / ``occurrence_day_share`` 没有时，漏看概率按全天平均、发生日占比按 1 估（偏保守）。"""

    per_day = slots_per_day(coverage.slot_minutes)
    shares = profile.shares if profile is not None else tuple(1.0 / per_day for _ in range(per_day))
    share = 1.0 if occurrence_day_share is None else occurrence_day_share
    found = []
    for previous, following in zip(days, days[1:], strict=False):
        gap = (following.day - previous.day).days
        if gap < 1:
            raise ValueError("occurrence days must be distinct and ascending")
        unseen = 1.0
        day = previous.day + timedelta(days=1)
        while day < following.day:
            watched = coverage.days.get(day)
            if watched is not None:
                missed = sum(weight * (1.0 - looked) for weight, looked in zip(shares, watched, strict=True))
                unseen *= 1.0 - min(share * missed, 1.0)
            day += timedelta(days=1)
        found.append(DayInterval(previous, following, gap, unseen, following.natural == 0))
    return tuple(found)


def median_days(intervals: Sequence[DayInterval]) -> float | None:
    """常见间隔：没截尾的间隔按 seen 加权的中位数；一个都没有就是 None。"""

    observed = sorted((item.days, item.seen) for item in intervals if not item.censored and item.seen > 0.0)
    total = sum(weight for _days, weight in observed)
    if total <= 0.0:
        return None
    running = 0.0
    for days, weight in observed:
        running += weight
        if running >= total / 2.0:
            return float(days)
    return float(observed[-1][0])


__all__ = [
    "DayInterval",
    "day_intervals",
    "median_days",
]
