"""日内钟点、分桶与经验贝叶斯尾生存曲线纯算术。

- ``hour_of``：某一刻离 ``day`` 那天零点几小时（零点按该时刻自带偏移取，跨午夜后可大于 24）。
- ``hour_bucket``：把一天 24 小时均匀切成 ``n_buckets`` 个桶（默认 6 桶、每桶 4 小时），``< 0`` 夹到 ``0``、``>= n_buckets``
  夹到最后一桶。
- ``tail_survival``：由分桶概率分布 ``pmf`` 自右向左累加得到单调非增尾生存曲线 ``R[b] = max(sum(pmf[b:]), SURVIVAL_FLOOR)``，
  值域落在 ``[1e-8, 1.0]``。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from habitus.scene.weights.model import Event

#: 尾生存曲线的对数下界，防止 ``math.log(0)``。
SURVIVAL_FLOOR = 1e-8
_HOUR = timedelta(hours=1)
_MICROSECOND = timedelta(microseconds=1)
_DAY_MICROSECONDS = 86_400 * 1_000_000


def _elapsed(moment: datetime, day: date) -> timedelta:
    if moment.utcoffset() is None:
        raise ValueError("moment must carry its local offset")
    return moment - datetime.combine(day, time(), tzinfo=moment.tzinfo)


def hour_of(moment: datetime, day: date) -> float:
    """``moment`` 离 ``day`` 那天零点几小时；零点按 ``moment`` 自带的偏移取。"""

    return _elapsed(moment, day) / _HOUR


def finish_hour(event: Event) -> float:
    """一条事做完的钟点：原样的最后所见，相对这一条自己的日子。"""

    return hour_of(event.last_seen, event.day)


def hour_bucket(moment: datetime, day: date, n_buckets: int = 6) -> int:
    """把 ``moment`` 相对 ``day`` 零点（按该时刻自带偏移）的日内微秒数按整数算术映射到 ``[0, n_buckets - 1]`` 的等宽时段桶。"""

    if n_buckets < 1:
        raise ValueError("n_buckets must be a positive integer")
    elapsed_us = _elapsed(moment, day) // _MICROSECOND
    if elapsed_us <= 0:
        return 0
    index = (elapsed_us * n_buckets) // _DAY_MICROSECONDS
    return n_buckets - 1 if index >= n_buckets else index


def tail_survival(pmf: Sequence[float]) -> tuple[float, ...]:
    """由分桶概率质量 ``pmf`` 自右向左累加得到单调非增尾生存曲线 ``R[b] = sum(pmf[b:])``，夹在 ``[1e-8, 1.0]``。"""

    if not pmf:
        raise ValueError("pmf must be non-empty")
    values: list[float] = []
    for item in pmf:
        value = float(item)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("pmf values must be finite non-negative numbers")
        values.append(value)
    out = [0.0] * len(values)
    acc = 0.0
    for index in range(len(values) - 1, -1, -1):
        acc += values[index]
        clamped = acc if acc > SURVIVAL_FLOOR else SURVIVAL_FLOOR
        out[index] = 1.0 if clamped > 1.0 else clamped
    return tuple(out)


__all__ = ["SURVIVAL_FLOOR", "finish_hour", "hour_bucket", "hour_of", "tail_survival"]
