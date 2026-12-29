"""扎堆合并：同一类相邻两条开始时刻相差不超过合并窗口（按秒），就算同一次；一条接一条往下连。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime


def merge_starts(starts: Sequence[datetime], *, window_seconds: int) -> tuple[tuple[int, ...], ...]:
    """``starts`` 须按真实时刻升序；返回每一次包含的下标（升序）。"""

    if window_seconds < 0:
        raise ValueError("window_seconds must be a non-negative integer")
    found: list[list[int]] = []
    previous: datetime | None = None
    for index, moment in enumerate(starts):
        if moment.utcoffset() is None:
            raise ValueError("starts must be timezone-aware datetimes")
        current = moment.astimezone(UTC)
        if previous is not None and current < previous:
            raise ValueError("starts must be sorted ascending")
        if previous is not None and (current - previous).total_seconds() <= window_seconds:
            found[-1].append(index)
        else:
            found.append([index])
        previous = current
    return tuple(tuple(group) for group in found)


__all__ = ["merge_starts"]
