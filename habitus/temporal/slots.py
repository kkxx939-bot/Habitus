"""钟面算术的唯一出处（裁定 59）：槽 = 本地时分 // ``slot_minutes``。

用到槽的地方都从这里取，不各写一遍。
"""

from __future__ import annotations

from datetime import datetime

MINUTES_PER_DAY = 1440


def require_aware(at: datetime, label: str = "at") -> datetime:
    if at.utcoffset() is None:
        raise ValueError(f"{label} must be a timezone-aware datetime")
    return at


def require_slot_minutes(slot_minutes: int) -> int:
    if slot_minutes <= 0:
        raise ValueError("slot_minutes must be a positive divisor of 1440")
    if MINUTES_PER_DAY % slot_minutes:
        raise ValueError("slot_minutes must be a positive divisor of 1440")
    return slot_minutes


def slots_per_day(slot_minutes: int) -> int:
    return MINUTES_PER_DAY // require_slot_minutes(slot_minutes)


def slot_index(at: datetime, *, slot_minutes: int) -> int:
    """``at`` 落在钟面的第几槽，按它自己的本地时分算。"""

    require_aware(at)
    return (at.hour * 60 + at.minute) // require_slot_minutes(slot_minutes)


__all__ = [
    "MINUTES_PER_DAY",
    "require_aware",
    "require_slot_minutes",
    "slot_index",
    "slots_per_day",
]
