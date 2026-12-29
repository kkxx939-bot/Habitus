"""行为观测的异常谱系。"""

from __future__ import annotations


class BehaviorObservationError(ValueError):
    """行为观测的身份、内容或耐久文件不满足契约。"""


class BehaviorObservationLimitError(BehaviorObservationError):
    """行为观测交付超过显式容量边界。"""


__all__ = [
    "BehaviorObservationError",
    "BehaviorObservationLimitError",
]
