"""归约写入层的错误类型。"""

from __future__ import annotations


class BehaviorReductionError(RuntimeError):
    """归约的输入或不变量被破坏；本层拒绝带病产出。"""


class BehaviorReductionBusyError(TimeoutError):
    """sweep 锁被另一持有者占用；这是多实例场景的正常让路，不是故障。"""


__all__ = ["BehaviorReductionBusyError", "BehaviorReductionError"]
