"""预测层的运行配置：开关、提醒出口的取法与落盘的保护闸。

时间尺子在 ``config.temporal``；「未观测」的容差在 ``config.behavior.unwatched_tolerance_seconds``（裁定 121）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from habitus.config.loader import construct_config, group_fields

_INT_BOUNDS = (("outlet_claim_limit", 1, 20),)
_FLOAT_BOUNDS = (
    ("outlet_lease_minutes", 1.0, 1_440.0),
    ("doing_now_minutes", 1.0, 180.0),
)
_STORE_BOUNDS = (
    ("record_max_bytes", 1_024, 64 * 1024 * 1024),
    ("unreadable_max_paths", 1, 1_000_000),
    ("outlet_max_entries", 100, 1_000_000),
)


@dataclass(frozen=True)
class ForesightStoreConfig:
    """提醒出口落盘的容量闸。只做保护。"""

    # 出口的一份记录最多多少字节（写入就查，超限的不落盘）。
    record_max_bytes: int = 1_000_000
    # 两次取走之间最多记多少条坏文件路径（再多的只计不记）。
    unreadable_max_paths: int = 1_000
    # 出口一个目录（取走记录）最多列多少条。
    outlet_max_entries: int = 10_000

    def __post_init__(self) -> None:
        for name, lower, upper in _STORE_BOUNDS:
            value = getattr(self, name)
            if not lower <= value <= upper:
                raise ValueError(f"foresight.store.{name} must be an integer between {lower} and {upper}")

    @classmethod
    def from_mapping(cls, value: Any) -> ForesightStoreConfig:
        return construct_config(cls, value, "config.foresight.store")


@dataclass(frozen=True)
class ForesightConfig:
    """预测层是否启用、提醒出口与几道保护闸。开着时会话一支白天判、能说的写进出口（裁定 128、129）。"""

    enabled: bool = False
    # ── 提醒出口（裁定 64、133）──
    # 取走的那个会话的活跃租约（不超过最晚时限）：租约内锁定原会话；租约过期仍未问出则释放名额并在下轮重签给当前活跃宿主。
    outlet_lease_minutes: float = 30.0
    # 一次取最多给几条（插件来取时带的 limit 不得超过它）。
    outlet_claim_limit: int = 3
    # 白天判"正在做"（doing_now）与续话短期活跃区间的保护窗口（分钟，独立于历史合并窗口 temporal.merge_window_minutes）。
    doing_now_minutes: float = 15.0
    # ── 落盘的容量闸 ──
    store: ForesightStoreConfig = field(default_factory=ForesightStoreConfig)

    @property
    def doing_now_seconds(self) -> int:
        return round(self.doing_now_minutes * 60)

    def __post_init__(self) -> None:
        for name, lower, upper in _INT_BOUNDS:
            value = getattr(self, name)
            if not lower <= value <= upper:
                raise ValueError(f"foresight.{name} must be an integer between {lower} and {upper}")
        for name, low, high in _FLOAT_BOUNDS:
            number = getattr(self, name)
            if not low <= float(number) <= high:
                raise ValueError(f"foresight.{name} must be a number between {low:g} and {high:g}")

    @classmethod
    def from_mapping(cls, value: Any) -> ForesightConfig:
        data = dict(group_fields(cls, value, "config.foresight"))
        data["store"] = ForesightStoreConfig.from_mapping(data.get("store", {}))
        return construct_config(cls, data, "config.foresight")


__all__ = ["ForesightConfig", "ForesightStoreConfig"]
