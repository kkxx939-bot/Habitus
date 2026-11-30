"""预测层的运行配置：开关、那一拍的节奏、提醒出口的取法与落盘的保护闸。

时间尺子在 ``config.temporal``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from habitus.config.loader import construct_config, group_fields

_INT_BOUNDS = (
    ("outlet_claim_limit", 1, 20),
    ("unwatched_tolerance_slots", 1, 96),
    ("generation_margin_slots", 0, 96),
)
_FLOAT_BOUNDS = (
    ("tick_interval_seconds", 60.0, 86_400.0),
    ("worker_shutdown_timeout_seconds", 1.0, 3_600.0),
    ("half_life_opportunities", 1.0, 200.0),
    ("outlet_lease_minutes", 1.0, 1_440.0),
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
    """预测层是否启用、那一拍的节奏、提醒出口与几道保护闸。"""

    enabled: bool = False
    # 预测 worker 一拍的间隔与停机时限。一拍一槽、对齐槽边界，必须等于 ``temporal.slot_minutes`` × 60（配置根交叉校验）。
    tick_interval_seconds: float = 900.0
    worker_shutdown_timeout_seconds: float = 30.0
    # 两拍之间隔了超过这么多槽，那一段就记成会话一支的「未观测」空白（关机、合盖、进程没跑）。
    unwatched_tolerance_slots: int = 2
    # 换代要等那一拍的水位过了 max(今天零点, 最后一段跨过零点的「未观测」的结尾) 再这么多槽，给归约留时间把昨天的空白
    # 落树，读序列才看得到它（裁定 99）。
    generation_margin_slots: int = 2
    # 关系行退休的"久没来"：空白至少这么多个典型间隔（``runtime.scene_config``）。
    half_life_opportunities: float = 8.0
    # ── 提醒出口（裁定 64）──
    # 一条请求被一个会话取走后多久内别的会话取不到（不超过这条的最晚时限）。
    outlet_lease_minutes: float = 30.0
    # 一次取最多给几条（插件来取时带的 limit 不得超过它）。
    outlet_claim_limit: int = 3
    # ── 落盘的容量闸 ──
    store: ForesightStoreConfig = field(default_factory=ForesightStoreConfig)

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
