"""语义关联层的运行配置。

本模块只有纯标量、不 import ``scene``（与 ``config/behavior.py`` 同一纪律）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from habitus.config.loader import construct_config, group_fields


@dataclass(frozen=True)
class SceneWeightsConfig:
    """换代算权重表、算昨天的过线与写关系卡片用的数。并成一次的窗口不在这里，从 ``temporal.merge_window_seconds`` 抄。"""

    # 每段更新的步子 α 与整份历史放几遍 K：第一版不挑，固定 0.1、10。
    step: float = 0.1
    passes: int = 10
    # "自己离上次"的分档：每一档天数的上界（含），从 1 起严格递增；默认是 昨天 / 2–8 天 / 9–17 天 / 18–33 天 / 更久。
    gap_bands: tuple[int, ...] = (1, 8, 17, 33)
    # 关系卡片上"让它更可能 / 更不可能发生的"各列几样。
    card_signals: int = 5
    # 一个词今天以前自然做过几次才算"够多"（过线记录里的 ``enough``，裁定 123）。
    min_occurrences: int = 5
    # 一样信息出现过的段数少于它就不列在关系卡片上（裁定 123）。
    card_min_segments: int = 10
    # 过线的线：把握不低于它算过线（换代算昨天的过线、白天记过线用，裁定 118、119；现在只记不说）。
    line: float = 0.67
    # "今天过了多少"（裁定 125）：总开关；三条边界各取这一支以往全部的事做完钟点的哪个分位（今天过了一半 / 四分之三 / 九成）；
    # 截止日以前有事的日子不到这么多天时没有边界。依据：公开数据上量过的取法（0.5 / 0.75 / 0.9、14 天）。
    day_progress: bool = True
    day_progress_quantiles: tuple[float, ...] = (0.5, 0.75, 0.9)
    day_progress_min_days: int = 14

    def __post_init__(self) -> None:
        object.__setattr__(self, "gap_bands", tuple(self.gap_bands))
        object.__setattr__(self, "day_progress_quantiles", tuple(float(item) for item in self.day_progress_quantiles))
        if not 0.0 < float(self.step) <= 10.0:
            raise ValueError("scene.weights.step must be a number above 0 and at most 10")
        if not 1 <= self.passes <= 1_000:
            raise ValueError("scene.weights.passes must be an integer between 1 and 1000")
        bands = self.gap_bands
        if (
            not bands
            or bands[0] != 1
            or any(later <= earlier for earlier, later in zip(bands, bands[1:], strict=False))
        ):
            raise ValueError("scene.weights.gap_bands must start at 1 and strictly increase")
        if not 1 <= self.card_signals <= 100:
            raise ValueError("scene.weights.card_signals must be an integer between 1 and 100")
        if not 1 <= self.min_occurrences <= 100_000:
            raise ValueError("scene.weights.min_occurrences must be an integer between 1 and 100000")
        if not 1 <= self.card_min_segments <= 100_000:
            raise ValueError("scene.weights.card_min_segments must be an integer between 1 and 100000")
        if not 0.0 < float(self.line) < 1.0:
            raise ValueError("scene.weights.line must be a number above 0 and below 1")
        fractions = self.day_progress_quantiles
        if (
            not fractions
            or not all(0.0 <= item <= 1.0 for item in fractions)
            or any(later <= earlier for earlier, later in zip(fractions, fractions[1:], strict=False))
        ):
            raise ValueError(
                "scene.weights.day_progress_quantiles must be distinct, increasing numbers between 0 and 1"
            )
        if not 1 <= self.day_progress_min_days <= 100_000:
            raise ValueError("scene.weights.day_progress_min_days must be an integer between 1 and 100000")

    @classmethod
    def from_mapping(cls, value: Any) -> SceneWeightsConfig:
        return construct_config(cls, value, "config.scene.weights")


@dataclass(frozen=True)
class SceneConfig:
    """语义关联层是否启用，以及换代与模型队列的运维数（语义树没开就没有它们，所以归这里）。"""

    enabled: bool = False
    # 换代什么时候做不是配置：这一支的归约循环每一轮归约之后看一眼，连续定稿到昨天、没有开头早于今天的未归约空判断就做
    # （裁定 121）。
    # 完成标记、每代报告、过线记录、白天的过线记录留几天（一年）；这一代写成以后清（裁定 122）。模型队列流水也按它由队列自己清。
    generation_kept_days: int = 366
    # 两把锁（语义树写锁、模型队列租约）共用的租期：多久过期、多久续一次（两个进程挂同一个 storage root 时语义树同一时刻
    # 只有一个写者、同一时刻只有一个进程在做队列的活）。
    generation_lease_ttl_seconds: float = 120.0
    generation_heartbeat_seconds: float = 30.0
    # 必须成的那一步（读序列、完成标记）没成之后，同一天按退避一直重试：首次等多久、最多等多久
    # （逐次加倍）。退避只在进程里，重启后从头。
    generation_retry_base_seconds: float = 300.0
    generation_retry_max_seconds: float = 3_600.0
    # 模型队列（换代里调模型的活都在它那里逐项做）：没活时隔多久从盘上看一眼有没有新欠账。
    model_queue_poll_seconds: float = 60.0
    # 模型此刻用不了时队列怎么等，由模型层的熔断决定（``models.call_failures``，裁定 108）。
    # 停机时等模型队列当前这一项多久，超时取消（取消掉的那一项下次从盘上重新认出来）。
    model_queue_shutdown_timeout_seconds: float = 30.0
    # 欠账到这么多项、或最老一项等了这么久，健康面报降级（non-critical；清完自动消掉）。
    model_queue_backlog_warning_items: int = 50
    model_queue_backlog_warning_seconds: float = 21_600.0
    # 权重表与关系卡片。
    weights: SceneWeightsConfig = field(default_factory=SceneWeightsConfig)

    def __post_init__(self) -> None:
        if not 1 <= self.generation_kept_days <= 3_660:
            raise ValueError("scene.generation_kept_days must be an integer between 1 and 3660")
        if not 5.0 <= float(self.generation_lease_ttl_seconds) <= 3_600.0:
            raise ValueError("scene.generation_lease_ttl_seconds must be between 5 and 3600")
        if not 1.0 <= float(self.generation_heartbeat_seconds) < float(self.generation_lease_ttl_seconds):
            raise ValueError("scene.generation_heartbeat_seconds must be at least 1 and below the lease ttl")
        base, cap = float(self.generation_retry_base_seconds), float(self.generation_retry_max_seconds)
        if not 1.0 <= base <= cap <= 86_400.0:
            raise ValueError(
                "scene.generation_retry_base_seconds must be at least 1 and at most generation_retry_max_seconds (≤ 86400)"
            )

        if not 1.0 <= float(self.model_queue_poll_seconds) <= 86_400.0:
            raise ValueError("scene.model_queue_poll_seconds must be between 1 and 86400")
        if not 1.0 <= float(self.model_queue_shutdown_timeout_seconds) <= 3_600.0:
            raise ValueError("scene.model_queue_shutdown_timeout_seconds must be between 1 and 3600")
        if not 1 <= self.model_queue_backlog_warning_items <= 1_000_000:
            raise ValueError("scene.model_queue_backlog_warning_items must be an integer between 1 and 1000000")
        if not 60.0 <= float(self.model_queue_backlog_warning_seconds) <= 2_592_000.0:
            raise ValueError("scene.model_queue_backlog_warning_seconds must be between 60 and 2592000")

    @classmethod
    def from_mapping(cls, value: Any) -> SceneConfig:
        data = dict(group_fields(cls, value, "config.scene"))
        data["weights"] = SceneWeightsConfig.from_mapping(data.get("weights", {}))
        return construct_config(cls, data, "config.scene")


__all__ = ["SceneConfig", "SceneWeightsConfig"]
