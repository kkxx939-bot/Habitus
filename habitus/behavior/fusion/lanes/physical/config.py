"""物理 lane 的保护上限（都是保护闸，不是语义参数）。"""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class PhysicalLaneConfig:
    """一份交付与每一段写出来的量的上限。"""

    max_segments: int = 2_000
    max_coverage_spans: int = 2_000
    max_facts: int = 5
    max_fact_chars: int = 80
    max_summary_chars: int = 200
    max_device_chars: int = 120
    max_segment_id_chars: int = 200
    max_future_seconds: int = 300

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if value <= 0:
                raise ValueError(f"physical lane {item.name} must be a positive integer")


__all__ = ["PhysicalLaneConfig"]
