"""词表的全部可调参数（门槛做成配置，不写死）。"""

from __future__ import annotations

from dataclasses import dataclass

_INTEGER_BOUNDS: tuple[tuple[str, int, int], ...] = (
    ("pick_retries", 0, 5),
    ("max_encoded_bytes", 1, 256 * 1024 * 1024),
    ("active_min_days", 1, 365),
    ("active_cap", 1, 10_000),
    ("recent_records", 0, 100),
    ("recent_same_conversation", 0, 100),
    ("recent_days", 1, 30),
    ("said_stored_chars", 1, 10_000),
    ("said_shown_chars", 1, 10_000),
    ("earlier_turns", 0, 20),
    ("earlier_chars", 1, 100_000),
    ("prompt_max_steps", 0, 200),
    ("max_name_chars", 1, 100),
    ("candidate_slots", 1, 100),
    ("retire_days", 1, 3650),
    ("active_retire_days", 1, 3650),
    ("active_min_span_days", 1, 365),
    ("max_level", 1, 10),
    ("cross_session_window_minutes", 5, 720),
)
#: 跨会话同任务线程判同的三档：关、只写影子日志、正式挂载。
CROSS_SESSION_MODES: tuple[str, ...] = ("off", "shadow", "active")


@dataclass(frozen=True)
class BehaviorKindConfig:
    """词表的门槛与运维边界。"""

    pick_retries: int = 2
    max_encoded_bytes: int = 16 * 1024 * 1024
    active_min_days: int = 2
    active_cap: int = 100
    recent_records: int = 8
    recent_same_conversation: int = 10
    recent_days: int = 2
    said_stored_chars: int = 200
    said_shown_chars: int = 60
    earlier_turns: int = 3
    earlier_chars: int = 600
    prompt_max_steps: int = 12
    max_name_chars: int = 6
    candidate_slots: int = 5
    retire_days: int = 20
    active_retire_days: int = 35
    active_min_span_days: int = 5
    max_level: int = 3
    cross_session_mode: str = "shadow"
    cross_session_window_minutes: int = 120

    def __post_init__(self) -> None:
        if self.cross_session_mode not in CROSS_SESSION_MODES:
            raise ValueError(f"cross_session_mode must be one of {list(CROSS_SESSION_MODES)}")
        for name, lower, upper in _INTEGER_BOUNDS:
            value = getattr(self, name)
            if not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer between {lower} and {upper}")
        if self.active_retire_days < self.retire_days:
            raise ValueError("active_retire_days must not be less than retire_days")
        if self.said_shown_chars > self.said_stored_chars:
            raise ValueError("said_shown_chars must not exceed said_stored_chars")


__all__ = ["CROSS_SESSION_MODES", "BehaviorKindConfig"]
