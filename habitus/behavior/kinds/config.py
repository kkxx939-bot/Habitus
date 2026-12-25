"""词表的全部可调参数（裁定 6：门槛做成配置，不写死）。

数值由 ``Config.behavior`` 的 ``kinds_*`` 字段经组合根注入（``runtime/behavior.py``）；这里的默认值是代码内唯一出处，
YAML 留空即取之（裁定 101）。
"""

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
#: 跨会话同任务线程判同（D2-v2）的三档：关、只写影子日志、正式挂载。
CROSS_SESSION_MODES: tuple[str, ...] = ("off", "shadow", "active")


@dataclass(frozen=True)
class BehaviorKindConfig:
    """词表的门槛与运维边界。

    - 选词调用：答复结构不合格时带着错误重问几次（``pick_retries``，用尽记「待定」）；调用失败的重试只在模型客户端一层（裁定 108）。
    - 在用：一个词在 ``active_min_days`` 个不同的本地日被直接选中，下一次换代起在用；每条 lane 在用的词最多 ``active_cap`` 个，
      满了够条件的词等着、不挤别人（裁定 101）。
    - 会话 lane 选词给模型看的上文：最近 ``recent_records`` 条成了记录的轮，再加这场对话最近
      ``recent_same_conversation`` 条成了记录的轮（上限，防提示词变长），只看这一轮开口那一天往前共 ``recent_days`` 天（含当天）；
      每条记录显示他当时说的前 ``said_shown_chars`` 个字，存的是前 ``said_stored_chars`` 个字（给看的不超过存的，裁定 132）；
      这场对话里之前最多 ``earlier_turns`` 轮，每轮材料截 ``earlier_chars`` 字。
    - 物理 lane 选词时每条最多列几步（``prompt_max_steps``）。
    - ``max_encoded_bytes``：词表状态文件与清单视图的字节上限（保护闸）。
    - 新节点（裁定 101）：模型写的名字最多 ``max_name_chars`` 个字；词表最多 ``max_level`` 层；每个上级
      下面最多 ``candidate_slots`` 个候选，满了先挤同本地日杂词再挤跨本地日保护词；``retire_days`` 天没被直接选中的
      候选或短突发词退出在用或删掉；已在用且退出后自身直选跨度不少于 ``active_min_span_days`` 天的老词宽限至
      ``active_retire_days`` 天。
    - 跨会话同任务线程（裁定 132 修订 ④）：``cross_session_mode`` 是 ``off`` / ``shadow``（只写影子日志、不改结果）/
      ``active``（正式挂载）；候选线程只看同一本地日、上次做完距这一轮开口不超过 ``cross_session_window_minutes`` 分钟的。
    """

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
