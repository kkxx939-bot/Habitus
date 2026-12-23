"""会话 lane 对"开着的提醒"的接口（裁定 61、62、133）：每段会话进融合时把还开着的提醒带给模型，
模型判这段会话在回应哪一条、正 / 中 / 负 / 已做；判出来的回应经这个口写回去。

行为侧对预测层零知识：谁给开着的提醒、回应写到哪里，由组合根注入；预测层没开时用 ``NoReminders``——材料里没有这一节，
模型也不被问。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

from habitus.behavior.fusion.errors import BehaviorFusionError

#: 回应的方向：模型只判这四种（裁定 61；「已做」= 他说这一次已经做过了，裁定 91）。
POLARITIES = ("正", "中", "负", "已做")


@dataclass(frozen=True)
class PendingReminder:
    """带给模型看的一条还开着的提醒：身份、什么时候说的、说了什么、最晚到什么时候。"""

    reminder_id: str
    said_at: datetime
    text: str
    deadline: datetime

    def __post_init__(self) -> None:
        if not self.reminder_id:
            raise BehaviorFusionError("a pending reminder needs an identity")
        for label in ("said_at", "deadline"):
            value = getattr(self, label)
            if value.utcoffset() is None:
                raise BehaviorFusionError(f"a pending reminder's {label} must be timezone-aware")


@dataclass(frozen=True)
class ReminderResponse:
    """模型判出的一条回应：这一轮回应的是哪条提醒、方向。"""

    reminder_id: str
    polarity: str

    def __post_init__(self) -> None:
        if not self.reminder_id:
            raise BehaviorFusionError("a reminder response needs the reminder's identity")
        if self.polarity not in POLARITIES:
            raise BehaviorFusionError(f"unknown reminder response polarity: {self.polarity!r}")


@dataclass(frozen=True)
class AnsweredQuestion:
    """出口已按固定选项记过回话的一道提问：哪次调用、第几题（``None`` 表示整次调用）、题文原样与可选的题目身份（裁定 133）。"""

    call_id: str
    index: int | None = None
    question: str = ""
    question_id: str | None = None

    def __post_init__(self) -> None:
        if not self.call_id:
            raise BehaviorFusionError("an answered question needs a call_id")
        if self.index is not None and self.index < 0:
            raise BehaviorFusionError("an answered question index must be non-negative")


@runtime_checkable
class ReminderFeedback(Protocol):
    """开着的提醒从哪来、回应写到哪去。"""

    def open(self, at: datetime) -> tuple[PendingReminder, ...]:
        """``at`` 那一刻（这一轮他开口的时刻）还开着的提醒，按截止由近到远，最多几条由实现定。"""
        ...

    def respond(self, turn: str, response: ReminderResponse, *, at: datetime) -> None:
        """这一轮（``turn`` 是轮的身份，重放不重判）对一条提醒的回应。"""
        ...

    def answered(self, calls: frozenset[str], at: datetime) -> frozenset[str]:
        """``calls``（这一轮里出现过的调用身份）里，出口已按固定选项写过回话的那几次提问；``at`` 是这一轮他最后开口的时刻。"""
        ...


@runtime_checkable
class ScopedReminderFeedback(ReminderFeedback, Protocol):
    """带会话作用域、逐题剔除与两段式防崩盘暂存的提醒反馈口（裁定 133）。"""

    def open_for(self, at: datetime, conversation_id: str) -> tuple[PendingReminder, ...]:
        """``at`` 时刻这场会话里还开着的提醒（按历史时点可见）。"""
        ...

    def answered_questions(
        self, calls: frozenset[str], at: datetime, conversation_id: str
    ) -> frozenset[AnsweredQuestion]:
        """``calls`` 里这场会话已按固定选项记过回话的那几道题。"""
        ...

    def stage(self, turn: str, responses: tuple[ReminderResponse, ...], *, at: datetime) -> None:
        """在落判断之前暂存这一轮模型判出的回应。"""
        ...

    def commit_staged(self, turn: str) -> None:
        """判断落盘或恢复完成后，把这一轮暂存的回应幂等提交。"""
        ...

    def discard_staged(self, turn: str) -> None:
        """这一轮落错或撤回重试时丢掉暂存的回应。"""
        ...


class NoReminders:
    """没接预测层时的显式空实现：没有开着的提醒，回应也无处可写。"""

    def open(self, at: datetime) -> tuple[PendingReminder, ...]:
        return ()

    def open_for(self, at: datetime, conversation_id: str) -> tuple[PendingReminder, ...]:
        return ()

    def respond(self, turn: str, response: ReminderResponse, *, at: datetime) -> None:
        return None

    def answered(self, calls: frozenset[str], at: datetime) -> frozenset[str]:
        return frozenset()

    def answered_questions(
        self, calls: frozenset[str], at: datetime, conversation_id: str
    ) -> frozenset[AnsweredQuestion]:
        return frozenset()

    def stage(self, turn: str, responses: tuple[ReminderResponse, ...], *, at: datetime) -> None:
        return None

    def commit_staged(self, turn: str) -> None:
        return None

    def discard_staged(self, turn: str) -> None:
        return None


__all__ = [
    "POLARITIES",
    "AnsweredQuestion",
    "NoReminders",
    "PendingReminder",
    "ReminderFeedback",
    "ReminderResponse",
    "ScopedReminderFeedback",
]
