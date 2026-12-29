"""会话 lane 的选词口：每轮"描述这一轮"之后，用同一份材料在初始词表里选一个词。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

from habitus.behavior.fusion.lanes.session.prompt import TurnDescription

NOTICE_DESCRIPTION = TurnDescription(
    name="后台任务回来",
    summary="后台任务或子代理的通知回来，助手接着做；他这一轮没有说话",
    goal=None,
    steps=(),
)


@dataclass(frozen=True)
class TurnPick:
    """一轮选词的瞬态结果：落盘的 ``kind_token``，以及选「续话」时指向的那条最近记录的原始标记（不落盘）。"""

    kind_token: str
    continued_token: str | None = None


class TurnPicker(Protocol):
    async def pick_turn(
        self,
        *,
        conversation: str,
        at: datetime,
        material: str,
        instruction: str | None = None,
        turn_id: str | None = None,
        completed_at: datetime | None = None,
        workspace: str | None = None,
        is_opener: bool | None = None,
        stage_thread: bool = False,
    ) -> str | TurnPick:
        """这一轮的选词结果（词编号或占位标记，或带「续话」目标的 ``TurnPick``）。"""
        ...


@runtime_checkable
class ThreadLifecyclePicker(Protocol):
    """选词口可选实现的线程生命周期：这一轮记成（或续写、重试确认）后提交暂存的线程变更，落「错误」或撤回时
    丢弃；影子模式的判同在记成之后才跑（``run_shadow``，实现自己接住模型错误）。"""

    def commit_thread(self, turn_id: str) -> None: ...

    def discard_thread(self, turn_id: str) -> None: ...

    async def run_shadow(self, turn_id: str) -> None: ...


__all__ = ["NOTICE_DESCRIPTION", "ThreadLifecyclePicker", "TurnPick", "TurnPicker"]
