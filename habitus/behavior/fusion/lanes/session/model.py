"""会话 lane 的输入形状：一条消息、一轮对话。

行为侧不认识会话源（依赖方向：行为不 import conversation / pre），所以这里自带一份只含融合用得到的字段的
形状；把会话源信封翻成它是组合根的事。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from habitus.behavior.fusion.errors import BehaviorFusionError
from habitus.foundation.ids import canonical_path_identity
from habitus.foundation.workspace import normalize_workspace_key

#: 协议层为召回空轮补齐的轮界占位答复，仅满足保留层闭合，不代表真实助手执行或输出。
EMPTY_TURN_COMPLETION = "[no visible assistant text]"


class SessionMessageRole(str, Enum):
    """一条消息是谁的、是什么。"""

    PROMPT = "prompt"  # 人说的话
    COMPLETION = "completion"  # 助手的答复
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"


@dataclass(frozen=True)
class SessionMessage:
    """会话里的一条消息。``failed`` 只对工具结果有意义。``mid_turn``：人说的话插在宿主的一轮中间（助手还没给出最终答复时他作答、
    补一句、叫停），属于这一轮、不开新一轮（由协议适配器按宿主自己的轮次标，与记忆主链认的"一轮"是同一个）。
    ``answers``：这条人说的话是他对异步提问的作答消息（Codex Desktop），每题一组（提问调用的 call_id, 题目, 作答）；认作答
    形状的是组合根（按会话协议），这边只管把每一题当成一句"（回答助手的提问）…"，并记着它答的是哪次调用（出口按固定选项
    记过回话的那次不进材料，``material.without_answered``）。"""

    sequence: int
    occurred_at: datetime
    role: SessionMessageRole
    content: str
    tool_name: str | None = None
    tool_call_id: str | None = None
    failed: bool = False
    mid_turn: bool = False
    answers: tuple[tuple[str, str, str], ...] = ()
    question_index: int | None = None
    answer_indices: tuple[int | None, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", SessionMessageRole(self.role))
        if self.sequence < 0:
            raise BehaviorFusionError("session message sequence must be a non-negative integer")
        if self.occurred_at.utcoffset() is None:
            raise BehaviorFusionError("session message occurred_at must be timezone-aware")
        if self.answers and self.role is not SessionMessageRole.PROMPT:
            raise BehaviorFusionError("only the person's words can carry answers")
        if self.answer_indices and len(self.answer_indices) != len(self.answers):
            raise BehaviorFusionError("answer_indices must match answers length")
        if self.question_index is not None and self.question_index < 0:
            raise BehaviorFusionError("question_index must be a non-negative integer")


@dataclass(frozen=True)
class SessionTurn:
    """一轮对话 = 宿主的一轮：他开口的那句话，到助手给出最终答复为止助手做的全部事，以及这中间他又说的话。

    助手还在干活时他说的话——对助手提问的作答（翻成"（回答助手的提问）…"）、补一句、叫停——都在这一轮里，不另开一轮
    （记忆与行为两边按同一个"一轮"）。``messages`` 里第一条之后的
    人说的话就是这些中途的话。助手停下之后被后台任务叫醒又做的那一段自己算一轮，打头的是叫醒它的那条通知。

    ``instructed_at`` 是人开口的时刻，``completed_at`` 是这一轮最后一条消息的时刻（助手做完的时刻）。
    ``woken``：这一轮打头的是叫醒通知（不是他说的话）——结构信息，由拆轮时标上，不靠匹配展示文本。
    ``workspace``：这一轮开口时所在的规范工作区（组合根按会话与序号回填；没有或认不出是 None）。
    """

    conversation_id: str
    start_sequence: int
    end_sequence: int
    instructed_at: datetime
    completed_at: datetime
    instruction: str
    messages: tuple[SessionMessage, ...]
    woken: bool = False
    workspace: str | None = None

    def __post_init__(self) -> None:
        if not self.conversation_id:
            raise BehaviorFusionError("session turn conversation_id must be non-empty text")
        if not self.messages or self.messages[0].role is not SessionMessageRole.PROMPT:
            raise BehaviorFusionError("a session turn starts with the person's instruction")
        if self.completed_at < self.instructed_at:
            raise BehaviorFusionError("a session turn cannot complete before it was instructed")

    @property
    def identity(self) -> str:
        """会话的归一身份（NFC + casefold，与会话目录同一口径）：只差大小写的两种写法是同一个会话。
        ``conversation_id`` 保存宿主原文，只用来记录与回显；轮的身份、观察者、去重都按这个算。"""

        return canonical_path_identity(self.conversation_id, "conversation_id")

    @property
    def key(self) -> str:
        """这一轮的身份：哪个会话（归一身份）、第几条到第几条消息。"""

        return f"{self.identity}#{self.start_sequence}-{self.end_sequence}"

    @property
    def last_said_at(self) -> datetime:
        """他在这一轮里最后一次开口的时刻（开口那句、或之后作答 / 补一句 / 叫停的最后一句）。他对提醒的回应只能出在这之前。"""

        return max(item.occurred_at for item in self.messages if item.role is SessionMessageRole.PROMPT)

    @property
    def notice_only(self) -> bool:
        """后台通知轮：打头的是叫醒通知，整轮没有他说的话（他在这一轮里开了口——答了助手的提问、补了一句——就不是）。
        后台任务回来不算一件事，由代码写一条「非事件」，不调模型。"""

        return self.woken and not any(item.role is SessionMessageRole.PROMPT for item in self.messages[1:])

    @property
    def answered(self) -> bool:
        """助手在这一轮里有没有答复或调用。都没有（含仅补齐轮界的合成空答复）就是被打断、出错或纯召回空轮，不出记录。"""

        return any(
            (
                item.role is SessionMessageRole.COMPLETION
                and bool(stripped := item.content.strip())
                and stripped != EMPTY_TURN_COMPLETION
            )
            or item.role is SessionMessageRole.TOOL_CALL
            for item in self.messages[1:]
        )


def encode_turn(turn: SessionTurn) -> dict[str, Any]:
    """一轮编成 JSON 对象（重试堆里存它，裁定 67）：与输入同形，重试走同一个描述器。"""

    return {
        "conversation_id": turn.conversation_id,
        "start_sequence": turn.start_sequence,
        "end_sequence": turn.end_sequence,
        "instructed_at": turn.instructed_at.isoformat(timespec="microseconds"),
        "completed_at": turn.completed_at.isoformat(timespec="microseconds"),
        "instruction": turn.instruction,
        "woken": turn.woken,
        "messages": [
            {
                "sequence": item.sequence,
                "occurred_at": item.occurred_at.isoformat(timespec="microseconds"),
                "role": item.role.value,
                "content": item.content,
                "tool_name": item.tool_name,
                "tool_call_id": item.tool_call_id,
                "failed": item.failed,
                **({} if item.question_index is None else {"question_index": item.question_index}),
            }
            for item in turn.messages
        ],
        **({} if turn.workspace is None else {"workspace": turn.workspace}),
    }


def decode_turn(raw: Mapping[str, Any]) -> SessionTurn:
    """``encode_turn`` 的反面；形状不对抛 ``BehaviorFusionError``。"""

    try:
        return SessionTurn(
            conversation_id=str(raw["conversation_id"]),
            start_sequence=int(raw["start_sequence"]),
            end_sequence=int(raw["end_sequence"]),
            instructed_at=datetime.fromisoformat(str(raw["instructed_at"])),
            completed_at=datetime.fromisoformat(str(raw["completed_at"])),
            instruction=str(raw["instruction"]),
            messages=tuple(
                SessionMessage(
                    sequence=int(item["sequence"]),
                    occurred_at=datetime.fromisoformat(str(item["occurred_at"])),
                    role=SessionMessageRole(item["role"]),
                    content=str(item["content"]),
                    tool_name=None if item["tool_name"] is None else str(item["tool_name"]),
                    tool_call_id=None if item["tool_call_id"] is None else str(item["tool_call_id"]),
                    failed=bool(item["failed"]),
                    question_index=None if item.get("question_index") is None else int(item["question_index"]),
                )
                for item in raw["messages"]
            ),
            woken=_flag(raw["woken"]),
            workspace=_workspace(raw.get("workspace")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise BehaviorFusionError(f"encoded session turn is invalid: {exc}") from exc


def _flag(raw: object) -> bool:
    if not isinstance(raw, bool):
        raise TypeError("woken must be a boolean")
    return raw


def _workspace(raw: object) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise TypeError("workspace must be text or null")
    return normalize_workspace_key(raw)


__all__ = [
    "EMPTY_TURN_COMPLETION",
    "SessionMessage",
    "SessionMessageRole",
    "SessionTurn",
    "decode_turn",
    "encode_turn",
]
