"""Pi 转写后端剥离辅助：成对剥离 habitus_recall_workspace 调用与结果，且严格保住轮界状态机。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from habitus.pre.conversation.messages.model import (
    ConversationMessage,
    ConversationMessageRole,
    ConversationToolResultStatus,
)
from habitus.pre.conversation.recall_strip import (
    EMPTY_TURN_COMPLETION,
    RECALL_WORKSPACE_TOOL_NAME,
    is_recall_workspace_tool,
)

PI_RECALL_TOOL_NAME = RECALL_WORKSPACE_TOOL_NAME


class PiMessageSink(Protocol):
    """PiConversationAdapter 传入的消息累积器接口。"""

    messages: list[ConversationMessage]

    def add(
        self,
        role: ConversationMessageRole,
        content: object,
        *,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        tool_status: ConversationToolResultStatus | None = None,
        occurred_at: datetime | None = None,
        mid_turn: bool = False,
    ) -> None: ...


@dataclass(frozen=True)
class PiAdaptHooks:
    """PiConversationAdapter 传入的协议解析回调集合。"""

    sink: PiMessageSink
    fallback_at: datetime
    parse_timestamp: Callable[[object, datetime], datetime]
    parse_epoch_ms: Callable[[object, datetime], datetime]
    require_mapping: Callable[[object, str], Mapping[str, object]]
    clean_text: Callable[[object, str], str]
    tool_status_from_error: Callable[[object], ConversationToolResultStatus]
    blocks_tool_result: Callable[[object, str], object]
    add_user_text: Callable[[object, datetime, bool], int]
    add_assistant_blocks: Callable[[object, datetime], int]
    host_error: Callable[..., str | None]


def collect_pi_retried_ids(records: Sequence[Mapping[str, object]]) -> frozenset[str]:
    """收集被 Pi context_edit 撤销待重试的助手消息 ID。"""

    found: set[str] = set()
    for record in records:
        target = record.get("targetId")
        if record.get("type") == "context_edit" and record.get("replacement") is None and isinstance(target, str):
            found.add(target)
    return frozenset(found)


def collect_stripped_pi_call_ids(records: Sequence[Mapping[str, object]]) -> frozenset[str]:
    """扫描整批 Pi 记录，收集全部 habitus_recall_workspace 工具调用的 call id。"""

    stripped: set[str] = set()
    for record in records:
        if record.get("type") != "message":
            continue
        message = record.get("message")
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if not isinstance(content, Sequence) or isinstance(content, str):
            continue
        for block in content:
            if (
                isinstance(block, Mapping)
                and block.get("type") == "toolCall"
                and is_recall_workspace_tool(block.get("name"))
            ):
                call_id = block.get("id")
                if isinstance(call_id, str) and call_id.strip():
                    stripped.add(call_id.strip())
    return frozenset(stripped)


def strip_pi_assistant_content(content: object) -> tuple[object, int, bool]:
    """从 Pi assistant 内容块中剥离 habitus_recall_workspace 的 toolCall 块，保留其余文本与其他工具调用。

    返回 ``(保留后的 content, 被剥离块数, 是否被剥离后变空)``。
    """

    if not isinstance(content, Sequence) or isinstance(content, str):
        return content, 0, False
    kept: list[object] = []
    stripped = 0
    for block in content:
        if (
            isinstance(block, Mapping)
            and block.get("type") == "toolCall"
            and is_recall_workspace_tool(block.get("name"))
        ):
            stripped += 1
            continue
        kept.append(block)
    if stripped == 0:
        return content, 0, False
    return kept, stripped, len(kept) == 0


def is_stripped_pi_tool_result(message: Mapping[str, object], stripped_call_ids: frozenset[str]) -> bool:
    """判断一条 Pi toolResult 是否属于被剥离的 habitus_recall_workspace 调用（含孤立结果）。"""

    if is_recall_workspace_tool(message.get("toolName")):
        return True
    call_id = message.get("toolCallId")
    return isinstance(call_id, str) and call_id.strip() in stripped_call_ids


def next_pi_assistant_in_turn(
    message: Mapping[str, object],
    *,
    is_retried: bool,
    emitted: bool,
    last_role: ConversationMessageRole | None,
    emptied_by_strip: bool,
    in_turn: bool,
) -> bool:
    """计算处理一条 Pi assistant 记录后的 ``in_turn`` 状态：非重试终态消息（含前端/后端剥空骨架）必须收轮。"""

    stop_reason = message.get("stopReason")
    if stop_reason in {"toolUse", "pending"} or is_retried:
        return True
    if emitted:
        return last_role is not ConversationMessageRole.COMPLETION
    content = message.get("content")
    empty_content = isinstance(content, Sequence) and not isinstance(content, str) and len(content) == 0
    if emptied_by_strip or empty_content or stop_reason in {"stop", "error", "length"}:
        return False
    return in_turn


def adapt_pi_records(records: Sequence[Mapping[str, object]], hooks: PiAdaptHooks) -> tuple[int, int]:
    """执行 Pi 记录序列的完整适配与 habitus_recall_workspace 双层剥离，返回 ``(ignored_items, stripped_recall_items)``。"""

    ignored, stripped_recall, in_turn = 0, 0, False
    retried = collect_pi_retried_ids(records)
    stripped_ids = collect_stripped_pi_call_ids(records)
    for record in records:
        if record.get("type") != "message":
            ignored += 1
            continue
        message = hooks.require_mapping(record.get("message"), "pi message")
        role = message.get("role")
        at = hooks.parse_epoch_ms(
            message.get("timestamp"), hooks.parse_timestamp(record.get("timestamp"), hooks.fallback_at)
        )
        if role == "user":
            before = len(hooks.sink.messages)
            ignored += hooks.add_user_text(message.get("content"), at, in_turn)
            in_turn = in_turn or len(hooks.sink.messages) > before
        elif role == "assistant":
            extra, rec_stripped, in_turn = _adapt_assistant(record, message, at, retried, in_turn, hooks)
            ignored += extra
            stripped_recall += rec_stripped
        elif role == "toolResult":
            if is_stripped_pi_tool_result(message, stripped_ids):
                ignored += 1
                stripped_recall += 1
                continue
            hooks.sink.add(
                ConversationMessageRole.TOOL_RESULT,
                hooks.blocks_tool_result(message.get("content"), "pi message content"),
                tool_call_id=hooks.clean_text(message.get("toolCallId"), "pi toolResult toolCallId"),
                tool_name=hooks.clean_text(message.get("toolName"), "pi toolResult toolName"),
                tool_status=hooks.tool_status_from_error(message.get("isError") is True),
                occurred_at=at,
            )
            in_turn = True
        else:
            ignored += 1
    return ignored, stripped_recall


def _adapt_assistant(
    record: Mapping[str, object],
    message: Mapping[str, object],
    at: datetime,
    retried: frozenset[str],
    in_turn: bool,
    hooks: PiAdaptHooks,
) -> tuple[int, int, bool]:
    before = len(hooks.sink.messages)
    content = message.get("content")
    filtered, stripped, emptied = strip_pi_assistant_content(content)
    ignored = stripped + hooks.add_assistant_blocks(filtered, at)
    is_retried = isinstance(record.get("id"), str) and record["id"] in retried
    if not is_retried and (err := hooks.host_error(message, emitted=len(hooks.sink.messages) > before)):
        hooks.sink.add(ConversationMessageRole.COMPLETION, err, occurred_at=at)
    emitted = len(hooks.sink.messages) > before
    stripped_empty = stripped > 0 and not emitted
    frontend_skeleton = (
        stripped == 0
        and not emitted
        and not is_retried
        and isinstance(content, Sequence)
        and not isinstance(content, str)
        and len(content) == 0
        and message.get("stopReason") == "stop"
    )
    if frontend_skeleton:
        ignored += 1
    if (
        not is_retried
        and not emitted
        and message.get("stopReason") == "stop"
        and hooks.sink.messages
        and hooks.sink.messages[-1].role is not ConversationMessageRole.COMPLETION
    ):
        hooks.sink.add(ConversationMessageRole.COMPLETION, EMPTY_TURN_COMPLETION, occurred_at=at)
        emitted = True
    next_turn = next_pi_assistant_in_turn(
        message,
        is_retried=is_retried,
        emitted=emitted,
        last_role=hooks.sink.messages[-1].role if emitted else None,
        emptied_by_strip=emptied or stripped_empty,
        in_turn=in_turn,
    )
    return ignored, stripped, next_turn


__all__ = [
    "PI_RECALL_TOOL_NAME",
    "PiAdaptHooks",
    "adapt_pi_records",
    "collect_pi_retried_ids",
    "collect_stripped_pi_call_ids",
    "is_stripped_pi_tool_result",
    "next_pi_assistant_in_turn",
    "strip_pi_assistant_content",
]
