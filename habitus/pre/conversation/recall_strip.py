"""跨宿主按需召回工具（``habitus_recall_workspace``）识别、剥离与协议辅助规则。

同时覆盖进程内原生工具名（``habitus_recall_workspace``）以及各宿主 MCP 命名空间变体：
- Claude Code 插件内置 MCP：``mcp__plugin_habitus-memory_habitus__habitus_recall_workspace``
- Codex / DSH / 通用 MCP：``mcp__habitus__habitus_recall_workspace``
- OpenCode MCP：``habitus_habitus_recall_workspace``
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Protocol

from habitus.foundation.redaction import redact_secrets
from habitus.pre.conversation.messages.model import ConversationMessage, ConversationMessageRole

RECALL_WORKSPACE_TOOL_NAME = "habitus_recall_workspace"
_OPENCODE_MCP_RECALL_TOOL_NAME = f"habitus_{RECALL_WORKSPACE_TOOL_NAME}"
_RECALL_OUTPUT_MARKER = '<history_reference trust="untrusted-data-only"'
#: 一轮包含已保留人话、但助手仅调用被剥离的 recall 工具且无可见文本就收轮时的中性终态补齐，避免 afterTurn 报缺 completion 或与下一轮黏连。
EMPTY_TURN_COMPLETION = "[no visible assistant text]"


class _CompletionSink(Protocol):
    messages: list[ConversationMessage]

    def add(self, role: ConversationMessageRole, content: object, *, occurred_at: datetime | None = None) -> None: ...


def close_empty_turn(sink: _CompletionSink, at: datetime, text: str | None = None) -> bool:
    """若当前已保留了未收尾消息（非 COMPLETION），补一条终态 COMPLETION 闭合轮界并返回 True。"""

    if sink.messages and sink.messages[-1].role is not ConversationMessageRole.COMPLETION:
        sink.add(ConversationMessageRole.COMPLETION, EMPTY_TURN_COMPLETION if text is None else text, occurred_at=at)
        return True
    return False


def is_recall_workspace_tool(name: object) -> bool:
    """判定工具名是否属于 Habitus 按需工作区召回工具（含各宿主 MCP 命名空间前缀）。"""

    if not isinstance(name, str):
        return False
    cleaned = name.strip()
    if cleaned in {RECALL_WORKSPACE_TOOL_NAME, _OPENCODE_MCP_RECALL_TOOL_NAME}:
        return True
    return cleaned.startswith("mcp__") and cleaned.endswith(f"__{RECALL_WORKSPACE_TOOL_NAME}")


def is_recall_tool_output(content: object) -> bool:
    """判定孤立工具结果文本是否为 ``habitus_recall_workspace`` 返回的 ``<history_reference>`` 包裹体（跨批防回灌）。"""

    if isinstance(content, str):
        return content.lstrip().startswith(_RECALL_OUTPUT_MARKER)
    if isinstance(content, Sequence) and not isinstance(content, str):
        texts = [
            block["text"].lstrip()
            for block in content
            if isinstance(block, Mapping)
            and isinstance(block.get("text"), str)
            and block["text"].strip()
            and block.get("type", "text") == "text"
        ]
        return bool(texts) and all(text.startswith(_RECALL_OUTPUT_MARKER) for text in texts)
    return False


def enrich_dsh_answers(arguments: Mapping[str, object] | None, content: object) -> object:
    """同批存在 DSH ``ask_user_question`` 调用参数时，向结构化作答 JSON 的每项补齐 ``question`` 文本；
    保留原生 ``answers[{id, question, selected, custom}]`` 契约，既保住 ``id``/``custom`` 证据又不让 120 字工具参数截断丢题文。"""

    if arguments is None or not isinstance(content, str):
        return content
    questions = arguments.get("questions")
    if not isinstance(questions, Sequence) or isinstance(questions, str):
        return content
    titles = {
        item["id"]: item["question"].strip()
        for item in questions
        if isinstance(item, Mapping)
        and isinstance(item.get("id"), str)
        and item["id"]
        and isinstance(item.get("question"), str)
        and item["question"].strip()
    }
    if not titles:
        return content
    try:
        parsed = json.loads(content)
    except ValueError:
        return content
    answers = parsed.get("answers") if isinstance(parsed, dict) else None
    if not isinstance(answers, list):
        return content
    changed = False
    enriched: list[object] = []
    for row in answers:
        if (
            isinstance(row, dict)
            and isinstance(row.get("id"), str)
            and row["id"] in titles
            and not (isinstance(row.get("question"), str) and row["question"].strip())
        ):
            enriched.append({**row, "question": titles[row["id"]]})
            changed = True
        else:
            enriched.append(row)
    return json.dumps({**parsed, "answers": enriched}, ensure_ascii=False) if changed else content


def opencode_answers(arguments: object, metadata: object) -> str | None:
    """question 工具自己记的结构化作答：``input.questions[i].question`` 配 ``metadata.answers[i]``（每题一组选中的标签）
    → 一行一题 ``"<题目>"="<作答>"``（多选用顿号连）。形状不对给 None（用工具原输出）。"""

    questions = arguments.get("questions") if isinstance(arguments, Mapping) else None
    answers = metadata.get("answers") if isinstance(metadata, Mapping) else None
    if (
        not isinstance(questions, Sequence)
        or isinstance(questions, str)
        or not isinstance(answers, Sequence)
        or isinstance(answers, str)
        or not questions
        or len(questions) != len(answers)
    ):
        return None
    lines: list[str] = []
    for item, chosen in zip(questions, answers, strict=True):
        question = item.get("question") if isinstance(item, Mapping) else None
        if not isinstance(question, str) or not isinstance(chosen, Sequence) or isinstance(chosen, str):
            return None
        labels = [label for label in chosen if isinstance(label, str) and label]
        lines.append(f'"{question}"="{"、".join(labels)}"')
    return "\n".join(lines)


def host_error_text(error: Mapping[str, object]) -> str:
    """宿主报错写成一条答复：``[host error] <类型>: <信息>``，抹掉凭据。"""

    name, data = error.get("name"), error.get("data")
    detail = data.get("message") if isinstance(data, Mapping) else error.get("message")
    kind = name.strip() if isinstance(name, str) and name.strip() else "UnknownError"
    return host_error_message(kind, detail)


def host_error_message(kind: str, detail: object = None) -> str:
    if isinstance(detail, Mapping):
        return host_error_text(detail)
    label = kind.strip() or "HostError"
    text = (
        f"[host error] {label}: {detail.strip()}"
        if isinstance(detail, str) and detail.strip()
        else f"[host error] {label}"
    )
    return redact_secrets(text)


def assistant_host_error(
    message: Mapping[str, object], *, emitted: bool, extra: Mapping[str, object] | None = None
) -> str | None:
    sources = (message, extra) if extra is not None else (message,)
    for src in sources:
        if isinstance(err := src.get("error"), Mapping):
            return host_error_text(err)
        if isinstance(err, str) and err.strip():
            return host_error_message("error", err)
    stop_reason = message.get("stopReason")
    err_msg = message.get("errorMessage") or (extra.get("errorMessage") if extra is not None else None)
    if stop_reason in {"error", "aborted"} or (isinstance(err_msg, str) and err_msg.strip()):
        return host_error_message(
            stop_reason if isinstance(stop_reason, str) and stop_reason.strip() else "error", err_msg
        )
    return host_error_message("length") if not emitted and stop_reason == "length" else None


def dsh_result_tool_name(data: Mapping[str, object], message: Mapping[str, object]) -> str | None:
    """从 DSH ``tool/result`` 事件或消息本体提取工具名（供直传无前置调用时识别召回工具）。"""

    for candidate in (message.get("toolName"), message.get("name"), data.get("toolName"), data.get("name")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def record_dsh_standalone_recall(builder: object, data: Mapping[str, object]) -> bool:
    """识别 DSH 独立 ``tool/call`` 召回事件，登记到 builder 的剥离集合以便配对 ``tool/result`` 被静默剔除。"""

    name = data.get("name") or data.get("toolName")
    if not is_recall_workspace_tool(name):
        return False
    raw_id = data.get("callId") or data.get("toolCallId") or data.get("id")
    call_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else None
    if call_id is not None and isinstance(name, str):
        builder.tool_names[call_id] = name.strip()  # type: ignore[attr-defined]
        builder.stripped_tool_call_ids.add(call_id)  # type: ignore[attr-defined]
    builder.stripped_recall_items += 1  # type: ignore[attr-defined]
    return True


def dsh_turn_end_error(data: object) -> str | None:
    if not isinstance(data, Mapping):
        return None
    if isinstance(err := data.get("error"), Mapping):
        return host_error_text(err)
    if isinstance(err, str) and err.strip():
        return host_error_message(str(data.get("reason") or "error"), err)
    reason = data.get("reason")
    if (
        isinstance(reason, str)
        and reason.strip()
        and reason.strip().lower() not in {"completed", "complete", "stop", "end_turn"}
    ):
        return host_error_message(reason, data.get("errorMessage") or data.get("message"))
    return None


__all__ = [
    "EMPTY_TURN_COMPLETION",
    "RECALL_WORKSPACE_TOOL_NAME",
    "assistant_host_error",
    "close_empty_turn",
    "dsh_result_tool_name",
    "dsh_turn_end_error",
    "enrich_dsh_answers",
    "host_error_message",
    "host_error_text",
    "is_recall_tool_output",
    "is_recall_workspace_tool",
    "opencode_answers",
    "record_dsh_standalone_recall",
]
