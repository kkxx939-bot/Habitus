"""把主流 Agent/模型协议转换为 Habitus 的严格 Conversation 事实。"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from habitus.foundation.integrity import canonical_digest
from habitus.foundation.redaction import redact_secrets
from habitus.foundation.timestamps import TimestampError, TimestampZoneError, utc_timestamp
from habitus.pre.conversation.media import describe_media_only
from habitus.pre.conversation.messages import (
    ConversationBatch,
    ConversationMessage,
    ConversationMessageRole,
    ConversationToolResultContentMode,
    ConversationToolResultStatus,
)
from habitus.pre.conversation.questions import QuestionTool


class ConversationProtocolError(ValueError):
    """外部协议无法无损转换为 Conversation 角色事实。"""


@dataclass(frozen=True)
class ConversationAdapterContext:
    """协议本身没有稳定序号和时间时由应用边界补充的可信上下文。"""

    conversation_id: str
    start_sequence: int
    occurred_at: datetime

    def __post_init__(self) -> None:
        if not self.conversation_id.strip():
            raise ValueError("conversation_id must be non-empty text")
        if self.start_sequence < 0:
            raise ValueError("start_sequence must be a non-negative integer")
        if self.occurred_at.tzinfo is None:
            raise ValueError("occurred_at must be timezone-aware")
        object.__setattr__(self, "occurred_at", self.occurred_at.astimezone(UTC))


@dataclass(frozen=True)
class ConversationAdaptation:
    """转换后的批次及协议层明确忽略的系统元数据数量。"""

    batch: ConversationBatch
    after_turn: bool
    ignored_items: int = 0


class ConversationProtocolAdapter(Protocol):
    """``protocol`` 是协议名。来自某个 agent 宿主的协议另声明 ``host``（宿主名，与插件取提醒时报的一致）与 ``question_tools``
    （它那个宿主的提问工具）；通用 SDK 协议两样都不声明。"""

    protocol: str

    def adapt(self, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation: ...


class ConversationAdapterRegistry:
    """按协议名注册适配器，不按模型或供应商枚举。"""

    def __init__(self) -> None:
        self._adapters: dict[str, ConversationProtocolAdapter] = {}

    def register(self, adapter: ConversationProtocolAdapter) -> None:
        protocol = _clean_text(getattr(adapter, "protocol", None), "protocol").lower()
        if protocol in self._adapters:
            raise ValueError(f"conversation protocol is already registered: {protocol}")
        if not callable(getattr(adapter, "adapt", None)):
            raise TypeError("conversation adapter must implement adapt")
        self._adapters[protocol] = adapter

    def adapt(self, protocol: str, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation:
        normalized = _clean_text(protocol, "protocol").lower()
        adapter = self._adapters.get(normalized)
        if adapter is None:
            raise ConversationProtocolError(f"unsupported conversation protocol: {normalized}")
        return adapter.adapt(payload, context)

    def protocols(self) -> tuple[str, ...]:
        return tuple(sorted(self._adapters))

    def host(self, protocol: str) -> str | None:
        """这个协议来自哪个 agent 宿主；通用协议或没注册的给 None。"""

        adapter = self._adapters.get(_clean_text(protocol, "protocol").lower())
        value = getattr(adapter, "host", None)
        return value if isinstance(value, str) and value else None

    def question_tools(self, protocol: str | None = None) -> tuple[QuestionTool, ...]:
        """一个协议（省略是全部已注册协议）的宿主用来问人的工具。"""

        if protocol is None:
            adapters = [self._adapters[name] for name in sorted(self._adapters)]
        else:
            adapter = self._adapters.get(_clean_text(protocol, "protocol").lower())
            adapters = [] if adapter is None else [adapter]
        found: list[QuestionTool] = []
        for adapter in adapters:
            for tool in getattr(adapter, "question_tools", ()):
                if not isinstance(tool, QuestionTool):
                    raise TypeError("conversation adapter question_tools must be QuestionTool values")
                if tool not in found:
                    found.append(tool)
        return tuple(found)

    @classmethod
    def with_builtins(cls) -> ConversationAdapterRegistry:
        registry = cls()
        for adapter_cls in (
            OpenAIChatCompletionsConversationAdapter,
            OpenAIResponsesConversationAdapter,
            AnthropicMessagesConversationAdapter,
            CodexRolloutConversationAdapter,
            ClaudeCodeConversationAdapter,
            OpenClawConversationAdapter,
            OpenCodeConversationAdapter,
            PiConversationAdapter,
            ZCodeConversationAdapter,
            DeepSeekHarnessConversationAdapter,
        ):
            registry.register(adapter_cls())
        return registry


class _Builder:
    def __init__(self, protocol: str, context: ConversationAdapterContext) -> None:
        self.protocol = protocol
        self.context = context
        self.messages: list[ConversationMessage] = []
        self.tool_names: dict[str, str] = {}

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
    ) -> None:
        sequence = self.context.start_sequence + len(self.messages)
        identity = canonical_digest({
            "protocol": self.protocol, "conversation_id": self.context.conversation_id, "sequence": sequence,
            "role": role.value, "content": _identity_content(role, content),
            "tool_call_id": tool_call_id, "tool_name": tool_name,
        })[:32]  # fmt: skip
        # 先后以转写顺序为准：早于上一条的夹到上一条，不按时刻重排。
        at = self.context.occurred_at if occurred_at is None else occurred_at
        if self.messages and at < self.messages[-1].occurred_at:
            at = self.messages[-1].occurred_at
        mode = ConversationToolResultContentMode.INLINE if role is ConversationMessageRole.TOOL_RESULT else None
        self.messages.append(
            ConversationMessage(
                message_id=f"{self.protocol}-{identity}",
                sequence=sequence,
                role=role,
                occurred_at=at,
                content=content,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tool_status=tool_status,
                content_mode=mode,
                mid_turn=mid_turn,
            )  # fmt: skip
        )
        if role is ConversationMessageRole.TOOL_CALL:
            assert tool_call_id is not None and tool_name is not None
            self.tool_names[tool_call_id] = tool_name

    def finish(self, *, after_turn: bool | None = None, ignored_items: int) -> ConversationAdaptation:
        if not self.messages:
            raise ConversationProtocolError("conversation payload contains no persistable messages")
        completed = self.messages[-1].role is ConversationMessageRole.COMPLETION if after_turn is None else after_turn
        return ConversationAdaptation(
            ConversationBatch(self.context.conversation_id, tuple(self.messages)),
            after_turn=completed,
            ignored_items=ignored_items,
        )


class OpenAIChatCompletionsConversationAdapter:
    protocol = "openai_chat_completions"

    def adapt(self, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation:
        builder, ignored, last_role = _Builder(self.protocol, context), 0, ""
        for index, raw in enumerate(_message_sequence(payload)):
            item = _mapping(raw, f"messages[{index}]")
            role = _clean_text(item.get("role"), "message role").lower()
            last_role = role
            if role in {"system", "developer"}:
                ignored += 1
                continue
            if role in {"user", "assistant"}:
                content = _text_content(item.get("content"))
                if content:
                    msg_role = ConversationMessageRole.PROMPT if role == "user" else ConversationMessageRole.COMPLETION
                    builder.add(msg_role, content)
                tool_calls = item.get("tool_calls", ())
                if tool_calls is not None:
                    for raw_call in _sequence(tool_calls, "tool_calls"):
                        call = _mapping(raw_call, "tool_call")
                        function = _mapping(call.get("function"), "tool_call.function")
                        builder.add(
                            ConversationMessageRole.TOOL_CALL,
                            _tool_arguments(function.get("arguments")),
                            tool_call_id=_clean_text(call.get("id"), "tool_call.id"),
                            tool_name=_clean_text(function.get("name"), "tool_call.function.name"),
                        )
                continue
            if role == "tool":
                call_id = _clean_text(item.get("tool_call_id"), "tool_result.tool_call_id")
                result_name = builder.tool_names.get(call_id)
                if result_name is None:
                    raise ConversationProtocolError("tool result has no matching tool_call name in payload")
                builder.add(
                    ConversationMessageRole.TOOL_RESULT,
                    _tool_result_content(item.get("content")),
                    tool_call_id=call_id,
                    tool_name=result_name,
                    tool_status=_tool_result_status(item.get("status")),
                )
                continue
            raise ConversationProtocolError(f"unsupported Chat Completions role: {role}")
        pending = bool(builder.messages and builder.messages[-1].role is ConversationMessageRole.TOOL_CALL)
        return builder.finish(after_turn=last_role == "assistant" and not pending, ignored_items=ignored)


class OpenAIResponsesConversationAdapter:
    protocol = "openai_responses"

    def adapt(self, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation:
        root = _mapping(payload, "Responses payload")
        items = (
            _sequence(root["items"], "Responses items")
            if "items" in root
            else (
                *_sequence(root.get("input", ()), "Responses input"),
                *_sequence(root.get("output", ()), "Responses output"),
            )
        )
        builder, ignored = _Builder(self.protocol, context), 0
        for index, raw in enumerate(items):
            item = _mapping(raw, f"items[{index}]")
            item_type = _clean_text(item.get("type", "message"), "Responses item type")
            if item_type == "message":
                role = _clean_text(item.get("role"), "Responses message role").lower()
                if role in {"system", "developer"}:
                    ignored += 1
                    continue
                if role not in {"user", "assistant"}:
                    raise ConversationProtocolError(f"unsupported Responses message role: {role}")
                if content := _text_content(item.get("content")):
                    msg_role = ConversationMessageRole.PROMPT if role == "user" else ConversationMessageRole.COMPLETION
                    builder.add(msg_role, content)
            elif item_type == "function_call":
                builder.add(
                    ConversationMessageRole.TOOL_CALL,
                    _tool_arguments(item.get("arguments")),
                    tool_call_id=_clean_text(item.get("call_id", item.get("id")), "function_call.call_id"),
                    tool_name=_clean_text(item.get("name"), "function_call.name"),
                )
            elif item_type == "function_call_output":
                call_id = _clean_text(item.get("call_id"), "function_call_output.call_id")
                result_name = builder.tool_names.get(call_id)
                if result_name is None:
                    raise ConversationProtocolError("function_call_output has no matching function_call")
                builder.add(
                    ConversationMessageRole.TOOL_RESULT,
                    _tool_result_content(item.get("output")),
                    tool_call_id=call_id,
                    tool_name=result_name,
                    tool_status=_tool_result_status(item.get("status")),
                )
            else:
                ignored += 1
        return builder.finish(ignored_items=ignored)


class AnthropicMessagesConversationAdapter:
    protocol = "anthropic_messages"

    def adapt(self, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation:
        builder, ignored = _Builder(self.protocol, context), 0
        for message_index, raw in enumerate(_message_sequence(payload)):
            item = _mapping(raw, f"messages[{message_index}]")
            role = _clean_text(item.get("role"), "Anthropic message role").lower()
            if role not in {"user", "assistant"}:
                raise ConversationProtocolError(f"unsupported Anthropic message role: {role}")
            ignored += _add_anthropic_content(
                builder, role=role, content=item.get("content"), occurred_at=context.occurred_at
            )
        return builder.finish(ignored_items=ignored)


class CodexRolloutConversationAdapter:
    """适配 Codex rollout JSONL 解码后的记录序列。"""

    protocol = "codex_rollout"
    host = "codex"
    # CLI 的同步提问；Desktop 的异步提问作答以一条 <send_user_message_question_reply> 用户消息晚来
    question_tools = (
        QuestionTool("codex", "request_user_input", "question"),
        QuestionTool("codex", "request_user_input_async", "title", replies_later=True),
    )
    # Codex 以 role=user 写进转写、但不是人说的话的上下文消息：会话开头和中途都会写，当成人话会自成一轮、没有回复，
    # 整批转写被保留规则拒收。与 developer 消息一样不收。前三个是 Codex 写的上下文消息
    # （``<external_codex`` 按前缀收整族）；其余是 Codex 的其他合成消息（技能、内置浏览器、被打断的轮、他在终端里跑的命令）。会话 lane 没有自己的前缀表，靠这里去掉。
    # Desktop 的作答 ``<send_user_message_question_reply>`` 与后台任务叫醒的 ``<subagent_notification>`` 不在此列。
    host_context_prefixes = (
        "<environment_context",
        "<external_codex",
        "<recommended_plugins",
        "<user_instructions",
        "<skill>",
        "<in-app-browser",
        "<turn_aborted",
        "<user_shell_command",
    )

    @classmethod
    def is_host_context(cls, content: str) -> bool:
        stripped = content.lstrip()
        return stripped.startswith(cls.host_context_prefixes) or bool(_CODEX_AGENTS_MD_CONTEXT.match(stripped))

    def adapt(self, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation:
        builder = _Builder(self.protocol, context)
        ignored = 0
        # Codex 自己分轮（每轮以 task_started 开始）：一轮里第一句人话之后再来的人话是插在这一轮中间的。
        # 第一个 task_started 之前的人话属于更早一批未完的那一轮——同样标 mid_turn。
        human_in_turn = True
        for index, raw in enumerate(_records(payload, "Codex rollout records")):
            record = _mapping(raw, f"records[{index}]")
            record_type = record.get("type")
            if record_type not in {"response_item", "event_msg"}:
                ignored += 1
                continue
            item = _mapping(record.get("payload"), "Codex response_item payload")
            item_type = _clean_text(item.get("type"), "Codex response_item type")
            occurred_at = _timestamp(record.get("timestamp"), context.occurred_at)
            if record_type == "event_msg":
                if item_type in {"task_started", "turn_aborted"}:
                    human_in_turn = False
                if item_type != "sub_agent_activity":
                    ignored += 1
                    continue
                _add_codex_sub_agent_activity(builder, item, occurred_at)
                continue
            if item_type == "message":
                role = _clean_text(item.get("role"), "Codex message role").lower()
                if role in {"system", "developer"}:
                    ignored += 1
                    continue
                if role not in {"user", "assistant"}:
                    raise ConversationProtocolError(f"unsupported Codex message role: {role}")
                content = _text_content(item.get("content"))
                if role == "user" and content.lstrip().startswith("<turn_aborted"):
                    human_in_turn = False
                    ignored += 1
                    continue
                if not content or (role == "user" and self.is_host_context(content)):
                    ignored += 1
                    continue
                builder.add(
                    ConversationMessageRole.PROMPT if role == "user" else ConversationMessageRole.COMPLETION,
                    content,
                    occurred_at=occurred_at,
                    mid_turn=role == "user" and human_in_turn,
                )
                human_in_turn = human_in_turn or role == "user"
            elif item_type == "agent_message":
                if not (content := _text_content(item.get("content"))):
                    ignored += 1
                    continue
                author, recipient = str(item.get("author") or "subagent"), str(item.get("recipient") or "main")
                builder.add(
                    ConversationMessageRole.COMPLETION,
                    f"[agent-message {author} -> {recipient}]\n{content}",
                    occurred_at=occurred_at,
                )
            elif item_type == "sub_agent_activity":
                _add_codex_sub_agent_activity(builder, item, occurred_at)
            elif item_type in {"function_call", "custom_tool_call", "tool_search_call"}:
                call_id = _clean_text(item.get("call_id", item.get("id")), "Codex function_call.call_id")
                name = (
                    "tool_search"
                    if item_type == "tool_search_call"
                    else _clean_text(item.get("name"), "Codex function_call.name")
                )
                builder.add(
                    ConversationMessageRole.TOOL_CALL,
                    _tool_arguments(item.get("arguments", item.get("input", {}))),
                    tool_call_id=call_id,
                    tool_name=name,
                    occurred_at=occurred_at,
                )
            elif item_type in {"function_call_output", "custom_tool_call_output", "tool_search_output"}:
                call_id = _clean_text(item.get("call_id", item.get("id")), "Codex function_call_output.call_id")
                result_name = builder.tool_names.get(call_id)
                if result_name is None:
                    raise ConversationProtocolError("Codex function_call_output has no matching function_call")
                out = (
                    {"tools": item.get("tools", [])}
                    if item_type == "tool_search_output"
                    else item.get("output", item.get("result"))
                )
                builder.add(
                    ConversationMessageRole.TOOL_RESULT,
                    _tool_result_content(out),
                    tool_call_id=call_id,
                    tool_name=result_name,
                    tool_status=_tool_result_status(item.get("status")),
                    occurred_at=occurred_at,
                )
            else:
                ignored += 1
        return builder.finish(ignored_items=ignored)


class ClaudeCodeConversationAdapter:
    """适配 Claude Code 项目会话 JSONL 解码后的记录序列。

    用户记录里的文字是不是他说的话，按宿主自带的标记判（``_claude_code_user_text``）：``origin.kind`` 为 human 的是他说的；
    别的 ``origin``（后台任务回来的 ``task-notification``）是叫醒助手的通知，照样收成一条，会话 lane 按叫醒认；压缩摘要
    （``isCompactSummary``）不收；没有 ``origin`` 的只收 ``claude -p`` 的输入（``turnOrigin`` 为 sdk）和 ``!`` 模式他敲的命令
    （``<bash-input>``），``/model`` 等斜杠命令的两条记录、``[Request interrupted``、命令输出都是宿主写的，不收。
    助手还没给出答复（上一条收下的不是答复）时来的文字插在宿主的这一轮中间，标 ``mid_turn``（裁定 69）。
    """

    protocol = "claude_code"
    host = "claude-code"
    question_tools = (QuestionTool("claude-code", "AskUserQuestion", "question"),)

    def adapt(self, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation:
        builder = _Builder(self.protocol, context)
        ignored = 0
        # 仅在助手已进入工具执行（tool_use / tool_result）且尚未给出非 tool_use 答复时标 mid_turn，
        # 避免把 `!` 本地命令（<bash-input>）或助手未动手就被打断的旧首句粘到新轮上。
        assistant_active = False
        for index, raw in enumerate(_records(payload, "Claude Code records")):
            record = _mapping(raw, f"records[{index}]")
            if (
                record.get("type") not in {"user", "assistant"}
                or record.get("isSidechain") is True
                or record.get("isMeta") is True
            ):
                ignored += 1
                continue
            message = _mapping(record.get("message"), "Claude Code message")
            role = _clean_text(message.get("role"), "Claude Code message role").lower()
            if role not in {"user", "assistant"}:
                raise ConversationProtocolError(f"unsupported Claude Code message role: {role}")
            content = message.get("content")
            before = len(builder.messages)
            ignored += _add_anthropic_content(
                builder,
                role=role,
                content=content,
                occurred_at=_timestamp(record.get("timestamp"), context.occurred_at),
                user_text=role == "assistant" or _claude_code_user_text(record, content),
                mid_turn=assistant_active,
            )
            if len(builder.messages) > before:
                last_role = builder.messages[-1].role
                if last_role in {ConversationMessageRole.TOOL_CALL, ConversationMessageRole.TOOL_RESULT}:
                    assistant_active = True
                elif last_role is ConversationMessageRole.COMPLETION:
                    assistant_active = message.get("stop_reason") == "tool_use"
        return builder.finish(ignored_items=ignored)


def _claude_code_user_text(record: Mapping[str, object], content: object) -> bool:
    """这条 Claude Code 用户记录里的文字收不收（见 ``ClaudeCodeConversationAdapter``）。"""

    if record.get("isCompactSummary") is True:
        return False
    origin = record.get("origin")
    if isinstance(origin, Mapping):
        return isinstance(origin.get("kind"), str)
    if record.get("turnOrigin") == "sdk":
        return True
    if isinstance(content, str):
        texts: tuple[object, ...] = (content,)
    elif isinstance(content, Sequence):
        texts = tuple(
            block.get("text") for block in content if isinstance(block, Mapping) and block.get("type") == "text"
        )
    else:
        texts = ()
    return bool(texts) and isinstance(texts[0], str) and texts[0].lstrip().startswith("<bash-input>")


class OpenClawConversationAdapter:
    """适配 OpenClaw Agent session JSONL 解码后的记录序列。"""

    protocol = "openclaw"

    def adapt(self, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation:
        builder = _Builder(self.protocol, context)
        ignored = 0
        for index, raw in enumerate(_records(payload, "OpenClaw records")):
            record = _mapping(raw, f"records[{index}]")
            if record.get("type") != "message":
                ignored += 1
                continue
            message = _mapping(record.get("message"), "OpenClaw message")
            role = _clean_text(message.get("role"), "OpenClaw message role").lower()
            if role not in {"user", "assistant"}:
                ignored += 1
                continue
            ignored += _add_anthropic_content(
                builder,
                role=role,
                content=message.get("content"),
                occurred_at=_timestamp(record.get("timestamp", message.get("timestamp")), context.occurred_at),
            )
        return builder.finish(ignored_items=ignored)


class PiConversationAdapter:
    """适配 pi 会话 JSONL（只收 message 记录；``custom``、思考、会话头、压缩不收；未重试的报错以 ``[host error]`` 封口）。"""

    protocol = "pi"
    host = "pi"
    question_tools = (QuestionTool("pi", "ask_user", "question"),)

    def adapt(self, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation:
        builder, ignored, in_turn = _Builder(self.protocol, context), 0, False
        records = tuple(_mapping(raw, f"records[{idx}]") for idx, raw in enumerate(_records(payload, "pi records")))
        retried = {
            r["targetId"]
            for r in records
            if r.get("type") == "context_edit" and r.get("replacement") is None and isinstance(r.get("targetId"), str)
        }
        for record in records:
            if record.get("type") != "message":
                ignored += 1
                continue
            message = _mapping(record.get("message"), "pi message")
            role = message.get("role")
            at = _epoch_ms(message.get("timestamp"), _timestamp(record.get("timestamp"), context.occurred_at))
            if role == "user":
                before = len(builder.messages)
                ignored += _add_pi_text(
                    builder, ConversationMessageRole.PROMPT, message.get("content"), at, mid_turn=in_turn
                )
                in_turn = in_turn or len(builder.messages) > before
            elif role == "assistant":
                before = len(builder.messages)
                ignored += _add_block_assistant(builder, message.get("content"), at, tool_type="toolCall", label="pi")
                is_retried = isinstance(record.get("id"), str) and record["id"] in retried
                if not is_retried and (err := _assistant_host_error(message, emitted=len(builder.messages) > before)):
                    builder.add(ConversationMessageRole.COMPLETION, err, occurred_at=at)
                if message.get("stopReason") in {"toolUse", "pending"} or is_retried:
                    in_turn = True
                elif len(builder.messages) > before:
                    in_turn = builder.messages[-1].role is not ConversationMessageRole.COMPLETION
            elif role == "toolResult":
                builder.add(
                    ConversationMessageRole.TOOL_RESULT,
                    _blocks_tool_result(message.get("content"), "pi message content"),
                    tool_call_id=_clean_text(message.get("toolCallId"), "pi toolResult toolCallId"),
                    tool_name=_clean_text(message.get("toolName"), "pi toolResult toolName"),
                    tool_status=_tool_result_status_from_error_flag(message.get("isError") is True),
                    occurred_at=at,
                )
                in_turn = True
            else:
                ignored += 1
        return builder.finish(ignored_items=ignored)


def _add_codex_sub_agent_activity(builder: _Builder, item: Mapping[str, object], occurred_at: datetime) -> None:
    activity = {k: item[k] for k in ("agent_thread_id", "agent_path", "kind", "occurred_at_ms") if k in item}
    builder.add(
        ConversationMessageRole.COMPLETION,
        "[sub-agent-activity]\n" + json.dumps(activity, ensure_ascii=False, sort_keys=True),
        occurred_at=occurred_at,
    )


def _blocks_text(content: object, label: str) -> str:
    if isinstance(content, str):
        return content.strip()
    return "\n".join(
        block["text"]
        for block in _sequence(content if content is not None else (), label)
        if isinstance(block, Mapping)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
        and block["text"].strip()
    ).strip()


def _blocks_tool_result(content: object, label: str) -> object:
    if content is None:
        return ""
    if text := _blocks_text(content, label):
        return text
    return content if describe_media_only(content) is not None else ""


def _add_pi_text(
    builder: _Builder, role: ConversationMessageRole, content: object, at: datetime, *, mid_turn: bool = False
) -> int:
    if not (text := _blocks_text(content, "pi message content")):
        return 1
    builder.add(role, text, occurred_at=at, mid_turn=mid_turn and role is ConversationMessageRole.PROMPT)
    return 0


def _add_block_assistant(
    builder: _Builder,
    content: object,
    at: datetime,
    *,
    tool_type: str,
    label: str,
    asked: dict[str, Mapping[str, object]] | None = None,
) -> int:
    if isinstance(content, str):
        return _add_pi_text(builder, ConversationMessageRole.COMPLETION, content, at)
    ignored = 0
    for raw in _sequence(content if content is not None else (), f"{label} assistant content"):
        block = _mapping(raw, f"{label} assistant content block")
        kind, text = block.get("type"), block.get("text")
        if kind == "text" and isinstance(text, str) and text.strip():
            builder.add(ConversationMessageRole.COMPLETION, text.strip(), occurred_at=at)
        elif kind == tool_type:
            call_id = _clean_text(block.get("id"), f"{label} {tool_type} id")
            arguments = _tool_arguments(block.get("arguments") or {})
            if asked is not None and isinstance(arguments, Mapping):
                asked[call_id] = arguments
            builder.add(
                ConversationMessageRole.TOOL_CALL,
                arguments,
                tool_call_id=call_id,
                tool_name=_clean_text(block.get("name"), f"{label} {tool_type} name"),
                occurred_at=at,
            )
        else:
            ignored += 1
    return ignored


class OpenCodeConversationAdapter:
    """适配 OpenCode 会话镜像（``{info, parts}``；过滤合成/压缩摘要，报错 ``info.error`` 写成 ``[host error]`` 封口）。"""

    protocol = "opencode"
    host = "opencode"
    question_tools = (QuestionTool("opencode", "question", "question"),)

    def adapt(self, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation:
        builder, ignored, in_turn = _Builder(self.protocol, context), 0, False
        for index, raw in enumerate(_records(payload, "OpenCode records")):
            record = _mapping(raw, f"records[{index}]")
            info = _mapping(record.get("info"), "OpenCode message info")
            role = _clean_text(info.get("role"), "OpenCode message role").lower()
            if role not in {"user", "assistant"} or info.get("summary") is True or info.get("mode") == "compaction":
                ignored += 1
                continue
            time = info.get("time")
            created = _epoch_ms(time.get("created") if isinstance(time, Mapping) else None, context.occurred_at)
            parts = tuple(_mapping(p, "OpenCode part") for p in _sequence(record.get("parts", ()), "OpenCode parts"))
            before = len(builder.messages)
            for part in _merged_spoken_parts(parts) if role == "user" else parts:
                ignored += _add_opencode_part(builder, role, part, created, mid_turn=in_turn)
            has_error = role == "assistant" and isinstance(info.get("error"), Mapping)
            if has_error:
                error = _mapping(info.get("error"), "OpenCode error")
                ended = _epoch_ms(time.get("completed") if isinstance(time, Mapping) else None, created)
                builder.add(ConversationMessageRole.COMPLETION, _host_error_text(error), occurred_at=ended)
            if role == "user":
                in_turn = in_turn or len(builder.messages) > before
            elif has_error:
                in_turn = False
            elif info.get("finish") == "tool-calls":
                in_turn = True
            elif len(builder.messages) > before:
                in_turn = builder.messages[-1].role is not ConversationMessageRole.COMPLETION
        return builder.finish(ignored_items=ignored)


class DeepSeekHarnessConversationAdapter:
    """适配 DeepSeek Harness 日志事件（按 ``turn/start``..``turn/end`` 判定 ``mid_turn`` 与异常 ``[host error]`` 封口）。"""

    protocol = "dsh"
    host = "dsh"
    question_tools = (QuestionTool("dsh", "ask_user_question", "question"),)
    _SPOKEN = frozenset({"user", "user-question-reply"})

    def adapt(self, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation:
        builder, ignored = _Builder(self.protocol, context), 0
        asked: dict[str, Mapping[str, object]] = {}
        explicit_turn, in_turn = False, False
        for index, raw in enumerate(_records(payload, "DeepSeek Harness records")):
            event = _mapping(raw, f"records[{index}]")
            kind, data = event.get("type"), event.get("data")
            at = _epoch_ms(event.get("time"), context.occurred_at)
            if kind == "turn/start":
                explicit_turn, in_turn, ignored = True, False, ignored + 1
            elif kind == "turn/end":
                err = _dsh_turn_end_error(data)
                if (
                    err is not None
                    and builder.messages
                    and builder.messages[-1].role is not ConversationMessageRole.COMPLETION
                ):
                    builder.add(ConversationMessageRole.COMPLETION, err, occurred_at=at)
                else:
                    ignored += 1
                explicit_turn, in_turn = False, False
            elif kind == "user/message" and isinstance(data, Mapping):
                source = data.get("source")
                spoken = isinstance(source, Mapping) and source.get("kind") in self._SPOKEN
                text = _blocks_text(data.get("content"), "DeepSeek Harness content") if spoken else ""
                if text:
                    open_msg = (
                        bool(builder.messages) and builder.messages[-1].role is not ConversationMessageRole.COMPLETION
                    )
                    builder.add(
                        ConversationMessageRole.PROMPT,
                        text,
                        occurred_at=at,
                        mid_turn=in_turn if explicit_turn else open_msg,
                    )
                    in_turn = True
                else:
                    ignored += 1
            elif kind == "assistant/message" and isinstance(data, Mapping):
                before = len(builder.messages)
                message = _mapping(data.get("message"), "DeepSeek Harness assistant message")
                ignored += _add_block_assistant(
                    builder, message.get("content"), at, tool_type="tool-call", label="DeepSeek Harness", asked=asked
                )
                if (
                    err := _assistant_host_error(message, emitted=len(builder.messages) > before, extra=data)
                ) is not None:
                    builder.add(ConversationMessageRole.COMPLETION, err, occurred_at=at)
                if len(builder.messages) > before:
                    if builder.messages[-1].role is ConversationMessageRole.TOOL_CALL:
                        in_turn = True
                    elif not explicit_turn and builder.messages[-1].role is ConversationMessageRole.COMPLETION:
                        in_turn = False
            elif kind == "tool/result" and isinstance(data, Mapping):
                _add_dsh_tool_result(builder, data, at, asked)
                in_turn = True
            else:
                ignored += 1
        return builder.finish(ignored_items=ignored)


def _add_dsh_tool_result(
    builder: _Builder, data: Mapping[str, object], at: datetime, asked: Mapping[str, Mapping[str, object]]
) -> None:
    message = _mapping(data.get("message"), "DeepSeek Harness tool result")
    call_id = _clean_text(message.get("toolCallId"), "DeepSeek Harness toolCallId")
    raw_content = message.get("content")
    text = _blocks_text(raw_content, "DeepSeek Harness content")
    answers = _dsh_answers(asked.get(call_id), text) if text else None
    content = answers if answers is not None else _blocks_tool_result(raw_content, "DeepSeek Harness content")
    builder.add(
        ConversationMessageRole.TOOL_RESULT,
        content,
        tool_call_id=call_id,
        tool_name=builder.tool_names.get(call_id, "unknown"),
        tool_status=_tool_result_status_from_error_flag(message.get("isError") is True),
        occurred_at=at,
    )


def _dsh_answers(arguments: Mapping[str, object] | None, result: str) -> str | None:
    """``ask_user_question`` 的结构化作答 → 一行一题 ``"<题目>"="<作答>"``；不是它、或形状不对给 None（用原文）。"""

    questions = arguments.get("questions") if arguments is not None else None
    if not isinstance(questions, Sequence) or isinstance(questions, str):
        return None
    try:
        parsed = json.loads(result)
    except ValueError:
        return None
    answers = parsed.get("answers") if isinstance(parsed, Mapping) else None
    if not isinstance(answers, Sequence) or isinstance(answers, str):
        return None
    titles = {
        item.get("id"): item.get("question")
        for item in questions
        if isinstance(item, Mapping) and isinstance(item.get("question"), str)
    }
    lines: list[str] = []
    for answer in answers:
        if not isinstance(answer, Mapping) or answer.get("id") not in titles:
            return None
        selected = answer.get("selected")
        labels = (
            [label for label in selected if isinstance(label, str) and label] if isinstance(selected, Sequence) else []
        )
        custom = answer.get("custom")
        if isinstance(custom, str) and custom.strip():
            labels.append(custom.strip() if labels else f"自填：{custom.strip()}")
        lines.append(f'"{titles[answer.get("id")]}"="{"、".join(labels)}"')
    return "\n".join(lines) if lines else None


class ZCodeConversationAdapter(OpenCodeConversationAdapter):
    """适配 ZCode（zai-org/ZCode）：真会话在它的 SQLite 库里，一条消息 ``{info, parts}`` 与 OpenCode 同形，插件从库里镜像出来送来。
    与 OpenCode 的两处不同：提问工具是 ``AskUserQuestion``，作答直接写在结果文字里（``"<题目>"="<作答>"``，与 Claude Code 同形）；
    hook 注入的上下文 ZCode 前面加一行 ``<事件> hook additional context:``——插件剥掉回执块之后剩下的这行不是他说的话，不收。"""

    protocol = "zcode"
    host = "zcode"
    question_tools = (QuestionTool("zcode", "AskUserQuestion", "question"),)

    def adapt(self, payload: object, context: ConversationAdapterContext) -> ConversationAdaptation:
        records = [_without_hook_context(raw) for raw in _records(payload, "ZCode records")]
        return super().adapt({"records": records}, context)


_HOOK_CONTEXT_PREFIX = re.compile(r"^\s*(?:UserPromptSubmit|SessionStart|Stop) hook additional context:")


def _without_hook_context(raw: object) -> object:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("parts"), Sequence):
        return raw
    parts = [
        {**part, "synthetic": True}
        if isinstance(part, Mapping)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
        and _HOOK_CONTEXT_PREFIX.match(part["text"])
        else part
        for part in raw["parts"]
    ]
    return {**raw, "parts": parts}


def _add_opencode_part(
    builder: _Builder, role: str, part: Mapping[str, object], fallback: datetime, *, mid_turn: bool = False
) -> int:
    part_type = part.get("type")
    if part_type == "text":
        if not _kept_text_part(part):
            return 1
        span = part.get("time")
        at = _epoch_ms(span.get("end") or span.get("start") if isinstance(span, Mapping) else None, fallback)
        builder.add(
            ConversationMessageRole.PROMPT if role == "user" else ConversationMessageRole.COMPLETION,
            str(part["text"]).strip(),
            occurred_at=at,
            mid_turn=mid_turn and role == "user",
        )
        return 0
    if part_type != "tool" or role != "assistant":
        return 1
    state = _mapping(part.get("state"), "OpenCode tool state")
    status = state.get("status")
    if status not in {"completed", "error"}:
        return 1
    call_id = _clean_text(part.get("callID"), "OpenCode tool callID")
    name = _clean_text(part.get("tool"), "OpenCode tool name")
    span = state.get("time")
    started = _epoch_ms(span.get("start") if isinstance(span, Mapping) else None, fallback)
    ended = _epoch_ms(span.get("end") if isinstance(span, Mapping) else None, started)
    builder.add(
        ConversationMessageRole.TOOL_CALL,
        _tool_arguments(state.get("input") or {}),
        tool_call_id=call_id,
        tool_name=name,
        occurred_at=started,
    )
    answers = _opencode_answers(state.get("input"), state.get("metadata")) if name == "question" else None
    if status == "error":
        content: object = str(state.get("error") or "error")
    elif answers is not None:
        content = answers
    else:
        content = _tool_result_content(state.get("output"))
    builder.add(
        ConversationMessageRole.TOOL_RESULT,
        content,
        tool_call_id=call_id,
        tool_name=name,
        tool_status=ConversationToolResultStatus.ERROR if status == "error" else ConversationToolResultStatus.COMPLETED,
        occurred_at=ended,
    )
    return 0


def _kept_text_part(part: Mapping[str, object]) -> bool:
    """收下的文字段：不是合成、不是忽略、有字。"""

    text = part.get("text")
    return (
        part.get("type") == "text"
        and part.get("synthetic") is not True
        and part.get("ignored") is not True
        and isinstance(text, str)
        and bool(text.strip())
    )


def _merged_spoken_parts(parts: tuple[Mapping[str, object], ...]) -> tuple[Mapping[str, object], ...]:
    """一条人的消息里他说的几段文字用换行合成一段、放在第一段的位置（与把多块拼成一条的协议同口径）：拆成几句会各开
    一轮，整批被拒收。别的段原样。"""

    spoken = [index for index, part in enumerate(parts) if _kept_text_part(part)]
    if len(spoken) < 2:
        return parts
    text = "\n".join(str(parts[index]["text"]).strip() for index in spoken)
    first = spoken[0]
    return tuple(
        {**part, "text": text} if index == first else part
        for index, part in enumerate(parts)
        if index == first or index not in spoken
    )


_CODEX_AGENTS_MD_CONTEXT = re.compile(
    r"\A# AGENTS\.md instructions(?:[ \t]+for[ \t]+[^\n]+)?[ \t]*\r?\n"
    r"\s*<INSTRUCTIONS>(?:(?!</INSTRUCTIONS>).)*</INSTRUCTIONS>\s*\Z",
    re.DOTALL,
)


def _host_error_text(error: Mapping[str, object]) -> str:
    """宿主报错写成一条答复：``[host error] <类型>: <信息>``，抹掉凭据。"""

    name, data = error.get("name"), error.get("data")
    detail = data.get("message") if isinstance(data, Mapping) else error.get("message")
    kind = name.strip() if isinstance(name, str) and name.strip() else "UnknownError"
    return _host_error_message(kind, detail)


def _host_error_message(kind: str, detail: object = None) -> str:
    if isinstance(detail, Mapping):
        return _host_error_text(detail)
    label = kind.strip() or "HostError"
    text = (
        f"[host error] {label}: {detail.strip()}"
        if isinstance(detail, str) and detail.strip()
        else f"[host error] {label}"
    )
    return redact_secrets(text)


def _assistant_host_error(
    message: Mapping[str, object], *, emitted: bool, extra: Mapping[str, object] | None = None
) -> str | None:
    sources = (message, extra) if extra is not None else (message,)
    for src in sources:
        if isinstance(err := src.get("error"), Mapping):
            return _host_error_text(err)
        if isinstance(err, str) and err.strip():
            return _host_error_message("error", err)
    stop_reason = message.get("stopReason")
    err_msg = message.get("errorMessage") or (extra.get("errorMessage") if extra is not None else None)
    if stop_reason in {"error", "aborted"} or (isinstance(err_msg, str) and err_msg.strip()):
        return _host_error_message(
            stop_reason if isinstance(stop_reason, str) and stop_reason.strip() else "error", err_msg
        )
    return _host_error_message("length") if not emitted and stop_reason == "length" else None


def _dsh_turn_end_error(data: object) -> str | None:
    if not isinstance(data, Mapping):
        return None
    if isinstance(err := data.get("error"), Mapping):
        return _host_error_text(err)
    if isinstance(err, str) and err.strip():
        return _host_error_message(str(data.get("reason") or "error"), err)
    reason = data.get("reason")
    if (
        isinstance(reason, str)
        and reason.strip()
        and reason.strip().lower() not in {"completed", "complete", "stop", "end_turn"}
    ):
        return _host_error_message(reason, data.get("errorMessage") or data.get("message"))
    return None


def _opencode_answers(arguments: object, metadata: object) -> str | None:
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


def _epoch_ms(value: object, fallback: datetime) -> datetime:
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        return fallback
    try:
        return datetime.fromtimestamp(value / 1000, tz=UTC)
    except (OverflowError, OSError, ValueError) as error:
        raise ConversationProtocolError(f"OpenCode timestamp is out of range: {value}") from error


def _message_sequence(payload: object) -> tuple[object, ...]:
    if isinstance(payload, Mapping):
        payload = payload.get("messages")
    return _sequence(payload, "messages")


def _records(payload: object, label: str) -> tuple[object, ...]:
    if isinstance(payload, Mapping):
        payload = payload.get("records")
    return _sequence(payload, label)


def _timestamp(value: object, fallback: datetime) -> datetime:
    if value is None:
        return fallback
    if not isinstance(value, str):
        raise ConversationProtocolError("record timestamp must be ISO-8601 text")
    try:
        return utc_timestamp(value)
    except TimestampZoneError as exc:
        raise ConversationProtocolError("record timestamp must include timezone") from exc
    except TimestampError as exc:
        raise ConversationProtocolError("record timestamp must be ISO-8601 text") from exc


def _optional_text(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ConversationProtocolError(f"{label} must be text")
    return value.strip()


def _add_anthropic_content(
    builder: _Builder,
    *,
    role: str,
    content: object,
    occurred_at: datetime,
    user_text: bool = True,
    mid_turn: bool = False,
) -> int:
    """``user_text`` 为假时文字块不收；空白文字块（如剥离回执留下的 ``""`` / ``"\\n\\n"``）跳过。"""

    if isinstance(content, str):
        if not user_text or not (cleaned := content.strip()):
            return 1
        msg_role = ConversationMessageRole.PROMPT if role == "user" else ConversationMessageRole.COMPLETION
        builder.add(msg_role, cleaned, occurred_at=occurred_at, mid_turn=mid_turn and role == "user")
        return 0
    ignored = 0
    blocks = tuple(
        (_clean_text(block.get("type"), "message content block type"), block)
        for block in (_mapping(b, "message content block") for b in _sequence(content, "message content"))
    )
    spoken: str | None = None
    if role == "user" and user_text:
        texts = [_optional_text(b.get("text"), "message text") for t, b in blocks if t == "text"]
        ignored += sum(not item for item in texts)
        spoken = "\n".join(item for item in texts if item)
    for block_type, block in blocks:
        if block_type == "text" and not user_text:
            ignored += 1
        elif block_type == "text" and spoken is not None:
            if spoken:
                builder.add(ConversationMessageRole.PROMPT, spoken, occurred_at=occurred_at, mid_turn=mid_turn)
                spoken = ""
        elif block_type == "text":
            if text := _optional_text(block.get("text"), "message text"):
                builder.add(ConversationMessageRole.COMPLETION, text, occurred_at=occurred_at)
            else:
                ignored += 1
        elif block_type == "tool_use":
            builder.add(
                ConversationMessageRole.TOOL_CALL, block.get("input", {}),
                tool_call_id=_clean_text(block.get("id"), "tool_use.id"),
                tool_name=_clean_text(block.get("name"), "tool_use.name"), occurred_at=occurred_at,
            )  # fmt: skip
        elif block_type == "tool_result":
            call_id = _clean_text(block.get("tool_use_id"), "tool_result.tool_use_id")
            if (result_name := builder.tool_names.get(call_id)) is None:
                raise ConversationProtocolError("tool_result has no matching tool_use")
            builder.add(
                ConversationMessageRole.TOOL_RESULT, _tool_result_content(block.get("content")),
                tool_call_id=call_id, tool_name=result_name,
                tool_status=_tool_result_status_from_error_flag(block.get("is_error")), occurred_at=occurred_at,
            )  # fmt: skip
        else:
            ignored += 1
    return ignored


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ConversationProtocolError(f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> tuple[object, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ConversationProtocolError(f"{label} must be a sequence")
    return tuple(value)


def _clean_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConversationProtocolError(f"{label} must be non-empty text")
    return value.strip()


def _text_content(value: object) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return "\n".join(
        text
        for raw in _sequence(value, "message content")
        if isinstance(text := _mapping(raw, "message content block").get("text"), str) and text
    )


_responses_text = _text_content


def _tool_arguments(value: object) -> object:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        return dict(parsed) if isinstance(parsed, Mapping) else value
    raise ConversationProtocolError("tool arguments must be an object or non-empty JSON text")


def _identity_content(role: ConversationMessageRole, content: object) -> object:
    if role is not ConversationMessageRole.TOOL_RESULT or (media := describe_media_only(content)) is None:
        return content
    return {
        "media_only": {
            "text": media.text,
            "original_size_bytes": media.original_size_bytes,
            "original_sha256": media.original_sha256,
        }
    }


def _tool_result_content(value: object) -> object:
    if value is None:
        return "null"
    if isinstance(value, str):
        return value or ""
    if isinstance(value, Sequence) and not isinstance(value, str):
        texts = [str(raw["text"]) for raw in value if isinstance(raw, Mapping) and isinstance(raw.get("text"), str)]
        if texts:
            return "\n".join(texts)
    return value


_STATUS_BY_NAME = {
    "completed": ConversationToolResultStatus.COMPLETED, "succeeded": ConversationToolResultStatus.COMPLETED,
    "success": ConversationToolResultStatus.COMPLETED, "error": ConversationToolResultStatus.ERROR,
    "failed": ConversationToolResultStatus.ERROR, "failure": ConversationToolResultStatus.ERROR,
    "cancelled": ConversationToolResultStatus.CANCELLED, "canceled": ConversationToolResultStatus.CANCELLED,
}  # fmt: skip


def _tool_result_status(value: object) -> ConversationToolResultStatus:
    """只接受协议显式给出的终态；缺失或非终态不能伪装成成功。"""

    if value is None:
        return ConversationToolResultStatus.UNKNOWN
    if not isinstance(value, str):
        raise ConversationProtocolError("tool result status must be text when provided")
    return _STATUS_BY_NAME.get(value.strip().casefold(), ConversationToolResultStatus.UNKNOWN)


def _tool_result_status_from_error_flag(value: object) -> ConversationToolResultStatus:
    if value is None:
        return ConversationToolResultStatus.UNKNOWN
    if isinstance(value, bool):
        return ConversationToolResultStatus.ERROR if value else ConversationToolResultStatus.COMPLETED
    raise ConversationProtocolError("tool_result.is_error must be boolean when provided")


__all__ = [
    "AnthropicMessagesConversationAdapter", "ClaudeCodeConversationAdapter", "CodexRolloutConversationAdapter",
    "ConversationAdaptation", "ConversationAdapterContext", "ConversationAdapterRegistry",
    "ConversationProtocolAdapter", "ConversationProtocolError", "OpenAIChatCompletionsConversationAdapter",
    "OpenAIResponsesConversationAdapter", "OpenClawConversationAdapter", "OpenCodeConversationAdapter",
]  # fmt: skip
