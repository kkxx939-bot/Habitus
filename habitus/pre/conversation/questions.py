"""会话协议里 agent 用来停下来问人、给选项的工具。

每个协议适配器自己声明它那个宿主的提问工具（没有就是空），提醒出口认提问、会话 lane 认"人对提问的作答"都按协议从适配器注册表取，
接一个新宿主只加一个适配器。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

#: Codex Desktop 的异步作答：agent 用 ``request_user_input_async`` 问完就接着干活，他作答之后以一条用户消息回来，
#: 标签里是一个 JSON 数组，每题带 ``questionItemId``、``question``、``answer``。
QUESTION_REPLY_TAG = "<send_user_message_question_reply>"


@dataclass(frozen=True)
class QuestionTool:
    """一个宿主的提问工具：宿主名、工具名、题目在参数 ``questions[]`` 里叫什么、作答是不是晚些才以一条用户消息回来
    （Codex Desktop 的 ``request_user_input_async``：工具结果只是"收到了"）。"""

    host: str
    tool: str
    title_key: str
    replies_later: bool = False

    def __post_init__(self) -> None:
        for label in ("host", "tool", "title_key"):
            value = getattr(self, label)
            if not value.strip():
                raise ValueError(f"question tool {label} must be non-empty text")


@dataclass(frozen=True)
class QuestionReply:
    """作答消息里的一题：哪次提问调用（``call_id``）的第几题、题目、他的作答、用的提问工具名。``index_explicit`` 为假时
    ``questionItemId`` 没写题号，只在整条作答只有这一题时按第 0 题收。"""

    call_id: str
    index: int
    question: str
    answer: str
    index_explicit: bool = True
    tool: str = field(default="", compare=False)


def parse_question_replies(content: str) -> tuple[QuestionReply, ...]:
    """``<send_user_message_question_reply>`` 作答消息 → 每一题的作答。会话 lane 与提醒出口都按这一份认。

    形状不对（没有标签、不是 JSON 数组）给空：那条消息照旧当人说的话。某一题没有文字 ``answer``、``questionItemId``
    认不出提问调用（工具名或 call_id 不是非空文字、题号是负数或布尔），或整条有几题却没写题号的，那一题不算。
    """

    body = content.strip()
    if not body.startswith(QUESTION_REPLY_TAG):
        return ()
    body = body[len(QUESTION_REPLY_TAG) :]
    end = body.rfind("</")
    body = body[:end] if end >= 0 else body
    try:
        items = json.loads(body)
    except ValueError:
        return ()
    if not isinstance(items, list):
        return ()
    found: list[QuestionReply] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(answer := item.get("answer"), str):
            continue
        identity = _question_item(item.get("questionItemId"))
        if identity is None:
            continue
        tool, call_id, index = identity
        if index is None and len(items) != 1:
            continue  # 几题一起答却没写题号：认不出是哪一题，不按第 0 题猜
        question = str(item.get("question", ""))
        found.append(QuestionReply(call_id, 0 if index is None else index, question, answer, index is not None, tool))
    return tuple(found)


def _question_item(value: object) -> tuple[str, str, int | None] | None:
    """``questionItemId`` 是一段 JSON 文本：``["request_user_input_async","call_xxx",0]`` —— 工具名、call_id、第几题。
    没写题号给 ``None``；题号写了却不是非负整数的整题不认。"""

    if not isinstance(value, str):
        return None
    try:
        parts = json.loads(value)
    except ValueError:
        return None
    if not (isinstance(parts, list) and len(parts) >= 2):
        return None
    tool, call_id = parts[0], parts[1]
    if not (isinstance(tool, str) and tool.strip() and isinstance(call_id, str) and call_id):
        return None
    if len(parts) < 3:
        return tool, call_id, None
    index = parts[2]
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        return None
    return tool, call_id, index


__all__ = ["QUESTION_REPLY_TAG", "QuestionReply", "QuestionTool", "parse_question_replies"]
