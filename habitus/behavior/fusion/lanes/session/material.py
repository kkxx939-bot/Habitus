"""从会话消息里取出一轮一轮的材料（确定性整理，不调模型）。

一轮 = 人说的一句话，加上到他下一句话之前助手做的全部事。给模型的材料除了工具结果的正文，其余尽量都留
（裁定 33）：人的指令全文、助手的全部答复、工具调用每次一行（工具名 + 参数开头一段，不做归类）、工具结果只留
状态（失败的留报错开头几行）。整轮有一个总字数上限，超出时先削工具调用的中段，再削中间答复，再削最后一条
答复的中段，人的指令最后才削。材料给模型之前先抹一道密钥（裁定 37）：每一段文字在截短之前就抹——先截再抹的话，
被截掉后半截的密钥不再是密钥的形状，开头那几位会漏出去。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import tzinfo

from habitus.behavior.fusion.lanes.session.config import SessionLaneConfig
from habitus.behavior.fusion.lanes.session.model import SessionMessage, SessionMessageRole, SessionTurn
from habitus.behavior.fusion.lanes.session.redaction import redact
from habitus.behavior.fusion.lanes.session.reminders import AnsweredQuestion, PendingReminder

# 宿主注入、不是人说的话（压缩摘要、斜杠命令记录、环境上下文等）由各协议适配器按宿主自己的标记去掉，到这里的
# 人话里只剩两类要 lane 自己认的：叫醒通知（下面）与同秒重放（``REPLAY_BURST``）。
# 把停下来的助手重新叫起来的通知（Claude Code 后台任务做完了、Codex 子 agent 回来）。助手已经说完话之后被它叫醒
# 又做的那一段，本质上还是在这场对话里处理任务：上一轮到它停下为止，被叫醒的那一段自己算一轮、自己出一条记录。
WAKE_PREFIXES = (
    "<task-notification",
    "<subagent_notification",
)
# 被叫醒的那一轮没有人说的话，"他说"的位置写这个开头，后面跟叫醒它的那条通知的开头。
WAKE_LABEL = "（没有新的话；后台任务回来，助手接着做）"
WAKE_NOTICE_CHARS = 300
# 人对助手提问的作答，翻成人说的话时带的开头。
ANSWER_PREFIX = "（回答助手的提问）"
# 开这一轮的就是一条出口已按固定选项记过回话的作答（Desktop 晚到的作答自己开一轮）时，"他说"的位置写这个。
ANSWERED_LABEL = "（没有新的话；他回答了系统的一道提醒提问，作答已记下）"
# 同一秒里成批出现的"人说的话"是重放，不是他说的。
REPLAY_BURST = 3


def split_turns(
    conversation_id: str,
    messages: Sequence[SessionMessage],
    *,
    question_tools: Sequence[str] = (),
) -> tuple[SessionTurn, ...]:
    """把一个会话的消息拆成一轮一轮：一轮 = 宿主的一轮（``SessionTurn``）；同秒重放不开轮。

    人说的话开一轮，除非它插在宿主这一轮的中间（``mid_turn``，协议适配器按宿主自己的轮次标）——那是他在助手干活时作答、
    补一句、叫停，留在这一轮里。同步提问工具的作答（``question_tools`` 的工具结果；是哪几个工具由会话协议决定，组合根按协议
    适配器的声明传进来）本来就在宿主的一轮中间，翻成一句"（回答助手的提问）…"留在这一轮里；Codex Desktop 的异步作答是一条
    用户消息，插在一轮中间的同样留下，在一轮结束之后才到的自己开一轮。提问没成（参数不合法）或被他拒绝的不算作答。

    助手说完话停下之后，被后台任务通知或别的会话的消息叫醒又做的那一段，不算进上一轮，自己算一轮；
    助手还在干活（上一条不是它的答复）时到的通知不算叫醒，这一轮照常继续。被叫醒之后什么也没做的，和别的
    没答复的轮一样不出记录。
    """

    asking = frozenset(question_tools)

    replayed = _replayed(messages)

    turns: list[SessionTurn] = []
    current: list[SessionMessage] = []
    woken = [False]  # 当前这一轮是不是叫醒通知打头

    def close() -> None:
        if not current:
            return
        head = current[0]
        turns.append(
            SessionTurn(
                conversation_id=conversation_id,
                start_sequence=head.sequence,
                end_sequence=current[-1].sequence,
                instructed_at=head.occurred_at,
                completed_at=max(item.occurred_at for item in current),
                instruction=head.content.strip(),
                messages=tuple(current),
                woken=woken[0],
            )
        )

    for message in messages:
        if message.role is SessionMessageRole.PROMPT:
            text = message.content.strip()
            if message.mid_turn and not current:
                continue  # 这一批从一轮中间切起（开头在更早一批里）：与开头的其余残留一样不属于这一批的任何一轮
            if message.mid_turn and _wakes(text):
                continue  # 宿主说它插在一轮中间：助手还在这一轮里，通知不算叫醒（与记忆按同一个"一轮"）
            if _wakes(text) and (not current or current[-1].role is SessionMessageRole.COMPLETION):
                close()
                current = [_wake_as_prompt(message)]  # 上一轮到助手停下为止；被叫醒的这一段自己算一轮
                woken[0] = True
                continue
            if _wakes(text):
                continue  # 助手还在干活时到的通知：不是他说的话，也不结束这一轮
            if not text or int(message.occurred_at.timestamp()) in replayed:
                continue  # 空的或同秒重放：不是他说的，丢掉，也不结束当前这一轮
            spoken = _replies_as_prompts(message) if message.answers else (message,)
            if message.mid_turn:
                current.extend(spoken)  # 他在助手干活时说的：这一轮的一部分
                continue
            close()
            current = list(spoken)
            woken[0] = False
        elif _is_answer(message, asking):
            if (
                current
            ):  # 这一批从一轮中间切起时开头的作答属于更早一批里的那一轮：与开头的其余残留一样丢掉（记忆也不从它开轮）
                current.append(_answer_as_prompt(message))
        elif current:
            current.append(message)
    close()
    return tuple(turns)


def _replayed(messages: Sequence[SessionMessage]) -> set[int]:
    """同一秒里成批出现的"人说的话"那几秒（重放）。只数人说的话：宿主在同一秒里写下的叫醒通知不算数，否则人真说的那一句
    会被它们连累丢掉。"""

    burst: dict[int, int] = {}
    for message in messages:
        if message.role is SessionMessageRole.PROMPT and _spoken(message.content):
            second = int(message.occurred_at.timestamp())
            burst[second] = burst.get(second, 0) + 1
    return {second for second, count in burst.items() if count >= REPLAY_BURST}


def _spoken(text: str) -> bool:
    return bool(text.strip()) and not _wakes(text)


def _wakes(text: str) -> bool:
    return text.lstrip().startswith(WAKE_PREFIXES)


def _wake_as_prompt(message: SessionMessage) -> SessionMessage:
    notice = redact(" ".join(message.content.split()))[:WAKE_NOTICE_CHARS]
    return SessionMessage(
        sequence=message.sequence,
        occurred_at=message.occurred_at,
        role=SessionMessageRole.PROMPT,
        content=f"{WAKE_LABEL}{notice}",
    )


def _is_answer(message: SessionMessage, asking: frozenset[str]) -> bool:
    return (
        message.role is SessionMessageRole.TOOL_RESULT
        and message.tool_name in asking
        and not message.failed
        and bool(message.content.strip())
    )


def _answer_as_prompt(message: SessionMessage) -> SessionMessage:
    """把人对提问的作答翻成一句人说的话（工具结果里本来就写着问了什么、他选了什么）。"""

    return SessionMessage(
        sequence=message.sequence,
        occurred_at=message.occurred_at,
        role=SessionMessageRole.PROMPT,
        content=f"{ANSWER_PREFIX}{message.content.strip()}",
        tool_call_id=message.tool_call_id,
    )


def _replies_as_prompts(message: SessionMessage) -> tuple[SessionMessage, ...]:
    """Codex Desktop 晚来的作答消息：每一题翻成一句"（回答助手的提问）问题 → 答案"，带着它答的那次调用与题号。"""

    indices = (
        message.answer_indices
        if len(message.answer_indices) == len(message.answers)
        else (None,) * len(message.answers)
    )
    return tuple(
        SessionMessage(
            sequence=message.sequence,
            occurred_at=message.occurred_at,
            role=SessionMessageRole.PROMPT,
            content=f"{ANSWER_PREFIX}{' '.join(question.split())} → {' '.join(answer.split())}",
            tool_call_id=call_id,
            question_index=index,
        )
        for (call_id, question, answer), index in zip(message.answers, indices, strict=True)
    )


def question_calls(turn: SessionTurn) -> frozenset[str]:
    """这一轮里出现过的调用身份（工具调用、工具结果、翻成人话的作答各自带的 ``tool_call_id``）：问出口记过哪几次的回话用。"""

    return frozenset(item.tool_call_id for item in turn.messages if item.tool_call_id)


def without_answered(turn: SessionTurn, answered: frozenset[str] | frozenset[AnsweredQuestion]) -> SessionTurn:
    """出口已按固定选项记过回话的那几道提问不进材料（裁定 64、133）：传入调用身份集合时整次剔；传入 ``AnsweredQuestion``
    集合时逐题剔——同一次调用里只答了固定选项的那几题从调用、工具结果和作答里摘掉，剩下的业务题或自由作答照留；
    全部题都处理完的整次摘掉。开这一轮的整条作答都被摘掉时，"他说"换成 ``ANSWERED_LABEL``（同一批异步作答里还有没摘的题就
    顶上当开头）。轮的身份、开口与做完的时刻不变。"""

    if not answered:
        return turn
    whole, partial = _split_answered(answered)
    dropped_ids = _dropped_question_ids(turn.messages, partial)
    filtered = [
        updated for item in turn.messages if (updated := _strip_message(item, whole, partial, dropped_ids)) is not None
    ]
    if tuple(filtered) == turn.messages:
        return turn
    head_original = turn.messages[0]
    head_kept = _strip_message(head_original, whole, partial, dropped_ids)
    if head_kept is None:
        if (
            filtered
            and filtered[0].role is SessionMessageRole.PROMPT
            and filtered[0].sequence == head_original.sequence
        ):
            head, rest = filtered[0], tuple(filtered[1:])
        else:
            head = SessionMessage(
                head_original.sequence, head_original.occurred_at, SessionMessageRole.PROMPT, ANSWERED_LABEL
            )
            rest = tuple(filtered)
    else:
        head, rest = filtered[0], tuple(filtered[1:])
    return SessionTurn(
        conversation_id=turn.conversation_id,
        start_sequence=turn.start_sequence,
        end_sequence=turn.end_sequence,
        instructed_at=turn.instructed_at,
        completed_at=turn.completed_at,
        instruction=head.content.strip(),
        messages=(head, *rest),
        woken=turn.woken,
    )


def _split_answered(
    answered: frozenset[str] | frozenset[AnsweredQuestion],
) -> tuple[set[str], dict[str, list[AnsweredQuestion]]]:
    whole: set[str] = set()
    partial: dict[str, list[AnsweredQuestion]] = {}
    for entry in answered:
        if isinstance(entry, str):
            whole.add(entry)
        elif entry.index is None:
            whole.add(entry.call_id)
        else:
            partial.setdefault(entry.call_id, []).append(entry)
    return whole, partial


def _dropped_question_ids(
    messages: Sequence[SessionMessage], partial: Mapping[str, list[AnsweredQuestion]]
) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for item in messages:
        entries = partial.get(item.tool_call_id or "") if item.role is SessionMessageRole.TOOL_CALL else None
        if not entries or not item.tool_call_id:
            continue
        try:
            parsed = json.loads(item.content)
        except ValueError:
            continue
        questions = parsed.get("questions") if isinstance(parsed, dict) else None
        if not isinstance(questions, list):
            continue
        drop = {entry.index for entry in entries if entry.index is not None}
        ids = {
            question["id"]
            for idx, question in enumerate(questions)
            if idx in drop and isinstance(question, dict) and isinstance(question.get("id"), str) and question["id"]
        }
        if ids:
            found[item.tool_call_id] = ids
    return found


def _strip_message(
    item: SessionMessage,
    whole: set[str],
    partial: Mapping[str, list[AnsweredQuestion]],
    dropped_ids: Mapping[str, set[str]],
) -> SessionMessage | None:
    call_id = item.tool_call_id
    if not call_id:
        return item
    if call_id in whole:
        return None
    entries = partial.get(call_id)
    if not entries:
        return item
    if item.role is SessionMessageRole.TOOL_CALL:
        return _strip_tool_call(item, entries)
    if item.role is SessionMessageRole.PROMPT and item.question_index is not None:
        indices = {entry.index for entry in entries if entry.index is not None}
        return None if item.question_index in indices else item
    if item.role is SessionMessageRole.TOOL_RESULT or (
        item.role is SessionMessageRole.PROMPT and item.content.startswith(ANSWER_PREFIX)
    ):
        ids = set(dropped_ids.get(call_id, set())) | {entry.question_id for entry in entries if entry.question_id}
        return _strip_answer_text(item, entries, ids)
    return item


def _strip_tool_call(item: SessionMessage, entries: Sequence[AnsweredQuestion]) -> SessionMessage | None:
    try:
        parsed = json.loads(item.content)
    except ValueError:
        return item
    questions = parsed.get("questions") if isinstance(parsed, dict) else None
    if not isinstance(questions, list):
        return item
    drop = {entry.index for entry in entries if entry.index is not None}
    kept = [question for idx, question in enumerate(questions) if idx not in drop]
    if not kept:
        return None
    if len(kept) == len(questions):
        return item
    updated = json.dumps({**parsed, "questions": kept}, ensure_ascii=False, sort_keys=True)
    return SessionMessage(
        item.sequence,
        item.occurred_at,
        item.role,
        updated,
        item.tool_name,
        item.tool_call_id,
        item.failed,
        item.mid_turn,
    )


def _strip_answer_text(
    item: SessionMessage, entries: Sequence[AnsweredQuestion], dropped_ids: set[str]
) -> SessionMessage | None:
    prefixed = item.role is SessionMessageRole.PROMPT and item.content.startswith(ANSWER_PREFIX)
    body = item.content[len(ANSWER_PREFIX) :] if prefixed else item.content
    stripped = _remove_json_answers(body, entries, dropped_ids)
    if stripped is None:
        stripped = _remove_answered_segments(body, [entry.question for entry in entries if entry.question])
    if stripped is None:
        return item
    if not stripped:
        return None
    content = f"{ANSWER_PREFIX}{stripped}" if prefixed else stripped
    return SessionMessage(
        item.sequence,
        item.occurred_at,
        item.role,
        content,
        item.tool_name,
        item.tool_call_id,
        item.failed,
        item.mid_turn,
    )


def _remove_json_answers(text: str, entries: Sequence[AnsweredQuestion], dropped_ids: set[str]) -> str | None:
    """Codex CLI（``answers: {id或题目: ...}``）与 DSH 原 JSON（``answers: [{id, ...}]``）的逐题剔除；不是这种 JSON 给 None。"""

    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    answers = parsed.get("answers") if isinstance(parsed, dict) else None
    if isinstance(answers, dict):
        texts = {" ".join(entry.question.split()) for entry in entries if entry.question}
        kept = {
            key: value
            for key, value in answers.items()
            if key not in dropped_ids and " ".join(str(key).split()) not in texts
        }
        if len(kept) == len(answers):
            return None
        return "" if not kept else json.dumps({**parsed, "answers": kept}, ensure_ascii=False, sort_keys=True)
    if not isinstance(answers, list):
        return None
    if all(isinstance(row, dict) for row in answers):
        if not dropped_ids:
            return None
        kept_list = [row for row in answers if row.get("id") not in dropped_ids]
    else:
        drop = {entry.index for entry in entries if entry.index is not None}
        kept_list = [row for idx, row in enumerate(answers) if idx not in drop]
    if len(kept_list) == len(answers):
        return None
    return "" if not kept_list else json.dumps({**parsed, "answers": kept_list}, ensure_ascii=False, sort_keys=True)


_WRAP_HEADS = ("Your questions have been answered:", "User has answered your questions:")
_WRAP_TAIL = ". You can now continue"


def _remove_answered_segments(text: str, questions: Sequence[str]) -> str | None:
    if not questions:
        return None
    body = text.strip()
    for head in _WRAP_HEADS:
        if body.startswith(head):
            body = body[len(head) :].strip()
            break
    tail = body.rfind(_WRAP_TAIL)
    if tail >= 0:
        body = body[:tail].rstrip()
    changed = False
    for question in questions:
        updated = _cut_quoted_pair(body, question)
        if updated != body:
            body, changed = updated, True
    if not changed:
        return None
    return "" if body.strip() in ("", ".") else body


def _cut_quoted_pair(body: str, question: str) -> str:
    anchor = f'"{question}"="'
    start = body.find(anchor)
    if start < 0:
        return body
    end = body.find('"', start + len(anchor))
    if end < 0:
        return body
    after = end + 1
    if body[after : after + 2] == ", ":
        return f"{body[:start]}{body[after + 2 :]}"
    if body[after : after + 2] == "\r\n":
        return f"{body[:start]}{body[after + 2 :]}"
    if body[after : after + 1] == "\n":
        return f"{body[:start]}{body[after + 1 :]}"
    if body[:start].endswith(", "):
        return f"{body[: start - 2]}{body[after:]}"
    if body[:start].endswith("\r\n"):
        return f"{body[: start - 2]}{body[after:]}"
    if body[:start].endswith("\n"):
        return f"{body[: start - 1]}{body[after:]}"
    return f"{body[:start]}{body[after:]}"


def render_turn(turn: SessionTurn, *, config: SessionLaneConfig | None = None) -> str:
    """把一轮整理成给模型看的文字。每一段在截短之前已经抹过密钥；出门之前整篇再抹一遍。"""

    return redact(_render(turn, config or SessionLaneConfig()))


def render_instruction(turn: SessionTurn) -> str:
    """这一轮人说的完整原话（先抹密钥、不按渲染字数上限裁断，供选词做去噪头尾摘录）。"""

    return redact(turn.instruction)


def render_reminders(reminders: Sequence[PendingReminder], *, zone: tzinfo) -> str:
    """还开着的提醒那一节：按带进来的顺序编号，模型按编号答回应的是哪一条。没有就是空串。"""

    if not reminders:
        return ""
    lines = ["【还开着的提醒】系统之前对他说过、还没过期的几句："]
    for number, item in enumerate(reminders, start=1):
        said = item.said_at.astimezone(zone)
        until = item.deadline.astimezone(zone)
        text = redact(" ".join(item.text.split())) or "（没有留下原话）"
        lines.append(f"  {number}. {said:%m-%d %H:%M} 说过：「{text}」（最晚到 {until:%m-%d %H:%M}）")
    return "\n".join(lines)


def _render(turn: SessionTurn, limits: SessionLaneConfig) -> str:
    instruction = _head_tail(redact(turn.instruction), limits.max_instruction_chars)
    # 第一句之后的人说的话都是他在助手干活时说的（作答、补一句、叫停）；人说的话不削，只按单句上限截
    interjections = [
        _head_tail(redact(item.content.strip()), limits.max_instruction_chars)
        for item in turn.messages[1:]
        if item.role is SessionMessageRole.PROMPT and item.content.strip()
    ]
    replies = [
        redact(item.content.strip())
        for item in turn.messages[1:]
        if item.role is SessionMessageRole.COMPLETION and item.content.strip()
    ]
    middle, last = (replies[:-1], replies[-1]) if replies else ([], "")
    calls = _tool_lines(turn, limits)

    def build(call_lines: list[str], middle_replies: list[str], final: str) -> str:
        lines = [f"他说：{instruction}"]
        if interjections:
            lines.append("助手干活时他又说（按先后）：")
            lines.extend(f"  - {text}" for text in interjections)
        if middle_replies:
            lines.append("助手中途说：")
            lines.extend(f"  - {text}" for text in middle_replies)
        if call_lines:
            lines.append("助手调用：")
            lines.extend(f"  - {line}" for line in call_lines)
        lines.append(f"助手最后说：{final}" if final else "助手最后说：（没有答复）")
        return "\n".join(lines)

    text = build(calls, middle, last)
    if len(text) <= limits.max_turn_chars:
        return text
    # 超出上限：先削工具调用的中段
    if len(calls) > limits.kept_tool_lines:
        half = limits.kept_tool_lines // 2
        calls = [*calls[:half], f"……（中间省略 {len(calls) - 2 * half} 次调用）", *calls[-half:]]
        text = build(calls, middle, last)
    # 再削中间答复：条数太多就只留头尾几条（逐条各留一点仍会超，最后落到整段盲截）
    if len(text) > limits.max_turn_chars and len(middle) > limits.kept_reply_lines:
        half = limits.kept_reply_lines // 2
        middle = [*middle[:half], f"……（中间省略 {len(middle) - 2 * half} 条）", *middle[-half:]]
        text = build(calls, middle, last)
    if len(text) > limits.max_turn_chars and middle:
        budget = max(0, limits.max_turn_chars - len(build(calls, [], last)))
        each = max(60, budget // len(middle))
        middle = [_head_tail(item, each) for item in middle]
        text = build(calls, middle, last)
    # 再削最后一条答复的中段
    if len(text) > limits.max_turn_chars and last:
        budget = max(400, limits.max_turn_chars - len(build(calls, middle, "")))
        last = _head_tail(last, budget)
        text = build(calls, middle, last)
    return text if len(text) <= limits.max_turn_chars else _head_tail(text, limits.max_turn_chars)


def _tool_lines(turn: SessionTurn, limits: SessionLaneConfig) -> list[str]:
    results = {
        item.tool_call_id: item
        for item in turn.messages
        if item.role is SessionMessageRole.TOOL_RESULT and item.tool_call_id
    }
    lines: list[str] = []
    counts: list[int] = []
    for item in turn.messages:
        if item.role is not SessionMessageRole.TOOL_CALL:
            continue
        line = f"{item.tool_name} {_arguments(item.content, limits.tool_argument_chars)}".strip()
        result = results.get(item.tool_call_id or "")
        if result is not None and result.failed:
            line += f" → 失败：{redact(_one_line(result.content))[: limits.tool_error_chars]}"
        if lines and lines[-1] == line:
            counts[-1] += 1  # 连续完全相同的合成一行
            continue
        lines.append(line)
        counts.append(1)
    return [line if count == 1 else f"{line}（连续 {count} 次）" for line, count in zip(lines, counts, strict=True)]


def _arguments(content: str, limit: int) -> str:
    return redact(_one_line(content))[:limit]


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _head_tail(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = max(1, (limit - 20) // 2)
    return f"{text[:half]}……（中间省略 {len(text) - 2 * half} 字）……{text[-half:]}"


__all__ = [
    "ANSWERED_LABEL",
    "ANSWER_PREFIX",
    "WAKE_LABEL",
    "WAKE_PREFIXES",
    "render_instruction",
    "render_reminders",
    "render_turn",
    "question_calls",
    "split_turns",
    "without_answered",
]
