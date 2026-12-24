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
from dataclasses import dataclass, replace
from datetime import tzinfo
from typing import Any

from habitus.behavior.fusion.lanes.session.config import SessionLaneConfig
from habitus.behavior.fusion.lanes.session.model import SessionMessage, SessionMessageRole, SessionTurn
from habitus.behavior.fusion.lanes.session.redaction import (
    ToolEntry,
    collect_tool_entries,
    format_tool_entry,
    head_tail_strict,
    redact,
    shrink_call_line,
)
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

    replayed = _replayed_indices(messages)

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

    for index, message in enumerate(messages):
        if message.role is SessionMessageRole.PROMPT:
            text = message.content.strip()
            if message.mid_turn and not current:
                continue  # 这一批从一轮中间切起（开头在更早一批里）：不属于这一批的任何一轮
            if message.mid_turn and _wakes(text):
                continue  # 宿主说它插在一轮中间：助手还在这一轮里，通知不算叫醒（与记忆按同一个"一轮"）
            if _wakes(text) and (not current or current[-1].role is SessionMessageRole.COMPLETION):
                close()
                current, woken[0] = [_wake_as_prompt(message)], True  # 上一轮到助手停下为止；被叫醒的自己算一轮
                continue
            if _wakes(text):
                continue  # 助手还在干活时到的通知：不是他说的话，也不结束这一轮
            if not text:
                continue  # 空的：不是他说的，也不结束当前这一轮
            if index in replayed:
                close()
                current, woken[0] = [], False
                continue  # 连续同秒重放：先收口上一轮再丢掉，不把重放后的残留粘进上一轮
            spoken = _replies_as_prompts(message) if message.answers else (message,)
            if message.mid_turn:
                current.extend(spoken)  # 他在助手干活时说的：这一轮的一部分
                continue
            close()
            current, woken[0] = list(spoken), False
        elif _is_answer(message, asking):
            if current:  # 批首作答属于更早一批里的那一轮，丢掉（记忆也不从它开轮）
                current.append(_answer_as_prompt(message))
        elif current:
            current.append(message)
    close()
    return tuple(turns)


def _replayed_indices(messages: Sequence[SessionMessage]) -> set[int]:
    """连续同一秒里成批出现的非插话人话（无任何助手活动间隔）对应的消息索引。"""

    replayed: set[int] = set()
    run: list[int] = []
    run_second: int | None = None
    for index, message in enumerate(messages):
        if message.role is SessionMessageRole.PROMPT and not _spoken(message.content):
            continue
        if message.role is SessionMessageRole.PROMPT and not message.mid_turn:
            second = int(message.occurred_at.timestamp())
            if run_second != second:
                if len(run) >= REPLAY_BURST:
                    replayed.update(run)
                run, run_second = [index], second
            else:
                run.append(index)
            continue
        if len(run) >= REPLAY_BURST:
            replayed.update(run)
        run, run_second = [], None
    if len(run) >= REPLAY_BURST:
        replayed.update(run)
    return replayed


def _spoken(text: str) -> bool:
    return bool(text.strip()) and not _wakes(text)


def _wakes(text: str) -> bool:
    return text.lstrip().startswith(WAKE_PREFIXES)


def _wake_as_prompt(message: SessionMessage) -> SessionMessage:
    notice = redact(" ".join(message.content.split()))[:WAKE_NOTICE_CHARS]
    return SessionMessage(message.sequence, message.occurred_at, SessionMessageRole.PROMPT, f"{WAKE_LABEL}{notice}")


def _is_answer(message: SessionMessage, asking: frozenset[str]) -> bool:
    return (
        message.role is SessionMessageRole.TOOL_RESULT
        and message.tool_name in asking
        and not message.failed
        and bool(message.content.strip())
    )


def _answer_as_prompt(message: SessionMessage) -> SessionMessage:
    return SessionMessage(
        message.sequence,
        message.occurred_at,
        SessionMessageRole.PROMPT,
        f"{ANSWER_PREFIX}{message.content.strip()}",
        tool_call_id=message.tool_call_id,
    )


def _replies_as_prompts(message: SessionMessage) -> tuple[SessionMessage, ...]:
    indices = (
        message.answer_indices
        if len(message.answer_indices) == len(message.answers)
        else (None,) * len(message.answers)
    )
    return tuple(
        SessionMessage(
            message.sequence,
            message.occurred_at,
            SessionMessageRole.PROMPT,
            f"{ANSWER_PREFIX}{' '.join(question.split())} → {' '.join(answer.split())}",
            tool_call_id=call_id,
            question_index=index,
        )
        for (call_id, question, answer), index in zip(message.answers, indices, strict=True)
    )


def question_calls(turn: SessionTurn) -> frozenset[str]:
    """这一轮里出现过的调用身份：问出口记过哪几次的回话用。"""

    return frozenset(item.tool_call_id for item in turn.messages if item.tool_call_id)


def without_answered(turn: SessionTurn, answered: frozenset[str] | frozenset[AnsweredQuestion]) -> SessionTurn:
    """出口已按固定选项记过回话的那几道提问不进材料（裁定 64、133）。"""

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
    if _strip_message(head_original, whole, partial, dropped_ids) is not None:
        head, rest = filtered[0], tuple(filtered[1:])
    elif filtered and filtered[0].role is SessionMessageRole.PROMPT and filtered[0].sequence == head_original.sequence:
        head, rest = filtered[0], tuple(filtered[1:])
    else:
        head = SessionMessage(
            head_original.sequence, head_original.occurred_at, SessionMessageRole.PROMPT, ANSWERED_LABEL
        )
        rest = tuple(filtered)
    return replace(turn, instruction=head.content.strip(), messages=(head, *rest))


def _split_answered(
    answered: frozenset[str] | frozenset[AnsweredQuestion],
) -> tuple[set[str], dict[str, list[AnsweredQuestion]]]:
    whole: set[str] = set()
    partial: dict[str, list[AnsweredQuestion]] = {}
    for entry in answered:
        if isinstance(entry, str) or entry.index is None:
            whole.add(entry if isinstance(entry, str) else entry.call_id)
        else:
            partial.setdefault(entry.call_id, []).append(entry)
    return whole, partial


def _parse_questions(content: str) -> tuple[dict[str, object], list[object]] | None:
    try:
        parsed = json.loads(content)
    except ValueError:
        return None
    questions = parsed.get("questions") if isinstance(parsed, dict) else None
    return (parsed, questions) if isinstance(questions, list) else None


def _dropped_question_ids(
    messages: Sequence[SessionMessage], partial: Mapping[str, list[AnsweredQuestion]]
) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for item in messages:
        entries = partial.get(item.tool_call_id or "") if item.role is SessionMessageRole.TOOL_CALL else None
        parsed = _parse_questions(item.content) if entries and item.tool_call_id else None
        if not parsed or not entries or not item.tool_call_id:
            continue
        drop = {entry.index for entry in entries if entry.index is not None}
        ids = {
            q["id"]
            for idx, q in enumerate(parsed[1])
            if idx in drop and isinstance(q, dict) and isinstance(q.get("id"), str) and q["id"]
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
    if not call_id or (call_id not in whole and call_id not in partial):
        return item
    if call_id in whole:
        return None
    entries = partial[call_id]
    if item.role is SessionMessageRole.TOOL_CALL:
        return _strip_tool_call(item, entries)
    if item.role is SessionMessageRole.PROMPT and item.question_index is not None:
        return None if item.question_index in {e.index for e in entries if e.index is not None} else item
    if item.role is SessionMessageRole.TOOL_RESULT or (
        item.role is SessionMessageRole.PROMPT and item.content.startswith(ANSWER_PREFIX)
    ):
        ids = set(dropped_ids.get(call_id, set())) | {e.question_id for e in entries if e.question_id}
        return _strip_answer_text(item, entries, ids)
    return item


def _strip_tool_call(item: SessionMessage, entries: Sequence[AnsweredQuestion]) -> SessionMessage | None:
    parsed = _parse_questions(item.content)
    if not parsed:
        return item
    drop = {entry.index for entry in entries if entry.index is not None}
    kept = [question for idx, question in enumerate(parsed[1]) if idx not in drop]
    if not kept:
        return None
    if len(kept) == len(parsed[1]):
        return item
    return replace(item, content=json.dumps({**parsed[0], "questions": kept}, ensure_ascii=False, sort_keys=True))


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
    return replace(item, content=f"{ANSWER_PREFIX}{stripped}" if prefixed else stripped)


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
    if (tail := body.rfind(_WRAP_TAIL)) >= 0:
        body = body[:tail].rstrip()
    original = body
    for question in questions:
        body = _cut_quoted_pair(body, question)
    if body == original:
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
    for sep in (", ", "\r\n", "\n"):
        if body[after : after + len(sep)] == sep:
            return f"{body[:start]}{body[after + len(sep) :]}"
    for sep in (", ", "\r\n", "\n"):
        if body[:start].endswith(sep):
            return f"{body[: start - len(sep)]}{body[after:]}"
    return f"{body[:start]}{body[after:]}"


@dataclass
class _TurnDraft:
    instruction: str
    interjections: list[str]
    calls: list[str]
    middle: list[str]
    last: str

    def text(self, **overrides: Any) -> str:
        lines = [f"他说：{overrides.get('instruction', self.instruction)}"]
        for key, header in (
            ("interjections", "助手干活时他又说（按先后）："),
            ("middle", "助手中途说："),
            ("calls", "助手调用："),
        ):
            items = overrides.get(key, getattr(self, key))
            if items:
                lines.extend([header, *(f"  - {item}" for item in items)])
        last = overrides.get("last", self.last)
        lines.append(f"助手最后说：{last}" if last else "助手最后说：（没有答复）")
        return "\n".join(lines)

    def try_shrink(self, field: str, candidate: list[str], cap: int) -> bool:
        before, old = len(self.text()), getattr(self, field)
        setattr(self, field, candidate)
        after = len(self.text())
        if after >= before:
            setattr(self, field, old)
            return False
        return after <= cap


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
        said, until = item.said_at.astimezone(zone), item.deadline.astimezone(zone)
        text = redact(" ".join(item.text.split())) or "（没有留下原话）"
        lines.append(f"  {number}. {said:%m-%d %H:%M} 说过：「{text}」（最晚到 {until:%m-%d %H:%M}）")
    return "\n".join(lines)


def _render(turn: SessionTurn, limits: SessionLaneConfig) -> str:
    instruction = head_tail_strict(redact(turn.instruction), limits.max_instruction_chars)
    interjections = [
        head_tail_strict(redact(item.content.strip()), limits.max_instruction_chars)
        for item in turn.messages[1:]
        if item.role is SessionMessageRole.PROMPT and item.content.strip()
    ]
    replies = [
        redact(item.content.strip())
        for item in turn.messages[1:]
        if item.role is SessionMessageRole.COMPLETION and item.content.strip()
    ]
    orig_middle, last = (replies[:-1], replies[-1]) if replies else ([], "")
    entries = collect_tool_entries(turn)
    calls = [format_tool_entry(entry, limits.tool_argument_chars, limits.tool_error_chars) for entry in entries]
    draft = _TurnDraft(instruction, interjections, calls, list(orig_middle), last)
    if len(draft.text()) <= limits.max_turn_chars:
        return draft.text()
    if _shrink_stages_1_to_3(draft, limits) or _shrink_stages_4_to_5(draft, orig_middle, entries, limits):
        return draft.text()
    return _shrink_stage_6(draft, limits)


def _shrink_stages_1_to_3(draft: _TurnDraft, limits: SessionLaneConfig) -> bool:
    cap = limits.max_turn_chars
    if len(draft.calls) > limits.kept_tool_lines:
        half = limits.kept_tool_lines // 2
        draft.calls = _fold_list(draft.calls, half, half, "次调用")
        if len(draft.text()) <= cap:
            return True
    if len(draft.middle) > limits.kept_reply_lines:
        half = limits.kept_reply_lines // 2
        draft.middle = _fold_list(draft.middle, half, half, "条")
        if len(draft.text()) <= cap:
            return True
    if draft.middle:
        draft.middle = _shrink_section(draft.middle, "助手中途说：", len(draft.text(middle=())), cap, floor=60)
        if len(draft.text()) <= cap:
            return True
    if draft.last:
        target = max(400, cap - (len(draft.text(last="")) - 6))
        if len(draft.last) > target:
            draft.last = head_tail_strict(draft.last, target)
            return len(draft.text()) <= cap
    return False


def _shrink_stages_4_to_5(
    draft: _TurnDraft, orig_middle: list[str], entries: list[ToolEntry], limits: SessionLaneConfig
) -> bool:
    cap = limits.max_turn_chars
    if len(draft.interjections) > 8:
        draft.interjections = _fold_list(draft.interjections, 3, 5, "条插话")
        if len(draft.text()) <= cap:
            return True
    if draft.interjections:
        draft.interjections = _shrink_section(
            draft.interjections, "助手干活时他又说（按先后）：", len(draft.text(interjections=())), cap, floor=120
        )
        if len(draft.text()) <= cap:
            return True
    if draft.instruction:
        target = max(400, cap - len(draft.text(instruction="")))
        if len(draft.instruction) > target:
            draft.instruction = head_tail_strict(draft.instruction, target)
            if len(draft.text()) <= cap:
                return True
    compact = [format_tool_entry(e, limits.tool_argument_chars, min(limits.tool_error_chars, 120)) for e in entries]
    half = limits.kept_tool_lines // 2
    cand_calls = _fold_list(compact, half, half, "次调用") if len(compact) > limits.kept_tool_lines else list(compact)
    if draft.try_shrink("calls", cand_calls, cap):
        return True
    if len(orig_middle) > 2:
        cand_mid = _fold_list([head_tail_strict(item, 60) for item in orig_middle], 1, 1, "条")
        if draft.try_shrink("middle", cand_mid, cap):
            return True
    for keep_head, keep_tail in ((4, 4), (2, 4), (1, 3)):
        if len(compact) > keep_head + keep_tail and draft.try_shrink(
            "calls", _fold_list(compact, keep_head, keep_tail, "次调用"), cap
        ):
            return True
    return False


def _shrink_stage_6(draft: _TurnDraft, limits: SessionLaneConfig) -> str:
    cap = limits.max_turn_chars
    slots: list[tuple[str, int, str]] = [("instruction", 0, draft.instruction)] if draft.instruction else []
    for name, items in (("interjections", draft.interjections), ("middle", draft.middle), ("calls", draft.calls)):
        slots.extend((name, idx, item) for idx, item in enumerate(items) if not _is_omission(item))
    if draft.last:
        slots.append(("last", 0, draft.last))
    text = draft.text()
    total, excess = sum(len(value) for _, _, value in slots), len(text) - cap
    if excess > 0 and slots and total > 0:
        target = max(len(slots), total - excess)
        budgets = [max(1, (len(value) * target) // total) for _, _, value in slots]
        over = sum(budgets) - target
        for idx in sorted(range(len(budgets)), key=lambda i: budgets[i], reverse=True):
            if over <= 0:
                break
            take = min(budgets[idx] - 1, over)
            budgets[idx], over = budgets[idx] - take, over - take
        for (sec, idx, val), budget in zip(slots, budgets, strict=True):
            shrunk = (
                shrink_call_line(val, budget, arg_limit=limits.tool_argument_chars, err_limit=limits.tool_error_chars)
                if sec == "calls"
                else head_tail_strict(val, budget)
            )
            if sec in {"instruction", "last"}:
                setattr(draft, sec, shrunk)
            else:
                getattr(draft, sec)[idx] = shrunk
        text = draft.text()
    if len(text) > cap and len(draft.calls) > 1:
        draft.calls = [head_tail_strict(draft.calls[-1], max(1, len(draft.calls[-1]) - (len(text) - cap)))]
        text = draft.text()
    return text if len(text) <= cap else head_tail_strict(text, cap)


def _fold_list(items: list[str], keep_head: int, keep_tail: int, unit: str) -> list[str]:
    if len(items) <= keep_head + keep_tail:
        return list(items)
    return [*items[:keep_head], f"……（中间省略 {len(items) - keep_head - keep_tail} {unit}）", *items[-keep_tail:]]


def _is_omission(line: str) -> bool:
    return line.startswith("……（中间省略 ") and line.endswith("）")


def _shrink_section(items: list[str], header: str, other_len: int, limit: int, *, floor: int) -> list[str]:
    real = [idx for idx, value in enumerate(items) if not _is_omission(value)]
    if not real:
        return items
    chrome = 1 + len(header) + 5 * len(items) + sum(len(v) for v in items if _is_omission(v))
    each = max(floor, max(0, limit - other_len - chrome) // len(real))
    return [head_tail_strict(v, each) if i in real and len(v) > each else v for i, v in enumerate(items)]


__all__ = [
    "ANSWERED_LABEL", "ANSWER_PREFIX", "WAKE_LABEL", "WAKE_PREFIXES", "question_calls",
    "render_instruction", "render_reminders", "render_turn", "split_turns", "without_answered",
]  # fmt: skip
