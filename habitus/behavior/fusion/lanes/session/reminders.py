"""会话 lane 对"开着的提醒"的接口（裁定 61、62、133）：每段会话进融合时把还开着的提醒带给模型，
模型判这段会话在回应哪一条、正 / 中 / 负 / 已做；判出来的回应经这个口写回去。

行为侧对预测层零知识：谁给开着的提醒、回应写到哪里，由组合根注入；预测层没开时用 ``NoReminders``——材料里没有这一节，
模型也不被问。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol, runtime_checkable

from habitus.behavior.fusion.errors import BehaviorFusionError
from habitus.behavior.fusion.lanes.session.model import EMPTY_TURN_COMPLETION, SessionMessage, SessionMessageRole

#: 回应的方向：模型只判这四种（裁定 61；「已做」= 他说这一次已经做过了，裁定 91）。
POLARITIES = ("正", "中", "负", "已做")
#: 同轮采纳提醒拆出 Task B 时的内部作答开头，供 without_answered 识别并换成独立语义标签（裁定 69 修订）。
ACCEPTED_ANSWER_PREFIX = "（采纳系统提醒「现在就做」）"
#: 剥离已采纳提醒作答后给 Task B 的开头标签：明确标示这是独立开始办理的提醒事项，避免选词器误判「续话」。
ACCEPTED_ANSWERED_LABEL = "（他采纳了系统提醒「现在就做」，独立开始办下面这件事）"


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
    """出口已按固定选项记过回话的一道提问：哪次调用、第几题（``None`` 表示整次调用）、题文原样、可选宿主题目身份、提问时刻与是否单题调用（裁定 133）。"""

    call_id: str
    index: int | None = None
    question: str = ""
    question_id: str | None = None
    asked_at: datetime | None = None
    single_question: bool = False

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

    def accepted_questions(
        self, calls: frozenset[str], at: datetime, conversation_id: str
    ) -> frozenset[AnsweredQuestion]:
        """``calls`` 里这场会话已按固定选项答「正」（现在就做）的那几道题（裁定 69 修订）。"""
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

    def accepted_questions(
        self, calls: frozenset[str], at: datetime, conversation_id: str
    ) -> frozenset[AnsweredQuestion]:
        return frozenset()

    def stage(self, turn: str, responses: tuple[ReminderResponse, ...], *, at: datetime) -> None:
        return None

    def commit_staged(self, turn: str) -> None:
        return None

    def discard_staged(self, turn: str) -> None:
        return None


def accepted_split_opener(
    messages: Sequence[SessionMessage],
    index: int,
    message: SessionMessage,
    current: Sequence[SessionMessage],
    accepted: frozenset[AnsweredQuestion],
    *,
    wakes: Callable[[str], bool],
) -> SessionMessage | None:
    """同轮/跨批采纳提醒拆分（裁定 69 部分修订）：仅当同步提问作答命中 ``accepted``（「正」）且同一宿主轮内
    随后存在执行证据（后续 ``TOOL_CALL`` 或非空 ``COMPLETION``）时，构造 Task B 的合成开头消息（确保 ``occurred_at > asked_at``）。"""

    if not accepted or not message.tool_call_id:
        return None
    if current and message.sequence <= current[0].sequence:
        return None
    matches = sorted(
        (item for item in accepted if item.call_id == message.tool_call_id),
        key=lambda item: (-1 if item.index is None else item.index, item.question),
    )
    if not matches or not _has_post_answer_work(messages, index + 1, wakes):
        return None
    floors = [item.occurred_at for item in current]
    for item in matches:
        if item.asked_at is not None:
            floors.append(item.asked_at)
    floor = max(floors) if floors else None
    opener_at = (
        message.occurred_at if floor is None or message.occurred_at > floor else floor + timedelta(microseconds=1)
    )
    labels = [" ".join(item.question.split()) for item in matches if item.question.strip()]
    label = "；".join(dict.fromkeys(labels)) if labels else "已接受提醒"
    return SessionMessage(
        sequence=message.sequence,
        occurred_at=opener_at,
        role=SessionMessageRole.PROMPT,
        content=f"{ACCEPTED_ANSWER_PREFIX}{label}",
        tool_call_id=message.tool_call_id,
        question_index=matches[0].index if len(matches) == 1 else None,
    )


def _has_post_answer_work(messages: Sequence[SessionMessage], start: int, wakes: Callable[[str], bool]) -> bool:
    prev_completion = False
    for future in messages[start:]:
        if future.role is SessionMessageRole.PROMPT:
            text = future.content.strip()
            if (future.mid_turn and wakes(text)) or not text:
                continue
            if future.mid_turn:
                prev_completion = False
                continue
            if wakes(text) and not prev_completion:
                continue
            return False
        if future.role is SessionMessageRole.TOOL_CALL:
            return True
        if future.role is SessionMessageRole.COMPLETION:
            stripped = future.content.strip()
            if stripped and stripped != EMPTY_TURN_COMPLETION:
                return True
            prev_completion = True
            continue
        prev_completion = False
    return False


def match_accepted_reply(
    call_id: str,
    index: int | None,
    question: str,
    accepted_questions: frozenset[AnsweredQuestion],
) -> AnsweredQuestion | None:
    """精确匹配一条异步提醒作答对应的已采纳（「正」）提醒：与出口 ``foresight_observe._answers`` 严格同口径——
    显式题号按题号匹配；无题号仅在单题调用（``single_question=True``）或整次调用级标记（``index is None``）时匹配。"""

    candidates = [item for item in accepted_questions if item.call_id == call_id]
    if not candidates:
        return None
    if index is not None:
        return next((item for item in candidates if item.index is None or item.index == index), None)
    if len(candidates) != 1:
        return None
    only = candidates[0]
    return only if (only.index is None or only.single_question) else None


def is_accepted_reply(
    call_id: str, index: int | None, accepted_questions: frozenset[AnsweredQuestion], question: str = ""
) -> bool:
    """判定一条异步提醒作答是否命中同会话已采纳（「正」）提醒。"""

    return match_accepted_reply(call_id, index, question, accepted_questions) is not None


def replies_as_prompts(
    message: SessionMessage,
    accepted_questions: frozenset[AnsweredQuestion],
    *,
    answer_prefix: str,
    floor_messages: Sequence[SessionMessage] = (),
) -> tuple[SessionMessage, ...]:
    """把异步作答消息展开为逐题 PROMPT，并在命中已采纳提醒时应用 ``asked_at + 1us`` 与前轮因果时刻下限。"""

    indices = (
        message.answer_indices
        if len(message.answer_indices) == len(message.answers)
        else (None,) * len(message.answers)
    )
    matches = [
        match_accepted_reply(call_id, index, question, accepted_questions)
        for (call_id, question, _answer), index in zip(message.answers, indices, strict=True)
    ]
    occurred_at = message.occurred_at
    if any(match is not None for match in matches):
        floors = [item.occurred_at for item in floor_messages]
        floors.extend(match.asked_at for match in matches if match is not None and match.asked_at is not None)
        if floors:
            floor = max(floors)
            if occurred_at <= floor:
                occurred_at = floor + timedelta(microseconds=1)
    return tuple(
        SessionMessage(
            message.sequence,
            occurred_at,
            SessionMessageRole.PROMPT,
            f"{ACCEPTED_ANSWER_PREFIX if match is not None else answer_prefix}{' '.join(question.split())} → {' '.join(answer.split())}",
            tool_call_id=call_id,
            question_index=index,
        )
        for (call_id, question, answer), index, match in zip(message.answers, indices, matches, strict=True)
    )


def async_mid_turn_split(
    messages: Sequence[SessionMessage],
    index: int,
    message: SessionMessage,
    current: Sequence[SessionMessage],
    accepted_questions: frozenset[AnsweredQuestion],
    *,
    answer_prefix: str,
    wakes: Callable[[str], bool],
) -> tuple[SessionMessage, ...] | None:
    """Codex Desktop 异步作答落在 ``mid_turn=True``（同轮未开新 ``task_started`` 或跨批首条）且含已采纳提醒、
    随后有执行证据时，拆出独立 Task B 开头消息序列（确保 ``occurred_at > max(前轮时刻, asked_at)``）。"""

    if not accepted_questions or not message.answers:
        return None
    if current and message.sequence <= current[0].sequence:
        return None
    if not _has_post_answer_work(messages, index + 1, wakes):
        return None
    spoken = replies_as_prompts(message, accepted_questions, answer_prefix=answer_prefix, floor_messages=current)
    return spoken if any(item.content.startswith(ACCEPTED_ANSWER_PREFIX) for item in spoken) else None


def pi_not_shown_indices(messages: Sequence[SessionMessage], answer_prefix: str) -> dict[str, set[int]]:
    """收集 ``pi_ask_user_v1`` 结构化结果中标记为 ``not_shown`` 的题号，供从提问调用与作答里一并剥离。"""

    found: dict[str, set[int]] = {}
    for item in messages:
        if not item.tool_call_id:
            continue
        if item.role is SessionMessageRole.TOOL_RESULT:
            body = item.content
        elif item.role is SessionMessageRole.PROMPT and item.content.startswith(answer_prefix):
            body = item.content[len(answer_prefix) :]
        else:
            continue
        try:
            parsed = json.loads(body)
        except ValueError:
            continue
        if not isinstance(parsed, dict) or parsed.get("format") != "pi_ask_user_v1":
            continue
        rows = parsed.get("rows")
        if not isinstance(rows, list):
            continue
        hidden = {
            row["index"]
            for row in rows
            if isinstance(row, dict)
            and row.get("status") == "not_shown"
            and isinstance(row.get("index"), int)
            and not isinstance(row.get("index"), bool)
        }
        if hidden:
            found.setdefault(item.tool_call_id, set()).update(hidden)
    return found


def strip_pi_structured_rows(
    rows: list[object], entries: Sequence[AnsweredQuestion], dropped_ids: set[str]
) -> str | None:
    """从 ``pi_ask_user_v1`` 的 ``rows`` 里剔除已按固定选项处理的提醒与从未展示的题，留下其余已展示业务题。"""

    drop_indices = {entry.index for entry in entries if entry.index is not None}
    lines: list[str] = []
    removed = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        idx, row_id, status = row.get("index"), row.get("id"), row.get("status")
        if status == "not_shown" or idx in drop_indices or (isinstance(row_id, str) and row_id in dropped_ids):
            removed = True
            continue
        q = row.get("question")
        if not isinstance(q, str) or not q.strip():
            continue
        if status == "answered" and isinstance(row.get("answer"), str):
            lines.append(f'"{q}"="{row["answer"]}"')
        elif status == "dismissed":
            lines.append(f'"{q}"="[已跳过]"')
    return None if not removed else "\n".join(lines)


def remove_json_answers(text: str, entries: Sequence[AnsweredQuestion], dropped_ids: set[str]) -> str | None:
    """Codex CLI（``answers: {id或题目: ...}``）、DSH 原 JSON（``answers: [{id, ...}]``）与 Pi 结构化的逐题剔除；不是这种 JSON 给 None。"""

    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    if isinstance(parsed, dict) and parsed.get("format") == "pi_ask_user_v1" and isinstance(parsed.get("rows"), list):
        return strip_pi_structured_rows(parsed["rows"], entries, dropped_ids)
    answers = parsed.get("answers") if isinstance(parsed, dict) else None
    texts = {" ".join(entry.question.split()) for entry in entries if entry.question and not entry.question_id}
    if isinstance(answers, dict):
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
        if not dropped_ids and not texts:
            return None
        kept_list = [
            row
            for row in answers
            if row.get("id") not in dropped_ids and " ".join(str(row.get("question") or "").split()) not in texts
        ]
    else:
        drop = {entry.index for entry in entries if entry.index is not None}
        kept_list = [row for idx, row in enumerate(answers) if idx not in drop]
    if len(kept_list) == len(answers):
        return None
    return "" if not kept_list else json.dumps({**parsed, "answers": kept_list}, ensure_ascii=False, sort_keys=True)


__all__ = [
    "ACCEPTED_ANSWERED_LABEL",
    "ACCEPTED_ANSWER_PREFIX",
    "POLARITIES",
    "AnsweredQuestion",
    "NoReminders",
    "PendingReminder",
    "ReminderFeedback",
    "ReminderResponse",
    "ScopedReminderFeedback",
    "accepted_split_opener",
    "async_mid_turn_split",
    "is_accepted_reply",
    "match_accepted_reply",
    "pi_not_shown_indices",
    "remove_json_answers",
    "replies_as_prompts",
    "strip_pi_structured_rows",
]
