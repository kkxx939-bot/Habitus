"""从一份会话源里取出\"agent 用宿主的提问工具问过什么、宿主回了什么、他点了什么\"（裁定 133）。

只做协议层的结构解析，不认识提醒、出口与行为侧：哪一题是哪条提醒、算不算问到了由调用方（提醒出口）定。

- 提问调用（``ObservedQuestionCall``）：工具名在这个协议声明的提问工具里的 ``TOOL_CALL``；参数里 ``questions[]`` 的每一题按
  声明的 ``title_key`` 取题文，另取题号（在数组里的位置）、可选的 ``id`` 与选项（字符串或 ``{label}``）。
- 工具结果（``ObservedToolResult``）：这一批里全部工具结果都留着，作答可能和提问分两批到（调用方按 call_id 查自己记下的提问）。
- 异步作答（``ObservedAsyncReply``）：人说的话里 ``<send_user_message_question_reply>`` 的每一题，只收这个协议里作答晚到的
  提问工具的。

``extract_question_answers`` 按宿主把一次同步提问的结果拆成逐题的\"问到了没有、点的是不是固定选项\"：只有单选、且作答和固定选项
一字不差才给方向，别的（自由作答、多选、自填）都不给，交给模型去判。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from habitus.pre.conversation.adapters import ConversationAdapterRegistry
from habitus.pre.conversation.messages import (
    ConversationBatch,
    ConversationMessage,
    ConversationMessageRole,
    ConversationToolResultStatus,
)
from habitus.pre.conversation.questions import QuestionTool, parse_question_replies

#: 提醒提问的四个固定选项（所有宿主一样，裁定 64、91）。
FIXED_OPTIONS = ("现在就做", "这次不用", "知道了", "已经做过了")
#: 固定选项 → 回应的方向（「中」不关掉这条提醒，其余三个关掉）。
OPTION_POLARITY = {"现在就做": "正", "这次不用": "负", "知道了": "中", "已经做过了": "已做"}

#: 宿主把同步提问的作答包起来的开头与结尾（Claude Code、ZCode、OpenCode 的原输出）。
_ANSWER_HEADS = ("Your questions have been answered:", "User has answered your questions:")
_ANSWER_TAIL = ". You can now continue"
_PI_STRUCTURED_FORMAT = "pi_ask_user_v1"
_QUOTE_PAIRS = (("『", "』"), ("「", "」"), ('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("《", "》"))
_TRAILING_PUNCTUATION = "？?。！!.~～…"


class _Envelope(Protocol):
    """会话源信封里这里用得到的三样（``ConversationSourceEnvelope`` 按结构对上）。"""

    @property
    def protocol(self) -> str: ...

    @property
    def conversation_id(self) -> str: ...

    @property
    def batch(self) -> ConversationBatch: ...


@dataclass(frozen=True)
class AskedQuestion:
    """一次提问调用里的一题：题号（在 ``questions[]`` 里的位置）、题文原样、可选的题目身份、选项。"""

    index: int
    text: str
    question_id: str | None
    options: tuple[str, ...]

    @property
    def fixed_options(self) -> int:
        """带了几个不同的固定选项。"""

        return len(set(self.options) & set(FIXED_OPTIONS))


@dataclass(frozen=True)
class ObservedQuestionCall:
    call_id: str
    tool: str
    replies_later: bool
    called_at: datetime
    questions: tuple[AskedQuestion, ...]


@dataclass(frozen=True)
class ObservedToolResult:
    call_id: str
    tool_name: str | None
    status: ConversationToolResultStatus
    occurred_at: datetime
    content: object


@dataclass(frozen=True)
class ObservedAsyncReply:
    call_id: str
    index: int
    index_explicit: bool
    question: str
    answer: str
    occurred_at: datetime


@dataclass(frozen=True)
class EnvelopeQuestionEvidence:
    """一份会话源里和提问有关的全部事实；``host`` 是协议声明的宿主（通用协议是 None）。"""

    protocol: str
    host: str | None
    conversation_id: str
    calls: tuple[ObservedQuestionCall, ...]
    results: tuple[ObservedToolResult, ...]
    replies: tuple[ObservedAsyncReply, ...]

    @property
    def empty(self) -> bool:
        return not (self.calls or self.results or self.replies)


@dataclass(frozen=True)
class BoundQuestion:
    """调用方记下的、某次提问调用里的一题（题号、题文原样、可选的题目身份与实际提供的选项）。"""

    index: int
    text: str
    question_id: str | None = None
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class QuestionAnswerOutcome:
    """一题的结果：宿主确实把它摆到了他面前（``displayed``），以及他点的固定选项对应的方向（没有就是 None）。
    ``answer_key`` 为结构化字典作答中实际命中的键（供记账与材料剥离共用同一归属，不参与旧等值断言）。"""

    displayed: bool
    polarity: str | None = None
    answer_key: str | None = field(default=None, compare=False)


def normalize_question_text(text: str) -> str:
    """比题文时的轻量规范化：去首尾空白、去成对的外层引号/书名号、剥句末中英文标点、折叠连续空白。"""

    value = text.strip()
    while value:
        previous = value
        value = value.rstrip(_TRAILING_PUNCTUATION).strip()
        for left, right in _QUOTE_PAIRS:
            if len(value) >= len(left) + len(right) and value.startswith(left) and value.endswith(right):
                value = value[len(left) : len(value) - len(right)].strip()
                break
        if value == previous:
            break
    return " ".join(value.split())


def extract_question_evidence(
    envelope: _Envelope, *, registry: ConversationAdapterRegistry | None = None
) -> EnvelopeQuestionEvidence:
    registry = registry if registry is not None else ConversationAdapterRegistry.with_builtins()
    tools = {tool.tool: tool for tool in registry.question_tools(envelope.protocol)}
    later = {name for name, tool in tools.items() if tool.replies_later}
    calls: list[ObservedQuestionCall] = []
    results: list[ObservedToolResult] = []
    replies: list[ObservedAsyncReply] = []
    for message in envelope.batch.messages:
        if message.role is ConversationMessageRole.TOOL_CALL and message.tool_name in tools:
            found = _question_call(message, tools[message.tool_name])
            if found is not None:
                calls.append(found)
        elif message.role is ConversationMessageRole.TOOL_RESULT and message.tool_call_id:
            status = message.tool_status or ConversationToolResultStatus.UNKNOWN
            results.append(
                ObservedToolResult(
                    message.tool_call_id, message.tool_name, status, message.occurred_at, message.content
                )
            )
        elif message.role is ConversationMessageRole.PROMPT and later and isinstance(message.content, str):
            replies.extend(_async_replies(message, later))
    return EnvelopeQuestionEvidence(
        envelope.protocol,
        registry.host(envelope.protocol),
        envelope.conversation_id,
        tuple(calls),
        tuple(results),
        tuple(replies),
    )


def _question_call(message: ConversationMessage, tool: QuestionTool) -> ObservedQuestionCall | None:
    arguments = _json_object(message.content)
    questions = arguments.get("questions") if arguments is not None else None
    if message.tool_call_id is None or not isinstance(questions, list | tuple):
        return None
    asked: list[AskedQuestion] = []
    for index, item in enumerate(questions):
        text = item.get(tool.title_key) if isinstance(item, Mapping) else None
        if not isinstance(text, str) or not text.strip():
            continue
        identity = item.get("id")
        asked.append(
            AskedQuestion(index, text, identity if isinstance(identity, str) and identity else None, _options(item))
        )
    if not asked:
        return None
    return ObservedQuestionCall(message.tool_call_id, tool.tool, tool.replies_later, message.occurred_at, tuple(asked))


def _options(item: Mapping[str, object]) -> tuple[str, ...]:
    raw = item.get("options")
    if not isinstance(raw, list | tuple):
        return ()
    found: list[str] = []
    for option in raw:
        label = option.get("label") if isinstance(option, Mapping) else option
        if isinstance(label, str) and label.strip():
            found.append(label.strip())
    return tuple(found)


def _async_replies(message: ConversationMessage, later: set[str]) -> list[ObservedAsyncReply]:
    return [
        ObservedAsyncReply(
            reply.call_id, reply.index, reply.index_explicit, reply.question, reply.answer, message.occurred_at
        )
        for reply in parse_question_replies(message.content)
        if reply.tool in later and reply.index >= 0
    ]


def extract_question_answers(
    protocol: str,
    call_questions: Sequence[BoundQuestion],
    result_content: object,
    tool_status: ConversationToolResultStatus,
    *,
    replies_later: bool = False,
) -> dict[int, QuestionAnswerOutcome]:
    """一次提问调用的工具结果 → 逐题结果。``protocol`` 只是给读的人看是哪个宿主：几种宿主的结果形状互不冲突，按形状认。

    报错或被取消的结果不算问到；作答晚到的提问工具结果只说\"收到了\"，算问到、没有作答；同步提问的结果完成了、或状态不明但
    有内容（宿主没写状态）算问到，作答按结构化 JSON 或 ``\"<题目>\"=\"<作答>\"`` 逐题认。"""

    if tool_status in (ConversationToolResultStatus.ERROR, ConversationToolResultStatus.CANCELLED):
        return {item.index: QuestionAnswerOutcome(False) for item in call_questions}
    if replies_later:
        displayed = _displayed(result_content, tool_status, replies_later=True)
        return {item.index: QuestionAnswerOutcome(displayed) for item in call_questions}
    if protocol == "pi":
        pi_structured = _pi_structured_outcomes(call_questions, result_content)
        if pi_structured is not None:
            return pi_structured
    structured = _structured_answers_with_keys(call_questions, result_content)
    if structured is None:
        text_answers = _text_answers(call_questions, result_content)
        answers: dict[int, tuple[str | None, tuple[str, ...] | None]] = {
            idx: (None, val) for idx, val in text_answers.items()
        }
    else:
        answers = structured
    displayed = tool_status is ConversationToolResultStatus.COMPLETED or (
        _has_structured_answer(call_questions, result_content) if structured is not None else bool(answers)
    )
    if not displayed:
        return {item.index: QuestionAnswerOutcome(False) for item in call_questions}
    return {
        item.index: QuestionAnswerOutcome(
            True,
            _polarity(answers.get(item.index, (None, None))[1], item.options),
            answers.get(item.index, (None, None))[0],
        )
        for item in call_questions
    }


def _pi_structured_outcomes(
    call_questions: Sequence[BoundQuestion], content: object
) -> dict[int, QuestionAnswerOutcome] | None:
    """解析 Pi 部分 Esc 发射的 ``pi_ask_user_v1`` 结构化结果：按每行显式状态判定展示与极性，零文本分隔歧义。"""

    parsed = _json_object(content)
    if parsed is None or parsed.get("format") != _PI_STRUCTURED_FORMAT:
        return None
    rows = parsed.get("rows")
    if not isinstance(rows, list | tuple):
        return None
    by_index: dict[int, Mapping[str, object]] = {}
    for row in rows:
        if isinstance(row, Mapping) and isinstance(row.get("index"), int) and not isinstance(row.get("index"), bool):
            by_index[row["index"]] = row
    outcomes: dict[int, QuestionAnswerOutcome] = {}
    for item in call_questions:
        row = by_index.get(item.index)
        if row is None or (item.question_id is not None and row.get("id") != item.question_id):
            outcomes[item.index] = QuestionAnswerOutcome(False)
            continue
        status = row.get("status")
        if status == "not_shown":
            outcomes[item.index] = QuestionAnswerOutcome(False)
        elif status == "dismissed":
            outcomes[item.index] = QuestionAnswerOutcome(True, None)
        elif status == "answered":
            answer = row.get("answer")
            is_custom = row.get("custom") is True
            pol = None if is_custom or not isinstance(answer, str) else _polarity((answer.strip(),), item.options)
            outcomes[item.index] = QuestionAnswerOutcome(True, pol)
        else:
            outcomes[item.index] = QuestionAnswerOutcome(False)
    return outcomes


def answer_polarity(answer: str, options: Sequence[str] = ()) -> str | None:
    """一题的作答文字恰好是该题实际提供的某个固定选项时给它的方向（给出了 ``options`` 时不在其中的自由作答给 None）。"""

    text = answer.strip()
    if options and text not in options:
        return None
    return OPTION_POLARITY.get(text)


def _displayed(content: object, status: ConversationToolResultStatus, *, replies_later: bool) -> bool:
    if status in (ConversationToolResultStatus.ERROR, ConversationToolResultStatus.CANCELLED):
        return False
    if replies_later:
        parsed = _json_object(content)
        if parsed is not None and parsed.get("accepted") is False:
            return False
        if status is ConversationToolResultStatus.COMPLETED:
            return True
        return parsed is not None and parsed.get("accepted") is True
    return status is ConversationToolResultStatus.COMPLETED


def _has_structured_answer(questions: Sequence[BoundQuestion], content: object) -> bool:
    """状态为 ``UNKNOWN`` 时，只有真正匹配到至少一道受管提问的结构化作答载荷才算展示成功。"""

    parsed = _json_object(content)
    answers = parsed.get("answers") if parsed is not None else None
    if isinstance(answers, Mapping):
        return any(bool(_codex_answer_with_key(answers, item, questions)[1]) for item in questions)
    if not isinstance(answers, list | tuple):
        return False
    if all(isinstance(entry, Mapping) for entry in answers):
        by_id = {
            entry["id"]: entry
            for entry in answers
            if isinstance(entry, Mapping) and isinstance(entry.get("id"), str) and entry["id"]
        }
        return any(_dsh_has_answer(by_id.get(item.question_id)) for item in questions if item.question_id)
    ordered = sorted(questions, key=lambda item: item.index)
    return len(answers) == len(ordered) and any(bool(_labels(entry)) for entry in answers)


def _dsh_has_answer(entry: object) -> bool:
    if not isinstance(entry, Mapping):
        return False
    custom = entry.get("custom")
    if isinstance(custom, str) and custom.strip():
        return True
    return bool(_labels(entry.get("selected")))


def _polarity(answer: tuple[str, ...] | None, options: Sequence[str] = ()) -> str | None:
    if answer is None or len(answer) != 1:
        return None
    chosen = answer[0]
    if options and chosen not in options:
        return None
    return answer_polarity(chosen) if chosen in FIXED_OPTIONS else None


def _json_object(content: object) -> Mapping[str, object] | None:
    if isinstance(content, Mapping):
        return content
    if not isinstance(content, str):
        return None
    try:
        parsed = json.loads(content)
    except ValueError:
        return None
    return parsed if isinstance(parsed, Mapping) else None


def _structured_answers_with_keys(
    questions: Sequence[BoundQuestion], content: object
) -> dict[int, tuple[str | None, tuple[str, ...] | None]] | None:
    """JSON 形状的作答：DSH 的 ``answers[{id, selected, custom}]``、Codex CLI 的 ``answers{身份或题目: {answers: [...]}}`` 或按题号
    排的 ``answers[...]``。返回 ``index -> (实际命中的答案键, 标签元组)``；不是这几种形状给 None（再按文字认）。"""

    parsed = _json_object(content)
    answers = parsed.get("answers") if parsed is not None else None
    if isinstance(answers, Mapping):
        return {item.index: _codex_answer_with_key(answers, item, questions) for item in questions}
    if not isinstance(answers, list | tuple):
        return None
    if all(isinstance(entry, Mapping) for entry in answers):
        by_id = {
            entry["id"]: entry
            for entry in answers
            if isinstance(entry, Mapping) and isinstance(entry.get("id"), str) and entry["id"]
        }
        return {
            item.index: (
                item.question_id if item.question_id in by_id else None,
                _dsh_answer(by_id.get(item.question_id)),
            )
            for item in questions
            if item.question_id
        }
    ordered = sorted(questions, key=lambda item: item.index)
    if len(answers) != len(ordered):
        return {}
    return {item.index: (None, _labels(entry)) for item, entry in zip(ordered, answers, strict=True)}


def _codex_answer_with_key(
    answers: Mapping[str, object], item: BoundQuestion, questions: Sequence[BoundQuestion]
) -> tuple[str | None, tuple[str, ...] | None]:
    if (
        item.question_id is not None
        and item.question_id in answers
        and sum(1 for q in questions if q.question_id == item.question_id) == 1
    ):
        value = answers[item.question_id]
        return item.question_id, _labels(value.get("answers") if isinstance(value, Mapping) else value)
    other_ids = {q.question_id for q in questions if q.index != item.index and q.question_id is not None}
    wanted = normalize_question_text(item.text)
    if not wanted:
        return None, None
    keys = [str(key) for key in answers if key not in other_ids and normalize_question_text(str(key)) == wanted]
    if len(keys) != 1:
        return None, None
    siblings_claiming = sum(
        1
        for q in questions
        if q.index != item.index
        and not (q.question_id is not None and q.question_id in answers)
        and normalize_question_text(q.text) == wanted
    )
    if siblings_claiming > 0:
        return None, None
    matched_key = keys[0]
    value = answers[matched_key]
    return matched_key, _labels(value.get("answers") if isinstance(value, Mapping) else value)


def _dsh_answer(entry: object) -> tuple[str, ...] | None:
    if not isinstance(entry, Mapping):
        return None
    custom = entry.get("custom")
    if isinstance(custom, str) and custom.strip():
        return None  # 他自己填了话：交给模型
    return _labels(entry.get("selected"))


def _labels(value: object) -> tuple[str, ...] | None:
    if isinstance(value, str):
        return (value.strip(),)
    if not isinstance(value, list | tuple) or not all(isinstance(label, str) for label in value):
        return None
    return tuple(str(label).strip() for label in value)


_PAIR_SEPARATORS = ('", "', '"\n"', '"\r\n"')


def _text_answers(questions: Sequence[BoundQuestion], content: object) -> dict[int, tuple[str, ...] | None]:
    """``"<题目>"="<作答>"`` 形状的作答：从正文开头按题序与闭合引号后的边界（``, `` 或换行）严格切分，
    不扫进另一道业务题自由作答正文里伪造的 ``"<提醒>"="<选项>"``；同一次调用里两题原文一样或边界歧义就不认。"""

    if not isinstance(content, str):
        return {}
    ordered = sorted(questions, key=lambda item: item.index)
    if not ordered or len({item.text for item in ordered}) != len(ordered):
        return {}
    body = _unwrapped(content)
    start = next((idx for idx, item in enumerate(ordered) if body.startswith(f'"{item.text}"="')), None)
    if start is None:
        return {}
    found: dict[int, tuple[str, ...] | None] = {}
    idx = start
    pos = len(f'"{ordered[idx].text}"="')
    while True:
        next_hit = _next_boundary(body, pos, ordered, idx + 1)
        if next_hit is None:
            tail = body[pos:-1] if body[pos:].endswith('".') else body[pos:]
            if tail.endswith('"'):
                found[ordered[idx].index] = (tail[:-1],)
            return found
        if isinstance(next_hit, str):
            return {}
        next_idx, sep_pos, sep_len = next_hit
        found[ordered[idx].index] = (body[pos:sep_pos],)
        idx, pos = next_idx, sep_pos + sep_len


def _next_boundary(
    body: str, pos: int, ordered: Sequence[BoundQuestion], from_index: int
) -> tuple[int, int, int] | str | None:
    """从 ``pos`` 往后找下一道题的严格分隔边界（闭合引号 + ``, `` 或换行 + 下一题锚点）；同一题命中多处返回 ``"ambiguous"``。"""

    best: tuple[int, int, int] | None = None
    for candidate in range(from_index, len(ordered)):
        text = ordered[candidate].text
        hits: list[tuple[int, int]] = []
        for sep in _PAIR_SEPARATORS:
            needle = f'{sep}{text}"="'
            found_at = body.find(needle, pos)
            while found_at >= 0:
                hits.append((found_at, len(needle)))
                found_at = body.find(needle, found_at + 1)
        if len(hits) > 1:
            return "ambiguous"
        if len(hits) == 1:
            sep_pos, sep_len = hits[0]
            if best is None or sep_pos < best[1]:
                best = (candidate, sep_pos, sep_len)
            elif sep_pos == best[1]:
                return "ambiguous"
    return best


def _unwrapped(content: str) -> str:
    body = content.strip()
    for head in _ANSWER_HEADS:
        if body.startswith(head):
            body = body[len(head) :].strip()
            break
    tail = body.rfind(_ANSWER_TAIL)
    if tail >= 0:
        body = body[:tail].rstrip()
    return body


__all__ = [
    "FIXED_OPTIONS",
    "OPTION_POLARITY",
    "AskedQuestion",
    "BoundQuestion",
    "EnvelopeQuestionEvidence",
    "ObservedAsyncReply",
    "ObservedQuestionCall",
    "ObservedToolResult",
    "QuestionAnswerOutcome",
    "answer_polarity",
    "extract_question_answers",
    "extract_question_evidence",
    "normalize_question_text",
]
