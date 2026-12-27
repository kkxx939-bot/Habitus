"""转写里的提问证据 → 取走记录的状态迁移（裁定 133）。

一题算问的是某条提醒，三样同时满足：这一题带了至少两个不同的固定选项；规范化后的题文和这条请求的话一字不差；这场会话
（宿主 + 归一会话身份）领着的、还在补证窗口里、没问到、提问不晚于最晚时限的请求里，题文对得上的恰好一条。同一次调用里两题
都对上同一条的不猜。不按类名、子串、\"只剩一条\"去配。

对上的题先记成等结果的提问（``bindings``，提问与结果可能分两批到）；结果到了按宿主逐题认：报错或被取消的不算问到、丢掉这次
提问；问到了记\"问到了\"（问的时刻是提问调用的时刻）；作答恰好是一个固定选项就记一次回应。Codex Desktop 的作答晚些以一条
人说的话回来，按（调用, 题号）认。
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from datetime import datetime, timedelta

from habitus.pre.conversation.messages import ConversationToolResultStatus
from habitus.pre.conversation.question_evidence import (
    BoundQuestion,
    EnvelopeQuestionEvidence,
    ObservedAsyncReply,
    ObservedQuestionCall,
    ObservedToolResult,
    answer_polarity,
    extract_question_answers,
    normalize_question_text,
)
from habitus.runtime.foresight_claims import Asked, Binding, ClaimRecord, Holder, Response, same_session
from habitus.runtime.foresight_feedback import RETENTION, add_response, confirm_asked, option_event_id

_FAILED = (ConversationToolResultStatus.ERROR, ConversationToolResultStatus.CANCELLED)
#: 同宿主钟下，容忍整数秒截断导致提问时刻比首次领取略早的误差。
_CLAIM_CLOCK_SLACK = timedelta(seconds=2)
#: 临近午夜领取后、跨零点完成提问或宿主时钟略快于服务端时，按宿主钟容忍的最晚提问宽限（同 30 分钟租约）。
_POST_CLAIM_GRACE = timedelta(minutes=30)
#: 合法跨批工具结果可能缺工具名（记为 None 或 ``"unknown"``）的协议（DSH 适配器显式允许孤儿结果）。
_UNMATCHED_RESULT_PROTOCOLS = frozenset({"dsh"})


def apply_evidence(
    claims: Sequence[ClaimRecord],
    evidence: EnvelopeQuestionEvidence,
    *,
    now: datetime,
    existing_said: Collection[str] = (),
) -> list[ClaimRecord]:
    """把一份会话源里的提问证据记到这场会话领着的请求上，返回状态变了的那几条（调用方落盘、补齐）。

    升级前旧口径已写进 ``said`` 流水且 ``asked is None`` 的存量请求只读忽略，绝不新建绑定或反补 ``asked``。"""

    host = evidence.host
    if host is None:
        return []
    session = evidence.conversation_id
    said_ids = frozenset(existing_said)
    mine = [
        claim
        for claim in claims
        if _holders_for(claim, session, host) and not (claim.asked is None and claim.request.request_id in said_ids)
    ]
    changed: dict[str, ClaimRecord] = {}
    for call in evidence.calls:
        for claim in _bind(mine, call, host, session, now):
            changed[claim.request.request_id] = claim
    for result in evidence.results:
        for claim in _result(mine, result, evidence.protocol, now):
            changed[claim.request.request_id] = claim
    for reply in evidence.replies:
        for claim in _reply(mine, reply, now):
            changed[claim.request.request_id] = claim
    return list(changed.values())


def _bind(
    mine: Sequence[ClaimRecord], call: ObservedQuestionCall, host: str, session: str, now: datetime
) -> list[ClaimRecord]:
    owned = {(item.call_id, item.question_index) for claim in mine for item in claim.bindings} | {
        (claim.asked.call_id, claim.asked.question_index) for claim in mine if claim.asked is not None
    }
    eligible = [
        claim
        for claim in mine
        if claim.asked is None
        and now < claim.request.deadline + RETENTION
        and _in_claim_window(claim, session, host, call.called_at)
    ]
    matched: dict[str, list[int]] = {}
    for position, question in enumerate(call.questions):
        if question.fixed_options < 2 or (call.call_id, question.index) in owned:
            continue
        found = _match_question(eligible, question.question_id, question.text, session=session, host=host)
        if len(found) == 1:
            matched.setdefault(found[0].request.request_id, []).append(position)
    bound: list[ClaimRecord] = []
    siblings = tuple((item.index, item.text, item.question_id) for item in call.questions)
    for claim in mine:
        positions = matched.get(claim.request.request_id, [])
        if len(positions) != 1:
            continue  # 没对上，或同一次调用里两题都对上它：不猜
        question = call.questions[positions[0]]
        if any(item.call_id == call.call_id and item.question_index == question.index for item in claim.bindings):
            continue
        claim.bindings.append(
            Binding(
                host, session, call.call_id, question.index, question.question_id, question.text,
                call.replies_later, call.called_at, siblings, call.tool, question.options,
            )
        )  # fmt: skip
        bound.append(claim)
    return bound


_REQUEST_ID_LIKE = re.compile(r"^[a-z0-9]+[._\-\s]\d{8}[._\-\s].+", re.IGNORECASE)


def _canonical_snake_request_id(value: str) -> str:
    return value.strip().replace(".", "_").replace("-", "_").lower()


def _looks_like_request_id(question_id: str, eligible: Sequence[ClaimRecord]) -> bool:
    stripped = question_id.strip()
    if _REQUEST_ID_LIKE.fullmatch(stripped):
        return True
    collapsed = re.sub(r"[^a-z0-9]+", "_", stripped.lower()).strip("_")
    return bool(collapsed) and any(
        _canonical_snake_request_id(claim.request.request_id) == collapsed for claim in eligible
    )


def _match_question(
    eligible: Sequence[ClaimRecord],
    question_id: str | None,
    question_text: str,
    *,
    session: str,
    host: str,
) -> list[ClaimRecord]:
    if question_id:
        by_id = [claim for claim in eligible if claim.request.request_id == question_id]
        if by_id or host == "pi":
            return by_id
        if host == "codex" and _looks_like_request_id(question_id, eligible):
            if not re.fullmatch(r"[a-z0-9_]{6,}", question_id):
                return []
            verbatim = question_text.strip()
            return [
                claim
                for claim in eligible
                if _canonical_snake_request_id(claim.request.request_id) == question_id
                and bool(verbatim)
                and claim.request.text.strip() == verbatim
            ]
    wanted = normalize_question_text(question_text)
    if not wanted:
        return []
    found = [claim for claim in eligible if normalize_question_text(claim.request.text) == wanted]
    if len(found) > 1:
        # 同会话旧租约过期后重签 r2：多条候选中恰有 1 条仍由本会话活跃持有时优先归属该条；同会话多条同时活跃仍判歧义
        active = [
            claim
            for claim in found
            if claim.holder is not None and same_session(claim.holder.session, session) and claim.holder.host == host
        ]
        if len(active) == 1:
            return active
    return found


def _result(mine: Sequence[ClaimRecord], result: ObservedToolResult, protocol: str, now: datetime) -> list[ClaimRecord]:
    changed: list[ClaimRecord] = []
    for claim in mine:
        bindings = [item for item in claim.bindings if item.call_id == result.call_id]
        if not bindings:
            continue
        binding = bindings[0]
        if not _tool_matches(binding, result, protocol):
            continue
        questions = [
            BoundQuestion(index, text, ident, binding.options if index == binding.question_index else ())
            for index, text, ident in binding.call_questions
        ] or [BoundQuestion(binding.question_index, binding.question_text, binding.question_id, binding.options)]
        outcomes = extract_question_answers(
            protocol, questions, result.content, result.status, replies_later=binding.replies_later
        )
        outcome = outcomes.get(binding.question_index)
        if outcome is None or not outcome.displayed:
            if result.status in _FAILED or outcome is not None:
                claim.bindings = [item for item in claim.bindings if item.call_id != result.call_id]
                changed.append(claim)
            continue
        touched = confirm_asked(claim, _asked(binding, now))
        if outcome.polarity is not None:
            touched = (
                _respond(claim, binding, outcome.polarity, result.occurred_at, now, answer_key=outcome.answer_key)
                or touched
            )
        if touched:
            changed.append(claim)
    return changed


def _holders_for(claim: ClaimRecord, session: str, host: str) -> list[Holder]:
    return [holder for holder in claim.holders if same_session(holder.session, session) and holder.host == host]


def _in_claim_window(claim: ClaimRecord, session: str, host: str, called_at: datetime) -> bool:
    holders = _holders_for(claim, session, host)
    if not holders:
        return False
    first_claimed = min(holder.claimed_at for holder in holders)
    latest_claimed = max(holder.claimed_at for holder in holders)
    return (
        first_claimed - _CLAIM_CLOCK_SLACK
        <= called_at
        <= max(claim.request.deadline, latest_claimed) + _POST_CLAIM_GRACE
    )


def _tool_matches(binding: Binding, result: ObservedToolResult, protocol: str) -> bool:
    if not binding.tool or result.tool_name == binding.tool:
        return True
    return protocol in _UNMATCHED_RESULT_PROTOCOLS and result.tool_name in (None, "unknown")


def _reply(mine: Sequence[ClaimRecord], reply: ObservedAsyncReply, now: datetime) -> list[ClaimRecord]:
    changed: list[ClaimRecord] = []
    for claim in mine:
        binding = next((item for item in claim.bindings if _answers(item, reply)), None)
        if binding is None:
            continue
        touched = confirm_asked(claim, _asked(binding, now))
        polarity = answer_polarity(reply.answer, binding.options)
        if polarity is not None:
            touched = _respond(claim, binding, polarity, reply.occurred_at, now) or touched
        if touched:
            changed.append(claim)
    return changed


def _answers(binding: Binding, reply: ObservedAsyncReply) -> bool:
    if not binding.replies_later or binding.call_id != reply.call_id:
        return False
    if reply.index_explicit:
        return binding.question_index == reply.index
    return len(binding.call_questions) <= 1  # 没写题号：只有一题的调用才认


def _asked(binding: Binding, now: datetime) -> Asked:
    return Asked(
        binding.called_at,
        now,
        binding.host,
        binding.session,
        binding.call_id,
        binding.question_index,
        binding.question_text,
    )


def _respond(
    claim: ClaimRecord,
    binding: Binding,
    polarity: str,
    at: datetime,
    now: datetime,
    *,
    answer_key: str | None = None,
) -> bool:
    effective_qid = answer_key if answer_key is not None else binding.question_id
    response = Response(
        option_event_id(claim.request.request_id, binding.call_id, binding.question_index),
        polarity,
        "option",
        at,
        now,
        call_id=binding.call_id,
        question_index=binding.question_index,
        question_id=effective_qid,
        single_question=len(binding.call_questions) <= 1,
        question_text=binding.question_text,
    )
    return add_response(claim, response, host=binding.host, session=binding.session)


__all__ = ["apply_evidence"]
