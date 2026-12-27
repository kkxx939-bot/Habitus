"""提醒出口里一条请求的样子与它的状态文件（裁定 64、129、133）。

可取清单里的一行是 ``OpenRequest``；被宿主领走以后，``claims/<request_id>.json`` 是这条请求唯一的状态文件（``ClaimRecord``）：
现任与历任持有者、转写里实证的\"问到了\"（``asked``）、等着作答的提问调用（``bindings``）、他的回应（``responses``）、最早一条
关掉它的回应的时刻（``closed_at``）、还没写进流水的审计事件（``pending_events``）、模型判出、等这一轮记录落定再写的回应
（``staged``）。旧格式的文件缺这些栏时按空值读。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from habitus.foresight.errors import ForesightError
from habitus.foundation.ids import canonical_path_identity, canonical_text_identity

#: 关掉一条提醒的回应方向（「中」不关，裁定 133）。
CLOSING_POLARITIES = frozenset({"正", "负", "已做"})


@dataclass(frozen=True)
class OpenRequest:
    """可取清单里的一行：一条请求的身份、类、话、最晚时限、形成时刻、档、日子与是哪一支；``daily_limit`` 是这件事一天最多问几次
    （白天判发布时带上，领取时按它给新请求留名额；直接给的清单可以不带）；``confidence`` 是该段首次到线时冻结的把握，供出口排序。"""

    request_id: str
    kind_token: str
    text: str
    deadline: datetime
    formed_at: datetime
    level: int
    day: date
    #: 这条请求是哪一支的（传输状态写进那一支的目录）。
    lane: str
    daily_limit: int | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        for label in ("request_id", "kind_token", "text", "lane"):
            if not getattr(self, label):
                raise ForesightError(f"open request {label} must be non-empty text")
        for label in ("deadline", "formed_at"):
            value = getattr(self, label)
            if value.utcoffset() is None:
                raise ForesightError(f"open request {label} must be a timezone-aware datetime")
        if isinstance(self.day, datetime):
            raise ForesightError("open request day must be a date")
        if self.confidence is not None:
            if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
                raise ForesightError("open request confidence must be a finite float in [0.0, 1.0]")
            score = float(self.confidence)
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ForesightError("open request confidence must be a finite float in [0.0, 1.0]")
            object.__setattr__(self, "confidence", score)

    @property
    def topic(self) -> tuple[str, date, str]:
        """同一支、同一天、同一件事。"""

        return (self.lane, self.day, self.kind_token)


@dataclass
class Holder:
    host: str
    session: str
    claimed_at: datetime
    lease_until: datetime
    #: 进历任之后为什么不再持有：租约过期（可续租、``claimed_at`` 不变）。
    ended: str | None = None


@dataclass
class Asked:
    """转写里实证 agent 把这条提醒问出口了：问的时刻（提问调用的时刻）、看到的时刻、哪个宿主哪场会话哪次调用的第几题。"""

    asked_at: datetime
    observed_at: datetime
    host: str
    session: str
    call_id: str
    question_index: int
    question_text: str
    #: \"说了\"的流水里补上这一行没有（两步提交：先落状态、再补流水）。
    said_projected: bool = False


@dataclass(frozen=True)
class Binding:
    """一次还在等结果的提问调用里，问的就是这条提醒的那一题；``call_questions`` 是这次调用的全部题（题号、题文、题目身份），
    ``tool`` 是提问工具名，``options`` 是这一题实际提供的选项（旧文件缺省为空）。"""

    host: str
    session: str
    call_id: str
    question_index: int
    question_id: str | None
    question_text: str
    replies_later: bool
    called_at: datetime
    call_questions: tuple[tuple[int, str, str | None], ...] = ()
    tool: str = ""
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class Response:
    """他对这条提醒的一次回应：固定选项（``option``）或模型判出（``model``）。"""

    event_id: str
    polarity: str
    source: str
    at: datetime
    observed_at: datetime
    turn_key: str | None = None
    call_id: str | None = None
    question_index: int | None = None
    question_id: str | None = None
    single_question: bool = False
    question_text: str = ""


@dataclass(frozen=True)
class Staged:
    """模型判出、要等这一轮记录落定再写的回应。"""

    turn_key: str
    polarity: str
    at: datetime


@dataclass
class ClaimRecord:
    request: OpenRequest
    kind: str
    holder: Holder | None = None
    history: list[Holder] = field(default_factory=list)
    asked: Asked | None = None
    bindings: list[Binding] = field(default_factory=list)
    responses: list[Response] = field(default_factory=list)
    closed_at: datetime | None = None
    pending_events: list[dict[str, Any]] = field(default_factory=list)
    expired_recorded: bool = False
    staged: list[Staged] = field(default_factory=list)

    @property
    def holders(self) -> list[Holder]:
        return ([] if self.holder is None else [self.holder]) + self.history

    def held_by(self, session: str, host: str | None = None) -> bool:
        """有持有者，且全都是这场会话（``host`` 给了也要是这个宿主）。"""

        holders = self.holders
        return bool(holders) and all(
            same_session(item.session, session) and (host is None or item.host == host) for item in holders
        )

    def unsettled(self) -> bool:
        return bool(self.pending_events) or (self.asked is not None and not self.asked.said_projected)


def same_session(left: str, right: str) -> bool:
    """两个会话身份是不是同一场（与会话 lane 的轮身份同一个归一口径；不能当路径段的退回文字归一）。"""

    return _session_identity(left) == _session_identity(right)


def _session_identity(value: str) -> str:
    try:
        return canonical_path_identity(value, "session")
    except ValueError:
        return canonical_text_identity(value, "session") if value.strip() else value


# ── 编解码 ───────────────────────────────────────────────────────────────


def encode_request(row: OpenRequest) -> dict[str, Any]:
    encoded: dict[str, Any] = {
        "request_id": row.request_id,
        "kind_token": row.kind_token,
        "text": row.text,
        "deadline": row.deadline.isoformat(),
        "formed_at": row.formed_at.isoformat(),
        "level": row.level,
        "day": row.day.isoformat(),
        "lane": row.lane,
    }
    if row.daily_limit is not None:
        encoded["daily_limit"] = row.daily_limit
    if row.confidence is not None:
        encoded["confidence"] = row.confidence
    return encoded


def decode_request(raw: Mapping[str, Any]) -> OpenRequest:
    try:
        limit = raw.get("daily_limit")
        raw_confidence = raw.get("confidence")
        if raw_confidence is not None and (
            isinstance(raw_confidence, bool) or not isinstance(raw_confidence, (int, float))
        ):
            raise ForesightError("open request confidence must be a finite float in [0.0, 1.0]")
        return OpenRequest(
            str(raw["request_id"]),
            str(raw["kind_token"]),
            str(raw["text"]),
            datetime.fromisoformat(str(raw["deadline"])),
            datetime.fromisoformat(str(raw["formed_at"])),
            int(raw["level"]),
            date.fromisoformat(str(raw["day"])),
            str(raw["lane"]),
            None if limit is None else int(limit),
            None if raw_confidence is None else float(raw_confidence),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ForesightError(f"open request row is malformed: {exc}") from exc


def _encode_holder(holder: Holder) -> dict[str, Any]:
    return {
        "host": holder.host,
        "session": holder.session,
        "claimed_at": holder.claimed_at.isoformat(),
        "lease_until": holder.lease_until.isoformat(),
        "ended": holder.ended,
    }


def _decode_holder(raw: Mapping[str, Any]) -> Holder:
    return Holder(
        str(raw["host"]),
        str(raw["session"]),
        datetime.fromisoformat(str(raw["claimed_at"])),
        datetime.fromisoformat(str(raw["lease_until"])),
        None if raw.get("ended") is None else str(raw["ended"]),
    )


def _encode_asked(asked: Asked) -> dict[str, Any]:
    return {
        "asked_at": asked.asked_at.isoformat(),
        "observed_at": asked.observed_at.isoformat(),
        "host": asked.host,
        "session": asked.session,
        "call_id": asked.call_id,
        "question_index": asked.question_index,
        "question_text": asked.question_text,
        "said_projected": asked.said_projected,
    }


def _decode_asked(raw: Mapping[str, Any]) -> Asked:
    return Asked(
        datetime.fromisoformat(str(raw["asked_at"])),
        datetime.fromisoformat(str(raw["observed_at"])),
        str(raw["host"]),
        str(raw["session"]),
        str(raw["call_id"]),
        int(raw["question_index"]),
        str(raw["question_text"]),
        bool(raw.get("said_projected", False)),
    )


def _encode_binding(item: Binding) -> dict[str, Any]:
    return {
        "host": item.host,
        "session": item.session,
        "call_id": item.call_id,
        "question_index": item.question_index,
        "question_id": item.question_id,
        "question_text": item.question_text,
        "replies_later": item.replies_later,
        "called_at": item.called_at.isoformat(),
        "call_questions": [list(question) for question in item.call_questions],
        "tool": item.tool,
        "options": list(item.options),
    }


def _decode_binding(raw: Mapping[str, Any]) -> Binding:
    identity = raw.get("question_id")
    raw_options = raw.get("options", ())
    options = tuple(str(opt) for opt in raw_options) if isinstance(raw_options, list | tuple) else ()
    return Binding(
        str(raw["host"]),
        str(raw["session"]),
        str(raw["call_id"]),
        int(raw["question_index"]),
        None if identity is None else str(identity),
        str(raw["question_text"]),
        bool(raw.get("replies_later", False)),
        datetime.fromisoformat(str(raw["called_at"])),
        tuple(
            (int(index), str(text), None if ident is None else str(ident))
            for index, text, ident in raw.get("call_questions", [])
        ),
        str(raw.get("tool", "")),
        options,
    )


def _encode_response(item: Response) -> dict[str, Any]:
    encoded: dict[str, Any] = {
        "event_id": item.event_id,
        "polarity": item.polarity,
        "source": item.source,
        "at": item.at.isoformat(),
        "observed_at": item.observed_at.isoformat(),
        "turn_key": item.turn_key,
        "call_id": item.call_id,
        "question_index": item.question_index,
    }
    if item.question_id is not None:
        encoded["question_id"] = item.question_id
    if item.single_question:
        encoded["single_question"] = True
    if item.question_text:
        encoded["question_text"] = item.question_text
    return encoded


def _decode_response(raw: Mapping[str, Any]) -> Response:
    index = raw.get("question_index")
    qid = raw.get("question_id")
    qtext = raw.get("question_text")
    return Response(
        str(raw["event_id"]),
        str(raw["polarity"]),
        str(raw["source"]),
        datetime.fromisoformat(str(raw["at"])),
        datetime.fromisoformat(str(raw["observed_at"])),
        None if raw.get("turn_key") is None else str(raw["turn_key"]),
        None if raw.get("call_id") is None else str(raw["call_id"]),
        None if index is None else int(index),
        None if qid is None else str(qid),
        bool(raw.get("single_question", False)),
        qtext if isinstance(qtext, str) else "",
    )


def encode_claim(claim: ClaimRecord) -> dict[str, Any]:
    return {
        "record": "claim",
        "request": encode_request(claim.request),
        "kind": claim.kind,
        "holder": None if claim.holder is None else _encode_holder(claim.holder),
        "history": [_encode_holder(item) for item in claim.history],
        "asked": None if claim.asked is None else _encode_asked(claim.asked),
        "bindings": [_encode_binding(item) for item in claim.bindings],
        "responses": [_encode_response(item) for item in claim.responses],
        "closed_at": None if claim.closed_at is None else claim.closed_at.isoformat(),
        "pending_events": [dict(item) for item in claim.pending_events],
        "expired_recorded": claim.expired_recorded,
        "staged": [
            {"turn_key": item.turn_key, "polarity": item.polarity, "at": item.at.isoformat()} for item in claim.staged
        ],
    }


def decode_claim(raw: Mapping[str, Any]) -> ClaimRecord | None:
    """读不出（旧栏坏了、新栏形状不对）给 None：出口清扫时删掉、计入观测。"""

    try:
        holder, asked, closed = raw.get("holder"), raw.get("asked"), raw.get("closed_at")
        history = raw.get("history", [])
        return ClaimRecord(
            decode_request(raw["request"]),
            str(raw["kind"]),
            None if holder is None else _decode_holder(holder),
            [_decode_holder(item) for item in history] if isinstance(history, list) else [],
            None if asked is None else _decode_asked(asked),
            [_decode_binding(item) for item in raw.get("bindings", [])],
            [_decode_response(item) for item in raw.get("responses", [])],
            None if closed is None else datetime.fromisoformat(str(closed)),
            [dict(item) for item in raw.get("pending_events", [])],
            bool(raw.get("expired_recorded", False)),
            [
                Staged(str(item["turn_key"]), str(item["polarity"]), datetime.fromisoformat(str(item["at"])))
                for item in raw.get("staged", [])
            ],
        )
    except (KeyError, TypeError, ValueError, AttributeError, ForesightError):
        return None


__all__ = [
    "CLOSING_POLARITIES",
    "Asked",
    "Binding",
    "ClaimRecord",
    "Holder",
    "OpenRequest",
    "Response",
    "Staged",
    "decode_claim",
    "decode_request",
    "encode_claim",
    "encode_request",
    "same_session",
]
