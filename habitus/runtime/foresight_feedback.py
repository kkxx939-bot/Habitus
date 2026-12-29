"""提醒出口的单事实源与审计流水（裁定 133；全部方法在出口锁内调用）。

- ``OpenOpportunity``：白天判交给出口的待锚定机会；``FeedbackLog``：``<foresight_root>/<lane>/feedback/<day>.jsonl``。
- ``ClaimBook``：``claims/<request_id>.json`` 读写与两步提交（先写状态，再幂等补审计流水与"说了"流水），以及会话 lane 反馈口。
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from habitus.foresight.errors import ForesightError
from habitus.foundation.observability import ObservationStatus
from habitus.infrastructure.store.filesystem import DurablePathIntegrityError
from habitus.runtime.foresight_claims import (
    CLOSING_POLARITIES,
    Asked,
    ClaimRecord,
    OpenRequest,
    Response,
    Staged,
    decode_claim,
    encode_claim,
    same_session,
)
from habitus.runtime.foresight_outlet_ledgers import OutletStores
from habitus.runtime.foresight_said import SaidLine, SaidLog, append_line, read_regular_text

_IO_ERRORS = (OSError, DurablePathIntegrityError)

FEEDBACK_SCHEMA = "habitus.reminder_event/v1"
FEEDBACK_DIRECTORY = "feedback"
#: 过了最晚时限以后，取走记录再留多久等晚到的转写补证（跨午夜送达的提问与作答）。
RETENTION = timedelta(hours=24)

Observe = Callable[[ObservationStatus, str, Mapping[str, Any]], None]


@dataclass(frozen=True)
class OpenOpportunity:
    """白天判交来的一次机会：哪一支、哪一天、哪件事、话、最晚时限、到线的时刻、这一段开段的时刻、这件事一天最多问几次，以及此刻把握。"""

    lane: str
    day: date
    kind_token: str
    text: str
    deadline: datetime
    formed_at: datetime
    segment_started_at: datetime
    daily_limit: int | None
    level: int = 1
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.confidence is None:
            return
        if (
            self.confidence is True
            or self.confidence is False
            or not math.isfinite(self.confidence)
            or not 0.0 <= self.confidence <= 1.0
        ):
            raise ForesightError("open opportunity confidence must be a finite float in [0.0, 1.0]")
        object.__setattr__(self, "confidence", float(self.confidence))

    @property
    def topic(self) -> tuple[str, date, str]:
        return (self.lane, self.day, self.kind_token)


class FeedbackLog:
    """一支的审计流水（``root`` 是 ``<foresight_root>/<lane>``）。"""

    def __init__(self, root: str | Path, *, lane: str) -> None:
        self.root = Path(root)
        self.lane = lane
        self.directory = self.root / FEEDBACK_DIRECTORY

    def path(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}.jsonl"

    def event_ids(self, day: date) -> set[str]:
        return self._field_values(day, "event_id")

    def request_ids(self, day: date) -> set[str]:
        """那一天审计流水里已经出现过的全部 ``request_id``（用于防止重放/重启复用已发布序号）。"""

        return self._field_values(day, "request_id")

    def _read_field_values(self, day: date, field: str) -> tuple[set[str], bool]:
        text = read_regular_text(self.root, self.path(day), label="reminder events")
        if text is None:
            return set(), False
        found: set[str] = set()
        for raw in text.splitlines():
            try:
                payload = json.loads(raw)
            except ValueError:
                continue
            if isinstance(payload, dict) and isinstance(payload.get(field), str) and payload[field]:
                found.add(payload[field])
        return found, True

    def _field_values(self, day: date, field: str) -> set[str]:
        return self._read_field_values(day, field)[0]

    def append_missing(self, events: Iterable[Mapping[str, Any]]) -> int:
        """按 ``event_id`` 只记一次：每一天先读出已有的身份，没有的才加。"""

        added = 0
        known: dict[date, tuple[set[str], bool]] = {}
        for event in events:
            day = date.fromisoformat(str(event["day"]))
            if day not in known:
                known[day] = self._read_field_values(day, "event_id")
            seen, found = known[day]
            event_id = str(event["event_id"])
            if event_id in seen:
                continue
            data = (json.dumps(dict(event), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            append_line(
                self.root, self.path(day), data, label="reminder events",
                heal_tail=found, must_exist=found, require_empty=not found,
            )  # fmt: skip
            seen.add(event_id)
            known[day] = (seen, True)
            added += 1
        return added


def reminder_event(
    event: str,
    request: OpenRequest,
    *,
    occurred_at: datetime,
    observed_at: datetime,
    event_id: str | None = None,
    **facts: object,
) -> dict[str, Any]:
    """一行审计事实；没给的栏是 null。"""

    row: dict[str, Any] = {
        "schema": FEEDBACK_SCHEMA,
        "event_id": event_id or f"{request.request_id}:{event}",
        "event": event,
        "request_id": request.request_id,
        "lane": request.lane,
        "day": request.day.isoformat(),
        "word": request.kind_token,
        "occurred_at": occurred_at.isoformat(),
        "observed_at": observed_at.isoformat(),
    }
    for key in ("host", "session", "polarity", "source", "turn_key", "call_id", "question_index"):
        row[key] = facts.get(key)
    if facts.get("question_id") is not None:
        row["question_id"] = facts["question_id"]
    if isinstance(facts.get("question_text"), str) and facts["question_text"]:
        row["question_text"] = facts["question_text"]
    if facts.get("single_question") is True:
        row["single_question"] = True
    return row


def confirm_asked(claim: ClaimRecord, asked: Asked) -> bool:
    """记下\"问到了\"（只记第一次）：状态里 ``said_projected`` 为假，审计事件进待补。"""

    if claim.asked is not None:
        return False
    claim.asked = asked
    claim.pending_events.append(
        reminder_event(
            "asked",
            claim.request,
            occurred_at=asked.asked_at,
            observed_at=asked.observed_at,
            host=asked.host,
            session=asked.session,
            call_id=asked.call_id,
            question_index=asked.question_index,
        )
    )
    return True


def add_response(claim: ClaimRecord, response: Response, *, host: str | None, session: str | None) -> bool:
    """记一次回应（按 ``event_id`` 只记一次）；正、负、已做关掉这条提醒，``closed_at`` 取最早的那一次。"""

    if any(item.event_id == response.event_id for item in claim.responses):
        return False
    claim.responses.append(response)
    if response.polarity in CLOSING_POLARITIES and (claim.closed_at is None or response.at < claim.closed_at):
        claim.closed_at = response.at
    claim.pending_events.append(
        reminder_event(
            "responded",
            claim.request,
            occurred_at=response.at,
            observed_at=response.observed_at,
            event_id=response.event_id,
            host=host,
            session=session,
            polarity=response.polarity,
            source=response.source,
            turn_key=response.turn_key,
            call_id=response.call_id,
            question_index=response.question_index,
            question_id=response.question_id,
            question_text=response.question_text,
            single_question=response.single_question,
        )
    )
    return True


def model_event_id(request_id: str, turn_key: str) -> str:
    digest = hashlib.sha256(turn_key.encode("utf-8")).hexdigest()[:16]
    return f"{request_id}:model:{digest}"


def option_event_id(request_id: str, call_id: str, index: int) -> str:
    return f"{request_id}:option:{call_id}:{index}"


class ClaimBook:
    """取走记录的单事实源：读、写、两步提交的补齐、清扫、会话 lane 反馈口要的几样。"""

    def __init__(self, store: OutletStores, said: Mapping[str, SaidLog], *, observe: Observe) -> None:
        self.store = store
        self.said = dict(said)
        self.feedback = {lane: FeedbackLog(log.root, lane=lane) for lane, log in self.said.items()}
        self.observe = observe

    def load(self) -> dict[str, ClaimRecord]:
        found: dict[str, ClaimRecord] = {}
        for request_id, raw in self.store.claims().items():
            claim = decode_claim(raw)
            if claim is not None:
                found[request_id] = claim
        return found

    def write(self, claim: ClaimRecord) -> None:
        self.store.write_claim(claim.request.request_id, encode_claim(claim))

    def settle(self, claim: ClaimRecord) -> bool:
        """补齐两步提交的第二步：先写审计反馈再补"说了"流水；出错保留待补状态并计入观测，降级回写受保护以免中断清扫。"""
        if not claim.unsettled():
            return True
        try:
            if claim.pending_events:
                self.feedback[claim.request.lane].append_missing(claim.pending_events)
                claim.pending_events = []
            if claim.asked is not None and not claim.asked.said_projected:
                self._project_said(claim)
        except _IO_ERRORS as exc:
            self._safe_write(claim)
            self.observe(ObservationStatus.FAILURE, "settle", {"error": type(exc).__name__})
            return False
        return self._safe_write(claim)

    def _safe_write(self, claim: ClaimRecord) -> bool:
        try:
            self.write(claim)
            return True
        except _IO_ERRORS as exc:
            self.observe(ObservationStatus.FAILURE, "settle", {"error": type(exc).__name__})
            return False

    def _project_said(self, claim: ClaimRecord) -> None:
        assert claim.asked is not None
        request = claim.request
        log = self.said[request.lane]
        existing = log.read(request.day)
        if request.request_id not in {line.request_id for line in existing.lines}:
            asked_at = (
                claim.asked.asked_at.astimezone(request.formed_at.tzinfo)
                if request.formed_at.tzinfo is not None
                else claim.asked.asked_at
            )
            log.append_checked(
                SaidLine(request.request_id, request.kind_token, request.day, request.formed_at, asked_at),
                existed=existing.found,
            )
        claim.asked.said_projected = True

    def sweep(self, now: datetime) -> int:
        """租约过期或过了最晚时限的持有者挪进历任；过了最晚时限再加补证窗口的：补齐、没问到的记一条过期，然后删。"""

        changed = 0
        for claim in self.load().values():
            self.settle(claim)
            deadline = claim.request.deadline
            if now >= deadline + RETENTION:
                changed += self._retire(claim, now)
            elif claim.holder is not None and (claim.holder.lease_until <= now or deadline <= now):
                claim.holder.ended = "expired"
                claim.history.append(claim.holder)
                claim.holder = None
                self.write(claim)
                changed += 1
        return changed

    def _retire(self, claim: ClaimRecord, now: datetime) -> int:
        if claim.asked is None and not claim.expired_recorded:
            claim.expired_recorded = True
            claim.pending_events.append(reminder_event("expired", claim.request, occurred_at=now, observed_at=now))
            self.write(claim)
        if not self.settle(claim) or claim.staged:
            return 0
        self.store.remove_claim(claim.request.request_id)
        return 1

    def record_published(self, rows: Sequence[OpenRequest], now: datetime) -> None:
        """首次进入可取清单的请求各记一条发布（重写清单不重复记）；写不进去只计入观测，不拦发布。"""
        for row in rows:
            try:
                self.feedback[row.lane].append_missing(
                    [reminder_event("published", row, occurred_at=now, observed_at=now)]
                )
            except _IO_ERRORS as exc:
                self.observe(ObservationStatus.FAILURE, "published", {"error": type(exc).__name__})

    # ── 会话 lane 的反馈口 ────────────────────────────────────────────────

    def open_for(self, at: datetime, conversation: str) -> list[ClaimRecord]:
        """``at`` 那一刻这场会话里已经问出口、没过最晚时限、还没被关掉的提醒，按时限由近到远。"""

        found = []
        for claim in self.load().values():
            asked = claim.asked
            if asked is None or (conversation and not same_session(asked.session, conversation)):
                continue
            if not asked.asked_at <= at < claim.request.deadline:
                continue
            if claim.closed_at is not None and claim.closed_at <= at:
                continue
            found.append(claim)
        return sorted(found, key=lambda item: (item.request.deadline, item.request.request_id))

    def answered_in(
        self, calls: frozenset[str], at: datetime, conversation: str
    ) -> set[tuple[str, int, str, str | None]]:
        """``calls`` 里已按固定选项记过回应的那几题：（调用身份, 题号, 题文原样, 题目身份）。"""

        return {(c, i, t, qid) for c, i, t, qid, _asked, _single in self.responses_in(calls, at, conversation)}

    def accepted_in(
        self, calls: frozenset[str], at: datetime, conversation: str
    ) -> set[tuple[str, int, str, str | None, datetime | None]]:
        """``calls`` 里已按固定选项答「正」（现在就做）的那几题（含真实提问时刻 ``asked_at``，裁定 69 修订）。"""

        return {
            (c, i, t, qid, asked)
            for c, i, t, qid, asked, _single in self.responses_in(calls, at, conversation, polarity="正")
        }

    def responses_in(
        self, calls: frozenset[str], at: datetime, conversation: str, *, polarity: str | None = None
    ) -> set[tuple[str, int, str, str | None, datetime | None, bool]]:
        found: set[tuple[str, int, str, str | None, datetime | None, bool]] = set()
        seen_keys: set[tuple[str, int]] = set()
        for claim in self.load().values():
            asked = claim.asked
            if asked is None or (conversation and not same_session(asked.session, conversation)):
                continue
            by_key = {
                (item.call_id, item.question_index): (
                    item.question_text,
                    item.question_id,
                    len(item.call_questions) <= 1,
                )
                for item in claim.bindings
            }
            for response in claim.responses:
                if response.source != "option" or response.call_id not in calls or response.at > at:
                    continue
                if polarity is not None and response.polarity != polarity:
                    continue
                index = response.question_index if response.question_index is not None else asked.question_index
                text, bound_qid, bound_single = by_key.get(
                    (response.call_id, index), (asked.question_text, response.question_id, response.single_question)
                )
                question_id = response.question_id if response.question_id is not None else bound_qid
                single_question = response.single_question or bound_single
                found.add((response.call_id, index, text, question_id, asked.asked_at, single_question))
                seen_keys.add((response.call_id, index))
        if calls:
            found.update(_audit_responses_in(self.feedback, calls, at, conversation, polarity=polarity, seen=seen_keys))
        return found

    def respond(self, request_id: str, polarity: str, *, turn_key: str, at: datetime, now: datetime) -> bool:
        claim = self.load().get(request_id)
        if claim is None:
            self.observe(ObservationStatus.DEGRADED, "respond_missing", {"responses": 1})
            return False
        response = Response(model_event_id(request_id, turn_key), polarity, "model", at, now, turn_key=turn_key)
        asked = claim.asked
        if add_response(claim, response, host=None if asked is None else asked.host, session=_session_of(claim)):
            self.write(claim)
            self.settle(claim)
        return True

    def stage(self, turn_key: str, responses: Sequence[tuple[str, str]], at: datetime) -> None:
        """按轮整组替换暂存：先清掉所有请求上该 ``turn_key`` 的旧暂存，再写入本次新列表（空列表即清空）。"""

        desired = dict(responses)
        for request_id, claim in self.load().items():
            kept = [item for item in claim.staged if item.turn_key != turn_key]
            had = len(kept) != len(claim.staged)
            polarity = desired.get(request_id)
            if polarity is not None:
                kept.append(Staged(turn_key, polarity, at))
            if had or polarity is not None:
                claim.staged = kept
                self.write(claim)

    def commit_staged(self, turn_key: str, now: datetime) -> int:
        committed = 0
        for claim in self.load().values():
            mine = [item for item in claim.staged if item.turn_key == turn_key]
            if not mine:
                continue
            claim.staged = [item for item in claim.staged if item.turn_key != turn_key]
            asked = claim.asked
            for item in mine:
                response = Response(
                    model_event_id(claim.request.request_id, turn_key), item.polarity, "model", item.at, now,
                    turn_key=turn_key,
                )  # fmt: skip
                add_response(claim, response, host=None if asked is None else asked.host, session=_session_of(claim))
                committed += 1
            self.write(claim)
            self.settle(claim)
        return committed

    def discard_staged(self, turn_key: str) -> None:
        for claim in self.load().values():
            if any(item.turn_key == turn_key for item in claim.staged):
                claim.staged = [item for item in claim.staged if item.turn_key != turn_key]
                self.write(claim)

    def said_lines(
        self,
        lane: str,
        day: date,
        cache: dict[tuple[str, date], tuple[SaidLine, ...] | None],
        failed: set[tuple[str, date]],
    ) -> tuple[SaidLine, ...] | None:
        """惰性读某一支某一天的\"说了\"；读盘抛 ``OSError`` 时记下并隔离这一桶。"""

        bucket = (lane, day)
        if bucket not in cache:
            try:
                cache[bucket] = self.said[lane].read(day).lines
            except _IO_ERRORS:
                cache[bucket] = None
                failed.add(bucket)
        return cache[bucket]


def _parse_iso_datetime(value: object) -> datetime | None:
    try:
        return datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None


def _audit_day_files(log: FeedbackLog, upper_day: date) -> tuple[Path, ...]:
    try:
        entries = sorted(log.directory.glob("*.jsonl"))
    except OSError:
        return ()
    found: list[Path] = []
    for path in entries:
        try:
            if date.fromisoformat(path.stem) <= upper_day:
                found.append(path)
        except ValueError:
            continue
    return tuple(found)


def _scan_audit_rows(
    feedback: Mapping[str, FeedbackLog], calls: frozenset[str], base_day: date
) -> tuple[dict[str, datetime], list[dict[str, Any]]]:
    upper_day = base_day + timedelta(days=2)
    needles = tuple(json.dumps(cid, ensure_ascii=False) for cid in calls)
    asked_at_by_req: dict[str, datetime] = {}
    rows: list[dict[str, Any]] = []
    for log in feedback.values():
        for path in _audit_day_files(log, upper_day):
            try:
                text = read_regular_text(log.root, path, label="reminder events")
            except OSError:
                continue
            if not text or not any(needle in text for needle in needles):
                continue
            for raw in text.splitlines():
                try:
                    row = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                ev, req_id = row.get("event"), row.get("request_id")
                if ev == "asked" and isinstance(req_id, str) and (ts := _parse_iso_datetime(row.get("occurred_at"))):
                    asked_at_by_req[req_id] = ts
                elif ev == "responded" and row.get("source") == "option" and row.get("call_id") in calls:
                    rows.append(row)
    return asked_at_by_req, rows


def _audit_responses_in(
    feedback: Mapping[str, FeedbackLog],
    calls: frozenset[str],
    at: datetime,
    conversation: str,
    *,
    polarity: str | None,
    seen: set[tuple[str, int]],
) -> set[tuple[str, int, str, str | None, datetime | None, bool]]:
    """``claims/`` 超过 24h 被 ``sweep`` 清理后，从永不清扫的 ``FeedbackLog`` 恢复固定选项作答（保重放幂等）。"""

    asked_at_by_req, rows = _scan_audit_rows(feedback, calls, at.date())
    recovered: set[tuple[str, int, str, str | None, datetime | None, bool]] = set()
    for row in rows:
        if polarity is not None and row.get("polarity") != polarity:
            continue
        sess = row.get("session")
        if conversation and (not isinstance(sess, str) or not same_session(sess, conversation)):
            continue
        call_id, q_idx, occ = row.get("call_id"), row.get("question_index"), _parse_iso_datetime(row.get("occurred_at"))
        if not isinstance(call_id, str) or not isinstance(q_idx, int) or isinstance(q_idx, bool) or occ is None:
            continue
        if occ > at or (call_id, q_idx) in seen:
            continue
        req_id = row.get("request_id") if isinstance(row.get("request_id"), str) else None
        asked_at = asked_at_by_req.get(req_id) if req_id is not None else None
        raw_qid, raw_qtext = row.get("question_id"), row.get("question_text")
        qtext = raw_qtext if isinstance(raw_qtext, str) else ""
        qid = raw_qid if isinstance(raw_qid, str) and raw_qid else (None if qtext else req_id)
        recovered.add((call_id, q_idx, qtext, qid, asked_at, row.get("single_question") is True))
    return recovered


def day_usage(
    claims: Mapping[str, ClaimRecord],
    said: Sequence[SaidLine],
    topic: tuple[str, date, str],
    now: datetime,
) -> int:
    """这一支这一天这件事已经占了几次：说了的（流水里的，加问到了还没补进流水的）+ 租约还在、还没问到的领取。"""

    word = topic[2]
    confirmed = {line.request_id for line in said if line.word == word}
    leased = 0
    for claim in claims.values():
        if claim.request.topic != topic:
            continue
        if claim.asked is not None:
            confirmed.add(claim.request.request_id)
        elif claim.holder is not None and claim.holder.lease_until > now and claim.request.deadline > now:
            leased += 1
    return len(confirmed) + leased


def with_limit(row: OpenRequest, limit: int | None) -> OpenRequest:
    return row if row.daily_limit == limit else replace(row, daily_limit=limit)


def _session_of(claim: ClaimRecord) -> str | None:
    if claim.asked is not None:
        return claim.asked.session
    holders = claim.holders
    return holders[0].session if holders else None


def require_lane(lane: str, rows: Iterable[OpenRequest | OpenOpportunity]) -> None:
    if any(row.lane != lane for row in rows):
        raise ForesightError(f"the {lane} branch publishes only its own requests")


__all__ = [
    "FEEDBACK_DIRECTORY", "FEEDBACK_SCHEMA", "RETENTION", "ClaimBook", "FeedbackLog", "OpenOpportunity",
    "add_response", "confirm_asked", "day_usage", "model_event_id", "option_event_id", "reminder_event",
    "require_lane", "with_limit",
]  # fmt: skip
