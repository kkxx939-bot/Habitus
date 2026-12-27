"""提醒出口（裁定 64、129、133）：话怎么到宿主面前的那一段传输，以及从转写实证展示与作答的闭环。

- 可取清单（``publish`` / ``publish_opportunities``）：一支每次重写这一支此刻可取的请求（按最晚时限升序，另一支的不碰），
  顺手清扫并记首次发布。白天判走 ``publish_opportunities``，由出口按段锚定稳定身份并给新机会按当日名额把关。
- 清扫（``sweep``）：先补完未落齐的流水投影；租约过期或过了最晚时限的持有者挪进历任；过了最晚时限加 24 小时补证窗口的
  记录补完过期事件后删掉；读不出来的取走记录删掉、计入观测。
- 取（``claim``）：宿主在 UserPromptSubmit 时来取此刻可取的请求，带租约。**领取不写"说了"的流水**：只有转写里实证
  agent 用宿主提问工具把提醒摆到他面前（``observe_envelope``），才按 ``request_id`` 幂等补写 ``SaidLine``（``claimed_at``
  ``claimed_at`` 落真实提问时刻 ``asked_at``）。按 3 档优先级填满 ``limit``：先发尚无人领的新请求，其次发租约已过期未问出的
  待重发请求（两者均受 ``daily_limit`` 含活跃租约名额约束，签发新的 ``claimed_at`` 并保留历任记录），不足 ``limit`` 时再用
  本会话仍在活跃租约内未问出的请求补足（不饿死新单；活跃租约内重取保持原 ``claimed_at``）。
- 反馈口（``open_reminders`` / ``answered_questions`` / ``record_response`` / ``stage_responses`` / ``commit_staged_responses`` /
  ``discard_staged_responses``）：给组合根上的会话 lane 桥用，纯普通值进出，不认识行为侧类型。

传输状态在 ``runtime/foresight_outlet_store.py``，单事实源与审计流水在 ``runtime/foresight_claims.py`` 与
``runtime/foresight_feedback.py``，机会分配在 ``runtime/foresight_opportunities.py``，转写举证在 ``runtime/foresight_observe.py``。
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from habitus.foresight.errors import ForesightError
from habitus.foundation.observability import (
    NullObserver,
    ObservationStatus,
    Observer,
    record_observation,
)
from habitus.pre.conversation import ConversationAdapterRegistry, QuestionTool
from habitus.pre.conversation.question_evidence import extract_question_evidence
from habitus.runtime.foresight_claims import (
    ClaimRecord,
    Holder,
    OpenRequest,
    decode_claim,
    decode_request,
    encode_request,
    same_session,
)
from habitus.runtime.foresight_feedback import (
    ClaimBook,
    OpenOpportunity,
    day_usage,
    reminder_event,
    require_lane,
    with_limit,
)
from habitus.runtime.foresight_observe import apply_evidence
from habitus.runtime.foresight_opportunities import advance_sequences, resolve_opportunities
from habitus.runtime.foresight_outlet_ledgers import OutletStores
from habitus.runtime.foresight_outlet_store import OutletStore
from habitus.runtime.foresight_said import SaidLine, SaidLog

#: 四个固定选项（所有宿主一样；第三个不叫"稍后再说"——不再问第二次，裁定 64）。
OPTIONS = ("现在就做", "这次不用", "知道了", "已经做过了")


@dataclass(frozen=True)
class ClaimedReminder:
    """取走的一条（给宿主）：题目原文、固定选项、最晚时限、租约到何时、这次取走的时刻（宿主按它判是不是重取）。"""

    request_id: str
    kind: str
    text: str
    options: tuple[str, ...]
    deadline: datetime
    lease_until: datetime
    claimed_at: datetime


class ReminderOutlet:
    def __init__(
        self,
        stores: Mapping[str, OutletStore],
        *,
        lease: timedelta,
        claim_limit: int,
        said: Mapping[str, SaidLog],
        clock: Callable[[], datetime],
        tools: Sequence[QuestionTool] | None = None,
        kind_labels: Mapping[str, Callable[[str], str | None]] | None = None,
        observer: Observer | None = None,
    ) -> None:
        if lease <= timedelta(0):
            raise ValueError("lease must be a positive timedelta")
        if claim_limit < 1:
            raise ValueError("claim_limit must be a positive integer")
        self.store = OutletStores(stores)
        if set(said) != set(stores):
            raise ValueError("the reminder outlet keeps one said log per branch it serves")
        self.said = dict(said)
        self.clock = clock
        self.lease = lease
        self.claim_limit = claim_limit
        self.tools = tuple(tools) if tools is not None else ConversationAdapterRegistry.with_builtins().question_tools()
        self.kind_labels = dict(kind_labels or {})
        self.observer: Observer = observer if observer is not None else NullObserver()
        self._book = ClaimBook(self.store, self.said, observe=self._observe)
        self._lock = threading.RLock()

    # ── 可取清单与清扫 ──────────────────────────────────────────────────────

    def publish(self, lane: str, rows: Sequence[OpenRequest], *, now: datetime) -> int:
        """重写一支此刻可取的请求（按时限与首次到线冻结把握排序；另一支的不碰），同步推进序号水位，顺手清扫并记首次发布。"""

        require_lane(lane, rows)
        with self._lock:
            ordered = sorted(rows, key=_request_sort_key)
            branch = self.store.of(lane)
            branch.write_open([encode_request(row) for row in ordered])
            advance_sequences(branch, ordered, now=now)
            self.sweep(now)
            self._book.record_published(ordered, now)
            return len(ordered)

    def publish_opportunities(self, lane: str, opportunities: Sequence[OpenOpportunity], *, now: datetime) -> int:
        """白天判交来这一支此刻该说的机会：按段锚定稳定身份、查当日名额，重写可取清单并记首次发布。"""

        require_lane(lane, opportunities)
        with self._lock:
            self.sweep(now)
            branch = self.store.of(lane)
            previous = [decode_request(raw) for raw in branch.read_open()]
            rows = resolve_opportunities(opportunities, book=self._book, store=branch, previous=previous, now=now)
            ordered = sorted(rows, key=_request_sort_key)
            branch.write_open([encode_request(row) for row in ordered])
            self._book.record_published(ordered, now)
            return len(ordered)

    def sweep(self, now: datetime) -> int:
        """清掉坏的取走记录，补齐未落完的流水投影，推进租约过期与超补证窗的清理。"""

        with self._lock:
            broken = sum(self.store.remove_claim(request_id) for request_id in self.store.broken_claims())
            unreadable = len(self.store.take_unreadable())
            if broken or unreadable:
                self._observe(ObservationStatus.FAILURE, "sweep", {"broken_removed": broken, "unreadable": unreadable})
            for request_id, raw in self.store.claims().items():
                if decode_claim(raw) is None:
                    self.store.remove_claim(request_id)
            swept = self._book.sweep(now)
            open_rows = _safe_open_requests(self.store.read_open())
            if open_rows:
                self._book.record_published(open_rows, now)
            return swept

    # ── 取 ──────────────────────────────────────────────────────────────────

    def claim(self, host: str, session: str, at: datetime, limit: int) -> tuple[ClaimedReminder, ...]:
        """宿主来取：3 档优先级（全新未领请求 → 租约已过期未问出的请求 → 不足时回填本会话活跃租约），只写取走状态、不写"说了"的流水。"""

        _validate_claim(host, session, at, limit, self.claim_limit)
        if host not in {tool.host for tool in self.tools}:
            return ()
        with self._lock:
            now = self.clock()
            self.sweep(now)
            handed, taken = self._hand_out(host, session, at, now, limit)
            for claim in taken:
                self._book.write(claim)
                self._book.settle(claim)
        self._observe(ObservationStatus.SUCCESS, "claim", {"host": host, "given": len(handed)})
        return tuple(_claimed(claim, holder) for claim, holder in handed)

    def _hand_out(
        self, host: str, session: str, at: datetime, now: datetime, limit: int
    ) -> tuple[list[tuple[ClaimRecord, Holder]], list[ClaimRecord]]:
        claims = self._book.load()
        rows = sorted((decode_request(row) for row in self.store.read_open()), key=_request_sort_key)
        cache: dict[tuple[str, date], tuple[SaidLine, ...] | None] = {}
        failed: set[tuple[str, date]] = set()
        selected, orphaned = _select_candidates(rows, claims, self._book, cache, failed, session, now, limit)
        if failed:
            self._observe(ObservationStatus.FAILURE, "said_read", {"failed_buckets": len(failed)})
        if orphaned:
            self._observe(ObservationStatus.FAILURE, "claim_orphan_said", {"skipped": orphaned})
        return self._materialize(selected, host, session, at, now)

    def _materialize(
        self,
        selected: Sequence[tuple[OpenRequest, ClaimRecord | None]],
        host: str,
        session: str,
        at: datetime,
        now: datetime,
    ) -> tuple[list[tuple[ClaimRecord, Holder]], list[ClaimRecord]]:
        handed: list[tuple[ClaimRecord, Holder]] = []
        taken: list[ClaimRecord] = []
        for request, existing in selected:
            if existing is None:
                claim = ClaimRecord(request, self._label(request.lane, request.kind_token))
                claim.holder = Holder(host, session, at, min(now + self.lease, request.deadline))
                claim.pending_events.append(reminder_event("published", request, occurred_at=now, observed_at=now))
                _append_claimed_event(claim, claim.holder, now)
                taken.append(claim)
                handed.append((claim, claim.holder))
                continue
            if existing.holder is not None:
                handed.append((existing, existing.holder))
                continue
            existing.holder = Holder(host, session, at, min(now + self.lease, existing.request.deadline))
            _append_claimed_event(existing, existing.holder, now)
            taken.append(existing)
            handed.append((existing, existing.holder))
        return handed, taken

    # ── 转写实证与会话 lane 反馈口 ──────────────────────────────────────────

    def observe_envelope(self, envelope: Any, *, registry: ConversationAdapterRegistry | None = None) -> int:
        """从一份会话源信封里提取提问与固定选项证据，推进取走记录并补写\"说了\"与审计流水。"""

        evidence = extract_question_evidence(envelope, registry=registry)
        if evidence.empty or evidence.host is None:
            return 0
        with self._lock:
            now = self.clock()
            self.sweep(now)
            claims = list(self._book.load().values())
            existing_said = self._existing_said_ids(claims)
            changed = apply_evidence(claims, evidence, now=now, existing_said=existing_said)
            for claim in changed:
                self._book.write(claim)
                self._book.settle(claim)
            return len(changed)

    def _existing_said_ids(self, claims: Sequence[ClaimRecord]) -> set[str]:
        cache: dict[tuple[str, date], tuple[SaidLine, ...] | None] = {}
        failed: set[tuple[str, date]] = set()
        found: set[str] = set()
        for claim in claims:
            if claim.asked is not None:
                continue
            lines = self._book.said_lines(claim.request.lane, claim.request.day, cache, failed)
            if lines:
                found.update(line.request_id for line in lines)
        if failed:
            self._observe(ObservationStatus.FAILURE, "said_read", {"failed_buckets": len(failed)})
        return found

    def open_reminders(
        self, at: datetime, *, conversation_id: str = ""
    ) -> tuple[tuple[str, datetime, str, datetime], ...]:
        """``at`` 时刻该会话还开着的提醒：``(request_id, asked_at, text, deadline)``。"""

        with self._lock:
            return tuple(
                (claim.request.request_id, claim.asked.asked_at, claim.request.text, claim.request.deadline)
                for claim in self._book.open_for(at, conversation_id)
                if claim.asked is not None
            )

    def answered_questions(
        self, calls: frozenset[str], at: datetime, *, conversation_id: str = ""
    ) -> frozenset[tuple[str, int, str, str | None]]:
        """``calls`` 里已按固定选项记过回应的那几题：``(call_id, question_index, question_text, question_id)``。"""

        if not calls:
            return frozenset()
        with self._lock:
            return frozenset(self._book.answered_in(calls, at, conversation_id))

    def accepted_questions(
        self, calls: frozenset[str], at: datetime, *, conversation_id: str = ""
    ) -> frozenset[tuple[str, int, str, str | None, datetime | None]]:
        """``calls`` 里已按固定选项答「正」（现在就做）的那几题（含真实提问时刻 ``asked_at``，裁定 69 修订）。"""

        if not calls:
            return frozenset()
        with self._lock:
            return frozenset(self._book.accepted_in(calls, at, conversation_id))

    def question_responses(
        self, calls: frozenset[str], at: datetime, *, conversation_id: str = "", polarity: str | None = None
    ) -> frozenset[tuple[str, int, str, str | None, datetime | None, bool]]:
        """供会话 lane 反馈桥读取完整逐题事实（含宿主题目身份、提问时刻与是否单题调用，清扫前后同口径）。"""

        if not calls:
            return frozenset()
        with self._lock:
            return frozenset(self._book.responses_in(calls, at, conversation_id, polarity=polarity))

    def record_response(self, request_id: str, polarity: str, *, turn_key: str, at: datetime) -> bool:
        with self._lock:
            return self._book.respond(request_id, polarity, turn_key=turn_key, at=at, now=self.clock())

    def stage_responses(self, turn_key: str, responses: Sequence[tuple[str, str]], *, at: datetime) -> None:
        with self._lock:
            self._book.stage(turn_key, responses, at)

    def commit_staged_responses(self, turn_key: str) -> int:
        with self._lock:
            return self._book.commit_staged(turn_key, self.clock())

    def discard_staged_responses(self, turn_key: str) -> None:
        with self._lock:
            self._book.discard_staged(turn_key)

    def _label(self, lane: str, kind_token: str) -> str:
        kind_label = self.kind_labels.get(lane)
        if kind_label is None:
            return kind_token
        try:
            label = kind_label(kind_token)
        except Exception:  # noqa: BLE001 - 类名只是给人看的，词表读不出来不拦取
            return kind_token
        return label if isinstance(label, str) and label.strip() else kind_token

    def _observe(self, status: ObservationStatus, operation: str, attributes: Mapping[str, Any]) -> None:
        record_observation(
            self.observer,
            "foresight",
            f"outlet_{operation}",
            status,
            attributes={key: value for key, value in attributes.items() if isinstance(value, str | int | float | bool)},
        )


_FALLBACK_FORMED_AT = datetime.min.replace(tzinfo=UTC)


def _stable_day_tiebreak(day: date, request_id: str) -> str:
    return hashlib.sha256(f"{day.isoformat()}|{request_id}".encode()).hexdigest()


def _request_sort_key(row: OpenRequest) -> tuple[datetime, int, float, datetime, str]:
    """排队键（L4 Score_Init）：有冻结把握时按时限升序、把握降序、首次到线升序、日哈希破平；
    无把握（兼容旧直接 ``publish`` 路径）时按时限与 ``request_id`` 退化保序。"""

    if row.confidence is not None:
        return (
            row.deadline.astimezone(UTC),
            0,
            -row.confidence,
            row.formed_at.astimezone(UTC),
            _stable_day_tiebreak(row.day, row.request_id),
        )
    return (row.deadline.astimezone(UTC), 1, 0.0, _FALLBACK_FORMED_AT, row.request_id)


def _validate_claim(host: str, session: str, at: datetime, limit: int, claim_limit: int) -> None:
    for label, value in (("host", host), ("session", session)):
        if not value.strip():
            raise ForesightError(f"{label} must be non-empty text")
    if at.utcoffset() is None:
        raise ForesightError("at must be a timezone-aware datetime")
    if not 1 <= limit <= claim_limit:
        raise ForesightError(f"limit must be an integer between 1 and {claim_limit}")


def _safe_open_requests(raw_rows: Sequence[Mapping[str, Any]]) -> list[OpenRequest]:
    found: list[OpenRequest] = []
    for raw in raw_rows:
        try:
            found.append(decode_request(raw))
        except ForesightError:
            continue
    return found


def _select_candidates(
    rows: Sequence[OpenRequest],
    claims: Mapping[str, ClaimRecord],
    book: ClaimBook,
    cache: dict[tuple[str, date], tuple[SaidLine, ...] | None],
    failed: set[tuple[str, date]],
    session: str,
    now: datetime,
    limit: int,
) -> tuple[list[tuple[OpenRequest, ClaimRecord | None]], int]:
    fresh_pool: list[tuple[OpenRequest, tuple[SaidLine, ...]]] = []
    expired_pool: list[tuple[OpenRequest, ClaimRecord, OpenRequest, tuple[SaidLine, ...]]] = []
    active_pool: list[tuple[OpenRequest, ClaimRecord]] = []
    orphaned = 0
    for request in rows:
        if request.deadline <= now:
            continue
        existing = claims.get(request.request_id)
        if existing is not None and existing.asked is not None:
            continue
        if existing is not None and existing.holder is not None and not same_session(existing.holder.session, session):
            continue
        source = existing.request if existing is not None and existing.holders else request
        lines = book.said_lines(source.lane, source.day, cache, failed)
        if lines is None:
            continue
        in_said = any(line.request_id == request.request_id for line in lines)
        if existing is not None and existing.holders:
            if in_said or existing.request.deadline <= now:
                continue
            if existing.holder is not None:
                active_pool.append((request, existing))
            else:
                checked = with_limit(source, request.daily_limit) if request.daily_limit is not None else source
                expired_pool.append((request, existing, checked, lines))
        elif in_said:
            orphaned += 1
        else:
            fresh_pool.append((request, lines))
    return _pick_tiers(fresh_pool, expired_pool, active_pool, claims, now, limit), orphaned


def _pick_tiers(
    fresh_pool: Sequence[tuple[OpenRequest, tuple[SaidLine, ...]]],
    expired_pool: Sequence[tuple[OpenRequest, ClaimRecord, OpenRequest, tuple[SaidLine, ...]]],
    active_pool: Sequence[tuple[OpenRequest, ClaimRecord]],
    claims: Mapping[str, ClaimRecord],
    now: datetime,
    limit: int,
) -> list[tuple[OpenRequest, ClaimRecord | None]]:
    selected: list[tuple[OpenRequest, ClaimRecord | None]] = []
    reserved: dict[tuple[str, date, str], int] = {}
    for request, lines in fresh_pool:
        if len(selected) >= limit:
            return selected
        if _within_limit(request, claims, lines, reserved, now):
            selected.append((request, None))
            reserved[request.topic] = reserved.get(request.topic, 0) + 1
    for request, existing, source, lines in sorted(expired_pool, key=lambda item: _request_sort_key(item[2])):
        if len(selected) >= limit:
            return selected
        if _within_limit(source, claims, lines, reserved, now):
            selected.append((request, existing))
            reserved[source.topic] = reserved.get(source.topic, 0) + 1
    for request, existing in sorted(active_pool, key=lambda item: _request_sort_key(item[1].request)):
        if len(selected) >= limit:
            break
        selected.append((request, existing))
    return selected


def _within_limit(
    request: OpenRequest,
    claims: Mapping[str, ClaimRecord],
    said: Sequence[SaidLine],
    reserved: Mapping[tuple[str, date, str], int],
    now: datetime,
) -> bool:
    if request.daily_limit is None:
        return True
    used = day_usage(claims, said, request.topic, now) + reserved.get(request.topic, 0)
    return used < request.daily_limit


def _append_claimed_event(claim: ClaimRecord, holder: Holder, now: datetime) -> None:
    attempt = len(claim.history) + 1
    claim.pending_events.append(
        reminder_event(
            "claimed",
            claim.request,
            occurred_at=holder.claimed_at,
            observed_at=now,
            event_id=f"{claim.request.request_id}:claimed:{attempt}",
            host=holder.host,
            session=holder.session,
        )
    )


def _claimed(claim: ClaimRecord, holder: Holder) -> ClaimedReminder:
    return ClaimedReminder(
        claim.request.request_id,
        claim.kind,
        claim.request.text,
        OPTIONS,
        claim.request.deadline,
        holder.lease_until,
        holder.claimed_at,
    )


__all__ = ["OPTIONS", "ClaimedReminder", "OpenOpportunity", "OpenRequest", "ReminderOutlet"]
