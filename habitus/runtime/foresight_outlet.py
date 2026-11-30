"""提醒出口（裁定 64）：话怎么到宿主面前的那一段传输。

- 可取清单（``publish``）：一支每次重写这一支此刻可取的请求（按最晚时限升序，另一支的不碰），顺手清扫。
- 清扫（``sweep``）：租约过期的放给别的会话；过了最晚时限的取走记录删掉；读不出来的取走记录删掉、计入观测。
- 取（``claim``）：宿主在 UserPromptSubmit 时来取此刻可取的请求，带租约（租约内别的会话取不到；同一会话重取拿回自己手里的；
  同一会话租约过期后再来取是续租，``claimed_at`` 不变）。没有提问工具的宿主问不了他，不给。

传输状态（可取清单、取走记录）在 ``runtime/foresight_outlet_store.py``。两支共用这一个出口、传输状态按支存（裁定 102；
``runtime/foresight_outlet_ledgers.py``），两支之间不仲裁。宿主 → 提问工具由各会话协议的适配器声明
（``ConversationAdapterRegistry.question_tools``），组合根传进来。
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from habitus.foresight.errors import ForesightError
from habitus.foundation.observability import (
    NullObserver,
    ObservationStatus,
    Observer,
    record_observation,
)
from habitus.pre.conversation import ConversationAdapterRegistry, QuestionTool
from habitus.runtime.foresight_outlet_ledgers import OutletStores
from habitus.runtime.foresight_outlet_store import OutletStore

#: 四个固定选项（所有宿主一样；第三个不叫"稍后再说"——不再问第二次，裁定 64）。
OPTIONS = ("现在就做", "这次不用", "知道了", "已经做过了")


@dataclass(frozen=True)
class OpenRequest:
    """可取清单里的一行：一条请求的身份、类、话、最晚时限、形成时刻、档、日子与是哪一支。"""

    request_id: str
    kind_token: str
    text: str
    deadline: datetime
    formed_at: datetime
    level: int
    day: date
    #: 这条请求是哪一支的（传输状态写进那一支的目录）。
    lane: str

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


@dataclass
class _Holder:
    host: str
    session: str
    claimed_at: datetime
    lease_until: datetime
    #: 进历任之后为什么不再持有：租约过期（可续租、``claimed_at`` 不变）。
    ended: str | None = None


@dataclass
class _Claim:
    """一条请求的取走记录：现任持有者（租约内）与历任持有者。"""

    request: OpenRequest
    kind: str
    holder: _Holder | None = None
    history: list[_Holder] = field(default_factory=list)


class ReminderOutlet:
    def __init__(
        self,
        stores: Mapping[str, OutletStore],
        *,
        lease: timedelta,
        claim_limit: int,
        tools: Sequence[QuestionTool] | None = None,
        kind_labels: Mapping[str, Callable[[str], str | None]] | None = None,
        observer: Observer | None = None,
    ) -> None:
        if lease <= timedelta(0):
            raise ValueError("lease must be a positive timedelta")
        if claim_limit < 1:
            raise ValueError("claim_limit must be a positive integer")
        #: 各支的传输状态（``<foresight_root>/<lane>/outlet``），合成一份读、按支写。
        self.store = OutletStores(stores)
        self.lease = lease
        self.claim_limit = claim_limit
        # 不给就是内置协议适配器声明的那些（组合根按实际注册的协议传）
        self.tools = tuple(tools) if tools is not None else ConversationAdapterRegistry.with_builtins().question_tools()
        self.kind_labels = dict(kind_labels or {})
        self.observer: Observer = observer if observer is not None else NullObserver()
        #: 取（HTTP 线程）与重写清单两方都读-改-写同一批小文件：进程内一把锁串起来（单进程服务够用）。
        self._lock = threading.RLock()

    # ── 可取清单 ────────────────────────────────────────────────────────────

    def publish(self, lane: str, rows: Sequence[OpenRequest], *, now: datetime) -> int:
        """重写一支此刻可取的请求（按最晚时限升序；另一支的不碰），顺手清扫。"""

        if any(row.lane != lane for row in rows):
            raise ForesightError(f"the {lane} branch publishes only its own requests")
        with self._lock:
            ordered = sorted(rows, key=lambda row: (row.deadline, row.request_id))
            self.store.of(lane).write_open([_encode_request(row) for row in ordered])
            self.sweep(now)
            return len(rows)

    def sweep(self, now: datetime) -> int:
        """租约过期的放给别的会话；过了最晚时限的取走记录删掉。读不出来的取走记录不知道它的最晚时限：与形状不对的同样删掉，
        计入观测。"""

        with self._lock:
            changed = 0
            broken = sum(self.store.remove_claim(request_id) for request_id in self.store.broken_claims())
            unreadable = len(self.store.take_unreadable())
            if broken or unreadable:
                self._observe(ObservationStatus.FAILURE, "sweep", {"broken_removed": broken, "unreadable": unreadable})
            for request_id, raw in self.store.claims().items():
                claim = _decode_claim(raw)
                if claim is None:
                    self.store.remove_claim(request_id)
                    continue
                if claim.request.deadline <= now:
                    self.store.remove_claim(request_id)
                    changed += 1
                elif claim.holder is not None and claim.holder.lease_until <= now:
                    claim.holder.ended = "expired"
                    claim.history.append(claim.holder)
                    claim.holder = None
                    self.store.write_claim(request_id, _encode_claim(claim))
                    changed += 1
            return changed

    # ── 取 ──────────────────────────────────────────────────────────────────

    def claim(self, host: str, session: str, at: datetime, limit: int) -> tuple[ClaimedReminder, ...]:
        """宿主来取：去掉过了时限的、别的会话租着的；按时限由近到远取 ``limit`` 条；同一会话租约内重取拿回自己手里的。
        全部判完才写取走记录。"""

        for label, value in (("host", host), ("session", session)):
            if not value.strip():
                raise ForesightError(f"{label} must be non-empty text")
        if at.utcoffset() is None:
            raise ForesightError("at must be a timezone-aware datetime")
        if not 1 <= limit <= self.claim_limit:
            raise ForesightError(f"limit must be an integer between 1 and {self.claim_limit}")
        if host not in {tool.host for tool in self.tools}:
            # 没有提问工具的宿主问不了他：不给，免得它占租约
            return ()
        with self._lock:
            self.sweep(at)
            claims = {key: _decode_claim(raw) for key, raw in self.store.claims().items()}
            given: list[ClaimedReminder] = []
            taken: list[_Claim] = []  # 这一次新交出、续租的：全部判完再写
            rows = sorted(
                (_decode_request(row) for row in self.store.read_open()), key=lambda r: (r.deadline, r.request_id)
            )
            for request in rows:
                if request.deadline <= at or len(given) >= limit:
                    continue
                claim = claims.get(request.request_id) or _Claim(request, self._label(request.lane, request.kind_token))
                holder = claim.holder
                if holder is not None and holder.lease_until > at:
                    if holder.session == session:
                        given.append(self._claimed(claim, holder))
                    continue
                mine = next((one for one in claim.history if one.session == session and one.ended == "expired"), None)
                if mine is not None and (holder is None or holder.session == session):
                    # 同一会话租约过期后再来取（一轮跑了半小时、转写还没回来）：续租、``claimed_at`` 不变——宿主按它判是不是
                    # 同一次，不再注入
                    claim.history.remove(mine)
                    claim.holder = _Holder(host, session, mine.claimed_at, min(at + self.lease, request.deadline))
                    taken.append(claim)
                    given.append(self._claimed(claim, claim.holder))
                    continue
                claim.history.extend(() if holder is None else (holder,))
                claim.holder = _Holder(host, session, at, min(at + self.lease, request.deadline))
                taken.append(claim)
                given.append(self._claimed(claim, claim.holder))
            for claim in taken:
                self.store.write_claim(claim.request.request_id, _encode_claim(claim))
        self._observe(ObservationStatus.SUCCESS, "claim", {"host": host, "given": len(given)})
        return tuple(given)

    @staticmethod
    def _claimed(claim: _Claim, holder: _Holder) -> ClaimedReminder:
        return ClaimedReminder(
            claim.request.request_id,
            claim.kind,
            claim.request.text,
            OPTIONS,
            claim.request.deadline,
            holder.lease_until,
            holder.claimed_at,
        )

    def _label(self, lane: str, kind_token: str) -> str:
        """那一支的类编号 → 给人看的类名（词表里没有、读不出就是编号）。"""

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


# ── 传输状态的编解码 ────────────────────────────────────────────────────────


def _encode_request(row: OpenRequest) -> dict[str, Any]:
    return {
        "request_id": row.request_id,
        "kind_token": row.kind_token,
        "text": row.text,
        "deadline": row.deadline.isoformat(),
        "formed_at": row.formed_at.isoformat(),
        "level": row.level,
        "day": row.day.isoformat(),
        "lane": row.lane,
    }


def _decode_request(raw: Mapping[str, Any]) -> OpenRequest:
    try:
        return OpenRequest(
            str(raw["request_id"]),
            str(raw["kind_token"]),
            str(raw["text"]),
            datetime.fromisoformat(str(raw["deadline"])),
            datetime.fromisoformat(str(raw["formed_at"])),
            int(raw["level"]),
            date.fromisoformat(str(raw["day"])),
            str(raw["lane"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ForesightError(f"open request row is malformed: {exc}") from exc


def _encode_holder(holder: _Holder) -> dict[str, Any]:
    return {
        "host": holder.host,
        "session": holder.session,
        "claimed_at": holder.claimed_at.isoformat(),
        "lease_until": holder.lease_until.isoformat(),
        "ended": holder.ended,
    }


def _decode_holder(raw: Mapping[str, Any]) -> _Holder:
    return _Holder(
        str(raw["host"]),
        str(raw["session"]),
        datetime.fromisoformat(str(raw["claimed_at"])),
        datetime.fromisoformat(str(raw["lease_until"])),
        None if raw.get("ended") is None else str(raw["ended"]),
    )


def _encode_claim(claim: _Claim) -> dict[str, Any]:
    return {
        "record": "claim",
        "request": _encode_request(claim.request),
        "kind": claim.kind,
        "holder": None if claim.holder is None else _encode_holder(claim.holder),
        "history": [_encode_holder(item) for item in claim.history],
    }


def _decode_claim(raw: Mapping[str, Any]) -> _Claim | None:
    try:
        holder = raw.get("holder")
        history = raw.get("history", [])
        return _Claim(
            _decode_request(raw["request"]),
            str(raw["kind"]),
            None if holder is None else _decode_holder(holder),
            [_decode_holder(item) for item in history] if isinstance(history, list) else [],
        )
    except (KeyError, TypeError, ValueError, ForesightError):
        return None


__all__ = ["OPTIONS", "ClaimedReminder", "OpenRequest", "ReminderOutlet"]
