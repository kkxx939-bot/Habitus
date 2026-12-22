"""提醒出口（裁定 64、129）：话怎么到宿主面前的那一段传输。

- 可取清单（``publish``）：一支每次重写这一支此刻可取的请求（按最晚时限升序，另一支的不碰），顺手清扫。
- 清扫（``sweep``）：租约过期的挪进历任（只有同一会话能续租）；过了最晚时限的取走记录删掉；读不出来的取走记录删掉、计入观测。
- 取（``claim``）：宿主在 UserPromptSubmit 时来取此刻可取的请求，带租约。被取走过的只给取走它的那个会话（租约内原样再给；
  租约过期后再来取是续租，``claimed_at`` 不变），不管租约过没过期都不给别的会话。按 3 档优先级填满 ``limit``（每档内按最晚时限、
  请求身份升序）：先补发本会话已领但缺流水的请求，再发尚无人领的新请求，仅在前两档不足 ``limit`` 时才用本会话已领且已记流水的
  请求补足（避免旧租约占槽饿死新提醒，同时保留回路丢包重取能力）。没有提问工具的宿主问不了他，不给。
- 钟：判时限、清扫、算租约、续租用出口自己的钟（服务端，构造器注入）；宿主送来的 ``at`` 只当"取走时刻"存进取走记录
  （``claimed_at``，宿主按它判是不是重取）、抄进"说了"的流水。
- 取走时记"说了"：先写取走记录，再对这一次交出去的每一条（新取、续租、租约内原样再给都算）按 ``request_id`` 补流水——
  请求那一天的流水里没有才加（``runtime/foresight_said.py``，按支各一份），复用分流阶段惰性读出的流水缓存。读某一天流水抛
  ``OSError`` 时只隔离该桶、计入观测，不拖垮健康桶；写流水失败整次取抛出，同一会话下一次来取时补上。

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
from habitus.runtime.foresight_said import SaidLine, SaidLog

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
        #: 各支的传输状态（``<foresight_root>/<lane>/outlet``），合成一份读、按支写。
        self.store = OutletStores(stores)
        if set(said) != set(stores):
            raise ValueError("the reminder outlet keeps one said log per branch it serves")
        #: 各支"说了"的流水（``<foresight_root>/<lane>/said``）。
        self.said = dict(said)
        #: 服务端的钟：判时限、清扫、算租约都用它。
        self.clock = clock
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
        """租约过期的挪进历任（只有同一会话能续租）；过了最晚时限的取走记录删掉。读不出来的取走记录不知道它的最晚时限：与形状不对的同样删掉，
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
        """宿主来取：去掉过了时限的、被别的会话取走过的；按 3 档优先级（本会话缺流水恢复 → 新请求 → 本会话已记流水重取）
        在每档内按时限由近到远取 ``limit`` 条。``at`` 是宿主的钟，只当取走时刻。全部判完先写取走记录，再按身份补"说了"的流水。"""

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
            now = self.clock()
            self.sweep(now)
            handed, taken, known = self._hand_out(host, session, at, now, limit)
            for claim in taken:
                self.store.write_claim(claim.request.request_id, _encode_claim(claim))
            self._record_said(handed, known)
        self._observe(ObservationStatus.SUCCESS, "claim", {"host": host, "given": len(handed)})
        return tuple(self._claimed(claim, holder) for claim, holder in handed)

    def _hand_out(
        self, host: str, session: str, at: datetime, now: datetime, limit: int
    ) -> tuple[list[tuple[_Claim, _Holder]], list[_Claim], dict[tuple[str, date], set[str] | None]]:
        """按 3 档优先级选出这一次交出的最多 ``limit`` 条，并惰性缓存读到的流水 ID；时限和租约按服务端的 ``now``。"""

        claims = {key: _decode_claim(raw) for key, raw in self.store.claims().items()}
        rows = sorted(
            (_decode_request(row) for row in self.store.read_open()), key=lambda r: (r.deadline, r.request_id)
        )
        known: dict[tuple[str, date], set[str] | None] = {}
        failed_buckets: set[tuple[str, date]] = set()
        orphaned_said = 0
        tier1: list[tuple[OpenRequest, _Claim]] = []
        tier2: list[OpenRequest] = []
        tier3: list[tuple[OpenRequest, _Claim]] = []
        for request in rows:
            if request.deadline <= now:
                continue
            existing = claims.get(request.request_id)
            holders = (
                [] if existing is None else ([] if existing.holder is None else [existing.holder]) + existing.history
            )
            if any(holder.session != session for holder in holders):
                continue  # 被别的会话取走过：不再给（不管租约过没过期）
            # 有既有持有人时，续租与补流水都按旧取走记录里的请求走：读同一个桶，坏了在这里就隔离
            source = existing.request if existing is not None and holders else request
            seen = self._read_said_ids(source.lane, source.day, known, failed_buckets)
            if seen is None:
                continue  # 坏桶隔离，不拖垮健康桶
            in_said = request.request_id in seen
            if existing is not None and holders:
                (tier3 if in_said else tier1).append((request, existing))
            elif in_said:
                # 缺取走记录但流水已有（例如坏取走记录已被清扫）：归属未知，跳过
                orphaned_said += 1
            else:
                tier2.append(request)
        if failed_buckets:
            self._observe(ObservationStatus.FAILURE, "said_read", {"failed_buckets": len(failed_buckets)})
        if orphaned_said:
            self._observe(ObservationStatus.FAILURE, "claim_orphan_said", {"skipped": orphaned_said})
        selected: list[tuple[OpenRequest, _Claim | None]] = [*tier1, *((row, None) for row in tier2), *tier3][:limit]
        handed, taken = self._materialize(selected, host, session, at, now)
        return handed, taken, known

    def _read_said_ids(
        self,
        lane: str,
        day: date,
        known: dict[tuple[str, date], set[str] | None],
        failed: set[tuple[str, date]],
    ) -> set[str] | None:
        """惰性读取某个 ``(lane, day)`` 流水里已有的 ``request_id``；读盘抛 ``OSError`` 时记下并隔离该桶。"""

        bucket = (lane, day)
        if bucket not in known:
            try:
                known[bucket] = {line.request_id for line in self.said[lane].read(day).lines}
            except OSError:
                known[bucket] = None
                failed.add(bucket)
        return known[bucket]

    def _materialize(
        self,
        selected: Sequence[tuple[OpenRequest, _Claim | None]],
        host: str,
        session: str,
        at: datetime,
        now: datetime,
    ) -> tuple[list[tuple[_Claim, _Holder]], list[_Claim]]:
        """只对最终选中的请求新建或续租取走记录，避免未中选的旧单被意外续租。"""

        handed: list[tuple[_Claim, _Holder]] = []
        taken: list[_Claim] = []
        for request, existing in selected:
            if existing is None:
                claim = _Claim(request, self._label(request.lane, request.kind_token))
                claim.holder = _Holder(host, session, at, min(now + self.lease, request.deadline))
                taken.append(claim)
                handed.append((claim, claim.holder))
                continue
            if existing.holder is not None:
                handed.append((existing, existing.holder))  # 同一会话租约内：原样再给
                continue
            # 同一会话租约过期后再来取（一轮跑了半小时、转写还没回来）是续租、``claimed_at`` 不变——宿主按它判是不是同一次
            claimed_at = existing.history.pop().claimed_at
            existing.holder = _Holder(host, session, claimed_at, min(now + self.lease, request.deadline))
            taken.append(existing)
            handed.append((existing, existing.holder))
        return handed, taken

    def _record_said(
        self,
        handed: Sequence[tuple[_Claim, _Holder]],
        known: dict[tuple[str, date], set[str] | None] | None = None,
    ) -> None:
        """这一次交出去的每一条，请求那一天的流水里还没有这个 ``request_id`` 就加一行（崩在取走记录和流水之间的，由同一会话
        下一次来取补上）。"""

        cache: dict[tuple[str, date], set[str] | None] = {} if known is None else known
        for claim, holder in handed:
            request = claim.request
            bucket = (request.lane, request.day)
            log = self.said[request.lane]
            seen = cache.get(bucket)
            if seen is None:
                seen = {line.request_id for line in log.read(request.day).lines}
                cache[bucket] = seen
            if request.request_id in seen:
                continue
            log.append(
                SaidLine(request.request_id, request.kind_token, request.day, request.formed_at, holder.claimed_at)
            )
            seen.add(request.request_id)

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
