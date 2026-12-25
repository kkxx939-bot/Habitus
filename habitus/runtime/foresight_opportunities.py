"""白天判交来的机会 → 可取清单里有稳定身份的请求（裁定 133）。

一次机会按\"这一段开段以后\"锚定（``formed_at >= segment_started_at``），不按今天说了几次、不按段号：

1. 这一段里已经说过（流水里有一行到线时刻不早于开段，或有一条已经问到了的领取）：这一段办完了，不挂。
2. 这一段里有一条仍在活跃租约内、还没问到、没过时限的领取：恰好一条就沿用它（身份、冻结的形成时刻和话、持有人都不动；
   同日旧格式的身份和迟到事件把段号切开的都这样接上）；不止一条（合并、重切以后归属说不清）这一段先不挂。租约过期仍未
   问到的不再锁死这一段，落入第 3 步按名额签发新身份，供当前在用的任意宿主领取。
3. 没有活跃租约内的领取：清单里恰好有一条这一段的、没人领的就沿用它的身份与首次到线锚点（保住原形成时刻与冻结把握，
   仅刷新时限和话；旧文件缺把握时补填），否则分一个新身份 ``<lane>.<YYYYMMDD>.<词>.r<序号>``（同段已有过期领取时沿用
   其最早首次到线锚点）。这两种都先看名额：已经说了的 + 租约还在、还没问到的别的领取 + 这一条不能超过一天最多问几次；
   租约过期还没问到的不占名额。

序号存在 ``outlet/sequences.json``，取它与盘上（清单、领取、流水）已有的最大号再加一，重启、清扫以后也不复用；顺手清掉两天
以前的键。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta

from habitus.foundation.observability import ObservationStatus
from habitus.infrastructure.store.filesystem import DurablePathIntegrityError
from habitus.runtime.foresight_claims import ClaimRecord, OpenRequest
from habitus.runtime.foresight_feedback import ClaimBook, OpenOpportunity, day_usage, with_limit
from habitus.runtime.foresight_outlet_store import OutletStore
from habitus.runtime.foresight_said import SaidLine

_KEPT_DAYS = 2
_IO_ERRORS = (OSError, DurablePathIntegrityError)


def advance_sequences(store: OutletStore, rows: Sequence[OpenRequest], *, now: datetime) -> None:
    """把 ``publish()`` 写进清单的请求号同步推进 ``sequences.json`` 水位，防止随后切 ``publish_opportunities`` 复用旧号。"""

    if not rows:
        return
    counters = store.read_sequences()
    before = dict(counters)
    for row in rows:
        prefix = f"{row.lane}.{row.day:%Y%m%d}.{row.kind_token}."
        number = _number(row.request_id, prefix)
        if number is not None:
            key = f"{row.day.isoformat()}:{row.kind_token}"
            counters[key] = max(counters.get(key, 0), number)
    _prune(counters, now)
    if counters != before:
        store.write_sequences(counters)


def resolve_opportunities(
    opportunities: Sequence[OpenOpportunity],
    *,
    book: ClaimBook,
    store: OutletStore,
    previous: Sequence[OpenRequest],
    now: datetime,
) -> list[OpenRequest]:
    claims = book.load()
    counters = store.read_sequences()
    before = dict(counters)
    cache: dict[tuple[str, date], tuple[SaidLine, ...] | None] = {}
    feedback_cache: dict[tuple[str, date], set[str]] = {}
    failed: set[tuple[str, date]] = set()
    rows: list[OpenRequest] = []
    for opportunity in opportunities:
        said = book.said_lines(opportunity.lane, opportunity.day, cache, failed)
        if said is None:
            continue  # 那一天的流水读不了：不知道说没说过，先不挂
        fb_ids = _feedback_ids(book, opportunity.lane, opportunity.day, feedback_cache)
        row = _resolve(opportunity, claims, said, fb_ids, previous, counters, now)
        if row is not None:
            rows.append(row)
    if failed:
        book.observe(ObservationStatus.FAILURE, "said_read", {"failed_buckets": len(failed)})
    _prune(counters, now)
    if counters != before:
        store.write_sequences(counters)
    return rows


def _feedback_ids(book: ClaimBook, lane: str, day: date, cache: dict[tuple[str, date], set[str]]) -> set[str]:
    bucket = (lane, day)
    if bucket not in cache:
        try:
            cache[bucket] = book.feedback[lane].request_ids(day)
        except _IO_ERRORS:
            cache[bucket] = set()
    return cache[bucket]


def _utc(moment: datetime) -> datetime:
    return moment.astimezone(UTC)


def _resolve(
    opportunity: OpenOpportunity,
    claims: Mapping[str, ClaimRecord],
    said: Sequence[SaidLine],
    feedback_ids: Iterable[str],
    previous: Sequence[OpenRequest],
    counters: dict[str, int],
    now: datetime,
) -> OpenRequest | None:
    topic, opened_utc, now_utc = opportunity.topic, _utc(opportunity.segment_started_at), _utc(now)
    if any(line.word == opportunity.kind_token and _utc(line.reached_at) >= opened_utc for line in said):
        return None
    mine = [c for c in claims.values() if c.request.topic == topic and _utc(c.request.formed_at) >= opened_utc]
    if any(claim.asked is not None for claim in mine):
        return None
    live = [
        c
        for c in mine
        if c.holder is not None and _utc(c.holder.lease_until) > now_utc and _utc(c.request.deadline) > now_utc
    ]
    if len(live) == 1:
        return with_limit(live[0].request, opportunity.daily_limit)
    if live:
        return None
    if opportunity.daily_limit is not None and day_usage(claims, said, topic, now) + 1 > opportunity.daily_limit:
        return None
    unclaimed = [
        r for r in previous if r.topic == topic and _utc(r.formed_at) >= opened_utc and r.request_id not in claims
    ]
    if len(unclaimed) == 1:
        held = unclaimed[0]
        request_id = held.request_id
        formed_at = held.formed_at
        confidence = opportunity.confidence if held.confidence is None else held.confidence
    else:
        request_id = _allocate(
            opportunity,
            counters,
            (*claims, *(row.request_id for row in previous), *_ids(said), *feedback_ids),
        )
        formed_at, confidence = _first_anchor(mine, opportunity)
    return OpenRequest(
        request_id,
        opportunity.kind_token,
        opportunity.text,
        opportunity.deadline,
        formed_at,
        opportunity.level,
        opportunity.day,
        opportunity.lane,
        opportunity.daily_limit,
        confidence,
    )


def _first_anchor(mine: Sequence[ClaimRecord], opportunity: OpenOpportunity) -> tuple[datetime, float | None]:
    """同段历史上已有过期领取时，沿用其最早首次到线的形成时刻与冻结把握；否则用本轮机会。"""

    if not mine:
        return opportunity.formed_at, opportunity.confidence
    ordered = sorted(mine, key=lambda item: (item.request.formed_at.astimezone(UTC), item.request.request_id))
    confidence = next(
        (item.request.confidence for item in ordered if item.request.confidence is not None),
        opportunity.confidence,
    )
    return ordered[0].request.formed_at, confidence


def _ids(said: Iterable[SaidLine]) -> list[str]:
    return [line.request_id for line in said]


def _allocate(opportunity: OpenOpportunity, counters: dict[str, int], known: Iterable[str]) -> str:
    prefix = f"{opportunity.lane}.{opportunity.day:%Y%m%d}.{opportunity.kind_token}."
    key = f"{opportunity.day.isoformat()}:{opportunity.kind_token}"
    used = [number for number in (_number(identity, prefix) for identity in known) if number is not None]
    number = max([counters.get(key, 0), *used]) + 1
    counters[key] = number
    return f"{prefix}r{number}"


def _number(identity: str, prefix: str) -> int | None:
    """身份里的序号：新格式 ``…r<n>``、同日旧格式 ``…<n>`` 都认，别的给 None。"""

    if not identity.startswith(prefix):
        return None
    suffix = identity[len(prefix) :].removeprefix("r")
    return int(suffix) if suffix.isascii() and suffix.isdigit() else None


def _prune(counters: dict[str, int], now: datetime) -> None:
    floor = now.date() - timedelta(days=_KEPT_DAYS)
    for key in list(counters):
        try:
            day = date.fromisoformat(key.split(":", 1)[0])
        except ValueError:
            del counters[key]
            continue
        if day < floor:
            del counters[key]


__all__ = ["advance_sequences", "resolve_opportunities"]
