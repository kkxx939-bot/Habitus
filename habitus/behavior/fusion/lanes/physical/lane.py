"""物理 lane：上游的一份交付 → 每段行为一条判断、每段没在看的时间一条空白。"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timedelta

from habitus.behavior.fusion.lanes.physical.ledger import AcceptedSpan, SpanKind
from habitus.behavior.fusion.lanes.physical.model import (
    CoverageSpan,
    PhysicalDelivery,
    PhysicalDeliveryError,
    PhysicalSegment,
)
from habitus.behavior.fusion.lanes.physical.recorder import PhysicalSegmentRecorder, UnitDisposition, gap_unit


@dataclass(frozen=True)
class UnitOutcome:
    """一段行为或一段空白的处理结果，供回执与可观测用。"""

    unit: PhysicalSegment | CoverageSpan
    disposition: UnitDisposition


class PhysicalLane:
    """把一份交付里的段依次处理掉。中途出错就整体抛出，调用方之后把同一份交付再送一遍；
    已经写过的段重来时会被认出来、不重复写。"""

    def __init__(self, recorder: PhysicalSegmentRecorder, *, max_backfill_days: int) -> None:
        if max_backfill_days < 1:
            raise ValueError("max_backfill_days must be a positive integer")
        self.recorder = recorder
        self.max_backfill_days = max_backfill_days
        self._one_at_a_time = threading.Lock()

    def consume(self, delivery: PhysicalDelivery) -> tuple[UnitOutcome, ...]:
        with self._one_at_a_time:
            self._within_backfill(delivery)
            pieces = self._reconciled(delivery)  # 先对一遍，矛盾的整份拒收，什么都不写
            covered = self.recorder.covered()
            outcomes = [
                UnitOutcome(segment, self.recorder.record_segment(delivery.device, segment, covered))
                for segment in delivery.segments
            ]
            for span, remaining in pieces:
                dispositions = [
                    self.recorder.record_gap(delivery.device, started_at, ended_at, span.state, covered)
                    for started_at, ended_at in remaining
                ]
                recorded = UnitDisposition.RECORDED in dispositions
                outcomes.append(
                    UnitOutcome(span, UnitDisposition.RECORDED if recorded else UnitDisposition.ALREADY_RECORDED)
                )
            return tuple(outcomes)

    def _within_backfill(self, delivery: PhysicalDelivery) -> None:
        starts = [segment.started_at for segment in delivery.segments] + [span.started_at for span in delivery.coverage]
        if not starts:
            return
        earliest = self.recorder.clock() - timedelta(days=self.max_backfill_days)
        if min(starts) < earliest:
            raise PhysicalDeliveryError(
                f"a unit starts before the {self.max_backfill_days}-day backfill span the ledger remembers"
            )

    def _reconciled(self, delivery: PhysicalDelivery) -> list[tuple[CoverageSpan, list[tuple[datetime, datetime]]]]:
        ledger, device = self.recorder.ledger, delivery.device
        moments = [edge for segment in delivery.segments for edge in (segment.started_at, segment.ended_at)]
        moments += [edge for span in delivery.coverage for edge in (span.started_at, span.ended_at)]
        if not moments:
            return []
        known = ledger.spans(device, min(moments), max(moments))
        unobserved = [item for item in known if item.kind is SpanKind.UNOBSERVED]
        segments = [item for item in known if item.kind is SpanKind.SEGMENT]
        for segment in delivery.segments:
            if ledger.accepted(device, f"segment#{segment.segment_id}", segment.started_at) is not None:
                continue  # 收过的段：是重发还是改判由写的那一步分
            if _starts_inside(segment.started_at, unobserved):
                raise PhysicalDeliveryError(
                    f"segment {segment.segment_id} starts inside a span already recorded as unobserved"
                )
            if any(_overlap(segment.started_at, segment.ended_at, item) for item in segments):
                raise PhysicalDeliveryError(
                    f"segment {segment.segment_id} overlaps a segment already recorded under another id"
                )
        pieces: list[tuple[CoverageSpan, list[tuple[datetime, datetime]]]] = []
        for span in delivery.gaps:
            if ledger.accepted(device, gap_unit(span.started_at, span.ended_at), span.started_at) is not None:
                pieces.append((span, []))
                continue
            for item in segments:
                if span.started_at <= item.started_at < span.ended_at:
                    raise PhysicalDeliveryError(
                        "an unobserved span covers the start of a segment that was already recorded"
                    )
            pieces.append((span, _subtract(span.started_at, span.ended_at, unobserved)))
        return pieces


def _starts_inside(moment: datetime, spans: list[AcceptedSpan]) -> bool:
    return any(item.started_at <= moment < item.ended_at for item in spans)


def _overlap(started_at: datetime, ended_at: datetime, span: AcceptedSpan) -> bool:
    if (started_at, ended_at) == (span.started_at, span.ended_at):
        return True
    return started_at < span.ended_at and span.started_at < ended_at


def _subtract(started_at: datetime, ended_at: datetime, spans: list[AcceptedSpan]) -> list[tuple[datetime, datetime]]:
    remaining: list[tuple[datetime, datetime]] = []
    cursor = started_at
    for item in spans:
        if item.ended_at <= cursor or item.started_at >= ended_at:
            continue
        if item.started_at > cursor:
            remaining.append((cursor, item.started_at))
        cursor = max(cursor, item.ended_at)
        if cursor >= ended_at:
            break
    if cursor < ended_at:
        remaining.append((cursor, ended_at))
    # 小账上的时段是 UTC；切出来的每一截写回上游这段自己的偏移（行为树上的时间都带发生地的本地偏移）。
    zone = started_at.tzinfo
    return [(begin.astimezone(zone), end.astimezone(zone)) for begin, end in remaining]


__all__ = ["PhysicalLane", "UnitOutcome"]
