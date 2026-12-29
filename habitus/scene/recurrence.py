"""复现规律：每个在用节点自己"隔多久又来"，登记在语义树上，习惯卡片上的数从这里来。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from habitus.scene.concepts.model import ConceptSet
from habitus.series.model import EventSeries
from habitus.temporal import Coverage, DayInterval, OccurrenceDay, Rulers, coverage_of, kind_reading


@dataclass(frozen=True)
class Recurrence:
    """一个在用节点的复现：哪条 lane、按天的发生、相邻的间隔。"""

    kind_token: str
    lane: str
    days: tuple[OccurrenceDay, ...]
    intervals: tuple[DayInterval, ...]


def coverage_by_lane(series: EventSeries, rulers: Rulers) -> Mapping[str, Coverage]:
    """序列里每条 lane 的观测覆盖（复现用的就是这一份）。"""

    lanes = sorted({record.lane for record in series.records})
    return MappingProxyType({lane: coverage_of(series, lane, slot_minutes=rulers.slot_minutes) for lane in lanes})


def recurrences_of(
    series: EventSeries, rulers: Rulers, concepts: ConceptSet, coverage: Mapping[str, Coverage] | None = None
) -> Mapping[str, Recurrence]:
    """每个在用节点（没停用的行为概念）的复现，记录范围是它管的编号；序列里一条都没有的不登记。``coverage`` 是已经算好的
    各 lane 覆盖（没给就现算）。"""

    lanes = coverage if coverage is not None else coverage_by_lane(series, rulers)
    found: dict[str, Recurrence] = {}
    for identity in sorted(concepts.behaviors()):
        concept = concepts[identity]
        if concept.retired:
            continue
        kind = concept.classes[0]
        managed = series.records_of(frozenset(concept.classes))
        direct = {record.day for record in managed if record.kind_token == kind}
        records = tuple(
            record if record.kind_token == kind else replace(record, reminded=True)
            for record in managed
            if record.kind_token == kind or record.day not in direct
        )
        if not records:
            continue
        lane = records[0].lane
        reading = kind_reading(records, lanes[lane], rulers)
        found[kind] = Recurrence(kind_token=kind, lane=lane, days=reading.days, intervals=reading.intervals)
    return MappingProxyType(found)


__all__ = ["Recurrence", "coverage_by_lane", "recurrences_of"]
