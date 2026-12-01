"""换代里"昨天的过线"那一步要的材料怎么搬（裁定 118）：这一代的序列、语义树一步交出的概念集（上下级）、当地日历、盘上的权重表
→ ``scene.weights`` 算出每一天的过线 → 一天一份写盘。算法全在 ``scene.weights``，这里只取材料、调用、落盘。

- 算哪几天：盘上最晚一份过线记录的后一天起到昨天，每一天一份（漏掉的日子在这里补上）；一份都没有、或最晚一份就是昨天，
  只算昨天（同一天重算整份盖掉）。
- 某一天用哪张表：盘上截止日早于那一天的最晚一张；没有就那一天不算、不写，数进"没有表的日子"；截止日不是前一天的照算，数进
  "用了更早的表的日子"。
- 对账（裁定 119）：算出的每一天顺带读那一天白天实时记的过线（``daytime``，组合根注入；没接、或那一天没有白天的文件，数都是
  0），按落在事后算的哪一段对，几天的数加在一起进这一步的报告（``daytime``）；白天的文件不改写，事后的记录形状不变。
- 按天数清：白天的文件和事后的记录一起清（``prune``），由换代在这一代写成以后调（``runtime.generation_runner``），这一步不清。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from habitus.conditions import DayTypeCalendar
from habitus.runtime.daytime_log import DaytimeLog
from habitus.runtime.generation_weights import parents_of
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.weights import WeightsConfig, day_calendar, lane_history
from habitus.scene.weights.crossing_store import CrossingStore
from habitus.scene.weights.crossings import CrossedDay, CrossingRule, DayCrossings, crossings_of_day, tally
from habitus.scene.weights.daytime import add_reconciliation, empty_reconciliation, reconcile
from habitus.scene.weights.store import WeightStore
from habitus.series import EventSeries


@dataclass(frozen=True)
class CrossingRun:
    """这一代算出来的：算了的每一天、没有表的日子、用了更早的表的日子，和这几天白天记的过线对账的数。"""

    days: tuple[CrossedDay, ...]
    no_table_days: tuple[date, ...]
    earlier_table_days: tuple[date, ...]
    daytime: dict[str, Any] = field(default_factory=empty_reconciliation)

    def report(self) -> dict[str, object]:
        """这一步的报告：只有数与日子，不带词和信息的文字（进本地报告，也压平进 span）。"""

        computed = [item.record.day for item in self.days]
        return {
            "days": {
                "count": len(computed),
                "first": computed[0].isoformat() if computed else None,
                "last": computed[-1].isoformat() if computed else None,
            },
            "no_table_days": len(self.no_table_days),
            "earlier_table_days": len(self.earlier_table_days),
            **tally([item.record for item in self.days], unlisted=sum(item.unlisted for item in self.days)),
            "daytime": self.daytime,
        }


class LaneCrossings:
    """一支的过线记录：``weights`` 是这一支的权重表存储（只读），``store`` 是过线记录的存储，数值由组合根抄好；``daytime`` 是这一支
    白天实时记的过线（只读；没接是 None）。"""

    def __init__(
        self,
        weights: WeightStore,
        store: CrossingStore,
        config: WeightsConfig,
        rule: CrossingRule,
        daytime: DaytimeLog | None = None,
    ) -> None:
        if weights.lane != store.lane:
            raise ValueError("the weight tables and the crossing records must belong to the same lane")
        self.weights, self.store, self.config, self.rule = weights, store, config, rule
        self.daytime = daytime

    def refresh(
        self, series: EventSeries, concepts: ConceptSet, calendar: DayTypeCalendar, *, yesterday: date
    ) -> CrossingRun:
        history = lane_history(series, lane=self.store.lane, parents=parents_of(concepts), calendar=calendar)
        # TODO(BHV-PHYSICAL-LATE-001): 某一天的过线算完以后才送到的物理数据不会让那一天的过线记录重算。
        latest = self.store.latest_day()
        day = yesterday if latest is None else min(latest + timedelta(days=1), yesterday)
        crossed: list[CrossedDay] = []
        missing: list[date] = []
        earlier: list[date] = []
        reconciled = empty_reconciliation()
        while day <= yesterday:
            table = self.weights.latest(before=day)
            if table is None:
                missing.append(day)
            else:
                if table.through != day - timedelta(days=1):
                    earlier.append(day)
                events = [event for event in history.events if abs((event.day - day).days) <= 1]
                found = crossings_of_day(
                    table, events, day_calendar(day, calendar), history.unseen, self.config, self.rule
                )
                self.store.write(found.record)
                crossed.append(found)
                reconciled = add_reconciliation(reconciled, self._reconcile(found.record))
            day += timedelta(days=1)
        return CrossingRun(tuple(crossed), tuple(missing), tuple(earlier), reconciled)

    def prune(self, yesterday: date, kept_days: int) -> None:
        """事后的记录与白天的文件里早于 ``yesterday − kept_days`` 的删掉。"""

        self.store.prune(yesterday, kept_days)
        if self.daytime is not None:
            self.daytime.prune(yesterday, kept_days)

    def _reconcile(self, record: DayCrossings) -> dict[str, Any]:
        if self.daytime is None:
            return empty_reconciliation()
        read = self.daytime.read(record.day)
        return reconcile(read.lines, read.unreadable, record) if read.found else empty_reconciliation()


__all__ = ["CrossingRun", "LaneCrossings"]
