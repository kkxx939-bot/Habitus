"""换代里"提醒表"那一步要的材料怎么搬（裁定 128）：这一代的序列、语义树一步交出的概念集（上下级）、当地日历、盘上的权重表
和提醒表记录 → ``scene.weights`` 算出每一天的账和当晚的提醒表 → 一天一份写盘。算法全在 ``scene.weights``，这里只取材料、调用、
落盘。

- 算哪几天：盘上最晚一份读得出的记录的后一天起到昨天，每一天一份（漏掉的日子在这里补上）；一份都没有、或最晚一份就是昨天，
  只算昨天（同一天重算整份盖掉）。
- 上一晚的表：日子严格早于要算的第一天的最晚一份读得出的记录；一份都没有用起步表。之后每算成一天，下一天接它。
- 某一天用哪张权重表：盘上截止日早于那一天的最晚一张；没有就那一天不算、不写，数进"没有表的日子"，线和状态原样带到下一天；
  截止日不是前一天的照算，数进"用了更早的表的日子"。
- 规矩（``rules``）由组合根按启动时读到的配置给一份，这一次补算的每一天都用它。
- "说了"（裁定 129）：接了这一支的流水（``said``，组合根注入，只读）就读那一天的，``{词: [(到线时刻, 取走时刻), …]}`` 交给
  ``settle_day``；补算几天每天读各自那一天的；没接、或那一天没有文件就是空的。读不出的行数进报告 ``said.unreadable``；没有
  能用的权重表、那一天不算的，那一天流水里读得出的行数进 ``said.no_table``（不回头补算）。那一天算完以后才进流水的不处理。
- 对账：算出的每一天顺带读那一天白天判的文件（``daytime``，组合根注入；没接、或那一天没有白天的文件，数都是 0），按落在
  晚上算的哪一段对，几天的数加在一起进这一步的报告（``daytime``）；白天的文件不改写。
- 按天数清：白天的文件、"说了"的流水和提醒表记录一起清（``prune``），由换代在这一代写成以后调（``runtime.generation_runner``），这一步不清。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from habitus.conditions import DayTypeCalendar
from habitus.runtime.daytime_log import DaytimeLog
from habitus.runtime.foresight_said import SaidLog
from habitus.runtime.generation_weights import parents_of
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.weights import LaneHistory, WeightsConfig, day_calendar, lane_history
from habitus.scene.weights.daytime import add_reconciliation, empty_reconciliation, reconcile
from habitus.scene.weights.gate_day import GateDay, SettledDay, settle_day, tally
from habitus.scene.weights.gate_model import GateRules, GateTable, SaidMoment, starting_table
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.store import WeightStore
from habitus.series import EventSeries


@dataclass(frozen=True)
class GateRun:
    """这一代算出来的：算了的每一天、没有表的日子、用了更早的表的日子，这几天白天记的到线对账的数，"说了"的流水里读不出的
    行数和没算的日子里的行数。"""

    days: tuple[SettledDay, ...]
    no_table_days: tuple[date, ...]
    earlier_table_days: tuple[date, ...]
    daytime: dict[str, Any] = field(default_factory=empty_reconciliation)
    said_unreadable: int = 0
    said_no_table: int = 0

    def report(self) -> dict[str, object]:
        """这一步的报告：只有数与日子，不带词和信息的文字（进本地报告，也压平进 span）。"""

        computed = [item.record.day for item in self.days]
        counted = tally(self.days)
        said = {**counted["said"], "unreadable": self.said_unreadable, "no_table": self.said_no_table}
        return {
            "days": {
                "count": len(computed),
                "first": computed[0].isoformat() if computed else None,
                "last": computed[-1].isoformat() if computed else None,
            },
            "no_table_days": len(self.no_table_days),
            "earlier_table_days": len(self.earlier_table_days),
            **counted,
            "said": said,
            "daytime": self.daytime,
        }


class LaneGate:
    """一支的提醒表：``weights`` 是这一支的权重表存储（只读），``store`` 是提醒表记录的存储，数值与规矩由组合根抄好；
    ``daytime`` 是这一支白天判的文件、``said`` 是这一支"说了"的流水（都只读；没接是 None）。"""

    def __init__(
        self,
        weights: WeightStore,
        store: GateStore,
        config: WeightsConfig,
        rules: GateRules,
        daytime: DaytimeLog | None = None,
        said: SaidLog | None = None,
    ) -> None:
        if weights.lane != store.lane:
            raise ValueError("the weight tables and the gate records must belong to the same lane")
        self.weights, self.store, self.config, self.rules = weights, store, config, rules
        self.daytime = daytime
        self.said = said

    def refresh(
        self, series: EventSeries, concepts: ConceptSet, calendar: DayTypeCalendar, *, yesterday: date
    ) -> GateRun:
        history = lane_history(
            series,
            lane=self.store.lane,
            parents=parents_of(concepts),
            calendar=calendar,
            said={},
            window_seconds=self.config.merge_window_seconds,
        )
        # TODO(BHV-PHYSICAL-LATE-001): 某一天的提醒表算完以后才送到的物理数据不会让那一天的记录重算。
        latest = self.store.latest()
        day = yesterday if latest is None else min(latest.day + timedelta(days=1), yesterday)
        found = self.store.latest(before=day)
        last, previous = (starting_table(self.rules), None) if found is None else (found.table, found.day)
        settled: list[SettledDay] = []
        missing: list[date] = []
        earlier: list[date] = []
        reconciled = empty_reconciliation()
        unreadable = no_table = 0
        while day <= yesterday:
            said, spoiled = self._said_of(day)
            unreadable += spoiled
            one = self._settle(history, calendar, day, last, previous, earlier, said)
            if one is None:
                missing.append(day)
                no_table += sum(len(moments) for moments in said.values())
            else:
                settled.append(one)
                reconciled = add_reconciliation(reconciled, self._reconcile(one.record))
                last, previous = one.record.table, day
            day += timedelta(days=1)
        return GateRun(tuple(settled), tuple(missing), tuple(earlier), reconciled, unreadable, no_table)

    def _settle(
        self,
        history: LaneHistory,
        calendar: DayTypeCalendar,
        day: date,
        last: GateTable,
        previous: date | None,
        earlier: list[date],
        said: dict[str, list[SaidMoment]],
    ) -> SettledDay | None:
        """算一天、写盘；那一天没有能用的权重表是 None（不算不写）。"""

        table = self.weights.latest(before=day)
        if table is None:
            return None
        if table.through != day - timedelta(days=1):
            earlier.append(day)
        events = [event for event in history.events if abs((event.day - day).days) <= 1]
        settled = settle_day(
            table, events, day_calendar(day, calendar), history.unseen, self.config, self.rules, last, previous, said
        )
        self.store.write(settled.record)
        return settled

    def prune(self, yesterday: date, kept_days: int) -> None:
        """提醒表记录、白天的文件、"说了"的流水里早于 ``yesterday − kept_days`` 的删掉（最晚一份读得出的提醒表记录不删）。"""

        self.store.prune(yesterday, kept_days)
        if self.daytime is not None:
            self.daytime.prune(yesterday, kept_days)
        if self.said is not None:
            self.said.prune(yesterday, kept_days)

    def _said_of(self, day: date) -> tuple[dict[str, list[SaidMoment]], int]:
        """那一天的"说了"：``{词: [(到线时刻, 取走时刻), …]}``（流水里的先后）和读不出的行数；没接流水、没有文件是空的。"""

        if self.said is None:
            return {}, 0
        read = self.said.read(day)
        moments: dict[str, list[SaidMoment]] = {}
        for line in read.lines:
            moments.setdefault(line.word, []).append((line.reached_at, line.claimed_at))
        return moments, read.unreadable

    def _reconcile(self, record: GateDay) -> dict[str, Any]:
        if self.daytime is None:
            return empty_reconciliation()
        read = self.daytime.read(record.day)
        return reconcile(read.lines, read.unreadable, record) if read.found else empty_reconciliation()


__all__ = ["GateRun", "LaneGate"]
