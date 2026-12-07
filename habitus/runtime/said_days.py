"""换代读"说了"的流水（裁定 130）：算权重表、算提醒表两步用的同一份读法。

按给的日子逐天读这一支的流水（``SaidLog.read``），转成 ``{日子: {词: [(到线时刻, 取走时刻), …]}}``（流水里的先后），读不出的
行按天计数。没接流水（``None``）、那一天没有文件是空的。某一天的文件读不了（不是"没有这个文件"）不在这里抛，作为事实交出去
（``failed``，那一天的错原样留着），由两步各自决定：算权重表按没有算、计数；提醒表往上抛。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date

from habitus.runtime.foresight_said import SaidLog
from habitus.scene.weights.gate_model import SaidMoment
from habitus.series import EventSeries


@dataclass(frozen=True)
class SaidDays:
    """读回的几天：``moments`` 只放读得出行的日子，``unreadable`` 只放有读不出的行的日子，``failed`` 是整份读不了的日子
    和读的时候的错。"""

    moments: Mapping[date, Mapping[str, list[SaidMoment]]]
    unreadable: Mapping[date, int]
    failed: Mapping[date, OSError]

    def of(self, day: date) -> Mapping[str, list[SaidMoment]]:
        """那一天的 ``{词: [(到线, 取走), …]}``；没有是空的。"""

        return self.moments.get(day, {})

    def unreadable_on(self, days: Iterable[date]) -> int:
        """这几天里读不出的行数。"""

        return sum(self.unreadable.get(day, 0) for day in days)

    def require(self, days: Iterable[date]) -> None:
        """这几天里有整份读不了的，抛最早那一天读的时候的错。"""

        for day in sorted(set(days)):
            if day in self.failed:
                raise self.failed[day]


def lane_days(series: EventSeries, lane: str) -> set[date]:
    """序列里这一支有记录的日子。"""

    return {record.day for record in series.records if record.lane == lane}


def read_said(log: SaidLog | None, days: Iterable[date]) -> SaidDays:
    """逐天读 ``days`` 里每一天的流水；``log`` 是 None（没接）时什么都不读。"""

    if log is None:
        return SaidDays({}, {}, {})
    moments: dict[date, dict[str, list[SaidMoment]]] = {}
    unreadable: dict[date, int] = {}
    failed: dict[date, OSError] = {}
    for day in sorted(set(days)):
        try:
            read = log.read(day)
        except OSError as exc:
            failed[day] = exc
            continue
        for line in read.lines:
            moments.setdefault(day, {}).setdefault(line.word, []).append((line.reached_at, line.claimed_at))
        if read.unreadable:
            unreadable[day] = read.unreadable
    return SaidDays(moments, unreadable, failed)


__all__ = ["SaidDays", "lane_days", "read_said"]
