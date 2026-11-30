"""白天实时记过线的一行和第二天的对账（裁定 119，纯函数）：白天记下的每一条，在事后算的那一天的整天结果里找同一个词"开始不晚于
白天看到的时刻"的最后一段，按它落在哪一段数，不按同一刻对；事后过了线、没有任何一条落进去的段分"一开就结束的"和别的。读写
记录文件不在这里（``runtime.daytime_log``）。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from habitus.scene.weights.crossings import DayCrossings, Kind, SegmentCrossing
from habitus.scene.weights.model import Answer, Signal


@dataclass(frozen=True)
class DaytimeLine:
    """白天记下的一条：看到的时刻、这一轮的 key 与判断编号、词、那一天、段号、过线那一刻、哪一类、把握、去掉这一刻新出现的
    信息以后的把握、这一刻新出现的信息、够不够多、用的表的截止日。"""

    seen_at: datetime
    key: str
    judgement_id: str
    word: str
    day: date
    segment: int
    crossed_at: datetime
    kind: Kind
    confidence: float
    without_new: float
    new: tuple[Signal, ...]
    enough: bool
    table_through: date


def empty_reconciliation() -> dict[str, Any]:
    """对账的数全是 0（没接、或那一天没有白天的文件）。"""

    return {
        "recorded": 0,
        "unreadable": 0,
        "landed_crossed": 0,
        "landed_not_crossed": 0,
        "no_segment": 0,
        "extra_same_segment": 0,
        "later": {"done_after": 0, "already_started": 0, "not_done": 0, "unknown": 0},
        "missed": {"instant": 0, "other": 0},
        "other_table": 0,
    }


def add_reconciliation(total: dict[str, Any], one: Mapping[str, Any]) -> dict[str, Any]:
    """几天的数加在一起。"""

    return {
        key: add_reconciliation(value, one[key]) if isinstance(value, dict) else value + one[key]
        for key, value in total.items()
    }


def reconcile(lines: Sequence[DaytimeLine], unreadable: int, record: DayCrossings) -> dict[str, Any]:
    """一天白天记的各行对事后算的那一天：每一条落在哪一段、那一段事后过没过线、后来怎样；事后过了线、没有任何一条落进去的段
    分"一开就结束的"和别的；白天用的表的截止日和事后那张不一样的另数。"""

    found = empty_reconciliation()
    found["recorded"], found["unreadable"] = len(lines), unreadable
    by_word: dict[str, list[SegmentCrossing]] = {}
    for item in record.segments:
        by_word.setdefault(item.word, []).append(item)
    landed: Counter[tuple[str, int]] = Counter()
    for line in lines:
        found["other_table"] += int(line.table_through != record.table_through)
        segment = _landing(by_word.get(line.word, ()), line.seen_at)
        if segment is None:
            found["no_segment"] += 1
            continue
        landed[(segment.word, segment.number)] += 1
        found["landed_crossed" if segment.crossing is not None else "landed_not_crossed"] += 1
        found["later"][_afterwards(segment, line.seen_at)] += 1
    found["extra_same_segment"] = sum(count - 1 for count in landed.values())
    for item in record.segments:
        if item.crossing is not None and (item.word, item.number) not in landed:
            found["missed"]["instant" if item.started_at == item.ended_at else "other"] += 1
    return found


def _landing(segments: Sequence[SegmentCrossing], seen_at: datetime) -> SegmentCrossing | None:
    """同一个词开始不晚于白天看到的时刻的最后一段（段按段号排好）。"""

    started = [item for item in segments if item.started_at <= seen_at]
    return max(started, key=lambda item: item.number) if started else None


def _afterwards(segment: SegmentCrossing, seen_at: datetime) -> str:
    """之后做了（他开始做的时刻晚于白天看到的时刻）/ 看到时他其实已经开始做了 / 没做 / 不知道。"""

    if segment.answer is Answer.DONE:
        return "done_after" if segment.ended_at > seen_at else "already_started"
    return "not_done" if segment.answer is Answer.NOT_DONE else "unknown"


__all__ = ["DaytimeLine", "add_reconciliation", "empty_reconciliation", "reconcile"]
