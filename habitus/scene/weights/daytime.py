"""白天判的一行和第二天的对账（裁定 128、129，纯函数）：白天记下的每一条，在晚上算的那一天的记录里找同一个词"开段不晚于
白天看到的时刻"的最后一段（``gate_facts.landing``，和"说了"落段同一个函数；这里喂的是看到的时刻），按它落在哪一段数，不按
同一刻对；"晚上到线"是那一段按上一晚该词生效门槛有到线的时刻；晚上到了线、没有任何一条落进去的段分"一开就结束的"和别的；白天用的
权重表、提醒表和晚上那一份不一样的另数；对账不读白天的判定。读写记录文件不在这里（``runtime.daytime_log``）。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from habitus.scene.weights.gate_day import GateDay, GateEntry
from habitus.scene.weights.gate_facts import landing
from habitus.scene.weights.gate_model import Verdict
from habitus.scene.weights.model import Answer


@dataclass(frozen=True)
class DaytimeLine:
    """白天记下的一条：看到的时刻、这一轮的 key 与判断编号、词、那一天、段号，和这一段第一次被看到此刻在线上（他又没在做）
    那一轮的到线时刻（那时这一段最后一个时刻）、把握、门禁的判定（"说"或挡在第几关；不是"写没写进出口"）、用的权重表的
    截止日、用的提醒表记录的日子（起步表是 ``None``）。"""

    seen_at: datetime
    key: str
    judgement_id: str
    word: str
    day: date
    segment: int
    reached_at: datetime
    confidence: float
    verdict: Verdict
    table_through: date
    gate_day: date | None


def empty_reconciliation() -> dict[str, Any]:
    """对账的数全是 0（没接、或那一天没有白天的文件）。"""

    return {
        "recorded": 0,
        "unreadable": 0,
        "landed_reached": 0,
        "landed_not_reached": 0,
        "no_segment": 0,
        "extra_same_segment": 0,
        "later": {"done_after": 0, "already_started": 0, "not_done": 0, "unknown": 0},
        "missed": {"instant": 0, "other": 0},
        "other_table": 0,
        "other_gate": 0,
    }


def add_reconciliation(total: dict[str, Any], one: Mapping[str, Any]) -> dict[str, Any]:
    """几天的数加在一起。"""

    return {
        key: add_reconciliation(value, one[key]) if isinstance(value, dict) else value + one[key]
        for key, value in total.items()
    }


def reconcile(lines: Sequence[DaytimeLine], unreadable: int, record: GateDay) -> dict[str, Any]:
    """一天白天记的各行对晚上算的那一天：每一条落在哪一段、那一段晚上到没到线、后来怎样；晚上到了线、没有任何一条落进去的段
    分"一开就结束的"和别的；白天用的权重表的截止日、提醒表的日子和晚上那一份不一样的另数。"""

    found = empty_reconciliation()
    found["recorded"], found["unreadable"] = len(lines), unreadable
    by_word: dict[str, dict[int, GateEntry]] = {}
    for item in record.segments:
        by_word.setdefault(item.word, {})[item.number] = item
    landed: Counter[tuple[str, int]] = Counter()
    for line in lines:
        found["other_table"] += int(line.table_through != record.table_through)
        found["other_gate"] += int(line.gate_day != record.previous)
        segments = by_word.get(line.word, {})
        number = landing(((item.number, item.opened_at) for item in segments.values()), line.seen_at)
        if number is None:
            found["no_segment"] += 1
            continue
        segment = segments[number]
        landed[(segment.word, segment.number)] += 1
        found["landed_reached" if segment.reached_at is not None else "landed_not_reached"] += 1
        found["later"][_afterwards(segment, line.seen_at)] += 1
    found["extra_same_segment"] = sum(count - 1 for count in landed.values())
    for item in record.segments:
        if item.reached_at is not None and (item.word, item.number) not in landed:
            instant = item.opened_at.astimezone(UTC) >= item.ended_at.astimezone(UTC)
            found["missed"]["instant" if instant else "other"] += 1
    return found


def _afterwards(segment: GateEntry, seen_at: datetime) -> str:
    """之后做了（他开始做的时刻晚于白天看到的时刻）/ 看到时他其实已经开始做了 / 没做 / 不知道。"""

    if segment.answer is Answer.DONE:
        return "done_after" if segment.ended_at.astimezone(UTC) > seen_at.astimezone(UTC) else "already_started"
    return "not_done" if segment.answer is Answer.NOT_DONE else "unknown"


__all__ = ["DaytimeLine", "add_reconciliation", "empty_reconciliation", "reconcile"]
