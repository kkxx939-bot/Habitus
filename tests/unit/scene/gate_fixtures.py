"""极简门禁（v2）测试共用的造段和离线重放：白天逐段判、判为"说"就当立刻被取走，晚上拿"说了"的事实算账。

离线重放只给测试用，不进产品代码。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from typing import Any

from habitus.scene.weights import Answer
from habitus.scene.weights.gate import judge_open_segment, settle_gate_day
from habitus.scene.weights.gate_model import (
    DaytimeVerdict,
    GateRules,
    GateSegment,
    GateTable,
    SegmentAccount,
    Verdict,
    WordGate,
    starting_table,
)

CST = timezone(timedelta(hours=8))
BASE = datetime(2026, 3, 2, tzinfo=CST)
D, E, F = date(2026, 3, 2), date(2026, 3, 3), date(2026, 3, 4)
DONE, NOT_DONE, UNKNOWN = Answer.DONE, Answer.NOT_DONE, Answer.UNKNOWN


def rules(**changes: Any) -> GateRules:
    """定稿的极简门禁规矩（门槛 5、目标 0.20→基准 0.70、上限 0.95、偏移步长 0.08、偏移上限 0.30、负反馈冷却 7 天、一天最多 1 次）。"""

    values: dict[str, Any] = {
        "min_occurrences": 5,
        "target": 0.20,
        "ceiling": 0.95,
        "offset_step": 0.08,
        "offset_cap": 0.30,
        "reject_cooldown_days": 7,
        "daily_limit": 1,
    }
    values.update(changes)
    return GateRules(**values)


def at(seconds: float) -> datetime:
    return BASE + timedelta(seconds=seconds)


def seg(
    day: date,
    word: str,
    number: int,
    answer: Answer,
    confidences: Sequence[float],
    *,
    natural: int = 10,
    starts: float | None = None,
    reach_at: int | None = None,
    said: bool = False,
    zero: bool = False,
) -> GateSegment:
    """造一段：开段 = 第一个时刻 = 100·段号 秒，第 k 个时刻 = 100·段号 + k 秒。结束默认是最后一个时刻之后 1 秒；
    ``starts`` 给结束的秒数；``reach_at = k`` 时结束 = 第 k 个时刻那一刻；``zero`` = 一开段就结束（结束 = 开段）。"""

    moments = tuple((at(100.0 * number + k), p) for k, p in enumerate(confidences))
    ended = moments[-1][0] + timedelta(seconds=1)
    if starts is not None:
        ended = at(starts)
    if reach_at is not None:
        ended = moments[reach_at][0]
    if zero:
        ended = moments[0][0]
    return GateSegment(
        word=word,
        day=day,
        number=number,
        opened_at=moments[0][0],
        ended_at=ended,
        answer=answer,
        natural_count=natural,
        moments=moments,
        said=said,
    )


def table(line: float = 0.70, target: float | None = None, **words: WordGate) -> GateTable:
    resolved = round(0.90 - line, 10) if target is None else target
    return GateTable(target=resolved, line=line, words=words)


def gate(offset: float = 0.0, muted_until: date | None = None) -> WordGate:
    return WordGate(offset=offset, muted_until=muted_until)


@dataclass(frozen=True)
class Replayed:
    """离线一段：白天判的结果（一开段就结束、开关关着时是 ``None``）和晚上的账。"""

    daytime: DaytimeVerdict | None
    account: SegmentAccount

    @property
    def verdict(self) -> Verdict | None:
        return None if self.daytime is None else self.daytime.verdict


def never_open(segment: GateSegment) -> bool:
    return segment.opened_at >= segment.ended_at


def replay_day(
    gate_rules: GateRules, last_night: GateTable, segments: Iterable[GateSegment], switch: bool = True
) -> tuple[list[Replayed], GateTable]:
    """离线的一天：按 (词, 段号) 对还开过的段逐段白天判，判为"说"就当立刻被取走；晚上算账。开关关着时白天不判、谁都没说。"""

    ordered = sorted(segments, key=lambda item: (item.word, item.number))
    taken: dict[str, int] = {}
    verdicts: list[DaytimeVerdict | None] = []
    with_said: list[GateSegment] = []
    for segment in ordered:
        verdict = None
        if switch and not never_open(segment):
            verdict = judge_open_segment(
                gate_rules,
                last_night,
                segment.word,
                segment.natural_count,
                segment.moments,
                taken.get(segment.word, 0),
                day=segment.day,
            )
        said = verdict is not None and verdict.verdict is Verdict.SAY
        taken[segment.word] = taken.get(segment.word, 0) + int(said)
        verdicts.append(verdict)
        with_said.append(replace(segment, said=said))
    day = ordered[0].day if ordered else None
    night = settle_gate_day(gate_rules, last_night, with_said, day=day)
    return [Replayed(verdict, account) for verdict, account in zip(verdicts, night.accounts, strict=True)], night.table


def replay_day_by_key(
    gate_rules: GateRules, last_night: GateTable, segments: Iterable[GateSegment], switch: bool = True
) -> tuple[dict[tuple[str, int], Replayed], GateTable]:
    records, tonight = replay_day(gate_rules, last_night, segments, switch)
    return {(item.account.word, item.account.number): item for item in records}, tonight


def replay(
    gate_rules: GateRules, segments: Iterable[GateSegment], switch: bool = True
) -> tuple[list[Replayed], dict[date, float], dict[date, Mapping[str, WordGate]]]:
    """从起步的表一天一天走（只走有段的日子）：每一段的记录、每天白天用的基准线、每天结束时每件事的状态。"""

    by_day: dict[date, list[GateSegment]] = {}
    for segment in segments:
        by_day.setdefault(segment.day, []).append(segment)
    current = starting_table(gate_rules)
    records: list[Replayed] = []
    lines: dict[date, float] = {}
    states: dict[date, Mapping[str, WordGate]] = {}
    for day in sorted(by_day):
        lines[day] = current.line
        today, current = replay_day(gate_rules, current, by_day[day], switch)
        records += today
        states[day] = dict(current.words)
    return records, lines, states


def table_to_plain(gate_table: GateTable) -> dict[str, Any]:
    return {
        "target": gate_table.target,
        "line": gate_table.line,
        "words": {
            word: {
                "offset": item.offset,
                "muted_until": None if item.muted_until is None else item.muted_until.isoformat(),
            }
            for word, item in gate_table.words.items()
        },
    }


def table_from_plain(plain: Mapping[str, Any]) -> GateTable:
    return GateTable(
        target=plain["target"],
        line=plain["line"],
        words={
            word: WordGate(
                offset=item["offset"],
                muted_until=None if item["muted_until"] is None else date.fromisoformat(item["muted_until"]),
            )
            for word, item in plain["words"].items()
        },
    )
