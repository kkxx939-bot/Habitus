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
