"""门禁和参考算法逐个数对上（规格第七节"怎么比"第 1、2 条）：``tests/fixtures/scene_weights/`` 里两份"一段一行"
（``gate_segments``：无前缀 7797 段、``mixed_`` 661 段），各配三份期望——定稿配置、换配置（目标 0.25、起步 0.67、一天不限）、
开关关着（定稿配置、全部没说）。

- 白天判：从起步的表开始，每天用前一晚的表；开段早于结束的段按 (词, 段号) 逐段判，"今天已经占了几次"按期望里同一天前面的
  "说了"数。判定、到线时刻逐段相同，到线把握 1e-12 以内。开关关着那一份不比这一步。
- 晚上算：段加上期望里的"说了"；归类、进不进线、结果、到线在不在他做之前逐段相同；今晚的线逐晚**相等**；每件事的状态、表里的
  目标逐晚相同；每天白天用的线和期望相同。
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator, Mapping
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from habitus.scene.weights import Answer
from habitus.scene.weights.gate import judge_open_segment, settle_gate_day
from habitus.scene.weights.gate_model import GateRules, GateSegment, GateTable, Mode, starting_table

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "scene_weights"
CST = timezone(timedelta(hours=8))
#: 每份对照的段数、有段的日子数（规格第七节）。
SIZES = {"": (7797, 73), "mixed_": (661, 28)}
EXPECTATIONS = ("gate_expected", "gate_expected_alt", "gate_expected_off")
RULE_KEYS = {
    "门槛": "min_occurrences",
    "目标": "target",
    "起步": "start",
    "下限": "floor",
    "上限": "ceiling",
    "步子": "step",
    "连错几次进静默": "misses_to_silence",
    "连对几次恢复": "hits_to_resume",
    "一天最多说几次": "daily_limit",
}


def _load(name: str) -> Any:
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _moment(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, CST)


@cache
def _segments(prefix: str) -> tuple[GateSegment, ...]:
    raw = _load(f"{prefix}gate_segments.json.gz")["段"]
    return tuple(
        GateSegment(
            word=item["词"],
            day=date.fromisoformat(item["日子"]),
            number=item["段号"],
            opened_at=_moment(item["开段"]),
            ended_at=_moment(item["结束"]),
            answer=Answer(item["答案"]),
            natural_count=item["自然做过几次"],
            moments=tuple((_moment(t), p) for t, p in item["时刻们"]),
            said=False,
        )
        for item in raw
    )


def _rules(raw: Mapping[str, Any]) -> GateRules:
    assert set(raw) == set(RULE_KEYS)
    return GateRules(**{RULE_KEYS[key]: value for key, value in raw.items()})


def _days(prefix: str, expected: Mapping[str, Any]) -> Iterator[tuple[date, list[tuple[GateSegment, dict[str, Any]]]]]:
    """按日子把段和期望里同一段的那一行配好（两边都按日子、词、段号排）。"""

    segments, rows = _segments(prefix), expected["段"]
    assert len(segments) == len(rows) == SIZES[prefix][0]
    by_day: dict[date, list[tuple[GateSegment, dict[str, Any]]]] = {}
    for segment, row in zip(segments, rows, strict=True):
        assert (segment.day.isoformat(), segment.word, segment.number) == (row["日子"], row["词"], row["段号"])
        by_day.setdefault(segment.day, []).append((segment, row))
    assert len(by_day) == SIZES[prefix][1]
    yield from sorted(by_day.items())


def _daytime_mismatches(rules: GateRules, last_night: GateTable, pairs: list[Any]) -> tuple[int, list[str]]:
    taken: dict[str, int] = {}
    compared, wrong = 0, []
    for segment, row in sorted(pairs, key=lambda pair: (pair[0].word, pair[0].number)):
        if segment.opened_at >= segment.ended_at:
            if row["白天"] is not None:
                wrong.append(f"{row['日子']} {segment.word} {segment.number}: 一开段就结束的段期望里有白天判定")
        else:
            got = judge_open_segment(
                rules, last_night, segment.word, segment.natural_count, segment.moments, taken.get(segment.word, 0)
            )
            compared += 1
            want_at = None if row["到线时刻"] is None else _moment(row["到线时刻"])
            near = (got.confidence is None) == (row["到线把握"] is None) and (
                got.confidence is None or abs(got.confidence - row["到线把握"]) <= 1e-12
            )
            if (got.verdict.value, got.reached_at) != (row["白天"], want_at) or not near:
                wrong.append(f"{row['日子']} {segment.word} {segment.number}: 白天 {got} ≠ {row}")
        taken[segment.word] = taken.get(segment.word, 0) + int(row["说了"])
    return compared, wrong


def _night_mismatches(
    rules: GateRules, last_night: GateTable, pairs: list[Any], expected: Any
) -> tuple[GateTable, list[str]]:
    day = pairs[0][0].day.isoformat()
    night = settle_gate_day(rules, last_night, [replace(segment, said=row["说了"]) for segment, row in pairs])
    wrong = []
    rows = {(row["词"], row["段号"]): row for _, row in pairs}
    assert len(night.accounts) == len(rows)
    for account in night.accounts:
        row = rows[account.word, account.number]
        got = (account.bucket.value, account.counted, None if account.result is None else account.result.value)
        if got + (account.before, account.said) != (
            row["晚上"],
            row["进线"],
            row["结果"],
            row["在他做之前"],
            row["说了"],
        ):
            wrong.append(f"{day} {account.word} {account.number}: 晚上 {account} ≠ {row}")
        # 白天判给了到线时刻的段（为空的是第 1 关先挡掉、没去找），账里带出的到线时刻和把握和它相同
        if row["到线时刻"] is not None and (
            account.reached_at != _moment(row["到线时刻"])
            or account.confidence is None
            or abs(account.confidence - row["到线把握"]) > 1e-12
        ):
            wrong.append(f"{day} {account.word} {account.number}: 账里的到线 {account} ≠ {row}")
    states = {word: [item.mode.value, item.misses, item.hits] for word, item in night.table.words.items()}
    if night.table.line != expected["今晚的线"][day]:
        wrong.append(f"{day}: 今晚的线 {night.table.line!r} ≠ {expected['今晚的线'][day]!r}")
    if states != expected["状态"][day] or night.table.target != expected["目标"]:
        wrong.append(f"{day}: 状态或目标 {states} {night.table.target} ≠ {expected['状态'][day]} {expected['目标']}")
    return night.table, wrong


@pytest.mark.parametrize("prefix", sorted(SIZES))
@pytest.mark.parametrize("name", EXPECTATIONS)
def test_gate_matches_the_reference_segment_by_segment_and_night_by_night(prefix: str, name: str) -> None:
    expected = _load(f"{prefix}{name}.json.gz")
    rules = _rules(expected["配置"])
    switch = expected["开关"]
    assert switch is (name != "gate_expected_off")
    current = starting_table(rules)
    judged, nights, wrong = 0, 0, []
    for day, pairs in _days(prefix, expected):
        if current.line != expected["线"][day.isoformat()]:
            wrong.append(f"{day}: 白天的线 {current.line!r} ≠ {expected['线'][day.isoformat()]!r}")
        if switch:
            compared, daytime_wrong = _daytime_mismatches(rules, current, pairs)
            judged += compared
            wrong += daytime_wrong
        current, night_wrong = _night_mismatches(rules, current, pairs, expected)
        nights += 1
        wrong += night_wrong
        if not switch and any(item.mode is not Mode.REMIND for item in current.words.values()):
            wrong.append(f"{day}: 开关关着却有事进了静默")
    assert wrong == []
    assert nights == SIZES[prefix][1]
    never_open = sum(1 for item in _segments(prefix) if item.opened_at >= item.ended_at)
    assert judged == (SIZES[prefix][0] - never_open if switch else 0)
