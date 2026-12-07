"""比接缝（裁定 128，规格第七节"怎么比"第 3 条）：仓库自己切段、算把握、转成门禁"一段的事实"，再一天一天算账，和参考算法的
对照数据（``tests/fixtures/scene_weights/{,mixed_}gate_*.json.gz``）逐段、逐晚比。

- 每一天 d 用 d 以前的事现训一张截止 d−1 的表（第一天没有能训的，不算）。
- 事实这一层：段号、开段、结束、自然做过几次相等；时刻先压成"比前面所有时刻都高"的那些，时刻相等、把握差不超过 1e-9；答案相同。
  表里没有的词仓库不列，只数段数。``mixed_`` 那份夹具里有 13 段被提醒才做的，记"做了"；门禁的答案对这种段也给"做了"
  （裁定 130），所以和别的段一样逐个相同。参考算法不学被提醒才做的段，所以现训的表用 ``learn_reminded`` 假
  （``settings_of``）；开关真没有外部对照。
- 链这一层（两份都跑）：从起步表起一天一天 ``settle_day``，开关关着那份不给"说了"，开着的两份把夹具里说了的段按
  ``{词: [(到线时刻, 到线时刻)]}`` 喂进去；每段的账、到线的时刻和把握、记录里这一天的线、今晚的线（相等）、状态、目标逐晚相同。
- 推到真实下游（只跑无前缀、开关关着那份）：夹具的事转成序列记录，经真的 ``WeightStore``、``GateStore``、``LaneGate.refresh``
  一代一代跑（第 g 天先写截止 g−1 的表、再算昨天），从盘上读回每天的记录，和直接一天一天调 ``settle_day`` 的逐项相同。
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from habitus.conditions import DayType, DayTypeCalendar
from habitus.runtime.generation_gate import LaneGate
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.weights import (
    DayCalendar,
    Event,
    LaneHistory,
    Unseen,
    WeightsConfig,
    WeightTable,
    cut_day,
    train_table,
)
from habitus.scene.weights.gate_day import GateDay, settle_day
from habitus.scene.weights.gate_facts import DayFacts, gate_facts_of_day
from habitus.scene.weights.gate_model import GateMoment, GateTable, SaidMoment, starting_table
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.store import WeightStore
from habitus.series.model import EventSeries, SeriesRecord
from tests.unit.scene.test_weights_gate_reference import _rules
from tests.unit.scene.test_weights_reference import settings_of

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "scene_weights"
CST = timezone(timedelta(hours=8))
TOLERANCE = 1e-9
FIRST_DAY = date(2026, 3, 2)


@cache
def _load(name: str) -> Any:
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _moment(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, CST)


@cache
def _history(prefix: str) -> LaneHistory:
    raw = _load(f"{prefix}input.json.gz")
    events = tuple(
        Event(
            word=item["词"],
            lane=item["lane"],
            day=date.fromisoformat(item["日期"]),
            started_at=_moment(item["开始"]),
            last_seen=_moment(item["最后所见"]),
            reminded=item["被提醒"],
            parents=tuple(item["上级"]),
        )
        for item in raw["事"]
    )
    (lane,) = {item.lane for item in events}
    calendars = {
        date.fromisoformat(item["日期"]): DayCalendar(day=date.fromisoformat(item["日期"]), day_type=item["日型"])
        for item in raw["日历"]
    }
    unseen = tuple(
        Unseen(lane=item["lane"], started_at=_moment(item["起"]), ended_at=_moment(item["止"]))
        for item in raw["看不到的时段"]
    )
    return LaneHistory(lane=lane, events=events, unseen=unseen, calendars=calendars)


@cache
def _config(prefix: str) -> WeightsConfig:
    return settings_of(_load(f"{prefix}input.json.gz")["配置"])


@cache
def _table(prefix: str, day: date) -> WeightTable | None:
    """用 d 以前的事训一张截止 d−1 的表；d 以前一件事都没有时没有表。"""

    history = _history(prefix)
    events = tuple(event for event in history.events if event.day < day)
    if not events:
        return None
    before = LaneHistory(
        lane=history.lane,
        events=events,
        unseen=history.unseen,
        calendars={key: value for key, value in history.calendars.items() if key < day},
    )
    return train_table(before, _config(prefix), through=day - timedelta(days=1))


def _day_inputs(prefix: str, day: date) -> tuple[list[Event], DayCalendar, tuple[Unseen, ...]]:
    history = _history(prefix)
    events = [event for event in history.events if abs((event.day - day).days) <= 1]
    return events, history.calendars[day], history.unseen


@cache
def _facts(prefix: str, day: date) -> DayFacts:
    table = _table(prefix, day)
    assert table is not None
    events, calendar, unseen = _day_inputs(prefix, day)
    return gate_facts_of_day(table, cut_day(table, events, calendar, unseen, _config(prefix)), {})


def _rows_by_day(rows: Sequence[Mapping[str, Any]]) -> dict[date, list[Mapping[str, Any]]]:
    found: dict[date, list[Mapping[str, Any]]] = {}
    for row in rows:
        found.setdefault(date.fromisoformat(row["日子"]), []).append(row)
    return found


def _compressed(moments: Sequence[GateMoment]) -> list[GateMoment]:
    """只留把握比这一段前面所有时刻都高的时刻（夹具的写法）。"""

    kept: list[GateMoment] = []
    for moment in moments:
        if not kept or moment[1] > kept[-1][1]:
            kept.append(moment)
    return kept


def _held_back(row: Mapping[str, Any], segment: Mapping[str, Any]) -> bool:
    """仓库不列的段（第一天、表里没有的词）在参考里不进线、不动状态：一开段就结束的归"开段就结束"，别的卡在第 1 关。"""

    bucket = "开段就结束" if segment["开段"] >= segment["结束"] else "第1关"
    return (row["晚上"], row["进线"], row["结果"]) == (bucket, False, None)


def _first_day_is_held_back(
    expected: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], segments: Sequence[Mapping[str, Any]]
) -> None:
    """第一天仓库没有表：参考那一天的段全没进线（卡在第 1 关或一开段就结束），线留在起步、没有状态，所以从第二天起用起步表
    接着算一样。"""

    day = FIRST_DAY.isoformat()
    by_key = {(item["词"], item["段号"]): item for item in segments}
    assert rows and all(_held_back(row, by_key[row["词"], row["段号"]]) for row in rows)
    assert expected["今晚的线"][day] == expected["配置"]["起步"] == expected["线"][day]
    assert expected["状态"][day] == {}


# ── 事实这一层 ───────────────────────────────────────────────────────


def _fact_mismatches(
    prefix: str, day: date, rows: Sequence[Mapping[str, Any]]
) -> tuple[int, int, list[tuple[str, str, int]], list[str]]:
    """一天：比了几段、表里没有的几段、答案不同的段、别的不同。"""

    table = _table(prefix, day)
    assert table is not None
    facts = _facts(prefix, day)
    got = {(item.word, item.number): item for item in facts.segments}
    listed = [row for row in rows if row["词"] in table.words]
    unlisted = len(rows) - len(listed)
    wrong: list[str] = []
    if set(got) != {(row["词"], row["段号"]) for row in listed}:
        wrong.append(f"{day}: 列出的段对不上")
    if facts.unlisted != unlisted:
        wrong.append(f"{day}: 表里没有的段数 {facts.unlisted} ≠ {unlisted}")
    answers: list[tuple[str, str, int]] = []
    for row in listed:
        fact = got.get((row["词"], row["段号"]))
        if fact is None:
            continue
        same = (
            fact.opened_at.timestamp() == row["开段"]
            and fact.ended_at.timestamp() == row["结束"]
            and fact.natural_count == row["自然做过几次"]
        )
        mine = _compressed(fact.moments)
        theirs = row["时刻们"]
        same = same and len(mine) == len(theirs)
        same = same and all(
            at.timestamp() == t and abs(confidence - p) <= TOLERANCE
            for (at, confidence), (t, p) in zip(mine, theirs, strict=False)
        )
        if not same:
            wrong.append(f"{day} {row['词']} {row['段号']}: 事实 {fact} ≠ {row}")
        if fact.answer.value != row["答案"]:
            answers.append((day.isoformat(), row["词"], row["段号"]))
    return len(listed), unlisted, answers, wrong


@pytest.mark.parametrize("prefix", ["", "mixed_"])
def test_the_facts_match_the_reference_segment_by_segment(prefix: str) -> None:
    raw = _load(f"{prefix}gate_segments.json.gz")["段"]
    expected = _load(f"{prefix}gate_expected.json.gz")
    by_day = _rows_by_day(raw)
    night_rows = _rows_by_day(expected["段"])
    compared, unlisted, answers, wrong = 0, 0, [], []
    for day, rows in sorted(by_day.items()):
        if _table(prefix, day) is None:
            assert day == FIRST_DAY
            _first_day_is_held_back(expected, night_rows[day], rows)
            continue
        day_compared, day_unlisted, day_answers, day_wrong = _fact_mismatches(prefix, day, rows)
        compared += day_compared
        unlisted += day_unlisted
        answers += day_answers
        wrong += day_wrong
        listed = _table(prefix, day).words  # type: ignore[union-attr]
        by_key = {(row["词"], row["段号"]): row for row in rows}
        for row in night_rows[day]:
            if row["词"] not in listed:
                assert _held_back(row, by_key[row["词"], row["段号"]]), row
    assert wrong == []
    reminded = sorted((row["日子"], row["词"], row["段号"]) for row in raw if row["被提醒才做"])
    first = len(by_day[FIRST_DAY])
    name = prefix or "input"
    print(f"{name}: 比了 {compared} 段，表里没有 {unlisted} 段，第一天 {first} 段，答案不同 {len(answers)} 段")
    assert answers == []
    if prefix == "":
        assert (compared, unlisted, first) == (7694, 74, 29)
        assert compared + unlisted + first == 7797
    else:
        assert compared == 643
        # 被提醒才做的段（夹具记"做了"）门禁的答案也是"做了"（裁定 130），不再是这一层唯一的不同
        assert len(reminded) == 13


# ── 链这一层 ─────────────────────────────────────────────────────────


def _said_of(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[SaidMoment]]:
    """夹具里说了的段：离线"判成说就当立刻被取走"（规格第 25 条），取走时刻 = 到线时刻。"""

    said: dict[str, list[SaidMoment]] = {}
    for row in rows:
        if row["说了"]:
            assert row["到线时刻"] is not None
            moment = _moment(row["到线时刻"])
            said.setdefault(row["词"], []).append((moment, moment))
    return said


def _first_reach(row: Mapping[str, Any], line: float) -> tuple[float, float] | None:
    return next(((t, p) for t, p in row["时刻们"] if p >= line), None)


def _segment_mismatches(
    day: date, settled: Any, rows: Sequence[Mapping[str, Any]], inputs: Mapping[tuple[str, int], Any], line: float
) -> list[str]:
    wrong: list[str] = []
    entries = {(item.word, item.number): item for item in settled.record.segments}
    for row in rows:
        key = (row["词"], row["段号"])
        item = entries.get(key)
        if item is None:
            if not _held_back(row, inputs[key]):
                wrong.append(f"{day} {key}: 仓库不列的段参考里进了线或动了状态")
            continue
        got = (item.bucket.value, item.counted, None if item.result is None else item.result.value)
        if got + (item.before, item.said) != (row["晚上"], row["进线"], row["结果"], row["在他做之前"], row["说了"]):
            wrong.append(f"{day} {key}: 账 {item} ≠ {row}")
        reach = _first_reach(inputs[key], line)
        if (item.reached_at is None) != (reach is None) or (
            reach is not None
            and (item.reached_at.timestamp() != reach[0] or abs(item.confidence - reach[1]) > TOLERANCE)
        ):
            wrong.append(f"{day} {key}: 到线 {item.reached_at} {item.confidence} ≠ {reach}")
        if row["到线时刻"] is not None and (
            item.reached_at is None
            or item.reached_at.timestamp() != row["到线时刻"]
            or abs(item.confidence - row["到线把握"]) > TOLERANCE
        ):
            wrong.append(f"{day} {key}: 到线 {item.reached_at} ≠ 白天判的 {row['到线时刻']}")
    return wrong


def _night_mismatches(day: date, settled: Any, expected: Mapping[str, Any]) -> list[str]:
    text = day.isoformat()
    table: GateTable = settled.record.table
    wrong = []
    if settled.record.line != expected["线"][text]:
        wrong.append(f"{day}: 记录里的线 {settled.record.line!r} ≠ {expected['线'][text]!r}")
    if table.line != expected["今晚的线"][text]:
        wrong.append(f"{day}: 今晚的线 {table.line!r} ≠ {expected['今晚的线'][text]!r}")
    states = {word: [item.mode.value, item.misses, item.hits] for word, item in table.words.items()}
    if states != expected["状态"][text] or table.target != expected["目标"]:
        wrong.append(f"{day}: 状态或目标 {states} {table.target} ≠ {expected['状态'][text]} {expected['目标']}")
    if (settled.unplaced, settled.mismatched) != (0, 0):
        wrong.append(f"{day}: 说了对不上 {settled.unplaced} {settled.mismatched}")
    return wrong


#: 每份对照的晚数、段数（第一天没有表，不算）。
CHAIN_SIZES = {"": (72, 7694), "mixed_": (27, 643)}


@pytest.mark.parametrize("prefix", ["", "mixed_"])
@pytest.mark.parametrize("name", ["gate_expected_off", "gate_expected", "gate_expected_alt"])
def test_the_chain_matches_the_reference_night_by_night(prefix: str, name: str) -> None:
    expected = _load(f"{prefix}{name}.json.gz")
    rules = _rules(expected["配置"])
    inputs = _rows_by_day(_load(f"{prefix}gate_segments.json.gz")["段"])
    rows_by_day = _rows_by_day(expected["段"])
    last, previous = starting_table(rules), None
    nights, segments, said_total, wrong = 0, 0, 0, []
    for day, rows in sorted(rows_by_day.items()):
        table = _table(prefix, day)
        if table is None:
            _first_day_is_held_back(expected, rows, inputs[day])
            continue
        said = _said_of(rows) if expected["开关"] else {}
        said_total += sum(len(moments) for moments in said.values())
        events, calendar, unseen = _day_inputs(prefix, day)
        settled = settle_day(table, events, calendar, unseen, _config(prefix), rules, last, previous, said)
        assert settled.record.previous == previous and settled.record.day == day
        by_key = {(row["词"], row["段号"]): row for row in inputs[day]}
        wrong += _segment_mismatches(day, settled, rows, by_key, last.line)
        wrong += _night_mismatches(day, settled, expected)
        nights += 1
        segments += len(settled.record.segments)
        last, previous = settled.record.table, day
    assert wrong == []
    print(f"{prefix}{name}: 比了 {nights} 晚、{segments} 段，喂进去的说了 {said_total} 条")
    assert (nights, segments) == CHAIN_SIZES[prefix]
    assert said_total == sum(1 for row in expected["段"] if row["说了"])


# ── 推到真实下游：经 LaneGate.refresh 和真的存储 ──────────────────────


def _every_day(prefix: str) -> list[date]:
    """从第一天到最后一天的每一天，包括那一支一件事都没有的日子（换代照样算、照写一份空账）。"""

    days = sorted(_rows_by_day(_load(f"{prefix}gate_segments.json.gz")["段"]))
    return [days[0] + timedelta(days=offset) for offset in range((days[-1] - days[0]).days + 1)]


def _direct_records(name: str) -> dict[date, GateDay]:
    """直接一天一天调 ``settle_day`` 的记录（开关关着那份：不给"说了"）；没有事的日子也算，和换代一样。"""

    prefix = ""
    rules = _rules(_load(f"{prefix}{name}.json.gz")["配置"])
    last, previous = starting_table(rules), None
    found: dict[date, GateDay] = {}
    for day in _every_day(prefix):
        table = _table(prefix, day)
        if table is None:
            continue
        history = _history(prefix)
        events = [event for event in history.events if abs((event.day - day).days) <= 1]
        calendar = DayCalendar(day=day, day_type=history.calendars[day].day_type if day in history.calendars else None)
        record = settle_day(table, events, calendar, history.unseen, _config(prefix), rules, last, previous, {}).record
        found[day] = record
        last, previous = record.table, day
    return found


class _FixtureCalendar:
    """夹具里每一天的日型（"工作日" / "休息日"），只答 ``day_type``，给 ``day_calendar`` 取 ``value``。"""

    version = "fixture"

    def __init__(self, kinds: Mapping[date, str]) -> None:
        self.kinds = kinds

    def day_type(self, day: date) -> Any:
        kind = self.kinds.get(day)
        return None if kind is None else type("Kind", (), {"value": kind})()


def _series(prefix: str) -> tuple[EventSeries, DayTypeCalendar]:
    """夹具的事 → 按开始时刻和 uri 排好、uri 不重的序列记录（全部选上了词、没被提醒、没有上级）；日历 → 日型日历。"""

    raw = _load(f"{prefix}input.json.gz")
    assert not raw["看不到的时段"] and not any(item["上级"] or item["被提醒"] for item in raw["事"])
    records = [
        SeriesRecord(
            uri=f"occ:{index}",
            name=item["词"],
            day=date.fromisoformat(item["日期"]),
            started_at=_moment(item["开始"]),
            last_observed_at=_moment(item["最后所见"]),
            kind_token=item["词"],
            lane=item["lane"],
            classified=True,
            reminded=False,
            summary=item["词"],
        )
        for index, item in enumerate(raw["事"])
    ]
    records.sort(key=lambda item: (item.started_at, item.uri))
    cutoff = max(item.day for item in records) + timedelta(days=1)
    kinds = {date.fromisoformat(item["日期"]): item["日型"] for item in raw["日历"]}
    assert set(kinds.values()) - {DayType.WORKDAY.value} == {"休息日"}
    return EventSeries(cutoff=cutoff, records=tuple(records)), _FixtureCalendar(kinds)


def test_the_lane_step_with_real_stores_writes_the_same_records_night_by_night(tmp_path: Path) -> None:
    prefix, name = "", "gate_expected_off"
    expected = _direct_records(name)
    series, calendar = _series(prefix)
    lane = _history(prefix).lane
    weights = WeightStore(tmp_path / "scene", lane=lane, fallback_generations=2)
    store = GateStore(tmp_path / "scene", lane=lane)
    gate = LaneGate(weights, store, _config(prefix), _rules(_load(f"{prefix}{name}.json.gz")["配置"]))
    written = 0
    for today in (day + timedelta(days=1) for day in _every_day(prefix)):
        table = _table(prefix, today)
        assert table is not None
        weights.write(table)
        run = gate.refresh(series, ConceptSet(()), calendar, yesterday=today - timedelta(days=1))
        written += len(run.days)
    assert store.days() == tuple(sorted(expected)) and written == len(expected)
    wrong = [day for day, record in expected.items() if store.read(day) != record]
    assert wrong == []
    segment_days = set(_rows_by_day(_load(f"{prefix}gate_segments.json.gz")["段"])) - {FIRST_DAY}
    assert len(segment_days) == 72 and segment_days <= set(expected)
    assert all(not expected[day].segments for day in set(expected) - segment_days)
