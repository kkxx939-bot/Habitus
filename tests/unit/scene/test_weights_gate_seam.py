"""比接缝（裁定 128 + L1b 因果切段/推理拨钟 + BUG-17 ②）：仓库自己切段、算把握、转成门禁"一段的事实"，再一天一天算账，
和独立洁净室参考实现（``weights_causal_oracle``）在冻结输入 ``{,mixed_}input.json.gz`` 上逐段、逐晚比。

- 原始冻结夹具（``tests/fixtures/scene_weights/*.json.gz``）一字不改；纯门禁单层对照仍由 ``test_weights_gate_reference.py``
  继续钉死。
- 每一天 d 用 d 以前的事现训一张截止 d−1 的表（第一天没有能训的，不算）。
- 事实这一层：段号、开段、结束、自然做过几次、全量时刻（时刻相等、把握差不超过 ``1e-9``）、答案逐段相同；表里没有的词
  仓库不列，只数段数。
- 链这一层（两份输入 × 三套配置：开关关着 / 定稿 / 换配置）：从起步表起一天一天 ``settle_day``，每段的账、到线的时刻和
  把握、记录里这一天的线、今晚的线（相等）、状态、目标逐晚与洁净室参考完全一致。
- 推到真实下游（无前缀、开关关着）：夹具的事转成序列记录，经真的 ``WeightStore``、``GateStore``、``LaneGate.refresh``
  一代一代跑，从盘上读回每天的记录，和直接一天一天调 ``settle_day`` 的逐项相同。
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping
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
from habitus.scene.weights.gate_model import GateTable, starting_table
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.store import WeightStore
from habitus.series.model import EventSeries, SeriesRecord
from tests.unit.scene.test_weights_gate_reference import _rules
from tests.unit.scene.test_weights_reference import settings_of
from tests.unit.scene.weights_causal_oracle import (
    OracleGateAccount,
    OracleGateFact,
    OracleTable,
    oracle_cut_day,
    oracle_gate_facts,
    oracle_replay_night,
    oracle_train_table,
)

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


@cache
def _oracle_table(prefix: str, day: date) -> OracleTable | None:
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
    return oracle_train_table(before, _config(prefix), through=day - timedelta(days=1))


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


@cache
def _oracle_facts(prefix: str, day: date) -> tuple[tuple[OracleGateFact, ...], int]:
    table = _oracle_table(prefix, day)
    assert table is not None
    events, calendar, unseen = _day_inputs(prefix, day)
    return oracle_gate_facts(table, oracle_cut_day(table, events, calendar, unseen, _config(prefix)))


def _fixture_days(prefix: str) -> list[date]:
    raw = _load(f"{prefix}gate_segments.json.gz")["段"]
    return sorted({date.fromisoformat(row["日子"]) for row in raw})


# ── 事实这一层 ───────────────────────────────────────────────────────


def _fact_mismatches(prefix: str, day: date) -> tuple[int, int, list[str]]:
    facts = _facts(prefix, day)
    ref_facts, ref_unlisted = _oracle_facts(prefix, day)
    got = {(item.word, item.number): item for item in facts.segments}
    ref = {(item.word, item.number): item for item in ref_facts}
    wrong: list[str] = []
    if set(got) != set(ref):
        wrong.append(f"{day}: 列出的段对不上")
    if facts.unlisted != ref_unlisted:
        wrong.append(f"{day}: 表里没有的段数 {facts.unlisted} ≠ {ref_unlisted}")
    for key, want in ref.items():
        fact = got.get(key)
        if fact is None:
            continue
        same = (
            fact.opened_at == want.opened_at
            and fact.ended_at == want.ended_at
            and fact.natural_count == want.natural_count
            and fact.answer is want.answer
            and len(fact.moments) == len(want.moments)
            and all(
                at == ref_at and abs(conf - ref_conf) <= TOLERANCE
                for (at, conf), (ref_at, ref_conf) in zip(fact.moments, want.moments, strict=True)
            )
        )
        if not same:
            wrong.append(f"{day} {key}: 事实 {fact} ≠ {want}")
    return len(ref), ref_unlisted, wrong


@pytest.mark.parametrize("prefix", ["", "mixed_"])
def test_the_facts_match_the_reference_segment_by_segment(prefix: str) -> None:
    days = _fixture_days(prefix)
    compared = unlisted = 0
    wrong: list[str] = []
    for day in days:
        if _table(prefix, day) is None:
            assert day == FIRST_DAY
            continue
        day_compared, day_unlisted, day_wrong = _fact_mismatches(prefix, day)
        compared += day_compared
        unlisted += day_unlisted
        wrong += day_wrong
    assert wrong == []
    name = prefix or "input"
    print(f"{name}: 比了 {compared} 段，表里没有 {unlisted} 段")
    if prefix == "":
        assert (compared, unlisted) == (7694, 74)
    else:
        assert compared == 643


# ── 链这一层 ─────────────────────────────────────────────────────────


def _segment_mismatches(
    day: date, settled: Any, ref_accounts: Mapping[tuple[str, int], OracleGateAccount]
) -> list[str]:
    wrong: list[str] = []
    entries = {(item.word, item.number): item for item in settled.record.segments}
    if set(entries) != set(ref_accounts):
        wrong.append(f"{day}: 段键集不一致")
        return wrong
    for key, want in ref_accounts.items():
        item = entries[key]
        if (item.bucket, item.counted, item.result, item.before, item.said, item.reached_at) != (
            want.bucket,
            want.counted,
            want.result,
            want.before,
            want.said,
            want.reached_at,
        ):
            wrong.append(f"{day} {key}: 账 {item} ≠ {want}")
        if (item.confidence is None) != (want.confidence is None) or (
            item.confidence is not None
            and want.confidence is not None
            and abs(item.confidence - want.confidence) > TOLERANCE
        ):
            wrong.append(f"{day} {key}: 把握 {item.confidence} ≠ {want.confidence}")
    return wrong


def _night_mismatches(day: date, settled: Any, ref_last: GateTable, ref_tonight: GateTable) -> list[str]:
    table: GateTable = settled.record.table
    wrong: list[str] = []
    if settled.record.line != ref_last.line:
        wrong.append(f"{day}: 记录里的线 {settled.record.line!r} ≠ {ref_last.line!r}")
    if table.line != ref_tonight.line:
        wrong.append(f"{day}: 今晚的线 {table.line!r} ≠ {ref_tonight.line!r}")
    if dict(table.words) != dict(ref_tonight.words) or table.target != ref_tonight.target:
        wrong.append(f"{day}: 状态或目标 {table.words} {table.target} ≠ {ref_tonight.words} {ref_tonight.target}")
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
    switch = bool(expected["开关"])
    last, ref_last, previous = starting_table(rules), starting_table(rules), None
    nights = segments = said_total = 0
    wrong: list[str] = []
    for day in _fixture_days(prefix):
        table = _table(prefix, day)
        if table is None:
            assert day == FIRST_DAY
            continue
        ref_facts, _ = _oracle_facts(prefix, day)
        ref_accounts, said, ref_tonight = oracle_replay_night(rules, ref_last, ref_facts, switch=switch)
        said_total += sum(len(moments) for moments in said.values())
        events, calendar, unseen = _day_inputs(prefix, day)
        settled = settle_day(table, events, calendar, unseen, _config(prefix), rules, last, previous, said)
        assert settled.record.previous == previous and settled.record.day == day
        wrong += _segment_mismatches(day, settled, ref_accounts)
        wrong += _night_mismatches(day, settled, ref_last, ref_tonight)
        nights += 1
        segments += len(settled.record.segments)
        last, ref_last, previous = settled.record.table, ref_tonight, day
    assert wrong == []
    print(f"{prefix}{name}: 比了 {nights} 晚、{segments} 段，喂进去的说了 {said_total} 条")
    assert (nights, segments) == CHAIN_SIZES[prefix]
    if not switch:
        assert said_total == 0
    else:
        assert said_total > 0


# ── 推到真实下游：经 LaneGate.refresh 和真的存储 ──────────────────────


def _every_day(prefix: str) -> list[date]:
    """从第一天到最后一天的每一天，包括那一支一件事都没有的日子（换代照样算、照写一份空账）。"""

    days = _fixture_days(prefix)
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
    segment_days = set(_fixture_days(prefix)) - {FIRST_DAY}
    assert len(segment_days) == 72 and segment_days <= set(expected)
    assert all(not expected[day].segments for day in set(expected) - segment_days)
