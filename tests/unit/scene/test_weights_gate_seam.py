"""比接缝（v3 预测层 + v2 极简门禁）：仓库自己切段、算把握（含全段 6 桶尾生存）、转成门禁"一段的事实"，再一天一天算账，
和独立洁净室参考实现（``weights_causal_oracle``）在冻结输入 ``{,mixed_}input.json.gz`` 上逐段、逐晚比。

- 原始冻结夹具（``tests/fixtures/scene_weights/*.json.gz``）一字不改；
- 推到真实下游（无前缀、开关关着）：夹具的事转成序列记录，经真的 ``WeightStore``、``GateStore``、``LaneGate.refresh``
  一代一代跑，从盘上读回每天的记录，和直接一天一天调 ``settle_day`` 的逐项相同。
"""

from __future__ import annotations

import gzip
import json
import os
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
from habitus.scene.weights.gate_model import GateRules, GateTable, starting_table
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.store import WeightStore
from habitus.series.model import EventSeries, SeriesRecord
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


@cache
def _events_by_day(prefix: str) -> dict[date, tuple[Event, ...]]:
    grouped: dict[date, list[Event]] = {}
    for event in _history(prefix).events:
        grouped.setdefault(event.day, []).append(event)
    return {day: tuple(items) for day, items in grouped.items()}


def _day_inputs(prefix: str, day: date) -> tuple[list[Event], DayCalendar, tuple[Unseen, ...]]:
    history = _history(prefix)
    by_day = _events_by_day(prefix)
    events = [
        *by_day.get(day - timedelta(days=1), ()),
        *by_day.get(day, ()),
        *by_day.get(day + timedelta(days=1), ()),
    ]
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


FULL_SEAM = os.environ.get("HABITUS_FULL_SEAM") == "1"
MAIN_CHAIN_DAYS = 31  # 含 FIRST_DAY 共 31 个夹具日（前 30 个训练日，2026-03-02..2026-04-06，覆盖已观测到的全部 v3 预测 + v2 门禁状态转移组合）


def _seam_chain_days(prefix: str) -> list[date]:
    days = _fixture_days(prefix)
    return days[:MAIN_CHAIN_DAYS] if prefix == "" and not FULL_SEAM else days


def _seam_fact_days(prefix: str) -> list[date]:
    days = _fixture_days(prefix)
    if prefix != "" or FULL_SEAM:
        return days
    # 默认覆盖率矩阵：前 30 个训练日（与逐晚链共用缓存）+ 末日成熟历史（全 72 天 88 词满量表）；HABITUS_FULL_SEAM=1 跑全 72 晚
    return [*days[:MAIN_CHAIN_DAYS], days[-1]]


@pytest.mark.parametrize("prefix", ["", "mixed_"])
def test_the_facts_match_the_reference_segment_by_segment(prefix: str) -> None:
    days = _seam_fact_days(prefix)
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
    if prefix == "":
        assert (compared, unlisted) == ((7694, 74) if FULL_SEAM else (3040, 69))
    else:
        assert compared == 643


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


CHAIN_SIZES = {"": (72, 7694) if FULL_SEAM else (30, 2922), "mixed_": (27, 643)}
SEAM_CONFIGS = (
    ("off", GateRules(target=0.20, daily_limit=1), False),
    ("default", GateRules(target=0.20, daily_limit=1), True),
    ("alt", GateRules(target=0.25, daily_limit=None), True),
)


@pytest.mark.parametrize("prefix", ["", "mixed_"])
def test_the_chain_matches_the_reference_night_by_night(prefix: str) -> None:
    for _name, rules, switch in SEAM_CONFIGS:
        last, ref_last, previous = starting_table(rules), starting_table(rules), None
        nights = segments = said_total = 0
        wrong: list[str] = []
        for day in _seam_chain_days(prefix):
            table = _table(prefix, day)
            if table is None:
                assert day == FIRST_DAY
                continue
            ref_facts, _ = _oracle_facts(prefix, day)
            ref_accounts, said, ref_tonight = oracle_replay_night(rules, ref_last, ref_facts, switch=switch, day=day)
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
        assert (nights, segments) == CHAIN_SIZES[prefix]
        if not switch:
            assert said_total == 0
        else:
            assert said_total > 0


def _every_day(prefix: str) -> list[date]:
    days = _fixture_days(prefix)
    return [days[0] + timedelta(days=offset) for offset in range((days[-1] - days[0]).days + 1)]


def _direct_records(days: list[date]) -> dict[date, GateDay]:
    prefix = ""
    rules = GateRules(target=0.20, daily_limit=1)
    last, previous = starting_table(rules), None
    found: dict[date, GateDay] = {}
    history = _history(prefix)
    by_day = _events_by_day(prefix)
    for day in days:
        table = _table(prefix, day)
        if table is None:
            continue
        events = [
            *by_day.get(day - timedelta(days=1), ()),
            *by_day.get(day, ()),
            *by_day.get(day + timedelta(days=1), ()),
        ]
        calendar = DayCalendar(day=day, day_type=history.calendars[day].day_type if day in history.calendars else None)
        record = settle_day(table, events, calendar, history.unseen, _config(prefix), rules, last, previous, {}).record
        found[day] = record
        last, previous = record.table, day
    return found


class _FixtureCalendar:
    version = "fixture"

    def __init__(self, kinds: Mapping[date, str]) -> None:
        self.kinds = kinds

    def day_type(self, day: date) -> Any:
        kind = self.kinds.get(day)
        return None if kind is None else type("Kind", (), {"value": kind})()


def _series(prefix: str) -> tuple[EventSeries, DayTypeCalendar]:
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
    """真实落盘验证覆盖冷启动、连日推进、超出 ``fallback_generations=2`` 的淘汰与逐日读回一致（窗口取连续 15 个日历日；
    上方内存链路在默认覆盖率矩阵中覆盖前 30 个夹具训练日逐晚接缝 + 末日满历史事实对照与全量 27 日 mixed_，全 72 晚逐日接缝由
    ``HABITUS_FULL_SEAM=1`` 独立 CI 任务在每次推送/PR 全量守护）。"""

    prefix = ""
    window = _every_day(prefix)[:15]
    expected = _direct_records(window)
    series, calendar = _series(prefix)
    lane = _history(prefix).lane
    weights = WeightStore(tmp_path / "scene", lane=lane, fallback_generations=2)
    store = GateStore(tmp_path / "scene", lane=lane)
    gate = LaneGate(weights, store, _config(prefix), GateRules(target=0.20, daily_limit=1))
    written = 0
    for today in (day + timedelta(days=1) for day in window):
        table = _table(prefix, today)
        assert table is not None
        weights.write(table)
        run = gate.refresh(series, ConceptSet(()), calendar, yesterday=today - timedelta(days=1))
        written += len(run.days)
    assert len(weights.days()) == 3
    assert store.days() == tuple(sorted(expected)) and written == len(expected)
    wrong = [day for day, record in expected.items() if store.read(day) != record]
    assert wrong == []
