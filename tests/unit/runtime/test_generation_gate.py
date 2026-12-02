"""换代里"提醒表"一步（裁定 128）：每晚用门禁算出一张提醒表、和当天每一段的账一起一天一份落盘。

- 搬材料（``LaneGate``）：从盘上最晚一份读得出的记录的后一天起到昨天（一份都没有只算昨天；最晚一份就是昨天时重算昨天、整份
  盖掉、逐字节相同）；每天用截止日早于它的最晚一张权重表（不是这一代刚写的那张）；"上一晚的表"是日子严格早于那一天的最晚
  一份，一份都没有用起步表；没有权重表的日子不算不写，线和状态原样带到下一天；"说了"的事实生产上恒为空；按天数清旧的、
  最晚一份读得出的不删。
- 换代里这一步：排在算权重表之后、关系卡片之前；第一代跳过、写明原因；序列为空不跑；语义树没交出概念集降级；出错降级，
  后面的步和完成标记照常；报告里只有数。

造的历史：每天 8:00 看邮件（10 分钟）、10:00 写周报。表里看邮件的把握 0.731（不低于起步的线 0.55）、写周报 0.5。看邮件第 1 段
开段就结束（8:00 是这一天看到的第一刻），第 2 段 8:10 起到一天结束没做、到了线、进线：线每晚 +0.016，看得出一晚接一晚。
"""

from __future__ import annotations

import dataclasses
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.conditions import LocalCalendar
from habitus.runtime import generation_gate
from habitus.runtime.daytime_log import DaytimeLog
from habitus.runtime.generation_gate import GateRun, LaneGate
from habitus.runtime.generation_result import (
    DEGRADED,
    DONE,
    GATE,
    MARK,
    NO_EARLIER_TABLE,
    NO_MATERIALS,
    RELATION_CARDS,
    SKIPPED,
    WEIGHTS,
)
from habitus.runtime.generation_summary import flatten
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.weights import WeightsConfig, day_calendar, events_of, unseen_of
from habitus.scene.weights.gate_day import GateDay, SettledDay, settle_day, tally
from habitus.scene.weights.gate_model import Bucket, GateRules, GateTable, Mode, Result, WordGate, starting_table
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.store import WeightStore
from habitus.series.model import EventSeries
from tests.unit.runtime.test_daytime_log import a_line
from tests.unit.runtime.test_generation import TODAY, generate, outcomes
from tests.unit.runtime.test_generation_weights import YESTERDAY, wired
from tests.unit.runtime.test_scene_step import publish_step_day
from tests.unit.scene.gate_fixtures import rules
from tests.unit.scene.test_gate_facts import CALENDAR, D1, E, T, entry, table
from tests.unit.temporal.fixtures import LANE, at, record, series

CONFIG = WeightsConfig(
    step=0.1,
    passes=10,
    merge_window_seconds=2700,
    gap_bands=(1, 8, 17, 33),
    day_progress=True,
    day_progress_quantiles=(0.5, 0.75, 0.9),
    day_progress_min_days=14,
)
RULES = rules()
DAY1 = date(2026, 3, 2)
RISE = 0.02 * (1.0 - 0.2)  # 一段没做进线，线挪的量


def day(number: int) -> date:
    return DAY1 + timedelta(days=number - 1)


def history(last: int, lane: str = LANE) -> EventSeries:
    """第 1 天到第 ``last`` 天，每天 8:00 看邮件、10:00 写周报。"""

    records = []
    for number in range(1, last + 1):
        records += [record(at(day(number), 8), "mail"), record(at(day(number), 10), "weekly")]
    return series([dataclasses.replace(item, lane=lane) for item in records], cutoff=day(last + 1))


def parts(
    tmp_path: Path, *, gate_rules: GateRules = RULES, lane: str = LANE, daytime: DaytimeLog | None = None
) -> tuple[WeightStore, GateStore, LaneGate]:
    root = tmp_path / "scene" / lane
    weights = WeightStore(root, lane=lane, fallback_generations=2)
    store = GateStore(root, lane=lane)
    return weights, store, LaneGate(weights, store, CONFIG, gate_rules, daytime=daytime)


def stored_table(weights: WeightStore, through: date) -> None:
    weights.write(
        dataclasses.replace(table(entry("mail", bias=1.0), entry("weekly"), through=through), lane=weights.lane)
    )


def refresh(lane: LaneGate, last: int, yesterday: int) -> GateRun:
    return lane.refresh(history(last, lane.store.lane), ConceptSet(()), LocalCalendar(), yesterday=day(yesterday))


def direct(
    weights: WeightStore, last: int, number: int, night: GateTable, previous: date | None, gate_rules: GateRules = RULES
) -> SettledDay:
    """同一份序列、同一张表直接调纯函数。"""

    material = history(last, weights.lane)
    table_of = weights.latest(before=day(number))
    assert table_of is not None
    events = events_of([item for item in material.records if item.lane == weights.lane], parents={})
    return settle_day(
        table_of,
        [event for event in events if abs((event.day - day(number)).days) <= 1],
        day_calendar(day(number), LocalCalendar()),
        unseen_of(material.gaps, lane=weights.lane),
        CONFIG,
        gate_rules,
        night,
        previous,
        {},
    )


def plant(store: GateStore, number: int, *, line: float = 0.55, target: float = 0.2) -> GateDay:
    """手工放一份某一天的记录（空账）。"""

    record_of = GateDay(store.lane, day(number), day(number - 1), None, line, (), GateTable(target, line))
    store.write(record_of)
    return record_of


# ── 搬材料：算哪几天、用哪张表、接哪一晚 ─────────────────────────────


def test_the_first_record_starts_from_the_starting_table(tmp_path: Path) -> None:
    weights, store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    stored_table(weights, day(2))  # 这一代刚写出的那张（截止日 = 昨天）
    run = refresh(lane, 2, 2)
    assert [item.record.day for item in run.days] == [day(2)]
    record_of = store.read(day(2))
    assert record_of.table_through == day(1) and record_of.previous is None and record_of.line == 0.55
    assert record_of == direct(weights, 2, 2, starting_table(RULES), None).record == run.days[0].record
    assert record_of.table.line == pytest.approx(0.55 + RISE)
    assert run.no_table_days == () and run.earlier_table_days == ()


def test_an_ordinary_night_writes_only_yesterday_continuing_last_nights_table(tmp_path: Path) -> None:
    weights, store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)
    stored_table(weights, day(2))
    run = refresh(lane, 3, 3)
    assert store.days() == (day(2), day(3))
    before, record_of = store.read(day(2)), store.read(day(3))
    assert [item.record.day for item in run.days] == [day(3)]
    assert (record_of.previous, record_of.line, record_of.table_through) == (day(2), before.table.line, day(2))
    assert record_of == direct(weights, 3, 3, before.table, day(2)).record


def test_three_missed_days_chain_one_after_another_on_the_earlier_table(tmp_path: Path) -> None:
    weights, store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)  # 记录(2)
    stored_table(weights, day(2))
    stored_table(weights, day(6))  # 停了几天以后这一代刚写的：截止不早于要补的日子，用不上
    run = refresh(lane, 6, 6)
    assert [item.record.day for item in run.days] == [day(3), day(4), day(5), day(6)]
    assert run.earlier_table_days == (day(4), day(5), day(6)) and run.no_table_days == ()
    assert {item.record.table_through for item in run.days} == {day(2)}
    for number in range(3, 7):
        record_of, before = store.read(day(number)), store.read(day(number - 1))
        assert record_of.previous == day(number - 1) and record_of.line == before.table.line
        assert record_of.table.line == pytest.approx(before.table.line + RISE)
    report = run.report()
    assert report["days"] == {"count": 4, "first": day(3).isoformat(), "last": day(6).isoformat()}
    assert (report["no_table_days"], report["earlier_table_days"]) == (0, 3)


def test_days_without_a_usable_table_are_skipped_and_the_line_carries_over(tmp_path: Path) -> None:
    weights, store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)  # 记录(2)
    for path in sorted(weights.directory.iterdir()):
        path.unlink()
    stored_table(weights, day(4))  # 能给第 5 天起用的最早一张
    run = refresh(lane, 6, 6)
    assert run.no_table_days == (day(3), day(4))
    assert store.days() == (day(2), day(5), day(6))
    record_of = store.read(day(5))
    assert record_of.previous == day(2) and record_of.line == store.read(day(2)).table.line
    assert record_of == direct(weights, 6, 5, store.read(day(2)).table, day(2)).record
    assert run.report()["no_table_days"] == 2


def test_redoing_the_same_day_gives_the_same_bytes_and_does_not_continue_from_itself(tmp_path: Path) -> None:
    weights, store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)
    stored_table(weights, day(2))
    refresh(lane, 3, 3)
    first = store.path(day(3)).read_bytes()
    run = refresh(lane, 3, 3)  # 完成标记读不出、这一代重做：最晚一份就是昨天的，照样重算昨天
    assert [item.record.day for item in run.days] == [day(3)]
    assert store.path(day(3)).read_bytes() == first
    assert store.read(day(3)).previous == day(2)


def test_a_failure_midway_keeps_the_days_written_and_the_next_run_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights, store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)
    real = generation_gate.settle_day
    failed: list[date] = []

    def once(*args: Any, **kwargs: Any) -> SettledDay:
        if args[2].day == day(4) and not failed:
            failed.append(day(4))
            raise OSError("disk")
        return real(*args, **kwargs)

    monkeypatch.setattr(generation_gate, "settle_day", once)
    with pytest.raises(OSError):
        refresh(lane, 5, 5)
    assert store.days() == (day(2), day(3))
    run = refresh(lane, 5, 5)
    assert [item.record.day for item in run.days] == [day(4), day(5)]
    assert store.read(day(4)).previous == day(3)


def test_a_day_that_keeps_failing_is_skipped_once_its_table_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights, store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)  # 记录(2)，盘上表(1)
    real = generation_gate.settle_day

    def always(*args: Any, **kwargs: Any) -> SettledDay:
        if args[2].day == day(3):
            raise OSError("disk")
        return real(*args, **kwargs)

    monkeypatch.setattr(generation_gate, "settle_day", always)
    stored_table(weights, day(2))
    stored_table(weights, day(3))  # 第 4 天那一代：第 3 天用表(2)，抛
    with pytest.raises(OSError):
        refresh(lane, 3, 3)
    stored_table(weights, day(4))  # 第 5 天那一代：照旧抛
    with pytest.raises(OSError):
        refresh(lane, 4, 4)
    stored_table(weights, day(5))  # 第 6 天那一代：只留最晚一代加两代，表(2) 清掉了
    assert weights.days() == (day(3), day(4), day(5))
    run = refresh(lane, 5, 5)
    assert run.no_table_days == (day(3),)
    assert store.days() == (day(2), day(4), day(5))
    assert store.read(day(4)).previous == day(2)


def test_a_new_target_takes_effect_on_the_next_night_and_the_line_carries_on(tmp_path: Path) -> None:
    weights, store, lane = parts(tmp_path, gate_rules=rules(target=0.25))
    stored_table(weights, day(1))
    planted = plant(store, 2, line=0.62, target=0.2)
    run = refresh(lane, 3, 3)
    record_of = store.read(day(3))
    assert record_of.table.target == 0.25 and record_of.line == 0.62
    assert record_of.table.line == pytest.approx(0.62 + 0.02 * (1.0 - 0.25))
    assert record_of == direct(weights, 3, 3, planted.table, day(2), rules(target=0.25)).record
    assert run.report()["target"] == 0.25


def test_a_target_changed_while_down_applies_to_every_filled_day(tmp_path: Path) -> None:
    weights, store, lane = parts(tmp_path, gate_rules=rules(target=0.25))
    stored_table(weights, day(1))
    plant(store, 2, target=0.2)
    refresh(lane, 6, 6)
    assert [store.read(day(number)).table.target for number in range(3, 7)] == [0.25] * 4


def test_a_spoiled_latest_record_is_recomputed_from_the_last_readable_one(tmp_path: Path) -> None:
    weights, store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)
    stored_table(weights, day(2))
    refresh(lane, 3, 3)
    good = store.path(day(3)).read_bytes()
    store.path(day(3)).write_text("{坏", encoding="utf-8")
    run = refresh(lane, 3, 3)
    assert [item.record.day for item in run.days] == [day(3)]
    assert store.path(day(3)).read_bytes() == good and store.read(day(3)).previous == day(2)


def test_the_production_path_never_hands_in_said_moments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights, _store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    real = generation_gate.settle_day
    seen: list[object] = []

    def spy(*args: Any, **kwargs: Any) -> SettledDay:
        seen.append(kwargs["said"] if "said" in kwargs else args[-1])
        return real(*args, **kwargs)

    monkeypatch.setattr(generation_gate, "settle_day", spy)
    refresh(lane, 4, 4)
    stored_table(weights, day(3))
    refresh(lane, 4, 4)
    assert seen and all(item == {} for item in seen)


def test_said_moments_land_on_segments_and_mismatches_are_counted() -> None:
    """直接调纯函数：落在 w 第 1 段里的一条、早于任何一段的一条、落进 w 一开段就结束的第 2 段的一条、早上静默的 v 一条。"""

    events = [E("A", "8:00"), E("w", "9:00"), E("c", "9:00", "9:10", parents=("w",)), E("B", "10:20")]
    weights = table(entry("w", bias=1.0), entry("v", bias=1.0))
    last = GateTable(target=0.2, line=0.55, words={"v": WordGate(Mode.SILENT, 2, 0)})
    said = {
        "w": [(T("8:30"), T("8:30")), (T("7:00"), T("7:00")), (T("9:05"), T("9:05"))],
        "v": [(T("9:00"), T("9:00"))],
    }
    settled = settle_day(weights, events, CALENDAR, (), CONFIG, RULES, last, D1 - timedelta(days=1), said)
    by_key = {(item.word, item.number): item for item in settled.record.segments}
    assert [key for key, item in by_key.items() if item.said] == [("v", 1), ("w", 1)]
    assert by_key[("w", 2)].bucket is Bucket.NEVER_OPEN and not by_key[("w", 2)].said
    assert by_key[("v", 1)].result is Result.WRONG
    assert (settled.unplaced, settled.mismatched) == (2, 1)


def test_the_two_lanes_keep_their_own_records_and_lines(tmp_path: Path) -> None:
    daytime = DaytimeLog(tmp_path / "foresight" / LANE, lane=LANE)
    daytime.append(
        dataclasses.replace(a_line(), day=day(2), seen_at=datetime.combine(day(2), a_line().seen_at.timetz()))
    )
    session_weights, session, session_lane = parts(tmp_path, daytime=daytime)
    physical_weights, physical, physical_lane = parts(tmp_path, lane="physical", gate_rules=rules(start=0.6))
    for weights in (session_weights, physical_weights):
        stored_table(weights, day(1))
    session_run, physical_run = refresh(session_lane, 2, 2), refresh(physical_lane, 2, 2)
    assert session.directory == tmp_path / "scene" / LANE / "gate" / LANE
    assert physical.directory == tmp_path / "scene" / "physical" / "gate" / "physical"
    assert (session.read(day(2)).line, physical.read(day(2)).line) == (0.55, 0.6)
    assert session_run.report()["daytime"] == session_run.daytime and session_run.daytime["recorded"] == 1
    assert all(value == 0 for value in flatten(physical_run.daytime).values())


def test_old_records_are_pruned_but_the_latest_readable_one_is_kept(tmp_path: Path) -> None:
    daytime = DaytimeLog(tmp_path / "foresight" / LANE, lane=LANE)
    _weights, store, lane = parts(tmp_path, daytime=daytime)
    newest = day(1) + timedelta(days=400)
    for back in (400, 367, 366, 0):
        planted = day(1) + timedelta(days=400 - back)
        store.write(GateDay(LANE, planted, planted - timedelta(days=1), None, 0.55, (), GateTable(0.2, 0.55)))
        daytime.start(planted)
    lane.prune(newest, 366)
    assert store.days() == (newest - timedelta(days=366), newest)
    assert sorted(path.stem for path in daytime.directory.iterdir()) == [
        (newest - timedelta(days=366)).isoformat(),
        newest.isoformat(),
    ]
    store.path(newest).unlink()
    store.path(newest - timedelta(days=366)).unlink()
    for planted in (day(1) - timedelta(days=10), day(1)):
        store.write(GateDay(LANE, planted, planted - timedelta(days=1), None, 0.55, (), GateTable(0.2, 0.55)))
    lane.prune(newest, 366)  # 最晚一份就在 400 天前：留着，更早的照删
    assert store.days() == (day(1),)


def test_the_report_holds_only_numbers_and_dates(tmp_path: Path) -> None:
    weights, _store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    run = refresh(lane, 2, 2)
    report = run.report()
    assert {key: report[key] for key in tally(run.days)} == tally(run.days)
    for key, value in flatten(report).items():
        assert isinstance(value, int | float) or key in {"days.first", "days.last"}, (key, value)
        assert "mail" not in key and "weekly" not in key and "今天做过" not in key


# ── 换代里这一步 ───────────────────────────────────────────────────


def gate_parts(tmp_path: Path) -> dict[str, object]:
    weights = WeightStore(tmp_path / "scene", lane="session", fallback_generations=2)
    return {"gate": LaneGate(weights, GateStore(tmp_path / "scene", lane="session"), CONFIG, RULES)}


def test_the_step_runs_after_the_weights_and_before_the_cards_and_skips_on_the_first_generation(tmp_path: Path) -> None:
    site, run = wired(tmp_path, **gate_parts(tmp_path))
    publish_step_day(site)
    result = generate(run)
    names = [item.step for item in result.steps]
    assert names[names.index(WEIGHTS) + 1 : names.index(WEIGHTS) + 3] == [GATE, RELATION_CARDS]
    step = result.step(GATE)
    assert step is not None and step.outcome == SKIPPED and step.reason == NO_EARLIER_TABLE
    assert outcomes(result)[WEIGHTS] == DONE and outcomes(result)[MARK] == DONE and result.complete
    assert not (tmp_path / "scene" / "gate").exists()


def test_the_step_computes_yesterday_with_the_table_of_the_day_before(tmp_path: Path) -> None:
    site, run = wired(tmp_path, **gate_parts(tmp_path))
    publish_step_day(site)
    WeightStore(tmp_path / "scene", lane="session", fallback_generations=2).write(
        table(entry("s-k0043", bias=1.0), through=YESTERDAY - timedelta(days=1))
    )
    result = generate(run)
    step = result.step(GATE)
    assert step is not None and step.outcome == DONE, step
    store = GateStore(tmp_path / "scene", lane="session")
    assert store.days() == (YESTERDAY,)
    assert store.read(YESTERDAY).table_through == YESTERDAY - timedelta(days=1)
    assert step.report["days"] == {"count": 1, "first": YESTERDAY.isoformat(), "last": YESTERDAY.isoformat()}
    assert run.marks.read(TODAY).steps[GATE]["outcome"] == DONE  # type: ignore[union-attr]


def test_an_empty_series_does_not_run_the_step(tmp_path: Path) -> None:
    _site, run = wired(tmp_path, **gate_parts(tmp_path))
    result = generate(run)
    assert result.complete and GATE not in outcomes(result)


def test_without_a_concept_set_the_step_degrades_and_the_rest_carries_on(tmp_path: Path) -> None:
    site, run = wired(tmp_path, **gate_parts(tmp_path))
    publish_step_day(site)

    async def broken(**_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    run.scene.generate = broken  # type: ignore[method-assign]
    result = generate(run)
    step = result.step(GATE)
    assert step is not None and step.outcome == DEGRADED and step.reason == NO_MATERIALS
    assert outcomes(result)[MARK] == DONE and result.complete


def test_a_failing_step_degrades_reports_no_numbers_and_does_not_stop_the_generation(tmp_path: Path) -> None:
    site, run = wired(tmp_path, **gate_parts(tmp_path))
    publish_step_day(site)

    def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    run.gate.refresh = broken  # type: ignore[method-assign, union-attr]
    result = generate(run)
    step = result.step(GATE)
    assert step is not None and step.outcome == DEGRADED and "提醒表出错" in (step.reason or "")
    assert step.report == {}
    assert outcomes(result)[RELATION_CARDS] == DONE and outcomes(result)[MARK] == DONE and result.complete
    assert run.marks.read(TODAY).steps[GATE] == {"outcome": DEGRADED, "reason": step.reason}  # type: ignore[union-attr]
