"""换代里"昨天的过线"一步：

- 搬材料（``LaneCrossings``）：算哪几天（盘上最晚一份过线记录的后一天起到昨天；一份都没有只算昨天；同一天重算整份盖掉、逐字节
  相同）、每一天用截止日早于它的最晚一张表（不是这一代刚写出的那张）、没有表的日子不算不写、用了更早的表的日子照算并记下、
  按天数清旧的；
- 换代里这一步：排在算权重表之后、关系卡片之前；第一代（盘上没有截止日早于昨天的表）跳过、写明原因；序列为空不跑；语义树没交
  出概念集降级；出错降级（完成标记里这一步是 ``degraded``），后面的步和完成标记照常；报告里只有数。清旧记录不在这一步，
  在换代写成以后（``LaneCrossings.prune``，裁定 122）。
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from habitus.conditions import LocalCalendar
from habitus.runtime.generation_crossings import LaneCrossings
from habitus.runtime.generation_result import (
    CROSSINGS,
    DEGRADED,
    DONE,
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
from habitus.scene.weights.crossing_store import CrossingStore
from habitus.scene.weights.crossings import CrossingRule, crossings_of_day, tally
from habitus.scene.weights.store import WeightStore
from habitus.series.model import EventSeries
from tests.unit.runtime.test_generation import TODAY, generate, outcomes
from tests.unit.runtime.test_generation_weights import YESTERDAY, wired
from tests.unit.runtime.test_scene_step import publish_step_day
from tests.unit.scene.test_weights_crossings import entry, table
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
RULE = CrossingRule(line=0.67, min_occurrences=10)
DAY1 = date(2026, 3, 2)


def day(number: int) -> date:
    return DAY1 + timedelta(days=number - 1)


def history(last: int) -> EventSeries:
    """第 1 天到第 ``last`` 天，每天 8:00 看邮件、10:00 写周报。"""

    records = []
    for number in range(1, last + 1):
        records += [record(at(day(number), 8), "mail"), record(at(day(number), 10), "weekly")]
    return series(records, cutoff=day(last + 1))


def lane_parts(tmp_path: Path) -> tuple[WeightStore, CrossingStore, LaneCrossings]:
    weights = WeightStore(tmp_path / "scene" / LANE, lane=LANE, fallback_generations=2)
    crossings = CrossingStore(tmp_path / "scene" / LANE, lane=LANE)
    return weights, crossings, LaneCrossings(weights, crossings, CONFIG, RULE)


def stored_table(weights: WeightStore, through: date) -> None:
    weights.write(table(entry("mail", bias=1.0), entry("weekly"), through=through))


def refresh(lane: LaneCrossings, last: int, yesterday: int):  # type: ignore[no-untyped-def]
    return lane.refresh(history(last), ConceptSet(()), LocalCalendar(), yesterday=day(yesterday))


# ── 搬材料：算哪几天、用哪张表 ────────────────────────────────────────


def test_with_no_record_on_disk_only_yesterday_is_computed_with_the_table_before_it(tmp_path: Path) -> None:
    weights, crossings, lane = lane_parts(tmp_path)
    stored_table(weights, day(1))
    stored_table(weights, day(2))  # 这一代刚写出的那张（截止日 = 昨天）
    run = refresh(lane, 2, 2)
    assert [item.record.day for item in run.days] == [day(2)]
    assert run.days[0].record.table_through == day(1)
    assert crossings.days() == (day(2),)
    assert run.no_table_days == () and run.earlier_table_days == ()


def test_the_missed_days_are_filled_with_the_latest_table_before_each(tmp_path: Path) -> None:
    """第 1、2、3 天各跑了一代，第 4、5 天没跑，第 6 天跑：这一代把第 3、4、5 天各算一份，都用截止日是第 2 天的那张表。"""

    weights, crossings, lane = lane_parts(tmp_path)
    for through in (day(1), day(2)):
        stored_table(weights, through)
    refresh(lane, 2, 2)  # 第 3 天那一代：算第 2 天（用截止日是第 1 天的表）
    stored_table(weights, day(5))  # 第 6 天那一代刚写出的那张；盘上留着第 5、2、1 天三张
    assert weights.days() == (day(1), day(2), day(5))
    run = refresh(lane, 5, 5)
    assert [item.record.day for item in run.days] == [day(3), day(4), day(5)]
    assert {item.record.table_through for item in run.days} == {day(2)}
    assert run.earlier_table_days == (day(4), day(5))
    assert crossings.days() == (day(2), day(3), day(4), day(5))
    report = run.report()
    assert report["days"] == {"count": 3, "first": day(3).isoformat(), "last": day(5).isoformat()}
    assert (report["no_table_days"], report["earlier_table_days"]) == (0, 2)


def test_a_day_without_a_usable_table_is_not_computed_and_is_counted(tmp_path: Path) -> None:
    weights, crossings, lane = lane_parts(tmp_path)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)  # 第 2 天的记录（用第 1 天的表）……
    for path in sorted(weights.directory.iterdir()):
        path.unlink()
    stored_table(weights, day(3))
    stored_table(weights, day(4))
    # 盘上最晚的过线记录是第 2 天的；截止日早于第 3 天的表已经不在了
    run = refresh(lane, 4, 4)
    assert [item.record.day for item in run.days] == [day(4)]
    assert run.no_table_days == (day(3),)
    assert crossings.days() == (day(2), day(4))
    assert run.report()["no_table_days"] == 1


def test_rewriting_the_same_day_gives_the_same_bytes(tmp_path: Path) -> None:
    weights, crossings, lane = lane_parts(tmp_path)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)
    first = crossings.path(day(2)).read_bytes()
    run = refresh(lane, 2, 2)  # 完成标记读不出、这一代重做：最晚一份就是昨天的，照样重算昨天
    assert [item.record.day for item in run.days] == [day(2)]
    assert crossings.path(day(2)).read_bytes() == first


def test_old_records_are_pruned_by_the_kept_days(tmp_path: Path) -> None:
    weights, crossings, lane = lane_parts(tmp_path)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)
    lane.prune(day(2), 2)
    stored_table(weights, day(4))
    refresh(lane, 5, 5)
    assert crossings.days() == (day(2), day(3), day(4), day(5))  # 这一步自己不清
    lane.prune(day(5), 2)  # 换代写成以后清（裁定 122）
    assert crossings.days() == (day(3), day(4), day(5))


def test_the_record_is_what_the_pure_function_gives_on_the_same_material(tmp_path: Path) -> None:
    weights, crossings, lane = lane_parts(tmp_path)
    stored_table(weights, day(1))
    material = history(2)
    run = lane.refresh(material, ConceptSet(()), LocalCalendar(), yesterday=day(2))
    events = events_of(material.records, parents={})
    direct = crossings_of_day(
        weights.read(day(1)),
        [event for event in events if abs((event.day - day(2)).days) <= 1],
        day_calendar(day(2), LocalCalendar()),
        unseen_of(material.gaps, lane=LANE),
        CONFIG,
        RULE,
    )
    assert crossings.read(day(2)) == direct.record == run.days[0].record
    numbers = run.report()
    assert {key: numbers[key] for key in tally([direct.record])} == tally([direct.record], unlisted=direct.unlisted)


def test_the_report_holds_only_numbers_and_dates(tmp_path: Path) -> None:
    weights, _crossings, lane = lane_parts(tmp_path)
    stored_table(weights, day(1))
    report = refresh(lane, 2, 2).report()
    for key, value in flatten(report).items():
        assert isinstance(value, int | float) or key in {"days.first", "days.last"}, (key, value)
        assert "mail" not in key and "weekly" not in key and "今天做过" not in key


# ── 换代里这一步 ───────────────────────────────────────────────────


def crossing_parts(tmp_path: Path) -> dict[str, object]:
    weights = WeightStore(tmp_path / "scene", lane="session", fallback_generations=2)
    return {"crossings": LaneCrossings(weights, CrossingStore(tmp_path / "scene", lane="session"), CONFIG, RULE)}


def test_the_step_runs_after_the_weights_and_before_the_cards_and_skips_on_the_first_generation(tmp_path: Path) -> None:
    site, run = wired(tmp_path, **crossing_parts(tmp_path))
    publish_step_day(site)
    result = generate(run)
    names = [item.step for item in result.steps]
    assert names[names.index(WEIGHTS) + 1 : names.index(WEIGHTS) + 3] == [CROSSINGS, RELATION_CARDS]
    step = result.step(CROSSINGS)
    assert step is not None and step.outcome == SKIPPED and step.reason == NO_EARLIER_TABLE
    assert outcomes(result)[WEIGHTS] == DONE and outcomes(result)[MARK] == DONE and result.complete
    assert not (tmp_path / "scene" / "crossings" / "session").exists()


def test_the_step_computes_yesterday_with_the_table_of_the_day_before(tmp_path: Path) -> None:
    site, run = wired(tmp_path, **crossing_parts(tmp_path))
    publish_step_day(site)
    WeightStore(tmp_path / "scene", lane="session", fallback_generations=2).write(
        table(entry("s-k0043", bias=1.0), through=YESTERDAY - timedelta(days=1))
    )
    result = generate(run)
    step = result.step(CROSSINGS)
    assert step is not None and step.outcome == DONE, step
    store = CrossingStore(tmp_path / "scene", lane="session")
    assert store.days() == (YESTERDAY,)
    assert store.read(YESTERDAY).table_through == YESTERDAY - timedelta(days=1)
    assert step.report["days"] == {"count": 1, "first": YESTERDAY.isoformat(), "last": YESTERDAY.isoformat()}
    assert run.marks.read(TODAY).steps[CROSSINGS]["outcome"] == DONE  # type: ignore[union-attr]


def test_an_empty_series_does_not_run_the_step(tmp_path: Path) -> None:
    _site, run = wired(tmp_path, **crossing_parts(tmp_path))
    result = generate(run)
    assert result.complete and CROSSINGS not in outcomes(result)


def test_without_a_concept_set_the_step_degrades_and_the_rest_carries_on(tmp_path: Path) -> None:
    site, run = wired(tmp_path, **crossing_parts(tmp_path))
    publish_step_day(site)

    async def broken(**_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    run.scene.generate = broken  # type: ignore[method-assign]
    result = generate(run)
    step = result.step(CROSSINGS)
    assert step is not None and step.outcome == DEGRADED and step.reason == NO_MATERIALS
    assert outcomes(result)[MARK] == DONE and result.complete


def test_a_failing_step_degrades_and_does_not_stop_the_generation(tmp_path: Path) -> None:
    site, run = wired(tmp_path, **crossing_parts(tmp_path))
    publish_step_day(site)

    def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    run.crossings.refresh = broken  # type: ignore[method-assign, union-attr]
    result = generate(run)
    step = result.step(CROSSINGS)
    assert step is not None and step.outcome == DEGRADED and "昨天的过线出错" in (step.reason or "")
    assert outcomes(result)[RELATION_CARDS] == DONE and outcomes(result)[MARK] == DONE and result.complete
    assert run.marks.read(TODAY).steps[CROSSINGS] == {"outcome": DEGRADED, "reason": step.reason}  # type: ignore[union-attr]
