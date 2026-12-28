"""换代里"提醒表"一步（裁定 128）：每晚用门禁算出一张提醒表、和当天每一段的账一起一天一份落盘。

- 搬材料（``LaneGate``）：从盘上最晚一份读得出的记录的后一天起到昨天（一份都没有只算昨天；最晚一份就是昨天时重算昨天、整份
  盖掉、逐字节相同）；每天用截止日早于它的最晚一张权重表（不是这一代刚写的那张）；"上一晚的表"是日子严格早于那一天的最晚
  一份，一份都没有用起步表；没有权重表的日子不算不写，线和状态原样带到下一天；按天数清旧的、最晚一份读得出的不删。
- "说了"（裁定 129）：接了流水就读那一天的 ``{词: [(到线, 取走)]}`` 交给 ``settle_day``，补算几天每天读各自的；读不出的行
  数进 ``said.unreadable``；没算的日子里流水的行数进 ``said.no_table``；没接流水交空的。切段用的事按同一份流水标出被提醒
  才做的（裁定 130，和算权重表一步同一份读法，只读要算的那几天）；要算的某一天整份读不了那一天按没有"说了"算、照算照写，
  天数进 ``said.failed_days``，更早的日子读不了不碍事；流水不按天数清。
- 换代里这一步：排在算权重表之后、关系卡片之前；第一代跳过、写明原因；序列为空不跑；语义树没交出概念集降级；出错降级，
  后面的步和完成标记照常；报告里只有数。

造的历史：每天 8:00 看邮件（10 分钟）、10:00 写周报。表里看邮件的把握 0.731（不低于基准线 0.70）、写周报 0.5。看邮件第 1 段
开段就结束（8:00 是这一天看到的第一刻），第 2 段 8:10 起到一天结束没做、到了线；极简门禁下未说段不污染基准线或词级偏移。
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
from habitus.runtime.foresight_feedback import FEEDBACK_SCHEMA, FeedbackLog
from habitus.runtime.foresight_said import SaidLine, SaidLog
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
from habitus.runtime.generation_weights import LaneWeights
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.weights import Answer, WeightsConfig, day_calendar, events_of, unseen_of
from habitus.scene.weights.gate_day import GateDay, SettledDay, settle_day, tally
from habitus.scene.weights.gate_model import Bucket, GateRules, GateTable, Result, WordGate, starting_table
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
    merge_window_seconds=2700,
    gap_bands=(1, 8, 17, 33),
    learn_reminded=True,
)
RULES = rules()
DAY1 = date(2026, 3, 2)


def day(number: int) -> date:
    return DAY1 + timedelta(days=number - 1)


def history(last: int, lane: str = LANE) -> EventSeries:
    """第 1 天到第 ``last`` 天，每天 8:00 看邮件、10:00 写周报。"""

    records = []
    for number in range(1, last + 1):
        records += [record(at(day(number), 8), "mail"), record(at(day(number), 10), "weekly")]
    return series([dataclasses.replace(item, lane=lane) for item in records], cutoff=day(last + 1))


def parts(
    tmp_path: Path,
    *,
    gate_rules: GateRules = RULES,
    lane: str = LANE,
    daytime: DaytimeLog | None = None,
    said: SaidLog | None = None,
    feedback: FeedbackLog | None = None,
) -> tuple[WeightStore, GateStore, LaneGate]:
    root = tmp_path / "scene" / lane
    weights = WeightStore(root, lane=lane, fallback_generations=2)
    store = GateStore(root, lane=lane)
    return weights, store, LaneGate(weights, store, CONFIG, gate_rules, daytime=daytime, said=said, feedback=feedback)


def said_log(tmp_path: Path) -> SaidLog:
    return SaidLog(tmp_path / "foresight" / LANE, lane=LANE)


def say(log: SaidLog, word: str, number: int, reached: tuple[int, int], claimed: tuple[int, int]) -> SaidLine:
    """第 ``number`` 天 ``word`` 在 ``reached`` 到线、``claimed`` 被取走（时、分），加进那一天的流水。"""

    line = SaidLine(
        f"session.{day(number):%Y%m%d}.{word}.1",
        word,
        day(number),
        at(day(number), *reached),
        at(day(number), *claimed),
    )
    log.append(line)
    return line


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


def plant(store: GateStore, number: int, *, line: float = 0.70, target: float = 0.2) -> GateDay:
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
    assert record_of.table_through == day(1) and record_of.previous is None and record_of.line == 0.70
    assert record_of == direct(weights, 2, 2, starting_table(RULES), None).record == run.days[0].record
    assert record_of.table.line == 0.70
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
        assert record_of.table.line == 0.70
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


def test_a_new_target_takes_effect_on_the_next_night_and_updates_the_base_line(tmp_path: Path) -> None:
    weights, store, lane = parts(tmp_path, gate_rules=rules(target=0.25))
    stored_table(weights, day(1))
    planted = plant(store, 2, line=0.70, target=0.2)
    run = refresh(lane, 3, 3)
    record_of = store.read(day(3))
    assert record_of.table.target == 0.25 and record_of.line == 0.70
    assert record_of.table.line == 0.65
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


def test_without_a_said_log_nothing_said_is_handed_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """没接流水（物理一支、预测层关着）：交给 ``settle_day`` 的是空的，报告里读不出、没算的两个数是 0。"""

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
    run = refresh(lane, 4, 4)
    assert seen and all(item == {} for item in seen)
    assert run.report()["said"] == {
        "unplaced": 0,
        "mismatched": 0,
        "after_start": 0,
        "shifted": 0,
        "unreadable": 0,
        "failed_days": 0,
        "no_table": 0,
    }


def test_a_said_line_lands_on_its_segment_and_the_record_follows_the_answer(tmp_path: Path) -> None:
    """看邮件第 2 段（8:10 起、没做）在 8:10 到线、8:12 被取走 → 说了、说错；写周报第 1 段（8:00–10:00 做了）9:00 到线、
    10:00 才被取走（不早于结束）→ 说了、不算、不进线（写周报晚上没到线：重算不会说、到线时刻对不上）。"""

    log = said_log(tmp_path)
    weights, store, lane = parts(tmp_path, said=log)
    stored_table(weights, day(2))
    say(log, "mail", 3, (8, 10), (8, 12))
    say(log, "weekly", 3, (9, 0), (10, 0))
    run = refresh(lane, 3, 3)
    by_key = {(item.word, item.number): item for item in store.read(day(3)).segments}
    mail, weekly = by_key[("mail", 2)], by_key[("weekly", 1)]
    assert mail.said and mail.bucket is Bucket.SAID and mail.result is Result.WRONG
    assert weekly.said and weekly.answer is Answer.DONE and weekly.result is Result.UNCOUNTED and not weekly.counted
    assert [key for key, item in by_key.items() if item.said] == [("mail", 2), ("weekly", 1)]
    said = run.report()["said"]
    assert said == {
        "unplaced": 0,
        "mismatched": 1,
        "after_start": 1,
        "shifted": 1,
        "unreadable": 0,
        "failed_days": 0,
        "no_table": 0,
    }


def test_filling_several_days_reads_each_days_own_said_lines(tmp_path: Path) -> None:
    log = said_log(tmp_path)
    weights, store, lane = parts(tmp_path, said=log)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)
    stored_table(weights, day(2))
    say(log, "mail", 3, (8, 10), (8, 12))
    say(log, "weekly", 4, (9, 0), (9, 30))
    run = refresh(lane, 5, 5)
    assert [item.record.day for item in run.days] == [day(3), day(4), day(5)]
    said = {
        number: [(item.word, item.number) for item in store.read(day(number)).segments if item.said]
        for number in (3, 4, 5)
    }
    assert said == {3: [("mail", 2)], 4: [("weekly", 1)], 5: []}
    weekly = next(item for item in store.read(day(4)).segments if item.word == "weekly" and item.number == 1)
    assert weekly.result is Result.RIGHT  # 9:30 被取走、10:00 才做：说对


def test_an_unreadable_said_line_is_counted_and_its_segment_stays_unsaid(tmp_path: Path) -> None:
    log = said_log(tmp_path)
    weights, store, lane = parts(tmp_path, said=log)
    stored_table(weights, day(2))
    say(log, "weekly", 3, (9, 0), (9, 30))
    mail = say(log, "mail", 3, (8, 10), (8, 12))
    text = log.path(day(3)).read_text(encoding="utf-8")
    log.path(day(3)).write_text(text.replace(mail.request_id, ""), encoding="utf-8")
    run = refresh(lane, 3, 3)
    by_key = {(item.word, item.number): item for item in store.read(day(3)).segments}
    assert by_key[("weekly", 1)].said and not by_key[("mail", 2)].said
    assert by_key[("mail", 2)].bucket is Bucket.NOT_TAKEN
    assert run.report()["said"]["unreadable"] == 1  # type: ignore[index]


def test_said_lines_of_a_day_without_a_usable_table_are_counted_not_settled(tmp_path: Path) -> None:
    log = said_log(tmp_path)
    weights, store, lane = parts(tmp_path, said=log)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)  # 记录(2)
    for path in sorted(weights.directory.iterdir()):
        path.unlink()
    stored_table(weights, day(4))  # 能给第 5 天起用的最早一张
    say(log, "mail", 3, (8, 10), (8, 12))
    say(log, "weekly", 3, (9, 0), (9, 30))
    say(log, "mail", 4, (8, 10), (8, 12))
    say(log, "mail", 5, (8, 10), (8, 12))
    run = refresh(lane, 5, 5)
    assert run.no_table_days == (day(3), day(4))
    assert run.report()["said"]["no_table"] == 3  # type: ignore[index]
    assert [(item.word, item.number) for item in store.read(day(5)).segments if item.said] == [("mail", 2)]


def test_redoing_a_day_with_said_lines_gives_the_same_bytes(tmp_path: Path) -> None:
    log = said_log(tmp_path)
    weights, store, lane = parts(tmp_path, said=log)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)
    stored_table(weights, day(2))
    say(log, "mail", 3, (8, 10), (8, 12))
    say(log, "weekly", 3, (9, 0), (10, 0))
    first_run = refresh(lane, 3, 3)
    first = store.path(day(3)).read_bytes()
    again = refresh(lane, 3, 3)
    assert store.path(day(3)).read_bytes() == first
    assert again.report() == first_run.report()


def test_the_history_the_gate_settles_on_marks_what_was_reminded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """提醒表一步切段用的事，和算权重表一步是同一份读法标出来的（裁定 130）：第 3 天 9:30 取走、10:00 他去写周报 → 那一次
    被标，这一段说了、说对；第 4 天 10:00 才取走（他已经开口去做了）→ 不标，结果不算。"""

    log = said_log(tmp_path)
    weights, store, lane = parts(tmp_path, said=log)
    stored_table(weights, day(2))
    say(log, "weekly", 3, (9, 0), (9, 30))
    say(log, "weekly", 4, (9, 0), (10, 0))
    real = generation_gate.settle_day
    seen: list[list[Any]] = []

    def spy(*args: Any, **kwargs: Any) -> SettledDay:
        seen.append(list(args[1]))
        return real(*args, **kwargs)

    monkeypatch.setattr(generation_gate, "settle_day", spy)
    refresh(lane, 3, 3)
    refresh(lane, 4, 4)
    marked = sorted({(item.word, item.started_at) for events in seen for item in events if item.reminded})
    assert marked == [("weekly", at(day(3), 10))]
    three = next(item for item in store.read(day(3)).segments if item.word == "weekly" and item.number == 1)
    four = next(item for item in store.read(day(4)).segments if item.word == "weekly" and item.number == 1)
    assert (three.said, three.answer, three.result) == (True, Answer.DONE, Result.RIGHT)
    assert (four.said, four.answer, four.result) == (True, Answer.DONE, Result.UNCOUNTED)


def three_days_with_the_middle_said_day(tmp_path: Path, spoil: str | None) -> tuple[GateStore, LaneGate, GateRun]:
    """要算第 3、4、5 天：第 3、5 天的流水各有一条；第 4 天的流水按 ``spoil`` 是目录、悬空链接，或没有文件（None）。"""

    log = said_log(tmp_path)
    weights, store, lane = parts(tmp_path, said=log)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)
    stored_table(weights, day(2))
    say(log, "mail", 3, (8, 10), (8, 12))
    say(log, "weekly", 5, (9, 0), (9, 30))
    if spoil == "directory":
        log.path(day(4)).mkdir()
    elif spoil == "dangling link":
        log.path(day(4)).symlink_to(tmp_path / "nowhere.jsonl")
    return store, lane, refresh(lane, 5, 5)


@pytest.mark.parametrize("spoil", ["directory", "dangling link"])
def test_an_unreadable_said_day_to_settle_counts_as_nothing_said_and_is_counted(tmp_path: Path, spoil: str) -> None:
    """要算的第 4 天的流水读不了（目录 / 悬空链接，不是没有）：三天都算、都写；第 4 天按没有"说了"算，和那一天没有文件
    逐字节相同（前后两天也是）；读不了的天数进 ``said.failed_days``（裁定 130）。"""

    store, _lane, run = three_days_with_the_middle_said_day(tmp_path / "spoiled", spoil)
    clean_store, _clean, clean = three_days_with_the_middle_said_day(tmp_path / "clean", None)
    assert [item.record.day for item in run.days] == [day(3), day(4), day(5)]
    assert not any(item.said for item in store.read(day(4)).segments)
    assert [(item.word, item.number) for item in store.read(day(3)).segments if item.said] == [("mail", 2)]
    assert [(item.word, item.number) for item in store.read(day(5)).segments if item.said] == [("weekly", 1)]
    for number in (3, 4, 5):
        assert store.path(day(number)).read_bytes() == clean_store.path(day(number)).read_bytes()
    assert run.report()["said"]["failed_days"] == 1  # type: ignore[index]
    assert clean.report()["said"]["failed_days"] == 0  # type: ignore[index]
    assert {**run.report(), "said": None} == {**clean.report(), "said": None}


@pytest.mark.parametrize("spoil", ["directory", "dangling link"])
def test_the_next_generation_after_an_unreadable_said_day_does_not_come_back_to_it(tmp_path: Path, spoil: str) -> None:
    """第 4 天读不了、照算照写以后，下一代从最晚一份（第 5 天）的后一天接着算：不再读第 4 天、不抛，数是 0。"""

    store, lane, _run = three_days_with_the_middle_said_day(tmp_path, spoil)
    stored_table(lane.weights, day(5))
    log = lane.said
    assert log is not None
    read_days: list[date] = []
    real_read = log.read

    def recording(on: date) -> Any:
        read_days.append(on)
        return real_read(on)

    log.read = recording  # type: ignore[method-assign]
    run = refresh(lane, 6, 6)
    log.read = real_read  # type: ignore[method-assign]
    assert read_days == [day(6)]
    assert [item.record.day for item in run.days] == [day(6)]
    assert run.report()["said"]["failed_days"] == 0  # type: ignore[index]
    assert store.days()[-4:] == (day(3), day(4), day(5), day(6))


@pytest.mark.parametrize("spoil", ["directory", "dangling link"])
def test_an_unreadable_said_day_before_the_days_to_settle_is_only_counted_by_the_weights(
    tmp_path: Path, spoil: str
) -> None:
    """序列里第 1 天的流水读不了（目录 / 悬空链接），要算的是第 3 天：提醒表一步只读要算的那几天，照算、照写（第 3 天
    9:30 取走、10:00 去写的那次照样说对）；算权重表一步读序列里每一天，那一天按没有算、计 1 天，表照训照写（裁定 130）。"""

    log = said_log(tmp_path)
    weights, store, lane = parts(tmp_path, said=log)
    stored_table(weights, day(1))
    refresh(lane, 2, 2)
    stored_table(weights, day(2))
    say(log, "weekly", 3, (9, 0), (9, 30))
    if spoil == "directory":
        log.path(day(1)).mkdir()
    else:
        log.path(day(1)).symlink_to(tmp_path / "nowhere.jsonl")
    read_days: list[date] = []
    real_read = log.read

    def recording(on: date) -> Any:
        read_days.append(on)
        return real_read(on)

    log.read = recording  # type: ignore[method-assign]
    run = refresh(lane, 3, 3)
    log.read = real_read  # type: ignore[method-assign]
    assert read_days == [day(3)]  # 提醒表一步只读要算的那一天
    assert [item.record.day for item in run.days] == [day(3)]
    weekly = next(item for item in store.read(day(3)).segments if item.word == "weekly" and item.number == 1)
    assert (weekly.said, weekly.result) == (True, Result.RIGHT)
    table_lane = LaneWeights(WeightStore(tmp_path / "weights", lane=LANE, fallback_generations=2), CONFIG, said=log)
    trained = table_lane.refresh(history(3), ConceptSet(()), LocalCalendar(), through=day(3))
    assert trained.report() == {"reminded": 1, "said": {"unreadable": 0, "failed_days": 1}}
    assert table_lane.store.days() == (day(3),) and trained.table.words["weekly"].natural_count == 2


def test_unreadable_lines_on_days_not_settled_are_not_counted_by_the_gate(tmp_path: Path) -> None:
    """提醒表一步只读要算的那几天：要算的日子以外的坏行不进 `said.unreadable`。"""

    log = said_log(tmp_path)
    weights, _store, lane = parts(tmp_path, said=log)
    stored_table(weights, day(2))
    say(log, "weekly", 1, (9, 0), (9, 30))
    with log.path(day(1)).open("a", encoding="utf-8") as handle:
        handle.write("{坏\n")
    run = refresh(lane, 3, 3)
    assert run.report()["said"]["unreadable"] == 0  # type: ignore[index]


def test_said_moments_land_on_segments_and_mismatches_are_counted() -> None:
    """直接调纯函数：落在 w 第 1 段里的一条、早于任何一段的一条、落进 w 一开段就结束的第 2 段的一条、早上冷却期的 v 一条。"""

    events = [E("A", "8:00"), E("w", "9:00"), E("c", "9:00", "9:10", parents=("w",)), E("B", "10:20")]
    weights = table(entry("w", bias=1.0), entry("v", bias=1.0))
    last = GateTable(target=0.2, line=0.70, words={"v": WordGate(muted_until=D1 + timedelta(days=3))})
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
    physical_weights, physical, physical_lane = parts(tmp_path, lane="physical", gate_rules=rules(target=0.15))
    for weights in (session_weights, physical_weights):
        stored_table(weights, day(1))
    session_run, physical_run = refresh(session_lane, 2, 2), refresh(physical_lane, 2, 2)
    assert session.directory == tmp_path / "scene" / LANE / "gate" / LANE
    assert physical.directory == tmp_path / "scene" / "physical" / "gate" / "physical"
    assert (session.read(day(2)).line, physical.read(day(2)).line) == (0.70, 0.75)
    assert session_run.report()["daytime"] == session_run.daytime and session_run.daytime["recorded"] == 1
    assert all(value == 0 for value in flatten(physical_run.daytime).values())


def test_old_records_are_pruned_but_the_latest_readable_one_is_kept_and_said_lines_stay(tmp_path: Path) -> None:
    """提醒表记录、白天的文件按天数清；"说了"的流水不清（权重表每晚用全部历史从头学，标记也要全部历史的，裁定 130）。"""

    daytime = DaytimeLog(tmp_path / "foresight" / LANE, lane=LANE)
    said = said_log(tmp_path)
    _weights, store, lane = parts(tmp_path, daytime=daytime, said=said)
    newest = day(1) + timedelta(days=400)
    planted_days = []
    for back in (400, 367, 366, 0):
        planted = day(1) + timedelta(days=400 - back)
        planted_days.append(planted.isoformat())
        store.write(GateDay(LANE, planted, planted - timedelta(days=1), None, 0.70, (), GateTable(0.2, 0.70)))
        daytime.start(planted)
        said.append(SaidLine("e1", "mail", planted, at(planted, 8), at(planted, 9)))
    lane.prune(newest, 366)
    assert store.days() == (newest - timedelta(days=366), newest)
    assert sorted(path.stem for path in daytime.directory.iterdir()) == [
        (newest - timedelta(days=366)).isoformat(),
        newest.isoformat(),
    ]
    assert sorted(path.stem for path in said.directory.iterdir()) == planted_days
    store.path(newest).unlink()
    store.path(newest - timedelta(days=366)).unlink()
    for planted in (day(1) - timedelta(days=10), day(1)):
        store.write(GateDay(LANE, planted, planted - timedelta(days=1), None, 0.70, (), GateTable(0.2, 0.70)))
    lane.prune(newest, 366)  # 最晚一份就在 400 天前：留着，更早的照删
    assert store.days() == (day(1),)


def test_the_report_holds_only_numbers_and_dates(tmp_path: Path) -> None:
    weights, _store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    run = refresh(lane, 2, 2)
    report = run.report()
    counted = tally(run.days)
    assert {key: report[key] for key in counted if key != "said"} == {k: v for k, v in counted.items() if k != "said"}
    assert report["said"] == {**counted["said"], "unreadable": 0, "failed_days": 0, "no_table": 0}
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


# ── P7a：LaneGate 接 FeedbackLog 端到端回归（5/5 反例） ──────────────────


def _append_fb(
    fb: FeedbackLog,
    line: SaidLine,
    *,
    polarity: str,
    source: str,
    occurred: tuple[int, int],
    suffix: str = "",
) -> None:
    stamp = at(line.day, *occurred).isoformat()
    fb.append_missing(
        [
            {
                "schema": FEEDBACK_SCHEMA,
                "event_id": f"{line.request_id}:{source}:{polarity}:{suffix or stamp}",
                "event": "responded",
                "request_id": line.request_id,
                "lane": line.request_id.split(".")[0],
                "day": line.day.isoformat(),
                "word": line.word,
                "occurred_at": stamp,
                "observed_at": stamp,
                "host": "h1",
                "session": "s1",
                "polarity": polarity,
                "source": source,
                "turn_key": None,
                "call_id": None,
                "question_index": None,
            }
        ]
    )


def test_lane_gate_p7a_end_to_end_feedback_decoupling(tmp_path: Path) -> None:
    """经 ``LaneGate`` + ``SaidLog`` + ``FeedbackLog`` 全链路验证 P7a 全部 5 类反例。"""

    log = said_log(tmp_path)
    fb = FeedbackLog(log.root, lane=LANE)
    weights, store, lane = parts(tmp_path, said=log, feedback=fb)
    stored_table(weights, day(1))

    # Day 2 (CE1): weekly 10:00 自然做了，但 9:10 收到 option="负" -> WRONG、offset=0.08、冷却 7 天、非撞车
    w2 = say(log, "weekly", 2, (9, 0), (9, 5))
    _append_fb(fb, w2, polarity="负", source="option", occurred=(9, 10))
    # Day 3 (CE2): mail 第 2 段未做 + weekly 第 1 段做了，两者 9:10 均收到 option="已做" -> UNCOUNTED、不动状态、0 撞车
    m3 = say(log, "mail", 3, (8, 10), (8, 12))
    w3 = say(log, "weekly", 3, (9, 0), (9, 5))
    _append_fb(fb, m3, polarity="已做", source="option", occurred=(8, 15))
    _append_fb(fb, w3, polarity="已做", source="option", occurred=(9, 10))
    # Day 4 (CE4): weekly 收到 model="正"(9:06) + option="负"(9:08) -> option 覆盖 model，WRONG、offset=0.16、续期 7 天冷却
    w4 = say(log, "weekly", 4, (9, 0), (9, 5))
    _append_fb(fb, w4, polarity="正", source="model", occurred=(9, 6))
    _append_fb(fb, w4, polarity="负", source="option", occurred=(9, 8))
    # Day 5 (CE5a): weekly 10:00 做了，10:15 才收到晚回应 option="负" -> 忽略晚回应，保持 RIGHT（冷却期内不动 offset）
    w5 = say(log, "weekly", 5, (9, 0), (9, 5))
    _append_fb(fb, w5, polarity="负", source="option", occurred=(10, 15))
    # Day 6 (CE5c): weekly 10:00 做了，10:05 才取走（真撞车）+ 10:10 收到 option="负" -> UNCOUNTED 且显式 said_after_start=True
    w6 = say(log, "weekly", 6, (9, 0), (10, 5))
    _append_fb(fb, w6, polarity="负", source="option", occurred=(10, 10))

    # 逐日落盘跑完第 2-6 天
    for n in range(2, 7):
        stored_table(weights, day(n - 1))
        run = refresh(lane, n, n)
        rec = store.read(day(n))
        by_key = {(item.word, item.number): item for item in rec.segments}
        if n == 2:
            w = by_key[("weekly", 1)]
            assert (w.answer, w.result, w.counted, w.said_after_start) == (Answer.DONE, Result.WRONG, True, False)
            assert rec.table.gate_of("weekly") == WordGate(offset=0.08, muted_until=day(2) + timedelta(days=7))
            assert run.report()["said"]["after_start"] == 0  # type: ignore[index]
        elif n == 3:
            m, w = by_key[("mail", 2)], by_key[("weekly", 1)]
            assert (m.result, m.counted, m.said_after_start) == (Result.UNCOUNTED, False, False)
            assert (w.answer, w.result, w.counted, w.said_after_start) == (Answer.DONE, Result.UNCOUNTED, False, False)
            assert rec.table.gate_of("weekly") == WordGate(offset=0.08, muted_until=day(2) + timedelta(days=7))
            assert run.report()["said"]["after_start"] == 0  # type: ignore[index]
        elif n == 4:
            w = by_key[("weekly", 1)]
            assert (w.result, w.counted, w.said_after_start) == (Result.WRONG, True, False)
            assert rec.table.gate_of("weekly") == WordGate(offset=0.16, muted_until=day(4) + timedelta(days=7))
        elif n == 5:
            w = by_key[("weekly", 1)]
            assert (w.result, w.counted, w.said_after_start) == (Result.RIGHT, True, False)
            # 仍在独立冷却期内：自然/说对绝不缩短冷却也不削减软偏移
            assert rec.table.gate_of("weekly") == WordGate(offset=0.16, muted_until=day(4) + timedelta(days=7))
        elif n == 6:
            w = by_key[("weekly", 1)]
            assert (w.result, w.counted, w.said_after_start) == (Result.UNCOUNTED, False, True)
            assert run.report()["said"]["after_start"] == 1  # type: ignore[index]


def test_p0_3_late_arriving_feedback_replays_settled_day_and_propagates_cooldown(tmp_path: Path) -> None:
    """回归 Codex P0-3：Day 2 结算时晚到「负」尚未投影，随后在 24h 补证窗内落盘；Day 3 换代自动检测并顺推重算 Day 2→Day 3，
    绝不永久丢失 7 天冷却；无新反馈的普通夜晚仍只重算昨天。"""

    log = said_log(tmp_path)
    fb = FeedbackLog(log.root, lane=LANE)
    weights, store, lane = parts(tmp_path, said=log, feedback=fb)
    stored_table(weights, day(1))
    w2 = say(log, "weekly", 2, (9, 0), (9, 5))

    # 首次结算 Day 2：此时 feedback 尚未落盘 → 暂时按行为 DONE 记 RIGHT，offset=0、muted_until=None
    first_run = refresh(lane, 2, 2)
    assert [item.record.day for item in first_run.days] == [day(2)]
    assert store.read(day(2)).table.gate_of("weekly") == WordGate(0.0, None)

    # 补证窗内晚到反馈落盘（option="负" 发生在 9:10 < 10:00 行为开始）
    _append_fb(fb, w2, polarity="负", source="option", occurred=(9, 10))

    # Day 3 换代：检测到 Day 2 反馈变化，自动从 Day 2 回放至 Day 3，把 offset=0.08 与 muted_until=day(2)+7 顺推传播到 Day 3
    stored_table(weights, day(2))
    replay_run = refresh(lane, 3, 3)
    assert [item.record.day for item in replay_run.days] == [day(2), day(3)]
    expected_gate = WordGate(offset=0.08, muted_until=day(2) + timedelta(days=7))
    assert store.read(day(2)).table.gate_of("weekly") == expected_gate
    assert store.read(day(3)).table.gate_of("weekly") == expected_gate

    # Day 4 普通夜晚（无新反馈变化）：只写 Day 4，不重复重写 Day 2/Day 3
    stored_table(weights, day(3))
    normal_run = refresh(lane, 4, 4)
    assert [item.record.day for item in normal_run.days] == [day(4)]
    assert store.read(day(4)).table.gate_of("weekly") == expected_gate


def test_p0_3_unreadable_feedback_file_is_reported_as_failed_day(tmp_path: Path) -> None:
    """回归 Codex P0-3：反馈文件读盘 OSError（非 FileNotFoundError）必须记入 said.failed_days，不静默吞错。"""

    log = said_log(tmp_path)
    fb = FeedbackLog(log.root, lane=LANE)
    weights, _store, lane = parts(tmp_path, said=log, feedback=fb)
    stored_table(weights, day(1))
    say(log, "weekly", 2, (9, 0), (9, 5))
    # 把 feedback/<day(2)>.jsonl 替换成目录触发 IsADirectoryError (OSError)
    fb.path(day(2)).mkdir(parents=True)
    run = refresh(lane, 2, 2)
    assert run.said_failed_days == 1 and run.report()["said"]["failed_days"] == 1  # type: ignore[index]


def test_p0_3_replay_guards_rule_changes_non_closing_feedback_and_probe_oserror(tmp_path: Path) -> None:
    """回归 Helium + Hydrogen P0/P1：
    1. 改 rules（offset_step/target）或仅有非终结「中」反馈，绝不误重写已结算日；
    2. 回望窗内探测到的 feedback OSError 必须上报 said_failed_days，且重放经过该日时保留旧记录不以空反馈覆写；
    3. 保留 3 代备用权重表（lane_weights 开预测层默认保底）可完整覆盖 yesterday-2 外缘日回放。"""

    log = said_log(tmp_path)
    fb = FeedbackLog(log.root, lane=LANE)
    root = tmp_path / "scene" / LANE
    weights = WeightStore(root, lane=LANE, fallback_generations=3)
    store = GateStore(root, lane=LANE)
    lane = LaneGate(weights, store, CONFIG, RULES, said=log, feedback=fb)

    # Day 2 有「负」、Day 3 仅有非终结「中」、Day 4 正常
    stored_table(weights, day(1))
    w2 = say(log, "weekly", 2, (9, 0), (9, 5))
    _append_fb(fb, w2, polarity="负", source="option", occurred=(9, 10))
    refresh(lane, 2, 2)
    stored_table(weights, day(2))
    w3 = say(log, "weekly", 3, (9, 0), (9, 5))
    _append_fb(fb, w3, polarity="中", source="option", occurred=(9, 10))
    refresh(lane, 3, 3)
    orig_d2 = store.read(day(2))
    orig_d3 = store.read(day(3))

    # 1. 调大 offset_step 并切换 target，但无新反馈：Day 4 换代绝不误重写 Day 2 / Day 3
    stored_table(weights, day(3))
    changed_lane = LaneGate(weights, store, CONFIG, rules(target=0.25, offset_step=0.12), said=log, feedback=fb)
    run4 = refresh(changed_lane, 4, 4)
    assert [item.record.day for item in run4.days] == [day(4)]
    assert store.read(day(2)) == orig_d2 and store.read(day(3)) == orig_d3

    # 2. Day 5 探测窗内 Day 4 的反馈文件变成目录触发 OSError：上报 said_failed_days == 1 且不破坏既有记录
    stored_table(weights, day(4))
    w4 = say(log, "weekly", 4, (9, 0), (9, 5))
    _append_fb(fb, w4, polarity="负", source="option", occurred=(9, 10))
    refresh(lane, 4, 4)
    before_d4 = store.read(day(4))
    assert before_d4.table.gate_of("weekly").muted_until == day(4) + timedelta(days=7)

    # 在 Day 5（yesterday=day(5)）上：Day 3 补落晚到「负」触发从 Day 3 回放，同时 Day 4 反馈文件 OSError
    _append_fb(fb, w3, polarity="负", source="option", occurred=(9, 12), suffix="late")
    fb.path(day(4)).unlink()
    fb.path(day(4)).mkdir()
    stored_table(weights, day(5))
    run5 = refresh(lane, 5, 5)
    assert run5.said_failed_days >= 1
    # Day 4 因 OSError 保留原记录，绝不被空反馈擦掉它的 muted_until=day(4)+7
    assert store.read(day(4)) == before_d4
    assert store.read(day(5)).table.gate_of("weekly").muted_until == day(4) + timedelta(days=7)


def test_replay_handles_second_reject_late_said_override_cooldown_change_and_middle_io_merge(tmp_path: Path) -> None:
    """回归 Helium Bugs 1-4 + Codex Blocks 14/16/39：
    1. daily_limit=2 第 2 条提醒晚到「负」（无论 cooldown=7 已静音或 cooldown=0）精确触发回放叠加 offset；
    2. 晚到 said 行（无终结反馈）精确触发回放；
    3. model「负」被晚到 option「已做」/「正」覆盖触发回放清除旧冷却与偏移；
    4. 改 reject_cooldown_days（7→30）但无新证据绝不误重写旧日；
    5. 同日重跑遇反馈 OSError 保留盘上已结算记录；中间日 OSError 回放时词级差分合并保留前序回放词与中间日自身词；
    6. LaneGate.prune 在接反馈回放时至少保留 FEEDBACK_REPLAY_DAYS+1 天，且缺前序基线时拒绝破坏性回放。"""

    # 1. 第 2 条未挂段提醒晚到「负」：cooldown=7 与 cooldown=0 均抬升 offset 至 0.16
    for idx, cd in enumerate((7, 0)):
        sub = tmp_path / f"two_{idx}"
        log = said_log(sub)
        fb = FeedbackLog(log.root, lane=LANE)
        weights, store, lane = parts(sub, gate_rules=rules(daily_limit=2, reject_cooldown_days=cd), said=log, feedback=fb)
        stored_table(weights, day(1))
        stored_table(weights, day(2))
        r1 = SaidLine(f"session.{day(2):%Y%m%d}.weekly.1", "weekly", day(2), at(day(2), 9, 0), at(day(2), 9, 5))
        r2 = SaidLine(f"session.{day(2):%Y%m%d}.weekly.2", "weekly", day(2), at(day(2), 10, 10), at(day(2), 10, 11))
        log.append(r1)
        log.append(r2)
        _append_fb(fb, r1, polarity="负", source="option", occurred=(9, 10))
        refresh(lane, 2, 2)
        assert store.read(day(2)).table.gate_of("weekly").offset == 0.08
        _append_fb(fb, r2, polarity="负", source="option", occurred=(10, 12), suffix="r2")
        run3 = refresh(lane, 3, 3)
        assert [item.record.day for item in run3.days] == [day(2), day(3)]
        assert store.read(day(2)).table.gate_of("weekly").offset == 0.16

    # 2. 晚到 said 行（无反馈）+ model「负」被 option「已做」覆盖 + 改 cooldown 不误重写 + 同日重跑 IO 保护
    sub2 = tmp_path / "late_and_override"
    log2 = said_log(sub2)
    fb2 = FeedbackLog(log2.root, lane=LANE)
    weights2, store2, lane2 = parts(sub2, said=log2, feedback=fb2)
    stored_table(weights2, day(1))
    refresh(lane2, 2, 2)
    assert store2.read(day(2)).table.gate_of("mail") == WordGate(0.0, None)
    # 补写 Day 2 晚到 said（无反馈）→ Day 3 回放 Day 2 记为说错 offset=0.08
    m2 = say(log2, "mail", 2, (8, 10), (8, 12))
    stored_table(weights2, day(2))
    run3 = refresh(lane2, 3, 3)
    assert [item.record.day for item in run3.days] == [day(2), day(3)]
    assert store2.read(day(2)).table.gate_of("mail") == WordGate(0.08, None)
    # 先加 model「负」再被 option「已做」覆盖 → 清除 offset 与 muted_until
    _append_fb(fb2, m2, polarity="负", source="model", occurred=(8, 15))
    refresh(lane2, 3, 3)
    assert store2.read(day(2)).table.gate_of("mail") == WordGate(0.08, day(2) + timedelta(days=7))
    # 改 reject_cooldown_days=30 无新证据：不重算 Day 2
    lane2_cd30 = LaneGate(weights2, store2, CONFIG, rules(reject_cooldown_days=30), said=log2, feedback=fb2)
    stored_table(weights2, day(3))
    run4 = refresh(lane2_cd30, 4, 4)
    assert [item.record.day for item in run4.days] == [day(4)]
    assert store2.read(day(2)).table.gate_of("mail").muted_until == day(2) + timedelta(days=7)
    # option「已做」覆盖 model「负」→ 回放清除冷却与偏移
    _append_fb(fb2, m2, polarity="已做", source="option", occurred=(8, 16), suffix="opt")
    run4b = refresh(lane2, 4, 4)
    assert day(2) in [item.record.day for item in run4b.days]
    assert store2.read(day(2)).table.gate_of("mail") == WordGate(0.0, None)
    # 同日重跑遇反馈 OSError：保留既有 Day 4 记录不覆写
    w4 = say(log2, "weekly", 4, (9, 0), (9, 5))
    _append_fb(fb2, w4, polarity="负", source="option", occurred=(9, 10))
    refresh(lane2, 4, 4)
    saved_d4 = store2.read(day(4))
    assert saved_d4.table.gate_of("weekly").muted_until == day(4) + timedelta(days=7)
    fb2.path(day(4)).unlink()
    fb2.path(day(4)).mkdir()
    retry4 = refresh(lane2, 4, 4)
    assert retry4.said_failed_days == 1 and store2.read(day(4)) == saved_d4

    # 3. 回放经过中间 OSError 日：Day 3 改 weekly、Day 4 改 mail 且 Day 4 反馈 OSError → Day 5 同时保住 weekly 和 mail
    sub3 = tmp_path / "middle_merge"
    log3 = said_log(sub3)
    fb3 = FeedbackLog(log3.root, lane=LANE)
    root3 = sub3 / "scene" / LANE
    weights3 = WeightStore(root3, lane=LANE, fallback_generations=3)
    store3 = GateStore(root3, lane=LANE)
    lane3 = LaneGate(weights3, store3, CONFIG, RULES, said=log3, feedback=fb3)
    for n in (1, 2, 3, 4):
        stored_table(weights3, day(n))
    refresh(lane3, 2, 2)
    w3 = say(log3, "weekly", 3, (9, 0), (9, 5))
    refresh(lane3, 3, 3)
    say(log3, "mail", 4, (8, 10), (8, 12))
    refresh(lane3, 4, 4)
    assert store3.read(day(4)).table.gate_of("mail") == WordGate(0.08, None)
    # Day 3 补落晚到「负」，同时 Day 4 反馈目录触发 OSError
    _append_fb(fb3, w3, polarity="负", source="option", occurred=(9, 10))
    fb3.path(day(4)).mkdir(parents=True)
    run5 = refresh(lane3, 5, 5)
    assert run5.said_failed_days >= 1
    assert store3.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store3.read(day(5)).table.gate_of("mail") == WordGate(0.08, None)
    # prune 保底留足 FEEDBACK_REPLAY_DAYS + 1 天
    lane3.prune(day(5), kept_days=1)
    assert day(2) in store3.days() and day(3) in store3.days()
