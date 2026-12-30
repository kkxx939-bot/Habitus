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
from habitus.runtime.generation_gate import GateRun, LaneGate, compute_table_digest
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
from habitus.scene.weights.gate_day import GateDay, GateReplayState, SettledDay, settle_day, tally
from habitus.scene.weights.gate_model import Bucket, GateRules, GateTable, Result, WordGate, starting_table
from habitus.scene.weights.gate_store import GateStore, GateStoreError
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
        previous_digest=None if previous is None else compute_table_digest(night),
    )


def plant(store: GateStore, number: int, *, line: float = 0.70, target: float = 0.2) -> GateDay:
    record_of = GateDay(store.lane, day(number), day(number - 1), None, line, (), GateTable(target, line))
    store.write(record_of)
    return record_of


def test_the_first_record_starts_from_the_starting_table(tmp_path: Path) -> None:
    weights, store, lane = parts(tmp_path)
    stored_table(weights, day(1))
    stored_table(weights, day(2))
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
    refresh(lane, 2, 2)
    stored_table(weights, day(2))
    stored_table(weights, day(6))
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
    refresh(lane, 2, 2)
    for path in sorted(weights.directory.iterdir()):
        path.unlink()
    stored_table(weights, day(4))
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
    run = refresh(lane, 3, 3)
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
    refresh(lane, 2, 2)
    real = generation_gate.settle_day

    def always(*args: Any, **kwargs: Any) -> SettledDay:
        if args[2].day == day(3):
            raise OSError("disk")
        return real(*args, **kwargs)

    monkeypatch.setattr(generation_gate, "settle_day", always)
    stored_table(weights, day(2))
    stored_table(weights, day(3))
    with pytest.raises(OSError):
        refresh(lane, 3, 3)
    stored_table(weights, day(4))
    with pytest.raises(OSError):
        refresh(lane, 4, 4)
    stored_table(weights, day(5))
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
    assert weekly.result is Result.RIGHT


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
    refresh(lane, 2, 2)
    for path in sorted(weights.directory.iterdir()):
        path.unlink()
    stored_table(weights, day(4))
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
    assert read_days == [day(3)]
    assert [item.record.day for item in run.days] == [day(3)]
    weekly = next(item for item in store.read(day(3)).segments if item.word == "weekly" and item.number == 1)
    assert (weekly.said, weekly.result) == (True, Result.RIGHT)
    table_lane = LaneWeights(WeightStore(tmp_path / "weights", lane=LANE, fallback_generations=2), CONFIG, said=log)
    trained = table_lane.refresh(history(3), ConceptSet(()), LocalCalendar(), through=day(3))
    assert trained.report() == {"reminded": 1, "said": {"unreadable": 0, "failed_days": 1}}
    assert table_lane.store.days() == (day(3),) and trained.table.words["weekly"].natural_count == 2


def test_unreadable_lines_on_days_not_settled_are_not_counted_by_the_gate(tmp_path: Path) -> None:
    log = said_log(tmp_path)
    weights, _store, lane = parts(tmp_path, said=log)
    stored_table(weights, day(2))
    say(log, "weekly", 1, (9, 0), (9, 30))
    with log.path(day(1)).open("a", encoding="utf-8") as handle:
        handle.write("{坏\n")
    run = refresh(lane, 3, 3)
    assert run.report()["said"]["unreadable"] == 0  # type: ignore[index]


def test_said_moments_land_on_segments_and_mismatches_are_counted() -> None:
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
    lane.prune(newest, 366)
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
    log = said_log(tmp_path)
    fb = FeedbackLog(log.root, lane=LANE)
    weights, store, lane = parts(tmp_path, said=log, feedback=fb)
    stored_table(weights, day(1))

    w2 = say(log, "weekly", 2, (9, 0), (9, 5))
    _append_fb(fb, w2, polarity="负", source="option", occurred=(9, 10))
    m3 = say(log, "mail", 3, (8, 10), (8, 12))
    w3 = say(log, "weekly", 3, (9, 0), (9, 5))
    _append_fb(fb, m3, polarity="已做", source="option", occurred=(8, 15))
    _append_fb(fb, w3, polarity="已做", source="option", occurred=(9, 10))
    w4 = say(log, "weekly", 4, (9, 0), (9, 5))
    _append_fb(fb, w4, polarity="正", source="model", occurred=(9, 6))
    _append_fb(fb, w4, polarity="负", source="option", occurred=(9, 8))
    w5 = say(log, "weekly", 5, (9, 0), (9, 5))
    _append_fb(fb, w5, polarity="负", source="option", occurred=(10, 15))
    w6 = say(log, "weekly", 6, (9, 0), (10, 5))
    _append_fb(fb, w6, polarity="负", source="option", occurred=(10, 10))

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
            assert rec.table.gate_of("weekly") == WordGate(offset=0.16, muted_until=day(4) + timedelta(days=7))
        elif n == 6:
            w = by_key[("weekly", 1)]
            assert (w.result, w.counted, w.said_after_start) == (Result.UNCOUNTED, False, True)
            assert run.report()["said"]["after_start"] == 1  # type: ignore[index]


def test_p0_3_late_arriving_feedback_replays_settled_day_and_propagates_cooldown(tmp_path: Path) -> None:
    log = said_log(tmp_path)
    fb = FeedbackLog(log.root, lane=LANE)
    weights, store, lane = parts(tmp_path, said=log, feedback=fb)
    stored_table(weights, day(1))
    w2 = say(log, "weekly", 2, (9, 0), (9, 5))

    first_run = refresh(lane, 2, 2)
    assert [item.record.day for item in first_run.days] == [day(2)]
    assert store.read(day(2)).table.gate_of("weekly") == WordGate(0.0, None)

    _append_fb(fb, w2, polarity="负", source="option", occurred=(9, 10))

    stored_table(weights, day(2))
    replay_run = refresh(lane, 3, 3)
    assert [item.record.day for item in replay_run.days] == [day(2), day(3)]
    expected_gate = WordGate(offset=0.08, muted_until=day(2) + timedelta(days=7))
    assert store.read(day(2)).table.gate_of("weekly") == expected_gate
    assert store.read(day(3)).table.gate_of("weekly") == expected_gate

    stored_table(weights, day(3))
    normal_run = refresh(lane, 4, 4)
    assert [item.record.day for item in normal_run.days] == [day(4)]
    assert store.read(day(4)).table.gate_of("weekly") == expected_gate


def test_p0_3_unreadable_feedback_file_is_reported_as_failed_day(tmp_path: Path) -> None:
    log = said_log(tmp_path)
    fb = FeedbackLog(log.root, lane=LANE)
    weights, _store, lane = parts(tmp_path, said=log, feedback=fb)
    stored_table(weights, day(1))
    say(log, "weekly", 2, (9, 0), (9, 5))
    fb.path(day(2)).mkdir(parents=True)
    run = refresh(lane, 2, 2)
    assert run.said_failed_days == 1 and run.report()["said"]["failed_days"] == 1  # type: ignore[index]


def test_p0_3_replay_guards_rule_changes_non_closing_feedback_and_probe_oserror(tmp_path: Path) -> None:
    log = said_log(tmp_path)
    fb = FeedbackLog(log.root, lane=LANE)
    root = tmp_path / "scene" / LANE
    weights = WeightStore(root, lane=LANE, fallback_generations=3)
    store = GateStore(root, lane=LANE)
    lane = LaneGate(weights, store, CONFIG, RULES, said=log, feedback=fb)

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

    stored_table(weights, day(3))
    changed_lane = LaneGate(weights, store, CONFIG, rules(target=0.25, offset_step=0.12), said=log, feedback=fb)
    run4 = refresh(changed_lane, 4, 4)
    assert [item.record.day for item in run4.days] == [day(4)]
    assert store.read(day(2)) == orig_d2 and store.read(day(3)) == orig_d3

    stored_table(weights, day(4))
    w4 = say(log, "weekly", 4, (9, 0), (9, 5))
    _append_fb(fb, w4, polarity="负", source="option", occurred=(9, 10))
    refresh(lane, 4, 4)
    before_d4 = store.read(day(4))
    assert before_d4.table.gate_of("weekly").muted_until == day(4) + timedelta(days=7)

    _append_fb(fb, w3, polarity="负", source="option", occurred=(9, 12), suffix="late")
    fb.path(day(4)).unlink()
    fb.path(day(4)).mkdir()
    stored_table(weights, day(5))
    run5 = refresh(lane, 5, 5)
    assert run5.said_failed_days >= 1
    assert store.read(day(4)) == before_d4
    assert store.read(day(5)).table.gate_of("weekly").muted_until == day(4) + timedelta(days=7)


def test_replay_handles_second_reject_late_said_override_cooldown_change_and_middle_io_merge(tmp_path: Path) -> None:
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

    sub2 = tmp_path / "late_and_override"
    log2 = said_log(sub2)
    fb2 = FeedbackLog(log2.root, lane=LANE)
    weights2, store2, lane2 = parts(sub2, said=log2, feedback=fb2)
    stored_table(weights2, day(1))
    refresh(lane2, 2, 2)
    assert store2.read(day(2)).table.gate_of("mail") == WordGate(0.0, None)
    m2 = say(log2, "mail", 2, (8, 10), (8, 12))
    stored_table(weights2, day(2))
    run3 = refresh(lane2, 3, 3)
    assert [item.record.day for item in run3.days] == [day(2), day(3)]
    assert store2.read(day(2)).table.gate_of("mail") == WordGate(0.08, None)
    _append_fb(fb2, m2, polarity="负", source="model", occurred=(8, 15))
    refresh(lane2, 3, 3)
    assert store2.read(day(2)).table.gate_of("mail") == WordGate(0.08, day(2) + timedelta(days=7))
    lane2_cd30 = LaneGate(weights2, store2, CONFIG, rules(reject_cooldown_days=30), said=log2, feedback=fb2)
    stored_table(weights2, day(3))
    run4 = refresh(lane2_cd30, 4, 4)
    assert [item.record.day for item in run4.days] == [day(4)]
    assert store2.read(day(2)).table.gate_of("mail").muted_until == day(2) + timedelta(days=7)
    _append_fb(fb2, m2, polarity="已做", source="option", occurred=(8, 16), suffix="opt")
    run4b = refresh(lane2, 4, 4)
    assert day(2) in [item.record.day for item in run4b.days]
    assert store2.read(day(2)).table.gate_of("mail") == WordGate(0.0, None)
    w4 = say(log2, "weekly", 4, (9, 0), (9, 5))
    _append_fb(fb2, w4, polarity="负", source="option", occurred=(9, 10))
    refresh(lane2, 4, 4)
    saved_d4 = store2.read(day(4))
    assert saved_d4.table.gate_of("weekly").muted_until == day(4) + timedelta(days=7)
    fb2.path(day(4)).unlink()
    fb2.path(day(4)).mkdir()
    retry4 = refresh(lane2, 4, 4)
    assert retry4.said_failed_days == 1 and store2.read(day(4)) == saved_d4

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
    _append_fb(fb3, w3, polarity="负", source="option", occurred=(9, 10))
    fb3.path(day(4)).mkdir(parents=True)
    run5 = refresh(lane3, 5, 5)
    assert run5.said_failed_days >= 1
    assert store3.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store3.read(day(5)).table.gate_of("mail") == WordGate(0.08, None)
    lane3.prune(day(5), kept_days=1)
    assert day(2) in store3.days() and day(3) in store3.days()


def test_interrupted_replay_write_recovers_broken_chain_and_preserves_cooldown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """补证回放写完 D2 后在写 D3 时中途报错中断：下次换代（即使跨越多天离窗）必须通过 previous_digest 检出断链并补齐 D3+ 冷却。"""

    log = said_log(tmp_path)
    fb = FeedbackLog(log.root, lane=LANE)
    root = tmp_path / "scene" / LANE
    weights = WeightStore(root, lane=LANE, fallback_generations=8)
    store = GateStore(root, lane=LANE)
    lane = LaneGate(weights, store, CONFIG, RULES, said=log, feedback=fb)

    for n in range(1, 9):
        stored_table(weights, day(n))
    w2 = say(log, "weekly", 2, (9, 0), (9, 5))
    refresh(lane, 2, 2)
    refresh(lane, 3, 3)
    assert store.read(day(2)).table.gate_of("weekly") == WordGate(0.0, None)
    assert store.read(day(3)).table.gate_of("weekly") == WordGate(0.0, None)

    # 迟到收到 D2 显式拒绝；模拟回放写完 D2 后写 D3 抛出 OSError
    _append_fb(fb, w2, polarity="负", source="option", occurred=(9, 10))
    expected_until = day(2) + timedelta(days=7)
    real_write = store.write

    def fail_on_day3(record):
        if record.day == day(3):
            raise OSError("simulated disk interruption on day 3")
        return real_write(record)

    monkeypatch.setattr(store, "write", fail_on_day3)
    with pytest.raises(OSError, match="simulated disk interruption"):
        refresh(lane, 4, 4)

    # 中断后盘上状态：D2 已带新指纹和冷却，D3 仍是旧状态且无冷却
    assert store.read(day(2)).table.gate_of("weekly") == WordGate(0.08, expected_until)
    assert store.read(day(3)).table.gate_of("weekly") == WordGate(0.0, None)

    # 恢复写盘后再次换代：自动检出 D3 断链并重算 D3、D4，冷却不丢失
    monkeypatch.setattr(store, "write", real_write)
    run4 = refresh(lane, 4, 4)
    assert [item.record.day for item in run4.days] == [day(3), day(4)]
    assert store.read(day(3)).table.gate_of("weekly") == WordGate(0.08, expected_until)
    assert store.read(day(4)).table.gate_of("weekly") == WordGate(0.08, expected_until)

    # 再测中断后隔多天（超过 FEEDBACK_REPLAY_DAYS=2）才恢复：同样能凭 tail 断链检测自愈
    sub = tmp_path / "offline_gap"
    log2 = said_log(sub)
    fb2 = FeedbackLog(log2.root, lane=LANE)
    root2 = sub / "scene" / LANE
    weights2 = WeightStore(root2, lane=LANE, fallback_generations=10)
    store2 = GateStore(root2, lane=LANE)
    lane2 = LaneGate(weights2, store2, CONFIG, RULES, said=log2, feedback=fb2)
    for n in range(1, 10):
        stored_table(weights2, day(n))
    w2b = say(log2, "weekly", 2, (9, 0), (9, 5))
    refresh(lane2, 2, 2)
    refresh(lane2, 3, 3)
    _append_fb(fb2, w2b, polarity="负", source="option", occurred=(9, 10))
    real_write2 = store2.write

    def fail_on_day3_b(record):
        if record.day == day(3):
            raise OSError("simulated crash on day 3")
        return real_write2(record)

    monkeypatch.setattr(store2, "write", fail_on_day3_b)
    with pytest.raises(OSError, match="simulated crash"):
        refresh(lane2, 4, 4)

    # 离线直到 day(8) 才换代（此时 day(3) 已在 yesterday - 2 之外）
    monkeypatch.setattr(store2, "write", real_write2)
    run8 = refresh(lane2, 8, 8)
    assert [item.record.day for item in run8.days] == [day(3), day(4), day(5), day(6), day(7), day(8)]
    assert store2.read(day(3)).table.gate_of("weekly") == WordGate(0.08, expected_until)
    assert store2.read(day(8)).table.gate_of("weekly") == WordGate(0.08, expected_until)


def test_middle_io_failure_does_not_clobber_merged_day_and_self_heals_on_recovery(tmp_path: Path) -> None:
    """中间日 D4 读盘持续失败时次日 D6 不得用旧 D4 覆写已合并的 D5；待 D4 恢复可读后自动补齐 D4→D5→D7。"""

    log = said_log(tmp_path)
    fb = FeedbackLog(log.root, lane=LANE)
    root = tmp_path / "scene" / LANE
    weights = WeightStore(root, lane=LANE, fallback_generations=8)
    store = GateStore(root, lane=LANE)
    lane = LaneGate(weights, store, CONFIG, RULES, said=log, feedback=fb)

    for n in range(1, 8):
        stored_table(weights, day(n))
    refresh(lane, 2, 2)
    w3 = say(log, "weekly", 3, (9, 0), (9, 5))
    refresh(lane, 3, 3)
    say(log, "mail", 4, (8, 10), (8, 12))
    refresh(lane, 4, 4)
    _append_fb(fb, w3, polarity="负", source="option", occurred=(9, 10))
    expected_until = day(3) + timedelta(days=7)

    # D4 反馈路径损坏，D5 走合并保留 D3 冷却与 D4 自身偏移
    fb.path(day(4)).mkdir(parents=True)
    run5 = refresh(lane, 5, 5)
    assert run5.said_failed_days >= 1
    assert store.read(day(5)).table.gate_of("weekly") == WordGate(0.08, expected_until)
    assert store.read(day(5)).table.gate_of("mail") == WordGate(0.08, None)

    # D6 时 D4 依然损坏：D5 不得被旧 D4 覆盖而丢冷却
    run6 = refresh(lane, 6, 6)
    assert [item.record.day for item in run6.days] == [day(6)]
    assert store.read(day(5)).table.gate_of("weekly") == WordGate(0.08, expected_until)
    assert store.read(day(6)).table.gate_of("weekly") == WordGate(0.08, expected_until)
    assert store.read(day(6)).table.gate_of("mail") == WordGate(0.08, None)

    # D7 时 D4 恢复可读：自动从检查点重算 D4 并清理 D5 跨接输入元数据（D6 走快路径不重复写盘）并结算 D7，随后清除检查点
    fb.path(day(4)).rmdir()
    run7 = refresh(lane, 7, 7)
    assert [item.record.day for item in run7.days] == [day(4), day(5), day(7)]
    assert store.read(day(4)).table.gate_of("weekly") == WordGate(0.08, expected_until)
    assert store.read(day(4)).table.gate_of("mail") == WordGate(0.08, None)
    assert store.read(day(5)).carried_input is None
    assert store.read(day(7)).table.gate_of("weekly") == WordGate(0.08, expected_until)
    assert store.read_replay() is None


def test_late_evidence_persistent_io_out_of_window_and_unreplayable_stale_tail_all_preserve_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """覆盖三类高危断链场景：
    1) 中间日 D4 持续读盘失败时，D5 又补到迟到证据：必须回溯到 D4 走保守合并后再重算 D5，不丢 D3 冷却；
    2) D4 读盘持续失败跨越回望窗（直到 D8）：D5 不得被旧 D4 覆盖而提前丢冷却；
    3) 回放中断留下过期尾日 D4 且 D4 原权重表丢失无法重算：D5 仍通过保守合并保留 D3 冷却与 D4 自身偏移。
    """

    # 场景 1 + 2：D4 持续读盘失败 + D5 迟到证据 + 持续到 D8
    sub1 = tmp_path / "late_and_persistent"
    log1 = said_log(sub1)
    fb1 = FeedbackLog(log1.root, lane=LANE)
    root1 = sub1 / "scene" / LANE
    weights1 = WeightStore(root1, lane=LANE, fallback_generations=10)
    store1 = GateStore(root1, lane=LANE)
    lane1 = LaneGate(weights1, store1, CONFIG, RULES, said=log1, feedback=fb1)
    for n in range(1, 10):
        stored_table(weights1, day(n))
    refresh(lane1, 2, 2)
    w3 = say(log1, "weekly", 3, (9, 0), (9, 5))
    refresh(lane1, 3, 3)
    say(log1, "mail", 4, (8, 10), (8, 12))
    refresh(lane1, 4, 4)
    _append_fb(fb1, w3, polarity="负", source="option", occurred=(9, 10))
    expected_until = day(3) + timedelta(days=7)
    fb1.path(day(4)).mkdir(parents=True)
    refresh(lane1, 5, 5)
    assert store1.read(day(5)).table.gate_of("weekly") == WordGate(0.08, expected_until)

    # D4 仍然损坏，同时 D5 补到迟到 mail 提醒
    say(log1, "mail", 5, (8, 10), (8, 12))
    refresh(lane1, 6, 6)
    assert store1.read(day(5)).table.gate_of("weekly") == WordGate(0.08, expected_until)
    assert store1.read(day(5)).table.gate_of("mail") == WordGate(0.16, None)
    assert store1.read(day(6)).table.gate_of("weekly") == WordGate(0.08, expected_until)

    # D4 一直持续损坏到 D8（远超 FEEDBACK_REPLAY_DAYS=2）：D5 不可被旧 D4 覆盖，D8 冷却不提前消失
    refresh(lane1, 7, 7)
    refresh(lane1, 8, 8)
    assert store1.read(day(5)).table.gate_of("weekly") == WordGate(0.08, expected_until)
    assert store1.read(day(8)).table.gate_of("weekly") == WordGate(0.08, expected_until)

    # 场景 3：回放写完 D3 后在写 D4 时中断，且 D4 所用权重表（day(3)）丢失导致 D4 不可重算
    sub2 = tmp_path / "unreplayable_stale_tail"
    log2 = said_log(sub2)
    fb2 = FeedbackLog(log2.root, lane=LANE)
    root2 = sub2 / "scene" / LANE
    weights2 = WeightStore(root2, lane=LANE, fallback_generations=8)
    store2 = GateStore(root2, lane=LANE)
    lane2 = LaneGate(weights2, store2, CONFIG, RULES, said=log2, feedback=fb2)
    for n in range(1, 7):
        stored_table(weights2, day(n))
    refresh(lane2, 2, 2)
    w3b = say(log2, "weekly", 3, (9, 0), (9, 5))
    refresh(lane2, 3, 3)
    say(log2, "mail", 4, (8, 10), (8, 12))
    refresh(lane2, 4, 4)
    _append_fb(fb2, w3b, polarity="负", source="option", occurred=(9, 10))
    real_write = store2.write

    def fail_on_day4(record):
        if record.day == day(4):
            raise OSError("crash before writing day 4")
        return real_write(record)

    monkeypatch.setattr(store2, "write", fail_on_day4)
    with pytest.raises(OSError, match="crash before writing day 4"):
        refresh(lane2, 5, 5)
    monkeypatch.setattr(store2, "write", real_write)

    # 移除 D4 结算时所用的权重快照，使 _can_replay(D4) 为 False
    weights2.path(day(3)).unlink()
    run5 = refresh(lane2, 5, 5)
    assert [item.record.day for item in run5.days] == [day(5)]
    assert store2.read(day(5)).table.gate_of("weekly") == WordGate(0.08, expected_until)
    assert store2.read(day(5)).table.gate_of("mail") == WordGate(0.08, None)
    # 次日 D6 也不重复改写 D5 且继续保持冷却
    run6 = refresh(lane2, 6, 6)
    assert [item.record.day for item in run6.days] == [day(6)]
    assert store2.read(day(6)).table.gate_of("weekly") == WordGate(0.08, expected_until)


def test_replay_checkpoint_survives_legacy_v2_pruning_missing_base_and_long_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """覆盖持久化回放检查点解决的 5 类复合极端故障：
    1) 旧版无 previous_digest 的 v2 文件 + D4 读盘失败（legacy_io）；
    2) 旧版无 previous_digest 的 v2 文件 + D4 写盘中断（legacy_crash）；
    3) D3 文件暂时缺失（missing_D3）；
    4) kept_days=1 正常夜间裁剪删掉 D3 后，D8 仍保住冷却（prune）；
    5) D4 自身也有迟到拒绝且持续不可读直到 D9 才恢复，D9 仍找回并补齐 D4 拒绝冷却（recover9）。
    """

    import json

    def _strip_previous_digest(store: GateStore, target: date) -> None:
        path = store.path(target)
        body = json.loads(path.read_text(encoding="utf-8"))
        body.pop("previous_digest", None)
        path.write_text(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")), encoding="utf-8")

    # 1) legacy_io & 2) legacy_crash
    for mode in ("legacy_io", "legacy_crash"):
        sub = tmp_path / mode
        log = said_log(sub)
        fb = FeedbackLog(log.root, lane=LANE)
        root = sub / "scene" / LANE
        weights = WeightStore(root, lane=LANE, fallback_generations=8)
        store = GateStore(root, lane=LANE)
        lane = LaneGate(weights, store, CONFIG, RULES, said=log, feedback=fb)
        for n in range(1, 7):
            stored_table(weights, day(n))
        refresh(lane, 2, 2)
        w3 = say(log, "weekly", 3, (9, 0), (9, 5))
        refresh(lane, 3, 3)
        say(log, "mail", 4, (8, 10), (8, 12))
        refresh(lane, 4, 4)
        for n in (2, 3, 4):
            _strip_previous_digest(store, day(n))
        _append_fb(fb, w3, polarity="负", source="option", occurred=(9, 10))
        expected_until = day(3) + timedelta(days=7)
        if mode == "legacy_io":
            fb.path(day(4)).mkdir(parents=True)
            refresh(lane, 5, 5)
            refresh(lane, 6, 6)
            assert store.read(day(5)).table.gate_of("weekly") == WordGate(0.08, expected_until)
            assert store.read(day(6)).table.gate_of("weekly") == WordGate(0.08, expected_until)
        else:
            real_write = store.write

            def fail_d4(record, _real=real_write):
                if record.day == day(4):
                    raise OSError("crash on legacy d4")
                return _real(record)

            monkeypatch.setattr(store, "write", fail_d4)
            with pytest.raises(OSError, match="crash on legacy d4"):
                refresh(lane, 5, 5)
            monkeypatch.setattr(store, "write", real_write)
            run5 = refresh(lane, 5, 5)
            assert [item.record.day for item in run5.days] == [day(4), day(5)]
            assert store.read(day(4)).table.gate_of("weekly") == WordGate(0.08, expected_until)
            assert store.read(day(5)).table.gate_of("weekly") == WordGate(0.08, expected_until)
            assert store.read_replay() is None

    # 3) missing_D3 + 4) prune (kept_days=1，按真实逐晚换代节奏写权重表与裁剪)
    sub_p = tmp_path / "prune_and_missing"
    log_p = said_log(sub_p)
    fb_p = FeedbackLog(log_p.root, lane=LANE)
    root_p = sub_p / "scene" / LANE
    weights_p = WeightStore(root_p, lane=LANE, fallback_generations=4)
    store_p = GateStore(root_p, lane=LANE)
    lane_p = LaneGate(weights_p, store_p, CONFIG, RULES, said=log_p, feedback=fb_p)
    stored_table(weights_p, day(1))
    refresh(lane_p, 2, 2)
    stored_table(weights_p, day(2))
    w3p = say(log_p, "weekly", 3, (9, 0), (9, 5))
    refresh(lane_p, 3, 3)
    stored_table(weights_p, day(3))
    say(log_p, "mail", 4, (8, 10), (8, 12))
    refresh(lane_p, 4, 4)
    _append_fb(fb_p, w3p, polarity="负", source="option", occurred=(9, 10))
    expected_until_p = day(3) + timedelta(days=7)
    fb_p.path(day(4)).mkdir(parents=True)
    for n in (5, 6, 7, 8):
        stored_table(weights_p, day(n - 1))
        if n == 6 and store_p.path(day(3)).exists():
            store_p.path(day(3)).unlink()
        refresh(lane_p, n, n)
        lane_p.prune(day(n), kept_days=1)
    assert day(3) not in store_p.days()
    assert day(4) in store_p.days()
    assert store_p.read(day(8)).table.gate_of("weekly") == WordGate(0.08, expected_until_p)
    assert store_p.read(day(8)).table.gate_of("mail") == WordGate(0.08, None)

    # 5) recover9：D4 自身迟到拒绝，持续不可读到 D8，D9 恢复后仍补齐 D4→D9 并清除检查点
    sub_r = tmp_path / "recover9"
    log_r = said_log(sub_r)
    fb_r = FeedbackLog(log_r.root, lane=LANE)
    root_r = sub_r / "scene" / LANE
    weights_r = WeightStore(root_r, lane=LANE, fallback_generations=10)
    store_r = GateStore(root_r, lane=LANE)
    lane_r = LaneGate(weights_r, store_r, CONFIG, RULES, said=log_r, feedback=fb_r)
    for n in range(1, 10):
        stored_table(weights_r, day(n))
    refresh(lane_r, 2, 2)
    w3r = say(log_r, "weekly", 3, (9, 0), (9, 5))
    refresh(lane_r, 3, 3)
    m4r = say(log_r, "mail", 4, (8, 10), (8, 12))
    refresh(lane_r, 4, 4)
    _append_fb(fb_r, w3r, polarity="负", source="option", occurred=(9, 10))
    fb_r.path(day(4)).mkdir(parents=True)
    for n in (5, 6, 7, 8):
        refresh(lane_r, n, n)
    fb_r.path(day(4)).rmdir()
    _append_fb(fb_r, m4r, polarity="负", source="option", occurred=(8, 15))
    run9 = refresh(lane_r, 9, 9)
    assert [item.record.day for item in run9.days] == [day(4), day(5), day(6), day(7), day(8), day(9)]
    assert store_r.read(day(9)).table.gate_of("mail") == WordGate(0.08, day(4) + timedelta(days=7))
    assert store_r.read_replay() is None


def test_runtime_weight_hold_corrupt_checkpoint_mid_write_crash_probe_only_and_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """覆盖 6 类高危组合：
    1) P1-1: 默认 runtime fallback_generations=3 下，LaneWeights.refresh 与 GateStore 检查点联动保住 D3 权重直到 D9 恢复；
    2) P1-2: .replay.json 被外部损坏时记失败且绝不触发兜底回放覆盖已合并的 D5–D8 冷却；
    3) P1-3: 旧版 v2 在写完 D3 后、推进 write_replay(D4) 前崩溃，重启仍靠 old_from_table 正确合并 D4 并保住冷却；
    4) P1-4: 仅探测阶段读盘失败（D4/D5 同时坏）自动立检查点，D7/D8 分步恢复后两条拒绝冷却全找回；
    5) P2-1: D4 权重表永久缺失时合并进 D5 后清除检查点，D15/D25 不再无限滞留旧文件；
    6) P2-2: 存在未来检查点 D4 时倒退刷新 D3 并新增拒绝，检查点基线同步更新，D6 保留新冷却。
    """

    import json

    # 1) P1-1: LaneWeights (fallback=3) + LaneGate 逐晚协同直到 D9 恢复
    sub1 = tmp_path / "p1_1_runtime_fallback"
    log1 = said_log(sub1)
    fb1 = FeedbackLog(log1.root, lane=LANE)
    root1 = sub1 / "scene" / LANE
    weights1 = WeightStore(root1, lane=LANE, fallback_generations=3)
    store1 = GateStore(root1, lane=LANE)
    lw1 = LaneWeights(weights1, CONFIG, said=log1, feedback=fb1, gate=store1)
    lane1 = LaneGate(weights1, store1, CONFIG, RULES, said=log1, feedback=fb1)
    for n in (2, 3, 4):
        lw1.refresh(history(n - 1, LANE), ConceptSet(()), LocalCalendar(), through=day(n - 1))
        if n == 3:
            w3 = say(log1, "weekly", 3, (9, 0), (9, 5))
        if n == 4:
            m4 = say(log1, "mail", 4, (8, 10), (8, 12))
        refresh(lane1, n, n)
    _append_fb(fb1, w3, polarity="负", source="option", occurred=(9, 10))
    fb1.path(day(4)).mkdir(parents=True)
    for n in (5, 6, 7, 8):
        lw1.refresh(history(n - 1, LANE), ConceptSet(()), LocalCalendar(), through=day(n - 1))
        refresh(lane1, n, n)
        lane1.prune(day(n), kept_days=1)
    assert day(3) in weights1.days()
    fb1.path(day(4)).rmdir()
    _append_fb(fb1, m4, polarity="负", source="option", occurred=(8, 15))
    lw1.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    run9 = refresh(lane1, 9, 9)
    assert day(4) in [item.record.day for item in run9.days]
    assert store1.read(day(9)).table.gate_of("mail") == WordGate(0.08, day(4) + timedelta(days=7))
    assert store1.read_replay() is None

    # 2) P1-2: .replay.json 损坏不覆盖已合并的 D5–D8 冷却
    sub2 = tmp_path / "p1_2_corrupt_checkpoint"
    log2 = said_log(sub2)
    fb2 = FeedbackLog(log2.root, lane=LANE)
    root2 = sub2 / "scene" / LANE
    weights2 = WeightStore(root2, lane=LANE, fallback_generations=10)
    store2 = GateStore(root2, lane=LANE)
    lane2 = LaneGate(weights2, store2, CONFIG, RULES, said=log2, feedback=fb2)
    for n in (2, 3, 4):
        stored_table(weights2, day(n - 1))
        if n == 3:
            w3_2 = say(log2, "weekly", 3, (9, 0), (9, 5))
        if n == 4:
            say(log2, "mail", 4, (8, 10), (8, 12))
        refresh(lane2, n, n)
    _append_fb(fb2, w3_2, polarity="负", source="option", occurred=(9, 10))
    fb2.path(day(4)).mkdir(parents=True)
    for n in (5, 6, 7):
        stored_table(weights2, day(n - 1))
        refresh(lane2, n, n)
        lane2.prune(day(n), kept_days=1)
    store2.replay_path().write_text("{corrupt", encoding="utf-8")
    stored_table(weights2, day(7))
    run8 = refresh(lane2, 8, 8)
    assert [item.record.day for item in run8.days] == [day(8)]
    assert run8.said_failed_days >= 1
    assert store2.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))

    # 3) P1-3: 旧版 v2 写完 D3 后、推进 write_replay(D4) 时崩溃
    sub3 = tmp_path / "p1_3_crash_before_advance"
    log3 = said_log(sub3)
    fb3 = FeedbackLog(log3.root, lane=LANE)
    root3 = sub3 / "scene" / LANE
    weights3 = WeightStore(root3, lane=LANE, fallback_generations=8)
    store3 = GateStore(root3, lane=LANE)
    lane3 = LaneGate(weights3, store3, CONFIG, RULES, said=log3, feedback=fb3)
    for n in range(1, 7):
        stored_table(weights3, day(n))
    refresh(lane3, 2, 2)
    w3_3 = say(log3, "weekly", 3, (9, 0), (9, 5))
    refresh(lane3, 3, 3)
    say(log3, "mail", 4, (8, 10), (8, 12))
    refresh(lane3, 4, 4)
    for n in (2, 3, 4):
        p = store3.path(day(n))
        body = json.loads(p.read_text(encoding="utf-8"))
        body.pop("previous_digest", None)
        p.write_text(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    _append_fb(fb3, w3_3, polarity="负", source="option", occurred=(9, 10))
    fb3.path(day(4)).mkdir(parents=True)
    real_write_replay = store3.write_replay

    def fail_advance_d4(state):
        if state.from_day == day(4):
            raise OSError("crash advancing checkpoint to d4")
        return real_write_replay(state)

    monkeypatch.setattr(store3, "write_replay", fail_advance_d4)
    with pytest.raises(OSError, match="crash advancing checkpoint"):
        refresh(lane3, 5, 5)
    monkeypatch.setattr(store3, "write_replay", real_write_replay)
    refresh(lane3, 5, 5)
    refresh(lane3, 6, 6)
    assert store3.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store3.read(day(6)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))

    # 4) P1-4: 仅探测阶段遇读盘失败（D4 & D5 同坏，D7 恢复 D4、D8 恢复 D5）
    sub4 = tmp_path / "p1_4_probe_only"
    log4 = said_log(sub4)
    fb4 = FeedbackLog(log4.root, lane=LANE)
    root4 = sub4 / "scene" / LANE
    weights4 = WeightStore(root4, lane=LANE, fallback_generations=10)
    store4 = GateStore(root4, lane=LANE)
    lane4 = LaneGate(weights4, store4, CONFIG, RULES, said=log4, feedback=fb4)
    for n in range(1, 9):
        stored_table(weights4, day(n))
    refresh(lane4, 2, 2)
    refresh(lane4, 3, 3)
    w4 = say(log4, "weekly", 4, (9, 0), (9, 5))
    refresh(lane4, 4, 4)
    m5 = say(log4, "mail", 5, (8, 10), (8, 12))
    refresh(lane4, 5, 5)
    fb4.path(day(4)).mkdir(parents=True)
    fb4.path(day(5)).mkdir(parents=True)
    run6 = refresh(lane4, 6, 6)
    assert run6.said_failed_days == 2
    assert store4.read_replay() is not None and store4.read_replay().from_day == day(4)  # type: ignore[union-attr]
    fb4.path(day(4)).rmdir()
    _append_fb(fb4, w4, polarity="负", source="option", occurred=(9, 10))
    refresh(lane4, 7, 7)
    assert store4.read(day(7)).table.gate_of("weekly") == WordGate(0.08, day(4) + timedelta(days=7))
    fb4.path(day(5)).rmdir()
    _append_fb(fb4, m5, polarity="负", source="option", occurred=(8, 15))
    refresh(lane4, 8, 8)
    assert store4.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(4) + timedelta(days=7))
    assert store4.read(day(8)).table.gate_of("mail") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store4.read_replay() is None

    # 5) P2-1: D4 权重表永久缺失，合并进 D5 后自动清检查点，D15 不滞留旧文件
    sub5 = tmp_path / "p2_1_no_retention_leak"
    log5 = said_log(sub5)
    fb5 = FeedbackLog(log5.root, lane=LANE)
    root5 = sub5 / "scene" / LANE
    weights5 = WeightStore(root5, lane=LANE, fallback_generations=4)
    store5 = GateStore(root5, lane=LANE)
    lane5 = LaneGate(weights5, store5, CONFIG, RULES, said=log5, feedback=fb5)
    for n in (2, 3, 4):
        stored_table(weights5, day(n - 1))
        if n == 3:
            w3_5 = say(log5, "weekly", 3, (9, 0), (9, 5))
        if n == 4:
            say(log5, "mail", 4, (8, 10), (8, 12))
        refresh(lane5, n, n)
    _append_fb(fb5, w3_5, polarity="负", source="option", occurred=(9, 10))
    weights5.path(day(3)).unlink()
    stored_table(weights5, day(4))
    refresh(lane5, 5, 5)
    assert store5.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store5.read_replay() is None
    for n in range(6, 16):
        stored_table(weights5, day(n - 1))
        refresh(lane5, n, n)
        if n <= 9:
            assert store5.read(day(n)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
        lane5.prune(day(n), kept_days=1)
    assert len(store5.days()) <= 4

    # 6) P2-2: 存在未来检查点 D4 时倒退刷新 D3 更新 D3 拒绝，检查点基线同步更新
    sub6 = tmp_path / "p2_2_backward_refresh"
    log6 = said_log(sub6)
    fb6 = FeedbackLog(log6.root, lane=LANE)
    root6 = sub6 / "scene" / LANE
    weights6 = WeightStore(root6, lane=LANE, fallback_generations=10)
    store6 = GateStore(root6, lane=LANE)
    lane6 = LaneGate(weights6, store6, CONFIG, RULES, said=log6, feedback=fb6)
    for n in range(1, 8):
        stored_table(weights6, day(n))
    refresh(lane6, 2, 2)
    w3_6 = say(log6, "weekly", 3, (9, 0), (9, 5))
    m3_6 = say(log6, "mail", 3, (8, 10), (8, 12))
    refresh(lane6, 3, 3)
    refresh(lane6, 4, 4)
    _append_fb(fb6, w3_6, polarity="负", source="option", occurred=(9, 10))
    fb6.path(day(4)).mkdir(parents=True)
    refresh(lane6, 5, 5)
    _append_fb(fb6, m3_6, polarity="负", source="option", occurred=(8, 15))
    refresh(lane6, 3, 3)
    fb6.path(day(4)).rmdir()
    refresh(lane6, 6, 6)
    assert store6.read(day(6)).table.gate_of("mail") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store6.read(day(6)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))

    # 7) 检查点损坏 + D5 迟到证据叠加：不丢失 D3 合并进 D5 的 weekly 冷却
    sub7 = tmp_path / "corrupt_checkpoint_plus_late_evidence"
    log7 = said_log(sub7)
    fb7 = FeedbackLog(log7.root, lane=LANE)
    root7 = sub7 / "scene" / LANE
    weights7 = WeightStore(root7, lane=LANE, fallback_generations=10)
    store7 = GateStore(root7, lane=LANE)
    lane7 = LaneGate(weights7, store7, CONFIG, RULES, said=log7, feedback=fb7)
    for n in range(1, 8):
        stored_table(weights7, day(n))
    refresh(lane7, 2, 2)
    w3_7 = say(log7, "weekly", 3, (9, 0), (9, 5))
    refresh(lane7, 3, 3)
    say(log7, "mail", 4, (8, 10), (8, 12))
    refresh(lane7, 4, 4)
    _append_fb(fb7, w3_7, polarity="负", source="option", occurred=(9, 10))
    fb7.path(day(4)).mkdir(parents=True)
    refresh(lane7, 5, 5)
    store7.replay_path().write_text("{corrupt", encoding="utf-8")
    say(log7, "mail", 5, (8, 10), (8, 12))
    refresh(lane7, 6, 6)
    assert store7.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store7.read(day(6)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store7.read(day(6)).table.gate_of("mail") == WordGate(0.16, None)

    # 8) 探测失败后当天写盘中断：检查点先于写盘落盘，D7 恢复仍能找回 D4 拒绝冷却
    sub8 = tmp_path / "probe_fail_then_write_crash"
    log8 = said_log(sub8)
    fb8 = FeedbackLog(log8.root, lane=LANE)
    root8 = sub8 / "scene" / LANE
    weights8 = WeightStore(root8, lane=LANE, fallback_generations=10)
    store8 = GateStore(root8, lane=LANE)
    lane8 = LaneGate(weights8, store8, CONFIG, RULES, said=log8, feedback=fb8)
    for n in range(1, 9):
        stored_table(weights8, day(n))
    for n in (2, 3, 4, 5):
        if n == 4:
            w4_8 = say(log8, "weekly", 4, (9, 0), (9, 5))
        refresh(lane8, n, n)
    fb8.path(day(4)).mkdir(parents=True)
    real_write8 = store8.write

    def fail_d6(record):
        if record.day == day(6):
            raise OSError("crash writing d6 after probe failure")
        return real_write8(record)

    monkeypatch.setattr(store8, "write", fail_d6)
    with pytest.raises(OSError, match="crash writing d6"):
        refresh(lane8, 6, 6)
    monkeypatch.setattr(store8, "write", real_write8)
    assert store8.read_replay() is not None and store8.read_replay().from_day == day(4)  # type: ignore[union-attr]
    fb8.path(day(4)).rmdir()
    _append_fb(fb8, w4_8, polarity="负", source="option", occurred=(9, 10))
    refresh(lane8, 7, 7)
    assert store8.read(day(7)).table.gate_of("weekly") == WordGate(0.08, day(4) + timedelta(days=7))
    assert store8.read_replay() is None

    # 9) 临时关闭预测层（said/feedback=None）不消费检查点、不抹除历史拒绝，重新开启后完整恢复
    sub9 = tmp_path / "toggle_foresight_off_and_on"
    log9 = said_log(sub9)
    fb9 = FeedbackLog(log9.root, lane=LANE)
    root9 = sub9 / "scene" / LANE
    weights9 = WeightStore(root9, lane=LANE, fallback_generations=3)
    store9 = GateStore(root9, lane=LANE)
    lw9 = LaneWeights(weights9, CONFIG, said=log9, feedback=fb9, gate=store9)
    lane9_on = LaneGate(weights9, store9, CONFIG, RULES, said=log9, feedback=fb9)
    lane9_off = LaneGate(weights9, store9, CONFIG, RULES, said=None, feedback=None)
    lw9_off = LaneWeights(weights9, CONFIG, said=None, feedback=None, gate=store9)
    for n in (2, 3, 4):
        lw9.refresh(history(n - 1, LANE), ConceptSet(()), LocalCalendar(), through=day(n - 1))
        if n == 4:
            say(log9, "mail", 4, (8, 10), (8, 12))
        refresh(lane9_on, n, n)
    fb9.path(day(4)).mkdir(parents=True)
    w5_9 = say(log9, "weekly", 5, (9, 0), (9, 5))
    _append_fb(fb9, w5_9, polarity="负", source="option", occurred=(9, 10))
    lw9.refresh(history(4, LANE), ConceptSet(()), LocalCalendar(), through=day(4))
    refresh(lane9_on, 5, 5)
    assert store9.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store9.read_replay() is not None
    # D6–D7 关闭预测层
    for n in (6, 7):
        lw9_off.refresh(history(n - 1, LANE), ConceptSet(()), LocalCalendar(), through=day(n - 1))
        refresh(lane9_off, n, n)
        lane9_off.prune(day(n), kept_days=1)
        assert store9.read(day(n)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store9.read_replay() is not None
    # D8 恢复预测层并恢复 D4 反馈
    fb9.path(day(4)).rmdir()
    lw9.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    refresh(lane9_on, 8, 8)
    assert store9.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store9.read_replay() is None

    from habitus.scene.weights.gate import judge_open_segment
    from habitus.scene.weights.gate_model import Verdict

    # 10) D3 权重快照在 D5 结算期间暂时不可读、D6 前恢复（默认 fallback=3 已裁掉 D2 权重）：D6 必须从 D4 自愈而非用旧 D4 覆写 D5
    sub10 = tmp_path / "temp_unreadable_weight_then_restored"
    log10 = said_log(sub10)
    fb10 = FeedbackLog(log10.root, lane=LANE)
    root10 = sub10 / "scene" / LANE
    weights10 = WeightStore(root10, lane=LANE, fallback_generations=3)
    store10 = GateStore(root10, lane=LANE)
    lw10 = LaneWeights(weights10, CONFIG, said=log10, feedback=fb10, gate=store10)
    lane10 = LaneGate(weights10, store10, CONFIG, RULES, said=log10, feedback=fb10)
    for n in (1, 2, 3, 4):
        if n == 3:
            w3_10 = say(log10, "weekly", 3, (9, 0), (9, 5))
        if n == 4:
            say(log10, "mail", 4, (8, 10), (8, 12))
        lw10.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane10, n, n)
    _append_fb(fb10, w3_10, polarity="负", source="option", occurred=(9, 10))
    saved_w3 = weights10.path(day(3)).read_bytes()
    weights10.path(day(3)).unlink()
    lw10.refresh(history(5, LANE), ConceptSet(()), LocalCalendar(), through=day(5))
    refresh(lane10, 5, 5)
    assert store10.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store10.read(day(5)).carried_input is not None
    weights10.path(day(3)).write_bytes(saved_w3)
    lw10.refresh(history(6, LANE), ConceptSet(()), LocalCalendar(), through=day(6))
    assert day(2) not in weights10.days()
    run6_10 = refresh(lane10, 6, 6)
    assert [item.record.day for item in run6_10.days] == [day(4), day(5), day(6)]
    assert store10.read(day(4)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store10.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store10.read(day(5)).carried_input is None
    assert store10.read(day(6)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert (
        judge_open_segment(
            RULES, store10.read(day(6)).table, "weekly", 20, [(at(day(7), 11), 0.99)], 0, day=day(7)
        ).verdict
        is Verdict.SILENT
    )

    # 11) 同词 D3 mail 拒绝 + D4 反馈不可读 + D5 mail 再判错 + 检查点损坏 + D5 补到迟到 weekly 证据：D5–D9 仍保住 mail=(0.16, D10)
    sub11 = tmp_path / "same_word_wrong_corrupt_checkpoint_late_evidence"
    log11 = said_log(sub11)
    fb11 = FeedbackLog(log11.root, lane=LANE)
    root11 = sub11 / "scene" / LANE
    weights11 = WeightStore(root11, lane=LANE, fallback_generations=10)
    store11 = GateStore(root11, lane=LANE)
    lane11 = LaneGate(weights11, store11, CONFIG, RULES, said=log11, feedback=fb11)
    for n in range(1, 10):
        stored_table(weights11, day(n))
    for n in (2, 3, 4):
        if n == 3:
            m3_11 = say(log11, "mail", 3, (8, 10), (8, 12))
        if n == 4:
            say(log11, "weekly", 4, (9, 0), (9, 5))
        refresh(lane11, n, n)
    _append_fb(fb11, m3_11, polarity="负", source="option", occurred=(8, 15))
    fb11.path(day(4)).mkdir(parents=True)
    say(log11, "mail", 5, (8, 10), (8, 12))
    refresh(lane11, 5, 5)
    assert store11.read(day(5)).table.gate_of("mail") == WordGate(0.16, day(3) + timedelta(days=7))
    store11.replay_path().write_text("{corrupt", encoding="utf-8")
    say(log11, "weekly", 5, (9, 0), (9, 5))
    for n in (6, 7, 8, 9):
        refresh(lane11, n, n)
        assert store11.read(day(n)).table.gate_of("mail") == WordGate(0.16, day(3) + timedelta(days=7))
        assert (
            judge_open_segment(
                RULES, store11.read(day(n)).table, "mail", 20, [(at(day(n + 1), 11), 0.99)], 0, day=day(n + 1)
            ).verdict
            is Verdict.SILENT
        )

    # 12) 检查点损坏后重试 D5 当天（day == original_first）：D5 仍沿用 carried_input，不丢失 D3 冷却
    sub12 = tmp_path / "corrupt_checkpoint_retry_same_day"
    log12 = said_log(sub12)
    fb12 = FeedbackLog(log12.root, lane=LANE)
    root12 = sub12 / "scene" / LANE
    weights12 = WeightStore(root12, lane=LANE, fallback_generations=10)
    store12 = GateStore(root12, lane=LANE)
    lane12 = LaneGate(weights12, store12, CONFIG, RULES, said=log12, feedback=fb12)
    for n in range(1, 8):
        stored_table(weights12, day(n))
    for n in (2, 3, 4):
        if n == 3:
            w3_12 = say(log12, "weekly", 3, (9, 0), (9, 5))
        if n == 4:
            say(log12, "mail", 4, (8, 10), (8, 12))
        refresh(lane12, n, n)
    _append_fb(fb12, w3_12, polarity="负", source="option", occurred=(9, 10))
    fb12.path(day(4)).mkdir(parents=True)
    refresh(lane12, 5, 5)
    store12.replay_path().write_text("{corrupt", encoding="utf-8")
    refresh(lane12, 5, 5)
    assert store12.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    refresh(lane12, 6, 6)
    assert store12.read(day(6)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert (
        judge_open_segment(
            RULES, store12.read(day(6)).table, "weekly", 20, [(at(day(7), 11), 0.99)], 0, day=day(7)
        ).verdict
        is Verdict.SILENT
    )

    # 13) D4 恢复并新增自身拒绝后在写完 D4、写 D5 前崩溃且检查点损坏：次日仍检出 D4 前进并补齐 D5/D6 两条冷却
    sub13 = tmp_path / "d4_advances_then_crash_and_corrupt"
    log13 = said_log(sub13)
    fb13 = FeedbackLog(log13.root, lane=LANE)
    root13 = sub13 / "scene" / LANE
    weights13 = WeightStore(root13, lane=LANE, fallback_generations=10)
    store13 = GateStore(root13, lane=LANE)
    lane13 = LaneGate(weights13, store13, CONFIG, RULES, said=log13, feedback=fb13)
    for n in range(1, 8):
        stored_table(weights13, day(n))
    for n in (2, 3, 4):
        if n == 3:
            w3_13 = say(log13, "weekly", 3, (9, 0), (9, 5))
        if n == 4:
            m4_13 = say(log13, "mail", 4, (8, 10), (8, 12))
        refresh(lane13, n, n)
    _append_fb(fb13, w3_13, polarity="负", source="option", occurred=(9, 10))
    fb13.path(day(4)).mkdir(parents=True)
    refresh(lane13, 5, 5)
    fb13.path(day(4)).rmdir()
    _append_fb(fb13, m4_13, polarity="负", source="option", occurred=(8, 15))
    real_write13 = store13.write

    def fail_d5_13(record):
        if record.day == day(5):
            raise OSError("crash between d4 and d5")
        return real_write13(record)

    monkeypatch.setattr(store13, "write", fail_d5_13)
    with pytest.raises(OSError, match="crash between d4 and d5"):
        refresh(lane13, 6, 6)
    monkeypatch.setattr(store13, "write", real_write13)
    store13.replay_path().write_text("{corrupt", encoding="utf-8")
    refresh(lane13, 6, 6)
    assert store13.read(day(5)).carried_input is None
    assert store13.read(day(6)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store13.read(day(6)).table.gate_of("mail") == WordGate(0.08, day(4) + timedelta(days=7))

    # 14) 长间隔（D9 才恢复 D4）后写完 D4、写 D5 前崩溃且检查点损坏：全历史断链扫描检出 D5 并补齐 mail 冷却至 D11
    sub14 = tmp_path / "long_gap_d9_recovery_crash_corrupt"
    log14 = said_log(sub14)
    fb14 = FeedbackLog(log14.root, lane=LANE)
    root14 = sub14 / "scene" / LANE
    weights14 = WeightStore(root14, lane=LANE, fallback_generations=12)
    store14 = GateStore(root14, lane=LANE)
    lane14 = LaneGate(weights14, store14, CONFIG, RULES, said=log14, feedback=fb14)
    for n in range(1, 11):
        stored_table(weights14, day(n))
    for n in (2, 3, 4):
        if n == 3:
            w3_14 = say(log14, "weekly", 3, (9, 0), (9, 5))
        if n == 4:
            m4_14 = say(log14, "mail", 4, (8, 10), (8, 12))
        refresh(lane14, n, n)
    _append_fb(fb14, w3_14, polarity="负", source="option", occurred=(9, 10))
    fb14.path(day(4)).mkdir(parents=True)
    for n in (5, 6, 7, 8):
        refresh(lane14, n, n)
    fb14.path(day(4)).rmdir()
    _append_fb(fb14, m4_14, polarity="负", source="option", occurred=(8, 15))
    real_write14 = store14.write

    def fail_d5_14(record):
        if record.day == day(5):
            raise OSError("crash on d5 at d9")
        return real_write14(record)

    monkeypatch.setattr(store14, "write", fail_d5_14)
    with pytest.raises(OSError, match="crash on d5 at d9"):
        refresh(lane14, 9, 9)
    monkeypatch.setattr(store14, "write", real_write14)
    store14.replay_path().write_text("{corrupt", encoding="utf-8")
    run9_14 = refresh(lane14, 9, 9)
    assert day(5) in [item.record.day for item in run9_14.days]
    assert store14.read(day(9)).table.gate_of("mail") == WordGate(0.08, day(4) + timedelta(days=7))
    assert (
        judge_open_segment(
            RULES, store14.read(day(9)).table, "mail", 20, [(at(day(10), 11), 0.99)], 0, day=day(10)
        ).verdict
        is Verdict.SILENT
    )

    # 15) D5 的 carried_input 盘上被篡改（0.08->0.09 保留原指纹）：decode 拒绝，D6 回退过期 D4 自愈重建 D5 保住 D10 冷却
    sub15 = tmp_path / "tampered_carried_input_self_heals"
    log15 = said_log(sub15)
    fb15 = FeedbackLog(log15.root, lane=LANE)
    root15 = sub15 / "scene" / LANE
    weights15 = WeightStore(root15, lane=LANE, fallback_generations=10)
    store15 = GateStore(root15, lane=LANE)
    lane15 = LaneGate(weights15, store15, CONFIG, RULES, said=log15, feedback=fb15)
    for n in range(1, 8):
        stored_table(weights15, day(n))
    for n in (2, 3, 4):
        if n == 3:
            w3_15 = say(log15, "weekly", 3, (9, 0), (9, 5))
        if n == 4:
            say(log15, "mail", 4, (8, 10), (8, 12))
        refresh(lane15, n, n)
    _append_fb(fb15, w3_15, polarity="负", source="option", occurred=(9, 10))
    weights15.path(day(3)).unlink()
    refresh(lane15, 5, 5)
    body15 = json.loads(store15.path(day(5)).read_text(encoding="utf-8"))
    body15["carried_input"]["words"]["weekly"]["offset"] = 0.09
    store15.path(day(5)).write_text(
        json.dumps(body15, ensure_ascii=False, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )
    with pytest.raises(GateStoreError, match="carried_input"):
        store15.read(day(5))
    refresh(lane15, 6, 6)
    assert store15.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store15.read(day(6)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert (
        judge_open_segment(
            RULES, store15.read(day(6)).table, "weekly", 20, [(at(day(7), 11), 0.99)], 0, day=day(7)
        ).verdict
        is Verdict.SILENT
    )

    # 16) 暂时移走 gate/D4 后重试 D5 再恢复 D4：D5 保持挂接 D4 与 carried_input，D4 mail 与 D3 weekly 两条冷却均不丢
    sub16 = tmp_path / "missing_d4_retry_d5_then_restore"
    log16 = said_log(sub16)
    fb16 = FeedbackLog(log16.root, lane=LANE)
    root16 = sub16 / "scene" / LANE
    weights16 = WeightStore(root16, lane=LANE, fallback_generations=10)
    store16 = GateStore(root16, lane=LANE)
    lane16 = LaneGate(weights16, store16, CONFIG, RULES, said=log16, feedback=fb16)
    for n in range(1, 10):
        stored_table(weights16, day(n))
    for n in (2, 3, 4):
        if n == 3:
            w3_16 = say(log16, "weekly", 3, (9, 0), (9, 5))
        if n == 4:
            m4_16 = say(log16, "mail", 4, (8, 10), (8, 12))
            _append_fb(fb16, m4_16, polarity="负", source="option", occurred=(8, 15))
        refresh(lane16, n, n)
    _append_fb(fb16, w3_16, polarity="负", source="option", occurred=(9, 10))
    weights16.path(day(3)).unlink()
    refresh(lane16, 5, 5)
    assert store16.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store16.read(day(5)).table.gate_of("mail") == WordGate(0.08, day(4) + timedelta(days=7))
    saved_g4 = store16.path(day(4)).read_bytes()
    store16.path(day(4)).unlink()
    refresh(lane16, 5, 5)
    assert store16.read(day(5)).previous == day(4)
    assert store16.read(day(5)).carried_input is not None
    assert store16.read(day(5)).table.gate_of("mail") == WordGate(0.08, day(4) + timedelta(days=7))
    store16.path(day(4)).write_bytes(saved_g4)
    for n in (6, 7, 8, 9):
        refresh(lane16, n, n)
    assert store16.read(day(9)).table.gate_of("mail") == WordGate(0.08, day(4) + timedelta(days=7))
    assert store16.read(day(9)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))

    # 17) 回望窗最后一天（D3 在 D5 探测）权重快照 weights/D2 暂时不可读、D6 前恢复：D5 立检查点并报失败，D6 补齐 D3 拒绝
    sub17 = tmp_path / "window_edge_weight_temporarily_unreadable"
    log17 = said_log(sub17)
    fb17 = FeedbackLog(log17.root, lane=LANE)
    root17 = sub17 / "scene" / LANE
    weights17 = WeightStore(root17, lane=LANE, fallback_generations=10)
    store17 = GateStore(root17, lane=LANE)
    lane17 = LaneGate(weights17, store17, CONFIG, RULES, said=log17, feedback=fb17)
    for n in range(1, 8):
        stored_table(weights17, day(n))
    for n in (2, 3, 4):
        if n == 3:
            w3_17 = say(log17, "weekly", 3, (9, 0), (9, 5))
        refresh(lane17, n, n)
    _append_fb(fb17, w3_17, polarity="负", source="option", occurred=(9, 10))
    saved_w2 = weights17.path(day(2)).read_bytes()
    weights17.path(day(2)).unlink()
    run5_17 = refresh(lane17, 5, 5)
    assert run5_17.said_failed_days >= 1
    assert store17.read_replay() is not None and store17.read_replay().from_day == day(3)  # type: ignore[union-attr]
    weights17.path(day(2)).write_bytes(saved_w2)
    refresh(lane17, 6, 6)
    assert store17.read(day(6)).table.gate_of("weekly") == WordGate(0.08, day(3) + timedelta(days=7))
    assert store17.read_replay() is None

    # 18) D5 已结算拒绝后关闭预测层并重试 D5，D6–D7 保持关闭，D8 重开：D5 不被空证据覆写，D9 仍为 SILENT
    sub18 = tmp_path / "toggle_foresight_off_retry_same_day"
    log18 = said_log(sub18)
    fb18 = FeedbackLog(log18.root, lane=LANE)
    root18 = sub18 / "scene" / LANE
    weights18 = WeightStore(root18, lane=LANE, fallback_generations=10)
    store18 = GateStore(root18, lane=LANE)
    lane18_on = LaneGate(weights18, store18, CONFIG, RULES, said=log18, feedback=fb18)
    lane18_off = LaneGate(weights18, store18, CONFIG, RULES, said=None, feedback=None)
    for n in range(1, 10):
        stored_table(weights18, day(n))
    for n in (2, 3, 4):
        refresh(lane18_on, n, n)
    w5_18 = say(log18, "weekly", 5, (9, 0), (9, 5))
    _append_fb(fb18, w5_18, polarity="负", source="option", occurred=(9, 10))
    refresh(lane18_on, 5, 5)
    assert store18.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    refresh(lane18_off, 5, 5)
    assert store18.read(day(5)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    for n in (6, 7):
        refresh(lane18_off, n, n)
        assert store18.read(day(n)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    refresh(lane18_on, 8, 8)
    assert store18.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert (
        judge_open_segment(
            RULES, store18.read(day(8)).table, "weekly", 20, [(at(day(9), 11), 0.99)], 0, day=day(9)
        ).verdict
        is Verdict.SILENT
    )

    # 19) D4 mail 拒绝 + D5 迟到 weekly 拒绝，D7 时 gate/D4 暂时缺失、D8 前恢复：检查点回落到 D4 而非错挂 D3，两条冷却全保住
    sub19 = tmp_path / "missing_d4_during_d7_probe_for_d5"
    log19 = said_log(sub19)
    fb19 = FeedbackLog(log19.root, lane=LANE)
    root19 = sub19 / "scene" / LANE
    weights19 = WeightStore(root19, lane=LANE, fallback_generations=3)
    store19 = GateStore(root19, lane=LANE)
    lw19 = LaneWeights(weights19, CONFIG, said=log19, feedback=fb19, gate=store19)
    lane19 = LaneGate(weights19, store19, CONFIG, RULES, said=log19, feedback=fb19)
    for n in range(1, 7):
        if n == 4:
            m4_19 = say(log19, "mail", 4, (8, 10), (8, 12))
            _append_fb(fb19, m4_19, polarity="负", source="option", occurred=(8, 15))
        if n == 5:
            w5_19 = say(log19, "weekly", 5, (9, 0), (9, 5))
        lw19.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane19, n, n)
    _append_fb(fb19, w5_19, polarity="负", source="option", occurred=(9, 10))
    saved_g4_19 = store19.path(day(4)).read_bytes()
    store19.path(day(4)).unlink()
    lw19.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    run7_19 = refresh(lane19, 7, 7)
    assert run7_19.said_failed_days >= 1
    assert store19.read_replay() is not None and store19.read_replay().from_day == day(4)  # type: ignore[union-attr]
    store19.path(day(4)).write_bytes(saved_g4_19)
    lw19.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    refresh(lane19, 8, 8)
    assert store19.read(day(5)).previous == day(4)
    assert store19.read(day(8)).table.gate_of("mail") == WordGate(0.08, day(4) + timedelta(days=7))
    assert store19.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store19.read_replay() is None

    # 20) D7 窗口边缘探测时 gate/D5 暂时损坏、D8 前恢复：D7 记失败并立检查点，D8 补齐 D5 拒绝冷却
    sub20 = tmp_path / "corrupt_gate_d5_during_d7_probe"
    log20 = said_log(sub20)
    fb20 = FeedbackLog(log20.root, lane=LANE)
    root20 = sub20 / "scene" / LANE
    weights20 = WeightStore(root20, lane=LANE, fallback_generations=3)
    store20 = GateStore(root20, lane=LANE)
    lw20 = LaneWeights(weights20, CONFIG, said=log20, feedback=fb20, gate=store20)
    lane20 = LaneGate(weights20, store20, CONFIG, RULES, said=log20, feedback=fb20)
    for n in range(1, 7):
        if n == 5:
            w5_20 = say(log20, "weekly", 5, (9, 0), (9, 5))
        lw20.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane20, n, n)
    _append_fb(fb20, w5_20, polarity="负", source="option", occurred=(9, 10))
    saved_g5_20 = store20.path(day(5)).read_bytes()
    store20.path(day(5)).write_text("{corrupt", encoding="utf-8")
    lw20.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    run7_20 = refresh(lane20, 7, 7)
    assert run7_20.said_failed_days >= 1
    assert store20.read_replay() is not None and store20.read_replay().from_day == day(5)  # type: ignore[union-attr]
    store20.path(day(5)).write_bytes(saved_g5_20)
    lw20.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    refresh(lane20, 8, 8)
    assert store20.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store20.read_replay() is None

    # 21) D7 探测时 .replay.json 损坏叠加 D5 反馈不可读，D8 前恢复：D7 覆盖立新检查点，D8 找回 D5 拒绝冷却
    sub21 = tmp_path / "corrupt_checkpoint_plus_d5_feedback_unreadable"
    log21 = said_log(sub21)
    fb21 = FeedbackLog(log21.root, lane=LANE)
    root21 = sub21 / "scene" / LANE
    weights21 = WeightStore(root21, lane=LANE, fallback_generations=3)
    store21 = GateStore(root21, lane=LANE)
    lw21 = LaneWeights(weights21, CONFIG, said=log21, feedback=fb21, gate=store21)
    lane21 = LaneGate(weights21, store21, CONFIG, RULES, said=log21, feedback=fb21)
    for n in range(1, 7):
        if n == 5:
            w5_21 = say(log21, "weekly", 5, (9, 0), (9, 5))
        lw21.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane21, n, n)
    store21.replay_path().write_text("{corrupt", encoding="utf-8")
    fb21.path(day(5)).mkdir(parents=True)
    lw21.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    run7_21 = refresh(lane21, 7, 7)
    assert run7_21.said_failed_days >= 2
    assert store21.read_replay() is not None and store21.read_replay().from_day == day(5)  # type: ignore[union-attr]
    fb21.path(day(5)).rmdir()
    _append_fb(fb21, w5_21, polarity="负", source="option", occurred=(9, 10))
    lw21.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    refresh(lane21, 8, 8)
    assert store21.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store21.read_replay() is None

    # 22) D5 mail 拒绝 + D4 反馈 D6–D8 不可读，D9 恢复 D4 时 D5 反馈文件暂时缺失/截断，D10 恢复 D5 反馈：不抹除 D12 冷却并保检查点
    sub22 = tmp_path / "d9_recovery_with_truncated_d5_feedback"
    log22 = said_log(sub22)
    fb22 = FeedbackLog(log22.root, lane=LANE)
    root22 = sub22 / "scene" / LANE
    weights22 = WeightStore(root22, lane=LANE, fallback_generations=3)
    store22 = GateStore(root22, lane=LANE)
    lw22 = LaneWeights(weights22, CONFIG, said=log22, feedback=fb22, gate=store22)
    lane22 = LaneGate(weights22, store22, CONFIG, RULES, said=log22, feedback=fb22)
    for n in range(1, 6):
        if n == 4:
            say(log22, "weekly", 4, (9, 0), (9, 5))
        if n == 5:
            m5_22 = say(log22, "mail", 5, (8, 10), (8, 12))
            _append_fb(fb22, m5_22, polarity="负", source="option", occurred=(8, 15))
        lw22.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane22, n, n)
    fb22.path(day(4)).mkdir(parents=True)
    for n in (6, 7, 8):
        lw22.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane22, n, n)
    fb22.path(day(4)).rmdir()
    saved_fb5_22 = fb22.path(day(5)).read_bytes()
    fb22.path(day(5)).write_bytes(b"")
    lw22.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
    run9_22 = refresh(lane22, 9, 9)
    assert run9_22.said_failed_days >= 1
    assert store22.read(day(9)).table.gate_of("mail") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store22.read_replay() is not None and store22.read_replay().from_day == day(5)  # type: ignore[union-attr]
    fb22.path(day(5)).write_bytes(saved_fb5_22)
    lw22.refresh(history(10, LANE), ConceptSet(()), LocalCalendar(), through=day(10))
    refresh(lane22, 10, 10)
    assert store22.read(day(10)).table.gate_of("mail") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store22.read_replay() is None
    assert (
        judge_open_segment(
            RULES, store22.read(day(10)).table, "mail", 20, [(at(day(11), 11), 0.99)], 0, day=day(11)
        ).verdict
        is Verdict.SILENT
    )

    # 23) D7 窗口边缘探测时暂时移走 gate/D5（D6.previous==D5 形成空洞），D8 恢复：D7 记失败立检查点，D8 找回 D5 拒绝
    sub23 = tmp_path / "missing_gate_d5_during_d7_probe"
    log23 = said_log(sub23)
    fb23 = FeedbackLog(log23.root, lane=LANE)
    root23 = sub23 / "scene" / LANE
    weights23 = WeightStore(root23, lane=LANE, fallback_generations=3)
    store23 = GateStore(root23, lane=LANE)
    lw23 = LaneWeights(weights23, CONFIG, said=log23, feedback=fb23, gate=store23)
    lane23 = LaneGate(weights23, store23, CONFIG, RULES, said=log23, feedback=fb23)
    for n in range(1, 7):
        if n == 5:
            w5_23 = say(log23, "weekly", 5, (9, 0), (9, 5))
        lw23.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane23, n, n)
    _append_fb(fb23, w5_23, polarity="负", source="option", occurred=(9, 10))
    saved_g5_23 = store23.path(day(5)).read_bytes()
    store23.path(day(5)).unlink()
    lw23.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    run7_23 = refresh(lane23, 7, 7)
    assert run7_23.said_failed_days >= 1
    assert store23.read_replay() is not None and store23.read_replay().from_day == day(5)  # type: ignore[union-attr]
    store23.path(day(5)).write_bytes(saved_g5_23)
    lw23.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    refresh(lane23, 8, 8)
    assert store23.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store23.read_replay() is None

    # 24) gate/D5 损坏延续到 D8 且 D8 同时 D5 反馈不可读，D9 恢复 D5 反馈：D8 不得清检查点，D9 仍补齐 D5 拒绝
    sub24 = tmp_path / "corrupt_gate_d5_plus_d8_feedback_unreadable"
    log24 = said_log(sub24)
    fb24 = FeedbackLog(log24.root, lane=LANE)
    root24 = sub24 / "scene" / LANE
    weights24 = WeightStore(root24, lane=LANE, fallback_generations=3)
    store24 = GateStore(root24, lane=LANE)
    lw24 = LaneWeights(weights24, CONFIG, said=log24, feedback=fb24, gate=store24)
    lane24 = LaneGate(weights24, store24, CONFIG, RULES, said=log24, feedback=fb24)
    for n in range(1, 7):
        if n == 5:
            w5_24 = say(log24, "weekly", 5, (9, 0), (9, 5))
        lw24.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane24, n, n)
    store24.path(day(5)).write_text("{corrupt", encoding="utf-8")
    lw24.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    refresh(lane24, 7, 7)
    fb24.path(day(5)).mkdir(parents=True)
    lw24.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    run8_24 = refresh(lane24, 8, 8)
    assert run8_24.said_failed_days >= 1
    assert store24.read_replay() is not None and store24.read_replay().from_day == day(5)  # type: ignore[union-attr]
    fb24.path(day(5)).rmdir()
    _append_fb(fb24, w5_24, polarity="负", source="option", occurred=(9, 10))
    lw24.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
    refresh(lane24, 9, 9)
    assert store24.read(day(9)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store24.read_replay() is None

    # 25) daily_limit=2 同日两段 mail 先正后负，D7 截断反馈仅留正，D8 恢复：_missing_evidence 检出负反馈缺失，D12 冷却不丢
    sub25 = tmp_path / "daily_limit_2_partial_truncation_keeps_neg_cooldown"
    log25 = said_log(sub25)
    fb25 = FeedbackLog(log25.root, lane=LANE)
    root25 = sub25 / "scene" / LANE
    weights25 = WeightStore(root25, lane=LANE, fallback_generations=3)
    store25 = GateStore(root25, lane=LANE)
    rules25 = rules(daily_limit=2)
    lw25 = LaneWeights(weights25, CONFIG, said=log25, feedback=fb25, gate=store25)
    lane25 = LaneGate(weights25, store25, CONFIG, rules25, said=log25, feedback=fb25)
    for n in range(1, 7):
        if n == 5:
            m5_a = SaidLine(f"session.{day(5):%Y%m%d}.mail.2", "mail", day(5), at(day(5), 7, 0), at(day(5), 7, 2))
            log25.append(m5_a)
            _append_fb(fb25, m5_a, polarity="正", source="option", occurred=(7, 5), suffix="a")
            m5_b = say(log25, "mail", 5, (8, 10), (8, 12))
            _append_fb(fb25, m5_b, polarity="负", source="option", occurred=(8, 15), suffix="b")
        lw25.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane25, n, n)
    assert store25.read(day(5)).table.gate_of("mail") == WordGate(0.08, day(5) + timedelta(days=7))
    full_fb5_25 = fb25.path(day(5)).read_text(encoding="utf-8")
    first_line_25 = full_fb5_25.splitlines()[0] + "\n"
    fb25.path(day(5)).write_text(first_line_25, encoding="utf-8")
    lw25.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    run7_25 = refresh(lane25, 7, 7)
    assert run7_25.said_failed_days >= 1
    assert store25.read(day(7)).table.gate_of("mail") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store25.read_replay() is not None and store25.read_replay().from_day == day(5)  # type: ignore[union-attr]
    fb25.path(day(5)).write_text(full_fb5_25, encoding="utf-8")
    lw25.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    refresh(lane25, 8, 8)
    assert store25.read(day(8)).table.gate_of("mail") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store25.read_replay() is None

    # 26) 历史扫描读无关旧门禁文件 gate/D2（或窗口内 gate/D5）遇 OSError(EIO) 不得中断整次换代，D5 拒绝均被保住
    import errno as _errno

    for target_day in (2, 5):
        sub26 = tmp_path / f"eio_on_gate_day_{target_day}"
        log26 = said_log(sub26)
        fb26 = FeedbackLog(log26.root, lane=LANE)
        root26 = sub26 / "scene" / LANE
        weights26 = WeightStore(root26, lane=LANE, fallback_generations=3)
        store26 = GateStore(root26, lane=LANE)
        lw26 = LaneWeights(weights26, CONFIG, said=log26, feedback=fb26, gate=store26)
        lane26 = LaneGate(weights26, store26, CONFIG, RULES, said=log26, feedback=fb26)
        for n in range(1, 7):
            if n == 5:
                w5_26 = say(log26, "weekly", 5, (9, 0), (9, 5))
            lw26.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
            refresh(lane26, n, n)
        _append_fb(fb26, w5_26, polarity="负", source="option", occurred=(9, 10))
        real_read26 = store26.read
        target_date = day(target_day)

        def fail_eio(d: date, _real=real_read26, _target=target_date):
            if d == _target:
                raise OSError(_errno.EIO, "Input/output error", str(d))
            return _real(d)

        monkeypatch.setattr(store26, "read", fail_eio)
        lw26.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
        refresh(lane26, 7, 7)
        monkeypatch.setattr(store26, "read", real_read26)
        lw26.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
        refresh(lane26, 8, 8)
        assert store26.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
        assert store26.read_replay() is None

    # 27) D7 反馈 EIO 建立 D5 检查点，D8 仅在 LaneWeights.refresh 读 .replay.json 时注 EIO：权重裁剪必须保守保盘，D9–D12 保持 SILENT
    sub27 = tmp_path / "eio_reading_checkpoint_during_weights_refresh"
    log27 = said_log(sub27)
    fb27 = FeedbackLog(log27.root, lane=LANE)
    root27 = sub27 / "scene" / LANE
    weights27 = WeightStore(root27, lane=LANE, fallback_generations=3)
    store27 = GateStore(root27, lane=LANE)
    lw27 = LaneWeights(weights27, CONFIG, said=log27, feedback=fb27, gate=store27)
    lane27 = LaneGate(weights27, store27, CONFIG, RULES, said=log27, feedback=fb27)
    for n in range(1, 7):
        if n == 5:
            w5_27 = say(log27, "weekly", 5, (9, 0), (9, 5))
        lw27.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane27, n, n)
        lane27.prune(day(n), kept_days=366)
    _append_fb(fb27, w5_27, polarity="负", source="option", occurred=(9, 10))
    fb27_saved = fb27.path(day(5)).read_bytes()
    fb27.path(day(5)).unlink()
    fb27.path(day(5)).mkdir()
    lw27.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    refresh(lane27, 7, 7)
    assert store27.read_replay() is not None and store27.read_replay().from_day == day(5)  # type: ignore[union-attr]
    fb27.path(day(5)).rmdir()
    fb27.path(day(5)).write_bytes(fb27_saved)
    real_read_replay27 = store27._read_replay_file

    def fail_replay_eio(_p: Path):
        raise OSError(_errno.EIO, "Input/output error", str(store27.replay_path()))

    monkeypatch.setattr(store27, "_read_replay_file", fail_replay_eio)
    lw27.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    monkeypatch.setattr(store27, "_read_replay_file", real_read_replay27)
    assert day(4) in weights27.days()
    refresh(lane27, 8, 8)
    for n in (8, 9, 10, 11):
        if n > 8:
            lw27.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
            refresh(lane27, n, n)
        assert store27.read(day(n)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
        assert (
            judge_open_segment(
                RULES, store27.read(day(n)).table, "weekly", 20, [(at(day(n + 1), 11), 0.99)], 0, day=day(n + 1)
            ).verdict
            is Verdict.SILENT
        )

    # 28) D5 迟到拒绝 + gate/D5 损坏到 D8，D8 结算时读 weights/D4 遇 EIO，D9 恢复：D8 不得把检查点推到 D8，D9 仍补齐 D5 拒绝
    sub28 = tmp_path / "missing_weight_eio_during_d8_keeps_checkpoint_at_d5"
    log28 = said_log(sub28)
    fb28 = FeedbackLog(log28.root, lane=LANE)
    root28 = sub28 / "scene" / LANE
    weights28 = WeightStore(root28, lane=LANE, fallback_generations=3)
    store28 = GateStore(root28, lane=LANE)
    lw28 = LaneWeights(weights28, CONFIG, said=log28, feedback=fb28, gate=store28)
    lane28 = LaneGate(weights28, store28, CONFIG, RULES, said=log28, feedback=fb28)
    for n in range(1, 7):
        if n == 5:
            w5_28 = say(log28, "weekly", 5, (9, 0), (9, 5))
        lw28.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane28, n, n)
    _append_fb(fb28, w5_28, polarity="负", source="option", occurred=(9, 10))
    store28.path(day(5)).write_text("{", encoding="utf-8")
    lw28.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    refresh(lane28, 7, 7)
    lw28.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    real_wread28 = weights28.read

    def fail_w4_eio(d: date, _real=real_wread28):
        if d == day(4):
            raise OSError(_errno.EIO, "Input/output error", str(d))
        return _real(d)

    monkeypatch.setattr(weights28, "read", fail_w4_eio)
    run8_28 = refresh(lane28, 8, 8)
    monkeypatch.setattr(weights28, "read", real_wread28)
    assert day(5) in run8_28.no_table_days
    assert store28.read_replay() is not None and store28.read_replay().from_day == day(5)  # type: ignore[union-attr]
    lw28.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
    refresh(lane28, 9, 9)
    assert store28.read(day(9)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store28.read_replay() is None

    # 29) D5 已结算拒绝，D7 损坏 gate/D5，D8 同时暂时清空 feedback/D5，D9 恢复：D8 凭完好后继 D6 检出缺失反馈并保住 D12 冷却
    sub29 = tmp_path / "corrupt_gate_d5_plus_empty_feedback_d5_on_d8"
    log29 = said_log(sub29)
    fb29 = FeedbackLog(log29.root, lane=LANE)
    root29 = sub29 / "scene" / LANE
    weights29 = WeightStore(root29, lane=LANE, fallback_generations=3)
    store29 = GateStore(root29, lane=LANE)
    lw29 = LaneWeights(weights29, CONFIG, said=log29, feedback=fb29, gate=store29)
    lane29 = LaneGate(weights29, store29, CONFIG, RULES, said=log29, feedback=fb29)
    for n in range(1, 7):
        if n == 5:
            w5_29 = say(log29, "weekly", 5, (9, 0), (9, 5))
            _append_fb(fb29, w5_29, polarity="负", source="option", occurred=(9, 10))
        lw29.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane29, n, n)
    saved_fb5_29 = fb29.path(day(5)).read_bytes()
    store29.path(day(5)).write_text("{", encoding="utf-8")
    lw29.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    refresh(lane29, 7, 7)
    fb29.path(day(5)).unlink()
    lw29.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    run8_29 = refresh(lane29, 8, 8)
    assert run8_29.said_failed_days >= 1
    assert store29.read_replay() is not None and store29.read_replay().from_day == day(5)  # type: ignore[union-attr]
    assert store29.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    fb29.path(day(5)).write_bytes(saved_fb5_29)
    lw29.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
    refresh(lane29, 9, 9)
    assert store29.read(day(9)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store29.read_replay() is None

    # 30) 正向截断：daily_limit=2 第一段 model 负 + option 已做，第二段 option 负；D7 截断第二段负，D8 恢复：冷却不丢失
    sub30 = tmp_path / "forward_truncation_with_overridden_model_neg"
    log30 = said_log(sub30)
    fb30 = FeedbackLog(log30.root, lane=LANE)
    root30 = sub30 / "scene" / LANE
    weights30 = WeightStore(root30, lane=LANE, fallback_generations=3)
    store30 = GateStore(root30, lane=LANE)
    rules30 = rules(daily_limit=2)
    lw30 = LaneWeights(weights30, CONFIG, said=log30, feedback=fb30, gate=store30)
    lane30 = LaneGate(weights30, store30, CONFIG, rules30, said=log30, feedback=fb30)
    for n in range(1, 7):
        if n == 5:
            m5_a30 = SaidLine(f"session.{day(5):%Y%m%d}.mail.2", "mail", day(5), at(day(5), 7, 0), at(day(5), 7, 2))
            log30.append(m5_a30)
            _append_fb(fb30, m5_a30, polarity="负", source="model", occurred=(7, 4), suffix="m")
            _append_fb(fb30, m5_a30, polarity="已做", source="option", occurred=(7, 5), suffix="o")
            m5_b30 = say(log30, "mail", 5, (8, 10), (8, 12))
            _append_fb(fb30, m5_b30, polarity="负", source="option", occurred=(8, 15), suffix="b")
        lw30.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane30, n, n)
    assert store30.read(day(5)).table.gate_of("mail") == WordGate(0.08, day(5) + timedelta(days=7))
    full_fb5_30 = fb30.path(day(5)).read_text(encoding="utf-8")
    fb30.path(day(5)).write_text("".join(full_fb5_30.splitlines(keepends=True)[:2]), encoding="utf-8")
    lw30.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    run7_30 = refresh(lane30, 7, 7)
    assert run7_30.said_failed_days >= 1
    assert store30.read(day(7)).table.gate_of("mail") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store30.read_replay() is not None and store30.read_replay().from_day == day(5)  # type: ignore[union-attr]
    fb30.path(day(5)).write_text(full_fb5_30, encoding="utf-8")
    lw30.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    refresh(lane30, 8, 8)
    assert store30.read(day(8)).table.gate_of("mail") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store30.read_replay() is None

    # 31) 反向截断：默认 daily_limit=1，D5 model 负已被 option 已做覆盖（无冷却）；D7 截断 option 已做，D8 恢复：不得误复活 D12 冷却
    sub31 = tmp_path / "reverse_truncation_must_not_resurrect_overridden_neg"
    log31 = said_log(sub31)
    fb31 = FeedbackLog(log31.root, lane=LANE)
    root31 = sub31 / "scene" / LANE
    weights31 = WeightStore(root31, lane=LANE, fallback_generations=3)
    store31 = GateStore(root31, lane=LANE)
    lw31 = LaneWeights(weights31, CONFIG, said=log31, feedback=fb31, gate=store31)
    lane31 = LaneGate(weights31, store31, CONFIG, RULES, said=log31, feedback=fb31)
    for n in range(1, 7):
        if n == 5:
            w5_31 = say(log31, "weekly", 5, (9, 0), (9, 5))
            _append_fb(fb31, w5_31, polarity="负", source="model", occurred=(9, 8), suffix="m")
            _append_fb(fb31, w5_31, polarity="已做", source="option", occurred=(9, 10), suffix="o")
        lw31.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane31, n, n)
    assert store31.read(day(5)).table.gate_of("weekly") == WordGate(0.0, None)
    full_fb5_31 = fb31.path(day(5)).read_text(encoding="utf-8")
    fb31.path(day(5)).write_text(full_fb5_31.splitlines(keepends=True)[0], encoding="utf-8")
    lw31.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    run7_31 = refresh(lane31, 7, 7)
    assert run7_31.said_failed_days >= 1
    assert store31.read(day(7)).table.gate_of("weekly") == WordGate(0.0, None)
    assert store31.read_replay() is not None and store31.read_replay().from_day == day(5)  # type: ignore[union-attr]
    fb31.path(day(5)).write_text(full_fb5_31, encoding="utf-8")
    lw31.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    refresh(lane31, 8, 8)
    assert store31.read(day(8)).table.gate_of("weekly") == WordGate(0.0, None)
    assert store31.read_replay() is None
    assert (
        judge_open_segment(
            RULES, store31.read(day(8)).table, "weekly", 20, [(at(day(9), 11), 0.99)], 0, day=day(9)
        ).verdict
        is Verdict.SAY
    )

    # 32) D5 检查点存在期间，D8 在 Gate.refresh 读 .replay.json 遇瞬时 EIO 叠加 D6 反馈 EIO：不得用 D6 覆盖原 D5 检查点，D9 保盘并找回 D5 拒绝
    sub32 = tmp_path / "oneshot_eio_reading_checkpoint_plus_d6_eio"
    log32 = said_log(sub32)
    fb32 = FeedbackLog(log32.root, lane=LANE)
    root32 = sub32 / "scene" / LANE
    weights32 = WeightStore(root32, lane=LANE, fallback_generations=3)
    store32 = GateStore(root32, lane=LANE)
    lw32 = LaneWeights(weights32, CONFIG, said=log32, feedback=fb32, gate=store32)
    lane32 = LaneGate(weights32, store32, CONFIG, RULES, said=log32, feedback=fb32)
    for n in range(1, 7):
        if n == 5:
            w5_32 = say(log32, "weekly", 5, (9, 0), (9, 5))
        if n == 6:
            say(log32, "mail", 6, (8, 10), (8, 12))
        lw32.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane32, n, n)
        lane32.prune(day(n), kept_days=366)
    _append_fb(fb32, w5_32, polarity="负", source="option", occurred=(9, 10))
    fb5_saved_32 = fb32.path(day(5)).read_bytes()
    fb32.path(day(5)).unlink()
    fb32.path(day(5)).mkdir()
    lw32.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    refresh(lane32, 7, 7)
    assert store32.read_replay() is not None and store32.read_replay().from_day == day(5)  # type: ignore[union-attr]
    fb32.path(day(5)).rmdir()
    fb32.path(day(5)).write_bytes(fb5_saved_32)
    fb32.path(day(6)).mkdir(parents=True)
    lw32.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    real_read_replay32 = store32._read_replay_file

    def fail_replay_once_32(_p: Path):
        raise OSError(_errno.EIO, "Input/output error", str(store32.replay_path()))

    monkeypatch.setattr(store32, "_read_replay_file", fail_replay_once_32)
    run8_32 = refresh(lane32, 8, 8)
    monkeypatch.setattr(store32, "_read_replay_file", real_read_replay32)
    assert run8_32.said_failed_days >= 2
    assert store32.read_replay() is not None and store32.read_replay().from_day == day(5)  # type: ignore[union-attr]
    fb32.path(day(6)).rmdir()
    lw32.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
    assert day(4) in weights32.days()
    refresh(lane32, 9, 9)
    assert store32.read(day(9)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store32.read_replay() is None

    # 33) 损坏 gate/D5 + D8 正向截断（两段 mail：model 负+option 已做 + option 负 → 截断第二段负），D9 恢复：D8–D12 保持冷却
    sub33 = tmp_path / "corrupt_gate_d5_plus_forward_truncation"
    log33 = said_log(sub33)
    fb33 = FeedbackLog(log33.root, lane=LANE)
    root33 = sub33 / "scene" / LANE
    weights33 = WeightStore(root33, lane=LANE, fallback_generations=3)
    store33 = GateStore(root33, lane=LANE)
    rules33 = rules(daily_limit=2)
    lw33 = LaneWeights(weights33, CONFIG, said=log33, feedback=fb33, gate=store33)
    lane33 = LaneGate(weights33, store33, CONFIG, rules33, said=log33, feedback=fb33)
    for n in range(1, 7):
        if n == 5:
            m5_a33 = SaidLine(f"session.{day(5):%Y%m%d}.mail.2", "mail", day(5), at(day(5), 7, 0), at(day(5), 7, 2))
            log33.append(m5_a33)
            _append_fb(fb33, m5_a33, polarity="负", source="model", occurred=(7, 4), suffix="m")
            _append_fb(fb33, m5_a33, polarity="已做", source="option", occurred=(7, 5), suffix="o")
            m5_b33 = say(log33, "mail", 5, (8, 10), (8, 12))
            _append_fb(fb33, m5_b33, polarity="负", source="option", occurred=(8, 15), suffix="b")
        lw33.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane33, n, n)
    full_fb5_33 = fb33.path(day(5)).read_text(encoding="utf-8")
    store33.path(day(5)).write_text("{", encoding="utf-8")
    lw33.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    refresh(lane33, 7, 7)
    fb33.path(day(5)).write_text("".join(full_fb5_33.splitlines(keepends=True)[:2]), encoding="utf-8")
    lw33.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    run8_33 = refresh(lane33, 8, 8)
    assert run8_33.said_failed_days >= 1
    assert store33.read_replay() is not None and store33.read_replay().from_day == day(5)  # type: ignore[union-attr]
    assert store33.read(day(8)).table.gate_of("mail") == WordGate(0.08, day(5) + timedelta(days=7))
    fb33.path(day(5)).write_text(full_fb5_33, encoding="utf-8")
    lw33.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
    refresh(lane33, 9, 9)
    assert store33.read(day(9)).table.gate_of("mail") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store33.read_replay() is None

    # 34) 损坏 gate/D5 + D8 反向截断（model 负+option 已做 → 截断 option 已做），D9 恢复：不得复活误冷却
    sub34 = tmp_path / "corrupt_gate_d5_plus_reverse_truncation"
    log34 = said_log(sub34)
    fb34 = FeedbackLog(log34.root, lane=LANE)
    root34 = sub34 / "scene" / LANE
    weights34 = WeightStore(root34, lane=LANE, fallback_generations=3)
    store34 = GateStore(root34, lane=LANE)
    lw34 = LaneWeights(weights34, CONFIG, said=log34, feedback=fb34, gate=store34)
    lane34 = LaneGate(weights34, store34, CONFIG, RULES, said=log34, feedback=fb34)
    for n in range(1, 7):
        if n == 5:
            w5_34 = say(log34, "weekly", 5, (9, 0), (9, 5))
            _append_fb(fb34, w5_34, polarity="负", source="model", occurred=(9, 8), suffix="m")
            _append_fb(fb34, w5_34, polarity="已做", source="option", occurred=(9, 10), suffix="o")
        lw34.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane34, n, n)
    full_fb5_34 = fb34.path(day(5)).read_text(encoding="utf-8")
    store34.path(day(5)).write_text("{", encoding="utf-8")
    lw34.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    refresh(lane34, 7, 7)
    fb34.path(day(5)).write_text(full_fb5_34.splitlines(keepends=True)[0], encoding="utf-8")
    lw34.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    run8_34 = refresh(lane34, 8, 8)
    assert run8_34.said_failed_days >= 1
    assert store34.read_replay() is not None and store34.read_replay().from_day == day(5)  # type: ignore[union-attr]
    assert store34.read(day(8)).table.gate_of("weekly") == WordGate(0.0, None)
    fb34.path(day(5)).write_text(full_fb5_34, encoding="utf-8")
    lw34.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
    refresh(lane34, 9, 9)
    assert store34.read(day(9)).table.gate_of("weekly") == WordGate(0.0, None)
    assert store34.read_replay() is None

    # 35) 损坏 gate/D5 + D8 反馈 EIO（而非缺失），D9 恢复：D8 不得用空反馈覆写 D5，D9 白天仍保持 SILENT
    sub35 = tmp_path / "corrupt_gate_d5_plus_d8_feedback_eio_keeps_d9_daytime_silent"
    log35 = said_log(sub35)
    fb35 = FeedbackLog(log35.root, lane=LANE)
    root35 = sub35 / "scene" / LANE
    weights35 = WeightStore(root35, lane=LANE, fallback_generations=3)
    store35 = GateStore(root35, lane=LANE)
    lw35 = LaneWeights(weights35, CONFIG, said=log35, feedback=fb35, gate=store35)
    lane35 = LaneGate(weights35, store35, CONFIG, RULES, said=log35, feedback=fb35)
    for n in range(1, 7):
        if n == 5:
            w5_35 = say(log35, "weekly", 5, (9, 0), (9, 5))
            _append_fb(fb35, w5_35, polarity="负", source="option", occurred=(9, 10))
        lw35.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane35, n, n)
    saved_fb5_35 = fb35.path(day(5)).read_bytes()
    store35.path(day(5)).write_text("{", encoding="utf-8")
    lw35.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    refresh(lane35, 7, 7)
    fb35.path(day(5)).unlink()
    fb35.path(day(5)).mkdir()
    lw35.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    run8_35 = refresh(lane35, 8, 8)
    assert run8_35.said_failed_days >= 1
    assert store35.read_replay() is not None and store35.read_replay().from_day == day(5)  # type: ignore[union-attr]
    assert store35.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert (
        judge_open_segment(
            RULES, store35.read(day(8)).table, "weekly", 20, [(at(day(9), 11), 0.99)], 0, day=day(9)
        ).verdict
        is Verdict.SILENT
    )
    fb35.path(day(5)).rmdir()
    fb35.path(day(5)).write_bytes(saved_fb5_35)
    lw35.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
    refresh(lane35, 9, 9)
    assert store35.read(day(9)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store35.read_replay() is None

    # 36) D5 weekly 已拒绝，D6 刷新期间第 4 次 GateStore.read(D5) 遇单次 EIO：单次刷新缓存避免前序中途消失，D6–D12 保持冷却
    sub36 = tmp_path / "oneshot_eio_on_fourth_read_of_d5"
    log36 = said_log(sub36)
    fb36 = FeedbackLog(log36.root, lane=LANE)
    root36 = sub36 / "scene" / LANE
    weights36 = WeightStore(root36, lane=LANE, fallback_generations=3)
    store36 = GateStore(root36, lane=LANE)
    lw36 = LaneWeights(weights36, CONFIG, said=log36, feedback=fb36, gate=store36)
    lane36 = LaneGate(weights36, store36, CONFIG, RULES, said=log36, feedback=fb36)
    for n in range(1, 6):
        if n == 5:
            w5_36 = say(log36, "weekly", 5, (9, 0), (9, 5))
            _append_fb(fb36, w5_36, polarity="负", source="option", occurred=(9, 10))
        lw36.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane36, n, n)
    lw36.refresh(history(6, LANE), ConceptSet(()), LocalCalendar(), through=day(6))
    real_read36 = store36.read
    d5_calls = 0

    def fail_fourth_d5(d: date, _real=real_read36):
        nonlocal d5_calls
        if d == day(5):
            d5_calls += 1
            if d5_calls == 4:
                raise OSError(_errno.EIO, "Input/output error", str(d))
        return _real(d)

    monkeypatch.setattr(store36, "read", fail_fourth_d5)
    refresh(lane36, 6, 6)
    monkeypatch.setattr(store36, "read", real_read36)
    assert d5_calls == 1
    assert store36.read(day(6)).previous == day(5)
    assert store36.read(day(6)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert (
        judge_open_segment(
            RULES, store36.read(day(6)).table, "weekly", 20, [(at(day(7), 11), 0.99)], 0, day=day(7)
        ).verdict
        is Verdict.SILENT
    )

    # 37) D6 反馈 EIO 建立 D6 检查点（旧 D5 基线），D5 迟到拒绝在 D7 遇 .replay.json 单次 EIO 时已更新盘上 D5，D8 恢复不得用过期检查点回滚 D5 拒绝
    sub37 = tmp_path / "stale_checkpoint_must_not_rollback_updated_d5"
    log37 = said_log(sub37)
    fb37 = FeedbackLog(log37.root, lane=LANE)
    root37 = sub37 / "scene" / LANE
    weights37 = WeightStore(root37, lane=LANE, fallback_generations=3)
    store37 = GateStore(root37, lane=LANE)
    lw37 = LaneWeights(weights37, CONFIG, said=log37, feedback=fb37, gate=store37)
    lane37 = LaneGate(weights37, store37, CONFIG, RULES, said=log37, feedback=fb37)
    for n in range(1, 6):
        if n == 5:
            w5_37 = say(log37, "weekly", 5, (9, 0), (9, 5))
        lw37.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane37, n, n)
    say(log37, "mail", 6, (8, 10), (8, 12))
    fb37.path(day(6)).mkdir(parents=True)
    lw37.refresh(history(6, LANE), ConceptSet(()), LocalCalendar(), through=day(6))
    refresh(lane37, 6, 6)
    assert store37.read_replay() is not None and store37.read_replay().from_day == day(6)  # type: ignore[union-attr]
    fb37.path(day(6)).rmdir()
    _append_fb(fb37, w5_37, polarity="负", source="option", occurred=(9, 10))
    lw37.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    real_read_replay37 = store37._read_replay_file

    def fail_replay_once_37(_p: Path):
        raise OSError(_errno.EIO, "Input/output error", str(store37.replay_path()))

    monkeypatch.setattr(store37, "_read_replay_file", fail_replay_once_37)
    refresh(lane37, 7, 7)
    monkeypatch.setattr(store37, "_read_replay_file", real_read_replay37)
    assert store37.read(day(7)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    lw37.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    refresh(lane37, 8, 8)
    assert store37.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store37.read_replay() is None
    assert (
        judge_open_segment(
            RULES, store37.read(day(8)).table, "weekly", 20, [(at(day(9), 11), 0.99)], 0, day=day(9)
        ).verdict
        is Verdict.SILENT
    )

    # 38) 组合 Case 33/34/35 + D8 期间对 gate/D6 的第 1 次或第 3 次读盘注 EIO：缓存与后继 EIO 故障关闭均保住检查点与冷却
    for fail_on_call in (1, 3):
        for variant in ("forward", "reverse", "eio"):
            sub38 = tmp_path / f"successor_d6_eio_{variant}_call{fail_on_call}"
            log38 = said_log(sub38)
            fb38 = FeedbackLog(log38.root, lane=LANE)
            root38 = sub38 / "scene" / LANE
            weights38 = WeightStore(root38, lane=LANE, fallback_generations=3)
            store38 = GateStore(root38, lane=LANE)
            rules38 = rules(daily_limit=2) if variant == "forward" else RULES
            lw38 = LaneWeights(weights38, CONFIG, said=log38, feedback=fb38, gate=store38)
            lane38 = LaneGate(weights38, store38, CONFIG, rules38, said=log38, feedback=fb38)
            for n in range(1, 7):
                if n == 5:
                    if variant == "forward":
                        m_a = SaidLine(
                            f"session.{day(5):%Y%m%d}.mail.2", "mail", day(5), at(day(5), 7, 0), at(day(5), 7, 2)
                        )
                        log38.append(m_a)
                        _append_fb(fb38, m_a, polarity="负", source="model", occurred=(7, 4), suffix="m")
                        _append_fb(fb38, m_a, polarity="已做", source="option", occurred=(7, 5), suffix="o")
                        m_b = say(log38, "mail", 5, (8, 10), (8, 12))
                        _append_fb(fb38, m_b, polarity="负", source="option", occurred=(8, 15), suffix="b")
                    elif variant == "reverse":
                        w_r = say(log38, "weekly", 5, (9, 0), (9, 5))
                        _append_fb(fb38, w_r, polarity="负", source="model", occurred=(9, 8), suffix="m")
                        _append_fb(fb38, w_r, polarity="已做", source="option", occurred=(9, 10), suffix="o")
                    else:
                        w_e = say(log38, "weekly", 5, (9, 0), (9, 5))
                        _append_fb(fb38, w_e, polarity="负", source="option", occurred=(9, 10))
                lw38.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
                refresh(lane38, n, n)
            full_fb5_38 = fb38.path(day(5)).read_bytes()
            store38.path(day(5)).write_text("{", encoding="utf-8")
            lw38.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
            refresh(lane38, 7, 7)
            if variant == "forward":
                fb38.path(day(5)).write_text(
                    "".join(full_fb5_38.decode("utf-8").splitlines(keepends=True)[:2]), encoding="utf-8"
                )
            elif variant == "reverse":
                fb38.path(day(5)).write_text(
                    full_fb5_38.decode("utf-8").splitlines(keepends=True)[0], encoding="utf-8"
                )
            else:
                fb38.path(day(5)).unlink()
                fb38.path(day(5)).mkdir()
            lw38.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
            real_read38 = store38.read
            d6_calls_38 = 0

            def fail_d6_38(d: date, _real=real_read38, _target=fail_on_call):
                nonlocal d6_calls_38
                if d == day(6):
                    d6_calls_38 += 1
                    if d6_calls_38 == _target:
                        raise OSError(_errno.EIO, "Input/output error", str(d))
                return _real(d)

            monkeypatch.setattr(store38, "read", fail_d6_38)
            run8_38 = refresh(lane38, 8, 8)
            monkeypatch.setattr(store38, "read", real_read38)
            assert run8_38.said_failed_days >= 1
            assert store38.read_replay() is not None and store38.read_replay().from_day == day(5)  # type: ignore[union-attr]
            target_word = "mail" if variant == "forward" else "weekly"
            expected_gate = WordGate(0.0, None) if variant == "reverse" else WordGate(0.08, day(5) + timedelta(days=7))
            expected_verdict = Verdict.SAY if variant == "reverse" else Verdict.SILENT
            assert store38.read(day(8)).table.gate_of(target_word) == expected_gate
            assert (
                judge_open_segment(
                    rules38, store38.read(day(8)).table, target_word, 20, [(at(day(9), 11), 0.99)], 0, day=day(9)
                ).verdict
                is expected_verdict
            )
            if variant == "eio":
                fb38.path(day(5)).rmdir()
            fb38.path(day(5)).write_bytes(full_fb5_38)
            lw38.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
            refresh(lane38, 9, 9)
            assert store38.read(day(9)).table.gate_of(target_word) == expected_gate
            assert store38.read_replay() is None

    # 39) D5（最新门禁日）在 D6 首次 read(D5) 遇 EIO（分别叠加 D5 反馈截断至 D8 或临时关闭预测层）：D6 不覆写 D5，D7–D12 保持 SILENT
    for mode39 in ("truncate", "disabled"):
        sub39 = tmp_path / f"first_read_eio_latest_d5_{mode39}"
        log39 = said_log(sub39)
        fb39 = FeedbackLog(log39.root, lane=LANE)
        root39 = sub39 / "scene" / LANE
        weights39 = WeightStore(root39, lane=LANE, fallback_generations=3)
        store39 = GateStore(root39, lane=LANE)
        lw39_on = LaneWeights(weights39, CONFIG, said=log39, feedback=fb39, gate=store39)
        lane39_on = LaneGate(weights39, store39, CONFIG, RULES, said=log39, feedback=fb39)
        for n in range(1, 6):
            if n == 5:
                w5_39 = say(log39, "weekly", 5, (9, 0), (9, 5))
                _append_fb(fb39, w5_39, polarity="负", source="option", occurred=(9, 10))
            lw39_on.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
            refresh(lane39_on, n, n)
        saved_fb5_39 = fb39.path(day(5)).read_bytes()
        old_g5_39 = store39.path(day(5)).read_bytes()
        lw_cur = LaneWeights(weights39, CONFIG, gate=store39) if mode39 == "disabled" else lw39_on
        lane_cur = LaneGate(weights39, store39, CONFIG, RULES) if mode39 == "disabled" else lane39_on
        if mode39 == "truncate":
            fb39.path(day(5)).write_bytes(b"")
        lw_cur.refresh(history(6, LANE), ConceptSet(()), LocalCalendar(), through=day(6))
        real_read39 = store39.read

        def fail_d5_first(d: date, _real=real_read39):
            if d == day(5):
                raise OSError(_errno.EIO, "Input/output error", str(d))
            return _real(d)

        monkeypatch.setattr(store39, "read", fail_d5_first)
        run6_39 = refresh(lane_cur, 6, 6)
        monkeypatch.setattr(store39, "read", real_read39)
        assert run6_39.said_failed_days >= 1
        assert store39.path(day(5)).read_bytes() == old_g5_39
        lw_cur.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
        refresh(lane_cur, 7, 7)
        assert store39.read(day(7)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
        fb39.path(day(5)).write_bytes(saved_fb5_39)
        for n in (8, 9, 10, 11):
            lw39_on.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
            refresh(lane39_on, n, n)
            assert store39.read(day(n)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
            assert (
                judge_open_segment(
                    RULES, store39.read(day(n)).table, "weekly", 20, [(at(day(n + 1), 11), 0.99)], 0, day=day(n + 1)
                ).verdict
                is Verdict.SILENT
            )

    # 40) Case 37 叠加 D8 恢复时 read(D5) 遇单次 EIO：D8 暂停回放不回滚 D6–D7，D9 白天仍 SILENT，D9 夜间完好收口
    sub40 = tmp_path / "stale_checkpoint_plus_d8_base_eio"
    log40 = said_log(sub40)
    fb40 = FeedbackLog(log40.root, lane=LANE)
    root40 = sub40 / "scene" / LANE
    weights40 = WeightStore(root40, lane=LANE, fallback_generations=3)
    store40 = GateStore(root40, lane=LANE)
    lw40 = LaneWeights(weights40, CONFIG, said=log40, feedback=fb40, gate=store40)
    lane40 = LaneGate(weights40, store40, CONFIG, RULES, said=log40, feedback=fb40)
    for n in range(1, 6):
        if n == 5:
            w5_40 = say(log40, "weekly", 5, (9, 0), (9, 5))
        lw40.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane40, n, n)
    say(log40, "mail", 6, (8, 10), (8, 12))
    fb40.path(day(6)).mkdir(parents=True)
    lw40.refresh(history(6, LANE), ConceptSet(()), LocalCalendar(), through=day(6))
    refresh(lane40, 6, 6)
    fb40.path(day(6)).rmdir()
    _append_fb(fb40, w5_40, polarity="负", source="option", occurred=(9, 10))
    lw40.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    real_rr40 = store40._read_replay_file
    monkeypatch.setattr(store40, "_read_replay_file", lambda _p: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO")))
    refresh(lane40, 7, 7)
    monkeypatch.setattr(store40, "_read_replay_file", real_rr40)
    lw40.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    real_read40 = store40.read

    def fail_base_d5(d: date, _real=real_read40):
        if d == day(5):
            raise OSError(_errno.EIO, "Input/output error", str(d))
        return _real(d)

    monkeypatch.setattr(store40, "read", fail_base_d5)
    run8_40 = refresh(lane40, 8, 8)
    monkeypatch.setattr(store40, "read", real_read40)
    assert run8_40.said_failed_days >= 1
    assert store40.read_replay() is not None and store40.read_replay().from_day == day(5)  # type: ignore[union-attr]
    latest_before_d9 = store40.latest()
    assert latest_before_d9 is not None and latest_before_d9.table.gate_of("weekly") == WordGate(
        0.08, day(5) + timedelta(days=7)
    )
    assert (
        judge_open_segment(RULES, latest_before_d9.table, "weekly", 20, [(at(day(9), 11), 0.99)], 0, day=day(9)).verdict
        is Verdict.SILENT
    )
    lw40.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
    refresh(lane40, 9, 9)
    assert store40.read(day(9)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store40.read_replay() is None

    # 41) D6 检查点存在期间，D7 同时遇 .replay.json EIO 与 D5 反馈 EIO，D8 前均恢复：旁路检查点记录 D5 并取 min(D6,D5)=D5，保住 W4 与 D5 拒绝
    sub41 = tmp_path / "d6_checkpoint_plus_d7_replay_eio_and_d5_fb_eio"
    log41 = said_log(sub41)
    fb41 = FeedbackLog(log41.root, lane=LANE)
    root41 = sub41 / "scene" / LANE
    weights41 = WeightStore(root41, lane=LANE, fallback_generations=3)
    store41 = GateStore(root41, lane=LANE)
    lw41 = LaneWeights(weights41, CONFIG, said=log41, feedback=fb41, gate=store41)
    lane41 = LaneGate(weights41, store41, CONFIG, RULES, said=log41, feedback=fb41)
    for n in range(1, 6):
        if n == 5:
            w5_41 = say(log41, "weekly", 5, (9, 0), (9, 5))
        lw41.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane41, n, n)
    say(log41, "mail", 6, (8, 10), (8, 12))
    fb41.path(day(6)).mkdir(parents=True)
    lw41.refresh(history(6, LANE), ConceptSet(()), LocalCalendar(), through=day(6))
    refresh(lane41, 6, 6)
    fb41.path(day(6)).rmdir()
    _append_fb(fb41, w5_41, polarity="负", source="option", occurred=(9, 10))
    fb5_saved_41 = fb41.path(day(5)).read_bytes()
    fb41.path(day(5)).unlink()
    fb41.path(day(5)).mkdir()
    lw41.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    real_rr41 = store41._read_replay_file
    monkeypatch.setattr(store41, "_read_replay_file", lambda _p: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO")))
    refresh(lane41, 7, 7)
    monkeypatch.setattr(store41, "_read_replay_file", real_rr41)
    assert store41.read_replay() is not None and store41.read_replay().from_day == day(5)  # type: ignore[union-attr]
    fb41.path(day(5)).rmdir()
    fb41.path(day(5)).write_bytes(fb5_saved_41)
    lw41.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    assert day(4) in weights41.days()
    refresh(lane41, 8, 8)
    assert store41.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store41.read_replay() is None

    # 42) 仅有首份权重 D7、首份门禁 D8（含拒绝），D9 刷新时 read(D8) 遇单次 EIO：D9 不得空表起步，D10 白天仍 SILENT，D10 夜间挂接 D8
    sub42 = tmp_path / "only_first_gate_d8_eio_during_d9"
    log42 = said_log(sub42)
    fb42 = FeedbackLog(log42.root, lane=LANE)
    root42 = sub42 / "scene" / LANE
    weights42 = WeightStore(root42, lane=LANE, fallback_generations=3)
    store42 = GateStore(root42, lane=LANE)
    lw42 = LaneWeights(weights42, CONFIG, said=log42, feedback=fb42, gate=store42)
    lane42 = LaneGate(weights42, store42, CONFIG, RULES, said=log42, feedback=fb42)
    lw42.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    w8_42 = say(log42, "weekly", 8, (9, 0), (9, 5))
    _append_fb(fb42, w8_42, polarity="负", source="option", occurred=(9, 10))
    lw42.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    refresh(lane42, 8, 8)
    assert store42.days() == (day(8),)
    lw42.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
    real_read42 = store42.read

    def fail_only_d8(d: date, _real=real_read42):
        if d == day(8):
            raise OSError(_errno.EIO, "Input/output error", str(d))
        return _real(d)

    monkeypatch.setattr(store42, "read", fail_only_d8)
    run9_42 = refresh(lane42, 9, 9)
    monkeypatch.setattr(store42, "read", real_read42)
    assert run9_42.said_failed_days >= 1
    assert store42.days() == (day(8),)
    latest_d10 = store42.latest()
    assert latest_d10 is not None and latest_d10.table.gate_of("weekly") == WordGate(0.08, day(8) + timedelta(days=7))
    assert (
        judge_open_segment(RULES, latest_d10.table, "weekly", 20, [(at(day(10), 11), 0.99)], 0, day=day(10)).verdict
        is Verdict.SILENT
    )
    lw42.refresh(history(10, LANE), ConceptSet(()), LocalCalendar(), through=day(10))
    refresh(lane42, 10, 10)
    assert store42.read(day(9)).previous == day(8)
    assert store42.read(day(10)).table.gate_of("weekly") == WordGate(0.08, day(8) + timedelta(days=7))
    assert store42.read_replay() is None

    # 43) D1..D6 已结算，D5 迟到拒绝，D7 读最新 gate/D6 遇 EIO：提前返回必须连带将窗边 D5 钉入检查点，D8 保 W4 并补齐 D5 拒绝
    sub43 = tmp_path / "newest_d6_eio_during_d7_pins_window_edge_d5"
    log43 = said_log(sub43)
    fb43 = FeedbackLog(log43.root, lane=LANE)
    root43 = sub43 / "scene" / LANE
    weights43 = WeightStore(root43, lane=LANE, fallback_generations=3)
    store43 = GateStore(root43, lane=LANE)
    lw43 = LaneWeights(weights43, CONFIG, said=log43, feedback=fb43, gate=store43)
    lane43 = LaneGate(weights43, store43, CONFIG, RULES, said=log43, feedback=fb43)
    for n in range(1, 7):
        if n == 5:
            w5_43 = say(log43, "weekly", 5, (9, 0), (9, 5))
        lw43.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane43, n, n)
    _append_fb(fb43, w5_43, polarity="负", source="option", occurred=(9, 10))
    lw43.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    real_read43 = store43.read
    monkeypatch.setattr(
        store43,
        "read",
        lambda d, _real=real_read43: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO")) if d == day(6) else _real(d),
    )
    refresh(lane43, 7, 7)
    monkeypatch.setattr(store43, "read", real_read43)
    assert store43.read_replay() is not None and store43.read_replay().from_day == day(5)  # type: ignore[union-attr]
    lw43.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    assert day(4) in weights43.days()
    refresh(lane43, 8, 8)
    assert store43.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store43.read_replay() is None

    # 44) D6 检查点存在 + D5 迟到拒绝，D7 遇 gate/D5 EIO：base-read 提前返回不得丢弃 D5 探测失败，D8 保 W4 并补齐 D5 拒绝
    sub44 = tmp_path / "d6_checkpoint_base_d5_eio_during_d7"
    log44 = said_log(sub44)
    fb44 = FeedbackLog(log44.root, lane=LANE)
    root44 = sub44 / "scene" / LANE
    weights44 = WeightStore(root44, lane=LANE, fallback_generations=3)
    store44 = GateStore(root44, lane=LANE)
    lw44 = LaneWeights(weights44, CONFIG, said=log44, feedback=fb44, gate=store44)
    lane44 = LaneGate(weights44, store44, CONFIG, RULES, said=log44, feedback=fb44)
    for n in range(1, 6):
        if n == 5:
            w5_44 = say(log44, "weekly", 5, (9, 0), (9, 5))
        lw44.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane44, n, n)
    say(log44, "mail", 6, (8, 10), (8, 12))
    fb44.path(day(6)).mkdir(parents=True)
    lw44.refresh(history(6, LANE), ConceptSet(()), LocalCalendar(), through=day(6))
    refresh(lane44, 6, 6)
    fb44.path(day(6)).rmdir()
    _append_fb(fb44, w5_44, polarity="负", source="option", occurred=(9, 10))
    lw44.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    real_read44 = store44.read
    monkeypatch.setattr(
        store44,
        "read",
        lambda d, _real=real_read44: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO")) if d == day(5) else _real(d),
    )
    refresh(lane44, 7, 7)
    monkeypatch.setattr(store44, "read", real_read44)
    assert store44.read_replay() is not None and store44.read_replay().from_day == day(5)  # type: ignore[union-attr]
    lw44.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    assert day(4) in weights44.days()
    refresh(lane44, 8, 8)
    assert store44.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store44.read_replay() is None

    # 45) Case 41 变体：D7 探测阶段 D5 反馈可读但结算循环内 D5 反馈失败叠加检查点 EIO，仍通过按日旁路文件保住 D5 检查点
    sub45 = tmp_path / "probe_ok_loop_fail_plus_checkpoint_eio"
    log45 = said_log(sub45)
    fb45 = FeedbackLog(log45.root, lane=LANE)
    root45 = sub45 / "scene" / LANE
    weights45 = WeightStore(root45, lane=LANE, fallback_generations=3)
    store45 = GateStore(root45, lane=LANE)
    lw45 = LaneWeights(weights45, CONFIG, said=log45, feedback=fb45, gate=store45)
    lane45 = LaneGate(weights45, store45, CONFIG, RULES, said=log45, feedback=fb45)
    for n in range(1, 6):
        if n == 5:
            w5_45 = say(log45, "weekly", 5, (9, 0), (9, 5))
        lw45.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane45, n, n)
    say(log45, "mail", 6, (8, 10), (8, 12))
    fb45.path(day(6)).mkdir(parents=True)
    lw45.refresh(history(6, LANE), ConceptSet(()), LocalCalendar(), through=day(6))
    refresh(lane45, 6, 6)
    fb45.path(day(6)).rmdir()
    _append_fb(fb45, w5_45, polarity="负", source="option", occurred=(9, 10))
    lw45.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    from habitus.runtime import said_days as _said_days

    real_rr45 = store45._read_replay_file
    real_fb_read45 = _said_days._read_feedback_day
    d5_fb_reads = 0

    def fail_second_fb5(log_arg, d: date, _real=real_fb_read45):
        nonlocal d5_fb_reads
        if d == day(5):
            d5_fb_reads += 1
            if d5_fb_reads == 2:
                return {}, OSError(_errno.EIO, "Input/output error", str(d))
        return _real(log_arg, d)

    monkeypatch.setattr(
        store45, "_read_replay_file", lambda _p: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO"))
    )
    monkeypatch.setattr(_said_days, "_read_feedback_day", fail_second_fb5)
    refresh(lane45, 7, 7)
    monkeypatch.setattr(store45, "_read_replay_file", real_rr45)
    monkeypatch.setattr(_said_days, "_read_feedback_day", real_fb_read45)
    assert store45.read_replay() is not None and store45.read_replay().from_day == day(5)  # type: ignore[union-attr]
    lw45.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    assert day(4) in weights45.days()
    refresh(lane45, 8, 8)
    assert store45.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    assert store45.read_replay() is None

    # 46 & 47) 按日旁路检查点抗叠加故障：(a) D8 读 D5 旁路遇 EIO 叠 D6 反馈 EIO 绝不覆写 D5 旁路；(b) 主检查点字节损坏时仍读出 D5 旁路恢复冷却
    for mode46 in ("sidecar_eio", "bad_primary"):
        sub46 = tmp_path / f"per_day_sidecar_resilience_{mode46}"
        log46 = said_log(sub46)
        fb46 = FeedbackLog(log46.root, lane=LANE)
        root46 = sub46 / "scene" / LANE
        weights46 = WeightStore(root46, lane=LANE, fallback_generations=3)
        store46 = GateStore(root46, lane=LANE)
        lw46 = LaneWeights(weights46, CONFIG, said=log46, feedback=fb46, gate=store46)
        lane46 = LaneGate(weights46, store46, CONFIG, RULES, said=log46, feedback=fb46)
        for n in range(1, 6):
            if n == 5:
                w5_46 = say(log46, "weekly", 5, (9, 0), (9, 5))
            lw46.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
            refresh(lane46, n, n)
        say(log46, "mail", 6, (8, 10), (8, 12))
        fb46.path(day(6)).mkdir(parents=True)
        lw46.refresh(history(6, LANE), ConceptSet(()), LocalCalendar(), through=day(6))
        refresh(lane46, 6, 6)
        fb46.path(day(6)).rmdir()
        _append_fb(fb46, w5_46, polarity="负", source="option", occurred=(9, 10))
        fb5_saved_46 = fb46.path(day(5)).read_bytes()
        fb46.path(day(5)).unlink()
        fb46.path(day(5)).mkdir()
        lw46.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
        real_rr46 = store46._read_replay_file
        monkeypatch.setattr(
            store46, "_read_replay_file", lambda _p: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO"))
        )
        refresh(lane46, 7, 7)
        monkeypatch.setattr(store46, "_read_replay_file", real_rr46)
        assert store46.replay_day_path(day(5)).exists()
        fb46.path(day(5)).rmdir()
        fb46.path(day(5)).write_bytes(fb5_saved_46)
        if mode46 == "sidecar_eio":
            fb46.path(day(6)).mkdir(parents=True)
            lw46.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
            real_read_rf46 = store46._read_replay_file
            d5_sidecar = store46.replay_day_path(day(5))

            def block_d5_sidecar(p: Path, _real=real_read_rf46, _target=d5_sidecar):
                if p == _target:
                    raise OSError(_errno.EIO, "EIO", str(p))
                return _real(p)

            monkeypatch.setattr(store46, "_read_replay_file", block_d5_sidecar)
            refresh(lane46, 8, 8)
            monkeypatch.setattr(store46, "_read_replay_file", real_read_rf46)
            assert store46.read_replay() is not None and store46.read_replay().from_day == day(5)  # type: ignore[union-attr]
            fb46.path(day(6)).rmdir()
            lw46.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
            assert day(4) in weights46.days()
            refresh(lane46, 9, 9)
            assert store46.read(day(9)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
            assert store46.read_replay() is None
        else:
            store46.replay_path().write_text("{", encoding="utf-8")
            lw46.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
            assert day(4) in weights46.days()
            run8_46 = refresh(lane46, 8, 8)
            assert run8_46.said_failed_days >= 1
            assert store46.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
            assert (
                judge_open_segment(
                    RULES, store46.read(day(8)).table, "weekly", 20, [(at(day(9), 11), 0.99)], 0, day=day(9)
                ).verdict
                is Verdict.SILENT
            )

    # 48) P1-1（主检查点与按日旁路双变体）：D7 立 D5 检查点，D8 新增 D6 拒绝且 D5 检查点仅首次读盘遇 EIO；
    # D8 只回放 D6..D8 后绝不得误删恢复可读的 D5 检查点，D9 保 W4 并找回 D5 拒绝，D10 为 SILENT
    for kind48 in ("primary", "sidecar"):
        sub48 = tmp_path / f"oneshot_eio_checkpoint_recovery_must_not_clear_earlier_{kind48}"
        log48 = said_log(sub48)
        fb48 = FeedbackLog(log48.root, lane=LANE)
        root48 = sub48 / "scene" / LANE
        weights48 = WeightStore(root48, lane=LANE, fallback_generations=3)
        store48 = GateStore(root48, lane=LANE)
        lw48 = LaneWeights(weights48, CONFIG, said=log48, feedback=fb48, gate=store48)
        lane48 = LaneGate(weights48, store48, CONFIG, RULES, said=log48, feedback=fb48)
        for n in range(1, 7):
            if n == 5:
                w5_48 = say(log48, "weekly", 5, (9, 0), (9, 5))
            if n == 6:
                m6_48 = say(log48, "mail", 6, (8, 10), (8, 12))
            lw48.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
            refresh(lane48, n, n)
            lane48.prune(day(n), kept_days=366)
        _append_fb(fb48, w5_48, polarity="负", source="option", occurred=(9, 10))
        fb5_saved_48 = fb48.path(day(5)).read_bytes()
        fb48.path(day(5)).unlink()
        fb48.path(day(5)).mkdir()
        lw48.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
        if kind48 == "sidecar":
            real_rr48 = store48._read_replay_file
            monkeypatch.setattr(
                store48, "_read_replay_file", lambda _p: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO"))
            )
            refresh(lane48, 7, 7)
            monkeypatch.setattr(store48, "_read_replay_file", real_rr48)
            target_ckpt48 = store48.replay_day_path(day(5))
        else:
            refresh(lane48, 7, 7)
            target_ckpt48 = store48.replay_path()
        lane48.prune(day(7), kept_days=366)
        assert target_ckpt48.exists()
        assert store48.read_replay() is not None and store48.read_replay().from_day == day(5)  # type: ignore[union-attr]
        fb48.path(day(5)).rmdir()
        fb48.path(day(5)).write_bytes(fb5_saved_48)
        _append_fb(fb48, m6_48, polarity="负", source="option", occurred=(8, 15))
        lw48.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
        real_read_rf48 = store48._read_replay_file
        d5_ckpt_reads = 0

        def fail_first_d5_ckpt(p: Path, _real=real_read_rf48, _target=target_ckpt48):
            nonlocal d5_ckpt_reads
            if p == _target:
                d5_ckpt_reads += 1
                if d5_ckpt_reads == 1:
                    raise OSError(_errno.EIO, "Input/output error", str(p))
            return _real(p)

        monkeypatch.setattr(store48, "_read_replay_file", fail_first_d5_ckpt)
        run8_48 = refresh(lane48, 8, 8)
        monkeypatch.setattr(store48, "_read_replay_file", real_read_rf48)
        lane48.prune(day(8), kept_days=366)
        assert d5_ckpt_reads == 2 and run8_48.said_failed_days >= 1
        assert target_ckpt48.exists()
        assert store48.read_replay() is not None and store48.read_replay().from_day == day(5)  # type: ignore[union-attr]
        lw48.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
        assert day(4) in weights48.days()
        refresh(lane48, 9, 9)
        lane48.prune(day(9), kept_days=366)
        assert store48.read_replay() is None
        assert store48.read(day(9)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
        assert store48.read(day(9)).table.gate_of("mail") == WordGate(0.08, day(6) + timedelta(days=7))
        assert (
            judge_open_segment(
                RULES, store48.read(day(9)).table, "weekly", 20, [(at(day(10), 11), 0.99)], 0, day=day(10)
            ).verdict
            is Verdict.SILENT
        )

    # 49) P1-2（含 D1..D4 历史与 D5 为首份门禁双变体）：D5 迟到拒绝，D7 暂时移走 gate/D5 叠加读 gate/D6 遇 EIO；
    # D7 提前返回必须钉住 D5 检查点，D8 恢复文件后保 W4 并补齐 D5 拒绝，D10 为 SILENT
    for start49 in (1, 5):
        sub49 = tmp_path / f"missing_d5_plus_newest_d6_eio_start{start49}"
        log49 = said_log(sub49)
        fb49 = FeedbackLog(log49.root, lane=LANE)
        root49 = sub49 / "scene" / LANE
        weights49 = WeightStore(root49, lane=LANE, fallback_generations=3)
        store49 = GateStore(root49, lane=LANE)
        lw49 = LaneWeights(weights49, CONFIG, said=log49, feedback=fb49, gate=store49)
        lane49 = LaneGate(weights49, store49, CONFIG, RULES, said=log49, feedback=fb49)
        if start49 == 5:
            lw49.refresh(history(4, LANE), ConceptSet(()), LocalCalendar(), through=day(4))
        for n in range(start49, 7):
            if n == 5:
                w5_49 = say(log49, "weekly", 5, (9, 0), (9, 5))
            lw49.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
            refresh(lane49, n, n)
            lane49.prune(day(n), kept_days=366)
        _append_fb(fb49, w5_49, polarity="负", source="option", occurred=(9, 10))
        saved_g5_49 = store49.path(day(5)).read_bytes()
        store49.path(day(5)).unlink()
        lw49.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
        real_read49 = store49.read
        monkeypatch.setattr(
            store49,
            "read",
            lambda d, _real=real_read49: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO")) if d == day(6) else _real(d),
        )
        run7_49 = refresh(lane49, 7, 7)
        monkeypatch.setattr(store49, "read", real_read49)
        lane49.prune(day(7), kept_days=366)
        assert run7_49.said_failed_days >= 1
        assert store49.read_replay() is not None and store49.read_replay().from_day == day(5)  # type: ignore[union-attr]
        store49.path(day(5)).write_bytes(saved_g5_49)
        lw49.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
        assert day(4) in weights49.days()
        refresh(lane49, 8, 8)
        lane49.prune(day(8), kept_days=366)
        assert store49.read_replay() is None
        assert store49.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
        lw49.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
        refresh(lane49, 9, 9)
        assert (
            judge_open_segment(
                RULES, store49.read(day(9)).table, "weekly", 20, [(at(day(10), 11), 0.99)], 0, day=day(10)
            ).verdict
            is Verdict.SILENT
        )

    # 50) P1-2 同类场景：D7 同日重试时 gate/D7 完好、gate/D5 暂时移走且 gate/D6 字节损坏；D7 探针仍钉住 D5，D8 恢复后补齐拒绝
    sub50 = tmp_path / "d7_retry_missing_d5_and_corrupt_d6"
    log50 = said_log(sub50)
    fb50 = FeedbackLog(log50.root, lane=LANE)
    root50 = sub50 / "scene" / LANE
    weights50 = WeightStore(root50, lane=LANE, fallback_generations=3)
    store50 = GateStore(root50, lane=LANE)
    lw50 = LaneWeights(weights50, CONFIG, said=log50, feedback=fb50, gate=store50)
    lane50 = LaneGate(weights50, store50, CONFIG, RULES, said=log50, feedback=fb50)
    for n in range(1, 8):
        if n == 5:
            w5_50 = say(log50, "weekly", 5, (9, 0), (9, 5))
        lw50.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane50, n, n)
        lane50.prune(day(n), kept_days=366)
    _append_fb(fb50, w5_50, polarity="负", source="option", occurred=(9, 10))
    saved_g5_50 = store50.path(day(5)).read_bytes()
    saved_g6_50 = store50.path(day(6)).read_bytes()
    store50.path(day(5)).unlink()
    store50.path(day(6)).write_text("{corrupt", encoding="utf-8")
    run7_50 = refresh(lane50, 7, 7)
    assert run7_50.said_failed_days >= 1
    assert store50.read_replay() is not None and store50.read_replay().from_day == day(5)  # type: ignore[union-attr]
    store50.path(day(5)).write_bytes(saved_g5_50)
    store50.path(day(6)).write_bytes(saved_g6_50)
    lw50.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    assert day(4) in weights50.days()
    refresh(lane50, 8, 8)
    assert store50.read_replay() is None
    assert store50.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    lw50.refresh(history(9, LANE), ConceptSet(()), LocalCalendar(), through=day(9))
    refresh(lane50, 9, 9)
    assert (
        judge_open_segment(
            RULES, store50.read(day(9)).table, "weekly", 20, [(at(day(10), 11), 0.99)], 0, day=day(10)
        ).verdict
        is Verdict.SILENT
    )

    # 51) 倒退日期刷新与混合检查点：同时存在 <= yesterday 与 > yesterday 检查点（无论谁在主文件）时，
    # 绝不覆写或误删未来检查点；倒退重试建立 D6 旁路后再恢复仍保留 D8 检查点并在 D11 补齐 D8 拒绝
    for primary_future in (True, False):
        sub51m = tmp_path / f"mixed_active_and_future_checkpoint_primary_{primary_future}"
        log51m = said_log(sub51m)
        fb51m = FeedbackLog(log51m.root, lane=LANE)
        root51m = sub51m / "scene" / LANE
        weights51m = WeightStore(root51m, lane=LANE, fallback_generations=10)
        store51m = GateStore(root51m, lane=LANE)
        lw51m = LaneWeights(weights51m, CONFIG, said=log51m, feedback=fb51m, gate=store51m)
        lane51m = LaneGate(weights51m, store51m, CONFIG, RULES, said=log51m, feedback=fb51m)
        for n in range(1, 9):
            lw51m.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
            refresh(lane51m, n, n)
        cp5 = GateReplayState(
            lane=LANE,
            from_day=day(5),
            base_day=day(4),
            base_table=store51m.read(day(4)).table,
            old_base_table=store51m.read(day(4)).table,
        )
        cp8 = GateReplayState(
            lane=LANE,
            from_day=day(8),
            base_day=day(7),
            base_table=store51m.read(day(7)).table,
            old_base_table=store51m.read(day(7)).table,
        )
        if primary_future:
            store51m.write_replay(cp8)
            store51m.add_replay_checkpoint(cp5)
        else:
            store51m.write_replay(cp5)
            store51m.add_replay_checkpoint(cp8)
        refresh(lane51m, 7, 7)
        states51m, corrupt51m, io_err51m = store51m.read_replay_states()
        assert not corrupt51m and not io_err51m and [item.from_day for item in states51m] == [day(8)]

    sub51r = tmp_path / "rollback_retry_preserves_future_d8_checkpoint"
    log51r = said_log(sub51r)
    fb51r = FeedbackLog(log51r.root, lane=LANE)
    root51r = sub51r / "scene" / LANE
    weights51r = WeightStore(root51r, lane=LANE, fallback_generations=3)
    store51r = GateStore(root51r, lane=LANE)
    lw51r = LaneWeights(weights51r, CONFIG, said=log51r, feedback=fb51r, gate=store51r)
    lane51r = LaneGate(weights51r, store51r, CONFIG, RULES, said=log51r, feedback=fb51r)
    for n in range(1, 8):
        if n == 6:
            say(log51r, "mail", 6, (9, 0), (9, 5))
        lw51r.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane51r, n, n)
    w8_51r = say(log51r, "weekly", 8, (9, 0), (9, 5))
    lw51r.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    real_said_read51r = log51r.read
    monkeypatch.setattr(
        log51r,
        "read",
        lambda d, _real=real_said_read51r: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO"))
        if d == day(8)
        else _real(d),
    )
    refresh(lane51r, 8, 8)
    monkeypatch.setattr(log51r, "read", real_said_read51r)
    _append_fb(fb51r, w8_51r, polarity="负", source="option", occurred=(9, 10))
    monkeypatch.setattr(
        log51r,
        "read",
        lambda d, _real=real_said_read51r: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO"))
        if d == day(6)
        else _real(d),
    )
    refresh(lane51r, 7, 7)
    monkeypatch.setattr(log51r, "read", real_said_read51r)
    assert [s.from_day for s in store51r.read_replay_states()[0]] == [day(6), day(8)]
    refresh(lane51r, 7, 7)
    assert [s.from_day for s in store51r.read_replay_states()[0]] == [day(8)]
    lw51r.refresh(history(11, LANE), ConceptSet(()), LocalCalendar(), through=day(11))
    refresh(lane51r, 11, 11)
    assert store51r.read_replay() is None
    assert store51r.read(day(11)).table.gate_of("weekly") == WordGate(0.08, day(8) + timedelta(days=7))
    assert (
        judge_open_segment(
            RULES, store51r.read(day(11)).table, "weekly", 20, [(at(day(12), 11), 0.99)], 0, day=day(12)
        ).verdict
        is Verdict.SILENT
    )

    # 52) D7 重试时 gate/D5 缺失叠加 gate/D6（损坏/EIO/一并缺失）及 said/D6 EIO：仍必须扫出并钉住 D5，保 W4 与拒绝冷却
    for fault52 in ("bad", "eio", "gone"):
        sub52 = tmp_path / f"missing_d5_plus_d6_{fault52}_and_said_d6_eio"
        log52 = said_log(sub52)
        fb52 = FeedbackLog(log52.root, lane=LANE)
        root52 = sub52 / "scene" / LANE
        weights52 = WeightStore(root52, lane=LANE, fallback_generations=3)
        store52 = GateStore(root52, lane=LANE)
        lw52 = LaneWeights(weights52, CONFIG, said=log52, feedback=fb52, gate=store52)
        lane52 = LaneGate(weights52, store52, CONFIG, RULES, said=log52, feedback=fb52)
        for n in range(1, 8):
            if n == 5:
                w5_52 = say(log52, "weekly", 5, (9, 0), (9, 5))
            if n == 6:
                say(log52, "mail", 6, (9, 0), (9, 5))
            lw52.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
            refresh(lane52, n, n)
        _append_fb(fb52, w5_52, polarity="负", source="option", occurred=(9, 10))
        b5_52 = store52.path(day(5)).read_bytes()
        b6_52 = store52.path(day(6)).read_bytes()
        store52.path(day(5)).unlink()
        if fault52 == "bad":
            store52.path(day(6)).write_text("{bad", encoding="utf-8")
        elif fault52 == "gone":
            store52.path(day(6)).unlink()
        real_read52 = store52.read
        real_said52 = log52.read
        if fault52 == "eio":
            monkeypatch.setattr(
                store52,
                "read",
                lambda d, _real=real_read52: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO"))
                if d == day(6)
                else _real(d),
            )
        monkeypatch.setattr(
            log52,
            "read",
            lambda d, _real=real_said52: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO"))
            if d == day(6)
            else _real(d),
        )
        run7_52 = refresh(lane52, 7, 7)
        monkeypatch.setattr(store52, "read", real_read52)
        monkeypatch.setattr(log52, "read", real_said52)
        assert run7_52.said_failed_days >= 1
        assert store52.read_replay() is not None and store52.read_replay().from_day == day(5)  # type: ignore[union-attr]
        store52.path(day(5)).write_bytes(b5_52)
        store52.path(day(6)).write_bytes(b6_52)
        lw52.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
        assert day(4) in weights52.days()
        refresh(lane52, 8, 8)
        assert store52.read_replay() is None
        assert store52.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
        assert (
            judge_open_segment(
                RULES, store52.read(day(8)).table, "weekly", 20, [(at(day(9), 11), 0.99)], 0, day=day(9)
            ).verdict
            is Verdict.SILENT
        )

    # 53) 倒退日期刷新至 D5（存在后续 D6..D7）时 gate/D5 遇 EIO 或损坏叠加 fb/D5 缺失：不得用空反馈覆写 gate/D5
    for mode53 in ("eio", "corrupt"):
        sub53 = tmp_path / f"rollback_d5_{mode53}_plus_missing_fb5"
        log53 = said_log(sub53)
        fb53 = FeedbackLog(log53.root, lane=LANE)
        root53 = sub53 / "scene" / LANE
        weights53 = WeightStore(root53, lane=LANE, fallback_generations=3)
        store53 = GateStore(root53, lane=LANE)
        lw53 = LaneWeights(weights53, CONFIG, said=log53, feedback=fb53, gate=store53)
        lane53 = LaneGate(weights53, store53, CONFIG, RULES, said=log53, feedback=fb53)
        for n in range(1, 8):
            if n == 5:
                w5_53 = say(log53, "weekly", 5, (9, 0), (9, 5))
                _append_fb(fb53, w5_53, polarity="负", source="option", occurred=(9, 10))
            lw53.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
            refresh(lane53, n, n)
        g5_before53 = store53.path(day(5)).read_bytes()
        fb5_saved53 = fb53.path(day(5)).read_bytes()
        fb53.path(day(5)).unlink()
        if mode53 == "corrupt":
            store53.path(day(5)).write_text("{bad", encoding="utf-8")
        real_read53 = store53.read
        if mode53 == "eio":
            monkeypatch.setattr(
                store53,
                "read",
                lambda d, _real=real_read53: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO"))
                if d == day(5)
                else _real(d),
            )
        run5_53 = refresh(lane53, 5, 5)
        monkeypatch.setattr(store53, "read", real_read53)
        assert run5_53.said_failed_days >= 1
        if mode53 == "eio":
            assert store53.path(day(5)).read_bytes() == g5_before53
        else:
            assert store53.path(day(5)).read_text(encoding="utf-8") == "{bad"
        fb53.path(day(5)).write_bytes(fb5_saved53)
        lw53.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
        refresh(lane53, 8, 8)
        assert store53.read_replay() is None
        assert store53.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
        assert (
            judge_open_segment(
                RULES, store53.read(day(8)).table, "weekly", 20, [(at(day(9), 11), 0.99)], 0, day=day(9)
            ).verdict
            is Verdict.SILENT
        )

    # 54) gate/D6 损坏叠加 gate/D5 读盘 EIO 与 fb/D5 缺失：D6 发现比 latest(D4) 更新的 D5 遇 EIO 必须故障关闭，不得覆写 D5/D6
    sub54 = tmp_path / "corrupt_d6_plus_d5_eio_and_missing_fb5"
    log54 = said_log(sub54)
    fb54 = FeedbackLog(log54.root, lane=LANE)
    root54 = sub54 / "scene" / LANE
    weights54 = WeightStore(root54, lane=LANE, fallback_generations=3)
    store54 = GateStore(root54, lane=LANE)
    lw54 = LaneWeights(weights54, CONFIG, said=log54, feedback=fb54, gate=store54)
    lane54 = LaneGate(weights54, store54, CONFIG, RULES, said=log54, feedback=fb54)
    for n in range(1, 7):
        if n == 5:
            w5_54 = say(log54, "weekly", 5, (9, 0), (9, 5))
            _append_fb(fb54, w5_54, polarity="负", source="option", occurred=(9, 10))
        lw54.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
        refresh(lane54, n, n)
    g5_before54 = store54.path(day(5)).read_bytes()
    fb5_saved54 = fb54.path(day(5)).read_bytes()
    store54.path(day(6)).write_text("bad", encoding="utf-8")
    fb54.path(day(5)).unlink()
    real_read54 = store54.read
    monkeypatch.setattr(
        store54,
        "read",
        lambda d, _real=real_read54: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO"))
        if d == day(5)
        else _real(d),
    )
    run6_54 = refresh(lane54, 6, 6)
    monkeypatch.setattr(store54, "read", real_read54)
    assert run6_54.said_failed_days >= 1 and run6_54.days == ()
    assert store54.path(day(5)).read_bytes() == g5_before54
    lw54.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
    refresh(lane54, 7, 7)
    assert store54.read(day(7)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
    fb54.path(day(5)).write_bytes(fb5_saved54)
    lw54.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
    refresh(lane54, 8, 8)
    assert store54.read_replay() is None
    assert store54.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))

    # 55) 回放写盘崩溃（store.write(D5) 抛 EIO）叠加检查点 EIO 或损坏：回放前必须先落旁路检查点，D8 保 W4 并找回 D5 拒绝
    for mode55 in ("checkpoint-EIO", "corrupt"):
        sub55 = tmp_path / f"mid_write_crash_during_replay_{mode55}"
        log55 = said_log(sub55)
        fb55 = FeedbackLog(log55.root, lane=LANE)
        root55 = sub55 / "scene" / LANE
        weights55 = WeightStore(root55, lane=LANE, fallback_generations=3)
        store55 = GateStore(root55, lane=LANE)
        lw55 = LaneWeights(weights55, CONFIG, said=log55, feedback=fb55, gate=store55)
        lane55 = LaneGate(weights55, store55, CONFIG, RULES, said=log55, feedback=fb55)
        for n in range(1, 7):
            if n == 5:
                w5_55 = say(log55, "weekly", 5, (9, 0), (9, 5))
            lw55.refresh(history(n, LANE), ConceptSet(()), LocalCalendar(), through=day(n))
            refresh(lane55, n, n)
        _append_fb(fb55, w5_55, polarity="负", source="option", occurred=(9, 10))
        lw55.refresh(history(7, LANE), ConceptSet(()), LocalCalendar(), through=day(7))
        if mode55 == "corrupt":
            store55.replay_path().write_text("bad", encoding="utf-8")
        real_rr55 = store55._read_replay_file
        real_write55 = store55.write
        if mode55 == "checkpoint-EIO":
            monkeypatch.setattr(
                store55, "_read_replay_file", lambda _p: (_ for _ in ()).throw(OSError(_errno.EIO, "EIO"))
            )
        monkeypatch.setattr(
            store55,
            "write",
            lambda rec, _real=real_write55: (_ for _ in ()).throw(OSError(_errno.EIO, "write crash"))
            if rec.day == day(5)
            else _real(rec),
        )
        with pytest.raises(OSError, match="write crash"):
            refresh(lane55, 7, 7)
        monkeypatch.setattr(store55, "_read_replay_file", real_rr55)
        monkeypatch.setattr(store55, "write", real_write55)
        assert store55.read_replay() is not None and store55.read_replay().from_day == day(5)  # type: ignore[union-attr]
        lw55.refresh(history(8, LANE), ConceptSet(()), LocalCalendar(), through=day(8))
        assert day(4) in weights55.days()
        refresh(lane55, 8, 8)
        assert store55.read(day(8)).table.gate_of("weekly") == WordGate(0.08, day(5) + timedelta(days=7))
        assert (
            judge_open_segment(
                RULES, store55.read(day(8)).table, "weekly", 20, [(at(day(9), 11), 0.99)], 0, day=day(9)
            ).verdict
            is Verdict.SILENT
        )
