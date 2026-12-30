from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from habitus.conditions import LocalCalendar
from habitus.scene.weights import (
    Answer,
    DayCalendar,
    Event,
    LaneHistory,
    WeightsConfig,
    WeightTable,
    cut_day,
    events_of,
    lane_history,
    lane_segments,
    train_table,
)
from habitus.scene.weights.gate_facts import gate_facts_of_day
from habitus.scene.weights.gate_model import SaidFeedback, SaidMoment
from habitus.scene.weights.moments import day_occurrences, merge_events
from habitus.scene.weights.reminded import already_done_segments, mark_reminded, word_segments
from habitus.series.model import EventSeries, SeriesRecord

CST = timezone(timedelta(hours=8))
LANE = "session"
CONFIG = WeightsConfig(
    merge_window_seconds=2700,
    gap_bands=(1, 8, 17, 33),
    learn_reminded=True,
)
OFF = replace(CONFIG, learn_reminded=False)
WINDOW = CONFIG.merge_window_seconds
PARENTS = {"S": ("W",)}
D0 = date(2026, 3, 1)
DAY = date(2026, 3, 10)


def at(day: date, minutes: int) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=CST) + timedelta(minutes=minutes)


def T(clock: str, day: date = DAY) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return at(day, hour * 60 + minute)


def ev(word: str | None, start: datetime, minutes: int = 0, *, reminded: bool = False) -> Event:
    return Event(
        word=word,
        lane=LANE,
        day=start.date(),
        started_at=start,
        last_seen=start + timedelta(minutes=minutes),
        reminded=reminded,
        parents=PARENTS.get(word, ()) if word else (),
    )


def _table() -> WeightTable:
    events = []
    for k in range(9):
        d = D0 + timedelta(days=k)
        for word, minute in (("W", 540), ("O", 600), ("S", 700), ("W", 900), (None, 960), ("O", 1080)):
            events.append(ev(word, at(d, minute + 7 * k), 20))
    days = sorted({item.day for item in events})
    history = LaneHistory(
        lane=LANE, events=tuple(events), unseen=(), calendars={d: DayCalendar(day=d, day_type=None) for d in days}
    )
    return train_table(history, CONFIG, through=DAY - timedelta(days=1))


TABLE = _table()
CALENDAR = DayCalendar(day=DAY, day_type=None)


def marked(events: Sequence[Event], said: Mapping[str, Sequence[SaidMoment]], day: date = DAY) -> list[str]:
    found = mark_reminded(events, {day: said}, window_seconds=WINDOW)
    assert [replace(item, reminded=False) for item in found] == [replace(item, reminded=False) for item in events]
    return [f"{item.word} {item.started_at:%H:%M}" for item in found if item.reminded]


def random_day(rng: random.Random) -> tuple[list[Event], list[tuple[str, SaidMoment]]]:
    events: list[Event] = []
    t = rng.choice([rng.randint(0, 30), rng.randint(420, 540), rng.randint(420, 540), rng.randint(420, 540)])
    for _ in range(rng.randint(3, 9)):
        word = rng.choice(["W", "W", "W", "O", "S", None])
        events.append(ev(word, at(DAY, t), rng.choice([0, 1, 5, 15, 40, 90])))
        t += rng.choice([0, 2, 10, 20, 30, 50, 120])
    if rng.random() < 0.2:
        events.append(ev("W", at(DAY - timedelta(days=1), 1430), 30))
    today = [item for item in events if item.day == DAY]
    low, high = min(item.started_at for item in today), max(item.last_seen for item in today)
    starts = sorted(item.started_at for item in today)
    said: list[tuple[str, SaidMoment]] = []
    for _ in range(rng.choice([1, 1, 2, 2, 3])):
        word = rng.choice(["W", "W", "O", "S"])
        if rng.random() < 0.3:
            reach = rng.choice(starts)
        else:
            reach = low + timedelta(minutes=rng.randint(0, max(int((high - low).total_seconds() // 60), 1)))
        later = [moment for moment in starts if moment >= reach]
        if later and rng.random() < 0.2:
            taken = rng.choice(later)
        else:
            taken = reach + timedelta(minutes=rng.choice([0, 1, 3, 10, 30]))
        said.append((word, (reach, taken)))
    events.sort(key=lambda item: item.started_at)
    return events, said


def said_map(said: Sequence[tuple[str, SaidMoment]]) -> dict[str, list[SaidMoment]]:
    found: dict[str, list[SaidMoment]] = {}
    for word, moment in said:
        found.setdefault(word, []).append(moment)
    return found


def compare_day(events: Sequence[Event], said: Sequence[tuple[str, SaidMoment]], config: WeightsConfig) -> list[str]:
    by_word = said_map(said)
    tagged = mark_reminded(events, {DAY: by_word}, window_seconds=WINDOW)
    cut = cut_day(TABLE, tagged, CALENDAR, (), config)
    facts = {(item.word, item.number): item for item in gate_facts_of_day(TABLE, cut, by_word).segments}
    wrong = []
    ordered = day_occurrences(LANE, tagged, DAY, config)
    for word, segments in cut.items():
        bounds = [(opened, ended) for opened, ended, _ in word_segments(word, ordered)]
        if bounds != [(item.started_at, item.ended_at) for item in segments]:
            wrong.append(f"{word}：规矩切的段 {bounds} 和 cut_word_day 的不一样")
        for segment in segments:
            fact = facts[(word, segment.number)]
            night = fact.said and fact.answer is Answer.DONE and not fact.said_after_start
            if segment.reminded != night:
                wrong.append(f"{word} 第 {segment.number} 段：规矩 {segment.reminded}，晚上 {night}")
    flagged = sum(1 for item in tagged if item.reminded)
    carried = sum(1 for segments in cut.values() for segment in segments if segment.reminded)
    if flagged != carried:
        wrong.append(f"被标 {flagged} 条，段上带事实的 {carried} 段")
    return wrong


def situations(events: Sequence[Event], said: Sequence[tuple[str, SaidMoment]]) -> set[str]:
    found = set()
    ordered = day_occurrences(LANE, events, DAY, CONFIG)
    if any(item.word == "S" for item in ordered):
        found.add("下级")
    if any(len(item.members) > 1 for item in ordered):
        found.add("并成一次")
    if any(
        earlier.last_seen.astimezone(UTC) > later.started_at.astimezone(UTC)
        for earlier, later in zip(ordered, ordered[1:], strict=False)
    ):
        found.add("一条没完下一条就开始")
    if any(item.day < DAY for item in events):
        found.add("前一天的事")
    if any(
        item.day < DAY and any(member.started_at >= at(DAY, 0) for member in item.members)
        for item in merge_events(events, window_seconds=WINDOW)
    ):
        found.add("跨午夜并进来")
    if any(a.started_at == b.started_at for a, b in zip(ordered, ordered[1:], strict=False)):
        found.add("同一刻开始的两件")
    if ordered and any(
        opened >= ended for word in ("W", "S", "O") for opened, ended, _ in word_segments(word, ordered)
    ):
        found.add("一开段就结束")
    starts = {item.started_at for item in ordered}
    if len(said) > 1:
        found.add("一天两条以上说了")
    if any(moment[0] in starts for _, moment in said):
        found.add("到线等于某一次的开始")
    if any(moment[1] in starts for _, moment in said):
        found.add("取走等于某一次的开始")
    return found


@pytest.mark.parametrize("config", [CONFIG, OFF], ids=["learn", "skip"])
def test_the_rule_and_the_night_agree_both_ways_on_random_days(config: WeightsConfig) -> None:
    rng = random.Random(20261207)
    seen: Counter[str] = Counter()
    wrong: list[str] = []
    flagged = 0
    for _ in range(1500):
        events, said = random_day(rng)
        seen.update(situations(events, said))
        found = compare_day(events, said, config)
        wrong += found
        flagged += sum(
            1 for item in mark_reminded(events, {DAY: said_map(said)}, window_seconds=WINDOW) if item.reminded
        )
    assert wrong == []
    assert flagged > 300
    assert set(seen) == {
        "下级",
        "并成一次",
        "一条没完下一条就开始",
        "一开段就结束",
        "前一天的事",
        "跨午夜并进来",
        "同一刻开始的两件",
        "一天两条以上说了",
        "到线等于某一次的开始",
        "取走等于某一次的开始",
    }


def test_taken_when_he_already_started_is_not_reminded_and_neither_are_the_later_ones() -> None:
    events = [ev("O", T("7:00")), ev("W", T("8:06")), ev("W", T("10:00"))]
    assert marked(events, {"W": [(T("7:41"), T("8:06"))]}) == []


def test_taken_before_he_starts_marks_that_occurrence_only() -> None:
    events = [ev("O", T("7:00")), ev("W", T("8:06")), ev("W", T("10:00"))]
    assert marked(events, {"W": [(T("7:41"), T("7:57"))]}) == ["W 08:06"]
    alone = [ev("O", T("7:00")), ev("W", T("8:06"))]
    assert marked(alone, {"W": [(T("7:41"), T("7:57"))]}) == ["W 08:06"]


def test_a_child_done_first_is_not_reminded() -> None:
    events = [ev("O", T("7:00")), ev("S", T("7:50"), 10), ev("W", T("8:06"))]
    assert marked(events, {"W": [(T("7:41"), T("7:45"))]}) == []
    tagged = mark_reminded(events, {DAY: {"W": [(T("7:41"), T("7:45"))]}}, window_seconds=WINDOW)
    cut = cut_day(TABLE, tagged, CALENDAR, (), CONFIG)
    assert [(item.number, item.answer, item.reminded) for item in cut["W"]] == [
        (1, Answer.UNKNOWN, False),
        (2, Answer.DONE, False),
        (3, Answer.NOT_DONE, False),
    ]


def test_taken_in_the_morning_and_done_late_at_night_is_reminded() -> None:
    events = [ev("O", T("7:00")), ev("O", T("12:00")), ev("W", T("23:00"))]
    assert marked(events, {"W": [(T("7:50"), T("8:00"))]}) == ["W 23:00"]


def test_taken_just_before_midnight_and_done_after_it_is_not_reminded() -> None:
    tomorrow = DAY + timedelta(days=1)
    events = [ev("O", T("7:00")), ev("O", T("23:50"), 9), ev("W", T("0:20", tomorrow))]
    said = {"W": [(T("23:58"), T("23:59"))]}
    assert marked(events, said) == []
    cut = cut_day(TABLE, events, CALENDAR, (), CONFIG)
    facts = gate_facts_of_day(TABLE, cut, said)
    assert [(item.answer, item.said) for item in facts.segments if item.word == "W"] == [(Answer.NOT_DONE, True)]


def test_the_mark_goes_on_the_first_record_of_the_merged_occurrence() -> None:
    events = [ev("O", T("7:00")), ev("W", T("8:00"), 5), ev("W", T("8:20"), 5), ev("O", T("10:00"))]
    assert marked(events, {"W": [(T("7:40"), T("7:50"))]}) == ["W 08:00"]
    assert marked(events, {"W": [(T("7:40"), T("8:10"))]}) == []


def test_only_the_first_said_moment_landing_in_a_segment_counts() -> None:
    events = [ev("O", T("7:00")), ev("W", T("9:00"))]
    assert marked(events, {"W": [(T("8:00"), T("9:00")), (T("8:10"), T("8:11"))]}) == []
    assert marked(events, {"W": [(T("8:10"), T("8:11")), (T("8:00"), T("9:00"))]}) == ["W 09:00"]


def test_said_moments_only_mark_their_own_word_and_their_own_day() -> None:
    events = [ev("O", T("7:00")), ev("W", T("9:00")), ev("O", T("9:00"))]
    assert marked(events, {"W": [(T("8:00"), T("8:30"))]}) == ["W 09:00"]
    assert marked(events, {"Q": [(T("8:00"), T("8:30"))]}) == []
    assert marked(events, {"W": [(T("8:00"), T("8:30"))]}, day=DAY + timedelta(days=1)) == []


REMINDED_DAY = [ev("O", T("8:00")), ev("W", T("10:00"), reminded=True), ev("O", T("11:00"))]


@pytest.mark.parametrize(("config", "answer"), [(CONFIG, Answer.DONE), (OFF, Answer.UNKNOWN)], ids=["learn", "skip"])
def test_the_switch_only_changes_the_answer_of_the_reminded_segment(config: WeightsConfig, answer: Answer) -> None:
    segments = cut_day(TABLE, REMINDED_DAY, CALENDAR, (), config)["W"]
    assert [(item.number, item.answer, item.reminded, item.done_before) for item in segments] == [
        (1, answer, True, 0),
        (2, Answer.NOT_DONE, False, 1),
    ]
    other = cut_day(TABLE, REMINDED_DAY, CALENDAR, (), CONFIG if config is OFF else OFF)["W"]
    assert [(item.started_at, item.ended_at, item.moments) for item in segments] == [
        (item.started_at, item.ended_at, item.moments) for item in other
    ]


def _history(events: Sequence[Event]) -> LaneHistory:
    return LaneHistory(
        lane=LANE,
        events=tuple(events),
        unseen=(),
        calendars={item.day: DayCalendar(day=item.day, day_type="工作日") for item in events},
    )


def _days(reminded_on: set[tuple[int, int]]) -> list[Event]:
    events = []
    for k in range(6):
        d = D0 + timedelta(days=k)
        for index, (word, minute) in enumerate((("O", 480), ("W", 540), ("O", 720), ("W", 900), ("O", 1080))):
            nth = index // 2
            events.append(ev(word, at(d, minute), 10, reminded=word == "W" and (k, nth) in reminded_on))
    return events


def test_with_the_switch_on_the_table_equals_the_all_natural_one_except_the_natural_count_and_survival() -> None:
    through = D0 + timedelta(days=5)
    reminded = train_table(_history(_days({(1, 0), (3, 1), (4, 0), (5, 1)})), CONFIG, through=through)
    natural = train_table(_history(_days(set())), CONFIG, through=through)
    left, right = reminded.words["W"], natural.words["W"]
    assert (left.natural_count, right.natural_count) == (8, 12)
    assert replace(left, natural_count=0, survival=(), survival_repeat=()) == replace(
        right, natural_count=0, survival=(), survival_repeat=()
    )
    assert replace(reminded.words["O"], survival=(), survival_repeat=()) == replace(
        natural.words["O"], survival=(), survival_repeat=()
    )
    skipped = train_table(_history(_days({(1, 0), (3, 1), (4, 0), (5, 1)})), OFF, through=through)
    assert skipped.words["W"].bias != right.bias


def test_a_reminded_occurrence_before_the_first_natural_day_makes_the_tables_differ() -> None:
    through = D0 + timedelta(days=5)
    reminded = train_table(_history(_days({(0, 0), (0, 1)})), CONFIG, through=through)
    natural = train_table(_history(_days(set())), CONFIG, through=through)
    assert reminded.words["W"].first_natural == D0 + timedelta(days=1)
    assert reminded.words["W"].bias != natural.words["W"].bias


@pytest.mark.parametrize("config", [CONFIG, OFF], ids=["learn", "skip"])
def test_on_the_first_natural_day_the_kept_segments_start_after_the_natural_occurrence(config: WeightsConfig) -> None:
    d1, d3 = D0, D0 + timedelta(days=2)
    events = [
        ev("W", at(d1, 540), reminded=True),
        ev("W", at(d3, 480), reminded=True),
        ev("O", at(d3, 510)),
        ev("W", at(d3, 540)),
        ev("O", at(d3, 600)),
    ]
    segments = lane_segments(_history(events), config, through=d3)["W"]
    assert [(item.day, item.number, item.answer, item.started_at) for item in segments] == [
        (d3, 3, Answer.NOT_DONE, at(d3, 540)),
    ]


def _record(word: str, start: datetime, *, reminded: bool) -> SeriesRecord:
    return SeriesRecord(
        uri=f"occ:{word}/{start.isoformat()}",
        name=word,
        day=start.date(),
        started_at=start,
        last_observed_at=start + timedelta(minutes=5),
        kind_token=word,
        lane=LANE,
        classified=True,
        reminded=reminded,
        summary=word,
    )


def _series(records: Sequence[SeriesRecord]) -> EventSeries:
    return EventSeries(cutoff=DAY + timedelta(days=1), records=tuple(records), gaps=())


def test_the_series_flag_is_not_copied_and_events_of_never_marks() -> None:
    records = [_record("O", T("7:00"), reminded=False), _record("W", T("9:00"), reminded=True)]
    calendar = LocalCalendar()
    history = lane_history(_series(records), lane=LANE, parents={}, calendar=calendar, said={}, window_seconds=WINDOW)
    assert [item.reminded for item in history.events] == [False, False]
    assert [item.reminded for item in events_of(records, parents={})] == [False, False]


@pytest.mark.parametrize(("window", "expected"), [(2700, []), (0, ["W 08:20"])])
def test_lane_history_merges_with_the_window_it_is_given(window: int, expected: list[str]) -> None:
    records = [
        _record("O", T("7:00"), reminded=False),
        _record("W", T("8:00"), reminded=False),
        _record("W", T("8:20"), reminded=False),
    ]
    said = {DAY: {"W": [(T("8:15"), T("8:15"))]}}
    history = lane_history(
        _series(records), lane=LANE, parents={}, calendar=LocalCalendar(), said=said, window_seconds=window
    )
    assert [f"{item.word} {item.started_at:%H:%M}" for item in history.events if item.reminded] == expected


def test_lane_history_marks_by_the_said_moments_it_is_given() -> None:
    records = [_record("O", T("7:00"), reminded=False), _record("W", T("9:00"), reminded=False)]
    calendar = LocalCalendar()
    said = {DAY: {"W": [(T("8:00"), T("8:30"))]}}
    history = lane_history(_series(records), lane=LANE, parents={}, calendar=calendar, said=said, window_seconds=WINDOW)
    assert [(item.word, item.reminded) for item in history.events] == [("O", False), ("W", True)]


def test_p7a_explicit_reject_and_already_done_return_occurrence_to_natural_count() -> None:
    events = [ev("O", T("7:00")), ev("W", T("18:00"))]
    said = {DAY: {"W": [(T("9:00"), T("9:00"))]}}

    for polarity in ("负", "已做"):
        fb = {DAY: {"W": [(SaidFeedback(polarity, "option", T("9:05")),)]}}
        tagged = mark_reminded(events, said, window_seconds=WINDOW, feedback=fb)
        assert [item.reminded for item in tagged] == [False, False]

    fb_opt_neg = {DAY: {"W": [(SaidFeedback("正", "model", T("9:05")), SaidFeedback("负", "option", T("9:06")))]}}
    assert [item.reminded for item in mark_reminded(events, said, window_seconds=WINDOW, feedback=fb_opt_neg)] == [
        False,
        False,
    ]
    fb_opt_pos = {DAY: {"W": [(SaidFeedback("负", "model", T("9:05")), SaidFeedback("正", "option", T("9:06")))]}}
    assert [item.reminded for item in mark_reminded(events, said, window_seconds=WINDOW, feedback=fb_opt_pos)] == [
        False,
        True,
    ]

    for late_at in (T("18:00"), T("18:30")):
        fb_late = {DAY: {"W": [(SaidFeedback("负", "option", late_at),)]}}
        assert [item.reminded for item in mark_reminded(events, said, window_seconds=WINDOW, feedback=fb_late)] == [
            False,
            True,
        ]


def test_already_done_segments_identifies_offline_done_segments_without_collisions_or_late_replies() -> None:
    unfinished = [ev("O", T("7:00")), ev("O", T("20:00"))]
    said_u = {DAY: {"W": [(T("9:00"), T("9:00"))]}}
    fb_u = {DAY: {"W": [(SaidFeedback("已做", "option", T("9:05")),)]}}
    assert already_done_segments(unfinished, said_u, fb_u, window_seconds=WINDOW) == frozenset({(DAY, "W", 1)})

    done_ev = [ev("O", T("7:00")), ev("W", T("18:00"))]
    assert already_done_segments(done_ev, said_u, fb_u, window_seconds=WINDOW) == frozenset({(DAY, "W", 1)})
    fb_late = {DAY: {"W": [(SaidFeedback("已做", "option", T("18:00")),)]}}
    assert already_done_segments(done_ev, said_u, fb_late, window_seconds=WINDOW) == frozenset()
    said_coll = {DAY: {"W": [(T("9:00"), T("18:00"))]}}
    assert already_done_segments(done_ev, said_coll, fb_u, window_seconds=WINDOW) == frozenset()
