"""白天读的"每个词还开着的那一段"（片 4b，``open_segments``）：并成一次只做一遍、各词共用；交回的那一段和直接调
``cut_word_day(..., closed=False, survival_buckets=table.survival_buckets, advance_progress=True)`` 取最后一段逐项相同，
它最后一个时刻的把握（含尾生存项）和 ``read_moment`` 的相同。"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from habitus.scene.weights import DayCalendar, Event, WeightsConfig, WeightsError, WeightTable, WordEntry, read_moment
from habitus.scene.weights.moments import WordPrior, cut_word_day, day_occurrences
from habitus.scene.weights.reading import open_segments
from tests.unit.scene.test_weights_reference import INPUTS, _cut_days, _input

CST = timezone(timedelta(hours=8))
DAY = date(2026, 3, 2)
CONFIG = WeightsConfig()


@pytest.mark.parametrize("prefix", sorted(INPUTS))
def test_the_open_segment_equals_cutting_each_word_and_reads_like_read_moment(prefix: str) -> None:
    history, config = _input(prefix)
    _expected, tables = _cut_days(prefix)
    compared = 0
    largest = 0.0
    for day, (table, _oracle) in tables.items():
        calendar = history.calendars[day]
        known_days = [event for event in history.events if event.day in (day, day - timedelta(days=1))]
        for arriving in sorted((event for event in known_days if event.day == day), key=lambda e: e.started_at):
            events = [event for event in known_days if event.started_at <= arriving.started_at]
            found = open_segments(table, events, calendar, config)
            ordered = day_occurrences(table.lane, events, day, config)
            for word, entry in table.words.items():
                prior = WordPrior.of(entry)
                segments = cut_word_day(
                    word,
                    ordered,
                    prior,
                    calendar,
                    (),
                    config,
                    closed=False,
                    survival_buckets=table.survival_buckets,
                    advance_progress=True,
                )
                reading = read_moment(table, events, calendar, config, word)
                if not segments:
                    assert word not in found and reading is None
                    continue
                assert found[word] == segments[-1]
                assert reading is not None
                last = found[word].moments[-1]
                confidence = entry.confidence(
                    last.present,
                    at=last.at,
                    day=day,
                    segment_number=found[word].number,
                    survival_beta=table.survival_beta,
                )
                largest = max(largest, abs(confidence - reading.confidence))
                compared += 1
            assert set(found) <= set(table.words)
    print(f"{prefix or 'input'} open segments compared {compared} max diff {largest:.3g}")
    assert compared > INPUTS[prefix][1]
    assert largest == 0.0


def _table(*words: str, through: date = DAY - timedelta(days=1)) -> WeightTable:
    entries = {word: WordEntry(word, 1.0, {}, {}, 20, 1.0, through, (through,), through) for word in words}
    return WeightTable("session", through, 4.0, 0.25, 0.93, 30, 6, 0.6, entries)


def _event(word: str | None, hour: int, minute: int) -> Event:
    moment = datetime(DAY.year, DAY.month, DAY.day, hour, minute, tzinfo=CST)
    return Event(word=word, lane="session", day=DAY, started_at=moment, last_seen=moment + timedelta(minutes=5))


def test_a_table_not_older_than_the_day_is_refused() -> None:
    with pytest.raises(WeightsError):
        open_segments(_table("w", through=DAY), [_event("A", 8, 0)], DayCalendar(DAY, None), CONFIG)


def test_words_outside_the_table_and_days_without_events_give_nothing() -> None:
    calendar = DayCalendar(DAY, None)
    assert open_segments(_table("w"), [], calendar, CONFIG) == {}
    found = open_segments(_table("w"), [_event("A", 8, 0), _event(None, 9, 0)], calendar, CONFIG)
    assert set(found) == {"w"}
    assert found["w"].ended_at is None and found["w"].answer is None
