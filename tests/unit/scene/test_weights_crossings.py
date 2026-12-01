"""昨天的过线（事后算）：给一天切好的段和那一天白天该用的权重表，每一段第一次把握不低于线的那一刻、哪一类、答案、loss、
猜没猜到、这个词自然做过够不够多；外加汇总里的数，和参考实现的两份对照数据逐段对上。

例子里线是 0.67、表都是手工造的；把握 = 1 ÷ (1 + e^−z)，z = 常数项 + 在场各样信息的权重之和（z = 1.0 时约 0.731）。
"""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from habitus.scene.weights import (
    Answer,
    DayCalendar,
    Event,
    LaneHistory,
    WeightsConfig,
    WeightsError,
    WeightTable,
    WordEntry,
    train_table,
)
from habitus.scene.weights.crossings import CrossedDay, CrossingRule, Kind, crossings_of_day, tally
from tests.unit.scene.test_weights_reference import settings_of

CST = timezone(timedelta(hours=8))
LANE = "session"
D1 = date(2026, 3, 2)  # 周一
D0 = D1 - timedelta(days=1)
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
HIGH = 1.0 / (1.0 + math.exp(-1.0))  # ≈ 0.731
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "scene_weights"
TOLERANCE = 1e-9


def T(clock: str, day: date = D1) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=CST)


def E(word: str, clock: str, *, reminded: bool = False, day: date = D1) -> Event:
    moment = T(clock, day)
    return Event(word=word, lane=LANE, day=day, started_at=moment, last_seen=moment, reminded=reminded)


def entry(
    word: str, *, bias: float = 0.0, weights: Mapping[tuple[str, ...], float] | None = None, natural: int = 20
) -> WordEntry:
    """一个早就自然发生过、昨天也做过的词。"""

    return WordEntry(
        word=word,
        bias=bias,
        weights=dict(weights or {}),
        presence={},
        natural_count=natural,
        usual_per_day=1.0,
        last_day=D0,
        recent_days=(D0,),
        first_natural=D0 - timedelta(days=30),
    )


def table(*entries: WordEntry, through: date = D0) -> WeightTable:
    return WeightTable(
        lane=LANE,
        through=through,
        step=0.1,
        passes=10,
        words={item.word: item for item in entries},
        day_progress_bounds=None,
    )


def cross(entries: Sequence[WordEntry], events: Sequence[Event], *, rule: CrossingRule = RULE) -> CrossedDay:
    calendar = DayCalendar(day=D1, day_type="工作日")
    return crossings_of_day(table(*entries), events, calendar, (), CONFIG, rule)


def segments_of(crossed: CrossedDay, word: str):  # type: ignore[no-untyped-def]
    return [item for item in crossed.record.segments if item.word == word]


# ── 第一部分第 3 段的小例子 ──────────────────────────────────────────


def test_crossing_on_the_first_moment_of_the_day_is_a_day_start_crossing() -> None:
    crossed = cross([entry("w", bias=1.0)], [E("A", "8:00"), E("w", "10:00")])
    first = segments_of(crossed, "w")[0]
    assert (first.number, first.started_at, first.ended_at, first.answer, first.done_before) == (
        1,
        T("8:00"),
        T("10:00"),
        Answer.DONE,
        0,
    )
    assert first.crossing is not None
    assert first.crossing.at == T("8:00") and first.crossing.kind is Kind.DAY_START
    assert first.crossing.confidence == pytest.approx(HIGH, abs=1e-12)
    assert first.crossing.loss == pytest.approx(-math.log(HIGH), abs=1e-12)
    assert round(first.crossing.loss or 0.0, 3) == 0.313
    assert first.guessed


def test_crossing_right_after_the_word_itself_is_done_is_an_after_own_crossing() -> None:
    crossed = cross([entry("w", bias=1.0)], [E("A", "8:00"), E("w", "10:00")])
    second = segments_of(crossed, "w")[1]
    assert (second.number, second.started_at, second.answer, second.done_before) == (2, T("10:00"), Answer.NOT_DONE, 1)
    assert second.crossing is not None and second.crossing.kind is Kind.AFTER_OWN
    assert second.crossing.new == (("自己今天做过", "已经到了平时"),)
    assert second.crossing.loss == pytest.approx(-math.log(1 - HIGH), abs=1e-12)
    assert round(second.crossing.loss or 0.0, 3) == 1.313
    assert not second.guessed


def test_crossing_pushed_by_another_thing_being_done_is_an_after_other_crossing() -> None:
    w = entry("w", weights={("今天做过", "A"): 1.0})
    crossed = cross([w], [E("B", "8:00"), E("A", "9:00"), E("w", "11:00")])
    first = segments_of(crossed, "w")[0]
    assert first.crossing is not None
    assert first.crossing.at == T("9:00") and first.crossing.kind is Kind.AFTER_OTHER
    assert first.crossing.confidence == pytest.approx(HIGH, abs=1e-12)
    assert first.crossing.without_new == pytest.approx(0.5, abs=1e-12)
    assert first.crossing.new == (("今天做过", "A"),)
    assert first.answer is Answer.DONE and first.guessed


def test_only_the_first_crossing_of_a_segment_is_kept() -> None:
    w = entry("w", weights={("今天做过", "A"): 1.0})
    crossed = cross([w], [E("B", "8:00"), E("A", "9:00"), E("C", "10:00"), E("w", "11:00")])
    first = segments_of(crossed, "w")[0]
    assert first.crossing is not None and first.crossing.at == T("9:00")
    assert len([item for item in segments_of(crossed, "w") if item.number == 1]) == 1


def test_a_segment_that_never_crosses_is_listed_with_no_crossing_and_counted_only_as_a_segment() -> None:
    crossed = cross([entry("z")], [E("A", "8:00"), E("z", "10:00")])
    listed = segments_of(crossed, "z")
    assert [item.number for item in listed] == [1, 2]
    assert all(item.crossing is None for item in listed)
    numbers = tally([crossed.record])
    assert numbers["segments"] == {"done": 1, "not_done": 1, "unknown": 0}
    assert all(count == 0 for kind in numbers["crossed"].values() for count in kind.values())  # type: ignore[union-attr]


def test_a_crossed_segment_answered_unknown_has_no_loss_and_is_not_guessed() -> None:
    crossed = cross([entry("w", bias=1.0)], [E("A", "8:00"), E("w", "10:00", reminded=True)])
    first = segments_of(crossed, "w")[0]
    assert first.answer is Answer.UNKNOWN and first.crossing is not None
    assert first.crossing.loss is None and not first.guessed
    numbers = tally([crossed.record])
    assert numbers["crossed"]["day_start"]["unknown"] == 1  # type: ignore[index]
    assert numbers["loss_segments"] == 1  # 只有第 2 段（没做）有 loss


def test_a_crossing_not_earlier_than_the_segment_end_is_counted_but_not_guessed() -> None:
    crossed = cross([entry("w", bias=1.0)], [E("w", "8:00"), E("A", "9:00")])
    first = segments_of(crossed, "w")[0]
    assert first.started_at == first.ended_at == T("8:00") and first.answer is Answer.DONE
    assert first.crossing is not None and first.crossing.at == T("8:00")
    assert not first.guessed
    numbers = tally([crossed.record])
    assert numbers["crossed"]["day_start"]["done"] == 1 and numbers["guessed"] == 0  # type: ignore[index]


def test_a_word_missing_from_the_table_is_not_listed_and_its_segments_are_only_counted() -> None:
    crossed = cross([entry("w", bias=1.0)], [E("A", "8:00"), E("new", "9:00"), E("w", "10:00")])
    assert not segments_of(crossed, "new") and not segments_of(crossed, "A")
    # new 今天第一次自然发生：9:00 之前那段去掉，留下 9:00–10:00 一段；A 也不在表里：8:00 之后一段
    assert crossed.unlisted == 2
    assert tally([crossed.record], unlisted=crossed.unlisted)["unlisted_segments"] == 2


def test_enough_follows_the_natural_count_against_the_threshold() -> None:
    crossed = cross(
        [entry("few", bias=1.0, natural=9), entry("many", bias=1.0, natural=10)],
        [E("A", "8:00"), E("few", "10:00"), E("many", "11:00")],
    )
    few, many = segments_of(crossed, "few")[0], segments_of(crossed, "many")[0]
    assert few.crossing is not None and not few.crossing.enough
    assert many.crossing is not None and many.crossing.enough
    numbers = tally([crossed.record])
    assert numbers["crossed"]["day_start"]["done"] == 2  # type: ignore[index]
    assert numbers["enough"]["day_start"]["done"] == 1  # type: ignore[index]


def test_a_confidence_exactly_on_the_line_crosses() -> None:
    line = 1.0 / (1.0 + math.exp(-0.25))
    crossed = cross([entry("w", bias=0.25)], [E("A", "8:00"), E("w", "10:00")], rule=CrossingRule(line, 10))
    assert segments_of(crossed, "w")[0].crossing is not None


def test_the_kept_segment_on_the_first_natural_day_is_an_after_own_crossing() -> None:
    """第一次自然发生那天，前面的段去掉：留下的第一段段号不是 1、开它时今天已经切过段。"""

    fresh = WordEntry(
        word="w",
        bias=1.0,
        weights={},
        presence={},
        natural_count=0,
        usual_per_day=1.0,
        last_day=None,
        recent_days=(),
        first_natural=None,
    )
    crossed = cross([fresh], [E("A", "8:00"), E("w", "10:00"), E("B", "11:00")])
    (kept,) = segments_of(crossed, "w")
    assert kept.number == 2 and kept.done_before == 1
    assert kept.crossing is not None and kept.crossing.kind is Kind.AFTER_OWN


def test_loss_clamps_the_confidence() -> None:
    crossed = cross([entry("w", bias=40.0)], [E("A", "8:00"), E("w", "10:00")])
    second = segments_of(crossed, "w")[1]
    assert second.answer is Answer.NOT_DONE and second.crossing is not None
    assert second.crossing.loss == pytest.approx(-math.log(0.0001), abs=1e-9)


def test_the_tally_adds_up_every_count_and_the_loss() -> None:
    w = entry("w", weights={("今天做过", "A"): 1.0})
    v = entry("v", bias=1.0)
    crossed = cross([w, v], [E("B", "8:00"), E("A", "9:00"), E("w", "11:00"), E("v", "12:00", reminded=True)])
    numbers = tally([crossed.record, crossed.record], unlisted=3)
    assert numbers["unlisted_segments"] == 3
    # w：第 1 段过线（别的事推的、做了、猜到）、第 2 段刚做完时把握 0.5 不过线；v：第 1 段一开始就过线（不知道）、第 2 段刚做完过线（没做）
    assert numbers["segments"] == {"done": 2, "not_done": 4, "unknown": 2}
    assert numbers["crossed"] == {
        "day_start": {"done": 0, "not_done": 0, "unknown": 2},
        "after_own": {"done": 0, "not_done": 2, "unknown": 0},
        "after_other": {"done": 2, "not_done": 0, "unknown": 0},
    }
    assert numbers["enough"] == numbers["crossed"]
    assert numbers["guessed"] == 2 and numbers["loss_segments"] == 4
    assert numbers["loss_sum"] == pytest.approx(2 * (-math.log(HIGH)) + 2 * (-math.log(1 - HIGH)), abs=1e-9)


@pytest.mark.parametrize("line", [0.0, 1.0, -0.1, 1.5])
def test_the_rule_refuses_a_line_outside_zero_and_one(line: float) -> None:
    with pytest.raises(WeightsError):
        CrossingRule(line=line, min_occurrences=10)


def test_the_table_must_be_earlier_than_the_day() -> None:
    calendar = DayCalendar(day=D1, day_type="工作日")
    with pytest.raises(WeightsError):
        crossings_of_day(table(entry("w"), through=D1), [E("w", "10:00")], calendar, (), CONFIG, RULE)


# ── 和参考实现的两份对照数据对上 ─────────────────────────────────────


def _load(name: str) -> Any:
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _moment(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, CST)


def _history(prefix: str) -> LaneHistory:
    raw = _load(f"{prefix}input.json.gz")
    from habitus.scene.weights import Unseen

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


def _settings(prefix: str) -> WeightsConfig:
    return settings_of(_load(f"{prefix}input.json.gz")["配置"])


_KIND_OF = {"day_start": Kind.DAY_START, "after_own": Kind.AFTER_OWN, "after_other": Kind.AFTER_OTHER}


def _expected_from_reference(prefix: str, words: Mapping[date, frozenset[str]]) -> dict[tuple[str, str, int], Any]:
    """从对照数据直接数：每一段（表里有的词）第一个把握不低于线的时刻、把握、答案、哪一类（段号是 1 就是今天还没切过段）。"""

    rows: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in _load(f"{prefix}moments.json.gz")["时刻"]:
        if row["词"] in words[date.fromisoformat(row["日期"])]:
            rows[(row["词"], row["日期"], row["段号"])].append(row)
    found: dict[tuple[str, str, int], Any] = {}
    for key, items in rows.items():
        items.sort(key=lambda row: row["第几个时刻"])
        first = next((row for row in items if row["把握"] >= RULE.line), None)
        if first is None:
            found[key] = (items[0]["答案"], None)
            continue
        if first["第几个时刻"] > 1:
            kind = "after_other"
        else:
            kind = "day_start" if key[2] == 1 else "after_own"
        found[key] = (first["答案"], (_moment(first["t"]), first["把握"], _KIND_OF[kind]))
    return found


def reference_days(prefix: str) -> list[tuple[CrossedDay, frozenset[str]]]:
    """对照数据列出的每一天：截止日是前一天的表 + ``cut_day`` + 新加的纯函数算出的那一天，和那张表里有哪些词。"""

    history, config = _history(prefix), _settings(prefix)
    days = []
    for text in _load(f"{prefix}moments.json.gz")["日子"]:
        day = date.fromisoformat(text)
        before = LaneHistory(
            lane=history.lane,
            events=tuple(event for event in history.events if event.day < day),
            unseen=history.unseen,
            calendars={key: value for key, value in history.calendars.items() if key < day},
        )
        listed = train_table(before, config, through=day - timedelta(days=1))
        events = [event for event in history.events if abs((event.day - day).days) <= 1]
        crossed = crossings_of_day(listed, events, history.calendars[day], history.unseen, config, RULE)
        days.append((crossed, frozenset(listed.words)))
    return days


@pytest.mark.parametrize("prefix", ["", "mixed_", "off_", "off_mixed_"])
def test_every_segment_of_the_listed_days_matches_the_reference(prefix: str) -> None:
    days = reference_days(prefix)
    words = {crossed.record.day: listed for crossed, listed in days}
    expected = _expected_from_reference(prefix, words)
    got = {}
    largest = 0.0
    for crossed, _listed in days:
        for item in crossed.record.segments:
            key = (item.word, crossed.record.day.isoformat(), item.number)
            assert item.answer is not None
            got[key] = item
            answer, crossing = expected[key]
            assert item.answer.value == answer, key
            if crossing is None:
                assert item.crossing is None, key
                continue
            assert item.crossing is not None, key
            at, confidence, kind = crossing
            assert (item.crossing.at, item.crossing.kind) == (at, kind), key
            largest = max(largest, abs(item.crossing.confidence - confidence))
    assert set(got) == set(expected)
    crossed_count = sum(1 for value in expected.values() if value[1] is not None)
    print(f"{prefix or 'input'} segments {len(got)} crossed {crossed_count} max diff {largest:.3g}")
    assert largest <= TOLERANCE
    assert crossed_count > 0
