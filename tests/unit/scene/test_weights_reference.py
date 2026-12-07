"""权重表和参考实现逐项对上：两份自己造的输入（``tests/fixtures/scene_weights``），全部历史训练出的表逐项相同（含"今天过了多少"
的边界）；对照数据里列出的日子每个词每个时刻的在场信息、答案、把握、去掉新信息以后的把握相同；白天读在同样的时刻读出同样的
把握（这一段到此刻为止的时刻和事后切的有不同时，"今天过了…"可能出现得早或晚，跳过的条数钉死）。

- 没有前缀的那一份：88 个词、73 天，只有自然做的、没有上下级、没有看不到的时段，对照 4 个日子；
- ``mixed_`` 那一份：28 天，带上下级、被提醒才做的、没选上词的事、连着做、跨半夜、看不到的时段、日型答不出的一天，
  对照全部 28 天。
- ``off_`` 开头的两份是同样的输入、"今天过了多少"关掉时的对照（和加它之前逐个数相同）。
"""

from __future__ import annotations

import gzip
import json
from datetime import date, datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from habitus.scene.weights import (
    DayCalendar,
    Event,
    LaneHistory,
    Segment,
    Unseen,
    WeightsConfig,
    WeightTable,
    cut_day,
    read_moment,
    train_table,
)
from habitus.scene.weights.moments import WordPrior, cut_word_day, day_occurrences

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "scene_weights"
CST = timezone(timedelta(hours=8))
TOLERANCE = 1e-9
#: 每一份对照数据的前缀，和它至少要比上多少项（表的权重加常数项、白天读）。
INPUTS = {"": (1000, 1000), "mixed_": (100, 100), "off_": (1000, 1000), "off_mixed_": (100, 100)}
#: 白天读时这一段到此刻为止的时刻和事后切的有不同、而且把握或在场也不同（要跳过）的条数（规格第 7 节数过）。
DAYTIME_SKIPPED = {"": 546, "mixed_": 16, "off_": 0, "off_mixed_": 0}
#: 对照里"今天过了多少"的边界（规格第 7 节；全量 1e-9 比对在表的测试里）。
BOUNDS = {"": (14.8397, 17.4544, 19.5378), "mixed_": (15.7333, 19.8833, 22.2317), "off_": None, "off_mixed_": None}


def _load(name: str) -> Any:
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _moment(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, CST)


@cache
def _input(prefix: str) -> tuple[LaneHistory, WeightsConfig]:
    raw = _load(f"{prefix}input.json.gz")
    (lane,) = {item["lane"] for item in raw["事"]}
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
    calendars = {}
    for item in raw["日历"]:
        day = date.fromisoformat(item["日期"])
        assert (day.weekday(), day.day) == (item["周几"], item["几号"])
        calendars[day] = DayCalendar(day=day, day_type=item["日型"])
    unseen = tuple(
        Unseen(lane=item["lane"], started_at=_moment(item["起"]), ended_at=_moment(item["止"]))
        for item in raw["看不到的时段"]
    )
    return LaneHistory(lane=lane, events=events, unseen=unseen, calendars=calendars), settings_of(raw["配置"])


def settings_of(setting: dict[str, Any]) -> WeightsConfig:
    """对照 input 里的"配置"→ ``WeightsConfig``；没有"今天过了多少"那几个键的（``off_`` 两份）是关掉的。参考算法不学被提醒
    才做的段，所以 ``learn_reminded`` 是假（裁定 130）。"""

    assert setting["隔多久分档"] == "A9六档"
    on = setting.get("今天过了多少", False)
    return WeightsConfig(
        step=setting["步子"],
        passes=setting["遍数"],
        merge_window_seconds=setting["并成一次的窗口秒"],
        gap_bands=(1, 8, 17, 33),
        day_progress=on,
        day_progress_quantiles=tuple(setting.get("今天过了多少的分位", (0.5, 0.75, 0.9))),
        day_progress_min_days=setting.get("今天过了多少至少几天", 14),
        learn_reminded=False,
    )


def _iso(day: date | None) -> str | None:
    return None if day is None else day.isoformat()


def _close(left: float, right: float) -> bool:
    return abs(left - right) <= TOLERANCE


@pytest.mark.parametrize("prefix", sorted(INPUTS))
def test_the_table_trained_on_the_whole_history_matches_the_reference(prefix: str) -> None:
    history, config = _input(prefix)
    expected = _load(f"{prefix}table.json.gz")
    table = train_table(history, config, through=date.fromisoformat(expected["截止日"]))
    assert (table.lane, table.step, table.passes) == (expected["lane"], expected["α"], expected["K"])
    assert sorted(table.words) == sorted(expected["词们"])
    compared, largest = 0, 0.0
    bounds = expected.get("今天过了多少的边界")
    if bounds is None:
        assert table.day_progress_bounds is None
        assert BOUNDS[prefix] is None
    else:
        assert table.day_progress_bounds is not None
        assert [signal for signal, _ in table.day_progress_bounds] == [tuple(signal) for signal, _ in bounds]
        for (_, hours), (_, want) in zip(table.day_progress_bounds, bounds, strict=True):
            largest = max(largest, abs(hours - want))
        assert [round(hours, 4) for _, hours in table.day_progress_bounds] == list(BOUNDS[prefix] or ())
    for word, want in expected["词们"].items():
        entry = table.words[word]
        assert (
            entry.natural_count,
            entry.usual_per_day,
            _iso(entry.last_day),
            [day.isoformat() for day in entry.recent_days],
            _iso(entry.first_natural),
        ) == (
            want["自然做过几次"],
            want["平时一天几次"],
            want["最近一次"],
            want["近七天做过的日子"],
            want["第一次自然发生"],
        ), word
        assert {tuple(signal): tuple(count) for signal, count in want["在场"]} == dict(entry.presence), word
        weights = {tuple(signal): value for signal, value in want["权重"]}
        assert set(weights) == set(entry.weights), word
        for signal, value in weights.items():
            largest = max(largest, abs(entry.weights[signal] - value))
        largest = max(largest, abs(entry.bias - want["常数项"]))
        compared += len(weights) + 1
    print(f"{prefix or 'input'} table items {compared} max diff {largest:.3g}")
    assert largest <= TOLERANCE, largest
    assert compared > INPUTS[prefix][0]


def _cut_days(prefix: str) -> tuple[dict[str, Any], dict[date, WeightTable]]:
    history, config = _input(prefix)
    expected = _load(f"{prefix}moments.json.gz")
    tables = {}
    for text in expected["日子"]:
        day = date.fromisoformat(text)
        before = LaneHistory(
            lane=history.lane,
            events=tuple(event for event in history.events if event.day < day),
            unseen=history.unseen,
            calendars={key: value for key, value in history.calendars.items() if key < day},
        )
        tables[day] = train_table(before, config, through=day - timedelta(days=1))
    return expected, tables


@pytest.mark.parametrize("prefix", sorted(INPUTS))
def test_every_moment_of_the_listed_days_matches_the_reference_and_daytime_reading_agrees(prefix: str) -> None:
    history, config = _input(prefix)
    expected, tables = _cut_days(prefix)
    by_key = {}
    for row in expected["时刻"]:
        by_key[(row["词"], row["日期"], row["段号"], row["第几个时刻"])] = row
    seen_keys = set()
    largest = 0.0
    read_compared = read_skipped = moved = 0
    for day, table in tables.items():
        # 前一天、后一天的都带上：跨半夜连着做的那一次归开始那天，它后半截在第二天
        events = [event for event in history.events if abs((event.day - day).days) <= 1]
        cut = cut_day(table, events, history.calendars[day], history.unseen, config)
        for word, segments in cut.items():
            entry = table.words.get(word)
            last_of_source: dict[datetime, tuple[float, float, set[tuple[str, ...]], Segment, int]] = {}
            for segment in segments:
                for index, moment in enumerate(segment.moments, start=1):
                    key = (word, day.isoformat(), segment.number, index)
                    row = by_key[key]
                    seen_keys.add(key)
                    confidence = 0.5 if entry is None else entry.confidence(moment.present)
                    without = 0.5 if entry is None else entry.confidence(moment.without_new)
                    assert segment.answer is not None
                    assert (segment.answer.value, _moment(row["t"])) == (row["答案"], moment.at), key
                    assert (segment.started_at, segment.ended_at) == (_moment(row["段起"]), _moment(row["段止"])), key
                    assert {tuple(item) for item in row["在场"]} == set(moment.present), key
                    assert {tuple(item) for item in row["新信息"]} == set(moment.new), key
                    largest = max(largest, abs(confidence - row["把握"]), abs(without - row["去掉新的以后的把握"]))
                    last_of_source[moment.source_started_at] = (confidence, without, set(moment.present), segment, index)
            for source, (confidence, without, present, after, index) in last_of_source.items():
                upto = [event for event in events if event.started_at <= source]
                reading = read_moment(table, upto, history.calendars[day], config, word)
                if reading is None:
                    # 只有表里没有它，或从没自然发生过、到这一刻今天也还没自然发生的，才读不出
                    natural_so_far = any(e.word == word and not e.reminded for e in upto if e.day == day)
                    assert entry is None or (entry.first_natural is None and not natural_so_far), (word, source)
                    read_skipped += 1
                    continue
                read_compared += 1
                same = set(reading.present) == present
                same = same and _close(reading.confidence, confidence) and _close(reading.without_new, without)
                if same:
                    continue
                # 白天在一件事刚开始时这一段的时刻可能和事后整天切的不同（规格第 7 节）：只在时刻全同的地方要求相同
                assert _daytime_ats(table, upto, history.calendars[day], config, word) != [
                    moment.at for moment in after.moments[:index]
                ], (word, source)
                moved += 1
    assert seen_keys == set(by_key)
    assert largest <= TOLERANCE, largest
    print(
        f"{prefix or 'input'} moments {len(by_key)} max diff {largest:.3g}; read {read_compared}, "
        f"not readable {read_skipped}, moments moved and differing {moved}"
    )
    assert read_compared > INPUTS[prefix][1]
    assert moved == DAYTIME_SKIPPED[prefix]


def _daytime_ats(
    table: WeightTable, upto: list[Event], calendar: DayCalendar, config: WeightsConfig, word: str
) -> list[datetime]:
    """白天读看到的这一段到此刻为止每个时刻的 ``at``（和 ``read_moment`` 同一条切法）。"""

    ordered = day_occurrences(table.lane, upto, calendar.day, config)
    prior = WordPrior.of(table.words[word])
    segments = cut_word_day(word, ordered, prior, calendar, (), config, closed=False, bounds=table.day_progress_bounds)
    return [moment.at for moment in segments[-1].moments]
