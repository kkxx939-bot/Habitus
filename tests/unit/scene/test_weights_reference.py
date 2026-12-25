"""权重表和独立洁净室参考实现（``weights_causal_oracle``，严格因果切段 NoLeak_B + 推理拨钟 P3_ord_serveOnly）逐项对上：

- 不篡改任何既有二进制夹具文件（``tests/fixtures/scene_weights/*.json.gz`` 保持原样）：
  1. 对照未改动的 ``{,mixed_,off_,off_mixed_}table.json.gz``，确认词集、``day_progress_bounds``、``natural_count``、
     ``usual_per_day``、``last_day``、``recent_days``、``first_natural`` 仍 100% 逐项相等；
  2. 对照独立洁净室因果参考实现（零算法内部导入），确认权重、常数项、``presence`` 及对照日全部时刻的在场信息、
     新信息、答案、把握与去掉新信息后的把握均在 ``1e-9`` 以内完全一致；
  3. 按真实因果完成前缀（``last_seen <= moment.at``）比对白天读 ``read_moment`` 与夜间 ``cut_day``：在无进行中目标交叠的
     ``input`` / ``off_input`` 上 100% 零偏移（``0 / 8904`` 与 ``0 / 8758``），彻底消除旧未来泄露造成的 546 处漂移。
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
from tests.unit.scene.weights_causal_oracle import OracleTable, oracle_cut_day, oracle_train_table

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "scene_weights"
CST = timezone(timedelta(hours=8))
TOLERANCE = 1e-9
#: 每一份对照数据的前缀，和它至少要比上多少项（表的权重加常数项、白天读）。
INPUTS = {"": (1000, 1000), "mixed_": (100, 100), "off_": (1000, 1000), "off_mixed_": (100, 100)}
#: 真实因果完成前缀下白天读与事后切不同的条数（仅在 ``mixed_`` 中因目标事件尚在进行或跨日合并引起，``input`` / ``off_`` 恒为 0）。
CAUSAL_DAYTIME_DIFF = {"": 0, "mixed_": 5, "off_": 0, "off_mixed_": 5}
#: 对照里"今天过了多少"的边界（与冻结 ``table.json.gz`` 一致，全量 1e-9 比对在表的测试里）。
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
    legacy = _load(f"{prefix}table.json.gz")
    through = date.fromisoformat(legacy["截止日"])
    table = train_table(history, config, through=through)
    oracle = oracle_train_table(history, config, through=through)

    assert (table.lane, table.step, table.passes) == (legacy["lane"], legacy["α"], legacy["K"])
    assert sorted(table.words) == sorted(legacy["词们"]) == sorted(oracle.words)
    compared, largest = 0, 0.0
    bounds = legacy.get("今天过了多少的边界")
    if bounds is None:
        assert table.day_progress_bounds is None and oracle.bounds is None and BOUNDS[prefix] is None
    else:
        assert table.day_progress_bounds is not None and oracle.bounds is not None
        assert [signal for signal, _ in table.day_progress_bounds] == [tuple(signal) for signal, _ in bounds]
        for (_, hours), (_, want), (_, ref_hours) in zip(
            table.day_progress_bounds, bounds, oracle.bounds, strict=True
        ):
            largest = max(largest, abs(hours - want), abs(hours - ref_hours))
        assert [round(hours, 4) for _, hours in table.day_progress_bounds] == list(BOUNDS[prefix] or ())

    for word, want_legacy in legacy["词们"].items():
        entry, ref = table.words[word], oracle.words[word]
        # 元数据与原始冻结 table.json.gz 及洁净室参考三方逐项一致
        meta = (
            entry.natural_count,
            entry.usual_per_day,
            _iso(entry.last_day),
            [day.isoformat() for day in entry.recent_days],
            _iso(entry.first_natural),
        )
        assert meta == (
            want_legacy["自然做过几次"],
            want_legacy["平时一天几次"],
            want_legacy["最近一次"],
            want_legacy["近七天做过的日子"],
            want_legacy["第一次自然发生"],
        ), word
        assert meta == (
            ref.natural_count,
            ref.usual_per_day,
            _iso(ref.last_day),
            [day.isoformat() for day in ref.recent_days],
            _iso(ref.first_natural),
        ), word
        # 权重、常数项与 presence 与洁净室 NoLeak_B 参考逐项一致
        assert dict(entry.presence) == ref.presence, word
        assert set(entry.weights) == set(ref.weights), word
        for signal, value in ref.weights.items():
            largest = max(largest, abs(entry.weights[signal] - value))
        largest = max(largest, abs(entry.bias - ref.bias))
        compared += len(ref.weights) + 1
    print(f"{prefix or 'input'} table items {compared} max diff {largest:.3g}")
    assert largest <= TOLERANCE, largest
    assert compared > INPUTS[prefix][0]


def _cut_days(prefix: str) -> tuple[dict[str, Any], dict[date, tuple[WeightTable, OracleTable]]]:
    history, config = _input(prefix)
    expected = _load(f"{prefix}moments.json.gz")
    tables: dict[date, tuple[WeightTable, OracleTable]] = {}
    for text in expected["日子"]:
        day = date.fromisoformat(text)
        before = LaneHistory(
            lane=history.lane,
            events=tuple(event for event in history.events if event.day < day),
            unseen=history.unseen,
            calendars={key: value for key, value in history.calendars.items() if key < day},
        )
        tables[day] = (
            train_table(before, config, through=day - timedelta(days=1)),
            oracle_train_table(before, config, through=day - timedelta(days=1)),
        )
    return expected, tables


@pytest.mark.parametrize("prefix", sorted(INPUTS))
def test_every_moment_of_the_listed_days_matches_the_reference_and_daytime_reading_agrees(prefix: str) -> None:
    history, config = _input(prefix)
    _, tables = _cut_days(prefix)
    largest = 0.0
    moments_compared = read_compared = read_skipped = moved = 0
    for day, (table, oracle_table) in tables.items():
        # 前一天、后一天的都带上：跨半夜连着做的那一次归开始那天，它后半截在第二天
        events = [event for event in history.events if abs((event.day - day).days) <= 1]
        cut = cut_day(table, events, history.calendars[day], history.unseen, config)
        oracle_cut = oracle_cut_day(oracle_table, events, history.calendars[day], history.unseen, config)
        assert set(cut) == set(oracle_cut), day
        for word, segments in cut.items():
            oracle_segments = oracle_cut[word]
            assert len(segments) == len(oracle_segments), (day, word)
            entry, oracle_entry = table.words.get(word), oracle_table.words.get(word)
            by_at: dict[datetime, tuple[float, float, set[tuple[str, ...]], Segment, int]] = {}
            for segment, ref_seg in zip(segments, oracle_segments, strict=True):
                assert (segment.number, segment.started_at, segment.ended_at, segment.answer, segment.reminded) == (
                    ref_seg.number,
                    ref_seg.started_at,
                    ref_seg.ended_at,
                    ref_seg.answer,
                    ref_seg.reminded,
                ), (day, word, segment.number)
                assert len(segment.moments) == len(ref_seg.moments), (day, word, segment.number)
                for index, (moment, ref_moment) in enumerate(zip(segment.moments, ref_seg.moments, strict=True), start=1):
                    assert (moment.at, moment.new, moment.present) == (
                        ref_moment.at,
                        ref_moment.new,
                        ref_moment.present,
                    ), (day, word, segment.number, index)
                    confidence = 0.5 if entry is None else entry.confidence(moment.present)
                    without = 0.5 if entry is None else entry.confidence(moment.without_new)
                    ref_conf = 0.5 if oracle_entry is None else oracle_entry.confidence(ref_moment.present)
                    ref_without = 0.5 if oracle_entry is None else oracle_entry.confidence(ref_moment.without_new)
                    largest = max(largest, abs(confidence - ref_conf), abs(without - ref_without))
                    moments_compared += 1
                    by_at[moment.at] = (confidence, without, set(moment.present), segment, index)
            for at_time, (confidence, without, present, after, index) in by_at.items():
                upto = [event for event in events if event.last_seen <= at_time]
                if not day_occurrences(table.lane, upto, day, config):
                    continue
                reading = read_moment(table, upto, history.calendars[day], config, word)
                if reading is None:
                    natural_so_far = any(e.word == word and not e.reminded for e in upto if e.day == day)
                    assert entry is None or (entry.first_natural is None and not natural_so_far), (word, at_time)
                    read_skipped += 1
                    continue
                read_compared += 1
                same = set(reading.present) == present
                same = same and _close(reading.confidence, confidence) and _close(reading.without_new, without)
                if same:
                    continue
                assert reading.segment_number != after.number or _daytime_ats(
                    table, upto, history.calendars[day], config, word
                ) != [moment.at for moment in after.moments[:index]], (word, at_time)
                moved += 1
    assert largest <= TOLERANCE, largest
    print(
        f"{prefix or 'input'} moments {moments_compared} max diff {largest:.3g}; read {read_compared}, "
        f"not readable {read_skipped}, causal daytime diff {moved}"
    )
    assert read_compared > INPUTS[prefix][1]
    assert moved == CAUSAL_DAYTIME_DIFF[prefix]


def _daytime_ats(
    table: WeightTable, upto: list[Event], calendar: DayCalendar, config: WeightsConfig, word: str
) -> list[datetime]:
    """白天读看到的这一段到此刻为止每个时刻的 ``at``（和 ``read_moment`` 同一条切法，开启 ``advance_progress=True``）。"""

    ordered = day_occurrences(table.lane, upto, calendar.day, config)
    prior = WordPrior.of(table.words[word])
    segments = cut_word_day(
        word,
        ordered,
        prior,
        calendar,
        (),
        config,
        closed=False,
        bounds=table.day_progress_bounds,
        advance_progress=True,
    )
    return [moment.at for moment in segments[-1].moments]
