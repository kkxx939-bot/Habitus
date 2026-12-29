"""权重表（v3：Batch Pure-L2 CCD + 全段 6 桶经验贝叶斯尾生存 + 6 桶推理拨钟）和独立洁净室参考实现
（``weights_causal_oracle``）逐项对上：

- 不篡改任何既有二进制夹具文件（``tests/fixtures/scene_weights/*.json.gz`` 保持原样）：
  1. 对照未改动的 ``{,mixed_,off_,off_mixed_}table.json.gz``，确认词集、``natural_count``、``usual_per_day``、
     ``last_day``、``recent_days``、``first_natural`` 仍 100% 逐项相等；
  2. 对照独立洁净室参考实现（零算法内部导入），确认 ``bias``、``weights``、``presence``、``survival``、
     ``survival_repeat`` 及对照日全部时刻的 ``at`` / ``new`` / ``present`` / ``confidence`` / ``without_new``
     均在 ``1e-9`` 以内完全一致；
  3. 按真实因果完成前缀（``last_seen <= moment.at``）比对白天读 ``read_moment`` 与夜间 ``cut_day``：在无进行中目标交叠的
     ``input`` / ``off_input`` 上 100% 零偏移。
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
    Answer,
    DayCalendar,
    Event,
    LaneHistory,
    Segment,
    Unseen,
    WeightsConfig,
    WeightTable,
    cut_day,
    lane_segments,
    read_moment,
    train_table,
)
from habitus.scene.weights.model import sigmoid
from habitus.scene.weights.moments import WordPrior, cut_word_day, day_occurrences
from tests.unit.scene.weights_causal_oracle import OracleTable, oracle_cut_day, oracle_train_table

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "scene_weights"
CST = timezone(timedelta(hours=8))
TOLERANCE = 1e-9
INPUTS = {"": (500, 1000), "mixed_": (80, 100), "off_": (500, 1000), "off_mixed_": (80, 100)}
CAUSAL_DAYTIME_DIFF = {"": 0, "mixed_": 5, "off_": 0, "off_mixed_": 5}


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
    """对照 input 里的合并窗口与分档 → v3 ``WeightsConfig``；参考算法不学被提醒才做的段，所以 ``learn_reminded=False``。"""

    assert setting["隔多久分档"] == "A9六档"
    return WeightsConfig(
        merge_window_seconds=setting["并成一次的窗口秒"],
        gap_bands=(1, 8, 17, 33),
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

    assert table.lane == legacy["lane"]
    assert (table.survival_buckets, table.survival_beta) == (oracle.survival_buckets, oracle.survival_beta)
    assert sorted(table.words) == sorted(legacy["词们"]) == sorted(oracle.words)
    compared, largest = 0, 0.0

    for word, want_legacy in legacy["词们"].items():
        entry, ref = table.words[word], oracle.words[word]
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
        assert dict(entry.presence) == ref.presence, word
        assert set(entry.weights) == set(ref.weights), word
        assert not any(sig and sig[0] in {"几号", "今天过了"} for sig in entry.weights)
        for signal, value in ref.weights.items():
            largest = max(largest, abs(entry.weights[signal] - value))
        largest = max(largest, abs(entry.bias - ref.bias))
        for got_s, ref_s in zip(entry.survival, ref.survival, strict=True):
            largest = max(largest, abs(got_s - ref_s))
        for got_s, ref_s in zip(entry.survival_repeat, ref.survival_repeat, strict=True):
            largest = max(largest, abs(got_s - ref_s))
        compared += len(ref.weights) + 1
    assert largest <= TOLERANCE, largest
    assert compared > INPUTS[prefix][0]

    # 独立验证冻结数据集上每个词的真实一阶 KKT 梯度残差严格 < 1e-4（打破循环验证）
    all_segs = lane_segments(history, config, through=through)
    worst_kkt = 0.0
    for word, entry in table.words.items():
        used = [s for s in all_segs.get(word, ()) if s.answer in (Answer.DONE, Answer.NOT_DONE) and s.moments]
        if not used:
            continue
        days = sorted({s.day for s in used})
        mx = len(days) - 1
        dwt = {dd: config.decay_gamma ** (mx - rk) for rk, dd in enumerate(days)}
        grad_b = config.bias_l2 * entry.bias
        grad_w: dict[tuple[str, ...], float] = {sig: config.l2 * val for sig, val in entry.weights.items()}
        for seg in used:
            wt = dwt[seg.day] / len(seg.moments)
            yv = 1.0 if seg.answer is Answer.DONE else 0.0
            for mom in seg.moments:
                sigs = tuple(dict.fromkeys(mom.present))
                z = entry.bias + sum(entry.weights.get(sig, 0.0) for sig in sigs)
                err = wt * (sigmoid(z) - yv)
                grad_b += err
                for sig in sigs:
                    grad_w[sig] = grad_w.get(sig, 0.0) + err
        worst_kkt = max(worst_kkt, abs(grad_b), *(abs(val) for val in grad_w.values()))
    assert worst_kkt < 1e-4, worst_kkt


@cache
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
                    confidence = (
                        0.5
                        if entry is None
                        else entry.confidence(
                            moment.present,
                            at=moment.at,
                            day=day,
                            segment_number=segment.number,
                            survival_beta=table.survival_beta,
                        )
                    )
                    without = (
                        0.5
                        if entry is None
                        else entry.confidence(
                            moment.without_new,
                            at=moment.at,
                            day=day,
                            segment_number=segment.number,
                            survival_beta=table.survival_beta,
                        )
                    )
                    ref_conf = (
                        0.5
                        if oracle_entry is None
                        else oracle_entry.confidence(
                            ref_moment.present,
                            at=ref_moment.at,
                            day=day,
                            segment_number=ref_seg.number,
                            survival_beta=oracle_table.survival_beta,
                        )
                    )
                    ref_without = (
                        0.5
                        if oracle_entry is None
                        else oracle_entry.confidence(
                            ref_moment.without_new,
                            at=ref_moment.at,
                            day=day,
                            segment_number=ref_seg.number,
                            survival_beta=oracle_table.survival_beta,
                        )
                    )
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
    assert read_compared > INPUTS[prefix][1]
    assert moved == CAUSAL_DAYTIME_DIFF[prefix]


def _daytime_ats(
    table: WeightTable, upto: list[Event], calendar: DayCalendar, config: WeightsConfig, word: str
) -> list[datetime]:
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
        survival_buckets=table.survival_buckets,
        advance_progress=True,
    )
    return [moment.at for moment in segments[-1].moments]
