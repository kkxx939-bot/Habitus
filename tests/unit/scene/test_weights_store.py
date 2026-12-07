"""权重表落盘：``<这一支的根>/weights/<lane>/<截止日>.json``，规范 JSON、只认当前版本；按代存、只许往后写或重写最晚那一代，
留最晚一代加 ``fallback_generations`` 代；读回来和写进去的是同一张表；坏文件各自明确报错、点出 lane 和日子，读"最晚一张"时
坏的跳过、往前退一代。"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from habitus.scene.weights import WeightsConfig, WeightTable, WordEntry, train_table
from habitus.scene.weights.document import SCHEMA, decode_table, encode_table
from habitus.scene.weights.store import WeightStore, WeightStoreError
from tests.unit.scene.test_weights_rules import E, lane

LANE = "session"
D1 = date(2026, 3, 2)
CONFIG = WeightsConfig(
    step=0.1,
    passes=10,
    merge_window_seconds=2700,
    gap_bands=(1, 8, 17, 33),
    day_progress=True,
    day_progress_quantiles=(0.5, 0.75, 0.9),
    day_progress_min_days=14,
    learn_reminded=True,
)


def table(through: date = D1) -> WeightTable:
    """一张真训练出来的表：带上下级、被提醒、没选上词的事。"""

    records = [
        E("w", "8:00", day=through - timedelta(days=1)),
        E("x", "9:00", day=through - timedelta(days=1)),
        E("w", "8:00", day=through),
        E("A", "9:00", day=through, reminded=True),
        E(None, "9:30", day=through),
        E("x", "10:00", day=through),
        E("B", "12:00", day=through),
    ]
    return train_table(lane(records, parents={"x": ["w"]}), CONFIG, through=through)


def store(tmp_path: Path, fallback: int = 2) -> WeightStore:
    return WeightStore(tmp_path / "scene" / LANE, lane=LANE, fallback_generations=fallback)


def test_a_written_table_reads_back_as_the_same_table_after_reopening(tmp_path: Path) -> None:
    written = table()
    path = store(tmp_path).write(written)
    assert path == tmp_path / "scene" / LANE / "weights" / LANE / f"{D1.isoformat()}.json"
    again = store(tmp_path).read(D1)
    assert again == written
    # 信息是元组、在场计数是一对整数、日子是 date
    entry = again.words["w"]
    assert all(isinstance(signal, tuple) for signal in entry.weights)
    assert all(isinstance(count, tuple) and len(count) == 2 for count in entry.presence.values())
    assert isinstance(entry.last_day, date) and all(isinstance(day, date) for day in entry.recent_days)
    assert store(tmp_path).latest() == written
    text = path.read_text(encoding="utf-8")
    assert json.loads(text)["schema"] == SCHEMA == "habitus.scene.weights/v2"
    assert json.loads(text)["day_progress_bounds"] is None  # 两天的历史不够 14 个有事的日子
    assert text == encode_table(written) and "\\u" not in text  # 紧凑、不转义中文


def test_writing_an_earlier_generation_is_refused_and_the_latest_can_be_rewritten(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    lanes.write(table(D1 + timedelta(days=1)))
    with pytest.raises(WeightStoreError, match=LANE):
        lanes.write(table(D1))
    lanes.write(table(D1 + timedelta(days=1)))  # 同一代重写
    assert lanes.days() == (D1 + timedelta(days=1),)
    other = WeightTable(
        lane="physical", through=D1 + timedelta(days=2), step=0.1, passes=10, words={}, day_progress_bounds=None
    )
    with pytest.raises(WeightStoreError, match="physical"):
        lanes.write(other)


def test_it_keeps_the_latest_generation_and_the_fallback_ones(tmp_path: Path) -> None:
    lanes = store(tmp_path, fallback=2)
    days = [D1 + timedelta(days=offset) for offset in range(5)]
    for day in days:
        lanes.write(table(day))
    assert lanes.days() == tuple(days[-3:])  # 1 + fallback_generations


@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param(lambda text: text[:-10], id="truncated"),
        pytest.param(lambda text: text.replace(SCHEMA, "habitus.scene.weights/v0"), id="other-version"),
        pytest.param(lambda text: text.replace(SCHEMA, "habitus.scene.weights/v1"), id="previous-version"),
        pytest.param(lambda text: text.replace('"day_progress_bounds":null,', ""), id="no-bounds-key"),
        pytest.param(lambda text: text.replace('"lane":"session"', '"lane":"physical"'), id="lane"),
        pytest.param(lambda text: text.replace('"through":"2026-03-02"', '"through":"2026-03-01"'), id="day"),
        pytest.param(lambda text: text.replace('"passes":10', '"passes":10.0'), id="not-canonical"),
        pytest.param(lambda text: text.replace('"natural_count":', '"natural_count":"', 1), id="bad-json"),
        pytest.param(lambda text: json.dumps(json.loads(text), ensure_ascii=False, indent=1), id="reformatted"),
    ],
)
def test_a_spoiled_file_is_refused_naming_its_lane_and_day(tmp_path: Path, spoil) -> None:  # type: ignore[no-untyped-def]
    lanes = store(tmp_path)
    path = lanes.write(table())
    path.write_text(spoil(path.read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(WeightStoreError) as raised:
        lanes.read(D1)
    assert LANE in str(raised.value) and D1.isoformat() in str(raised.value)


def test_a_document_must_match_the_lane_and_day_it_is_read_for() -> None:
    text = encode_table(table())
    assert decode_table(text, lane=LANE, through=D1) == table()
    for lane_name, day in (("physical", D1), (LANE, D1 + timedelta(days=1))):
        with pytest.raises(ValueError):
            decode_table(text, lane=lane_name, through=day)


def test_the_latest_table_skips_a_spoiled_one_and_steps_back(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    first, second = table(D1), table(D1 + timedelta(days=1))
    lanes.write(first)
    path = lanes.write(second)
    path.write_text("{}", encoding="utf-8")
    assert lanes.latest() == first
    lanes.path(D1).write_text("not json", encoding="utf-8")
    assert lanes.latest() is None
    assert store(tmp_path / "empty").latest() is None


def test_an_unexpected_entry_in_the_lane_directory_is_refused(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    path = lanes.write(table())
    (path.parent / "notes.json").write_text("{}", encoding="utf-8")
    with pytest.raises(WeightStoreError, match="notes.json"):
        lanes.days()


def test_a_table_with_words_and_signals_round_trips_exactly() -> None:
    entry = WordEntry(
        word="w",
        bias=-0.1234567890123,
        weights={("今天做过", "A"): 1e-17, ("自己离上次", "2–8 天"): -2.5},
        presence={("今天做过", "A"): (3, 1), ("自己离上次", "2–8 天"): (1, 0)},
        natural_count=4,
        usual_per_day=1.5,
        last_day=D1,
        recent_days=(D1 - timedelta(days=2), D1),
        first_natural=D1 - timedelta(days=5),
    )
    never = WordEntry("v", 0.0, {}, {}, 0, 1.0, None, (), None)
    bounds = ((("今天过了", "一半"), 14.839722222222223), (("今天过了", "四分之三"), 17.5), (("今天过了", "九成"), 20))
    written = WeightTable(
        lane=LANE, through=D1, step=1, passes=3, words={"w": entry, "v": never}, day_progress_bounds=bounds
    )
    text = encode_table(written)
    assert json.loads(text)["day_progress_bounds"] == [
        [["今天过了", "一半"], 14.839722222222223],
        [["今天过了", "四分之三"], 17.5],
        [["今天过了", "九成"], 20.0],
    ]
    again = decode_table(text, lane=LANE, through=D1)
    assert again == written and isinstance(again.step, float)
    assert again.day_progress_bounds is not None
    assert all(isinstance(signal, tuple) and isinstance(hours, float) for signal, hours in again.day_progress_bounds)


def test_a_previous_version_document_is_refused_as_an_unsupported_schema() -> None:
    text = encode_table(table()).replace(SCHEMA, "habitus.scene.weights/v1")
    with pytest.raises(ValueError, match="unsupported schema"):
        decode_table(text, lane=LANE, through=D1)
