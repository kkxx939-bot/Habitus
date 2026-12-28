"""权重表落盘（``habitus.scene.weights/v3``）：``<这一支的根>/weights/<lane>/<截止日>.json``，规范 JSON、只认当前版本；
按代存、只许往后写或重写最晚那一代，留最晚一代加 ``fallback_generations`` 代；读回来和写进去的是同一张表；坏文件与旧版
（v1 / v2）各自明确报错、点出 lane 和日子，读"最晚一张"时坏的或旧版跳过、往前退一代。"""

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
CONFIG = WeightsConfig()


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
    entry = again.words["w"]
    assert all(isinstance(signal, tuple) for signal in entry.weights)
    assert all(isinstance(count, tuple) and len(count) == 2 for count in entry.presence.values())
    assert isinstance(entry.last_day, date) and all(isinstance(day, date) for day in entry.recent_days)
    assert len(entry.survival) == 6 and len(entry.survival_repeat) == 6
    assert store(tmp_path).latest() == written
    text = path.read_text(encoding="utf-8")
    body = json.loads(text)
    assert body["schema"] == SCHEMA == "habitus.scene.weights/v3"
    assert (body["l2"], body["bias_l2"], body["decay_gamma"], body["ccd_sweeps"], body["survival_buckets"], body["survival_beta"]) == (
        4.0,
        0.25,
        0.93,
        30,
        6,
        0.6,
    )
    assert text == encode_table(written) and "\\u" not in text


def test_writing_an_earlier_generation_is_refused_and_the_latest_can_be_rewritten(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    lanes.write(table(D1 + timedelta(days=1)))
    with pytest.raises(WeightStoreError, match=LANE):
        lanes.write(table(D1))
    lanes.write(table(D1 + timedelta(days=1)))
    assert lanes.days() == (D1 + timedelta(days=1),)
    other = WeightTable(
        lane="physical",
        through=D1 + timedelta(days=2),
        l2=4.0,
        bias_l2=0.25,
        decay_gamma=0.93,
        ccd_sweeps=30,
        survival_buckets=6,
        survival_beta=0.6,
        words={},
    )
    with pytest.raises(WeightStoreError, match="physical"):
        lanes.write(other)


def test_it_keeps_the_latest_generation_and_the_fallback_ones(tmp_path: Path) -> None:
    lanes = store(tmp_path, fallback=2)
    days = [D1 + timedelta(days=offset) for offset in range(5)]
    for day in days:
        lanes.write(table(day))
    assert lanes.days() == tuple(days[-3:])


@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param(lambda text: text[:-10], id="truncated"),
        pytest.param(lambda text: text.replace(SCHEMA, "habitus.scene.weights/v0"), id="other-version"),
        pytest.param(lambda text: text.replace(SCHEMA, "habitus.scene.weights/v1"), id="v1-version"),
        pytest.param(lambda text: text.replace(SCHEMA, "habitus.scene.weights/v2"), id="v2-version"),
        pytest.param(lambda text: text.replace('"survival_beta":0.6,', ""), id="no-survival-beta-key"),
        pytest.param(lambda text: text.replace('"lane":"session"', '"lane":"physical"'), id="lane"),
        pytest.param(lambda text: text.replace('"through":"2026-03-02"', '"through":"2026-03-01"'), id="day"),
        pytest.param(lambda text: text.replace('"ccd_sweeps":30', '"ccd_sweeps":30.0'), id="not-canonical"),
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


def test_the_latest_table_skips_a_spoiled_or_v2_one_and_steps_back(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    first, second = table(D1), table(D1 + timedelta(days=1))
    lanes.write(first)
    path = lanes.write(second)
    path.write_text(encode_table(second).replace(SCHEMA, "habitus.scene.weights/v2"), encoding="utf-8")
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


def test_a_table_with_words_signals_and_survival_round_trips_exactly() -> None:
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
        survival=(1.0, 0.9, 0.6, 0.3, 0.1, 0.02),
        survival_repeat=(1.0, 0.95, 0.8, 0.5, 0.2, 0.05),
    )
    never = WordEntry("v", 0.0, {}, {}, 0, 1.0, None, (), None)
    written = WeightTable(
        lane=LANE,
        through=D1,
        l2=4.0,
        bias_l2=0.25,
        decay_gamma=0.93,
        ccd_sweeps=30,
        survival_buckets=6,
        survival_beta=0.6,
        words={"w": entry, "v": never},
    )
    text = encode_table(written)
    again = decode_table(text, lane=LANE, through=D1)
    assert again == written
    assert again.words["w"].survival == entry.survival
    assert again.words["w"].survival_repeat == entry.survival_repeat
    assert again.words["v"].survival == () and again.words["v"].survival_repeat == ()


@pytest.mark.parametrize("old_schema", ["habitus.scene.weights/v1", "habitus.scene.weights/v2"])
def test_a_previous_version_document_is_refused_as_an_unsupported_schema(old_schema: str) -> None:
    text = encode_table(table()).replace(SCHEMA, old_schema)
    with pytest.raises(ValueError, match="unsupported schema"):
        decode_table(text, lane=LANE, through=D1)


def _edited_table(change) -> str:  # type: ignore[no-untyped-def]
    body = json.loads(encode_table(table()))
    change(body)
    return json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@pytest.mark.parametrize(
    ("label", "bad_text"),
    [
        ("huge-int-overflow", encode_table(table()).replace('"l2":4.0', f'"l2":{10**400}')),
        ("deep-nested-json", "[" * 10000 + "]" * 10000),
        ("empty-signal", _edited_table(lambda b: b["words"]["w"]["weights"].insert(0, [[], 0.5]))),
        ("negative-zero-bias", encode_table(table()).replace('"bias":', '"bias":-0.0,"x":', 1)),
        (
            "increasing-survival",
            _edited_table(lambda b: b["words"]["w"].update(survival=[1.0, 0.5, 0.5000000000005, 0.3, 0.2, 0.1])),
        ),
        ("survival-not-starting-at-one", _edited_table(lambda b: b["words"]["w"].update(survival=[0.5, 0.4, 0.3, 0.2, 0.1, 0.05]))),
        ("half-empty-survival", _edited_table(lambda b: b["words"]["w"].update(survival_repeat=[]))),
        ("future-last-day", _edited_table(lambda b: b["words"]["w"].update(last_day=(D1 + timedelta(days=1)).isoformat(), recent_days=[(D1 + timedelta(days=1)).isoformat()]))),
    ],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_overflow_recursion_and_semantic_corruption_trigger_store_fallback(
    tmp_path: Path, label: str, bad_text: str
) -> None:
    lanes = store(tmp_path)
    good = table(D1 - timedelta(days=1))
    lanes.write(good)
    lanes.write(table(D1))
    lanes.path(D1).write_text(bad_text, encoding="utf-8")
    with pytest.raises(WeightStoreError):
        lanes.read(D1)
    assert lanes.latest() == good, label
