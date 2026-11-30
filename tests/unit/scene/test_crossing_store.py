"""过线记录落盘：``<这一支的根>/crossings/<lane>/<日子>.json``，一天一份规范 JSON、只认当前版本；读回来和写进去的相同，
同一天重写整份盖掉；坏文件各自报存储自己的错误、点出 lane 和日子；找盘上最晚一份的日子时坏的跳过、往前退；按天数清旧的。
另有权重表存储的"截止日早于某一天的最晚一张"。"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from habitus.scene.weights.crossing_document import CROSSING_SCHEMA, encode_day
from habitus.scene.weights.crossing_store import CrossingStore, CrossingStoreError
from habitus.scene.weights.crossings import DayCrossings
from habitus.scene.weights.store import WeightStore
from tests.unit.scene.test_weights_crossings import D0, D1, LANE, E, cross, entry, table

D2 = D1 + timedelta(days=1)


def record() -> DayCrossings:
    """一天里过线的、没过线的、不知道的、别的事推过线的都有。"""

    w = entry("w", weights={("今天做过", "A"): 1.0})
    v = entry("v", bias=1.0, natural=3)
    z = entry("z")
    events = [E("B", "8:00"), E("A", "9:00"), E("w", "11:00"), E("v", "12:00", reminded=True), E("z", "13:00")]
    return cross([w, v, z], events).record


def store(tmp_path: Path, lane: str = LANE) -> CrossingStore:
    return CrossingStore(tmp_path / "scene" / LANE, lane=lane)


def test_a_written_day_reads_back_the_same_after_reopening(tmp_path: Path) -> None:
    written = record()
    assert {item.crossing is None for item in written.segments} == {True, False}
    path = store(tmp_path).write(written)
    assert path == tmp_path / "scene" / LANE / "crossings" / LANE / f"{D1.isoformat()}.json"
    again = store(tmp_path).read(D1)
    assert again == written
    assert again.table_through == D0 and again.line == 0.67 and again.min_occurrences == 10
    crossed = next(item.crossing for item in again.segments if item.crossing is not None)
    assert all(isinstance(signal, tuple) for signal in crossed.new)
    text = path.read_text(encoding="utf-8")
    assert json.loads(text)["schema"] == CROSSING_SCHEMA == "habitus.scene.crossings/v1"
    assert text == encode_day(written) and "\\u" not in text
    assert store(tmp_path).days() == (D1,) and store(tmp_path).latest_day() == D1


def test_rewriting_the_same_day_replaces_it_byte_for_byte(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    path = lanes.write(record())
    first = path.read_bytes()
    lanes.write(record())
    assert path.read_bytes() == first
    empty = DayCrossings(lane=LANE, day=D1, table_through=D0, line=0.67, min_occurrences=10, segments=())
    lanes.write(empty)
    assert lanes.read(D1) == empty


def _plant(tmp_path: Path, day: date, text: str) -> Path:
    directory = tmp_path / "scene" / LANE / "crossings" / LANE
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{day.isoformat()}.json"
    path.write_text(text, encoding="utf-8")
    return path


def _other_lane() -> str:
    body = json.loads(encode_day(record()))
    body["lane"] = "physical"
    return json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@pytest.mark.parametrize(
    ("label", "day", "text"),
    [
        ("坏的 JSON", D1, "{not json"),
        ("别的版本号", D1, encode_day(record()).replace(CROSSING_SCHEMA, "habitus.scene.crossings/v0")),
        ("文件名的日子和文件里的对不上", D2, encode_day(record())),
        ("lane 对不上", D1, _other_lane()),
        ("重新编码和原文不同", D1, json.dumps(json.loads(encode_day(record())), ensure_ascii=False, indent=1)),
        ("少了字段", D1, encode_day(record()).replace('"min_occurrences":10,', "")),
    ],
)
def test_a_spoiled_file_is_refused_naming_its_lane_and_day(tmp_path: Path, label: str, day: date, text: str) -> None:
    _plant(tmp_path, day, text)
    with pytest.raises(CrossingStoreError, match=rf"{LANE}.*{day.isoformat()}") as caught:
        store(tmp_path).read(day)
    assert caught.type is CrossingStoreError, label


def test_the_latest_day_skips_a_spoiled_file_and_steps_back(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    assert lanes.latest_day() is None
    lanes.write(record())
    _plant(tmp_path, D2, "{not json")
    assert lanes.days() == (D1, D2)
    assert lanes.latest_day() == D1
    _plant(tmp_path, D1, "{not json")
    assert lanes.latest_day() is None


def test_an_unexpected_entry_in_the_directory_is_refused(tmp_path: Path) -> None:
    _plant(tmp_path, D1, encode_day(record())).with_name("notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(CrossingStoreError, match="notes.txt"):
        store(tmp_path).days()


def test_a_record_of_another_lane_cannot_be_written(tmp_path: Path) -> None:
    with pytest.raises(CrossingStoreError, match="physical"):
        store(tmp_path, lane="physical").write(record())


def test_prune_drops_days_older_than_the_kept_window(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    base = record()
    for offset in range(5):
        day = D1 + timedelta(days=offset)
        lanes.write(DayCrossings(LANE, day, day - timedelta(days=1), 0.67, 10, base.segments if offset == 0 else ()))
    removed = lanes.prune(D1 + timedelta(days=4), kept_days=2)
    assert removed == 2
    assert lanes.days() == tuple(D1 + timedelta(days=offset) for offset in (2, 3, 4))


def test_the_latest_weight_table_before_a_day(tmp_path: Path) -> None:
    weights = WeightStore(tmp_path / "scene" / LANE, lane=LANE, fallback_generations=2)
    for through in (D0 - timedelta(days=3), D0, D1 + timedelta(days=2)):
        weights.write(table(entry("w"), through=through))
    assert weights.latest(before=D1 + timedelta(days=2)).through == D0  # type: ignore[union-attr]
    assert weights.latest(before=D1).through == D0  # type: ignore[union-attr]
    assert weights.latest(before=D0).through == D0 - timedelta(days=3)  # type: ignore[union-attr]
    assert weights.latest(before=D0 - timedelta(days=3)) is None
    assert weights.latest().through == D1 + timedelta(days=2)  # type: ignore[union-attr]
    weights.path(D0).write_text("{not json", encoding="utf-8")
    assert weights.latest(before=D1).through == D0 - timedelta(days=3)  # type: ignore[union-attr]


def test_another_schema_version_is_refused_for_its_version(tmp_path: Path) -> None:
    _plant(tmp_path, D1, encode_day(record()).replace(CROSSING_SCHEMA, "habitus.scene.crossings/v2"))
    with pytest.raises(CrossingStoreError, match="unsupported schema: 'habitus.scene.crossings/v2'"):
        store(tmp_path).read(D1)
