"""提醒表记录落盘（裁定 128）：``<这一支的根>/gate/<lane>/<日子>.json``，一天一份规范 JSON、只认当前版本；读回来和写进去的
相同，同一天重写整份盖掉；坏文件各自报存储自己的错误、点出 lane 和日子；``latest()`` 与 ``latest(before=)`` 坏的跳过、往前退；
清旧文件不删盘上最晚一份读得出的。"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.scene.weights.gate_day import GateDay, SettledDay
from habitus.scene.weights.gate_document import GATE_SCHEMA, decode_day, encode_day
from habitus.scene.weights.gate_model import GateTable
from habitus.scene.weights.gate_store import GateStore, GateStoreError
from tests.unit.scene.test_gate_day import settle
from tests.unit.scene.test_gate_facts import D0, D1, LANE, T

D2 = D1 + timedelta(days=1)


def settled() -> SettledDay:
    """一天里说了的、到线的、没到线的、早上静默的都有。"""

    from habitus.scene.weights.gate_model import Mode, WordGate

    last_night = GateTable(target=0.2, line=0.6, words={"v": WordGate(Mode.SILENT, 2, 1), "x": WordGate()})
    return settle(last_night, {"w": [(T("9:30"), T("9:30"))]}, previous=D0 - timedelta(days=1))


def record() -> GateDay:
    return settled().record


def store(tmp_path: Path, lane: str = LANE) -> GateStore:
    return GateStore(tmp_path / "scene" / LANE, lane=lane)


def empty(day: date, *, line: float = 0.55, previous: date | None = None) -> GateDay:
    return GateDay(
        lane=LANE,
        day=day,
        table_through=day - timedelta(days=1),
        previous=previous,
        line=line,
        segments=(),
        table=GateTable(target=0.2, line=line),
    )


def test_a_written_day_reads_back_the_same_after_reopening(tmp_path: Path) -> None:
    written = record()
    assert {item.reached_at is None for item in written.segments} == {True, False}
    assert any(item.said for item in written.segments)
    path = store(tmp_path).write(written)
    assert path == tmp_path / "scene" / LANE / "gate" / LANE / f"{D1.isoformat()}.json"
    again = store(tmp_path).read(D1)
    assert again == written
    text = path.read_text(encoding="utf-8")
    body = json.loads(text)
    assert body["schema"] == GATE_SCHEMA == "habitus.scene.gate/v1"
    assert set(body) == {"schema", "lane", "day", "table_through", "previous", "line", "segments", "table"}
    assert set(body["segments"][0]) == {
        "word",
        "number",
        "opened_at",
        "ended_at",
        "answer",
        "said",
        "bucket",
        "counted",
        "result",
        "reached_at",
        "confidence",
        "before",
        "said_after_start",
    }
    assert set(body["table"]) == {"target", "line", "words"}
    assert body["table"]["words"]["x"] == {"mode": "提醒", "misses": 0, "hits": 0}
    reached = next(item for item in body["segments"] if item["reached_at"] is not None)
    assert reached["reached_at"].endswith("+08:00")
    assert body["previous"] == (D0 - timedelta(days=1)).isoformat()
    assert text == encode_day(written) and "\\u" not in text and "说了" in text
    assert store(tmp_path).days() == (D1,)
    assert store(tmp_path).latest() == written


def test_a_starting_record_has_no_previous(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    lanes.write(empty(D1))
    assert json.loads(lanes.path(D1).read_text(encoding="utf-8"))["previous"] is None
    assert lanes.read(D1).previous is None


def test_rewriting_the_same_day_replaces_it_byte_for_byte(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    path = lanes.write(record())
    first = path.read_bytes()
    lanes.write(record())
    assert path.read_bytes() == first
    lanes.write(empty(D1))
    assert lanes.read(D1) == empty(D1)


def _plant(tmp_path: Path, day: date, text: str) -> Path:
    directory = tmp_path / "scene" / LANE / "gate" / LANE
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{day.isoformat()}.json"
    path.write_text(text, encoding="utf-8")
    return path


def _edited(change: Any) -> str:
    body = json.loads(encode_day(record()))
    change(body)
    return json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _first_segment(key: str, value: Any) -> Any:
    def change(body: dict[str, Any]) -> None:
        body["segments"][0][key] = value

    return change


def _reached(change: Any) -> Any:
    def edit(body: dict[str, Any]) -> None:
        item = next(item for item in body["segments"] if item["reached_at"] is not None)
        change(item)

    return edit


SPOILED = [
    ("坏的 JSON", D1, "{not json"),
    ("不是对象", D1, "[]"),
    ("别的版本号", D1, encode_day(record()).replace(GATE_SCHEMA, "habitus.scene.gate/v0")),
    ("文件名的日子和文件里的对不上", D2, encode_day(record())),
    ("lane 对不上", D1, _edited(lambda body: body.update(lane="physical"))),
    ("重新编码和原文不同", D1, json.dumps(json.loads(encode_day(record())), ensure_ascii=False, indent=1)),
    ("少了顶层一栏", D1, _edited(lambda body: body.pop("previous"))),
    ("多了顶层一栏", D1, _edited(lambda body: body.update(extra=1))),
    ("段少了一栏", D1, _edited(lambda body: body["segments"][0].pop("before"))),
    ("段多了一栏", D1, _edited(lambda body: body["segments"][0].update(kind="x"))),
    ("表少了一栏", D1, _edited(lambda body: body["table"].pop("target"))),
    ("说了不是布尔", D1, _edited(_first_segment("said", 0))),
    ("进线不是布尔", D1, _edited(_first_segment("counted", "true"))),
    ("在前不是布尔", D1, _edited(_reached(lambda item: item.update(before=1)))),
    ("撞车不是布尔", D1, _edited(_first_segment("said_after_start", 1))),
    ("只在一部分段写撞车", D1, _edited(lambda body: body["segments"][0].pop("said_after_start"))),
    ("段号是小数", D1, _edited(_first_segment("number", 1.0))),
    ("段号是字符串", D1, _edited(_first_segment("number", "1"))),
    ("把握是字符串", D1, _edited(_reached(lambda item: item.update(confidence="0.7")))),
    ("线是整数", D1, _edited(lambda body: body.update(line=1))),
    ("时刻不带时差", D1, _edited(_reached(lambda item: item.update(reached_at=item["reached_at"][:19])))),
    ("开段不带时差", D1, _edited(_first_segment("opened_at", "2026-03-02T08:00:00"))),
    ("答案不认得", D1, _edited(_first_segment("answer", "做完了"))),
    ("归类不认得", D1, _edited(_first_segment("bucket", "第5关"))),
    ("上一份不是日子", D1, _edited(lambda body: body.update(previous="昨天"))),
    ("截止日不早于这一天", D1, _edited(lambda body: body.update(table_through=D1.isoformat()))),
    ("状态不认得", D1, _edited(lambda body: body["table"]["words"]["v"].update(mode="睡着"))),
    ("连错是负数", D1, _edited(lambda body: body["table"]["words"]["v"].update(misses=-1))),
    ("连对是布尔", D1, _edited(lambda body: body["table"]["words"]["v"].update(hits=True))),
    ("目标不在三档里", D1, _edited(lambda body: body["table"].update(target=0.3))),
    ("段不按词和段号排", D1, _edited(lambda body: body["segments"].reverse())),
]


@pytest.mark.parametrize(("label", "day", "text"), SPOILED, ids=[item[0] for item in SPOILED])
def test_a_spoiled_file_is_refused_naming_its_lane_and_day(tmp_path: Path, label: str, day: date, text: str) -> None:
    _plant(tmp_path, day, text)
    with pytest.raises(GateStoreError, match=rf"{LANE}.*{day.isoformat()}") as caught:
        store(tmp_path).read(day)
    assert caught.type is GateStoreError, label


def test_the_document_round_trips_and_another_version_is_refused_for_its_version(tmp_path: Path) -> None:
    text = encode_day(record())
    assert encode_day(decode_day(text, lane=LANE, day=D1)) == text
    _plant(tmp_path, D1, text.replace(GATE_SCHEMA, "habitus.scene.gate/v2"))
    with pytest.raises(GateStoreError, match="unsupported schema: 'habitus.scene.gate/v2'"):
        store(tmp_path).read(D1)


def test_latest_skips_spoiled_files_and_steps_back(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    assert lanes.latest() is None and lanes.latest(before=D2) is None
    lanes.write(empty(D0, line=0.58))
    lanes.write(record())
    _plant(tmp_path, D2, "{not json")
    assert lanes.days() == (D0, D1, D2)
    assert lanes.latest() == record()
    assert lanes.latest(before=D2 + timedelta(days=1)) == record()
    assert lanes.latest(before=D2) == record()
    assert lanes.latest(before=D1) == empty(D0, line=0.58)
    assert lanes.latest(before=D0) is None
    _plant(tmp_path, D1, "{not json")
    assert lanes.latest() == empty(D0, line=0.58)
    assert lanes.latest(before=D2) == empty(D0, line=0.58)


def test_an_unexpected_entry_in_the_directory_is_refused(tmp_path: Path) -> None:
    _plant(tmp_path, D1, encode_day(record())).with_name("notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(GateStoreError, match="notes.txt"):
        store(tmp_path).days()


def test_a_record_of_another_lane_cannot_be_written(tmp_path: Path) -> None:
    with pytest.raises(GateStoreError, match="physical"):
        store(tmp_path, lane="physical").write(record())


def test_prune_drops_days_older_than_the_kept_window(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    for offset in range(5):
        lanes.write(empty(D1 + timedelta(days=offset)))
    assert lanes.prune(D1 + timedelta(days=4), kept_days=2) == 2
    assert lanes.days() == tuple(D1 + timedelta(days=offset) for offset in (2, 3, 4))


def test_prune_keeps_the_latest_readable_record_even_when_it_is_older_than_the_window(tmp_path: Path) -> None:
    """机器停了很久：最晚一份也早于清的线，它留着（下一晚接着它算），更早的照删。"""

    lanes = store(tmp_path)
    for offset in range(3):
        lanes.write(empty(D1 + timedelta(days=offset)))
    assert lanes.prune(D1 + timedelta(days=400), kept_days=366) == 2
    assert lanes.days() == (D2 + timedelta(days=1),)
    assert lanes.latest() == empty(D2 + timedelta(days=1))


def test_prune_keeps_the_latest_readable_record_when_the_newest_file_is_spoiled(tmp_path: Path) -> None:
    """日子最晚的那个文件坏了：保的是读得出的那一份，不是坏文件的日子。"""

    lanes = store(tmp_path)
    for offset in range(3):
        lanes.write(empty(D1 + timedelta(days=offset)))
    spoiled = D1 + timedelta(days=10)
    _plant(tmp_path, spoiled, "{not json")
    assert lanes.prune(D1 + timedelta(days=400), kept_days=366) == 3
    assert lanes.days() == (D2 + timedelta(days=1),)
    assert lanes.latest() == empty(D2 + timedelta(days=1))


def test_prune_with_nothing_readable_drops_by_day_only(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    _plant(tmp_path, D0, "{not json")
    _plant(tmp_path, D1, "{not json")
    assert lanes.prune(D1, kept_days=0) == 1
    assert lanes.days() == (D1,)


def test_explicit_said_after_start_round_trips_and_legacy_records_fall_back(tmp_path: Path) -> None:
    """新文件显式保留 ``said_after_start``（区分「已做」+DONE 与真撞车）；旧盘文件缺此栏时兼容解码并按旧口径回退。"""

    from habitus.scene.weights.gate_day import GateEntry
    from habitus.scene.weights.gate_model import Bucket, Result
    from habitus.scene.weights.model import Answer

    both = GateDay(
        lane=LANE,
        day=D1,
        table_through=D0,
        previous=None,
        line=0.6,
        segments=(
            GateEntry(
                "a",
                1,
                T("8:00"),
                T("10:00"),
                Answer.DONE,
                True,
                Bucket.SAID,
                False,
                Result.UNCOUNTED,
                T("9:00"),
                0.7,
                True,
                said_after_start=False,
            ),
            GateEntry(
                "b",
                1,
                T("8:00"),
                T("10:00"),
                Answer.DONE,
                True,
                Bucket.SAID,
                False,
                Result.UNCOUNTED,
                T("9:00"),
                0.7,
                True,
                said_after_start=True,
            ),
        ),
        table=GateTable(target=0.2, line=0.6),
    )
    lanes = store(tmp_path)
    lanes.write(both)
    reloaded = lanes.read(D1)
    assert reloaded == both
    assert [item.said_after_start for item in reloaded.segments] == [False, True]

    # 旧盘文件：所有段均缺 said_after_start → 解码成功且 SAID+DONE+UNCOUNTED 回退为 True
    raw = json.loads(encode_day(both))
    for seg_body in raw["segments"]:
        seg_body.pop("said_after_start")
    legacy_text = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    decoded_legacy = decode_day(legacy_text, lane=LANE, day=D1)
    assert [item.said_after_start for item in decoded_legacy.segments] == [True, True]
