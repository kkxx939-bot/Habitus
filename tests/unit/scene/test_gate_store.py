from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.scene.weights.gate_day import GateDay, GateEntry, GateReplayState, SettledDay
from habitus.scene.weights.gate_document import (
    GATE_SCHEMA,
    REPLAY_SCHEMA,
    decode_day,
    decode_replay,
    encode_day,
    encode_replay,
)
from habitus.scene.weights.gate_model import Bucket, GateTable, Result, WordGate
from habitus.scene.weights.gate_store import GateStore, GateStoreError
from habitus.scene.weights.model import Answer
from tests.unit.scene.test_gate_day import settle
from tests.unit.scene.test_gate_facts import D0, D1, LANE, T

D2 = D1 + timedelta(days=1)


def settled() -> SettledDay:
    last_night = GateTable(
        target=0.2,
        line=0.7,
        words={"v": WordGate(offset=0.16, muted_until=D1 + timedelta(days=5)), "x": WordGate(offset=0.08)},
    )
    return settle(last_night, {"w": [(T("9:00"), T("9:05"))]}, previous=D0 - timedelta(days=1))


def record() -> GateDay:
    return replace(settled().record, previous_digest="b" * 64)


def store(tmp_path: Path, lane: str = LANE) -> GateStore:
    return GateStore(tmp_path / "scene" / LANE, lane=lane)


def empty(day: date, *, line: float = 0.7, previous: date | None = None) -> GateDay:
    return GateDay(
        lane=LANE,
        day=day,
        table_through=day - timedelta(days=1),
        previous=previous,
        line=line,
        segments=(),
        table=GateTable(target=round(0.90 - line, 10), line=line),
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
    assert body["schema"] == GATE_SCHEMA == "habitus.scene.gate/v2"
    assert set(body) == {
        "schema",
        "lane",
        "day",
        "table_through",
        "previous",
        "previous_digest",
        "line",
        "said_digest",
        "segments",
        "table",
    }
    assert set(body["table"]) == {"target", "line", "words"}
    assert body["table"]["words"]["v"] == {"offset": 0.16, "muted_until": (D1 + timedelta(days=5)).isoformat()}
    assert body["table"]["words"]["x"] == {"offset": 0.08, "muted_until": None}
    reached = next(item for item in body["segments"] if item["reached_at"] is not None)
    assert reached["reached_at"].endswith("+08:00")
    assert text == encode_day(written) and "\\u" not in text and "说了" in text
    assert store(tmp_path).days() == (D1,)
    assert store(tmp_path).latest() == written


def test_a_starting_record_has_no_previous_and_rewriting_replaces_byte_for_byte(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    lanes.write(empty(D1))
    assert json.loads(lanes.path(D1).read_text(encoding="utf-8"))["previous"] is None
    path = lanes.write(record())
    first = path.read_bytes()
    lanes.write(record())
    assert path.read_bytes() == first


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
    ("v0 版本", D1, encode_day(record()).replace(GATE_SCHEMA, "habitus.scene.gate/v0")),
    ("v1 旧版", D1, encode_day(record()).replace(GATE_SCHEMA, "habitus.scene.gate/v1")),
    ("文件名的日子和文件里的对不上", D2, encode_day(record())),
    ("lane 对不上", D1, _edited(lambda body: body.update(lane="physical"))),
    ("重新编码和原文不同", D1, json.dumps(json.loads(encode_day(record())), ensure_ascii=False, indent=1)),
    ("少了顶层一栏", D1, _edited(lambda body: body.pop("previous"))),
    ("非起步记录前序表指纹为空", D1, _edited(lambda body: body.update(previous_digest=None))),
    ("前序表指纹非十六进制", D1, _edited(lambda body: body.update(previous_digest="z" * 64))),
    ("前序表指纹不是字符串", D1, _edited(lambda body: body.update(previous_digest=123))),
    ("起步记录带前序表指纹", D1, _edited(lambda body: body.update(previous=None, previous_digest="a" * 64))),
    ("单边带跨接输入表", D1, _edited(lambda body: body.update(carried_input={"target": 0.2, "line": 0.7, "words": {}}))),
    ("单边带跨接指纹", D1, _edited(lambda body: body.update(bypassed_digest="c" * 64))),
    (
        "跨接指纹与前序指纹相同",
        D1,
        _edited(
            lambda body: body.update(
                carried_input={"target": 0.2, "line": 0.7, "words": {}}, bypassed_digest="b" * 64
            )
        ),
    ),
    (
        "跨接输入表与前序指纹不匹配",
        D1,
        _edited(
            lambda body: body.update(
                carried_input={"target": 0.2, "line": 0.7, "words": {"v": {"offset": 0.09, "muted_until": None}}},
                bypassed_digest="c" * 64,
            )
        ),
    ),
    (
        "跨接字段为空值",
        D1,
        _edited(lambda body: body.update(carried_input=None, bypassed_digest=None)),
    ),
    ("证据计数为空值", D1, _edited(lambda body: body.update(evidence_counts=None))),
    ("证据计数非两项整数", D1, _edited(lambda body: body.update(said_digest="a" * 64, evidence_counts=[1]))),
    ("证据计数含布尔", D1, _edited(lambda body: body.update(said_digest="a" * 64, evidence_counts=[True, 0]))),
    ("空指纹却带证据计数", D1, _edited(lambda body: body.update(evidence_counts=[1, 0]))),
    ("前序证据计数为空值", D1, _edited(lambda body: body.update(previous_evidence_counts=None))),
    ("起步记录带前序证据计数", D1, _edited(lambda body: body.update(previous=None, previous_digest=None, previous_evidence_counts=[1, 0]))),
    ("少了证据指纹", D1, _edited(lambda body: body.pop("said_digest"))),
    ("证据指纹非十六进制", D1, _edited(lambda body: body.update(said_digest="z" * 64))),
    ("证据指纹不是字符串", D1, _edited(lambda body: body.update(said_digest=123))),
    ("多了顶层一栏", D1, _edited(lambda body: body.update(extra=1))),
    ("段少了一栏", D1, _edited(lambda body: body["segments"][0].pop("before"))),
    ("段多了一栏", D1, _edited(lambda body: body["segments"][0].update(kind="x"))),
    ("表少了一栏", D1, _edited(lambda body: body["table"].pop("target"))),
    ("说了不是布尔", D1, _edited(_first_segment("said", 0))),
    ("计分不是布尔", D1, _edited(_first_segment("counted", "true"))),
    ("在前不是布尔", D1, _edited(_reached(lambda item: item.update(before=1)))),
    ("撞车不是布尔", D1, _edited(_first_segment("said_after_start", 1))),
    ("缺撞车栏", D1, _edited(lambda body: body["segments"][0].pop("said_after_start"))),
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
    ("偏移是负数", D1, _edited(lambda body: body["table"]["words"]["v"].update(offset=-0.1))),
    ("偏移是布尔", D1, _edited(lambda body: body["table"]["words"]["v"].update(offset=True))),
    ("冷却日不是日期", D1, _edited(lambda body: body["table"]["words"]["v"].update(muted_until="明天"))),
    ("目标不在三档里", D1, _edited(lambda body: body["table"].update(target=0.3))),
    ("目标与基准线不匹配", D1, _edited(lambda body: body["table"].update(target=0.2, line=0.01))),
    ("历史记录线非法", D1, _edited(lambda body: body.update(line=-1.0))),
    ("上一份日子不早于当天", D1, _edited(lambda body: body.update(previous=D1.isoformat()))),
    ("段号非正", D1, _edited(_first_segment("number", 0))),
    ("把握超界", D1, _edited(_reached(lambda item: item.update(confidence=5.0)))),
    ("未说却标撞车", D1, _edited(_first_segment("said_after_start", True))),
    ("超大整数溢出", D1, encode_day(record()).replace('"offset":0.16', f'"offset":{10**400}')),
    ("深层嵌套 JSON", D1, "[" * 10000 + "]" * 10000),
    ("段不按词和段号排", D1, _edited(lambda body: body["segments"].reverse())),
]


@pytest.mark.parametrize(("label", "day", "text"), SPOILED, ids=[item[0] for item in SPOILED])
def test_a_spoiled_file_is_refused_naming_its_lane_and_day(tmp_path: Path, label: str, day: date, text: str) -> None:
    _plant(tmp_path, day, text)
    with pytest.raises(GateStoreError, match=rf"{LANE}.*{day.isoformat()}") as caught:
        store(tmp_path).read(day)
    assert caught.type is GateStoreError, label


def test_latest_skips_v1_and_spoiled_files_and_steps_back(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    assert lanes.latest() is None and lanes.latest(before=D2) is None
    lanes.write(empty(D0, line=0.75))
    lanes.write(record())
    _plant(tmp_path, D2, encode_day(record()).replace(GATE_SCHEMA, "habitus.scene.gate/v1"))
    assert lanes.days() == (D0, D1, D2)
    assert lanes.latest() == record()
    assert lanes.latest(before=D2) == record()
    assert lanes.latest(before=D1) == empty(D0, line=0.75)
    _plant(tmp_path, D1, "{not json")
    assert lanes.latest() == empty(D0, line=0.75)


def test_unexpected_entry_other_lane_and_prune(tmp_path: Path) -> None:
    _plant(tmp_path, D1, encode_day(record())).with_name("notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(GateStoreError, match="notes.txt"):
        store(tmp_path).days()
    with pytest.raises(GateStoreError, match="physical"):
        store(tmp_path, lane="physical").write(record())

    lanes = store(tmp_path / "p")
    for offset in range(3):
        lanes.write(empty(D1 + timedelta(days=offset)))
    assert lanes.prune(D1 + timedelta(days=400), kept_days=366) == 2
    assert lanes.days() == (D2 + timedelta(days=1),)


def test_explicit_said_after_start_round_trips_exactly(tmp_path: Path) -> None:
    both = GateDay(
        lane=LANE,
        day=D1,
        table_through=D0,
        previous=None,
        line=0.7,
        segments=(
            GateEntry("a", 1, T("8:00"), T("10:00"), Answer.DONE, True, Bucket.SAID, False, Result.UNCOUNTED, T("9:00"), 0.8, True, said_after_start=False),
            GateEntry("b", 1, T("8:00"), T("10:00"), Answer.DONE, True, Bucket.SAID, False, Result.UNCOUNTED, T("9:00"), 0.8, True, said_after_start=True),
        ),
        table=GateTable(target=0.2, line=0.7),
    )
    lanes = store(tmp_path)
    lanes.write(both)
    reloaded = lanes.read(D1)
    assert reloaded == both and decode_day(encode_day(both), lane=LANE, day=D1) == both
    assert [item.said_after_start for item in reloaded.segments] == [False, True]


def test_legacy_v2_record_without_previous_digest_decodes_and_non_root_null_encode_refused(tmp_path: Path) -> None:
    legacy_text = _edited(lambda body: body.pop("previous_digest"))
    _plant(tmp_path, D1, legacy_text)
    loaded = store(tmp_path).read(D1)
    assert loaded == replace(record(), previous_digest=None)
    assert store(tmp_path).latest() == loaded
    with pytest.raises(GateStoreError, match="previous_digest"):
        store(tmp_path).write(loaded)


def test_carried_input_and_bypassed_digest_round_trip_canonical(tmp_path: Path) -> None:
    from habitus.runtime.generation_gate import compute_table_digest

    carried_table = GateTable(0.2, 0.7, {"v": WordGate(0.08, D1 + timedelta(days=6))})
    carried = replace(
        record(),
        previous_digest=compute_table_digest(carried_table),
        carried_input=carried_table,
        bypassed_digest="c" * 64,
    )
    lanes = store(tmp_path)
    path = lanes.write(carried)
    assert lanes.read(D1) == carried
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["bypassed_digest"] == "c" * 64
    assert body["carried_input"]["words"]["v"] == {"offset": 0.08, "muted_until": (D1 + timedelta(days=6)).isoformat()}

    tampered = replace(carried, previous_digest="b" * 64)
    with pytest.raises(GateStoreError, match="carried_input"):
        lanes.write(tampered)

    counted = replace(record(), said_digest="d" * 64, evidence_counts=(2, 3), previous_evidence_counts=(1, 2))
    lanes.write(counted)
    assert lanes.read(D1) == counted
    body_c = json.loads(lanes.path(D1).read_text(encoding="utf-8"))
    assert body_c["evidence_counts"] == [2, 3] and body_c["previous_evidence_counts"] == [1, 2]


def test_replay_checkpoint_round_trips_is_ignored_by_days_and_rejects_corruption(tmp_path: Path) -> None:
    lanes = store(tmp_path)
    lanes.write(empty(D0))
    state = GateReplayState(
        lane=LANE,
        from_day=D1,
        base_day=D0,
        base_table=GateTable(0.2, 0.7, {"v": WordGate(0.08, D1 + timedelta(days=7))}),
        old_base_table=GateTable(0.2, 0.7),
    )
    assert lanes.read_replay() is None
    path = lanes.write_replay(state)
    assert path == lanes.replay_path() and lanes.days() == (D0,)
    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == REPLAY_SCHEMA
    assert lanes.read_replay() == state and decode_replay(encode_replay(state), lane=LANE) == state
    path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(GateStoreError, match="corrupt"):
        lanes.read_replay()
    lanes.clear_replay()
    assert lanes.read_replay() is None

    # 按日独立旁路检查点与主检查点共存时取更早断点日；主检查点字节损坏时仍可读出完好旁路检查点，clear_replay 一并清理
    later = GateReplayState(lane=LANE, from_day=D2, base_day=D1, base_table=GateTable(0.2, 0.7))
    lanes.write_replay(later)
    lanes.add_replay_checkpoint(state)
    assert lanes.days() == (D0,)
    assert lanes.read_replay() == state
    lanes.replay_path().write_text("{corrupt", encoding="utf-8")
    assert lanes.read_replay() == state
    assert lanes.read_replay_details() == (state, True, False)
    lanes.clear_replay()
    assert lanes.read_replay() is None and not lanes.replay_day_path(D1).exists()

    # clear_readable_replays 按 [not_before, not_after] 定界清理，绝不误删未回放的更早或更晚检查点
    d3 = D2 + timedelta(days=1)
    s1 = GateReplayState(lane=LANE, from_day=D1, base_day=D0, base_table=GateTable(0.2, 0.7))
    s2 = GateReplayState(lane=LANE, from_day=D2, base_day=D1, base_table=GateTable(0.2, 0.7))
    s3 = GateReplayState(lane=LANE, from_day=d3, base_day=D2, base_table=GateTable(0.2, 0.7))
    lanes.write_replay(s2)
    lanes.add_replay_checkpoint(s1)
    lanes.add_replay_checkpoint(s3)
    lanes.clear_readable_replays(not_before=D2, not_after=D2)
    assert not lanes.replay_path().exists()
    assert lanes.replay_day_path(D1).exists()
    assert lanes.replay_day_path(d3).exists()
    assert lanes.read_replay() == s1
    lanes.clear_readable_replays(not_before=D1, not_after=d3)
    assert lanes.read_replay() is None

    # read_replay_states 返回全部可读检查点；write_replay(not_after=...) 与 update_replay_checkpoint 保留未来检查点
    lanes.write_replay(s1)
    lanes.add_replay_checkpoint(s3)
    assert lanes.read_replay_states() == ((s1, s3), False, False)
    lanes.write_replay(s2, not_after=D2)
    assert lanes.read_replay_states() == ((s2, s3), False, False)
    s3_updated = GateReplayState(
        lane=LANE,
        from_day=d3,
        base_day=D2,
        base_table=GateTable(0.2, 0.7, {"v": WordGate(0.08, d3 + timedelta(days=7))}),
    )
    lanes.update_replay_checkpoint(s3_updated)
    assert lanes.read_replay_states() == ((s2, s3_updated), False, False)
    lanes.clear_replay()
