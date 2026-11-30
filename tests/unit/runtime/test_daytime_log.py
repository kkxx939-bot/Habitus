"""白天过线记录的文件（片 4b）和第二天的对账：``<foresight_root>/<lane>/crossings/<那一天>.jsonl``，一行一条、键排序、只往后
加、每行带版本号；读回时读不出的行另数、不算失败。对账按"落在事后算的哪一段里"对（找同一个词开始不晚于白天看到的时刻的
最后一段），不按同一刻对。"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from habitus.runtime.daytime_log import DAYTIME_SCHEMA, DaytimeLog
from habitus.scene.weights import Answer
from habitus.scene.weights.crossings import Crossing, DayCrossings, Kind, SegmentCrossing
from habitus.scene.weights.daytime import DaytimeLine, empty_reconciliation, reconcile

CST = timezone(timedelta(hours=8))
DAY = date(2026, 3, 2)
W, V = "s-k0005", "s-k0003"


def at(clock: str) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(DAY.year, DAY.month, DAY.day, hour, minute, tzinfo=CST)


def a_line(
    *, word: str = W, segment: int = 1, seen: str = "9:00", crossed: str = "8:00", through: date = DAY - timedelta(1)
) -> DaytimeLine:
    return DaytimeLine(
        seen_at=at(seen),
        key=f"conv#{segment}",
        judgement_id="j" * 64,
        word=word,
        day=DAY,
        segment=segment,
        crossed_at=at(crossed),
        kind=Kind.DAY_START,
        confidence=0.7,
        without_new=0.5,
        new=(("今天做过", "s-k0002"),),
        enough=True,
        table_through=through,
    )


def segment(
    number: int, start: str, end: str, answer: Answer, *, word: str = W, crossed: str | None = None
) -> SegmentCrossing:
    crossing = None if crossed is None else Crossing(at(crossed), Kind.DAY_START, 0.7, 0.5, (), True, None)
    return SegmentCrossing(word, number, at(start), at(end), answer, number - 1, crossing)


def day_of(*segments: SegmentCrossing, through: date = DAY - timedelta(1)) -> DayCrossings:
    return DayCrossings("session", DAY, through, 0.67, 10, tuple(segments))


# ── 文件 ─────────────────────────────────────────────────────────────────────


def test_lines_are_appended_and_read_back_after_a_restart(tmp_path: Path) -> None:
    DaytimeLog(tmp_path / "foresight" / "session", lane="session").append(a_line(segment=1))
    DaytimeLog(tmp_path / "foresight" / "session", lane="session").append(a_line(segment=2))

    read = DaytimeLog(tmp_path / "foresight" / "session", lane="session").read(DAY)

    assert read.lines == (a_line(segment=1), a_line(segment=2)) and read.unreadable == 0
    path = tmp_path / "foresight" / "session" / "crossings" / f"{DAY.isoformat()}.jsonl"
    first = path.read_text(encoding="utf-8").splitlines()[0]
    payload = json.loads(first)
    assert payload["schema"] == DAYTIME_SCHEMA
    assert first == json.dumps(payload, ensure_ascii=False, sort_keys=True)


def test_a_missing_file_an_empty_file_and_bad_lines(tmp_path: Path) -> None:
    log = DaytimeLog(tmp_path / "root", lane="session")
    assert log.read(DAY).lines == () and log.read(DAY).unreadable == 0 and not log.read(DAY).found
    path = log.path(DAY)
    path.parent.mkdir(parents=True)
    path.write_text("", encoding="utf-8")
    assert log.read(DAY).lines == () and log.read(DAY).unreadable == 0 and log.read(DAY).found

    log.append(a_line(segment=1))
    good = path.read_text(encoding="utf-8").splitlines()[0]
    other_version = json.dumps({**json.loads(good), "schema": "habitus.daytime_crossings/v0"}, sort_keys=True)
    missing_field = json.dumps({key: value for key, value in json.loads(good).items() if key != "word"})
    wrong_type = json.dumps({**json.loads(good), "segment": "一"})
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"半行\n[1, 2]\n' + other_version + "\n" + missing_field + "\n" + wrong_type + "\n")
    log.append(a_line(segment=2))

    read = log.read(DAY)
    assert [line.segment for line in read.lines] == [1, 2]
    assert read.unreadable == 5


def test_old_days_are_pruned(tmp_path: Path) -> None:
    log = DaytimeLog(tmp_path / "root", lane="session")
    for back in (0, 3, 9):
        moved = a_line()
        log.append(
            DaytimeLine(**{**moved.__dict__, "day": DAY - timedelta(back), "seen_at": moved.seen_at - timedelta(back)})
        )

    assert log.prune(DAY, 5) == 1
    assert sorted(path.name for path in log.directory.iterdir()) == [
        f"{(DAY - timedelta(3)).isoformat()}.jsonl",
        f"{DAY.isoformat()}.jsonl",
    ]


# ── 对账 ─────────────────────────────────────────────────────────────────────


def test_landing_in_a_crossed_segment_or_not_or_nowhere() -> None:
    record = day_of(
        segment(1, "8:00", "10:00", Answer.DONE, crossed="8:30"),
        segment(2, "10:20", "18:00", Answer.NOT_DONE),
        segment(1, "12:00", "12:30", Answer.DONE, word=V),
    )
    lines = (
        a_line(seen="9:00", crossed="9:00"),  # 落在 w 第 1 段（事后 8:30 过线，时刻不同照样算对上）
        a_line(segment=2, seen="11:00", crossed="10:20"),  # 落在 w 第 2 段，事后没过线
        a_line(word=V, seen="9:00"),  # V 第 1 段 12:00 才开始：那时没有段
        a_line(word="s-k0099", seen="9:00"),  # 事后这个词一段都没有
    )

    found = reconcile(lines, 0, record)

    assert found["recorded"] == 4 and found["unreadable"] == 0
    assert (found["landed_crossed"], found["landed_not_crossed"], found["no_segment"]) == (1, 1, 2)
    assert found["missed"] == {"instant": 0, "other": 0}


def test_extra_lines_in_one_segment_and_what_happened_afterwards() -> None:
    record = day_of(
        segment(1, "8:00", "10:00", Answer.DONE, crossed="8:00"),
        segment(2, "10:20", "14:00", Answer.DONE, crossed="10:20"),
        segment(3, "14:10", "18:00", Answer.NOT_DONE, crossed="15:00"),
        segment(1, "8:00", "18:00", Answer.UNKNOWN, word=V, crossed="9:00"),
    )
    lines = (
        a_line(seen="8:05"),  # 第 1 段，之后 10:00 做了
        a_line(seen="9:30"),  # 第 1 段又一条：同一段多记
        a_line(segment=2, seen="14:00"),  # 第 2 段 14:00 结束（他 14:00 开始做）：看到时已经开始做了
        a_line(segment=3, seen="15:00"),  # 没做
        a_line(word=V, seen="9:00"),  # 不知道
    )

    found = reconcile(lines, 2, record)

    assert found["recorded"] == 5 and found["unreadable"] == 2
    assert found["extra_same_segment"] == 1
    assert found["later"] == {"done_after": 2, "already_started": 1, "not_done": 1, "unknown": 1}
    assert found["landed_crossed"] == 5


def test_crossed_segments_no_daytime_line_landed_in() -> None:
    record = day_of(
        segment(1, "8:00", "8:00", Answer.DONE, crossed="8:00"),  # 一开就结束
        segment(2, "8:10", "12:00", Answer.DONE, crossed="9:00"),
        segment(3, "12:10", "18:00", Answer.NOT_DONE),  # 没过线的不算漏
        segment(1, "8:00", "18:00", Answer.NOT_DONE, word=V, crossed="10:00"),
    )

    found = reconcile((a_line(segment=2, seen="9:05"),), 0, record)

    assert found["missed"] == {"instant": 1, "other": 1}
    assert found["landed_crossed"] == 1


def test_a_line_made_with_another_table_is_counted() -> None:
    record = day_of(segment(1, "8:00", "18:00", Answer.NOT_DONE, crossed="8:00"))
    lines = (a_line(seen="8:05", through=DAY - timedelta(2)), a_line(seen="8:06"))

    assert reconcile(lines, 0, record)["other_table"] == 1


def test_no_daytime_lines_give_zeros_except_the_missed_ones() -> None:
    empty = empty_reconciliation()
    assert empty == {
        "recorded": 0,
        "unreadable": 0,
        "landed_crossed": 0,
        "landed_not_crossed": 0,
        "no_segment": 0,
        "extra_same_segment": 0,
        "later": {"done_after": 0, "already_started": 0, "not_done": 0, "unknown": 0},
        "missed": {"instant": 0, "other": 0},
        "other_table": 0,
    }
    record = day_of(segment(1, "8:00", "18:00", Answer.NOT_DONE, crossed="8:00"))
    assert reconcile((), 0, record) == {**empty, "missed": {"instant": 0, "other": 1}}


def test_a_large_file_is_still_appended_to(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """codex 复核 R1：记录文件没有容量上限（设计里没有）；写不成要报出来，不能静默不写、却让调用方当成记过了。"""

    import os

    from habitus.runtime import daytime_log

    real = os.fstat

    def huge(descriptor: int) -> object:
        found = real(descriptor)
        return type("Stat", (), {"st_size": 10**12, "st_mode": found.st_mode})()

    log = DaytimeLog(tmp_path / "root", lane="session")
    log.append(a_line(segment=1))
    monkeypatch.setattr(daytime_log.os, "fstat", huge)
    log.append(a_line(segment=2))
    monkeypatch.undo()

    assert [line.segment for line in log.read(DAY).lines] == [1, 2]
