"""白天判的文件（裁定 128、129）和第二天的对账：``<foresight_root>/<lane>/gate/<那一天>.jsonl``，一行一条、键排序、只往后
加、每行带版本号（``habitus.daytime_gate/v2``；``verdict`` 是这一段第一次到线那一轮的判定，``gate_day`` 许 ``null``：用的是
起步表）；读回时读不出的行（含 v1 的旧行）另数、不算失败。对账按"落在晚上算的哪一段里"对
（找同一个词开段不晚于白天看到的时刻的最后一段），不按同一刻对；"事后到线"看那一段的 ``reached_at``；白天用的提醒表和这一晚
接的那份不一样的另数（``other_gate``）。"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from habitus.runtime.daytime_log import DAYTIME_SCHEMA, DaytimeLog
from habitus.scene.weights import Answer
from habitus.scene.weights.daytime import DaytimeLine, empty_reconciliation, reconcile
from habitus.scene.weights.gate_day import GateDay, GateEntry
from habitus.scene.weights.gate_model import Bucket, GateTable, Verdict

CST = timezone(timedelta(hours=8))
DAY = date(2026, 3, 2)
W, V = "s-k0005", "s-k0003"


def at(clock: str) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(DAY.year, DAY.month, DAY.day, hour, minute, tzinfo=CST)


PREVIOUS = DAY - timedelta(1)
_UNSET = date.min


def a_line(
    *,
    word: str = W,
    segment: int = 1,
    seen: str = "9:00",
    reached: str = "8:00",
    through: date = DAY - timedelta(1),
    gate_day: date | None = _UNSET,
    verdict: Verdict = Verdict.SAY,
) -> DaytimeLine:
    return DaytimeLine(
        seen_at=at(seen),
        key=f"conv#{segment}",
        judgement_id="j" * 64,
        word=word,
        day=DAY,
        segment=segment,
        reached_at=at(reached),
        confidence=0.7,
        verdict=verdict,
        table_through=through,
        gate_day=PREVIOUS if gate_day is _UNSET else gate_day,
    )


def segment(
    number: int, start: str, end: str, answer: Answer, *, word: str = W, reached: str | None = None
) -> GateEntry:
    return GateEntry(
        word=word,
        number=number,
        opened_at=at(start),
        ended_at=at(end),
        answer=answer,
        said=False,
        bucket=Bucket.NEVER_OPEN if start == end else Bucket.NOT_TAKEN,
        counted=False,
        result=None,
        reached_at=None if reached is None else at(reached),
        confidence=None if reached is None else 0.7,
        before=None if reached is None else (answer is Answer.DONE and at(reached) < at(end)),
    )


def day_of(*segments: GateEntry, through: date = DAY - timedelta(1), previous: date | None = PREVIOUS) -> GateDay:
    ordered = tuple(sorted(segments, key=lambda item: (item.word, item.number)))
    return GateDay("session", DAY, through, previous, 0.70, ordered, GateTable(0.2, 0.70))


# ── 文件 ─────────────────────────────────────────────────────────────────────


def test_lines_are_appended_and_read_back_after_a_restart(tmp_path: Path) -> None:
    DaytimeLog(tmp_path / "foresight" / "session", lane="session").append(a_line(segment=1))
    DaytimeLog(tmp_path / "foresight" / "session", lane="session").append(a_line(segment=2))

    read = DaytimeLog(tmp_path / "foresight" / "session", lane="session").read(DAY)

    assert read.lines == (a_line(segment=1), a_line(segment=2)) and read.unreadable == 0
    path = tmp_path / "foresight" / "session" / "gate" / f"{DAY.isoformat()}.jsonl"
    first = path.read_text(encoding="utf-8").splitlines()[0]
    payload = json.loads(first)
    assert payload["schema"] == DAYTIME_SCHEMA
    assert first == json.dumps(payload, ensure_ascii=False, sort_keys=True)
    assert set(payload) == {
        "schema", "seen_at", "key", "judgement_id", "word", "day", "segment", "reached_at", "confidence", "verdict",
        "table_through", "gate_day",
    }  # fmt: skip
    assert DAYTIME_SCHEMA == "habitus.daytime_gate/v2" and payload["verdict"] == "说"


@pytest.mark.parametrize("verdict", list(Verdict))
def test_every_verdict_is_written_in_chinese_and_read_back(tmp_path: Path, verdict: Verdict) -> None:
    log = DaytimeLog(tmp_path / "root", lane="session")
    log.append(a_line(verdict=verdict))

    assert json.loads(log.path(DAY).read_text(encoding="utf-8"))["verdict"] == verdict.value
    assert log.read(DAY).lines == (a_line(verdict=verdict),)


def test_a_line_made_with_the_starting_table_has_no_gate_day(tmp_path: Path) -> None:
    log = DaytimeLog(tmp_path / "root", lane="session")
    log.append(a_line(gate_day=None))
    assert json.loads(log.path(DAY).read_text(encoding="utf-8"))["gate_day"] is None
    assert log.read(DAY).lines == (a_line(gate_day=None),)


def test_a_missing_file_an_empty_file_and_bad_lines(tmp_path: Path) -> None:
    log = DaytimeLog(tmp_path / "root", lane="session")
    assert log.read(DAY).lines == () and log.read(DAY).unreadable == 0 and not log.read(DAY).found
    path = log.path(DAY)
    path.parent.mkdir(parents=True)
    path.write_text("", encoding="utf-8")
    assert log.read(DAY).lines == () and log.read(DAY).unreadable == 0 and log.read(DAY).found

    log.append(a_line(segment=1))
    good = path.read_text(encoding="utf-8").splitlines()[0]
    other_version = json.dumps({**json.loads(good), "schema": "habitus.daytime_gate/v0"}, sort_keys=True)
    missing_field = json.dumps({key: value for key, value in json.loads(good).items() if key != "word"})
    wrong_type = json.dumps({**json.loads(good), "segment": "一"})
    null_elsewhere = json.dumps({**json.loads(good), "table_through": None})
    bad_gate_day = json.dumps({**json.loads(good), "gate_day": 3})
    old_field = json.dumps({**json.loads(good), "kind": "x"})
    v1 = {key: value for key, value in json.loads(good).items() if key != "verdict"}
    old_v1 = json.dumps({**v1, "schema": "habitus.daytime_gate/v1", "enough": True}, sort_keys=True)
    unknown_verdict = json.dumps({**json.loads(good), "verdict": "第5关"})
    verdict_not_text = json.dumps({**json.loads(good), "verdict": True})
    with path.open("a", encoding="utf-8") as handle:
        for raw in (
            '{"半行',
            "[1, 2]",
            other_version,
            missing_field,
            wrong_type,
            null_elsewhere,
            bad_gate_day,
            old_field,
            old_v1,
            unknown_verdict,
            verdict_not_text,
        ):
            handle.write(raw + "\n")
    log.append(a_line(segment=2))

    read = log.read(DAY)
    assert [line.segment for line in read.lines] == [1, 2]
    assert read.unreadable == 11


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
        segment(1, "8:00", "10:00", Answer.DONE, reached="8:30"),
        segment(2, "10:20", "18:00", Answer.NOT_DONE),
        segment(1, "12:00", "12:30", Answer.DONE, word=V),
    )
    lines = (
        a_line(seen="9:00", reached="9:00"),  # 落在 w 第 1 段（晚上算 8:30 到线，时刻不同照样算对上）
        a_line(segment=2, seen="11:00", reached="10:20"),  # 落在 w 第 2 段，晚上算没到线
        a_line(word=V, seen="9:00"),  # V 第 1 段 12:00 才开始：那时没有段
        a_line(word="s-k0099", seen="9:00"),  # 事后这个词一段都没有
    )

    found = reconcile(lines, 0, record)

    assert found["recorded"] == 4 and found["unreadable"] == 0
    assert (found["landed_reached"], found["landed_not_reached"], found["no_segment"]) == (1, 1, 2)
    assert found["missed"] == {"instant": 0, "other": 0}


def test_extra_lines_in_one_segment_and_what_happened_afterwards() -> None:
    record = day_of(
        segment(1, "8:00", "10:00", Answer.DONE, reached="8:00"),
        segment(2, "10:20", "14:00", Answer.DONE, reached="10:20"),
        segment(3, "14:10", "18:00", Answer.NOT_DONE, reached="15:00"),
        segment(1, "8:00", "18:00", Answer.UNKNOWN, word=V, reached="9:00"),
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
    assert found["landed_reached"] == 5


def test_reached_segments_no_daytime_line_landed_in() -> None:
    record = day_of(
        segment(1, "8:00", "8:00", Answer.DONE, reached="8:00"),  # 一开就结束
        segment(2, "8:10", "12:00", Answer.DONE, reached="9:00"),
        segment(3, "12:10", "18:00", Answer.NOT_DONE),  # 没到线的不算漏
        segment(1, "8:00", "18:00", Answer.NOT_DONE, word=V, reached="10:00"),
    )

    found = reconcile((a_line(segment=2, seen="9:05"),), 0, record)

    assert found["missed"] == {"instant": 1, "other": 1}
    assert found["landed_reached"] == 1


def test_a_line_made_with_another_table_is_counted() -> None:
    record = day_of(segment(1, "8:00", "18:00", Answer.NOT_DONE, reached="8:00"))
    lines = (a_line(seen="8:05", through=DAY - timedelta(2)), a_line(seen="8:06"))

    assert reconcile(lines, 0, record)["other_table"] == 1


def test_a_line_made_with_another_gate_record_is_counted() -> None:
    """上午还是前天那份提醒表（换代下午才跑），晚上算账接的是昨天那份：上午那几行数进 ``other_gate``。"""

    record = day_of(segment(1, "8:00", "18:00", Answer.NOT_DONE, reached="8:00"))
    lines = (
        a_line(seen="8:05", gate_day=DAY - timedelta(2)),
        a_line(seen="8:06", gate_day=None),
        a_line(seen="15:00"),
    )
    found = reconcile(lines, 0, record)
    assert (found["other_gate"], found["other_table"]) == (2, 0)
    started = day_of(segment(1, "8:00", "18:00", Answer.NOT_DONE, reached="8:00"), previous=None)
    assert reconcile((a_line(seen="8:05", gate_day=None),), 0, started)["other_gate"] == 0


def test_no_daytime_lines_give_zeros_except_the_missed_ones() -> None:
    empty = empty_reconciliation()
    assert empty == {
        "recorded": 0,
        "unreadable": 0,
        "landed_reached": 0,
        "landed_not_reached": 0,
        "no_segment": 0,
        "extra_same_segment": 0,
        "later": {"done_after": 0, "already_started": 0, "not_done": 0, "unknown": 0},
        "missed": {"instant": 0, "other": 0},
        "other_table": 0,
        "other_gate": 0,
    }
    record = day_of(segment(1, "8:00", "18:00", Answer.NOT_DONE, reached="8:00"))
    assert reconcile((), 0, record) == {**empty, "missed": {"instant": 0, "other": 1}}


def test_a_large_file_is_still_appended_to(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """codex 复核 R1：记录文件没有容量上限（设计里没有）；写不成要报出来，不能静默不写、却让调用方当成记过了。"""

    import os

    real = os.fstat

    def huge(descriptor: int) -> object:
        found = real(descriptor)
        return type("Stat", (), {"st_size": 10**12, "st_mode": found.st_mode})()

    log = DaytimeLog(tmp_path / "root", lane="session")
    log.append(a_line(segment=1))
    monkeypatch.setattr(os, "fstat", huge)
    log.append(a_line(segment=2))
    monkeypatch.undo()

    assert [line.segment for line in log.read(DAY).lines] == [1, 2]


def test_overflow_recursion_and_out_of_range_confidence_lines_are_counted_unreadable(tmp_path: Path) -> None:
    """回归 Codex P1-7 / Helium：超大整数溢出、深层嵌套 JSON、NaN/Inf/越界置信度、负段号均记 unreadable，绝不崩读盘。"""

    log = DaytimeLog(tmp_path / "root", lane="session")
    log.append(a_line(segment=1))
    good = log.path(DAY).read_text(encoding="utf-8").splitlines()[0]
    bad_rows = [
        good.replace('"confidence": 0.7', f'"confidence": {10**400}'),
        good.replace('"confidence": 0.7', '"confidence": NaN'),
        good.replace('"confidence": 0.7', '"confidence": Infinity'),
        json.dumps({**json.loads(good), "confidence": 2.0}, sort_keys=True),
        json.dumps({**json.loads(good), "confidence": -0.1}, sort_keys=True),
        json.dumps({**json.loads(good), "segment": -1}, sort_keys=True),
        "[" * 10000 + "]" * 10000,
    ]
    with log.path(DAY).open("a", encoding="utf-8") as handle:
        for row in bad_rows:
            handle.write(row + "\n")
    read = log.read(DAY)
    assert read.lines == (a_line(segment=1),) and read.unreadable == len(bad_rows)
