"""提醒"说了"的流水（裁定 129）：``<foresight_root>/<lane>/said/<那一天>.jsonl``，一行一条 JSON（键排序、带版本号），只往后加；
读回时读不出的行（形状、版本、时刻、``day`` 和文件名不一致、半行）另数、不算失败；没有文件是"没有"；不按天清（裁定 130）。"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from habitus.foresight import ForesightError
from habitus.runtime.foresight_said import SAID_SCHEMA, SaidLine, SaidLog

CST = timezone(timedelta(hours=8))
DAY = date(2026, 3, 21)


def at(clock: str, day: date = DAY) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=CST)


def a_line(number: int = 1, *, word: str = "s-k0002", day: date = DAY) -> SaidLine:
    return SaidLine(
        request_id=f"session.{day:%Y%m%d}.{word}.{number}",
        word=word,
        day=day,
        reached_at=at("9:00", day),
        claimed_at=at("9:05", day),
    )


def log_of(tmp_path: Path) -> SaidLog:
    return SaidLog(tmp_path / "foresight" / "session", lane="session")


def test_lines_round_trip_one_json_object_per_line_with_sorted_keys(tmp_path: Path) -> None:
    log = log_of(tmp_path)
    first, second = a_line(1), a_line(1, word="s-k0007")
    log.append(first)
    log.append(second)
    assert log.path(DAY) == tmp_path / "foresight" / "session" / "said" / "2026-03-21.jsonl"
    read = log.read(DAY)
    assert read.lines == (first, second) and read.unreadable == 0 and read.found
    raw = log.path(DAY).read_text(encoding="utf-8").splitlines()
    assert json.loads(raw[0]) == {
        "schema": SAID_SCHEMA,
        "request_id": "session.20260321.s-k0002.1",
        "word": "s-k0002",
        "day": "2026-03-21",
        "reached_at": "2026-03-21T09:00:00+08:00",
        "claimed_at": "2026-03-21T09:05:00+08:00",
    }
    assert list(json.loads(raw[0])) == sorted(json.loads(raw[0]))


def test_no_file_means_nothing_said(tmp_path: Path) -> None:
    read = log_of(tmp_path).read(DAY)
    assert read.lines == () and read.unreadable == 0 and not read.found
    assert not (tmp_path / "foresight").exists()


def test_a_dangling_link_is_unreadable_not_missing(tmp_path: Path) -> None:
    """那一天的文件项在、却指向不存在的地方：读不了，往上抛，不当成"没有"（裁定 130）。"""

    log = log_of(tmp_path)
    log.directory.mkdir(parents=True)
    log.path(DAY).symlink_to(tmp_path / "nowhere.jsonl")
    with pytest.raises(FileNotFoundError):
        log.read(DAY)


@pytest.mark.parametrize("spoil", ["dangling link", "file"])
def test_a_said_directory_that_is_not_a_directory_is_unreadable_not_missing(tmp_path: Path, spoil: str) -> None:
    """``said/`` 这一项在、却是指向不存在处的链接或一个普通文件：每一天都读不了，往上抛，不当成"没有"（裁定 130）；
    ``said/`` 不存在仍是"没有"。"""

    log = log_of(tmp_path)
    log.root.mkdir(parents=True)
    assert not log.read(DAY).found
    if spoil == "dangling link":
        log.directory.symlink_to(tmp_path / "nowhere")
    else:
        log.directory.write_text("", encoding="utf-8")
    with pytest.raises(OSError):
        log.read(DAY)


@pytest.mark.parametrize(
    "spoil",
    [
        lambda raw: "{坏",
        lambda raw: json.dumps({**raw, "schema": "habitus.said/v0"}),
        lambda raw: json.dumps({key: value for key, value in raw.items() if key != "claimed_at"}),
        lambda raw: json.dumps({**raw, "extra": 1}),
        lambda raw: json.dumps({**raw, "claimed_at": "2026-03-21T09:05:00"}),
        lambda raw: json.dumps({**raw, "reached_at": "不是时刻"}),
        lambda raw: json.dumps({**raw, "word": 7}),
        lambda raw: json.dumps({**raw, "request_id": ""}),
        lambda raw: json.dumps({**raw, "day": "2026-03-22"}),  # 和文件名不一致
        lambda raw: json.dumps([raw]),
    ],
)
def test_unreadable_lines_are_counted_apart_and_the_rest_still_read(tmp_path: Path, spoil) -> None:  # type: ignore[no-untyped-def]
    log = log_of(tmp_path)
    log.append(a_line(1))
    raw = json.loads(log.path(DAY).read_text(encoding="utf-8"))
    with log.path(DAY).open("a", encoding="utf-8") as handle:
        handle.write(spoil(raw) + "\n\n")
    log.append(a_line(1, word="s-k0007"))
    read = log.read(DAY)
    assert [line.word for line in read.lines] == ["s-k0002", "s-k0007"] and read.unreadable == 1


def test_a_half_written_line_spoils_itself_and_the_line_appended_after_it(tmp_path: Path) -> None:
    """盘满之类只写进半行：下一次追加接在半行后面、落在同一行上，两条"说了"都读不出，数进读不出（一个物理行）。"""

    log = log_of(tmp_path)
    log.append(a_line(1))
    whole = log.path(DAY).read_text(encoding="utf-8")
    with log.path(DAY).open("a", encoding="utf-8") as handle:
        handle.write(whole[: len(whole) // 2])
    log.append(a_line(1, word="s-k0007"))
    log.append(a_line(1, word="s-k0009"))
    read = log.read(DAY)
    assert [line.word for line in read.lines] == ["s-k0002", "s-k0009"] and read.unreadable == 1


def test_a_line_checks_its_own_values(tmp_path: Path) -> None:
    with pytest.raises(ForesightError, match="request_id"):
        SaidLine("", "s-k0002", DAY, at("9:00"), at("9:05"))
    with pytest.raises(ForesightError, match="word"):
        SaidLine("e1", "", DAY, at("9:00"), at("9:05"))
    with pytest.raises(ForesightError, match="timezone"):
        SaidLine("e1", "s-k0002", DAY, at("9:00").replace(tzinfo=None), at("9:05"))
    with pytest.raises(ForesightError, match="timezone"):
        SaidLine("e1", "s-k0002", DAY, at("9:00"), at("9:05").replace(tzinfo=None))


def test_duplicate_request_ids_keep_first_line_and_short_write_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import habitus.runtime.foresight_said as module

    log = log_of(tmp_path)
    first = a_line(1)
    second = SaidLine(first.request_id, first.word, first.day, first.reached_at, at("9:20"))
    log.append(first)
    log.append(second)
    read = log.read(DAY)
    assert read.lines == (first,) and read.unreadable == 0

    monkeypatch.setattr(module.os, "write", lambda _fd, data: len(data) // 2)
    with pytest.raises(OSError, match="only"):
        log.append(a_line(2, word="s-k0009"))
