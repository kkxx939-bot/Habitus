from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.fusion.lanes.session import SessionMessageRole
from habitus.behavior.kinds.config import BehaviorKindConfig
from habitus.behavior.model import BehaviorKind
from habitus.runtime.pick_records import (
    PICK_TURN_SCHEMA,
    PICK_TURN_SCHEMA_V1,
    PickTurnLog,
    TreeRecentRecords,
)
from tests.unit.word_pick.config_keys import added_keys
from tests.unit.word_pick.site import EXAMPLE_CONFIG, MISSING, NONE, Continue, Site, Word, at, section

D12, D13 = date(2026, 4, 12), date(2026, 4, 13)
SNAPSHOT = Path(__file__).with_name("snapshots") / "pick_user_messages.json"
RECORDS = "【最近的记录】"
LONG_SAID = "把这份周报从头到尾再顺一遍，" + "每一节都要对上本周真实做过的事情，" * 4 + "最后补一句下周计划"
PHYSICAL_MATERIAL = "名字：换衣服\n概要：他在卧室换上外出的衣服\n目标：出门\n步骤：\n- 打开衣柜\n- 换上外套"


def _pick_user_messages(site: Site) -> list[str]:
    return [call.messages[-1][1] for call in site.router.calls if call.kind == "pick"]


def interleaved(site: Site) -> list[str]:
    def turn(conversation: str, day: date, hour: int, minute: int, said: str, pick: object, *, reduce: bool) -> None:
        site.router.picks.append(pick)
        site.consume(site.turn(conversation, at(day, hour, minute), said))
        if reduce:
            site.reduce()

    turn("conv-a", D12, 23, 50, "昨晚把方案的大纲列出来", Word("s-k0004"), reduce=True)
    turn("conv-a", D13, 9, 0, "帮我写一份本周周报", Word("s-k0002"), reduce=False)
    turn("conv-b", D13, 9, 2, "把上个月的报告整理一下", Word("s-k0005"), reduce=True)
    turn("conv-a", D13, 9, 5, "周报里加上进度那一节", Continue(said="帮我写一份本周周报"), reduce=False)
    turn("conv-b", D13, 9, 10, "今天天气怎么样", NONE, reduce=False)
    turn("conv-a", D13, 9, 20, LONG_SAID, Word("s-k0002"), reduce=False)
    turn("conv-b", D13, 9, 15, "报告里把图表补上", Word("s-k0005"), reduce=True)
    turn("conv-c", D13, 9, 30, "写一篇论文的摘要", MISSING, reduce=False)
    turn("conv-a", D13, 9, 40, "再写一份季度总结", Word("s-k0003"), reduce=False)
    turn("conv-b", D13, 9, 45, "报告最后检查一遍", Word("s-k0005"), reduce=True)
    turn("conv-c", D13, 9, 50, "摘要再精简一点", Word("s-k0006"), reduce=False)
    return _pick_user_messages(site)


def physical_prompt(site: Site) -> list[str]:
    site.router.picks.append(Word("p-k0005"))
    asyncio.run(site.physical.picker.pick_record(PHYSICAL_MATERIAL, at=at(D13, 8)))
    (call,) = [call for call in site.router.calls if call.kind == "pick"]
    return [content for _role, content in call.messages]


def snapshot_of(tmp_path: Path) -> dict[str, Any]:
    session = Site(tmp_path / "session")
    try:
        messages = interleaved(session)
    finally:
        session.close()
    physical = Site(tmp_path / "physical")
    try:
        prompt = physical_prompt(physical)
    finally:
        physical.close()
    return {"session_pick_user_messages": messages, "physical_pick_messages": prompt}


def mine_and_others(text: str) -> tuple[list[str], list[str]]:
    block = section(text, RECORDS)
    split = block.index("别的对话里的：")
    numbered = re.compile(r"^\d+\. ")
    bullet = re.compile(r"^- ")
    return [line for line in block[1:split] if numbered.match(line)], [
        line for line in block[split + 1 :] if bullet.match(line)
    ]


def test_without_a_restart_every_pick_message_is_unchanged(tmp_path: Path) -> None:
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert snapshot_of(tmp_path) == expected


@pytest.mark.parametrize("reduced", [False, True], ids=["not-reduced", "on-the-tree"])
def test_a_record_survives_a_restart_once(tmp_path: Path, reduced: bool) -> None:
    first = Site(tmp_path)
    try:
        first.router.picks.append(Word("s-k0002"))
        first.consume(first.turn("conv-a", at(D13, 10), "帮我写一份本周周报"))
        if reduced:
            first.reduce()
            assert first.session.tree.list_addresses(BehaviorKind.OCCURRENCE)
    finally:
        first.close()
    second = Site(tmp_path)
    try:
        second.router.picks.append(Word("s-k0002"))
        second._sequences["conv-a"] = 2
        second.consume(second.turn("conv-a", at(D13, 10, 5), "周报写得怎么样了"))
        (text,) = second.router.texts("pick")
        mine, others = mine_and_others(text)
        assert mine == ["1. 04-13 10:00 他说「帮我写一份本周周报」→ 写周报"]
        assert others == []
    finally:
        second.close()


def test_two_interleaved_conversations_each_see_their_own_records_first(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        site.router.picks.extend([Word("s-k0002"), Word("s-k0005"), Word("s-k0002"), Word("s-k0005")])
        site.consume(site.turn("conv-a", at(D13, 10), "帮我写一份本周周报"))
        site.consume(site.turn("conv-b", at(D13, 10, 2), "把上个月的报告整理一下"))
        site.close()
        site = Site(tmp_path)
        site.router.picks.extend([Word("s-k0002"), Word("s-k0005")])
        site._sequences.update({"conv-a": 2, "conv-b": 2})
        site.consume(site.turn("conv-a", at(D13, 10, 5), "周报再加一节"))
        site.consume(site.turn("conv-b", at(D13, 10, 6), "报告再检查一遍"))
        a_text, b_text = site.router.texts("pick")
        assert mine_and_others(a_text) == (
            ["1. 04-13 10:00 他说「帮我写一份本周周报」→ 写周报"],
            ["- 04-13 10:02 他说「把上个月的报告整理一下」→ 写报告"],
        )
        mine, others = mine_and_others(b_text)
        assert mine == ["1. 04-13 10:02 他说「把上个月的报告整理一下」→ 写报告"]
        assert others == [
            "- 04-13 10:00 他说「帮我写一份本周周报」→ 写周报",
            "- 04-13 10:05 他说「周报再加一节」→ 写周报",
        ]
    finally:
        site.close()


def test_a_picked_turn_that_was_not_recorded_is_not_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    site = Site(tmp_path)
    try:
        recorder = site.session.fusion.recorder
        real = recorder.record
        failed: list[str] = []

        def record_once_failing(turn: Any, *args: Any, **kwargs: Any) -> str:
            if not failed:
                failed.append(turn.key)
                raise RuntimeError("disk went away")
            return real(turn, *args, **kwargs)

        monkeypatch.setattr(recorder, "record", record_once_failing)
        site.router.picks.extend([Word("s-k0002"), Word("s-k0003")])
        with pytest.raises(RuntimeError):
            site.consume(site.turn("conv-a", at(D13, 10), "帮我写一份本周周报"))
        pick_dir = tmp_path / "data" / "behavior" / "session"
        assert any("帮我写一份本周周报" in path.read_text(encoding="utf-8") for path in pick_dir.rglob("*.jsonl"))
        site.consume(site.turn("conv-a", at(D13, 10, 5), "把这个季度的工作写个总结"))
        assert mine_and_others(site.router.texts("pick")[-1]) == ([], [])
    finally:
        site.close()


def test_turns_that_did_not_become_records_are_not_listed(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        site.router.picks.extend([Word("s-k0002"), Continue(said="帮我写一份本周周报"), NONE])
        site.consume(site.turn("conv-a", at(D13, 10), "帮我写一份本周周报"))
        site.consume(site.turn("conv-a", at(D13, 10, 1), "接着写"))
        site.consume(site.turn("conv-a", at(D13, 10, 2), "今天天气怎么样"))
        site.reduce()
        site.close()
        site = Site(tmp_path)
        site._sequences["conv-a"] = 6
        site.router.picks.append(Word("s-k0002"))
        site.consume(site.turn("conv-a", at(D13, 10, 5), "周报写得怎么样了"))
        assert mine_and_others(site.router.texts("pick")[-1]) == (
            ["1. 04-13 10:00 他说「帮我写一份本周周报」→ 写周报"],
            [],
        )
    finally:
        site.close()


def test_small_files_older_than_today_minus_recent_days_are_removed(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        for offset, day in enumerate((6, 7, 8)):
            site.router.picks.append(Word("s-k0002"))
            site.consume(site.turn("conv-a", at(date(2026, 12, day), 10, offset), f"第{day}天的周报"))
        directory = next(path.parent for path in (tmp_path / "data" / "behavior" / "session").rglob("2026-12-08.jsonl"))
        assert sorted(path.name for path in directory.iterdir()) == [
            "2026-12-06.jsonl",
            "2026-12-07.jsonl",
            "2026-12-08.jsonl",
        ]
        site.router.picks.append(Word("s-k0002"))
        site.consume(site.turn("conv-a", at(date(2026, 12, 9), 10), "今天的周报"))
        assert sorted(path.name for path in directory.iterdir()) == [
            "2026-12-07.jsonl",
            "2026-12-08.jsonl",
            "2026-12-09.jsonl",
        ]
        mine, _others = mine_and_others(site.router.texts("pick")[-1])
        assert mine == ["1. 12-08 10:02 他说「第8天的周报」→ 写周报"]
    finally:
        site.close()


def test_an_unreadable_day_on_the_tree_is_skipped_and_named(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    site = Site(tmp_path)
    try:
        site.router.picks.extend([Word("s-k0002"), Word("s-k0002"), Word("s-k0003")])
        site.consume(site.turn("conv-a", at(D12, 22), "昨天的周报"))
        site.reduce()
        site.consume(site.turn("conv-a", at(D13, 9), "帮我写一份本周周报"))
        site.reduce()
        tree = site.session.tree
        (yesterday,) = tree.list_day_addresses(BehaviorKind.OCCURRENCE, D12)
        path = tree.path_for(yesterday)
        path.write_text(path.read_text(encoding="utf-8")[:40], encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            outcomes = site.consume(site.turn("conv-a", at(D13, 10), "把这个季度的工作写个总结"))
        assert [outcome.disposition.value for outcome in outcomes] == ["recorded"]
        mine, _others = mine_and_others(site.router.texts("pick")[-1])
        assert mine == ["1. 04-13 09:00 他说「帮我写一份本周周报」→ 写周报"]
        assert any("2026-04-12" in record.getMessage() for record in caplog.records)
    finally:
        site.close()


def test_the_physical_branch_writes_no_small_file(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        physical_prompt(site)
        assert not list((tmp_path / "data" / "behavior" / "physical").rglob("*.jsonl"))
    finally:
        site.close()


def test_the_three_settings_have_their_defaults_in_code_and_in_the_example() -> None:
    config = BehaviorKindConfig()
    assert (config.recent_days, config.said_stored_chars, config.said_shown_chars) == (2, 200, 60)
    added = added_keys(EXAMPLE_CONFIG)
    assert {
        key: added.get(("behavior", key))
        for key in ("kinds_recent_days", "kinds_said_stored_chars", "kinds_said_shown_chars")
    } == {
        "kinds_recent_days": "2",
        "kinds_said_stored_chars": "200",
        "kinds_said_shown_chars": "60",
    }


@pytest.mark.parametrize(
    "values",
    [{"recent_days": 0}, {"said_stored_chars": 0}, {"said_shown_chars": 0}, {"said_stored_chars": 50}],
    ids=["no-days", "store-nothing", "show-nothing", "show-more-than-stored"],
)
def test_invalid_values_are_refused(values: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        BehaviorKindConfig(**values)


def test_the_yaml_keys_reach_the_picker(tmp_path: Path) -> None:
    site = Site(tmp_path, behavior={"kinds_said_stored_chars": 10, "kinds_said_shown_chars": 4})
    try:
        site.router.picks.extend([Word("s-k0002"), Word("s-k0002")])
        site.consume(site.turn("conv-a", at(D13, 10), "帮我写一份本周周报，要写清楚"))
        site.consume(site.turn("conv-a", at(D13, 10, 5), "周报写得怎么样了"))
        assert mine_and_others(site.router.texts("pick")[-1])[0] == ["1. 04-13 10:00 他说「帮我写一」→ 写周报"]
        (path,) = (tmp_path / "data" / "behavior" / "session" / "pick_turns").iterdir()
        assert '"said": "帮我写一份本周周报，"' in path.read_text(encoding="utf-8")
    finally:
        site.close()


def _log(tmp_path: Path) -> PickTurnLog:
    return PickTurnLog(tmp_path / "session", zone=at(D13, 0).tzinfo, recent_days=2)  # type: ignore[arg-type]


def test_the_last_line_for_the_same_moment_wins_and_bad_lines_are_counted(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.note(at=at(D13, 10), conversation="conv-a", said="第一次")
    log.note(at=at(D13, 10), conversation="conv-a", said="第二次")
    with log.path(D13).open("a", encoding="utf-8") as handle:
        handle.write("不是 JSON\n")
        handle.write(
            json.dumps(
                {"schema": "habitus.pick_turn/v1", "at": "2026-04-13T10:00:00", "conversation": "c", "said": "s"}
            )
            + "\n"
        )
    read = log.read(D13)
    assert read.turns == {at(D13, 10): ("conv-a", "第二次")}
    assert read.unreadable == 2


def test_a_line_that_cannot_be_written_is_logged_and_counted(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    log = _log(tmp_path)
    (tmp_path / "session").mkdir()
    (tmp_path / "session" / "pick_turns").write_text("挡路的文件", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        log.note(at=at(D13, 10), conversation="conv-a", said="写不进去")
    assert log.failed_notes == 1
    assert any("2026-04-13" in record.getMessage() for record in caplog.records)


def test_a_small_file_day_that_cannot_be_read_still_picks(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    site = Site(tmp_path)
    try:
        site.router.picks.extend([Word("s-k0002"), Word("s-k0002"), Word("s-k0003")])
        site.consume(site.turn("conv-a", at(D12, 22), "昨天的周报"))
        site.consume(site.turn("conv-a", at(D13, 9), "帮我写一份本周周报"))
        directory = tmp_path / "data" / "behavior" / "session" / "pick_turns"
        (directory / "2026-04-12.jsonl").unlink()
        (directory / "2026-04-12.jsonl").mkdir()
        with caplog.at_level(logging.WARNING):
            outcomes = site.consume(site.turn("conv-a", at(D13, 10), "把这个季度的工作写个总结"))
        assert [outcome.disposition.value for outcome in outcomes] == ["recorded"]
        assert mine_and_others(site.router.texts("pick")[-1])[0] == [
            "1. 04-13 09:00 他说「帮我写一份本周周报」→ 写周报"
        ]
        assert any("2026-04-12" in record.getMessage() for record in caplog.records)
    finally:
        site.close()


class _VanishingOnce:
    def __init__(self, rows: tuple[dict[str, object], ...]) -> None:
        self.rows, self.calls = rows, 0

    def worded(self) -> tuple[dict[str, object], ...]:
        self.calls += 1
        if self.calls == 1:
            raise FileNotFoundError("judgement vanished while listing")
        return self.rows


def test_a_judgement_vanishing_mid_read_rereads_the_whole_group(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        site.router.picks.append(Word("s-k0002"))
        site.consume(site.turn("conv-a", at(D13, 9), "帮我写一份本周周报"))
        records = site.session.picker.records
        assert isinstance(records, TreeRecentRecords)
        flaky = _VanishingOnce(records.unsealed.worded())
        records.unsealed = flaky
        (found,) = records.recent(at(D13, 10))
        assert (found.at, found.conversation, found.said, found.token) == (
            at(D13, 9),
            "conv-a",
            "帮我写一份本周周报",
            "s-k0002",
        )
        assert flaky.calls == 2
    finally:
        site.close()


def test_a_not_yet_reduced_record_shows_the_local_time_when_messages_arrive_in_utc(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        site.router.picks.extend([Word("s-k0002"), Word("s-k0003")])
        site.consume(site.turn("conv-utc", at(D13, 9).astimezone(UTC), "帮我写一份本周周报"))
        site.consume(site.turn("conv-utc", at(D13, 10).astimezone(UTC), "把这个季度的工作写个总结"))
        assert mine_and_others(site.router.texts("pick")[-1])[0] == [
            "1. 04-13 09:00 他说「帮我写一份本周周报」→ 写周报"
        ]
    finally:
        site.close()


def test_r1_a_late_turn_for_an_expired_day_does_not_bring_its_file_back(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.note(at=at(date(2026, 12, 9), 10), conversation="conv-a", said="今天")
    log.note(at=at(date(2026, 12, 6), 23), conversation="conv-b", said="晚到的一轮")
    log.note(at=at(date(2026, 12, 9), 11), conversation="conv-a", said="今天第二轮")
    assert sorted(path.name for path in log.directory.iterdir()) == ["2026-12-09.jsonl"]


def test_r2_judgements_vanishing_twice_still_lists_the_tree(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    site = Site(tmp_path)
    try:
        site.router.picks.append(Word("s-k0002"))
        site.consume(site.turn("conv-a", at(D13, 9), "帮我写一份本周周报"))
        site.reduce()
        records = site.session.picker.records
        assert isinstance(records, TreeRecentRecords)

        class Vanishing:
            def worded(self) -> tuple[dict[str, object], ...]:
                raise FileNotFoundError("judgement vanished while listing")

        records.unsealed = Vanishing()
        with caplog.at_level(logging.WARNING):
            (found,) = records.recent(at(D13, 10))
        assert found.said == "帮我写一份本周周报"
        assert records.unreadable_unsealed == 1
    finally:
        site.close()


def test_r3_a_short_write_is_finished_and_the_next_line_stays_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    real = os.write
    calls: list[int] = []

    def short(descriptor: int, data: bytes) -> int:
        calls.append(len(data))
        return real(descriptor, data[:15] if len(calls) == 1 else data)

    monkeypatch.setattr(os, "write", short)
    log = _log(tmp_path)
    log.note(at=at(D13, 10), conversation="conv-a", said="第一行")
    log.note(at=at(D13, 10, 1), conversation="conv-a", said="第二行")
    read = log.read(D13)
    assert read.unreadable == 0
    assert sorted(said for _conversation, said in read.turns.values()) == ["第一行", "第二行"]


def test_r4_a_day_path_that_is_not_a_regular_file_is_refused_without_waiting(tmp_path: Path) -> None:
    import os

    log = _log(tmp_path)
    log.directory.mkdir(parents=True)
    log.path(D12).mkdir()
    with pytest.raises(OSError):
        log.read(D12)
    if hasattr(os, "mkfifo"):
        os.mkfifo(log.path(D13))
        with pytest.raises(OSError):
            log.read(D13)


def test_r5_r6_bad_bytes_are_unreadable_and_u2028_stays_in_one_line(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.note(at=at(D13, 10), conversation="conv a", said="写周报")
    good = log.path(D13).read_bytes()
    line = json.dumps(
        {"schema": "habitus.pick_turn/v1", "at": at(D13, 11).isoformat(), "conversation": "conv-b", "said": "写周报"},
        ensure_ascii=False,
    ).encode("utf-8")
    log.path(D13).write_bytes(good + line.replace("周".encode(), b"\xff") + b"\n")
    read = log.read(D13)
    assert read.turns == {at(D13, 10): ("conv a", "写周报")}
    assert read.unreadable == 1


def test_r7_an_earlier_record_in_the_repeated_dst_hour_is_listed(tmp_path: Path) -> None:
    from zoneinfo import ZoneInfo

    def new_york(raw: dict[str, Any]) -> None:
        raw["locale"] = {**(raw.get("locale") or {}), "timezone": "America/New_York"}

    zone = ZoneInfo("America/New_York")
    first = datetime(2026, 11, 1, 1, 55, tzinfo=zone)
    second = datetime(2026, 11, 1, 1, 5, fold=1, tzinfo=zone)
    assert first.astimezone(UTC) < second.astimezone(UTC)
    site = Site(tmp_path, edit=new_york)
    try:
        site.router.picks.extend([Word("s-k0002"), Word("s-k0002")])
        site.consume(site.turn("conv-a", first.astimezone(UTC), "帮我写一份本周周报"))
        site.consume(site.turn("conv-a", second.astimezone(UTC), "周报写得怎么样了"))
        assert mine_and_others(site.router.texts("pick")[-1])[0] == [
            "1. 11-01 01:55 他说「帮我写一份本周周报」→ 写周报"
        ]
    finally:
        site.close()


def _earlier_body(user: str) -> str:
    header = "【这场对话里之前的几轮】"
    start = user.index(header)
    body = user.index("\n", start) + 1
    return user[body : user.index("\n\n【这一轮】", body)]


def test_1b_restart_cold_hydrates_word_continue_and_none_turns(tmp_path: Path) -> None:
    first = Site(tmp_path)
    try:
        first.router.picks.extend([Word("s-k0002"), Continue(said="第一轮起草周报"), NONE])
        first.consume(first.turn("conv-cold", at(D13, 9, 0), "第一轮起草周报"))
        first.consume(first.turn("conv-cold", at(D13, 9, 5), "第二轮补数据节"))
        first.consume(first.turn("conv-cold", at(D13, 9, 10), "第三轮问下天气"))
    finally:
        first.close()

    second = Site(tmp_path)
    try:
        second._sequences["conv-cold"] = 10
        second.router.picks.append(Word("s-k0002"))
        second.consume(second.turn("conv-cold", at(D13, 9, 20), "第四轮检查收尾"))
        shown = _earlier_body(_pick_user_messages(second)[-1])
        assert shown == "\n\n".join(
            [
                "（09:00）\n他说：第一轮起草周报",
                "（09:05）\n他说：第二轮补数据节",
                "（09:10）\n他说：第三轮问下天气",
            ]
        )
    finally:
        second.close()


def test_1b_restart_merges_cold_and_hot_with_hot_taking_precedence_and_no_duplicates(tmp_path: Path) -> None:
    first = Site(tmp_path)
    try:
        first.router.picks.extend([Word("s-k0002"), Continue(said="第一轮起草周报")])
        first.consume(first.turn("conv-mix", at(D13, 9, 0), "第一轮起草周报"))
        first.consume(first.turn("conv-mix", at(D13, 9, 5), "第二轮补第一节"))
    finally:
        first.close()

    second = Site(tmp_path)
    try:
        second._sequences["conv-mix"] = 10
        second.router.picks.extend([Continue(said="第一轮起草周报"), Continue(said="第一轮起草周报")])
        second.consume(second.turn("conv-mix", at(D13, 9, 10), "第三轮补第二节", reply="第二节已写好。"))
        second.consume(second.turn("conv-mix", at(D13, 9, 15), "第四轮通读检查"))
        blocks = _earlier_body(_pick_user_messages(second)[-1]).split("\n\n")
        assert len(blocks) == 3
        assert blocks[0] == "（09:00）\n他说：第一轮起草周报"
        assert blocks[1] == "（09:05）\n他说：第二轮补第一节"
        assert blocks[2].startswith("（09:10）\n他说：第三轮补第二节\n") and "助手最后说：第二节已写好。" in blocks[2]
    finally:
        second.close()


def test_1b_old_retries_after_restart_do_not_mask_newer_cold_turns(tmp_path: Path) -> None:
    first = Site(tmp_path)
    try:
        first.router.picks.extend([Word("s-k0002")] * 6)
        for index in range(1, 7):
            first.consume(first.turn("conv-retry", at(D13, 9, index * 5), f"第{index}轮周报内容"))
    finally:
        first.close()

    second = Site(tmp_path)
    try:
        picker = second.session.picker
        second.router.picks.extend([Word("s-k0002")] * 4)
        for index in range(1, 4):
            moment = at(D13, 9, index * 5)
            asyncio.run(
                picker.pick_turn_with_continued(
                    conversation="conv-retry",
                    at=moment,
                    material=f"他说：第{index}轮周报内容\n助手最后说：重跑完成。",
                    turn_id=f"conv-retry#{(index - 1) * 2}-{(index - 1) * 2 + 1}",
                    completed_at=moment + timedelta(minutes=1),
                )
            )
        second._sequences["conv-retry"] = 20
        second.consume(second.turn("conv-retry", at(D13, 9, 40), "第7轮最终定稿"))
        shown = _earlier_body(_pick_user_messages(second)[-1])
        assert shown == "\n\n".join(
            [
                "（09:20）\n他说：第4轮周报内容",
                "（09:25）\n他说：第5轮周报内容",
                "（09:30）\n他说：第6轮周报内容",
            ]
        )
    finally:
        second.close()


def test_1b_v1_to_v2_retry_folds_into_single_entry_without_duplicates(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.directory.mkdir(parents=True, exist_ok=True)
    v1_line = json.dumps(
        {
            "schema": PICK_TURN_SCHEMA_V1,
            "at": at(D13, 10, 0).isoformat(),
            "conversation": "conv-up",
            "said": "旧v1原话",
        },
        ensure_ascii=False,
    )
    log.path(D13).write_text(v1_line + "\n", encoding="utf-8")
    log.note(
        at=at(D13, 10, 0),
        conversation="conv-up",
        said="新v2原话",
        turn_id="conv-up#0-1",
        completed_at=at(D13, 10, 1),
    )
    day = log.read(D13)
    assert day.unreadable == 0
    assert len(day.entries) == 1
    (entry,) = day.entries
    assert (entry.v2, entry.said, entry.turn_id, entry.completed_at) == (
        True,
        "新v2原话",
        "conv-up#0-1",
        at(D13, 10, 1),
    )


def test_1b_completed_at_boundary_excludes_in_flight_and_includes_same_second_completion(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        (span_turn,) = site.turns(
            "conv-span",
            [
                (0.0, SessionMessageRole.PROMPT, "长耗时重构任务", False),
                (5.0, SessionMessageRole.COMPLETION, "重构完成。", False),
            ],
            at(D13, 10, 0),
        )
        assert span_turn.completed_at == at(D13, 10, 5)
        site.router.picks.extend([Word("s-k0005"), Word("s-k0005"), Word("s-k0005")])
        site.consume(span_turn)
        site.consume(site.turn("conv-span", at(D13, 10, 3), "中途顺口问一句"))
        assert "长耗时重构任务" not in _earlier_body(_pick_user_messages(site)[-1])
        site.consume(site.turn("conv-span", at(D13, 10, 5), "刚结束立刻追问"))
        assert "长耗时重构任务" in _earlier_body(_pick_user_messages(site)[-1])

        records = site.session.picker.records
        assert isinstance(records, TreeRecentRecords)
        assert all(
            item.said != "长耗时重构任务"
            for item in records.earlier(conversation="conv-span", at=at(D13, 10, 3), limit=3)
        )
        visible = records.earlier(conversation="conv-span", at=at(D13, 10, 5), limit=3)
        assert any(item.said == "长耗时重构任务" for item in visible)
    finally:
        site.close()


def test_1b_unrecorded_turn_stays_out_of_recent_records_but_cold_hydrates_earlier_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = Site(tmp_path)
    try:
        def boom(*_args: Any, **_kwargs: Any) -> str:
            raise RuntimeError("disk went away")

        monkeypatch.setattr(first.session.fusion.recorder, "record", boom)
        first.router.picks.append(Word("s-k0002"))
        with pytest.raises(RuntimeError):
            first.consume(first.turn("conv-fail", at(D13, 10, 0), "落盘失败的那一轮周报"))
    finally:
        first.close()

    second = Site(tmp_path)
    try:
        second._sequences["conv-fail"] = 10
        second.router.picks.append(Word("s-k0003"))
        second.consume(second.turn("conv-fail", at(D13, 10, 5), "重启后的新一轮"))
        text = _pick_user_messages(second)[-1]
        assert mine_and_others(text) == ([], [])
        assert _earlier_body(text) == "（10:00）\n他说：落盘失败的那一轮周报"
    finally:
        second.close()


def test_1b_v2_decoder_rejects_malformed_lines_and_counts_unreadable(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.note(
        at=at(D13, 10, 0),
        conversation="conv-ok",
        said="合法v2行",
        turn_id="conv-ok#0-1",
        completed_at=at(D13, 10, 1),
    )
    base = {
        "schema": PICK_TURN_SCHEMA,
        "at": at(D13, 10, 5).isoformat(),
        "conversation": "conv-bad",
        "said": "坏行",
        "turn_id": "conv-bad#0-1",
        "completed_at": at(D13, 10, 6).isoformat(),
        "workspace": None,
        "thread_id": None,
    }
    bad_rows = [
        {**base, "completed_at": "2026-04-13T10:06:00"},
        {**base, "completed_at": at(D13, 10, 4).isoformat()},
        {**base, "turn_id": ""},
        {**base, "turn_id": 123},
        {**base, "workspace": 99},
        {**base, "thread_id": []},
        {**base, "extra": 1},
        {k: v for k, v in base.items() if k != "thread_id"},
        {**base, "schema": "habitus.pick_turn/v3"},
    ]
    with log.path(D13).open("a", encoding="utf-8") as handle:
        for row in bad_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    day = log.read(D13)
    assert day.unreadable == len(bad_rows)
    assert len(day.entries) == 1
    assert day.entries[0].said == "合法v2行"


@pytest.mark.parametrize("reduced", [False, True], ids=["unsealed", "on-tree"])
def test_1b_recent_disambiguates_same_start_moment_across_conversations_by_completed_at(
    tmp_path: Path, reduced: bool
) -> None:
    site = Site(tmp_path)
    try:
        (turn_a,) = site.turns(
            "conv-a",
            [
                (0.0, SessionMessageRole.PROMPT, "A会话写周报", False),
                (1.0, SessionMessageRole.COMPLETION, "A完成。", False),
            ],
            at(D13, 10, 0),
        )
        (turn_b,) = site.turns(
            "conv-b",
            [
                (0.0, SessionMessageRole.PROMPT, "B会话写方案", False),
                (2.0, SessionMessageRole.COMPLETION, "B完成。", False),
            ],
            at(D13, 10, 0),
        )
        site.router.picks.extend([Word("s-k0002"), Word("s-k0004")])
        site.consume(turn_a)
        site.consume(turn_b)
        if reduced:
            site.reduce()

        records = site.session.picker.records
        assert isinstance(records, TreeRecentRecords)
        got = {(item.conversation, item.said, item.token, item.cleaned) for item in records.recent(at(D13, 10, 10))}
        assert got == {
            ("conv-a", "A会话写周报", "s-k0002", True),
            ("conv-b", "B会话写方案", "s-k0004", True),
        }

        site.router.picks.append(Word("s-k0002"))
        site.consume(site.turn("conv-a", at(D13, 10, 10), "继续改周报"))
        mine, others = mine_and_others(_pick_user_messages(site)[-1])
        assert mine == ["1. 04-13 10:00 他说「A会话写周报」→ 写周报"]
        assert others == ["- 04-13 10:00 他说「B会话写方案」→ 写方案"]
    finally:
        site.close()


def test_1b_recent_skips_ambiguous_same_moment_entries_when_completed_at_collides_or_missing(
    tmp_path: Path,
) -> None:
    same_end = Site(tmp_path / "same-end")
    try:
        same_end.router.picks.extend([Word("s-k0002"), Word("s-k0004")])
        same_end.consume(same_end.turn("conv-a", at(D13, 10, 0), "A会话写周报"))
        same_end.consume(same_end.turn("conv-b", at(D13, 10, 0), "B会话写方案"))
        records = same_end.session.picker.records
        assert isinstance(records, TreeRecentRecords)
        assert records.recent(at(D13, 10, 10)) == ()
    finally:
        same_end.close()

    missing_end = Site(tmp_path / "missing-end")
    try:
        (turn_a,) = missing_end.turns(
            "conv-a",
            [
                (0.0, SessionMessageRole.PROMPT, "A会话写周报", False),
                (1.0, SessionMessageRole.COMPLETION, "A完成。", False),
            ],
            at(D13, 10, 0),
        )
        (turn_b,) = missing_end.turns(
            "conv-b",
            [
                (0.0, SessionMessageRole.PROMPT, "B会话写方案", False),
                (2.0, SessionMessageRole.COMPLETION, "B完成。", False),
            ],
            at(D13, 10, 0),
        )
        missing_end.router.picks.extend([Word("s-k0002"), Word("s-k0004")])
        missing_end.consume(turn_a)
        missing_end.consume(turn_b)
        (log_path,) = (tmp_path / "missing-end" / "data" / "behavior" / "session" / "pick_turns").iterdir()
        v1_rows = [
            {
                "schema": PICK_TURN_SCHEMA_V1,
                "at": at(D13, 10, 0).isoformat(),
                "conversation": "conv-a",
                "said": "A旧v1",
            },
            {
                "schema": PICK_TURN_SCHEMA_V1,
                "at": at(D13, 10, 0).isoformat(),
                "conversation": "conv-b",
                "said": "B旧v1",
            },
        ]
        log_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in v1_rows) + "\n", encoding="utf-8")
        records = missing_end.session.picker.records
        assert isinstance(records, TreeRecentRecords)
        assert records.recent(at(D13, 10, 10)) == ()
    finally:
        missing_end.close()


def test_1b_remember_replaces_same_turn_in_hot_deque_without_evicting_older_turns(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        picker = site.session.picker
        site.router.picks.extend([Word("s-k0002")] * 5)
        for index in range(1, 4):
            moment = at(D13, 9, index * 5)
            asyncio.run(
                picker.pick_turn(
                    conversation="conv-hot",
                    at=moment,
                    material=f"他说：第{index}轮周报\n助手最后说：第{index}轮完成。",
                    turn_id=f"conv-hot#{index}",
                    completed_at=moment + timedelta(minutes=1),
                )
            )
        moment_2 = at(D13, 9, 10)
        asyncio.run(
            picker.pick_turn(
                conversation="conv-hot",
                at=moment_2,
                material="他说：第2轮周报\n助手最后说：第2轮重试完成。",
                turn_id="conv-hot#2",
                completed_at=moment_2 + timedelta(minutes=1),
            )
        )
        hot_turns = list(picker._by_conversation["conv-hot"])
        assert len(hot_turns) == 3
        assert {item.turn_id for item in hot_turns} == {"conv-hot#1", "conv-hot#2", "conv-hot#3"}
        second_hot = next(item for item in hot_turns if item.turn_id == "conv-hot#2")
        assert "第2轮重试完成" in second_hot.material
    finally:
        site.close()


def _keep_only_lines_of(site_root: Path, conversation: str) -> None:
    (log_path,) = (site_root / "data" / "behavior" / "session" / "pick_turns").iterdir()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if json.loads(line)["conversation"] == conversation]
    assert len(kept) == 1 and len(lines) == 2
    log_path.write_text(kept[0] + "\n", encoding="utf-8")


@pytest.mark.parametrize("reduced", [False, True], ids=["unsealed", "on-tree"])
def test_1b_recent_never_pins_a_conversation_whose_line_is_missing_onto_the_other_one(
    tmp_path: Path, reduced: bool
) -> None:
    site = Site(tmp_path)
    try:
        (turn_a,) = site.turns(
            "conv-a",
            [
                (0.0, SessionMessageRole.PROMPT, "A会话写周报", False),
                (1.0, SessionMessageRole.COMPLETION, "A完成。", False),
            ],
            at(D13, 10, 0),
        )
        (turn_b,) = site.turns(
            "conv-b",
            [
                (0.0, SessionMessageRole.PROMPT, "B会话写方案", False),
                (2.0, SessionMessageRole.COMPLETION, "B完成。", False),
            ],
            at(D13, 10, 0),
        )
        site.router.picks.extend([Word("s-k0002"), Word("s-k0004")])
        site.consume(turn_a)
        site.consume(turn_b)
        if reduced:
            site.reduce()
        _keep_only_lines_of(tmp_path, "conv-b")

        records = site.session.picker.records
        assert isinstance(records, TreeRecentRecords)
        got = [(item.conversation, item.said, item.token) for item in records.recent(at(D13, 10, 10))]
        assert got == [("conv-b", "B会话写方案", "s-k0004")]

        site.router.picks.append(Word("s-k0004"))
        site.consume(site.turn("conv-b", at(D13, 10, 10), "继续改方案"))
        mine, others = mine_and_others(_pick_user_messages(site)[-1])
        assert mine == ["1. 04-13 10:00 他说「B会话写方案」→ 写方案"]
        assert others == []
    finally:
        site.close()


@pytest.mark.parametrize("reduced", [False, True], ids=["unsealed", "on-tree"])
def test_1b_recent_never_pins_a_not_event_line_onto_a_same_moment_record_whose_line_is_missing(
    tmp_path: Path, reduced: bool
) -> None:
    site = Site(tmp_path)
    try:
        (turn_a,) = site.turns(
            "conv-a",
            [
                (0.0, SessionMessageRole.PROMPT, "A会话写周报", False),
                (1.0, SessionMessageRole.COMPLETION, "A完成。", False),
            ],
            at(D13, 10, 0),
        )
        (turn_b,) = site.turns(
            "conv-b",
            [
                (0.0, SessionMessageRole.PROMPT, "B会话聊天气", False),
                (2.0, SessionMessageRole.COMPLETION, "B完成。", False),
            ],
            at(D13, 10, 0),
        )
        site.router.picks.extend([Word("s-k0002"), NONE])
        site.consume(turn_a)
        site.consume(turn_b)
        if reduced:
            site.reduce()
        _keep_only_lines_of(tmp_path, "conv-b")

        records = site.session.picker.records
        assert isinstance(records, TreeRecentRecords)
        assert records.recent(at(D13, 10, 10)) == ()

        site.router.picks.append(Word("s-k0004"))
        site.consume(site.turn("conv-b", at(D13, 10, 10), "接着聊"))
        assert mine_and_others(_pick_user_messages(site)[-1]) == ([], [])
    finally:
        site.close()


def test_1b_recent_skips_when_the_only_line_cannot_tell_two_same_moment_records_apart(tmp_path: Path) -> None:
    same_end = Site(tmp_path / "same-end")
    try:
        same_end.router.picks.extend([Word("s-k0002"), Word("s-k0004")])
        same_end.consume(same_end.turn("conv-a", at(D13, 10, 0), "A会话写周报"))
        same_end.consume(same_end.turn("conv-b", at(D13, 10, 0), "B会话写方案"))
        _keep_only_lines_of(tmp_path / "same-end", "conv-b")
        records = same_end.session.picker.records
        assert isinstance(records, TreeRecentRecords)
        assert records.recent(at(D13, 10, 10)) == ()
    finally:
        same_end.close()

    missing_end = Site(tmp_path / "missing-end")
    try:
        (turn_a,) = missing_end.turns(
            "conv-a",
            [
                (0.0, SessionMessageRole.PROMPT, "A会话写周报", False),
                (1.0, SessionMessageRole.COMPLETION, "A完成。", False),
            ],
            at(D13, 10, 0),
        )
        (turn_b,) = missing_end.turns(
            "conv-b",
            [
                (0.0, SessionMessageRole.PROMPT, "B会话写方案", False),
                (2.0, SessionMessageRole.COMPLETION, "B完成。", False),
            ],
            at(D13, 10, 0),
        )
        missing_end.router.picks.extend([Word("s-k0002"), Word("s-k0004")])
        missing_end.consume(turn_a)
        missing_end.consume(turn_b)
        (log_path,) = (tmp_path / "missing-end" / "data" / "behavior" / "session" / "pick_turns").iterdir()
        v1_row = {
            "schema": PICK_TURN_SCHEMA_V1,
            "at": at(D13, 10, 0).isoformat(),
            "conversation": "conv-b",
            "said": "B旧v1",
        }
        log_path.write_text(json.dumps(v1_row, ensure_ascii=False) + "\n", encoding="utf-8")
        records = missing_end.session.picker.records
        assert isinstance(records, TreeRecentRecords)
        assert records.recent(at(D13, 10, 10)) == ()
    finally:
        missing_end.close()


def test_1b_restart_cleans_legacy_v1_cold_turns_but_not_v2_ones(tmp_path: Path) -> None:
    directory = tmp_path / "data" / "behavior" / "session" / "pick_turns"
    directory.mkdir(parents=True)
    rows = [
        {
            "schema": PICK_TURN_SCHEMA_V1,
            "at": at(D13, 9, 0).isoformat(),
            "conversation": "conv-cold",
            "said": "[Image: source: /tmp/a.png] 帮我排查卡顿",
        },
        {
            "schema": PICK_TURN_SCHEMA,
            "at": at(D13, 9, 5).isoformat(),
            "conversation": "conv-cold",
            "said": "核对 100%|…| 2/2 的结果",
            "turn_id": None,
            "completed_at": at(D13, 9, 6).isoformat(),
            "workspace": None,
            "thread_id": None,
        },
    ]
    (directory / f"{D13.isoformat()}.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )

    site = Site(tmp_path)
    try:
        records = site.session.picker.records
        assert isinstance(records, TreeRecentRecords)
        assert [item.cleaned for item in records.earlier(conversation="conv-cold", at=at(D13, 9, 20), limit=3)] == [
            False,
            True,
        ]
        site.router.picks.append(Word("s-k0002"))
        site.consume(site.turn("conv-cold", at(D13, 9, 20), "接着排查"))
        assert _earlier_body(_pick_user_messages(site)[-1]) == "\n\n".join(
            ["（09:00）\n他说：帮我排查卡顿", "（09:05）\n他说：核对 100%|…| 2/2 的结果"]
        )
    finally:
        site.close()
