"""会话 lane 选词时的【最近的记录】从 habitus 树上读（没落树的判断 + 树上的事件），原话与"是哪场对话"取自行为这边按天
过期的小文件（裁定 132）。

经组合根装出的会话 lane 走；模型是确定性替身 ``Router``。特征测试的快照（``snapshots/pick_user_messages.json``）是改动前的
代码在同一串轮上给模型的选词用户消息与物理一支的选词提示词，改动后要逐字相同。所有对话都是造的。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.kinds.config import BehaviorKindConfig
from habitus.behavior.model import BehaviorKind
from habitus.runtime.pick_records import PickTurnLog, TreeRecentRecords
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
    """两场对话穿插、一轮晚到、有答 continue / none / missing 的一串轮，中间不定时归约；返回每一轮选词的用户消息。"""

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
    turn("conv-b", D13, 9, 15, "报告里把图表补上", Word("s-k0005"), reduce=True)  # 晚到：处理得晚、开口早
    turn("conv-c", D13, 9, 30, "写一篇论文的摘要", MISSING, reduce=False)
    turn("conv-a", D13, 9, 40, "再写一份季度总结", Word("s-k0003"), reduce=False)
    turn("conv-b", D13, 9, 45, "报告最后检查一遍", Word("s-k0005"), reduce=True)
    turn("conv-c", D13, 9, 50, "摘要再精简一点", Word("s-k0006"), reduce=False)
    return _pick_user_messages(site)


def physical_prompt(site: Site) -> list[str]:
    """物理一支的选词（组合根装出的那一个选词器）：系统消息与用户消息。"""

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
    return [line for line in block[1:split] if numbered.match(line)], [
        line for line in block[split + 1 :] if numbered.match(line)
    ]


# ── 特征：不重启时和改动前逐字相同 ────────────────────────────────────────────


def test_without_a_restart_every_pick_message_is_unchanged(tmp_path: Path) -> None:
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert snapshot_of(tmp_path) == expected


# ── 重启不丢 ─────────────────────────────────────────────────────────────────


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
        site = Site(tmp_path)  # 中间重启一次：清单不靠进程里记着的
        site.router.picks.extend([Word("s-k0002"), Word("s-k0005")])
        site._sequences.update({"conv-a": 2, "conv-b": 2})
        site.consume(site.turn("conv-a", at(D13, 10, 5), "周报再加一节"))
        site.consume(site.turn("conv-b", at(D13, 10, 6), "报告再检查一遍"))
        a_text, b_text = site.router.texts("pick")
        assert mine_and_others(a_text) == (
            ["1. 04-13 10:00 他说「帮我写一份本周周报」→ 写周报"],
            ["2. 04-13 10:02 他说「把上个月的报告整理一下」→ 写报告"],
        )
        mine, others = mine_and_others(b_text)
        assert mine == ["1. 04-13 10:02 他说「把上个月的报告整理一下」→ 写报告"]
        assert others == [
            "2. 04-13 10:00 他说「帮我写一份本周周报」→ 写周报",
            "3. 04-13 10:05 他说「周报再加一节」→ 写周报",
        ]
    finally:
        site.close()


# ── 只选了词、没记成的轮；不成记录的轮 ───────────────────────────────────────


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


# ── 过期 ────────────────────────────────────────────────────────────────────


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
        assert sorted(path.name for path in directory.iterdir()) == ["2026-12-07.jsonl", "2026-12-08.jsonl", "2026-12-09.jsonl"]
        mine, _others = mine_and_others(site.router.texts("pick")[-1])
        assert mine == ["1. 12-08 10:02 他说「第8天的周报」→ 写周报"]  # 只读 8 日、9 日
    finally:
        site.close()


# ── 坏的一天 ────────────────────────────────────────────────────────────────


def test_an_unreadable_day_on_the_tree_is_skipped_and_named(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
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


# ── 物理一支没有小文件 ───────────────────────────────────────────────────────


def test_the_physical_branch_writes_no_small_file(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        physical_prompt(site)
        assert not list((tmp_path / "data" / "behavior" / "physical").rglob("*.jsonl"))
    finally:
        site.close()


# ── 配置 ────────────────────────────────────────────────────────────────────


def test_the_three_settings_have_their_defaults_in_code_and_in_the_example() -> None:
    config = BehaviorKindConfig()
    assert (config.recent_days, config.said_stored_chars, config.said_shown_chars) == (2, 200, 60)
    added = added_keys(EXAMPLE_CONFIG)
    assert {key: added.get(("behavior", key)) for key in ("kinds_recent_days", "kinds_said_stored_chars", "kinds_said_shown_chars")} == {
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


# ── 小文件与读口的边角 ───────────────────────────────────────────────────────


def _log(tmp_path: Path) -> PickTurnLog:
    return PickTurnLog(tmp_path / "session", zone=at(D13, 0).tzinfo, recent_days=2)  # type: ignore[arg-type]


def test_the_last_line_for_the_same_moment_wins_and_bad_lines_are_counted(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.note(at=at(D13, 10), conversation="conv-a", said="第一次")
    log.note(at=at(D13, 10), conversation="conv-a", said="第二次")
    with log.path(D13).open("a", encoding="utf-8") as handle:
        handle.write("不是 JSON\n")
        handle.write(json.dumps({"schema": "habitus.pick_turn/v1", "at": "2026-04-13T10:00:00", "conversation": "c", "said": "s"}) + "\n")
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
        (directory / "2026-04-12.jsonl").mkdir()  # 那一天的文件读不出（不是"没有"）
        with caplog.at_level(logging.WARNING):
            outcomes = site.consume(site.turn("conv-a", at(D13, 10), "把这个季度的工作写个总结"))
        assert [outcome.disposition.value for outcome in outcomes] == ["recorded"]
        assert mine_and_others(site.router.texts("pick")[-1])[0] == ["1. 04-13 09:00 他说「帮我写一份本周周报」→ 写周报"]
        assert any("2026-04-12" in record.getMessage() for record in caplog.records)
    finally:
        site.close()


class _VanishingOnce:
    """第一次读没落树的判断时抛（正赶上归约在删判断），之后照常。"""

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
            at(D13, 9), "conv-a", "帮我写一份本周周报", "s-k0002"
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
        assert mine_and_others(site.router.texts("pick")[-1])[0] == ["1. 04-13 09:00 他说「帮我写一份本周周报」→ 写周报"]
    finally:
        site.close()


# ── codex 复核之后补的 ────────────────────────────────────────────────────────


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
    os.mkfifo(log.path(D12))
    with pytest.raises(OSError):
        log.read(D12)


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
    first = datetime(2026, 11, 1, 1, 55, tzinfo=zone)  # 夏令时 −04:00
    second = datetime(2026, 11, 1, 1, 5, fold=1, tzinfo=zone)  # 回拨后 −05:00，实际晚 10 分钟
    assert first.astimezone(UTC) < second.astimezone(UTC)
    site = Site(tmp_path, edit=new_york)
    try:
        site.router.picks.extend([Word("s-k0002"), Word("s-k0002")])
        site.consume(site.turn("conv-a", first.astimezone(UTC), "帮我写一份本周周报"))
        site.consume(site.turn("conv-a", second.astimezone(UTC), "周报写得怎么样了"))
        assert mine_and_others(site.router.texts("pick")[-1])[0] == ["1. 11-01 01:55 他说「帮我写一份本周周报」→ 写周报"]
    finally:
        site.close()
