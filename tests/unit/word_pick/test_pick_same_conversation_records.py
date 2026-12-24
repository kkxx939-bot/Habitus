"""选词给模型看的【最近的记录】里"这场对话里的"一段：这场对话最近 ``recent_same_conversation`` 条成了记录的轮（默认 10），
不是"最近几轮里成了记录的"。

经组合根装出的会话 lane 走，断言落在选词那次请求的提示词与行为树上。所有对话都是造的。
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest

from habitus.behavior.kinds.config import BehaviorKindConfig
from habitus.behavior.kinds.pick.picker import EarlierTurns, PastRecord
from habitus.behavior.model import BehaviorKind
from tests.unit.word_pick.site import EXAMPLE_CONFIG, NONE, Continue, Site, Word, at, record_number, section

DAY = date(2026, 4, 13)
RECORDS = "【最近的记录】"
EARLIER = "【这场对话里之前的几轮】"
THIS_TURN = "【这一轮】"
FIRST_SAID = "帮我把这周的周报起个头"


def mine_lines(text: str) -> list[str]:
    """【最近的记录】里"这场对话里的"那一段的各行（"（还没有）"原样给出）。"""

    block = section(text, RECORDS)
    assert block[0] == "这场对话里的："
    return block[1 : block.index("别的对话里的：")]


def last_pick(site: Site) -> str:
    return site.router.texts("pick")[-1]


def occurrences(site: Site) -> list[dict[str, object]]:
    tree = site.session.tree
    return [dict(tree.read(address).fields) for address in tree.list_addresses(BehaviorKind.OCCURRENCE)]


@pytest.fixture
def site(tmp_path: Path) -> Iterator[Site]:
    built = Site(tmp_path)
    try:
        yield built
    finally:
        built.close()


def _opening_then_others_then_three_continues(site: Site) -> None:
    """会话 A 09:00 一条记录 → 别的 8 场对话各一条记录 → A 三轮 continue（都接 09:00 那条）。"""

    site.record("conv-a", at(DAY, 9), FIRST_SAID, Word("s-k0002"))
    for index in range(1, 9):
        site.record(f"conv-other-{index}", at(DAY, 9, index), f"别的对话第{index}件事整理材料", Word("s-k0005"))
    for index in range(3):
        site.record("conv-a", at(DAY, 9, 10 + index), f"周报再改第{index + 1}处", Continue(said=FIRST_SAID))


def test_1_the_opening_record_stays_listed_after_three_continues_and_eight_other_records(site: Site) -> None:
    _opening_then_others_then_three_continues(site)
    site.record("conv-a", at(DAY, 9, 13), "周报最后通读一遍", Word("s-k0002"))
    text = last_pick(site)
    mine = mine_lines(text)
    assert len(mine) == 1 and FIRST_SAID in mine[0] and "09:00" in mine[0]
    assert record_number(text, FIRST_SAID) == 1


def test_2_a_continue_to_the_opening_record_becomes_a_continued_turn_and_leaves_it_unchanged(site: Site) -> None:
    _opening_then_others_then_three_continues(site)
    before = occurrences(site)
    (opening,) = [fields for fields in before if fields["kind_token"] == "s-k0002"]
    site.record("conv-a", at(DAY, 9, 13), "周报最后通读一遍", Continue(number=1))
    assert record_number(last_pick(site), FIRST_SAID) == 1
    after = occurrences(site)
    assert len(after) == len(before) + 1
    assert all(fields in after for fields in before)
    assert opening in after
    (new,) = [fields for fields in after if fields not in before]
    assert str(new["kind_token"]).endswith("续话")


def _twelve_records_then_a_thirteenth(site: Site) -> list[str]:
    said = [f"第{index}件事写周报的第{index}节" for index in range(1, 13)]
    for index, text in enumerate(said):
        site.record("conv-a", at(DAY, 10, index), text, Word("s-k0002"))
    site.record("conv-a", at(DAY, 10, 30), "第13件事换个事写方案", Word("s-k0004"))
    return said


def _shown(lines: list[str], said: list[str]) -> list[int]:
    shown = []
    for line in lines:
        (index,) = [number for number, text in enumerate(said, start=1) if text in line]
        shown.append(index)
    return shown


def test_3_twelve_records_then_the_thirteenth_turn_lists_the_last_ten_in_time_order(site: Site) -> None:
    said = _twelve_records_then_a_thirteenth(site)
    lines = mine_lines(last_pick(site))
    assert _shown(lines, said) == list(range(3, 13))
    numbers = [int(re.match(r"^\s*(\d+)\. ", line)[1]) for line in lines]  # type: ignore[index]
    assert numbers == list(range(1, 11))


def test_3b_configured_to_two_the_thirteenth_turn_lists_the_eleventh_and_twelfth(tmp_path: Path) -> None:
    """``recent_records`` 配成 0，排除"这一支最近 8 条"把更早的同会话记录带进来的干扰。"""

    site = Site(tmp_path, behavior={"kinds_recent_same_conversation": 2, "kinds_recent_records": 0})
    try:
        said = _twelve_records_then_a_thirteenth(site)
        assert _shown(mine_lines(last_pick(site)), said) == [11, 12]
    finally:
        site.close()


def test_4_earlier_turns_still_show_only_the_last_three_turns(site: Site) -> None:
    said = ["第一轮写周报", "第二轮补第一节", "第三轮补第二节", "第四轮改标题", "第五轮再查一遍"]
    picks = [Word("s-k0002")] + [Continue(said="第一轮写周报")] * 4
    for index, (text, pick) in enumerate(zip(said, picks, strict=True)):
        site.record("conv-a", at(DAY, 11, 5 * index), text, pick)
    site.record("conv-a", at(DAY, 11, 30), "第六轮收尾", Continue(said="第一轮写周报"))
    user = next(content for role, content in site.router.calls[-1].messages if role == "user")
    start = user.index(EARLIER)
    earlier = user[start : user.index(THIS_TURN, start)]
    assert "第一轮写周报" not in earlier and "第二轮补第一节" not in earlier
    assert all(text in earlier for text in said[2:])


def test_5_records_stay_after_the_conversation_is_dropped_from_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 裁定 132 及 2026-12-23 修订：【最近的记录】从树上读，【之前的几轮】在热队列淘汰后经 PickTurnLog 冷水化补回
    monkeypatch.setattr("habitus.behavior.kinds.pick.picker._MAX_CONVERSATIONS", 2)
    site = Site(tmp_path, behavior={"kinds_recent_records": 0})
    try:
        site.record("conv-1", at(DAY, 12), "第一场对话写周报", Word("s-k0002"))
        site.record("conv-2", at(DAY, 12, 1), "第二场对话写方案", Word("s-k0004"))
        site.record("conv-3", at(DAY, 12, 2), "第三场对话写报告", Word("s-k0005"))
        site.record("conv-1", at(DAY, 12, 3), "回到第一场接着写", Word("s-k0002"))
        text = last_pick(site)
        assert mine_lines(text) == ["1. 04-13 12:00 他说「第一场对话写周报」→ 写周报"]
        assert section(text, EARLIER) == ["（12:00）", "他说：第一场对话写周报"]
    finally:
        site.close()


def test_5b_without_earlier_turns_port_a_dropped_conversation_still_shows_no_earlier_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """读口未实现 ``EarlierTurns`` 时，热内存淘汰后仍回退为「之前没有别的轮」。"""

    monkeypatch.setattr("habitus.behavior.kinds.pick.picker._MAX_CONVERSATIONS", 2)
    site = Site(tmp_path, behavior={"kinds_recent_records": 0})
    try:
        real_records = site.session.picker.records

        class RecentOnly:
            def recent(self, moment: object) -> tuple[PastRecord, ...]:
                return tuple(real_records.recent(moment))  # type: ignore[arg-type]

        proxy = RecentOnly()
        assert not isinstance(proxy, EarlierTurns)
        site.session.picker.records = proxy  # type: ignore[assignment]
        site.record("conv-1", at(DAY, 12), "第一场对话写周报", Word("s-k0002"))
        site.record("conv-2", at(DAY, 12, 1), "第二场对话写方案", Word("s-k0004"))
        site.record("conv-3", at(DAY, 12, 2), "第三场对话写报告", Word("s-k0005"))
        site.record("conv-1", at(DAY, 12, 3), "回到第一场接着写", Word("s-k0002"))
        text = last_pick(site)
        assert mine_lines(text) == ["1. 04-13 12:00 他说「第一场对话写周报」→ 写周报"]
        assert section(text, EARLIER) == ["（这场对话里之前没有别的轮）"]
    finally:
        site.close()


def test_6_the_default_is_ten_in_code_and_in_the_example_config() -> None:
    assert BehaviorKindConfig().recent_same_conversation == 10
    (line,) = [line for line in EXAMPLE_CONFIG.read_text(encoding="utf-8").splitlines() if "kinds_recent_same_conversation:" in line]
    assert re.search(r"kinds_recent_same_conversation:\s*10\b", line)


# ── codex 复核之后补的 ────────────────────────────────────────────────────────


def test_7_a_late_record_does_not_push_out_a_newer_one(tmp_path: Path) -> None:
    """时刻早、处理得晚的一条记录：这场对话按时刻最近 10 条照旧是 09:01–09:10，09:00 那条不挤掉 09:01。"""

    site = Site(tmp_path, behavior={"kinds_recent_records": 0})
    try:
        for minute in range(1, 11):
            site.router.picks.append(Word("s-k0002"))
            site.consume(site.turn("conv-a", at(DAY, 9, minute), f"周报第{minute:02d}处修改"))
        site.router.picks.append(Word("s-k0002"))
        site.consume(site.turn("conv-a", at(DAY, 9), "晚到的周报第00处修改"))
        site.router.picks.append(Word("s-k0002"))
        site.consume(site.turn("conv-a", at(DAY, 9, 20), "周报收尾"))
        lines = mine_lines(last_pick(site))
        assert len(lines) == 10
        assert [f"周报第{minute:02d}处修改" in line for minute, line in zip(range(1, 11), lines, strict=True)] == [
            True
        ] * 10
    finally:
        site.close()


def test_8_earlier_turns_show_the_last_turns_whatever_they_became_and_others_stay_listed(site: Site) -> None:
    """之前的几轮不管选成了什么（词、续话、非事件）都给；「别的对话里的」是这一支最近 8 条里别的对话的那些。"""

    for index in range(1, 9):
        site.record(f"conv-other-{index}", at(DAY, 8, index), f"别的对话第{index}件事整理材料", Word("s-k0005"))
    site.record("conv-a", at(DAY, 9), "第一轮写周报", Word("s-k0002"))
    site.record("conv-a", at(DAY, 9, 5), "第二轮接着写", Continue(said="第一轮写周报"))
    site.record("conv-a", at(DAY, 9, 10), "第三轮顺便问个天气", NONE)
    site.record("conv-a", at(DAY, 9, 15), "第四轮收尾", Word("s-k0002"))
    user = next(content for role, content in site.router.calls[-1].messages if role == "user")
    start = user.index(EARLIER)
    earlier = user[start : user.index(THIS_TURN, start)]
    assert all(text in earlier for text in ("第一轮写周报", "第二轮接着写", "第三轮顺便问个天气"))
    block = section(last_pick(site), RECORDS)
    others = block[block.index("别的对话里的：") + 1 :]
    assert [line for line in others if "别的对话" in line] == others
    assert len(others) == 7  # 最近 8 条记录里有 1 条是 conv-a 自己的（09:00），别的对话的是 conv-other-2…8
    assert "别的对话第1件事" not in "\n".join(others)
