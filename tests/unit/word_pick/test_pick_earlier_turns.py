"""选词那次调用看到的【这场对话里之前的几轮】（``WordPicker._earlier``；kinds.earlier_turns / earlier_chars）。

经组合根装出的会话 lane 走，断言落在选词那次请求的用户消息上：

- 同一会话的第一轮没有之前几轮；
- 只给这场对话自己的、时刻早于这一轮的轮，不含这一轮自己；
- 最多 ``earlier_turns`` 轮（默认 3）、每轮截 ``earlier_chars`` 字（默认 600）；配成 0 轮时说没有；
- 晚到（处理得晚、开口时刻早）的一轮只看到时刻比它早的轮，进程里记满以后也是。

这批用例原在 ``tests/unit/turn_contents/test_earlier.py``，随"记内容"删除时一并删掉；这里只留对选词成立的部分。
所有对话都是造的。
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import date
from pathlib import Path

import pytest

from habitus.behavior.fusion.lanes.session import SessionTurn
from tests.unit.word_pick.site import Continue, Site, Word, at

EARLIER = "【这场对话里之前的几轮】"
THIS_TURN = "【这一轮】"
NO_EARLIER = "（这场对话里之前没有别的轮）"
DAY = date(2026, 4, 13)


def earlier_section(user: str) -> str:
    """用户消息里【这场对话里之前的几轮】那一节的正文（标题行之后、【这一轮】之前）。"""

    start = user.index(EARLIER)
    body = user.index("\n", start) + 1
    return user[body : user.index(f"\n\n{THIS_TURN}", body)]


def pick_users(site: Site) -> list[str]:
    """每一次选词请求的用户消息，按调用先后。"""

    return [
        next(content for role, content in call.messages if role == "user")
        for call in site.router.calls
        if call.kind == "pick"
    ]


def consume_each(site: Site, turns: Sequence[SessionTurn]) -> None:
    for turn in turns:
        site.consume(turn)


@pytest.fixture
def site(tmp_path: Path) -> Iterator[Site]:
    built = Site(tmp_path)
    try:
        yield built
    finally:
        built.close()


def test_the_pick_sees_the_earlier_turns_of_this_conversation_and_not_this_turn(site: Site) -> None:
    said = ["帮我把周报的第一节写了", "再把第二节补上", "第三节先空着"]
    turns = [site.turn("conv-1", at(DAY, 10, 5 * index), text) for index, text in enumerate(said)]
    site.router.picks += [
        Word("s-k0002"),
        Continue(said="帮我把周报的第一节写了"),
        Continue(said="帮我把周报的第一节写了"),
    ]
    consume_each(site, turns)
    picks = pick_users(site)
    assert len(picks) == 3
    third = earlier_section(picks[2])
    assert "（10:00）" in third and "（10:05）" in third
    assert said[0] in third and said[1] in third
    assert said[2] not in third and "（10:10）" not in third
    assert said[2] in picks[2][picks[2].index(THIS_TURN) :]
    assert picks[2].index(EARLIER) < picks[2].index(THIS_TURN)


def test_the_first_turn_of_a_conversation_has_no_earlier_turns(site: Site) -> None:
    site.router.picks.append(Word("s-k0002"))
    site.consume(site.turn("conv-1", at(DAY, 10), "帮我写一下这周的周报"))
    (pick,) = pick_users(site)
    assert earlier_section(pick) == NO_EARLIER


def test_only_this_conversations_turns_are_shown(site: Site) -> None:
    first = site.turn("conv-1", at(DAY, 10), "帮我把周报的第一节写了")
    other = site.turn("conv-2", at(DAY, 10, 2), "另一场对话里查一下明天的天气")
    third = site.turn("conv-1", at(DAY, 10, 5), "再把第二节补上")
    site.router.picks += [Word("s-k0002"), Word("s-k0001"), Continue(said="帮我把周报的第一节写了")]
    consume_each(site, [first, other, third])
    picks = pick_users(site)
    assert earlier_section(picks[1]) == NO_EARLIER  # conv-2 的第一轮看不到 conv-1
    shown = earlier_section(picks[2])
    assert "帮我把周报的第一节写了" in shown
    assert "另一场对话里" not in shown


def test_at_most_three_earlier_turns_each_cut_to_the_char_limit(site: Site) -> None:
    long_said = "第二轮的背景很长：" + "要把每个模块的输入输出讲明白，" * 60 + "尾巴上的最终诉求也要保留"
    said = ["第一轮写周报", long_said, "第三轮补第二节", "第四轮改标题", "第五轮再检查一遍"]
    turns = [site.turn("conv-1", at(DAY, 10, 5 * index), text) for index, text in enumerate(said)]
    site.router.picks += [Word("s-k0002")] + [Continue(said="第一轮写周报")] * 4
    consume_each(site, turns)
    fifth = earlier_section(pick_users(site)[4])
    assert "第一轮写周报" not in fifth  # 只给最近的 3 轮
    assert all(text in fifth for text in ("第二轮的背景很长", "第三轮补第二节", "第四轮改标题"))
    second_turn = fifth.split("\n\n")[0]
    second_body = second_turn.split("\n", 1)[1]
    assert len(second_body) <= 600
    assert "尾巴上的最终诉求也要保留" in second_body  # 头尾保真而非硬切前 600 字
    assert "助手最后说：" in second_body
    assert "…" in second_body


def test_hot_earlier_turn_cleans_ide_noise_shell_and_keeps_code_error_evidence(site: Site) -> None:
    noisy = (
        "<ide_opened_file>The user opened /repo/src/auth/login.py</ide_opened_file>\n"
        "帮我看下这段报错：\n"
        "```python\n"
        "src/auth/login.py:42 KeyError: 'user_id'\n"
        "```"
    )
    first = site.turn("conv-1", at(DAY, 10, 0), noisy)
    second = site.turn("conv-1", at(DAY, 10, 5), "把修复补丁写进去")
    site.router.picks += [Word("s-k0005"), Continue(said="帮我看下这段报错")]
    consume_each(site, [first, second])
    shown = earlier_section(pick_users(site)[1])
    assert "<ide_opened_file>" not in shown
    assert "src/auth/login.py:42" in shown and "KeyError: 'user_id'" in shown
    assert "助手最后说：" in shown
    assert len(shown.split("\n", 1)[1]) <= 600


def test_with_no_earlier_turns_configured_the_section_says_none(tmp_path: Path) -> None:
    site = Site(tmp_path, behavior={"kinds_earlier_turns": 0})
    try:
        turns = [site.turn("conv-1", at(DAY, 10, 5 * index), f"第{index + 1}轮写周报") for index in range(2)]
        site.router.picks += [Word("s-k0002"), Continue(said="第1轮写周报")]
        consume_each(site, turns)
        assert earlier_section(pick_users(site)[1]) == NO_EARLIER
    finally:
        site.close()


def test_a_turn_handled_late_sees_only_the_turns_that_came_before_it(site: Site) -> None:
    """重试堆补回的一轮：处理得晚、开口的时刻却早。"""

    first = site.turn("conv-1", at(DAY, 10), "帮我把周报的第一节写了")
    late = site.turn("conv-1", at(DAY, 10, 5), "再把第二节补上")
    after = site.turn("conv-1", at(DAY, 10, 10), "第三节先空着")
    site.router.picks += [
        Word("s-k0002"),
        Continue(said="帮我把周报的第一节写了"),
        Continue(said="帮我把周报的第一节写了"),
    ]
    consume_each(site, [first, after, late])
    shown = earlier_section(pick_users(site)[2])
    assert "帮我把周报的第一节写了" in shown
    assert "第三节先空着" not in shown and "再把第二节补上" not in shown


def test_a_late_turn_after_the_conversation_memory_is_full_sees_only_earlier_moments(site: Site) -> None:
    """这场对话进程里记满了（3 轮）以后补回早的一轮：不含时刻比它晚的轮，被热队列挤掉的第 1 轮经冷读补回并按时间排序。"""

    said = ["第一轮写周报", "第二轮补第二节", "第三轮改标题", "第五轮再检查一遍"]
    turns = [site.turn("conv-1", at(DAY, 10, minute), text) for minute, text in zip((0, 5, 10, 20), said, strict=True)]
    late = site.turn("conv-1", at(DAY, 10, 15), "第四轮晚到的一轮")
    site.router.picks += [Word("s-k0002")] + [Continue(said="第一轮写周报")] * 4
    consume_each(site, [*turns, late])
    shown = earlier_section(pick_users(site)[4])
    assert "第五轮再检查一遍" not in shown and "第四轮晚到的一轮" not in shown
    assert "第一轮写周报" in shown and "第二轮补第二节" in shown and "第三轮改标题" in shown
    assert shown.index("第一轮写周报") < shown.index("第二轮补第二节") < shown.index("第三轮改标题")
    blocks = shown.split("\n\n")
    assert len(blocks) == 3
    assert blocks[0] == "（10:00）\n他说：第一轮写周报"
    assert "助手最后说：" in blocks[1] and "助手最后说：" in blocks[2]
