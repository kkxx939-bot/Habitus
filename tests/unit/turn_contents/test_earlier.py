"""记内容的第三次调用带上这场对话之前的几轮，只当背景（决定 521；裁定 117）。

- 给的是选词那次给模型看的同一份：同一轮选词发出去的用户消息里【这场对话里之前的几轮】那一节，和第三次调用用户消息里的那一节
  逐字相同（直接拿两次请求比，不各写一份预期）；
- 只给这场对话的、时刻早于这一轮的，不含这一轮自己；最多 ``kinds.earlier_turns`` 轮、每轮截 ``kinds.earlier_chars`` 字；
- "原话"仍只认这一轮他说的话：出自之前几轮的那一条，重问一次仍然这样就丢掉。

所有对话都是造的。
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from habitus.behavior.fusion.judgement import BehaviorContent
from habitus.behavior.fusion.lanes.session import (
    CONTENTS_PROMPT_VERSION,
    SessionContentsNoter,
    SessionMessage,
    SessionMessageRole,
    SessionTurn,
)
from tests.unit.turn_contents.site import ContentsSite, ScriptedChat, Vocab, answer, item, one_turn, structured
from tests.unit.word_pick.site import Continue, Word, at

EARLIER = "【这场对话里之前的几轮】"
THIS_TURN = "【这一轮】"
NO_EARLIER = "（这场对话里之前没有别的轮）"
DAY = date(2026, 4, 13)


def earlier_section(user: str) -> str:
    """用户消息里【这场对话里之前的几轮】那一节的正文（标题行之后、【这一轮】之前）。"""

    start = user.index(EARLIER)
    body = user.index("\n", start) + 1
    return user[body : user.index(f"\n\n{THIS_TURN}", body)]


def user_message(messages: Sequence[tuple[str, str]]) -> str:
    return next(content for role, content in messages if role == "user")


def requests(site: ContentsSite, kind: str) -> list[str]:
    return [user_message(call.messages) for call in site.router.calls if call.kind == kind]


@pytest.fixture
def site(tmp_path: Path):  # type: ignore[no-untyped-def]
    built = ContentsSite(tmp_path)
    try:
        yield built
    finally:
        built.close()


def consume_each(site: ContentsSite, turns: Sequence[SessionTurn]) -> None:
    for turn in turns:
        site.consume(turn)


# ── 和选词那次同一份 ───────────────────────────────────────────────────────────


def test_the_third_call_sees_the_same_earlier_turns_the_pick_saw_and_not_this_turn(site: ContentsSite) -> None:
    said = ["帮我把周报的第一节写了", "再把第二节补上", "第三节先空着"]
    turns = [site.turn("conv-1", at(DAY, 10, 5 * index), text) for index, text in enumerate(said)]
    site.router.picks += [
        Word("s-k0002"),
        Continue(said="帮我把周报的第一节写了"),
        Continue(said="帮我把周报的第一节写了"),
    ]
    consume_each(site, turns)
    picks, contents = requests(site, "pick"), requests(site, "contents")
    assert len(picks) == len(contents) == 3
    for pick, noted in zip(picks, contents, strict=True):
        assert earlier_section(noted) == earlier_section(pick)
    third = earlier_section(contents[2])
    assert "（10:00）" in third and "（10:05）" in third
    assert said[0] in third and said[1] in third
    assert said[2] not in third and "（10:10）" not in third
    assert said[2] in contents[2][contents[2].index(THIS_TURN) :]


def test_the_first_turn_of_a_conversation_has_no_earlier_turns(site: ContentsSite) -> None:
    site.router.picks.append(Word("s-k0002"))
    site.consume(site.turn("conv-1", at(DAY, 10), "帮我写一下这周的周报"))
    (noted,) = requests(site, "contents")
    assert earlier_section(noted) == NO_EARLIER


def test_only_this_conversations_turns_are_shown(site: ContentsSite) -> None:
    first = site.turn("conv-1", at(DAY, 10), "帮我把周报的第一节写了")
    other = site.turn("conv-2", at(DAY, 10, 2), "另一场对话里查一下明天的天气")
    third = site.turn("conv-1", at(DAY, 10, 5), "再把第二节补上")
    site.router.picks += [Word("s-k0002"), Word("s-k0001"), Continue(said="帮我把周报的第一节写了")]
    consume_each(site, [first, other, third])
    picks, contents = requests(site, "pick"), requests(site, "contents")
    assert earlier_section(contents[1]) == NO_EARLIER  # conv-2 的第一轮看不到 conv-1
    shown = earlier_section(contents[2])
    assert shown == earlier_section(picks[2])
    assert "帮我把周报的第一节写了" in shown
    assert "另一场对话里" not in shown


def test_at_most_three_earlier_turns_each_cut_like_the_pick(site: ContentsSite) -> None:
    long_said = "第二轮的背景很长：" + "要把每个模块的输入输出讲明白，" * 60 + "尾巴上的这句不该出现"
    said = ["第一轮写周报", long_said, "第三轮补第二节", "第四轮改标题", "第五轮再检查一遍"]
    turns = [site.turn("conv-1", at(DAY, 10, 5 * index), text) for index, text in enumerate(said)]
    site.router.picks += [Word("s-k0002")] + [Continue(said="第一轮写周报")] * 4
    consume_each(site, turns)
    picks, contents = requests(site, "pick"), requests(site, "contents")
    fifth = earlier_section(contents[4])
    assert fifth == earlier_section(picks[4])
    assert "第一轮写周报" not in fifth  # 只给最近的 3 轮
    assert all(text in fifth for text in ("第二轮的背景很长", "第三轮补第二节", "第四轮改标题"))
    assert "尾巴上的这句不该出现" not in fifth  # 每轮截 600 字
    second_turn = fifth.split("\n\n")[0]
    assert len(second_turn.split("\n", 1)[1]) == 600


def test_with_no_earlier_turns_configured_the_section_says_none(tmp_path: Path) -> None:
    site = ContentsSite(tmp_path, behavior={"kinds_earlier_turns": 0})
    try:
        turns = [site.turn("conv-1", at(DAY, 10, 5 * index), f"第{index + 1}轮写周报") for index in range(2)]
        site.router.picks += [Word("s-k0002"), Continue(said="第1轮写周报")]
        consume_each(site, turns)
        picks, contents = requests(site, "pick"), requests(site, "contents")
        assert earlier_section(contents[1]) == NO_EARLIER == earlier_section(picks[1])
    finally:
        site.close()


def test_a_turn_handled_late_sees_only_the_turns_that_came_before_it(site: ContentsSite) -> None:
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
    picks, contents = requests(site, "pick"), requests(site, "contents")
    shown = earlier_section(contents[2])
    assert shown == earlier_section(picks[2])
    assert "帮我把周报的第一节写了" in shown
    assert "第三节先空着" not in shown and "再把第二节补上" not in shown


def test_a_late_turn_after_the_conversation_memory_is_full_sees_what_its_pick_saw(site: ContentsSite) -> None:
    """复核 R3：这场对话进程里记满了（3 轮）以后补回早的一轮。选词那次给什么，第三次调用就给什么，不含时刻比它晚的。"""

    said = ["第一轮写周报", "第二轮补第二节", "第三轮改标题", "第五轮再检查一遍"]
    turns = [site.turn("conv-1", at(DAY, 10, minute), text) for minute, text in zip((0, 5, 10, 20), said, strict=True)]
    late = site.turn("conv-1", at(DAY, 10, 15), "第四轮晚到的一轮")
    site.router.picks += [Word("s-k0002")] + [Continue(said="第一轮写周报")] * 4
    consume_each(site, [*turns, late])
    picks, contents = requests(site, "pick"), requests(site, "contents")
    shown = earlier_section(contents[4])
    assert shown == earlier_section(picks[4])
    assert "第五轮再检查一遍" not in shown and "第四轮晚到的一轮" not in shown


# ── 第三次调用本身 ─────────────────────────────────────────────────────────────

ZONE = ZoneInfo("Asia/Shanghai")
START = datetime(2026, 7, 26, 2, 15, tzinfo=UTC)  # 本地 10:15
QUOTE_EARLIER = "下周要给王总一份报价"
BEFORE = f"（10:10）\n他说：{QUOTE_EARLIER}，你先帮我看看格式\n助手最后说：格式看过了。"
GOOD = item("行，周五前给你", "周五前把报价给王总", "他自己要做", [], "周五前")
COPIED = item(QUOTE_EARLIER, "下周给王总报价", "别人要他做")


class Earlier:
    """之前几轮的读法替身：记下被问的是哪场对话、哪一刻。"""

    def __init__(self, shown: Sequence[str] = (BEFORE,), *, fails: bool = False) -> None:
        self.shown = list(shown)
        self.fails = fails
        self.asked: list[tuple[str, datetime]] = []

    def earlier(self, conversation: str, at: datetime) -> list[str]:
        self.asked.append((conversation, at))
        if self.fails:
            raise RuntimeError("boom")
        return self.shown


def this_turn() -> SessionTurn:
    return one_turn(
        "Conv-Quote",
        (
            SessionMessage(0, START, SessionMessageRole.PROMPT, "行，周五前给你"),
            SessionMessage(1, START + timedelta(minutes=1), SessionMessageRole.COMPLETION, "好的。"),
        ),
    )


def note(answers: list[object], **options: Any) -> tuple[tuple[BehaviorContent, ...] | None, ScriptedChat]:
    chat = ScriptedChat(answers)
    noter = SessionContentsNoter(structured(chat), Vocab(), zone=ZONE, **options)
    turn = this_turn()
    return asyncio.run(noter.note(turn, noter.earlier_turns(turn))), chat


def test_the_earlier_turns_go_before_this_turn_and_are_read_for_this_conversation_and_moment() -> None:
    reader = Earlier()
    _noted, chat = note([answer()], earlier=reader)
    (request,) = chat.requests
    user = request.messages[-1].content
    assert earlier_section(user) == BEFORE
    assert user.index(EARLIER) < user.index(THIS_TURN)
    assert reader.asked == [("conv-quote", START)]  # 会话的归一身份；时刻同一刻（比较与时区无关）


def test_the_rules_say_the_earlier_turns_are_only_background() -> None:
    _noted, chat = note([answer()], earlier=Earlier())
    system = "\n".join(message.content for message in chat.requests[0].messages if message.role == "system")
    assert EARLIER in system
    assert CONTENTS_PROMPT_VERSION == "behavior_session_contents_prompt_v2"


def test_with_the_earlier_turns_a_quote_from_this_turn_is_kept() -> None:
    noted, chat = note([answer(GOOD)], earlier=Earlier())
    assert noted == (BehaviorContent("行，周五前给你", "周五前把报价给王总", "他自己要做", (), "周五前"),)
    assert len(chat.requests) == 1


def test_a_quote_copied_from_an_earlier_turn_is_asked_once_more_then_dropped_alone() -> None:
    noted, chat = note([answer(COPIED, GOOD), answer(COPIED, GOOD)], earlier=Earlier())
    assert noted == (BehaviorContent("行，周五前给你", "周五前把报价给王总", "他自己要做", (), "周五前"),)
    assert len(chat.requests) == 2
    assert "第 1 条" in chat.requests[1].messages[-1].content


def test_not_wired_the_section_says_there_were_none() -> None:
    _noted, chat = note([answer()])
    assert earlier_section(chat.requests[0].messages[-1].content) == NO_EARLIER


def test_a_failing_earlier_reader_only_leaves_this_turn_not_noted() -> None:
    noted, chat = note([answer(GOOD)], earlier=Earlier(fails=True))
    assert noted is None
    assert chat.requests == []
