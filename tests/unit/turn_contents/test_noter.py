"""第三次调用本身：给一轮、交回几条内容或"没记成"（共享说明第 2 段"五格各自的规矩""不合分两种"，第 3 段）。

所有对话都是造的。"他这一轮说的话" = 给模型看的材料里他开口的那句和他中途又说的话（抹过密钥、截过长）。
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from habitus.behavior.fusion.judgement import BehaviorContent
from habitus.behavior.fusion.lanes.session import (
    CONTENTS_PROMPT_VERSION,
    SESSION_PROMPT_VERSION,
    SessionContentsNoter,
    SessionLaneConfig,
    SessionMessage,
    SessionMessageRole,
    SessionTurn,
)
from habitus.model_client import ModelAuthenticationError, ModelContentSafetyError, ModelInvalidRequestError
from tests.unit.turn_contents.site import (
    REPLY_MAIL,
    WRITE_PLAN,
    WRITE_QUOTE,
    Raw,
    ScriptedChat,
    Truncated,
    Vocab,
    answer,
    item,
    one_turn,
    structured,
)

ZONE = ZoneInfo("Asia/Shanghai")
START = datetime(2026, 7, 26, 9, 58, tzinfo=UTC)
P, C, TC, TR = (
    SessionMessageRole.PROMPT,
    SessionMessageRole.COMPLETION,
    SessionMessageRole.TOOL_CALL,
    SessionMessageRole.TOOL_RESULT,
)
SAID = "客户的报价发过来了，周五前得回一下。对了今晚约了老张打球。"


def at(minutes: float) -> datetime:
    return START + timedelta(minutes=minutes)


def turn_of(
    said: str = SAID, *, reply: str = "好的，我记下了。", extra: tuple[SessionMessage, ...] = ()
) -> SessionTurn:
    return one_turn(
        "conv-contents",
        (SessionMessage(0, at(0), P, said), *extra, SessionMessage(len(extra) + 1, at(5), C, reply)),
    )


def note(
    answers: list[object],
    turn: SessionTurn | None = None,
    *,
    config: SessionLaneConfig | None = None,
    validation_retries: int = 1,
) -> tuple[tuple[BehaviorContent, ...] | None, ScriptedChat]:
    chat = ScriptedChat(answers)
    noter = SessionContentsNoter(
        structured(chat, validation_retries=validation_retries), Vocab(), zone=ZONE, config=config
    )
    shown = turn or turn_of()
    return asyncio.run(noter.note(shown, noter.earlier_turns(shown))), chat


def word(number: int) -> str:
    return f"s-k{number:04d}"


# ── 记了两条（第 3 段第 2 条）──────────────────────────────────────────────────


def test_two_things_pressing_on_him_are_noted_with_all_five_cells() -> None:
    noted, chat = note(
        [
            answer(
                item("客户的报价发过来了，周五前得回一下", "回复客户的报价邮件", "别人要他做", [REPLY_MAIL], "周五前"),
                item("今晚约了老张打球", "今晚和老张打球", "他自己要做", [], "今晚"),
            )
        ]
    )
    assert noted == (
        BehaviorContent(
            "客户的报价发过来了，周五前得回一下", "回复客户的报价邮件", "别人要他做", (word(REPLY_MAIL),), "周五前"
        ),
        BehaviorContent("今晚约了老张打球", "今晚和老张打球", "他自己要做", (), "今晚"),
    )
    assert len(chat.requests) == 1


def test_nothing_pressing_is_an_empty_record_not_a_missing_one() -> None:
    noted, _chat = note([answer()])
    assert noted == ()


def test_the_request_shows_the_turn_header_the_turn_and_the_whole_vocabulary_but_nothing_else() -> None:
    _noted, chat = note([answer()])
    (request,) = chat.requests
    text = "\n".join(message.content or "" for message in request.messages)
    assert "【这一轮】2026-07-26 17:58\n他说：" in text
    assert "s-k" not in text  # 词按序号给，不给编号
    assert f"{REPLY_MAIL} 回邮件" in text and f"{WRITE_QUOTE} 写报价" in text and f"{WRITE_PLAN} 写方案" in text
    assert "【还开着的提醒】" not in text
    assert request.response_format.name == "behavior_session_contents"
    assert request.max_output_tokens == SessionLaneConfig().contents_max_output_tokens
    assert CONTENTS_PROMPT_VERSION != SESSION_PROMPT_VERSION


# ── 某一条不合：重问一次，还不合的只丢那一条 ──────────────────────────────────────


GOOD = item("今晚约了老张打球", "今晚和老张打球", "他自己要做", [], "今晚")


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(item("好的，我记下了", "记下了", "别人要他做"), id="quote-only-in-the-assistant-reply"),
        pytest.param(item("客户的报价发过来了", "回报价", "别人要他做", [], "周五前"), id="deadline-not-in-its-quote"),
        pytest.param(item("客户的报价发过来了", "回报价", "别人要他做", [99999]), id="word-not-in-the-vocabulary"),
        pytest.param(item("客户的报价发过来了", "回报价", "别人要他做", [0]), id="word-number-zero"),
        pytest.param(item("客户要的那份合同", "签合同", "别人要他做"), id="quote-he-never-said"),
        pytest.param(item("   ", "回报价", "别人要他做"), id="blank-quote"),
        pytest.param(item("客户的报价发过来了", "  ", "别人要他做"), id="blank-text"),
    ],
)
def test_an_item_that_does_not_hold_is_asked_once_more_then_dropped_alone(bad: dict[str, object]) -> None:
    noted, chat = note([answer(bad, GOOD), answer(bad, GOOD)])
    assert noted == (BehaviorContent("今晚约了老张打球", "今晚和老张打球", "他自己要做", (), "今晚"),)
    assert len(chat.requests) == 2  # 只重问一次
    repair = chat.requests[1].messages[-1].content or ""
    assert "1" in repair  # 点出哪一条


def test_an_item_fixed_on_the_second_ask_is_kept() -> None:
    bad = item("好的，我记下了", "记下了", "别人要他做")
    fixed = item("客户的报价发过来了，周五前得回一下", "回复客户的报价", "别人要他做", [], "周五前")
    noted, _chat = note([answer(bad, GOOD), answer(fixed, GOOD)])
    assert noted is not None and [entry.quote for entry in noted] == [
        "客户的报价发过来了，周五前得回一下",
        "今晚约了老张打球",
    ]


def test_if_the_second_ask_fails_as_a_whole_the_first_answer_keeps_its_good_items() -> None:
    bad = item("好的，我记下了", "记下了", "别人要他做")
    noted, _chat = note([answer(bad, GOOD), Raw("不是 JSON"), Raw("还不是 JSON")])
    assert noted == (BehaviorContent("今晚约了老张打球", "今晚和老张打球", "他自己要做", (), "今晚"),)


def test_a_quote_from_a_tool_output_or_the_assistant_mid_turn_does_not_count() -> None:
    turn = turn_of(
        "帮我看看邮箱",
        reply="看完了。",
        extra=(
            SessionMessage(1, at(1), TC, '{"q": "inbox"}', tool_name="mail", tool_call_id="c1"),
            SessionMessage(2, at(2), TR, "老板：明天上午交季度报告", tool_name="mail", tool_call_id="c1", failed=True),
            SessionMessage(3, at(3), C, "你还有一封要回的信"),
        ),
    )
    noted, _chat = note(
        [answer(item("明天上午交季度报告", "交报告", "别人要他做"), item("你还有一封要回的信", "回信", "别人要他做"))]
        * 2,
        turn,
    )
    assert noted == ()


def test_what_he_says_while_the_assistant_works_counts_as_his_words() -> None:
    turn = turn_of(
        "再把方案写一版",
        reply="方案写完了。",
        extra=(
            SessionMessage(1, at(1), C, "要几节？"),
            SessionMessage(2, at(2), P, "三节就够，对了周三之前要给王总看", mid_turn=True),
        ),
    )
    noted, _chat = note(
        [answer(item("周三之前要给王总看", "把方案给王总看", "别人要他做", [WRITE_PLAN], "周三之前"))], turn
    )
    assert noted == (
        BehaviorContent("周三之前要给王总看", "把方案给王总看", "别人要他做", (word(WRITE_PLAN),), "周三之前"),
    )


def test_a_quote_differing_only_in_whitespace_is_found() -> None:
    turn = turn_of("客户的报价发过来了，\n周五前   得回一下")
    noted, _chat = note(
        [answer(item("客户的报价发过来了， 周五前 得回一下", "回报价", "别人要他做", [], "周五前 得回"))], turn
    )
    assert noted is not None and noted[0].quote == "客户的报价发过来了， 周五前 得回一下"
    assert noted[0].deadline == "周五前 得回"


# ── 上限（第 2 段表第 9 条）───────────────────────────────────────────────────


def test_a_quote_of_exactly_the_cap_is_kept_and_one_over_is_dropped() -> None:
    cap = SessionLaneConfig().max_quote_chars
    said = "甲" * (cap + 1)
    turn = turn_of(said)
    kept, _chat = note([answer(item("甲" * cap, "做甲", "他自己要做"))], turn)
    assert kept is not None and len(kept) == 1
    over, _chat = note([answer(item("甲" * (cap + 1), "做甲", "他自己要做"))] * 2, turn)
    assert over == ()


def test_a_deadline_of_exactly_the_cap_is_kept_and_one_over_is_dropped() -> None:
    cap = SessionLaneConfig().max_deadline_chars
    said = "乙" * (cap + 1) + "之前交"
    turn = turn_of(said)
    kept, _chat = note([answer(item(said, "交东西", "别人要他做", [], "乙" * cap))], turn)
    assert kept is not None and kept[0].deadline == "乙" * cap
    over, _chat = note([answer(item(said, "交东西", "别人要他做", [], "乙" * (cap + 1)))] * 2, turn)
    assert over == ()


def test_three_words_are_kept_and_a_fourth_is_cut_and_repeats_are_removed() -> None:
    three, _chat = note(
        [answer(item("客户的报价发过来了", "回报价", "别人要他做", [REPLY_MAIL, WRITE_QUOTE, WRITE_PLAN]))]
    )
    assert three is not None and three[0].words == (word(REPLY_MAIL), word(WRITE_QUOTE), word(WRITE_PLAN))
    four, _chat = note(
        [
            answer(
                item("客户的报价发过来了", "回报价", "别人要他做", [REPLY_MAIL, REPLY_MAIL, WRITE_QUOTE, WRITE_PLAN, 1])
            )
        ]
    )
    assert four is not None and four[0].words == (word(REPLY_MAIL), word(WRITE_QUOTE), word(WRITE_PLAN))


def test_four_items_keep_the_first_three_without_counting_as_wrong() -> None:
    items = [item("客户的报价发过来了", f"第{n}件", "别人要他做") for n in range(1, 5)]
    noted, chat = note([answer(*items)])
    assert noted is not None and [entry.text for entry in noted] == ["第1件", "第2件", "第3件"]
    assert len(chat.requests) == 1


def test_a_long_sentence_is_cut_at_a_pause_not_rejected() -> None:
    cap = SessionLaneConfig().max_content_chars
    noted, _chat = note([answer(item("客户的报价发过来了", "回" * (cap + 30), "别人要他做"))])
    assert noted is not None and len(noted[0].text) <= cap and noted[0].text.endswith("…")


def test_secrets_are_wiped_again_before_they_are_kept() -> None:
    turn = turn_of("把 token=abcdefghijklmnop1234 发给运维，今天下班前")
    noted, _chat = note(
        [
            answer(
                item("发给运维，今天下班前", "把 token=abcdefghijklmnop1234 发给运维", "别人要他做", [], "今天下班前")
            )
        ],
        turn,
    )
    assert noted is not None and "abcdefghijklmnop1234" not in noted[0].text


def test_the_caps_come_from_the_config() -> None:
    config = SessionLaneConfig(max_contents=1, max_content_words=1)
    noted, _chat = note(
        [answer(item("客户的报价发过来了", "回报价", "别人要他做", [REPLY_MAIL, WRITE_QUOTE]), GOOD)], config=config
    )
    assert noted is not None and len(noted) == 1 and noted[0].words == (word(REPLY_MAIL),)


# ── 整份不合格：带错重问，用尽就没记成 ────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(answer(item("客户的报价发过来了", "回报价", "老板要他做")), id="raised-by-not-one-of-two"),
        pytest.param({"contents": [], "extra": 1}, id="extra-top-key"),
        pytest.param({"items": []}, id="wrong-top-key"),
        pytest.param(
            {"contents": [{"quote": "客户的报价发过来了", "text": "回", "raised_by": "别人要他做", "words": []}]},
            id="missing-cell",
        ),
        pytest.param({"contents": [{**item("客户的报价发过来了", "回", "别人要他做"), "why": "x"}]}, id="extra-cell"),
        pytest.param(answer(item("客户的报价发过来了", "回", "别人要他做", ["46"])), id="word-not-an-integer"),
        pytest.param(answer(item("客户的报价发过来了", "回", "别人要他做", [True])), id="word-a-boolean"),
        pytest.param({"contents": "没有"}, id="contents-not-an-array"),
        pytest.param(Raw("不是 JSON"), id="not-json"),
        pytest.param(Truncated(), id="truncated"),
    ],
)
def test_a_whole_answer_out_of_shape_is_asked_again_and_then_not_noted(bad: object) -> None:
    noted, chat = note([bad, bad])
    assert noted is None
    assert len(chat.requests) == 2


def test_a_whole_answer_out_of_shape_fixed_on_the_retry_is_noted() -> None:
    noted, _chat = note([answer(item("今晚约了老张打球", "打球", "老板要他做")), answer(GOOD)])
    assert noted is not None and len(noted) == 1


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(ModelAuthenticationError("down"), id="unavailable"),
        pytest.param(ModelContentSafetyError("blocked"), id="refused"),
        pytest.param(ModelInvalidRequestError("bad request"), id="deterministic"),
    ],
)
def test_a_model_that_cannot_answer_leaves_the_turn_not_noted(failure: BaseException) -> None:
    noted, _chat = note([failure, failure, failure, failure])
    assert noted is None


def test_a_model_failure_on_the_second_ask_keeps_the_good_items_of_the_first() -> None:
    bad = item("好的，我记下了", "记下了", "别人要他做")
    noted, _chat = note([answer(bad, GOOD), ModelContentSafetyError("blocked")])
    assert noted == (BehaviorContent("今晚约了老张打球", "今晚和老张打球", "他自己要做", (), "今晚"),)


def test_the_assistants_question_inside_his_answer_is_not_his_words() -> None:
    """他作答的那一行写成"（回答助手的提问）问题 → 答案"：箭头前面是助手问的话，不算他说的；没有箭头分不开的整行不算。"""

    from habitus.behavior.fusion.lanes.session.material import ANSWER_PREFIX

    turn = turn_of(
        "帮我看看今天还有什么事",
        reply="好的。",
        extra=(
            SessionMessage(
                1,
                at(1),
                P,
                f"{ANSWER_PREFIX}这个月的水电费还没交，要不要提醒你？ → 要，后天下班前交",
                mid_turn=True,
            ),
            SessionMessage(2, at(2), P, f"{ANSWER_PREFIX}User has answered: 要不要今天交报告=要", mid_turn=True),
        ),
    )
    noted, _chat = note(
        [
            answer(
                item("这个月的水电费还没交", "交水电费", "他自己要做"),
                item("要不要今天交报告", "交报告", "别人要他做"),
                item("要，后天下班前交", "后天下班前交水电费", "他自己要做", [], "后天下班前"),
            )
        ]
        * 2,
        turn,
    )
    assert noted == (BehaviorContent("要，后天下班前交", "后天下班前交水电费", "他自己要做", (), "后天下班前"),)
