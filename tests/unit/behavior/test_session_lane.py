"""会话 lane 的融合：拆轮、取材料、抹密钥、输出校验、一轮一条判断。

依据是方案第五、六节与裁定 31–37；每条用例对应其中一条规则，用例名写的就是那条规则。
"""

from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime
from pathlib import Path

import pytest

from habitus.behavior.fusion.errors import BehaviorFusionError
from habitus.behavior.fusion.lanes.session import (
    SESSION_PROMPT_VERSION,
    SESSION_PROTOCOL,
    SessionLaneConfig,
    SessionMessage,
    SessionTurn,
    TurnDisposition,
    assemble_description,
    redact,
    render_turn,
    session_json_schema,
    session_observer,
    split_turns,
)
from habitus.behavior.fusion.lanes.session.material import ANSWER_PREFIX, WAKE_LABEL
from habitus.behavior.fusion.lanes.session.model import decode_turn, encode_turn
from habitus.behavior.fusion.lanes.session.redaction import REDACTED
from tests.unit.behavior.session_fixtures import (
    START,
    ZONE,
    Stores,
    at,
    call,
    description,
    lane,
    prompt,
    reply,
    result,
)

CONVERSATION = "codex-rollout-0bc9ee2f"


def one_turn(*messages: SessionMessage) -> SessionTurn:
    (turn,) = split_turns(CONVERSATION, messages)
    return turn


# ── 拆轮 ─────────────────────────────────────────────────────────────────────────────


def test_a_turn_runs_from_one_instruction_to_just_before_the_next() -> None:
    turns = split_turns(
        CONVERSATION,
        (
            prompt(0, "读取层应该写在哪里？"),
            reply(1, "建议放在 editor 下。", minutes=1),
            prompt(2, "那写吧", minutes=4),
            call(3, "apply_patch", "{}", call_id="c1", minutes=5),
            reply(4, "写好了。", minutes=9),
        ),
    )
    assert [(turn.start_sequence, turn.end_sequence) for turn in turns] == [(0, 1), (2, 4)]
    assert [turn.key for turn in turns] == [f"{CONVERSATION}#0-1", f"{CONVERSATION}#2-4"]
    # 开始是人开口的时刻，结束是助手做完的时刻。
    assert (turns[1].instructed_at, turns[1].completed_at) == (at(4), at(9))


def test_three_instructions_in_the_same_second_are_a_replay_not_speech() -> None:
    replayed = tuple(prompt(index, f"重放的第 {index} 句") for index in range(3))
    assert split_turns(CONVERSATION, (*replayed, reply(3, "……"))) == ()


def test_wake_notices_in_the_same_second_do_not_make_his_one_sentence_a_replay() -> None:
    """后台任务的通知常和他开口落在同一秒；重放只数人说的话，他真说的那一句照样开轮。"""

    (turn,) = split_turns(
        CONVERSATION,
        (
            prompt(0, "<task-notification>a done</task-notification>", mid_turn=True),
            prompt(1, "<task-notification>b done</task-notification>", mid_turn=True),
            prompt(2, "把词表的归类逻辑讲一下"),
            reply(3, "归类分三步……"),
        ),
    )
    assert turn.instruction == "把词表的归类逻辑讲一下"


def test_messages_before_the_first_instruction_belong_to_no_turn() -> None:
    turns = split_turns(
        CONVERSATION, (reply(0, "上一轮剩下的答复"), prompt(1, "下一步是什么？"), reply(2, "先做读取层。"))
    )
    assert [(turn.start_sequence, turn.end_sequence) for turn in turns] == [(1, 2)]


def test_a_turn_without_any_reply_or_call_is_unanswered() -> None:
    interrupted, answered = split_turns(
        CONVERSATION,
        (prompt(0, "配置统一：集中管理"), prompt(1, "配置统一：集中管理", minutes=1), reply(2, "好。", minutes=2)),
    )
    assert not interrupted.answered
    assert answered.answered
    # 只有调用、没有文字答复，也算助手动了手。
    assert one_turn(prompt(0, "继续"), call(1, "bash", "ls", call_id="c1")).answered


# ── 取材料 ───────────────────────────────────────────────────────────────────────────


def test_material_keeps_everything_but_tool_result_bodies() -> None:
    text = render_turn(
        one_turn(
            prompt(0, "查一下 CI 为什么失败"),
            reply(1, "我先看远端的运行记录。", minutes=0.2),
            call(2, "bash", "gh run view 123", call_id="c1"),
            result(3, "这里是一大段成功的输出正文", call_id="c1"),
            call(4, "bash", "ruff check .", call_id="c2"),
            result(5, "E501 line too long", call_id="c2", failed=True),
            reply(6, "是 ci.yml 里的路径没跟着改名。", minutes=2),
        )
    )
    assert "他说：查一下 CI 为什么失败" in text
    assert "我先看远端的运行记录。" in text  # 中途的答复留着：流程就在这里
    assert "bash gh run view 123" in text
    assert "这里是一大段成功的输出正文" not in text  # 成功的结果正文不给模型
    assert "bash ruff check . → 失败：E501 line too long" in text  # 失败的留报错开头
    assert "助手最后说：是 ci.yml 里的路径没跟着改名。" in text


def test_identical_consecutive_tool_calls_fold_into_one_line() -> None:
    calls = [call(index, "bash", "pytest -q", call_id=f"c{index}") for index in range(1, 4)]
    text = render_turn(one_turn(prompt(0, "跑测试"), *calls, reply(4, "都过了。")))
    assert text.count("bash pytest -q") == 1
    assert "（连续 3 次）" in text


def test_an_oversized_turn_is_trimmed_tools_first_and_the_instruction_last() -> None:
    config = SessionLaneConfig(max_turn_chars=900, max_instruction_chars=400, kept_tool_lines=4)
    calls = [call(index, "bash", f"step-{index} " + "x" * 80, call_id=f"c{index}") for index in range(1, 41)]
    text = render_turn(
        one_turn(prompt(0, "把这四十步都跑完"), *calls, reply(41, "全部完成。" + "y" * 50)),
        config=config,
    )
    assert len(text) <= config.max_turn_chars
    assert "他说：把这四十步都跑完" in text
    assert "（中间省略 36 次调用）" in text
    assert "step-1 " in text and "step-40 " in text


def test_too_many_interim_replies_keep_only_the_head_and_tail_ones() -> None:
    config = SessionLaneConfig(max_turn_chars=900, max_instruction_chars=400, kept_reply_lines=4)
    interim = [reply(index, f"第{index}段进展：" + "z" * 60) for index in range(1, 41)]
    text = render_turn(one_turn(prompt(0, "一口气做完"), *interim, reply(41, "全部完成。")), config=config)
    assert len(text) <= config.max_turn_chars
    assert "（中间省略 36 条）" in text
    assert "第1段进展" in text and "第40段进展" in text
    assert "第20段进展" not in text
    assert "助手最后说：全部完成。" in text


def test_answering_the_assistants_question_stays_in_the_turn() -> None:
    """一轮 = 宿主的一轮：助手问、他答、助手接着做完，是同一件事的一轮；作答翻成一句人说的话留在这一轮里（用户 2026-10-22）。"""

    (turn,) = split_turns(
        CONVERSATION,
        (
            prompt(0, "把配置集中起来", minutes=0),
            reply(1, "有两种放法。", minutes=1),
            call(2, "AskUserQuestion", '{"questions": [{"question": "放哪？"}]}', call_id="q1", minutes=2),
            result(
                3,
                'Your questions have been answered: "放哪？"="独立模块"',
                call_id="q1",
                name="AskUserQuestion",
                minutes=9,
            ),
            reply(4, "按独立模块改完了。", minutes=12),
        ),
        question_tools=("AskUserQuestion", "request_user_input"),
    )
    assert (turn.start_sequence, turn.end_sequence) == (0, 4)
    assert turn.instruction == "把配置集中起来"
    assert (turn.instructed_at, turn.completed_at) == (at(0), at(12))
    material = render_turn(turn)
    assert f'助手干活时他又说（按先后）：\n  - {ANSWER_PREFIX}Your questions have been answered: "放哪？"="独立模块"' in material
    assert "助手最后说：按独立模块改完了。" in material


def test_an_answer_at_the_head_of_a_batch_cut_mid_turn_belongs_to_the_earlier_turn() -> None:
    """一批从一轮中间切起、开头就是他对提问的作答：这一轮的开头在更早一批里，作答和同位置的其余残留一样不在这一批开轮
    （记忆主链也只从人说的话开轮，裁定 69）。"""

    turns = split_turns(
        CONVERSATION,
        (
            call(0, "AskUserQuestion", '{"questions": [{"question": "放哪？"}]}', call_id="q1"),
            result(1, '"放哪？"="独立模块"', call_id="q1", name="AskUserQuestion", minutes=2),
            reply(2, "按独立模块改完了。", minutes=3),
            prompt(3, "下一步呢", minutes=4),
            reply(4, "写测试。", minutes=5),
        ),
        question_tools=("AskUserQuestion",),
    )
    assert [(turn.start_sequence, turn.end_sequence) for turn in turns] == [(3, 4)]


def test_what_he_says_while_the_assistant_works_stays_in_that_turn() -> None:
    """他 10-12 一场 Desktop 会话的形状：一轮里作答、补一句、叫停（适配器按宿主的轮次标 mid_turn），都是这一件事；
    同样的话若不是插在中间（上一轮已经答完）就自己开一轮。"""

    reply_message = (
        "<send_user_message_question_reply>\n"
        '[{"questionItemId":"[\\"request_user_input_async\\",\\"call_1\\",0]","question":"走哪条路？","answer":"云助手"}]\n'
        "</send_user_message_question_reply>\n"
    )
    turns = split_turns(
        CONVERSATION,
        (
            prompt(0, "看一下能不能写个脚本连我的云电脑", minutes=0),
            reply(1, "我先检查客户端。", minutes=1),
            call(2, "request_user_input_async", '{"questions": [{"title": "走哪条路？"}]}', call_id="call_1", minutes=2),
            result(3, '{"accepted":true}', call_id="call_1", name="request_user_input_async", minutes=2.1),
            prompt(4, reply_message, minutes=4, mid_turn=True, answers=(("call_1", "走哪条路？", "云助手"),)),
            call(5, "js", "{}", call_id="c2", minutes=5),
            prompt(6, "你可以先看一下我是账号", minutes=6, mid_turn=True),
            prompt(7, "还是暂停吧", minutes=8, mid_turn=True),
            reply(8, "已暂停。", minutes=9),
            prompt(9, "是不是脚本上传了就可以了？", minutes=20),
            reply(10, "上传脚本还不够。", minutes=21),
        ),
        question_tools=("AskUserQuestion", "request_user_input"),
    )
    assert [(turn.start_sequence, turn.end_sequence) for turn in turns] == [(0, 8), (9, 10)]
    material = render_turn(turns[0])
    assert (
        "助手干活时他又说（按先后）：\n"
        f"  - {ANSWER_PREFIX}走哪条路？ → 云助手\n"
        "  - 你可以先看一下我是账号\n"
        "  - 还是暂停吧"
    ) in material
    assert "他说：看一下能不能写个脚本连我的云电脑" in material

    # Desktop 的作答在上一轮答完之后才到（他回来点了选项，宿主为它开了新的一轮）：自己开一轮
    asked, answered = split_turns(
        CONVERSATION,
        (
            prompt(0, "帮我看这个报错", minutes=0),
            call(1, "request_user_input_async", '{"questions": [{"title": "走哪条路？"}]}', call_id="call_1", minutes=1),
            result(2, '{"accepted":true}', call_id="call_1", name="request_user_input_async", minutes=1.1),
            reply(3, "报错是依赖版本不对。", minutes=3),
            prompt(4, reply_message, minutes=6, answers=(("call_1", "走哪条路？", "云助手"),)),
            reply(5, "好。", minutes=7),
        ),
        question_tools=("AskUserQuestion", "request_user_input"),
    )
    assert (asked.start_sequence, asked.end_sequence) == (0, 3)  # "收到了"不是作答
    assert answered.instruction == f"{ANSWER_PREFIX}走哪条路？ → 云助手"
    assert answered.instructed_at == at(6) and answered.completed_at == at(7)
    # 组合根没认出作答（形状不对）：照旧当一句人说的话
    (turn,) = split_turns(
        CONVERSATION,
        (
            prompt(0, "<send_user_message_question_reply>\nnot json\n</send_user_message_question_reply>"),
            reply(1, "嗯"),
        ),
    )
    assert turn.instruction.startswith("<send_user_message_question_reply>")


def test_a_rejected_or_invalid_question_is_not_an_answer() -> None:
    (turn,) = split_turns(
        CONVERSATION,
        (
            prompt(0, "把配置集中起来"),
            call(1, "AskUserQuestion", "{bad", call_id="q1"),
            result(2, "InputValidationError", call_id="q1", name="AskUserQuestion", failed=True),
            call(3, "AskUserQuestion", "{}", call_id="q2"),
            result(4, "The user doesn't want to proceed", call_id="q2", name="AskUserQuestion", failed=True),
            reply(5, "那你想先澄清哪一点？"),
        ),
    )
    assert turn.end_sequence == 5


def test_other_tool_results_never_open_a_turn() -> None:
    (turn,) = split_turns(
        CONVERSATION,
        (prompt(0, "跑测试"), call(1, "bash", "pytest", call_id="c1"), result(2, "ok", call_id="c1", name="bash")),
    )
    assert turn.end_sequence == 2
    # 提问工具的作答也不开轮：它在宿主的这一轮里
    (asked,) = split_turns(
        CONVERSATION,
        (prompt(0, "跑"), call(1, "Ask", "{}", call_id="c"), result(2, "选 1", call_id="c", name="Ask")),
        question_tools=("Ask",),
    )
    assert asked.end_sequence == 2 and f"{ANSWER_PREFIX}选 1" in render_turn(asked)


def test_work_done_after_being_woken_is_its_own_turn() -> None:
    turns = split_turns(
        CONVERSATION,
        (
            prompt(0, "跑全量回归", minutes=0),
            call(1, "bash", "pytest &", call_id="c1", minutes=1),
            reply(2, "已在后台跑，等结果。", minutes=2),
            prompt(3, "<task-notification>done</task-notification>", minutes=300),
            call(4, "bash", "cat result", call_id="c2", minutes=301),
            reply(5, "回归全过。", minutes=302),
            prompt(6, "<task-notification>another</task-notification>", minutes=350),
            prompt(7, "那提交吧", minutes=400),
            reply(8, "已提交。", minutes=401),
        ),
    )
    assert [(turn.start_sequence, turn.end_sequence) for turn in turns] == [(0, 2), (3, 5), (6, 6), (7, 8)]
    assert turns[0].completed_at == at(2)  # 上一轮到助手停下为止
    woken = turns[1]
    assert (woken.instructed_at, woken.completed_at) == (at(300), at(302))
    assert woken.instruction.startswith(WAKE_LABEL) and woken.answered
    assert not turns[2].answered  # 被叫醒之后什么也没做：不出记录


def test_a_source_that_starts_with_a_wake_up_still_yields_its_turn() -> None:
    (turn,) = split_turns(
        CONVERSATION, (prompt(0, "<task-notification>done</task-notification>"), reply(1, "回归全过。"))
    )
    assert turn.instruction.startswith(WAKE_LABEL)


def test_a_notification_while_the_assistant_is_still_working_does_not_end_the_turn() -> None:
    (turn,) = split_turns(
        CONVERSATION,
        (
            prompt(0, "跑全量回归"),
            call(1, "bash", "pytest", call_id="c1"),
            prompt(2, "<task-notification>done</task-notification>"),
            reply(3, "回归全过。"),
        ),
    )
    assert turn.end_sequence == 3


def test_secrets_never_reach_the_model() -> None:
    text = render_turn(
        one_turn(prompt(0, "现在改用 deepseek apikey： sk-bff31c8581df478187656abcd"), reply(1, "已切换。"))
    )
    assert "sk-bff31c8581df478187656abcd" not in text
    assert REDACTED in text


def test_a_secret_is_redacted_before_the_text_around_it_is_cut_short() -> None:
    """先截再抹的话，被截掉后半截的密钥不再是密钥的形状，开头几位会漏给模型。"""

    secret = "sk-bff31c8581df478187656abcd"
    config = SessionLaneConfig(tool_argument_chars=30, tool_error_chars=30)
    text = render_turn(
        one_turn(
            prompt(0, "调一下接口"),
            call(1, "bash", f"curl -H 'x-api-key: {secret}' https://example.invalid", call_id="c1"),
            result(2, f"401 invalid key {secret} rejected", call_id="c1", failed=True),
            reply(3, "密钥不对。"),
        ),
        config=config,
    )
    assert "sk-bff" not in text
    (woken,) = split_turns(
        CONVERSATION,
        (prompt(0, "<task-notification>" + "进度 " * 95 + secret + "</task-notification>"), reply(1, "看到了。")),
    )
    assert "sk-bff" not in woken.instruction


# ── 抹密钥 ───────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "secret",
    [
        "sk-ant-api03-abcdefghijklmnopqrstuvwx",
        "ark-71e28876-20e7-4a4b-9f3c-0123456789ab",
        "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
        "AKIAIOSFODNN7EXAMPLE",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N",
        "Bearer abcdefghijklmnopqrstuvwxyz012345",
    ],
)
def test_recognisable_secret_shapes_are_redacted(secret: str) -> None:
    assert redact(f"用这个 {secret} 调接口") == f"用这个 {REDACTED} 调接口"


def test_assignment_shaped_secrets_keep_the_name_and_lose_the_value() -> None:
    assert redact("password=correct-horse-battery-staple") == f"password={REDACTED}"
    assert redact("普通的一句话，没有密钥") == "普通的一句话，没有密钥"


@pytest.mark.parametrize(
    ("text", "cleaned"),
    [
        # 密钥紧跟在中文后面
        ("密钥是sk-bff31c8581df478187656abcd。", f"密钥是{REDACTED}。"),
        # 名字是更长的变量名的结尾
        ("ARK_API_KEY=0f8fad5b-d9cb-469f-a165-70867728950e", f"ARK_API_KEY={REDACTED}"),
        # JSON，以及再转义一层的 JSON
        ('{"api_key":"0f8fad5b-d9cb-469f-a165-70867728950e"}', f'{{"api_key":"{REDACTED}"}}'),
        ('{\\"api_key\\": \\"0f8fad5b-d9cb-469f\\"}', f'{{\\"api_key\\": \\"{REDACTED}\\"}}'),
        ("apikey：0f8fad5b-d9cb-469f-a165-70867728950e", f"apikey：{REDACTED}"),
    ],
)
def test_secrets_are_recognised_wherever_they_sit(text: str, cleaned: str) -> None:
    assert redact(text) == cleaned


@pytest.mark.parametrize(
    "text",
    [
        "token: /Users/a/.config/tool/token.json",  # 放密钥的地方，不是密钥
        "password=~/.secrets/password.txt",
        "max_tokens: 123456789012345",
        "tokenizer: sentencepiece_model_v2",
        "task-abcdefghijklmnopqrstu",
    ],
)
def test_text_that_only_looks_like_a_secret_is_left_alone(text: str) -> None:
    assert redact(text) == text


# ── 输出校验 ─────────────────────────────────────────────────────────────────────────


def test_the_output_shape_has_no_decision_about_other_turns() -> None:
    schema = session_json_schema()
    assert set(schema["properties"]) == {"name", "summary", "goal", "steps"}  # 融合只描述，不判归属
    assert schema["additionalProperties"] is False


def test_a_description_is_capped_and_redacted_before_it_is_stored() -> None:
    config = SessionLaneConfig(max_steps=3, max_summary_chars=40, max_step_chars=10)
    described = assemble_description(
        description(
            summary="他把密钥 sk-bff31c8581df478187656abcd 交给助手；" + "后面还有很长的一段" * 20,
            goal=None,
            steps=["第一步" * 10, "  ", "第二步", "第三步", "第四步"],
        ),
        config=config,
    )
    assert "sk-bff31c8581df478187656abcd" not in described.summary
    assert len(described.summary) <= 40
    assert described.goal is None
    assert described.steps == ("第一步第一步第一步…", "第二步", "第三步")  # 空步骤丢掉，最多 3 条，每条封顶


def test_text_over_its_cap_is_cut_at_a_pause_and_marked() -> None:
    config = SessionLaneConfig(max_summary_chars=30)
    described = assemble_description(
        description(summary="他要求把配置拆成两层，助手照做并跑通了检查；随后又补了三处遗漏的引用并重新验证。"),
        config=config,
    )
    assert described.summary == "他要求把配置拆成两层，助手照做并跑通了检查…"  # 截在停顿上，不从词中间切


def test_path_symbols_in_a_name_are_replaced_not_sent_back_to_the_model() -> None:
    described = assemble_description(description(name="对比 A/B 两种方案: 先看 habitus\\runtime"))
    assert described.name == "对比 A B 两种方案 先看 habitus runtime"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ([], "output must be an object"),
        (description(name="  "), "name is required"),
        (description(name=".."), "name is not usable"),
        (description(summary=""), "summary must be a non-empty sentence"),
        (description(goal=""), "goal must be text or null"),
        (description(steps="不是数组"), "steps must be an array of text"),
    ],
)
def test_malformed_descriptions_are_rejected_so_the_model_is_asked_again(body: object, message: str) -> None:
    with pytest.raises(BehaviorFusionError, match=message):
        assemble_description(body)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("summary", "他让助手给全家👨\u200d👩\u200d👧订周末的票。"),
        ("summary", "查\u200b快递"),
        ("summary", "跑测试，输出 \x1b[31mFAILED\x1b[0m"),
        ("goal", "订\u200d票"),
        ("steps", ["查\u200b快递"]),
    ],
)
def test_text_the_tree_could_not_hold_is_rejected_at_the_fusion_entry(field: str, value: object) -> None:
    """E3：融合入口与行为树 schema 同一条文本规则——零宽字符、ANSI 控制符这里就拒（模型重答），不放行之后在树上永远
    落不了。"""

    from habitus.behavior.schema.fields import text
    from habitus.behavior.schema.model import BehaviorSchemaError

    with pytest.raises(BehaviorFusionError, match="control or zero-width"):
        assemble_description(description(**{field: value}))
    with pytest.raises(BehaviorSchemaError):
        text(value[0] if isinstance(value, list) else value, field)


# ── 一轮一条判断 ─────────────────────────────────────────────────────────────────────


def test_one_turn_becomes_one_judgement_spanning_instruction_to_completion(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    turn = one_turn(prompt(0, "查看我本地 m2bos 有多少行代码？"), reply(1, "8,792 行。", minutes=117))

    (outcome,) = asyncio.run(session.consume((turn,)))

    assert outcome.disposition is TurnDisposition.RECORDED
    assert provider.calls == 1
    (judgement,) = stores.judgements.list()
    assert judgement["judgement_id"] == outcome.judgement_id
    assert judgement["behavior"] == "统计本地项目代码行数"
    assert "relations" not in judgement  # 不判续、不合并：一轮一条，互不相认，判断里没有关系这一项
    assert judgement["prompt_version"] == SESSION_PROMPT_VERSION
    # 开始是人开口的时刻，最后所见是助手做完的时刻，都带本地偏移。
    assert datetime.fromisoformat(judgement["started_at"]) == START.astimezone(ZONE)
    assert datetime.fromisoformat(judgement["last_observed_at"]) == at(117).astimezone(ZONE)
    assert judgement["started_at"].endswith("+08:00")


def test_a_turn_keeps_the_host_spelling_but_its_identity_is_case_folded(tmp_path: Path) -> None:
    """W1 第 4 项 A1：轮记录保留宿主原文会话号；轮的身份、观察者、交付号按归一身份（与会话目录同一口径）。"""

    messages = (prompt(0, "统计一下代码行数"), reply(1, "一共 1200 行"))
    (upper,) = split_turns("Codex-Rollout-ABC", messages)
    (lower,) = split_turns("codex-rollout-abc", messages)
    assert upper.conversation_id == "Codex-Rollout-ABC"
    assert decode_turn(encode_turn(upper)).conversation_id == "Codex-Rollout-ABC"
    assert upper.key == lower.key == "codex-rollout-abc#0-1"

    stores = Stores(tmp_path)
    session, _provider = lane(stores, [description()])
    asyncio.run(session.consume((upper,)))

    (envelope,) = stores.observations.list()
    assert envelope.observer_id == session_observer("codex-rollout-abc")
    assert envelope.delivery_id == hashlib.sha256(b"codex-rollout-abc#0-1").hexdigest()
    assert all(item.evidence_refs == ("codex-rollout-abc#0-1",) for item in envelope.batch.observations)


def test_the_evidence_holds_times_and_a_reference_but_no_conversation_content(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, _provider = lane(stores, [description()])
    turn = one_turn(prompt(0, "这句话不该出现在凭据里"), reply(1, "这句答复也不该出现"))

    asyncio.run(session.consume((turn,)))

    (envelope,) = stores.observations.list()
    assert envelope.protocol == SESSION_PROTOCOL
    assert envelope.observer_id == session_observer(CONVERSATION)  # 会话身份带在凭据的来源上
    opened, closed = sorted(envelope.batch.observations, key=lambda item: item.occurred_at)
    assert (opened.occurred_at, closed.occurred_at) == (turn.instructed_at, turn.completed_at)
    for observation in (opened, closed):
        assert observation.evidence_refs == (turn.key,)  # 指向会话源：哪个会话、第几条到第几条
        assert "这句话不该出现在凭据里" not in observation.semantics
        assert "这句答复也不该出现" not in observation.semantics


def test_an_unanswered_turn_produces_no_record_and_no_model_call(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    interrupted, resent = split_turns(
        CONVERSATION,
        (prompt(0, "配置统一：集中管理"), prompt(1, "配置统一：集中管理", minutes=1), reply(2, "好。", minutes=117)),
    )

    outcomes = asyncio.run(session.consume((interrupted, resent)))

    # 被打断后原样重发：只有得到答复的那一次出记录，不另设"重发去重"。
    assert [item.disposition for item in outcomes] == [TurnDisposition.UNANSWERED, TurnDisposition.RECORDED]
    assert provider.calls == 1
    assert len(stores.judgements.list()) == 1


def test_redoing_a_turn_does_not_write_it_twice(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description(), description(name="重做时模型换了个说法")])
    turn = one_turn(prompt(0, "继续"), reply(1, "拆完了。"))

    first = asyncio.run(session.consume((turn,)))
    again = asyncio.run(session.consume((turn,)))

    assert first[0].disposition is TurnDisposition.RECORDED
    assert again[0].disposition is TurnDisposition.ALREADY_RECORDED
    assert provider.calls == 1  # 写过的轮连模型都不再问
    assert len(stores.judgements.list()) == 1


def test_an_answer_of_the_wrong_shape_is_set_aside_as_an_error_for_the_generation(tmp_path: Path) -> None:
    """裁定 94 错误分类：模型答了但格式不合（结构化校验用尽）——白天放一边：这一轮当场落「错误」、进夜里待处理的堆（原因
    ``INVALID``，夜里前置处理再试一次），不抛给会话源反复重做。"""

    from habitus.behavior.retry import RetryCause

    stores = Stores(tmp_path)
    bad = description(name="..")
    session, provider = lane(stores, [bad, bad, description()])
    turn = one_turn(prompt(0, "继续"), reply(1, "拆完了。"))

    (outcome,) = asyncio.run(session.consume((turn,)))
    assert outcome.disposition is TurnDisposition.ERROR
    (stored,) = stores.judgements.list()
    assert stored["behavior"] is None and stored["status_basis"] == "error"
    (item,) = stores.backlog.snapshot().items
    assert item.cause is RetryCause.INVALID and item.cause.retried
    assert provider.calls == 2


def test_the_model_sees_this_turn_only_and_never_the_person_s_secrets(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description(), description()])
    first = one_turn(prompt(0, "用 token=abcdefghijklmnop1234 登录"), reply(1, "登录成功。"))
    (second,) = split_turns(CONVERSATION, (prompt(2, "继续", minutes=5), reply(3, "做完了。", minutes=6)))

    asyncio.run(session.consume((first, second)))

    assert "abcdefghijklmnop1234" not in provider.prompts[0]
    assert "【这一轮】2026-07-26 17:58" in provider.prompts[0]  # 时刻按本地时间给
    assert "登录" not in provider.prompts[1]  # 不带别的轮：没有清单，没有上文


# ── 写到一半崩了，重做时接着写完 ─────────────────────────────────────────────────────


@pytest.mark.parametrize("crash_at", ["receipts.put", "coverage.record"])
def test_a_turn_interrupted_after_its_judgement_is_finished_not_judged_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash_at: str
) -> None:
    """判断落了盘、回执还没落就崩了：重做时再问模型，措辞一变就是第二条判断。认回原来那条，补上回执。"""

    stores = Stores(tmp_path)
    session, provider = lane(stores, [description("第一次的说法"), description("第二次的说法")])
    turn = one_turn(prompt(0, "继续"), reply(1, "拆完了。"))
    store, method = crash_at.split(".")

    def crash(*_: object, **__: object) -> None:
        raise RuntimeError("进程崩溃")

    with monkeypatch.context() as patched:
        patched.setattr(getattr(stores, store), method, crash)
        with pytest.raises(RuntimeError):
            asyncio.run(session.consume((turn,)))

    stores.now = at(200)  # 重做发生在另一个时刻
    (outcome,) = asyncio.run(session.consume((turn,)))

    assert outcome.disposition is TurnDisposition.ALREADY_RECORDED
    assert [item["behavior"] for item in stores.judgements.list()] == ["第一次的说法"]
    assert outcome.judgement_id == stores.judgements.list()[0]["judgement_id"]
    assert provider.calls == 1  # 没有重问模型
    assert session.recorder.is_recorded(turn)
    assert len(stores.receipts.list()) == 1


def test_a_turn_interrupted_before_a_prompt_upgrade_is_finished_under_the_version_it_was_written_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """判断落了、回执没落就崩了，重启前升级了提示词：仍按凭据认出那条判断，照它落盘时的版本补上回执，不再写第二条。"""

    from habitus.behavior.fusion.lanes.session import recorder as recorder_module

    stores = Stores(tmp_path)
    session, provider = lane(stores, [description("升级前的说法"), description("升级后的说法")])
    turn = one_turn(prompt(0, "继续"), reply(1, "拆完了。"))

    def crash(*_: object, **__: object) -> None:
        raise RuntimeError("进程崩溃")

    with monkeypatch.context() as patched:
        patched.setattr(stores.receipts, "put", crash)
        with pytest.raises(RuntimeError):
            asyncio.run(session.consume((turn,)))
    written_with = recorder_module.SESSION_FUSION_VERSION
    monkeypatch.setattr(recorder_module, "SESSION_FUSION_VERSION", f"{written_with}+upgraded")
    monkeypatch.setattr(recorder_module, "SESSION_PROMPT_VERSION", f"{SESSION_PROMPT_VERSION}+upgraded")

    (outcome,) = asyncio.run(session.consume((turn,)))

    assert outcome.disposition is TurnDisposition.ALREADY_RECORDED
    (judgement,) = stores.judgements.list()
    assert judgement["behavior"] == "升级前的说法"
    assert judgement["fusion_version"] == written_with
    (receipt,) = stores.receipts.list()
    assert receipt.prompt_version == SESSION_PROMPT_VERSION
    assert provider.calls == 1
    assert session.recorder.is_recorded(turn)


def test_a_turn_resumed_under_another_identity_is_refused_not_written_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S02（段 4 E19 探针，防御检查）：接着写完时算出的身份与落盘那条对不上（例如认出那条之后主体名改了）——抛错，
    不静默写出第二条判断。"""

    from habitus.behavior.fusion.lanes.session import SessionTurnRecorder

    stores = Stores(tmp_path)
    session, _provider = lane(stores, [description("第一次的说法")])
    turn = one_turn(prompt(0, "继续"), reply(1, "拆完了。"))

    def crash(*_: object, **__: object) -> None:
        raise RuntimeError("进程崩溃")

    with monkeypatch.context() as patched:
        patched.setattr(stores.receipts, "put", crash)
        with pytest.raises(RuntimeError):
            asyncio.run(session.consume((turn,)))
    renamed = SessionTurnRecorder(
        observations=stores.observations,
        judgements=stores.judgements,
        receipts=stores.receipts,
        coverage=stores.coverage,
        primary_subject="改过名的主体",
        zone=ZONE,
        clock=lambda: stores.now,
    )
    interrupted = session.recorder.interrupted(turn)  # 改名之前认出的那一条
    assert interrupted is not None
    for envelope in stores.observations.list():  # 凭据随主体名变：旧的那份不在了，新的才落得下
        stores.observations.discard(envelope.source_id)

    with pytest.raises(BehaviorFusionError, match="could not be resumed under its identity"):
        renamed.resume(turn, interrupted)


def test_a_turn_interrupted_before_its_judgement_is_simply_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = Stores(tmp_path)
    session, _ = lane(stores, [description("第一次的说法"), description("第二次的说法")])
    turn = one_turn(prompt(0, "继续"), reply(1, "拆完了。"))

    def crash(*_: object, **__: object) -> None:
        raise RuntimeError("进程崩溃")

    with monkeypatch.context() as patched:
        patched.setattr(stores.judgements, "put_payload", crash)
        with pytest.raises(RuntimeError):
            asyncio.run(session.consume((turn,)))

    (outcome,) = asyncio.run(session.consume((turn,)))
    assert outcome.disposition is TurnDisposition.RECORDED
    assert [item["behavior"] for item in stores.judgements.list()] == ["第二次的说法"]


def test_coverage_is_read_once_for_a_batch_of_turns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """覆盖记录每轮读一遍的话，读的量随已有记录数涨，一份长会话越做越慢。"""

    stores = Stores(tmp_path)
    session, _ = lane(stores, [description(f"第 {index} 件事") for index in range(4)])
    turns = split_turns(
        CONVERSATION,
        tuple(
            message
            for index in range(4)
            for message in (
                prompt(2 * index, f"第 {index} 句", minutes=index),
                reply(2 * index + 1, "好。", minutes=index + 0.5),
            )
        ),
    )
    reads = 0
    original = stores.coverage.covered_observation_ids

    def counted() -> frozenset[str]:
        nonlocal reads
        reads += 1
        return original()

    monkeypatch.setattr(stores.coverage, "covered_observation_ids", counted)
    checks: list[int] = []
    asyncio.run(session.consume(turns, before_each=lambda: checks.append(1)))
    assert reads == 1
    assert len(checks) == 4  # 每一轮之前都问一次调用方还该不该接着做


# ── 还开着的提醒（裁定 61 第 5 条、62 第 2 条） ─────────────────────────────────


class _Reminders:
    """接口的一个假实现：给定几条开着的提醒，记下写回来的回应。"""

    def __init__(self, pending: tuple) -> None:  # type: ignore[type-arg]
        self.pending = pending
        self.asked: list[datetime] = []
        self.responses: list[tuple[str, str, str, datetime]] = []

    def open(self, at: datetime) -> tuple:  # type: ignore[type-arg]
        self.asked.append(at)
        return self.pending

    def respond(self, turn: str, response, *, at: datetime) -> None:  # type: ignore[no-untyped-def]
        self.responses.append((turn, response.reminder_id, response.polarity, at))

    def answered(self, calls: frozenset[str], at: datetime) -> frozenset[str]:
        return frozenset()


def _pending() -> tuple:  # type: ignore[type-arg]
    from habitus.behavior.fusion.lanes.session import PendingReminder

    return (
        PendingReminder("hotel", at(-30), "订完机票往常你会订酒店，这次要吗？", at(180)),
        PendingReminder("card", at(-20), "该还信用卡了", at(600)),
    )


def test_open_reminders_go_into_the_material_and_the_answer_names_which_one_he_answered() -> None:
    from habitus.behavior.fusion.lanes.session import PendingReminder, assemble_description, session_json_schema
    from habitus.behavior.fusion.lanes.session.material import render_reminders

    text = render_reminders(_pending(), zone=ZONE)
    assert "【还开着的提醒】" in text and "1. " in text and "2. " in text and "订完机票" in text
    assert render_reminders((), zone=ZONE) == ""
    secret = PendingReminder("x", at(0), "token=sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 要吗", at(10))
    assert "sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456" not in render_reminders((secret,), zone=ZONE)
    # 没带提醒：输出里不要 responses；带了：必须有，编号只认带进去的、一条最多一项、方向只认正 / 中 / 负
    assert "responses" not in session_json_schema()["required"]
    schema = session_json_schema(reminder_numbers=(1, 2))
    assert "responses" in schema["required"]
    assert schema["properties"]["responses"]["items"]["properties"]["reminder"]["enum"] == [1, 2]
    described = assemble_description(
        {**description(), "responses": [{"reminder": 2, "polarity": "负"}]}, reminder_numbers=(1, 2)
    )
    assert described.responses == ((2, "负"),)
    # 「已做」（他说这一次已经做过了，裁定 91 第 3 条②）是第四个方向：形状与校验都收
    from habitus.behavior.fusion.lanes.session import SESSION_SYSTEM_PROMPT

    assert schema["properties"]["responses"]["items"]["properties"]["polarity"]["enum"] == ["正", "中", "负", "已做"]
    done = assemble_description(
        {**description(), "responses": [{"reminder": 1, "polarity": "已做"}]}, reminder_numbers=(1, 2)
    )
    assert done.responses == ((1, "已做"),)
    # 提示词 v7：说已经做过了的落「已做」，不再落「正」
    assert "已做：他说这一次已经做过了" in SESSION_SYSTEM_PROMPT
    assert "说已经做了的照他说的算" not in SESSION_SYSTEM_PROMPT
    assert assemble_description(description(), reminder_numbers=(1, 2)).responses == ()
    for bad in (
        [{"reminder": 3, "polarity": "正"}],
        [{"reminder": 1, "polarity": "也许"}],
        [{"reminder": 1, "polarity": "正"}, {"reminder": 1, "polarity": "负"}],
        "正",
    ):
        with pytest.raises(BehaviorFusionError):
            assemble_description({**description(), "responses": bad}, reminder_numbers=(1, 2))
    with pytest.raises(BehaviorFusionError):
        assemble_description({**description(), "responses": [{"reminder": 1, "polarity": "正"}]})  # 没带提醒：不认


def test_a_turn_is_judged_once_against_the_open_reminders_and_the_response_is_written_after_the_record(
    tmp_path: Path,
) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [{**description(), "responses": [{"reminder": 1, "polarity": "中"}]}])
    reminders = _Reminders(_pending())
    session.attach_reminders(reminders)
    turn = one_turn(prompt(0, "酒店晚点再订，先把代码行数统计一下"), reply(1, "8,792 行。", minutes=5))

    (outcome,) = asyncio.run(session.consume((turn,)))

    assert outcome.disposition is TurnDisposition.RECORDED and provider.calls == 1
    # 问的是他在这一轮里最后一次开口时开着的提醒（一轮 = 宿主的一轮，提醒可能就在这一轮里问出口、他也在这一轮里作答；
    # 不按这一轮结束：最晚时限可能落在一轮中间，他是在时限前回的）
    assert reminders.asked == [turn.last_said_at]
    assert "【还开着的提醒】" in provider.prompts[-1] and "订完机票" in provider.prompts[-1]
    assert reminders.responses == [(turn.key, "hotel", "中", turn.last_said_at)]
    # 重放：这一轮已经记录过，不再问模型、不再写回应（一轮只判一次）
    (again,) = asyncio.run(session.consume((turn,)))
    assert again.disposition is TurnDisposition.ALREADY_RECORDED and provider.calls == 1
    assert len(reminders.responses) == 1


def test_without_the_feedback_port_the_model_is_asked_nothing_about_reminders(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    turn = one_turn(prompt(0, "统计一下代码行数"), reply(1, "8,792 行。", minutes=5))
    (outcome,) = asyncio.run(session.consume((turn,)))
    assert outcome.disposition is TurnDisposition.RECORDED
    assert "【还开着的提醒】" not in provider.prompts[-1]


def test_the_prompt_and_the_output_shape_agree_on_when_responses_exists() -> None:
    """没带提醒时输出形状不收 responses 字段（additionalProperties: false），系统提示词说的必须是同一件事；
    模型照提示词答出来的两种输出都要过真实的形状校验。"""

    from habitus.behavior.fusion.lanes.session import SESSION_SYSTEM_PROMPT, session_json_schema
    from habitus.model_client.schema_validation import JSONSchemaValidationError, validate_json_schema

    assert "不要有 responses 这个字段" in SESSION_SYSTEM_PROMPT and "responses 填 []" not in SESSION_SYSTEM_PROMPT
    validate_json_schema(description(), session_json_schema())
    with pytest.raises(JSONSchemaValidationError):
        validate_json_schema({**description(), "responses": []}, session_json_schema())
    validate_json_schema({**description(), "responses": []}, session_json_schema(reminder_numbers=(1,)))
    validate_json_schema(
        {**description(), "responses": [{"reminder": 1, "polarity": "中"}]}, session_json_schema(reminder_numbers=(1,))
    )


def test_the_response_is_written_only_after_the_turn_is_recorded(tmp_path: Path) -> None:
    """回应落账本在记录落定之后：记录失败这一轮会重来，回应先写了就会在重来时再判一次。"""

    stores = Stores(tmp_path)
    session, _provider = lane(stores, [{**description(), "responses": [{"reminder": 1, "polarity": "正"}]}])
    recorded_when_responding: list[int] = []

    class Ordered(_Reminders):
        def respond(self, turn: str, response, *, at: datetime) -> None:  # type: ignore[no-untyped-def]
            recorded_when_responding.append(len(list(stores.judgements.list())))
            super().respond(turn, response, at=at)

    reminders = Ordered(_pending())
    session.attach_reminders(reminders)
    turn = one_turn(prompt(0, "好，订一下酒店；先统计代码行数"), reply(1, "8,792 行。", minutes=5))
    (outcome,) = asyncio.run(session.consume((turn,)))
    assert outcome.disposition is TurnDisposition.RECORDED
    assert recorded_when_responding == [1] and len(reminders.responses) == 1


def test_he_last_spoke_when_his_last_words_in_the_round_were_said() -> None:
    (turn,) = split_turns(
        CONVERSATION,
        (
            prompt(0, "帮我改个配置", minutes=0),
            reply(1, "我先看一下。", minutes=1),
            prompt(2, "顺便把日志级别也调低", minutes=4, mid_turn=True),
            reply(3, "都改好了。", minutes=20),
        ),
    )
    assert (turn.instructed_at, turn.last_said_at, turn.completed_at) == (at(0), at(4), at(20))


def test_a_notice_that_arrives_inside_the_hosts_turn_does_not_wake_a_new_round() -> None:
    """宿主说通知插在这一轮中间（助手中途说过话也一样）：助手还在这一轮里，不算叫醒、不另开一轮。"""

    (turn,) = split_turns(
        CONVERSATION,
        (
            prompt(0, "跑全量测试，派个子代理看日志", minutes=0),
            reply(1, "已派出子代理。", minutes=1),
            prompt(2, "<subagent_notification>done</subagent_notification>", minutes=5, mid_turn=True),
            reply(3, "测试全过。", minutes=6),
        ),
    )
    assert (turn.start_sequence, turn.end_sequence) == (0, 3)


def test_a_batch_cut_inside_a_turn_leaves_his_leftover_words_to_no_round() -> None:
    """一批从一轮中间切起：开头那一截（含他插的话）属于更早一批里的那一轮，不拿来另开一轮（不出碎片）。"""

    turns = split_turns(
        CONVERSATION,
        (
            call(0, "js", "{}", call_id="c1", minutes=0),
            result(1, "ok", call_id="c1", name="js", minutes=0.5),
            prompt(2, "还是暂停吧", minutes=1, mid_turn=True),
            reply(3, "已暂停。", minutes=2),
            prompt(4, "下一个问题", minutes=10),
            reply(5, "好的。", minutes=11),
        ),
    )
    assert [turn.instruction for turn in turns] == ["下一个问题"]


# ── P1 (A1 + A2) + BUG-29：安全边界脱敏、工具行保真、6 阶单调有界收缩 ────────────


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"prefix\nsk-bff31c8581df478187656abcd", rf"prefix\n{REDACTED}"),
        (r"prefix\tsk-bff31c8581df478187656abcd", rf"prefix\t{REDACTED}"),
        (r"prefix\bsk-bff31c8581df478187656abcd", rf"prefix\b{REDACTED}"),
        (r"prefix\fsk-bff31c8581df478187656abcd", rf"prefix\f{REDACTED}"),
        (r"prefix\u662fsk-bff31c8581df478187656abcd", rf"prefix\u662f{REDACTED}"),
        ("task-abcdefghijklmnopqrstu", "task-abcdefghijklmnopqrstu"),
    ],
)
def test_safe_start_redacts_escaped_secret_prefixes_without_false_positives(raw: str, expected: str) -> None:
    assert redact(raw) == expected


def test_pem_full_unclosed_and_orphan_tail_redact_without_swallowing_adjacent_json_keys() -> None:
    body = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7"
    full = f'{{"pem":"-----BEGIN PRIVATE KEY-----\\n{body}\\n-----END PRIVATE KEY-----","file_path":"/repo/a.py"}}'
    unclosed = f'{{"pem":"-----BEGIN RSA PRIVATE KEY-----\\n{body}","file_path":"/repo/b.py"}}'
    orphan = f"{body}\n-----END RSA PRIVATE KEY-----\nnext_line=ok"

    for sample, kept in ((full, '"/repo/a.py"'), (unclosed, '"/repo/b.py"'), (orphan, "next_line=ok")):
        cleaned = redact(sample)
        assert body not in cleaned and "PRIVATE KEY" not in cleaned
        assert REDACTED in cleaned and kept in cleaned


def test_tool_arguments_ast_redaction_tier1_reordering_and_metadata_suffix_exemption() -> None:
    import json

    deep: dict[str, object] = {"leaf_secret": "sk-bff31c8581df478187656abcd"}
    for depth in range(10):
        deep = {f"lvl_{depth}": deep}
    payload = json.dumps(
        {
            "content": "填充内容" * 120,
            "file_path": "/repo/src/auth.py",
            "api_key": "raw-secret-value-998877",
            "token_path": "/etc/ssl/token.pem",
            "client_id": "client-12345",
            "auth": {"access_token": "nested-secret-value-556677"},
            "note": "中文原样保留",
            "deep": deep,
        },
        ensure_ascii=False,
    )
    rendered = render_turn(
        one_turn(
            prompt(0, "改一下认证文件"),
            call(1, "Write", payload, call_id="c1"),
            reply(2, "已修改。"),
        ),
        config=SessionLaneConfig(tool_argument_chars=260),
    )
    assert '"/repo/src/auth.py"' in rendered  # Tier-1 键前置，避开大 content 截断
    assert '"/etc/ssl/token.pem"' in rendered  # _path 元数据后缀豁免
    assert '"client-12345"' in rendered  # _id 元数据后缀豁免
    assert "中文原样保留" in rendered  # ensure_ascii=False
    assert "raw-secret-value-998877" not in rendered
    assert "nested-secret-value-556677" not in rendered
    assert "sk-bff31c8581df478187656abcd" not in rendered

    wide = render_turn(
        one_turn(prompt(0, "改一下认证文件"), call(1, "Write", payload, call_id="c1"), reply(2, "已修改。")),
        config=SessionLaneConfig(tool_argument_chars=800),
    )
    assert wide.index('"file_path"') < wide.index('"content"')


def test_tool_dedup_uses_pre_truncation_canonical_signature() -> None:
    import json

    shared_prefix = "A" * 240
    arg_a = json.dumps({"file_path": "/repo/a.py", "content": shared_prefix + "_TAIL_A"})
    arg_b = json.dumps({"file_path": "/repo/a.py", "content": shared_prefix + "_TAIL_B"})
    arg_same_1 = json.dumps({"b": 2, "a": 1})
    arg_same_2 = json.dumps({"a": 1, "b": 2})

    rendered = render_turn(
        one_turn(
            prompt(0, "连续写文件"),
            call(1, "Write", arg_a, call_id="c1"),
            call(2, "Write", arg_b, call_id="c2"),
            call(3, "Read", arg_same_1, call_id="c3"),
            call(4, "Read", arg_same_2, call_id="c4"),
            reply(5, "好了。"),
        ),
        config=SessionLaneConfig(tool_argument_chars=120),
    )
    assert rendered.count("  - Write ") == 2  # 截前签名不同，绝不假合并
    assert rendered.count("  - Read ") == 1 and "（连续 2 次）" in rendered  # 真重复照常折叠


def test_malformed_json_tool_arguments_redact_multiline_orphan_pem_before_line_collapse() -> None:
    pem_body = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7"
    malformed = f'{{"broken": "{pem_body}\n-----END PRIVATE KEY-----'
    rendered = render_turn(
        one_turn(prompt(0, "检查坏 JSON 工具参数"), call(1, "bash", malformed, call_id="c1"), reply(2, "完成。"))
    )
    assert pem_body not in rendered
    assert "END PRIVATE KEY" not in rendered
    assert REDACTED in rendered


def test_tool_error_strips_trailing_closers_and_preserves_tail_root_cause() -> None:
    long_error = '{"status":"error","trace":"' + ("frame " * 80) + '","cause":"sqlite3.OperationalError: database is locked"}\n]\n}'
    rendered = render_turn(
        one_turn(
            prompt(0, "跑迁移"),
            call(1, "bash", "python migrate.py", call_id="c1"),
            result(2, long_error, call_id="c1", failed=True),
            reply(3, "锁库了。"),
        ),
        config=SessionLaneConfig(tool_error_chars=140),
    )
    error_line = next(line for line in rendered.splitlines() if "→ 失败：" in line)
    assert "sqlite3.OperationalError: database is locked" in error_line
    assert not error_line.endswith("}]}")


def test_oversized_turn_6_stage_shrink_converges_monotonically_without_cross_section_hollowing() -> None:
    """P1 (A2)：12 失败工具 + 30 条插话 + 20 条中途答复 + 极小行（Stage 5b 单调性）严格收敛且零跨节挖空。"""

    msgs: list[SessionMessage] = [prompt(0, "重构认证与存储双链路，确保回滚安全：" + "需求详情 " * 300)]
    seq = 1
    for idx in range(30):
        msgs.append(prompt(seq, f"插话第{idx + 1}条：补充约束 " + "细则" * 40, mid_turn=True))
        seq += 1
    for idx in range(20):
        body = "a" if idx in (5, 10) else f"中途答复第{idx + 1}段：" + "进展说明 " * 35
        msgs.append(reply(seq, body))
        seq += 1
    for idx in range(12):
        cid = f"c{idx}"
        msgs.append(call(seq, "bash", f"step-{idx} " + "arg" * 60, call_id=cid))
        seq += 1
        msgs.append(result(seq, f"error-{idx}: " + "trace " * 40 + f"RootCause{idx}", call_id=cid, failed=True))
        seq += 1
    msgs.append(reply(seq, "最终结论：已定位所有失败并完成收口。" + "汇总 " * 200))
    turn = one_turn(*msgs)

    for limit, instr_limit in ((8_000, 4_000), (900, 400)):
        rendered = render_turn(turn, config=SessionLaneConfig(max_turn_chars=limit, max_instruction_chars=instr_limit))
        assert len(rendered) <= limit
        for header in ("他说：", "助手干活时他又说（按先后）：", "助手中途说：", "助手调用：", "助手最后说："):
            assert header in rendered


# ── BUG-07：REPLAY_BURST 精准过滤，不误删同秒真话与无逐条时间戳批次 ───────────


def test_same_second_mid_turn_followups_and_same_timestamp_batches_are_not_deleted_as_replay() -> None:
    # 1) 同一秒内 3+ 条 mid_turn=True 补话绝不当重放删掉
    (with_followups,) = split_turns(
        CONVERSATION,
        (
            prompt(0, "帮我重构登录模块"),
            call(1, "Read", '{"path":"auth.py"}', call_id="c1"),
            prompt(2, "顺便把超时改短", mid_turn=True),
            prompt(3, "错误码也统一一下", mid_turn=True),
            prompt(4, "最后补单测", mid_turn=True),
            reply(5, "都改好了。"),
        ),
    )
    assert (with_followups.start_sequence, with_followups.end_sequence) == (0, 5)
    assert "最后补单测" in render_turn(with_followups)

    # 2) 无逐条时间戳的通用 OpenAI/Anthropic >=3 轮批次（共享同一秒）全部保留
    generic_batch = (
        prompt(0, "第一问"),
        reply(1, "第一答"),
        prompt(2, "第二问"),
        reply(3, "第二答"),
        prompt(4, "第三问"),
        reply(5, "第三答"),
        prompt(6, "第四问"),
        reply(7, "第四答"),
    )
    generic_turns = split_turns(CONVERSATION, generic_batch)
    assert [turn.instruction for turn in generic_turns] == ["第一问", "第二问", "第三问", "第四问"]

    # 3) 真实轮与同秒 3 条连续重放突发相邻：真实轮必须正确 close() 保留，突发及其后尾回复被丢弃且不粘到真实轮
    mixed_same_second = (
        prompt(0, "真实第一问"),
        reply(1, "真实第一答"),
        prompt(2, "重放 1"),
        prompt(3, "重放 2"),
        prompt(4, "重放 3"),
        reply(5, "重放尾回复"),
        prompt(6, "真实第二问", minutes=1),
        reply(7, "真实第二答", minutes=1),
    )
    kept = split_turns(CONVERSATION, mixed_same_second)
    assert [(turn.start_sequence, turn.end_sequence, turn.instruction) for turn in kept] == [
        (0, 1, "真实第一问"),
        (6, 7, "真实第二问"),
    ]


def test_camelcase_and_acronym_sensitive_keys_redacted_and_metadata_exempted() -> None:
    """P1 (A1) 复审回归：camelCase / 缩写敏感键必须脱敏，camelCase 元数据后缀必须豁免。"""

    import json

    from habitus.behavior.fusion.lanes.session.redaction import redact_tool_arguments, redact_tool_error

    payload = json.dumps(
        {
            "dbPassword": "MyS3cret!@#",
            "authHeader": "Basic dXNlcjpwYXNz",
            "sessionCookie": "sid=abcdef123456",
            "refreshToken": "1//0gabc!xyz",
            "authToken": "tok_8chr",
            "APIKey": "raw_api_value_99",
            "JWTToken": "plain_jwt_99",
            "auth": {"tokenPath": "configs/tokens.json", "keyId": "prod-key-2026"},
        },
        ensure_ascii=False,
    )
    for fn in (redact_tool_arguments, redact_tool_error):
        cleaned = fn(payload)
        for leaked in (
            "MyS3cret!@#",
            "Basic dXNlcjpwYXNz",
            "sid=abcdef123456",
            "1//0gabc!xyz",
            "tok_8chr",
            "raw_api_value_99",
            "plain_jwt_99",
        ):
            assert leaked not in cleaned
        assert "configs/tokens.json" in cleaned
        assert "prod-key-2026" in cleaned
