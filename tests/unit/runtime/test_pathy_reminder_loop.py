"""Phase 2A + 2B 路径 Y 提醒闭环与同轮采纳拆分（裁定 69 修订 + 裁定 133）专项测试。"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from habitus.behavior.fusion.lanes.session import (
    SessionLane,
    SessionLaneConfig,
    SessionTurn,
    TurnDescription,
    TurnDisposition,
)
from habitus.behavior.fusion.lanes.session.material import render_turn, without_answered
from habitus.behavior.fusion.lanes.session.reminders import ACCEPTED_ANSWERED_LABEL
from habitus.conversation.behavior_session import (
    BehaviorSessionOutput,
    BehaviorSessionOutputStore,
    BehaviorSessionTurnRecord,
)
from habitus.conversation.source import ConversationSourceEnvelope, conversation_source_request_digest
from habitus.foundation.integrity import canonical_digest
from habitus.pre.conversation import (
    ConversationBatch,
    ConversationMessage,
    ConversationMessageRole,
    ConversationToolResultContentMode,
    ConversationToolResultStatus,
)
from habitus.runtime.foresight_outlet import OPTIONS, OpenRequest, ReminderOutlet
from habitus.runtime.foresight_outlet_store import OutletStore
from habitus.runtime.foresight_said import SaidLog
from habitus.runtime.session_lane import (
    BehaviorSessionConsumer,
    build_session_reminders,
    session_salvager,
    session_turns,
)
from habitus.scene.weights.gate import settle_gate_day
from habitus.scene.weights.gate_facts import gate_facts_of_day
from habitus.scene.weights.gate_model import GateRules, Result, starting_table
from habitus.scene.weights.model import Answer, Moment, Segment, WeightTable, WordEntry
from tests.unit.behavior.session_fixtures import FixedPicker, Stores

CST = timezone(timedelta(hours=8))
DAY = date(2026, 12, 26)
DEADLINE = datetime(2026, 12, 27, 0, 0, tzinfo=CST)


def at(clock: str) -> datetime:
    parts = list(map(int, clock.split(":")))
    hour, minute = parts[0], parts[1]
    second = parts[2] if len(parts) > 2 else 0
    return datetime(DAY.year, DAY.month, DAY.day, hour, minute, second, tzinfo=CST)


def _outlet(tmp_path: Path, now: datetime) -> tuple[ReminderOutlet, SaidLog]:
    store = OutletStore(tmp_path / "foresight" / "session" / "outlet")
    said = SaidLog(tmp_path / "foresight" / "session", lane="session")
    outlet = ReminderOutlet(
        {"session": store},
        lease=timedelta(minutes=30),
        claim_limit=3,
        said={"session": said},
        clock=lambda: now,
    )
    return outlet, said


def _envelope(protocol: str, conversation_id: str, messages: list[ConversationMessage]) -> ConversationSourceEnvelope:
    batch = ConversationBatch(conversation_id=conversation_id, messages=tuple(messages))
    return ConversationSourceEnvelope.create(
        conversation_id=conversation_id,
        started_on=DAY,
        protocol=protocol,
        batch=batch,
        after_turn=False,
        omit_tool_call_ids=frozenset(),
        delivery_id=canonical_digest({"c": conversation_id, "s": batch.start_sequence, "e": batch.end_sequence}),
        request_digest=conversation_source_request_digest(
            conversation_id=conversation_id,
            started_on=DAY,
            protocol=protocol,
            batch=batch,
            after_turn=False,
            omit_tool_call_ids=frozenset(),
        ),
        recorded_at=messages[-1].occurred_at,
    )


def _msg(
    seq: int,
    clock: str,
    role: ConversationMessageRole,
    content: object,
    *,
    tool_name: str | None = None,
    tool_call_id: str | None = None,
    tool_status: ConversationToolResultStatus | None = None,
) -> ConversationMessage:
    return ConversationMessage(
        message_id=f"m{seq}",
        sequence=seq,
        role=role,
        occurred_at=at(clock),
        content=content,
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        tool_status=tool_status,
        content_mode=(
            ConversationToolResultContentMode.INLINE if role is ConversationMessageRole.TOOL_RESULT else None
        ),
    )


def _pi_ask_call(seq: int, clock: str, call_id: str, questions: list[dict[str, Any]]) -> ConversationMessage:
    return _msg(
        seq,
        clock,
        ConversationMessageRole.TOOL_CALL,
        json.dumps({"questions": questions}, ensure_ascii=False),
        tool_name="ask_user",
        tool_call_id=call_id,
    )


def _pi_ask_result(seq: int, clock: str, call_id: str, text: str) -> ConversationMessage:
    return _msg(
        seq,
        clock,
        ConversationMessageRole.TOOL_RESULT,
        text,
        tool_name="ask_user",
        tool_call_id=call_id,
        tool_status=ConversationToolResultStatus.COMPLETED,
    )


def _req(request_id: str, word: str, text: str, formed: str) -> OpenRequest:
    return OpenRequest(request_id, word, text, DEADLINE, at(formed), 1, DAY, "session")


def _fixed_opts() -> list[dict[str, str]]:
    return [{"label": opt} for opt in OPTIONS]


def test_phase2a_partial_esc_not_shown_and_dismissed_and_pi_id_strictness(tmp_path: Path) -> None:
    outlet, said = _outlet(tmp_path, at("09:05"))
    r1 = _req("session.20261226.s-01.r1", "s-01", "该写周报了", "08:50")
    r2 = _req("session.20261226.s-02.r1", "s-02", "该跑单测了", "08:51")
    r3 = _req("session.20261226.s-03.r1", "s-03", "该做发版检查了", "08:52")
    outlet.publish("session", [r1, r2, r3], now=at("08:55"))
    claimed = outlet.claim("pi", "pi-s1", at("08:58"), 3)
    assert [c.request_id for c in claimed] == [r1.request_id, r2.request_id, r3.request_id]

    # 1) Pi 显式带错误 id 时即使题文一字不差也拒绝回退题文匹配
    bad_id_env = _envelope(
        "pi",
        "pi-s1",
        [
            _msg(0, "08:59", ConversationMessageRole.PROMPT, "测试"),
            _pi_ask_call(
                1, "08:59:10", "c-bad", [{"id": "wrong-id", "question": "该写周报了", "options": _fixed_opts()}]
            ),
            _pi_ask_result(2, "08:59:20", "c-bad", '"该写周报了"="现在就做"'),
        ],
    )
    assert outlet.observe_envelope(bad_id_env) == 0
    assert said.read(DAY).lines == ()

    # 2) Pi 路径 Y 自然问句按 request_id 精确归因；使用结构化 JSON (pi_ask_user_v1) 标出 answered/dismissed/not_shown
    pi_partial_json = json.dumps(
        {
            "format": "pi_ask_user_v1",
            "rows": [
                {
                    "index": 0,
                    "id": r1.request_id,
                    "question": "顺手起草本周周报？",
                    "status": "answered",
                    "answer": "现在就做",
                    "custom": False,
                },
                {
                    "index": 1,
                    "id": r2.request_id,
                    "question": "要不要跑下本仓单测？",
                    "status": "dismissed",
                    "answer": None,
                    "custom": False,
                },
                {
                    "index": 2,
                    "id": r3.request_id,
                    "question": "要顺带做发版检查吗？",
                    "status": "not_shown",
                    "answer": None,
                    "custom": False,
                },
            ],
        },
        ensure_ascii=False,
    )
    partial_env = _envelope(
        "pi",
        "pi-s1",
        [
            _msg(3, "09:00", ConversationMessageRole.PROMPT, "刚改完接口"),
            _pi_ask_call(
                4,
                "09:01",
                "c-partial",
                [
                    {"id": r1.request_id, "question": "顺手起草本周周报？", "options": _fixed_opts()},
                    {"id": r2.request_id, "question": "要不要跑下本仓单测？", "options": _fixed_opts()},
                    {"id": r3.request_id, "question": "要顺带做发版检查吗？", "options": _fixed_opts()},
                ],
            ),
            _pi_ask_result(5, "09:02", "c-partial", pi_partial_json),
        ],
    )
    assert outlet.observe_envelope(partial_env) == 3  # r1/r2 asked+responded, r3 binding cleared
    said_ids = {line.request_id for line in said.read(DAY).lines}
    assert said_ids == {r1.request_id, r2.request_id}  # r3 not_shown 绝不写 SaidLine!

    # r1 有「正」回应（accepted_questions 含 asked_at），r2 仅展示无回应，r3 未展示可再次被问到并记回应
    assert outlet.accepted_questions(frozenset({"c-partial"}), at("09:02"), conversation_id="pi-s1") == frozenset(
        {("c-partial", 0, "顺手起草本周周报？", r1.request_id, at("09:01"))}
    )
    assert outlet.answered_questions(frozenset({"c-partial"}), at("09:02"), conversation_id="pi-s1") == frozenset(
        {("c-partial", 0, "顺手起草本周周报？", r1.request_id)}
    )

    followup_r3 = _envelope(
        "pi",
        "pi-s1",
        [
            _msg(6, "09:03", ConversationMessageRole.PROMPT, "继续"),
            _pi_ask_call(
                7, "09:03:10", "c-r3", [{"id": r3.request_id, "question": "要做发版检查吗？", "options": _fixed_opts()}]
            ),
            _pi_ask_result(8, "09:03:20", "c-r3", '"要做发版检查吗？"="这次不用"'),
        ],
    )
    assert outlet.observe_envelope(followup_r3) == 1
    assert {line.request_id for line in said.read(DAY).lines} == {r1.request_id, r2.request_id, r3.request_id}

    # 3) Codex 合成 id="q1" 仍保留题文兜底匹配（兼容不破）
    r_codex = _req("session.20261226.s-04.r1", "s-04", "该写总结了", "08:50")
    outlet.publish("session", [r_codex], now=at("08:55"))
    outlet.claim("codex", "codex-s1", at("08:58"), 1)
    codex_env = _envelope(
        "codex_rollout",
        "codex-s1",
        [
            _msg(0, "09:00", ConversationMessageRole.PROMPT, "继续"),
            _msg(
                1,
                "09:01",
                ConversationMessageRole.TOOL_CALL,
                json.dumps(
                    {"questions": [{"id": "q1", "question": "该写总结了", "options": _fixed_opts()}]},
                    ensure_ascii=False,
                ),
                tool_name="request_user_input",
                tool_call_id="c-codex",
            ),
            _msg(
                2,
                "09:02",
                ConversationMessageRole.TOOL_RESULT,
                json.dumps({"answers": {"q1": {"answers": ["知道了"]}}}, ensure_ascii=False),
                tool_name="request_user_input",
                tool_call_id="c-codex",
                tool_status=ConversationToolResultStatus.COMPLETED,
            ),
        ],
    )
    assert outlet.observe_envelope(codex_env) == 1
    assert r_codex.request_id in {line.request_id for line in said.read(DAY).lines}


def test_phase2b_same_turn_accepted_reminder_splits_and_yields_gate_right(tmp_path: Path) -> None:
    outlet, said = _outlet(tmp_path, at("09:10"))
    r1 = _req("session.20261226.s-01.r1", "s-01", "该写周报了", "08:55")
    outlet.publish("session", [r1], now=at("08:56"))
    outlet.claim("pi", "pi-s2", at("08:58"), 1)

    env = _envelope(
        "pi",
        "pi-s2",
        [
            _msg(0, "09:00", ConversationMessageRole.PROMPT, "帮我修登录报错"),
            _msg(
                1, "09:01", ConversationMessageRole.TOOL_CALL, '{"file":"auth.py"}', tool_name="edit", tool_call_id="e1"
            ),
            _msg(
                2,
                "09:01:30",
                ConversationMessageRole.TOOL_RESULT,
                "patched",
                tool_name="edit",
                tool_call_id="e1",
                tool_status=ConversationToolResultStatus.COMPLETED,
            ),
            _pi_ask_call(
                3,
                "09:02",
                "q1",
                [{"id": r1.request_id, "question": "登录报错已修，顺手把本周周报起草了吗？", "options": _fixed_opts()}],
            ),
            _pi_ask_result(4, "09:03", "q1", '"登录报错已修，顺手把本周周报起草了吗？"="现在就做"'),
            _msg(
                5,
                "09:04",
                ConversationMessageRole.TOOL_CALL,
                '{"path":"weekly.md"}',
                tool_name="write_file",
                tool_call_id="w1",
            ),
            _msg(
                6,
                "09:05",
                ConversationMessageRole.TOOL_RESULT,
                "ok",
                tool_name="write_file",
                tool_call_id="w1",
                tool_status=ConversationToolResultStatus.COMPLETED,
            ),
            _msg(7, "09:06", ConversationMessageRole.COMPLETION, "本周周报草稿已写入 weekly.md。"),
        ],
    )
    assert outlet.observe_envelope(env) == 1
    reminders = build_session_reminders(outlet)
    accepted = reminders.accepted_questions(frozenset({"q1"}), at("09:06"), "pi-s2")  # type: ignore[attr-defined]
    turns = session_turns(env, accepted_questions=accepted)
    assert len(turns) == 2

    task_a, task_b = turns
    assert (task_a.start_sequence, task_a.end_sequence, task_a.instructed_at) == (0, 4, at("09:00"))
    assert (task_b.start_sequence, task_b.end_sequence, task_b.instructed_at, task_b.completed_at) == (
        4,
        7,
        at("09:03"),
        at("09:06"),
    )

    # BehaviorSessionOutput 回执接受拆出的两轮（start_sequence 严格递增且不重复）
    receipt = BehaviorSessionOutput.create(
        source=env,
        processor_fingerprint="a" * 64,
        turns=tuple(
            BehaviorSessionTurnRecord(t.start_sequence, t.end_sequence, t.instructed_at, t.completed_at, True)
            for t in turns
        ),
    )
    assert len(receipt.turns) == 2

    # without_answered 后：Task A 只剩主任务修登录，Task B 开头变 ACCEPTED_ANSWERED_LABEL 且含写周报执行证据
    answered = reminders.answered_questions(frozenset({"q1"}), at("09:06"), "pi-s2")  # type: ignore[attr-defined]
    shown_a = without_answered(task_a, answered)
    shown_b = without_answered(task_b, answered)
    assert "周报" not in render_turn(shown_a)
    assert "auth.py" in render_turn(shown_a)
    assert shown_b.instruction == ACCEPTED_ANSWERED_LABEL
    assert "weekly.md" in render_turn(shown_b)

    # 门禁验证：Task B started_at=09:03 > asked_at=09:02 -> said_after_start=False -> Result.RIGHT
    said_line = said.read(DAY).lines[0]
    assert said_line.claimed_at == at("09:02")
    entry = WordEntry(
        word="s-01",
        bias=2.0,
        weights={},
        presence={},
        natural_count=10,
        usual_per_day=1.0,
        last_day=DAY - timedelta(days=1),
        recent_days=(DAY - timedelta(days=1),),
        first_natural=DAY - timedelta(days=10),
    )
    table = WeightTable(
        lane="session",
        through=DAY - timedelta(days=1),
        l2=4.0,
        bias_l2=0.25,
        decay_gamma=0.93,
        ccd_sweeps=30,
        survival_buckets=6,
        survival_beta=0.6,
        words={"s-01": entry},
    )
    seg_split = Segment(
        word="s-01",
        day=DAY,
        number=1,
        started_at=at("08:00"),
        ended_at=task_b.instructed_at,
        answer=Answer.DONE,
        moments=(Moment(at("08:55"), (), (), at("08:00")),),
        done_before=0,
    )
    rules = GateRules(
        target=0.20,
        ceiling=0.95,
        offset_step=0.08,
        offset_cap=0.30,
        reject_cooldown_days=7,
        min_occurrences=1,
        daily_limit=1,
    )
    facts_split = gate_facts_of_day(
        table, {"s-01": (seg_split,)}, {"s-01": ((said_line.reached_at, said_line.claimed_at),)}
    )
    assert facts_split.segments[0].said_after_start is False
    night_split = settle_gate_day(rules, starting_table(rules), facts_split.segments)
    assert night_split.accounts[0].result is Result.RIGHT

    # 对比未拆时（started_at=09:00 <= asked_at=09:02）：旧路径会误判 said_after_start=True -> UNCOUNTED
    seg_unsplit = Segment(
        word="s-01",
        day=DAY,
        number=1,
        started_at=at("08:00"),
        ended_at=task_a.instructed_at,
        answer=Answer.DONE,
        moments=(Moment(at("08:55"), (), (), at("08:00")),),
        done_before=0,
    )
    facts_unsplit = gate_facts_of_day(
        table, {"s-01": (seg_unsplit,)}, {"s-01": ((said_line.reached_at, said_line.claimed_at),)}
    )
    assert facts_unsplit.segments[0].said_after_start is True
    night_unsplit = settle_gate_day(rules, starting_table(rules), facts_unsplit.segments)
    assert night_unsplit.accounts[0].result is Result.UNCOUNTED


def test_phase2b_negative_controls_and_multi_question_isolation(tmp_path: Path) -> None:
    outlet, _ = _outlet(tmp_path, at("09:20"))
    r_neg = _req("session.20261226.s-01.r1", "s-01", "该写周报了", "08:55")
    r_acc = _req("session.20261226.s-02.r1", "s-02", "该跑单测了", "08:56")
    outlet.publish("session", [r_neg, r_acc], now=at("08:57"))
    outlet.claim("pi", "pi-s3", at("08:58"), 2)

    # 1) 普通非提醒提问绝不拆
    plain_env = _envelope(
        "pi",
        "pi-s3",
        [
            _msg(0, "09:00", ConversationMessageRole.PROMPT, "帮我重构"),
            _pi_ask_call(
                1, "09:01", "q-plain", [{"question": "要改文件名吗？", "options": [{"label": "要"}, {"label": "不要"}]}]
            ),
            _pi_ask_result(2, "09:02", "q-plain", '"要改文件名吗？"="要"'),
            _msg(3, "09:03", ConversationMessageRole.COMPLETION, "已重命名。"),
        ],
    )
    outlet.observe_envelope(plain_env)
    reminders = build_session_reminders(outlet)
    assert (
        len(
            session_turns(
                plain_env, accepted_questions=reminders.accepted_questions(frozenset({"q-plain"}), at("09:03"), "pi-s3")
            )
        )
        == 1
    )  # type: ignore[attr-defined]

    # 2) 提醒答「负 / 中 / 已做」绝不拆
    for idx, choice in enumerate(("这次不用", "知道了", "已经做过了")):
        env_other = _envelope(
            "pi",
            "pi-s3",
            [
                _msg(10 + idx * 4, "09:04", ConversationMessageRole.PROMPT, "继续"),
                _pi_ask_call(
                    11 + idx * 4,
                    "09:04:10",
                    f"q-o{idx}",
                    [{"id": r_neg.request_id, "question": f"要写周报{idx}？", "options": _fixed_opts()}],
                ),
                _pi_ask_result(12 + idx * 4, "09:04:20", f"q-o{idx}", f'"要写周报{idx}？"="{choice}"'),
                _msg(13 + idx * 4, "09:04:30", ConversationMessageRole.COMPLETION, "好的。"),
            ],
        )
        outlet.observe_envelope(env_other)
        acc = reminders.accepted_questions(frozenset({f"q-o{idx}"}), at("09:05"), "pi-s3")  # type: ignore[attr-defined]
        assert acc == frozenset()
        assert len(session_turns(env_other, accepted_questions=acc)) == 1

    # 3) 多题混排：idx=0 普通题 + idx=1 已采纳提醒（正），Task B 精准带 question_index=1 且零泄漏 idx=0 题文；
    #    同时验证无后续执行时不拆空轮
    no_work_env = _envelope(
        "pi",
        "pi-s3",
        [
            _msg(30, "09:06", ConversationMessageRole.PROMPT, "先停一下"),
            _pi_ask_call(
                31,
                "09:07",
                "q-multi",
                [
                    {"question": "是否保留旧日志？", "options": [{"label": "保留"}, {"label": "删掉"}]},
                    {"id": r_acc.request_id, "question": "顺手跑一下单测？", "options": _fixed_opts()},
                ],
            ),
            _pi_ask_result(32, "09:08", "q-multi", '"是否保留旧日志？"="保留"\n"顺手跑一下单测？"="现在就做"'),
        ],
    )
    outlet.observe_envelope(no_work_env)
    acc_multi = reminders.accepted_questions(frozenset({"q-multi"}), at("09:09"), "pi-s3")  # type: ignore[attr-defined]
    assert len(acc_multi) == 1
    assert next(iter(acc_multi)).index == 1
    # 后面没有 TOOL_CALL 或 COMPLETION：不拆空轮
    assert len(session_turns(no_work_env, accepted_questions=acc_multi)) == 1

    # 加上后续执行：拆出 2 轮且多题隔离完全干净
    with_work_env = _envelope(
        "pi",
        "pi-s3",
        [
            *no_work_env.batch.messages,
            _msg(
                33, "09:09", ConversationMessageRole.TOOL_CALL, '{"cmd":"pytest"}', tool_name="bash", tool_call_id="b1"
            ),
            _msg(
                34,
                "09:10",
                ConversationMessageRole.TOOL_RESULT,
                "10 passed",
                tool_name="bash",
                tool_call_id="b1",
                tool_status=ConversationToolResultStatus.COMPLETED,
            ),
            _msg(35, "09:11", ConversationMessageRole.COMPLETION, "单测全部通过。"),
        ],
    )
    split = session_turns(with_work_env, accepted_questions=acc_multi)
    assert len(split) == 2
    task_a, task_b = split
    assert task_b.messages[0].question_index == 1
    assert "是否保留旧日志" not in task_b.instruction
    answered = reminders.answered_questions(frozenset({"q-multi"}), at("09:11"), "pi-s3")  # type: ignore[attr-defined]
    shown_a = without_answered(task_a, answered)
    shown_b = without_answered(task_b, answered)
    assert "是否保留旧日志" in render_turn(shown_a)
    assert "顺手跑一下单测" not in render_turn(shown_a)
    assert shown_b.instruction == ACCEPTED_ANSWERED_LABEL
    assert "是否保留旧日志" not in render_turn(shown_b)
    assert "pytest" in render_turn(shown_b)


def test_phase2b_consumer_prepare_and_salvager_both_split_after_observe(tmp_path: Path) -> None:
    outlet, _ = _outlet(tmp_path, at("09:10"))
    r1 = _req("session.20261226.s-01.r1", "s-01", "该写周报了", "08:55")
    outlet.publish("session", [r1], now=at("08:56"))
    outlet.claim("pi", "pi-s4", at("08:58"), 1)

    stores = Stores(tmp_path / "lane")
    stores.now = at("09:10")
    described_turns: list[SessionTurn] = []

    class _StubDescriber:
        config = SessionLaneConfig()

        async def describe(self, turn: SessionTurn, pending: Any = ()) -> Any:
            del pending
            described_turns.append(turn)
            return type(
                "Described",
                (),
                {"description": TurnDescription("任务", "摘要", "目标", ("步骤",)), "validation_attempts": 1},
            )()

    lane = SessionLane(
        _StubDescriber(),  # type: ignore[arg-type]
        stores.recorder(),
        reminders=build_session_reminders(outlet),
        picker=FixedPicker(),
        backlog=stores.backlog,
    )
    consumer = BehaviorSessionConsumer(
        lane,
        BehaviorSessionOutputStore(tmp_path / "outputs", max_files_per_source=16, max_file_bytes=65536),
        observe_envelope=outlet.observe_envelope,
    )
    env = _envelope(
        "pi",
        "pi-s4",
        [
            _msg(0, "09:00", ConversationMessageRole.PROMPT, "帮我修报错"),
            _msg(1, "09:01", ConversationMessageRole.COMPLETION, "已修好。"),
            _pi_ask_call(
                2, "09:02", "q-c", [{"id": r1.request_id, "question": "顺手写周报？", "options": _fixed_opts()}]
            ),
            _pi_ask_result(3, "09:03", "q-c", '"顺手写周报？"="现在就做"'),
            _msg(4, "09:04", ConversationMessageRole.COMPLETION, "已起草本周周报。"),
        ],
    )
    prepared = asyncio.run(consumer._prepare(env))
    assert isinstance(prepared, tuple)
    assert len(prepared) == 2
    assert prepared[0].instructed_at == at("09:00")
    assert prepared[1].instructed_at == at("09:03")

    salvaged_batches: list[tuple[SessionTurn, ...]] = []
    orig_salvage = lane.salvage

    def capture_salvage(turns: Any) -> Any:
        salvaged_batches.append(tuple(turns))
        return orig_salvage(turns)

    lane.salvage = capture_salvage  # type: ignore[method-assign]
    salvager = session_salvager(lane, observe_envelope=outlet.observe_envelope)
    salvager(env)
    assert len(salvaged_batches) == 1
    assert len(salvaged_batches[0]) == 2
    assert salvaged_batches[0][1].instructed_at == at("09:03")


def test_phase2b_r4_cross_batch_timestamp_floor_post_sweep_replay_custom_text_and_phantom_stub(
    tmp_path: Path,
) -> None:
    from habitus.pre.conversation.question_evidence import BoundQuestion, extract_question_answers

    # 1) 用户在自由输入里字面输入 "[NOT_SHOWN]" (custom=True) -> displayed=True, polarity=None（绝不误判为未展示！）
    outcomes = extract_question_answers(
        "pi",
        [BoundQuestion(0, "要写周报吗？", "r1", OPTIONS)],
        json.dumps(
            {
                "format": "pi_ask_user_v1",
                "rows": [
                    {
                        "index": 0,
                        "id": "r1",
                        "question": "要写周报吗？",
                        "status": "answered",
                        "answer": "[NOT_SHOWN]",
                        "custom": True,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        ConversationToolResultStatus.COMPLETED,
    )
    assert outcomes[0].displayed is True
    assert outcomes[0].polarity is None

    # 2) 跨批次（batch 1 发 TOOL_CALL，batch 2 以 TOOL_RESULT 开篇）+ 同微秒 T_ask==T_answer (+1us 保底) + 24h sweep 后 FeedbackLog 重放！
    outlet, said = _outlet(tmp_path / "cross", at("09:10"))
    r1 = _req("session.20261226.s-01.r1", "s-01", "该写周报了", "08:55")
    outlet.publish("session", [r1], now=at("08:56"))
    outlet.claim("pi", "pi-cross", at("08:58"), 1)

    batch1 = _envelope(
        "pi",
        "pi-cross",
        [
            _msg(0, "09:00", ConversationMessageRole.PROMPT, "看看进度"),
            _pi_ask_call(
                1, "09:02", "q-cross", [{"id": r1.request_id, "question": "顺手写周报？", "options": _fixed_opts()}]
            ),
        ],
    )
    # 故意让 TOOL_RESULT 的时刻 == TOOL_CALL 时刻（09:02），验证 +1us 保底！
    batch2 = _envelope(
        "pi",
        "pi-cross",
        [
            _pi_ask_result(2, "09:02", "q-cross", '"顺手写周报？"="现在就做"'),
            _msg(3, "09:03", ConversationMessageRole.COMPLETION, "已写好周报。"),
        ],
    )
    outlet.observe_envelope(batch1)
    outlet.observe_envelope(batch2)
    reminders = build_session_reminders(outlet)

    # 验证跨批 batch-leading TOOL_RESULT 正确开出 Task B，且 instructed_at == 09:02 + 1us > asked_at (09:02)
    acc_before = reminders.accepted_questions(frozenset({"q-cross"}), at("09:03"), "pi-cross")  # type: ignore[attr-defined]
    turns_b2 = session_turns(batch2, accepted_questions=acc_before)
    assert len(turns_b2) == 1
    assert turns_b2[0].instructed_at == at("09:02") + timedelta(microseconds=1)
    said_line = said.read(DAY).lines[0]
    assert turns_b2[0].instructed_at > said_line.claimed_at

    # 24h 后 sweep 清掉 claims/ 文件，仍能从永不清扫的 FeedbackLog 恢复 accepted_questions！
    outlet.sweep(DEADLINE + timedelta(hours=25))
    acc_after_sweep = reminders.accepted_questions(frozenset({"q-cross"}), at("09:03"), "pi-cross")  # type: ignore[attr-defined]
    assert len(acc_after_sweep) == 1
    turns_b2_replayed = session_turns(batch2, accepted_questions=acc_after_sweep)
    assert len(turns_b2_replayed) == 1
    assert turns_b2_replayed[0].instructed_at == at("09:02") + timedelta(microseconds=1)

    # 3) 零前序工作纯提问 Task A（PROMPT → ask_user 正 → 执行 Task B）：Task A 经 without_answered 后无实质答复，
    #    SessionLane.consume 和 salvage 都必须短路返回 TurnDisposition.UNANSWERED，只记录 Task B！
    outlet2, _ = _outlet(tmp_path / "phantom", at("09:10"))
    r2 = _req("session.20261226.s-02.r1", "s-02", "该写周报了", "08:55")
    outlet2.publish("session", [r2], now=at("08:56"))
    outlet2.claim("pi", "pi-phantom", at("08:58"), 1)
    phantom_env = _envelope(
        "pi",
        "pi-phantom",
        [
            _msg(0, "09:00", ConversationMessageRole.PROMPT, "在吗"),
            _pi_ask_call(
                1, "09:02", "q-ph", [{"id": r2.request_id, "question": "现在写周报？", "options": _fixed_opts()}]
            ),
            _pi_ask_result(2, "09:02", "q-ph", '"现在写周报？"="现在就做"'),
            _msg(3, "09:04", ConversationMessageRole.COMPLETION, "本周周报已生成。"),
        ],
    )
    outlet2.observe_envelope(phantom_env)
    rem2 = build_session_reminders(outlet2)
    acc2 = rem2.accepted_questions(frozenset({"q-ph"}), at("09:04"), "pi-phantom")  # type: ignore[attr-defined]
    turns_ph = session_turns(phantom_env, accepted_questions=acc2)
    assert len(turns_ph) == 2
    assert turns_ph[1].instructed_at == at("09:02") + timedelta(microseconds=1)

    stores = Stores(tmp_path / "ph_lane")
    stores.now = at("09:10")
    described: list[SessionTurn] = []

    class _StubDescriber:
        config = SessionLaneConfig()

        async def describe(self, turn: SessionTurn, pending: Any = ()) -> Any:
            del pending
            described.append(turn)
            return type(
                "Described",
                (),
                {"description": TurnDescription("写周报", "生成周报", "写周报", ("写入草稿",)), "validation_attempts": 1},
            )()

    lane = SessionLane(
        _StubDescriber(),  # type: ignore[arg-type]
        stores.recorder(),
        reminders=rem2,
        picker=FixedPicker("s-k0002"),
        backlog=stores.backlog,
    )
    outcomes_lane = asyncio.run(lane.consume(turns_ph))
    assert [o.disposition for o in outcomes_lane] == [TurnDisposition.UNANSWERED, TurnDisposition.RECORDED]
    assert len(described) == 1
    assert described[0].instruction == ACCEPTED_ANSWERED_LABEL

    # salvage 对同样空壳 Task A 也必须判 UNANSWERED（绝不落「错误」重试）
    stores_s = Stores(tmp_path / "ph_salvage")
    stores_s.now = at("09:10")
    lane_s = SessionLane(
        _StubDescriber(),  # type: ignore[arg-type]
        stores_s.recorder(),
        reminders=rem2,
        picker=FixedPicker("s-k0002"),
        backlog=stores_s.backlog,
    )
    salvage_out = lane_s.salvage(turns_ph)
    assert [o.disposition for o in salvage_out] == [TurnDisposition.UNANSWERED, TurnDisposition.ERROR]

    # 4) R5 P1-8a + NEW P1: pi_ask_user_v1 校验 row.id 匹配；without_answered 从 pi_ask_user_v1 JSON 中剥离已认提醒与 not_shown 题！
    mismatched = extract_question_answers(
        "pi",
        [BoundQuestion(0, "要写周报吗？", "r-expected", OPTIONS)],
        json.dumps(
            {
                "format": "pi_ask_user_v1",
                "rows": [
                    {
                        "index": 0,
                        "id": "r-wrong",
                        "question": "要写周报吗？",
                        "status": "answered",
                        "answer": "现在就做",
                        "custom": False,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        ConversationToolResultStatus.COMPLETED,
    )
    assert mismatched[0].displayed is False

    # 5) R5 NEW P1 + P1-9: 部分 Esc JSON 剥离后不留未展示题 C；同调用双采纳保留双题文且不被同时间戳后续 prompt 吞掉！
    outlet3, _ = _outlet(tmp_path / "r5_multi", at("09:10"))
    ra = _req("session.20261226.s-k0001.r1", "s-k0001", "该写周报了", "08:55")
    rb = _req("session.20261226.s-k0002.r1", "s-k0002", "该跑单测了", "08:55")
    outlet3.publish("session", [ra, rb], now=at("08:56"))
    outlet3.claim("pi", "pi-r5", at("08:58"), 2)
    partial_strip_json = json.dumps(
        {
            "format": "pi_ask_user_v1",
            "rows": [
                {
                    "index": 0,
                    "id": ra.request_id,
                    "question": "现在写周报？",
                    "status": "answered",
                    "answer": "现在就做",
                    "custom": False,
                },
                {
                    "index": 1,
                    "id": rb.request_id,
                    "question": "顺手跑单测？",
                    "status": "answered",
                    "answer": "现在就做",
                    "custom": False,
                },
                {
                    "index": 2,
                    "id": None,
                    "question": "未展示的业务题C？",
                    "status": "not_shown",
                    "answer": None,
                    "custom": False,
                },
            ],
        },
        ensure_ascii=False,
    )
    env_r5 = _envelope(
        "pi",
        "pi-r5",
        [
            _msg(0, "09:00", ConversationMessageRole.PROMPT, "先修登录"),
            _msg(1, "09:01", ConversationMessageRole.COMPLETION, "登录已修。"),
            _pi_ask_call(
                2,
                "09:02",
                "q-r5",
                [
                    {"id": ra.request_id, "question": "现在写周报？", "options": _fixed_opts()},
                    {"id": rb.request_id, "question": "顺手跑单测？", "options": _fixed_opts()},
                    {"question": "未展示的业务题C？", "options": [{"label": "是"}, {"label": "否"}]},
                ],
            ),
            _pi_ask_result(3, "09:02", "q-r5", partial_strip_json),
            _msg(4, "09:02", ConversationMessageRole.COMPLETION, "周报和单测都已完成。"),
            # 紧接同时间戳下一轮 PROMPT，绝不能吞掉 Task B！
            _msg(5, "09:02", ConversationMessageRole.PROMPT, "好的谢谢"),
            _msg(6, "09:03", ConversationMessageRole.COMPLETION, "不客气。"),
        ],
    )
    outlet3.observe_envelope(env_r5)
    rem3 = build_session_reminders(outlet3)
    acc3 = rem3.accepted_questions(frozenset({"q-r5"}), at("09:03"), "pi-r5")  # type: ignore[attr-defined]
    ans3 = rem3.answered_questions(frozenset({"q-r5"}), at("09:03"), "pi-r5")  # type: ignore[attr-defined]
    turns_r5 = session_turns(env_r5, accepted_questions=acc3)
    assert len(turns_r5) == 3  # Task A + Task B + 下一轮
    assert "现在写周报" in turns_r5[1].instruction and "顺手跑单测" in turns_r5[1].instruction
    shown_a_r5 = without_answered(turns_r5[0], ans3)
    rendered_a = render_turn(shown_a_r5)
    assert "pi_ask_user_v1" not in rendered_a
    assert "未展示的业务题C" not in rendered_a
    assert "现在写周报" not in rendered_a

    # 6) R6 NEW P1: 无任何已认提醒（answered=frozenset()）时，部分 Esc 里的 not_shown 题仍必须从 TOOL_CALL 与 TOOL_RESULT 双双剥离！
    shown_no_rem = without_answered(turns_r5[0], frozenset())
    rendered_no_rem = render_turn(shown_no_rem)
    assert "未展示的业务题C" not in rendered_no_rem
    assert "现在写周报" in rendered_no_rem
