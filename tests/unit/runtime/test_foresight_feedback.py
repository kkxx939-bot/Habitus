"""第 2 刀（裁定 133）全链路专项测试：稳定机会 ID、当日名额预留、跨 6 宿主提问与固定选项解析、逐题剔除、
历史开放视图、问前发言拦截、两段式防崩盘模型反馈（含 retry / withdraw / _error），以及 ``SKIP_NO_TURNS`` / ``abandon`` / ``salvage`` 证据提取。"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.fusion.lanes.session import (
    AnsweredQuestion,
    SessionLane,
    SessionLaneConfig,
    SessionMessage,
    SessionMessageRole,
    SessionTurn,
    TurnDescription,
    TurnDisposition,
    TurnHandler,
    split_turns,
)
from habitus.behavior.fusion.lanes.session.material import ANSWERED_LABEL, without_answered
from habitus.behavior.fusion.lanes.session.model import encode_turn
from habitus.behavior.retry import Attempt, RetryCause, RetryItem, RetryKind, retry_id
from habitus.behavior.tree import BehaviorKind
from habitus.conversation.behavior_session import BehaviorSessionOutputStore
from habitus.conversation.source import (
    ConversationConsumerRunDisposition,
    ConversationSourceEnvelope,
    conversation_source_request_digest,
)
from habitus.foundation.integrity import canonical_digest
from habitus.foundation.observability import ObservationEvent
from habitus.pre.conversation import (
    QUESTION_REPLY_TAG,
    ConversationAdapterContext,
    ConversationAdapterRegistry,
    ConversationBatch,
    ConversationMessage,
    ConversationMessageRole,
    ConversationToolResultContentMode,
    ConversationToolResultStatus,
)
from habitus.runtime.foresight_feedback import RETENTION, FeedbackLog, OpenOpportunity
from habitus.runtime.foresight_outlet import OPTIONS, OpenRequest, ReminderOutlet
from habitus.runtime.foresight_outlet_store import OutletStore
from habitus.runtime.foresight_said import SaidLine, SaidLog
from habitus.runtime.session_lane import (
    SKIP_NO_TURNS,
    BehaviorSessionConsumer,
    build_session_reminders,
    session_salvager,
    session_turns,
)
from tests.unit.behavior.session_fixtures import FixedPicker, Stores

CST = timezone(timedelta(hours=8))
DAY = date(2026, 10, 22)
DEADLINE = datetime(2026, 10, 23, 0, 0, tzinfo=CST)


def at(clock: str, day: date = DAY) -> datetime:
    parts = list(map(int, clock.split(":")))
    hour, minute = parts[0], parts[1]
    second = parts[2] if len(parts) > 2 else 0
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=CST)


class _Clock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment


class _StubDescriber:
    def __init__(self, fn: Any) -> None:
        self.config = SessionLaneConfig()
        self._fn = fn

    async def describe(self, turn: SessionTurn, pending: Any = ()) -> Any:
        return await self._fn(turn, pending)


def _make_lane(
    root: Path,
    *,
    describe: Any = None,
    reminders: Any = None,
    tree: Any = None,
) -> tuple[SessionLane, Stores]:
    stores = Stores(root)
    stores.now = at("10:00")

    async def default_describe(turn: SessionTurn, pending: Any = ()) -> Any:
        del turn, pending
        return type(
            "Described",
            (),
            {
                "description": TurnDescription("看代码", "处理日常任务", "完成", ("检查状态",)),
                "validation_attempts": 1,
            },
        )()

    built = SessionLane(
        _StubDescriber(describe or default_describe),  # type: ignore[arg-type]
        stores.recorder(),
        reminders=reminders,
        picker=FixedPicker(),
        backlog=stores.backlog,
        tree=tree,
    )
    return built, stores


def _outlet(tmp_path: Path, now: datetime | None = None) -> tuple[ReminderOutlet, _Clock]:
    clock = _Clock(now or at("9:00"))
    run = ReminderOutlet(
        {"session": OutletStore(tmp_path / "session" / "outlet")},
        lease=timedelta(minutes=30),
        claim_limit=3,
        said={"session": SaidLog(tmp_path / "session", lane="session")},
        clock=clock,
    )
    return run, clock


def _msg(
    seq: int,
    role: ConversationMessageRole,
    content: Any,
    occurred_at: datetime,
    *,
    tool_name: str | None = None,
    tool_call_id: str | None = None,
    tool_status: ConversationToolResultStatus | None = None,
) -> ConversationMessage:
    content_mode = ConversationToolResultContentMode.INLINE if role is ConversationMessageRole.TOOL_RESULT else None
    status = (
        tool_status
        if tool_status is not None
        else (ConversationToolResultStatus.UNKNOWN if role is ConversationMessageRole.TOOL_RESULT else None)
    )
    return ConversationMessage(
        message_id=f"m-{seq}-{tool_call_id or role.value}",
        sequence=seq,
        role=role,
        occurred_at=occurred_at,
        content=content,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        tool_status=status,
        content_mode=content_mode,
    )


def _batch(session: str, *messages: ConversationMessage) -> ConversationBatch:
    return ConversationBatch(session, messages)


def _envelope_from_records(
    protocol: str, session: str, records: list[dict[str, Any]], moment: datetime, *, delivery_tag: str = "d1"
) -> ConversationSourceEnvelope:
    registry = ConversationAdapterRegistry.with_builtins()
    adapted = registry.adapt(protocol, {"records": records}, ConversationAdapterContext(session, 0, moment))
    return _envelope_from_batch(protocol, session, adapted.batch, adapted.after_turn, moment, delivery_tag=delivery_tag)


def _envelope_from_batch(
    protocol: str,
    session: str,
    batch: ConversationBatch,
    after_turn: bool,
    moment: datetime,
    *,
    delivery_tag: str = "d1",
) -> ConversationSourceEnvelope:
    digest = conversation_source_request_digest(
        conversation_id=session,
        started_on=moment.date(),
        protocol=protocol,
        batch=batch,
        after_turn=after_turn,
        omit_tool_call_ids=frozenset(),
    )
    return ConversationSourceEnvelope.create(
        conversation_id=session,
        started_on=moment.date(),
        protocol=protocol,
        batch=batch,
        after_turn=after_turn,
        omit_tool_call_ids=frozenset(),
        delivery_id=canonical_digest(f"{protocol}:{session}:{delivery_tag}:{moment.isoformat()}"),
        request_digest=digest,
        recorded_at=moment,
    )


def _feedback_events(tmp_path: Path, day: date = DAY) -> list[dict[str, Any]]:
    path = FeedbackLog(tmp_path / "session", lane="session").path(day)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ── 1. 稳定机会 ID、重切锚定与当日名额预留 ──────────────────────────────────


def test_opportunity_identity_survives_recut_and_allocates_monotonic_ids(tmp_path: Path) -> None:
    run, clock = _outlet(tmp_path, at("9:00"))
    opp1 = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:00"), at("8:30"), daily_limit=1)
    assert run.publish_opportunities("session", [opp1], now=at("9:00")) == 1
    (first,) = run.claim("claude-code", "s-a", at("9:05"), 1)
    assert first.request_id == "session.20261022.s-k0005.r1"

    # 迟到事件把开段推后到 08:45（但原机会 formed_at=09:00 >= 08:45）：沿用原 r1，另一会话抢不走
    opp_recut = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:08"), at("8:45"), daily_limit=1)
    clock.moment = at("9:10")
    assert run.publish_opportunities("session", [opp_recut], now=at("9:10")) == 1
    assert run.store.of("session").read_open()[0]["request_id"] == "session.20261022.s-k0005.r1"
    assert run.claim("claude-code", "s-b", at("9:11"), 1) == ()

    # 新段（09:20 开段 > r1.formed_at=09:00）：r1 还在 30 分钟活跃租约内，daily_limit=1 暂时拦住新段
    opp2 = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:25"), at("9:20"), daily_limit=1)
    clock.moment = at("9:25")
    assert run.publish_opportunities("session", [opp2], now=at("9:25")) == 0

    # 35 分钟后 r1 租约过期且仍未问出：释放当日名额，新段分到单调新号 r2（不撞 r1）
    clock.moment = at("9:40")
    assert run.publish_opportunities("session", [opp2], now=at("9:40")) == 1
    (second,) = run.claim("claude-code", "s-b", at("9:41"), 1)
    assert second.request_id == "session.20261022.s-k0005.r2"

    # 首次发布分母按 request_id 去重（重发 r1 不重复记 published）
    published_ids = [ev["request_id"] for ev in _feedback_events(tmp_path) if ev["event"] == "published"]
    assert published_ids == ["session.20261022.s-k0005.r1", "session.20261022.s-k0005.r2"]


def test_legacy_claim_is_reused_and_ambiguous_claims_pause_replacement(tmp_path: Path) -> None:
    run, clock = _outlet(tmp_path, at("9:00"))
    legacy = OpenRequest("session.20261022.s-k0005.1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")
    run.publish("session", [legacy], now=at("9:00"))
    assert run.claim("claude-code", "s-a", at("9:02"), 1)[0].request_id == "session.20261022.s-k0005.1"

    # 同日切到 publish_opportunities：自动沿用存量旧 .1 身份
    opp = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:05"), at("8:30"), daily_limit=2)
    assert run.publish_opportunities("session", [opp], now=at("9:05")) == 1
    assert run.store.of("session").read_open()[0]["request_id"] == "session.20261022.s-k0005.1"

    # 造归属歧义：同一段内出现 2 条未问出的 claim → 暂停签发替代单
    extra = OpenRequest("session.20261022.s-k0005.2", "s-k0005", "该写周报了", DEADLINE, at("9:06"), 1, DAY, "session")
    run.publish("session", [extra], now=at("9:06"))
    run.claim("claude-code", "s-b", at("9:07"), 1)
    clock.moment = at("9:10")
    assert run.publish_opportunities("session", [opp], now=at("9:10")) == 0


def test_unasked_claim_emits_expired_event_only_after_retention(tmp_path: Path) -> None:
    run, clock = _outlet(tmp_path, at("9:00"))
    req = OpenRequest("session.20261022.s-k0005.r1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")
    run.publish("session", [req], now=at("9:00"))
    run.claim("claude-code", "s-a", at("9:05"), 1)
    clock.moment = DEADLINE + timedelta(hours=1)
    run.sweep(clock.moment)
    assert "session.20261022.s-k0005.r1" in run.store.claims()
    assert not any(ev["event"] == "expired" for ev in _feedback_events(tmp_path))

    clock.moment = DEADLINE + RETENTION
    run.sweep(clock.moment)
    assert run.store.claims() == {}
    expired = [ev for ev in _feedback_events(tmp_path) if ev["event"] == "expired"]
    assert len(expired) == 1 and expired[0]["request_id"] == "session.20261022.s-k0005.r1"


# ── 2. 跨 6 宿主提问实证、固定选项解析与防误配 ──────────────────────────────


def test_all_six_hosts_confirm_asked_and_parse_fixed_options_or_defer_to_model(tmp_path: Path) -> None:
    registry = ConversationAdapterRegistry.with_builtins()
    opt_dicts = [{"label": opt} for opt in OPTIONS]

    # 1) Codex Desktop：accepted=false 不算问到且清掉绑定（防假异步回执误标）；accepted=true 确认问到；晚到异步回复按题号记回应
    run_desk, clock_desk = _outlet(tmp_path / "codex_desktop", at("9:00"))
    r_d = OpenRequest("r-desk", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")
    run_desk.publish("session", [r_d], now=at("9:00"))
    run_desk.claim("codex", "s-desk", at("9:01"), 1)
    bad_batch = _batch(
        "s-desk",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"title": "该写周报了", "options": list(OPTIONS)}]},
            at("9:02"),
            tool_name="request_user_input_async",
            tool_call_id="call_bad",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '{"accepted": false}',
            at("9:02:01"),
            tool_name="request_user_input_async",
            tool_call_id="call_bad",
            tool_status=ConversationToolResultStatus.UNKNOWN,
        ),
    )
    clock_desk.moment = at("9:02:05")
    run_desk.observe_envelope(
        _envelope_from_batch("codex_rollout", "s-desk", bad_batch, False, at("9:02:05")), registry=registry
    )
    assert run_desk.said["session"].read(DAY).lines == ()  # accepted:false 不写 said
    assert run_desk.store.claims()["r-desk"]["bindings"] == []  # 拒绝后立即清理死绑定
    # 即使之后出现指向已拒绝 call_bad 的异步回复，也不能误标 asked
    bogus_body = json.dumps(
        [{"questionItemId": '["request_user_input_async","call_bad",0]', "question": "该写周报了", "answer": "现在就做"}],
        ensure_ascii=False,
    )
    bogus_reply = _batch(
        "s-desk",
        _msg(2, ConversationMessageRole.PROMPT, f"{QUESTION_REPLY_TAG}\n{bogus_body}\n</send_user_message_question_reply>", at("9:02:30")),
    )
    assert (
        run_desk.observe_envelope(
            _envelope_from_batch("codex_rollout", "s-desk", bogus_reply, False, at("9:02:30"), delivery_tag="d-bogus"),
            registry=registry,
        )
        == 0
    )
    assert run_desk.said["session"].read(DAY).lines == ()

    ok_batch = _batch(
        "s-desk",
        _msg(
            3,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"title": "该写周报了", "options": list(OPTIONS)}]},
            at("9:03"),
            tool_name="request_user_input_async",
            tool_call_id="call_ok",
        ),
        _msg(
            4,
            ConversationMessageRole.TOOL_RESULT,
            '{"accepted": true}',
            at("9:03:01"),
            tool_name="request_user_input_async",
            tool_call_id="call_ok",
            tool_status=ConversationToolResultStatus.UNKNOWN,
        ),
    )
    clock_desk.moment = at("9:03:05")
    assert (
        run_desk.observe_envelope(
            _envelope_from_batch("codex_rollout", "s-desk", ok_batch, False, at("9:03:05"), delivery_tag="d2"),
            registry=registry,
        )
        == 1
    )
    assert run_desk.said["session"].read(DAY).lines == (SaidLine("r-desk", "s-k0005", DAY, at("9:00"), at("9:03")),)
    reply_body = json.dumps(
        [{"questionItemId": '["request_user_input_async","call_ok",0]', "question": "该写周报了", "answer": "已经做过了"}],
        ensure_ascii=False,
    )
    reply_batch = _batch(
        "s-desk",
        _msg(
            5,
            ConversationMessageRole.PROMPT,
            f"{QUESTION_REPLY_TAG}\n{reply_body}\n</send_user_message_question_reply>",
            at("9:05"),
        ),
    )
    clock_desk.moment = at("9:05:05")
    assert (
        run_desk.observe_envelope(
            _envelope_from_batch("codex_rollout", "s-desk", reply_batch, False, at("9:05:05"), delivery_tag="d3"),
            registry=registry,
        )
        == 1
    )
    assert run_desk.open_reminders(at("9:06"), conversation_id="s-desk") == ()  # 已做关闭
    assert run_desk.answered_questions(frozenset({"call_ok"}), at("9:06"), conversation_id="s-desk") == frozenset(
        {("call_ok", 0, "该写周报了", None)}
    )

    # 2) Codex CLI（结构化 JSON 回答）
    run_cli, clock_cli = _outlet(tmp_path / "codex_cli", at("9:00"))
    run_cli.publish(
        "session", [OpenRequest("r-cli", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_cli.claim("codex", "s-cli", at("9:01"), 1)
    cli_batch = _batch(
        "s-cli",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"id": "q1", "header": "提醒", "question": "该写周报了", "options": opt_dicts}]},
            at("9:02"),
            tool_name="request_user_input",
            tool_call_id="c-cli",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            json.dumps({"answers": {"q1": {"answers": ["现在就做"]}}}, ensure_ascii=False),
            at("9:02:05"),
            tool_name="request_user_input",
            tool_call_id="c-cli",
            tool_status=ConversationToolResultStatus.UNKNOWN,
        ),
    )
    clock_cli.moment = at("9:02:10")
    assert (
        run_cli.observe_envelope(_envelope_from_batch("codex_rollout", "s-cli", cli_batch, True, at("9:02:10"))) == 1
    )
    assert run_cli.store.claims()["r-cli"]["responses"][0]["polarity"] == "正"

    # 3) ZCode（User has answered ... You can now continue ...）
    run_z, clock_z = _outlet(tmp_path / "zcode", at("9:00"))
    run_z.publish(
        "session", [OpenRequest("r-z", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_z.claim("zcode", "s-z", at("9:01"), 1)
    z_records = [
        {"info": {"id": "m1", "role": "user", "time": {"created": int(at("9:01:30").timestamp() * 1000)}}, "parts": [{"type": "text", "text": "看看报错"}]},
        {
            "info": {"id": "m2", "role": "assistant", "time": {"created": int(at("9:02").timestamp() * 1000), "completed": int(at("9:02:10").timestamp() * 1000)}},
            "parts": [
                {
                    "type": "tool",
                    "callID": "c-z",
                    "tool": "AskUserQuestion",
                    "state": {
                        "status": "completed",
                        "input": {"questions": [{"question": "该写周报了", "options": opt_dicts}]},
                        "metadata": {},
                        "output": 'User has answered your questions: "该写周报了"="这次不用". You can now continue with the user\'s answers in mind.',
                        "time": {"start": int(at("9:02").timestamp() * 1000), "end": int(at("9:02:05").timestamp() * 1000)},
                    },
                },
                {"type": "text", "text": "好的。", "time": {"start": int(at("9:02:06").timestamp() * 1000), "end": int(at("9:02:10").timestamp() * 1000)}},
            ],
        },
    ]
    clock_z.moment = at("9:02:15")
    assert run_z.observe_envelope(_envelope_from_records("zcode", "s-z", z_records, at("9:02:15"))) == 1
    assert run_z.store.claims()["r-z"]["responses"][0]["polarity"] == "负"

    # 4) OpenCode（多选用顿号连 → 确认问到，但不走固定选项关闭，留给模型）
    run_oc, clock_oc = _outlet(tmp_path / "opencode", at("9:00"))
    run_oc.publish(
        "session", [OpenRequest("r-oc", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_oc.claim("opencode", "s-oc", at("9:01"), 1)
    oc_records = [
        {"info": {"id": "m1", "role": "user", "time": {"created": int(at("9:01:30").timestamp() * 1000)}}, "parts": [{"type": "text", "text": "看看"}]},
        {
            "info": {"id": "m2", "role": "assistant", "time": {"created": int(at("9:02").timestamp() * 1000), "completed": int(at("9:02:10").timestamp() * 1000)}},
            "parts": [
                {
                    "type": "tool",
                    "callID": "c-oc",
                    "tool": "question",
                    "state": {
                        "status": "completed",
                        "input": {"questions": [{"question": "该写周报了", "options": opt_dicts}]},
                        "metadata": {"answers": [["现在就做", "知道了"]]},
                        "output": "",
                        "time": {"start": int(at("9:02").timestamp() * 1000), "end": int(at("9:02:05").timestamp() * 1000)},
                    },
                },
                {"type": "text", "text": "好的。", "time": {"start": int(at("9:02:06").timestamp() * 1000), "end": int(at("9:02:10").timestamp() * 1000)}},
            ],
        },
    ]
    clock_oc.moment = at("9:02:15")
    assert run_oc.observe_envelope(_envelope_from_records("opencode", "s-oc", oc_records, at("9:02:15"))) == 1
    assert run_oc.store.claims()["r-oc"]["asked"] is not None
    assert run_oc.store.claims()["r-oc"]["responses"] == []  # 多选不走固定选项关闭
    assert len(run_oc.open_reminders(at("9:03"), conversation_id="s-oc")) == 1

    # 5) DSH（跨批原始 JSON + 带 custom 交模型；不带 custom 单选固定关闭）
    run_dsh, clock_dsh = _outlet(tmp_path / "dsh", at("9:00"))
    run_dsh.publish(
        "session",
        [
            OpenRequest("r-dsh1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session"),
            OpenRequest("r-dsh2", "s-k0006", "该复盘了", DEADLINE + timedelta(minutes=1), at("9:00"), 1, DAY, "session"),
        ],
        now=at("9:00"),
    )
    run_dsh.claim("dsh", "s-dsh", at("9:01"), 2)
    # 批 1 只有 TOOL_CALL
    dsh_b1 = _batch(
        "s-dsh",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {
                "questions": [
                    {"id": "q1", "question": "该写周报了", "options": opt_dicts},
                    {"id": "q2", "question": "该复盘了", "options": opt_dicts},
                ]
            },
            at("9:02"),
            tool_name="ask_user_question",
            tool_call_id="c-dsh",
        ),
    )
    clock_dsh.moment = at("9:02:02")
    assert run_dsh.observe_envelope(_envelope_from_batch("dsh", "s-dsh", dsh_b1, False, at("9:02:02"))) == 2
    assert run_dsh.said["session"].read(DAY).lines == ()  # 结果还没到，不写 said
    # 批 2 来原始 JSON TOOL_RESULT（q1 单选固定，q2 带 custom 自填交模型）
    dsh_b2 = _batch(
        "s-dsh",
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            json.dumps(
                {
                    "answers": [
                        {"id": "q1", "selected": ["知道了"]},
                        {"id": "q2", "selected": ["现在就做"], "custom": "晚半小时"},
                    ]
                },
                ensure_ascii=False,
            ),
            at("9:02:20"),
            tool_name="unknown",
            tool_call_id="c-dsh",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock_dsh.moment = at("9:02:25")
    assert (
        run_dsh.observe_envelope(_envelope_from_batch("dsh", "s-dsh", dsh_b2, False, at("9:02:25"), delivery_tag="d2"))
        == 2
    )
    assert len(run_dsh.said["session"].read(DAY).lines) == 2
    assert run_dsh.store.claims()["r-dsh1"]["responses"][0]["polarity"] == "中"
    assert run_dsh.store.claims()["r-dsh2"]["responses"] == []  # 带 custom 交模型
    assert len(run_dsh.open_reminders(at("9:03"), conversation_id="s-dsh")) == 2  # 中保持开放，q2 未关也开放

    # 6) pi（isError=true 取消不写 said；正常单选写 said 与固定回执）
    run_pi, clock_pi = _outlet(tmp_path / "pi", at("9:00"))
    run_pi.publish(
        "session", [OpenRequest("r-pi", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_pi.claim("pi", "s-pi", at("9:01"), 1)
    pi_err = _batch(
        "s-pi",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": opt_dicts}]},
            at("9:02"),
            tool_name="ask_user",
            tool_call_id="c-pi-err",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            "cancelled",
            at("9:02:02"),
            tool_name="ask_user",
            tool_call_id="c-pi-err",
            tool_status=ConversationToolResultStatus.ERROR,
        ),
    )
    clock_pi.moment = at("9:02:05")
    run_pi.observe_envelope(_envelope_from_batch("pi", "s-pi", pi_err, False, at("9:02:05")))
    assert run_pi.said["session"].read(DAY).lines == ()
    assert run_pi.store.claims()["r-pi"]["bindings"] == []  # 失败调用绑定已清

    pi_ok = _batch(
        "s-pi",
        _msg(
            2,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": opt_dicts}]},
            at("9:03"),
            tool_name="ask_user",
            tool_call_id="c-pi-ok",
        ),
        _msg(
            3,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="这次不用"',
            at("9:03:02"),
            tool_name="ask_user",
            tool_call_id="c-pi-ok",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock_pi.moment = at("9:03:05")
    assert run_pi.observe_envelope(_envelope_from_batch("pi", "s-pi", pi_ok, True, at("9:03:05"), delivery_tag="d2")) == 1
    assert run_pi.store.claims()["r-pi"]["responses"][0]["polarity"] == "负"


def test_strict_matching_rejects_business_questions_and_replay_never_rebinds_new_claim(tmp_path: Path) -> None:
    run, clock = _outlet(tmp_path, at("9:00"))
    run.publish(
        "session", [OpenRequest("r1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run.claim("claude-code", "s1", at("9:01"), 1)
    bad = _batch(
        "s1",
        # 1) 业务选项（命中 <2 个固定选项）即使题文一样也不配
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": "是"}, {"label": "否"}]}]},
            at("9:02"),
            tool_name="AskUserQuestion",
            tool_call_id="c1",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="是"',
            at("9:02:01"),
            tool_name="AskUserQuestion",
            tool_call_id="c1",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
        # 2) 带固定选项但题文只是子串/含类名，不是精确一致：不配
        _msg(
            2,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "顺便问下，该写周报了吗？", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:03"),
            tool_name="AskUserQuestion",
            tool_call_id="c2",
        ),
        _msg(
            3,
            ConversationMessageRole.TOOL_RESULT,
            '"顺便问下，该写周报了吗？"="现在就做"',
            at("9:03:01"),
            tool_name="AskUserQuestion",
            tool_call_id="c2",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock.moment = at("9:03:05")
    assert run.observe_envelope(_envelope_from_batch("claude_code", "s1", bad, True, at("9:03:05"))) == 0
    assert run.said["session"].read(DAY).lines == ()

    # 3) r1 用 c-old 问出后，同会话晚些再领一条同文案新请求 r2；重放旧信封 c-old 绝不能误配给 r2
    ok1 = _batch(
        "s1",
        _msg(
            4,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-old",
        ),
        _msg(
            5,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="知道了"',
            at("9:05:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-old",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    env1 = _envelope_from_batch("claude_code", "s1", ok1, True, at("9:05:10"), delivery_tag="d-old")
    clock.moment = at("9:05:10")
    assert run.observe_envelope(env1) == 1

    run.publish(
        "session", [OpenRequest("r2", "s-k0005", "该写周报了", DEADLINE, at("14:00"), 1, DAY, "session")], now=at("14:00")
    )
    clock.moment = at("14:01")
    assert [c.request_id for c in run.claim("claude-code", "s1", at("14:01"), 1)] == ["r2"]
    clock.moment = at("14:02")
    assert run.observe_envelope(env1) == 0  # 旧调用 c-old 已归属 r1，不能误配给 r2
    assert run.store.claims()["r2"]["asked"] is None


# ── 3. 逐题剔除、问前发言拦截、同批历史视图与两段式防崩盘 ────────────────────


def test_without_answered_strips_only_handled_question_across_text_json_and_desktop() -> None:
    # 1) 同步文本多题：Q0 提醒固定选项被剔，Q1 业务题保留
    call_args = json.dumps(
        {"questions": [{"question": "该写周报了"}, {"question": "要切分支吗？"}]}, ensure_ascii=False
    )
    messages = (
        SessionMessage(0, at("9:00"), SessionMessageRole.PROMPT, "帮我看看代码"),
        SessionMessage(1, at("9:01"), SessionMessageRole.TOOL_CALL, call_args, "AskUserQuestion", "c1"),
        SessionMessage(
            2,
            at("9:02"),
            SessionMessageRole.TOOL_RESULT,
            'Your questions have been answered: "该写周报了"="现在就做", "要切分支吗？"="切到 dev". You can now continue.',
            "AskUserQuestion",
            "c1",
        ),
        SessionMessage(3, at("9:03"), SessionMessageRole.COMPLETION, "好的，已切到 dev。"),
    )
    (turn,) = split_turns("s1", messages, question_tools=("AskUserQuestion",))
    stripped = without_answered(turn, frozenset({AnsweredQuestion("c1", 0, "该写周报了")}))
    calls = [m for m in stripped.messages if m.role is SessionMessageRole.TOOL_CALL]
    assert len(calls) == 1 and json.loads(calls[0].content)["questions"] == [{"question": "要切分支吗？"}]
    prompts = [m.content for m in stripped.messages if m.role is SessionMessageRole.PROMPT]
    assert prompts == ["帮我看看代码", '（回答助手的提问）"要切分支吗？"="切到 dev"']

    # 2) Codex CLI 结构化 JSON：单题全剔（连 PROMPT 一起删，不漏给问前守卫）；多题仅剔提醒、保留业务题
    cli_single_msgs = (
        SessionMessage(0, at("9:00"), SessionMessageRole.PROMPT, "好"),
        SessionMessage(
            1,
            at("9:02"),
            SessionMessageRole.TOOL_CALL,
            json.dumps({"questions": [{"id": "q1", "question": "该写周报了"}]}, ensure_ascii=False),
            "request_user_input",
            "c-cli-1",
        ),
        SessionMessage(
            2,
            at("9:03"),
            SessionMessageRole.TOOL_RESULT,
            json.dumps({"answers": {"q1": {"answers": ["知道了"]}}}, ensure_ascii=False),
            "request_user_input",
            "c-cli-1",
        ),
        SessionMessage(3, at("9:04"), SessionMessageRole.COMPLETION, "收到。"),
    )
    (cli_single,) = split_turns("s1", cli_single_msgs, question_tools=("request_user_input",))
    cli_single_stripped = without_answered(cli_single, frozenset({AnsweredQuestion("c-cli-1", 0, "该写周报了")}))
    assert [m.role for m in cli_single_stripped.messages] == [SessionMessageRole.PROMPT, SessionMessageRole.COMPLETION]
    assert cli_single_stripped.last_said_at == at("9:00")  # 09:03 的固定点击已剥净

    cli_multi_msgs = (
        SessionMessage(0, at("9:00"), SessionMessageRole.PROMPT, "看看"),
        SessionMessage(
            1,
            at("9:01"),
            SessionMessageRole.TOOL_CALL,
            json.dumps(
                {"questions": [{"id": "q1", "question": "该写周报了"}, {"id": "q2", "question": "要切分支吗？"}]},
                ensure_ascii=False,
            ),
            "request_user_input",
            "c-cli-2",
        ),
        SessionMessage(
            2,
            at("9:02"),
            SessionMessageRole.TOOL_RESULT,
            json.dumps({"answers": {"q1": {"answers": ["现在就做"]}, "q2": {"answers": ["dev"]}}}, ensure_ascii=False),
            "request_user_input",
            "c-cli-2",
        ),
        SessionMessage(3, at("9:03"), SessionMessageRole.COMPLETION, "好。"),
    )
    (cli_multi,) = split_turns("s1", cli_multi_msgs, question_tools=("request_user_input",))
    cli_multi_stripped = without_answered(cli_multi, frozenset({AnsweredQuestion("c-cli-2", 0, "该写周报了")}))
    cli_prompts = [m.content for m in cli_multi_stripped.messages if m.role is SessionMessageRole.PROMPT]
    assert cli_prompts == ["看看", '（回答助手的提问）{"answers": {"q2": {"answers": ["dev"]}}}']

    # 3) Desktop 异步多题：Q0 固定选项被剔，Q1 自由作答顶上当开头且不换成 ANSWERED_LABEL
    desk_msgs = (
        SessionMessage(
            0,
            at("9:05"),
            SessionMessageRole.PROMPT,
            "raw",
            answers=(("c2", "该写周报了", "知道了"), ("c2", "该复盘了", "明天再复盘")),
            answer_indices=(0, 1),
        ),
        SessionMessage(1, at("9:06"), SessionMessageRole.COMPLETION, "收到。"),
    )
    (desk_turn,) = split_turns("s1", desk_msgs)
    desk_stripped = without_answered(desk_turn, frozenset({AnsweredQuestion("c2", 0, "该写周报了")}))
    assert desk_stripped.instruction == "（回答助手的提问）该复盘了 → 明天再复盘"
    assert len([m for m in desk_stripped.messages if m.role is SessionMessageRole.PROMPT]) == 1

    # Desktop 全部题都处理完：开头换 ANSWERED_LABEL
    desk_all = without_answered(
        desk_turn,
        frozenset({AnsweredQuestion("c2", 0, "该写周报了"), AnsweredQuestion("c2", 1, "该复盘了")}),
    )
    assert desk_all.instruction == ANSWERED_LABEL


def test_same_batch_historical_view_keeps_reminder_open_for_earlier_turn(tmp_path: Path) -> None:
    """同批里 Turn 2（09:10）点固定选项关闭提醒时，Turn 1（09:05）按历史时点照样看到该提醒开放，Turn 3（09:12）才看到已关。"""

    run, clock = _outlet(tmp_path, at("9:00"))
    run.publish(
        "session", [OpenRequest("r1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run.claim("codex", "conv-hist", at("9:01"), 1)
    # 09:02 异步提问已展示（accepted: true），提醒进入开放
    ask_batch = _batch(
        "conv-hist",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"title": "该写周报了", "options": list(OPTIONS)}]},
            at("9:02"),
            tool_name="request_user_input_async",
            tool_call_id="c-hist",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '{"accepted": true}',
            at("9:02:01"),
            tool_name="request_user_input_async",
            tool_call_id="c-hist",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock.moment = at("9:02:05")
    assert run.observe_envelope(_envelope_from_batch("codex_rollout", "conv-hist", ask_batch, False, at("9:02:05"))) == 1

    # 下一批同时包含：Turn 1（09:05 自然语言说话）、Turn 2（09:10 点「这次不用」关闭提醒）、Turn 3（09:12 继续聊）
    reply_body = json.dumps(
        [{"questionItemId": '["request_user_input_async","c-hist",0]', "question": "该写周报了", "answer": "这次不用"}],
        ensure_ascii=False,
    )
    mixed_batch = _batch(
        "conv-hist",
        _msg(2, ConversationMessageRole.PROMPT, "周报我稍后看下", at("9:05")),
        _msg(3, ConversationMessageRole.COMPLETION, "好的。", at("9:05:30")),
        _msg(
            4,
            ConversationMessageRole.PROMPT,
            f"{QUESTION_REPLY_TAG}\n{reply_body}\n</send_user_message_question_reply>",
            at("9:10"),
        ),
        _msg(5, ConversationMessageRole.COMPLETION, "明白。", at("9:10:30")),
        _msg(6, ConversationMessageRole.PROMPT, "继续看代码", at("9:12")),
        _msg(7, ConversationMessageRole.COMPLETION, "开始。", at("9:12:30")),
    )
    env = _envelope_from_batch("codex_rollout", "conv-hist", mixed_batch, True, at("9:12:35"), delivery_tag="d-mixed")
    seen_pending: list[tuple[datetime, tuple[str, ...]]] = []

    async def describe(turn: SessionTurn, pending: Any = ()) -> Any:
        seen_pending.append((turn.instructed_at, tuple(item.reminder_id for item in pending)))
        return type(
            "Described",
            (),
            {
                "description": TurnDescription("聊天", "聊工作", "完成", ("对话",)),
                "validation_attempts": 1,
            },
        )()

    lane, _stores = _make_lane(tmp_path / "lane", describe=describe, reminders=build_session_reminders(run))
    consumer = BehaviorSessionConsumer(
        lane,
        BehaviorSessionOutputStore(tmp_path / "outputs", max_files_per_source=16, max_file_bytes=1024 * 1024),
        observe_envelope=run.observe_envelope,
    )
    clock.moment = at("9:12:40")
    dummy_lease: Any = type(
        "Lease",
        (),
        {"require_alive": staticmethod(lambda: None), "run_fenced": staticmethod(lambda fn: asyncio.to_thread(fn))},
    )()
    result = asyncio.run(consumer.execute(env, dummy_lease))
    assert result.disposition is ConversationConsumerRunDisposition.OUTPUT_WRITTEN
    # observe_envelope 在拆轮前已把 closed_at 记为 09:10，但 Turn 1 (09:05) 照样看到 r1 开放！
    assert seen_pending == [
        (at("9:05"), ("r1",)),
        (at("9:10"), ()),  # 固定点击整题被剔除，剩 ANSWERED_LABEL，无真正人话且已关
        (at("9:12"), ()),  # 09:12 >= closed_at(09:10)，已关闭
    ]


def test_session_lane_guards_pre_ask_speech_and_recovers_staged_feedback_after_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, clock = _outlet(tmp_path, at("9:00"))
    r1 = OpenRequest("r1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")
    run.publish("session", [r1], now=at("9:00"))
    run.claim("claude-code", "conv-a", at("9:01"), 1)
    # 09:02 问出，09:03 点「知道了」（中：保持开放，但按钮点击从当轮材料剔除）
    ask_batch = _batch(
        "conv-a",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:02"),
            tool_name="AskUserQuestion",
            tool_call_id="c1",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="知道了"',
            at("9:03"),
            tool_name="AskUserQuestion",
            tool_call_id="c1",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock.moment = at("9:03:05")
    assert run.observe_envelope(_envelope_from_batch("claude_code", "conv-a", ask_batch, True, at("9:03:05"))) == 1

    seen_pending: list[tuple[str, ...]] = []

    async def describe(turn: SessionTurn, pending: Any = ()) -> Any:
        del turn
        seen_pending.append(tuple(item.reminder_id for item in pending))
        responses = ((1, "负"),) if pending else ()
        return type(
            "Described",
            (),
            {
                "description": TurnDescription("看代码", "修一个报错", "修好", ("查日志",), responses=responses),
                "validation_attempts": 1,
            },
        )()

    lane, _stores = _make_lane(tmp_path / "lane", describe=describe, reminders=build_session_reminders(run))
    # 1) 问前发言拦截：09:00 说"好"，09:02 问出，09:03 点「知道了」（被剔除）→ 剩余人话最后时刻 09:00 < 09:02 → 不传给模型！
    t1_msgs = (
        SessionMessage(0, at("9:00"), SessionMessageRole.PROMPT, "好"),
        SessionMessage(
            1,
            at("9:02"),
            SessionMessageRole.TOOL_CALL,
            json.dumps({"questions": [{"question": "该写周报了"}]}, ensure_ascii=False),
            "AskUserQuestion",
            "c1",
        ),
        SessionMessage(2, at("9:03"), SessionMessageRole.TOOL_RESULT, '"该写周报了"="知道了"', "AskUserQuestion", "c1"),
        SessionMessage(3, at("9:04"), SessionMessageRole.COMPLETION, "办完了。"),
    )
    (turn1,) = split_turns("conv-a", t1_msgs, question_tools=("AskUserQuestion",))
    asyncio.run(lane.consume((turn1,)))
    assert seen_pending == [()]  # 问前说的"好"不会被配给 09:02 才问的提醒

    # 2) 不同会话 conv-b 看不到 conv-a 的开放提醒
    (turn_b,) = split_turns(
        "conv-b",
        (
            SessionMessage(0, at("9:10"), SessionMessageRole.PROMPT, "今天不写周报了"),
            SessionMessage(1, at("9:11"), SessionMessageRole.COMPLETION, "好。"),
        ),
    )
    asyncio.run(lane.consume((turn_b,)))
    assert seen_pending == [(), ()]

    # 3) 两段式防崩盘：conv-a 下一轮自然语言回"负"——在 commit_staged 前模拟崩盘，重放命中 is_recorded 仍补完！
    (turn2,) = split_turns(
        "conv-a",
        (
            SessionMessage(4, at("9:15"), SessionMessageRole.PROMPT, "周报这次先不写了"),
            SessionMessage(5, at("9:16"), SessionMessageRole.COMPLETION, "明白。"),
        ),
    )
    real_commit = run.commit_staged_responses
    crashed = False

    def crash_commit(turn_key: str) -> int:
        nonlocal crashed
        if not crashed:
            crashed = True
            raise RuntimeError("crash after recorder.record")
        return real_commit(turn_key)

    monkeypatch.setattr(run, "commit_staged_responses", crash_commit)
    with pytest.raises(RuntimeError, match="crash after"):
        asyncio.run(lane.consume((turn2,)))
    assert seen_pending[-1] == ("r1",)
    # 判断已落盘，暂存仍在，提醒此时尚未关闭
    assert run.store.claims()["r1"]["staged"] != []
    assert run.open_reminders(at("9:20"), conversation_id="conv-a") != ()

    # 重放同一轮：命中 is_recorded 后自动补完 commit_staged，提醒关闭且事件流水入账
    (replayed,) = asyncio.run(lane.consume((turn2,)))
    assert replayed.disposition is TurnDisposition.ALREADY_RECORDED
    assert run.store.claims()["r1"]["staged"] == []
    assert run.open_reminders(at("9:20"), conversation_id="conv-a") == ()
    assert any(
        ev["event"] == "responded" and ev["source"] == "model" and ev["polarity"] == "负"
        for ev in _feedback_events(tmp_path)
    )


def test_retry_commits_readable_unfinished_and_withdraw_and_error_discard_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``SessionLane.retry()`` 恢复 ``readable_unfinished`` 补发 ``commit_staged``；
    ``withdraw()``（直接及重试失败撤回）与 ``_error()``（如 ``abandon``）调用 ``discard_staged``，绝不泄漏未落判断的反馈。"""

    run, clock = _outlet(tmp_path, at("9:00"))
    run.publish(
        "session",
        [
            OpenRequest("r-retry", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session"),
            OpenRequest("r-err", "s-k0006", "该复盘了", DEADLINE + timedelta(minutes=1), at("9:00"), 1, DAY, "session"),
        ],
        now=at("9:00"),
    )
    run.claim("claude-code", "conv-r", at("9:01"), 2)
    ask_batch = _batch(
        "conv-r",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {
                "questions": [
                    {"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]},
                    {"question": "该复盘了", "options": [{"label": opt} for opt in OPTIONS]},
                ]
            },
            at("9:02"),
            tool_name="AskUserQuestion",
            tool_call_id="c-r",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="知道了"\n"该复盘了"="知道了"',
            at("9:02:10"),
            tool_name="AskUserQuestion",
            tool_call_id="c-r",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock.moment = at("9:02:15")
    assert run.observe_envelope(_envelope_from_batch("claude_code", "conv-r", ask_batch, True, at("9:02:15"))) == 2

    async def describe(turn: SessionTurn, pending: Any = ()) -> Any:
        del turn
        responses = tuple((idx, "正") for idx, _ in enumerate(pending, start=1))
        return type(
            "Described",
            (),
            {
                "description": TurnDescription("写文档", "整理进展", "完成", ("落盘",), responses=responses),
                "validation_attempts": 1,
            },
        )()

    lane, stores = _make_lane(tmp_path / "lane", describe=describe, reminders=build_session_reminders(run))
    (turn_retry,) = split_turns(
        "conv-r",
        (
            SessionMessage(2, at("9:10"), SessionMessageRole.PROMPT, "现在开始写周报"),
            SessionMessage(3, at("9:11"), SessionMessageRole.COMPLETION, "好的。"),
        ),
    )

    # 1) retry() 在 stage 之后、recorder.record() 失败 → withdraw() 调 discard_staged，不泄漏任何 staged 或 response
    real_record = lane.recorder.record

    def boom_record(*args: Any, **kwargs: Any) -> str:
        del args, kwargs
        raise RuntimeError("disk hiccup during retry record")

    monkeypatch.setattr(lane.recorder, "record", boom_record)
    with pytest.raises(RuntimeError, match="disk hiccup"):
        asyncio.run(lane.retry(turn_retry))
    assert run.store.claims()["r-retry"]["staged"] == []
    assert run.store.claims()["r-err"]["staged"] == []
    assert [r for r in run.store.claims()["r-retry"]["responses"] if r["source"] == "model"] == []
    assert len(run.open_reminders(at("9:15"), conversation_id="conv-r")) == 2
    monkeypatch.setattr(lane.recorder, "record", real_record)

    # 2) retry() 恢复 readable_unfinished：判断已落盘但回执未落 + staged 留在盘上 → retry 续完并补发 commit_staged
    run.stage_responses(turn_retry.key, (("r-retry", "正"),), at=at("9:10"))
    real_receipt_put = stores.receipts.put

    def fail_receipt(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise BaseException("simulated kill before receipt")

    monkeypatch.setattr(stores.receipts, "put", fail_receipt)
    with pytest.raises(BaseException, match="simulated kill"):
        lane.recorder.record(
            turn_retry,
            TurnDescription("写周报", "起草周报", "完成", ("写完",)),
            kind_token="s-k0005",
            validation_attempts=1,
        )
    monkeypatch.setattr(stores.receipts, "put", real_receipt_put)
    assert lane.recorder.readable_unfinished(turn_retry) is not None
    assert run.store.claims()["r-retry"]["staged"] != []

    retried = asyncio.run(lane.retry(turn_retry))
    assert retried.disposition is TurnDisposition.RECORDED
    assert run.store.claims()["r-retry"]["staged"] == []
    assert any(r["source"] == "model" and r["polarity"] == "正" for r in run.store.claims()["r-retry"]["responses"])
    assert [r[0] for r in run.open_reminders(at("9:15"), conversation_id="conv-r")] == ["r-err"]

    # 3) _error()（经 abandon 触发）：若该轮之前留下未提交的 staged 反馈，落「错误」时必须 discard_staged 清理，绝不泄漏
    (turn_err,) = split_turns(
        "conv-r",
        (
            SessionMessage(4, at("9:20"), SessionMessageRole.PROMPT, "复盘先不做"),
            SessionMessage(5, at("9:21"), SessionMessageRole.COMPLETION, "好。"),
        ),
    )
    run.stage_responses(turn_err.key, (("r-err", "负"),), at=at("9:20"))
    assert run.store.claims()["r-err"]["staged"] != []
    (abandoned,) = asyncio.run(lane.abandon((turn_err,), reason="max retries"))
    assert abandoned.disposition is TurnDisposition.ERROR
    assert run.store.claims()["r-err"]["staged"] == []
    assert [r for r in run.store.claims()["r-err"]["responses"] if r["source"] == "model"] == []
    assert [r[0] for r in run.open_reminders(at("9:25"), conversation_id="conv-r")] == ["r-err"]


def test_consumer_observes_evidence_before_skip_no_turns_and_on_abandon_and_salvage(tmp_path: Path) -> None:
    run, clock = _outlet(tmp_path, at("9:00"))
    run.publish(
        "session",
        [
            OpenRequest("r-no-turns", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session"),
            OpenRequest("r-abandon-turns", "s-k0006", "该复盘了", DEADLINE + timedelta(minutes=1), at("9:00"), 1, DAY, "session"),
            OpenRequest("r-abandon-noturns", "s-k0007", "该对账了", DEADLINE + timedelta(minutes=2), at("9:00"), 1, DAY, "session"),
            OpenRequest("r-salvage", "s-k0008", "该体检了", DEADLINE + timedelta(minutes=3), at("9:00"), 1, DAY, "session"),
        ],
        now=at("9:00"),
    )
    assert [c.request_id for c in run.claim("claude-code", "s-nt", at("9:01"), 1)] == ["r-no-turns"]
    assert [c.request_id for c in run.claim("claude-code", "s-ab1", at("9:01"), 1)] == ["r-abandon-turns"]
    assert [c.request_id for c in run.claim("claude-code", "s-ab2", at("9:01"), 1)] == ["r-abandon-noturns"]
    assert [c.request_id for c in run.claim("claude-code", "s-sv", at("9:01"), 1)] == ["r-salvage"]

    lane, _stores = _make_lane(tmp_path / "lane", reminders=build_session_reminders(run))
    consumer = BehaviorSessionConsumer(
        lane,
        BehaviorSessionOutputStore(tmp_path / "outputs", max_files_per_source=16, max_file_bytes=1024 * 1024),
        observe_envelope=run.observe_envelope,
    )
    dummy_lease: Any = type(
        "Lease",
        (),
        {"require_alive": staticmethod(lambda: None), "run_fenced": staticmethod(lambda fn: asyncio.to_thread(fn))},
    )()

    # 1) execute: 只有批首 TOOL_CALL + TOOL_RESULT、没有 PROMPT 开轮 → 返回 SKIP_NO_TURNS，但展示与固定选项已落账！
    no_turn_batch = _batch(
        "s-nt",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:02"),
            tool_name="AskUserQuestion",
            tool_call_id="c-nt",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="现在就做"',
            at("9:02:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-nt",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock.moment = at("9:02:10")
    result = asyncio.run(
        consumer.execute(_envelope_from_batch("claude_code", "s-nt", no_turn_batch, False, at("9:02:10")), dummy_lease)
    )
    assert result.disposition is ConversationConsumerRunDisposition.SKIPPED and result.skip_reason == SKIP_NO_TURNS
    assert any(line.request_id == "r-no-turns" for line in run.said["session"].read(DAY).lines)
    assert run.store.claims()["r-no-turns"]["responses"][0]["polarity"] == "正"

    # 2) abandon（有完整轮）：不调模型、写错误判断落终态，同时提取展示与固定选项证据
    ab1_batch = _batch(
        "s-ab1",
        _msg(0, ConversationMessageRole.PROMPT, "顺便看看", at("9:02:30")),
        _msg(
            1,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该复盘了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:02:40"),
            tool_name="AskUserQuestion",
            tool_call_id="c-ab1",
        ),
        _msg(
            2,
            ConversationMessageRole.TOOL_RESULT,
            '"该复盘了"="已经做过了"',
            at("9:02:45"),
            tool_name="AskUserQuestion",
            tool_call_id="c-ab1",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
        _msg(3, ConversationMessageRole.COMPLETION, "收到。", at("9:02:50")),
    )
    clock.moment = at("9:02:55")
    ab1_result = asyncio.run(
        consumer.abandon(
            _envelope_from_batch("claude_code", "s-ab1", ab1_batch, True, at("9:02:55"), delivery_tag="d-ab1"),
            dummy_lease,
            reason="retry exhausted",
        )
    )
    assert ab1_result.disposition is ConversationConsumerRunDisposition.OUTPUT_WRITTEN
    assert any(line.request_id == "r-abandon-turns" for line in run.said["session"].read(DAY).lines)
    assert run.store.claims()["r-abandon-turns"]["responses"][0]["polarity"] == "已做"

    # 3) abandon（无完整轮）：返回 SKIP_NO_TURNS 前仍提取展示与固定选项证据
    ab2_batch = _batch(
        "s-ab2",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该对账了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:02:56"),
            tool_name="AskUserQuestion",
            tool_call_id="c-ab2",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该对账了"="知道了"',
            at("9:02:58"),
            tool_name="AskUserQuestion",
            tool_call_id="c-ab2",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock.moment = at("9:02:59")
    ab2_result = asyncio.run(
        consumer.abandon(
            _envelope_from_batch("claude_code", "s-ab2", ab2_batch, False, at("9:02:59"), delivery_tag="d-ab2"),
            dummy_lease,
            reason="retry exhausted",
        )
    )
    assert ab2_result.disposition is ConversationConsumerRunDisposition.SKIPPED and ab2_result.skip_reason == SKIP_NO_TURNS
    assert any(line.request_id == "r-abandon-noturns" for line in run.said["session"].read(DAY).lines)
    assert run.store.claims()["r-abandon-noturns"]["responses"][0]["polarity"] == "中"

    # 4) salvage 路径同样提取展示与固定选项证据
    sv_batch = _batch(
        "s-sv",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该体检了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:03"),
            tool_name="AskUserQuestion",
            tool_call_id="c-sv",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该体检了"="这次不用"',
            at("9:03:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-sv",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock.moment = at("9:03:10")
    salvage = session_salvager(lane, observe_envelope=run.observe_envelope)
    salvage(_envelope_from_batch("claude_code", "s-sv", sv_batch, False, at("9:03:10"), delivery_tag="d-sv"))
    assert any(line.request_id == "r-salvage" for line in run.said["session"].read(DAY).lines)
    assert run.store.claims()["r-salvage"]["responses"][0]["polarity"] == "负"


# ── 4. Codex 复核真故障回归（阻断 #1–#5、错数据 #1–#4、跨批原协议兼容性）────


def test_expired_lease_renewal_respects_daily_limit_when_quota_taken_by_new_request(tmp_path: Path) -> None:
    """阻断 #1：``daily_limit=1``，``r1`` 租约过期释放名额后 ``r2`` 被领取或已 ``asked``，
    即使 ``r1`` 仍在 ``open.json`` 中，原会话也绝不能续租 ``r1`` 突破日上限。"""

    run, clock = _outlet(tmp_path, at("9:00"))
    r1 = OpenRequest("session.20261022.s-k0005.r1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session", 1)
    r2 = OpenRequest("session.20261022.s-k0005.r2", "s-k0005", "该写周报了", DEADLINE, at("9:40"), 1, DAY, "session", 1)
    run.publish("session", [r1], now=at("9:00"))
    assert [c.request_id for c in run.claim("claude-code", "s-a", at("9:05"), 1)] == [r1.request_id]

    # 09:40：r1 租约过期释放名额；发布 r1 + r2（或 r1 留在 open 中），s-b 领走 r2 占满 daily_limit=1
    clock.moment = at("9:40")
    run.publish("session", [r1, r2], now=at("9:40"))
    assert [c.request_id for c in run.claim("claude-code", "s-b", at("9:41"), 1)] == [r2.request_id]

    # 原会话 s-a 来续租 r1：因为 r2 已占活跃租约，续租 r1 必须被 daily_limit 拦住
    clock.moment = at("9:42")
    assert run.claim("claude-code", "s-a", at("9:42"), 3) == ()
    assert run.store.claims()[r1.request_id]["holder"] is None

    # r2 实证 asked 后，即使 r2 租约过期，r1 仍绝不能续租
    ask_r2 = _batch(
        "s-b",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:43"),
            tool_name="AskUserQuestion",
            tool_call_id="c-r2",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="知道了"',
            at("9:43:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-r2",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock.moment = at("9:43:10")
    assert run.observe_envelope(_envelope_from_batch("claude_code", "s-b", ask_r2, True, at("9:43:10"))) == 1
    clock.moment = at("10:30")
    assert run.claim("claude-code", "s-a", at("10:30"), 3) == ()


def test_causality_and_legacy_said_protection(tmp_path: Path) -> None:
    """时间因果与存量流水保护：
    1) 09:03 旧转写重放绝不能绑定 11:01 新领的同文案请求（时间因果）；
    2) 升级前旧口径已写进 said 流水的存量 .1 记录（asked is None）绝不反补 asked 或新建 bindings。"""

    # 1) 时间因果：11:01 领取的新单不能被 09:03 旧转写误标
    run1, clock1 = _outlet(tmp_path / "cause", at("11:00"))
    run1.publish(
        "session", [OpenRequest("r-new", "s-k0005", "该写周报了", DEADLINE, at("11:00"), 1, DAY, "session")], now=at("11:00")
    )
    run1.claim("claude-code", "s-c", at("11:01"), 1)
    old_transcript = _batch(
        "s-c",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:03"),
            tool_name="AskUserQuestion",
            tool_call_id="c-0903",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="现在就做"',
            at("9:03:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-0903",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock1.moment = at("11:02")
    assert run1.observe_envelope(_envelope_from_batch("claude_code", "s-c", old_transcript, True, at("11:02"))) == 0
    assert run1.store.claims()["r-new"]["asked"] is None and run1.store.claims()["r-new"]["bindings"] == []

    # 2) 存量 .1 已有 said 流水行（asked is None）：绝不新建 bindings 或反补 asked
    run3, clock3 = _outlet(tmp_path / "legacy", at("9:00"))
    legacy_req = OpenRequest("session.20261022.s-k0005.1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")
    run3.publish("session", [legacy_req], now=at("9:00"))
    run3.claim("claude-code", "s-leg", at("9:01"), 1)
    run3.said["session"].append(SaidLine(legacy_req.request_id, "s-k0005", DAY, at("9:00"), at("9:01")))
    ask_leg = _batch(
        "s-leg",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-leg",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="现在就做"',
            at("9:05:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-leg",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock3.moment = at("9:05:10")
    assert run3.observe_envelope(_envelope_from_batch("claude_code", "s-leg", ask_leg, True, at("9:05:10"))) == 0
    assert run3.store.claims()[legacy_req.request_id]["asked"] is None
    assert run3.store.claims()[legacy_req.request_id]["bindings"] == []

    # 3) 临近午夜宿主时钟偏快（+1 分钟）或跨零点问出：同宿主钟租约宽限内照常入账；次日早间无关提问仍拒收
    run4, clock4 = _outlet(tmp_path / "clock_skew", at("23:59"))
    run4.publish(
        "session", [OpenRequest("r-skew", "s-k0005", "该写周报了", DEADLINE, at("23:58"), 1, DAY, "session")], now=at("23:59")
    )
    # 服务端 23:59:00，宿主快 1 分钟记 claimed_at=次日 00:00:00、10 秒后真实问出记 00:00:10
    next_midnight = DEADLINE
    run4.claim("claude-code", "s-skew", next_midnight, 1)
    skew_ask = _batch(
        "s-skew",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            next_midnight + timedelta(seconds=10),
            tool_name="AskUserQuestion",
            tool_call_id="c-skew",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="现在就做"',
            next_midnight + timedelta(seconds=20),
            tool_name="AskUserQuestion",
            tool_call_id="c-skew",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock4.moment = next_midnight + timedelta(seconds=30)
    assert run4.observe_envelope(_envelope_from_batch("claude_code", "s-skew", skew_ask, True, clock4.moment)) == 1
    assert run4.store.claims()["r-skew"]["asked"] is not None
    assert len(run4.said["session"].read(DAY).lines) == 1

    # 次日 09:00 早已超出 deadline 与 30 分钟宽限：绝不误绑前一日未问出的提醒
    run5, clock5 = _outlet(tmp_path / "next_day_reject", at("23:59"))
    run5.publish(
        "session", [OpenRequest("r-stale", "s-k0005", "该写周报了", DEADLINE, at("23:58"), 1, DAY, "session")], now=at("23:59")
    )
    run5.claim("claude-code", "s-stale", at("23:59"), 1)
    next_morning = next_midnight + timedelta(hours=9)
    stale_ask = _batch(
        "s-stale",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            next_morning,
            tool_name="AskUserQuestion",
            tool_call_id="c-stale",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="现在就做"',
            next_morning + timedelta(seconds=5),
            tool_name="AskUserQuestion",
            tool_call_id="c-stale",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock5.moment = next_morning + timedelta(seconds=10)
    assert run5.observe_envelope(_envelope_from_batch("claude_code", "s-stale", stale_ask, True, clock5.moment)) == 0
    assert run5.store.claims()["r-stale"]["asked"] is None

    # 4) 22:50 首领、23:55 续领（保留首次 claimed_at）、00:10 跨午夜问出：落入 deadline + 30 分钟宽限照常入账
    run6, clock6 = _outlet(tmp_path / "renew_midnight", at("22:45"))
    run6.publish(
        "session", [OpenRequest("r-ren", "s-k0005", "该写周报了", DEADLINE, at("22:45"), 1, DAY, "session")], now=at("22:45")
    )
    run6.claim("claude-code", "s-ren", at("22:50"), 1)
    clock6.moment = at("23:55")
    assert len(run6.claim("claude-code", "s-ren", at("23:55"), 1)) == 1
    ren_ask = _batch(
        "s-ren",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            next_midnight + timedelta(minutes=10),
            tool_name="AskUserQuestion",
            tool_call_id="c-ren",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="现在就做"',
            next_midnight + timedelta(minutes=10, seconds=5),
            tool_name="AskUserQuestion",
            tool_call_id="c-ren",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock6.moment = next_midnight + timedelta(minutes=11)
    assert run6.observe_envelope(_envelope_from_batch("claude_code", "s-ren", ren_ask, True, clock6.moment)) == 1
    assert run6.store.claims()["r-ren"]["asked"] is not None
    assert len(run6.said["session"].read(DAY).lines) == 1

    # 5) Codex Desktop 题目只提供了 2 个选项时，用户自填未提供的“已经做过了”绝不按固定点击关闭提醒（留给模型）
    run7, clock7 = _outlet(tmp_path / "desk_unoffered", at("9:00"))
    run7.publish(
        "session", [OpenRequest("r-du", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run7.claim("codex", "s-du", at("9:01"), 1)
    du_call = _batch(
        "s-du",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"title": "该写周报了", "options": ["现在就做", "这次不用"]}]},
            at("9:02"),
            tool_name="request_user_input_async",
            tool_call_id="c-du",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '{"accepted": true}',
            at("9:02:02"),
            tool_name="request_user_input_async",
            tool_call_id="c-du",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock7.moment = at("9:02:05")
    assert run7.observe_envelope(_envelope_from_batch("codex_rollout", "s-du", du_call, True, at("9:02:05"))) == 1
    du_reply = _batch(
        "s-du",
        _msg(
            2,
            ConversationMessageRole.PROMPT,
            "<send_user_message_question_reply>\n"
            + json.dumps(
                [{"questionItemId": '["request_user_input_async","c-du",0]', "question": "该写周报了", "answer": "已经做过了"}],
                ensure_ascii=False,
            )
            + "\n</send_user_message_question_reply>",
            at("9:03"),
        ),
    )
    clock7.moment = at("9:03:05")
    assert run7.observe_envelope(_envelope_from_batch("codex_rollout", "s-du", du_reply, True, at("9:03:05"))) == 0
    assert run7.store.claims()["r-du"]["asked"] is not None
    assert run7.store.claims()["r-du"]["responses"] == []
    assert run7.store.claims()["r-du"]["closed_at"] is None


def test_cross_batch_json_strip_via_question_id_and_verbatim_sibling_preservation() -> None:
    """阻断 #4：无同轮 TOOL_CALL 时靠 ``AnsweredQuestion.question_id`` 精准剔除 Codex CLI / DSH JSON 已答固定题；
    文本剔除绝不破坏保留答案的缩进、换行、逗号与句点。"""

    # 1) 无 TOOL_CALL 的跨批 Codex CLI JSON
    codex_msgs = (
        SessionMessage(0, at("9:00"), SessionMessageRole.PROMPT, "继续"),
        SessionMessage(
            1,
            at("9:01"),
            SessionMessageRole.TOOL_RESULT,
            json.dumps({"answers": {"q1": {"answers": ["现在就做"]}, "q2": {"answers": ["切到 dev"]}}}, ensure_ascii=False),
            "request_user_input",
            "c-codex-xb",
        ),
        SessionMessage(2, at("9:02"), SessionMessageRole.COMPLETION, "收到。"),
    )
    (codex_turn,) = split_turns("s1", codex_msgs, question_tools=("request_user_input",))
    codex_stripped = without_answered(
        codex_turn, frozenset({AnsweredQuestion("c-codex-xb", 0, "该写周报了", "q1")})
    )
    assert [m.content for m in codex_stripped.messages if m.role is SessionMessageRole.PROMPT] == [
        "继续",
        '（回答助手的提问）{"answers": {"q2": {"answers": ["切到 dev"]}}}',
    ]

    # 2) 无 TOOL_CALL 的跨批 DSH JSON
    dsh_msgs = (
        SessionMessage(0, at("9:00"), SessionMessageRole.PROMPT, "继续"),
        SessionMessage(
            1,
            at("9:01"),
            SessionMessageRole.TOOL_RESULT,
            json.dumps(
                {"answers": [{"id": "q1", "selected": ["知道了"]}, {"id": "q2", "selected": ["保留"], "custom": "  note."}]},
                ensure_ascii=False,
            ),
            "ask_user_question",
            "c-dsh-xb",
        ),
        SessionMessage(2, at("9:02"), SessionMessageRole.COMPLETION, "好。"),
    )
    (dsh_turn,) = split_turns("s1", dsh_msgs, question_tools=("ask_user_question",))
    dsh_stripped = without_answered(dsh_turn, frozenset({AnsweredQuestion("c-dsh-xb", 0, "该写周报了", "q1")}))
    assert [m.content for m in dsh_stripped.messages if m.role is SessionMessageRole.PROMPT] == [
        "继续",
        '（回答助手的提问）{"answers": [{"custom": "  note.", "id": "q2", "selected": ["保留"]}]}',
    ]

    # 3) 文本逐题剔除：保留答案里的前导缩进、多行换行、逗号、句点必须逐字节原样保留
    sibling_answer = '  first line,\n  second line, kept.'
    text_msgs = (
        SessionMessage(0, at("9:00"), SessionMessageRole.PROMPT, "看看"),
        SessionMessage(
            1,
            at("9:01"),
            SessionMessageRole.TOOL_RESULT,
            f'"说明"="{sibling_answer}"\n"该写周报了"="现在就做"',
            "AskUserQuestion",
            "c-text-keep",
        ),
        SessionMessage(2, at("9:02"), SessionMessageRole.COMPLETION, "收到。"),
    )
    (text_turn,) = split_turns("s1", text_msgs, question_tools=("AskUserQuestion",))
    text_stripped = without_answered(text_turn, frozenset({AnsweredQuestion("c-text-keep", 1, "该写周报了")}))
    assert [m.content for m in text_stripped.messages if m.role is SessionMessageRole.PROMPT] == [
        "看看",
        f'（回答助手的提问）"说明"="{sibling_answer}"',
    ]


def test_staging_whole_group_replacement_gap_rejection_turn_handler_and_sweep_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """阻断 #5：
    1) stage(负) 后 record 前中断，重跑返回空 responses 落盘后再重放绝不误提交旧「负」；
    2) salvage 命中树上 GAP 不提交、改为清理 staged；
    3) 经 TurnHandler：attempt(commit=False) 遇封口 abandon 零泄漏，正常归约 recovered 才提交；
    4) 超 deadline + RETENTION 时含未恢复 staged 的 claim 不被 sweep 删除。"""

    run, clock = _outlet(tmp_path, at("9:00"))
    run.publish(
        "session",
        [
            OpenRequest("r-rep", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session"),
            OpenRequest("r-gap", "s-k0006", "该复盘了", DEADLINE + timedelta(minutes=1), at("9:00"), 1, DAY, "session"),
            OpenRequest("r-th", "s-k0007", "该对账了", DEADLINE + timedelta(minutes=2), at("9:00"), 1, DAY, "session"),
        ],
        now=at("9:00"),
    )
    run.claim("claude-code", "conv-5", at("9:01"), 3)
    ask_all = _batch(
        "conv-5",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {
                "questions": [
                    {"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]},
                    {"question": "该复盘了", "options": [{"label": opt} for opt in OPTIONS]},
                    {"question": "该对账了", "options": [{"label": opt} for opt in OPTIONS]},
                ]
            },
            at("9:02"),
            tool_name="AskUserQuestion",
            tool_call_id="c-5",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="知道了"\n"该复盘了"="知道了"\n"该对账了"="知道了"',
            at("9:02:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-5",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock.moment = at("9:02:10")
    assert run.observe_envelope(_envelope_from_batch("claude_code", "conv-5", ask_all, True, at("9:02:10"))) == 3

    # 1) stage(负) 后 record 前中断 → 重跑返回空 responses → 重放不提交旧「负」
    mode = {"reply": ((1, "负"),)}

    async def describe_rep(turn: SessionTurn, pending: Any = ()) -> Any:
        del turn, pending
        return type(
            "Described",
            (),
            {"description": TurnDescription("写代码", "改逻辑", "完成", ("提交",), responses=mode["reply"]), "validation_attempts": 1},
        )()

    lane1, _stores1 = _make_lane(tmp_path / "l1", describe=describe_rep, reminders=build_session_reminders(run))
    (t_rep,) = split_turns(
        "conv-5",
        (
            SessionMessage(2, at("9:10"), SessionMessageRole.PROMPT, "周报再说吧"),
            SessionMessage(3, at("9:11"), SessionMessageRole.COMPLETION, "好的。"),
        ),
    )
    real_record = lane1.recorder.record
    monkeypatch.setattr(lane1.recorder, "record", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("crash before record")))
    with pytest.raises(RuntimeError, match="crash before record"):
        asyncio.run(lane1.consume((t_rep,)))
    assert run.store.claims()["r-rep"]["staged"] != []
    # 重跑模型改判空 responses，正常落盘，旧 staged 必须在落盘前清掉
    monkeypatch.setattr(lane1.recorder, "record", real_record)
    mode["reply"] = ()
    asyncio.run(lane1.consume((t_rep,)))
    assert run.store.claims()["r-rep"]["staged"] == []
    assert [r for r in run.store.claims()["r-rep"]["responses"] if r["source"] == "model"] == []
    # 再次重放命中 is_recorded，依然不会提交旧「负」
    (replayed,) = asyncio.run(lane1.consume((t_rep,)))
    assert replayed.disposition is TurnDisposition.ALREADY_RECORDED
    assert [r for r in run.store.claims()["r-rep"]["responses"] if r["source"] == "model"] == []

    # 2) salvage 命中树上 GAP（非 OCCURRENCE）：绝不提交 staged，反而清掉
    (t_gap,) = split_turns(
        "conv-5",
        (
            SessionMessage(4, at("9:20"), SessionMessageRole.PROMPT, "复盘先跳过"),
            SessionMessage(5, at("9:21"), SessionMessageRole.COMPLETION, "收到。"),
        ),
    )

    class _GapOnlyTree:
        def list_day_addresses(self, kind: BehaviorKind, _day: date) -> tuple[Any, ...]:
            if kind is BehaviorKind.GAP:
                return (type("Addr", (), {"started_at": t_gap.instructed_at})(),)
            return ()

    lane_gap, _ = _make_lane(tmp_path / "l2", reminders=build_session_reminders(run), tree=_GapOnlyTree())
    run.stage_responses(t_gap.key, (("r-gap", "负"),), at=at("9:20"))
    (sv_out,) = lane_gap.salvage((t_gap,))
    assert sv_out.disposition is TurnDisposition.ALREADY_RECORDED
    assert run.store.claims()["r-gap"]["staged"] == []
    assert [r for r in run.store.claims()["r-gap"]["responses"] if r["source"] == "model"] == []

    # 3) TurnHandler：attempt(commit=False) 遇封口 abandon 零泄漏；正常归约 recovered 才提交
    (t_th,) = split_turns(
        "conv-5",
        (
            SessionMessage(6, at("9:30"), SessionMessageRole.PROMPT, "今天对账已完成"),
            SessionMessage(7, at("9:31"), SessionMessageRole.COMPLETION, "好的。"),
        ),
    )

    async def describe_th(turn: SessionTurn, pending: Any = ()) -> Any:
        del turn
        idx = next(i for i, item in enumerate(pending, start=1) if item.reminder_id == "r-th")
        return type(
            "Described",
            (),
            {"description": TurnDescription("对账", "核对账单", "完成", ("对账",), responses=((idx, "已做"),)), "validation_attempts": 1},
        )()

    lane_th, _ = _make_lane(tmp_path / "l3", describe=describe_th, reminders=build_session_reminders(run))
    handler = TurnHandler(lane_th)
    item = RetryItem(retry_id(RetryKind.TURN, t_th.key), RetryKind.TURN, RetryCause.UNAVAILABLE, DAY, at("9:32"), encode_turn(t_th))
    # 场景 A：attempt 后该日封口 → abandon → 零泄漏
    assert asyncio.run(handler.attempt(item)) is Attempt.RECOVERED
    assert run.store.claims()["r-th"]["staged"] != []
    assert [r for r in run.store.claims()["r-th"]["responses"] if r["source"] == "model"] == []  # 尚未提交！
    handler.abandon(item)
    assert run.store.claims()["r-th"]["staged"] == []
    assert [r for r in run.store.claims()["r-th"]["responses"] if r["source"] == "model"] == []
    # 场景 B：再次 attempt → recovered() 确认补回后提交并关闭 r-th
    assert asyncio.run(handler.attempt(item)) is Attempt.RECOVERED
    assert run.store.claims()["r-th"]["staged"] != []
    assert handler.recovered(item) is True
    assert run.store.claims()["r-th"]["staged"] == []
    assert any(r["source"] == "model" and r["polarity"] == "已做" for r in run.store.claims()["r-th"]["responses"])

    # 4) sweep 保护未恢复的 staged：超 deadline + RETENTION 仍保留 claim 文件，直到 staged 清理才删
    run.stage_responses("conv-5#99-100", (("r-gap", "正"),), at=at("9:40"))
    clock.moment = DEADLINE + timedelta(minutes=1) + RETENTION
    run.sweep(clock.moment)
    assert "r-gap" in run.store.claims()
    run.discard_staged_responses("conv-5#99-100")
    run.sweep(clock.moment + timedelta(seconds=1))
    assert "r-gap" not in run.store.claims()


def test_publish_advances_sequences_feedback_prevents_reuse_and_sweep_recovers_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """错数据 #1：``publish(r1) -> publish([]) -> 重启 -> publish_opportunities`` 绝不复用 ``r1``（即使删掉 ``sequences.json``
    仍有 ``FeedbackLog.request_ids`` 兜底）；``publish`` 写完 ``open.json`` 漏记 ``published`` 时 ``sweep`` 与首次 ``claim`` 均可幂等补记。"""

    run1, _ = _outlet(tmp_path, at("9:00"))
    r1 = OpenRequest("session.20261022.s-k0005.r1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session", 1)
    run1.publish("session", [r1], now=at("9:00"))
    run1.publish("session", [], now=at("9:05"))
    # 即使重启且 sequences.json 丢失，FeedbackLog.request_ids 仍阻止复用 r1
    (tmp_path / "session" / "outlet" / "sequences.json").unlink()
    run2, clock2 = _outlet(tmp_path, at("9:10"))
    opp = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:10"), at("9:08"), daily_limit=1)
    assert run2.publish_opportunities("session", [opp], now=at("9:10")) == 1
    assert run2.store.of("session").read_open()[0]["request_id"] == "session.20261022.s-k0005.r2"

    # 模拟 publish 写完 open.json 后 record_published 失败：sweep 自动为 open.json 补记 published，claim 前置 published 也幂等不重
    run3, clock3 = _outlet(tmp_path / "recover_pub", at("9:00"))
    r3 = OpenRequest("session.20261022.s-k0006.r1", "s-k0006", "该复盘了", DEADLINE, at("9:00"), 1, DAY, "session", 1)
    real_append_missing = run3._book.feedback["session"].append_missing
    monkeypatch.setattr(run3._book.feedback["session"], "append_missing", lambda _ev: (_ for _ in ()).throw(OSError("io")))
    run3.publish("session", [r3], now=at("9:00"))
    assert _feedback_events(tmp_path / "recover_pub") == []
    monkeypatch.setattr(run3._book.feedback["session"], "append_missing", real_append_missing)
    run3.sweep(at("9:01"))
    clock3.moment = at("9:02")
    run3.claim("claude-code", "s-pub", at("9:02"), 1)
    pub_events = [ev for ev in _feedback_events(tmp_path / "recover_pub") if ev["event"] == "published"]
    assert len(pub_events) == 1 and pub_events[0]["request_id"] == r3.request_id


def test_free_text_custom_and_business_body_cannot_spoof_fixed_options(tmp_path: Path) -> None:
    """错数据 #2：
    1) DSH 同批 ``selected=[], custom="这次不用"`` 改写为 ``自填：这次不用``，不走固定选项关闭；
    2) 业务题自由回答正文中含 ``\\n"该写周报了"="这次不用"`` 绝不误关提醒；
    3) 提问只提供了 2 个固定选项时，不在 ``Binding.options`` 里的选项文字绝不误关。"""

    # 1) DSH 同批 selected=[] + custom="这次不用"
    run_dsh, clock_dsh = _outlet(tmp_path / "dsh_custom", at("9:00"))
    run_dsh.publish(
        "session", [OpenRequest("r-dsh", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_dsh.claim("dsh", "s-dsh-c", at("9:01"), 1)
    dsh_records = [
        {"type": "user/message", "seq": 1, "time": int(at("9:01:30").timestamp() * 1000), "data": {"source": {"kind": "user"}, "content": "看下"}},
        {
            "type": "assistant/message",
            "seq": 2,
            "time": int(at("9:02").timestamp() * 1000),
            "data": {
                "message": {
                    "content": [
                        {
                            "type": "tool-call",
                            "id": "c-dsh-c",
                            "name": "ask_user_question",
                            "arguments": json.dumps(
                                {"questions": [{"id": "q1", "question": "该写周报了", "options": [{"label": o} for o in OPTIONS]}]},
                                ensure_ascii=False,
                            ),
                        }
                    ]
                }
            },
        },
        {
            "type": "tool/result",
            "seq": 3,
            "time": int(at("9:02:05").timestamp() * 1000),
            "data": {
                "message": {
                    "toolCallId": "c-dsh-c",
                    "content": json.dumps({"answers": [{"id": "q1", "selected": [], "custom": "这次不用"}]}, ensure_ascii=False),
                    "isError": False,
                }
            },
        },
        {"type": "assistant/message", "seq": 4, "time": int(at("9:02:10").timestamp() * 1000), "data": {"message": {"content": [{"type": "text", "text": "好的。"}]}}},
    ]
    clock_dsh.moment = at("9:02:15")
    assert run_dsh.observe_envelope(_envelope_from_records("dsh", "s-dsh-c", dsh_records, at("9:02:15"))) == 1
    assert run_dsh.store.claims()["r-dsh"]["asked"] is not None
    assert run_dsh.store.claims()["r-dsh"]["responses"] == []  # 自填绝不按固定选项关闭

    # 2) 业务题自由回答正文中含 \n"该写周报了"="这次不用"：不误关提醒
    run_sp, clock_sp = _outlet(tmp_path / "spoof", at("9:00"))
    run_sp.publish(
        "session", [OpenRequest("r-sp", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_sp.claim("claude-code", "s-sp", at("9:01"), 1)
    spoof_batch = _batch(
        "s-sp",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {
                "questions": [
                    {"question": "请描述需求", "options": [{"label": "A"}, {"label": "B"}]},
                    {"question": "该写周报了", "options": [{"label": "现在就做"}, {"label": "知道了"}]},
                ]
            },
            at("9:02"),
            tool_name="AskUserQuestion",
            tool_call_id="c-sp",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            'Your questions have been answered: "请描述需求"="请看下文\n"该写周报了"="这次不用""',
            at("9:02:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-sp",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock_sp.moment = at("9:02:10")
    assert run_sp.observe_envelope(_envelope_from_batch("claude_code", "s-sp", spoof_batch, True, at("9:02:10"))) == 1
    assert run_sp.store.claims()["r-sp"]["asked"] is not None
    assert run_sp.store.claims()["r-sp"]["responses"] == []  # 伪造子串绝不误关

    # 3) 即使合法回答命中固定词表「这次不用」，但该题 Binding.options 里并未提供「这次不用」→ 也不走固定选项关闭
    run_opt, clock_opt = _outlet(tmp_path / "opts", at("9:00"))
    run_opt.publish(
        "session", [OpenRequest("r-opt", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_opt.claim("claude-code", "s-opt", at("9:01"), 1)
    opt_batch = _batch(
        "s-opt",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": "现在就做"}, {"label": "知道了"}]}]},
            at("9:02"),
            tool_name="AskUserQuestion",
            tool_call_id="c-opt",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="这次不用"',
            at("9:02:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-opt",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock_opt.moment = at("9:02:10")
    assert run_opt.observe_envelope(_envelope_from_batch("claude_code", "s-opt", opt_batch, True, at("9:02:10"))) == 1
    assert run_opt.store.claims()["r-opt"]["responses"] == []


def test_tool_name_guard_desktop_wrong_tool_consistency_and_unhashable_dsh_id(tmp_path: Path) -> None:
    """错数据 #3：
    1) 跨批同 call_id 但 tool_name 不匹配时不确认 asked；
    2) Desktop 异步回复带错工具名时，出口与 session_turns 两边一致忽略；
    3) DSH 结果出现不可哈希 ``id: []`` 不抛 TypeError，隔离坏题并照常解析健康题。"""

    # 1) 跨批错 tool_name
    run1, clock1 = _outlet(tmp_path / "tname", at("9:00"))
    run1.publish(
        "session", [OpenRequest("r-tn", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run1.claim("claude-code", "s-tn", at("9:01"), 1)
    b1 = _batch(
        "s-tn",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": o} for o in OPTIONS]}]},
            at("9:02"),
            tool_name="AskUserQuestion",
            tool_call_id="c-tn",
        ),
    )
    b2_wrong = _batch(
        "s-tn",
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="现在就做"',
            at("9:02:05"),
            tool_name="bash",
            tool_call_id="c-tn",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock1.moment = at("9:02:10")
    assert run1.observe_envelope(_envelope_from_batch("claude_code", "s-tn", b1, False, at("9:02:01"), delivery_tag="b1")) == 1
    assert run1.observe_envelope(_envelope_from_batch("claude_code", "s-tn", b2_wrong, True, at("9:02:10"), delivery_tag="b2")) == 0
    assert run1.store.claims()["r-tn"]["asked"] is None

    # 2) Desktop 错工具名两头一致
    wrong_reply_body = json.dumps(
        [{"questionItemId": '["not_the_async_tool","call_x",0]', "question": "该写周报了", "answer": "现在就做"}],
        ensure_ascii=False,
    )
    wrong_text = f"{QUESTION_REPLY_TAG}\n{wrong_reply_body}\n</send_user_message_question_reply>"
    env_wrong = _envelope_from_batch(
        "codex_rollout",
        "s-desk-w",
        _batch(
            "s-desk-w",
            _msg(0, ConversationMessageRole.PROMPT, wrong_text, at("9:05")),
            _msg(1, ConversationMessageRole.COMPLETION, "收到。", at("9:05:10")),
        ),
        True,
        at("9:05:10"),
    )
    (turn_wrong,) = session_turns(env_wrong)
    assert turn_wrong.instruction == wrong_text  # session_turns 未把它当作答解析
    run2, clock2 = _outlet(tmp_path / "desk_w", at("9:00"))
    run2.publish(
        "session", [OpenRequest("r-dw", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run2.claim("codex", "s-desk-w", at("9:01"), 1)
    run2.observe_envelope(
        _envelope_from_batch(
            "codex_rollout",
            "s-desk-w",
            _batch(
                "s-desk-w",
                _msg(
                    0,
                    ConversationMessageRole.TOOL_CALL,
                    {"questions": [{"title": "该写周报了", "options": list(OPTIONS)}]},
                    at("9:02"),
                    tool_name="request_user_input_async",
                    tool_call_id="call_x",
                ),
            ),
            False,
            at("9:02:01"),
            delivery_tag="dw1",
        )
    )
    clock2.moment = at("9:05:10")
    assert run2.observe_envelope(env_wrong) == 0
    assert run2.store.claims()["r-dw"]["asked"] is None

    # 3) DSH 不可哈希 id: [] 不抛 TypeError，隔离坏项并正常解析健康项（跨批 tool_name="unknown"）
    run3, clock3 = _outlet(tmp_path / "dsh_bad_id", at("9:00"))
    run3.publish(
        "session", [OpenRequest("r-ok", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run3.claim("dsh", "s-bi", at("9:01"), 1)
    bi_b1 = _batch(
        "s-bi",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"id": "q1", "question": "该写周报了", "options": [{"label": o} for o in OPTIONS]}]},
            at("9:02"),
            tool_name="ask_user_question",
            tool_call_id="c-bi",
        ),
    )
    bi_b2 = _batch(
        "s-bi",
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            json.dumps({"answers": [{"id": [], "selected": ["现在就做"]}, {"id": "q1", "selected": ["知道了"]}]}, ensure_ascii=False),
            at("9:02:05"),
            tool_name="unknown",
            tool_call_id="c-bi",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock3.moment = at("9:02:02")
    assert run3.observe_envelope(_envelope_from_batch("dsh", "s-bi", bi_b1, False, at("9:02:02"), delivery_tag="bi1")) == 1
    clock3.moment = at("9:02:10")
    assert run3.observe_envelope(_envelope_from_batch("dsh", "s-bi", bi_b2, True, at("9:02:10"), delivery_tag="bi2")) == 1
    assert run3.store.claims()["r-ok"]["responses"][0]["polarity"] == "中"


def test_symlinked_said_directory_is_isolated_without_blocking_healthy_branch(tmp_path: Path) -> None:
    """错数据 #4：``said/`` 为指向可读目录的符号链接/目录联接时，先在取件阶段隔离坏桶（绝不顺着别名读去重/计数）且不挡健康桶；
    若取件后才被替换成目录别名，落账阶段同样把错误隔离在坏桶内、保留 ``said_projected=False`` 并记观测，同出口另一支健康桶照常落账。"""

    from tests.platform_helpers import make_directory_alias

    # 1) 取件前 said/ 已是可读目录别名：坏桶在 claim 阶段即被隔离，健康桶照常发放
    pre_s, pre_p, pre_target = tmp_path / "pre_s", tmp_path / "pre_p", tmp_path / "pre_ext"
    pre_target.mkdir(parents=True)
    pre_s.mkdir(parents=True)
    make_directory_alias(pre_s / "said", pre_target)
    pre_multi = ReminderOutlet(
        {"session": OutletStore(pre_s / "outlet"), "physical": OutletStore(pre_p / "outlet")},
        lease=timedelta(minutes=30),
        claim_limit=3,
        said={"session": SaidLog(pre_s, lane="session"), "physical": SaidLog(pre_p, lane="physical")},
        clock=_Clock(at("9:00")),
    )
    pre_multi.publish(
        "session", [OpenRequest("s-pre", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    pre_multi.publish(
        "physical", [OpenRequest("p-pre", "p-k0001", "该喝水了", DEADLINE + timedelta(minutes=1), at("9:00"), 1, DAY, "physical")], now=at("9:00")
    )
    assert [c.request_id for c in pre_multi.claim("claude-code", "s-sym-pre", at("9:00:30"), 2)] == ["p-pre"]

    # 2) 合法取件后、落账前 said/ 被换成目录别名：落账错误隔离在坏桶内，健康桶照常落账
    events: list[ObservationEvent] = []
    observer = type("Obs", (), {"record": staticmethod(events.append)})()
    clock = _Clock(at("9:00"))
    s_root = tmp_path / "session"
    p_root = tmp_path / "physical"
    real_target = tmp_path / "external_said_dir"
    real_target.mkdir(parents=True)
    s_root.mkdir(parents=True)

    multi = ReminderOutlet(
        {"session": OutletStore(s_root / "outlet"), "physical": OutletStore(p_root / "outlet")},
        lease=timedelta(minutes=30),
        claim_limit=3,
        said={"session": SaidLog(s_root, lane="session"), "physical": SaidLog(p_root, lane="physical")},
        clock=clock,
        observer=observer,  # type: ignore[arg-type]
    )
    multi.publish(
        "session", [OpenRequest("s-bad", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    multi.publish(
        "physical", [OpenRequest("p-good", "p-k0001", "该喝水了", DEADLINE + timedelta(minutes=1), at("9:00"), 1, DAY, "physical")], now=at("9:00")
    )
    claimed = multi.claim("claude-code", "s-sym", at("9:01"), 2)
    assert [c.request_id for c in claimed] == ["s-bad", "p-good"]
    make_directory_alias(s_root / "said", real_target)

    ask_both = _batch(
        "s-sym",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {
                "questions": [
                    {"question": "该写周报了", "options": [{"label": o} for o in OPTIONS]},
                    {"question": "该喝水了", "options": [{"label": o} for o in OPTIONS]},
                ]
            },
            at("9:02"),
            tool_name="AskUserQuestion",
            tool_call_id="c-sym",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="现在就做"\n"该喝水了"="现在就做"',
            at("9:02:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-sym",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock.moment = at("9:02:10")
    assert multi.observe_envelope(_envelope_from_batch("claude_code", "s-sym", ask_both, True, at("9:02:10"))) == 2
    assert multi.store.claims()["s-bad"]["asked"]["said_projected"] is False  # 坏桶隔离，未误置真
    assert multi.store.claims()["p-good"]["asked"]["said_projected"] is True  # 另一支健康桶正常落账
    assert len(multi.said["physical"].read(DAY).lines) == 1
    assert any(ev.operation == "outlet_settle" and ev.status.value == "failure" for ev in events)


def test_real_raw_records_dsh_cross_batch_and_codex_claude_paired_closure(tmp_path: Path) -> None:
    """经真实协议适配器（``_envelope_from_records``）覆盖：
    1) ``codex_rollout`` 与 ``claude_code`` 成对提问/结果闭环（且各自保持孤儿结果严格拒收契约，裁定 133 第 7 条）；
    2) ``dsh`` 真实原始记录跨批（Batch 1 仅调用、Batch 2 仅结果）闭环。"""

    from habitus.pre.conversation import ConversationProtocolError

    opt_dicts = [{"label": o} for o in OPTIONS]

    # 1) codex_rollout（同批成对闭环；孤儿 output 保持严格拒收）
    run_cx, clock_cx = _outlet(tmp_path / "raw_codex", at("9:00"))
    run_cx.publish(
        "session", [OpenRequest("r-raw-cx", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_cx.claim("codex", "s-raw-cx", at("9:01"), 1)
    cx_records = [
        {"type": "event_msg", "timestamp": at("9:01:30").isoformat(), "payload": {"type": "task_started"}},
        {"type": "response_item", "timestamp": at("9:01:31").isoformat(), "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "看看"}]}},
        {
            "type": "response_item",
            "timestamp": at("9:02").isoformat(),
            "payload": {
                "type": "function_call",
                "call_id": "call-cx-1",
                "name": "request_user_input",
                "arguments": json.dumps(
                    {"questions": [{"id": "q1", "header": "提醒", "question": "该写周报了", "options": opt_dicts}]},
                    ensure_ascii=False,
                ),
            },
        },
        {
            "type": "response_item",
            "timestamp": at("9:02:10").isoformat(),
            "payload": {
                "type": "function_call_output",
                "call_id": "call-cx-1",
                "output": json.dumps({"answers": {"q1": {"answers": ["现在就做"]}}}, ensure_ascii=False),
                "status": "completed",
            },
        },
        {"type": "response_item", "timestamp": at("9:02:15").isoformat(), "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "好的。"}]}},
    ]
    clock_cx.moment = at("9:02:20")
    assert run_cx.observe_envelope(_envelope_from_records("codex_rollout", "s-raw-cx", cx_records, at("9:02:20"), delivery_tag="cx")) == 1
    assert len(run_cx.said["session"].read(DAY).lines) == 1
    assert run_cx.store.claims()["r-raw-cx"]["responses"][0]["polarity"] == "正"
    with pytest.raises(ConversationProtocolError, match="matching function_call"):
        _envelope_from_records("codex_rollout", "s-raw-cx", [cx_records[3]], at("9:02:25"), delivery_tag="cx-orphan")

    # 2) claude_code（同批成对闭环；孤儿 tool_result 保持严格拒收）
    run_cc, clock_cc = _outlet(tmp_path / "raw_claude", at("9:00"))
    run_cc.publish(
        "session", [OpenRequest("r-raw-cc", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_cc.claim("claude-code", "s-raw-cc", at("9:01"), 1)
    cc_records = [
        {"type": "user", "timestamp": at("9:01:30").isoformat(), "origin": {"kind": "human"}, "message": {"role": "user", "content": "帮我看看"}},
        {
            "type": "assistant",
            "timestamp": at("9:02").isoformat(),
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call-cc-1",
                        "name": "AskUserQuestion",
                        "input": {"questions": [{"question": "该写周报了", "options": opt_dicts}]},
                    }
                ],
            },
        },
        {
            "type": "user",
            "timestamp": at("9:02:10").isoformat(),
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call-cc-1",
                        "content": 'Your questions have been answered: "该写周报了"="这次不用". You can now continue.',
                    }
                ],
            },
        },
        {"type": "assistant", "timestamp": at("9:02:15").isoformat(), "message": {"role": "assistant", "content": [{"type": "text", "text": "好。"}]}},
    ]
    clock_cc.moment = at("9:02:20")
    assert run_cc.observe_envelope(_envelope_from_records("claude_code", "s-raw-cc", cc_records, at("9:02:20"), delivery_tag="cc")) == 1
    assert len(run_cc.said["session"].read(DAY).lines) == 1
    assert run_cc.store.claims()["r-raw-cc"]["responses"][0]["polarity"] == "负"
    with pytest.raises(ConversationProtocolError, match="matching tool_use"):
        _envelope_from_records("claude_code", "s-raw-cc", [cc_records[2]], at("9:02:25"), delivery_tag="cc-orphan")

    # 3) dsh（真实原始记录跨批闭环）
    run_dsh, clock_dsh = _outlet(tmp_path / "xb_dsh", at("9:00"))
    run_dsh.publish(
        "session", [OpenRequest("r-xb-dsh", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_dsh.claim("dsh", "s-xb-dsh", at("9:01"), 1)
    dsh_b1 = [
        {"type": "user/message", "seq": 1, "time": int(at("9:01:30").timestamp() * 1000), "data": {"source": {"kind": "user"}, "content": "看下"}},
        {
            "type": "assistant/message",
            "seq": 2,
            "time": int(at("9:02").timestamp() * 1000),
            "data": {
                "message": {
                    "content": [
                        {
                            "type": "tool-call",
                            "id": "call-dsh-xb",
                            "name": "ask_user_question",
                            "arguments": json.dumps({"questions": [{"id": "q1", "question": "该写周报了", "options": opt_dicts}]}, ensure_ascii=False),
                        }
                    ]
                }
            },
        },
    ]
    dsh_b2 = [
        {
            "type": "tool/result",
            "seq": 3,
            "time": int(at("9:02:10").timestamp() * 1000),
            "data": {
                "message": {
                    "toolCallId": "call-dsh-xb",
                    "content": json.dumps({"answers": [{"id": "q1", "selected": ["已经做过了"]}]}, ensure_ascii=False),
                    "isError": False,
                }
            },
        },
        {"type": "assistant/message", "seq": 4, "time": int(at("9:02:15").timestamp() * 1000), "data": {"message": {"content": [{"type": "text", "text": "好的。"}]}}},
    ]
    clock_dsh.moment = at("9:02:02")
    assert run_dsh.observe_envelope(_envelope_from_records("dsh", "s-xb-dsh", dsh_b1, at("9:02:02"), delivery_tag="dsh1")) == 1
    assert run_dsh.said["session"].read(DAY).lines == ()
    clock_dsh.moment = at("9:02:20")
    assert run_dsh.observe_envelope(_envelope_from_records("dsh", "s-xb-dsh", dsh_b2, at("9:02:20"), delivery_tag="dsh2")) == 1
    assert len(run_dsh.said["session"].read(DAY).lines) == 1
    assert run_dsh.store.claims()["r-xb-dsh"]["responses"][0]["polarity"] == "已做"


def test_coordinator_on_start_cross_batch_order_and_retry_already_on_tree_preserves_staged(
    tmp_path: Path,
) -> None:
    """1) 经 ``ConversationSourceCoordinator.start(..., on_start=observe)`` 入库后同步取证，即便行为消费者乱序先跑批 2，
    DSH 跨批提问与作答仍完整闭环；
    2) 重试写回并归约落树删掉原判断后、调 ``recovered()`` 前进程退出，重启再跑 ``TurnHandler.attempt`` 不重问模型、不覆写原暂存反馈。"""

    from habitus.conversation.source.coordinator import ConversationSourceCoordinator

    # 1) Coordinator.start 同步落 binding，行为侧乱序先跑 b2 也不丢跨批证据
    run_c, clock_c = _outlet(tmp_path / "coord", at("9:00"))
    run_c.publish(
        "session", [OpenRequest("r-coord", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_c.claim("dsh", "s-coord", at("9:01"), 1)
    opt_dicts = [{"label": opt} for opt in OPTIONS]
    env_b1 = _envelope_from_records(
        "dsh",
        "s-coord",
        [
            {"type": "user/message", "seq": 1, "time": int(at("9:01:30").timestamp() * 1000), "data": {"source": {"kind": "user"}, "content": "看下"}},
            {
                "type": "assistant/message",
                "seq": 2,
                "time": int(at("9:02").timestamp() * 1000),
                "data": {
                    "message": {
                        "content": [
                            {
                                "type": "tool-call",
                                "id": "call-coord",
                                "name": "ask_user_question",
                                "arguments": json.dumps({"questions": [{"id": "q1", "question": "该写周报了", "options": opt_dicts}]}, ensure_ascii=False),
                            }
                        ]
                    }
                },
            },
        ],
        at("9:02:02"),
        delivery_tag="coord-b1",
    )
    env_b2 = _envelope_from_records(
        "dsh",
        "s-coord",
        [
            {
                "type": "tool/result",
                "seq": 3,
                "time": int(at("9:02:10").timestamp() * 1000),
                "data": {
                    "message": {
                        "toolCallId": "call-coord",
                        "content": json.dumps({"answers": [{"id": "q1", "selected": ["现在就做"]}]}, ensure_ascii=False),
                        "isError": False,
                    }
                },
            },
            {"type": "assistant/message", "seq": 4, "time": int(at("9:02:15").timestamp() * 1000), "data": {"message": {"content": [{"type": "text", "text": "好。"}]}}},
        ],
        at("9:02:20"),
        delivery_tag="coord-b2",
    )
    started_order: list[str] = []

    class _FakeSources:
        def put(self, envelope: Any) -> Any:
            return envelope

    class _FakeDelivery:
        def __init__(self, sources: Any) -> None:
            self.sources = sources

        async def ensure_outcome(self, envelope: Any, consumer: Any) -> Any:
            if envelope.source_id == env_b1.source_id:
                await asyncio.sleep(0.05)  # 故意让批 1 的消费者晚于批 2 执行
            started_order.append(f"{envelope.source_id}:{consumer.value}")
            return None

    fake_sources = _FakeSources()
    coordinator = ConversationSourceCoordinator(
        fake_sources,  # type: ignore[arg-type]
        _FakeDelivery(fake_sources),  # type: ignore[arg-type]
        on_start=lambda env: run_c.observe_envelope(env),
    )

    async def _run_coord() -> None:
        clock_c.moment = at("9:02:02")
        h1 = coordinator.start(env_b1)
        clock_c.moment = at("9:02:20")
        h2 = coordinator.start(env_b2)
        await asyncio.gather(*h1.tasks.values(), *h2.tasks.values())

    asyncio.run(_run_coord())
    assert started_order[0].startswith(env_b2.source_id)  # 批 2 确实先于批 1 执行
    assert run_c.store.claims()["r-coord"]["asked"] is not None
    assert len(run_c.said["session"].read(DAY).lines) == 1
    assert run_c.store.claims()["r-coord"]["responses"][0]["polarity"] == "正"

    # 2) 重试归约落树并删除原判断后、recovered() 前崩溃 → 重启 retry() 直接认树不重问模型、保留原 staged「已做」
    run_r, clock_r = _outlet(tmp_path / "retry_tree", at("9:00"))
    run_r.publish(
        "session", [OpenRequest("r-tree", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run_r.claim("claude-code", "conv-tree", at("9:01"), 1)
    ask_r = _batch(
        "conv-tree",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:02"),
            tool_name="AskUserQuestion",
            tool_call_id="c-tree",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="知道了"',
            at("9:02:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-tree",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock_r.moment = at("9:02:10")
    assert run_r.observe_envelope(_envelope_from_batch("claude_code", "conv-tree", ask_r, True, at("9:02:10"))) == 1

    (t_tree,) = split_turns(
        "conv-tree",
        (
            SessionMessage(2, at("9:30"), SessionMessageRole.PROMPT, "周报刚交完了"),
            SessionMessage(3, at("9:31"), SessionMessageRole.COMPLETION, "收到。"),
        ),
    )
    calls = {"count": 0, "reply": ((1, "已做"),)}
    on_tree_flag = {"published": False}

    class _DynamicTree:
        def list_day_addresses(self, kind: BehaviorKind, _day: date) -> tuple[Any, ...]:
            if kind is BehaviorKind.OCCURRENCE and on_tree_flag["published"]:
                return (type("Addr", (), {"started_at": t_tree.instructed_at})(),)
            return ()

    async def describe_tree(turn: SessionTurn, pending: Any = ()) -> Any:
        del turn, pending
        calls["count"] += 1
        return type(
            "Described",
            (),
            {"description": TurnDescription("写周报", "提交周报", "完成", ("提交",), responses=calls["reply"]), "validation_attempts": 1},
        )()

    lane_r, stores_r = _make_lane(
        tmp_path / "l_tree", describe=describe_tree, reminders=build_session_reminders(run_r), tree=_DynamicTree()
    )
    handler_r = TurnHandler(lane_r)
    item_r = RetryItem(
        retry_id(RetryKind.TURN, t_tree.key), RetryKind.TURN, RetryCause.UNAVAILABLE, DAY, at("9:32"), encode_turn(t_tree)
    )
    assert asyncio.run(handler_r.attempt(item_r)) is Attempt.RECOVERED
    assert calls["count"] == 1
    assert run_r.store.claims()["r-tree"]["staged"] != []
    # 模拟归约落树并按 runner._release 删除判断，随后在 recovered() 之前进程崩溃
    on_tree_flag["published"] = True
    for raw in stores_r.judgements.list():
        stores_r.judgements.discard(raw["judgement_id"])
    # 进程重启后重跑 attempt：即使模型若被重调会返回空 responses，也绝不重调模型、绝不清除原暂存「已做」
    calls["reply"] = ()
    assert asyncio.run(handler_r.attempt(item_r)) is Attempt.RECOVERED
    assert calls["count"] == 1
    assert run_r.store.claims()["r-tree"]["staged"] != []
    assert handler_r.recovered(item_r) is True
    assert run_r.store.claims()["r-tree"]["staged"] == []
    assert any(r["source"] == "model" and r["polarity"] == "已做" for r in run_r.store.claims()["r-tree"]["responses"])


def test_expired_lease_same_segment_reissues_for_active_host_and_pending_behavior_defers_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1) 同一段内 Session A 领走 r1 后 30 分钟租约过期仍未问出 → 下轮刷新签发新 r2（重复刷新复用未领 r2 不暴涨），
       当前在用的 Session B 可正常领走 r2 并完成转写实证问出；
    2) ``Runtime.claim_reminders`` 在会话源存在在途 ``BEHAVIOR_SESSION`` 分析任务时返回空缓一轮，仅 ``MEMORY`` 在途照常发放。"""

    from habitus.conversation.source.coordinator import ConversationSourcePendingDelivery
    from habitus.conversation.source.receipt import ConversationSourceConsumer
    from tests.unit.runtime.daytime_site import DaytimeSite

    # 1) 同一段租约过期释放重签 r2 给当前活跃宿主
    run, clock = _outlet(tmp_path / "reissue", at("9:00"))
    opp = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:00"), at("8:30"), daily_limit=1)
    assert run.publish_opportunities("session", [opp], now=at("9:00")) == 1
    (first,) = run.claim("codex", "s-a", at("9:05"), 1)
    assert first.request_id == "session.20261022.s-k0005.r1"

    # 租约内（09:20）：仍沿用 r1，另一宿主 s-b 抢不走
    clock.moment = at("9:20")
    assert run.publish_opportunities("session", [opp], now=at("9:20")) == 1
    assert run.store.of("session").read_open()[0]["request_id"] == "session.20261022.s-k0005.r1"
    assert run.claim("claude-code", "s-b", at("9:21"), 1) == ()

    # 35 分钟后 r1 租约过期且未问出：同一段重新签发 r2，重复刷新复用未领 r2 不递增到 r3
    clock.moment = at("9:40")
    opp_later = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:40"), at("8:30"), daily_limit=1)
    assert run.publish_opportunities("session", [opp_later], now=at("9:40")) == 1
    assert run.store.of("session").read_open()[0]["request_id"] == "session.20261022.s-k0005.r2"
    assert run.publish_opportunities("session", [opp_later], now=at("9:40:30")) == 1
    assert run.store.of("session").read_open()[0]["request_id"] == "session.20261022.s-k0005.r2"

    # 当前在用的宿主 s-b 成功领走 r2 并问出，写 SaidLine，此后该段不再新签
    (second,) = run.claim("claude-code", "s-b", at("9:41"), 1)
    assert second.request_id == "session.20261022.s-k0005.r2"
    ask_b = _batch(
        "s-b",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:42"),
            tool_name="AskUserQuestion",
            tool_call_id="c-reissue",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="现在就做"',
            at("9:42:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-reissue",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock.moment = at("9:42:10")
    assert run.observe_envelope(_envelope_from_batch("claude_code", "s-b", ask_b, True, at("9:42:10"))) == 1
    assert [line.request_id for line in run.said["session"].read(DAY).lines] == ["session.20261022.s-k0005.r2"]
    assert run.publish_opportunities("session", [opp_later], now=at("9:43")) == 0

    # 1b) 同一宿主同一会话在 r1 租约过期后领到 r2 并问出：活跃租约优先绑定 r2，绝不因过期 r1 歧义漏记 asked
    run_same, clock_same = _outlet(tmp_path / "reissue_same", at("9:00"))
    assert run_same.publish_opportunities("session", [opp], now=at("9:00")) == 1
    assert run_same.claim("claude-code", "s-same", at("9:05"), 1)[0].request_id == "session.20261022.s-k0005.r1"
    clock_same.moment = at("9:40")
    assert run_same.publish_opportunities("session", [opp_later], now=at("9:40")) == 1
    assert run_same.claim("claude-code", "s-same", at("9:41"), 1)[0].request_id == "session.20261022.s-k0005.r2"
    ask_same = _batch(
        "s-same",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了", "options": [{"label": opt} for opt in OPTIONS]}]},
            at("9:42"),
            tool_name="AskUserQuestion",
            tool_call_id="c-same-r2",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            '"该写周报了"="这次不用"',
            at("9:42:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-same-r2",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock_same.moment = at("9:42:10")
    assert run_same.observe_envelope(_envelope_from_batch("claude_code", "s-same", ask_same, True, at("9:42:10"))) == 1
    assert run_same.store.claims()["session.20261022.s-k0005.r1"]["asked"] is None
    assert run_same.store.claims()["session.20261022.s-k0005.r2"]["asked"] is not None
    assert run_same.store.claims()["session.20261022.s-k0005.r2"]["responses"][0]["polarity"] == "负"
    assert [line.request_id for line in run_same.said["session"].read(DAY).lines] == ["session.20261022.s-k0005.r2"]
    assert run_same.publish_opportunities("session", [opp_later], now=at("9:43")) == 0

    # 2) Runtime.claim_reminders 在途 BEHAVIOR_SESSION 避让，不受 MEMORY 在途影响
    site = DaytimeSite(tmp_path / "defer")
    try:
        rt = site.runtime
        outlet = site.outlet
        outlet.clock = lambda: at("9:00")
        outlet.publish(
            "session",
            [OpenRequest("session.20261022.s-k0005.r1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")],
            now=at("9:00"),
        )
        coord = rt.components.conversation.source_coordinator
        pending_value: list[tuple[ConversationSourcePendingDelivery, ...]] = [
            (ConversationSourcePendingDelivery("src-1", ConversationSourceConsumer.BEHAVIOR_SESSION),)
        ]
        monkeypatch.setattr(type(coord), "pending_deliveries", property(lambda _self: pending_value[0]))
        assert asyncio.run(rt.claim_reminders(host="claude-code", session="s-live", at=at("9:01"), limit=1)) == ()
        # 仅 MEMORY 在途时照常发放
        pending_value[0] = (ConversationSourcePendingDelivery("src-1", ConversationSourceConsumer.MEMORY),)
        claimed = asyncio.run(rt.claim_reminders(host="claude-code", session="s-live", at=at("9:01"), limit=1))
        assert len(claimed) == 1 and claimed[0].request_id == "session.20261022.s-k0005.r1"
    finally:
        site.close()


def test_bind_tolerates_trailing_punctuation_and_prioritizes_question_id_without_false_positive(
    tmp_path: Path,
) -> None:
    """BUG-02：句末标点（？/?/。/！/~/～）与外层引号不致失配；优先按 question_id 绑定；普通提问绝不误绑。"""

    from habitus.pre.conversation.question_evidence import normalize_question_text

    for variant in (
        "该写周报了？",
        "该写周报了?",
        "该写周报了。",
        "该写周报了！",
        "该写周报了!",
        "该写周报了~",
        "该写周报了～",
        "该写周报了...",
        "「该写周报了」？",
        "“该写周报了？”",
        "  『 该写周报了 』！ ",
    ):
        assert normalize_question_text(variant) == "该写周报了", variant

    opt_dicts = [{"label": opt} for opt in OPTIONS]
    # 1) 宿主 LLM 给“该写周报了”补了问号：正常绑定、写 SaidLine、记录固定选项回应、并从轮次材料剥离
    run, clock = _outlet(tmp_path / "punct", at("9:00"))
    run.publish(
        "session", [OpenRequest("r-p1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run.claim("claude-code", "s-p", at("9:01"), 1)
    punct_batch = _batch(
        "s-p",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"question": "该写周报了？", "options": opt_dicts}]},
            at("9:02"),
            tool_name="AskUserQuestion",
            tool_call_id="c-p1",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            'Your questions have been answered: "该写周报了？"="现在就做". You can now continue.',
            at("9:02:05"),
            tool_name="AskUserQuestion",
            tool_call_id="c-p1",
            tool_status=ConversationToolResultStatus.UNKNOWN,
        ),
    )
    clock.moment = at("9:02:10")
    assert run.observe_envelope(_envelope_from_batch("claude_code", "s-p", punct_batch, True, at("9:02:10"))) == 1
    assert [line.request_id for line in run.said["session"].read(DAY).lines] == ["r-p1"]
    assert run.store.claims()["r-p1"]["responses"][0]["polarity"] == "正"
    assert run.answered_questions(frozenset({"c-p1"}), at("9:03"), conversation_id="s-p") == frozenset(
        {("c-p1", 0, "该写周报了？", None)}
    )

    # 2) question_id 精确命中 request_id（带 >=2 个固定选项）优先绑定；不带固定选项的普通提问即使撞 id 也拒绑
    run_id, clock_id = _outlet(tmp_path / "by_id", at("9:00"))
    run_id.publish(
        "session",
        [OpenRequest("session.20261022.s-k0005.r1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")],
        now=at("9:00"),
    )
    run_id.claim("codex", "s-id", at("9:01"), 1)
    no_fixed_batch = _batch(
        "s-id",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {
                "questions": [
                    {
                        "id": "session.20261022.s-k0005.r1",
                        "question": "要不要合分支？",
                        "options": [{"label": "要"}, {"label": "不要"}],
                    }
                ]
            },
            at("9:02"),
            tool_name="request_user_input",
            tool_call_id="c-no-fixed",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            json.dumps({"answers": {"session.20261022.s-k0005.r1": {"answers": ["要"]}}}, ensure_ascii=False),
            at("9:02:05"),
            tool_name="request_user_input",
            tool_call_id="c-no-fixed",
            tool_status=ConversationToolResultStatus.COMPLETED,
        ),
    )
    clock_id.moment = at("9:02:10")
    assert run_id.observe_envelope(_envelope_from_batch("codex_rollout", "s-id", no_fixed_batch, True, at("9:02:10"))) == 0

    with_id_batch = _batch(
        "s-id",
        _msg(
            2,
            ConversationMessageRole.TOOL_CALL,
            {
                "questions": [
                    {
                        "id": "session.20261022.s-k0005.r1",
                        "question": "提醒一下：该写周报了吗？",
                        "options": opt_dicts,
                    }
                ]
            },
            at("9:03"),
            tool_name="request_user_input",
            tool_call_id="c-with-id",
        ),
        _msg(
            3,
            ConversationMessageRole.TOOL_RESULT,
            json.dumps({"answers": {"session.20261022.s-k0005.r1": {"answers": ["这次不用"]}}}, ensure_ascii=False),
            at("9:03:05"),
            tool_name="request_user_input",
            tool_call_id="c-with-id",
            tool_status=ConversationToolResultStatus.UNKNOWN,
        ),
    )
    clock_id.moment = at("9:03:10")
    assert run_id.observe_envelope(_envelope_from_batch("codex_rollout", "s-id", with_id_batch, True, at("9:03:10"), delivery_tag="d2")) == 1
    assert run_id.store.claims()["session.20261022.s-k0005.r1"]["responses"][0]["polarity"] == "负"


def test_cancelled_question_excluded_from_user_speech_and_unknown_error_not_displayed(tmp_path: Path) -> None:
    """BUG-15②③：Codex CANCELLED 提问结果保留为失败工具事实、排除出用户作答与 last_said_at；
    UNKNOWN 状态下的任意报错/取消文本不再误判为 displayed=True。"""

    from habitus.behavior.fusion.lanes.session.material import ANSWER_PREFIX, render_turn
    from habitus.pre.conversation.question_evidence import BoundQuestion, extract_question_answers

    # 1) session_turns：CANCELLED 提问结果不翻成 PROMPT，不推进 last_said_at
    cancelled_batch = _batch(
        "s-cancel",
        _msg(0, ConversationMessageRole.PROMPT, "帮我看下脚本", at("9:00")),
        _msg(
            1,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"id": "q1", "question": "该写周报了", "options": [{"label": o} for o in OPTIONS]}]},
            at("9:01"),
            tool_name="request_user_input",
            tool_call_id="c-cancel",
        ),
        _msg(
            2,
            ConversationMessageRole.TOOL_RESULT,
            "request_user_input was cancelled before receiving a response",
            at("9:05"),
            tool_name="request_user_input",
            tool_call_id="c-cancel",
            tool_status=ConversationToolResultStatus.CANCELLED,
        ),
        _msg(3, ConversationMessageRole.COMPLETION, "好的，先继续看脚本。", at("9:06")),
    )
    env = _envelope_from_batch("codex_rollout", "s-cancel", cancelled_batch, True, at("9:06:05"))
    (turn,) = session_turns(env)
    assert [m.role for m in turn.messages] == [
        SessionMessageRole.PROMPT,
        SessionMessageRole.TOOL_CALL,
        SessionMessageRole.TOOL_RESULT,
        SessionMessageRole.COMPLETION,
    ]
    assert turn.messages[2].failed is True
    assert turn.last_said_at == at("9:00")  # 绝不被 09:05 的取消工具结果污染
    rendered = render_turn(turn)
    assert ANSWER_PREFIX not in rendered
    assert "→ 失败：request_user_input was cancelled" in rendered

    # 2) question_evidence：UNKNOWN 状态遇到任意报错文本/空作答不再误判 displayed=True
    q = (BoundQuestion(0, "该写周报了", "q1", OPTIONS),)
    for bad_payload in (
        "request_user_input was cancelled before receiving a response",
        "Error: tool execution timed out",
        '{"error": "cancelled"}',
        '{"answers": {}}',
        '{"answers": {"q1": {"answers": []}}}',
        '{"answers": [{"id": "q1", "selected": [], "custom": ""}]}',
        "null",
        "",
    ):
        outcomes = extract_question_answers("codex_rollout", q, bad_payload, ConversationToolResultStatus.UNKNOWN)
        assert outcomes[0].displayed is False, bad_payload

    for bad_async in ("Error: enqueue failed", '{"error": "cancelled"}', "{}", "null"):
        outcomes = extract_question_answers(
            "codex_rollout", q, bad_async, ConversationToolResultStatus.UNKNOWN, replies_later=True
        )
        assert outcomes[0].displayed is False, bad_async

    # 端到端 observe_envelope：UNKNOWN + 报错文本绝不标 asked、不写 SaidLine、并清理死绑定
    run, clock = _outlet(tmp_path / "unk_err", at("9:00"))
    run.publish(
        "session", [OpenRequest("r-unk", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")], now=at("9:00")
    )
    run.claim("codex", "s-unk", at("9:01"), 1)
    err_batch = _batch(
        "s-unk",
        _msg(
            0,
            ConversationMessageRole.TOOL_CALL,
            {"questions": [{"id": "q1", "question": "该写周报了", "options": [{"label": o} for o in OPTIONS]}]},
            at("9:02"),
            tool_name="request_user_input",
            tool_call_id="c-unk",
        ),
        _msg(
            1,
            ConversationMessageRole.TOOL_RESULT,
            "request_user_input was cancelled before receiving a response",
            at("9:02:05"),
            tool_name="request_user_input",
            tool_call_id="c-unk",
            tool_status=ConversationToolResultStatus.UNKNOWN,
        ),
    )
    clock.moment = at("9:02:10")
    run.observe_envelope(_envelope_from_batch("codex_rollout", "s-unk", err_batch, True, at("9:02:10")))
    assert run.store.claims()["r-unk"]["asked"] is None
    assert run.store.claims()["r-unk"]["bindings"] == []
    assert run.said["session"].read(DAY).lines == ()


def test_claim_reminders_isolates_by_session_and_emits_deferral_observability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """BUG-08：无关会话在途 BEHAVIOR_SESSION 不挡目标会话领取；目标会话自身在途时按归一会话隔离拦截并记日志与指标。"""

    import logging

    from habitus.conversation.source.coordinator import ConversationSourcePendingDelivery
    from habitus.conversation.source.receipt import ConversationSourceConsumer
    from tests.unit.runtime.daytime_site import DaytimeSite

    site = DaytimeSite(tmp_path / "iso")
    try:
        rt = site.runtime
        outlet = site.outlet
        outlet.clock = lambda: at("9:00")
        outlet.publish(
            "session",
            [OpenRequest("session.20261022.s-k0005.r1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session")],
            now=at("9:00"),
        )
        coord = rt.components.conversation.source_coordinator
        pending_value: list[tuple[ConversationSourcePendingDelivery, ...]] = [
            (ConversationSourcePendingDelivery("src-other", ConversationSourceConsumer.BEHAVIOR_SESSION, "s-other"),)
        ]
        monkeypatch.setattr(type(coord), "pending_deliveries", property(lambda _self: pending_value[0]))

        # 无关会话 s-other 在途：不挡 s-live 领取
        claimed = asyncio.run(rt.claim_reminders(host="claude-code", session="s-live", at=at("9:01"), limit=1))
        assert len(claimed) == 1 and claimed[0].request_id == "session.20261022.s-k0005.r1"

        # 同会话（仅大小写不同）在途：拦截并记录观测事件与结构化日志
        pending_value[0] = (
            ConversationSourcePendingDelivery("src-self-123456", ConversationSourceConsumer.BEHAVIOR_SESSION, "S-LIVE"),
            ConversationSourcePendingDelivery("src-mem", ConversationSourceConsumer.MEMORY, "s-live"),
        )
        with caplog.at_level(logging.INFO, logger="habitus.runtime.reminders"):
            deferred = asyncio.run(rt.claim_reminders(host="claude-code", session="s-live", at=at("9:02"), limit=1))
        assert deferred == ()
        events = [
            ev
            for ev in rt.components.infrastructure.observability.snapshot().recent_events
            if ev.category == "foresight" and ev.operation == "claim_deferred"
        ]
        assert len(events) == 1
        assert events[0].attributes["host"] == "claude-code"
        assert events[0].attributes["blocking_count"] == 1
        assert events[0].attributes["pending_total"] == 2
        assert any("reminder claim deferred" in rec.message and "src-self-123" in rec.message for rec in caplog.records)
    finally:
        site.close()


def test_p6_opportunities_freeze_anchor_across_refresh_lease_and_reissue(tmp_path: Path) -> None:
    """P6 保锚：未领刷新、活跃租约续领、租约过期重发全程保住首次到线 formed_at 与冻结 confidence；旧缺省记录自动补填。"""

    from habitus.foresight import ForesightError

    for bad in (float("nan"), float("inf"), -0.1, 1.2, True, False):
        with pytest.raises(ForesightError, match="confidence"):
            OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:00"), at("8:30"), 1, 1, bad)
    norm_opp = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:00"), at("8:30"), 1, 1, 1)
    assert norm_opp.confidence == 1.0 and type(norm_opp.confidence) is float

    run, clock = _outlet(tmp_path / "anchor", at("9:00"))
    opp1 = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:00"), at("8:30"), 1, 1, 0.82)
    assert run.publish_opportunities("session", [opp1], now=at("9:00")) == 1

    # 1) 未领同段刷新：live score 变为 0.61、时间推后到 9:08 → 仍保住 r1、formed_at=9:00 与 confidence=0.82
    opp_refresh = OpenOpportunity(
        "session", DAY, "s-k0005", "该写周报了（改文案）", DEADLINE, at("9:08"), at("8:30"), 1, 1, 0.61
    )
    clock.moment = at("9:08")
    assert run.publish_opportunities("session", [opp_refresh], now=at("9:08")) == 1
    row = run.store.of("session").read_open()[0]
    assert (row["request_id"], row["formed_at"], row["confidence"], row["text"]) == (
        "session.20261022.s-k0005.r1",
        at("9:00").isoformat(),
        0.82,
        "该写周报了（改文案）",
    )

    # 2) 活跃租约内刷新：自动保留原 formed_at=9:00 与 confidence=0.82，仅更新 daily_limit
    (claimed1,) = run.claim("codex", "s-a", at("9:10"), 1)
    assert claimed1.request_id == "session.20261022.s-k0005.r1"
    opp_live = OpenOpportunity("session", DAY, "s-k0005", "改不动", DEADLINE, at("9:20"), at("8:30"), 2, 1, 0.95)
    clock.moment = at("9:20")
    assert run.publish_opportunities("session", [opp_live], now=at("9:20")) == 1
    row_live = run.store.of("session").read_open()[0]
    assert (row_live["request_id"], row_live["formed_at"], row_live["confidence"], row_live["daily_limit"]) == (
        "session.20261022.s-k0005.r1",
        at("9:00").isoformat(),
        0.82,
        2,
    )

    # 3) 租约过期未问出后重签 r2：继承同段过期领取的最早首次到线 formed_at=9:00 与冻结 confidence=0.82
    clock.moment = at("9:50")
    opp_reissue = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:50"), at("8:30"), 1, 1, 0.58)
    assert run.publish_opportunities("session", [opp_reissue], now=at("9:50")) == 1
    row_r2 = run.store.of("session").read_open()[0]
    assert (row_r2["request_id"], row_r2["formed_at"], row_r2["confidence"]) == (
        "session.20261022.s-k0005.r2",
        at("9:00").isoformat(),
        0.82,
    )

    # 4) r2 未领继续刷新，live score 跳变到 0.99 → 依旧冻结在 9:00 / 0.82
    clock.moment = at("9:55")
    opp_r2_next = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:55"), at("8:30"), 1, 1, 0.99)
    assert run.publish_opportunities("session", [opp_r2_next], now=at("9:55")) == 1
    row_r2_next = run.store.of("session").read_open()[0]
    assert (row_r2_next["request_id"], row_r2_next["formed_at"], row_r2_next["confidence"]) == (
        "session.20261022.s-k0005.r2",
        at("9:00").isoformat(),
        0.82,
    )

    # 5) 兼容旧格式未领请求（confidence=None）：刷新时保住原 formed_at，并用新机会的 confidence 补填
    run_legacy, clock_legacy = _outlet(tmp_path / "legacy", at("9:00"))
    legacy_req = OpenRequest(
        "session.20261022.s-k0005.r1", "s-k0005", "该写周报了", DEADLINE, at("9:00"), 1, DAY, "session", 1
    )
    run_legacy.publish("session", [legacy_req], now=at("9:00"))
    clock_legacy.moment = at("9:10")
    opp_fill = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:10"), at("8:30"), 1, 1, 0.77)
    assert run_legacy.publish_opportunities("session", [opp_fill], now=at("9:10")) == 1
    filled = run_legacy.store.of("session").read_open()[0]
    assert (filled["request_id"], filled["formed_at"], filled["confidence"]) == (
        "session.20261022.s-k0005.r1",
        at("9:00").isoformat(),
        0.77,
    )

    # 6) 跨 3 轮过期重签且首轮为旧格式 confidence=None：r1(None) 过期 → r2(0.82) 过期 → r3(live=0.55) 保持 r1.formed_at + 0.82
    run_chain, clock_chain = _outlet(tmp_path / "chain", at("9:00"))
    run_chain.publish("session", [legacy_req], now=at("9:00"))
    (c1,) = run_chain.claim("codex", "s-1", at("9:05"), 1)
    assert c1.request_id == "session.20261022.s-k0005.r1"
    clock_chain.moment = at("9:45")
    opp_r2 = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("9:45"), at("8:30"), 1, 1, 0.82)
    assert run_chain.publish_opportunities("session", [opp_r2], now=at("9:45")) == 1
    (c2,) = run_chain.claim("codex", "s-2", at("9:46"), 1)
    assert c2.request_id == "session.20261022.s-k0005.r2"
    clock_chain.moment = at("10:30")
    opp_r3 = OpenOpportunity("session", DAY, "s-k0005", "该写周报了", DEADLINE, at("10:30"), at("8:30"), 1, 1, 0.55)
    assert run_chain.publish_opportunities("session", [opp_r3], now=at("10:30")) == 1
    row_r3 = run_chain.store.of("session").read_open()[0]
    assert (row_r3["request_id"], row_r3["formed_at"], row_r3["confidence"]) == (
        "session.20261022.s-k0005.r3",
        at("9:00").isoformat(),
        0.82,
    )
