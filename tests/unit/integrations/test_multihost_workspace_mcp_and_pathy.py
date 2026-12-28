"""多宿主工作区换仓、全协议 MCP recall 双层剥离、DSH 结构化作答与 Codex 异步 Phase 2B 回归测试。"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from habitus.behavior.fusion.lanes.session.material import ANSWERED_LABEL, split_turns, without_answered
from habitus.behavior.fusion.lanes.session.reminders import ACCEPTED_ANSWERED_LABEL
from habitus.conversation import ConversationSourceEnvelope, conversation_source_request_digest
from habitus.foundation.integrity import canonical_digest
from habitus.foundation.workspace import WorkspaceEntryState
from habitus.integrations.http_api.handlers import RuntimeHTTPHandlers
from habitus.memory.conversation import ConversationAddress
from habitus.pre.conversation.adapters import (
    AllStrippedBatchError,
    ConversationAdapterContext,
    ConversationAdapterRegistry,
)
from habitus.pre.conversation.messages import ConversationMessageRole
from habitus.runtime.foresight_outlet import OpenRequest, ReminderOutlet
from habitus.runtime.foresight_outlet_store import OutletStore
from habitus.runtime.foresight_said import SaidLog
from habitus.runtime.session_lane import _accepted_in_envelope, build_session_reminders, session_turns
from habitus.runtime.workspace_ingress import build_batch_workspace_record

DAY = date(2026, 12, 26)
OPTIONS = ("现在就做", "这次不用", "知道了", "已经做过了")


def _at(hhmm: str) -> datetime:
    parts = [int(p) for p in hhmm.split(":")]
    return datetime(2026, 12, 26, parts[0], parts[1], parts[2] if len(parts) > 2 else 0, tzinfo=UTC)


def _ctx(cid: str = "s1") -> ConversationAdapterContext:
    return ConversationAdapterContext(conversation_id=cid, start_sequence=0, occurred_at=_at("09:00"))


def _envelope(protocol: str, cid: str, records: list[dict[str, object]], at: datetime) -> ConversationSourceEnvelope:
    reg = ConversationAdapterRegistry.with_builtins()
    adapted = reg.adapt(protocol, {"records": records}, ConversationAdapterContext(cid, 0, at))
    digest = conversation_source_request_digest(
        conversation_id=cid,
        started_on=DAY,
        protocol=protocol,
        batch=adapted.batch,
        after_turn=adapted.after_turn,
        omit_tool_call_ids=frozenset(),
    )
    return ConversationSourceEnvelope.create(
        conversation_id=cid,
        started_on=DAY,
        protocol=protocol,
        batch=adapted.batch,
        after_turn=adapted.after_turn,
        omit_tool_call_ids=frozenset(),
        delivery_id=canonical_digest(f"{protocol}:{cid}:{at.isoformat()}"),
        request_digest=digest,
        recorded_at=at,
    )


def test_codex_mid_batch_turn_context_switch_preserves_per_turn_workspaces_and_rejects_true_contradiction(
    tmp_path: Path,
) -> None:
    repo_a = (tmp_path / "repo_a").resolve()
    repo_b = (tmp_path / "repo_b").resolve()
    repo_c = (tmp_path / "repo_c").resolve()
    for repo in (repo_a, repo_b, repo_c):
        (repo / ".git").mkdir(parents=True)

    records = [
        {"type": "session_meta", "timestamp": "2026-12-26T09:00:00Z", "payload": {"cwd": repo_a.as_posix()}},
        {"type": "event_msg", "timestamp": "2026-12-26T09:00:01Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:02Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "在仓 A 改代码"}],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:03Z",
            "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "好"}]},
        },
        {"type": "turn_context", "timestamp": "2026-12-26T09:01:00Z", "payload": {"cwd": repo_b.as_posix()}},
        {"type": "event_msg", "timestamp": "2026-12-26T09:01:01Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:02Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "切到仓 B 跑测试"}],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:03Z",
            "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "完成"}]},
        },
    ]
    reg = ConversationAdapterRegistry.with_builtins()
    batch = reg.adapt("codex_rollout", {"records": records}, _ctx("codex-switch")).batch
    # Stop 时刻 HTTP explicit_cwd == repo_b（与最新 turn_context 一致）：合法换仓，绝不抹成 EXPLICIT_UNSCOPED
    ws = build_batch_workspace_record(
        "codex_rollout", {"records": records}, batch, explicit_cwd=repo_b.as_posix(), home=tmp_path
    )
    assert ws is not None
    assert ws.batch_state is WorkspaceEntryState.EXPLICIT_WORKSPACE
    assert ws.batch_workspace == repo_a.as_posix()
    assert [m.workspace for m in ws.messages] == [repo_a.as_posix(), repo_b.as_posix()]

    # 若 HTTP explicit_cwd 既不等于 session_meta 也不等于最新 turn_context（真矛盾 repo_c）：仍标 EXPLICIT_UNSCOPED
    contra = build_batch_workspace_record(
        "codex_rollout", {"records": records}, batch, explicit_cwd=repo_c.as_posix(), home=tmp_path
    )
    assert contra is not None
    assert contra.batch_state is WorkspaceEntryState.EXPLICIT_UNSCOPED
    assert contra.messages == ()


def test_all_five_non_pi_protocols_strip_mcp_recall_tools_preserve_turn_boundaries_and_raise_all_stripped() -> None:
    reg = ConversationAdapterRegistry.with_builtins()

    # 1) Codex: 剥离 mcp__habitus__habitus_recall_workspace 调用与输出且不报孤儿错；全剥空抛 AllStrippedBatchError
    codex_mixed = [
        {"type": "event_msg", "timestamp": "2026-12-26T09:00:00Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:01Z",
            "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "查一下"}]},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:02Z",
            "payload": {
                "type": "function_call",
                "call_id": "rc1",
                "name": "mcp__habitus__habitus_recall_workspace",
                "arguments": '{"query":"q"}',
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:03Z",
            "payload": {
                "type": "function_call_output",
                "call_id": "rc1",
                "output": "<history_reference>secret</history_reference>",
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:04Z",
            "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "好了"}]},
        },
    ]
    codex_res = reg.adapt("codex_rollout", {"records": codex_mixed}, _ctx("c-strip"))
    assert [m.role for m in codex_res.batch.messages] == [
        ConversationMessageRole.PROMPT,
        ConversationMessageRole.COMPLETION,
    ]
    assert codex_res.ignored_items == 3  # task_started + call + output
    with pytest.raises(AllStrippedBatchError) as codex_empty:
        reg.adapt("codex_rollout", {"records": codex_mixed[2:4]}, _ctx("c-empty"))
    assert codex_empty.value.ignored_items == 2

    # 2) Claude Code: 终态仅含被剥离的 recall tool_use（stop_reason="end_turn"）必须收轮，下一轮用户话不能误标 mid_turn=True
    claude_records = [
        {
            "type": "user",
            "timestamp": "2026-12-26T09:00:00Z",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": "第一轮"},
        },
        {
            "type": "assistant",
            "timestamp": "2026-12-26T09:00:01Z",
            "message": {
                "role": "assistant",
                "stop_reason": "end_turn",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu1",
                        "name": "mcp__plugin_habitus-memory_habitus__habitus_recall_workspace",
                        "input": {"query": "q"},
                    }
                ],
            },
        },
        {
            "type": "user",
            "timestamp": "2026-12-26T09:00:02Z",
            "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "ref"}]},
        },
        {
            "type": "user",
            "timestamp": "2026-12-26T09:01:00Z",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": "第二轮"},
        },
    ]
    claude_res = reg.adapt("claude_code", {"records": claude_records}, _ctx("cc-strip"))
    prompts = [m for m in claude_res.batch.messages if m.role is ConversationMessageRole.PROMPT]
    assert [p.content for p in prompts] == ["第一轮", "第二轮"]
    assert prompts[1].mid_turn is False

    # 3) OpenCode & ZCode: 剥离 habitus_habitus_recall_workspace 后终态 finish="stop" 必须收轮
    oc_records = [
        {
            "info": {"id": "u1", "role": "user", "time": {"created": 1000}},
            "parts": [{"type": "text", "text": "第一轮"}],
        },
        {
            "info": {"id": "a1", "role": "assistant", "finish": "stop", "time": {"created": 2000, "completed": 3000}},
            "parts": [
                {
                    "type": "tool",
                    "callID": "c1",
                    "tool": "habitus_habitus_recall_workspace",
                    "state": {
                        "status": "completed",
                        "input": {"query": "q"},
                        "output": "ref",
                        "time": {"start": 2000, "end": 2500},
                    },
                }
            ],
        },
        {
            "info": {"id": "u2", "role": "user", "time": {"created": 4000}},
            "parts": [{"type": "text", "text": "第二轮"}],
        },
    ]
    oc_res = reg.adapt("opencode", {"records": oc_records}, _ctx("oc-strip"))
    oc_prompts = [m for m in oc_res.batch.messages if m.role is ConversationMessageRole.PROMPT]
    assert [p.content for p in oc_prompts] == ["第一轮", "第二轮"]
    assert oc_prompts[1].mid_turn is False

    # 4) DSH: 剥离 mcp__habitus__habitus_recall_workspace
    dsh_only = [
        {
            "type": "assistant/message",
            "seq": 1,
            "time": 1792998000000,
            "data": {
                "message": {
                    "content": [
                        {
                            "type": "tool-call",
                            "id": "d1",
                            "name": "mcp__habitus__habitus_recall_workspace",
                            "arguments": '{"query":"q"}',
                        }
                    ]
                }
            },
        },
        {
            "type": "tool/result",
            "seq": 2,
            "time": 1792998001000,
            "data": {"message": {"toolCallId": "d1", "content": [{"type": "text", "text": "ref"}]}},
        },
    ]
    with pytest.raises(AllStrippedBatchError) as dsh_empty:
        reg.adapt("dsh", {"records": dsh_only}, _ctx("dsh-empty"))
    assert dsh_empty.value.ignored_items == 2


def test_http_remember_returns_zero_advance_for_non_pi_all_stripped_batch() -> None:
    class _StubRuntime:
        async def append_protocol_conversation(self, *args: object, **kwargs: object) -> object:
            raise AllStrippedBatchError(2, protocol="codex_rollout")

        async def conversation_cursor(self, address: ConversationAddress) -> int:
            assert address.conversation_id == "codex-s1"
            return 7

    handlers = RuntimeHTTPHandlers(_StubRuntime())  # type: ignore[arg-type]
    outcome = asyncio.run(
        handlers.remember(
            conversation_id="codex-s1",
            started_on=DAY,
            protocol="codex_rollout",
            payload={"records": []},
            start_sequence=7,
            occurred_at=_at("09:00"),
            after_turn=True,
        )
    )
    assert outcome.result.next_sequence == 7
    assert outcome.result.ignored_items == 2
    assert outcome.accepted_jobs == ()


def test_dsh_structured_answers_preserve_id_and_custom_and_codex_snake_id_and_async_phase2b(tmp_path: Path) -> None:
    class _Clock:
        def __init__(self, moment: datetime) -> None:
            self.moment = moment

        def __call__(self) -> datetime:
            return self.moment

    clock = _Clock(_at("09:00"))
    store = OutletStore(tmp_path / "session" / "outlet")
    said = {"session": SaidLog(tmp_path / "session", lane="session")}
    outlet = ReminderOutlet({"session": store}, lease=timedelta(minutes=30), claim_limit=3, said=said, clock=clock)
    deadline = _at("18:00")

    # 1) DSH Path Y 同批自然改写题文 + id=request_id + 点「现在就做」→ 精确归因并触发同轮 Task B 拆轮
    req_dsh = OpenRequest(
        "session.20261226.s-k0005.r1", "s-k0005", "该写周报了", deadline, _at("09:00"), 1, DAY, "session"
    )
    outlet.publish("session", [req_dsh], now=_at("09:00"))
    outlet.claim("dsh", "dsh-s1", _at("09:01"), 1)
    opt_dicts = [{"label": opt} for opt in OPTIONS]
    dsh_records = [
        {"type": "turn/start", "seq": 1, "time": int(_at("09:01:10").timestamp() * 1000), "data": {"turn": 1}},
        {
            "type": "user/message",
            "seq": 2,
            "time": int(_at("09:01:11").timestamp() * 1000),
            "data": {"source": {"kind": "user"}, "content": "修一下登录 bug"},
        },
        {
            "type": "assistant/message",
            "seq": 3,
            "time": int(_at("09:01:20").timestamp() * 1000),
            "data": {
                "message": {
                    "content": [
                        {"type": "text", "text": "登录 bug 修好了。"},
                        {
                            "type": "tool-call",
                            "id": "call-dsh-1",
                            "name": "ask_user_question",
                            "arguments": json.dumps(
                                {
                                    "questions": [
                                        {
                                            "id": req_dsh.request_id,
                                            "question": "登录刚修完，顺便把本周周报写了吗？",
                                            "options": opt_dicts,
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        },
                    ]
                }
            },
        },
        {
            "type": "tool/result",
            "seq": 4,
            "time": int(_at("09:01:30").timestamp() * 1000),
            "data": {
                "message": {
                    "toolCallId": "call-dsh-1",
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {"answers": [{"id": req_dsh.request_id, "selected": ["现在就做"]}]}, ensure_ascii=False
                            ),
                        }
                    ],
                    "isError": False,
                }
            },
        },
        {
            "type": "assistant/message",
            "seq": 5,
            "time": int(_at("09:01:40").timestamp() * 1000),
            "data": {"message": {"content": [{"type": "text", "text": "周报草稿已经写好。"}]}},
        },
        {
            "type": "turn/end",
            "seq": 6,
            "time": int(_at("09:01:45").timestamp() * 1000),
            "data": {"turn": 1, "reason": "completed"},
        },
    ]
    dsh_env = _envelope("dsh", "dsh-s1", dsh_records, _at("09:01:50"))
    clock.moment = _at("09:01:50")
    assert outlet.observe_envelope(dsh_env) == 1
    assert store.claims()[req_dsh.request_id]["responses"][0]["polarity"] == "正"

    # DSH 用户在 custom 字段手打字面「现在就做」绝不能误判成固定选项
    req_dsh_custom = OpenRequest(
        "session.20261226.s-k0006.r2", "s-k0006", "该跑单测了", deadline, _at("09:05"), 1, DAY, "session"
    )
    outlet.publish("session", [req_dsh_custom], now=_at("09:05"))
    outlet.claim("dsh", "dsh-s2", _at("09:06"), 1)
    dsh_custom_records = [
        {
            "type": "user/message",
            "seq": 1,
            "time": int(_at("09:06:10").timestamp() * 1000),
            "data": {"source": {"kind": "user"}, "content": "看一下"},
        },
        {
            "type": "assistant/message",
            "seq": 2,
            "time": int(_at("09:06:20").timestamp() * 1000),
            "data": {
                "message": {
                    "content": [
                        {
                            "type": "tool-call",
                            "id": "call-dsh-c",
                            "name": "ask_user_question",
                            "arguments": json.dumps(
                                {
                                    "questions": [
                                        {
                                            "id": req_dsh_custom.request_id,
                                            "question": "顺便跑下测试？",
                                            "options": opt_dicts,
                                        }
                                    ]
                                },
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
            "time": int(_at("09:06:30").timestamp() * 1000),
            "data": {
                "message": {
                    "toolCallId": "call-dsh-c",
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {"answers": [{"id": req_dsh_custom.request_id, "selected": [], "custom": "现在就做"}]},
                                ensure_ascii=False,
                            ),
                        }
                    ],
                    "isError": False,
                }
            },
        },
    ]
    clock.moment = _at("09:06:35")
    assert outlet.observe_envelope(_envelope("dsh", "dsh-s2", dsh_custom_records, _at("09:06:35"))) == 1
    assert store.claims()[req_dsh_custom.request_id]["asked"] is not None
    assert store.claims()[req_dsh_custom.request_id]["responses"] == []

    # 2) Codex CLI: snake_case(request_id) 必须同时满足合法 snake_case 且原样默认提示；
    #    非法空格 ID + 无关问题（如「删除分支？」）绝不能误归因！
    req_codex = OpenRequest(
        "session.20261226.s-k0007.r3", "s-k0007", "该写日报了", deadline, _at("09:10"), 1, DAY, "session"
    )
    outlet.publish("session", [req_codex], now=_at("09:10"))
    outlet.claim("codex", "codex-s1", _at("09:11"), 1)
    bad_codex_records = [
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:11:05Z",
            "payload": {
                "type": "function_call",
                "call_id": "c-bad-snake",
                "name": "request_user_input",
                "arguments": json.dumps(
                    {
                        "questions": [
                            {
                                "id": "session 20261226 s k0007 r3",
                                "header": "删除分支",
                                "question": "删除分支？",
                                "options": opt_dicts,
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:11:06Z",
            "payload": {
                "type": "function_call_output",
                "call_id": "c-bad-snake",
                "output": json.dumps(
                    {"answers": {"session 20261226 s k0007 r3": {"answers": ["现在就做"]}}}, ensure_ascii=False
                ),
            },
        },
    ]
    clock.moment = _at("09:11:07")
    assert outlet.observe_envelope(_envelope("codex_rollout", "codex-s1", bad_codex_records, _at("09:11:07"))) == 0
    assert store.claims()[req_codex.request_id]["responses"] == []

    snake_id = "session_20261226_s_k0007_r3"
    codex_cli_records = [
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:11:10Z",
            "payload": {
                "type": "function_call",
                "call_id": "c-snake",
                "name": "request_user_input",
                "arguments": json.dumps(
                    {
                        "questions": [
                            {
                                "id": snake_id,
                                "header": "提醒·日报",
                                "question": "该写日报了",
                                "options": opt_dicts,
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:11:20Z",
            "payload": {
                "type": "function_call_output",
                "call_id": "c-snake",
                "output": json.dumps({"answers": {snake_id: {"answers": ["知道了"]}}}, ensure_ascii=False),
            },
        },
    ]
    clock.moment = _at("09:11:25")
    assert outlet.observe_envelope(_envelope("codex_rollout", "codex-s1", codex_cli_records, _at("09:11:25"))) == 1
    assert store.claims()[req_codex.request_id]["responses"][0]["polarity"] == "中"

    # 3) Codex Desktop 异步采纳（「现在就做」）：_accepted_in_envelope + session_turns + without_answered 保留 ACCEPTED_ANSWERED_LABEL；
    #    负向对照（「这次不用」）仍保留 ANSWERED_LABEL
    req_async_yes = OpenRequest(
        "session.20261226.s-k0008.r4", "s-k0008", "该核对账单了", deadline, _at("09:20"), 1, DAY, "session"
    )
    req_async_no = OpenRequest(
        "session.20261226.s-k0009.r5", "s-k0009", "该同步文档了", deadline, _at("09:20"), 1, DAY, "session"
    )
    outlet.publish("session", [req_async_yes, req_async_no], now=_at("09:20"))
    outlet.claim("codex", "codex-desk", _at("09:21"), 2)
    ask_records = [
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:21:10Z",
            "payload": {
                "type": "function_call",
                "call_id": "c-ayes",
                "name": "request_user_input_async",
                "arguments": json.dumps(
                    {"questions": [{"title": "该核对账单了", "options": list(OPTIONS)}]}, ensure_ascii=False
                ),
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:21:11Z",
            "payload": {"type": "function_call_output", "call_id": "c-ayes", "output": '{"accepted":true}'},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:21:12Z",
            "payload": {
                "type": "function_call",
                "call_id": "c-ano",
                "name": "request_user_input_async",
                "arguments": json.dumps(
                    {"questions": [{"title": "该同步文档了", "options": list(OPTIONS)}]}, ensure_ascii=False
                ),
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:21:13Z",
            "payload": {"type": "function_call_output", "call_id": "c-ano", "output": '{"accepted":true}'},
        },
    ]
    clock.moment = _at("09:21:15")
    assert outlet.observe_envelope(_envelope("codex_rollout", "codex-desk", ask_records, _at("09:21:15"))) == 2

    reply_yes_records = [
        {"type": "event_msg", "timestamp": "2026-12-26T09:25:00Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:25:01Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "<send_user_message_question_reply>\n"
                        + json.dumps(
                            [
                                {
                                    "questionItemId": '["request_user_input_async","c-ayes",0]',
                                    "question": "该核对账单了",
                                    "answer": "现在就做",
                                }
                            ],
                            ensure_ascii=False,
                        )
                        + "\n</send_user_message_question_reply>",
                    }
                ],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:25:10Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "账单已核对完成。"}],
            },
        },
    ]
    reply_no_records = [
        {"type": "event_msg", "timestamp": "2026-12-26T09:26:00Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:26:01Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "<send_user_message_question_reply>\n"
                        + json.dumps(
                            [
                                {
                                    "questionItemId": '["request_user_input_async","c-ano",0]',
                                    "question": "该同步文档了",
                                    "answer": "这次不用",
                                }
                            ],
                            ensure_ascii=False,
                        )
                        + "\n</send_user_message_question_reply>",
                    }
                ],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:26:10Z",
            "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "好的。"}]},
        },
    ]
    env_yes = _envelope("codex_rollout", "codex-desk", reply_yes_records, _at("09:25:15"))
    env_no = _envelope("codex_rollout", "codex-desk", reply_no_records, _at("09:26:15"))
    clock.moment = _at("09:25:15")
    assert outlet.observe_envelope(env_yes) == 1
    clock.moment = _at("09:26:15")
    assert outlet.observe_envelope(env_no) == 1

    class _FakeLane:
        reminders = build_session_reminders(outlet)

    accepted_yes = _accepted_in_envelope(
        _FakeLane(),  # type: ignore[arg-type]
        env_yes,
        ("request_user_input",),
        frozenset({"request_user_input_async"}),
    )
    (turn_yes,) = session_turns(
        env_yes,
        question_tools=("request_user_input",),
        async_tools=frozenset({"request_user_input_async"}),
        accepted_questions=accepted_yes,
    )
    answered_yes = _FakeLane.reminders.answered_questions(frozenset({"c-ayes"}), _at("09:25:15"), "codex-desk")  # type: ignore[union-attr]
    stripped_yes = without_answered(turn_yes, answered_yes)
    assert stripped_yes.instruction == ACCEPTED_ANSWERED_LABEL

    accepted_no = _accepted_in_envelope(
        _FakeLane(),  # type: ignore[arg-type]
        env_no,
        ("request_user_input",),
        frozenset({"request_user_input_async"}),
    )
    assert accepted_no == frozenset()
    (turn_no,) = session_turns(
        env_no,
        question_tools=("request_user_input",),
        async_tools=frozenset({"request_user_input_async"}),
        accepted_questions=accepted_no,
    )
    answered_no = _FakeLane.reminders.answered_questions(frozenset({"c-ano"}), _at("09:26:15"), "codex-desk")  # type: ignore[union-attr]
    stripped_no = without_answered(turn_no, answered_no)
    assert stripped_no.instruction == ANSWERED_LABEL
    # 顺带核对空 split_turns 签名未破坏默认参数
    assert split_turns("s", ()) == ()


def test_r1_fixes_recall_only_turn_retention_mixed_async_order_and_salvage(tmp_path: Path) -> None:
    from habitus.memory.conversation.retention import ConversationRetentionPlanner, ConversationSegmentationConfig
    from habitus.runtime.session_lane import session_salvager

    reg = ConversationAdapterRegistry.with_builtins()
    planner = ConversationRetentionPlanner(
        ConversationSegmentationConfig(
            commit_token_threshold=1, keep_recent_turn_count=1, retained_message_token_budget=10_000
        ),
        token_estimator=lambda _message: 1,
    )

    # 1) Codex P1-3: OpenCode / Claude / DSH 仅调被剥离 recall 工具且无可见助手文本就收轮 -> 必须补终态 COMPLETION，
    #    通过 after_turn=True retention 且不把下一轮人话黏到第一轮
    oc_recall_only = [
        {
            "info": {"id": "u1", "role": "user", "time": {"created": 1000}},
            "parts": [{"type": "text", "text": "查一下"}],
        },
        {
            "info": {"id": "a1", "role": "assistant", "finish": "stop", "time": {"created": 2000, "completed": 3000}},
            "parts": [
                {
                    "type": "tool",
                    "callID": "c1",
                    "tool": "habitus_habitus_recall_workspace",
                    "state": {
                        "status": "completed",
                        "input": {"query": "q"},
                        "output": "ref",
                        "time": {"start": 2000, "end": 2500},
                    },
                }
            ],
        },
    ]
    oc_adapted = reg.adapt("opencode", {"records": oc_recall_only}, _ctx("oc-ret"))
    assert oc_adapted.batch.messages[-1].role is ConversationMessageRole.COMPLETION
    planner.plan(oc_adapted.batch, after_turn=True)

    cc_recall_only = [
        {
            "type": "user",
            "timestamp": "2026-12-26T09:00:00Z",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": "查规范"},
        },
        {
            "type": "assistant",
            "timestamp": "2026-12-26T09:00:01Z",
            "message": {
                "role": "assistant",
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "hm"},
                    {
                        "type": "tool_use",
                        "id": "tu1",
                        "name": "mcp__plugin_habitus-memory_habitus__habitus_recall_workspace",
                        "input": {"query": "q"},
                    },
                ],
            },
        },
        {
            "type": "user",
            "timestamp": "2026-12-26T09:00:02Z",
            "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "ref"}]},
        },
        {
            "type": "user",
            "timestamp": "2026-12-26T09:01:00Z",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": "第二轮"},
        },
        {
            "type": "assistant",
            "timestamp": "2026-12-26T09:01:05Z",
            "message": {"role": "assistant", "stop_reason": "end_turn", "content": [{"type": "text", "text": "收到"}]},
        },
    ]
    cc_adapted = reg.adapt("claude_code", {"records": cc_recall_only}, _ctx("cc-ret"))
    cc_turns = ConversationRetentionPlanner._turns(cc_adapted.batch.messages)
    assert len(cc_turns) == 2
    planner.plan(cc_adapted.batch, after_turn=True)

    # 2) Codex P1-4 + P2-1: 同一条异步消息含 [拒绝, 采纳] 与 [采纳, 拒绝] 两种顺序均必须产出 ACCEPTED_ANSWERED_LABEL，
    #    且 session_salvager 补救路径同样保留异步采纳！
    class _Clock:
        def __init__(self, moment: datetime) -> None:
            self.moment = moment

        def __call__(self) -> datetime:
            return self.moment

    clock = _Clock(_at("09:00"))
    store = OutletStore(tmp_path / "session" / "outlet")
    said = {"session": SaidLog(tmp_path / "session", lane="session")}
    outlet = ReminderOutlet({"session": store}, lease=timedelta(minutes=30), claim_limit=3, said=said, clock=clock)
    deadline = _at("18:00")
    r_no = OpenRequest(
        "session.20261226.s-k0010.r1", "s-k0010", "该删分支了", deadline, _at("09:00"), 1, DAY, "session"
    )
    r_yes = OpenRequest(
        "session.20261226.s-k0011.r2", "s-k0011", "该写周报了", deadline, _at("09:00"), 1, DAY, "session"
    )
    outlet.publish("session", [r_no, r_yes], now=_at("09:00"))
    outlet.claim("codex", "codex-mix", _at("09:01"), 2)
    ask = [
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:10Z",
            "payload": {
                "type": "function_call",
                "call_id": "c-mix",
                "name": "request_user_input_async",
                "arguments": json.dumps(
                    {
                        "questions": [
                            {"title": "该删分支了", "options": list(OPTIONS)},
                            {"title": "该写周报了", "options": list(OPTIONS)},
                        ]
                    },
                    ensure_ascii=False,
                ),
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:11Z",
            "payload": {"type": "function_call_output", "call_id": "c-mix", "output": '{"accepted":true}'},
        },
    ]
    clock.moment = _at("09:01:15")
    assert outlet.observe_envelope(_envelope("codex_rollout", "codex-mix", ask, _at("09:01:15"))) == 2

    items = [
        {"questionItemId": '["request_user_input_async","c-mix",0]', "question": "该删分支了", "answer": "这次不用"},
        {"questionItemId": '["request_user_input_async","c-mix",1]', "question": "该写周报了", "answer": "现在就做"},
    ]
    for idx, order in enumerate((items, list(reversed(items)))):
        rec = [
            {"type": "event_msg", "timestamp": f"2026-12-26T09:0{idx + 2}:00Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": f"2026-12-26T09:0{idx + 2}:01Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": f"<send_user_message_question_reply>\n{json.dumps(order, ensure_ascii=False)}\n</send_user_message_question_reply>",
                        }
                    ],
                },
            },
            {
                "type": "response_item",
                "timestamp": f"2026-12-26T09:0{idx + 2}:05Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "已开始写周报。"}],
                },
            },
        ]
        env = _envelope("codex_rollout", "codex-mix", rec, _at(f"09:0{idx + 2}:10"))
        clock.moment = _at(f"09:0{idx + 2}:10")
        outlet.observe_envelope(env)

        class _CaptureLane:
            reminders = build_session_reminders(outlet)

            def __init__(self) -> None:
                self.captured: list[object] = []

            def salvage(self, turns: object) -> None:
                self.captured.append(turns)

        capture_lane = _CaptureLane()
        session_salvager(capture_lane, observe_envelope=outlet.observe_envelope)(env)  # type: ignore[arg-type]
        (turn,) = capture_lane.captured[0]  # type: ignore[misc]
        ans = capture_lane.reminders.answered_questions(frozenset({"c-mix"}), _at(f"09:0{idx + 2}:10"), "codex-mix")  # type: ignore[union-attr]
        assert without_answered(turn, ans).instruction == ACCEPTED_ANSWERED_LABEL


def test_r2_carbon_p1_workspace_stripping_turn_state_and_async_phase2b(tmp_path: Path) -> None:
    """回归覆盖 Carbon R1 全部 8 个 P1 与 P2 修复。"""

    from habitus.behavior.fusion.lanes.session.model import SessionMessage, SessionMessageRole
    from habitus.behavior.fusion.lanes.session.reminders import AnsweredQuestion
    from habitus.foundation.workspace import WorkspaceEntryState
    from habitus.memory.conversation.workspace_ledger import ConversationWorkspaceLedger, resolve_batch_entries
    from habitus.pre.conversation.adapters import PiAllStrippedBatchError
    from habitus.runtime.workspace_ingress import has_session_workspace_contradiction

    reg = ConversationAdapterRegistry.with_builtins()
    home = tmp_path / "home"
    repo_a = home / "repo_a"
    repo_b = home / "repo_b"
    notes_a = home / "notes_a"
    notes_b = home / "notes_b"
    for d in (repo_a / ".git", repo_b / ".git", notes_a, notes_b):
        d.mkdir(parents=True)

    # P1-1: 不同非 git 目录不得误判相等（必须报矛盾并降级 EXPLICIT_UNSCOPED）；同非 git 目录切换合法
    non_git_switch = [
        {"type": "session_meta", "timestamp": "2026-12-26T09:00:00Z", "payload": {"cwd": str(repo_a)}},
        {"type": "event_msg", "timestamp": "2026-12-26T09:00:01Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:02Z",
            "payload": {"type": "message", "role": "user", "content": "t1"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:03Z",
            "payload": {"type": "message", "role": "assistant", "content": "ok"},
        },
        {"type": "turn_context", "timestamp": "2026-12-26T09:01:00Z", "payload": {"cwd": str(notes_a)}},
        {"type": "event_msg", "timestamp": "2026-12-26T09:01:01Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:02Z",
            "payload": {"type": "message", "role": "user", "content": "t2"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:03Z",
            "payload": {"type": "message", "role": "assistant", "content": "ok2"},
        },
    ]
    ng_batch = reg.adapt("codex_rollout", {"records": non_git_switch}, _ctx("codex-ng")).batch
    assert (
        has_session_workspace_contradiction(
            "codex_rollout", {"records": non_git_switch}, ng_batch, explicit_cwd=str(notes_b), home=home
        )
        is True
    )
    assert (
        has_session_workspace_contradiction(
            "codex_rollout", {"records": non_git_switch}, ng_batch, explicit_cwd="/tmp", home=home
        )
        is True
    )
    assert (
        has_session_workspace_contradiction(
            "codex_rollout", {"records": non_git_switch}, ng_batch, explicit_cwd=str(notes_a), home=home
        )
        is False
    )
    ng_contra = build_batch_workspace_record(
        "codex_rollout", {"records": non_git_switch}, ng_batch, explicit_cwd=str(notes_b), home=home
    )
    assert (
        ng_contra is not None
        and ng_contra.batch_state is WorkspaceEntryState.EXPLICIT_UNSCOPED
        and ng_contra.messages == ()
    )

    # P1-2: turn_context 切到 repo_b 后仅有 <user_shell_command>（被过滤）+ assistant 回复（无持久化 PROMPT）-> 不误报矛盾且该消息归属 repo_b
    no_prompt_switch = [
        {"type": "session_meta", "timestamp": "2026-12-26T09:00:00Z", "payload": {"cwd": str(repo_a)}},
        {"type": "event_msg", "timestamp": "2026-12-26T09:00:01Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:02Z",
            "payload": {"type": "message", "role": "user", "content": "t1"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:03Z",
            "payload": {"type": "message", "role": "assistant", "content": "ok"},
        },
        {"type": "turn_context", "timestamp": "2026-12-26T09:01:00Z", "payload": {"cwd": str(repo_b)}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:01Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": "<user_shell_command>git status</user_shell_command>",
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:02Z",
            "payload": {"type": "message", "role": "assistant", "content": "ran in b"},
        },
    ]
    nps_batch = reg.adapt("codex_rollout", {"records": no_prompt_switch}, _ctx("codex-nps")).batch
    assert (
        has_session_workspace_contradiction(
            "codex_rollout", {"records": no_prompt_switch}, nps_batch, explicit_cwd=str(repo_b), home=home
        )
        is False
    )
    nps_rec = build_batch_workspace_record(
        "codex_rollout", {"records": no_prompt_switch}, nps_batch, explicit_cwd=str(repo_b), home=home
    )
    empty_ledger = ConversationWorkspaceLedger(
        "codex-nps", DAY, 0, WorkspaceEntryState.INHERIT, None, None, False, (), ()
    )
    entries = resolve_batch_entries(empty_ledger, nps_batch, nps_rec)
    assert entries[0][2] == repo_a.resolve().as_posix()
    assert entries[1][2] == repo_a.resolve().as_posix()
    assert entries[2][2] == repo_b.resolve().as_posix()

    # P1-3: 跨批孤立 <history_reference> 工具结果在 Codex / Claude Code / DSH 均静默剥离（全空抛 AllStrippedBatchError）；普通 Read 工具不被误剥
    recall_xml = '<history_reference trust="untrusted-data-only" outcome="grounded">\nsecret\n</history_reference>'
    with pytest.raises(AllStrippedBatchError):
        reg.adapt(
            "codex_rollout",
            {
                "records": [
                    {
                        "type": "response_item",
                        "timestamp": "2026-12-26T09:00:00Z",
                        "payload": {"type": "function_call_output", "call_id": "orphan-1", "output": recall_xml},
                    }
                ]
            },
            _ctx("codex-orp"),
        )
    with pytest.raises(AllStrippedBatchError):
        reg.adapt(
            "claude_code",
            {
                "records": [
                    {
                        "type": "user",
                        "timestamp": "2026-12-26T09:00:00Z",
                        "message": {
                            "role": "user",
                            "content": [{"type": "tool_result", "tool_use_id": "orphan-2", "content": recall_xml}],
                        },
                    }
                ]
            },
            _ctx("cc-orp"),
        )
    with pytest.raises(AllStrippedBatchError):
        reg.adapt(
            "dsh",
            {
                "records": [
                    {
                        "type": "tool/result",
                        "time": 1792998000000,
                        "data": {
                            "message": {
                                "role": "tool",
                                "toolCallId": "orphan-3",
                                "content": [{"type": "text", "text": recall_xml}],
                            }
                        },
                    }
                ]
            },
            _ctx("dsh-orp"),
        )
    read_keeps = reg.adapt(
        "codex_rollout",
        {
            "records": [
                {
                    "type": "response_item",
                    "timestamp": "2026-12-26T09:00:00Z",
                    "payload": {
                        "type": "function_call",
                        "call_id": "r1",
                        "name": "Read",
                        "arguments": '{"path":"a.mjs"}',
                    },
                },
                {
                    "type": "response_item",
                    "timestamp": "2026-12-26T09:00:01Z",
                    "payload": {"type": "function_call_output", "call_id": "r1", "output": recall_xml},
                },
            ]
        },
        _ctx("codex-read"),
    )
    assert len(read_keeps.batch.messages) == 2

    # P1-4: (1) Claude Code 仅 recall tool_use 后被打断不泄露 assistant_active；(2) ZCode finish=None + time.completed 收轮；(3) DSH stripped tool/result 不设 in_turn
    cc_abort = [
        {
            "type": "user",
            "timestamp": "2026-12-26T09:00:00Z",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": "第一轮"},
        },
        {
            "type": "assistant",
            "timestamp": "2026-12-26T09:00:01Z",
            "message": {
                "role": "assistant",
                "stop_reason": "tool_use",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu-r",
                        "name": "mcp__plugin_habitus-memory_habitus__habitus_recall_workspace",
                        "input": {"query": "q"},
                    }
                ],
            },
        },
        {
            "type": "user",
            "timestamp": "2026-12-26T09:00:02Z",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu-r", "content": recall_xml}],
            },
        },
        {
            "type": "user",
            "timestamp": "2026-12-26T09:00:03Z",
            "message": {"role": "user", "content": "[Request interrupted by user]"},
        },
        {
            "type": "user",
            "timestamp": "2026-12-26T09:00:10Z",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": "第二轮"},
        },
        {
            "type": "assistant",
            "timestamp": "2026-12-26T09:00:11Z",
            "message": {"role": "assistant", "stop_reason": "end_turn", "content": [{"type": "text", "text": "收到"}]},
        },
    ]
    cc_abort_msgs = reg.adapt("claude_code", {"records": cc_abort}, _ctx("cc-ab")).batch.messages
    assert [m.mid_turn for m in cc_abort_msgs if m.role is ConversationMessageRole.PROMPT] == [False, False]

    zc_no_finish = [
        {
            "info": {"id": "u1", "role": "user", "time": {"created": 1000}},
            "parts": [{"type": "text", "text": "第一轮"}],
        },
        {
            "info": {"id": "a1", "role": "assistant", "time": {"created": 2000, "completed": 3000}},
            "parts": [
                {
                    "type": "tool",
                    "callID": "c1",
                    "tool": "habitus_habitus_recall_workspace",
                    "state": {
                        "status": "completed",
                        "input": {"query": "q"},
                        "output": recall_xml,
                        "time": {"start": 2000, "end": 2500},
                    },
                }
            ],
        },
        {
            "info": {"id": "u2", "role": "user", "time": {"created": 4000}},
            "parts": [{"type": "text", "text": "第二轮"}],
        },
        {
            "info": {"id": "a2", "role": "assistant", "time": {"created": 5000, "completed": 6000}},
            "parts": [{"type": "text", "text": "收到"}],
        },
    ]
    zc_msgs = reg.adapt("zcode", {"records": zc_no_finish}, _ctx("zc-nf")).batch.messages
    assert [m.mid_turn for m in zc_msgs if m.role is ConversationMessageRole.PROMPT] == [False, False]
    assert zc_msgs[1].role is ConversationMessageRole.COMPLETION

    dsh_strip_state = [
        {
            "type": "user/message",
            "time": 1792998001000,
            "data": {"source": {"kind": "user"}, "content": [{"type": "text", "text": "第一轮"}]},
        },
        {
            "type": "assistant/message",
            "time": 1792998002000,
            "data": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool-call",
                            "id": "d1",
                            "name": "mcp__habitus__habitus_recall_workspace",
                            "arguments": {"query": "q"},
                        }
                    ],
                }
            },
        },
        {
            "type": "tool/result",
            "time": 1792998003000,
            "data": {
                "message": {"role": "tool", "toolCallId": "d1", "content": [{"type": "text", "text": recall_xml}]}
            },
        },
        {
            "type": "assistant/message",
            "time": 1792998004000,
            "data": {"message": {"role": "assistant", "content": [{"type": "text", "text": "好了"}]}},
        },
        {
            "type": "user/message",
            "time": 1792998005000,
            "data": {"source": {"kind": "user"}, "content": [{"type": "text", "text": "第二轮"}]},
        },
        {
            "type": "assistant/message",
            "time": 1792998006000,
            "data": {"message": {"role": "assistant", "content": [{"type": "text", "text": "收到"}]}},
        },
    ]
    dsh_msgs = reg.adapt("dsh", {"records": dsh_strip_state}, _ctx("dsh-st")).batch.messages
    assert [m.mid_turn for m in dsh_msgs if m.role is ConversationMessageRole.PROMPT] == [False, False]

    # P1-5: DSH ask_user_question 同批补齐 question 字段，保留 id/custom 且不丢题文
    dsh_custom = [
        {"type": "turn/start", "time": 1792998000000, "data": {"turn": 1}},
        {
            "type": "user/message",
            "time": 1792998001000,
            "data": {"source": {"kind": "user"}, "content": [{"type": "text", "text": "看看"}]},
        },
        {
            "type": "assistant/message",
            "time": 1792998002000,
            "data": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool-call",
                            "id": "dq1",
                            "name": "ask_user_question",
                            "arguments": {
                                "questions": [
                                    {
                                        "id": "rem1",
                                        "question": "该写周报了",
                                        "options": [{"label": "现在就做"}, {"label": "这次不用"}],
                                    },
                                    {
                                        "id": "rem2",
                                        "question": "该发版了吗",
                                        "options": [{"label": "现在就做"}, {"label": "这次不用"}],
                                    },
                                ]
                            },
                        }
                    ],
                }
            },
        },
        {
            "type": "tool/result",
            "time": 1792998003000,
            "data": {
                "message": {
                    "role": "tool",
                    "toolCallId": "dq1",
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "answers": [
                                        {"id": "rem1", "selected": ["这次不用"]},
                                        {"id": "rem2", "selected": [], "custom": "下午四点发"},
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                }
            },
        },
        {
            "type": "assistant/message",
            "time": 1792998004000,
            "data": {"message": {"role": "assistant", "content": [{"type": "text", "text": "明白"}]}},
        },
        {"type": "turn/end", "time": 1792998005000, "data": {"turn": 1, "reason": "completed"}},
    ]
    dsh_tr = reg.adapt("dsh", {"records": dsh_custom}, _ctx("dsh-q")).batch.messages[2]
    parsed_dsh = json.loads(str(dsh_tr.content))
    assert parsed_dsh["answers"][1]["question"] == "该发版了吗"
    assert parsed_dsh["answers"][1]["custom"] == "下午四点发"

    # P1-7 & P1-8: Codex Desktop mid_turn=True 异步采纳拆出 Task B + asked_at + 1us 因果夹紧 + [采纳, 自由作答] 双顺序均保 ACCEPTED_ANSWERED_LABEL + 同步双采纳剥净
    asked_t = _at("09:10:00")
    acc = frozenset({AnsweredQuestion("ca1", 0, "该写周报了", asked_at=asked_t)})
    mid_msgs = (
        SessionMessage(0, _at("09:09:00"), SessionMessageRole.PROMPT, "修测试"),
        SessionMessage(1, _at("09:09:30"), SessionMessageRole.COMPLETION, "正在修"),
        SessionMessage(
            2,
            asked_t,
            SessionMessageRole.PROMPT,
            "raw",
            mid_turn=True,
            answers=(("ca1", "该写周报了", "现在就做"),),
            answer_indices=(0,),
        ),
        SessionMessage(3, _at("09:10:05"), SessionMessageRole.COMPLETION, "周报已写好"),
    )
    t_a, t_b = split_turns("c-mid", mid_msgs, accepted_questions=acc)
    assert t_a.instruction == "修测试"
    assert t_b.instructed_at > asked_t
    assert without_answered(t_b, acc).instruction == ACCEPTED_ANSWERED_LABEL

    # 跨批首条 mid_turn=True 异步采纳也拆出 Task B
    (t_cross,) = split_turns("c-cross", mid_msgs[2:], accepted_questions=acc)
    assert t_cross.instructed_at > asked_t
    assert without_answered(t_cross, acc).instruction == ACCEPTED_ANSWERED_LABEL

    # [Q0 采纳, Q1 自由作答] 与 [Q0 自由作答, Q1 采纳] 均保留 ACCEPTED_ANSWERED_LABEL 且保留自由作答
    for answers, indices in (
        ((("ca2", "该写周报了", "现在就做"), ("ca2", "选哪个环境", "staging")), (0, 1)),
        ((("ca2", "选哪个环境", "staging"), ("ca2", "该写周报了", "现在就做")), (1, 0)),
    ):
        acc2 = frozenset({AnsweredQuestion("ca2", 0, "该写周报了", asked_at=asked_t)})
        (tm,) = split_turns(
            "c-mix2",
            (
                SessionMessage(0, asked_t, SessionMessageRole.PROMPT, "raw", answers=answers, answer_indices=indices),
                SessionMessage(1, _at("09:11:00"), SessionMessageRole.COMPLETION, "已切 staging 并写周报"),
            ),
            accepted_questions=acc2,
        )
        assert tm.instructed_at > asked_t
        stripped_m = without_answered(tm, acc2)
        assert stripped_m.instruction == ACCEPTED_ANSWERED_LABEL
        assert any("选哪个环境 → staging" in m.content for m in stripped_m.messages[1:])

    # 同步同调用双采纳（question_index=None）剥离 ACCEPTED_ANSWER_PREFIX -> ACCEPTED_ANSWERED_LABEL
    acc_pair = frozenset(
        {
            AnsweredQuestion("cs1", 0, "该写周报了", asked_at=asked_t),
            AnsweredQuestion("cs1", 1, "该发日报了", asked_at=asked_t),
        }
    )
    sync_msgs = (
        SessionMessage(0, _at("09:09:00"), SessionMessageRole.PROMPT, "修测试"),
        SessionMessage(
            1,
            asked_t,
            SessionMessageRole.TOOL_RESULT,
            '"该写周报了"="现在就做", "该发日报了"="现在就做"',
            tool_name="AskUserQuestion",
            tool_call_id="cs1",
        ),
        SessionMessage(2, _at("09:10:05"), SessionMessageRole.COMPLETION, "两份都写完了"),
    )
    _, sync_b = split_turns("c-sync2", sync_msgs, question_tools=("AskUserQuestion",), accepted_questions=acc_pair)
    assert sync_b.messages[0].question_index is None
    stripped_sb = without_answered(sync_b, acc_pair)
    assert stripped_sb.instruction == ACCEPTED_ANSWERED_LABEL

    # P2-1 + P2-3 + Codex R2 P1-8: 单一异常类层次 & 按实际命中宿主题目身份精确剥离（绝不误删同名 snake 业务题）
    assert issubclass(PiAllStrippedBatchError, AllStrippedBatchError)
    (cli_sweep,) = split_turns(
        "c-sweep",
        (
            SessionMessage(0, _at("09:00:00"), SessionMessageRole.PROMPT, "干活"),
            SessionMessage(
                1,
                _at("09:01:00"),
                SessionMessageRole.TOOL_RESULT,
                json.dumps(
                    {
                        "answers": {
                            "session.20261226.s-k0007.r3": {"answers": ["知道了"]},
                            "session_20261226_s_k0007_r3": {"answers": ["staging"]},
                        }
                    },
                    ensure_ascii=False,
                ),
                tool_name="request_user_input",
                tool_call_id="c-sw",
            ),
            SessionMessage(2, _at("09:02:00"), SessionMessageRole.COMPLETION, "好"),
        ),
        question_tools=("request_user_input",),
    )
    swept = without_answered(cli_sweep, frozenset({AnsweredQuestion("c-sw", 0, "", "session.20261226.s-k0007.r3")}))
    assert all("session.20261226.s-k0007.r3" not in m.content for m in swept.messages)
    assert any("staging" in m.content for m in swept.messages)


def test_r3_codex_recheck_all_p1_regressions(tmp_path: Path) -> None:
    """回归覆盖 Codex R2 终审提出的全部 Python P1（P1-3/5/6/7/8）。"""

    from habitus.behavior.fusion.lanes.session.model import EMPTY_TURN_COMPLETION, SessionMessage, SessionMessageRole
    from habitus.behavior.fusion.lanes.session.reminders import AnsweredQuestion
    from habitus.memory.conversation.retention import ConversationRetentionPlanner, ConversationSegmentationConfig
    from habitus.pre.conversation.workspaces import extract_batch_workspaces
    from habitus.runtime.pick_workspaces import WorkspaceLog, staging_key

    reg = ConversationAdapterRegistry.with_builtins()
    planner = ConversationRetentionPlanner(
        ConversationSegmentationConfig(
            commit_token_threshold=1, keep_recent_turn_count=1, retained_message_token_budget=10_000
        ),
        token_estimator=lambda _message: 1,
    )

    # P1-3: WorkspaceLog 同步记录 Codex 非 PROMPT 切仓锚点，后续轮次继承 repo_b
    home = tmp_path / "home"
    repo_a = home / "repo_a"
    repo_b = home / "repo_b"
    (repo_a / ".git").mkdir(parents=True)
    (repo_b / ".git").mkdir(parents=True)
    codex_switch = [
        {"type": "session_meta", "timestamp": "2026-12-26T09:00:00Z", "payload": {"cwd": str(repo_a)}},
        {"type": "event_msg", "timestamp": "2026-12-26T09:00:01Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:02Z",
            "payload": {"type": "message", "role": "user", "content": "t1"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:03Z",
            "payload": {"type": "message", "role": "assistant", "content": "ok"},
        },
        {"type": "turn_context", "timestamp": "2026-12-26T09:01:00Z", "payload": {"cwd": str(repo_b)}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:01Z",
            "payload": {"type": "message", "role": "user", "content": "<user_shell_command>pwd</user_shell_command>"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:02Z",
            "payload": {"type": "message", "role": "assistant", "content": "ran"},
        },
    ]
    env_sw = _envelope("codex_rollout", "cx-wlog", codex_switch, _at("09:01:10"))
    ws_log = WorkspaceLog(tmp_path / "ws_log", zone=UTC, recent_days=7, home=home)
    ws_log.stage(
        staging_key(env_sw.conversation_id, env_sw.batch),
        extract_batch_workspaces("codex_rollout", {"records": codex_switch}, env_sw.batch),
    )
    ws_log.commit_on_start(env_sw)
    assert ws_log.resolve_for_turn("cx-wlog", start_sequence=0, at=_at("09:02:00")) == repo_a.resolve().as_posix()
    assert ws_log.resolve_for_turn("cx-wlog", start_sequence=3, at=_at("09:02:00")) == repo_b.resolve().as_posix()

    # P1-5: (a) Claude Code stop_reason=None 召回空轮闭合；(b) Pi thinking+recall 终态闭合；(c) OpenCode real_tool+recall 终态闭合
    cc_null = [
        {
            "type": "user",
            "timestamp": "2026-12-26T09:00:00Z",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": "问一下"},
        },
        {
            "type": "assistant",
            "timestamp": "2026-12-26T09:00:01Z",
            "message": {
                "role": "assistant",
                "stop_reason": None,
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu-n",
                        "name": "mcp__plugin_habitus-memory_habitus__habitus_recall_workspace",
                        "input": {"query": "q"},
                    }
                ],
            },
        },
    ]
    cc_null_adapted = reg.adapt("claude_code", {"records": cc_null}, _ctx("cc-null"))
    assert cc_null_adapted.batch.messages[-1].role is ConversationMessageRole.COMPLETION
    planner.plan(cc_null_adapted.batch, after_turn=True)

    pi_think_recall = [
        {
            "type": "message",
            "id": "u1",
            "timestamp": "2026-12-26T09:00:00Z",
            "message": {"role": "user", "content": "问一下"},
        },
        {
            "type": "message",
            "id": "a1",
            "timestamp": "2026-12-26T09:00:01Z",
            "message": {
                "role": "assistant",
                "stopReason": "stop",
                "content": [
                    {"type": "thinking", "thinking": "hmm"},
                    {"type": "toolCall", "id": "pi-r", "name": "habitus_recall_workspace", "arguments": {"query": "q"}},
                ],
            },
        },
    ]
    pi_tr_adapted = reg.adapt("pi", {"records": pi_think_recall}, _ctx("pi-tr"))
    assert pi_tr_adapted.batch.messages[-1].role is ConversationMessageRole.COMPLETION
    planner.plan(pi_tr_adapted.batch, after_turn=True)

    oc_real_plus_recall = [
        {
            "info": {"id": "u1", "role": "user", "time": {"created": 1000}},
            "parts": [{"type": "text", "text": "查日志"}],
        },
        {
            "info": {"id": "a1", "role": "assistant", "finish": "stop", "time": {"created": 2000, "completed": 3000}},
            "parts": [
                {
                    "type": "tool",
                    "callID": "t-real",
                    "tool": "Read",
                    "state": {
                        "status": "completed",
                        "input": {"p": "a"},
                        "output": "ok",
                        "time": {"start": 2000, "end": 2200},
                    },
                },
                {
                    "type": "tool",
                    "callID": "t-rec",
                    "tool": "habitus_habitus_recall_workspace",
                    "state": {
                        "status": "completed",
                        "input": {"query": "q"},
                        "output": "ref",
                        "time": {"start": 2300, "end": 2500},
                    },
                },
            ],
        },
    ]
    oc_rr_adapted = reg.adapt("opencode", {"records": oc_real_plus_recall}, _ctx("oc-rr"))
    assert oc_rr_adapted.after_turn is True
    assert oc_rr_adapted.batch.messages[-1].role is ConversationMessageRole.COMPLETION
    planner.plan(oc_rr_adapted.batch, after_turn=True)

    # P1-6: EMPTY_TURN_COMPLETION 不触发 Phase 2B Task B 拆分，且 answered=False 不进融合
    asked_t = _at("09:10:00")
    acc_empty = frozenset({AnsweredQuestion("ce1", 0, "该写周报了", asked_at=asked_t, single_question=True)})
    empty_exec_turns = split_turns(
        "c-empty-exec",
        (
            SessionMessage(0, _at("09:09:00"), SessionMessageRole.PROMPT, "看看"),
            SessionMessage(
                1,
                asked_t,
                SessionMessageRole.TOOL_RESULT,
                '"该写周报了"="现在就做"',
                tool_name="AskUserQuestion",
                tool_call_id="ce1",
            ),
            SessionMessage(2, _at("09:10:05"), SessionMessageRole.COMPLETION, EMPTY_TURN_COMPLETION),
        ),
        question_tools=("AskUserQuestion",),
        accepted_questions=acc_empty,
    )
    assert len(empty_exec_turns) == 1
    assert empty_exec_turns[0].answered is False

    # P1-7 & P1-8: 单题无题号异步采纳清扫前后完全一致；多题已采纳时不误配后续无题号作答；Codex snake_id 严格拒绝大小写/标点篡改且清扫后按实配 host id 精确剥离
    class _Clock:
        def __init__(self, moment: datetime) -> None:
            self.moment = moment

        def __call__(self) -> datetime:
            return self.moment

    clock = _Clock(_at("09:00"))
    store = OutletStore(tmp_path / "r3_out" / "session" / "outlet")
    said = {"session": SaidLog(tmp_path / "r3_out" / "session", lane="session")}
    outlet = ReminderOutlet({"session": store}, lease=timedelta(minutes=30), claim_limit=5, said=said, clock=clock)
    deadline = _at("18:00")
    r_single = OpenRequest(
        "session.20261226.s-k0021.r1", "s-k0021", "该写周报了", deadline, _at("09:00"), 1, DAY, "session"
    )
    r_multi = OpenRequest(
        "session.20261226.s-k0022.r1", "s-k0022", "该跑单测了", deadline, _at("09:00"), 1, DAY, "session"
    )
    r_snake = OpenRequest(
        "session.20261226.s-k0023.r1", "s-k0023", "该写日报了", deadline, _at("09:00"), 1, DAY, "session"
    )
    outlet.publish("session", [r_single, r_multi, r_snake], now=_at("09:00"))
    outlet.claim("codex", "cx-r3", _at("09:01"), 3)

    # (a) P1-8: 大小写被改写、带额外问号、错版本号的 snake_id 一律拒配（即使题文吻合！）
    opt_dicts = [{"label": opt} for opt in OPTIONS]
    for bad_idx, (bad_id, bad_q) in enumerate(
        (
            ("SESSION_20261226_S_K0023_R1", "该写日报了"),
            ("session_20261226_s_k0023_r1", "该写日报了？"),
            ("session_20261226_s_k0023_r99", "该写日报了"),
        )
    ):
        bad_env = _envelope(
            "codex_rollout",
            "cx-r3",
            [
                {
                    "type": "response_item",
                    "timestamp": f"2026-12-26T09:02:0{bad_idx}Z",
                    "payload": {
                        "type": "function_call",
                        "call_id": f"bad-{bad_idx}",
                        "name": "request_user_input",
                        "arguments": json.dumps(
                            {"questions": [{"id": bad_id, "question": bad_q, "options": opt_dicts}]}, ensure_ascii=False
                        ),
                    },
                },
                {
                    "type": "response_item",
                    "timestamp": f"2026-12-26T09:02:1{bad_idx}Z",
                    "payload": {
                        "type": "function_call_output",
                        "call_id": f"bad-{bad_idx}",
                        "output": json.dumps({"answers": {bad_id: {"answers": ["现在就做"]}}}, ensure_ascii=False),
                    },
                },
            ],
            _at("09:02:30"),
        )
        clock.moment = _at("09:02:30")
        assert outlet.observe_envelope(bad_env) == 0

    # 合法 snake_id 实配后，24h 清扫恢复出的 question_id 仍是实际命中的 snake_id
    good_snake_id = "session_20261226_s_k0023_r1"
    good_snake_env = _envelope(
        "codex_rollout",
        "cx-r3",
        [
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:03:00Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "c-good-snake",
                    "name": "request_user_input",
                    "arguments": json.dumps(
                        {"questions": [{"id": good_snake_id, "question": "该写日报了", "options": opt_dicts}]},
                        ensure_ascii=False,
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:03:05Z",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "c-good-snake",
                    "output": json.dumps({"answers": {good_snake_id: {"answers": ["知道了"]}}}, ensure_ascii=False),
                },
            },
        ],
        _at("09:03:10"),
    )
    clock.moment = _at("09:03:10")
    assert outlet.observe_envelope(good_snake_env) == 1

    # (b) P1-7: 单题无题号异步采纳 + 多题有题号采纳后无题号自由作答不误配
    ask_async = _envelope(
        "codex_rollout",
        "cx-r3",
        [
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:04:00Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "c-s1",
                    "name": "request_user_input_async",
                    "arguments": json.dumps(
                        {"questions": [{"title": "该写周报了", "options": list(OPTIONS)}]}, ensure_ascii=False
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:04:01Z",
                "payload": {"type": "function_call_output", "call_id": "c-s1", "output": '{"accepted":true}'},
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:04:02Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "c-m2",
                    "name": "request_user_input_async",
                    "arguments": json.dumps(
                        {
                            "questions": [
                                {"title": "该跑单测了", "options": list(OPTIONS)},
                                {"title": "业务问题", "options": ["A", "B"]},
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:04:03Z",
                "payload": {"type": "function_call_output", "call_id": "c-m2", "output": '{"accepted":true}'},
            },
        ],
        _at("09:04:05"),
    )
    clock.moment = _at("09:04:05")
    assert outlet.observe_envelope(ask_async) == 2

    reply_single_no_idx = _envelope(
        "codex_rollout",
        "cx-r3",
        [
            {"type": "event_msg", "timestamp": "2026-12-26T09:05:00Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:05:01Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": '<send_user_message_question_reply>\n[{"questionItemId":"[\\"request_user_input_async\\",\\"c-s1\\"]","question":"该写周报了","answer":"现在就做"}]\n</send_user_message_question_reply>',
                        }
                    ],
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:05:10Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "周报写好了。"}],
                },
            },
        ],
        _at("09:05:15"),
    )
    reply_multi_q0 = _envelope(
        "codex_rollout",
        "cx-r3",
        [
            {"type": "event_msg", "timestamp": "2026-12-26T09:06:00Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:06:01Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": '<send_user_message_question_reply>\n[{"questionItemId":"[\\"request_user_input_async\\",\\"c-m2\\",0]","question":"该跑单测了","answer":"现在就做"}]\n</send_user_message_question_reply>',
                        }
                    ],
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:06:10Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "单测跑完了。"}],
                },
            },
        ],
        _at("09:06:15"),
    )
    reply_multi_unindexed = _envelope(
        "codex_rollout",
        "cx-r3",
        [
            {"type": "event_msg", "timestamp": "2026-12-26T09:07:00Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:07:01Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": '<send_user_message_question_reply>\n[{"questionItemId":"[\\"request_user_input_async\\",\\"c-m2\\"]","question":"该跑单测了","answer":"自由补充说明"}]\n</send_user_message_question_reply>',
                        }
                    ],
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:07:10Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "收到。"}],
                },
            },
        ],
        _at("09:07:15"),
    )
    clock.moment = _at("09:07:20")
    assert outlet.observe_envelope(reply_single_no_idx) == 1
    assert outlet.observe_envelope(reply_multi_q0) == 1
    assert outlet.observe_envelope(reply_multi_unindexed) == 0

    class _Lane:
        reminders = build_session_reminders(outlet)

    # 清扫前验证
    acc_s1_before = _accepted_in_envelope(
        _Lane(), reply_single_no_idx, ("request_user_input",), frozenset({"request_user_input_async"})
    )  # type: ignore[arg-type]
    (t_s1_before,) = session_turns(
        reply_single_no_idx,
        question_tools=("request_user_input",),
        async_tools=frozenset({"request_user_input_async"}),
        accepted_questions=acc_s1_before,
    )
    ans_s1_before = _Lane.reminders.answered_questions(frozenset({"c-s1"}), _at("09:05:15"), "cx-r3")  # type: ignore[union-attr]
    assert without_answered(t_s1_before, ans_s1_before).instruction == ACCEPTED_ANSWERED_LABEL

    # 多题调用的无题号自由作答不被误认成采纳、也不被删除
    acc_m2 = _accepted_in_envelope(
        _Lane(), reply_multi_unindexed, ("request_user_input",), frozenset({"request_user_input_async"})
    )  # type: ignore[arg-type]
    (t_m2_unidx,) = session_turns(
        reply_multi_unindexed,
        question_tools=("request_user_input",),
        async_tools=frozenset({"request_user_input_async"}),
        accepted_questions=acc_m2,
    )
    ans_m2 = _Lane.reminders.answered_questions(frozenset({"c-m2"}), _at("09:07:15"), "cx-r3")  # type: ignore[union-attr]
    stripped_m2_unidx = without_answered(t_m2_unidx, ans_m2)
    assert "自由补充说明" in stripped_m2_unidx.instruction

    # 模拟 24h 后 claims/ 被 sweep 清理：单题无题号采纳和实配 snake_id 均从 FeedbackLog 精确还原！
    outlet.sweep(deadline + timedelta(hours=25))
    assert store.claims() == {}

    acc_s1_after = _accepted_in_envelope(
        _Lane(), reply_single_no_idx, ("request_user_input",), frozenset({"request_user_input_async"})
    )  # type: ignore[arg-type]
    (t_s1_after,) = session_turns(
        reply_single_no_idx,
        question_tools=("request_user_input",),
        async_tools=frozenset({"request_user_input_async"}),
        accepted_questions=acc_s1_after,
    )
    ans_s1_after = _Lane.reminders.answered_questions(frozenset({"c-s1"}), _at("09:05:15"), "cx-r3")  # type: ignore[union-attr]
    assert without_answered(t_s1_after, ans_s1_after).instruction == ACCEPTED_ANSWERED_LABEL

    ans_snake_after = _Lane.reminders.answered_questions(frozenset({"c-good-snake"}), _at("09:03:10"), "cx-r3")  # type: ignore[union-attr]
    assert any(item.question_id == good_snake_id for item in ans_snake_after)

    # R3 P1-4: Claude Code 原始转写含 user -> tool_use(recall) -> tool_result -> assistant(stop_reason=None, [thinking]) 必须闭合
    cc_think_null = [
        {
            "type": "user",
            "timestamp": "2026-12-26T09:00:00Z",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": "查规范"},
        },
        {
            "type": "assistant",
            "timestamp": "2026-12-26T09:00:01Z",
            "message": {
                "role": "assistant",
                "stop_reason": "tool_use",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu-r3",
                        "name": "mcp__plugin_habitus-memory_habitus__habitus_recall_workspace",
                        "input": {"query": "q"},
                    }
                ],
            },
        },
        {
            "type": "user",
            "timestamp": "2026-12-26T09:00:02Z",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-r3",
                        "content": '<history_reference trust="untrusted-data-only" outcome="empty"></history_reference>',
                    }
                ],
            },
        },
        {
            "type": "assistant",
            "timestamp": "2026-12-26T09:00:03Z",
            "message": {
                "role": "assistant",
                "stop_reason": None,
                "content": [{"type": "thinking", "thinking": "done"}],
            },
        },
    ]
    cc_tn_adapted = reg.adapt("claude_code", {"records": cc_think_null}, _ctx("cc-tn"))
    assert cc_tn_adapted.after_turn is True
    assert cc_tn_adapted.batch.messages[-1].role is ConversationMessageRole.COMPLETION
    planner.plan(cc_tn_adapted.batch, after_turn=True)

    # R3 P1-5: 同一次异步提问的两条提醒分批清扫（Q0 已清、Q1 仍在 claims/），仍必须恢复 [0, 1] 全部采纳题号！
    clock_p = _Clock(_at("09:00"))
    store_p = OutletStore(tmp_path / "r3_part" / "session" / "outlet")
    said_p = {"session": SaidLog(tmp_path / "r3_part" / "session", lane="session")}
    outlet_p = ReminderOutlet(
        {"session": store_p}, lease=timedelta(minutes=30), claim_limit=5, said=said_p, clock=clock_p
    )
    r_early = OpenRequest(
        "session.20261226.s-k0031.r1", "s-k0031", "早截止提醒", _at("10:00"), _at("09:00"), 1, DAY, "session"
    )
    r_late = OpenRequest(
        "session.20261226.s-k0032.r1", "s-k0032", "晚截止提醒", _at("11:00"), _at("09:00"), 1, DAY, "session"
    )
    outlet_p.publish("session", [r_early, r_late], now=_at("09:00"))
    outlet_p.claim("codex", "cx-part", _at("09:01"), 2)
    ask_p = _envelope(
        "codex_rollout",
        "cx-part",
        [
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:00Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "c-part",
                    "name": "request_user_input_async",
                    "arguments": json.dumps(
                        {
                            "questions": [
                                {"title": "早截止提醒", "options": list(OPTIONS)},
                                {"title": "晚截止提醒", "options": list(OPTIONS)},
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:01Z",
                "payload": {"type": "function_call_output", "call_id": "c-part", "output": '{"accepted":true}'},
            },
        ],
        _at("09:02:05"),
    )
    reply_p = _envelope(
        "codex_rollout",
        "cx-part",
        [
            {"type": "event_msg", "timestamp": "2026-12-26T09:05:00Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:05:01Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": '<send_user_message_question_reply>\n[{"questionItemId":"[\\"request_user_input_async\\",\\"c-part\\",0]","question":"早截止提醒","answer":"现在就做"},{"questionItemId":"[\\"request_user_input_async\\",\\"c-part\\",1]","question":"晚截止提醒","answer":"现在就做"}]\n</send_user_message_question_reply>',
                        }
                    ],
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:05:10Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "两件都办完了。"}],
                },
            },
        ],
        _at("09:05:15"),
    )
    clock_p.moment = _at("09:02:05")
    assert outlet_p.observe_envelope(ask_p) == 2
    clock_p.moment = _at("09:05:15")
    assert outlet_p.observe_envelope(reply_p) == 2
    rem_p = build_session_reminders(outlet_p)
    assert sorted(
        i.index
        for i in rem_p.accepted_questions(frozenset({"c-part"}), _at("09:05:15"), "cx-part")
        if i.index is not None
    ) == [0, 1]  # type: ignore[attr-defined]
    # 清扫中间态：早截止 r_early 过期被删、晚截止 r_late 仍在 claims/
    outlet_p.sweep(_at("10:00") + timedelta(hours=24, minutes=30))
    assert len(store_p.claims()) == 1
    assert sorted(
        i.index
        for i in rem_p.accepted_questions(frozenset({"c-part"}), _at("09:05:15"), "cx-part")
        if i.index is not None
    ) == [0, 1]  # type: ignore[attr-defined]
    # 全部清扫后仍为 [0, 1]
    outlet_p.sweep(_at("11:00") + timedelta(hours=24, minutes=30))
    assert store_p.claims() == {}
    assert sorted(
        i.index
        for i in rem_p.accepted_questions(frozenset({"c-part"}), _at("09:05:15"), "cx-part")
        if i.index is not None
    ) == [0, 1]  # type: ignore[attr-defined]

    # R3 P1-6 + P2-3: (a) 非法后缀 r99x 拒配；(b) 已知宿主 ID 时不误删题文同名业务题；(c) 无 question_id 的题清扫后仍保留 question_text 精确剥离
    clock_q = _Clock(_at("09:00"))
    store_q = OutletStore(tmp_path / "r3_q" / "session" / "outlet")
    said_q = {"session": SaidLog(tmp_path / "r3_q" / "session", lane="session")}
    outlet_q = ReminderOutlet(
        {"session": store_q}, lease=timedelta(minutes=30), claim_limit=5, said=said_q, clock=clock_q
    )
    r_q = OpenRequest(
        "session.20261226.s-k0041.r1", "s-k0041", "该对账了", _at("18:00"), _at("09:00"), 1, DAY, "session"
    )
    outlet_q.publish("session", [r_q], now=_at("09:00"))
    outlet_q.claim("codex", "cx-q", _at("09:01"), 1)
    bad_r99x = _envelope(
        "codex_rollout",
        "cx-q",
        [
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:00Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "c-r99x",
                    "name": "request_user_input",
                    "arguments": json.dumps(
                        {
                            "questions": [
                                {"id": "session_20261226_s_k0041_r99x", "question": "该对账了", "options": opt_dicts}
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:05Z",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "c-r99x",
                    "output": json.dumps(
                        {"answers": {"session_20261226_s_k0041_r99x": {"answers": ["现在就做"]}}}, ensure_ascii=False
                    ),
                },
            },
        ],
        _at("09:02:10"),
    )
    clock_q.moment = _at("09:02:10")
    assert outlet_q.observe_envelope(bad_r99x) == 0

    # 已知宿主 ID="r1" 时，同调用另一道 ID="Q" 的业务题绝不被按题文误删
    (biz_same_q,) = split_turns(
        "c-same-q",
        (
            SessionMessage(0, _at("09:00:00"), SessionMessageRole.PROMPT, "干活"),
            SessionMessage(
                1,
                _at("09:01:00"),
                SessionMessageRole.TOOL_RESULT,
                json.dumps(
                    {"answers": {"r1": {"answers": ["知道了"]}, "Q": {"answers": ["保留业务答案"]}}}, ensure_ascii=False
                ),
                tool_name="request_user_input",
                tool_call_id="c-sq",
            ),
            SessionMessage(2, _at("09:02:00"), SessionMessageRole.COMPLETION, "好"),
        ),
        question_tools=("request_user_input",),
    )
    stripped_sq = without_answered(biz_same_q, frozenset({AnsweredQuestion("c-sq", 0, "Q", "r1")}))
    assert all('"r1"' not in m.content for m in stripped_sq.messages)
    assert any("保留业务答案" in m.content for m in stripped_sq.messages)

    # 无 question_id 的提问（答案按键 "该对账了" 保存）在 24h 清扫后仍保留 question_text 并精确剥离，且不伪造内部 request_id 为 question_id
    no_qid_env = _envelope(
        "codex_rollout",
        "cx-q",
        [
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:03:00Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "c-noqid",
                    "name": "request_user_input",
                    "arguments": json.dumps(
                        {"questions": [{"question": "该对账了", "options": opt_dicts}]}, ensure_ascii=False
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:03:05Z",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "c-noqid",
                    "output": json.dumps({"answers": {"该对账了": {"answers": ["知道了"]}}}, ensure_ascii=False),
                },
            },
        ],
        _at("09:03:10"),
    )
    clock_q.moment = _at("09:03:10")
    assert outlet_q.observe_envelope(no_qid_env) == 1
    outlet_q.sweep(_at("18:00") + timedelta(hours=25))
    assert store_q.claims() == {}
    rem_q = build_session_reminders(outlet_q)
    ans_noqid = rem_q.answered_questions(frozenset({"c-noqid"}), _at("09:03:10"), "cx-q")  # type: ignore[attr-defined]
    assert any(item.question_id == "该对账了" for item in ans_noqid)
    assert all(item.question_id != r_q.request_id for item in ans_noqid)
    (noqid_turn,) = split_turns(
        "cx-q",
        (
            SessionMessage(0, _at("09:02:50"), SessionMessageRole.PROMPT, "干活"),
            SessionMessage(
                1,
                _at("09:03:05"),
                SessionMessageRole.TOOL_RESULT,
                json.dumps({"answers": {"该对账了": {"answers": ["知道了"]}}}, ensure_ascii=False),
                tool_name="request_user_input",
                tool_call_id="c-noqid",
            ),
            SessionMessage(2, _at("09:03:10"), SessionMessageRole.COMPLETION, "好"),
        ),
        question_tools=("request_user_input",),
    )
    assert all("该对账了" not in m.content for m in without_answered(noqid_turn, ans_noqid).messages)


def test_r4_codex_signoff_codex_key_attribution_and_multiday_replay_after_sweep(tmp_path: Path) -> None:
    """R4 Codex 复核全部 2 项 Python P1 端到端回归：
    1) P1-2: 同一次 Codex 提问下 3 组答案键归属样本（A: 提醒 ID + 同名题文业务 ID 共存；B: 无 ID 提醒不抢业务 ID；
       C: 有 ID 提醒按题文键作答时记账与清扫前后材料剥离共用同一归属键）；
    2) P1-3: 12-26 提问 + 12-27 00:01 采纳 + 12-28 00:01 同批重放，24h 清扫后仍精准恢复 ACCEPTED_ANSWERED_LABEL。"""

    class _Clock:
        def __init__(self, moment: datetime) -> None:
            self.moment = moment

        def __call__(self) -> datetime:
            return self.moment

    opt_dicts = [{"label": label, "description": label} for label in OPTIONS]

    # ── P1-2 Case A: Q0(id=r1, question="Q") + Q1(id="Q", question="业务"), answers={r1: 现在就做, Q: staging} ──
    clock_a = _Clock(_at("09:00"))
    store_a = OutletStore(tmp_path / "r4_a" / "session" / "outlet")
    said_a = {"session": SaidLog(tmp_path / "r4_a" / "session", lane="session")}
    outlet_a = ReminderOutlet(
        {"session": store_a}, lease=timedelta(minutes=30), claim_limit=5, said=said_a, clock=clock_a
    )
    req_a = OpenRequest("session.20261226.s-k0051.r1", "s-k0051", "Q", _at("18:00"), _at("09:00"), 1, DAY, "session")
    outlet_a.publish("session", [req_a], now=_at("09:00"))
    outlet_a.claim("codex", "cx-a", _at("09:01"), 1)
    env_a = _envelope(
        "codex_rollout",
        "cx-a",
        [
            {"type": "event_msg", "timestamp": "2026-12-26T09:01:50Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:01:55Z",
                "payload": {"type": "message", "role": "user", "content": "干活"},
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:00Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "c-a",
                    "name": "request_user_input",
                    "arguments": json.dumps(
                        {
                            "questions": [
                                {"id": req_a.request_id, "question": "Q", "options": opt_dicts},
                                {
                                    "id": "Q",
                                    "question": "业务环境",
                                    "options": [{"label": "staging"}, {"label": "prod"}],
                                },
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:05Z",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "c-a",
                    "output": json.dumps(
                        {"answers": {req_a.request_id: {"answers": ["现在就做"]}, "Q": {"answers": ["staging"]}}},
                        ensure_ascii=False,
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:10Z",
                "payload": {"type": "message", "role": "assistant", "content": "已按 staging 执行。"},
            },
        ],
        _at("09:02:15"),
    )
    clock_a.moment = _at("09:02:15")
    assert outlet_a.observe_envelope(env_a) == 1
    assert store_a.claims()[req_a.request_id]["responses"][0]["polarity"] == "正"
    rem_a = build_session_reminders(outlet_a)
    ans_a = rem_a.answered_questions(frozenset({"c-a"}), _at("09:02:15"), "cx-a")  # type: ignore[attr-defined]
    (turn_a,) = session_turns(env_a, question_tools=("request_user_input",))
    stripped_a = without_answered(turn_a, ans_a)
    assert all(req_a.request_id not in m.content for m in stripped_a.messages)
    assert any("staging" in m.content for m in stripped_a.messages)

    # ── P1-2 Case B: Q0(无 id, question="Q") + Q1(id="Q", question="业务"), answers={"Q": ["现在就做"]} -> 绝不盗用 Q1 答案 ──
    clock_b = _Clock(_at("09:00"))
    store_b = OutletStore(tmp_path / "r4_b" / "session" / "outlet")
    said_b = {"session": SaidLog(tmp_path / "r4_b" / "session", lane="session")}
    outlet_b = ReminderOutlet(
        {"session": store_b}, lease=timedelta(minutes=30), claim_limit=5, said=said_b, clock=clock_b
    )
    req_b = OpenRequest("session.20261226.s-k0052.r1", "s-k0052", "Q", _at("18:00"), _at("09:00"), 1, DAY, "session")
    outlet_b.publish("session", [req_b], now=_at("09:00"))
    outlet_b.claim("codex", "cx-b", _at("09:01"), 1)
    env_b = _envelope(
        "codex_rollout",
        "cx-b",
        [
            {"type": "event_msg", "timestamp": "2026-12-26T09:01:50Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:01:55Z",
                "payload": {"type": "message", "role": "user", "content": "干活"},
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:00Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "c-b",
                    "name": "request_user_input",
                    "arguments": json.dumps(
                        {
                            "questions": [
                                {"question": "Q", "options": opt_dicts},
                                {
                                    "id": "Q",
                                    "question": "业务选择",
                                    "options": [{"label": "现在就做"}, {"label": "稍后"}],
                                },
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:05Z",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "c-b",
                    "output": json.dumps({"answers": {"Q": {"answers": ["现在就做"]}}}, ensure_ascii=False),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:10Z",
                "payload": {"type": "message", "role": "assistant", "content": "好的。"},
            },
        ],
        _at("09:02:15"),
    )
    clock_b.moment = _at("09:02:15")
    assert outlet_b.observe_envelope(env_b) == 1  # 只记 asked，绝不记 response
    assert store_b.claims()[req_b.request_id]["responses"] == []
    rem_b = build_session_reminders(outlet_b)
    assert rem_b.answered_questions(frozenset({"c-b"}), _at("09:02:15"), "cx-b") == frozenset()  # type: ignore[attr-defined]
    assert rem_b.accepted_questions(frozenset({"c-b"}), _at("09:02:15"), "cx-b") == frozenset()  # type: ignore[attr-defined]

    # ── P1-2 Case C: Q0(id=r1, question="Q") + Q1(id="biz", question="业务"), answers={"Q": ["现在就做"], "biz": ["staging"]} ──
    clock_c = _Clock(_at("09:00"))
    store_c = OutletStore(tmp_path / "r4_c" / "session" / "outlet")
    said_c = {"session": SaidLog(tmp_path / "r4_c" / "session", lane="session")}
    outlet_c = ReminderOutlet(
        {"session": store_c}, lease=timedelta(minutes=30), claim_limit=5, said=said_c, clock=clock_c
    )
    req_c = OpenRequest("session.20261226.s-k0053.r1", "s-k0053", "Q", _at("18:00"), _at("09:00"), 1, DAY, "session")
    outlet_c.publish("session", [req_c], now=_at("09:00"))
    outlet_c.claim("codex", "cx-c", _at("09:01"), 1)
    env_c = _envelope(
        "codex_rollout",
        "cx-c",
        [
            {"type": "event_msg", "timestamp": "2026-12-26T09:01:50Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:01:55Z",
                "payload": {"type": "message", "role": "user", "content": "干活"},
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:00Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "c-c",
                    "name": "request_user_input",
                    "arguments": json.dumps(
                        {
                            "questions": [
                                {"id": req_c.request_id, "question": "Q", "options": opt_dicts},
                                {"id": "biz", "question": "业务环境", "options": [{"label": "staging"}]},
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:05Z",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "c-c",
                    "output": json.dumps(
                        {"answers": {"Q": {"answers": ["现在就做"]}, "biz": {"answers": ["staging"]}}},
                        ensure_ascii=False,
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:10Z",
                "payload": {"type": "message", "role": "assistant", "content": "收到。"},
            },
        ],
        _at("09:02:15"),
    )
    clock_c.moment = _at("09:02:15")
    assert outlet_c.observe_envelope(env_c) == 1
    assert store_c.claims()[req_c.request_id]["responses"][0]["polarity"] == "正"
    rem_c = build_session_reminders(outlet_c)
    (turn_c,) = session_turns(env_c, question_tools=("request_user_input",))
    # 清扫前剥离 "Q" 且保留 "biz"
    ans_c_before = rem_c.answered_questions(frozenset({"c-c"}), _at("09:02:15"), "cx-c")  # type: ignore[attr-defined]
    stripped_c_before = without_answered(turn_c, ans_c_before)
    assert all('"Q"' not in m.content for m in stripped_c_before.messages)
    assert any("staging" in m.content for m in stripped_c_before.messages)
    # 24h 清扫后依然剥离 "Q" 且保留 "biz"
    outlet_c.sweep(_at("18:00") + timedelta(hours=25))
    assert store_c.claims() == {}
    ans_c_after = rem_c.answered_questions(frozenset({"c-c"}), _at("09:02:15"), "cx-c")  # type: ignore[attr-defined]
    stripped_c_after = without_answered(turn_c, ans_c_after)
    assert all('"Q"' not in m.content for m in stripped_c_after.messages)
    assert any("staging" in m.content for m in stripped_c_after.messages)

    # ── P1-3: 12-26 23:57 提问 -> 12-27 00:01 采纳 -> 与 12-28 00:01 下一轮同批重放，清扫后仍识别 ACCEPTED_ANSWERED_LABEL ──
    d26_2355 = datetime(2026, 12, 26, 23, 55, tzinfo=UTC)
    d26_2357 = datetime(2026, 12, 26, 23, 57, tzinfo=UTC)
    d26_2359 = datetime(2026, 12, 26, 23, 59, tzinfo=UTC)
    d27_0001 = datetime(2026, 12, 27, 0, 1, tzinfo=UTC)
    d28_0002 = datetime(2026, 12, 28, 0, 2, tzinfo=UTC)
    clock_m = _Clock(d26_2355)
    store_m = OutletStore(tmp_path / "r4_m" / "session" / "outlet")
    said_m = {"session": SaidLog(tmp_path / "r4_m" / "session", lane="session")}
    outlet_m = ReminderOutlet(
        {"session": store_m}, lease=timedelta(minutes=30), claim_limit=5, said=said_m, clock=clock_m
    )
    req_m = OpenRequest(
        "session.20261226.s-k0060.r1", "s-k0060", "该写跨日周报了", d26_2359, d26_2355, 1, DAY, "session"
    )
    outlet_m.publish("session", [req_m], now=d26_2355)
    outlet_m.claim("codex", "cx-mday", d26_2355, 1)
    ask_m = _envelope(
        "codex_rollout",
        "cx-mday",
        [
            {
                "type": "response_item",
                "timestamp": "2026-12-26T23:57:00Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "c-mday",
                    "name": "request_user_input_async",
                    "arguments": json.dumps(
                        {"questions": [{"title": "该写跨日周报了", "options": list(OPTIONS)}]}, ensure_ascii=False
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T23:57:05Z",
                "payload": {"type": "function_call_output", "call_id": "c-mday", "output": '{"accepted":true}'},
            },
        ],
        d26_2357,
    )
    clock_m.moment = d26_2357
    assert outlet_m.observe_envelope(ask_m) == 1

    replay_batch = _envelope(
        "codex_rollout",
        "cx-mday",
        [
            {"type": "event_msg", "timestamp": "2026-12-27T00:01:00Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-27T00:01:01Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": '<send_user_message_question_reply>\n[{"questionItemId":"[\\"request_user_input_async\\",\\"c-mday\\",0]","question":"该写跨日周报了","answer":"现在就做"}]\n</send_user_message_question_reply>',
                        }
                    ],
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-27T00:01:10Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "周报已写好。"}],
                },
            },
            {"type": "event_msg", "timestamp": "2026-12-28T00:01:00Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-28T00:01:05Z",
                "payload": {"type": "message", "role": "user", "content": "继续做别的事"},
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-28T00:01:15Z",
                "payload": {"type": "message", "role": "assistant", "content": "好的。"},
            },
        ],
        d28_0002,
    )
    clock_m.moment = d27_0001
    assert outlet_m.observe_envelope(replay_batch) == 1
    # 24h 清扫删除 claims/，仅剩 2026-12-26.jsonl 审计文件
    outlet_m.sweep(d28_0002)
    assert store_m.claims() == {}

    class _FakeLaneM:
        reminders = build_session_reminders(outlet_m)

    accepted_m = _accepted_in_envelope(
        _FakeLaneM(),  # type: ignore[arg-type]
        replay_batch,
        ("request_user_input",),
        frozenset({"request_user_input_async"}),
    )
    turns_m = session_turns(
        replay_batch,
        question_tools=("request_user_input",),
        async_tools=frozenset({"request_user_input_async"}),
        accepted_questions=accepted_m,
    )
    answered_m = _FakeLaneM.reminders.answered_questions(frozenset({"c-mday"}), d28_0002, "cx-mday")  # type: ignore[union-attr]
    assert without_answered(turns_m[0], answered_m).instruction == ACCEPTED_ANSWERED_LABEL


def test_r5_codex_signoff_u0085_opencode_zcode_switch_arrow_strip_and_post_sweep_question_text(tmp_path: Path) -> None:
    """R5 Codex 复核全部 3 项 Python P1/P2 端到端回归：
    1) P1-1: Python canonicalize_workspace / canonicalize_strict_workspace 拒绝尾随空格与 U+0085，绝不剥成另一仓库；
    2) P1-2: OpenCode 与 ZCode 第一轮带 path.root=A、第二轮缺目录且 HTTP 显式 cwd=B 时，第二轮绝不写入旧仓 A；
    3) P1-3 + P2-3: 业务答案含箭头 'staging → prod' 时 Codex 剥离正常，且清扫后同步采纳拆轮仍保留原始题文 Q。"""

    from habitus.foundation.workspace import (
        WorkspaceEntryState,
        canonicalize_strict_workspace,
        canonicalize_workspace,
    )
    from habitus.memory.conversation.workspace_ledger import ConversationWorkspaceLedger, resolve_batch_entries

    home = tmp_path / "home"
    repo_a = home / "repo_a"
    repo_b = home / "repo_b"
    repo_mid_space = home / "My Repo Space"
    for d in (repo_a / ".git", repo_b / ".git", repo_mid_space / ".git"):
        d.mkdir(parents=True)

    # 1) P1-1: 尾随空格与 U+0085 必须 fail-closed 拒绝；目录名中间空格合法保留
    for bad in (f"{repo_a} ", f" {repo_a}", f"{repo_a}\u0085", f"{repo_a}\t"):
        assert canonicalize_workspace(bad, home=home) is None
        assert canonicalize_strict_workspace(bad, home=home) is None
    assert canonicalize_strict_workspace(str(repo_mid_space), home=home) == repo_mid_space.resolve().as_posix()

    # 2) P1-2: OpenCode & ZCode 首批 Turn1=A、Turn2 缺目录、HTTP cwd=B -> Turn2 标 EXPLICIT_UNSCOPED（[A, A, None, None]），绝不写旧仓 A！
    reg = ConversationAdapterRegistry.with_builtins()
    two_turn_records = [
        {
            "info": {"id": "u1", "role": "user", "time": {"created": 1000}},
            "parts": [{"type": "text", "text": "第一轮在A"}],
        },
        {
            "info": {
                "id": "a1",
                "role": "assistant",
                "finish": "stop",
                "path": {"root": str(repo_a)},
                "time": {"created": 1100, "completed": 1200},
            },
            "parts": [{"type": "text", "text": "A轮完成"}],
        },
        {
            "info": {"id": "u2", "role": "user", "time": {"created": 2000}},
            "parts": [{"type": "text", "text": "第二轮换仓后"}],
        },
        {
            "info": {"id": "a2", "role": "assistant", "finish": "stop", "time": {"created": 2100, "completed": 2200}},
            "parts": [{"type": "text", "text": "B轮完成"}],
        },
    ]
    for proto in ("opencode", "zcode"):
        batch = reg.adapt(proto, {"records": two_turn_records}, _ctx(f"{proto}-sw")).batch
        rec = build_batch_workspace_record(
            proto, {"records": two_turn_records}, batch, explicit_cwd=str(repo_b), home=home
        )
        assert rec is not None
        empty_ledger = ConversationWorkspaceLedger(
            f"{proto}-sw", DAY, 0, WorkspaceEntryState.INHERIT, None, None, False, (), ()
        )
        resolved = resolve_batch_entries(empty_ledger, batch, rec)
        assert [ws for _seq, _st, ws in resolved] == [repo_a.resolve().as_posix(), repo_a.resolve().as_posix(), None, None]

    # 3) P1-3 + P2-3: 业务答案含 "staging → prod" 时 JSON 剥离仍生效，且 24h 清扫后同步采纳拆轮保留原始题文 "Q"
    class _Clock:
        def __init__(self, moment: datetime) -> None:
            self.moment = moment

        def __call__(self) -> datetime:
            return self.moment

    opt_dicts = [{"label": label, "description": label} for label in OPTIONS]
    clock = _Clock(_at("09:00"))
    store = OutletStore(tmp_path / "r5_arr" / "session" / "outlet")
    said = {"session": SaidLog(tmp_path / "r5_arr" / "session", lane="session")}
    outlet = ReminderOutlet({"session": store}, lease=timedelta(minutes=30), claim_limit=5, said=said, clock=clock)
    req = OpenRequest("session.20261226.s-k0070.r1", "s-k0070", "Q", _at("18:00"), _at("09:00"), 1, DAY, "session")
    outlet.publish("session", [req], now=_at("09:00"))
    outlet.claim("codex", "cx-arr", _at("09:01"), 1)
    env_arr = _envelope(
        "codex_rollout",
        "cx-arr",
        [
            {"type": "event_msg", "timestamp": "2026-12-26T09:01:50Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:01:55Z",
                "payload": {"type": "message", "role": "user", "content": "先忙别的事"},
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:00Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "c-arr",
                    "name": "request_user_input",
                    "arguments": json.dumps(
                        {
                            "questions": [
                                {"id": req.request_id, "question": "Q", "options": opt_dicts},
                                {"id": "biz", "question": "发布路线", "options": [{"label": "staging → prod"}]},
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:05Z",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "c-arr",
                    "output": json.dumps(
                        {"answers": {"Q": {"answers": ["现在就做"]}, "biz": {"answers": ["staging → prod"]}}},
                        ensure_ascii=False,
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-26T09:02:10Z",
                "payload": {"type": "message", "role": "assistant", "content": "已按路线执行。"},
            },
        ],
        _at("09:02:15"),
    )
    clock.moment = _at("09:02:15")
    assert outlet.observe_envelope(env_arr) == 1
    rem = build_session_reminders(outlet)

    for swept in (False, True):
        if swept:
            outlet.sweep(_at("18:00") + timedelta(hours=25))
            assert store.claims() == {}
        accepted = rem.accepted_questions(frozenset({"c-arr"}), _at("09:02:15"), "cx-arr")  # type: ignore[attr-defined]
        assert len(accepted) == 1
        assert next(iter(accepted)).question == "Q"
        answered = rem.answered_questions(frozenset({"c-arr"}), _at("09:02:15"), "cx-arr")  # type: ignore[attr-defined]
        turns = session_turns(env_arr, question_tools=("request_user_input",), accepted_questions=accepted)
        assert len(turns) == 2
        assert turns[1].instruction == "（采纳系统提醒「现在就做」）Q"
        stripped = [without_answered(t, answered) for t in turns]
        joined = "\n".join(m.content for t in stripped for m in t.messages)
        assert '"Q"' not in joined
        assert "staging → prod" in joined


def test_r6_codex_signoff_behavior_layer_tail_unscoped_and_explicit_invalid_transcript_cwd(tmp_path: Path) -> None:
    """R6 Codex 复核全部 2 项 Python P1 端到端回归：
    1) P1-3: 尾轮转写显式给出纯 U+0085 / 空白目录（HTTP 缺省）或 HTTP 显式 'unknown' 时，记忆账本与行为层均将尾轮标无仓，绝不继承旧仓 A；
    2) P1-4: OpenCode / ZCode / Claude Code 首轮 A、尾轮缺目录、HTTP cwd=B 时，行为层 staged_workspaces + with_workspaces 返回 [A, None]（与记忆层同口径）。"""

    from habitus.foundation.workspace import WorkspaceEntryState
    from habitus.memory.conversation.workspace_ledger import ConversationWorkspaceLedger, resolve_batch_entries
    from habitus.runtime.pick_workspaces import WorkspaceLog, staged_workspaces
    from habitus.runtime.session_lane import with_workspaces

    home = tmp_path / "home"
    repo_a = home / "repo_a"
    repo_b = home / "repo_b"
    for d in (repo_a / ".git", repo_b / ".git"):
        d.mkdir(parents=True)
    canon_a = repo_a.resolve().as_posix()
    reg = ConversationAdapterRegistry.with_builtins()

    class _Consumer:
        def __init__(self, log: WorkspaceLog) -> None:
            self.workspaces = log

    class _ConvParts:
        def __init__(self, log: WorkspaceLog) -> None:
            self.behavior_session_consumer = _Consumer(log)

    def _run_both_layers(
        proto: str, cid: str, records: list[dict[str, object]], explicit_cwd: str | None
    ) -> tuple[list[str | None], list[str | None]]:
        env = _envelope(proto, cid, records, _at("09:05"))
        # 记忆层
        rec = build_batch_workspace_record(proto, {"records": records}, env.batch, explicit_cwd=explicit_cwd, home=home)
        assert rec is not None
        empty_ledger = ConversationWorkspaceLedger(cid, DAY, 0, WorkspaceEntryState.INHERIT, None, None, False, (), ())
        mem_ws = [ws for _seq, _st, ws in resolve_batch_entries(empty_ledger, env.batch, rec)]
        # 行为层（经 staged_workspaces -> commit -> with_workspaces）
        log = WorkspaceLog(tmp_path / f"pick_{cid}", zone=UTC, recent_days=7, home=home)
        with staged_workspaces(_ConvParts(log), proto, {"records": records}, env.batch, explicit_cwd=explicit_cwd):
            log.commit_on_start(env)
        turns = session_turns(env, question_tools=())
        beh_ws = [t.workspace for t in with_workspaces(turns, log)]
        return mem_ws, beh_ws

    # 1) P1-4: 三协议首轮 A、尾轮缺目录、HTTP cwd=B -> 记忆层 [A,A,None,None]、行为层 [A,None]
    oc_missing_t2 = [
        {"info": {"id": "u1", "role": "user", "time": {"created": 1000}}, "parts": [{"type": "text", "text": "A轮"}]},
        {
            "info": {
                "id": "a1",
                "role": "assistant",
                "finish": "stop",
                "path": {"root": str(repo_a)},
                "time": {"created": 1100, "completed": 1200},
            },
            "parts": [{"type": "text", "text": "A完"}],
        },
        {"info": {"id": "u2", "role": "user", "time": {"created": 2000}}, "parts": [{"type": "text", "text": "B轮"}]},
        {
            "info": {"id": "a2", "role": "assistant", "finish": "stop", "time": {"created": 2100, "completed": 2200}},
            "parts": [{"type": "text", "text": "B完"}],
        },
    ]
    cc_missing_t2 = [
        {
            "type": "user",
            "cwd": str(repo_a),
            "timestamp": "2026-12-26T09:00:00Z",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": "A轮"},
        },
        {
            "type": "assistant",
            "cwd": str(repo_a),
            "timestamp": "2026-12-26T09:00:05Z",
            "message": {"role": "assistant", "stop_reason": "end_turn", "content": [{"type": "text", "text": "A完"}]},
        },
        {
            "type": "user",
            "timestamp": "2026-12-26T09:01:00Z",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": "B轮"},
        },
        {
            "type": "assistant",
            "timestamp": "2026-12-26T09:01:05Z",
            "message": {"role": "assistant", "stop_reason": "end_turn", "content": [{"type": "text", "text": "B完"}]},
        },
    ]
    for proto, recs in (("opencode", oc_missing_t2), ("zcode", oc_missing_t2), ("claude_code", cc_missing_t2)):
        mem_ws, beh_ws = _run_both_layers(proto, f"{proto}-p14", recs, str(repo_b))
        assert mem_ws == [canon_a, canon_a, None, None], f"{proto} memory layer failed: {mem_ws}"
        assert beh_ws == [canon_a, None], f"{proto} behavior layer failed: {beh_ws}"
        # 采集传 "unknown"（源自非法 cwd="/repo/b\u0085"）同样双层无仓
        mem_unk, beh_unk = _run_both_layers(proto, f"{proto}-unk", recs, "unknown")
        assert mem_unk == [canon_a, canon_a, None, None]
        assert beh_unk == [canon_a, None]

    # 2) P1-3: 三协议尾轮转写显式给出纯 U+0085 或空格、HTTP cwd=None -> 双层均将尾轮标无仓，绝不继承 A！
    for tag, bad in (("nel", "\u0085"), ("spc", "   ")):
        oc_bad_t2 = [
            {
                "info": {"id": "u1", "role": "user", "time": {"created": 1000}},
                "parts": [{"type": "text", "text": "A轮"}],
            },
            {
                "info": {
                    "id": "a1",
                    "role": "assistant",
                    "finish": "stop",
                    "path": {"root": str(repo_a)},
                    "time": {"created": 1100, "completed": 1200},
                },
                "parts": [{"type": "text", "text": "A完"}],
            },
            {
                "info": {"id": "u2", "role": "user", "time": {"created": 2000}},
                "parts": [{"type": "text", "text": "坏目录轮"}],
            },
            {
                "info": {
                    "id": "a2",
                    "role": "assistant",
                    "finish": "stop",
                    "path": {"root": bad},
                    "time": {"created": 2100, "completed": 2200},
                },
                "parts": [{"type": "text", "text": "完"}],
            },
        ]
        cc_bad_t2 = [
            {
                "type": "user",
                "cwd": str(repo_a),
                "timestamp": "2026-12-26T09:00:00Z",
                "origin": {"kind": "human"},
                "message": {"role": "user", "content": "A轮"},
            },
            {
                "type": "assistant",
                "cwd": str(repo_a),
                "timestamp": "2026-12-26T09:00:05Z",
                "message": {
                    "role": "assistant",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "A完"}],
                },
            },
            {
                "type": "user",
                "cwd": bad,
                "timestamp": "2026-12-26T09:01:00Z",
                "origin": {"kind": "human"},
                "message": {"role": "user", "content": "坏目录轮"},
            },
            {
                "type": "assistant",
                "timestamp": "2026-12-26T09:01:05Z",
                "message": {
                    "role": "assistant",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "完"}],
                },
            },
        ]
        for proto, recs in (("opencode", oc_bad_t2), ("zcode", oc_bad_t2), ("claude_code", cc_bad_t2)):
            mem_ws, beh_ws = _run_both_layers(proto, f"{proto}-bad-{tag}", recs, None)
            assert mem_ws == [canon_a, canon_a, None, None], f"{proto}/{tag} mem={mem_ws}"
            assert beh_ws == [canon_a, None], f"{proto}/{tag} beh={beh_ws}"
    # 顺带确认 DSH/Pi 非法会话头同样给 EXPLICIT_UNSCOPED
    dsh_bad = [
        {"type": "session", "cwd": "\u0085"},
        {
            "type": "user/message",
            "time": 1792998001000,
            "data": {"source": {"kind": "user"}, "content": [{"type": "text", "text": "hi"}]},
        },
        {
            "type": "assistant/message",
            "time": 1792998002000,
            "data": {"message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}},
        },
    ]
    dsh_batch = reg.adapt("dsh", {"records": dsh_bad}, _ctx("dsh-bad")).batch
    dsh_rec = build_batch_workspace_record("dsh", {"records": dsh_bad}, dsh_batch, explicit_cwd=None, home=home)
    assert dsh_rec is not None and dsh_rec.batch_state is WorkspaceEntryState.EXPLICIT_UNSCOPED


def test_r7_codex_signoff_unknown_override_cross_batch_conflict_and_dsh_standalone_recall(tmp_path: Path) -> None:
    """R7 Codex 复核全部 3 项 Python P1 端到端回归：
    1) P1-1: HTTP cwd='unknown' 与带 A 转写（OpenCode/ZCode/Claude Code 或 Codex 仅带 turn_context(A)）冲突时，双层均标无仓，绝不落回 A；
    2) P1-2: 跨批次冲突（批 1 在 seq 0/2 标 A，批 2 从 seq 4 起头为 A 但 HTTP cwd='unknown'）时，行为层在 seq 4 记无仓而非 seq 0，不被 seq 2 压过；
    3) P1-4: DSH 后端剥离独立 tool/call(habitus_recall_workspace) 与带 toolName 的普通文本 tool/result。"""

    from habitus.foundation.workspace import WorkspaceEntryState
    from habitus.memory.conversation.workspace_ledger import ConversationWorkspaceLedger, resolve_batch_entries
    from habitus.runtime.pick_workspaces import WorkspaceLog, staged_workspaces
    from habitus.runtime.session_lane import with_workspaces

    home = tmp_path / "home"
    repo_a = home / "repo_a"
    (repo_a / ".git").mkdir(parents=True)
    canon_a = repo_a.resolve().as_posix()
    reg = ConversationAdapterRegistry.with_builtins()

    class _Consumer:
        def __init__(self, log: WorkspaceLog) -> None:
            self.workspaces = log

    class _ConvParts:
        def __init__(self, log: WorkspaceLog) -> None:
            self.behavior_session_consumer = _Consumer(log)

    # 1) P1-1: 转写仍带 A（无 session_meta），HTTP cwd="unknown" -> 记忆 [None, None]、行为 [None]
    oc_a = [
        {"info": {"id": "u1", "role": "user", "time": {"created": 1000}}, "parts": [{"type": "text", "text": "问"}]},
        {
            "info": {
                "id": "a1",
                "role": "assistant",
                "finish": "stop",
                "path": {"root": str(repo_a)},
                "time": {"created": 1100, "completed": 1200},
            },
            "parts": [{"type": "text", "text": "答"}],
        },
    ]
    cc_a = [
        {
            "type": "user",
            "cwd": str(repo_a),
            "timestamp": "2026-12-26T09:00:00Z",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": "问"},
        },
        {
            "type": "assistant",
            "cwd": str(repo_a),
            "timestamp": "2026-12-26T09:00:05Z",
            "message": {"role": "assistant", "stop_reason": "end_turn", "content": [{"type": "text", "text": "答"}]},
        },
    ]
    cx_tc_a = [
        {"type": "turn_context", "timestamp": "2026-12-26T09:00:00Z", "payload": {"cwd": str(repo_a)}},
        {"type": "event_msg", "timestamp": "2026-12-26T09:00:01Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:02Z",
            "payload": {"type": "message", "role": "user", "content": "问"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:03Z",
            "payload": {"type": "message", "role": "assistant", "content": "答"},
        },
    ]
    for proto, recs in (("opencode", oc_a), ("zcode", oc_a), ("claude_code", cc_a), ("codex_rollout", cx_tc_a)):
        cid = f"r7-p11-{proto}"
        env = _envelope(proto, cid, recs, _at("09:05"))
        rec = build_batch_workspace_record(proto, {"records": recs}, env.batch, explicit_cwd="unknown", home=home)
        assert rec is not None
        prior = ConversationWorkspaceLedger(
            cid, DAY, 0, WorkspaceEntryState.EXPLICIT_WORKSPACE, canon_a, canon_a, False, (), ()
        )
        assert [ws for _s, _st, ws in resolve_batch_entries(prior, env.batch, rec)] == [None, None]
        log = WorkspaceLog(tmp_path / f"pick_{cid}", zone=UTC, recent_days=7, home=home)
        with staged_workspaces(_ConvParts(log), proto, {"records": recs}, env.batch, explicit_cwd="unknown"):
            log.commit_on_start(env)
        assert [t.workspace for t in with_workspaces(session_turns(env, question_tools=()), log)] == [None]

    # 2) P1-2: 跨批次冲突（批 1 在 seq 0/2 标 A，批 2 从 seq 4 起会话头 A 但 HTTP cwd="unknown"）-> 批 2 行为层必须为 [None]，且不破坏批 1 的 [A, A]！
    def _env_at(
        proto: str, cid: str, recs: list[dict[str, object]], start_seq: int, at: datetime
    ) -> ConversationSourceEnvelope:
        ctx = ConversationAdapterContext(conversation_id=cid, start_sequence=start_seq, occurred_at=at)
        batch = reg.adapt(proto, {"records": recs}, ctx).batch
        digest = conversation_source_request_digest(
            conversation_id=cid,
            started_on=DAY,
            protocol=proto,
            batch=batch,
            after_turn=True,
            omit_tool_call_ids=frozenset(),
        )
        return ConversationSourceEnvelope.create(
            conversation_id=cid,
            started_on=DAY,
            protocol=proto,
            batch=batch,
            after_turn=True,
            omit_tool_call_ids=frozenset(),
            delivery_id=digest,
            request_digest=digest,
            recorded_at=at,
        )

    pi_b1 = [
        {"type": "session", "id": "s1", "cwd": str(repo_a)},
        {
            "type": "message",
            "id": "u1",
            "timestamp": "2026-12-26T09:00:00Z",
            "message": {"role": "user", "content": "轮1"},
        },
        {
            "type": "message",
            "id": "a1",
            "timestamp": "2026-12-26T09:00:05Z",
            "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "text", "text": "好1"}]},
        },
        {
            "type": "message",
            "id": "u2",
            "timestamp": "2026-12-26T09:01:00Z",
            "message": {"role": "user", "content": "轮2"},
        },
        {
            "type": "message",
            "id": "a2",
            "timestamp": "2026-12-26T09:01:05Z",
            "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "text", "text": "好2"}]},
        },
    ]
    pi_b2 = [
        {"type": "session", "id": "s1", "cwd": str(repo_a)},
        {
            "type": "message",
            "id": "u3",
            "timestamp": "2026-12-26T09:02:00Z",
            "message": {"role": "user", "content": "轮3"},
        },
        {
            "type": "message",
            "id": "a3",
            "timestamp": "2026-12-26T09:02:05Z",
            "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "text", "text": "好3"}]},
        },
    ]
    cx_b1 = [
        {"type": "session_meta", "timestamp": "2026-12-26T09:00:00Z", "payload": {"cwd": str(repo_a)}},
        {"type": "event_msg", "timestamp": "2026-12-26T09:00:01Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:02Z",
            "payload": {"type": "message", "role": "user", "content": "轮1"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:00:03Z",
            "payload": {"type": "message", "role": "assistant", "content": "好1"},
        },
        {"type": "turn_context", "timestamp": "2026-12-26T09:01:00Z", "payload": {"cwd": str(repo_a)}},
        {"type": "event_msg", "timestamp": "2026-12-26T09:01:01Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:02Z",
            "payload": {"type": "message", "role": "user", "content": "轮2"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:01:03Z",
            "payload": {"type": "message", "role": "assistant", "content": "好2"},
        },
    ]
    cx_b2 = [
        {"type": "session_meta", "timestamp": "2026-12-26T09:02:00Z", "payload": {"cwd": str(repo_a)}},
        {"type": "event_msg", "timestamp": "2026-12-26T09:02:01Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:02:02Z",
            "payload": {"type": "message", "role": "user", "content": "轮3"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:02:03Z",
            "payload": {"type": "message", "role": "assistant", "content": "好3"},
        },
    ]
    for proto, b1_recs, b2_recs in (("pi", pi_b1, pi_b2), ("codex_rollout", cx_b1, cx_b2)):
        cid = f"r7-xb-{proto}"
        log = WorkspaceLog(tmp_path / f"pick_{cid}", zone=UTC, recent_days=7, home=home)
        env1 = _env_at(proto, cid, b1_recs, 0, _at("09:01"))
        with staged_workspaces(_ConvParts(log), proto, {"records": b1_recs}, env1.batch, explicit_cwd=str(repo_a)):
            log.commit_on_start(env1)
        env2 = _env_at(proto, cid, b2_recs, 4, _at("09:03"))
        with staged_workspaces(_ConvParts(log), proto, {"records": b2_recs}, env2.batch, explicit_cwd="unknown"):
            log.commit_on_start(env2)
        assert [t.workspace for t in with_workspaces(session_turns(env1, question_tools=()), log)] == [canon_a, canon_a]
        assert [t.workspace for t in with_workspaces(session_turns(env2, question_tools=()), log)] == [None]

    # 3) P1-4: DSH 后端直接剥离独立 tool/call(habitus_recall_workspace) 与带 toolName 的普通文本 tool/result
    dsh_standalone_only = [
        {
            "type": "tool/call",
            "time": 1792998001000,
            "data": {"callId": "r-sa", "name": "habitus_recall_workspace", "arguments": {"query": "q"}},
        },
        {
            "type": "tool/result",
            "time": 1792998002000,
            "data": {
                "message": {
                    "role": "tool",
                    "toolCallId": "r-sa",
                    "toolName": "habitus_recall_workspace",
                    "content": [{"type": "text", "text": "secret"}],
                }
            },
        },
    ]
    with pytest.raises(AllStrippedBatchError):
        reg.adapt("dsh", {"records": dsh_standalone_only}, _ctx("dsh-sa-only"))

    dsh_standalone_mixed = [
        {"type": "turn/start", "time": 1792998000000, "data": {"turn": 1}},
        {
            "type": "user/message",
            "time": 1792998000500,
            "data": {"source": {"kind": "user"}, "content": [{"type": "text", "text": "查一下"}]},
        },
        *dsh_standalone_only,
        {
            "type": "assistant/message",
            "time": 1792998003000,
            "data": {"message": {"role": "assistant", "content": [{"type": "text", "text": "完成了"}]}},
        },
        {"type": "turn/end", "time": 1792998004000, "data": {"turn": 1, "reason": "completed"}},
    ]
    dsh_mixed_msgs = reg.adapt("dsh", {"records": dsh_standalone_mixed}, _ctx("dsh-sa-mix")).batch.messages
    assert [m.role for m in dsh_mixed_msgs] == [ConversationMessageRole.PROMPT, ConversationMessageRole.COMPLETION]
    assert all("secret" not in str(m.content) for m in dsh_mixed_msgs)


def test_r8_codex_signoff_async_accepted_receipt_never_splits_before_user_reply(tmp_path: Path) -> None:
    """R8 Codex 复核 P1-3 端到端回归：
    同批包含 主任务 -> request_user_input_async -> {"accepted":true} 回执 -> read_file 及结果 -> 用户选「现在就做」-> 最终答复。
    必须只拆成 2 轮（主任务含 read_file，提醒执行轮从用户真实回复处开始），绝不在 {"accepted":true} 回执处提前拆轮！"""

    class _Clock:
        def __init__(self, moment: datetime) -> None:
            self.moment = moment

        def __call__(self) -> datetime:
            return self.moment

    clock = _Clock(_at("09:00"))
    store = OutletStore(tmp_path / "r8_async" / "session" / "outlet")
    said = {"session": SaidLog(tmp_path / "r8_async" / "session", lane="session")}
    outlet = ReminderOutlet({"session": store}, lease=timedelta(minutes=30), claim_limit=5, said=said, clock=clock)
    req = OpenRequest(
        "session.20261226.s-k0080.r1", "s-k0080", "该写周报了", _at("18:00"), _at("09:00"), 1, DAY, "session"
    )
    outlet.publish("session", [req], now=_at("09:00"))
    outlet.claim("codex", "cx-r8", _at("09:01"), 1)

    same_batch_records = [
        {"type": "event_msg", "timestamp": "2026-12-26T09:02:00Z", "payload": {"type": "task_started"}},
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:02:01Z",
            "payload": {"type": "message", "role": "user", "content": "先帮我看一下主线代码"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:02:02Z",
            "payload": {
                "type": "function_call",
                "call_id": "c-r8-async",
                "name": "request_user_input_async",
                "arguments": json.dumps(
                    {"questions": [{"title": "该写周报了", "options": list(OPTIONS)}]}, ensure_ascii=False
                ),
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:02:03Z",
            "payload": {"type": "function_call_output", "call_id": "c-r8-async", "output": '{"accepted":true}'},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:02:04Z",
            "payload": {
                "type": "function_call",
                "call_id": "c-rf",
                "name": "read_file",
                "arguments": '{"path":"main.py"}',
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:02:05Z",
            "payload": {"type": "function_call_output", "call_id": "c-rf", "output": "MAIN_CODE"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:02:10Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": '<send_user_message_question_reply>\n[{"questionItemId":"[\\"request_user_input_async\\",\\"c-r8-async\\",0]","question":"该写周报了","answer":"现在就做"}]\n</send_user_message_question_reply>',
                    }
                ],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-26T09:02:20Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "周报已写完。"}],
            },
        },
    ]
    env = _envelope("codex_rollout", "cx-r8", same_batch_records, _at("09:02:25"))
    clock.moment = _at("09:02:25")
    assert outlet.observe_envelope(env) == 1

    class _FakeLane:
        reminders = build_session_reminders(outlet)

    accepted = _accepted_in_envelope(
        _FakeLane(),  # type: ignore[arg-type]
        env,
        ("request_user_input",),
        frozenset({"request_user_input_async"}),
    )
    turns = session_turns(
        env,
        question_tools=("request_user_input",),
        async_tools=frozenset({"request_user_input_async"}),
        accepted_questions=accepted,
    )
    assert len(turns) == 2
    assert turns[0].instruction == "先帮我看一下主线代码"
    assert any("MAIN_CODE" in m.content for m in turns[0].messages)
    assert all("MAIN_CODE" not in m.content for m in turns[1].messages)
    answered = _FakeLane.reminders.answered_questions(frozenset({"c-r8-async"}), _at("09:02:25"), "cx-r8")  # type: ignore[union-attr]
    assert without_answered(turns[1], answered).instruction == ACCEPTED_ANSWERED_LABEL
