from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from habitus.foundation.workspace import WorkspaceScopeMode
from habitus.integrations.http_api.recall_scope import resolve_recall_scope
from habitus.integrations.http_api.schemas import RecallRequest, RememberRequest
from habitus.pre.conversation import (
    ConversationAdapterContext,
    ConversationMessageRole,
)
from habitus.pre.conversation.adapters import PiConversationAdapter
from habitus.pre.conversation.pi_strip import PI_RECALL_TOOL_NAME

NOW = datetime(2026, 4, 14, 10, 0, tzinfo=UTC)


def test_http_schemas_and_recall_scope_distinguish_missing_empty_invalid_and_git_cwd(tmp_path: Path) -> None:
    repo = (tmp_path / "home" / "my-repo").resolve()
    (repo / ".git").mkdir(parents=True)
    plain = (tmp_path / "home" / "plain").resolve()
    plain.mkdir(parents=True)

    req_default = RecallRequest(query="hello")
    assert req_default.cwd is None
    assert req_default.fail_closed is False
    assert req_default.include_profile is True
    assert resolve_recall_scope(req_default.cwd).mode is WorkspaceScopeMode.UNSCOPED

    for bad in ("", "   ", "/tmp/a\nb", "/tmp/a\x00b"):
        with pytest.raises(ValidationError):
            RecallRequest(query="hello", cwd=bad)
        with pytest.raises(ValidationError):
            RememberRequest(
                conversation_id="c1",
                started_on="2026-04-14",
                protocol="pi",
                payload={"records": []},
                start_sequence=0,
                occurred_at=NOW,
                cwd=bad,
            )

    policy_plain = resolve_recall_scope(plain.as_posix(), include_profile=False)
    assert policy_plain.mode is WorkspaceScopeMode.GLOBAL_ONLY
    assert policy_plain.exclude_tools is True
    assert policy_plain.include_profile is False

    policy_tmp = resolve_recall_scope("/private/tmp/scratch", include_profile=False)
    assert policy_tmp.mode is WorkspaceScopeMode.GLOBAL_ONLY

    habitus_repo = Path(__file__).resolve().parents[3]
    policy_git = resolve_recall_scope(habitus_repo.as_posix(), include_profile=False)
    assert policy_git.mode is WorkspaceScopeMode.STRICT_WORKSPACE
    assert policy_git.workspace == habitus_repo.resolve().as_posix()
    assert policy_git.exclude_tools is True
    assert policy_git.include_profile is False


def test_pi_backend_strips_recall_tool_pairs_and_resets_in_turn_on_emptied_terminals() -> None:
    adapter = PiConversationAdapter()
    ctx = ConversationAdapterContext("pi-strip-test", 0, NOW)

    payload = {
        "records": [
            {
                "type": "message",
                "id": "u1",
                "message": {"role": "user", "content": [{"type": "text", "text": "第一轮"}]},
            },
            {
                "type": "message",
                "id": "a1",
                "message": {
                    "role": "assistant",
                    "stopReason": "toolUse",
                    "content": [
                        {"type": "toolCall", "id": "rc1", "name": PI_RECALL_TOOL_NAME, "arguments": {"query": "test"}},
                        {"type": "toolCall", "id": "b1", "name": "bash", "arguments": {"cmd": "pytest"}},
                    ],
                },
            },
            {
                "type": "message",
                "id": "r1",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "rc1",
                    "toolName": PI_RECALL_TOOL_NAME,
                    "content": [{"type": "text", "text": "<history_reference>secret</history_reference>"}],
                },
            },
            {
                "type": "message",
                "id": "r-orphan",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "rc-orphan",
                    "toolName": PI_RECALL_TOOL_NAME,
                    "content": [{"type": "text", "text": "late orphan"}],
                },
            },
            {
                "type": "message",
                "id": "r2",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "b1",
                    "toolName": "bash",
                    "content": [{"type": "text", "text": "ok"}],
                },
            },
            {
                "type": "message",
                "id": "a2",
                "message": {
                    "role": "assistant",
                    "stopReason": "stop",
                    "content": [
                        {"type": "toolCall", "id": "rc2", "name": PI_RECALL_TOOL_NAME, "arguments": {"query": "tail"}}
                    ],
                },
            },
            {
                "type": "message",
                "id": "u2",
                "message": {"role": "user", "content": [{"type": "text", "text": "第二轮"}]},
            },
            {
                "type": "message",
                "id": "a3",
                "message": {
                    "role": "assistant",
                    "stopReason": "error",
                    "errorMessage": "502 bad gateway",
                    "content": [
                        {"type": "toolCall", "id": "rc3", "name": PI_RECALL_TOOL_NAME, "arguments": {"query": "err"}}
                    ],
                },
            },
            {
                "type": "message",
                "id": "u3",
                "message": {"role": "user", "content": [{"type": "text", "text": "第三轮"}]},
            },
            {"type": "message", "id": "a4", "message": {"role": "assistant", "stopReason": "stop", "content": []}},
            {
                "type": "message",
                "id": "u4",
                "message": {"role": "user", "content": [{"type": "text", "text": "第四轮"}]},
            },
        ]
    }
    adapted = adapter.adapt(payload, ctx)
    msgs = adapted.batch.messages
    assert all(m.tool_name != PI_RECALL_TOOL_NAME for m in msgs)
    assert all("secret" not in str(m.content) for m in msgs)
    prompts = [m for m in msgs if m.role is ConversationMessageRole.PROMPT]
    assert [p.content for p in prompts] == ["第一轮", "第二轮", "第三轮", "第四轮"]
    assert [p.mid_turn for p in prompts] == [False, False, False, False]
    completions = [m for m in msgs if m.role is ConversationMessageRole.COMPLETION]
    assert any("502 bad gateway" in str(c.content) for c in completions)


def test_http_scope_mode_validation_and_pi_all_stripped_zero_advance(tmp_path: Path) -> None:
    import asyncio

    from habitus.integrations.http_api.recall_scope import zero_advance_remember
    from habitus.memory.conversation import ConversationAddress
    from habitus.pre.conversation.adapters import PiAllStrippedBatchError
    from habitus.runtime.workspace_ingress import build_batch_workspace_record

    habitus_repo = Path(__file__).resolve().parents[3].resolve()

    with pytest.raises(ValueError, match="unscoped"):
        resolve_recall_scope(habitus_repo.as_posix(), scope_mode="unscoped")
    with pytest.raises(ValueError, match="requires a valid cwd"):
        resolve_recall_scope(None, scope_mode="strict_workspace")
    with pytest.raises(ValueError, match="git repository root"):
        resolve_recall_scope("/private/tmp/not-a-git-repo", scope_mode="strict_workspace")
    p_global = resolve_recall_scope(None, scope_mode="global_only", include_profile=False)
    assert p_global.mode is WorkspaceScopeMode.GLOBAL_ONLY and p_global.include_profile is False
    p_strict = resolve_recall_scope(habitus_repo.as_posix(), scope_mode="strict_workspace", include_profile=False)
    assert p_strict.mode is WorkspaceScopeMode.STRICT_WORKSPACE and p_strict.workspace == habitus_repo.as_posix()

    adapter = PiConversationAdapter()
    ctx = ConversationAdapterContext("pi-all-stripped", 5, NOW)
    only_recall = {
        "records": [
            {
                "type": "message",
                "id": "a1",
                "message": {
                    "role": "assistant",
                    "stopReason": "toolUse",
                    "content": [
                        {"type": "toolCall", "id": "rc1", "name": PI_RECALL_TOOL_NAME, "arguments": {"query": "q"}}
                    ],
                },
            },
            {
                "type": "message",
                "id": "r1",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "rc1",
                    "toolName": PI_RECALL_TOOL_NAME,
                    "content": [{"type": "text", "text": "res"}],
                },
            },
            {"type": "message", "id": "a2", "message": {"role": "assistant", "stopReason": "stop", "content": []}},
        ]
    }
    with pytest.raises(PiAllStrippedBatchError) as exc_info:
        adapter.adapt(only_recall, ctx)
    assert exc_info.value.ignored_items >= 3

    class _FakeRuntime:
        async def conversation_cursor(self, _addr: ConversationAddress) -> int:
            return 5

    res = asyncio.run(
        zero_advance_remember(
            _FakeRuntime(),
            ConversationAddress("pi-all-stripped", NOW.date()),
            after_turn=True,
            ignored_items=exc_info.value.ignored_items,
        )
    )
    assert res.next_sequence == 5
    assert res.jobs == []
    assert res.ignored_items == exc_info.value.ignored_items

    from habitus.foundation.workspace import WorkspaceEntryState
    from habitus.pre.conversation import (
        ConversationBatch,
        ConversationMessage,
        ConversationToolResultContentMode,
        ConversationToolResultStatus,
    )

    repo_a = habitus_repo.as_posix()
    batch = ConversationBatch(
        "cc-cont",
        (
            ConversationMessage(
                message_id="m0",
                role=ConversationMessageRole.TOOL_RESULT,
                sequence=0,
                occurred_at=NOW,
                content="prev-turn tool output",
                tool_call_id="t0",
                tool_name="bash",
                tool_status=ConversationToolResultStatus.COMPLETED,
                content_mode=ConversationToolResultContentMode.INLINE,
            ),
            ConversationMessage(
                message_id="m1",
                role=ConversationMessageRole.PROMPT,
                sequence=1,
                occurred_at=NOW,
                content="new prompt in repo a",
            ),
        ),
    )
    cc_payload = {
        "records": [
            {
                "type": "user",
                "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": "ok"}]},
            },
            {
                "type": "user",
                "cwd": repo_a,
                "origin": {"kind": "human"},
                "message": {"role": "user", "content": "new prompt in repo a"},
            },
        ]
    }
    rec = build_batch_workspace_record("claude_code", cc_payload, batch, explicit_cwd=None)
    assert rec is not None
    assert rec.batch_state is WorkspaceEntryState.INHERIT
    assert any(m.logical_message_id == "m1" and m.workspace == repo_a for m in rec.messages)

    other_git = (tmp_path / "other_git").resolve()
    (other_git / ".git").mkdir(parents=True)
    pi_batch = ConversationBatch(
        "pi-contradict",
        (
            ConversationMessage(
                message_id="pm0",
                role=ConversationMessageRole.PROMPT,
                sequence=0,
                occurred_at=NOW,
                content="hello",
            ),
        ),
    )
    pi_payload = {
        "records": [
            {"type": "session", "version": 3, "id": "s1", "cwd": repo_a},
            {"type": "message", "id": "u1", "message": {"role": "user", "content": "hello"}},
        ]
    }
    rec_contra = build_batch_workspace_record(
        "pi", pi_payload, pi_batch, explicit_cwd=other_git.as_posix(), home=tmp_path
    )
    assert rec_contra is not None
    assert rec_contra.batch_state is WorkspaceEntryState.EXPLICIT_UNSCOPED
    assert rec_contra.batch_workspace is None
    assert rec_contra.messages == ()

    from habitus.pre.conversation.adapters import ConversationProtocolError

    bare_empty = {
        "records": [{"type": "message", "id": "a1", "message": {"role": "assistant", "stopReason": "stop", "content": []}}]
    }
    with pytest.raises(ConversationProtocolError) as bare_exc:
        adapter.adapt(bare_empty, ctx)
    assert not isinstance(bare_exc.value, PiAllStrippedBatchError)

    p_unscoped = resolve_recall_scope(None, include_profile=False)
    assert p_unscoped.mode is WorkspaceScopeMode.UNSCOPED
    assert p_unscoped.include_profile is False
