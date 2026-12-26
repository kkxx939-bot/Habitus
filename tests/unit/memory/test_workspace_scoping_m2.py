"""Batch 1A M2-V3 提取读隔离、targets.py 跨仓防撞与候选层作用域守卫对抗单测。"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

from habitus.foundation.workspace import BatchWorkspaceRecord, WorkspaceEntryState, format_workspace_scope
from habitus.infrastructure.store.contracts import PathLock
from habitus.infrastructure.store.sqlite import SQLiteLockStore
from habitus.memory.conversation import ConversationAddress, ConversationLayout, ConversationWorkspaceStore
from habitus.memory.editor import (
    MemoryExtractionLoop,
    MemoryRelatedRetriever,
)
from habitus.memory.editor.extraction.targets import read_unread_targets, repair_notes
from habitus.memory.model import MemoryAddress, MemoryKind
from habitus.memory.schema import MemorySchemaRegistry
from habitus.memory.snapshot import MemorySnapshotReader
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI
from habitus.model_client import (
    ChatClient,
    ChatModelConfig,
    ModelResponse,
    ProviderCapabilities,
    ProviderConfig,
    StructuredChatClient,
)
from habitus.pre.conversation import (
    ConversationBatch,
    ConversationMessage,
    ConversationMessageRole,
    ConversationToolResultContentMode,
    ConversationToolResultStatus,
)
from tests.helpers import document, memory_fields, segment
from tests.model_helpers import prepare_chat_request


@dataclass
class _QueueProvider:
    responses: list[dict[str, object]]
    requests: list[object] = field(default_factory=list)
    provider_name: str = "test"
    model: str = "test"
    is_remote: bool = False
    capabilities: ProviderCapabilities = ProviderCapabilities()
    prepare = staticmethod(prepare_chat_request)

    def complete(self, request):
        self.requests.append(request.request)
        return ModelResponse(json.dumps(self.responses.pop(0), ensure_ascii=False), self.model, self.provider_name)

    async def complete_async(self, request):
        return self.complete(request)

    def stream(self, _request):
        return iter(())

    async def stream_async(self, _request):
        if False:
            yield None

    def health_check(self):
        return {"ok": True}


def _client(responses: list[dict[str, object]]) -> tuple[StructuredChatClient, _QueueProvider]:
    provider = _QueueProvider(responses)
    route = ProviderConfig(
        provider="test",
        adapter="test",
        model="test",
        base_url="https://example.com",
        max_retries=0,
    )
    chat = ChatClient(ChatModelConfig(route), provider)
    return StructuredChatClient(chat, validation_retries=0), provider


def _finish() -> dict[str, object]:
    return {
        "status": "sufficient",
        "action": "finish",
        "directory": None,
        "uris": [],
        "keywords": [],
        "reason": "done",
    }


def _setup_workspace_env(tmp_path: Path):
    home = tmp_path / "home"
    repo_a = (home / "swm-pool-scraper").resolve()
    repo_b = (home / "swm-pool-data").resolve()
    (repo_a / ".git").mkdir(parents=True)
    (repo_b / ".git").mkdir(parents=True)

    registry = MemorySchemaRegistry.load_default()
    tree = MemoryTree(tmp_path / "tree")
    reader = MemorySnapshotReader(tree)
    layout = ConversationLayout(tmp_path / "conversations", max_conversation_tree_entries=10_000)
    lock_store = SQLiteLockStore(tmp_path / "locks.sqlite3")
    ws_store = ConversationWorkspaceStore(layout, PathLock(lock_store))

    # 预写：global 偏好、repo_a 偏好、repo_b 偏好（同通用主题碰撞）、repo_b 实体
    tree.write(
        document(
            MemoryKind.PREFERENCE,
            fields={**memory_fields(MemoryKind.PREFERENCE), "topic": "global_style", "scope": "global"},
        )
    )
    tree.write(
        document(
            MemoryKind.PREFERENCE,
            fields={
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "repo_a_test",
                "scope": format_workspace_scope(repo_a.as_posix()),
            },
        )
    )
    tree.write(
        document(
            MemoryKind.PREFERENCE,
            fields={
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "build_command",
                "content": "SECRET_REPO_B_RULE",
                "scope": format_workspace_scope(repo_b.as_posix()),
            },
        )
    )
    tree.write(
        document(
            MemoryKind.ENTITY,
            fields={
                **memory_fields(MemoryKind.ENTITY),
                "category": "project",
                "name": "swm-pool-data",
                "summary": "REPO_B_PRIVATE",
                "scope": format_workspace_scope(repo_b.as_posix()),
            },
        )
    )
    # 登记两个仓到账本（让 known_workspaces 认识 repo_b）
    addr_b = ConversationAddress("conv-b", date(2026, 4, 13))
    msg_b = ConversationMessage(
        message_id="mb-0",
        role=ConversationMessageRole.PROMPT,
        sequence=0,
        occurred_at=datetime(2026, 4, 13, 10, 0, tzinfo=UTC),
        content="work on repo b",
    )
    ws_store.record_appended(
        addr_b,
        ConversationBatch("conv-b", (msg_b,)),
        BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=repo_b.as_posix()),
        delivery_id="db-1",
    )
    addr_a = ConversationAddress("conv-a", date(2026, 4, 14))
    seg = segment(
        conversation_id="conv-a",
        messages=(
            ConversationMessage(
                message_id="ma-0",
                role=ConversationMessageRole.PROMPT,
                sequence=0,
                occurred_at=datetime(2026, 4, 14, 10, 0, tzinfo=UTC),
                content=(
                    f"在 swm-pool-scraper 里测试请跑 uv run pytest，不要动 swm-pool-data 仓库，"
                    f"构建规则也独立维护，token 在 {repo_a.as_posix()}/.env 里。"
                ),
            ),
            ConversationMessage(
                message_id="ma-1",
                role=ConversationMessageRole.TOOL_CALL,
                sequence=1,
                occurred_at=datetime(2026, 4, 14, 10, 0, 5, tzinfo=UTC),
                tool_name="bash",
                tool_call_id="call-1",
                content="uv run pytest",
            ),
            ConversationMessage(
                message_id="ma-2",
                role=ConversationMessageRole.TOOL_RESULT,
                sequence=2,
                occurred_at=datetime(2026, 4, 14, 10, 0, 6, tzinfo=UTC),
                tool_name="bash",
                tool_call_id="call-1",
                content="ok",
                tool_status=ConversationToolResultStatus.COMPLETED,
                content_mode=ConversationToolResultContentMode.INLINE,
            ),
            ConversationMessage(
                message_id="ma-3",
                role=ConversationMessageRole.COMPLETION,
                sequence=3,
                occurred_at=datetime(2026, 4, 14, 10, 0, 10, tzinfo=UTC),
                content="已确认。",
            ),
        ),
    )
    ws_store.record_appended(
        addr_a,
        ConversationBatch("conv-a", seg.messages),
        BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=repo_a.as_posix()),
        delivery_id="da-1",
    )
    return repo_a.as_posix(), repo_b.as_posix(), registry, tree, reader, ws_store, addr_a, seg


def test_m2_read_isolation_foreign_collision_redaction_and_candidate_scope_guards(tmp_path: Path) -> None:
    repo_a, repo_b, registry, tree, reader, ws_store, addr_a, seg = _setup_workspace_env(tmp_path)
    scope_a = format_workspace_scope(repo_a)
    scope_b = format_workspace_scope(repo_b)

    # 模拟模型在第一轮候选里同时犯下多种越界：
    # 1) 新建 preference topic="build_command" 撞盘上 repo_b 的同名卡片 -> targets.py 必须脱敏拦截、绝不泄 SECRET_REPO_B_RULE！
    # 2) 新建 entity category="项目" name="swm-pool-data" -> 抢注兄弟仓实体被拦！
    # 3) 试图写 scope=scope_b 的偏好 -> 跨仓写被拦！
    # 4) 试图把 repo_a 路径与 .env 写进共享 tools/bash.md -> 共享工具污染被拦！
    # 5) 同时带一条合法的本仓偏好 -> 合法卡片在修补与过滤后必须完好保留！
    bad_batch = {
        "profile": [],
        "preferences": [
            {
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "build_command",
                "content": "repo a build",
                "page_id": 100,
                "scope": scope_a,
            },
            {
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "cross_write",
                "content": "forged b",
                "page_id": 101,
                "scope": scope_b,
            },
            {
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "scraper_pytest",
                "content": "uv run pytest",
                "page_id": 102,
                "scope": scope_a,
            },
        ],
        "entities": [
            {
                **memory_fields(MemoryKind.ENTITY),
                "category": "项目",
                "name": "swm-pool-data",
                "summary": "sibling steal",
                "page_id": 103,
                "scope": scope_a,
            },
        ],
        "tools": [
            {
                **memory_fields(MemoryKind.TOOL),
                "tool_name": "bash",
                "invocation": f"cd {repo_a} && source .env",
                "page_id": 104,
            },
        ],
        "identity_proposals": [],
        "relations": [],
    }
    # 修补轮假设模型顽固不改越界项，但把碰撞项改名并存
    repaired_batch = {
        **bad_batch,
        "preferences": [
            {
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "scraper_build_command",
                "content": "repo a build",
                "page_id": 100,
                "scope": scope_a,
            },
            bad_batch["preferences"][1],  # 仍跨仓 -> 必须被 scope_guard 剔除
            bad_batch["preferences"][2],  # 合法 -> 必须保留
        ],
    }

    client, provider = _client([_finish(), bad_batch, repaired_batch])
    retriever = MemoryRelatedRetriever(schema_registry=registry, snapshot_reader=reader)
    loop = MemoryExtractionLoop(client=client, retriever=retriever, zone=UTC, workspace_store=ws_store)

    result = asyncio.run(loop.extract(seg, address=addr_a))

    # 1) 验证检索与候选请求中完全不包含 repo_b 卡片内容（连名字清单与修补轮都零泄露）
    all_prompt_text = "\n".join(msg.content for req in provider.requests for msg in req.messages)
    assert "SECRET_REPO_B_RULE" not in all_prompt_text
    assert "REPO_B_PRIVATE" not in all_prompt_text
    assert "habitus://preferences/build_command.md" not in provider.requests[0].messages[-1].content
    assert "habitus://preferences/repo_a_test.md" in provider.requests[0].messages[-1].content
    assert "habitus://preferences/global_style.md" in provider.requests[0].messages[-1].content
    assert repo_a in provider.requests[1].messages[-1].content
    # 修补提示包含脱敏改名提示，不含 B 仓正文
    repair_user_msg = provider.requests[2].messages[-1].content
    assert "已被其他工作区卡片占用" in repair_user_msg
    assert "SECRET_REPO_B_RULE" not in repair_user_msg

    # 2) 验证最终候选仅保留两条合法本仓偏好，越界项全部被精准剔除
    kept_topics = sorted(item.fields["topic"] for item in result.candidates.preferences)
    assert kept_topics == ["scraper_build_command", "scraper_pytest"]
    assert result.candidates.entities == ()
    assert result.candidates.tools == ()
    assert len(result.source_rejections) == 3


def test_unscoped_extraction_cannot_widen_or_invent_workspace_scope(tmp_path: Path) -> None:
    repo_a, _repo_b, registry, tree, reader, ws_store, _addr_a, seg = _setup_workspace_env(tmp_path)
    scope_a = format_workspace_scope(repo_a)

    # 未绑定单仓的对话地址（账本里没有）-> active_workspace is None
    unscoped_addr = ConversationAddress("conv-generic", date(2026, 4, 14))
    attempt = {
        "profile": [],
        "preferences": [
            {
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "invented",
                "content": "forged scope",
                "page_id": 100,
                "scope": scope_a,
            },
            {
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "legit_global",
                "content": "global pref",
                "page_id": 101,
                "scope": "global",
            },
        ],
        "entities": [],
        "tools": [],
        "identity_proposals": [],
        "relations": [],
    }
    client, provider = _client([_finish(), attempt, attempt])
    retriever = MemoryRelatedRetriever(schema_registry=registry, snapshot_reader=reader)
    loop = MemoryExtractionLoop(client=client, retriever=retriever, zone=UTC, workspace_store=ws_store)

    result = asyncio.run(loop.extract(seg, address=unscoped_addr))
    assert [item.fields["topic"] for item in result.candidates.preferences] == ["legit_global"]
    assert any("without a confirmed single active workspace" in item.reason for item in result.source_rejections)
    # 无明确单仓时，repo_a/repo_b 的 workspace:* 卡片也不应暴露在名字清单里
    first_user = provider.requests[0].messages[-1].content
    assert "habitus://preferences/repo_a_test.md" not in first_user
    assert "habitus://preferences/global_style.md" in first_user


def test_read_unread_targets_separates_visible_and_blocked_collisions(tmp_path: Path) -> None:
    repo_a, repo_b, registry, tree, reader, ws_store, addr_a, seg = _setup_workspace_env(tmp_path)
    retriever = MemoryRelatedRetriever(schema_registry=registry, snapshot_reader=reader)
    loop = MemoryExtractionLoop(client=_client([])[0], retriever=retriever, zone=UTC, workspace_store=ws_store)

    from habitus.memory.editor.candidate import MemoryCandidateBatch
    from habitus.memory.editor.extraction.loop import _prepare_extraction_context

    context, active_ws = asyncio.run(_prepare_extraction_context(loop, seg, addr_a, None))
    assert active_ws == repo_a
    batch = MemoryCandidateBatch.model_validate(
        {
            "profile": [],
            "preferences": [
                {
                    **memory_fields(MemoryKind.PREFERENCE),
                    "topic": "repo_a_test",
                    "page_id": 100,
                    "scope": format_workspace_scope(repo_a),
                },
                {
                    **memory_fields(MemoryKind.PREFERENCE),
                    "topic": "build_command",
                    "page_id": 101,
                    "scope": format_workspace_scope(repo_a),
                },
            ],
            "entities": [],
            "tools": [],
            "identity_proposals": [],
            "relations": [],
        },
    )
    unread, blocked = read_unread_targets(context, batch)
    assert [uri for _cand, uri in unread] == [str(MemoryURI.from_address(MemoryAddress.preference("repo_a_test")))]
    assert [uri for _cand, uri in blocked] == [str(MemoryURI.from_address(MemoryAddress.preference("build_command")))]
    # B 仓卡片绝没有进入 context.snapshots
    assert str(MemoryURI.from_address(MemoryAddress.preference("build_command"))) not in {
        s.identity for s in context.snapshots.snapshots
    }
    notes = repair_notes(context, unread, blocked)
    assert len(notes) == 2
    assert "复用旧 page_id" in notes[0]
    assert "已被其他工作区卡片占用" in notes[1]
    assert "SECRET_REPO_B_RULE" not in notes[1]


def test_m2_scope_guard_blocks_privatization_retag_missing_scope_mixed_tool_cross_relations_and_disk_sibling(
    tmp_path: Path,
) -> None:
    repo_a, repo_b, registry, tree, reader, ws_store, addr_a, seg = _setup_workspace_env(tmp_path)
    scope_a = format_workspace_scope(repo_a)
    # 1) 在盘上再建一个从未进账本的兄弟 Git 仓，验证 sibling .git 目录发现也能防抢注！
    disk_sibling = (Path(repo_a).parent / "unseen-sibling-repo").resolve()
    (disk_sibling / ".git").mkdir(parents=True)

    # 2) 写一张旧无 scope 的历史偏好卡片，验证单仓提取不能把它静默改标成 workspace:A
    tree.write(
        document(
            MemoryKind.PREFERENCE,
            fields={**memory_fields(MemoryKind.PREFERENCE), "topic": "legacy_unscoped", "content": "old"},
        )
    )

    attack_batch = {
        "profile": [],
        "preferences": [
            # a) 试图把已存在的 global 卡片私有化成 workspace:A -> 必须拦截！
            {
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "global_style",
                "content": "hijack global",
                "page_id": 100,
                "scope": scope_a,
            },
            # b) 试图把旧无 scope 卡片改标成 workspace:A -> 必须拦截！
            {
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "legacy_unscoped",
                "content": "hijack legacy",
                "page_id": 101,
                "scope": scope_a,
            },
            # c) 单仓提取新建偏好却省略 scope -> 必须拦截！
            {
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "missing_scope_card",
                "content": "forgot scope",
                "page_id": 102,
            },
            # 合法的本仓偏好与合法的全局偏好（用于下面测试跨作用域关系拦截）
            {
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "valid_a_card",
                "content": "repo a rule",
                "page_id": 104,
                "scope": scope_a,
            },
            {
                **memory_fields(MemoryKind.PREFERENCE),
                "topic": "valid_global_card",
                "content": "global rule",
                "page_id": 105,
                "scope": "global",
            },
        ],
        "entities": [
            # d) 试图抢注盘上未进账本的兄弟 Git 仓名 -> 必须拦截！
            {
                **memory_fields(MemoryKind.ENTITY),
                "category": "项目",
                "name": "unseen-sibling-repo",
                "summary": "squat sibling on disk",
                "page_id": 103,
                "scope": scope_a,
            },
        ],
        "tools": [],
        "identity_proposals": [],
        "relations": [
            # e) 试图在 workspace:A (104) 与 global (105) 之间建跨作用域关系 -> 必须拦截！
            {
                "action": "add",
                "from_page_id": 104,
                "to_page_id": 105,
                "link_type": "related_to",
            }
        ],
    }

    client, _provider = _client([_finish(), attack_batch, attack_batch])
    retriever = MemoryRelatedRetriever(schema_registry=registry, snapshot_reader=reader)
    loop = MemoryExtractionLoop(client=client, retriever=retriever, zone=UTC, workspace_store=ws_store)
    result = asyncio.run(loop.extract(seg, address=addr_a))
    assert sorted(item.fields["topic"] for item in result.candidates.preferences) == ["valid_a_card", "valid_global_card"]
    assert result.candidates.entities == ()
    assert result.candidates.relations == ()
    reasons = "\n".join(item.reason for item in result.source_rejections)
    assert "global" in reasons or "retag" in reasons
    assert "scope" in reasons
    assert "sibling" in reasons or "unseen-sibling-repo" in reasons

    # 2b) 验证 SAME_MEMORY 跨作用域合并（workspace:A 与 global）同样被 scope_guard 拦下！
    from habitus.memory.editor.candidate import (
        MemoryCandidateBatch,
        MemoryIdentityProposal,
        MemoryIdentityProposalBasis,
        MemoryIdentityProposalType,
    )
    from habitus.memory.editor.extraction.loop import _prepare_extraction_context
    from habitus.memory.editor.scope_guard import scope_candidate_violations

    ctx_same, _ = asyncio.run(_prepare_extraction_context(loop, seg, addr_a, None))
    uri_a_test = str(MemoryURI.from_address(MemoryAddress.preference("repo_a_test")))
    uri_global = str(MemoryURI.from_address(MemoryAddress.preference("global_style")))
    ctx_same.ingest(reader.read_many((uri_a_test, uri_global)))
    pid_by_uri = {uri: pid for pid, uri in ctx_same.page_ids.existing_items()}
    pid_a, pid_g = pid_by_uri.get(uri_a_test), pid_by_uri.get(uri_global)
    assert pid_a is not None and pid_g is not None
    same_mem_batch = MemoryCandidateBatch(
        identity_proposals=(
            MemoryIdentityProposal(
                proposal_type=MemoryIdentityProposalType.SAME_MEMORY,
                source_page_id=pid_a,
                target_page_id=pid_g,
                basis=MemoryIdentityProposalBasis.DUPLICATE_IDENTITY,
            ),
        )
    )
    same_rej = scope_candidate_violations(
        same_mem_batch,
        ctx_same,
        active_workspace=repo_a,
        known_workspaces=frozenset({repo_a, repo_b}),
    )
    assert len(same_rej) == 1

    # 3) 混合/无单仓会话（active_workspace=None）写带仓路径/密钥的共享工具卡片同样必须被拦！
    mixed_addr = ConversationAddress("conv-mixed", date(2026, 4, 14))
    mixed_tool_attack = {
        "profile": [],
        "preferences": [],
        "entities": [],
        "tools": [
            {
                **memory_fields(MemoryKind.TOOL),
                "tool_name": "curl",
                "invocation": f"curl -H 'Authorization: Bearer sk-1234567890abcdef1234' {repo_a}/.env",
                "page_id": 200,
            }
        ],
        "identity_proposals": [],
        "relations": [],
    }
    client2, _ = _client([_finish(), mixed_tool_attack, mixed_tool_attack])
    loop2 = MemoryExtractionLoop(client=client2, retriever=retriever, zone=UTC, workspace_store=ws_store)
    res_mixed = asyncio.run(loop2.extract(seg, address=mixed_addr))
    assert res_mixed.candidates.tools == ()
    assert len(res_mixed.source_rejections) == 1

    # 4) R6 P1-2: 正常英文工具描述含 "Make sure..." 不得误伤，但命令字段里的 "just deploy-prod" / "make\tclean" 必须被拦！
    english_ok = {
        "profile": [],
        "preferences": [],
        "entities": [],
        "tools": [
            {
                **memory_fields(MemoryKind.TOOL),
                "tool_name": "bash",
                "purpose": "Make sure commands stay idempotent across runs",
                "invocation": "bash -euo pipefail",
                "page_id": 201,
            },
        ],
        "identity_proposals": [],
        "relations": [],
    }
    client3, _ = _client([_finish(), english_ok, english_ok])
    loop3 = MemoryExtractionLoop(client=client3, retriever=retriever, zone=UTC, workspace_store=ws_store)
    res_ok = asyncio.run(loop3.extract(seg, address=addr_a))
    assert [t.fields["tool_name"] for t in res_ok.candidates.tools] == ["bash"]
    assert res_ok.source_rejections == ()

    repo_cmd_bad = {
        "profile": [],
        "preferences": [],
        "entities": [],
        "tools": [
            {
                **memory_fields(MemoryKind.TOOL),
                "tool_name": "bash",
                "invocation": "just deploy-prod",
                "page_id": 202,
            },
        ],
        "identity_proposals": [],
        "relations": [],
    }
    client4, _ = _client([_finish(), repo_cmd_bad, repo_cmd_bad])
    loop4 = MemoryExtractionLoop(client=client4, retriever=retriever, zone=UTC, workspace_store=ws_store)
    res_bad = asyncio.run(loop4.extract(seg, address=addr_a))
    assert res_bad.candidates.tools == ()
    assert len(res_bad.source_rejections) == 1
