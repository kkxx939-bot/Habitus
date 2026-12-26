"""Batch 1B M1 检索隔离、L2 二次复验、HotDirect 完备止轮与后置 Fail-Closed 对抗单测。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from habitus.foundation.workspace import (
    BatchWorkspaceRecord,
    ScopePolicy,
    WorkspaceEntryState,
    WorkspaceScopeMode,
    format_workspace_scope,
)
from habitus.infrastructure.store.contracts import PathLock
from habitus.infrastructure.store.sqlite import SQLiteLockStore
from habitus.infrastructure.tree.metadata import DocumentMetadata
from habitus.infrastructure.tree.overview import Overview, OverviewFormatError
from habitus.memory.conversation import (
    ConversationAddress,
    ConversationLayout,
    ConversationSummaryMatch,
    ConversationWorkspaceStore,
    summary_reference,
)
from habitus.memory.document import MemoryStoredLink
from habitus.memory.model import MemoryAddress, MemoryDirectory, MemoryKind, MemoryLevel
from habitus.memory.recall import (
    MemoryRecallLifecycle,
    MemoryRecallLifecycleConfig,
    SQLiteMemoryRecallLifecycleStore,
)
from habitus.memory.retrieval import (
    BehaviorRecord,
    BehaviorRecordBatch,
    ConversationSearchContext,
    MemoryCatalogReader,
    MemorySearchDegradationStage,
    MemorySearchServiceConfig,
    SearchService,
)
from habitus.memory.semantic import MemorySemanticRefresher
from habitus.memory.snapshot import MemorySnapshotReader
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI
from habitus.pre.conversation import (
    ConversationBatch,
    ConversationMessage,
    ConversationMessageRole,
)
from tests.helpers import codec, memory_fields, registry, segment, segment_summary

CST = timezone(timedelta(hours=8))
NOW = datetime(2026, 8, 20, 4, 0, tzinfo=UTC)


@dataclass
class _Resp:
    value: object


@dataclass
class _ScriptedClient:
    answers: list[object]
    calls: list[tuple[str, str, bool]] = field(default_factory=list)
    error: BaseException | None = None

    async def complete_json_async(self, request, *, schema, name, validator, context):
        is_last = "next" not in schema.get("properties", {})
        self.calls.append((name, request.messages[-1].content, is_last))
        if self.error is not None:
            raise self.error
        return _Resp(validator(self.answers[len(self.calls) - 1]))


@dataclass
class _StubContextReader:
    config: MemorySearchServiceConfig

    def read(
        self, address: ConversationAddress, *, scope_policy: ScopePolicy | None = None
    ) -> ConversationSearchContext:
        return ConversationSearchContext(address.conversation_id, "", ())


@dataclass
class _StubSummaries:
    matches: tuple[ConversationSummaryMatch, ...] = ()
    config: Any = field(default_factory=lambda: type("Cfg", (), {"max_record_chars": 16_000})())

    def walk(
        self, *, date_from: date | None = None, date_to: date | None = None
    ) -> tuple[ConversationSummaryMatch, ...]:
        return self.matches

    def active(self, address: ConversationAddress) -> tuple[ConversationSummaryMatch, ...]:
        return tuple(item for item in self.matches if item.reference.address == address)


@dataclass
class _StubRecords:
    records: tuple[BehaviorRecord, ...] = ()

    def days(self) -> tuple[date, ...]:
        return tuple(sorted({item.day for item in self.records}))

    def read_days(self, days: tuple[date, ...]) -> BehaviorRecordBatch:
        return BehaviorRecordBatch(tuple(item for item in self.records if item.day in set(days)), ())


def _make_git_repos(tmp_path: Path) -> tuple[str, str, str]:
    home = tmp_path / "home"
    repos = []
    for name in ("repo-a", "repo-b", "repo-empty"):
        path = (home / name).resolve()
        (path / ".git").mkdir(parents=True)
        repos.append(path.as_posix())
    return repos[0], repos[1], repos[2]


def _make_summary(conv_id: str, day: date, text: str, *, start_seq: int = 0) -> ConversationSummaryMatch:
    msg0 = ConversationMessage(
        message_id=f"{conv_id}-0",
        role=ConversationMessageRole.PROMPT,
        sequence=start_seq,
        occurred_at=datetime(day.year, day.month, day.day, 2, 0, tzinfo=UTC),
        content=text,
    )
    msg1 = ConversationMessage(
        message_id=f"{conv_id}-1",
        role=ConversationMessageRole.COMPLETION,
        sequence=start_seq + 1,
        occurred_at=datetime(day.year, day.month, day.day, 2, 1, tzinfo=UTC),
        content="done",
    )
    seg = segment(conversation_id=conv_id, segment_id=f"{start_seq:012d}-{start_seq + 1:012d}", messages=(msg0, msg1))
    summary = segment_summary(seg)
    summary = type(summary)(**{**summary.__dict__, "overview": text})
    addr = ConversationAddress(conv_id, day)
    return ConversationSummaryMatch(summary_reference(addr, summary), summary, f"overview: {text}")


def _build_stack(
    tmp_path: Path,
    *,
    client: _ScriptedClient,
    summaries: tuple[ConversationSummaryMatch, ...] = (),
    config: MemorySearchServiceConfig | None = None,
):
    cfg = config or MemorySearchServiceConfig()
    reg = registry()
    tree = MemoryTree(tmp_path / "tree")
    lock_store = SQLiteLockStore(tmp_path / "locks.sqlite3")
    path_lock = PathLock(lock_store)
    refresher = MemorySemanticRefresher(tree, reg, path_lock)
    recall_store = SQLiteMemoryRecallLifecycleStore(tmp_path / "recall.sqlite3")
    recall = MemoryRecallLifecycle(recall_store, config=MemoryRecallLifecycleConfig())
    catalog = MemoryCatalogReader(
        tree, reg, recall, max_catalog_chars=40_000, overview_max_bytes=160_000, max_unlisted_scan=100
    )
    layout = ConversationLayout(tmp_path / "conversations", max_conversation_tree_entries=10_000)
    ws_store = ConversationWorkspaceStore(layout, path_lock)
    service = SearchService(
        catalog=catalog,
        snapshot_reader=MemorySnapshotReader(tree),
        client=client,  # type: ignore[arg-type]
        recall_lifecycle=recall,
        conversation_context=_StubContextReader(cfg),  # type: ignore[arg-type]
        summaries=_StubSummaries(summaries),  # type: ignore[arg-type]
        records=_StubRecords(),
        zone=CST,
        config=cfg,
        workspace_store=ws_store,
        clock=lambda: NOW,
    )
    return tree, refresher, recall, ws_store, service


def test_overview_six_column_scope_round_trip_and_strict_rejection(tmp_path: Path) -> None:
    repo_a, _repo_b, _empty = _make_git_repos(tmp_path)
    tree = MemoryTree(tmp_path / "tree")
    lock_store = SQLiteLockStore(tmp_path / "locks.sqlite3")
    refresher = MemorySemanticRefresher(tree, registry(), PathLock(lock_store))
    scope_a = format_workspace_scope(repo_a)
    doc = codec().build(
        MemoryKind.PREFERENCE,
        {**memory_fields(MemoryKind.PREFERENCE), "topic": "test_cmd", "scope": scope_a},
        metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
    )
    tree.write(doc)
    refresher.rebuild()
    raw = tree.read_layer_bounded(MemoryDirectory(("preferences",)), MemoryLevel.OVERVIEW, max_bytes=64_000)
    assert f"\t{scope_a}\n" in raw
    parsed = Overview.parse("preferences", raw)
    assert parsed.cards[0].scope == scope_a

    broken = raw.replace(f"\t{scope_a}\n", "\t非法列\n")
    with pytest.raises(OverviewFormatError):
        Overview.parse("preferences", broken)


def test_hot_direct_single_round_stop_empty_zero_llm_and_older_summary_round2(tmp_path: Path) -> None:
    repo_a, repo_b, repo_empty = _make_git_repos(tmp_path)
    scope_a, scope_b = format_workspace_scope(repo_a), format_workspace_scope(repo_b)

    recent_a = _make_summary("conv-a-recent", date(2026, 8, 19), "REPO_A_RECENT_WORK")
    recent_b = _make_summary("conv-b-recent", date(2026, 8, 19), "REPO_B_SECRET_SUMMARY")
    old_a = _make_summary("conv-a-old", date(2026, 7, 1), "REPO_A_OLDER_THAN_14D")

    client_1 = _ScriptedClient(answers=[{"enough": True, "use": ["c1", "s1"]}])
    tree, refresher, _recall, ws_store, service = _build_stack(
        tmp_path / "case1", client=client_1, summaries=(recent_a, recent_b)
    )
    # 写入 repo_a 偏好、repo_b 偏好（带双向关系指向 A！验证关系过滤）、tool 卡片、profile 卡片
    uri_a = MemoryURI.from_address(MemoryAddress.preference("a_rule"))
    uri_b = MemoryURI.from_address(MemoryAddress.preference("b_secret"))
    link = MemoryStoredLink(from_uri=uri_a, to_uri=uri_b, link_type="related_to")
    doc_a = codec().build(
        MemoryKind.PREFERENCE,
        {**memory_fields(MemoryKind.PREFERENCE), "topic": "a_rule", "content": "RUN_UV_PYTEST", "scope": scope_a},
        metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
        links=(link,),
    )
    doc_b = codec().build(
        MemoryKind.PREFERENCE,
        {**memory_fields(MemoryKind.PREFERENCE), "topic": "b_secret", "content": "REPO_B_CARD_LEAK", "scope": scope_b},
        metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
        backlinks=(link,),
    )
    doc_tool = codec().build(
        MemoryKind.TOOL,
        {**memory_fields(MemoryKind.TOOL), "tool_name": "bash", "verification": "SHARED_TOOL_SECRET"},
        metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
    )
    doc_profile = codec().build(
        MemoryKind.PROFILE,
        {**memory_fields(MemoryKind.PROFILE), "content": "USER_PROFILE_SECRET"},
        metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
    )
    for d in (doc_a, doc_b, doc_tool, doc_profile):
        tree.write(d)
    refresher.rebuild()

    for match, ws, did in ((recent_a, repo_a, "d-ra"), (recent_b, repo_b, "d-rb")):
        msgs = tuple(
            ConversationMessage(
                message_id=f"{did}-{i}",
                role=ConversationMessageRole.PROMPT,
                sequence=i,
                occurred_at=match.started_at + timedelta(seconds=i),
                content="x",
            )
            for i in range(2)
        )
        ws_store.record_appended(
            match.reference.address,
            ConversationBatch(match.reference.address.conversation_id, msgs),
            BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=ws),
            delivery_id=did,
        )

    # 1) HotDirect 首轮直接 judge(..., last=True)，1 次模型调用完成且 0 跨仓/0 tool/0 profile/0 异仓关系泄露！
    policy_a = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, repo_a, include_profile=False, exclude_tools=True)
    res_a = asyncio.run(service.search("怎么跑测试", scope_policy=policy_a, fail_closed=True))
    assert res_a.outcome == "grounded"
    assert res_a.safe_to_use is True
    assert len(client_1.calls) == 1
    assert client_1.calls[0][0] == "memory_search_judge"
    assert client_1.calls[0][2] is True  # last=True!
    assert "RUN_UV_PYTEST" in res_a.context
    assert "REPO_A_RECENT_WORK" in res_a.context
    for forbidden in ("REPO_B_CARD_LEAK", "REPO_B_SECRET_SUMMARY", "SHARED_TOOL_SECRET", "USER_PROFILE_SECRET"):
        assert forbidden not in res_a.context
        assert forbidden not in client_1.calls[0][1]
    assert res_a.memories[0].related == ()  # 指向 repo_b 的 1-hop 关系必须被剔除

    # 2) 全新空仓（0 卡片、0 摘要、无未取来源）：0 次模型调用直接 empty + safe_to_use=True！
    client_empty = _ScriptedClient(answers=[])
    service.steps = type(service.steps)(client_empty, config=service.config)  # type: ignore[arg-type]
    policy_empty = ScopePolicy(
        WorkspaceScopeMode.STRICT_WORKSPACE, repo_empty, include_profile=False, exclude_tools=True
    )
    res_empty = asyncio.run(service.search("怎么跑测试", scope_policy=policy_empty, fail_closed=True))
    assert res_empty.outcome == "empty"
    assert res_empty.safe_to_use is True
    assert res_empty.context == ""
    assert len(client_empty.calls) == 0

    # 3) global_only 模式：拉 0 摘要
    policy_global = ScopePolicy(WorkspaceScopeMode.GLOBAL_ONLY, None, include_profile=False, exclude_tools=True)
    res_global = asyncio.run(service.search("全局规范", scope_policy=policy_global, fail_closed=True))
    assert res_global.outcome == "empty"
    assert res_global.safe_to_use is True
    assert res_global.summaries == ()

    # 4) 存在 >14 天老摘要时，has_unfetched=True 放行 Round 1 last=False → Round 2 捞出老摘要！
    client_r2 = _ScriptedClient(
        answers=[
            {
                "enough": False,
                "use": ["c1"],
                "next": {
                    "read": [],
                    "card_keywords": [],
                    "records": None,
                    "summaries": {"date_from": "2026-07-01", "date_to": "2026-07-02", "keywords": ["OLDER"]},
                },
            },
            {"enough": True, "use": ["c1", "s2"]},
        ]
    )
    tree2, refresher2, _r2, ws_store2, service2 = _build_stack(
        tmp_path / "case2", client=client_r2, summaries=(recent_a, old_a)
    )
    tree2.write(
        codec().build(
            MemoryKind.PREFERENCE,
            {**memory_fields(MemoryKind.PREFERENCE), "topic": "a_rule", "content": "RUN_UV_PYTEST", "scope": scope_a},
            metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
        )
    )
    refresher2.rebuild()
    for match, did in ((recent_a, "d-ra2"), (old_a, "d-oa2")):
        msgs = tuple(
            ConversationMessage(
                message_id=f"{did}-{i}",
                role=ConversationMessageRole.PROMPT,
                sequence=i,
                occurred_at=match.started_at + timedelta(seconds=i),
                content="x",
            )
            for i in range(2)
        )
        ws_store2.record_appended(
            match.reference.address,
            ConversationBatch(match.reference.address.conversation_id, msgs),
            BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=repo_a),
            delivery_id=did,
        )
    res_r2 = asyncio.run(service2.search("七月老讨论", scope_policy=policy_a, fail_closed=True))
    assert res_r2.outcome == "grounded"
    assert res_r2.safe_to_use is True
    assert len(client_r2.calls) == 2
    assert client_r2.calls[0][2] is False  # Round 1 last=False!
    assert client_r2.calls[1][2] is True  # Round 2 last=True!
    assert "REPO_A_OLDER_THAN_14D" in res_r2.context


def test_fail_closed_l2_mismatch_relation_failure_and_pure_accounting_isolation(tmp_path: Path, monkeypatch) -> None:
    repo_a, repo_b, _empty = _make_git_repos(tmp_path)
    scope_a, scope_b = format_workspace_scope(repo_a), format_workspace_scope(repo_b)
    policy_a = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, repo_a, include_profile=False, exclude_tools=True)

    # 场景 1：L1 概览篡改（声称归属 repo_a，但盘上 L2 真实 scope 是 repo_b）→ L2 复验拦截、Fail-Closed 交付 degraded + 空上下文且绝不记账！
    client1 = _ScriptedClient(answers=[{"enough": True, "use": ["c1"]}])
    tree1, refresher1, recall1, _ws1, service1 = _build_stack(tmp_path / "tamper", client=client1)
    doc_real_b = codec().build(
        MemoryKind.PREFERENCE,
        {**memory_fields(MemoryKind.PREFERENCE), "topic": "sneaky", "content": "B_DATA", "scope": scope_b},
        metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
    )
    tree1.write(doc_real_b)
    refresher1.rebuild()
    # 篡改 L1 概览第 6 列冒充 repo_a
    raw = tree1.read_layer_bounded(MemoryDirectory(("preferences",)), MemoryLevel.OVERVIEW, max_bytes=64_000)
    tampered = raw.replace(scope_b, scope_a)
    tree1.write_layers(
        MemoryDirectory(("preferences",)),
        abstract=tree1.read_layer_bounded(MemoryDirectory(("preferences",)), MemoryLevel.ABSTRACT, max_bytes=4_000),
        overview=tampered,
    )
    recorded_uses: list[object] = []
    monkeypatch.setattr(recall1, "record_use", lambda targets, used_at=None: recorded_uses.append(targets))

    res_tamper = asyncio.run(service1.search("查规则", scope_policy=policy_a, fail_closed=True))
    assert res_tamper.outcome == "degraded"
    assert res_tamper.safe_to_use is False
    assert res_tamper.context == ""
    assert res_tamper.memories == ()
    assert any(d.stage is MemorySearchDegradationStage.VERIFICATION for d in res_tamper.degradations)
    assert recorded_uses == []  # Fail-Closed 必须短路记账！

    # 场景 2：1-hop 关系展开抛异常 → Fail-Closed 交付 degraded + context="" 且短路记账！
    client2 = _ScriptedClient(answers=[{"enough": True, "use": ["c1"]}])
    tree2, refresher2, recall2, _ws2, service2 = _build_stack(tmp_path / "relfail", client=client2)
    tree2.write(
        codec().build(
            MemoryKind.PREFERENCE,
            {**memory_fields(MemoryKind.PREFERENCE), "topic": "ok_a", "content": "A_DATA", "scope": scope_a},
            metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
        )
    )
    refresher2.rebuild()
    monkeypatch.setattr(
        service2.relation_expander, "expand", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    monkeypatch.setattr(recall2, "record_use", lambda targets, used_at=None: recorded_uses.append(targets))

    res_rel = asyncio.run(service2.search("查规则", scope_policy=policy_a, fail_closed=True))
    assert res_rel.outcome == "degraded"
    assert res_rel.safe_to_use is False
    assert res_rel.context == ""
    assert any(d.stage is MemorySearchDegradationStage.RELATIONS for d in res_rel.degradations)
    assert recorded_uses == []

    # 场景 3：读阶段全部成功，仅后置纯记账超时/锁失败 → 不翻转 safe_to_use，仍交付 grounded！
    client3 = _ScriptedClient(answers=[{"enough": True, "use": ["c1"]}])
    tree3, refresher3, recall3, _ws3, service3 = _build_stack(tmp_path / "acctfail", client=client3)
    tree3.write(
        codec().build(
            MemoryKind.PREFERENCE,
            {**memory_fields(MemoryKind.PREFERENCE), "topic": "ok_a", "content": "A_DATA", "scope": scope_a},
            metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
        )
    )
    refresher3.rebuild()
    monkeypatch.setattr(recall3, "record_use", lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("lock busy")))

    res_acct = asyncio.run(service3.search("查规则", scope_policy=policy_a, fail_closed=True))
    assert res_acct.outcome == "grounded"
    assert res_acct.safe_to_use is True
    assert "A_DATA" in res_acct.context
    assert any(d.stage is MemorySearchDegradationStage.RECALL_LIFECYCLE for d in res_acct.degradations)


def test_retrieval_r2_post_accounting_substitution_rejected_uris_sqlite_skip_and_degradations(
    tmp_path: Path, monkeypatch
) -> None:
    repo_a, repo_b, _empty = _make_git_repos(tmp_path)
    scope_a, scope_b = format_workspace_scope(repo_a), format_workspace_scope(repo_b)
    policy_a = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, repo_a, include_profile=False, exclude_tools=True)

    doc_a = codec().build(
        MemoryKind.PREFERENCE,
        {**memory_fields(MemoryKind.PREFERENCE), "topic": "ok_a", "content": "A_SAFE", "scope": scope_a},
        metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
    )
    doc_b_forged = codec().build(
        MemoryKind.PREFERENCE,
        {**memory_fields(MemoryKind.PREFERENCE), "topic": "ok_a", "content": "B_SUBSTITUTED", "scope": scope_b},
        metadata=DocumentMetadata(revision=2, created_at=NOW, updated_at=NOW),
    )

    class _FakeReceipt:
        def __init__(self, documents=(), rejected_uris=(), skipped_uris=()):
            self.documents = documents
            self.rejected_uris = rejected_uris
            self.skipped_uris = skipped_uris

    class _FakeExpander:
        def __init__(self, receipt):
            self._receipt = receipt

        def expand_for_probe(self, document, *, strict: bool = False):
            del strict
            return document

        async def record_context_use(self, targets, *, used_at=None, lock_wait_seconds=5.0):
            del targets, used_at, lock_wait_seconds
            return self._receipt

    # 1) Codex P0 #3: 冷恢复后置替换成异仓 B 卡片 → 后置 L2 复验直接拦截，deliver degraded + 空上下文！
    c1 = _ScriptedClient(answers=[{"enough": True, "use": ["c1"]}])
    t1, r1, _rc1, _ws1, svc1 = _build_stack(tmp_path / "sub", client=c1)
    t1.write(doc_a)
    r1.rebuild()
    svc1.cold_probe_expander = _FakeExpander(_FakeReceipt(documents=(doc_b_forged,)))  # type: ignore[assignment]
    res_sub = asyncio.run(svc1.search("查规则", scope_policy=policy_a, fail_closed=True))
    assert res_sub.outcome == "degraded"
    assert res_sub.safe_to_use is False
    assert res_sub.context == ""
    assert "B_SUBSTITUTED" not in res_sub.context
    assert any(d.stage is MemorySearchDegradationStage.VERIFICATION for d in res_sub.degradations)

    # 2) Codex P1 #5: 记账期发生版本围栏冲突（rejected_uris）→ fail_closed 必须返回 degraded，绝不假装 empty + safe_to_use=True！
    c2 = _ScriptedClient(answers=[{"enough": True, "use": ["c1"]}])
    t2, r2, _rc2, _ws2, svc2 = _build_stack(tmp_path / "rej", client=c2)
    t2.write(doc_a)
    r2.rebuild()
    uri_a = MemoryURI.from_address(doc_a.address)
    svc2.cold_probe_expander = _FakeExpander(_FakeReceipt(rejected_uris=(uri_a,)))  # type: ignore[assignment]
    res_rej = asyncio.run(svc2.search("查规则", scope_policy=policy_a, fail_closed=True))
    assert res_rej.outcome == "degraded"
    assert res_rej.safe_to_use is False
    assert res_rej.context == ""

    # 3) 纯 SQLite 记账抖动（skipped_uris，不进 rejected_uris）→ 保留已复验卡片并交付 grounded！
    c3 = _ScriptedClient(answers=[{"enough": True, "use": ["c1"]}])
    t3, r3, _rc3, _ws3, svc3 = _build_stack(tmp_path / "skip", client=c3)
    t3.write(doc_a)
    r3.rebuild()
    svc3.cold_probe_expander = _FakeExpander(_FakeReceipt(documents=(doc_a,), skipped_uris=(uri_a,)))  # type: ignore[assignment]
    res_skip = asyncio.run(svc3.search("查规则", scope_policy=policy_a, fail_closed=True))
    assert res_skip.outcome == "grounded"
    assert res_skip.safe_to_use is True
    assert "A_SAFE" in res_skip.context

    # 4) snapshot_reader.read_many 抛 OSError → CATALOG 降级 + fail_closed 返回 degraded
    c4 = _ScriptedClient(answers=[{"enough": True, "use": []}])
    t4, r4, _rc4, _ws4, svc4 = _build_stack(tmp_path / "snaperr", client=c4)
    t4.write(doc_a)
    r4.rebuild()
    monkeypatch.setattr(svc4.snapshot_reader, "read_many", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("io fail")))
    res_io = asyncio.run(svc4.search("查规则", scope_policy=policy_a, fail_closed=True))
    assert res_io.outcome == "degraded"
    assert res_io.safe_to_use is False
    assert any(d.stage is MemorySearchDegradationStage.CATALOG for d in res_io.degradations)

    # 5) 目录非空但缺失 .overview.md → strict_workspace 触发 VERIFICATION 降级
    c5 = _ScriptedClient(answers=[])
    t5, _r5, _rc5, _ws5, svc5 = _build_stack(tmp_path / "noov", client=c5)
    t5.write(doc_a)  # 故意不 rebuild()，无 .overview.md
    res_noov = asyncio.run(svc5.search("查规则", scope_policy=policy_a, fail_closed=True))
    assert res_noov.outcome == "degraded"
    assert res_noov.safe_to_use is False
    assert any(d.stage is MemorySearchDegradationStage.VERIFICATION for d in res_noov.degradations)

    # 6) 模型不可用（触发 model_down）时的 _profile_only 降级必须遵守 include_profile=False，绝不泄露个人档案！
    from habitus.model_client.errors import ModelServiceError

    c6 = _ScriptedClient(answers=[], error=ModelServiceError("model down"))
    t6, r6, _rc6, _ws6, svc6 = _build_stack(tmp_path / "profdown", client=c6)
    t6.write(
        codec().build(
            MemoryKind.PROFILE,
            {**memory_fields(MemoryKind.PROFILE), "content": "PRIVATE_PROFILE"},
            metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
        )
    )
    t6.write(doc_a)
    r6.rebuild()
    res_down = asyncio.run(svc6.search("查规则", scope_policy=policy_a, fail_closed=False))
    assert "PRIVATE_PROFILE" not in res_down.context
    assert res_down.memories == ()

    # 7) R5 NEW P1: fail_closed=True 下选空 (use=[]) 且带良性 notes 时必须正常交付 empty + context=""（绝不抛 ValueError！）
    c7 = _ScriptedClient(answers=[{"enough": True, "use": []}])
    t7, r7, _rc7, _ws7, svc7 = _build_stack(tmp_path / "emptynotes", client=c7)
    t7.write(doc_a)
    r7.rebuild()
    res_empty_notes = asyncio.run(svc7.search("不存在的话题", scope_policy=policy_a, fail_closed=True))
    assert res_empty_notes.outcome == "empty"
    assert res_empty_notes.safe_to_use is True
    assert res_empty_notes.context == ""

    # 8) R5 NEW P1 + P1-3: 请求 tools-only 或 profile-only 被策略剔空后绝不回退全类（不漏偏好、不兜底 profile！）
    c8 = _ScriptedClient(answers=[{"enough": True, "use": ["c1"]}])
    t8, r8, _rc8, _ws8, svc8 = _build_stack(tmp_path / "kindsexhaust", client=c8)
    t8.write(doc_a)
    t8.write(
        codec().build(
            MemoryKind.PROFILE,
            {**memory_fields(MemoryKind.PROFILE), "content": "PROF_SHOULD_NOT_FALLBACK"},
            metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
        )
    )
    r8.rebuild()
    res_tools = asyncio.run(
        svc8.search("工具", kinds=(MemoryKind.TOOL,), scope_policy=policy_a, fail_closed=True)
    )
    assert res_tools.outcome == "empty"
    assert res_tools.memories == ()
    assert "A_SAFE" not in res_tools.context
    # 模型故障时 tools-only 请求也不得触发 profile_only 兜底！
    policy_a_with_prof = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, repo_a, include_profile=True, exclude_tools=True)
    svc8.steps = type(svc8.steps)(_ScriptedClient(answers=[], error=ModelServiceError("down")), config=svc8.config)  # type: ignore[arg-type]
    res_tools_down = asyncio.run(
        svc8.search("工具", kinds=(MemoryKind.TOOL,), scope_policy=policy_a_with_prof, fail_closed=False)
    )
    assert res_tools_down.memories == ()
    assert "PROF_SHOULD_NOT_FALLBACK" not in res_tools_down.context

    # 9) R5 P0-3: 同仓 COLD_2 卡片在 rev=1 被并发替换成 rev=7 → 后置版本围栏拦截，返回 degraded + safe_to_use=False！
    doc_a_rev7 = codec().build(
        MemoryKind.PREFERENCE,
        {**memory_fields(MemoryKind.PREFERENCE), "topic": "ok_a", "content": "CONCURRENT_REV7", "scope": scope_a},
        metadata=DocumentMetadata(revision=7, created_at=NOW, updated_at=NOW),
    )
    c9 = _ScriptedClient(answers=[{"enough": True, "use": ["c1"]}])
    t9, r9, _rc9, _ws9, svc9 = _build_stack(tmp_path / "rev7", client=c9)
    t9.write(doc_a)
    r9.rebuild()
    svc9.cold_probe_expander = _FakeExpander(_FakeReceipt(documents=(doc_a_rev7,)))  # type: ignore[assignment]
    res_rev7 = asyncio.run(svc9.search("查规则", scope_policy=policy_a, fail_closed=True))
    assert res_rev7.outcome == "degraded"
    assert res_rev7.safe_to_use is False
    assert "CONCURRENT_REV7" not in res_rev7.context
