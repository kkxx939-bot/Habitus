"""Batch 1A 工作区事实源、ConversationSourceEnvelope 兼容性与 ConversationWorkspaceStore 对抗单测。"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from habitus.conversation import (
    ConversationSourceEnvelope,
    conversation_source_request_digest,
)
from habitus.foundation.workspace import (
    BatchWorkspaceRecord,
    MessageWorkspaceAssignment,
    ScopePolicy,
    WorkspaceEntryState,
    WorkspaceScopeMode,
    canonicalize_strict_workspace,
    canonicalize_workspace,
    is_valid_card_scope,
)
from habitus.infrastructure.store.contracts import PathLock
from habitus.infrastructure.store.sqlite import SQLiteLockStore
from habitus.memory.conversation import (
    ConversationAddress,
    ConversationLayout,
    ConversationWorkspaceConflictError,
    ConversationWorkspaceStore,
)
from habitus.memory.conversation.interruption import interruption_messages
from habitus.pre.conversation import ConversationBatch, ConversationMessage, ConversationMessageRole


def _git_repo(base: Path, name: str) -> str:
    repo = base / name
    (repo / ".git").mkdir(parents=True)
    return repo.resolve().as_posix()


def _msg(
    seq: int,
    text: str,
    *,
    logical_id: str | None = None,
    part_index: int | None = None,
    part_count: int | None = None,
    at_second: int | None = None,
) -> ConversationMessage:
    return ConversationMessage(
        message_id=f"m-{seq}",
        logical_message_id=logical_id,
        logical_part_index=part_index,
        logical_part_count=part_count,
        role=ConversationMessageRole.PROMPT,
        sequence=seq,
        occurred_at=datetime(2026, 4, 14, 10, 0, seq if at_second is None else at_second, tzinfo=UTC),
        content=text,
    )


def _store(tmp_path: Path, *, max_file_bytes: int = 65_536) -> ConversationWorkspaceStore:
    layout = ConversationLayout(tmp_path / "conversations", max_conversation_tree_entries=10_000)
    lock_store = SQLiteLockStore(tmp_path / "locks.sqlite3")
    return ConversationWorkspaceStore(layout, PathLock(lock_store), max_file_bytes=max_file_bytes)


def test_strict_workspace_rejects_temp_non_git_and_files_while_keeping_d2_compat(tmp_path: Path) -> None:
    home = tmp_path / "home"
    git_dir = home / "code" / "repo-a"
    (git_dir / ".git").mkdir(parents=True)
    plain_dir = home / "plain-folder"
    plain_dir.mkdir(parents=True)
    regular_file = git_dir / "README.md"
    regular_file.write_text("hi", encoding="utf-8")

    # D2 兼容函数允许普通非 Git 目录
    assert canonicalize_workspace(str(plain_dir), home=home) == plain_dir.resolve().as_posix()
    # 严格工作区校验拒绝非 Git 目录、普通文件、系统临时目录与泛目录
    assert canonicalize_strict_workspace(str(git_dir), home=home) == git_dir.resolve().as_posix()
    assert canonicalize_strict_workspace(str(plain_dir), home=home) is None
    assert canonicalize_strict_workspace(str(regular_file), home=home) is None
    assert canonicalize_strict_workspace(str(home), home=home) is None
    assert canonicalize_strict_workspace("/var/folders/xx/yy/T/scratch") is None
    assert canonicalize_strict_workspace("/private/tmp/demo") is None

    assert is_valid_card_scope("global") is True
    assert is_valid_card_scope(f"workspace:{git_dir.resolve().as_posix()}") is True
    assert is_valid_card_scope("workspace:relative/path") is False
    assert is_valid_card_scope("workspace:/tmp/a\tb") is False
    assert is_valid_card_scope("other") is False


def test_source_envelope_v2_backward_compat_and_zero_upgrade_409(tmp_path: Path) -> None:
    home = tmp_path / "home"
    repo_a = _git_repo(home, "repo-a")
    batch = ConversationBatch("conv-1", (_msg(0, "hello"),))
    digest_without = conversation_source_request_digest(
        conversation_id="conv-1",
        started_on=date(2026, 4, 14),
        protocol="normalized",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
    )
    env_legacy = ConversationSourceEnvelope.create(
        conversation_id="conv-1",
        started_on=date(2026, 4, 14),
        protocol="normalized",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        delivery_id="a" * 64,
        request_digest=digest_without,
        recorded_at=datetime(2026, 4, 14, 10, 0, tzinfo=UTC),
    )
    raw_legacy = env_legacy.to_dict()
    assert "batch_workspaces" not in raw_legacy
    assert ConversationSourceEnvelope.from_dict(raw_legacy) == env_legacy

    # 显式 null 必须被拒收，避免重编码字节漂移
    with pytest.raises(ValueError, match="batch_workspaces"):
        ConversationSourceEnvelope.from_dict({**raw_legacy, "batch_workspaces": None})

    # 附带 batch_workspaces 时，request_digest 绑定工作区元数据（与无工作区旧请求及异仓请求区分），且 14 键可无损往返
    repo_b = _git_repo(home, "repo-b")
    bw = BatchWorkspaceRecord(
        batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE,
        batch_workspace=repo_a,
        messages=(MessageWorkspaceAssignment("m-0", WorkspaceEntryState.EXPLICIT_WORKSPACE, repo_a),),
    )
    bw_b = BatchWorkspaceRecord(
        batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE,
        batch_workspace=repo_b,
        messages=(MessageWorkspaceAssignment("m-0", WorkspaceEntryState.EXPLICIT_WORKSPACE, repo_b),),
    )
    digest_a = conversation_source_request_digest(
        conversation_id="conv-1",
        started_on=date(2026, 4, 14),
        protocol="normalized",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        batch_workspaces=bw,
    )
    digest_b = conversation_source_request_digest(
        conversation_id="conv-1",
        started_on=date(2026, 4, 14),
        protocol="normalized",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        batch_workspaces=bw_b,
    )
    assert digest_a != digest_without
    assert digest_a != digest_b
    env_scoped = ConversationSourceEnvelope.create(
        conversation_id="conv-1",
        started_on=date(2026, 4, 14),
        protocol="normalized",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        delivery_id="a" * 64,
        request_digest=digest_a,
        recorded_at=datetime(2026, 4, 14, 10, 0, tzinfo=UTC),
        batch_workspaces=bw,
    )
    assert env_scoped.request_digest == digest_a
    assert env_scoped.source_record_digest != env_legacy.source_record_digest
    assert ConversationSourceEnvelope.from_dict(env_scoped.to_dict()) == env_scoped


def test_workspace_ledger_idempotency_conflict_idle_seal_prune_and_overflow(tmp_path: Path) -> None:
    home = tmp_path / "home"
    repo_a = _git_repo(home, "repo-a")
    repo_b = _git_repo(home, "repo-b")
    store = _store(tmp_path)
    addr = ConversationAddress("conv-ledger", date(2026, 4, 14))

    # 1) 切分逻辑 ID 锚定 + 同 delivery_id 崩溃恢复重放幂等
    b1 = ConversationBatch(
        "conv-ledger",
        (
            _msg(0, "p0-a", logical_id="log-0", part_index=0, part_count=2, at_second=0),
            _msg(1, "p0-b", logical_id="log-0", part_index=1, part_count=2, at_second=0),
        ),
    )
    bw1 = BatchWorkspaceRecord(
        batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE,
        batch_workspace=repo_a,
        messages=(MessageWorkspaceAssignment("log-0", WorkspaceEntryState.EXPLICIT_WORKSPACE, repo_a),),
    )
    first = store.record_appended(addr, b1, bw1, delivery_id="d-1")
    replayed = store.record_appended(addr, b1, bw1, delivery_id="d-1")
    assert replayed == first
    assert store.resolve_range_workspace(addr, 0, 1) == repo_a

    # 2) 不同 delivery_id 携带冲突仓标覆盖已写序号必须拒收
    bw_conflict = BatchWorkspaceRecord(
        batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE,
        batch_workspace=repo_b,
    )
    with pytest.raises(ConversationWorkspaceConflictError):
        store.record_appended(addr, b1, bw_conflict, delivery_id="d-conflict")

    # 3) 空闲封口合成中断消息（batch_workspaces=None）应沿用尾部工作区态，不毒化会话
    idle_msgs = interruption_messages(b1, at=datetime(2026, 4, 14, 11, 0, tzinfo=UTC))
    assert len(idle_msgs) == 1
    store.record_appended(addr, ConversationBatch("conv-ledger", idle_msgs), None, delivery_id="d-idle")
    assert store.resolve_range_workspace(addr, 0, 2) == repo_a

    # 4) 切入 repo-b 后的跨仓区间返回 None，单仓区间各自通过 verify_range
    b2 = ConversationBatch("conv-ledger", (_msg(3, "p3"), _msg(4, "p4")))
    store.record_appended(
        addr,
        b2,
        BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=repo_b),
        delivery_id="d-2",
    )
    assert store.resolve_range_workspace(addr, 0, 4) is None
    policy_a = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, repo_a, include_profile=False, exclude_tools=True)
    policy_b = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, repo_b, include_profile=False, exclude_tools=True)
    assert store.verify_range(addr, 0, 2, policy_a).allowed is True
    assert store.verify_range(addr, 3, 4, policy_b).allowed is True
    assert store.verify_range(addr, 0, 4, policy_a).allowed is False

    # 5) 乱序退休裁剪：只折叠严格 < min_alive_sequence(3) 的明细，repo-b 仍存活区间不受污染
    pruned = store.prune_retired(addr, 3)
    assert pruned is not None
    assert pruned.carry_workspace == repo_a
    assert pruned.pruned_through_sequence == 2
    assert store.verify_range(addr, 3, 4, policy_b).allowed is True
    assert store.verify_range(addr, 0, 2, policy_a).allowed is False

    # 6) 文件超出 max_file_bytes 时折叠并标记 overflowed=True，verify_range / resolve_range_workspace 全部 Fail-Closed
    tiny_store = _store(tmp_path / "tiny", max_file_bytes=260)
    tiny_addr = ConversationAddress("conv-overflow", date(2026, 4, 14))
    msgs = tuple(_msg(i, f"m{i}") for i in range(10))
    assignments = tuple(
        MessageWorkspaceAssignment(
            f"m-{i}",
            WorkspaceEntryState.EXPLICIT_WORKSPACE,
            repo_a if i % 2 == 0 else repo_b,
        )
        for i in range(10)
    )
    overflowed = tiny_store.record_appended(
        tiny_addr,
        ConversationBatch("conv-overflow", msgs),
        BatchWorkspaceRecord(messages=assignments),
        delivery_id="d-ovf",
    )
    assert overflowed.overflowed is True
    assert tiny_store.resolve_range_workspace(tiny_addr, 0, 0) is None
    assert tiny_store.verify_range(tiny_addr, 0, 0, policy_a).allowed is False
    has_older, degraded = tiny_store.has_older_scoped_summaries(policy_a, date(2026, 4, 15), lambda _a: True)
    assert has_older is False and degraded is True


def test_workspace_ledger_spaces_gap_no_inherit_corrupt_fail_closed_and_atomic_append(tmp_path: Path) -> None:
    import json

    from habitus.memory.conversation import ConversationIngressRequest, ConversationMessageJournal

    home = tmp_path / "home"
    repo_space = _git_repo(home, "My Repo Space")
    repo_b = _git_repo(home, "repo-b")
    assert canonicalize_strict_workspace(repo_space, home=home) == repo_space
    assert is_valid_card_scope(f"workspace:{repo_space}") is True

    layout = ConversationLayout(tmp_path / "conversations", max_conversation_tree_entries=10_000)
    lock_store = SQLiteLockStore(tmp_path / "locks.sqlite3")
    path_lock = PathLock(lock_store)
    store = ConversationWorkspaceStore(layout, path_lock)
    journal = ConversationMessageJournal(tmp_path / "conversations", path_lock)
    addr = ConversationAddress("conv-atomic", date(2026, 4, 14))
    policy_space = ScopePolicy(
        WorkspaceScopeMode.STRICT_WORKSPACE, repo_space, include_profile=False, exclude_tools=True
    )

    # 1) 原子写：冲突的工作区在写 live.jsonl 之前拒收，绝不留脏消息
    b0 = ConversationBatch("conv-atomic", (_msg(0, "p0"), _msg(1, "p1")))
    bw0 = BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=repo_space)
    d0 = "a" * 64
    d_bad = "b" * 64
    journal.append(
        addr,
        b0,
        ingress=ConversationIngressRequest(d0, "0" * 64),
        before_live_write=lambda: store.validate_appended_unlocked(addr, b0, bw0),
        after_live_write=lambda: store.record_appended_unlocked(addr, b0, bw0, delivery_id=d0),
    )
    assert journal.next_sequence(addr) == 2

    b_conflict = ConversationBatch("conv-atomic", (_msg(1, "p1"), _msg(2, "p2")))
    bw_conflict = BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=repo_b)
    with pytest.raises(ConversationWorkspaceConflictError):
        journal.append(
            addr,
            b_conflict,
            ingress=ConversationIngressRequest(d_bad, "1" * 64),
            before_live_write=lambda: store.validate_appended_unlocked(addr, b_conflict, bw_conflict),
            after_live_write=lambda: store.record_appended_unlocked(addr, b_conflict, bw_conflict, delivery_id=d_bad),
        )
    # seq=2 绝未写入 live.jsonl，且不会遗留孤立 PREPARED 回执导致 list_history / 后续追加砖掉！
    assert journal.next_sequence(addr) == 2
    assert journal.list_history(addr) == ()
    b_ok_next = ConversationBatch("conv-atomic", (_msg(2, "p2-ok"),))
    d_ok = "d" * 64
    journal.append(
        addr,
        b_ok_next,
        ingress=ConversationIngressRequest(d_ok, "3" * 64),
        before_live_write=lambda: store.validate_appended_unlocked(addr, b_ok_next, bw0),
        after_live_write=lambda: store.record_appended_unlocked(addr, b_ok_next, bw0, delivery_id=d_ok),
    )
    assert journal.next_sequence(addr) == 3
    assert journal.list_history(addr) == ()

    # 2) 物理序号断层（0..1 后跳过 2..4 直接写 5..6 且 batch_workspaces=None）：拒收跨断层继承，
    #    既不把 5..6 错归 repo_space，也不永久毒化成 EXPLICIT_UNSCOPED；待 2..4 补齐为 repo_b 后 5..6 正确继承 repo_b！
    gap_addr = ConversationAddress("conv-gap", date(2026, 4, 14))
    store.record_appended(gap_addr, ConversationBatch("conv-gap", (_msg(0, "a0"), _msg(1, "a1"))), bw0, delivery_id="g1")
    with pytest.raises(ConversationWorkspaceConflictError):
        store.record_appended(
            gap_addr, ConversationBatch("conv-gap", (_msg(5, "a5"), _msg(6, "a6"))), None, delivery_id="g2"
        )
    # 账本上 2..4 缺失的区间 verify_range 必须标 degraded=True
    assert store.verify_range(gap_addr, 0, 2, policy_space).degraded is True
    bw_b = BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=repo_b)
    store.record_appended(
        gap_addr, ConversationBatch("conv-gap", (_msg(2, "b2"), _msg(3, "b3"), _msg(4, "b4"))), bw_b, delivery_id="g-mid"
    )
    store.record_appended(gap_addr, ConversationBatch("conv-gap", (_msg(5, "a5"), _msg(6, "a6"))), None, delivery_id="g2")
    assert store.resolve_range_workspace(gap_addr, 0, 1) == repo_space
    assert store.resolve_range_workspace(gap_addr, 5, 6) == repo_b

    # 2b) P0-1 崩溃恢复：live.jsonl 已落盘（PREPARED 回执在盘）但工作区账本尚未写入 → 重试 append 必须补写账本并提交回执！
    crash_addr = ConversationAddress("conv-crash", date(2026, 4, 14))
    b_crash = ConversationBatch("conv-crash", (_msg(0, "c0"), _msg(1, "c1")))
    d_crash = "c" * 64
    with pytest.raises(RuntimeError, match="simulated crash"):
        journal.append(
            crash_addr,
            b_crash,
            ingress=ConversationIngressRequest(d_crash, "2" * 64),
            before_live_write=lambda: store.validate_appended_unlocked(crash_addr, b_crash, bw0),
            after_live_write=lambda: (_ for _ in ()).throw(RuntimeError("simulated crash")),
        )
    assert store.read(crash_addr) is None
    journal.append(
        crash_addr,
        b_crash,
        ingress=ConversationIngressRequest(d_crash, "2" * 64),
        before_live_write=lambda: store.validate_appended_unlocked(crash_addr, b_crash, bw0),
        after_live_write=lambda: store.record_appended_unlocked(crash_addr, b_crash, bw0, delivery_id=d_crash),
    )
    assert store.resolve_range_workspace(crash_addr, 0, 1) == repo_space

    # 3) 账本文件损坏或串会话（foreign conversation_id / overlapping intervals）必须 Fail-Closed
    ledger_path = store.workspace_path(gap_addr)
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    raw["conversation_id"] = "other-conv"
    ledger_path.write_text(json.dumps(raw), encoding="utf-8")
    assert store.verify_range(gap_addr, 0, 1, policy_space).allowed is False
    assert store.verify_range(gap_addr, 0, 1, policy_space).degraded is True
    addrs, degraded = store.scoped_addresses(policy_space)
    assert degraded is True
    assert addr in addrs and gap_addr not in addrs

    # 4) with_locked_min_alive + prune_retired_unlocked 单锁原子裁剪无死锁
    pruned_seen: list[int | None] = []
    journal.with_locked_min_alive(
        addr,
        lambda: [1],
        lambda min_alive: (pruned_seen.append(min_alive), store.prune_retired_unlocked(addr, min_alive))
        if min_alive is not None
        else None,
    )
    assert pruned_seen == [0]
    assert store.verify_range(addr, 0, 1, policy_space).allowed is True
