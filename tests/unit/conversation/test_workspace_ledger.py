from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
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

    assert canonicalize_workspace(str(plain_dir), home=home) == plain_dir.resolve().as_posix()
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

    with pytest.raises(ValueError, match="batch_workspaces"):
        ConversationSourceEnvelope.from_dict({**raw_legacy, "batch_workspaces": None})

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

    bw_conflict = BatchWorkspaceRecord(
        batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE,
        batch_workspace=repo_b,
    )
    with pytest.raises(ConversationWorkspaceConflictError):
        store.record_appended(addr, b1, bw_conflict, delivery_id="d-conflict")

    idle_msgs = interruption_messages(b1, at=datetime(2026, 4, 14, 11, 0, tzinfo=UTC))
    assert len(idle_msgs) == 1
    store.record_appended(addr, ConversationBatch("conv-ledger", idle_msgs), None, delivery_id="d-idle")
    assert store.resolve_range_workspace(addr, 0, 2) == repo_a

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

    pruned = store.prune_retired(addr, 3)
    assert pruned is not None
    assert pruned.carry_workspace == repo_a
    assert pruned.pruned_through_sequence == 2
    assert store.verify_range(addr, 3, 4, policy_b).allowed is True
    assert store.verify_range(addr, 0, 2, policy_a).allowed is False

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

    gap_addr = ConversationAddress("conv-gap", date(2026, 4, 14))
    store.record_appended(gap_addr, ConversationBatch("conv-gap", (_msg(0, "a0"), _msg(1, "a1"))), bw0, delivery_id="g1")
    with pytest.raises(ConversationWorkspaceConflictError):
        store.record_appended(
            gap_addr, ConversationBatch("conv-gap", (_msg(5, "a5"), _msg(6, "a6"))), None, delivery_id="g2"
        )
    assert store.verify_range(gap_addr, 0, 2, policy_space).degraded is True
    bw_b = BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=repo_b)
    store.record_appended(
        gap_addr, ConversationBatch("conv-gap", (_msg(2, "b2"), _msg(3, "b3"), _msg(4, "b4"))), bw_b, delivery_id="g-mid"
    )
    store.record_appended(gap_addr, ConversationBatch("conv-gap", (_msg(5, "a5"), _msg(6, "a6"))), None, delivery_id="g2")
    assert store.resolve_range_workspace(gap_addr, 0, 1) == repo_space
    assert store.resolve_range_workspace(gap_addr, 5, 6) == repo_b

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

    ledger_path = store.workspace_path(gap_addr)
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    raw["conversation_id"] = "other-conv"
    ledger_path.write_text(json.dumps(raw), encoding="utf-8")
    assert store.verify_range(gap_addr, 0, 1, policy_space).allowed is False
    assert store.verify_range(gap_addr, 0, 1, policy_space).degraded is True
    addrs, degraded = store.scoped_addresses(policy_space)
    assert degraded is True
    assert addr in addrs and gap_addr not in addrs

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


def test_windows_workspace_keys_normalize_to_posix_unc_and_scope_guard_blocks_backslashes() -> None:
    from pathlib import PureWindowsPath

    from habitus.foundation.workspace import _key, _validated_key
    from habitus.memory.editor.candidate import MemoryCandidate
    from habitus.memory.editor.scope_guard import _pollutes_shared_tool, _steals_sibling_repo_entity
    from habitus.memory.model import MemoryKind

    assert _key(PureWindowsPath(r"c:\Users\Alice\my-repo")) == "C:/Users/Alice/my-repo"
    assert _key(PureWindowsPath(r"D:\Work\My Repo")) == "D:/Work/My Repo"
    assert _key(PureWindowsPath(r"\\?\c:\Users\Alice\my-repo")) == "C:/Users/Alice/my-repo"
    assert _key(PureWindowsPath(r"\\server\share\my-repo")) == "//server/share/my-repo"
    assert _key(PureWindowsPath(r"\\?\UNC\server\share\my-repo")) == "//server/share/my-repo"
    assert _validated_key(PureWindowsPath(r"\\?\Volume{1234}\repo")) is None

    assert is_valid_card_scope("workspace:C:/Users/Alice/my-repo") is True
    assert is_valid_card_scope(r"workspace:C:\Users\Alice\my-repo") is True
    assert is_valid_card_scope("workspace://server/share/my-repo") is True
    assert is_valid_card_scope(r"workspace:C:\Users\..\evil") is False
    assert is_valid_card_scope("workspace:C:/Users/../evil") is False
    assert is_valid_card_scope("workspace://?/C:/Users/Alice/my-repo") is False
    assert is_valid_card_scope(r"workspace:\\?\C:\Users\Alice\my-repo") is False
    assert is_valid_card_scope("workspace://") is False
    assert is_valid_card_scope("workspace://server") is False
    assert is_valid_card_scope("workspace://server//share") is False
    assert is_valid_card_scope("workspace://server/.") is False
    assert is_valid_card_scope(r"workspace://host\share\repo") is False
    assert is_valid_card_scope(r"workspace:\\host/share/repo") is False
    assert is_valid_card_scope(r"workspace:\\server\share\repo") is True
    assert is_valid_card_scope(r"workspace:/\?/repo") is True
    assert is_valid_card_scope(r"workspace:/\./repo") is True
    assert is_valid_card_scope("workspace:/a/./b") is False
    assert is_valid_card_scope("workspace:C:/") is False
    assert is_valid_card_scope("workspace:C://a") is False

    tool_win = MemoryCandidate(
        page_id=9001,
        kind=MemoryKind.TOOL,
        fields={"tool_name": "deploy", "invocation": r"pwsh C:\Users\Alice\secret-repo\scripts\run.ps1"},
    )
    assert _pollutes_shared_tool(tool_win, "C:/Users/Alice/secret-repo", frozenset()) is True
    tool_mixed = MemoryCandidate(
        page_id=9003,
        kind=MemoryKind.TOOL,
        fields={"tool_name": "deploy", "invocation": r"pwsh C:/Users\Alice/X/run.ps1"},
    )
    assert _pollutes_shared_tool(tool_mixed, "C:/Users/Alice/X", frozenset()) is True
    entity_sibling = MemoryCandidate(
        page_id=9002,
        kind=MemoryKind.ENTITY,
        fields={"name": "other-repo", "category": "project", "summary": "sibling repo"},
    )
    assert (
        _steals_sibling_repo_entity(
            entity_sibling,
            "C:/Users/Alice/active-repo",
            frozenset({r"C:\Users\Alice\other-repo"}),
        )
        is True
    )

    import json
    import os

    from habitus.infrastructure.store.filesystem.durable_io.common import (
        _APPEND_LOCKS,
        _append_path_lock,
        _PathAppendLock,
    )
    from habitus.infrastructure.tree.metadata import DocumentMetadata
    from habitus.memory.conversation.workspace_ledger import check_conflicts, decode_ledger, resolve_batch_entries
    from habitus.memory.document import MemoryDocumentCodec
    from habitus.memory.editor.scope_guard import document_visible_for_workspace
    from habitus.memory.schema import MemorySchemaRegistry
    from habitus.runtime.d2_threads import _decode_mutation

    policy_win = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, "C:/Users/Alice/X", include_profile=False)
    assert policy_win.allows_card("entity", r"workspace:C:\Users\Alice\X") is True
    now = datetime(2026, 4, 14, 9, 0, tzinfo=UTC)
    legacy_doc = MemoryDocumentCodec(MemorySchemaRegistry.load_default()).build(
        MemoryKind.ENTITY,
        {"category": "project", "name": "x", "summary": "legacy", "scope": r"workspace:C:\Users\Alice\X"},
        metadata=DocumentMetadata(revision=1, created_at=now, updated_at=now),
    )
    assert document_visible_for_workspace(legacy_doc, "C:/Users/Alice/X") is True

    legacy_ledger_bytes = json.dumps(
        {
            "schema_version": "conversation_workspace_ledger_v1",
            "conversation_id": "conv-win-legacy",
            "started_on": "2026-04-14",
            "revision": 1,
            "carry_state": "inherit",
            "carry_workspace": None,
            "pruned_through_sequence": None,
            "overflowed": False,
            "delivery_ids": ["d1"],
            "intervals": [
                {"start_sequence": 0, "end_sequence": 0, "state": "explicit_workspace", "workspace": r"c:\Users\Alice\X"}
            ],
            "known_workspaces_history": [r"c:\Users\Alice\X"],
        }
    ).encode("utf-8")
    decoded_ledger = decode_ledger(legacy_ledger_bytes)
    assert decoded_ledger.intervals[0].workspace == "C:/Users/Alice/X"
    assert decoded_ledger.known_workspaces() == frozenset({"C:/Users/Alice/X"})
    replay_batch = ConversationBatch("conv-win-legacy", (_msg(0, "m0"),))
    replay_ws = BatchWorkspaceRecord(WorkspaceEntryState.EXPLICIT_WORKSPACE, "C:/Users/Alice/X")
    assert check_conflicts(decoded_ledger, resolve_batch_entries(decoded_ledger, replay_batch, replay_ws)) == []

    mut = _decode_mutation(
        {
            "turn_id": "t1",
            "conversation": "c1",
            "at": "2026-04-14T09:00:00+00:00",
            "completed_at": "2026-04-14T09:01:00+00:00",
            "kind": "create",
            "thread_id": "th1",
            "word_token": "s-k0001",
            "workspace": r"c:\Users\Alice\X",
            "first_excerpt": "hi",
            "latest_excerpt": "hi",
        }
    )
    assert mut is not None and mut.workspace == "C:/Users/Alice/X"

    class _InterruptLock:
        def acquire(self) -> bool:
            raise KeyboardInterrupt

        def release(self) -> None:
            raise AssertionError("release should not be called when acquire failed")

    fake_path = Path("/tmp/habitus-interrupt-lock-test")
    key = os.path.normcase(os.path.abspath(os.fspath(fake_path)))
    _APPEND_LOCKS[key] = _PathAppendLock(lock=_InterruptLock(), waiters=0)  # type: ignore[arg-type]
    with pytest.raises(KeyboardInterrupt):
        with _append_path_lock(fake_path):
            pass
    assert key not in _APPEND_LOCKS


def test_posix_backslash_repo_isolation_upgrade_redelivery_and_retry_turn_normalization(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from habitus.behavior.fusion.lanes.session.model import decode_turn
    from habitus.behavior.kinds.pick.cross_session import ThreadMutation, workspace_label
    from habitus.conversation import (
        AddressWatermarks,
        ConversationSourceConflictError,
        ConversationSourceEnvelope,
        ConversationSourceLedger,
        ConversationSourceStore,
        PendingSources,
        SourceIndex,
        conversation_source_request_digest,
    )
    from habitus.foundation.workspace import normalize_workspace_key
    from habitus.infrastructure.tree.metadata import DocumentMetadata
    from habitus.memory.conversation import (
        ConversationIngressRequest,
        ConversationMessageJournal,
        ConversationWriteConflictError,
    )
    from habitus.memory.document import MemoryDocumentCodec
    from habitus.memory.editor.candidate import MemoryCandidate, MemoryCandidateBatch
    from habitus.memory.editor.page_id import MemoryPageIdMap
    from habitus.memory.editor.scope_guard import document_visible_for_workspace, scope_candidate_violations
    from habitus.memory.model import MemoryKind
    from habitus.memory.schema import MemorySchemaRegistry
    from habitus.memory.uri import MemoryURI
    from habitus.runtime.d2_threads import D2ThreadStore

    assert normalize_workspace_key(r"/a\b") == r"/a\b"
    assert normalize_workspace_key("/a/b") == "/a/b"
    assert workspace_label(r"/a\b") == r"a\b"
    assert workspace_label("/a/b") == "b"
    assert workspace_label(r"C:\Users\Alice\my-repo") == "my-repo"
    assert workspace_label(r"\\host\share\my-repo") == "my-repo"
    policy_slash = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, "/a/b", include_profile=False)
    assert policy_slash.allows_card("entity", r"workspace:/a\b") is False
    now = datetime(2026, 4, 14, 9, 0, tzinfo=UTC)
    doc_bs = MemoryDocumentCodec(MemorySchemaRegistry.load_default()).build(
        MemoryKind.ENTITY,
        {"category": "project", "name": "bs", "summary": "posix backslash", "scope": r"workspace:/a\b"},
        metadata=DocumentMetadata(revision=1, created_at=now, updated_at=now),
    )
    assert document_visible_for_workspace(doc_bs, "/a/b") is False
    assert document_visible_for_workspace(doc_bs, r"/a\b") is True

    layout = ConversationLayout(tmp_path / "conv", max_conversation_tree_entries=10_000)
    path_lock = PathLock(SQLiteLockStore(tmp_path / "locks.sqlite3"))
    store = ConversationWorkspaceStore(layout, path_lock)
    addr = ConversationAddress("conv-win-direct", date(2026, 4, 14))
    batch = ConversationBatch("conv-win-direct", (_msg(0, "m0"),))
    ws_posix = BatchWorkspaceRecord(WorkspaceEntryState.EXPLICIT_WORKSPACE, "C:/Users/Alice/X")
    ws_legacy = BatchWorkspaceRecord(WorkspaceEntryState.EXPLICIT_WORKSPACE, r"C:\Users\Alice\X")
    ws_other = BatchWorkspaceRecord(WorkspaceEntryState.EXPLICIT_WORKSPACE, "C:/Users/Alice/Y")
    store.record_appended(addr, batch, ws_posix, delivery_id="a" * 64)
    direct_legacy_policy = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, r"C:\Users\Alice\X", include_profile=False)
    assert direct_legacy_policy.workspace == "C:/Users/Alice/X"
    assert direct_legacy_policy.allows_card("entity", r"workspace:C:\Users\Alice\X") is True
    assert store.verify_range(addr, 0, 0, direct_legacy_policy).allowed is True
    addrs, degraded = store.scoped_addresses(direct_legacy_policy)
    assert degraded is False and addr in addrs
    has_older, older_degraded = store.has_older_scoped_summaries(
        direct_legacy_policy, date(2026, 4, 15), lambda a: a == addr
    )
    assert has_older is True and older_degraded is False

    legacy_card = MemoryDocumentCodec(MemorySchemaRegistry.load_default()).build(
        MemoryKind.ENTITY,
        {"category": "project", "name": "winx", "summary": "v1", "scope": r"workspace:C:\Users\Alice\X"},
        metadata=DocumentMetadata(revision=1, created_at=now, updated_at=now),
    )
    legacy_uri = MemoryURI.from_address(legacy_card.address)
    page_ids = MemoryPageIdMap()
    existing_pid = page_ids.register_existing(legacy_uri)
    ext_ctx = SimpleNamespace(
        page_ids=page_ids,
        snapshots=SimpleNamespace(
            snapshots=(SimpleNamespace(identity=str(legacy_uri), exists=True, value=legacy_card),)
        ),
    )
    upd_keep_legacy = MemoryCandidateBatch(
        entities=(
            MemoryCandidate(
                page_id=existing_pid,
                kind=MemoryKind.ENTITY,
                fields={"category": "project", "name": "winx", "summary": "v2", "scope": r"workspace:C:\Users\Alice\X"},
            ),
        )
    )
    assert (
        scope_candidate_violations(
            upd_keep_legacy,
            ext_ctx,  # type: ignore[arg-type]
            active_workspace="C:/Users/Alice/X",
            known_workspaces=frozenset(),
        )
        == ()
    )
    new_with_backslash = MemoryCandidateBatch(
        entities=(
            MemoryCandidate(
                page_id=9001,
                kind=MemoryKind.ENTITY,
                fields={"category": "project", "name": "winnew", "summary": "v1", "scope": r"workspace:C:\Users\Alice\X"},
            ),
        )
    )
    assert (
        len(
            scope_candidate_violations(
                new_with_backslash,
                ext_ctx,  # type: ignore[arg-type]
                active_workspace="C:/Users/Alice/X",
                known_workspaces=frozenset(),
            )
        )
        == 1
    )

    did = "c" * 64
    req_legacy = conversation_source_request_digest(
        conversation_id=addr.conversation_id,
        started_on=addr.started_on,
        protocol="openai_chat_completions",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        batch_workspaces=ws_legacy,
    )
    req_posix = conversation_source_request_digest(
        conversation_id=addr.conversation_id,
        started_on=addr.started_on,
        protocol="openai_chat_completions",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        batch_workspaces=ws_posix,
    )
    req_other = conversation_source_request_digest(
        conversation_id=addr.conversation_id,
        started_on=addr.started_on,
        protocol="openai_chat_completions",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        batch_workspaces=ws_other,
    )
    env_legacy = ConversationSourceEnvelope.create(
        conversation_id=addr.conversation_id,
        started_on=addr.started_on,
        protocol="openai_chat_completions",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        delivery_id=did,
        request_digest=req_legacy,
        recorded_at=now,
        batch_workspaces=ws_legacy,
    )
    env_posix = ConversationSourceEnvelope.create(
        conversation_id=addr.conversation_id,
        started_on=addr.started_on,
        protocol="openai_chat_completions",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        delivery_id=did,
        request_digest=req_posix,
        recorded_at=now,
        batch_workspaces=ws_posix,
    )
    env_other = ConversationSourceEnvelope.create(
        conversation_id=addr.conversation_id,
        started_on=addr.started_on,
        protocol="openai_chat_completions",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        delivery_id=did,
        request_digest=req_other,
        recorded_at=now,
        batch_workspaces=ws_other,
    )
    source_root = tmp_path / "conv"
    source_ledger = ConversationSourceLedger(
        SourceIndex(source_root, max_addresses=1_000, max_markers_per_address=1_000),
        PendingSources(source_root, max_entries=1_000),
        AddressWatermarks(source_root),
    )
    source_store = ConversationSourceStore(source_root, ledger=source_ledger, max_file_bytes=1_048_576)
    stored = source_store.put(env_legacy)
    assert source_store.put(env_posix).source_record_digest == stored.source_record_digest
    with pytest.raises(ConversationSourceConflictError):
        source_store.put(env_other)

    did_posix = "d" * 64
    ws_p1 = BatchWorkspaceRecord(WorkspaceEntryState.EXPLICIT_WORKSPACE, r"/a\b")
    ws_p2 = BatchWorkspaceRecord(WorkspaceEntryState.EXPLICIT_WORKSPACE, "/a/b")
    env_p1 = ConversationSourceEnvelope.create(
        conversation_id=addr.conversation_id,
        started_on=addr.started_on,
        protocol="openai_chat_completions",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        delivery_id=did_posix,
        request_digest=conversation_source_request_digest(
            conversation_id=addr.conversation_id,
            started_on=addr.started_on,
            protocol="openai_chat_completions",
            batch=batch,
            after_turn=True,
            omit_tool_call_ids=frozenset(),
            batch_workspaces=ws_p1,
        ),
        recorded_at=now,
        batch_workspaces=ws_p1,
    )
    env_p2 = ConversationSourceEnvelope.create(
        conversation_id=addr.conversation_id,
        started_on=addr.started_on,
        protocol="openai_chat_completions",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        delivery_id=did_posix,
        request_digest=conversation_source_request_digest(
            conversation_id=addr.conversation_id,
            started_on=addr.started_on,
            protocol="openai_chat_completions",
            batch=batch,
            after_turn=True,
            omit_tool_call_ids=frozenset(),
            batch_workspaces=ws_p2,
        ),
        recorded_at=now,
        batch_workspaces=ws_p2,
    )
    source_store.put(env_p1)
    with pytest.raises(ConversationSourceConflictError):
        source_store.put(env_p2)

    journal = ConversationMessageJournal(tmp_path / "conv", path_lock)
    journal.append(addr, batch, ingress=ConversationIngressRequest(did, req_legacy))
    replayed = journal.append(
        addr,
        batch,
        ingress=ConversationIngressRequest(did, req_posix, compatible_request_digests=env_posix.compatible_request_digests()),
    )
    assert replayed.appended_count == 0
    with pytest.raises(ConversationWriteConflictError):
        journal.append(
            addr,
            batch,
            ingress=ConversationIngressRequest(
                did, req_other, compatible_request_digests=env_other.compatible_request_digests()
            ),
        )
    journal.append(addr, batch, ingress=ConversationIngressRequest(did_posix, env_p1.request_digest))
    with pytest.raises(ConversationWriteConflictError):
        journal.append(
            addr,
            batch,
            ingress=ConversationIngressRequest(
                did_posix, env_p2.request_digest, compatible_request_digests=env_p2.compatible_request_digests()
            ),
        )

    decoded_turn = decode_turn(
        {
            "conversation_id": "conv-retry",
            "start_sequence": 0,
            "end_sequence": 0,
            "instructed_at": "2026-04-14T09:10:00+00:00",
            "completed_at": "2026-04-14T09:11:00+00:00",
            "instruction": "继续",
            "woken": False,
            "workspace": r"c:\Users\Alice\X",
            "messages": [
                {
                    "sequence": 0,
                    "occurred_at": "2026-04-14T09:10:00+00:00",
                    "role": "prompt",
                    "content": "继续",
                    "tool_name": None,
                    "tool_call_id": None,
                    "failed": False,
                }
            ],
        }
    )
    assert decoded_turn.workspace == "C:/Users/Alice/X"

    threads = D2ThreadStore(tmp_path / "d2", zone=UTC, recent_days=7)
    threads.stage_mutation(
        ThreadMutation(
            turn_id="t0",
            conversation="conv-prev",
            at=datetime(2026, 4, 14, 9, 0, tzinfo=UTC),
            completed_at=datetime(2026, 4, 14, 9, 2, tzinfo=UTC),
            kind="create",
            thread_id="th-1",
            word_token="s-k0001",
            workspace="C:/Users/Alice/X",
            first_excerpt="修 bug",
            latest_excerpt="修 bug",
        )
    )
    threads.commit_mutation("t0")
    cands, _others = threads.candidates(
        conversation="conv-retry",
        at=datetime(2026, 4, 14, 9, 10, tzinfo=UTC),
        workspace=r"c:\Users\Alice\X",
        word_token="s-k0001",
        window_minutes=60,
        resolve_token=lambda tok: tok,
        recorded_starts=frozenset({("conv-prev", datetime(2026, 4, 14, 9, 0, tzinfo=UTC))}),
    )
    assert len(cands) == 1 and cands[0].thread_id == "th-1"

    unc_addr = ConversationAddress("conv-unc", date(2026, 4, 14))
    unc_batch = ConversationBatch("conv-unc", (_msg(0, "u0"),))
    store.record_appended(
        unc_addr,
        unc_batch,
        BatchWorkspaceRecord(WorkspaceEntryState.EXPLICIT_WORKSPACE, "//host/share/repo"),
        delivery_id="e" * 64,
    )
    unc_doc = MemoryDocumentCodec(MemorySchemaRegistry.load_default()).build(
        MemoryKind.ENTITY,
        {"category": "project", "name": "uncrepo", "summary": "unc", "scope": "workspace://host/share/repo"},
        metadata=DocumentMetadata(revision=1, created_at=now, updated_at=now),
    )
    threads.stage_mutation(
        ThreadMutation(
            turn_id="t-unc",
            conversation="conv-unc-prev",
            at=datetime(2026, 4, 14, 9, 0, tzinfo=UTC),
            completed_at=datetime(2026, 4, 14, 9, 2, tzinfo=UTC),
            kind="create",
            thread_id="th-unc",
            word_token="s-k0001",
            workspace="//host/share/repo",
            first_excerpt="unc task",
            latest_excerpt="unc task",
        )
    )
    threads.commit_mutation("t-unc")
    for bad_unc in (r"//host\share\repo", r"\\host/share/repo"):
        assert normalize_workspace_key(bad_unc) == bad_unc
        bad_policy = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, bad_unc, include_profile=False)
        assert bad_policy.workspace == bad_unc
        assert bad_policy.allows_card("entity", "workspace://host/share/repo") is False
        assert store.verify_range(unc_addr, 0, 0, bad_policy).allowed is False
        matched_addrs, _ = store.scoped_addresses(bad_policy)
        assert unc_addr not in matched_addrs
        assert document_visible_for_workspace(unc_doc, bad_unc) is False
        bad_cands, _ = threads.candidates(
            conversation="conv-unc-next",
            at=datetime(2026, 4, 14, 9, 10, tzinfo=UTC),
            workspace=bad_unc,
            word_token="s-k0001",
            window_minutes=60,
            resolve_token=lambda tok: tok,
            recorded_starts=frozenset({("conv-unc-prev", datetime(2026, 4, 14, 9, 0, tzinfo=UTC))}),
        )
        assert bad_cands == ()
    good_unc_policy = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, r"\\host\share\repo", include_profile=False)
    assert good_unc_policy.workspace == "//host/share/repo"
    assert good_unc_policy.allows_card("entity", "workspace://host/share/repo") is True
    assert store.verify_range(unc_addr, 0, 0, good_unc_policy).allowed is True
    assert document_visible_for_workspace(unc_doc, r"\\host\share\repo") is True
    good_cands, _ = threads.candidates(
        conversation="conv-unc-next",
        at=datetime(2026, 4, 14, 9, 10, tzinfo=UTC),
        workspace=r"\\host\share\repo",
        word_token="s-k0001",
        window_minutes=60,
        resolve_token=lambda tok: tok,
        recorded_starts=frozenset({("conv-unc-prev", datetime(2026, 4, 14, 9, 0, tzinfo=UTC))}),
    )
    assert len(good_cands) == 1 and good_cands[0].thread_id == "th-unc"


def test_overflowed_ledger_isolates_unrelated_repos_and_bounds_known_workspaces_history(tmp_path: Path) -> None:
    def _batch(conv_id: str, seqs: tuple[int, ...]) -> ConversationBatch:
        return ConversationBatch(conv_id, tuple(_msg(seq, f"p-{seq}", at_second=seq % 60) for seq in seqs))

    repo_a = _git_repo(tmp_path, "repo-a")
    repo_b = _git_repo(tmp_path, "repo-b")
    policy_a = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, repo_a, include_profile=False)
    policy_b = ScopePolicy(WorkspaceScopeMode.STRICT_WORKSPACE, repo_b, include_profile=False)

    layout = ConversationLayout(tmp_path / "conv", max_conversation_tree_entries=10_000)
    store = ConversationWorkspaceStore(layout, PathLock(SQLiteLockStore(tmp_path / "locks.sqlite3")), max_file_bytes=700)
    day = date(2026, 8, 25)
    addr_a = ConversationAddress("conv-a", day)
    addr_b = ConversationAddress("conv-b", day)

    store.record_appended(
        addr_a,
        _batch("conv-a", (0, 1)),
        BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=repo_a),
        delivery_id="del-a1",
    )
    for seq in range(0, 24, 2):
        ws_val = repo_b if (seq // 2) % 2 == 0 else None
        state_val = WorkspaceEntryState.EXPLICIT_WORKSPACE if ws_val else WorkspaceEntryState.EXPLICIT_UNSCOPED
        store.record_appended(
            addr_b,
            _batch("conv-b", (seq, seq + 1)),
            BatchWorkspaceRecord(batch_state=state_val, batch_workspace=ws_val),
            delivery_id=f"del-b-{seq}",
        )
    ledger_b = store.read(addr_b)
    assert ledger_b is not None and ledger_b.overflowed is True and ledger_b.known_workspaces_truncated is False
    assert repo_b in ledger_b.known_workspaces() and repo_a not in ledger_b.known_workspaces()

    addrs_a, deg_a = store.scoped_addresses(policy_a)
    assert addr_a in addrs_a and deg_a is False
    has_old_a, deg_old_a = store.has_older_scoped_summaries(policy_a, day + timedelta(days=1), lambda a: a == addr_a)
    assert has_old_a is True and deg_old_a is False
    verdict_a_on_b = store.verify_range(addr_b, 0, 1, policy_a)
    assert verdict_a_on_b.allowed is False and verdict_a_on_b.degraded is False

    _addrs_b, deg_b = store.scoped_addresses(policy_b)
    assert deg_b is True
    verdict_b_on_b = store.verify_range(addr_b, 0, 1, policy_b)
    assert verdict_b_on_b.allowed is False and verdict_b_on_b.degraded is True

    addr_z_corrupt = ConversationAddress("conv-zzz-corrupt", day)
    corrupt_path = store.workspace_path(addr_z_corrupt)
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_text("{not-valid-json\n", encoding="utf-8")
    has_old_after_corrupt, deg_after_corrupt = store.has_older_scoped_summaries(
        policy_a, day + timedelta(days=1), lambda a: a == addr_a
    )
    assert has_old_after_corrupt is True and deg_after_corrupt is True

    tiny_layout = ConversationLayout(tmp_path / "conv-tiny", max_conversation_tree_entries=10_000)
    tiny_store = ConversationWorkspaceStore(
        tiny_layout, PathLock(SQLiteLockStore(tmp_path / "locks2.sqlite3")), max_file_bytes=520
    )
    addr_many = ConversationAddress("conv-many", day)
    first_ws = str(tmp_path / "very-long-workspace-name-number-000")
    last_ws = str(tmp_path / "very-long-workspace-name-number-011")
    for i in range(12):
        ws_i = str(tmp_path / f"very-long-workspace-name-number-{i:03d}")
        tiny_store.record_appended(
            addr_many,
            _batch("conv-many", (i,)),
            BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=ws_i),
            delivery_id=f"dm-{i}",
        )
    raw_size = tiny_store.workspace_path(addr_many).stat().st_size
    assert raw_size <= 520
    many_ledger = tiny_store.read(addr_many)
    assert many_ledger is not None and many_ledger.overflowed is True and many_ledger.known_workspaces_truncated is True
    _addrs_any, deg_any = tiny_store.scoped_addresses(policy_a)
    assert deg_any is True

    tiny_store.record_appended(
        addr_many,
        _batch("conv-many", (0,)),
        BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=first_ws),
        delivery_id="dm-0-replay",
    )
    tiny_store.record_appended(
        addr_many,
        _batch("conv-many", (11,)),
        BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=last_ws),
        delivery_id="dm-11-replay",
    )

    ultra_store = ConversationWorkspaceStore(
        ConversationLayout(tmp_path / "conv-ultra", max_conversation_tree_entries=10_000),
        PathLock(SQLiteLockStore(tmp_path / "locks3.sqlite3")),
        max_file_bytes=260,
    )
    long_conv_id = "c" * 180
    addr_ultra = ConversationAddress(long_conv_id, day)
    ultra_store.record_appended(
        addr_ultra,
        _batch(long_conv_id, (0, 1)),
        BatchWorkspaceRecord(batch_state=WorkspaceEntryState.EXPLICIT_WORKSPACE, batch_workspace=repo_a),
        delivery_id="du-1",
    )
    ultra_read = ultra_store.read(addr_ultra)
    assert ultra_read is not None and ultra_read.overflowed is True and ultra_read.known_workspaces_truncated is True
