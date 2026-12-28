"""按单会话落盘的不可变物理序号工作区账本存储（在 Journal.append 同一会话锁内先验后写）。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

from habitus.foundation.integrity import canonical_json
from habitus.foundation.workspace import (
    BatchWorkspaceRecord,
    ScopePolicy,
    WorkspaceEntryState,
    WorkspaceScopeMode,
)
from habitus.infrastructure.store.contracts.path_lock import PathLock
from habitus.infrastructure.store.filesystem import (
    DurableDirectoryEntry,
    DurablePathIntegrityError,
    atomic_replace_bytes,
    ensure_real_directory,
    list_real_directory,
    read_regular_bytes,
    regular_file_exists,
    require_safe_artifact_path,
)
from habitus.memory.conversation.layout import ConversationAddress, ConversationLayout
from habitus.memory.conversation.workspace_ledger import (
    ConversationWorkspaceConflictError,
    ConversationWorkspaceError,
    ConversationWorkspaceLedger,
    RangeScopeVerdict,
    WorkspaceInterval,
    check_conflicts,
    decode_ledger,
    merge_intervals,
    overflow_affects_policy,
    prune_ledger,
    resolve_batch_entries,
    single_workspace_for_range,
    verify_range_from_ledger,
)
from habitus.pre.conversation.messages.model import ConversationBatch

_MAX_DELIVERY_IDS = 256
_MAX_LEDGER_SCAN = 20_000
_MIN_READ_ENVELOPE_BYTES = 1_024


class ConversationWorkspaceStore:
    """单会话物理序号工作区账本（复用 ConversationLayout 锁键，绝不嵌套锁）。"""

    def __init__(
        self,
        layout: ConversationLayout,
        path_lock: PathLock,
        *,
        max_file_bytes: int = 65_536,
        lock_ttl_seconds: int = 30,
        lock_wait_timeout_seconds: float = 5.0,
    ) -> None:
        self.layout = layout
        self.path_lock = path_lock
        self.max_file_bytes = max_file_bytes
        self._read_max_bytes = max(max_file_bytes, _MIN_READ_ENVELOPE_BYTES)
        self.lock_ttl_seconds = lock_ttl_seconds
        self.lock_wait_timeout_seconds = lock_wait_timeout_seconds

    def workspaces_root(self) -> Path:
        return self.layout.root / "workspaces"

    def workspace_path(self, address: ConversationAddress) -> Path:
        path = (
            self.workspaces_root()
            / f"{address.started_on.year:04d}"
            / f"{address.started_on.month:02d}"
            / f"{address.started_on.day:02d}"
            / f"{address.identity}.json"
        )
        return require_safe_artifact_path(self.layout.root, path, label="conversation workspace ledger")

    def read(self, address: ConversationAddress) -> ConversationWorkspaceLedger | None:
        path = self.workspace_path(address)
        if not regular_file_exists(path, artifact_root=self.layout.root):
            return None
        try:
            encoded = read_regular_bytes(path, artifact_root=self.layout.root, max_bytes=self._read_max_bytes)
        except (OSError, DurablePathIntegrityError, ValueError) as exc:
            raise ConversationWorkspaceError(f"cannot read workspace ledger: {exc}") from exc
        return decode_ledger(encoded, expected=address)

    def _empty(self, address: ConversationAddress) -> ConversationWorkspaceLedger:
        return ConversationWorkspaceLedger(
            address.conversation_id, address.started_on, 0, WorkspaceEntryState.INHERIT, None, None, False, (), ()
        )

    def validate_appended_unlocked(
        self,
        address: ConversationAddress,
        fitted: ConversationBatch,
        batch_workspaces: BatchWorkspaceRecord | None,
    ) -> None:
        if not fitted.messages:
            return
        current = self.read(address) or self._empty(address)
        check_conflicts(current, resolve_batch_entries(current, fitted, batch_workspaces))

    def record_appended_unlocked(
        self,
        address: ConversationAddress,
        fitted: ConversationBatch,
        batch_workspaces: BatchWorkspaceRecord | None,
        *,
        delivery_id: str | None = None,
    ) -> ConversationWorkspaceLedger:
        current = self.read(address) or self._empty(address)
        if not fitted.messages:
            return current
        resolved = resolve_batch_entries(current, fitted, batch_workspaces)
        additions = check_conflicts(current, resolved)
        if delivery_id is not None and delivery_id in current.delivery_ids and not additions:
            return current
        delivery_ids = current.delivery_ids
        if delivery_id is not None and delivery_id not in delivery_ids:
            delivery_ids = (*delivery_ids, delivery_id)[-_MAX_DELIVERY_IDS:]
        known_hist = tuple(sorted(current.known_workspaces() | {ws for _, _, ws in resolved if ws is not None}))
        updated = ConversationWorkspaceLedger(
            address.conversation_id,
            address.started_on,
            current.revision + 1,
            current.carry_state,
            current.carry_workspace,
            current.pruned_through_sequence,
            current.overflowed,
            delivery_ids,
            merge_intervals([*current.intervals, *additions]),
            known_hist,
            current.retired_had_foreign_or_unscoped,
            current.known_workspaces_truncated,
        )
        return self._write_bounded(address, updated)

    def record_appended(
        self,
        address: ConversationAddress,
        fitted: ConversationBatch,
        batch_workspaces: BatchWorkspaceRecord | None,
        *,
        delivery_id: str | None = None,
    ) -> ConversationWorkspaceLedger:
        if not fitted.messages:
            return self.read(address) or self._empty(address)
        with self.path_lock.acquire(
            self.layout.lock_key(address),
            ttl_seconds=self.lock_ttl_seconds,
            wait_timeout_seconds=self.lock_wait_timeout_seconds,
        ):
            return self.record_appended_unlocked(address, fitted, batch_workspaces, delivery_id=delivery_id)

    def prune_retired_unlocked(
        self, address: ConversationAddress, min_alive_sequence: int
    ) -> ConversationWorkspaceLedger | None:
        current = self.read(address)
        if current is None or min_alive_sequence <= 0:
            return current
        return self._write_bounded(address, prune_ledger(current, min_alive_sequence))

    def prune_retired(
        self, address: ConversationAddress, min_alive_sequence: int
    ) -> ConversationWorkspaceLedger | None:
        with self.path_lock.acquire(
            self.layout.lock_key(address),
            ttl_seconds=self.lock_ttl_seconds,
            wait_timeout_seconds=self.lock_wait_timeout_seconds,
        ):
            return self.prune_retired_unlocked(address, min_alive_sequence)

    def verify_range(
        self, address: ConversationAddress, start_seq: int, end_seq: int, policy: ScopePolicy
    ) -> RangeScopeVerdict:
        if policy.mode is WorkspaceScopeMode.UNSCOPED:
            return RangeScopeVerdict(True, None, 0, False)
        if policy.mode is WorkspaceScopeMode.GLOBAL_ONLY:
            return RangeScopeVerdict(False, None, 0, False)
        try:
            ledger = self.read(address)
        except ConversationWorkspaceError:
            return RangeScopeVerdict(False, None, 0, True)
        if ledger is None:
            return RangeScopeVerdict(False, None, 0, False)
        return verify_range_from_ledger(ledger, start_seq, end_seq, policy)

    def resolve_range_workspace(self, address: ConversationAddress, start_seq: int, end_seq: int) -> str | None:
        try:
            ledger = self.read(address)
        except ConversationWorkspaceError:
            return None
        if ledger is None or ledger.overflowed:
            return None
        return single_workspace_for_range(ledger, start_seq, end_seq)

    def scoped_addresses(self, policy: ScopePolicy) -> tuple[tuple[ConversationAddress, ...], bool]:
        if policy.mode is not WorkspaceScopeMode.STRICT_WORKSPACE or policy.workspace is None:
            return (), False
        matched: list[ConversationAddress] = []
        degraded = False
        for ledger in _iter_ledgers(self.workspaces_root(), self.layout.root, self._read_max_bytes, before_date=None):
            if ledger is None:
                degraded = True
            elif ledger.overflowed:
                if overflow_affects_policy(ledger, policy):
                    degraded = True
            elif policy.workspace in ledger.known_workspaces():
                matched.append(ConversationAddress(ledger.conversation_id, ledger.started_on))
        return tuple(matched), degraded

    def has_older_scoped_summaries(
        self,
        policy: ScopePolicy,
        cutoff_date: date,
        has_summary_files: Callable[[ConversationAddress], bool],
    ) -> tuple[bool, bool]:
        if policy.mode is not WorkspaceScopeMode.STRICT_WORKSPACE or policy.workspace is None:
            return False, False
        found = False
        degraded = False
        for ledger in _iter_ledgers(
            self.workspaces_root(), self.layout.root, self._read_max_bytes, before_date=cutoff_date
        ):
            if ledger is None:
                degraded = True
            elif ledger.overflowed:
                if overflow_affects_policy(ledger, policy):
                    degraded = True
            elif not found and policy.workspace in ledger.known_workspaces():
                if has_summary_files(ConversationAddress(ledger.conversation_id, ledger.started_on)):
                    found = True
        return found, degraded

    def known_workspaces(self) -> frozenset[str]:
        found: set[str] = set()
        for ledger in _iter_ledgers(self.workspaces_root(), self.layout.root, self._read_max_bytes, before_date=None):
            if ledger is not None:
                found.update(ledger.known_workspaces())
        return frozenset(found)

    def _write_bounded(
        self, address: ConversationAddress, ledger: ConversationWorkspaceLedger
    ) -> ConversationWorkspaceLedger:
        ledger, encoded = _bound_ledger_bytes(ledger, max_file_bytes=self.max_file_bytes)
        path = self.workspace_path(address)
        ensure_real_directory(path.parent, artifact_root=self.layout.root)
        atomic_replace_bytes(path, encoded, artifact_root=self.layout.root, short_temporary_name=True)
        return ledger


def _bound_ledger_bytes(
    ledger: ConversationWorkspaceLedger, *, max_file_bytes: int
) -> tuple[ConversationWorkspaceLedger, bytes]:
    """按优先级分级压缩溢出账本：去重尾仓后尽量保留完整仓名表，再按前缀尽力保留仓名供 scope_guard 使用。"""

    encoded = (canonical_json(ledger.to_dict()) + "\n").encode("utf-8")
    if len(encoded) <= max_file_bytes:
        return ledger, encoded
    tail_state, tail_ws = ledger.tail_state()
    pruned_seq = ledger.intervals[-1].end_sequence if ledger.intervals else ledger.pruned_through_sequence
    # known_workspaces() 已并入 carry_workspace，这里去掉尾仓避免同一长路径双份编码
    extra_ws = tuple(sorted(ledger.known_workspaces() - ({tail_ws} if tail_ws else set())))

    def _pack(
        c_state: WorkspaceEntryState,
        c_ws: str | None,
        c_dels: tuple[str, ...],
        c_known: tuple[str, ...],
        c_trunc: bool,
    ) -> tuple[ConversationWorkspaceLedger, bytes]:
        cand = ConversationWorkspaceLedger(
            ledger.conversation_id,
            ledger.started_on,
            ledger.revision,
            c_state,
            c_ws,
            pruned_seq,
            True,
            c_dels,
            (),
            c_known,
            True,
            c_trunc,
        )
        return cand, (canonical_json(cand.to_dict()) + "\n").encode("utf-8")

    for c_dels in (ledger.delivery_ids[-32:], ledger.delivery_ids[-8:], ()):
        cand, raw = _pack(tail_state, tail_ws, c_dels, extra_ws, ledger.known_workspaces_truncated)
        if len(raw) <= max_file_bytes:
            return cand, raw
    # 仓名表自身超限：二分保留尽量多的仓名前缀并标记 known_workspaces_truncated=True
    if extra_ws:
        lo, hi = 0, len(extra_ws)
        best: tuple[ConversationWorkspaceLedger, bytes] | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            cand, raw = _pack(tail_state, tail_ws, (), extra_ws[:mid], True)
            if len(raw) <= max_file_bytes:
                best = (cand, raw)
                lo = mid + 1
            else:
                hi = mid - 1
        if best is not None:
            return best
    cand, raw = _pack(tail_state, tail_ws, (), (), True)
    if len(raw) <= max_file_bytes:
        return cand, raw
    return _pack(WorkspaceEntryState.EXPLICIT_UNSCOPED, None, (), (), True)


def _iter_ledgers(
    root: Path, artifact_root: Path, max_file_bytes: int, *, before_date: date | None
) -> list[ConversationWorkspaceLedger | None]:
    if not root.exists():
        return []
    files, scan_failed = _walk_ledger_files(root, artifact_root, before_date=before_date)
    results: list[ConversationWorkspaceLedger | None] = [None] if scan_failed else []
    for path, expected_day in files:
        if len(results) >= _MAX_LEDGER_SCAN:
            results.append(None)
            break
        try:
            encoded = read_regular_bytes(path, artifact_root=artifact_root, max_bytes=max_file_bytes)
            ledger = decode_ledger(encoded)
            expected_addr = ConversationAddress(ledger.conversation_id, ledger.started_on)
            if ledger.started_on != expected_day or expected_addr.identity != path.stem:
                results.append(None)
                continue
            results.append(ledger)
        except (OSError, DurablePathIntegrityError, ConversationWorkspaceError, ValueError):
            results.append(None)
    return results


def _walk_ledger_files(
    root: Path, artifact_root: Path, *, before_date: date | None
) -> tuple[list[tuple[Path, date]], bool]:
    files: list[tuple[Path, date]] = []
    failed = False
    years, err = _safe_subdirs(root, artifact_root)
    failed = failed or err
    for year_dir in years:
        if not year_dir.name.isdigit():
            continue
        months, err = _safe_subdirs(year_dir, artifact_root)
        failed = failed or err
        for month_dir in months:
            if not month_dir.name.isdigit():
                continue
            days, err = _safe_subdirs(month_dir, artifact_root)
            failed = failed or err
            for day_dir in days:
                if not day_dir.name.isdigit():
                    continue
                try:
                    day = date(int(year_dir.name), int(month_dir.name), int(day_dir.name))
                except ValueError:
                    continue
                if before_date is not None and day >= before_date:
                    continue
                entries, err = _safe_entries(day_dir, artifact_root)
                failed = failed or err
                for entry in entries:
                    if entry.name.endswith(".json") and entry.is_file():
                        files.append((day_dir / entry.name, day))
    return files, failed


def _safe_entries(directory: Path, artifact_root: Path) -> tuple[list[DurableDirectoryEntry], bool]:
    try:
        return list(list_real_directory(directory, artifact_root=artifact_root, max_entries=_MAX_LEDGER_SCAN)), False
    except (OSError, DurablePathIntegrityError):
        return [], True


def _safe_subdirs(directory: Path, artifact_root: Path) -> tuple[list[Path], bool]:
    entries, failed = _safe_entries(directory, artifact_root)
    return [directory / entry.name for entry in entries if entry.is_dir()], failed


__all__ = [
    "ConversationWorkspaceConflictError",
    "ConversationWorkspaceError",
    "ConversationWorkspaceLedger",
    "ConversationWorkspaceStore",
    "RangeScopeVerdict",
    "WorkspaceInterval",
]
