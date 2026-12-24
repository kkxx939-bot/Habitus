"""会话一支每句人话所在的工作区（跨会话同任务线程判同的 Gate B，裁定 132 修订 ④）。

- ``canonicalize_workspace``：宿主给的原样目录 → 规范绝对路径；相对路径、控制字符、泛名、文件系统根、系统临时目录、家目录
  本身与它的祖先、家目录下的桌面 / 下载 / 文稿 / tmp 一律不算工作区；在 git 仓库里的归到仓库根（worktree 的 ``.git``
  是文件也认，各自保留自己的根），往上找只到家目录之下、文件系统根之下为止。
- ``WorkspaceLog``：``<behavior_root>/session/workspaces/<本地日子>.jsonl``（``habitus.pick_workspace/v1``）。会话源接下一批时
  先在进程里按（会话, 批次摘要）暂存这批里取出的目录，Source 落盘成功之后、派发消费者之前按 ``source_id`` 写一行；拒收或
  抛错的批次不落盘。拆轮时按（会话, 开口序号）往前找最近一次明确给出的目录：明确切到认不出的目录就是没有工作区，
  不再往前继承；保留期里一次都没有也是没有。小文件留 ``max(recent_days, 7)`` 天，写不成、删不成只写日志并计数，不抛。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any, Protocol

from habitus.foundation.ids import canonical_path_identity
from habitus.infrastructure.store.filesystem import ensure_real_directory, require_safe_artifact_path
from habitus.pre.conversation import ConversationBatch
from habitus.pre.conversation.workspaces import BatchWorkspaces, extract_batch_workspaces
from habitus.runtime.dated_files import prune_dated

_fcntl: Any
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None

logger = logging.getLogger("habitus.pick_workspaces")

WORKSPACE_SCHEMA = "habitus.pick_workspace/v1"
WORKSPACE_REVOKE_SCHEMA = "habitus.pick_workspace_revoke/v1"
WORKSPACE_DIRECTORY = "workspaces"
_SUFFIX = ".jsonl"
_MIN_KEPT_DAYS = 7
_MAX_STAGED = 1024
_KEYS = frozenset({"schema", "source_id", "conversation", "at", "session_workspace", "session_explicit", "prompts"})
_REVOKE_KEYS = frozenset({"schema", "source_id"})
_F_GETPATH: int | None = getattr(_fcntl, "F_GETPATH", None)
_GENERIC_NAMES = frozenset(
    {"unknown", "none", "null", "default", "home", "tmp", "temp", "desktop", "downloads", "documents", "root", "users"}
)
_HOME_GENERIC = frozenset({"desktop", "downloads", "documents", "tmp", "temp"})
_SYSTEM_TEMP = ("/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp")
_DRIVE_RELATIVE = re.compile(r"^[A-Za-z]:(?![\\/])")


def canonicalize_workspace(
    raw_cwd: str | None, *, home: Path | None = None, resolve_git_root: bool = True
) -> str | None:
    """规范工作区键；不算工作区的给 None。"""

    if raw_cwd is None:
        return None
    raw = raw_cwd.strip()
    if not raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw) or raw.casefold() in _GENERIC_NAMES:
        return None
    if _DRIVE_RELATIVE.match(raw):
        return None
    try:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            return None
        home_dir = _real_case_path((home if home is not None else Path.home()).expanduser().resolve(strict=False))
        resolved = _real_case_path(path.resolve(strict=False))
    except (OSError, RuntimeError, ValueError):
        return None
    if _is_generic(resolved, home_dir):
        return None
    if resolve_git_root:
        root = _repo_root(resolved, home_dir)
        if root is not None and not _is_generic(root, home_dir):
            return _key(root)
    return _key(resolved)


def _key(path: Path) -> str:
    return str(path) if os.name == "nt" else path.as_posix()


def _real_case_path(path: Path) -> Path:
    """对真实存在的最长前缀按文件系统实际大小写归一，保留不存在尾段；大小写敏感卷原样返回。"""

    existing = path
    tail: list[str] = []
    while not existing.exists():
        if existing.parent == existing:
            return path
        tail.append(existing.name)
        existing = existing.parent
    canonical = _canonical_existing(existing)
    for part in reversed(tail):
        canonical = canonical / part
    return canonical


def _canonical_existing(existing: Path) -> Path:
    if _fcntl is not None and _F_GETPATH is not None:
        try:
            flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(existing, flags)
            try:
                raw = _fcntl.fcntl(fd, _F_GETPATH, bytes(1024))
            finally:
                os.close(fd)
            text = os.fsdecode(raw.split(b"\x00", 1)[0])
            if text:
                return Path(text)
        except (OSError, ValueError):
            pass
    return _walk_real_case(existing)


def _walk_real_case(existing: Path) -> Path:
    if not existing.anchor:
        return existing
    current = Path(existing.anchor)
    for part in existing.parts[1:]:
        target = current / part
        matched = part
        try:
            with os.scandir(current) as entries:
                found: str | None = None
                for entry in entries:
                    if entry.name == part:
                        found = entry.name
                        break
                    try:
                        if found is None and os.path.samefile(entry.path, target):
                            found = entry.name
                    except OSError:
                        continue
                if found is not None:
                    matched = found
        except OSError:
            matched = part
        current = current / matched
    return current


def _system_temp() -> frozenset[Path]:
    found: set[Path] = set()
    for name in _SYSTEM_TEMP:
        found.add(Path(name))
        try:
            found.add(_real_case_path(Path(name).resolve(strict=False)))
        except (OSError, RuntimeError):
            continue
    return frozenset(found)


def _is_generic(candidate: Path, home_dir: Path) -> bool:
    """文件系统根、系统临时目录、家目录本身与它的祖先、家目录下的桌面 / 下载 / 文稿 / tmp。"""

    if len(candidate.parts) <= 1 or str(candidate) == candidate.anchor:
        return True
    if candidate in _system_temp() or home_dir.is_relative_to(candidate):
        return True
    return candidate.parent == home_dir and candidate.name.casefold() in _HOME_GENERIC


def _repo_root(resolved: Path, home_dir: Path) -> Path | None:
    """从最近一个真实存在的目录往上找 ``.git``（目录或文件）；只到家目录之下、文件系统根之下。"""

    try:
        probe = resolved
        while not probe.exists():
            if probe.parent == probe:
                return None
            probe = probe.parent
        for candidate in (probe, *probe.parents):
            if candidate == home_dir or candidate.parent == candidate:
                return None
            if (candidate / ".git").exists():
                return candidate
    except OSError:
        return None
    return None


class _Envelope(Protocol):
    """已落盘的会话源信封里用到的几样。"""

    @property
    def source_id(self) -> str: ...

    @property
    def conversation_id(self) -> str: ...

    @property
    def batch(self) -> ConversationBatch: ...


def staging_key(conversation_id: str, batch: ConversationBatch) -> tuple[str, str]:
    """（会话的归一身份, 这批消息身份的摘要）：同一批重放时落盘信封里的批与刚适配的批是同一个键。"""

    digest = hashlib.sha256("\n".join(item.message_id for item in batch.messages).encode("utf-8")).hexdigest()
    return canonical_path_identity(conversation_id, "conversation_id"), digest


@dataclass(frozen=True)
class _Row:
    source_id: str
    conversation: str
    session_workspace: str | None
    session_explicit: bool
    prompts: tuple[tuple[int, str | None, bool], ...]


@dataclass(frozen=True)
class _Revoke:
    source_id: str


_StagedEntry = tuple[BatchWorkspaces, Callable[[tuple[str, datetime]], None] | None]


class WorkspaceLog:
    """会话一支的工作区小文件（``root`` 是 ``<behavior_root>/session``）。"""

    def __init__(
        self,
        root: str | Path,
        *,
        zone: tzinfo,
        recent_days: int,
        home: Path | None = None,
        resolve_git_root: bool = True,
    ) -> None:
        self.root = Path(root)
        self.directory = self.root / WORKSPACE_DIRECTORY
        self.zone = zone
        self.kept_days = max(recent_days, _MIN_KEPT_DAYS)
        self.home = home
        self.resolve_git_root = resolve_git_root
        #: 写不成的行数、删旧文件失败的次数、读不出的天数与行数（只计数、写日志）。
        self.failed_writes = 0
        self.failed_prunes = 0
        self.unreadable_days = 0
        self.unreadable_lines = 0
        self._staged: OrderedDict[tuple[str, str], _StagedEntry] = OrderedDict()

    def path(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}{_SUFFIX}"

    def stage(
        self,
        key: tuple[str, str],
        workspaces: BatchWorkspaces,
        *,
        on_commit: Callable[[tuple[str, datetime]], None] | None = None,
    ) -> None:
        """进程里暂存一批的目录，等 Source 落盘成功再写（有界：最久没取走的先丢）。"""

        self._staged.pop(key, None)
        self._staged[key] = (workspaces, on_commit)
        while len(self._staged) > _MAX_STAGED:
            self._staged.popitem(last=False)

    def unstage(self, key: tuple[str, str]) -> None:
        self._staged.pop(key, None)

    def commit_on_start(self, envelope: _Envelope) -> None:
        """Source 落盘成功、派发消费者之前：取出这一批暂存的目录，按 ``source_id`` 写一行。不抛。"""

        try:
            entry = self._staged.pop(staging_key(envelope.conversation_id, envelope.batch), None)
            if entry is None:
                return
            found, on_commit = entry
            if found.empty or not envelope.batch.messages:
                return
            at = self._write(envelope, found)
            if on_commit is not None:
                on_commit((envelope.source_id, at))
        except Exception:
            self.failed_writes += 1
            logger.warning("pick workspace line was not written (%d so far)", self.failed_writes, exc_info=True)

    def revoke(self, source_id: str, at: datetime) -> None:
        """批次后续被主链拒收（如 409 序号冲突）时追加撤销墓碑，防止其污染同会话继承。不抛。"""

        day = at.astimezone(self.zone).date()
        row = {"schema": WORKSPACE_REVOKE_SCHEMA, "source_id": source_id}
        try:
            self._append(day, (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
        except Exception:
            self.failed_writes += 1
            logger.warning("pick workspace revoke was not written (%d so far)", self.failed_writes, exc_info=True)

    def _canonical(self, raw: str | None) -> str | None:
        return canonicalize_workspace(raw, home=self.home, resolve_git_root=self.resolve_git_root)

    def _write(self, envelope: _Envelope, found: BatchWorkspaces) -> datetime:
        at = envelope.batch.messages[0].occurred_at
        day = at.astimezone(self.zone).date()
        row = {
            "schema": WORKSPACE_SCHEMA,
            "source_id": envelope.source_id,
            "conversation": canonical_path_identity(envelope.conversation_id, "conversation_id"),
            "at": at.isoformat(),
            "session_workspace": self._canonical(found.session_cwd),
            "session_explicit": found.session_explicit,
            "prompts": [[seq, self._canonical(cwd), given] for seq, cwd, given in found.prompt_cwds],
        }
        self._append(day, (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
        try:
            prune_dated(self.directory, self.root, day - timedelta(days=self.kept_days), suffix=_SUFFIX)
        except Exception:
            self.failed_prunes += 1
            logger.warning("old pick workspace files were not removed (%d so far)", self.failed_prunes, exc_info=True)
        return at

    def _append(self, day: date, data: bytes) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        ensure_real_directory(self.directory, artifact_root=self.root)
        path = require_safe_artifact_path(self.root, self.path(day), label="pick workspace lines")
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags, 0o600)
        try:
            while data:
                data = data[os.write(descriptor, data) :]
        finally:
            os.close(descriptor)

    def resolve_for_turn(self, conversation: str, *, start_sequence: int, at: datetime) -> str | None:
        """这场对话开口序号不晚于 ``start_sequence`` 的最近一次明确目录（会话头算序号 0）；明确是认不出的目录、或保留期里
        一次都没有，都是 None。同一序号取后写的。"""

        identity = canonical_path_identity(conversation, "conversation_id")
        best: tuple[int, int, str | None] | None = None
        for order, row in enumerate(self._rows(at)):
            if row.conversation != identity:
                continue
            marks = [(0, row.session_workspace)] if row.session_explicit else []
            marks += [(seq, ws) for seq, ws, given in row.prompts if given and seq <= start_sequence]
            for seq, ws in marks:
                if best is None or (seq, order) >= best[:2]:
                    best = (seq, order, ws)
        return None if best is None else best[2]

    def _rows(self, at: datetime) -> list[_Row]:
        """保留期里各天的有效行，按写入先后重放行与撤销墓碑（同 ``source_id`` 撤销后再成功重投可恢复生效）。"""

        today = at.astimezone(self.zone).date()
        rows: dict[str, _Row] = {}
        for back in range(self.kept_days, -1, -1):
            for entry in self._read(today - timedelta(days=back)):
                if isinstance(entry, _Revoke):
                    rows.pop(entry.source_id, None)
                    continue
                rows.pop(entry.source_id, None)
                rows[entry.source_id] = entry
        return list(rows.values())

    def _read(self, day: date) -> list[_Row | _Revoke]:
        path = self.path(day)
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                raise OSError(f"pick workspace file is not a regular file: {path}")
            data = path.read_bytes()
        except FileNotFoundError:
            return []
        except OSError:
            self.unreadable_days += 1
            logger.warning("pick workspace file for %s was not readable (%d so far)", day, self.unreadable_days)
            return []
        entries: list[_Row | _Revoke] = []
        for raw in data.split(b"\n"):
            if not raw.strip():
                continue
            entry = _decode(raw)
            if entry is None:
                self.unreadable_lines += 1
                continue
            entries.append(entry)
        return entries


def _decode(raw: bytes) -> _Row | _Revoke | None:
    """一行；形状不对给 None（读者跳过并计数）。"""

    try:
        payload: Any = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None
    if not isinstance(payload, Mapping):
        return None
    schema = payload.get("schema")
    if schema == WORKSPACE_REVOKE_SCHEMA:
        source_id = payload.get("source_id")
        return _Revoke(source_id) if set(payload) == _REVOKE_KEYS and isinstance(source_id, str) else None
    if set(payload) != _KEYS or schema != WORKSPACE_SCHEMA:
        return None
    source_id, conversation = payload["source_id"], payload["conversation"]
    session, explicit, prompts = payload["session_workspace"], payload["session_explicit"], payload["prompts"]
    if not (isinstance(source_id, str) and isinstance(conversation, str) and isinstance(explicit, bool)):
        return None
    if (session is not None and not isinstance(session, str)) or not isinstance(prompts, list):
        return None
    decoded: list[tuple[int, str | None, bool]] = []
    for item in prompts:
        if not isinstance(item, list) or len(item) != 3:
            return None
        seq, ws, given = item
        if isinstance(seq, bool) or not isinstance(seq, int) or not isinstance(given, bool):
            return None
        if ws is not None and not isinstance(ws, str):
            return None
        decoded.append((seq, ws, given))
    return _Row(source_id, conversation, session, explicit, tuple(decoded))


class _SessionConsumer(Protocol):
    @property
    def workspaces(self) -> WorkspaceLog | None: ...


class _ConversationParts(Protocol):
    @property
    def behavior_session_consumer(self) -> _SessionConsumer: ...


@contextmanager
def staged_workspaces(
    conversation: _ConversationParts, protocol: str, payload: object, batch: ConversationBatch
) -> Iterator[None]:
    """Runtime 接下一批协议转写时：取出这批里的目录暂存；若交付后续抛错（如 409 序号冲突）则撤销刚写出的工作区行，
    走完都清掉暂存。"""

    log = conversation.behavior_session_consumer.workspaces
    key: tuple[str, str] | None = None
    committed: list[tuple[str, datetime]] = []
    if log is not None:
        try:
            key = staging_key(batch.conversation_id, batch)
            log.stage(key, extract_batch_workspaces(protocol, payload, batch), on_commit=committed.append)
        except Exception:
            logger.warning("pick workspaces of a %s batch were not staged", protocol, exc_info=True)
    try:
        yield
    except BaseException:
        if log is not None:
            for source_id, at in committed:
                log.revoke(source_id, at)
        raise
    finally:
        if log is not None and key is not None:
            log.unstage(key)


__all__ = [
    "WORKSPACE_DIRECTORY",
    "WORKSPACE_REVOKE_SCHEMA",
    "WORKSPACE_SCHEMA",
    "WorkspaceLog",
    "canonicalize_workspace",
    "staged_workspaces",
    "staging_key",
]
