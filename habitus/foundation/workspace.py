"""工作区规范化、卡片作用域校验、检索作用域策略与批次工作区记录（纯标准库，无域模型依赖）。"""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

_fcntl: Any
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None

_F_GETPATH: int | None = getattr(_fcntl, "F_GETPATH", None)
_GENERIC_NAMES = frozenset(
    {"unknown", "none", "null", "default", "home", "tmp", "temp", "desktop", "downloads", "documents", "root", "users"}
)
_HOME_GENERIC = frozenset({"desktop", "downloads", "documents", "tmp", "temp"})
_SYSTEM_TEMP = ("/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp")
_STRICT_TEMP = (*_SYSTEM_TEMP, "/var/folders", "/private/var/folders")
_DRIVE_RELATIVE = re.compile(r"^[A-Za-z]:(?![\\/])")
WORKSPACE_SCOPE_PREFIX = "workspace:"
GLOBAL_SCOPE = "global"


class WorkspaceScopeMode(str, Enum):
    """检索与读取的工作区隔离模式。"""

    UNSCOPED = "unscoped"
    STRICT_WORKSPACE = "strict_workspace"
    GLOBAL_ONLY = "global_only"


class WorkspaceEntryState(str, Enum):
    """单批或单条消息的三态工作区事实。"""

    INHERIT = "inherit"
    EXPLICIT_WORKSPACE = "explicit_workspace"
    EXPLICIT_UNSCOPED = "explicit_unscoped"


def canonicalize_workspace(
    raw_cwd: str | None, *, home: Path | None = None, resolve_git_root: bool = True
) -> str | None:
    """规范工作区键（兼容行为层 D2-v2 既有口径）；不算工作区的给 None。"""

    resolved, home_dir = _resolve_candidate(raw_cwd, home=home)
    if resolved is None or home_dir is None or _is_generic(resolved, home_dir):
        return None
    if resolve_git_root:
        root = _repo_root(resolved, home_dir)
        if root is not None and not _is_generic(root, home_dir):
            return _key(root)
    return _key(resolved)


def canonicalize_strict_workspace(raw_cwd: str | None, *, home: Path | None = None) -> str | None:
    """严格记忆分仓工作区键：要求真实存在的目录且归属有效 git 仓库根，拒绝系统临时目录与非目录。"""

    resolved, home_dir = _resolve_candidate(raw_cwd, home=home)
    if resolved is None or home_dir is None or _is_generic(resolved, home_dir):
        return None
    if _is_strict_temp(resolved, home_dir, custom_home=home is not None):
        return None
    try:
        if not resolved.exists() or not resolved.is_dir():
            return None
    except OSError:
        return None
    root = _repo_root(resolved, home_dir)
    if root is None or _is_generic(root, home_dir):
        return None
    if _is_strict_temp(root, home_dir, custom_home=home is not None):
        return None
    return _key(root)


def is_valid_card_scope(value: str | None) -> bool:
    """校验卡片 scope 字段或 L1 概览第 6 列：仅接受 ``global`` 或规范 ``workspace:<绝对路径>``。"""

    if not value or value != value.strip():
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 or ch == "\t" for ch in value):
        return False
    if value == GLOBAL_SCOPE:
        return True
    if not value.startswith(WORKSPACE_SCOPE_PREFIX):
        return False
    body = value[len(WORKSPACE_SCOPE_PREFIX) :]
    if not body or body != body.strip() or any(ch != " " and ch.isspace() for ch in body):
        return False
    if body.startswith("/"):
        return len(body) > 1 and ".." not in Path(body).parts
    return bool(re.match(r"^[A-Za-z]:[\\/].+", body)) and ".." not in Path(body).parts


def format_workspace_scope(workspace: str) -> str:
    return f"{WORKSPACE_SCOPE_PREFIX}{workspace}"


@dataclass(frozen=True)
class ScopePolicy:
    """检索与读取层使用的工作区隔离策略（不依赖域枚举）。"""

    mode: WorkspaceScopeMode = WorkspaceScopeMode.UNSCOPED
    workspace: str | None = None
    include_profile: bool = True
    exclude_tools: bool = False

    @classmethod
    def unscoped(cls, *, include_profile: bool = True) -> ScopePolicy:
        return cls(WorkspaceScopeMode.UNSCOPED, None, include_profile=include_profile, exclude_tools=False)

    @classmethod
    def from_raw_cwd(
        cls,
        raw_cwd: str | None,
        *,
        strict: bool,
        include_profile: bool = False,
        home: Path | None = None,
    ) -> ScopePolicy:
        if not strict:
            return cls.unscoped()
        canon = canonicalize_strict_workspace(raw_cwd, home=home)
        if canon is None:
            return cls(
                mode=WorkspaceScopeMode.GLOBAL_ONLY,
                workspace=None,
                include_profile=include_profile,
                exclude_tools=True,
            )
        return cls(
            mode=WorkspaceScopeMode.STRICT_WORKSPACE,
            workspace=canon,
            include_profile=include_profile,
            exclude_tools=True,
        )

    @property
    def is_scoped(self) -> bool:
        return self.mode is not WorkspaceScopeMode.UNSCOPED

    @property
    def workspace_scope_tag(self) -> str | None:
        return None if self.workspace is None else format_workspace_scope(self.workspace)

    def allows_card(self, kind_name: str, scope_value: str | None) -> bool:
        """判断给定卡片类型名（profile/preference/entity/tool）与 scope 是否对当前策略可见。"""

        if self.mode is WorkspaceScopeMode.UNSCOPED:
            return self.include_profile if kind_name == "profile" else True
        if kind_name == "profile":
            return self.include_profile
        if kind_name == "tool":
            return not self.exclude_tools
        if not is_valid_card_scope(scope_value):
            return False
        if scope_value == GLOBAL_SCOPE:
            return True
        return self.mode is WorkspaceScopeMode.STRICT_WORKSPACE and scope_value == self.workspace_scope_tag


@dataclass(frozen=True)
class MessageWorkspaceAssignment:
    """按逻辑消息身份锚定的单条消息工作区状态。"""

    logical_message_id: str
    state: WorkspaceEntryState
    workspace: str | None = None

    def __post_init__(self) -> None:
        if not self.logical_message_id or self.logical_message_id != self.logical_message_id.strip():
            raise ValueError("logical_message_id must be non-empty stripped text")
        if not _valid_state_workspace(self.state, self.workspace):
            raise ValueError("message workspace assignment state/workspace pair is invalid")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "logical_message_id": self.logical_message_id,
            "state": self.state.value,
        }
        if self.workspace is not None:
            data["workspace"] = self.workspace
        return data


@dataclass(frozen=True)
class BatchWorkspaceRecord:
    """附着在不可变 ConversationSourceEnvelope 上的规范化三态批次工作区事实。"""

    batch_state: WorkspaceEntryState = WorkspaceEntryState.INHERIT
    batch_workspace: str | None = None
    messages: tuple[MessageWorkspaceAssignment, ...] = ()

    def __post_init__(self) -> None:
        if not _valid_state_workspace(self.batch_state, self.batch_workspace):
            raise ValueError("batch workspace record state/workspace pair is invalid")
        seen: set[str] = set()
        for item in self.messages:
            if item.logical_message_id in seen:
                raise ValueError(f"duplicate logical_message_id in batch workspace record: {item.logical_message_id}")
            seen.add(item.logical_message_id)

    @classmethod
    def inherit(cls) -> BatchWorkspaceRecord:
        return cls(WorkspaceEntryState.INHERIT, None, ())

    @property
    def is_pure_inherit(self) -> bool:
        return self.batch_state is WorkspaceEntryState.INHERIT and not self.messages

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"batch_state": self.batch_state.value}
        if self.batch_workspace is not None:
            data["batch_workspace"] = self.batch_workspace
        if self.messages:
            data["messages"] = [item.to_dict() for item in self.messages]
        return data


def decode_batch_workspace_record(raw: Mapping[str, Any]) -> BatchWorkspaceRecord | None:
    """解码批次工作区字典；结构或值不合法时返回 None（由外层边界抛域异常）。"""

    allowed = {"batch_state", "batch_workspace", "messages"}
    if not set(raw) <= allowed or "batch_state" not in raw:
        return None
    state = _parse_state(raw.get("batch_state"))
    if state is None:
        return None
    workspace = raw.get("batch_workspace")
    if not _valid_state_workspace(state, workspace):
        return None
    raw_messages = raw.get("messages")
    if raw_messages is None and "messages" in raw:
        return None
    parsed_msgs = _parse_message_assignments(raw_messages)
    if parsed_msgs is None:
        return None
    if not parsed_msgs and "messages" in raw:
        return None
    return BatchWorkspaceRecord(batch_state=state, batch_workspace=workspace, messages=parsed_msgs)


def _parse_state(value: object) -> WorkspaceEntryState | None:
    for item in WorkspaceEntryState:
        if item.value == value:
            return item
    return None


def _valid_state_workspace(state: WorkspaceEntryState, workspace: object) -> bool:
    if state is WorkspaceEntryState.EXPLICIT_WORKSPACE:
        return type(workspace) is str and is_valid_card_scope(format_workspace_scope(workspace))
    return workspace is None


def _parse_message_assignments(raw_messages: object) -> tuple[MessageWorkspaceAssignment, ...] | None:
    if raw_messages is None:
        return ()
    if type(raw_messages) is not list:
        return None
    items: list[MessageWorkspaceAssignment] = []
    seen: set[str] = set()
    for entry in raw_messages:
        if type(entry) is not dict:
            return None
        if not set(entry) <= {"logical_message_id", "state", "workspace"}:
            return None
        msg_id = entry.get("logical_message_id")
        state = _parse_state(entry.get("state"))
        ws = entry.get("workspace")
        if type(msg_id) is not str or not msg_id or msg_id != msg_id.strip() or msg_id in seen:
            return None
        if state is None or not _valid_state_workspace(state, ws):
            return None
        if ws is None and "workspace" in entry:
            return None
        seen.add(msg_id)
        items.append(MessageWorkspaceAssignment(msg_id, state, ws))
    return tuple(items)


def _resolve_candidate(raw_cwd: str | None, *, home: Path | None) -> tuple[Path | None, Path | None]:
    if raw_cwd is None or not raw_cwd or raw_cwd != raw_cwd.strip():
        return None, None
    raw = raw_cwd
    if any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in raw) or raw.casefold() in _GENERIC_NAMES:
        return None, None
    if _DRIVE_RELATIVE.match(raw):
        return None, None
    try:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            return None, None
        home_dir = _real_case_path((home if home is not None else Path.home()).expanduser().resolve(strict=False))
        resolved = _real_case_path(path.resolve(strict=False))
    except (OSError, RuntimeError, ValueError):
        return None, None
    return resolved, home_dir


def _key(path: Path) -> str:
    return str(path) if os.name == "nt" else path.as_posix()


def _real_case_path(path: Path) -> Path:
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


def _system_temp(roots: tuple[str, ...]) -> frozenset[Path]:
    found: set[Path] = set()
    for name in roots:
        found.add(Path(name))
        try:
            found.add(_real_case_path(Path(name).resolve(strict=False)))
        except (OSError, RuntimeError):
            continue
    return frozenset(found)


def _is_generic(candidate: Path, home_dir: Path) -> bool:
    if len(candidate.parts) <= 1 or str(candidate) == candidate.anchor:
        return True
    if candidate in _system_temp(_SYSTEM_TEMP) or home_dir.is_relative_to(candidate):
        return True
    return candidate.parent == home_dir and candidate.name.casefold() in _HOME_GENERIC


def _is_strict_temp(candidate: Path, home_dir: Path, *, custom_home: bool) -> bool:
    roots = (*_STRICT_TEMP, tempfile.gettempdir())
    for temp_root in _system_temp(roots):
        if custom_home and home_dir.is_relative_to(temp_root):
            continue
        if candidate == temp_root or candidate.is_relative_to(temp_root):
            return True
    return False


def _repo_root(resolved: Path, home_dir: Path) -> Path | None:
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


__all__ = [
    "BatchWorkspaceRecord",
    "GLOBAL_SCOPE",
    "MessageWorkspaceAssignment",
    "ScopePolicy",
    "WORKSPACE_SCOPE_PREFIX",
    "WorkspaceEntryState",
    "WorkspaceScopeMode",
    "canonicalize_strict_workspace",
    "canonicalize_workspace",
    "decode_batch_workspace_record",
    "format_workspace_scope",
    "is_valid_card_scope",
]
