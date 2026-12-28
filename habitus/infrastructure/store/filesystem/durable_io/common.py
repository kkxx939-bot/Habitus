"""耐久写入层 POSIX 与 Windows 两份实现共用的类型与小工具。"""

from __future__ import annotations

import os
import re
import stat
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path


class ImmutableArtifactConflictError(ValueError):
    """仅允许创建的产物身份已绑定到不同字节内容。"""


@dataclass(frozen=True)
class DurableDirectoryEntry:
    name: str
    mode: int

    def is_file(self) -> bool:
        return stat.S_ISREG(self.mode)

    def is_dir(self) -> bool:
        return stat.S_ISDIR(self.mode)


@dataclass
class _PathAppendLock:
    lock: threading.Lock = field(default_factory=threading.Lock)
    waiters: int = 0


_APPEND_LOCKS_GUARD = threading.Lock()
_APPEND_LOCKS: dict[str, _PathAppendLock] = {}


@contextmanager
def _append_path_lock(path: Path) -> Iterator[None]:
    """进程内按规范路径串行化只追加写（保护容量判断、短写补写与关闭窗口，引用计数归零即回收）。"""

    key = os.path.normcase(os.path.abspath(os.fspath(path)))
    with _APPEND_LOCKS_GUARD:
        entry = _APPEND_LOCKS.get(key)
        if entry is None:
            entry = _PathAppendLock()
            _APPEND_LOCKS[key] = entry
        entry.waiters += 1
    acquired = False
    try:
        entry.lock.acquire()
        acquired = True
        yield
    finally:
        if acquired:
            entry.lock.release()
        with _APPEND_LOCKS_GUARD:
            entry.waiters -= 1
            if entry.waiters == 0:
                _APPEND_LOCKS.pop(key, None)


_ATOMIC_TEMPORARY_NAME = re.compile(r"^\.(?P<destination>[^/]+)\.(?P<nonce>[0-9a-f]{32})\.tmp$")


def atomic_temporary_destination(name: str) -> str | None:
    """识别本模块可能遗留的临时文件名，并返回原目标文件名。"""

    match = _ATOMIC_TEMPORARY_NAME.fullmatch(name)
    if match is None:
        return None
    return match.group("destination")


def _write_all(descriptor: int, encoded: bytes) -> None:
    view = memoryview(encoded)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:  # pragma: no cover - 对操作系统契约的防御性检查。
            raise OSError("durable artifact write made no progress")
        view = view[written:]


__all__ = [
    "DurableDirectoryEntry",
    "ImmutableArtifactConflictError",
    "_append_path_lock",
    "_write_all",
    "atomic_temporary_destination",
]
