"""提醒"说了"的流水（裁定 129、133）：``<foresight_root>/<lane>/said/<那一天>.jsonl``，转写里实证 agent 用宿主的提问工具把提醒摆到
他面前以后由出口加一行（哪条请求、哪件事、哪一天、到线的时刻、问出口的时刻），换代的"算权重表""提醒表"两步只读它
（``runtime.said_days``，裁定 130）。

一行一条 JSON（键排序、带版本号），``O_APPEND`` 一次写一行，不加跨进程锁、不 fsync（照白天判的文件）；只往后加，第二天
不改写。读回时读不出的行（形状、版本、时刻、``day`` 和文件名不一致、写了半行）另数、不算失败；没有文件是"没有"。不按天数清
（权重表每晚用全部历史，被提醒才做的标记也要全部历史的，裁定 130）。``claimed_at`` 是宿主那台机器的时刻（晚上拿它和那一段的
结束比）。
"""

from __future__ import annotations

import errno
import json
import os
import stat
import sys
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime
from os.path import abspath as _abspath
from pathlib import Path
from typing import Any

from habitus.config import HabitusConfig
from habitus.foresight.errors import ForesightError
from habitus.infrastructure.store.filesystem import (
    DurablePathIntegrityError,
    append_regular_bytes,
)
from habitus.infrastructure.store.filesystem.path_safety import (
    is_windows_volume_mount,
    metadata_is_alias,
)

SAID_SCHEMA = "habitus.said/v1"
SAID_DIRECTORY = "said"
_SUFFIX = ".jsonl"
_KEYS = frozenset({"schema", "request_id", "word", "day", "reached_at", "claimed_at"})
_REQUIRE_EMPTY_NEXT: ContextVar[bool] = ContextVar("_said_require_empty", default=False)


@dataclass(frozen=True)
class SaidLine:
    """一条"说了"：出口里哪条请求（``request_id``）、哪件事（词的编号）、哪一天，到线的时刻（请求的 ``formed_at``）和被宿主
    取走的时刻（宿主的钟）。"""

    request_id: str
    word: str
    day: date
    reached_at: datetime
    claimed_at: datetime

    def __post_init__(self) -> None:
        for label in ("request_id", "word"):
            if not getattr(self, label):
                raise ForesightError(f"said line {label} must be non-empty text")
        for label in ("reached_at", "claimed_at"):
            if getattr(self, label).utcoffset() is None:
                raise ForesightError(f"said line {label} must be a timezone-aware datetime")


@dataclass(frozen=True)
class SaidRead:
    """读回的一天：读得出的各行（文件里的先后）、读不出的行数、有没有这个文件。"""

    lines: tuple[SaidLine, ...]
    unreadable: int
    found: bool


class SaidLog:
    """一支的"说了"流水（``root`` 是 ``<foresight_root>/<lane>``）。"""

    def __init__(self, root: str | Path, *, lane: str) -> None:
        self.root = Path(root)
        self.lane = lane
        self.directory = self.root / SAID_DIRECTORY

    def path(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}{_SUFFIX}"

    def append(self, line: SaidLine) -> None:
        data = (json.dumps(_encode(line), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        append_line(self.root, self.path(line.day), data, label="said lines", require_empty=_REQUIRE_EMPTY_NEXT.get())

    def append_checked(self, line: SaidLine, *, existed: bool) -> None:
        """在锁内调用：已存在先查/补残尾，判为缺失则强制落盘时目标必须为空；仍经 ``self.append(line)`` 写出。"""

        if existed:
            self.heal_tail(line.day, must_exist=True)
            self.append(line)
            return
        token = _REQUIRE_EMPTY_NEXT.set(True)
        try:
            self.append(line)
        finally:
            _REQUIRE_EMPTY_NEXT.reset(token)

    def heal_tail(self, day: date, *, must_exist: bool = False) -> None:
        """在锁内调用：若当日流水尾残留未换行半行，先补一个换行符隔离残行，再由后续 ``append`` 独立成行。
        当调用方同一轮已确认文件存在（``must_exist=True``）时，残尾检查遇 ``FileNotFoundError`` 直接上抛，绝不静默当缺失。"""

        path = self.path(day)
        if _needs_leading_newline(self.root, path, label="said lines", must_exist=must_exist):
            append_regular_bytes(path, b"\n", artifact_root=self.root, retry_short_writes=False, label="said lines")

    def read(self, day: date) -> SaidRead:
        """同一天里同一个 ``request_id`` 只留第一次出现的那一行（重复的行不算读不出）。"""

        text = read_regular_text(self.root, self.path(day), label="said lines")
        if text is None:
            return SaidRead((), 0, False)
        lines: list[SaidLine] = []
        seen: set[str] = set()
        unreadable = 0
        for raw in text.splitlines():
            if not raw.strip():
                continue
            line = _decode(raw)
            if line is None or line.day != day:
                unreadable += 1
            elif line.request_id not in seen:
                seen.add(line.request_id)
                lines.append(line)
        return SaidRead(tuple(lines), unreadable, True)


def _win_target(path: Path) -> str | Path:
    if sys.platform != "win32":
        return path
    from habitus.infrastructure.store.filesystem import windows_api

    raw = str(path)
    return raw if raw.startswith("\\\\?\\") else windows_api.extended_path(_abspath(raw))


def _lstat_or_missing(path: Path) -> os.stat_result | None:
    """仅把真正的 ``FileNotFoundError`` 判成缺失；``EIO`` / ``PermissionError`` 等错误一律上抛。"""

    try:
        return os.lstat(_win_target(path))
    except FileNotFoundError:
        return None


def _resolve_relative_parts(
    root: Path, path: Path, *, label: str
) -> tuple[Path, Path, tuple[str, ...], tuple[str, ...]]:
    """纯词法校验：``path`` 必须落在绝对根目录 ``root`` 内且无不安全段（不触盘、不跟随软链）。"""

    boundary = root.expanduser().absolute()
    candidate = path.expanduser().absolute()
    if not boundary.anchor:
        raise DurablePathIntegrityError(f"{label} artifact root must be an absolute path")
    anchor = Path(boundary.anchor)
    boundary_parts = boundary.relative_to(anchor).parts
    if any(part in {"", ".", ".."} for part in boundary_parts):
        raise DurablePathIntegrityError(f"{label} artifact root contains an unsafe path segment")
    try:
        relative = candidate.relative_to(boundary)
    except ValueError as exc:
        raise DurablePathIntegrityError(f"{label} is outside its artifact root") from exc
    if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
        raise DurablePathIntegrityError(f"{label} contains an unsafe path segment")
    return anchor, candidate, boundary_parts, relative.parts


def _is_allowed_win_mount(current: Path, *, is_strict_ancestor: bool) -> bool:
    """仅在 Windows 上、且确认为 ``boundary`` 严格上级别名时放行卷挂载点（与写入层共用 ``path_safety`` 判定）。"""

    return is_strict_ancestor and sys.platform == "win32" and is_windows_volume_mount(current)


def _confirm_missing(root: Path, path: Path, exc: FileNotFoundError, *, label: str) -> None:
    """逐级核实目标确实不存在：任一级为别名或非目录、目标仍在盘上或 ``lstat`` 失败（如 ``EIO``）均上抛，绝不静默误判缺失。"""

    anchor, candidate, boundary_parts, relative_parts = _resolve_relative_parts(root, path, label=label)
    current = anchor
    for idx, part in enumerate((*boundary_parts, *relative_parts[:-1])):
        current = current / part
        meta = _lstat_or_missing(current)
        if meta is None:
            return
        if metadata_is_alias(meta) and not _is_allowed_win_mount(
            current, is_strict_ancestor=idx < len(boundary_parts) - 1
        ):
            raise OSError(errno.ELOOP, f"{label} cannot traverse a symbolic link", str(current)) from exc
        if not stat.S_ISDIR(meta.st_mode):
            raise NotADirectoryError(errno.ENOTDIR, f"{label} ancestor is not a directory", str(current)) from exc
    if _lstat_or_missing(candidate) is not None:
        raise exc


def _open_regular_read_posix(
    anchor: Path, boundary_parts: tuple[str, ...], relative_parts: tuple[str, ...], *, label: str
) -> int:
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    dir_fd = os.open(anchor, dir_flags)
    file_fd = -1
    try:
        for part in (*boundary_parts, *relative_parts[:-1]):
            try:
                child_fd = os.open(part, dir_flags, dir_fd=dir_fd)
            except FileNotFoundError:
                raise
            except OSError as exc:
                if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                    raise DurablePathIntegrityError(
                        f"{label} cannot traverse a symbolic link or non-directory"
                    ) from exc
                raise
            previous_fd = dir_fd
            dir_fd = child_fd
            os.close(previous_fd)
        try:
            file_fd = os.open(relative_parts[-1], file_flags, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise DurablePathIntegrityError(f"{label} cannot traverse a symbolic link") from exc
            raise
        closing_dir_fd = dir_fd
        dir_fd = -1
        os.close(closing_dir_fd)
        result = file_fd
        file_fd = -1
        return result
    finally:
        try:
            if dir_fd >= 0:
                os.close(dir_fd)
        finally:
            if file_fd >= 0:
                try:
                    os.close(file_fd)
                except OSError:
                    pass


def _open_regular_read(root: Path, path: Path, *, label: str) -> int:
    """打开 ``root`` 下的一个常规文件只读（POSIX 用 ``dir_fd`` + ``O_NOFOLLOW`` + ``O_NONBLOCK`` 零 TOCTOU 逐级打开，
    Windows 逐级单次 ``lstat`` + ``open_regular_file_for_read``，任一级缺失即止、绝不绕过软链检查）。"""

    anchor, candidate, boundary_parts, relative_parts = _resolve_relative_parts(root, path, label=label)
    if sys.platform != "win32":
        return _open_regular_read_posix(anchor, boundary_parts, relative_parts, label=label)
    current = anchor
    for idx, part in enumerate((*boundary_parts, *relative_parts[:-1])):
        current = current / part
        meta = _lstat_or_missing(current)
        if meta is None:
            raise FileNotFoundError(errno.ENOENT, f"{label} directory does not exist", str(current))
        if metadata_is_alias(meta) and not _is_allowed_win_mount(
            current, is_strict_ancestor=idx < len(boundary_parts) - 1
        ):
            raise DurablePathIntegrityError(f"{label} cannot traverse a symbolic link")
        if not stat.S_ISDIR(meta.st_mode):
            raise NotADirectoryError(errno.ENOTDIR, f"{label} ancestor is not a directory", str(current))
    from habitus.infrastructure.store.filesystem import windows_api

    try:
        return windows_api.open_regular_file_for_read(str(_win_target(candidate)))
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise DurablePathIntegrityError(f"{label} cannot traverse a symbolic link") from exc
        raise


def read_regular_text(root: Path, path: Path, *, label: str) -> str | None:
    """只读 ``root`` 下的常规文本文件（不跟随软链/联接，兼容 Windows 长路径）；
    确实不存在返回 None，越界、软链/联接（含悬空链接）或非普通文件不跟随目标、直接抛 ``OSError``。"""

    try:
        fd = _open_regular_read(root, path, label=label)
    except DurablePathIntegrityError as exc:
        raise OSError(errno.ELOOP, str(exc), str(path)) from exc
    except FileNotFoundError as exc:
        _confirm_missing(root, path, exc, label=label)
        return None
    try:
        mode = os.fstat(fd).st_mode
        if not stat.S_ISREG(mode):
            if stat.S_ISDIR(mode):
                raise IsADirectoryError(errno.EISDIR, f"{label} target is a directory", str(path))
            raise OSError(errno.EINVAL, f"{label} target is not a regular file", str(path))
        chunks: list[bytes] = []
        while chunk := os.read(fd, 65536):
            chunks.append(chunk)
    finally:
        os.close(fd)
    return b"".join(chunks).decode("utf-8", errors="replace")


def _inspect_tail(root: Path, path: Path, *, label: str, must_exist: bool = False) -> tuple[bool, bool]:
    """检查目标常规文件尾部：返回 ``(needs_leading_newline, existed)``。
    文件确实不存在且 ``must_exist=False`` 返回 ``(False, False)``；``must_exist=True`` 或任何读盘/路径完整性错误一律上抛。"""

    try:
        fd = _open_regular_read(root, path, label=label)
    except IsADirectoryError as exc:
        raise DurablePathIntegrityError(f"{label} target is not a regular file") from exc
    except FileNotFoundError as exc:
        if must_exist:
            raise
        _confirm_missing(root, path, exc, label=label)
        return False, False
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise DurablePathIntegrityError(f"{label} target is not a regular file")
        if os.lseek(fd, 0, os.SEEK_END) <= 0:
            return False, True
        os.lseek(fd, -1, os.SEEK_END)
        return os.read(fd, 1) != b"\n", True
    finally:
        os.close(fd)


def _needs_leading_newline(root: Path, path: Path, *, label: str, must_exist: bool = False) -> bool:
    """若目标常规文件已存在、非空且末尾缺换行（上次短写/崩盘残行），返回 True 以隔离残行；
    文件确实不存在且 ``must_exist=False`` 返回 False；``must_exist=True`` 或任何读盘/路径完整性错误一律上抛，绝不静默丢行。"""

    return _inspect_tail(root, path, label=label, must_exist=must_exist)[0]


def append_line(
    root: Path,
    path: Path,
    data: bytes,
    *,
    label: str,
    heal_tail: bool = False,
    must_exist: bool = False,
    require_empty: bool = False,
) -> None:
    """往 ``root`` 下的一个只追加文件里一次写一行（不 fsync）；只写进半行时抛 ``OSError``；
    在锁内调用且 ``heal_tail=True`` 时，若文件尾残留未换行残行则前置 ``\\n`` 隔离；若判为缺失则强制要求落盘时文件为空。"""

    if heal_tail:
        needs_nl, existed = _inspect_tail(root, path, label=label, must_exist=must_exist)
        payload = b"\n" + data if needs_nl else data
        require_empty = require_empty or not existed
    else:
        payload = data
    append_regular_bytes(
        path,
        payload,
        artifact_root=root,
        retry_short_writes=False,
        label=label,
        require_empty=require_empty,
    )


def said_log_of(config: HabitusConfig, lane: str) -> SaidLog:
    """一支的"说了"流水，住这一支的预测根下。"""

    return SaidLog(config.foresight_root / lane, lane=lane)


def _encode(line: SaidLine) -> dict[str, object]:
    return {
        "schema": SAID_SCHEMA,
        "request_id": line.request_id,
        "word": line.word,
        "day": line.day.isoformat(),
        "reached_at": line.reached_at.isoformat(),
        "claimed_at": line.claimed_at.isoformat(),
    }


def _decode(raw: str) -> SaidLine | None:
    """一行读回成一条；形状、版本、时刻任何一样不对是 None。"""

    try:
        payload: Any = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(payload, dict) or set(payload) != _KEYS or payload["schema"] != SAID_SCHEMA:
        return None
    if not all(isinstance(payload[key], str) for key in _KEYS):
        return None
    try:
        return SaidLine(
            request_id=payload["request_id"],
            word=payload["word"],
            day=date.fromisoformat(payload["day"]),
            reached_at=datetime.fromisoformat(payload["reached_at"]),
            claimed_at=datetime.fromisoformat(payload["claimed_at"]),
        )
    except (ValueError, ForesightError):
        return None


__all__ = [
    "SAID_DIRECTORY",
    "SAID_SCHEMA",
    "SaidLine",
    "SaidLog",
    "SaidRead",
    "append_line",
    "read_regular_text",
    "said_log_of",
]
