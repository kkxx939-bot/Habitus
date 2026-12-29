"""可信根目录内的原子耐久字节文件操作（POSIX 实现：逐级目录描述符 + ``*at()``）。

Windows 没有 ``dir_fd``、不能打开或 fsync 目录，用同一接口的 ``windows_file`` 实现；
由 ``durable_io`` 包按平台二选一导入，下面的平台断言让 Windows 上的类型检查跳过本模块。
"""

from __future__ import annotations

import errno
import os
import stat
import sys
import uuid
from pathlib import Path

from habitus.infrastructure.store.filesystem.durable_io.common import (
    DurableDirectoryEntry,
    ImmutableArtifactConflictError,
    _append_path_lock,
    _write_all,
    atomic_temporary_destination,
)
from habitus.infrastructure.store.filesystem.path_safety import (
    DurablePathIntegrityError,
    require_safe_artifact_path,
)

assert sys.platform != "win32", "atomic_file 是 POSIX 实现；Windows 用 windows_file"

_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)


def _open_boundary_directory(boundary: Path, *, create: bool) -> int:
    """Open every absolute path component relative to its pinned parent descriptor."""

    normalized = boundary.expanduser().absolute()
    anchor_text = normalized.anchor
    if not anchor_text:
        raise DurablePathIntegrityError("artifact root must be an absolute path")
    anchor = Path(anchor_text)
    try:
        relative = normalized.relative_to(anchor)
        descriptor = os.open(anchor, _DIRECTORY_FLAGS)
    except (OSError, ValueError) as exc:
        raise DurablePathIntegrityError("artifact root anchor is not a safe directory") from exc
    try:
        for part in relative.parts:
            if part in {"", ".", ".."}:
                raise DurablePathIntegrityError("artifact root contains an unsafe directory segment")
            if create:
                try:
                    os.mkdir(part, 0o700, dir_fd=descriptor)
                except FileExistsError:
                    # 目录已存在：下面按不跟随符号链接的方式打开，非安全目录在那里拒绝。
                    pass
                except OSError as exc:
                    raise DurablePathIntegrityError(
                        "artifact root cannot be created through an unsafe ancestor"
                    ) from exc
            try:
                child = os.open(part, _DIRECTORY_FLAGS, dir_fd=descriptor)
            except FileNotFoundError:
                raise
            except OSError as exc:
                raise DurablePathIntegrityError(
                    "artifact root cannot traverse a symbolic link or non-directory"
                ) from exc
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _restrict_to_owner(descriptor: int) -> None:
    """存储根与途经目录收紧到 0700（存储根归 Habitus 独占）；收不紧（目录不归本用户、文件系统拒绝改权限）就拒绝写入，
    不带着组或其他人可读的权限继续写——存储目录的权限没有别处再查。"""

    try:
        os.fchmod(descriptor, 0o700)
    except OSError as exc:
        raise DurablePathIntegrityError("artifact directory cannot be restricted to its owner") from exc


def _open_control_parent(
    path: Path,
    artifact_root: str | Path,
    *,
    restrict_existing_directories: bool = True,
) -> int:
    """逐级打开（必要时以 0700 创建）目标父目录。

    ``restrict_existing_directories`` 为真时，根与途经目录无论新旧一律收紧到 0700（存储根都归 Habitus 独占）；
    为假时只有本次新建的目录是 0700，已有目录的权限原样不动。
    """

    candidate = Path(path).expanduser().absolute()
    boundary = Path(artifact_root).expanduser().absolute()
    if boundary.is_symlink():
        raise DurablePathIntegrityError("artifact root cannot be a symbolic link")
    resolved_boundary = boundary.resolve()
    try:
        relative_parent = candidate.parent.relative_to(boundary)
    except ValueError:
        try:
            relative_parent = candidate.parent.relative_to(resolved_boundary)
            boundary = resolved_boundary
        except ValueError as exc:
            raise DurablePathIntegrityError("artifact path is outside its artifact root") from exc
    if any(part in {"", ".", ".."} for part in relative_parent.parts):
        raise DurablePathIntegrityError("artifact path contains an unsafe directory segment")
    try:
        directory_descriptor = _open_boundary_directory(boundary, create=True)
    except (OSError, DurablePathIntegrityError) as exc:
        raise DurablePathIntegrityError("artifact root is not a safe directory") from exc
    try:
        if restrict_existing_directories:
            _restrict_to_owner(directory_descriptor)
        for part in relative_parent.parts:
            try:
                os.mkdir(part, 0o700, dir_fd=directory_descriptor)
            except FileExistsError:  # 已存在：下面按不跟随符号链接的方式打开，非安全目录在那里拒绝
                pass
            os.fsync(directory_descriptor)
            try:
                child = os.open(part, _DIRECTORY_FLAGS, dir_fd=directory_descriptor)
            except OSError as exc:
                raise DurablePathIntegrityError(
                    "artifact path cannot traverse a symbolic link or non-directory"
                ) from exc
            os.close(directory_descriptor)
            directory_descriptor = child
            if restrict_existing_directories:
                _restrict_to_owner(directory_descriptor)
        return directory_descriptor
    except BaseException:
        os.close(directory_descriptor)
        raise


def _read_regular_file_at(directory_descriptor: int, name: str) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except OSError as exc:
        raise ImmutableArtifactConflictError(
            "immutable artifact collision is unreadable or not a regular file"
        ) from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ImmutableArtifactConflictError("immutable artifact collision is not a regular file")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)
    finally:
        os.close(descriptor)


def _open_existing_parent(path: Path, artifact_root: str | Path) -> int:
    candidate = Path(path).expanduser().absolute()
    boundary = Path(artifact_root).expanduser().absolute()
    try:
        relative_parent = candidate.parent.relative_to(boundary)
    except ValueError as exc:
        raise DurablePathIntegrityError("artifact path is outside its artifact root") from exc
    if any(part in {"", ".", ".."} for part in relative_parent.parts):
        raise DurablePathIntegrityError("artifact path contains an unsafe directory segment")
    try:
        directory_descriptor = _open_boundary_directory(boundary, create=False)
    except FileNotFoundError:
        raise
    except (OSError, DurablePathIntegrityError) as exc:
        raise DurablePathIntegrityError("artifact root is not a safe directory") from exc
    try:
        for part in relative_parent.parts:
            try:
                child = os.open(part, _DIRECTORY_FLAGS, dir_fd=directory_descriptor)
            except FileNotFoundError:
                raise
            except OSError as exc:
                raise DurablePathIntegrityError(
                    "artifact path cannot traverse a symbolic link or non-directory"
                ) from exc
            os.close(directory_descriptor)
            directory_descriptor = child
        return directory_descriptor
    except BaseException:
        os.close(directory_descriptor)
        raise


def atomic_create_bytes(path: Path, encoded: bytes, *, artifact_root: str | Path) -> bool:
    """仅创建一次不可变字节；相同内容的重放不产生变更。"""

    try:
        parent_descriptor = _open_control_parent(path, artifact_root)
    except DurablePathIntegrityError as exc:
        raise ImmutableArtifactConflictError(str(exc)) from exc
    temporary_name = f".{path.name}.{uuid.uuid4().hex}.tmp"
    temporary_created = False
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(temporary_name, flags, 0o600, dir_fd=parent_descriptor)
        temporary_created = True
        try:
            _write_all(descriptor, encoded)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        try:
            os.link(
                temporary_name,
                path.name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            if _read_regular_file_at(parent_descriptor, path.name) != encoded:
                raise ImmutableArtifactConflictError(
                    "immutable artifact identity conflicts with different content"
                ) from None
            return False
        os.fsync(parent_descriptor)
        return True
    finally:
        try:
            if temporary_created:
                try:
                    os.unlink(temporary_name, dir_fd=parent_descriptor)
                except FileNotFoundError:
                    # 临时文件已被换到目标位置（或已被清理），没有可删的。
                    pass
        finally:
            os.close(parent_descriptor)


def atomic_replace_bytes(
    path: Path,
    encoded: bytes,
    *,
    artifact_root: str | Path,
    restrict_existing_directories: bool = True,
    short_temporary_name: bool = False,
) -> None:
    """原子创建或替换一个可变普通文件（0600）。

    写进用户自己的目录（如配置所在目录）时传 ``restrict_existing_directories=False``：只有新建的目录是 0700，
    已有目录的权限不动。目标文件名可能接近文件系统 255 字节上限（如 240B 会话身份 + ``.json``）且调用方不依赖
    从临时名反推目标名时，可传 ``short_temporary_name=True`` 使用定长短临时名。
    """

    parent_descriptor = _open_control_parent(
        path,
        artifact_root,
        restrict_existing_directories=restrict_existing_directories,
    )
    temporary_name = f".tmp.{uuid.uuid4().hex}.tmp" if short_temporary_name else f".{path.name}.{uuid.uuid4().hex}.tmp"
    temporary_created = False
    try:
        try:
            existing = os.stat(path.name, dir_fd=parent_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            # 目标还不存在：首次写入，不必核对既有文件类型。
            pass
        else:
            if not stat.S_ISREG(existing.st_mode):
                raise DurablePathIntegrityError("mutable artifact destination is not a regular file")

        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(temporary_name, flags, 0o600, dir_fd=parent_descriptor)
        temporary_created = True
        try:
            _write_all(descriptor, encoded)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(
            temporary_name,
            path.name,
            src_dir_fd=parent_descriptor,
            dst_dir_fd=parent_descriptor,
        )
        os.chmod(path.name, 0o600, dir_fd=parent_descriptor, follow_symlinks=False)
        os.fsync(parent_descriptor)
    finally:
        try:
            if temporary_created:
                try:
                    os.unlink(temporary_name, dir_fd=parent_descriptor)
                except FileNotFoundError:
                    # 临时文件已被换到目标位置，没有可清理的。
                    pass
        finally:
            os.close(parent_descriptor)


def append_regular_bytes(
    path: Path,
    encoded: bytes,
    *,
    artifact_root: str | Path,
    max_file_bytes: int | None = None,
    retry_short_writes: bool = True,
    label: str = "durable append file",
    require_empty: bool = False,
) -> bool:
    """向可信根目录内的普通文件原子追加字节（0600，不 fsync）；支持可选字节上限判断。

    ``encoded`` 为空字节串时若目标不存在则建空文件、已存在则不动任何字节。超出 ``max_file_bytes`` 时不写并返回 ``False``。
    ``require_empty=True`` 时若打开后发现目标已有字节，立即抛 ``FileExistsError`` 且不写入任何字节。
    """

    candidate = require_safe_artifact_path(artifact_root, path, label=label)
    with _append_path_lock(candidate):
        parent_descriptor = _open_control_parent(candidate, artifact_root)
        try:
            try:
                existing = os.stat(candidate.name, dir_fd=parent_descriptor, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(existing.st_mode):
                    raise DurablePathIntegrityError(f"{label} destination is not a regular file")
            flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(candidate.name, flags, 0o600, dir_fd=parent_descriptor)
            try:
                metadata = os.fstat(descriptor)
                if not stat.S_ISREG(metadata.st_mode):
                    raise DurablePathIntegrityError(f"{label} destination is not a regular file")
                if require_empty and metadata.st_size > 0:
                    raise FileExistsError(errno.EEXIST, f"{label} unexpectedly exists and is non-empty", str(candidate))
                if max_file_bytes is not None and metadata.st_size + len(encoded) > max_file_bytes:
                    return False
                if encoded:
                    if retry_short_writes:
                        _write_all(descriptor, encoded)
                    else:
                        written = os.write(descriptor, encoded)
                        if written < len(encoded):
                            raise OSError(
                                f"{label}: only {written} of {len(encoded)} bytes were written to {candidate.name}"
                            )
                return True
            finally:
                os.close(descriptor)
        finally:
            os.close(parent_descriptor)


def durable_unlink(path: Path, *, artifact_root: str | Path) -> bool:
    """耐久删除可信根目录内的普通文件；目标不存在时幂等返回 ``False``。"""

    candidate = require_safe_artifact_path(artifact_root, path, label="durable deleted file")
    try:
        parent_descriptor = _open_existing_parent(candidate, artifact_root)
    except FileNotFoundError:
        return False
    try:
        try:
            metadata = os.stat(candidate.name, dir_fd=parent_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(metadata.st_mode):
            raise DurablePathIntegrityError("durable deleted path is not a regular file")
        os.unlink(candidate.name, dir_fd=parent_descriptor)
        os.fsync(parent_descriptor)
        return True
    finally:
        os.close(parent_descriptor)


def ensure_real_directory(path: Path, *, artifact_root: str | Path) -> None:
    """以逐级目录描述符创建并确认一个可信根内目录。"""

    candidate = require_safe_artifact_path(artifact_root, path, label="durable directory")
    descriptor = _open_control_parent(candidate / ".habitus-directory-anchor", artifact_root)
    os.close(descriptor)


def durable_rmdir(path: Path, *, artifact_root: str | Path) -> bool:
    """相对已验证父目录耐久删除一个空的真实目录。"""

    candidate = require_safe_artifact_path(artifact_root, path, label="durable deleted directory")
    if candidate == Path(artifact_root).expanduser().absolute():
        raise DurablePathIntegrityError("artifact root cannot be removed")
    try:
        parent_descriptor = _open_existing_parent(candidate, artifact_root)
    except FileNotFoundError:
        return False
    try:
        try:
            metadata = os.stat(candidate.name, dir_fd=parent_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(metadata.st_mode):
            raise DurablePathIntegrityError("durable deleted path is not a directory")
        os.rmdir(candidate.name, dir_fd=parent_descriptor)
        os.fsync(parent_descriptor)
        return True
    finally:
        os.close(parent_descriptor)


def regular_file_exists(path: Path, *, artifact_root: str | Path) -> bool:
    """不跟随任一目录或叶子符号链接地判断普通文件是否存在。"""

    candidate = require_safe_artifact_path(artifact_root, path, label="durable regular file")
    try:
        parent_descriptor = _open_existing_parent(candidate, artifact_root)
    except FileNotFoundError:
        return False
    try:
        try:
            metadata = os.stat(candidate.name, dir_fd=parent_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(metadata.st_mode):
            raise DurablePathIntegrityError("durable path is not a regular file")
        return True
    finally:
        os.close(parent_descriptor)


def real_directory_exists(path: Path, *, artifact_root: str | Path) -> bool:
    """不跟随符号链接地判断根内真实目录是否存在。"""

    candidate = require_safe_artifact_path(artifact_root, path, label="durable directory")
    boundary = Path(artifact_root).expanduser().absolute()
    if candidate == boundary:
        try:
            descriptor = _open_boundary_directory(boundary, create=False)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise DurablePathIntegrityError("durable directory is not safe") from exc
        os.close(descriptor)
        return True
    try:
        parent_descriptor = _open_existing_parent(candidate, artifact_root)
    except FileNotFoundError:
        return False
    try:
        try:
            descriptor = os.open(candidate.name, _DIRECTORY_FLAGS, dir_fd=parent_descriptor)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise DurablePathIntegrityError("durable directory is not safe") from exc
        os.close(descriptor)
        return True
    finally:
        os.close(parent_descriptor)


def list_real_directory(
    path: Path,
    *,
    artifact_root: str | Path,
    max_entries: int,
) -> tuple[DurableDirectoryEntry, ...]:
    """通过已验证目录描述符有界列出不含符号链接的直接条目。"""

    if max_entries <= 0:
        raise ValueError("max_entries must be a positive integer")
    candidate = require_safe_artifact_path(artifact_root, path, label="durable listed directory")
    boundary = Path(artifact_root).expanduser().absolute()
    parent_descriptor: int | None = None
    if candidate == boundary:
        try:
            descriptor = _open_boundary_directory(boundary, create=False)
        except FileNotFoundError:
            return ()
        except OSError as exc:
            raise DurablePathIntegrityError("durable listed directory is not safe") from exc
    else:
        try:
            parent_descriptor = _open_existing_parent(candidate, artifact_root)
        except FileNotFoundError:
            return ()
        try:
            descriptor = os.open(candidate.name, _DIRECTORY_FLAGS, dir_fd=parent_descriptor)
        except FileNotFoundError:
            os.close(parent_descriptor)
            return ()
        except OSError as exc:
            os.close(parent_descriptor)
            raise DurablePathIntegrityError("durable listed directory is not safe") from exc
    try:
        names = os.listdir(descriptor)
        if len(names) > max_entries:
            raise DurablePathIntegrityError("durable directory exceeds its enumeration bound")
        entries: list[DurableDirectoryEntry] = []
        for name in names:
            try:
                metadata = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
            except FileNotFoundError:
                raise DurablePathIntegrityError("durable directory changed during enumeration") from None
            if stat.S_ISLNK(metadata.st_mode):
                raise DurablePathIntegrityError("durable directory contains a symbolic link")
            entries.append(DurableDirectoryEntry(name=name, mode=metadata.st_mode))
        return tuple(sorted(entries, key=lambda entry: entry.name))
    finally:
        os.close(descriptor)
        if parent_descriptor is not None:
            os.close(parent_descriptor)


def read_regular_bytes(
    path: Path,
    *,
    artifact_root: str | Path,
    max_bytes: int,
) -> bytes:
    """有界读取一个普通文件，不跟随末级符号链接。"""

    maximum = int(max_bytes)
    if maximum <= 0:
        raise ValueError("max_bytes must be positive")
    candidate = require_safe_artifact_path(artifact_root, path, label="durable byte file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    parent_descriptor = _open_existing_parent(candidate, artifact_root)
    try:
        try:
            descriptor = os.open(candidate.name, flags, dir_fd=parent_descriptor)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise DurablePathIntegrityError("durable byte file cannot be opened safely") from exc
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode):
                raise DurablePathIntegrityError("durable byte path is not a regular file")
            if metadata.st_size > maximum:
                raise DurablePathIntegrityError("durable byte file exceeds its read bound")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(descriptor, min(1024 * 1024, maximum - total + 1))
                if not chunk:
                    return b"".join(chunks)
                total += len(chunk)
                if total > maximum:
                    raise DurablePathIntegrityError("durable byte file exceeds its read bound")
                chunks.append(chunk)
        finally:
            os.close(descriptor)
    finally:
        os.close(parent_descriptor)


__all__ = [
    "DurableDirectoryEntry",
    "ImmutableArtifactConflictError",
    "append_regular_bytes",
    "atomic_create_bytes",
    "atomic_replace_bytes",
    "atomic_temporary_destination",
    "durable_rmdir",
    "durable_unlink",
    "ensure_real_directory",
    "list_real_directory",
    "real_directory_exists",
    "read_regular_bytes",
    "regular_file_exists",
]
