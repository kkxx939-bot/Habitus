"""按日子命名的文件（``<日子><后缀>``）按天数清：换代的完成标记之外的那几样（每代报告、白天记到线的文件）与模型队列流水共用。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from habitus.infrastructure.store.filesystem import durable_unlink, list_real_directory

_MAX_FILES = 4_096


def prune_dated(directory: Path, artifact_root: Path, floor: date, *, suffix: str) -> int:
    """按日子命名的文件里比 ``floor`` 早的删掉，返回删了几份。"""

    removed = 0
    for entry in list_real_directory(directory, artifact_root=artifact_root, max_entries=_MAX_FILES):
        if not entry.is_file() or not entry.name.endswith(suffix):
            continue
        try:
            day = date.fromisoformat(entry.name.removesuffix(suffix))
        except ValueError:
            continue
        if day < floor and durable_unlink(directory / entry.name, artifact_root=artifact_root):
            removed += 1
    return removed


__all__ = ["prune_dated"]
