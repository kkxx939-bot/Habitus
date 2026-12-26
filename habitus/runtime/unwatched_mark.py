"""会话一支「确知在看到哪一刻」的记号文件（裁定 121）：纯磁盘读写与格式校验。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from habitus.foundation.decoding import text_field
from habitus.infrastructure.store.filesystem import (
    DurablePathIntegrityError,
    atomic_replace_bytes,
    ensure_real_directory,
    read_regular_bytes,
)

#: 会话一支「确知在看到哪一刻」的记号文件（在这一支树外的根下，和这一支别的存储同一个根）。
MARK_FILENAME = "unwatched_mark.json"
_MARK_MAX_BYTES = 4 * 1024
_MARK_FIELD = "watched_until"


class UnwatchedMarkError(ValueError):
    """记号文件读不出来：截断、不是 JSON、缺栏、多栏、时刻不带时区。"""


class UnwatchedMark:
    """记号文件 ``<这一支的根>/unwatched_mark.json``：只有一栏 ``watched_until``（确知在看到哪一刻），原子替换。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve(strict=False)
        self.path = self.root / MARK_FILENAME

    def read(self) -> datetime | None:
        """盘上的时刻；还没有文件是 None，读不出来抛 ``UnwatchedMarkError``。"""

        try:
            raw = read_regular_bytes(self.path, artifact_root=self.root, max_bytes=_MARK_MAX_BYTES)
        except FileNotFoundError:
            return None
        except (OSError, DurablePathIntegrityError) as exc:
            raise UnwatchedMarkError(f"{self.path} is unreadable: {type(exc).__name__}") from exc
        try:
            data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
            text = text_field(data[_MARK_FIELD], f"{_MARK_FIELD} must be a timestamp")
            if set(data) != {_MARK_FIELD}:
                raise ValueError(f"only {_MARK_FIELD} is expected")
            value = datetime.fromisoformat(text)
        except (UnicodeDecodeError, ValueError, TypeError, KeyError) as exc:
            raise UnwatchedMarkError(f"{self.path} is corrupt: {exc}") from exc
        if value.utcoffset() is None:
            raise UnwatchedMarkError(f"{self.path} holds a time without an offset")
        return value

    def write(self, moment: datetime) -> None:
        payload = json.dumps({_MARK_FIELD: moment.isoformat()}).encode("utf-8")
        ensure_real_directory(self.root, artifact_root=self.root)
        atomic_replace_bytes(self.path, payload, artifact_root=self.root)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    found: dict[str, object] = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"the key {key!r} is repeated")
        found[key] = value
    return found


__all__ = ["MARK_FILENAME", "UnwatchedMark", "UnwatchedMarkError"]
