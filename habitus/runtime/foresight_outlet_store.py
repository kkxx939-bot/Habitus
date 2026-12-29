"""提醒出口的传输状态落盘：此刻可取的请求清单与取走记录。"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from habitus.config.foresight import ForesightStoreConfig
from habitus.foresight.errors import ForesightError
from habitus.runtime.foresight_files import JsonFiles

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class OutletStore:
    def __init__(self, root: str | Path, *, limits: ForesightStoreConfig | None = None) -> None:
        limits = limits if limits is not None else ForesightStoreConfig()
        self._files = JsonFiles(
            root,
            label="outlet",
            max_bytes=limits.record_max_bytes,
            max_entries=limits.outlet_max_entries,
            max_unreadable=limits.unreadable_max_paths,
        )
        self.root = self._files.root
        self._open = self.root / "open.json"
        self._claims = self.root / "claims"
        self._sequences = self.root / "sequences.json"

    def read_open(self) -> tuple[dict[str, Any], ...]:
        raw = self._load(self._open)
        rows = raw.get("rows") if raw is not None else None
        if not isinstance(rows, list):
            return ()
        return tuple(row for row in rows if isinstance(row, dict))

    def write_open(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self._write(self._open, {"record": "open", "rows": [dict(row) for row in rows]})

    def read_sequences(self) -> dict[str, int]:
        raw = self._load(self._sequences)
        counters = raw.get("counters") if raw is not None else None
        if not isinstance(counters, dict):
            return {}
        return {str(key): value for key, value in counters.items() if type(value) is int and value > 0}

    def write_sequences(self, counters: Mapping[str, int]) -> None:
        self._write(self._sequences, {"record": "sequences", "counters": dict(sorted(counters.items()))})

    def write_claim(self, request_id: str, payload: Mapping[str, Any]) -> None:
        self._write(self._claims / f"{_safe(request_id, 'request_id')}.json", dict(payload))

    def remove_claim(self, request_id: str) -> bool:
        return self._remove(self._claims / f"{_safe(request_id, 'request_id')}.json")

    def claims(self) -> dict[str, dict[str, Any]]:
        return self._all(self._claims)

    def broken_claims(self) -> tuple[str, ...]:
        """读不出来的取走记录（请求身份）：不知道它的最晚时限，出口清扫时删掉（计入观测）。"""

        return self._broken(self._claims)

    def take_unreadable(self) -> tuple[str, ...]:
        """上次 ``take`` 以来跳过的坏文件（路径），取走即清。"""

        return self._files.take_unreadable()

    def _all(self, directory: Path) -> dict[str, dict[str, Any]]:
        return dict(self._files.decoded(directory, _as_is))

    def _broken(self, directory: Path) -> tuple[str, ...]:
        return tuple(
            name.removesuffix(".json")
            for name in self._files.names(directory)
            if not self._files.readable(directory / name, _as_is)
        )

    def _load(self, path: Path) -> dict[str, Any] | None:
        return self._files.read(path, _as_is)

    def _write(self, path: Path, payload: dict[str, Any]) -> None:
        self._files.replace(path, payload)

    def _remove(self, path: Path) -> bool:
        return self._files.remove(path)


def _as_is(raw: dict[str, Any]) -> dict[str, Any]:
    return raw


def _safe(value: object, label: str) -> str:
    if not isinstance(value, str) or _SAFE_NAME.fullmatch(value) is None:
        raise ForesightError(f"{label} is not a safe file name: {value!r}")
    return value


__all__ = ["OutletStore"]
