"""权重表的存储：``<这一支的根>/weights/<lane>/<截止日>.json``，一代一份（``document`` 的规范 JSON）。"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import ClassVar

from habitus.foundation.ids import canonical_path_identity
from habitus.scene.storage import SceneStore
from habitus.scene.weights.document import WeightDocumentError, decode_table, encode_table
from habitus.scene.weights.model import WeightTable

WEIGHTS_SEGMENT = "weights"
MAX_TABLE_BYTES = 16 * 1024 * 1024
_SUFFIX = ".json"


class WeightStoreError(ValueError):
    """权重表的路径逃逸、坏文件，或往回写。"""


class WeightStore(SceneStore):
    error_type: ClassVar[type[ValueError]] = WeightStoreError

    def __init__(self, scene_root: str | Path, *, lane: str, fallback_generations: int, **options: int) -> None:
        super().__init__(scene_root, **options)
        if fallback_generations < 0:
            raise WeightStoreError("fallback_generations cannot be negative")
        try:
            name = canonical_path_identity(lane, "weight table lane")
        except ValueError as exc:
            raise WeightStoreError(str(exc)) from exc
        if name != lane:
            raise WeightStoreError(f"lane {lane!r} is not a canonical directory name")
        self.lane = lane
        #: 最晚一代之外留几代（``lifecycle.fallback_generations``）。
        self.fallback_generations = fallback_generations
        self.directory = self._inside(Path(WEIGHTS_SEGMENT, lane))

    def path(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}{_SUFFIX}"

    def write(self, table: WeightTable, *, preserve_from: date | None = None) -> Path:
        if table.lane != self.lane:
            raise WeightStoreError(f"a weight table of lane {table.lane!r} cannot be written to lane {self.lane!r}")
        days = self.days()
        if days and table.through < days[-1]:
            raise WeightStoreError(
                f"weight table of lane {self.lane!r} through {table.through} comes before the stored {days[-1]}"
            )
        try:
            payload = encode_table(table).encode("utf-8")
        except WeightDocumentError as exc:
            raise WeightStoreError(f"weight table of lane {self.lane!r} through {table.through}: {exc}") from exc
        self._ensure_directory(self.directory)
        path = self.path(table.through)
        self._atomic_write(path, payload, maximum=MAX_TABLE_BYTES)
        kept = sorted({*days, table.through})
        for day in kept[: max(0, len(kept) - 1 - self.fallback_generations)]:
            if preserve_from is not None and day >= preserve_from:
                continue
            self._discard(self.path(day))
        return path

    def days(self) -> tuple[date, ...]:
        """盘上有哪几代（按日子排）。目录里不是 ``<日子>.json`` 的文件报错。"""

        records, _noise = self._content_files(self.directory)
        found: list[date] = []
        for entry in records:
            day = _day_of(entry.name)
            if day is None:
                raise WeightStoreError(f"unexpected entry {entry.name!r} in the weight tables of lane {self.lane!r}")
            found.append(day)
        return tuple(sorted(found))

    def read(self, day: date) -> WeightTable:
        payload = self._read_bytes(self.path(day), MAX_TABLE_BYTES)
        if payload is None:
            raise WeightStoreError(f"weight table of lane {self.lane!r} through {day} does not exist")
        try:
            return decode_table(payload.decode("utf-8"), lane=self.lane, through=day)
        except (UnicodeDecodeError, WeightDocumentError) as exc:
            raise WeightStoreError(f"weight table of lane {self.lane!r} through {day} is corrupt: {exc}") from exc

    def latest(self, *, before: date | None = None) -> WeightTable | None:
        """盘上最晚一张读得出的表（给了 ``before`` 就只看截止日早于它的）；最晚的坏了往前退一代，一张都读不出是 None。"""

        for day in reversed(self.days()):
            if before is not None and day >= before:
                continue
            try:
                return self.read(day)
            except WeightStoreError:
                continue
        return None


def _day_of(name: str) -> date | None:
    if not name.endswith(_SUFFIX):
        return None
    try:
        day = date.fromisoformat(name[: -len(_SUFFIX)])
    except ValueError:
        return None
    return day if name == f"{day.isoformat()}{_SUFFIX}" else None


__all__ = ["MAX_TABLE_BYTES", "WEIGHTS_SEGMENT", "WeightStore", "WeightStoreError"]
