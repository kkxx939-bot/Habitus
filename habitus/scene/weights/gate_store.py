"""提醒表记录的存储（裁定 128）：``<这一支的根>/gate/<lane>/<日子>.json``，一天一份（``gate_document`` 的规范 JSON）。

- 同一天重算整份盖掉；原子写，写完读回来逐字节比（``SceneStore``）。
- 读：坏了报这一层自己的错，消息里点出哪条 lane、哪一天；取"最晚一份"（或"日子早于某天的最晚一份"）时坏的跳过、往前退。
- 按天数清：早于"最晚一天 − 留的天数"的删掉，但盘上最晚一份读得出的不删（下一晚接着它算）。
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import ClassVar

from habitus.foundation.ids import canonical_path_identity
from habitus.scene.storage import SceneStore
from habitus.scene.weights.gate_day import GateDay
from habitus.scene.weights.gate_document import GateDocumentError, decode_day, encode_day

GATE_SEGMENT = "gate"
MAX_RECORD_BYTES = 16 * 1024 * 1024
_SUFFIX = ".json"


class GateStoreError(ValueError):
    """提醒表记录的路径逃逸或坏文件。"""


class GateStore(SceneStore):
    error_type: ClassVar[type[ValueError]] = GateStoreError

    def __init__(self, scene_root: str | Path, *, lane: str, **options: int) -> None:
        super().__init__(scene_root, **options)
        try:
            name = canonical_path_identity(lane, "gate record lane")
        except ValueError as exc:
            raise GateStoreError(str(exc)) from exc
        if name != lane:
            raise GateStoreError(f"lane {lane!r} is not a canonical directory name")
        self.lane = lane
        self.directory = self._inside(Path(GATE_SEGMENT, lane))

    def path(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}{_SUFFIX}"

    def write(self, record: GateDay) -> Path:
        if record.lane != self.lane:
            raise GateStoreError(f"a gate record of lane {record.lane!r} cannot be written to lane {self.lane!r}")
        try:
            payload = encode_day(record).encode("utf-8")
        except GateDocumentError as exc:
            raise GateStoreError(f"gate record of lane {self.lane!r} on {record.day}: {exc}") from exc
        self._ensure_directory(self.directory)
        path = self.path(record.day)
        self._atomic_write(path, payload, maximum=MAX_RECORD_BYTES)
        return path

    def days(self) -> tuple[date, ...]:
        """盘上有哪几天（按日子排）。目录里不是 ``<日子>.json`` 的文件报错。"""

        records, _noise = self._content_files(self.directory)
        found: list[date] = []
        for entry in records:
            day = _day_of(entry.name)
            if day is None:
                raise GateStoreError(f"unexpected entry {entry.name!r} in the gate records of lane {self.lane!r}")
            found.append(day)
        return tuple(sorted(found))

    def read(self, day: date) -> GateDay:
        payload = self._read_bytes(self.path(day), MAX_RECORD_BYTES)
        if payload is None:
            raise GateStoreError(f"gate record of lane {self.lane!r} on {day} does not exist")
        try:
            return decode_day(payload.decode("utf-8"), lane=self.lane, day=day)
        except (UnicodeDecodeError, GateDocumentError) as exc:
            raise GateStoreError(f"gate record of lane {self.lane!r} on {day} is corrupt: {exc}") from exc

    def latest(self, before: date | None = None) -> GateDay | None:
        """盘上最晚一份读得出的记录；给了 ``before`` 就只看日子早于它的。坏的跳过、往前退，一份都读不出是 ``None``。"""

        for day in reversed(self.days()):
            if before is not None and day >= before:
                continue
            try:
                return self.read(day)
            except GateStoreError:
                continue
        return None

    def prune(self, newest: date, kept_days: int) -> int:
        """删掉早于 ``newest − kept_days`` 的记录，盘上最晚一份读得出的除外；返回删了几份。"""

        floor = newest - timedelta(days=kept_days)
        latest = self.latest()
        keep = None if latest is None else latest.day
        stale = [day for day in self.days() if day < floor and day != keep]
        for day in stale:
            self._discard(self.path(day))
        return len(stale)


def _day_of(name: str) -> date | None:
    if not name.endswith(_SUFFIX):
        return None
    try:
        day = date.fromisoformat(name[: -len(_SUFFIX)])
    except ValueError:
        return None
    return day if name == f"{day.isoformat()}{_SUFFIX}" else None


__all__ = ["GATE_SEGMENT", "MAX_RECORD_BYTES", "GateStore", "GateStoreError"]
