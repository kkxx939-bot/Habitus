"""提醒表记录的存储：``<这一支的根>/gate/<lane>/<日子>.json``，一天一份（``gate_document`` 的规范 JSON）。"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import ClassVar

from habitus.foundation.ids import canonical_path_identity
from habitus.scene.storage import SceneStore
from habitus.scene.weights.gate_day import GateDay, GateReplayState
from habitus.scene.weights.gate_document import (
    GateDocumentError,
    decode_day,
    decode_replay,
    encode_day,
    encode_replay,
)

GATE_SEGMENT = "gate"
MAX_RECORD_BYTES = 16 * 1024 * 1024
_SUFFIX = ".json"
_REPLAY_NAME = ".replay.json"
_REPLAY_DAY_PREFIX = ".replay."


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

    def replay_path(self) -> Path:
        return self.directory / _REPLAY_NAME

    def replay_day_path(self, from_day: date) -> Path:
        return self.directory / f"{_REPLAY_DAY_PREFIX}{from_day.isoformat()}{_SUFFIX}"

    def _replay_day_files(self) -> tuple[Path, ...]:
        if not self.directory.is_dir():
            return ()
        found: list[tuple[date, Path]] = []
        for entry in self._children(self.directory):
            name = entry.name
            if not (name.startswith(_REPLAY_DAY_PREFIX) and name.endswith(_SUFFIX)) or name == _REPLAY_NAME:
                continue
            middle = name[len(_REPLAY_DAY_PREFIX) : -len(_SUFFIX)]
            try:
                day = date.fromisoformat(middle)
            except ValueError:
                continue
            if middle == day.isoformat():
                found.append((day, self.directory / name))
        found.sort(key=lambda item: item[0])
        return tuple(path for _day, path in found)

    def _read_replay_file(self, path: Path) -> GateReplayState | None:
        payload = self._read_bytes(path, MAX_RECORD_BYTES)
        if payload is None:
            return None
        try:
            return decode_replay(payload.decode("utf-8"), lane=self.lane)
        except (UnicodeDecodeError, GateDocumentError) as exc:
            raise GateStoreError(f"gate replay checkpoint of lane {self.lane!r} is corrupt: {exc}") from exc

    def _encode_replay_bytes(self, state: GateReplayState) -> bytes:
        if state.lane != self.lane:
            raise GateStoreError(
                f"a gate replay checkpoint of lane {state.lane!r} cannot be written to lane {self.lane!r}"
            )
        try:
            return encode_replay(state).encode("utf-8")
        except GateDocumentError as exc:
            raise GateStoreError(f"gate replay checkpoint of lane {self.lane!r}: {exc}") from exc

    def read_replay_states(self) -> tuple[tuple[GateReplayState, ...], bool, bool]:
        """扫描主检查点与全部按日旁路检查点，返回 ``(按 from_day 升序的全部可读检查点, 是否有字节损坏, 是否有读盘 EIO)``。"""

        readable: list[GateReplayState] = []
        has_corrupt = False
        has_io_error = False
        for path in (self.replay_path(), *self._replay_day_files()):
            try:
                state = self._read_replay_file(path)
            except GateStoreError:
                has_corrupt = True
                continue
            except OSError:
                has_io_error = True
                continue
            if state is not None:
                readable.append(state)
        readable.sort(key=lambda item: item.from_day)
        return tuple(readable), has_corrupt, has_io_error

    def read_replay_details(self) -> tuple[GateReplayState | None, bool, bool]:
        """扫描主检查点与全部按日旁路检查点，返回 ``(最早可读检查点, 是否有字节损坏, 是否有读盘 EIO)``，单个文件损坏/EIO 绝不遮蔽其他完好断点。"""

        readable, has_corrupt, has_io_error = self.read_replay_states()
        return (readable[0] if readable else None), has_corrupt, has_io_error

    def read_replay(self) -> GateReplayState | None:
        readable: list[GateReplayState] = []
        first_corrupt: GateStoreError | None = None
        first_io_error: OSError | None = None
        for path in (self.replay_path(), *self._replay_day_files()):
            try:
                state = self._read_replay_file(path)
            except GateStoreError as exc:
                if first_corrupt is None:
                    first_corrupt = exc
                continue
            except OSError as exc:
                if first_io_error is None:
                    first_io_error = exc
                continue
            if state is not None:
                readable.append(state)
        if readable:
            return min(readable, key=lambda item: item.from_day)
        if first_corrupt is not None:
            raise first_corrupt
        if first_io_error is not None:
            raise first_io_error
        return None

    def write_replay(self, state: GateReplayState, *, not_after: date | None = None) -> Path:
        payload = self._encode_replay_bytes(state)
        self._ensure_directory(self.directory)
        path = self.replay_path()
        self._atomic_write(path, payload, maximum=MAX_RECORD_BYTES)
        for day_path in self._replay_day_files():
            try:
                existing = self._read_replay_file(day_path)
            except (GateStoreError, OSError):
                continue
            if (
                existing is not None
                and existing.from_day >= state.from_day
                and (not_after is None or existing.from_day <= not_after)
            ):
                self._discard(day_path)
        return path

    def add_replay_checkpoint(self, state: GateReplayState) -> Path:
        """向按日独立旁路文件写入检查点（永不覆写主检查点或其他日期的旁路检查点）。"""

        payload = self._encode_replay_bytes(state)
        self._ensure_directory(self.directory)
        path = self.replay_day_path(state.from_day)
        self._atomic_write(path, payload, maximum=MAX_RECORD_BYTES)
        return path

    def update_replay_checkpoint(self, state: GateReplayState) -> Path:
        """原地更新对应 ``state.from_day`` 的检查点文件，不触碰其他日期的主/旁路检查点。"""

        payload = self._encode_replay_bytes(state)
        self._ensure_directory(self.directory)
        primary = self.replay_path()
        try:
            existing = self._read_replay_file(primary)
        except (GateStoreError, OSError):
            existing = None
        if existing is not None and existing.from_day == state.from_day:
            self._atomic_write(primary, payload, maximum=MAX_RECORD_BYTES)
            day_path = self.replay_day_path(state.from_day)
            if day_path.exists():
                self._discard(day_path)
            return primary
        day_path = self.replay_day_path(state.from_day)
        self._atomic_write(day_path, payload, maximum=MAX_RECORD_BYTES)
        return day_path

    def clear_readable_replays(self, *, not_before: date | None = None, not_after: date | None = None) -> None:
        """仅清理能正常解码且落入 ``[not_before, not_after]`` 的检查点文件，保留损坏、EIO 或未回放的更早/更晚检查点。"""

        for path in (self.replay_path(), *self._replay_day_files()):
            try:
                state = self._read_replay_file(path)
            except (GateStoreError, OSError):
                continue
            if state is None:
                continue
            if not_before is not None and state.from_day < not_before:
                continue
            if not_after is not None and state.from_day > not_after:
                continue
            self._discard(path)

    def clear_replay(self) -> None:
        self._discard(self.replay_path())
        for path in self._replay_day_files():
            self._discard(path)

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
