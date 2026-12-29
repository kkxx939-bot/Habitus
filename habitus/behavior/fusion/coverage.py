"""融合覆盖索引：哪些观测已经被判过——按日分目录，每条记录按自己的释放条件删。"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from habitus.behavior.fusion.errors import BehaviorFusionError
from habitus.behavior.fusion.receipt import BehaviorFusionReceipt
from habitus.infrastructure.store.filesystem import (
    DurableDirectoryEntry,
    DurablePathIntegrityError,
    ImmutableArtifactConflictError,
    atomic_create_bytes,
    durable_unlink,
    list_real_directory,
    read_regular_bytes,
)

COVERAGE_SCHEMA_VERSION = "behavior_fusion_coverage_v2"
_DAY_DIRECTORY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RECORD_FILE = re.compile(r"^(?P<receipt_id>[0-9a-f]{64})\.json$")
_MAX_RECORD_BYTES = 1_048_576
_MAX_ENTRIES = 100_000


@dataclass(frozen=True)
class _Record:
    observation_ids: frozenset[str]
    envelope_ids: frozenset[str]
    source_refs: tuple[str, ...]


class BehaviorCoverageIndex:
    """按日分区、按窗口过期的"已融合观测"索引。``settled(source_id)``：那份会话源的 Behavior 到终态了没有。"""

    def __init__(
        self,
        behavior_root: str | Path,
        *,
        window_days: int = 7,
        settled: Callable[[str], bool] | None = None,
    ) -> None:
        if window_days < 1:
            raise ValueError("coverage window_days must be a positive integer")
        self.root = Path(behavior_root).expanduser().resolve(strict=False)
        self.coverage_root = self.root / "fusion" / "coverage"
        self.window_days = window_days
        self.settled = settled
        self._cache: dict[Path, _Record] = {}

    def record(self, receipt: BehaviorFusionReceipt, *, sources: tuple[str, ...] = ()) -> None:
        """记下这份回执覆盖的全部观测（会话 lane 连同这一轮所属的会话源）；同身份同内容重复写入幂等。"""

        payload: dict[str, object] = {
            "schema_version": COVERAGE_SCHEMA_VERSION,
            "receipt_id": receipt.receipt_id,
            "judged_at": receipt.judged_at.astimezone(UTC).isoformat(timespec="microseconds"),
            "observation_ids": sorted(set(receipt.observation_ids)),
            "envelope_ids": sorted(set(receipt.source_refs)),
        }
        if sources:
            payload["source_refs"] = sorted(set(sources))
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        path = self._path(receipt.judged_at, receipt.receipt_id)
        try:
            atomic_create_bytes(path, encoded, artifact_root=self.root)
        except ImmutableArtifactConflictError as exc:
            existing = read_regular_bytes(path, artifact_root=self.root, max_bytes=_MAX_RECORD_BYTES)
            if existing != encoded:
                raise BehaviorFusionError(
                    f"coverage record for receipt {receipt.receipt_id} conflicts with an existing record"
                ) from exc

    def covered_observation_ids(self) -> frozenset[str]:
        """盘上全部覆盖记录所覆盖的观测身份。"""

        covered: set[str] = set()
        for record in self._records():
            covered.update(record.observation_ids)
        return frozenset(covered)

    def covered_envelope_ids(self) -> frozenset[str]:
        """盘上全部覆盖记录引用的交付（凭据信封）身份：这些位置上的单位写完过。与观测同一口径、不设窗口。"""

        covered: set[str] = set()
        for record in self._records():
            covered.update(record.envelope_ids)
        return frozenset(covered)

    def _records(self) -> list[_Record]:
        return [
            self._strict(day_path / entry.name)
            for day_path in self._day_directories(None)
            for entry in self._entries(day_path)
            if entry.is_file() and _RECORD_FILE.fullmatch(entry.name) is not None
        ]

    def expire(self, now: datetime, *, retain: frozenset[str] | set[str] = frozenset()) -> int:
        """删掉再也用不上的覆盖记录；返回删掉的记录数。"""

        start = self._window_start(now)
        removed = 0
        if not self.coverage_root.is_dir():
            return 0
        keep = set(retain)
        for day_path in self._day_directories(None):
            old = date.fromisoformat(day_path.name) < start
            for item in self._entries(day_path):
                if not (item.is_file() and _RECORD_FILE.fullmatch(item.name)):
                    continue
                path = day_path / item.name
                record = self._lenient(path)
                if record is not None and keep and record.observation_ids & keep:
                    continue
                if not self._released(record, old=old):
                    continue
                if durable_unlink(path, artifact_root=self.root):
                    removed += 1
                self._cache.pop(path, None)
            if old or not self._entries(day_path):
                try:
                    os.rmdir(day_path)
                except OSError:
                    # 目录里还有记录，或不属于本索引的东西（云同步副本之类）：留着，不影响正确性。
                    pass
        return removed

    def _released(self, record: _Record | None, *, old: bool) -> bool:
        if record is None or not record.source_refs:
            return old
        return self.settled is not None and all(self.settled(source) for source in record.source_refs)

    def _strict(self, path: Path) -> _Record:
        cached = self._cache.get(path)
        if cached is not None:
            return cached
        encoded = read_regular_bytes(path, artifact_root=self.root, max_bytes=_MAX_RECORD_BYTES)
        try:
            payload = json.loads(encoded.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BehaviorFusionError(f"coverage record is not decodable: {path.name}") from exc
        ids = payload.get("observation_ids")
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
            raise BehaviorFusionError(f"coverage record has invalid observation_ids: {path.name}")
        envelopes = payload.get("envelope_ids")
        if not isinstance(envelopes, list) or any(not isinstance(item, str) for item in envelopes):
            raise BehaviorFusionError(f"coverage record has invalid envelope_ids: {path.name}")
        sources = payload.get("source_refs", [])
        if not isinstance(sources, list) or any(not isinstance(item, str) for item in sources):
            raise BehaviorFusionError(f"coverage record has invalid source_refs: {path.name}")
        record = _Record(frozenset(ids), frozenset(envelopes), tuple(sources))
        self._cache[path] = record
        return record

    def _lenient(self, path: Path) -> _Record | None:
        try:
            return self._strict(path)
        except (BehaviorFusionError, OSError, DurablePathIntegrityError):
            return None

    def _window_start(self, now: datetime) -> date:
        if now.utcoffset() is None:
            raise TypeError("now must be a timezone-aware datetime")
        return (now.astimezone(UTC) - timedelta(days=self.window_days)).date()

    def _path(self, judged_at: datetime, receipt_id: str) -> Path:
        if _RECORD_FILE.fullmatch(f"{receipt_id}.json") is None:
            raise BehaviorFusionError("receipt_id must be lowercase SHA-256 text")
        day = judged_at.astimezone(UTC).date().isoformat()
        return self.coverage_root / day / f"{receipt_id}.json"

    def _day_directories(self, start: date | None) -> list[Path]:
        if not self.coverage_root.is_dir():
            return []
        days: list[Path] = []
        for entry in self._entries(self.coverage_root):
            if not (entry.is_dir() and _DAY_DIRECTORY.fullmatch(entry.name)):
                continue
            if start is not None and date.fromisoformat(entry.name) < start:
                continue
            days.append(self.coverage_root / entry.name)
        return sorted(days)

    def _entries(self, directory: Path) -> list[DurableDirectoryEntry]:
        try:
            return list(list_real_directory(directory, artifact_root=self.root, max_entries=_MAX_ENTRIES))
        except FileNotFoundError:
            return []
        except DurablePathIntegrityError as exc:
            raise BehaviorFusionError("coverage directory is invalid or exceeds its bound") from exc


__all__ = ["COVERAGE_SCHEMA_VERSION", "BehaviorCoverageIndex"]
