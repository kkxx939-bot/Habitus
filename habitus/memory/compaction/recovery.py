"""保存当前压缩代唯一有效的 L2 详细内容基线。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from habitus.foundation.integrity import canonical_json, text_digest
from habitus.foundation.timestamps import format_utc_z, parse_utc_z, require_aware_utc
from habitus.foundation.validation import is_int
from habitus.infrastructure.store.filesystem import (
    atomic_replace_bytes,
    durable_unlink,
    ensure_owner_directory,
    read_regular_bytes,
    restrict_directory_to_owner,
)
from habitus.memory.document import MemoryDocument, MemoryDocumentCodec
from habitus.memory.snapshot import MemorySnapshot
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI, decode_memory_uri


class MemoryRecoveryError(RuntimeError):
    """活动恢复基线无法被完整验证或安全保存。"""


@dataclass(frozen=True)
class MemoryRecoveryRecord:
    uri: MemoryURI
    source_revision: int
    source_created_at: datetime
    source_digest: str
    encoded_document: str
    saved_at: datetime
    compacted_revision: int | None = None
    compacted_digest: str | None = None

    def __post_init__(self) -> None:
        parsed = MemoryURI.parse(self.uri)
        parsed.to_address()
        object.__setattr__(self, "uri", parsed)
        if self.source_revision <= 0:
            raise ValueError("memory recovery source_revision must be positive")
        object.__setattr__(self, "source_created_at", _timestamp(self.source_created_at))
        object.__setattr__(self, "saved_at", _timestamp(self.saved_at))
        if not _sha256(self.source_digest):
            raise ValueError("memory recovery source_digest must be SHA-256")
        if not self.encoded_document:
            raise ValueError("memory recovery encoded_document must be non-empty")
        if text_digest(self.encoded_document) != self.source_digest:
            raise ValueError("memory recovery document digest does not match")
        if (self.compacted_revision is None) != (self.compacted_digest is None):
            raise ValueError("memory recovery compacted revision and digest must appear together")
        if self.compacted_revision is not None:
            if self.compacted_revision <= self.source_revision:
                raise ValueError("memory recovery compacted_revision must advance source_revision")
            if not _sha256(self.compacted_digest):
                raise ValueError("memory recovery compacted_digest must be SHA-256")

    @property
    def active(self) -> bool:
        return self.compacted_revision is not None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "memory_recovery_active_v2",
            "uri": str(self.uri),
            "source_revision": self.source_revision,
            "source_created_at": _format_timestamp(self.source_created_at),
            "source_digest": self.source_digest,
            "encoded_document": self.encoded_document,
            "saved_at": _format_timestamp(self.saved_at),
            "compacted_revision": self.compacted_revision,
            "compacted_digest": self.compacted_digest,
        }

    @classmethod
    def from_dict(cls, value: object) -> MemoryRecoveryRecord:
        expected = {
            "schema",
            "uri",
            "source_revision",
            "source_created_at",
            "source_digest",
            "encoded_document",
            "saved_at",
            "compacted_revision",
            "compacted_digest",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise ValueError("memory recovery record fields are invalid")
        if value["schema"] != "memory_recovery_active_v2":
            raise ValueError("memory recovery record schema is unsupported")
        source_revision, source_digest, encoded = (
            value["source_revision"],
            value["source_digest"],
            value["encoded_document"],
        )
        compacted_revision, compacted_digest = value["compacted_revision"], value["compacted_digest"]
        if not is_int(source_revision):
            raise ValueError("memory recovery source_revision must be positive")
        if not isinstance(source_digest, str):
            raise ValueError("memory recovery source_digest must be SHA-256")
        if not isinstance(encoded, str):
            raise ValueError("memory recovery encoded_document must be non-empty")
        if compacted_revision is not None and not is_int(compacted_revision):
            raise ValueError("memory recovery compacted_revision must advance source_revision")
        if compacted_digest is not None and not isinstance(compacted_digest, str):
            raise ValueError("memory recovery compacted_digest must be SHA-256")
        return cls(
            uri=decode_memory_uri(value["uri"]),
            source_revision=source_revision,
            source_created_at=_parse_timestamp(value["source_created_at"]),
            source_digest=source_digest,
            encoded_document=encoded,
            saved_at=_parse_timestamp(value["saved_at"]),
            compacted_revision=compacted_revision,
            compacted_digest=compacted_digest,
        )


class MemoryRecoveryStore:
    """每个 URI 只保留当前压缩代的一份详细内容基线。"""

    def __init__(
        self,
        tree: MemoryTree,
        workflow_root: str | Path,
        *,
        max_records_per_memory: int = 1,
        max_file_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        if max_records_per_memory != 1:
            raise ValueError("memory recovery keeps exactly one active baseline per memory")
        if max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be a positive integer")
        self.tree = tree
        self.root = tree.require_outside(Path(workflow_root) / "lifecycle" / "l2_recovery")
        self.codec: MemoryDocumentCodec = tree.document_codec
        self.max_records_per_memory = 1
        self.max_file_bytes = max_file_bytes

    def initialize(self) -> None:
        ensure_owner_directory(self.root)

    def save(self, document: MemoryDocument, *, saved_at: datetime) -> MemoryRecoveryRecord:
        """保存待压缩详细基线；相同内容重放不受 saved_at 差异影响。

        活动基线只在它绑定的压缩 L2 仍是当前版本时受保护；L2 已被更高 revision 取代时，
        该基线已不能恢复（`for_compacted` 与 `restore` 都拒绝），由新一代基线覆盖。
        """

        timestamp = _timestamp(saved_at)
        encoded = self.codec.encode(document)
        record = MemoryRecoveryRecord(
            uri=MemoryURI.from_address(document.address),
            source_revision=document.metadata.revision,
            source_created_at=document.metadata.created_at,
            source_digest=text_digest(encoded),
            encoded_document=encoded,
            saved_at=timestamp,
        )
        current = self.latest(record.uri, created_at=record.source_created_at)
        if current is not None:
            same_source = (
                current.source_revision == record.source_revision
                and current.source_digest == record.source_digest
                and current.encoded_document == record.encoded_document
            )
            if same_source:
                return current
            if (
                current.active
                and current.compacted_revision is not None
                and record.source_revision <= current.compacted_revision
            ):
                raise MemoryRecoveryError("active recovery baseline cannot be overwritten")
        self._write(record)
        verified = self._read(record.uri)
        if (
            verified.source_revision != record.source_revision
            or verified.source_digest != record.source_digest
            or verified.encoded_document != record.encoded_document
        ):
            raise MemoryRecoveryError("memory recovery baseline failed read-back verification")
        return verified

    def activate(
        self,
        record: MemoryRecoveryRecord,
        compacted: MemorySnapshot,
    ) -> MemoryRecoveryRecord:
        """把详细基线精确绑定到提交后的压缩 L2 指纹。"""

        if not compacted.exists or compacted.value is None:
            raise ValueError("compacted snapshot must exist")
        if compacted.identity != str(record.uri):
            raise ValueError("compacted snapshot identity does not match recovery baseline")
        if compacted.revision is None or compacted.source_digest is None:
            raise ValueError("compacted snapshot lacks a fingerprint")
        current = self._read(record.uri)
        if current.source_revision != record.source_revision or current.source_digest != record.source_digest:
            raise MemoryRecoveryError("recovery baseline changed before activation")
        active = replace(
            current,
            compacted_revision=compacted.revision,
            compacted_digest=compacted.source_digest,
        )
        self._write(active)
        verified = self._read(record.uri)
        if verified != active:
            raise MemoryRecoveryError("active recovery baseline failed read-back verification")
        return verified

    def rebind_compacted(
        self,
        uri: MemoryURI | str,
        *,
        from_revision: int,
        from_digest: str,
        to_snapshot: MemorySnapshot,
    ) -> MemoryRecoveryRecord | None:
        """只改关联推进压缩版 L2 版本时，把活动恢复基线重绑到新指纹；条件不满足什么都不做返回 ``None``。"""

        parsed = MemoryURI.parse(uri)
        parsed.to_address()
        if (
            not to_snapshot.exists
            or to_snapshot.value is None
            or to_snapshot.identity != str(parsed)
            or to_snapshot.revision is None
            or to_snapshot.source_digest is None
        ):
            return None
        record = self.latest(parsed, created_at=to_snapshot.value.metadata.created_at)
        if (
            record is None
            or not record.active
            or record.compacted_revision != from_revision
            or record.compacted_digest != from_digest
            or to_snapshot.revision <= record.source_revision
            or to_snapshot.revision < from_revision
        ):
            return None
        if record.compacted_revision == to_snapshot.revision and record.compacted_digest == to_snapshot.source_digest:
            return record
        rebound = replace(
            record,
            compacted_revision=to_snapshot.revision,
            compacted_digest=to_snapshot.source_digest,
        )
        self._write(rebound)
        verified = self._read(parsed)
        if verified != rebound:
            raise MemoryRecoveryError("rebound recovery baseline failed read-back verification")
        return verified

    def for_compacted(self, snapshot: MemorySnapshot) -> MemoryRecoveryRecord | None:
        if not snapshot.exists or snapshot.value is None:
            return None
        record = self.latest(
            MemoryURI.parse(snapshot.identity),
            created_at=snapshot.value.metadata.created_at,
        )
        if record is None or not record.active:
            return None
        if record.compacted_revision != snapshot.revision or record.compacted_digest != snapshot.source_digest:
            return None
        return record

    def latest(self, uri: MemoryURI | str, *, created_at: datetime) -> MemoryRecoveryRecord | None:
        parsed = MemoryURI.parse(uri)
        parsed.to_address()
        try:
            record = self._read(parsed)
        except MemoryRecoveryError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                return None
            raise
        return record if record.source_created_at == _timestamp(created_at) else None

    def restore(
        self,
        uri: MemoryURI | str,
        *,
        created_at: datetime,
        compacted_snapshot: MemorySnapshot | None = None,
    ) -> MemoryDocument:
        record = self.latest(uri, created_at=created_at)
        if record is None:
            raise MemoryRecoveryError("memory recovery record does not exist")
        if compacted_snapshot is not None and self.for_compacted(compacted_snapshot) != record:
            raise MemoryRecoveryError("memory recovery baseline is stale for compacted L2")
        try:
            document = self.codec.decode(
                record.encoded_document,
                expected_address=record.uri.to_address(),
            )
        except Exception as exc:
            raise MemoryRecoveryError("memory recovery document failed codec validation") from exc
        if (
            document.metadata.revision != record.source_revision
            or document.metadata.created_at != record.source_created_at
        ):
            raise MemoryRecoveryError("memory recovery document metadata does not match its manifest")
        return document

    def delete(self, uri: MemoryURI | str) -> int:
        parsed = MemoryURI.parse(uri)
        parsed.to_address()
        path = self._path(parsed)
        deleted = int(durable_unlink(path, artifact_root=self.root))
        directory = path.parent
        try:
            directory.rmdir()
            directory.parent.rmdir()
        except FileNotFoundError:
            # 分片目录已经不存在，即视为已经清理。
            pass
        except OSError:
            # 同一分片仍可包含其他 URI 的活动基线。
            pass
        return deleted

    def _read(self, uri: MemoryURI) -> MemoryRecoveryRecord:
        path = self._path(uri)
        try:
            encoded = read_regular_bytes(
                path,
                artifact_root=self.root,
                max_bytes=self.max_file_bytes,
            )
            record = MemoryRecoveryRecord.from_dict(json.loads(encoded))
        except Exception as exc:
            raise MemoryRecoveryError("failed to read a valid memory recovery baseline") from exc
        if record.uri != uri or encoded != self._encode(record):
            raise MemoryRecoveryError("memory recovery baseline failed canonical validation")
        return record

    def _write(self, record: MemoryRecoveryRecord) -> None:
        encoded = self._encode(record)
        if len(encoded) > self.max_file_bytes:
            raise MemoryRecoveryError("memory recovery baseline exceeds its file bound")
        path = self._path(record.uri)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        for directory in (self.root, path.parent.parent, path.parent):
            restrict_directory_to_owner(directory)
        atomic_replace_bytes(path, encoded, artifact_root=self.root)

    def _path(self, uri: MemoryURI) -> Path:
        identity = hashlib.sha256(str(uri).encode("utf-8")).hexdigest()
        return self.root / identity[:2] / identity / "active.json"

    @staticmethod
    def _encode(record: MemoryRecoveryRecord) -> bytes:
        return (canonical_json(record.to_dict()) + "\n").encode("utf-8")


def _timestamp(value: datetime) -> datetime:
    return require_aware_utc(value, "memory recovery timestamp must include a timezone")


def _format_timestamp(value: datetime) -> str:
    return format_utc_z(_timestamp(value))


def _parse_timestamp(value: object) -> datetime:
    return parse_utc_z(
        value, invalid="memory recovery timestamp is invalid", naive="memory recovery timestamp must include a timezone"
    )


def _sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and value == value.lower()
        and all(character in "0123456789abcdef" for character in value)
    )


__all__ = ["MemoryRecoveryError", "MemoryRecoveryRecord", "MemoryRecoveryStore"]
