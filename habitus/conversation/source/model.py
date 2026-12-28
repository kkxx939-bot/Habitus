"""Adapter 输出之后、任何 Consumer 处理之前的不可变来源事实。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from habitus.foundation.ids import canonical_path_identity
from habitus.foundation.integrity import canonical_digest, canonical_json, canonicalize, is_sha256_hex
from habitus.foundation.timestamps import TimestampError, TimestampZoneError, utc_timestamp
from habitus.foundation.workspace import BatchWorkspaceRecord, decode_batch_workspace_record
from habitus.pre.conversation import ConversationBatch

SOURCE_SCHEMA_VERSION = "conversation_source_envelope_v2"
_IDENTITY_SCHEMA = "conversation_source_identity_v1"


class ConversationSourceError(ValueError):
    """Conversation Source 身份、内容或耐久文件不满足契约。"""


class ConversationSourceConflictError(ConversationSourceError):
    """同一 source_id / delivery_id 携带了不同载荷或工作区归属。"""


def conversation_identity(conversation_id: str) -> str:
    """会话号的归一身份，与会话目录同一口径（NFC + casefold）：凡是拿会话号算键、摘要、锁、去重的都用它，
    原文 ``conversation_id`` 只保存与回显。不能当路径段的会话号在这里就拒。"""

    try:
        return canonical_path_identity(conversation_id, "conversation_id")
    except ValueError as exc:
        raise ConversationSourceError(str(exc)) from exc


class ConversationSourceCapacityError(ConversationSourceError):
    """生命周期账到了容量上限，这份源不收：先放掉旧的再来（写入时就拒，枚举那一侧才永远不会超限卡死）。"""


def require_sha256(value: object, label: str) -> str:
    if not is_sha256_hex(value):
        raise ConversationSourceError(f"{label} must be lowercase SHA-256 text")
    return value


def require_record(
    value: object,
    *,
    expected: set[str],
    label: str,
    schema_version: str | None = None,
) -> Mapping[str, Any]:
    """解码耐久记录前的统一守卫：必须是对象、键集合完全相等、Schema 版本吻合。

    键集合用相等而不是包含关系判断，未知字段和缺失字段一律拒绝；这一条是
    所有 Source、Outcome 与 Consumer Output 记录共享的严格解码前提，集中在
    这里可以避免每个 ``from_dict`` 各写一份而逐渐漂移。
    """

    if not isinstance(value, Mapping) or set(value) != expected:
        raise ConversationSourceError(f"{label} schema is invalid")
    if schema_version is not None and value.get("schema_version") != schema_version:
        raise ConversationSourceError(f"{label} schema version is invalid")
    return value


def encode_durable_record(record: Mapping[str, Any], *, max_bytes: int, label: str) -> bytes:
    """把一条记录编码成带换行的规范 UTF-8 JSON，并执行统一的文件上限检查。

    读路径会用同一函数重新编码并与磁盘内容逐字节比对，规范编码因此必须只有
    这一个实现；容量上限由各 Store 从 Config 传入，不在此处设默认值。
    """

    encoded = (canonical_json(record) + "\n").encode("utf-8")
    if len(encoded) > max_bytes:
        raise ConversationSourceError(f"{label} exceeds its configured file bound")
    return encoded


def source_timestamp(value: object, label: str) -> datetime:
    """把磁盘读回或调用方给的时间解码成 UTC ``datetime``；类型不对在这里就拒。"""

    if not isinstance(value, datetime | str):
        raise ConversationSourceError(f"{label} must be a datetime")
    try:
        return utc_timestamp(value)
    except TimestampZoneError as exc:
        raise ConversationSourceError(f"{label} must be timezone-aware") from exc
    except TimestampError as exc:
        raise ConversationSourceError(f"{label} must be ISO-8601") from exc


def _protocol(value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ConversationSourceError("protocol must be non-empty normalized text")
    if any(ord(character) < 32 for character in value):
        raise ConversationSourceError("protocol contains control characters")
    return value


def _started_on(value: object) -> date:
    if isinstance(value, datetime):
        raise ConversationSourceError("started_on must be a calendar date")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ConversationSourceError("started_on must be an ISO calendar date") from exc
    raise ConversationSourceError("started_on must be a calendar date")


def _omit_tool_call_ids(value: object) -> frozenset[str]:
    if not isinstance(value, frozenset | set | tuple | list):
        raise ConversationSourceError("omit_tool_call_ids must be a collection")
    resolved = frozenset(value)
    if any(
        not isinstance(identifier, str)
        or not identifier
        or identifier != identifier.strip()
        or any(ord(character) < 32 for character in identifier)
        for identifier in resolved
    ):
        raise ConversationSourceError("omit_tool_call_ids must contain normalized non-empty strings")
    return resolved


def conversation_source_request_digest(
    *,
    conversation_id: str,
    started_on: date,
    protocol: str,
    batch: ConversationBatch,
    after_turn: bool,
    omit_tool_call_ids: frozenset[str],
    batch_workspaces: BatchWorkspaceRecord | None = None,
) -> str:
    """保持 Journal Ingress 已有公式不变的规范请求摘要；携带显式工作区事实时纳入规范摘要防同 delivery_id 串仓。"""

    if batch.conversation_id != conversation_id:
        raise ConversationSourceError("batch belongs to another conversation")
    resolved_date = _started_on(started_on)
    resolved_protocol = _protocol(protocol)
    omitted = _omit_tool_call_ids(omit_tool_call_ids)
    payload: dict[str, Any] = {
        "conversation_id": conversation_id,
        "started_on": resolved_date.isoformat(),
        "protocol": resolved_protocol,
        "batch": batch.to_dict(),
        "after_turn": after_turn,
        "omit_tool_call_ids": sorted(omitted),
    }
    if batch_workspaces is not None:
        payload["batch_workspaces"] = batch_workspaces.to_dict()
    return canonical_digest(payload)


def equivalent_request_digests(
    *,
    conversation_id: str,
    started_on: date,
    protocol: str,
    batch: ConversationBatch,
    after_turn: bool,
    omit_tool_call_ids: frozenset[str],
    batch_workspaces: BatchWorkspaceRecord | None = None,
) -> frozenset[str]:
    """返回同一请求在规范形式与历史 Windows 反斜杠编码下的全部等价 ``request_digest``（纯 POSIX 仅含自身）。"""

    if batch_workspaces is None:
        return frozenset()
    normalized = batch_workspaces.normalized()
    candidates = {batch_workspaces, normalized, *normalized.legacy_windows_variants()}
    return frozenset(
        conversation_source_request_digest(
            conversation_id=conversation_id,
            started_on=started_on,
            protocol=protocol,
            batch=batch,
            after_turn=after_turn,
            omit_tool_call_ids=omit_tool_call_ids,
            batch_workspaces=candidate,
        )
        for candidate in candidates
    )


def _source_payload(
    *,
    source_id: str,
    conversation_id: str,
    started_on: date,
    protocol: str,
    batch: ConversationBatch,
    after_turn: bool,
    omit_tool_call_ids: frozenset[str],
    delivery_id: str,
    request_digest: str,
    batch_workspaces: BatchWorkspaceRecord | None = None,
) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "schema_version": SOURCE_SCHEMA_VERSION,
        "source_id": source_id,
        "conversation_id": conversation_id,
        "started_on": started_on.isoformat(),
        "protocol": protocol,
        "batch": batch.to_dict(),
        "after_turn": after_turn,
        "omit_tool_call_ids": sorted(omit_tool_call_ids),
        "delivery_id": delivery_id,
        "request_digest": request_digest,
    }
    if batch_workspaces is not None:
        raw["batch_workspaces"] = batch_workspaces.to_dict()
    return canonicalize(raw)


def _decode_envelope_workspaces(record: Mapping[str, Any]) -> BatchWorkspaceRecord | None:
    if "batch_workspaces" not in record:
        return None
    raw = record["batch_workspaces"]
    if not isinstance(raw, Mapping):
        raise ConversationSourceError("source envelope batch_workspaces must be an object")
    decoded = decode_batch_workspace_record(raw)
    if decoded is None:
        raise ConversationSourceError("source envelope batch_workspaces is invalid")
    return decoded


@dataclass(frozen=True)
class ConversationSourceEnvelope:
    """两个 Consumer 共同读取、永不原地修改的规范 Conversation 来源。"""

    source_id: str
    conversation_id: str
    started_on: date
    protocol: str
    batch: ConversationBatch
    after_turn: bool
    omit_tool_call_ids: frozenset[str]
    delivery_id: str
    request_digest: str
    source_payload_digest: str
    recorded_at: datetime
    source_record_digest: str
    batch_workspaces: BatchWorkspaceRecord | None = None

    def __post_init__(self) -> None:
        require_sha256(self.source_id, "source_id")
        if not self.conversation_id:
            raise ConversationSourceError("conversation_id must be non-empty text")
        if self.batch.conversation_id != self.conversation_id:
            raise ConversationSourceError("batch belongs to another conversation")
        object.__setattr__(self, "started_on", _started_on(self.started_on))
        object.__setattr__(self, "protocol", _protocol(self.protocol))
        object.__setattr__(self, "omit_tool_call_ids", _omit_tool_call_ids(self.omit_tool_call_ids))
        require_sha256(self.delivery_id, "delivery_id")
        require_sha256(self.request_digest, "request_digest")
        expected_request_digest = conversation_source_request_digest(
            conversation_id=self.conversation_id,
            started_on=self.started_on,
            protocol=self.protocol,
            batch=self.batch,
            after_turn=self.after_turn,
            omit_tool_call_ids=self.omit_tool_call_ids,
            batch_workspaces=self.batch_workspaces,
        )
        if self.request_digest != expected_request_digest:
            raise ConversationSourceError("request_digest does not match the canonical source request")
        require_sha256(self.source_payload_digest, "source_payload_digest")
        object.__setattr__(self, "recorded_at", source_timestamp(self.recorded_at, "recorded_at"))
        require_sha256(self.source_record_digest, "source_record_digest")
        if self.source_id != self.source_identity(self.conversation_id, self.started_on, self.delivery_id):
            raise ConversationSourceError("source_id does not match Conversation delivery identity")
        if self.source_payload_digest != canonical_digest(self._payload()):
            raise ConversationSourceError("source_payload_digest does not match source payload")
        if self.source_record_digest != canonical_digest(self._record_without_digest()):
            raise ConversationSourceError("source_record_digest does not match source record")

    @classmethod
    def create(
        cls,
        *,
        conversation_id: str,
        started_on: date,
        protocol: str,
        batch: ConversationBatch,
        after_turn: bool,
        omit_tool_call_ids: frozenset[str],
        delivery_id: str,
        request_digest: str,
        recorded_at: datetime,
        batch_workspaces: BatchWorkspaceRecord | None = None,
    ) -> ConversationSourceEnvelope:
        resolved_date = _started_on(started_on)
        resolved_protocol = _protocol(protocol)
        resolved_omitted = _omit_tool_call_ids(omit_tool_call_ids)
        resolved_delivery = require_sha256(delivery_id, "delivery_id")
        resolved_request = require_sha256(request_digest, "request_digest")
        resolved_recorded_at = source_timestamp(recorded_at, "recorded_at")
        source_id = cls.source_identity(conversation_id, resolved_date, resolved_delivery)
        payload = _source_payload(
            source_id=source_id,
            conversation_id=conversation_id,
            started_on=resolved_date,
            protocol=resolved_protocol,
            batch=batch,
            after_turn=after_turn,
            omit_tool_call_ids=resolved_omitted,
            delivery_id=resolved_delivery,
            request_digest=resolved_request,
            batch_workspaces=batch_workspaces,
        )
        payload_digest = canonical_digest(payload)
        record = canonicalize({**payload, "source_payload_digest": payload_digest, "recorded_at": resolved_recorded_at})
        return cls(
            source_id=source_id,
            conversation_id=conversation_id,
            started_on=resolved_date,
            protocol=resolved_protocol,
            batch=batch,
            after_turn=after_turn,
            omit_tool_call_ids=resolved_omitted,
            delivery_id=resolved_delivery,
            request_digest=resolved_request,
            source_payload_digest=payload_digest,
            recorded_at=resolved_recorded_at,
            source_record_digest=canonical_digest(record),
            batch_workspaces=batch_workspaces,
        )

    @staticmethod
    def source_identity(conversation_id: str, started_on: date, delivery_id: str) -> str:
        if not conversation_id:
            raise ConversationSourceError("conversation_id must be non-empty text")
        return canonical_digest(
            {
                "schema_version": _IDENTITY_SCHEMA,
                "conversation_id": conversation_identity(conversation_id),
                "started_on": _started_on(started_on).isoformat(),
                "delivery_id": require_sha256(delivery_id, "delivery_id"),
            }
        )

    def _payload(self) -> dict[str, Any]:
        return _source_payload(
            source_id=self.source_id,
            conversation_id=self.conversation_id,
            started_on=self.started_on,
            protocol=self.protocol,
            batch=self.batch,
            after_turn=self.after_turn,
            omit_tool_call_ids=self.omit_tool_call_ids,
            delivery_id=self.delivery_id,
            request_digest=self.request_digest,
            batch_workspaces=self.batch_workspaces,
        )

    def normalized_source_payload_digest(self) -> str:
        """按 Windows 盘符/UNC 归一后的工作区计算规范载荷摘要（不改变落盘信封自身摘要，仅用于升级重投等价比对）。"""

        if self.batch_workspaces is None:
            return self.source_payload_digest
        normalized_ws = self.batch_workspaces.normalized()
        if normalized_ws == self.batch_workspaces:
            return self.source_payload_digest
        normalized_req = conversation_source_request_digest(
            conversation_id=self.conversation_id,
            started_on=self.started_on,
            protocol=self.protocol,
            batch=self.batch,
            after_turn=self.after_turn,
            omit_tool_call_ids=self.omit_tool_call_ids,
            batch_workspaces=normalized_ws,
        )
        return canonical_digest(
            _source_payload(
                source_id=self.source_id,
                conversation_id=self.conversation_id,
                started_on=self.started_on,
                protocol=self.protocol,
                batch=self.batch,
                after_turn=self.after_turn,
                omit_tool_call_ids=self.omit_tool_call_ids,
                delivery_id=self.delivery_id,
                request_digest=normalized_req,
                batch_workspaces=normalized_ws,
            )
        )

    def compatible_request_digests(self) -> frozenset[str]:
        """返回与本信封等价的 ``request_digest`` 集合（兼容升级前按 Windows 反斜杠写下的历史回执）。"""

        return equivalent_request_digests(
            conversation_id=self.conversation_id,
            started_on=self.started_on,
            protocol=self.protocol,
            batch=self.batch,
            after_turn=self.after_turn,
            omit_tool_call_ids=self.omit_tool_call_ids,
            batch_workspaces=self.batch_workspaces,
        )

    def _record_without_digest(self) -> dict[str, Any]:
        return canonicalize(
            {
                **self._payload(),
                "source_payload_digest": self.source_payload_digest,
                "recorded_at": self.recorded_at,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return canonicalize({**self._record_without_digest(), "source_record_digest": self.source_record_digest})

    @classmethod
    def from_dict(cls, value: object) -> ConversationSourceEnvelope:
        base_keys = {
            "schema_version",
            "source_id",
            "conversation_id",
            "started_on",
            "protocol",
            "batch",
            "after_turn",
            "omit_tool_call_ids",
            "delivery_id",
            "request_digest",
            "source_payload_digest",
            "recorded_at",
            "source_record_digest",
        }
        expected = (
            base_keys | {"batch_workspaces"}
            if isinstance(value, Mapping) and "batch_workspaces" in value
            else base_keys
        )
        record = require_record(
            value,
            expected=expected,
            label="source envelope",
            schema_version=SOURCE_SCHEMA_VERSION,
        )
        batch_value = record["batch"]
        if not isinstance(batch_value, Mapping):
            raise ConversationSourceError("source envelope batch must be an object")
        conversation_id = record["conversation_id"]
        if not isinstance(conversation_id, str):
            raise ConversationSourceError("conversation_id must be non-empty text")
        after_turn = record["after_turn"]
        if not isinstance(after_turn, bool):
            raise TypeError("after_turn must be boolean")
        return cls(
            source_id=require_sha256(record["source_id"], "source_id"),
            conversation_id=conversation_id,
            started_on=_started_on(record["started_on"]),
            protocol=_protocol(record["protocol"]),
            batch=ConversationBatch.from_dict(batch_value),
            after_turn=after_turn,
            omit_tool_call_ids=_omit_tool_call_ids(record["omit_tool_call_ids"]),
            delivery_id=require_sha256(record["delivery_id"], "delivery_id"),
            request_digest=require_sha256(record["request_digest"], "request_digest"),
            source_payload_digest=require_sha256(record["source_payload_digest"], "source_payload_digest"),
            recorded_at=source_timestamp(record["recorded_at"], "recorded_at"),
            source_record_digest=require_sha256(record["source_record_digest"], "source_record_digest"),
            batch_workspaces=_decode_envelope_workspaces(record),
        )


__all__ = [
    "ConversationSourceConflictError",
    "ConversationSourceEnvelope",
    "ConversationSourceError",
    "SOURCE_SCHEMA_VERSION",
    "conversation_identity",
    "conversation_source_request_digest",
    "encode_durable_record",
    "require_record",
    "require_sha256",
    "source_timestamp",
]
