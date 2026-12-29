"""一次融合的耐久回执：只记处置，不复制正文。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypedDict

from habitus.behavior.fusion.derivation import FUSION_VERSION, DurableJudgement, persistable_judgements
from habitus.behavior.fusion.errors import BehaviorFusionError
from habitus.behavior.observation import BehaviorObservation
from habitus.foundation.integrity import canonical_digest, canonicalize
from habitus.foundation.validation import is_aware_datetime, is_int

RECEIPT_SCHEMA_VERSION = "behavior_fusion_receipt_v5"
_RECEIPT_IDENTITY_SCHEMA = "behavior_fusion_receipt_identity_v1"

_RECEIPT_KEYS = {
    "schema_version",
    "receipt_id",
    "segment_digest",
    "observation_ids",
    "source_refs",
    "fusion_version",
    "prompt_version",
    "validation_attempts",
    "judged_at",
    "judgement_ids",
    "unreadable_observation_ids",
    "record_digest",
}


def _sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise BehaviorFusionError(f"{label} must be lowercase SHA-256 text")
    return value


def _utc(value: object, label: str) -> datetime:
    parsed = value
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise BehaviorFusionError(f"{label} must be ISO-8601") from exc
    if not is_aware_datetime(parsed):
        raise BehaviorFusionError(f"{label} must be a timezone-aware datetime")
    try:
        return parsed.astimezone(UTC)
    except (OverflowError, OSError, ValueError) as exc:
        raise BehaviorFusionError(f"{label} is outside the representable time range") from exc


def _texts(value: object, label: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise BehaviorFusionError(f"{label} must be an array")
    if any(not isinstance(item, str) or not item for item in value):
        raise BehaviorFusionError(f"{label} item must be non-empty text")
    return tuple(value)


class _ReceiptValues(TypedDict):
    receipt_id: str
    segment_digest: str
    observation_ids: tuple[str, ...]
    source_refs: tuple[str, ...]
    fusion_version: str
    prompt_version: str
    validation_attempts: int
    judged_at: datetime
    judgement_ids: tuple[str, ...]
    unreadable_observation_ids: tuple[str, ...]


@dataclass(frozen=True)
class BehaviorFusionReceipt:
    """一次融合的处置记录。"""

    receipt_id: str
    segment_digest: str
    observation_ids: tuple[str, ...]
    source_refs: tuple[str, ...]
    fusion_version: str
    prompt_version: str
    validation_attempts: int
    judged_at: datetime
    judgement_ids: tuple[str, ...]
    unreadable_observation_ids: tuple[str, ...]
    record_digest: str

    def __post_init__(self) -> None:
        _sha256(self.receipt_id, "receipt_id")
        _sha256(self.record_digest, "record_digest")
        if not self.observation_ids:
            raise BehaviorFusionError("a fusion receipt must cover at least one observation")
        if not self.source_refs:
            raise BehaviorFusionError("a fusion receipt must record its source deliveries")
        # judgement_ids 允许为空：一段观测里全是别人的行为时，"本段没有主体的行为"本身是有效结论。
        if self.validation_attempts < 1:
            raise BehaviorFusionError("validation_attempts must be at least one")
        for group, label in (
            (self.observation_ids, "observation_ids"),
            (self.judgement_ids, "judgement_ids"),
            (self.unreadable_observation_ids, "unreadable_observation_ids"),
        ):
            for item in group:
                _sha256(item, f"{label} item")
        if self.receipt_id != receipt_identity(self.segment_digest, self.fusion_version, self.prompt_version):
            raise BehaviorFusionError("receipt_id does not match its segment and versions")
        # 记了别人的账和漏记一样有害：事后审计据此得出的结论会是错的。
        covered = set(self.observation_ids)
        if not set(self.unreadable_observation_ids) <= covered:
            raise BehaviorFusionError("receipt reports unreadable observations outside its segment")
        if self.record_digest != canonical_digest(_record(self._values())):
            raise BehaviorFusionError("record_digest does not match the receipt record")

    def _values(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "segment_digest": self.segment_digest,
            "observation_ids": self.observation_ids,
            "source_refs": self.source_refs,
            "fusion_version": self.fusion_version,
            "prompt_version": self.prompt_version,
            "validation_attempts": self.validation_attempts,
            "judged_at": self.judged_at,
            "judgement_ids": self.judgement_ids,
            "unreadable_observation_ids": self.unreadable_observation_ids,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = canonicalize({**_record(self._values()), "record_digest": self.record_digest})
        assert isinstance(payload, dict)
        return payload

    @classmethod
    def from_dict(cls, value: object) -> BehaviorFusionReceipt:
        if not isinstance(value, Mapping) or set(value) != _RECEIPT_KEYS:
            raise BehaviorFusionError("behavior fusion receipt schema is invalid")
        if value["schema_version"] != RECEIPT_SCHEMA_VERSION:
            raise BehaviorFusionError("behavior fusion receipt schema version is invalid")
        attempts = value["validation_attempts"]
        if not is_int(attempts):
            raise BehaviorFusionError("validation_attempts must be an integer")
        return cls(
            receipt_id=_sha256(value["receipt_id"], "receipt_id"),
            segment_digest=_sha256(value["segment_digest"], "segment_digest"),
            observation_ids=_texts(value["observation_ids"], "observation_ids"),
            source_refs=_texts(value["source_refs"], "source_refs"),
            fusion_version=str(value["fusion_version"]),
            prompt_version=str(value["prompt_version"]),
            validation_attempts=attempts,
            judged_at=_utc(value["judged_at"], "judged_at"),
            judgement_ids=_texts(value["judgement_ids"], "judgement_ids"),
            unreadable_observation_ids=_texts(value["unreadable_observation_ids"], "unreadable_observation_ids"),
            record_digest=_sha256(value["record_digest"], "record_digest"),
        )


def segment_identity(fragments: Sequence[BehaviorObservation]) -> str:
    """一批片段的稳定身份：按观测内容身份排序后取摘要，与呈现顺序无关。"""

    if not fragments:
        raise BehaviorFusionError("segment identity requires a non-empty fragment sequence")
    return canonical_digest(
        {
            "schema_version": _RECEIPT_IDENTITY_SCHEMA,
            "observation_ids": sorted({item.observation_id for item in fragments}),
        }
    )


def receipt_identity(segment_digest: str, fusion_version: str, prompt_version: str) -> str:
    """同一批观测在同一实现与提示词版本下只会有一份回执。"""

    return canonical_digest(
        {
            "schema_version": _RECEIPT_IDENTITY_SCHEMA,
            "segment_digest": _sha256(segment_digest, "segment_digest"),
            "fusion_version": fusion_version,
            "prompt_version": prompt_version,
        }
    )


def build_fusion_receipt(
    judgements: Sequence[DurableJudgement],
    fragments: Sequence[BehaviorObservation],
    *,
    source_refs: Sequence[str],
    prompt_version: str,
    validation_attempts: int,
    primary_subject: str,
    judged_at: datetime | None = None,
) -> BehaviorFusionReceipt:
    """从一次融合的产物合成回执。"""

    segment_digest = segment_identity(fragments)
    covered = {item.observation_id for item in fragments}
    in_scope = persistable_judgements(judgements, primary_subject)
    # 与 ``BehaviorJudgementBatch.unreadable_fragment_count`` 必须同一个口径：一条观测若同时
    # 被某条可读判断认领，它已经被读懂了，不该计入。两处口径不一致时，落盘的这一份会永久偏高
    # 且改不了——而它正是"上游语义退化"的告警依据。
    readable = {
        observation_id
        for judgement in judgements
        if judgement.is_readable
        for observation_id in judgement.observation_ids
    }
    unreadable = {
        observation_id
        for judgement in judgements
        if not judgement.is_readable
        for observation_id in judgement.observation_ids
    } - readable
    outside = sorted(unreadable - covered)
    if outside:
        raise BehaviorFusionError(f"judgements report observations outside this segment: {outside}")
    values: _ReceiptValues = {
        "receipt_id": receipt_identity(segment_digest, FUSION_VERSION, prompt_version),
        "segment_digest": segment_digest,
        "observation_ids": tuple(sorted(covered)),
        "source_refs": tuple(dict.fromkeys(source_refs)),
        "fusion_version": FUSION_VERSION,
        "prompt_version": prompt_version,
        "validation_attempts": validation_attempts,
        "judged_at": _utc(judgements[0].judged_at if judgements else _require_moment(judged_at), "judged_at"),
        "judgement_ids": tuple(item.judgement_id for item in in_scope),
        "unreadable_observation_ids": tuple(sorted(unreadable)),
    }
    return BehaviorFusionReceipt(**values, record_digest=canonical_digest(_record(values)))


def _require_moment(value: datetime | None) -> datetime:
    if value is None:
        raise BehaviorFusionError("judged_at is required when no judgement was produced")
    return value


def _record(values: Mapping[str, Any]) -> dict[str, Any]:
    payload = canonicalize(
        {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "receipt_id": values["receipt_id"],
            "segment_digest": values["segment_digest"],
            "observation_ids": list(values["observation_ids"]),
            "source_refs": list(values["source_refs"]),
            "fusion_version": values["fusion_version"],
            "prompt_version": values["prompt_version"],
            "validation_attempts": values["validation_attempts"],
            "judged_at": values["judged_at"],
            "judgement_ids": list(values["judgement_ids"]),
            "unreadable_observation_ids": list(values["unreadable_observation_ids"]),
        }
    )
    assert isinstance(payload, dict)
    return payload


__all__ = [
    "RECEIPT_SCHEMA_VERSION",
    "BehaviorFusionReceipt",
    "build_fusion_receipt",
    "receipt_identity",
    "segment_identity",
]
