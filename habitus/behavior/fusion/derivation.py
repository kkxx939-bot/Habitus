"""把判断绑定成耐久记录。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from habitus.behavior.fusion.errors import BehaviorFusionError
from habitus.behavior.fusion.judgement import (
    BehaviorJudgement,
    BehaviorJudgementBatch,
    JudgementStatus,
    JudgementStatusBasis,
)
from habitus.behavior.observation import BehaviorObservation
from habitus.foundation.integrity import canonical_digest

# 派生实现的版本：判断的身份怎么算、记录长什么样。哪条 lane、哪版提示词或转换规则写的，由各条 lane
# 在派生时给（``fusion_version`` / ``prompt_version``），不在这里。
FUSION_IMPLEMENTATION_VERSION = "behavior_judgement_fusion_v5"
FUSION_VERSION = FUSION_IMPLEMENTATION_VERSION

_IDENTITY_SCHEMA = "behavior_judgement_identity_v2"


@dataclass(frozen=True)
class DurableFact:
    """一条行为事实，片段编号已换成观测的内容身份。"""

    semantics: str
    observation_ids: tuple[str, ...]


@dataclass(frozen=True)
class DurableJudgement:
    """一条可落盘的行为判断。"""

    judgement_id: str
    judgement_no: int
    judged_at: datetime
    evidence_ready_at: datetime
    started_at: datetime
    last_observed_at: datetime
    observation_ids: tuple[str, ...]
    source_refs: tuple[str, ...]
    subjects: tuple[str, ...]
    behavior: str | None
    goal: str | None
    summary: str | None
    basis: tuple[DurableFact, ...]
    status: JudgementStatus | None
    status_basis: JudgementStatusBasis | None
    fusion_version: str
    prompt_version: str
    #: 选词结果（会话 lane 带、物理 lane 不带），见 ``BehaviorClaim.kind_token``。
    kind_token: str | None = None

    @property
    def is_readable(self) -> bool:
        return self.behavior is not None


def derive_judgements(
    batch: BehaviorJudgementBatch,
    fragments: Sequence[BehaviorObservation],
    *,
    source_refs: Sequence[str],
    judged_at: datetime,
    fusion_version: str,
    prompt_version: str,
) -> tuple[DurableJudgement, ...]:
    """把一批判断绑定成耐久记录。"""

    if judged_at.utcoffset() is None:
        raise BehaviorFusionError("judged_at must be a timezone-aware datetime")
    by_no = _fragment_index(fragments)
    resolved_sources = _refs(source_refs)
    if not resolved_sources:
        raise BehaviorFusionError("source_refs must not be empty")

    return tuple(
        _derive(
            item,
            by_no,
            source_refs=resolved_sources,
            judged_at=judged_at,
            judgement_id=_identity(item, by_no, judged_at=judged_at),
            fusion_version=fusion_version,
            prompt_version=prompt_version,
        )
        for item in batch.judgements
    )


def _identity(
    judgement: BehaviorJudgement,
    by_no: Mapping[int, BehaviorObservation],
    *,
    judged_at: datetime,
) -> str:
    claim = judgement.claim
    return canonical_digest(
        {
            "schema_version": _IDENTITY_SCHEMA,
            "judged_at": judged_at,
            "fusion_version": FUSION_VERSION,
            "observation_ids": [by_no[no].observation_id for no in judgement.covers],
            "subjects": list(judgement.subjects),
            "behavior": claim.behavior,
            "goal": claim.goal,
            "summary": claim.summary,
            "basis": [
                {
                    "semantics": fact.semantics,
                    "observation_ids": [by_no[no].observation_id for no in fact.fragment_nos],
                }
                for fact in claim.basis
            ],
            "status": judgement.status,
            "status_basis": judgement.status_basis,
            # 选词结果是判断内容的一部分：中断后接着写完不能把旧描述配上新选的词
            "kind_token": claim.kind_token,
        }
    )


def _derive(
    judgement: BehaviorJudgement,
    by_no: Mapping[int, BehaviorObservation],
    *,
    source_refs: tuple[str, ...],
    judged_at: datetime,
    judgement_id: str,
    fusion_version: str,
    prompt_version: str,
) -> DurableJudgement:
    owned = [by_no[no] for no in judgement.covers]
    claim = judgement.claim
    return DurableJudgement(
        judgement_id=judgement_id,
        judgement_no=judgement.judgement_no,
        judged_at=judged_at,
        evidence_ready_at=_evidence_ready_at(owned),
        started_at=_earliest_local(owned),
        last_observed_at=_latest_local(owned),
        observation_ids=tuple(item.observation_id for item in owned),
        source_refs=source_refs,
        subjects=judgement.subjects,
        behavior=claim.behavior,
        goal=claim.goal,
        summary=claim.summary,
        basis=tuple(
            DurableFact(
                semantics=fact.semantics,
                observation_ids=tuple(by_no[no].observation_id for no in fact.fragment_nos),
            )
            for fact in claim.basis
        ),
        status=judgement.status,
        status_basis=judgement.status_basis,
        fusion_version=fusion_version,
        prompt_version=prompt_version,
        kind_token=claim.kind_token,
    )


def _fragment_index(
    fragments: Sequence[BehaviorObservation],
) -> Mapping[int, BehaviorObservation]:
    if not fragments:
        raise BehaviorFusionError("derivation requires a non-empty fragment sequence")
    return {index: fragment for index, fragment in enumerate(fragments, start=1)}


def _evidence_ready_at(observations: Sequence[BehaviorObservation]) -> datetime:
    return max(item.available_at for item in observations)


def _earliest_local(observations: Sequence[BehaviorObservation]) -> datetime:
    """最早发生时刻，按其自身的本地偏移还原——树按实际发生的本地时刻定日期，不能折 UTC。"""

    return min(observations, key=lambda item: item.occurred_at).local_occurred_at


def _latest_local(observations: Sequence[BehaviorObservation]) -> datetime:
    return max(observations, key=lambda item: item.occurred_at).local_occurred_at


def _refs(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise BehaviorFusionError("source_refs must be a sequence of text")
    resolved: list[str] = []
    for item in values:
        if not item.strip():
            raise BehaviorFusionError("source_refs entries must be non-empty text")
        normalized = item.strip()
        if normalized not in resolved:
            resolved.append(normalized)
    return tuple(resolved)


def persistable_judgements(
    judgements: Sequence[DurableJudgement], primary_subject: str
) -> tuple[DurableJudgement, ...]:
    """哪些判断进判断存储：主体的行为 + 没读懂的观测段。"""

    return tuple(item for item in judgements if not item.is_readable or primary_subject in item.subjects)


def judgement_payload(judgement: DurableJudgement) -> dict[str, Any]:
    """耐久记录的字典形式；时间保留本地偏移，不走 canonicalize。"""

    return {
        "judgement_id": judgement.judgement_id,
        "judged_at": _instant(judgement.judged_at),
        "evidence_ready_at": _instant(judgement.evidence_ready_at),
        "started_at": _local(judgement.started_at),
        "last_observed_at": _local(judgement.last_observed_at),
        "observation_ids": list(judgement.observation_ids),
        "source_refs": list(judgement.source_refs),
        "subjects": list(judgement.subjects),
        "behavior": judgement.behavior,
        "goal": judgement.goal,
        "summary": judgement.summary,
        "basis": [
            {"semantics": fact.semantics, "observation_ids": list(fact.observation_ids)} for fact in judgement.basis
        ],
        "status": None if judgement.status is None else judgement.status.value,
        "status_basis": None if judgement.status_basis is None else judgement.status_basis.value,
        "fusion_version": judgement.fusion_version,
        "prompt_version": judgement.prompt_version,
        "kind_token": judgement.kind_token,
    }


def _instant(value: datetime) -> str:
    """一个时刻，归一到 UTC——"我们什么时候知道的"没有本地日历含义。"""

    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _local(value: datetime) -> str:
    """行为时间，保留本地偏移；折 UTC 会改掉本地日历日。"""

    return value.isoformat(timespec="microseconds")


__all__ = [
    "FUSION_IMPLEMENTATION_VERSION",
    "FUSION_VERSION",
    "DurableFact",
    "DurableJudgement",
    "derive_judgements",
    "judgement_payload",
    "persistable_judgements",
]
