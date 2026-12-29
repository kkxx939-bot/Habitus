"""封口判据：机械推论，不含任何语义判断。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from habitus.behavior.reduction.errors import BehaviorReductionError
from habitus.behavior.reduction.record import ReducibleJudgement


def seal_horizon(
    *,
    now: datetime,
    frontier_cutoff: datetime | None,
    lookback_seconds: float,
) -> datetime:
    """返回封口视界；``frontier_cutoff`` 为空表示融合队列已清空。"""

    if lookback_seconds <= 0:
        raise BehaviorReductionError("lookback_seconds must be positive")
    return arrival_horizon(now=now, frontier_cutoff=frontier_cutoff) - timedelta(seconds=float(lookback_seconds))


def arrival_horizon(*, now: datetime, frontier_cutoff: datetime | None) -> datetime:
    """一送到就封口的那一支（会话 lane）用的记录视界：墙钟与还没融合完的观测取最小，不回退 lookback。"""

    if now.utcoffset() is None:
        raise BehaviorReductionError("now must be a timezone-aware datetime")
    horizon = now.astimezone(UTC)
    if frontier_cutoff is not None:
        if frontier_cutoff.utcoffset() is None:
            raise BehaviorReductionError("frontier_cutoff must be a timezone-aware datetime")
        horizon = min(horizon, frontier_cutoff.astimezone(UTC))
    return horizon


def sealed_indexes(occurrences: Sequence[ReducibleJudgement], horizon: datetime) -> tuple[int, ...]:
    """已封口的可读判断在 ``occurrences`` 里的下标（升序）。"""

    return tuple(index for index, item in enumerate(occurrences) if item.evidence_ready_at < horizon)


def sealed_gaps(gaps: Sequence[ReducibleJudgement], horizon: datetime) -> tuple[ReducibleJudgement, ...]:
    """已封口的空白段，按 ``(evidence_ready_at, judgement_id)`` 排。"""

    return tuple(
        sorted(
            (item for item in gaps if item.evidence_ready_at < horizon),
            key=lambda item: (item.evidence_ready_at, item.judgement_id),
        )
    )


__all__ = ["arrival_horizon", "seal_horizon", "sealed_gaps", "sealed_indexes"]
