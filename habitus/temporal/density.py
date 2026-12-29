"""密度：这件事整体上多频繁。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from habitus.temporal.coverage import Coverage, blind_days
from habitus.temporal.episodes import OccurrenceDay


@dataclass(frozen=True)
class Density:
    days_per_occurrence: float
    occurrence_day_share: float
    watched_days: float
    occurrences: int
    occurrence_days: int


def density_of(days: Sequence[OccurrenceDay], coverage: Coverage, *, recent: int) -> Density | None:
    """没有自然发生、或从最近那几次的第一次起一天都没在看，就没有读数（``None``）。"""

    if recent < 1:
        raise ValueError("recent must be a positive integer")
    natural = [item for item in days if item.natural > 0][-recent:]
    if not natural:
        return None
    since = natural[0].day
    watched = coverage.watched_days(since=since, excluding=blind_days(days))
    if watched <= 0.0:
        return None
    occurrences = sum(item.natural for item in natural)
    return Density(
        days_per_occurrence=watched / occurrences,
        occurrence_day_share=min(len(natural) / watched, 1.0),
        watched_days=watched,
        occurrences=occurrences,
        occurrence_days=len(natural),
    )


__all__ = ["Density", "density_of"]
