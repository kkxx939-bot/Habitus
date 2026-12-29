from __future__ import annotations

from datetime import date

from habitus.behavior.tree import BehaviorTree
from habitus.series.model import EventSeries, KindResolution
from habitus.series.reader import SeriesReader


def read_series(tree: BehaviorTree, *, cutoff: date, kinds: KindResolution | None = None) -> EventSeries:
    return SeriesReader(tree, kinds=kinds).read(cutoff=cutoff)
