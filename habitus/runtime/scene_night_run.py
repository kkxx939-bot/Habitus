"""``SceneNightlyRun.generate`` 的那一段串法：同步词表 → 材料。
没有模型调用（调模型的那几段归模型队列）。

``failures`` 给了的时候一步抛了就记下、走退路接着做。
"""

from __future__ import annotations

import asyncio
from datetime import datetime

from habitus.foundation.tracing import set_attributes, span
from habitus.runtime.scene_night import NightReport, SceneNightlyRun
from habitus.runtime.scene_night_sync import Synced
from habitus.scene.concepts.catalog import CatalogWords
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.concepts.sync import SyncPlan
from habitus.scene.recurrence import coverage_by_lane
from habitus.series import EventSeries


def _sync_attributes(plan: SyncPlan, concepts: ConceptSet) -> dict[str, object]:
    return {
        "version": plan.version,
        "written": len(plan.write),
        "rejected": len(plan.rejected),
        "concepts": len(concepts),
    }


class NightRun:
    """``SceneNightlyRun.generate`` 的那一段串法：B1 → 材料。``failures`` 给了的时候一步抛了就记下、走退路接着做。"""

    def __init__(
        self,
        scene: SceneNightlyRun,
        series: EventSeries,
        words: CatalogWords,
        now: datetime,
        failures: list[tuple[str, BaseException]] | None,
    ) -> None:
        self.scene = scene
        self.series = series
        #: 这一代在用的词（换代数出来、显式交进来的；一代之内不变）。
        self.words = words
        self.now = now
        self.failures = failures
        self.signals: list[str] = []

    async def run(self) -> NightReport:
        scene, series = self.scene, self.series
        synced = await self._b1()
        concepts = synced.concepts
        return NightReport(
            night=series.cutoff,
            concepts=len(concepts),
            signals=tuple(self.signals),
            materials=await asyncio.to_thread(scene._materials, series, concepts, synced.coverage),
        )

    def _tolerate(self, step: str, exc: Exception) -> None:
        """一步抛了：严格跑法（没给 ``failures``）原样抛，尽力而为的记下这一步、走退路。"""

        if self.failures is None:
            raise exc
        self.failures.append((step, exc))

    async def _b1(self) -> Synced:
        scene = self.scene
        try:
            with span("scene.b1") as attributes:
                plan = await scene.syncing.plan(self.now, self.words)
                synced = await scene.syncing.run(self.series, self.now, self.signals, plan=plan)
                set_attributes(attributes, _sync_attributes(plan, synced.concepts))
            return synced
        except Exception as exc:
            self._tolerate("b1", exc)
        # 同步没做成：按盘上已同步到的那一版与现有的概念集接着做，下一次再同步
        concepts = await asyncio.to_thread(scene.concepts.read_all)
        coverage = await asyncio.to_thread(coverage_by_lane, self.series, scene.rulers)
        return Synced(scene.concepts.synced_version(), concepts, coverage)


__all__ = ["NightRun"]
