"""换代里语义树那一步：同步词表→ 算复现。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime

from habitus.behavior.tree import BehaviorTree
from habitus.conditions import DayTypeCalendar
from habitus.runtime.scene_step_sync import Synced, SyncStage
from habitus.scene.concepts.catalog import CatalogWords, ClassCatalog
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.concepts.store import ConceptStore
from habitus.scene.recurrence import Recurrence, recurrences_of
from habitus.series import EventSeries
from habitus.temporal import Coverage, Rulers


@dataclass(frozen=True)
class SceneMaterials:
    """这一代算出的材料，交给排在语义树之后的算权重表与习惯卡片。只在内存里传一代，不落盘。"""

    #: 这一代的概念集（同步之后的；同步没做成是盘上现有的那一份）：算权重表从它取上下级，不再自己读盘。
    concepts: ConceptSet
    #: 每个类的复现规律。
    recurrences: Mapping[str, Recurrence] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneStepReport:
    """一代的账：每一步各报自己的数，出了岔子的都在 ``signals`` 里，不静默。``through`` 是序列截止日。"""

    through: date
    concepts: int
    signals: tuple[str, ...] = ()
    #: 这一代的材料（见 ``SceneMaterials``）；不进比较与打印。
    materials: SceneMaterials | None = field(default=None, compare=False, repr=False)


class SceneStep:
    """一代的跑法。构造时拿到的都是已经建好的东西，这个类不读配置、不认识 YAML。``catalog`` 是词表口（组合根用
    词表的在用状态装的 ``ClassCatalog``，模型队列记同步到的版本时读它）。"""

    def __init__(
        self,
        *,
        behavior_tree: BehaviorTree,
        catalog: ClassCatalog,
        concepts: ConceptStore,
        calendar: DayTypeCalendar,
        rulers: Rulers,
    ) -> None:
        self.behavior_tree = behavior_tree
        self.concepts = concepts
        #: 这一支的当地日历（换代第 1 步重读放假数据、健康面报放假数据的问题都读它）。
        self.calendar = calendar
        self.rulers = rulers
        self.syncing = SyncStage(catalog=catalog, concepts=concepts, rulers=rulers)

    async def generate(
        self,
        *,
        series: EventSeries,
        words: CatalogWords,
        now: datetime,
        failures: list[tuple[str, BaseException]] | None = None,
    ) -> SceneStepReport:
        """换代里语义树那一步，没有模型调用：同步词表（概念落盘）→ 材料。"""

        if now.utcoffset() is None:
            raise TypeError("now must be a timezone-aware datetime")
        from habitus.runtime.scene_step_run import SceneStepRun

        return await SceneStepRun(self, series, words, now, failures).run()

    def _materials(self, series: EventSeries, concepts: ConceptSet, coverage: Mapping[str, Coverage]) -> SceneMaterials:
        return SceneMaterials(concepts=concepts, recurrences=recurrences_of(series, self.rulers, concepts, coverage))


__all__ = [
    "SceneMaterials",
    "SceneStepReport",
    "SceneStep",
    "Synced",
]
