"""换代里语义树那一步：同步词表（裁定 20）→ 算复现（裁定 59）。

```
B1  同步词表：这一代在用的词（换代数出来、显式交进来，裁定 101）
      · 每个在用的词一个行为概念：新在用的生成、改名 / 改定义跟着改、不在用了的停用
    材料  每个在用的词的复现（交给习惯卡片）、这一代的概念集（上下级，交给算权重表）
```

换代里没有模型调用；模型队列只在"同步到的版本没记、又没有要写的概念"时记下同步到的版本（``syncing.run``）。

读的是第 N 代的事件序列（``series.reader`` 读一次，组合根交进来）。

失败在哪停：换代里是尽力而为（``generate`` 的 ``failures``）：同步词表没做成按盘上现有的概念集接着算复现。
纯计算都下沉到线程（``asyncio.to_thread``），循环上只留落盘。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime

from habitus.behavior.tree import BehaviorTree
from habitus.conditions import DayTypeCalendar
from habitus.runtime.scene_night_sync import Synced, SyncStage
from habitus.scene.concepts.catalog import CatalogWords, ClassCatalog
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.concepts.store import ConceptStore
from habitus.scene.recurrence import Recurrence, recurrences_of
from habitus.series import EventSeries
from habitus.temporal import Coverage, Rulers


@dataclass(frozen=True)
class NightMaterials:
    """这一代算出的材料，交给排在语义树之后的算权重表与习惯卡片。只在内存里传一代，不落盘。"""

    #: 这一代的概念集（同步之后的；同步没做成是盘上现有的那一份）：算权重表从它取上下级，不再自己读盘。
    concepts: ConceptSet
    #: 每个类的复现规律（裁定 59）。
    recurrences: Mapping[str, Recurrence] = field(default_factory=dict)


@dataclass(frozen=True)
class NightReport:
    """一代的账：每一步各报自己的数，出了岔子的都在 ``signals`` 里，不静默。"""

    night: date
    concepts: int
    signals: tuple[str, ...] = ()
    #: 这一代的材料（见 ``NightMaterials``）；不进比较与打印。
    materials: NightMaterials | None = field(default=None, compare=False, repr=False)

    def summary(self) -> str:
        return f"第 {self.night} 晚：概念 {self.concepts}"


class SceneNightlyRun:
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
    ) -> NightReport:
        """换代里语义树那一步，没有模型调用：同步词表（概念落盘）→ 材料。``words`` 是这一代在用的词（换代数出来、显式交进来，
        一代之内下游看到的词表不变）；``now`` 是这一次的时刻；同步词表一个 span（``scene.b1``）。

        ``failures`` 给了就是尽力而为：同步词表抛了，记进 ``failures``（哪一步, 异常）、按盘上现有的概念集接着算材料。
        不给就照原样往上抛。"""

        if now.utcoffset() is None:
            raise TypeError("now must be a timezone-aware datetime")
        from habitus.runtime.scene_night_run import NightRun

        return await NightRun(self, series, words, now, failures).run()

    def _materials(self, series: EventSeries, concepts: ConceptSet, coverage: Mapping[str, Coverage]) -> NightMaterials:
        return NightMaterials(concepts=concepts, recurrences=recurrences_of(series, self.rulers, concepts, coverage))


__all__ = [
    "NightMaterials",
    "NightReport",
    "SceneNightlyRun",
    "Synced",
]
