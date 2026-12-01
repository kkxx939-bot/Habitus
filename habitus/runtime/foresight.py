"""预测层在组合根的组装：只剩提醒出口（``build_outlet``：两支共用一个，宿主来取）。

两支各一份传输状态（裁定 102）：在 ``storage.root/foresight/<lane>/outlet``。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import timedelta

from habitus.behavior.kinds.store import BehaviorKindStore
from habitus.config import HabitusConfig
from habitus.foundation.observability import Observer
from habitus.pre.conversation import QuestionTool
from habitus.runtime.foresight_outlet import ReminderOutlet
from habitus.runtime.foresight_outlet_ledgers import OUTLET_DIRECTORY
from habitus.runtime.foresight_outlet_store import OutletStore
from habitus.runtime.scene_vocabulary import kind_label


def build_outlet(
    config: HabitusConfig,
    lanes: Sequence[str],
    *,
    kind_stores: Mapping[str, BehaviorKindStore] | None = None,
    question_tools: Sequence[QuestionTool] | None = None,
    observer: Observer | None = None,
) -> ReminderOutlet:
    """提醒出口：两支共用一个（出口只有宿主里的会话，裁定 102），传输状态按支存在 ``<foresight_root>/<lane>/outlet``；
    类名按那一支的词表（``kind_stores``）取。"""

    foresight = config.foresight
    return ReminderOutlet(
        {lane: OutletStore(config.foresight_root / lane / OUTLET_DIRECTORY, limits=foresight.store) for lane in lanes},
        lease=timedelta(minutes=foresight.outlet_lease_minutes),
        claim_limit=foresight.outlet_claim_limit,
        kind_labels=None if kind_stores is None else {lane: kind_label(store) for lane, store in kind_stores.items()},
        tools=question_tools,
        observer=observer,
    )


__all__ = ["build_outlet"]
