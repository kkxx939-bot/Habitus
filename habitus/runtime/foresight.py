"""预测层在组合根的组装。

组装的部件：那一拍（``ForesightTick``，由 ``build_foresight_tick`` 装：落盘的水位、没在看的时段、预测根租约）；常驻 worker
（``ForesightWorker``，``runtime.scene.build_workers`` 装：两支共用一个，拍点对齐槽边界，每槽按支依次先看一眼这一支的换代、
再做这一支的一拍；Runtime 起停它）；提醒出口（``build_outlet``：两支共用一个，宿主来取）。

两支各一份（裁定 102）：水位与出口的传输状态在 ``storage.root/foresight/<lane>``，预测根租约由它派生。
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from habitus.behavior.kinds.store import BehaviorKindStore
from habitus.config import HabitusConfig
from habitus.foundation.observability import Observer
from habitus.foundation.tracing import TraceSink
from habitus.infrastructure.store.contracts import LockStore
from habitus.pre.conversation import QuestionTool
from habitus.runtime.foresight_outlet import ReminderOutlet
from habitus.runtime.foresight_outlet_ledgers import OUTLET_DIRECTORY
from habitus.runtime.foresight_outlet_store import OutletStore
from habitus.runtime.foresight_tick import ForesightTick
from habitus.runtime.generation_lease import Lease
from habitus.runtime.generation_watermark import TickTrack, TickWatermarkStore
from habitus.runtime.scene_vocabulary import kind_label


@dataclass(frozen=True)
class ForesightRuntimeComponents:
    """一支预测层的已组装部件：是哪一支、那一拍的水位（换代据它判"没在看的空白落树了没有"）、两支共用的提醒出口。"""

    lane: str
    watermark: TickWatermarkStore
    outlet: ReminderOutlet | None = None


def build_foresight_components(
    config: HabitusConfig, *, lane: str, outlet: ReminderOutlet | None = None
) -> ForesightRuntimeComponents | None:
    """组装一支的预测层（目录 ``<foresight_root>/<lane>``）；未启用时返回 None。``outlet`` 是两支共用的提醒出口。"""

    if not config.foresight.enabled:
        return None
    return ForesightRuntimeComponents(
        lane=lane, watermark=TickWatermarkStore(config.foresight_root / lane), outlet=outlet
    )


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


def build_foresight_tick(
    components: ForesightRuntimeComponents,
    *,
    config: HabitusConfig,
    observer: Observer | None = None,
    clock: Callable[[], datetime] | None = None,
    trace: Callable[[date], TraceSink] | None = None,
    unwatched: Callable[[datetime, datetime], object] | None = None,
    lease: Lease | None = None,
) -> ForesightTick:
    """那一拍：读这一支的水位，没在看的那一段交 ``unwatched`` 写成「未观测」（只有会话一支给；物理一支在没在看是上游的逻辑，
    裁定 43，只推水位）。``trace`` 给了每拍一个 ``foresight.tick`` span；整拍持这一支的预测根租约（``lease``）。"""

    foresight = config.foresight
    return ForesightTick(
        zone=config.locale.zone(),
        lane=components.lane,
        observer=observer,
        clock=clock,
        trace=trace,
        track=TickTrack(
            components.watermark,
            slot=timedelta(seconds=foresight.tick_interval_seconds),
            tolerance_slots=foresight.unwatched_tolerance_slots,
            unwatched=unwatched,
        ),
        lease=lease,
    )


def foresight_lease_key(config: HabitusConfig, lane: str) -> str:
    """预测根租约的键：由这一支的预测根派生（两支不同键）。"""

    digest = hashlib.sha256(str((config.foresight_root / lane).expanduser().absolute()).encode("utf-8")).hexdigest()
    return f"foresight:root:{digest[:24]}"


def foresight_root_lease(config: HabitusConfig, lock_store: LockStore, lane: str) -> Lease:
    """一支的预测根租约：预测 worker 每槽替这一支持一次，在它里面先看一眼这一支的换代（要就做今天这一代）、再做这一支的一拍
    ——两个进程挂同一个根时同一支同一天只换代一次。租期与续租间隔是三把锁共用的那两个数（``scene.generation_lease_*``）。"""

    return Lease(
        lock_store,
        foresight_lease_key(config, lane),
        ttl_seconds=config.scene.generation_lease_ttl_seconds,
        heartbeat_seconds=config.scene.generation_heartbeat_seconds,
    )


__all__ = [
    "ForesightRuntimeComponents",
    "build_foresight_components",
    "build_foresight_tick",
    "build_outlet",
    "foresight_lease_key",
    "foresight_root_lease",
]
