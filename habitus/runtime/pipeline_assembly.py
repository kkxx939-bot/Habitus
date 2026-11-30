"""一支的下游管线在组合根的组装（裁定 102，裁定 42 两条独立管线）：``assemble_downstream`` 对行为侧的每一支调一次
``assemble_pipeline``——这一支的完成标记、trace、预测根租约、预测层、未封口的桥、那一拍，再交 ``runtime.scene.assemble_branch``
装语义树、换代与模型队列。代码一套，按支各装一份、各用各的根；这一支发出的观测事件都带上 lane。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

from habitus.conditions import DayTypeCalendar
from habitus.config import HabitusConfig
from habitus.foundation.observability import Observer
from habitus.foundation.tracing import TraceSink
from habitus.infrastructure.store.contracts import LockStore
from habitus.model_client import StructuredChatClient
from habitus.runtime.assembly_shared import AssemblyShared
from habitus.runtime.behavior import BehaviorBranches, BehaviorRuntimeComponents, LaneObserver
from habitus.runtime.conditions import local_calendar
from habitus.runtime.foresight import (
    ForesightRuntimeComponents,
    build_foresight_components,
    build_foresight_tick,
    build_outlet,
    foresight_root_lease,
    unsealed_bridge,
)
from habitus.runtime.foresight_outlet import ReminderOutlet
from habitus.runtime.foresight_tick import ForesightTick
from habitus.runtime.foresight_worker import ForesightWorker
from habitus.runtime.generation_lease import Lease
from habitus.runtime.generation_trace import SpanBackend
from habitus.runtime.model_queue_worker import ModelQueueWorker
from habitus.runtime.pipeline import ScenePipeline
from habitus.runtime.scene import assemble_branch, build_workers, generation_marks, generation_traces, scene_branch_root
from habitus.runtime.session_lane import unwatched_writer
from habitus.runtime.unsealed import UnsealedFromJudgements


def assemble_pipeline(
    config: HabitusConfig,
    branch: BehaviorRuntimeComponents,
    *,
    unwatched: Callable[[datetime, datetime], object] | None,
    calendar: DayTypeCalendar | None,
    outlet: ReminderOutlet | None,
    structured_chat: StructuredChatClient,
    lock_store: LockStore,
    observer: Observer,
    span_backend: SpanBackend,
) -> ScenePipeline | None:
    """一支的下游管线：这一支的完成标记、trace、预测根租约、预测层（``branch_foresight``），再交 ``assemble_branch`` 装语义树、
    换代与模型队列。这一支发出的观测事件都带上 lane。没开语义树是 None（没有换代就没有这一支的下游）。"""

    if not config.scene.enabled:
        return None
    lane = branch.lane.value
    observer = LaneObserver(observer, branch.lane)
    root = scene_branch_root(config, lane)
    # 换代的完成标记与本地 trace：trace 换代与那一拍都写
    marks, traces = generation_marks(root), generation_traces(root, span_backend)
    # 这一支的预测根租约：预测 worker 每槽替这一支持一次，在它里面先看一眼换代、再做那一拍（没开预测层时只看换代）
    lease = foresight_root_lease(config, lock_store, lane)
    foresight, unsealed, tick = (
        (None, None, None)
        if not config.foresight.enabled
        else branch_foresight(
            config, branch, outlet=outlet, observer=observer, trace=traces.sink, unwatched=unwatched, lease=lease
        )
    )
    return assemble_branch(
        config,
        branch=branch,
        calendar=calendar,
        structured_chat=structured_chat,
        foresight=foresight,
        marks=marks,
        traces=traces,
        ledger_lease=lease,
        lock_store=lock_store,
        observer=observer,
        unsealed=unsealed,
        tick=tick,
    )


def branch_foresight(
    config: HabitusConfig,
    branch: BehaviorRuntimeComponents,
    *,
    outlet: ReminderOutlet | None,
    observer: Observer,
    trace: Callable[[date], TraceSink],
    unwatched: Callable[[datetime, datetime], object] | None,
    lease: Lease,
) -> tuple[ForesightRuntimeComponents, UnsealedFromJudgements, ForesightTick]:
    """一支的预测层、未封口的桥与那一拍。"""

    built = build_foresight_components(config, lane=branch.lane.value, outlet=outlet)
    assert built is not None  # 调用方只在开了预测层时调
    # 未封口的判断经那座桥（判断存储 + 消费账本 + 归约的选词器）选词：那一拍与模型队列共用这一座
    unsealed = unsealed_bridge(branch)
    tick = build_foresight_tick(
        built, config=config, unsealed=unsealed, observer=observer, trace=trace, unwatched=unwatched, lease=lease
    )
    return built, unsealed, tick


@dataclass(frozen=True)
class Downstream:
    """两支的下游管线、两支共用的提醒出口与两个常驻 worker；行为侧或语义树没开时都是空的。"""

    pipelines: tuple[ScenePipeline, ...]
    outlet: ReminderOutlet | None
    foresights: tuple[ForesightRuntimeComponents, ...]
    slot_worker: ForesightWorker | None
    model_queue: ModelQueueWorker | None


def assemble_downstream(config: HabitusConfig, behavior: BehaviorBranches | None, shared: AssemblyShared) -> Downstream:
    """behavior 关着而 scene / foresight 开着的组合已经在配置层被硬拒（见 HabitusConfig 的跨域校验），所以行为侧为 None 时
    换代与预测层必然都没开。两支各一条下游管线（裁定 102）：代码一套，按支各装一份、各用各的根；两支只共用两个常驻 worker
    （每一槽 / 每一轮依次做两支，会话在前）、当地日历与提醒出口。"""

    branches = () if behavior is None else tuple(behavior)
    # 当地日历只建一份：两支的语义树读同一份，换代开头重读放假数据时一起换
    calendar = None if behavior is None else local_calendar(config)
    outlet = (
        build_outlet(
            config,
            [branch.lane.value for branch in branches],
            # 取走的那一条给宿主看的类名（那一支词表给人看的名字；编号仍是身份）
            kind_stores={branch.lane.value: branch.kind_store for branch in branches},
            question_tools=shared.adapters.question_tools(),
            observer=shared.observer,
        )
        if branches and config.foresight.enabled
        else None
    )
    # 没在看的时段写成会话一支的「未观测」空判断，由会话一支的归约落树。物理一支不写：
    # 在没在看是上游的逻辑，融合不替上游补没报到的时间（裁定 43），这一支只推水位
    unwatched = None if behavior is None else unwatched_writer(behavior.session_lane)
    pipelines = tuple(
        pipeline
        for branch in branches
        if (
            pipeline := assemble_pipeline(
                config,
                branch,
                unwatched=unwatched if behavior is not None and branch is behavior.session else None,
                calendar=calendar,
                outlet=outlet,
                structured_chat=shared.structured_chat,
                lock_store=shared.path_lock.lock_store,
                observer=shared.observer,
                span_backend=shared.managed_observability,
            )
        )
        is not None
    )
    foresights = tuple(item.foresight for item in pipelines if item.foresight is not None)
    slot_worker, model_queue = build_workers(config, pipelines, observer=shared.observer) if pipelines else (None, None)
    return Downstream(pipelines, outlet, foresights, slot_worker, model_queue)


__all__ = ["Downstream", "assemble_downstream", "assemble_pipeline", "branch_foresight"]
