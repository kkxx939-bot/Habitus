"""一支的下游管线在组合根的组装（裁定 102，裁定 42 两条独立管线）：``assemble_downstream`` 对行为侧的每一支调一次
``assemble_pipeline``——这一支的完成标记、trace，再交 ``runtime.scene.assemble_branch`` 装语义树、换代与模型队列。代码一套，
按支各装一份、各用各的根；这一支发出的观测事件都带上 lane。换代那一眼由各支的归约循环带动（``runtime.behavior_loop``）。"""

from __future__ import annotations

from dataclasses import dataclass

from habitus.conditions import DayTypeCalendar
from habitus.config import HabitusConfig
from habitus.foundation.observability import Observer
from habitus.infrastructure.store.contracts import LockStore
from habitus.model_client import StructuredChatClient
from habitus.runtime.assembly_shared import AssemblyShared
from habitus.runtime.behavior import BehaviorBranches, BehaviorRuntimeComponents, LaneObserver
from habitus.runtime.foresight import build_outlet
from habitus.runtime.foresight_outlet import ReminderOutlet
from habitus.runtime.generation_trace import SpanBackend
from habitus.runtime.generation_weights import scene_branch_root
from habitus.runtime.model_queue_worker import ModelQueueWorker
from habitus.runtime.pipeline import ScenePipeline
from habitus.runtime.scene import assemble_branch, build_model_queue_worker, generation_marks, generation_traces


def assemble_pipeline(
    config: HabitusConfig,
    branch: BehaviorRuntimeComponents,
    *,
    calendar: DayTypeCalendar | None,
    structured_chat: StructuredChatClient,
    lock_store: LockStore,
    observer: Observer,
    span_backend: SpanBackend,
) -> ScenePipeline | None:
    """一支的下游管线：这一支的完成标记与 trace，再交 ``assemble_branch`` 装语义树、换代与模型队列。这一支发出的观测事件都带上
    lane。没开语义树是 None（没有换代就没有这一支的下游）。"""

    if not config.scene.enabled:
        return None
    lane = branch.lane.value
    observer = LaneObserver(observer, branch.lane)
    root = scene_branch_root(config, lane)
    marks, traces = generation_marks(root), generation_traces(root, span_backend)
    return assemble_branch(
        config,
        branch=branch,
        calendar=calendar,
        structured_chat=structured_chat,
        marks=marks,
        traces=traces,
        lock_store=lock_store,
        observer=observer,
    )


@dataclass(frozen=True)
class Downstream:
    """两支的下游管线、两支共用的提醒出口与模型队列 worker；行为侧或语义树没开时都是空的。"""

    pipelines: tuple[ScenePipeline, ...]
    outlet: ReminderOutlet | None
    model_queue: ModelQueueWorker | None


def assemble_downstream(
    config: HabitusConfig,
    behavior: BehaviorBranches | None,
    shared: AssemblyShared,
    *,
    calendar: DayTypeCalendar | None,
) -> Downstream:
    """behavior 关着而 scene / foresight 开着的组合已经在配置层被硬拒（见 HabitusConfig 的跨域校验），所以行为侧为 None 时
    换代与预测层必然都没开。两支各一条下游管线（裁定 102）：代码一套，按支各装一份、各用各的根；两支只共用模型队列 worker
    （每一轮依次做两支，会话在前）、当地日历与提醒出口。``calendar`` 是组合根最上面建的那一份（行为侧也用它），两支的
    语义树读同一个对象，换代开头重读放假数据时一起换。"""

    branches = () if behavior is None else tuple(behavior)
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
    pipelines = tuple(
        pipeline
        for branch in branches
        if (
            pipeline := assemble_pipeline(
                config,
                branch,
                calendar=calendar,
                structured_chat=shared.structured_chat,
                lock_store=shared.path_lock.lock_store,
                observer=shared.observer,
                span_backend=shared.managed_observability,
            )
        )
        is not None
    )
    model_queue = build_model_queue_worker(config, pipelines, observer=shared.observer) if pipelines else None
    return Downstream(pipelines, outlet, model_queue)


__all__ = ["Downstream", "assemble_downstream", "assemble_pipeline"]
