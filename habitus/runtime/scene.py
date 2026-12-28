"""语义树与换代在组合根的组装。

一支一份 ``SceneStep``：词表口是行为树那一支的词表（``VocabularyCatalog``），概念集住这一支的语义树根
``<scene_root>/<lane>``（裁定 42：``scene/<lane>/``，两支各一整套，不共用任何东西）；算复现的时间尺子只认
``config.temporal``。未启用时返回 None。

换代的串法（重读放假数据 → 重试收尾 → 读序列 → 数在用的词 → 语义树 → 算权重表 → 提醒表（顺带和白天记的对账）→ 关系卡片 → 习惯卡片 → 完成标记）在 ``runtime.generation.Generation``，由 ``build_generation`` 装好、``build_generation_runner`` 包成换代的那一眼
（``runtime.generation_runner.GenerationRunner``：连续定稿到昨天、没有开头早于今天的未归约空判断时做今天这一代），交给这一支的
归约循环每一轮归约之后调（``runtime.behavior_loop``，裁定 121）。完成标记与每代报告
都在这一支的 ``<scene_root>/<lane>/generation`` 下；span 交给 ``SpanSink``（开了 OTLP 时进 OTel，不落本地文件）。换代里没有模型调用：调模型的活（出错重试）
由模型队列做（``runtime.model_queue``，``build_model_queue``
装好、交给 ``ModelQueueWorker``）；两边共用一份 ``ModelQueueState``——换代读"各类还欠着几项"，
队列读"换代是不是在做"——与一把语义树写锁（``runtime.scene_lock``）。这几样都是一支一份：两支的换代、队列、锁、租约、
完成标记各按自己的根派生，一支的失败、退避只算这一支的（``assemble_branch``）。
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from datetime import date, datetime
from pathlib import Path

from habitus.behavior.kinds.ids import Lane
from habitus.behavior.kinds.store import BehaviorKindStore
from habitus.behavior.retry import RetryStage
from habitus.behavior.tree import BehaviorTree
from habitus.behavior.tree.dirty_days import DirtyDayLog
from habitus.conditions import DayTypeCalendar
from habitus.config import HabitusConfig
from habitus.foundation.observability import Observer
from habitus.infrastructure.store.contracts import LockStore
from habitus.model_client import StructuredChatClient
from habitus.runtime.behavior import BehaviorRuntimeComponents, behavior_domain_configs, retry_stage_of
from habitus.runtime.conditions import SharedCalendar, local_calendar
from habitus.runtime.daytime_log import daytime_log_of
from habitus.runtime.foresight_feedback import FeedbackLog
from habitus.runtime.foresight_said import said_log_of
from habitus.runtime.generation import Generation
from habitus.runtime.generation_gate import LaneGate
from habitus.runtime.generation_marks import GenerationMarks
from habitus.runtime.generation_report import GenerationReports
from habitus.runtime.generation_runner import GenerationRunner, GenerationSettings
from habitus.runtime.generation_trace import ModelCallTracer, SpanBackend, SpanSink
from habitus.runtime.generation_vocabulary import VocabularyCounter
from habitus.runtime.generation_weights import LaneWeights, gate_rules, scene_branch_root, weights_config
from habitus.runtime.habit_cards import HabitCards
from habitus.runtime.lease import Lease
from habitus.runtime.lifecycle_retry import retry_ledger
from habitus.runtime.model_queue import ModelQueue, ModelQueueState, QueueJournal, QueueSettings
from habitus.runtime.model_queue_worker import ModelQueueWorker
from habitus.runtime.pipeline import ScenePipeline
from habitus.runtime.relation_cards import RelationCards
from habitus.runtime.scene_lock import SceneWriteLock
from habitus.runtime.scene_step import SceneStep
from habitus.runtime.scene_vocabulary import VocabularyCatalog, kind_resolution
from habitus.runtime.unsealed import unreduced_gaps
from habitus.scene.concepts.store import ConceptStore
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.store import WeightStore
from habitus.series.reader import SeriesReader
from habitus.temporal import Rulers


def build_scene_step(
    config: HabitusConfig,
    *,
    root: Path,
    behavior_tree: BehaviorTree,
    kind_store: BehaviorKindStore,
    calendar: DayTypeCalendar | None = None,
) -> SceneStep | None:
    """一支的语义树（换代里语义树那一段），住 ``root``（``scene_branch_root``）；``config.scene.enabled`` 关着就是 None。
    ``calendar`` 是组合根建好、两支与预测层共用的那一份（不给就自己建）。语义树的时刻由换代交进来，这里不收时钟。"""

    if not config.scene.enabled:
        return None
    return SceneStep(
        behavior_tree=behavior_tree,
        catalog=VocabularyCatalog(kind_store),
        concepts=ConceptStore(root),
        calendar=calendar if calendar is not None else local_calendar(config),
        rulers=rhythm_rulers(config),
    )


def rhythm_rulers(config: HabitusConfig) -> Rulers:
    """算时间规律（复现）的尺子只认 ``config.temporal``（裁定 59）；时段读数与密度只看最近 ``temporal.recent_days`` 个发生日（裁定 57）。"""

    temporal = config.temporal
    return Rulers(
        slot_minutes=temporal.slot_minutes,
        merge_window_seconds=temporal.merge_window_seconds,
        pool_half_width=temporal.pool_half_width,
        shrink_slot_to_pool=temporal.shrink_slot_to_pool,
        shrink_pool_to_all_day=temporal.shrink_pool_to_all_day,
        recent=temporal.recent_days,
    )


def build_generation(
    config: HabitusConfig,
    *,
    behavior_tree: BehaviorTree,
    scene: SceneStep,
    kind_store: BehaviorKindStore,
    closed_days: Callable[[], Iterable[date]],
    marks: GenerationMarks,
    clock: Callable[[], datetime] | None = None,
    dirty_days: DirtyDayLog | None = None,
    retry: RetryStage | None = None,
    scene_lock: SceneWriteLock | None = None,
    closed_at: Callable[[date], datetime | None] | None = None,
    unreduced_gaps: Callable[[date], int] | None = None,
    queue: ModelQueueState | None = None,
) -> Generation:
    """一支的换代的串法（``runtime.generation``；没有模型调用）：读这一支的树、脏日、词表在用状态，与这一支的队列共用一面
    （``queue``）；触发还要看这一支没有开头早于今天、还没归约的空判断（``unreduced_gaps``）。"""

    return Generation(
        behavior_tree=behavior_tree,
        series=SeriesReader(
            behavior_tree,
            () if dirty_days is None else (dirty_days,),
            name="generation",
            kinds=kind_resolution(kind_store),
        ),
        scene=scene,
        zone=config.locale.zone(),
        # 每一代开头重读放假数据（节假日在换代时判断）；两支与预测层读的是同一份，换了一起换
        refresh_calendar=scene.calendar.refresh if isinstance(scene.calendar, SharedCalendar) else None,
        closed_days=closed_days,
        vocabulary=VocabularyCounter(kind_store, kind_store.config, zone=config.locale.zone()),
        marks=marks,
        clock=clock,
        retry=retry,
        queue_owed=None if queue is None else queue.owed_now,
        scene_lock=scene_lock,
        generating=None if queue is None else queue.set_generating,
        closed_at=closed_at,
        unreduced_gaps=unreduced_gaps,
        habits=habit_cards(config, kind_store.lane.value),
        weights=lane_weights(config, kind_store.lane.value),
        relation_cards=relation_cards(config, kind_store.lane.value),
        gate=lane_gate(config, kind_store.lane.value),
        lane=kind_store.lane.value,  # 是哪一支：记在 span 与报告上
    )


def foresight_wired(config: HabitusConfig, lane: str) -> bool:
    """换代接不接预测层的文件（白天判的文件、"说了"的流水）：预测层开着、而且是会话一支（物理一支不说话）。算权重表、
    提醒表两步都按这一个条件（裁定 130）。"""

    return config.foresight.enabled and lane == Lane.SESSION.value


def lane_weights(config: HabitusConfig, lane: str) -> LaneWeights:
    """一支的权重表：存在这一支的语义树根下（``<scene_root>/<lane>/weights/<lane>/``），最晚一代之外留
    ``lifecycle.fallback_generations`` 代（预测层开启的会话一支至少保留 ``FEEDBACK_REPLAY_DAYS + 1`` 代备用表以支撑
    24h 补证窗回放）。接了预测层的会话一支另接"说了"的流水与显式反馈审计流水（出口写、这里读），标出被提醒才做的（裁定 130、P7a）。"""

    from habitus.runtime.generation_gate import FEEDBACK_REPLAY_DAYS

    wired = foresight_wired(config, lane)
    kept_fallback = (
        max(config.lifecycle.fallback_generations, FEEDBACK_REPLAY_DAYS + 1)
        if wired
        else config.lifecycle.fallback_generations
    )
    store = WeightStore(scene_branch_root(config, lane), lane=lane, fallback_generations=kept_fallback)
    said = said_log_of(config, lane) if wired else None
    feedback = FeedbackLog(said.root, lane=lane) if said is not None else None
    return LaneWeights(store, weights_config(config), said=said, feedback=feedback)


def lane_gate(config: HabitusConfig, lane: str) -> LaneGate:
    """一支的提醒表（裁定 128）：记录存在这一支的语义树根下（``<scene_root>/<lane>/gate/<lane>/``），和权重表读同一个根；
    门禁的规矩从 ``scene.gate`` 抄。接了预测层的会话一支另接白天判的文件（``<foresight_root>/<lane>/gate/``，这一步
    顺带对账）、"说了"的流水（``<foresight_root>/<lane>/said/``）和显式反馈审计流水（``<foresight_root>/<lane>/feedback/``，
    出口写、这里读，裁定 129、130、P7a）。记录和白天的文件由换代在这一代写成以后按 ``scene.generation_kept_days`` 清
    （裁定 122）；流水不清（裁定 130）。"""

    root = scene_branch_root(config, lane)
    wired = foresight_wired(config, lane)
    said = said_log_of(config, lane) if wired else None
    feedback = FeedbackLog(said.root, lane=lane) if said is not None else None
    return LaneGate(
        WeightStore(root, lane=lane, fallback_generations=config.lifecycle.fallback_generations),
        GateStore(root, lane=lane),
        weights_config(config),
        gate_rules(config),
        daytime=daytime_log_of(config, lane) if wired else None,
        said=said,
        feedback=feedback,
    )


def relation_cards(config: HabitusConfig, lane: str) -> RelationCards:
    """一支的关系卡片（``habitus/relations/<支>/``，只做记录）：目录子项与单个文件的上限沿用习惯卡片那一组；两边各列几样、
    出现过几段才列从 ``scene.weights`` 抄。"""

    domain = behavior_domain_configs(config.behavior)
    weights = config.scene.weights
    return RelationCards(
        config.tree_root,
        lane=lane,
        max_children=domain.tree.max_children_per_directory,
        max_bytes=domain.document.max_encoded_bytes,
        signals=weights.card_signals,
        min_segments=weights.card_min_segments,
    )


def habit_cards(config: HabitusConfig, lane: str) -> HabitCards:
    """一支的习惯卡片（``habitus/habits/<支>/``，裁定 113）：只做记录，目录子项与单个文件的上限沿用事件与空白那一组
    （``behavior.tree_max_children_per_directory``、``behavior.document_max_encoded_bytes``），不另设。"""

    domain = behavior_domain_configs(config.behavior)
    return HabitCards(
        config.tree_root,
        lane=lane,
        max_children=domain.tree.max_children_per_directory,
        max_bytes=domain.document.max_encoded_bytes,
    )


def assemble_branch(
    config: HabitusConfig,
    *,
    branch: BehaviorRuntimeComponents,
    calendar: DayTypeCalendar | None,
    structured_chat: StructuredChatClient,
    marks: GenerationMarks,
    spans: SpanSink,
    lock_store: LockStore,
    observer: Observer,
) -> ScenePipeline | None:
    """组合根的那一段，一支一份（裁定 102：两条独立管线）：这一支的语义树 + 换代（那一眼由这一支的归约循环带动）+ 模型队列。
    根、锁、租约、完成标记、重试账、队列状态都是这一支的，重试的堆只编排这一支的。"""

    lane = branch.lane.value
    root = scene_branch_root(config, lane)
    scene_lock = scene_write_lock(config, root, lock_store)
    scene = build_scene_step(
        config, root=root, behavior_tree=branch.tree, calendar=calendar, kind_store=branch.kind_store
    )
    if scene is None:
        return None
    runner = branch.reduction_runner
    retry = retry_stage_of((branch,))
    state = ModelQueueState(structured_chat.client.breaker)
    generation = build_generation(
        config,
        behavior_tree=branch.tree,
        scene=scene,
        kind_store=branch.kind_store,
        closed_days=runner.closed_days,
        marks=marks,
        dirty_days=runner.dirty_days,
        retry=retry,
        scene_lock=scene_lock,
        closed_at=lambda day: _closed_at(runner.day_ledger.state().closed.get(day)),
        unreduced_gaps=lambda cutoff: unreduced_gaps(
            branch.judgements, runner.ledger, cutoff=cutoff, zone=config.locale.zone()
        ),
        queue=state,
    )
    look = build_generation_runner(config, generation, root=root, spans=spans, observer=observer)
    queue = build_model_queue(
        config, root=root, scene=scene, generation=generation, branch=branch, state=state, retry=retry,
        spans=spans, lock_store=lock_store, observer=observer, scene_lock=scene_lock,
    )  # fmt: skip
    return ScenePipeline(behavior=branch, scene=scene, generation=look, queue=queue)


def build_model_queue_worker(
    config: HabitusConfig, pipelines: tuple[ScenePipeline, ...], *, observer: Observer | None = None
) -> ModelQueueWorker:
    """两支共用的模型队列 worker（worker 不翻倍）：每一轮按支依次（会话在前）做各支的队列。一支的失败、锁忙、退避只算这一支的。"""

    return ModelQueueWorker(
        tuple(item.queue for item in pipelines),
        shutdown_timeout_seconds=config.scene.model_queue_shutdown_timeout_seconds,
        observer=observer,
    )


def build_model_queue(
    config: HabitusConfig,
    *,
    root: Path,
    scene: SceneStep,
    generation: Generation,
    branch: BehaviorRuntimeComponents,
    state: ModelQueueState,
    retry: RetryStage | None,
    spans: SpanSink | None,
    lock_store: LockStore,
    observer: Observer | None = None,
    clock: Callable[[], datetime] | None = None,
    scene_lock: SceneWriteLock | None = None,
) -> ModelQueue:
    """一支的模型队列：与这一支的换代读同一棵行为树、同一份语义树存储、同一个重试堆编排；"已封口的日子的活
    能不能做"问这一支的换代（``Generation.sealed_day``）。序列读者是它自己的一份（读者名 ``model_queue``，脏日水位各记各的）；
    队列租约与语义树写锁不同键、都由这一支的根派生，租期与续约间隔共用 ``scene.generation_lease_*`` 那两个数。"""

    runner = branch.reduction_runner
    scene_config = config.scene
    return ModelQueue(
        scene=scene,
        series=SeriesReader(
            branch.tree,
            () if runner.dirty_days is None else (runner.dirty_days,),
            name="model_queue",
            kinds=kind_resolution(branch.kind_store),
        ),
        today=generation.today,
        sealed_day=generation.sealed_day,
        # 账的主人带支（生命周期按主人清两支的重试账）
        retries=retry_ledger(
            root, owner=f"model-queue-{branch.lane.value}", config=config.lifecycle.retry, clock=clock
        ),
        lease=Lease(
            lock_store,
            model_queue_lease_key(root),
            ttl_seconds=scene_config.generation_lease_ttl_seconds,
            heartbeat_seconds=scene_config.generation_heartbeat_seconds,
        ),
        state=state,
        scene_lock=scene_lock,
        marks=generation.marks,
        retry=retry,
        settings=model_queue_settings(config),
        spans=spans,
        journal=QueueJournal(root / "model_queue", artifact_root=root, zone=config.locale.zone()),
        observer=observer,
        clock=clock,
        lane=branch.lane.value,
    )


def model_queue_settings(config: HabitusConfig) -> QueueSettings:
    scene = config.scene
    return QueueSettings(
        poll_seconds=scene.model_queue_poll_seconds,
        warning_items=scene.model_queue_backlog_warning_items,
        warning_wait_seconds=scene.model_queue_backlog_warning_seconds,
        kept_days=scene.generation_kept_days,
    )


def _closed_at(stamp: str | None) -> datetime | None:
    """定稿日账上那一天的定稿时刻（ISO 文本）；没有或认不出是 None。"""

    if stamp is None:
        return None
    try:
        parsed = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return parsed if parsed.utcoffset() is not None else None


def generation_marks(root: Path) -> GenerationMarks:
    """一支换代的完成标记（``<这一支的根>/generation/<日子>.json``）。组合根一支建一份：换代写它，换代与模型队列读它。"""

    return GenerationMarks(root / "generation", artifact_root=root)


def scene_write_lock(config: HabitusConfig, root: Path, lock_store: LockStore) -> SceneWriteLock:
    """一支的语义树写锁：这一支换代的语义树一步整步持有，这一支的模型队列写语义树的每一项在它里面、调模型的那几段除外。
    同一支的换代与队列共用这一个实例；租期与续租间隔是两把锁共用的那两个数。"""

    return SceneWriteLock(
        Lease(
            lock_store,
            scene_write_lock_key(root),
            ttl_seconds=config.scene.generation_lease_ttl_seconds,
            heartbeat_seconds=config.scene.generation_heartbeat_seconds,
        )
    )


def scene_write_lock_key(root: Path) -> str:
    """语义树写锁的键：由这一支的语义树根派生，换代的语义树一步与同一支模型队列的落盘互斥；两支不同键。"""

    digest = hashlib.sha256(str(root.expanduser().absolute()).encode("utf-8")).hexdigest()[:24]
    return f"scene:generation:{digest}"


def model_queue_lease_key(root: Path) -> str:
    """队列租约的键：由这一支的语义树根派生（与语义树写锁不同键），同一个根同一时刻只有一个进程在做这一支队列的活。"""

    digest = hashlib.sha256(str(root.expanduser().absolute()).encode("utf-8")).hexdigest()[:24]
    return f"scene:model-queue:{digest}"


def generation_settings(config: HabitusConfig) -> GenerationSettings:
    scene = config.scene
    return GenerationSettings(
        kept_days=scene.generation_kept_days,
        retry_base_seconds=scene.generation_retry_base_seconds,
        retry_max_seconds=scene.generation_retry_max_seconds,
    )


def span_sink(backend: SpanBackend | None = None) -> SpanSink:
    """一支换代与模型队列的 span 交给谁：``backend`` 是 OTel 那一侧（不落本地文件）；队列一项调了几次模型由它数。"""

    return SpanSink(backend)


def model_tracer(metrics: Observer) -> Observer:
    """观测后端：调用链上有 span 时（模型队列的一项），每一次模型调用补一个 ``model.call`` 子 span，按（队列的那一类, 触点）计数
    进指标。"""

    return ModelCallTracer(metrics=metrics)


def build_generation_runner(
    config: HabitusConfig,
    generation: Generation,
    *,
    root: Path,
    spans: SpanSink,
    observer: Observer | None = None,
) -> GenerationRunner:
    """一支换代的那一眼：连续定稿到昨天、没有开头早于今天的未归约空判断，就做今天这一代。这一支的归约循环每一轮调它。
    报告写在这一支的根下。"""

    return GenerationRunner(
        generation,
        settings=generation_settings(config),
        reports=GenerationReports(
            root / "generation" / "reports",
            artifact_root=root,
            lane=generation.lane,
        ),
        spans=spans,
        observer=observer,
    )


__all__ = [
    "assemble_branch",
    "build_generation",
    "build_generation_runner",
    "build_model_queue",
    "build_model_queue_worker",
    "build_scene_step",
    "foresight_wired",
    "generation_marks",
    "generation_settings",
    "habit_cards",
    "lane_gate",
    "lane_weights",
    "model_queue_lease_key",
    "model_queue_settings",
    "model_tracer",
    "relation_cards",
    "scene_write_lock_key",
    "span_sink",
]
