"""行为管线在组合根的组装。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from habitus.behavior.document import BehaviorDocumentConfig
from habitus.behavior.fusion import BehaviorFusionReceiptStore, BehaviorJudgementStore
from habitus.behavior.fusion.config import FUSION_CONTEXT_LOOKBACK_SECONDS, BehaviorFusionConfig
from habitus.behavior.fusion.coverage import BehaviorCoverageIndex
from habitus.behavior.fusion.lanes.physical import (
    PhysicalLane,
    PhysicalLaneConfig,
    PhysicalSegmentLedger,
    PhysicalSegmentRecorder,
    UnitOutcome,
    parse_delivery,
)
from habitus.behavior.fusion.lanes.session import (
    SessionLane,
    SessionLaneConfig,
    SessionTurnDescriber,
    SessionTurnRecorder,
    TurnHandler,
)
from habitus.behavior.kinds.config import BehaviorKindConfig
from habitus.behavior.kinds.ids import Lane
from habitus.behavior.kinds.pick.picker import WordPicker
from habitus.behavior.kinds.store import BehaviorKindStore
from habitus.behavior.observation import BehaviorObservationStore
from habitus.behavior.observation.config import BehaviorObservationConfig
from habitus.behavior.reduction import (
    DEFAULT_SWEEP_LOCK_TTL_SECONDS,
    BehaviorReductionBusyError,
    BehaviorReductionLedger,
    BehaviorReductionRunner,
)
from habitus.behavior.reduction.failed import ChainHandler, FailedChains
from habitus.behavior.reduction.kinds_step import KindStamping
from habitus.behavior.retry import Reduction, RetryBacklogStore, RetryBranch, RetryHandler, RetryKind, RetryStage
from habitus.behavior.tree import BehaviorTree
from habitus.behavior.tree.config import BehaviorTreeConfig, BehaviorWriteConfig
from habitus.behavior.tree.dirty_days import DirtyDayLog
from habitus.conditions import DayTypeCalendar
from habitus.config import BehaviorConfig, HabitusConfig
from habitus.config.loader import construct_overrides
from habitus.foundation.observability import NullObserver, ObservationEvent, Observer, observe_operation
from habitus.infrastructure.store.contracts.lock import LockStore
from habitus.model_client import MODEL_UNAVAILABLE, ModelUnreachable, StructuredChatClient
from habitus.runtime.behavior_kinds import vocabulary_picker, vocabulary_store
from habitus.runtime.daytime_gate import build_daytime_gate
from habitus.runtime.foresight_outlet import ReminderOutlet
from habitus.runtime.pick_records import session_pick_ports
from habitus.runtime.session_lane import SessionPicks, build_session_reminders
from habitus.runtime.unsealed import WordedFromJudgements


@dataclass(frozen=True)
class BehaviorRuntimeComponents:
    """一条 lane 这一支的全部已组装部件：它自己的存储、融合、归约、树视图与词表。"""

    lane: Lane

    observations: BehaviorObservationStore
    judgements: BehaviorJudgementStore
    receipts: BehaviorFusionReceiptStore
    coverage: BehaviorCoverageIndex
    tree: BehaviorTree
    kind_store: BehaviorKindStore
    #: 这一支的选词器（会话一支注入会话 lane；物理一支给归约）。
    picker: WordPicker
    reduction_runner: BehaviorReductionRunner
    fusion: SessionLane | PhysicalLane
    #: 这一支重试的堆：会话 lane 放写成「没读懂」的轮，归约放失败的链。没开语义树就没有换代、没人来试，
    #: 不建堆（读不懂的只落「没读懂」）。
    retry_backlog: RetryBacklogStore | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "lane", Lane(self.lane))
        front_end = SessionLane if self.lane is Lane.SESSION else PhysicalLane
        if not isinstance(self.fusion, front_end):
            raise TypeError(f"behavior components fusion must be {front_end.__name__}")
        shared = (
            (self.reduction_runner.judgements, self.judgements, "reduction judgements"),
            (self.reduction_runner.observations, self.observations, "reduction observations"),
            (self.reduction_runner.receipts, self.receipts, "reduction receipts"),
            (self.reduction_runner.tree, self.tree, "reduction tree"),
            (self.reduction_runner.coverage, self.coverage, "coverage index (reduction)"),
            # 融合写、归约读的是同一套判断、回执、覆盖索引。
            (self.fusion.recorder.observations, self.observations, "fusion observations"),
            (self.fusion.recorder.judgements, self.judgements, "fusion judgements"),
            (self.fusion.recorder.receipts, self.receipts, "fusion receipts"),
            (self.fusion.recorder.coverage, self.coverage, "coverage index (fusion)"),
            # 回执按 receipt_id 加的路径锁要与树写入、归约同一个锁存储，不然两个写者各拿各的锁、互不相见。
            (self.receipts.lock_store, self.reduction_runner.lock_store, "lock store (receipts)"),
        )
        for actual, wanted, label in shared:
            if actual is not wanted:
                raise ValueError(f"behavior components must share one {label} instance")
        if self.tree.lane != self.lane.value:
            raise ValueError(f"behavior branch {self.lane.value} must read and write its own lane of the tree")
        if self.reduction_runner.kinds.lane is not self.lane or self.picker.vocabulary.lane is not self.lane:
            raise ValueError("a branch picks words from its own lane's vocabulary")
        if self.kind_store.lane is not self.lane:
            raise ValueError("a branch keeps its own lane's vocabulary state")
        # 一支在树外的全部存储（含词表文件）在同一个根下：哪一样指到别处，都是接到了另一支上。
        root = self.observations.root
        homes = (
            ("judgements", self.judgements.root),
            ("receipts", self.receipts.root),
            ("coverage", self.coverage.root),
            ("reduction ledger", self.reduction_runner.ledger.root.parent),
            ("vocabulary", self.kind_store.root),
        )
        if self.retry_backlog is not None:
            if self.retry_backlog.root != root:
                raise ValueError(f"behavior branch {self.lane.value} keeps its retry backlog outside its own root")
            fronts = [self.reduction_runner.failed_chains.backlog]
            if isinstance(self.fusion, SessionLane):
                fronts.append(self.fusion.backlog)
            if any(front is not self.retry_backlog for front in fronts):
                raise ValueError("behavior components must share one retry backlog instance")
        for label, home in homes:
            if home != root:
                raise ValueError(f"behavior branch {self.lane.value} keeps its {label} outside its own root")
        ledger = getattr(self.fusion.recorder, "ledger", None)
        if ledger is not None and ledger.root != root:
            raise ValueError(f"behavior branch {self.lane.value} keeps its segment ledger outside its own root")

    @property
    def physical_ledger(self) -> PhysicalSegmentLedger | None:
        """物理一支的小账（生命周期按补发跨度整日释放）；会话一支没有。"""

        return self.fusion.recorder.ledger if isinstance(self.fusion, PhysicalLane) else None


@dataclass(frozen=True)
class BehaviorBranches:
    """行为侧的两支：会话一支、物理一支，各是一套完整的 ``BehaviorRuntimeComponents``，不共用任何东西。"""

    session: BehaviorRuntimeComponents
    physical: BehaviorRuntimeComponents

    def __post_init__(self) -> None:
        for name, lane in (("session", Lane.SESSION), ("physical", Lane.PHYSICAL)):
            branch = getattr(self, name)
            if branch.lane is not lane:
                raise TypeError(f"behavior branch {name} must be the {lane.value} lane's components")
        if self.session.observations.root == self.physical.observations.root:
            raise ValueError("the two behavior branches must not share one observations root")
        # 一棵树、两个视图：树根相同，支不同
        if self.session.tree is self.physical.tree or self.session.tree.lane == self.physical.tree.lane:
            raise ValueError("the two behavior branches must use different lane views of the tree")
        if self.session.tree.root != self.physical.tree.root:
            raise ValueError("the two behavior branches must use one habitus tree")

    def __iter__(self) -> Iterator[BehaviorRuntimeComponents]:
        return iter((self.session, self.physical))

    def of(self, lane: Lane | str) -> BehaviorRuntimeComponents:
        return self.session if Lane(lane) is Lane.SESSION else self.physical

    @property
    def session_lane(self) -> SessionLane:
        """会话那一支的融合前端（接成会话源的消费者用）。"""

        lane = self.session.fusion
        if not isinstance(lane, SessionLane):  # 由 ``BehaviorRuntimeComponents`` 的构造保证；这里只是给类型检查看
            raise TypeError("the session branch must carry the session lane")
        return lane

    @property
    def physical_lane(self) -> PhysicalLane:
        """物理那一支的融合前端（Runtime 的交付正门用）。"""

        lane = self.physical.fusion
        if not isinstance(lane, PhysicalLane):  # 同上
            raise TypeError("the physical branch must carry the physical lane")
        return lane


class LaneObserver:
    """给一支发出的观测事件都标上 lane（行为侧一支、下游一条管线各包一层：两支的事件、指标同名，不带就分不出、还会互相盖掉）。"""

    def __init__(self, observer: Observer, lane: Lane) -> None:
        self._observer = observer
        self._lane = lane.value

    def record(self, event: ObservationEvent) -> None:
        self._observer.record(replace(event, attributes={**event.attributes, "lane": self._lane}))


@dataclass(frozen=True)
class BehaviorDomainConfigs:
    """``config.behavior`` 里写了的覆盖项换算成的各份领域配置；没写的取领域默认值。"""

    observation: BehaviorObservationConfig
    fusion: BehaviorFusionConfig
    tree: BehaviorTreeConfig
    document: BehaviorDocumentConfig
    write: BehaviorWriteConfig
    kinds: BehaviorKindConfig
    session: SessionLaneConfig
    physical: PhysicalLaneConfig


def behavior_domain_configs(behavior: BehaviorConfig) -> BehaviorDomainConfigs:
    """值域只由领域配置校验（配置层只查类型）；拒了报的是配置键（``config.behavior.kinds_active_cap``）。"""

    def domain[T](factory: Callable[..., T], prefix: str) -> T:
        return construct_overrides(factory, behavior.overrides_for(prefix), path="config.behavior", prefix=prefix)

    return BehaviorDomainConfigs(
        observation=domain(BehaviorObservationConfig, "observation_"),
        fusion=domain(BehaviorFusionConfig, "fusion_"),
        tree=domain(BehaviorTreeConfig, "tree_"),
        document=domain(BehaviorDocumentConfig, "document_"),
        write=domain(BehaviorWriteConfig, "write_"),
        kinds=domain(BehaviorKindConfig, "kinds_"),
        session=domain(SessionLaneConfig, "session_"),
        physical=domain(PhysicalLaneConfig, "physical_"),
    )


def vocabulary_stores(config: HabitusConfig, lock_store: LockStore) -> dict[Lane, BehaviorKindStore]:
    """两支的词表状态（行为侧开着才有，关着是空的）：组合根在行为侧之前造，提醒出口按它们取类名，再原样交给行为侧的装配。
    构造不碰盘。"""

    if not config.behavior.enabled:
        return {}
    domain = behavior_domain_configs(config.behavior)
    return {
        lane: vocabulary_store(lane, config.behavior_root / lane.value, domain, lock_store)
        for lane in (Lane.SESSION, Lane.PHYSICAL)
    }


def build_behavior_components(
    config: HabitusConfig,
    *,
    structured_chat: StructuredChatClient,
    lock_store: LockStore,
    observer: Observer | None = None,
    clock: Callable[[], datetime] | None = None,
    source_settled: Callable[[str], bool] | None = None,
    calendar: DayTypeCalendar | None,
    kind_stores: Mapping[Lane, BehaviorKindStore],
    outlet: ReminderOutlet | None,
) -> BehaviorBranches | None:
    """组装行为管线的两支；``primary_subject`` 未配置时返回 None（行为侧未启用）。"""

    if not config.behavior.enabled:
        return None

    def branch(lane: Lane) -> BehaviorRuntimeComponents:
        return _build_branch(
            config,
            lane,
            structured_chat=structured_chat,
            lock_store=lock_store,
            observer=observer,
            clock=clock,
            source_settled=source_settled,
            calendar=calendar,
            kind_store=kind_stores[lane],
            outlet=outlet,
        )

    return BehaviorBranches(session=branch(Lane.SESSION), physical=branch(Lane.PHYSICAL))


def _build_branch(
    config: HabitusConfig,
    lane: Lane,
    *,
    structured_chat: StructuredChatClient,
    lock_store: LockStore,
    observer: Observer | None,
    clock: Callable[[], datetime] | None,
    source_settled: Callable[[str], bool] | None = None,
    calendar: DayTypeCalendar | None,
    kind_store: BehaviorKindStore,
    outlet: ReminderOutlet | None,
) -> BehaviorRuntimeComponents:
    """一条 lane 的那一支。全部存储传这一支的根（各存储按自己的契约派生子路径，传子目录会造成
    目录二次嵌套与锁键漂移）；事件与空白在 habitus 树里这一支的视图下；归约的 sweep 锁按支派生，两支互不相抢。"""

    behavior_config = config.behavior
    domain = behavior_domain_configs(behavior_config)
    root = config.behavior_root / lane.value
    # 这一支发出的每条观测事件都带上是哪一支：两支的事件、指标同名，不带就分不出、还会互相盖掉。
    observer = None if observer is None else LaneObserver(observer, lane)
    # 存储的容量闸从 Config 边界进来；没写的是各领域配置的默认值
    observations = BehaviorObservationStore(root, config=domain.observation)
    judgements = BehaviorJudgementStore(root, config=domain.fusion)
    receipts = BehaviorFusionReceiptStore(root, lock_store=lock_store, config=domain.fusion)
    # 一份覆盖索引两处共用：融合写、归约读——各自实例化会按不同窗口口径回答"处理过没有"。
    coverage = BehaviorCoverageIndex(
        root,
        window_days=behavior_config.coverage_window_days,
        settled=source_settled if lane is Lane.SESSION else None,
    )
    tree = BehaviorTree(config.tree_root, lane=lane.value, tree_config=domain.tree, document_config=domain.document)
    reduction_ledger = BehaviorReductionLedger(root / "reduction")
    ports = session_pick_ports(lane, root, WordedFromJudgements(judgements, reduction_ledger), tree, config, domain)
    picker = vocabulary_picker(structured_chat, lane, kind_store, domain, ports=ports, zone=config.locale.zone())
    # 重试的堆只在有换代时建（换代随语义树开）：没人来试的堆只会一直满着
    backlog = RetryBacklogStore(root, max_items=behavior_config.retry_backlog_max) if config.scene.enabled else None
    reduction_runner = _reduction_runner(
        config, lane, domain, root, judgements=judgements, observations=observations, receipts=receipts, tree=tree,
        coverage=coverage, lock_store=lock_store, picker=picker, ledger=reduction_ledger, backlog=backlog, clock=clock,
        observer=observer,
    )  # fmt: skip
    fusion = _fusion(
        config, lane, domain, root, structured_chat=structured_chat, observations=observations, judgements=judgements,
        receipts=receipts, coverage=coverage, picker=picker, kind_store=kind_store, tree=tree, backlog=backlog,
        calendar=calendar, ledger=reduction_ledger, outlet=outlet, clock=clock,
    )  # fmt: skip
    return BehaviorRuntimeComponents(
        lane=lane,
        observations=observations,
        judgements=judgements,
        receipts=receipts,
        coverage=coverage,
        tree=tree,
        kind_store=kind_store,
        picker=picker,
        reduction_runner=reduction_runner,
        fusion=fusion,
        retry_backlog=backlog,
    )


def _reduction_runner(
    config: HabitusConfig,
    lane: Lane,
    domain: BehaviorDomainConfigs,
    root: Path,
    *,
    judgements: BehaviorJudgementStore,
    observations: BehaviorObservationStore,
    receipts: BehaviorFusionReceiptStore,
    tree: BehaviorTree,
    coverage: BehaviorCoverageIndex,
    lock_store: LockStore,
    picker: WordPicker,
    ledger: BehaviorReductionLedger,
    backlog: RetryBacklogStore | None,
    clock: Callable[[], datetime] | None,
    observer: Observer | None,
) -> BehaviorReductionRunner:
    behavior_config = config.behavior
    context_lookback = (
        float(behavior_config.context_lookback_seconds)
        if behavior_config.context_lookback_seconds is not None
        else FUSION_CONTEXT_LOOKBACK_SECONDS
    )
    return BehaviorReductionRunner(
        judgements=judgements,
        observations=observations,
        receipts=receipts,
        tree=tree,
        lock_store=lock_store,
        # 会话一支的判断都带着选词结果（在 lane 里选好），归约对它不调模型；物理一支在这里选
        kinds=KindStamping(picker if lane is Lane.PHYSICAL else None, lane=lane),
        ledger=ledger,
        # 脏日日志只有换代、模型队列读序列时读（语义树开着才有换代；两支各一条管线、各记各的）
        dirty_days=DirtyDayLog(root / "reduction") if config.scene.enabled else None,
        failed_chains=FailedChains(judgements, ledger=ledger, clock=clock or _utc_now, backlog=backlog),
        clock=clock,
        context_lookback_seconds=context_lookback,
        # 会话 lane 的记录一送到就封口；物理 lane 仍等满窗口
        seal_on_arrival=lane is Lane.SESSION,
        write_config=domain.write,
        coverage=coverage,
        sweep_lock_ttl_seconds=(
            behavior_config.reduction_sweep_lock_ttl_seconds
            if behavior_config.reduction_sweep_lock_ttl_seconds is not None
            else DEFAULT_SWEEP_LOCK_TTL_SECONDS
        ),
        observer=observer,
    )


def _fusion(
    config: HabitusConfig,
    lane: Lane,
    domain: BehaviorDomainConfigs,
    root: Path,
    *,
    structured_chat: StructuredChatClient,
    observations: BehaviorObservationStore,
    judgements: BehaviorJudgementStore,
    receipts: BehaviorFusionReceiptStore,
    coverage: BehaviorCoverageIndex,
    picker: WordPicker,
    kind_store: BehaviorKindStore,
    tree: BehaviorTree,
    backlog: RetryBacklogStore | None,
    calendar: DayTypeCalendar | None,
    ledger: BehaviorReductionLedger,
    outlet: ReminderOutlet | None,
    clock: Callable[[], datetime] | None,
) -> SessionLane | PhysicalLane:
    behavior_config = config.behavior
    if lane is Lane.SESSION:
        recorder = SessionTurnRecorder(
            observations=observations,
            judgements=judgements,
            receipts=receipts,
            coverage=coverage,
            primary_subject=behavior_config.primary_subject,
            zone=config.locale.zone(),
            clock=clock or _utc_now,
        )
        return _session_lane(
            structured_chat, recorder, domain.session, picker=picker, kinds=kind_store, tree=tree, backlog=backlog,
            settings=config, calendar=calendar, ledger=ledger, outlet=outlet,
        )  # fmt: skip
    return PhysicalLane(
        PhysicalSegmentRecorder(
            observations=observations,
            judgements=judgements,
            receipts=receipts,
            coverage=coverage,
            ledger=PhysicalSegmentLedger(root),
            primary_subject=behavior_config.primary_subject,
            clock=clock or _utc_now,
            config=domain.physical,
        ),
        max_backfill_days=config.lifecycle.physical_max_backfill_days,
    )


def retry_stage_of(branches: Iterable[BehaviorRuntimeComponents]) -> RetryStage | None:
    """重试堆的编排（模型队列就近试、换代的重试收尾丢弃，共用这一份）：各支有重试堆的接进来——会话一支的
    会话轮交给会话 lane，两支的链交给各自的归约；一支都没有就是 None。"""

    found: list[RetryBranch] = []
    for branch in branches:
        if branch.retry_backlog is None:
            continue
        handlers: dict[RetryKind, RetryHandler] = {RetryKind.CHAIN: ChainHandler(branch.reduction_runner.failed_chains)}
        if isinstance(branch.fusion, SessionLane):
            handlers[RetryKind.TURN] = TurnHandler(branch.fusion)
        found.append(RetryBranch(branch.lane.value, branch.retry_backlog, handlers, _reduce(branch)))
    return RetryStage(found) if found else None


#: 重试段的归约碰到它就是模型用不了（与模型队列同一口径，``runtime.generation_result``）。
_UNREACHABLE: tuple[type[BaseException], ...] = (ModelUnreachable, *MODEL_UNAVAILABLE)


def _reduce(branch: BehaviorRuntimeComponents) -> Callable[[], Awaitable[Reduction]]:
    """就近重试里这一支的那一次归约：锁被另一进程拿着 = ``BUSY``（写回的项留着等下一次）；归类时模型
    用不了 = ``UNREACHABLE``（抛的、或归约自己吞了只在报告里记的；没补回的项留着等下一次）；别的异常是 bug，原样抛出。"""

    async def reduce() -> Reduction:
        try:
            report = await branch.reduction_runner.run_once()
        except BehaviorReductionBusyError:
            return Reduction.BUSY
        except _UNREACHABLE:
            return Reduction.UNREACHABLE
        return Reduction.UNREACHABLE if report.unavailable else Reduction.DONE

    return reduce


def deliver_physical(
    branches: BehaviorBranches,
    payload: object,
    *,
    observer: Observer | None = None,
) -> tuple[UnitOutcome, ...]:
    """物理 lane 的正门：上游的一份交付进来，校验、一段一条写成判断；返回每一段的去向。"""

    with observe_operation(observer or NullObserver(), "behavior", "physical_delivery") as attributes:
        lane = branches.physical_lane
        delivery = parse_delivery(payload, config=lane.recorder.config)
        outcomes = lane.consume(delivery)
        attributes.update(
            {
                "segments": len(delivery.segments),
                "gaps": len(delivery.gaps),
                **{
                    f"units_{name}": sum(1 for item in outcomes if item.disposition.value == name)
                    for name in sorted({item.disposition.value for item in outcomes})
                },
            }
        )
    return outcomes


def _session_lane(
    structured_chat: StructuredChatClient,
    recorder: SessionTurnRecorder,
    config: SessionLaneConfig,
    *,
    picker: WordPicker,
    kinds: BehaviorKindStore,
    tree: BehaviorTree,
    backlog: RetryBacklogStore | None,
    settings: HabitusConfig,
    calendar: DayTypeCalendar | None,
    ledger: BehaviorReductionLedger,
    outlet: ReminderOutlet | None,
) -> SessionLane:
    worded = WordedFromJudgements(recorder.judgements, ledger)
    daytime = build_daytime_gate(
        settings, calendar, tree=tree, kinds=kinds, unsealed=worded, outlet=outlet, clock=recorder.clock
    )
    return SessionLane(
        SessionTurnDescriber(structured_chat, zone=recorder.zone, config=config),
        recorder,
        picker=SessionPicks(picker),
        backlog=backlog,
        tree=tree,
        reminders=build_session_reminders(outlet),
        turn_recorded=daytime,
    )


def _utc_now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "BehaviorBranches",
    "BehaviorDomainConfigs",
    "BehaviorRuntimeComponents",
    "LaneObserver",
    "UnitOutcome",
    "behavior_domain_configs",
    "build_behavior_components",
    "deliver_physical",
    "vocabulary_stores",
]
