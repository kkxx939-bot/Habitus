"""归约写入层的编排：扫描 → 封口 → 定格（stage）→ 确定性落盘 → 消费账本。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from habitus.behavior.fusion.config import FUSION_CONTEXT_LOOKBACK_SECONDS
from habitus.behavior.fusion.coverage import BehaviorCoverageIndex
from habitus.behavior.fusion.receipt_store import BehaviorFusionReceiptStore
from habitus.behavior.fusion.store import BehaviorJudgementStore
from habitus.behavior.kinds.calls import CallFailure, call_failure
from habitus.behavior.model import BehaviorKind
from habitus.behavior.observation import BehaviorObservationStore
from habitus.behavior.reduction.checkpoint import CheckpointStore, document_days
from habitus.behavior.reduction.day_ledger import DayClosureLedger
from habitus.behavior.reduction.errors import BehaviorReductionBusyError, BehaviorReductionError
from habitus.behavior.reduction.failed import FailedChains
from habitus.behavior.reduction.kinds_step import KindStamping, KindStamps
from habitus.behavior.reduction.ledger import BehaviorReductionEntry, BehaviorReductionLedger
from habitus.behavior.reduction.pending import PendingJudgements, pending_judgements
from habitus.behavior.reduction.record import ReducibleJudgement
from habitus.behavior.reduction.sealing import arrival_horizon, seal_horizon, sealed_gaps, sealed_indexes
from habitus.behavior.reduction.stager import Failed, ReductionStager
from habitus.behavior.reduction.telemetry import (
    assembly_attributes,
    kind_attributes,
    publish_attributes,
    seal_attributes,
    stage_attributes,
)
from habitus.behavior.retry import RetryCause
from habitus.behavior.telemetry import OBSERVATION_CATEGORY
from habitus.behavior.tree import BehaviorTree
from habitus.behavior.tree.config import BehaviorWriteConfig
from habitus.behavior.tree.dirty_days import DirtyDayLog
from habitus.behavior.tree.writer import BehaviorDocumentWriter
from habitus.foundation.observability import NullObserver, Observer, observe_operation
from habitus.infrastructure.store.contracts.lock import LockStore
from habitus.infrastructure.store.contracts.path_lock import LeaseGuard, PathLock
from habitus.infrastructure.tree.lock_key import root_lock_prefix

# sweep 锁的默认租约时长；实际值由 ``Config.behavior.reduction_sweep_lock_ttl_seconds`` 注入。
# 大批回填时单篇 publish 可能被文件系统卡住很久、需要更长的租约，所以它是运维参数而不是常量。
DEFAULT_SWEEP_LOCK_TTL_SECONDS = 600


@dataclass(frozen=True)
class BehaviorReductionReport:
    """一轮 sweep 的可观测结果；数字与信号，不含语义。"""

    replayed_documents: int
    published_occurrences: int
    published_gaps: int
    chains_pending: int
    dropped_edges: tuple[str, ...]
    # 词表侧的事件与信号（新建/命中/过期/降级），与归约本身的丢边、隔离分开列——面板数"异常"时
    # 不把"新建了一个 kind"这种正常事件数进去。
    kind_signals: tuple[str, ...] = ()
    #: 这一轮因为模型整个用不了、换成「错误」放一边的链（就近重试据它判这一支归约时模型用不了、没补回的项留到下一轮）。
    unavailable: int = 0
    #: 这一轮拦住的我们自己的 bug（归类抛了模型之外的异常）：常驻节拍把它挂到健康面，当场报出。
    bugs: tuple[str, ...] = ()


@dataclass(frozen=True)
class PinnedFrontier:
    """封口视界被某份观测钉住：哪份交付（``source_id``）、从哪一刻起（它的观测可用的那一刻）。"""

    source_id: str
    since: datetime


@dataclass(frozen=True)
class _Sealed:
    horizon: datetime
    ready_indexes: tuple[int, ...]
    ready_gaps: tuple[ReducibleJudgement, ...]
    unsealed_days: frozenset[date]


def _never_reminded(kind_token: str, started_at: datetime) -> bool:
    return False


class BehaviorReductionRunner:
    """一支的归约写入层；同一棵 habitus 树的写入方必须共享 LockStore。"""

    def __init__(
        self,
        *,
        judgements: BehaviorJudgementStore,
        observations: BehaviorObservationStore,
        receipts: BehaviorFusionReceiptStore,
        tree: BehaviorTree,
        lock_store: LockStore,
        kinds: KindStamping,
        ledger: BehaviorReductionLedger,
        clock: Callable[[], datetime] | None = None,
        context_lookback_seconds: float = FUSION_CONTEXT_LOOKBACK_SECONDS,
        seal_on_arrival: bool = False,
        write_config: BehaviorWriteConfig | None = None,
        coverage: BehaviorCoverageIndex | None = None,
        sweep_lock_ttl_seconds: int = DEFAULT_SWEEP_LOCK_TTL_SECONDS,
        observer: Observer | None = None,
        reminded: Callable[[str, datetime], bool] | None = None,
        dirty_days: DirtyDayLog | None = None,
        failed_chains: FailedChains,
    ) -> None:
        """``context_lookback_seconds`` 必须与融合 runner 实际使用的值一致（同一配置源）——融合"还能续"与归约"已封口"是同一个窗口的两面，各配一个数会静默分叉。"""

        if context_lookback_seconds <= 0:
            raise ValueError("context_lookback_seconds must be a positive number")
        self.judgements = judgements
        self.observations = observations
        self.receipts = receipts
        self.tree = tree
        self.lock_store = lock_store
        if not 60 <= sweep_lock_ttl_seconds <= 86_400:
            raise ValueError("sweep_lock_ttl_seconds must be an integer between 60 and 86400")
        self.sweep_lock_ttl_seconds = sweep_lock_ttl_seconds
        self.kinds = kinds
        self.ledger = ledger
        #: 改树改到的日子记一笔增量，按天缓存的读侧据此只重读变过的日子；全仓只有这里记。
        #: 没开语义树的支不给，不记——没人截，记了只会一直长。
        self.dirty_days = dirty_days
        if failed_chains.judgements is not judgements or failed_chains.ledger is not ledger:
            raise ValueError("failed chains must set aside judgements from the runner's own store and ledger")
        self.failed_chains = failed_chains
        self.clock = clock or (lambda: datetime.now(UTC))
        self.context_lookback_seconds = float(context_lookback_seconds)
        self.seal_on_arrival = seal_on_arrival
        #: 发布文档时写锁的租约（``BehaviorDocumentWriter``）；没给取领域默认值。
        self.write_config = write_config
        self.coverage = coverage or BehaviorCoverageIndex(observations.root)
        self._path_lock = PathLock(lock_store)
        # 一支一把 sweep 锁（一轮同时写事件和空白，不按类分）：两支共用一棵树，按树根派生再接上支
        self._sweep_lock_key = f"{root_lock_prefix('behavior-reduction', tree.root)}:{tree.lane}"
        self.observer: Observer = observer or NullObserver()
        self.reminded: Callable[[str, datetime], bool] = reminded if reminded is not None else _never_reminded
        #: 最近一轮认出的"封口视界被哪几份观测钉住"（按钉住的时刻排，没有是空），健康面读它。
        self.pinned: tuple[PinnedFrontier, ...] = ()
        self._build_collaborators()

    def _build_collaborators(self) -> None:
        root = self.ledger.root
        self.checkpoints = CheckpointStore(root)
        self.day_ledger = DayClosureLedger(root, tree=self.tree, now=self._now)
        self.stager = ReductionStager(tree=self.tree, observations=self.observations, checkpoints=self.checkpoints)

    def attach_reminder_lookup(self, lookup: Callable[[str, datetime], bool]) -> None:
        """组合根把"有没有被提醒过"的查法接进来（现在没有调用方）。"""

        self.reminded = lookup

    async def run_once(self) -> BehaviorReductionReport:
        """执行一轮归约；先重放遗留检查点，再归约新封口的链与空白段。"""

        with ExitStack() as held:
            guard = self._hold_sweep_lock(held)
            with observe_operation(self.observer, OBSERVATION_CATEGORY, "reduction_sweep") as attributes:
                report = await self._run_locked(guard)
                attributes.update(
                    replayed_documents=report.replayed_documents,
                    published_occurrences=report.published_occurrences,
                    published_gaps=report.published_gaps,
                    chains_pending=report.chains_pending,
                    notes=len(report.dropped_edges),
                    kind_signals=len(report.kind_signals),
                )
                return report

    async def _run_locked(self, guard: LeaseGuard) -> BehaviorReductionReport:
        self._kind_signals: list[str] = []
        self._sweep_signals: list[str] = []
        self._bugs: list[str] = []
        with observe_operation(self.observer, OBSERVATION_CATEGORY, "reduction_replay") as attributes:
            replayed, replayed_days = self.checkpoints.replay(
                lambda checkpoint: self._publish_checkpoint(checkpoint, guard)
            )
            attributes.update(replayed_documents=replayed, touched_days=len(replayed_days))
        if replayed_days or self.checkpoints.exists():
            # 重放已全部落树：先记脏日，再立刻清检查点。
            self._record_dirty(replayed_days)
            self.checkpoints.clear(guard)
        now = self._now()
        # 以下每一段在大批量下都可能跑很久且不写任何东西，可能把租约耗死；因此每段边界都续，长循环内部按条数续。
        guard.checkpoint()
        with observe_operation(self.observer, OBSERVATION_CATEGORY, "reduction_expire") as attributes:
            attributes.update(self._expire(now, guard))
        guard.checkpoint()
        # 消费账本这一轮只读一次、在过期之后读：扫描与物化共用。
        # 这之后到物化之前没有任何一步写账本。
        entries = self.ledger.load()
        # "哪些判断还没归约"只有一种答法（``pending``），白天读还没落树的判断（``runtime/unsealed.py``）也用它。
        with observe_operation(self.observer, OBSERVATION_CATEGORY, "reduction_assemble") as attributes:
            pending = pending_judgements(self.judgements, self.ledger, checkpoint=guard.checkpoint, entries=entries)
            attributes.update(assembly_attributes(pending))
        quarantined = list(pending.quarantined)
        for raw in pending.rejected:
            guard.checkpoint()
            self.failed_chains.drop_record(raw)
        guard.checkpoint()
        sealed = self._seal(pending, now, guard)
        guard.checkpoint()
        if not sealed.ready_indexes and not sealed.ready_gaps:
            self._finish_sweep(replayed_days, guard, unsealed_days=sealed.unsealed_days, horizon=sealed.horizon)
            return BehaviorReductionReport(
                replayed_documents=replayed,
                published_occurrences=0,
                published_gaps=0,
                chains_pending=len(pending.occurrences),
                dropped_edges=(*quarantined, *self._sweep_signals),
                kind_signals=tuple(self._kind_signals),
                bugs=tuple(self._bugs),
            )

        with observe_operation(self.observer, OBSERVATION_CATEGORY, "reduction_stage") as attributes:
            # 选词只做一次：缩批只是少发布几条，复用同一份结果（不重复调模型、结论也不会变）。
            stamps = await self._classify([pending.occurrences[index] for index in sealed.ready_indexes], guard=guard)
            batch = await self.stager.stage_bounded(
                pending,
                (sealed.ready_indexes, sealed.ready_gaps),
                now,
                stamps,
                entries=entries,
                touched_days=replayed_days,
                reminded=self.reminded,
                signals=self._sweep_signals,
                guard=guard,
            )
            attributes.update(
                stage_attributes(
                    batch.documents,
                    batch.dropped,
                    ready_chains=len(sealed.ready_indexes),
                    ready_gaps=len(sealed.ready_gaps),
                    shrink_rounds=batch.shrink_rounds,
                    checkpoint_bytes=len(batch.encoded),
                )
            )
        self.checkpoints.write(batch.encoded, guard)
        self._publish_checkpoint(batch.checkpoint, guard)
        guard.checkpoint()
        self._isolate_failed_chains(
            batch.failed, guard, consumed=frozenset(i for entry in entries for i in entry.judgement_ids)
        )
        documents = batch.documents
        self._record_dirty(document_days(documents))
        # 这一轮没落树的链所在的日子也不能定稿：缩批留下的要下一轮才发布；隔离的换成了「没读懂」判断，下一轮才归约成
        # 空白——先定稿，派生层就把那一段读成"没做"
        held_back = _unsealed_days(pending, batch.active_indexes, batch.active_gaps) | {
            record.started_at.date() for record, _reason, _cause in batch.failed
        }
        self._finish_sweep(
            replayed_days | document_days(documents),
            guard,
            unsealed_days=sealed.unsealed_days | held_back,
            horizon=sealed.horizon,
        )
        published_occurrences = sum(1 for item in documents if item["kind"] == BehaviorKind.OCCURRENCE.value)
        return BehaviorReductionReport(
            replayed_documents=replayed,
            published_occurrences=published_occurrences,
            published_gaps=sum(1 for item in documents if item["kind"] == BehaviorKind.GAP.value),
            # skip/defer/缩批留下的链仍未消费，一并计入 pending——报告不许把它们说成已处理。
            chains_pending=len(pending.occurrences) - published_occurrences,
            dropped_edges=(*quarantined, *batch.dropped, *self._sweep_signals),
            kind_signals=tuple(self._kind_signals),
            unavailable=sum(1 for _record, _reason, cause in batch.failed if cause is RetryCause.UNAVAILABLE),
            bugs=tuple(self._bugs),
        )

    def _seal(self, pending: PendingJudgements, now: datetime, guard: LeaseGuard) -> _Sealed:
        with observe_operation(self.observer, OBSERVATION_CATEGORY, "reduction_seal") as attributes:
            frontier_cutoff = self._frontier_cutoff(guard)
            self._sweep_signals.extend(
                f"seal horizon pinned by observation delivery {pinned.source_id[:12]} since {pinned.since.isoformat()}"
                for pinned in self.pinned
            )
            # 读不出来的交付被存储放进了隔离区（数据坏了）：不钉住视界、不挡定稿，在这里报出
            self._sweep_signals.extend(
                f"observation delivery {source_id[:12]} unreadable; isolated"
                for source_id in self.observations.take_isolated()
            )
            horizon = seal_horizon(
                now=now,
                frontier_cutoff=frontier_cutoff,
                lookback_seconds=self.context_lookback_seconds,
            )
            # 落树的视界：一送到就封口的那一支不等 lookback；定稿日一律看 ``horizon``。
            landing = arrival_horizon(now=now, frontier_cutoff=frontier_cutoff) if self.seal_on_arrival else horizon
            ready_indexes = sealed_indexes(pending.occurrences, landing)
            ready_gaps = sealed_gaps(pending.gaps, landing)
            unsealed_days = _unsealed_days(pending, ready_indexes, ready_gaps)
            attributes.update(
                seal_attributes(
                    pending,
                    ready_indexes,
                    ready_gaps,
                    now=now,
                    horizon=horizon,
                    frontier_cutoff=frontier_cutoff,
                )
            )
            attributes["unsealed_days"] = len(unsealed_days)
        return _Sealed(horizon, ready_indexes, ready_gaps, unsealed_days)

    def _hold_sweep_lock(self, held: ExitStack) -> LeaseGuard:
        """取 sweep 租约、挂到 ``held`` 上（随它退出释放）。``PathLock.acquire`` 是上下文管理器，真正取锁发生在进入时，
        所以进入本身包在 try 里：只有这里的超时是"锁被占"（``BehaviorReductionBusyError``，调用方让路）；持锁之后正文里
        的 TimeoutError（续约失败、文档锁竞争）是真故障，不许被归因成让路。"""

        try:
            return held.enter_context(
                self._path_lock.acquire(self._sweep_lock_key, ttl_seconds=self.sweep_lock_ttl_seconds)
            )
        except TimeoutError as exc:
            raise BehaviorReductionBusyError(str(exc)) from exc

    def _record_dirty(self, days: set[date]) -> None:
        if days and self.dirty_days is not None:
            self.dirty_days.record(days)

    def _finish_sweep(
        self,
        days: set[date],
        guard: LeaseGuard,
        *,
        unsealed_days: frozenset[date] = frozenset(),
        horizon: datetime | None = None,
    ) -> None:
        """一轮的收尾，两条返回路径共用，顺序即崩溃安全的依据：清检查点 → 定稿日记账 → 释放无人引用的交付。"""

        self.checkpoints.clear(guard)
        with observe_operation(self.observer, OBSERVATION_CATEGORY, "day_close") as attributes:
            closed, still_open = self.day_ledger.close(days, guard, unsealed_days=unsealed_days, horizon=horizon)
            attributes.update(closed_days=closed, open_days=still_open, unsealed_days=len(unsealed_days))
        with observe_operation(self.observer, OBSERVATION_CATEGORY, "raw_release") as attributes:
            released, retained = self._release_unreferenced(guard)
            attributes.update(envelopes_released=released, envelopes_retained=retained)

    def closed_days(self) -> tuple[date, ...]:
        """已定稿的本地日历日（升序）：那一天的链都已落树、且封口视界已过那天的本地结束。"""

        return self.day_ledger.closed_days()

    async def _classify(self, records: Sequence[ReducibleJudgement], *, guard: LeaseGuard) -> KindStamps:
        """落 ``kind_token``——写入层唯一的 LLM 触点（只对判断上没带选词结果的，即物理 lane）；带新节点的由选词器收进词表状态。

        结果随检查点定格：崩溃重放走检查点里的 token，不再问模型。
        """

        with observe_operation(self.observer, OBSERVATION_CATEGORY, "kind_pick") as attributes:
            try:
                stamps = await self.kinds.classify(records, checkpoint=guard.checkpoint)
            except Exception as exc:  # noqa: BLE001 - 选词失败不拖住那天：这批链换成「错误」放一边
                guard.checkpoint()  # 租约丢了（另一进程接手）照常整轮失败，不当成选词失败
                # 按错误分类分开：模型整个用不了的放一边等模型队列就近重试，
                # 别的是我们自己的 bug，当场报出（``bugs``，常驻节拍据它挂到健康面）、不白试
                failure = call_failure(exc)
                if failure is CallFailure.BUG:
                    self._bugs.append(f"kind_classify {type(exc).__name__}: {exc}")
                self._kind_signals.append(
                    f"kind_classify_failed {failure.value} {type(exc).__name__}: {len(records)} chains set aside"
                )
                attributes.update(failed=type(exc).__name__)
                return KindStamps({}, 0, 0, (), set_aside={record.chain_digest: failure for record in records})
            self._kind_signals.extend(stamps.signals)
            attributes.update(
                kind_attributes(
                    chains=len(records),
                    not_events=stamps.not_events,
                    model_calls=stamps.model_calls,
                    signals=stamps.signals,
                )
            )
            return stamps

    def _isolate_failed_chains(self, failed: Sequence[Failed], guard: LeaseGuard, *, consumed: frozenset[str]) -> None:
        for record, reason, cause in failed:
            guard.checkpoint()
            with guard.fenced():
                replacement, admission = self.failed_chains.fail_chain(record, consumed=consumed, cause=cause)
            if replacement is None:
                self._sweep_signals.append(f"chain {record.chain_digest} failed again on retry ({reason}); dropped")
                continue
            kept = admission is not None and admission.kept
            self._sweep_signals.append(
                f"chain {record.chain_digest} {'set aside for retry' if kept else 'not kept for retry'} ({reason}); "
                f"error {replacement[:12]}" + ("" if kept or admission is None else f"; backlog {admission.value}")
            )

    def _publish_checkpoint(self, checkpoint: Mapping[str, Any], guard: LeaseGuard) -> None:
        """把检查点逐字落盘：同字节幂等，故本函数可任意次重入；逐段续约防租约过期。"""

        with observe_operation(self.observer, OBSERVATION_CATEGORY, "reduction_publish") as attributes:
            documents = self._publish_documents(checkpoint, guard)
            attributes.update(
                publish_attributes([item for item in documents if isinstance(item, Mapping)], published_at=self._now())
            )
            # 树写完、账本写完，原料才释放（顺序是崩溃安全的依据：重放路径重新走到这里再补删）。
            attributes["judgements_released"] = self._release(documents, guard)

    def _publish_documents(self, checkpoint: Mapping[str, Any], guard: LeaseGuard) -> list[Any]:
        staged_at_raw = checkpoint.get("staged_at")
        if not isinstance(staged_at_raw, str):
            raise BehaviorReductionError("reduction checkpoint is missing staged_at")
        staged_at = datetime.fromisoformat(staged_at_raw)
        if staged_at.utcoffset() is None:
            raise BehaviorReductionError("reduction checkpoint staged_at must be timezone-aware")
        documents = checkpoint.get("documents")
        if not isinstance(documents, list):
            raise BehaviorReductionError("reduction checkpoint is missing documents")
        writer = BehaviorDocumentWriter(self.tree, self.lock_store, clock=lambda: staged_at, config=self.write_config)
        for index, item in enumerate(documents):
            # 每 10 篇续一次：一次续约远比一篇文档的写入便宜，而大批量下单篇 publish 会被文件系统
            # 拖到秒级，间隔太疏时一段慢写就能把租约耗光。
            if index % 10 == 0:
                guard.checkpoint()
            if not isinstance(item, Mapping):
                raise BehaviorReductionError("reduction checkpoint document must be a mapping")
            entry = BehaviorReductionEntry.from_mapping(item["ledger"])
            if item["kind"] != "ledger-only":
                writer.publish(BehaviorKind(item["kind"]), item["payload"])
            self.ledger.append(entry)
        return documents

    def _release(self, documents: list[Any], guard: LeaseGuard) -> int:
        judgement_ids: set[str] = set()
        for item in documents:
            if not isinstance(item, Mapping):
                continue
            ledger = item.get("ledger")
            if isinstance(ledger, Mapping):
                judgement_ids.update(str(value) for value in ledger.get("judgement_ids", ()))
        for index, judgement_id in enumerate(sorted(judgement_ids)):
            if index % 200 == 0:
                guard.checkpoint()
            self.judgements.discard(judgement_id)
        return len(judgement_ids)

    def _release_unreferenced(self, guard: LeaseGuard) -> tuple[int, int]:
        guard.checkpoint()
        covered = self.coverage.covered_observation_ids()
        guard.checkpoint()
        still_referenced: set[str] = set()
        for position, raw in enumerate(self.judgements.list()):
            if position % 500 == 0:
                guard.checkpoint()
            still_referenced.update(str(value) for value in raw.get("observation_ids", ()))
        released = retained = 0
        for index, envelope in enumerate(self.observations.list()):
            if index % 200 == 0:
                guard.checkpoint()
            ids = {observation.observation_id for observation in envelope.batch.observations}
            if ids <= covered and not (ids & still_referenced):
                self.observations.discard(envelope.source_id)
                released += 1
            else:
                retained += 1
        return released, retained

    def _expire(self, now: datetime, guard: LeaseGuard | None = None) -> dict[str, int]:
        before = now - timedelta(days=self.coverage.window_days)
        # 覆盖记录只在其观测已释放后才过期：交付还在存储里，它的"已融合"就还得答得出来。
        stored_ids: set[str] = set()
        for position, envelope in enumerate(self.observations.list()):
            if guard is not None and position % 200 == 0:
                guard.checkpoint()
            stored_ids.update(item.observation_id for item in envelope.batch.observations)
        stored = frozenset(stored_ids)
        return {
            "coverage_expired": self.coverage.expire(now, retain=stored),
            "receipts_expired": self.receipts.expire(before),
            "ledger_entries_expired": self.ledger.expire(before),
            "stored_observations": len(stored),
        }

    def _now(self) -> datetime:
        value = self.clock()
        if value.utcoffset() is None:
            raise BehaviorReductionError("reduction clock must return a timezone-aware datetime")
        return value.astimezone(UTC)

    def _frontier_cutoff(self, guard: LeaseGuard | None = None) -> datetime | None:
        covered = self.coverage.covered_observation_ids()
        #: 每份交付里最早一条没被覆盖的观测
        waiting: dict[str, datetime] = {}
        latest_covered: datetime | None = None
        for position, envelope in enumerate(self.observations.list()):
            if guard is not None and position % 200 == 0:
                guard.checkpoint()
            for observation in envelope.batch.observations:
                at = observation.available_at
                if observation.observation_id in covered:
                    latest_covered = at if latest_covered is None or at > latest_covered else latest_covered
                    continue
                earliest = waiting.get(envelope.source_id)
                if earliest is None or at < earliest:
                    waiting[envelope.source_id] = at
        self.pinned = tuple(
            sorted(
                (
                    PinnedFrontier(source_id, since)
                    for source_id, since in waiting.items()
                    if latest_covered is not None and latest_covered > since
                ),
                key=lambda pinned: (pinned.since, pinned.source_id),
            )
        )
        return min(waiting.values()) if waiting else None


def _unsealed_days(
    pending: PendingJudgements, ready_indexes: Sequence[int], ready_gaps: Sequence[ReducibleJudgement]
) -> frozenset[date]:
    ready = set(ready_indexes)
    ready_gap_ids = {item.judgement_id for item in ready_gaps}
    days = {record.started_at.date() for index, record in enumerate(pending.occurrences) if index not in ready}
    days |= {item.started_at.date() for item in pending.gaps if item.judgement_id not in ready_gap_ids}
    return frozenset(days)


__all__ = ["BehaviorReductionReport", "BehaviorReductionRunner", "PinnedFrontier"]
