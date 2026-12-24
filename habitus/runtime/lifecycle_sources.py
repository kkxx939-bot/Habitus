"""会话源的两个生命周期参与者：

- 释放：每轮按地址释放已经可以放的信封、Outcome、输出与锁行；
- 恢复：每轮挑出"现在该试"的没终态的 Source/Consumer，交给协调器去跑，不占住 Worker 这一轮；
  Memory 恢复出任务时唤醒 Memory Worker。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from typing import cast

from habitus.conversation.source.coordinator import (
    ConversationSourceCoordinator,
    ConversationSourcePendingDelivery,
)
from habitus.conversation.source.delivery import ConversationConsumerDelivery
from habitus.conversation.source.receipt import ConversationSourceConsumer
from habitus.conversation.source.recovery import (
    ConversationSourceRecovery,
    ConversationSourceRecoveryEntry,
    ConversationSourceRecoveryResult,
)
from habitus.conversation.source.release import ConversationSourceReleaser
from habitus.foundation.observability import ObservationStatus, Observer, record_observation
from habitus.infrastructure.lifecycle import CapacityReading, LifecycleContext, ParticipantReport
from habitus.memory.workflow import ConversationMemoryIngestResult
from habitus.runtime.foresight_claims import same_session

logger = logging.getLogger("habitus.runtime.reminders")


class ConversationSourceParticipant:
    """每轮从地址游标往后看 ``batch_addresses`` 个地址，到头了从头再来：一轮的工作量不随历史地址数变大。游标只在内存里
    （释放是幂等的，重启从头轮一遍不出错）。"""

    name = "conversation-sources"

    def __init__(self, releaser: ConversationSourceReleaser, *, batch_addresses: int) -> None:
        if batch_addresses <= 0:
            raise ValueError("batch_addresses must be a positive integer")
        self.releaser = releaser
        self.batch_addresses = batch_addresses
        self._cursor: str | None = None

    async def maintain(self, ctx: LifecycleContext) -> ParticipantReport:
        return await asyncio.to_thread(self._maintain_blocking, ctx)

    def _maintain_blocking(self, ctx: LifecycleContext) -> ParticipantReport:
        ledger = self.releaser.ledger
        directories = sorted(ledger.index.address_directories())
        batch = self._next_batch(directories)
        released = 0
        failed: dict[str, int] = {}
        for directory in batch:
            ctx.assert_owned()
            try:
                released += self.releaser.release_address(directory, ctx)
            except Exception as exc:  # noqa: BLE001 - 一个地址放不了只挡它自己，下一轮再来
                ctx.assert_owned()  # 丢了全局 lease 的照旧中止这一轮
                failed[type(exc).__name__] = failed.get(type(exc).__name__, 0) + 1
        ctx.assert_owned()
        failed_settle: str | None = None
        try:
            self.releaser.settle_pending()
        except Exception as exc:  # noqa: BLE001 - "还没终态"目录读不了只少清这一轮，释放照常报数
            ctx.assert_owned()
            failed_settle = f"conversation source pending markers failed to settle: {type(exc).__name__}"
        readings = (
            CapacityReading("index_addresses", len(directories), ledger.index.max_addresses),
            CapacityReading("pending_sources", ledger.pending.count(), ledger.pending.max_entries),
        )
        signals = tuple(
            f"{count} conversation source addresses failed to release: {name}" for name, count in sorted(failed.items())
        )
        if failed_settle is not None:
            signals = (*signals, failed_settle)
        return ParticipantReport(released=released, readings=readings, signals=signals)

    def _next_batch(self, directories: list[str]) -> list[str]:
        after = [name for name in directories if self._cursor is None or name > self._cursor]
        batch = (after or directories)[: self.batch_addresses]
        self._cursor = batch[-1] if batch and len(batch) == self.batch_addresses else None
        return batch


def memory_jobs_restored(
    delivery: ConversationConsumerDelivery, results: tuple[ConversationSourceRecoveryResult, ...]
) -> bool:
    """这一批里有没有 Memory 恢复出了要跑的任务（有就该唤醒 Memory Worker）。"""

    for result in results:
        if result.consumer is not ConversationSourceConsumer.MEMORY or result.error is not None:
            continue
        restored = delivery.restore_terminal(result.envelope, ConversationSourceConsumer.MEMORY)
        if isinstance(restored, ConversationMemoryIngestResult) and restored.jobs:
            return True
    return False


class ConversationSourceRecoveryParticipant:
    name = "conversation-source-recovery"

    def __init__(
        self,
        recovery: ConversationSourceRecovery,
        coordinator: ConversationSourceCoordinator,
        *,
        wake_memory: Callable[[], None],
    ) -> None:
        if coordinator.delivery is not recovery.delivery:
            raise ValueError("source recovery and coordinator must share the delivery")
        self.recovery = recovery
        self.coordinator = coordinator
        self.wake_memory = wake_memory

    async def maintain(self, ctx: LifecycleContext) -> ParticipantReport:
        ctx.assert_owned()
        busy = frozenset((item.source_id, item.consumer) for item in self.coordinator.pending_deliveries)
        plan = await asyncio.to_thread(self.recovery.plan, busy=busy)
        ctx.assert_owned()
        self._dispatch_plan(plan.attempt)
        given_up = len(self.recovery.retries.given_up())
        readings = (CapacityReading("source_recovery_given_up", given_up, self.recovery.retries.max_entries),)
        signals: list[str] = []
        if plan.broken:
            signals.append(f"{len(plan.broken)} conversation source deliveries are broken and wait for repair")
        if plan.salvaged:
            signals.append(f"{len(plan.salvaged)} broken behavior deliveries were salvaged")
        if plan.corrupt:
            signals.append(
                f"{len(plan.corrupt)} conversation sources have an unreadable envelope or pending marker and wait for repair"
            )
        if plan.unreadable:
            signals.append(
                f"{len(plan.unreadable)} conversation source ledger entries are unreadable and wait for repair"
            )
        return ParticipantReport(readings=readings, signals=tuple(signals))

    def _dispatch_plan(self, entries: tuple[ConversationSourceRecoveryEntry, ...]) -> None:
        if not entries:
            return
        by_consumer: dict[ConversationSourceConsumer, list[ConversationSourceRecoveryEntry]] = {}
        for entry in entries:
            by_consumer.setdefault(entry.consumer, []).append(entry)
        for consumer, group in by_consumer.items():
            if self.recovery.delivery.ordered(consumer):
                batch = tuple(group)
                deliveries = tuple(
                    ConversationSourcePendingDelivery(
                        item.envelope.source_id, item.consumer, item.envelope.conversation_id
                    )
                    for item in batch
                )
                self.coordinator.dispatch(deliveries, self._recover(batch))
            else:
                for item in group:
                    delivery = ConversationSourcePendingDelivery(
                        item.envelope.source_id, item.consumer, item.envelope.conversation_id
                    )
                    self.coordinator.dispatch((delivery,), self._recover((item,)))

    async def _recover(self, entries: tuple[ConversationSourceRecoveryEntry, ...]) -> None:
        results = await self.recovery.recover_all(
            entries,
            on_done=lambda entry: self.coordinator.release_delivery(entry.envelope.source_id, entry.consumer),
        )
        if await asyncio.to_thread(memory_jobs_restored, self.recovery.delivery, results):
            self.wake_memory()


def blocking_behavior_deliveries(
    pending: Sequence[ConversationSourcePendingDelivery], session: str
) -> tuple[ConversationSourcePendingDelivery, ...]:
    """筛出挡住 ``session`` 领取提醒的在途 ``BEHAVIOR_SESSION`` 交付（按归一会话隔离；未知会话保守拦截）。"""

    return tuple(
        delivery
        for delivery in pending
        if delivery.consumer is ConversationSourceConsumer.BEHAVIOR_SESSION
        and (delivery.conversation_id is None or same_session(delivery.conversation_id, session))
    )


def pending_behavior_for_session(
    components: object, session: str
) -> tuple[tuple[ConversationSourcePendingDelivery, ...], int]:
    """从 RuntimeComponents 取出挡住 ``session`` 领取提醒的在途 ``BEHAVIOR_SESSION`` 交付及总在途数。"""

    conversation = getattr(components, "conversation", None)
    pending: Sequence[ConversationSourcePendingDelivery] = (
        () if conversation is None else conversation.source_coordinator.pending_deliveries
    )
    return blocking_behavior_deliveries(pending, session), len(pending)


def observe_claim_deferred(
    target: object,
    *,
    host: str,
    blocking: Sequence[ConversationSourcePendingDelivery],
    pending_total: int,
) -> None:
    """记录提醒领取因目标会话在途行为分析被避让的日志与指标事件（接受 Observer 或 RuntimeComponents）。"""

    sources = ",".join(item.source_id[:12] for item in blocking[:5])
    logger.info(
        "reminder claim deferred: host=%s blocking=%d pending=%d sources=%s",
        host,
        len(blocking),
        pending_total,
        sources,
    )
    observer: Observer | None = getattr(getattr(target, "infrastructure", None), "observer", None)
    if observer is None and callable(getattr(target, "record", None)):
        observer = cast(Observer, target)
    if observer is not None:
        record_observation(
            observer,
            "foresight",
            "claim_deferred",
            ObservationStatus.DEGRADED,
            attributes={
                "host": host,
                "reason": "behavior_session_pending",
                "blocking_count": len(blocking),
                "pending_total": pending_total,
            },
        )


def claim_deferred(components: object, *, host: str, session: str) -> bool:
    """目标会话存在在途 ``BEHAVIOR_SESSION`` 分析时记录日志/指标并返回 True（避让一轮）。"""

    blocking, pending_total = pending_behavior_for_session(components, session)
    if not blocking:
        return False
    observe_claim_deferred(components, host=host, blocking=blocking, pending_total=pending_total)
    return True


__all__ = [
    "ConversationSourceParticipant",
    "ConversationSourceRecoveryParticipant",
    "blocking_behavior_deliveries",
    "claim_deferred",
    "memory_jobs_restored",
    "observe_claim_deferred",
    "pending_behavior_for_session",
]
