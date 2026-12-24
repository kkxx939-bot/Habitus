"""持久化 Source，并为每个已注册 Consumer 独立启动交付。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from habitus.conversation.source.delivery import ConversationConsumerDelivery, ConversationConsumerEnsureResult
from habitus.conversation.source.model import ConversationSourceEnvelope
from habitus.conversation.source.receipt import ConversationSourceConsumer
from habitus.conversation.source.state import ConversationConsumerState
from habitus.conversation.source.store import ConversationSourceStore


@dataclass(frozen=True)
class ConversationSourceDispatchHandle:
    """分离各 Consumer 的等待与状态检查；等待取消不会传播到底层任务。

    ``tasks`` 覆盖全部已注册 Consumer，``wait``/``inspect`` 是通用入口。
    """

    envelope: ConversationSourceEnvelope
    delivery: ConversationConsumerDelivery
    tasks: Mapping[ConversationSourceConsumer, asyncio.Task[ConversationConsumerEnsureResult]]

    async def wait(self, consumer: ConversationSourceConsumer) -> object | None:
        """等待某个 Consumer 到达终态，并返回它的耐久 Output（SKIPPED 时为 None）。"""

        resolved = ConversationSourceConsumer(consumer)
        await asyncio.shield(self.tasks[resolved])
        return self.delivery.restore_terminal(self.envelope, resolved)

    def inspect(self, consumer: ConversationSourceConsumer) -> ConversationConsumerState:
        return self.delivery.inspect(self.envelope, ConversationSourceConsumer(consumer))


@dataclass(frozen=True)
class ConversationSourcePendingDelivery:
    """Runtime 关闭或提醒避让检查时仍在执行的耐久 Source/Consumer 身份。"""

    source_id: str
    consumer: ConversationSourceConsumer
    conversation_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "consumer", ConversationSourceConsumer(self.consumer))


class ConversationSourceCoordinator:
    """start() 只启动交付；调用方可以只等待自己关心的 Consumer。"""

    def __init__(
        self,
        sources: ConversationSourceStore,
        delivery: ConversationConsumerDelivery,
        *,
        on_start: Callable[[ConversationSourceEnvelope], None] | None = None,
        on_task_done: Callable[[ConversationSourceEnvelope, ConversationSourceConsumer], None] | None = None,
    ) -> None:
        if delivery.sources is not sources:
            raise ValueError("coordinator and delivery must share the Source Store")
        self.sources = sources
        self.delivery = delivery
        self._on_start = on_start
        self._on_task_done = on_task_done
        self._tasks: set[asyncio.Task[object]] = set()
        self._task_deliveries: dict[asyncio.Task[object], set[ConversationSourcePendingDelivery]] = {}

    def start(self, envelope: ConversationSourceEnvelope) -> ConversationSourceDispatchHandle:
        durable = self.sources.put(envelope)
        if self._on_start is not None:
            self._on_start(durable)
        loop = asyncio.get_running_loop()
        tasks: dict[ConversationSourceConsumer, asyncio.Task[ConversationConsumerEnsureResult]] = {}
        # 按枚举顺序遍历注册表，保证启动顺序确定，且新增 Consumer 不必改这里。
        for consumer in ConversationSourceConsumer:
            task = loop.create_task(self.delivery.ensure_outcome(durable, consumer))
            self._track(
                task,
                (ConversationSourcePendingDelivery(durable.source_id, consumer, durable.conversation_id),),
            )
            self._watch_done(task, durable, consumer)
            tasks[consumer] = task
        return ConversationSourceDispatchHandle(durable, self.delivery, MappingProxyType(tasks))

    def _watch_done(
        self,
        task: asyncio.Task[ConversationConsumerEnsureResult],
        durable: ConversationSourceEnvelope,
        consumer: ConversationSourceConsumer,
    ) -> None:
        callback = self._on_task_done
        if callback is None:
            return

        def finished(_done: asyncio.Task[ConversationConsumerEnsureResult]) -> None:
            callback(durable, consumer)

        task.add_done_callback(finished)

    def dispatch(
        self,
        deliveries: Iterable[ConversationSourcePendingDelivery | tuple[str, ConversationSourceConsumer]],
        work: Coroutine[object, object, object],
    ) -> asyncio.Task[object]:
        """把一段交付工作（周期恢复的一批）挂到协调器上跑：不占住调用方，停机时与 ``start`` 的交付一起排空，
        还在跑时 ``pending_deliveries`` 列得出它负责的那些 Source/Consumer。"""

        named = tuple(_pending_delivery(item) for item in deliveries)
        task: asyncio.Task[object] = asyncio.get_running_loop().create_task(work)
        self._track(task, named)
        return task

    def release_delivery(self, source_id: str, consumer: ConversationSourceConsumer) -> None:
        """单条交付结束时立即从在途集合移除（不取消也不提前移出停机排空任务）。"""

        resolved = ConversationSourceConsumer(consumer)
        for deliveries in self._task_deliveries.values():
            deliveries.difference_update(
                {item for item in deliveries if item.source_id == source_id and item.consumer is resolved}
            )

    async def wait_for_idle(self, timeout_seconds: float | None) -> bool:
        """有界等待但不取消 Consumer；超时后 Recovery 仍可复用耐久状态。"""

        pending = tuple(task for task in self._tasks if not task.done())
        if not pending:
            return True
        _done, unfinished = await asyncio.wait(pending, timeout=timeout_seconds)
        return not unfinished

    @property
    def pending_deliveries(self) -> tuple[ConversationSourcePendingDelivery, ...]:
        """返回仍在运行的稳定 Source/Consumer 身份，不暴露 asyncio Task。"""

        return tuple(
            sorted(
                {
                    delivery
                    for task, deliveries in self._task_deliveries.items()
                    if not task.done()
                    for delivery in deliveries
                },
                key=lambda item: (item.source_id, item.consumer.value, item.conversation_id or ""),
            )
        )

    def _track(self, task: asyncio.Task[object], deliveries: tuple[ConversationSourcePendingDelivery, ...]) -> None:
        self._tasks.add(task)
        self._task_deliveries[task] = set(deliveries)

        def completed(done: asyncio.Task[object]) -> None:
            self._tasks.discard(done)
            self._task_deliveries.pop(done, None)
            if not done.cancelled():
                # 取出异常避免"未检索异常"警告；失败本身由调用方 wait/inspect 观察。
                done.exception()

        task.add_done_callback(completed)


def _pending_delivery(
    item: ConversationSourcePendingDelivery | tuple[str, ConversationSourceConsumer],
) -> ConversationSourcePendingDelivery:
    if isinstance(item, ConversationSourcePendingDelivery):
        return item
    source_id, consumer = item
    return ConversationSourcePendingDelivery(source_id, consumer)


__all__ = [
    "ConversationSourceCoordinator",
    "ConversationSourceDispatchHandle",
    "ConversationSourcePendingDelivery",
]
