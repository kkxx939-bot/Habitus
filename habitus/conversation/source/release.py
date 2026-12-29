"""释放会话源：信封、两份 Outcome、两种输出、两把源锁行、两样标记一起退出。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

from habitus.conversation.source.address import SourceAddress
from habitus.conversation.source.delivery import ConversationDurableConsumer
from habitus.conversation.source.fence import consumer_lock_key
from habitus.conversation.source.index import SourceMarker
from habitus.conversation.source.ledger import ConversationSourceLedger
from habitus.conversation.source.receipt import (
    ConversationConsumerOutcomeState,
    ConversationConsumerOutcomeStore,
    ConversationSourceConsumer,
)
from habitus.conversation.source.salvage import SourceSalvage
from habitus.conversation.source.state import ConversationConsumerOutputStore
from habitus.conversation.source.store import ConversationSourceStore
from habitus.infrastructure.lifecycle import LifecycleContext
from habitus.infrastructure.store.contracts import LockStore, LockToken

_TERMINAL = frozenset({ConversationConsumerOutcomeState.COMMITTED, ConversationConsumerOutcomeState.SKIPPED})


class ConversationSourceReleaser:
    def __init__(
        self,
        sources: ConversationSourceStore,
        outcomes: ConversationConsumerOutcomeStore,
        ledger: ConversationSourceLedger,
        consumers: Mapping[ConversationSourceConsumer, ConversationDurableConsumer],
        lock_store: LockStore,
        *,
        lock_ttl_seconds: int,
        fully_sealed: Callable[[SourceAddress], bool],
        salvage: SourceSalvage | None = None,
    ) -> None:
        missing = sorted(item.value for item in ConversationSourceConsumer if item not in consumers)
        if missing:
            raise ValueError(f"source releaser is missing consumers: {missing}")
        ordered = frozenset(item for item in ConversationSourceConsumer if consumers[item].ordered_within_conversation)
        if not ordered:
            raise ValueError("source release needs an ordered consumer to tell a later delivery was accepted")
        if lock_ttl_seconds <= 0:
            raise ValueError("lock_ttl_seconds must be a positive integer")
        self.sources = sources
        self.outcomes = outcomes
        self.ledger = ledger
        self.outputs: Mapping[ConversationSourceConsumer, ConversationConsumerOutputStore] = MappingProxyType(
            {item: consumers[item].output_store for item in ConversationSourceConsumer}
        )
        self.ordered = ordered
        self.lock_store = lock_store
        self.lock_ttl_seconds = lock_ttl_seconds
        self.fully_sealed = fully_sealed
        self.salvage = salvage

    def releasable(self, directory_name: str) -> tuple[SourceMarker, ...]:
        """这个地址里现在可以放的源，按顺序；遇到第一份放不了的就停（第 3 条）。"""

        markers = self.ledger.index.markers_in(directory_name)
        if not markers:
            return ()
        address = markers[0].address
        through = self.ledger.watermarks.released_through(address)
        found: list[SourceMarker] = []
        for position, marker in enumerate(markers):
            if through is not None and marker.end_sequence <= through:
                # 水位已盖住：多半是上一轮删到一半，续删。但也可能是序号回退后进来的新源（插件状态重建、从头数），
                # 它还没被处理，等它到终态再放；不挡后面的源，它们的序号在水位之上、照常判门槛
                if self.sources.read(marker.source_id) is None or self._terminal(marker):
                    found.append(marker)
                continue
            later = markers[position + 1 :]
            if not self._terminal(marker):
                break
            if not any(self._ordered_committed(item) for item in later) and not self.fully_sealed(address):
                break
            found.append(marker)
        return tuple(found)

    def release_address(self, directory_name: str, ctx: LifecycleContext) -> int:
        """按顺序放这个地址里能放的；有一份正在交付（锁拿不到）就停在那里，下一轮再来。"""

        released = 0
        for marker in self.releasable(directory_name):
            if not self.release(marker, ctx):
                break
            released += 1
        return released

    def release(self, marker: SourceMarker, ctx: LifecycleContext) -> bool:
        tokens = self._acquire(marker.source_id)
        if tokens is None:
            return False
        try:
            ctx.assert_owned()
            with self.lock_store.fenced((ctx.fence_token(), *tokens), ttl_seconds=self.lock_ttl_seconds):
                # 序号回退后进来的新源：水位早已越过它，不写（水位只增）
                if not self.ledger.released(marker.address, marker.end_sequence):
                    self.ledger.watermarks.advance(marker.address, marker.end_sequence)
            ctx.assert_owned()
            self.sources.discard(marker.source_id)
            for consumer in ConversationSourceConsumer:
                self.outcomes.discard(marker.source_id, consumer)
            for consumer in ConversationSourceConsumer:
                self.outputs[consumer].discard_all(marker.source_id)
        finally:
            for token in tokens:
                self.lock_store.release(token)
        for consumer in ConversationSourceConsumer:
            self.lock_store.discard_idle(consumer_lock_key(marker.source_id, consumer))
        if self.salvage is not None:
            self.salvage.discard(marker.source_id)
        ctx.assert_owned()
        self.ledger.pending.clear(marker.source_id)
        self.ledger.index.remove(marker)
        return True

    def settle_pending(self) -> int:
        """两个消费者都已终态的源，把"还没终态"标记清掉（每个地址最后那份要等到封存完才释放，标记不能一直挂着）。"""

        settled = 0
        for source_id, _address in self.ledger.pending.listing().sources:
            if all(
                self._salvaged(source_id, consumer)
                or ((outcome := self.outcomes.read(source_id, consumer)) is not None and outcome.state in _TERMINAL)
                for consumer in ConversationSourceConsumer
            ):
                settled += int(self.ledger.pending.clear(source_id))
        return settled

    def _acquire(self, source_id: str) -> tuple[LockToken, ...] | None:
        """两个消费者的执行锁都拿到才放：拿不到说明有交付正在跑这份源。"""

        acquired: list[LockToken] = []
        try:
            for consumer in ConversationSourceConsumer:
                acquired.append(self.lock_store.acquire(consumer_lock_key(source_id, consumer), self.lock_ttl_seconds))
        except TimeoutError:
            for token in acquired:
                self.lock_store.release(token)
            return None
        return tuple(acquired)

    def _ordered_committed(self, marker: SourceMarker) -> bool:
        for consumer in self.ordered:
            outcome = self.outcomes.read(marker.source_id, consumer)
            if outcome is None or outcome.state is not ConversationConsumerOutcomeState.COMMITTED:
                return False
        return True

    def _salvaged(self, source_id: str, consumer: ConversationSourceConsumer) -> bool:
        return self.salvage is not None and self.salvage.contains(source_id, consumer)

    def _terminal(self, marker: SourceMarker) -> bool:
        if self.sources.read(marker.source_id) is None:
            return False  # put 还没写完
        for consumer in ConversationSourceConsumer:
            if self._salvaged(marker.source_id, consumer):
                continue
            outcome = self.outcomes.read(marker.source_id, consumer)
            if outcome is None or outcome.state not in _TERMINAL:
                return False
        return True


__all__ = ["ConversationSourceReleaser"]
