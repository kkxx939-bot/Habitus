from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from habitus.conversation.source import (
    ConversationConsumerDeliveryState,
    ConversationSourceConsumer,
    ConversationSourceCoordinator,
    ConversationSourceError,
    ConversationSourceRecoveryDeferredError,
    SourceAddress,
)
from habitus.conversation.source.recovery import recovery_key
from habitus.runtime.lifecycle_sources import ConversationSourceRecoveryParticipant
from tests.unit.conversation.source_v2_helpers import (
    NOW,
    FakeBehaviorConsumer,
    FakeMemoryConsumer,
    delivery,
    recovery,
    source,
    stores,
)

MEMORY = ConversationSourceConsumer.MEMORY
BEHAVIOR = ConversationSourceConsumer.BEHAVIOR_SESSION


class _FailingMemory(FakeMemoryConsumer):
    def __init__(self, output_store, broken: set[str]) -> None:  # type: ignore[no-untyped-def]
        super().__init__(output_store)
        self.broken = broken
        self.failed = 0

    async def execute(self, envelope, lease):  # type: ignore[no-untyped-def]
        if envelope.source_id in self.broken:
            self.failed += 1
            raise ConnectionError("model transport failed")
        return await super().execute(envelope, lease)


class _FailingBehavior(FakeBehaviorConsumer):
    def __init__(self, output_store, broken: set[str]) -> None:  # type: ignore[no-untyped-def]
        super().__init__(output_store)
        self.broken = broken
        self.failed = 0

    async def execute(self, envelope, lease):  # type: ignore[no-untyped-def]
        if envelope.source_id in self.broken:
            self.failed += 1
            raise ConnectionError("model transport failed")
        return await super().execute(envelope, lease)


def _failing(root: Path, broken: set[str]):  # type: ignore[no-untyped-def]
    _sources, _outcomes, memory_outputs, behavior_outputs = stores(root)
    memory = _FailingMemory(memory_outputs, broken)
    behavior = _FailingBehavior(behavior_outputs, broken)
    service, _memory, _behavior = delivery(root, memory=memory, behavior=behavior)
    return service, memory, behavior


def _state(service, envelope, consumer):  # type: ignore[no-untyped-def]
    return service.inspect(service.sources.read(envelope.source_id), consumer).state


def test_a_hundred_earlier_failing_sources_do_not_starve_a_newer_one(tmp_path: Path) -> None:
    async def scenario() -> None:
        old = [
            source(conversation_id=f"old-{index:03d}", recorded_at=NOW - timedelta(minutes=200 - index))
            for index in range(100)
        ]
        fresh = source(conversation_id="fresh", recorded_at=NOW)
        service, memory, behavior = _failing(tmp_path, {item.source_id for item in old})
        for item in (*old, fresh):
            service.sources.put(item)
        recovering = recovery(service, batch_size=100)

        for _round in range(3):
            await recovering.recover_pending()

        assert _state(service, fresh, MEMORY) is ConversationConsumerDeliveryState.COMMITTED
        assert _state(service, fresh, BEHAVIOR) is ConversationConsumerDeliveryState.COMMITTED
        assert (memory.failed, behavior.failed) == (100, 100)

    asyncio.run(scenario())


def test_failures_back_off_then_give_up_and_repair_forgives_them(tmp_path: Path) -> None:
    async def scenario() -> None:
        envelope = source(conversation_id="flaky")
        service, memory, _behavior = _failing(tmp_path, {envelope.source_id})
        service.sources.put(envelope)
        now = [NOW]
        recovering = recovery(service, max_attempts=2, clock=lambda: now[0])
        key = recovery_key(envelope.source_id, MEMORY)

        await recovering.recover_pending()
        assert recovering.retries.entry(key).attempts == 1  # type: ignore[union-attr]
        results = await recovering.recover_pending()
        assert memory.failed == 1
        deferred = [result for result in results if result.consumer is MEMORY]
        assert isinstance(deferred[0].error, ConversationSourceRecoveryDeferredError)

        now[0] = NOW + timedelta(hours=1)
        await recovering.recover_pending()
        assert memory.failed == 2
        assert recovering.retries.entry(key).kind.value == "deterministic"  # type: ignore[union-attr]
        now[0] = NOW + timedelta(days=30)
        await recovering.recover_pending()
        assert memory.failed == 2

        memory.broken.clear()
        assert recovering.forgive(envelope.source_id, MEMORY)
        await recovering.recover_pending()
        assert _state(service, envelope, MEMORY) is ConversationConsumerDeliveryState.COMMITTED
        assert recovering.retries.entry(key) is None

    asyncio.run(scenario())


def test_waiting_for_an_earlier_source_is_not_counted_as_a_failure(tmp_path: Path) -> None:
    async def scenario() -> None:
        first = source(conversation_id="ordered", sequence=0, delivery_seed="a", recorded_at=NOW)
        second = source(conversation_id="ordered", sequence=1, delivery_seed="b", recorded_at=NOW)
        service, memory, _behavior = _failing(tmp_path, {first.source_id})
        service.sources.put(first)
        service.sources.put(second)
        recovering = recovery(service)

        results = await recovering.recover_pending()

        waiting = next(result for result in results if result.envelope == second and result.consumer is MEMORY)
        assert waiting.error is not None
        assert recovering.retries.entry(recovery_key(second.source_id, MEMORY)) is None
        assert recovering.retries.entry(recovery_key(first.source_id, MEMORY)) is not None

    asyncio.run(scenario())


def test_orphan_markers_are_cleared_only_after_the_grace_period(tmp_path: Path) -> None:
    service, _memory, _behavior = delivery(tmp_path)
    orphan = source(conversation_id="orphan")
    service.ledger.admit(orphan)
    now = [datetime.now(UTC)]
    recovering = recovery(service, orphan_grace=timedelta(hours=24), clock=lambda: now[0])

    assert recovering.plan().attempt == ()
    assert [item for item, _address in service.ledger.pending.listing().sources] == [orphan.source_id]
    assert len(service.ledger.index.address_directories()) == 1

    now[0] += timedelta(hours=25)
    assert recovering.plan().attempt == ()
    assert service.ledger.pending.listing().sources == ()
    assert len(service.ledger.index.address_directories()) == 0


async def _wait_until(predicate, *, timeout: float = 5.0) -> None:  # type: ignore[no-untyped-def]
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("timed out waiting for expected recovery state")
        await asyncio.sleep(0.01)


def test_the_participant_hands_the_batch_to_the_coordinator_without_waiting(tmp_path: Path) -> None:
    async def scenario() -> None:
        _sources, _outcomes, memory_outputs, behavior_outputs = stores(tmp_path)
        release = asyncio.Event()
        memory = FakeMemoryConsumer(memory_outputs)
        behavior = FakeBehaviorConsumer(behavior_outputs, release=release)
        service, _m, _b = delivery(tmp_path, memory=memory, behavior=behavior)
        envelope = source(conversation_id="periodic")
        service.sources.put(envelope)
        coordinator = ConversationSourceCoordinator(service.sources, service)
        woken: list[bool] = []
        participant = ConversationSourceRecoveryParticipant(
            recovery(service), coordinator, wake_memory=lambda: woken.append(True)
        )

        await participant.maintain(_Context())
        await _wait_until(
            lambda: (envelope.source_id, MEMORY, "periodic")
            not in {(item.source_id, item.consumer, item.conversation_id) for item in coordinator.pending_deliveries}
        )
        assert {(item.source_id, item.consumer, item.conversation_id) for item in coordinator.pending_deliveries} == {
            (envelope.source_id, BEHAVIOR, "periodic"),
        }
        await participant.maintain(_Context())
        release.set()
        assert await coordinator.wait_for_idle(2.0)

        assert behavior.calls == 1
        assert _state(service, envelope, BEHAVIOR) is ConversationConsumerDeliveryState.COMMITTED
        assert _state(service, envelope, MEMORY) is ConversationConsumerDeliveryState.COMMITTED
        assert woken == []

    asyncio.run(scenario())


def test_recovery_tracks_each_consumer_and_unordered_entry_independently(tmp_path: Path) -> None:
    async def scenario() -> None:
        _sources, _outcomes, memory_outputs, behavior_outputs = stores(tmp_path)
        mem_release = asyncio.Event()
        slow_release = asyncio.Event()

        class _SelectiveBehavior(FakeBehaviorConsumer):
            async def execute(self, envelope, lease):  # type: ignore[no-untyped-def]
                if envelope.conversation_id == "conv-slow":
                    await slow_release.wait()
                return await super().execute(envelope, lease)

        memory = FakeMemoryConsumer(memory_outputs, release=mem_release)
        behavior = _SelectiveBehavior(behavior_outputs)
        service, _m, _b = delivery(tmp_path, memory=memory, behavior=behavior)
        fast = service.sources.put(source(conversation_id="conv-fast", delivery_seed="fast"))
        slow = service.sources.put(source(conversation_id="conv-slow", delivery_seed="slow"))
        coordinator = ConversationSourceCoordinator(service.sources, service)
        participant = ConversationSourceRecoveryParticipant(recovery(service), coordinator, wake_memory=lambda: None)

        def _pending() -> set[tuple[str, ConversationSourceConsumer, str]]:
            return {(item.source_id, item.consumer, item.conversation_id) for item in coordinator.pending_deliveries}

        await participant.maintain(_Context())
        await _wait_until(lambda: (fast.source_id, BEHAVIOR, "conv-fast") not in _pending())
        pending = _pending()
        assert (fast.source_id, BEHAVIOR, "conv-fast") not in pending
        assert (slow.source_id, BEHAVIOR, "conv-slow") in pending
        assert (fast.source_id, MEMORY, "conv-fast") in pending

        slow_release.set()
        await _wait_until(lambda: not any(item.consumer is BEHAVIOR for item in coordinator.pending_deliveries))
        assert not any(item.consumer is BEHAVIOR for item in coordinator.pending_deliveries)
        assert any(item.consumer is MEMORY for item in coordinator.pending_deliveries)

        mem_release.set()
        assert await coordinator.wait_for_idle(2.0)
        assert coordinator.pending_deliveries == ()

    asyncio.run(scenario())


class _Context:
    def assert_owned(self) -> None:
        return None


def test_followers_of_a_held_memory_source_do_not_crowd_out_other_addresses(tmp_path: Path) -> None:
    async def scenario() -> None:
        head = source(conversation_id="ordered", sequence=0, delivery_seed="h", recorded_at=NOW - timedelta(hours=5))
        followers = [
            source(
                conversation_id="ordered",
                sequence=index,
                delivery_seed=f"f{index}",
                recorded_at=NOW - timedelta(minutes=200 - index),
            )
            for index in range(1, 11)
        ]
        fresh = source(conversation_id="fresh", recorded_at=NOW)
        service, _memory, _behavior = _failing(tmp_path, {head.source_id})
        for item in (head, *followers, fresh):
            service.sources.put(item)
        recovering = recovery(service, batch_size=10)

        for _round in range(3):
            await recovering.recover_pending()

        assert _state(service, fresh, MEMORY) is ConversationConsumerDeliveryState.COMMITTED
        planned = recovering.plan()
        assert not any(entry.envelope in followers and entry.consumer is MEMORY for entry in planned.attempt)

    asyncio.run(scenario())


def test_an_unreadable_envelope_only_holds_itself_back(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, _memory, _behavior = delivery(tmp_path)
        bad, good = source(conversation_id="bad"), source(conversation_id="good")
        service.sources.put(bad)
        service.sources.put(good)
        path = service.sources._path(bad.source_id)
        path.write_bytes(path.read_bytes()[:-5] + b"xxxxx")
        recovering = recovery(service)

        plan = recovering.plan()
        await recovering.recover_pending()

        assert plan.corrupt == (bad.source_id,)
        assert _state(service, good, MEMORY) is ConversationConsumerDeliveryState.COMMITTED

    asyncio.run(scenario())


def test_an_envelope_over_the_read_bound_only_holds_itself_back(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, _memory, _behavior = delivery(tmp_path)
        big, small = source(conversation_id="big", content="长" * 3000), source(conversation_id="small")
        service.sources.put(big)
        service.sources.put(small)
        sizes = {item.source_id: service.sources._path(item.source_id).stat().st_size for item in (big, small)}
        service.sources.max_file_bytes = (sizes[big.source_id] + sizes[small.source_id]) // 2
        recovering = recovery(service)

        plan = recovering.plan()
        await recovering.recover_pending()

        assert plan.corrupt == (big.source_id,)
        assert {entry.envelope.source_id for entry in plan.attempt} == {small.source_id}
        assert _state(service, small, MEMORY) is ConversationConsumerDeliveryState.COMMITTED

    asyncio.run(scenario())


def test_an_outcome_over_the_read_bound_is_a_corrupted_delivery_not_a_crash(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, _memory, _behavior = delivery(tmp_path)
        envelope = service.sources.put(source(conversation_id="outcome"))
        await service.ensure_outcome(envelope, MEMORY)
        service.outcomes.max_file_bytes = 16

        assert _state(service, envelope, MEMORY) is ConversationConsumerDeliveryState.CORRUPTED
        plan = recovery(service).plan()
        assert [(entry.envelope.source_id, entry.consumer) for entry in plan.broken] == [(envelope.source_id, MEMORY)]

    asyncio.run(scenario())


def test_an_index_marker_left_without_its_pending_marker_is_cleared_after_the_grace_period(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, _memory, _behavior = delivery(tmp_path)
        orphan = source(conversation_id="y", sequence=0, delivery_seed="lost")
        service.ledger.index.mark(orphan)
        later = service.sources.put(source(conversation_id="y", sequence=1, delivery_seed="later"))
        now = [datetime.now(UTC)]
        recovering = recovery(service, orphan_grace=timedelta(hours=24), clock=lambda: now[0])

        await recovering.recover_pending()
        assert [marker.source_id for marker in service.ledger.earlier(later)] == [orphan.source_id]
        assert _state(service, later, MEMORY) is ConversationConsumerDeliveryState.PENDING

        now[0] += timedelta(hours=25)
        await recovering.recover_pending()
        assert service.ledger.earlier(later) == ()
        assert _state(service, later, MEMORY) is ConversationConsumerDeliveryState.COMMITTED

    asyncio.run(scenario())


def _damage_index(service, envelope, how: str) -> None:  # type: ignore[no-untyped-def]
    directory = service.ledger.index.index_root / SourceAddress.of(envelope).digest
    marker = next(path for path in directory.iterdir() if not path.name.startswith("."))
    if how == "truncated":
        marker.write_bytes(marker.read_bytes()[:20])
    elif how == "missing_field":
        payload = json.loads(marker.read_bytes())
        payload.pop("start_sequence")
        marker.write_bytes(json.dumps(payload).encode())
    elif how == "ds_store":
        (directory / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
    elif how == "editor_backup":
        (directory / f"{marker.name}~").write_bytes(marker.read_bytes())


@pytest.mark.parametrize("how", ["truncated", "missing_field", "ds_store", "editor_backup"])
def test_a_corrupt_index_marker_only_holds_its_own_address(tmp_path: Path, how: str) -> None:
    async def scenario() -> None:
        service, _memory, _behavior = delivery(tmp_path)
        bad = service.sources.put(source(conversation_id="bad", delivery_seed="bad"))
        good = service.sources.put(source(conversation_id="good", delivery_seed="good"))
        _damage_index(service, bad, how)
        recovering = recovery(service)

        plan = recovering.plan()
        results = await recovering.recover_pending()

        assert plan.unreadable == (f"index/{SourceAddress.of(bad).digest}",)
        assert _state(service, good, MEMORY) is ConversationConsumerDeliveryState.COMMITTED
        assert _state(service, bad, MEMORY) is not ConversationConsumerDeliveryState.COMMITTED
        failed = next(result for result in results if result.envelope == bad and result.consumer is MEMORY)
        assert isinstance(failed.error, ConversationSourceError)

    asyncio.run(scenario())


def test_a_corrupt_index_under_a_marker_whose_envelope_is_gone_only_holds_its_address(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, _memory, _behavior = delivery(tmp_path)
        lost = source(conversation_id="bad", delivery_seed="lost")
        service.ledger.admit(lost)
        good = service.sources.put(source(conversation_id="good", delivery_seed="good"))
        _damage_index(service, lost, "ds_store")
        recovering = recovery(service)

        plan = recovering.plan()
        await recovering.recover_pending()

        assert plan.unreadable == (f"index/{SourceAddress.of(lost).digest}",)
        assert _state(service, good, MEMORY) is ConversationConsumerDeliveryState.COMMITTED

    asyncio.run(scenario())


def _damage_pending(service, envelope, how: str) -> None:  # type: ignore[no-untyped-def]
    path = service.ledger.pending.pending_root / f"{envelope.source_id}.json"
    if how == "truncated":
        path.write_bytes(path.read_bytes()[:15])
    elif how == "missing_address":
        payload = json.loads(path.read_bytes())
        payload.pop("address")
        path.write_bytes(json.dumps(payload).encode())
    elif how == "ds_store":
        (service.ledger.pending.pending_root / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")


@pytest.mark.parametrize("how", ["truncated", "missing_address"])
def test_a_corrupt_pending_marker_only_holds_its_own_source(tmp_path: Path, how: str) -> None:
    async def scenario() -> None:
        service, _memory, _behavior = delivery(tmp_path)
        bad = service.sources.put(source(conversation_id="bad", delivery_seed="bad"))
        good = service.sources.put(source(conversation_id="good", delivery_seed="good"))
        _damage_pending(service, bad, how)
        recovering = recovery(service)

        plan = recovering.plan()
        await recovering.recover_pending()

        assert plan.corrupt == (bad.source_id,)
        assert _state(service, good, MEMORY) is ConversationConsumerDeliveryState.COMMITTED
        marker = service.ledger.pending.pending_root / f"{bad.source_id}.json"
        assert marker.exists()
        with pytest.raises(ConversationSourceError):
            service.ledger.pending._address(marker)

    asyncio.run(scenario())


def test_a_stray_file_among_the_pending_markers_only_holds_itself(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, _memory, _behavior = delivery(tmp_path)
        first = service.sources.put(source(conversation_id="first", delivery_seed="first"))
        second = service.sources.put(source(conversation_id="second", delivery_seed="second"))
        _damage_pending(service, first, "ds_store")
        recovering = recovery(service)

        plan = recovering.plan()
        await recovering.recover_pending()

        assert plan.unreadable == ("pending/.DS_Store",)
        assert _state(service, first, MEMORY) is ConversationConsumerDeliveryState.COMMITTED
        assert _state(service, second, MEMORY) is ConversationConsumerDeliveryState.COMMITTED

    asyncio.run(scenario())


def test_a_corrupt_envelope_s_index_marker_is_not_cleared_as_an_orphan(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, _memory, _behavior = delivery(tmp_path)
        broken = service.sources.put(source(conversation_id="y", sequence=0, delivery_seed="broken"))
        later = service.sources.put(source(conversation_id="y", sequence=1, delivery_seed="later"))
        path = service.sources._path(broken.source_id)
        path.write_bytes(path.read_bytes()[:-5] + b"xxxxx")
        service.ledger.pending.clear(broken.source_id)
        now = [datetime.now(UTC) + timedelta(days=30)]
        recovering = recovery(service, orphan_grace=timedelta(hours=24), clock=lambda: now[0])

        results = await recovering.recover_pending()

        assert [marker.source_id for marker in service.ledger.earlier(later)] == [broken.source_id]
        waiting = next(result for result in results if result.envelope == later and result.consumer is MEMORY)
        assert waiting.error is not None
        assert _state(service, later, MEMORY) is ConversationConsumerDeliveryState.PENDING

    asyncio.run(scenario())


def test_cancelling_a_recovery_batch_stops_it_at_once(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, _memory, _behavior = delivery(tmp_path)
        first = service.sources.put(source(conversation_id="ordered", sequence=0, delivery_seed="a"))
        second = service.sources.put(source(conversation_id="ordered", sequence=1, delivery_seed="b"))
        started: list[tuple[str, ConversationSourceConsumer]] = []
        cancelled: list[ConversationSourceConsumer] = []
        entered = asyncio.Event()

        async def ensure_outcome(envelope, consumer):  # type: ignore[no-untyped-def]
            started.append((envelope.source_id, consumer))
            entered.set()
            try:
                await asyncio.sleep(1.0)
            except asyncio.CancelledError:
                cancelled.append(consumer)
                raise

        service.ensure_outcome = ensure_outcome  # type: ignore[method-assign]
        recovering = recovery(service)
        entries = recovering.plan().attempt
        task = asyncio.create_task(recovering.recover_all(entries))
        await entered.wait()
        await asyncio.sleep(0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        assert (second.source_id, MEMORY) not in started
        assert (first.source_id, MEMORY) in started
        assert cancelled.count(BEHAVIOR) == 2
        assert recovering.retries.entry(recovery_key(first.source_id, MEMORY)) is None

    asyncio.run(scenario())


@pytest.mark.parametrize("consumer", [MEMORY, BEHAVIOR])
def test_an_output_over_the_read_bound_is_a_corrupted_delivery_not_a_crash(tmp_path: Path, consumer) -> None:  # type: ignore[no-untyped-def]

    async def scenario() -> None:
        service, _memory, _behavior = delivery(tmp_path)
        envelope = service.sources.put(source(conversation_id="output"))
        await service.ensure_outcome(envelope, consumer)
        service.consumers[consumer].output_store.max_file_bytes = 16

        assert _state(service, envelope, consumer) is ConversationConsumerDeliveryState.CORRUPTED
        plan = recovery(service).plan()
        held = plan.broken if consumer is MEMORY else plan.salvaged
        assert [(entry.envelope.source_id, entry.consumer) for entry in held] == [(envelope.source_id, consumer)]

    asyncio.run(scenario())
