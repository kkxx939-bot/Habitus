from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from habitus.infrastructure.store.contracts.lock import LockLostError, LockToken
from habitus.infrastructure.store.sqlite import SQLiteLockStore
from habitus.runtime.lease import Lease, LeaseBusyError, LeaseLostError
from habitus.runtime.scene_lock import SceneWriteLock
from tests.unit.runtime.test_generation import wired

KEY = "lease:test"
SCENE_KEY = "scene:generation:test"


def locks(tmp_path: Path) -> SQLiteLockStore:
    return SQLiteLockStore(tmp_path / "locks.sqlite3")


def lease(store: SQLiteLockStore, *, ttl: float = 5.0, heartbeat: float = 1.0) -> Lease:
    return Lease(store, KEY, ttl_seconds=ttl, heartbeat_seconds=heartbeat, poll_seconds=0.05)


def held_elsewhere(store: SQLiteLockStore, key: str = KEY) -> bool:
    try:
        token = store.acquire(key, 1)
    except TimeoutError:
        return True
    store.release(token)
    return False


def test_two_holders_in_one_process_take_turns(tmp_path) -> None:
    shared = lease(locks(tmp_path))

    async def scenario() -> None:
        async with shared.held(wait_seconds=0.0):
            with pytest.raises(LeaseBusyError):
                async with shared.held(wait_seconds=0.0):
                    pass
        async with shared.held(wait_seconds=0.0):
            pass

    asyncio.run(scenario())


def test_another_holder_keeps_the_lease_until_it_lets_go(tmp_path) -> None:
    mine, theirs = lease(locks(tmp_path)), lease(locks(tmp_path))

    async def scenario() -> None:
        async with theirs.held(wait_seconds=0.0):
            with pytest.raises(LeaseBusyError):
                async with mine.held(wait_seconds=0.2):
                    pass
        async with mine.held(wait_seconds=0.0):
            pass

    asyncio.run(scenario())


def test_a_crashed_holder_is_taken_over_only_after_its_lease_expires(tmp_path) -> None:
    crashed = locks(tmp_path).acquire(KEY, 1)
    survivor = lease(locks(tmp_path), ttl=2.0, heartbeat=0.5)
    got: list[LockToken] = []

    async def scenario() -> float:
        with pytest.raises(LeaseBusyError):
            async with survivor.held(wait_seconds=0.0):
                pass
        started = time.monotonic()
        async with survivor.held(wait_seconds=5.0) as token:
            got.append(token)
        return time.monotonic() - started

    waited = asyncio.run(scenario())
    assert got and got[0].fence > crashed.fence
    assert waited < 4.0


class FlakyRenewals:
    def __init__(self, inner: SQLiteLockStore, script: list[bool]) -> None:
        self.inner = inner
        self.script = script
        self.renewals = 0

    def acquire(self, lock_key: str, ttl_seconds: int = 30) -> LockToken:
        return self.inner.acquire(lock_key, ttl_seconds)

    def renew(self, token: LockToken, ttl_seconds: int = 30) -> LockToken:
        fails = self.script[self.renewals] if self.renewals < len(self.script) else self.script[-1]
        self.renewals += 1
        if fails:
            raise LockLostError("renewal refused")
        return self.inner.renew(token, ttl_seconds)

    def release(self, token: LockToken) -> None:
        self.inner.release(token)


def test_a_lease_that_cannot_be_renewed_cancels_the_holder_before_it_expires(tmp_path) -> None:
    flaky = FlakyRenewals(locks(tmp_path), [True])
    held = Lease(flaky, KEY, ttl_seconds=2.0, heartbeat_seconds=0.5, poll_seconds=0.05)  # type: ignore[arg-type]
    reached: list[str] = []

    async def scenario() -> None:
        async with held.held(wait_seconds=0.0):
            await asyncio.sleep(10.0)
            reached.append("end")

    started = time.monotonic()
    with pytest.raises(LeaseLostError):
        asyncio.run(scenario())
    assert reached == [] and time.monotonic() - started < 3.0
    assert flaky.renewals >= 1


def test_one_missed_renewal_before_expiry_does_not_cancel(tmp_path) -> None:
    flaky = FlakyRenewals(locks(tmp_path), [True, False])
    held = Lease(flaky, KEY, ttl_seconds=2.0, heartbeat_seconds=0.5, poll_seconds=0.05)  # type: ignore[arg-type]

    async def scenario() -> str:
        async with held.held(wait_seconds=0.0):
            await asyncio.sleep(2.5)
        return "done"

    assert asyncio.run(scenario()) == "done"
    assert flaky.renewals >= 2


def test_only_the_scene_step_of_a_generation_holds_the_scene_lock(tmp_path) -> None:
    order: list[str] = []
    (tmp_path / "gen").mkdir()
    run = wired(tmp_path / "gen", order)
    probe = locks(tmp_path)
    run.scene_lock = SceneWriteLock(
        Lease(locks(tmp_path), SCENE_KEY, ttl_seconds=5.0, heartbeat_seconds=1.0, poll_seconds=0.05)
    )
    seen: dict[str, bool] = {}
    write = run.marks.write

    def mark_probe(mark):  # type: ignore[no-untyped-def]
        seen["完成标记"] = held_elsewhere(probe, SCENE_KEY)
        return write(mark)

    run.marks.write = mark_probe  # type: ignore[method-assign]
    scene = run.scene.generate

    async def scene_probe(**kwargs):  # type: ignore[no-untyped-def]
        seen["语义树"] = await asyncio.to_thread(held_elsewhere, probe, SCENE_KEY)
        return await scene(**kwargs)

    run.scene.generate = scene_probe  # type: ignore[method-assign]
    result = asyncio.run(run.run(run.today()))
    assert result.complete
    assert seen == {"语义树": True, "完成标记": False}
    assert held_elsewhere(probe, SCENE_KEY) is False
