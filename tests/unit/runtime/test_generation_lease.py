"""语义树写锁与模型队列的跨进程租约（``runtime.generation_lease.Lease``；实时化方案第 9 节）。

- ``Lease`` 本身：进程内两段互斥；另一个持有者（另一份锁库连接，等同另一个进程）拿着时拿不到；持有者崩了（不放、不续）
  要等租约过期才能接管，接管拿到的是更大的 fencing 序号；续不上、租约要过期时取消持有它的那一段并抛 ``LeaseLostError``，
  一次续不上而租约还没到期不取消。
- 语义树写锁的持有范围：换代里只有语义树那一步持有它。预测根租约与那一拍已删（裁定 121），原来测它们的几条随之删掉。

用真实的 ``SQLiteLockStore``（两个实例连同一个文件，等同两个进程）。
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from habitus.infrastructure.store.contracts.lock import LockLostError, LockToken
from habitus.infrastructure.store.sqlite import SQLiteLockStore
from habitus.runtime.generation_lease import Lease, LeaseBusyError, LeaseLostError
from habitus.runtime.scene_lock import SceneWriteLock
from tests.unit.runtime.test_generation import wired

KEY = "lease:test"
SCENE_KEY = "scene:generation:test"


def locks(tmp_path: Path) -> SQLiteLockStore:
    return SQLiteLockStore(tmp_path / "locks.sqlite3")


def lease(store: SQLiteLockStore, *, ttl: float = 5.0, heartbeat: float = 1.0) -> Lease:
    return Lease(store, KEY, ttl_seconds=ttl, heartbeat_seconds=heartbeat, poll_seconds=0.05)


def held_elsewhere(store: SQLiteLockStore, key: str = KEY) -> bool:
    """此刻这把租约是不是被人拿着：用另一份锁库连接试拿一下（拿到就马上放掉）。"""

    try:
        token = store.acquire(key, 1)
    except TimeoutError:
        return True
    store.release(token)
    return False


# ── Lease 本身 ──────────────────────────────────────────────────────────


def test_two_holders_in_one_process_take_turns(tmp_path) -> None:
    shared = lease(locks(tmp_path))

    async def scenario() -> None:
        async with shared.held(wait_seconds=0.0):
            with pytest.raises(LeaseBusyError):
                async with shared.held(wait_seconds=0.0):
                    pass  # pragma: no cover - 拿不到
        async with shared.held(wait_seconds=0.0):
            pass

    asyncio.run(scenario())


def test_another_holder_keeps_the_lease_until_it_lets_go(tmp_path) -> None:
    mine, theirs = lease(locks(tmp_path)), lease(locks(tmp_path))

    async def scenario() -> None:
        async with theirs.held(wait_seconds=0.0):
            with pytest.raises(LeaseBusyError):
                async with mine.held(wait_seconds=0.2):
                    pass  # pragma: no cover - 拿不到
        async with mine.held(wait_seconds=0.0):
            pass

    asyncio.run(scenario())


def test_a_crashed_holder_is_taken_over_only_after_its_lease_expires(tmp_path) -> None:
    """持有者崩了（拿了不续也不放）：租期之内别人拿不到；过期后接管，拿到更大的 fencing 序号。"""

    crashed = locks(tmp_path).acquire(KEY, 1)
    survivor = lease(locks(tmp_path), ttl=2.0, heartbeat=0.5)
    got: list[LockToken] = []

    async def scenario() -> float:
        with pytest.raises(LeaseBusyError):
            async with survivor.held(wait_seconds=0.0):
                pass  # pragma: no cover - 还没过期
        started = time.monotonic()
        async with survivor.held(wait_seconds=5.0) as token:
            got.append(token)
        return time.monotonic() - started

    waited = asyncio.run(scenario())
    assert got and got[0].fence > crashed.fence
    assert waited < 4.0


class FlakyRenewals:
    """包一层真实锁库：续租按给定的剧本失败（``True`` = 这一次续不上）。"""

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
            reached.append("end")  # pragma: no cover - 应该在租约到期前被取消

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
            await asyncio.sleep(2.5)  # 比一个租期还长：靠第二次续租活下来
        return "done"

    assert asyncio.run(scenario()) == "done"
    assert flaky.renewals >= 2


# ── 语义树写锁的持有范围 ────────────────────────────────────────────────


def test_only_the_scene_step_of_a_generation_holds_the_scene_lock(tmp_path) -> None:
    """语义树写锁只有语义树那一步持有，别的步（这里看完成标记那一步）都不持；做完放开。语义树一步不拿写锁、或别的步也拿着，
    这里都会变红。"""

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
