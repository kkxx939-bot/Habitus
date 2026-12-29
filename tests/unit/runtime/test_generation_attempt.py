from __future__ import annotations

import asyncio
from datetime import timedelta

from habitus.runtime.health import _generation_state_checks
from habitus.runtime.lease import Lease
from habitus.runtime.model_queue import ModelQueueState
from habitus.runtime.scene_lock import SceneWriteLock
from tests.lock_store import ProcessLocalLockStore
from tests.unit.runtime.test_generation import wired
from tests.unit.runtime.test_generation_runner import worker_for
from tests.unit.runtime.test_model_queue import queue_for, scene_files, site_and_scene
from tests.unit.runtime.test_scene_step import NOW


def lease(store=None, key: str = "lease:test", ttl: float = 5.0) -> Lease:  # type: ignore[no-untyped-def]
    return Lease(store or ProcessLocalLockStore(), key, ttl_seconds=ttl, heartbeat_seconds=ttl / 4, poll_seconds=0.02)


def scene_lock() -> SceneWriteLock:
    return SceneWriteLock(lease(key="scene:generation:test"))


def generation(tmp_path, order: list[str], **options):  # type: ignore[no-untyped-def]
    (tmp_path / "gen").mkdir(exist_ok=True)
    return wired(tmp_path / "gen", order, **options)


def test_a2_9_a_failed_must_step_is_retried_in_a_later_round(tmp_path) -> None:
    order: list[str] = []
    run = generation(tmp_path, order)
    write = run.marks.write
    broken = [True]

    def flaky(mark):  # type: ignore[no-untyped-def]
        if broken[0]:
            raise OSError("disk")
        return write(mark)

    run.marks.write = flaky  # type: ignore[method-assign]
    runner = worker_for(run, tmp_path)
    wall = [NOW]
    runner._clock = lambda: wall[0]

    asyncio.run(runner.attempt())
    assert runner.last_result is not None and runner.last_result.failed == "mark"
    checks = {item.name: item for item in _generation_state_checks(runner)}
    assert checks["generation"].status.value == "degraded" and "next retry at" in checks["generation"].detail

    broken[0] = False
    asyncio.run(runner.attempt())
    assert order.count("语义树") == 1 and run.marks.finished(run.today()) is not True
    wall[0] = NOW + timedelta(hours=2)
    asyncio.run(runner.attempt())
    assert order.count("语义树") == 2 and run.marks.finished(run.today()) is True
    assert "generation" not in {item.name for item in _generation_state_checks(runner)}


def test_a_look_that_raises_is_kept_and_reported_until_a_look_succeeds(tmp_path) -> None:
    run = generation(tmp_path, [])
    ready = run.ready
    broken = [True]

    def flaky():  # type: ignore[no-untyped-def]
        if broken[0]:
            raise OSError("disk")
        return ready()

    run.ready = flaky  # type: ignore[method-assign]
    runner = worker_for(run, tmp_path)

    asyncio.run(runner.attempt())
    assert isinstance(runner.look_error, OSError)
    checks = {item.name: item for item in _generation_state_checks(runner)}
    assert checks["generation_look"].detail == "last_error:OSError" and not checks["generation_look"].critical

    broken[0] = False
    asyncio.run(runner.attempt())
    assert runner.look_error is None and runner.last_error is None
    assert runner.last_result is not None and runner.last_result.complete
    assert "generation_look" not in {item.name for item in _generation_state_checks(runner)}


def test_the_generation_raises_the_flag_while_it_runs_and_lowers_it_even_when_it_fails(tmp_path) -> None:
    order: list[str] = []
    run = generation(tmp_path, order)
    state = ModelQueueState()
    run.generating = state.set_generating
    seen: list[bool] = []
    write = run.marks.write
    fail = [False]

    def probe(mark):  # type: ignore[no-untyped-def]
        seen.append(state.generating)
        if fail[0]:
            raise OSError("disk")
        return write(mark)

    run.marks.write = probe  # type: ignore[method-assign]
    fail[0] = True
    assert asyncio.run(run.run(run.today())).failed == "mark" and state.generating is False
    fail[0] = False
    assert asyncio.run(run.run(run.today())).complete and state.generating is False
    assert seen == [True, True]


def test_a2_7_the_queue_takes_no_item_while_a_generation_runs_and_goes_on_afterwards(tmp_path) -> None:
    site, scene = site_and_scene(tmp_path)
    queue = queue_for(tmp_path, scene, site)
    queue.state.set_generating(True)
    before = scene_files(tmp_path)

    async def main():  # type: ignore[no-untyped-def]
        draining = asyncio.create_task(queue.drain())
        await asyncio.sleep(0.6)
        assert not draining.done() and scene_files(tmp_path) == before
        queue.state.set_generating(False)
        return await draining

    report = asyncio.run(main())
    assert report.clear and report.done and scene_files(tmp_path) != before


def test_a_queue_told_to_stop_while_waiting_for_the_generation_returns(tmp_path) -> None:
    site, scene = site_and_scene(tmp_path)
    queue = queue_for(tmp_path, scene, site)
    queue.state.set_generating(True)
    stop = [False]

    async def main():  # type: ignore[no-untyped-def]
        draining = asyncio.create_task(queue.drain(stop=lambda: stop[0]))
        await asyncio.sleep(0.3)
        stop[0] = True
        return await asyncio.wait_for(draining, timeout=5.0)

    report = asyncio.run(main())
    assert report.done == () and not report.clear


def locked_queue(tmp_path):  # type: ignore[no-untyped-def]

    lock = scene_lock()
    wrote: list[bool] = []
    site, scene = site_and_scene(tmp_path)
    inner = scene.concepts.write_synced_version

    def probed(version):  # type: ignore[no-untyped-def]
        wrote.append(lock.writing_now)
        return inner(version)

    scene.concepts.write_synced_version = probed  # type: ignore[method-assign]
    return queue_for(tmp_path, scene, site, scene_lock=lock), lock, wrote


def test_a2_6_the_queue_writes_only_after_the_generations_scene_step_and_inside_the_lock(tmp_path) -> None:
    queue, lock, wrote = locked_queue(tmp_path)
    before = scene_files(tmp_path)

    async def main():  # type: ignore[no-untyped-def]
        async with lock.held():
            draining = asyncio.create_task(queue.drain())
            await asyncio.sleep(0.6)
            assert not draining.done() and scene_files(tmp_path) == before
        return await draining

    report = asyncio.run(main())
    assert report.clear and scene_files(tmp_path) != before
    assert wrote and all(wrote)
    assert lock.writing_now is False
