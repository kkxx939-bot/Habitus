from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

import pytest

from habitus.behavior.retry import RetryReport
from habitus.foundation.lifecycle import BackoffPolicy
from habitus.infrastructure.lifecycle import RetryLedger
from habitus.model_client import (
    CallFailureConfig,
    ModelClientError,
    ModelQuotaError,
    ModelTransportError,
    ModelUnreachable,
)
from habitus.model_client.breaker import CircuitBreaker
from habitus.runtime.generation_marks import GenerationMark, GenerationMarks
from habitus.runtime.lease import Lease
from habitus.runtime.model_queue import (
    CATEGORIES,
    DONE,
    FAILED,
    RETRY,
    SYNC,
    UNREACHABLE,
    ModelQueue,
    ModelQueueState,
    QueueJournal,
    QueueSettings,
)
from habitus.runtime.model_queue_health import queue_problems
from habitus.series.reader import SeriesReader
from tests.lock_store import ProcessLocalLockStore
from tests.series_helpers import read_series
from tests.unit.runtime.test_scene_step import NOW, FakeCatalog, publish_step_day, scene_step
from tests.unit.scene.fixtures import CST, Site

TODAY = NOW.date()


def queue_for(tmp_path, scene, site, *, clock=lambda: NOW, sealed=lambda: TODAY, **options) -> ModelQueue:  # type: ignore[no-untyped-def]
    values = dict(
        scene=scene,
        series=SeriesReader(site.behavior_tree, name="model_queue"),
        today=lambda: clock().astimezone(CST).date(),
        sealed_day=sealed,
        retries=RetryLedger(
            tmp_path / "scene",
            owner="model-queue",
            policy=BackoffPolicy(base_seconds=60.0, cap_seconds=3600.0),
            max_attempts=3,
            clock=clock,
        ),
        lease=Lease(ProcessLocalLockStore(), "scene:model-queue:test", ttl_seconds=60.0, heartbeat_seconds=20.0),
        journal=QueueJournal(tmp_path / "scene" / "model_queue", artifact_root=tmp_path / "scene", zone=CST),
        clock=clock,
    )
    values.update(options)
    return ModelQueue(**values)  # type: ignore[arg-type]


def site_and_scene(tmp_path, **options):  # type: ignore[no-untyped-def]

    site = Site(tmp_path, now=NOW)
    if "catalog" not in options:
        options["catalog"] = FakeCatalog()
    scene = scene_step(tmp_path, site, **options)
    publish_step_day(site)
    asyncio.run(scene.syncing.run(read_series(site.behavior_tree, cutoff=TODAY), NOW, []))
    options["catalog"].revision += 1
    return site, scene


def scene_files(root: Path) -> dict[str, bytes]:
    found = {}
    for path in sorted((root / "scene").rglob("*")):
        relative = path.relative_to(root / "scene").as_posix()
        if path.is_file() and not relative.startswith(("model_queue/", "lifecycle/")) and "retry" not in relative:
            found[relative] = path.read_bytes()
    return found


def outcomes(report) -> list[tuple[str, str]]:  # type: ignore[no-untyped-def]
    return [(item.category, item.outcome) for item in report.done]


def test_a_queue_stopped_halfway_is_picked_up_from_disk_by_a_fresh_queue(tmp_path) -> None:
    site, scene = site_and_scene(tmp_path / "straight")
    asyncio.run(queue_for(tmp_path / "straight", scene, site).drain())

    site, scene = site_and_scene(tmp_path / "killed")
    first = queue_for(tmp_path / "killed", scene, site)
    seen: list[int] = []

    def stop() -> bool:
        seen.append(1)
        return len(seen) > 1

    stopped = asyncio.run(first.drain(stop=stop))
    assert outcomes(stopped) == [(SYNC, DONE)]
    resumed = asyncio.run(queue_for(tmp_path / "killed", scene, site).drain())
    assert resumed.clear and (SYNC, DONE) not in outcomes(resumed)
    assert scene_files(tmp_path / "killed") == scene_files(tmp_path / "straight")


def test_sealed_work_is_not_owed_until_the_day_is_sealed(tmp_path) -> None:
    site, scene = site_and_scene(tmp_path)
    sealed: list[object] = [None]
    queue = queue_for(tmp_path, scene, site, sealed=lambda: sealed[0])
    report = asyncio.run(queue.drain())
    assert report.done == () and report.clear
    assert report.owed == dict.fromkeys(CATEGORIES, 0)
    sealed[0] = TODAY
    assert (SYNC, DONE) in outcomes(asyncio.run(queue.drain()))


def test_a_failed_item_backs_off_on_the_retry_ledger_and_the_queue_moves_on(tmp_path) -> None:
    clock = [NOW]
    site, scene = site_and_scene(tmp_path)
    queue = queue_for(tmp_path, scene, site, clock=lambda: clock[0])
    real = scene.syncing.run
    broken = [True]

    async def sync(*args, **kwargs):  # type: ignore[no-untyped-def]
        if broken[0]:
            raise OSError("disk")
        return await real(*args, **kwargs)

    scene.syncing.run = sync  # type: ignore[method-assign]
    report = asyncio.run(queue.drain())
    assert outcomes(report) == [(SYNC, FAILED)]
    assert report.owed[SYNC] == 1 and not report.clear
    broken[0] = False
    assert (SYNC, DONE) not in outcomes(asyncio.run(queue.drain()))
    clock[0] = NOW + timedelta(seconds=61)
    assert outcomes(asyncio.run(queue.drain()))[0] == (SYNC, DONE)


class _Entered:
    item_id = "0" * 32
    entered_at = NOW - timedelta(hours=1)


def _breaker(clock: list, threshold: int = 3) -> CircuitBreaker:  # type: ignore[type-arg]

    return CircuitBreaker(
        CallFailureConfig(
            breaker_failure_threshold=threshold, breaker_reset_base_seconds=60.0, breaker_reset_max_seconds=600.0
        ),
        monotonic=lambda: (clock[0] - NOW).total_seconds(),
    )


def _model_call(breaker: CircuitBreaker | None, error: Exception | None) -> None:
    if breaker is None:
        if error is not None:
            raise error
        return
    breaker.before_call()
    cause = error.__cause__ if error is not None and error.__cause__ is not None else error
    if isinstance(cause, ModelClientError):
        breaker.record_failure(cause)
        raise error  # type: ignore[misc]
    breaker.record_success()


def _failing_sync(scene, error, breaker=None):  # type: ignore[no-untyped-def]

    real = scene.syncing.run
    holder = [error]

    async def run(*args, **kwargs):  # type: ignore[no-untyped-def]
        _model_call(breaker, holder[0])
        return await real(*args, **kwargs)

    scene.syncing.run = run  # type: ignore[method-assign]
    return holder


def _unreachable_from(cause: Exception) -> ModelUnreachable:
    error = ModelUnreachable(f"model: {type(cause).__name__}")
    error.__cause__ = cause
    return error


def test_one_item_that_keeps_failing_on_the_model_is_kept_tried_every_round_and_never_given_up(tmp_path) -> None:
    site, scene = site_and_scene(tmp_path)
    clock = [NOW]
    key = f"sync:{TODAY.isoformat()}"
    failing = _failing_sync(scene, _unreachable_from(ModelTransportError("read timed out")))
    queue = queue_for(tmp_path, scene, site, clock=lambda: clock[0])
    report = asyncio.run(queue.drain())
    assert outcomes(report) == [(SYNC, UNREACHABLE)] and not queue.state.down()
    assert queue.retries.entry(key) is None and report.owed[SYNC] == 1 and not report.clear
    for attempt in range(7):
        clock[0] += timedelta(minutes=1)
        again = asyncio.run(queue.drain())
        assert outcomes(again) == [(SYNC, UNREACHABLE)] and not queue.state.down(), attempt
        assert queue.retries.entry(key) is None
    failing[0] = None
    clock[0] += timedelta(minutes=1)
    assert asyncio.run(queue.drain()).clear


class _FlakyRetry:
    def __init__(self, failing: list[bool], breaker: CircuitBreaker | None = None) -> None:
        self.failing = failing
        self.breaker = breaker
        self.pending = True

    def due(self, *, through):  # type: ignore[no-untyped-def]
        return (object.__new__(_Entered),) if self.pending else ()

    async def run_once(self, *, through):  # type: ignore[no-untyped-def]
        try:
            _model_call(self.breaker, ModelTransportError("503 service unavailable") if self.failing[0] else None)
        except ModelClientError:
            return RetryReport(taken=1, unavailable=1)
        self.pending = False
        return RetryReport(taken=1, recovered=1)


@pytest.mark.parametrize(
    "error",
    [ModelTransportError("503 service unavailable"), ModelQuotaError("insufficient balance")],
    ids=["transport", "quota"],
)
def test_a_model_outage_opens_the_chat_breaker_pauses_the_queue_and_nothing_is_given_up(tmp_path, error) -> None:  # type: ignore[no-untyped-def]

    recovered_at = NOW + timedelta(seconds=400)
    site, scene = site_and_scene(tmp_path / "straight")
    straight = _FlakyRetry([False])
    asyncio.run(queue_for(tmp_path / "straight", scene, site, retry=straight, clock=lambda: recovered_at).drain())

    site, scene = site_and_scene(tmp_path / "outage")
    clock = [NOW]
    breaker = _breaker(clock, threshold=2)
    failing = _failing_sync(scene, _unreachable_from(error), breaker)
    down = [True]
    retry = _FlakyRetry(down, breaker)
    queue = queue_for(
        tmp_path / "outage", scene, site, retry=retry, clock=lambda: clock[0], state=ModelQueueState(breaker)
    )
    report = asyncio.run(queue.drain())
    assert outcomes(report) == [(RETRY, UNREACHABLE), (SYNC, UNREACHABLE)] and queue.state.down()
    assert report.owed[SYNC] == 1 and report.owed[RETRY] == 1
    assert report.backing_off_until == clock[0] + timedelta(seconds=60)
    assert asyncio.run(queue.drain()).done == ()
    clock[0] += timedelta(seconds=61)
    report = asyncio.run(queue.drain())
    assert outcomes(report) == [(RETRY, UNREACHABLE)] and queue.state.down()
    assert report.backing_off_until == clock[0] + timedelta(seconds=120)
    snapshot = breaker.snapshot()
    assert snapshot.open and snapshot.reason is not None
    assert queue_problems(queue.state, queue.settings, clock[0]) == []
    assert snapshot.reason.value == "network_error"
    failing[0] = None
    down[0] = False
    clock[0] = recovered_at
    report = asyncio.run(queue.drain())
    assert report.clear and not queue.state.down()
    assert queue.retries.size() == 0
    assert scene_files(tmp_path / "outage") == scene_files(tmp_path / "straight")


def test_a_retry_item_stuck_on_the_model_is_kept_and_the_later_work_is_done(tmp_path) -> None:
    site, scene = site_and_scene(tmp_path)
    asked: list[int] = []

    class Retry:
        def due(self, *, through):  # type: ignore[no-untyped-def]
            return (object.__new__(_Entered),)

        async def run_once(self, *, through):  # type: ignore[no-untyped-def]
            asked.append(1)
            return RetryReport(taken=1, unavailable=1)

    clock = [NOW]
    queue = queue_for(tmp_path, scene, site, retry=Retry(), clock=lambda: clock[0])
    report = asyncio.run(queue.drain())
    assert outcomes(report)[0] == (RETRY, UNREACHABLE) and not queue.state.down()
    assert (SYNC, DONE) in outcomes(report)
    assert report.owed[RETRY] == 1
    tried = len(asked)
    assert outcomes(asyncio.run(queue.drain())) == [(RETRY, UNREACHABLE)] and len(asked) == tried + 1
    assert not queue.state.down()


def test_a_queue_halted_by_the_open_breaker_still_counts_what_the_later_categories_owe(tmp_path) -> None:
    site, scene = site_and_scene(tmp_path)
    synced = scene.concepts.synced_version()
    clock = [NOW]
    breaker = _breaker(clock, threshold=1)
    queue = queue_for(tmp_path, scene, site, retry=_FlakyRetry([True], breaker), state=ModelQueueState(breaker))
    report = asyncio.run(queue.drain())
    assert outcomes(report) == [(RETRY, UNREACHABLE)] and queue.state.down()
    assert report.owed[SYNC] == 1 and queue.state.owed_now()[SYNC] == 1
    assert scene.concepts.synced_version() == synced


def test_what_is_owed_survives_midnight_until_it_is_really_cleared(tmp_path) -> None:
    site, scene = site_and_scene(tmp_path)
    marks = GenerationMarks(tmp_path / "scene" / "generation", artifact_root=tmp_path / "scene")
    clock = [NOW]
    sealed: list[object] = [TODAY]
    queue = queue_for(tmp_path, scene, site, clock=lambda: clock[0], sealed=lambda: sealed[0], marks=marks)
    real = scene.syncing.run

    async def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    scene.syncing.run = broken  # type: ignore[method-assign]
    marks.write(GenerationMark(day=TODAY, finished_at=NOW - timedelta(minutes=5)))
    asyncio.run(queue.drain())
    since = queue.state.since[SYNC]
    clock[0] = NOW + timedelta(days=1)
    sealed[0] = None
    report = asyncio.run(queue.drain())
    assert report.owed[SYNC] == 1 and queue.state.since[SYNC] == since and not report.clear
    marks.write(GenerationMark(day=TODAY + timedelta(days=1), finished_at=clock[0] + timedelta(minutes=5)))
    clock[0] += timedelta(minutes=10)
    sealed[0] = TODAY + timedelta(days=1)
    asyncio.run(queue.drain())
    assert queue.state.since[SYNC] == since
    assert dict(queue_problems(queue.state, queue.settings, clock[0]))["model_queue_crossed"].endswith("sync×1")
    marks.write(GenerationMark(day=TODAY + timedelta(days=2), finished_at=clock[0] + timedelta(days=1)))
    clock[0] += timedelta(days=1, minutes=10)
    sealed[0] = TODAY + timedelta(days=2)
    asyncio.run(queue.drain())
    assert dict(queue_problems(queue.state, queue.settings, clock[0]))["model_queue_crossed"].endswith("sync×2")
    scene.syncing.run = real  # type: ignore[method-assign]
    clock[0] += timedelta(hours=1)
    assert asyncio.run(queue.drain()).owed[SYNC] == 0 and SYNC not in queue.state.since
    assert "model_queue_crossed" not in dict(queue_problems(queue.state, queue.settings, clock[0]))


def test_a_category_that_cannot_read_what_it_owes_does_not_stop_the_later_ones_and_is_not_silent(tmp_path) -> None:
    site, scene = site_and_scene(tmp_path)
    queue = queue_for(tmp_path, scene, site)
    real = scene.syncing.plan
    broken = [True]

    async def plan(*args, **kwargs):  # type: ignore[no-untyped-def]
        if broken[0]:
            raise OSError("unreadable")
        return await real(*args, **kwargs)

    scene.syncing.plan = plan  # type: ignore[method-assign]
    try:
        asyncio.run(queue.drain())
    except OSError:
        pass
    else:
        raise AssertionError("the read error must not be silent")
    assert queue.state.errors == {SYNC: "OSError"}
    assert dict(queue_problems(queue.state, queue.settings, NOW))["model_queue_scan"].endswith("sync: OSError")
    broken[0] = False
    assert asyncio.run(queue.drain()).clear and queue.state.errors == {}
    assert queue_problems(queue.state, queue.settings, NOW) == []


def test_two_queues_on_one_root_do_not_work_at_the_same_time(tmp_path) -> None:
    site, scene = site_and_scene(tmp_path)
    queue = queue_for(tmp_path, scene, site)

    async def main():  # type: ignore[no-untyped-def]
        async with queue.lease.held(wait_seconds=0.0):
            return await queue.drain()

    report = asyncio.run(main())
    assert report.held_elsewhere and not report.clear and report.done == ()


def test_health_reports_a_large_backlog_and_work_owed_across_generations_until_it_clears(tmp_path) -> None:
    state = ModelQueueState()
    settings = QueueSettings(warning_items=3, warning_wait_seconds=3_600.0)
    assert queue_problems(state, settings, NOW) == []
    state.record(RETRY, 2, NOW)
    assert queue_problems(state, settings, NOW + timedelta(minutes=30)) == []
    state.record(SYNC, 1, NOW)
    found = dict(queue_problems(state, settings, NOW))
    assert "owed 3: retry=2, sync=1" in found["model_queue_backlog"]
    state.record(SYNC, 0, NOW)
    assert (
        "oldest waited 3600s" in dict(queue_problems(state, settings, NOW + timedelta(hours=1)))["model_queue_backlog"]
    )

    site, scene = site_and_scene(tmp_path)
    marks = GenerationMarks(tmp_path / "scene" / "generation", artifact_root=tmp_path / "scene")
    clock = [NOW]
    queue = queue_for(tmp_path, scene, site, clock=lambda: clock[0], marks=marks)

    async def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    real = scene.syncing.run
    scene.syncing.run = broken  # type: ignore[method-assign]
    marks.write(GenerationMark(day=TODAY, finished_at=NOW - timedelta(minutes=5)))
    asyncio.run(queue.drain())
    marks.write(GenerationMark(day=TODAY + timedelta(days=1), finished_at=NOW + timedelta(minutes=5)))
    clock[0] = NOW + timedelta(minutes=10)
    asyncio.run(queue.drain())
    assert dict(queue_problems(queue.state, queue.settings, clock[0]))["model_queue_crossed"].endswith("sync×1")
    scene.syncing.run = real  # type: ignore[method-assign]
    clock[0] = NOW + timedelta(hours=1)
    assert asyncio.run(queue.drain()).clear
    assert queue_problems(queue.state, queue.settings, clock[0]) == []
