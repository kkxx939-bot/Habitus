from __future__ import annotations

import asyncio
import inspect
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from habitus.behavior.retry import (
    Attempt,
    Reduction,
    RetryBranch,
    RetryCause,
    RetryItem,
    RetryKind,
    RetryStage,
    retry_id,
)
from habitus.behavior.retry.store import RetryBacklogStore
from habitus.config import ConfigError
from habitus.config.scene import SceneConfig
from habitus.foundation.lifecycle import BackoffPolicy
from habitus.infrastructure.lifecycle import RetryLedger
from habitus.model_client import CallFailureConfig, ModelTransportError
from habitus.model_client.breaker import CircuitBreaker
from habitus.runtime import health as health_module
from habitus.runtime.generation import Generation
from habitus.runtime.generation_marks import GenerationMark, GenerationMarks
from habitus.runtime.generation_result import (
    DONE as STEP_DONE,
)
from habitus.runtime.generation_result import (
    RETRY as RETRY_STEP,
)
from habitus.runtime.generation_result import STEPS
from habitus.runtime.lease import Lease
from habitus.runtime.model_queue import (
    DONE,
    RETRY,
    SYNC,
    UNREACHABLE,
    ModelQueue,
    ModelQueueState,
    QueueJournal,
    QueueSettings,
)
from habitus.runtime.model_queue_worker import ModelQueueWorker
from habitus.series.reader import SeriesReader
from tests.lock_store import ProcessLocalLockStore
from tests.unit.runtime.test_generation import assembled_with, generate, sealed_through
from tests.unit.runtime.test_model_queue import site_and_scene
from tests.unit.runtime.test_scene_step import NOW, publish_step_day, scene_step
from tests.unit.scene.fixtures import CST, Site

TODAY = NOW.date()


def fresh(root: Path):  # type: ignore[no-untyped-def]

    site = Site(root, now=NOW)
    publish_step_day(site)
    return site, scene_step(root, site)


def synced(root: Path):  # type: ignore[no-untyped-def]

    root.mkdir(parents=True, exist_ok=True)
    return site_and_scene(root)


def queue_on(root: Path, scene, site, *, clock=lambda: NOW, sealed=lambda: TODAY, **options) -> ModelQueue:  # type: ignore[no-untyped-def]

    values = dict(
        scene=scene,
        series=SeriesReader(site.behavior_tree, name="model_queue"),
        today=lambda: clock().astimezone(CST).date(),
        sealed_day=sealed,
        retries=RetryLedger(
            root / "scene",
            owner="model-queue",
            policy=BackoffPolicy(base_seconds=60.0, cap_seconds=3600.0),
            max_attempts=3,
            clock=clock,
        ),
        lease=Lease(ProcessLocalLockStore(), "scene:model-queue:acceptance", ttl_seconds=60.0, heartbeat_seconds=20.0),
        journal=QueueJournal(root / "scene" / "model_queue", artifact_root=root / "scene", zone=CST),
        clock=clock,
    )
    values.update(options)
    return ModelQueue(**values)  # type: ignore[arg-type]


def disk(root: Path) -> dict[str, bytes]:
    found = {}
    for path in sorted((root / "scene").rglob("*")):
        relative = path.relative_to(root / "scene").as_posix()
        if not path.is_file() or relative.startswith(("model_queue/", "generation/", "lifecycle/")):
            continue
        if "retry" in relative:
            continue
        found[relative] = path.read_bytes()
    return found


def done(report) -> list[tuple[str, str]]:  # type: ignore[no-untyped-def]
    return [(item.category, item.outcome) for item in report.done]


def chat_breaker(clock: list, threshold: int = 1, cap: float = 3_600.0) -> CircuitBreaker:  # type: ignore[type-arg]

    return CircuitBreaker(
        CallFailureConfig(
            breaker_failure_threshold=threshold, breaker_reset_base_seconds=60.0, breaker_reset_max_seconds=cap
        ),
        monotonic=lambda: (clock[0] - NOW).total_seconds(),
    )


def generation_on(root: Path, site, scene, **options) -> Generation:  # type: ignore[no-untyped-def]

    return assembled_with(root, site, scene, **options)


def test_a1_5_a_generation_writes_the_mark_while_the_queue_has_done_nothing(tmp_path) -> None:
    site, scene = fresh(tmp_path)
    queue = queue_on(tmp_path, scene, site)
    run = generation_on(tmp_path, site, scene, queue_owed=queue.state.owed_now)
    result = generate(run)
    assert result.complete and result.failed is None
    assert run.marks.finished(TODAY) is True
    assert [item.step for item in result.steps] == list(STEPS) and "probe" not in STEPS and "vocabulary" not in STEPS


def test_neither_the_generation_nor_the_queue_probes_the_model(tmp_path) -> None:
    assert "probe" not in inspect.signature(Generation.__init__).parameters
    assert "probe" not in inspect.signature(ModelQueue.__init__).parameters
    site, scene = fresh(tmp_path)
    queue = queue_on(tmp_path, scene, site)
    run = generation_on(tmp_path, site, scene, queue_owed=queue.state.owed_now)
    assert generate(run).complete
    assert asyncio.run(queue.drain()).clear


class CountingChains:
    def __init__(self, outcome: Attempt = Attempt.RESTORED, good: bool = True) -> None:
        self.outcome = outcome
        self.good = good
        self.attempted: list[str] = []
        self.abandoned: list[str] = []

    async def attempt(self, item: RetryItem) -> Attempt:
        self.attempted.append(item.item_id)
        return self.outcome

    def recovered(self, item: RetryItem) -> bool:
        return self.good

    def abandon(self, item: RetryItem) -> None:
        self.abandoned.append(item.item_id)


def chain_item(name: str, day: date, cause: RetryCause = RetryCause.UNAVAILABLE) -> RetryItem:
    return RetryItem(
        retry_id(RetryKind.CHAIN, name),
        RetryKind.CHAIN,
        cause,
        day,
        datetime(2026, 8, 18, 12, 0, tzinfo=UTC),
        {"records": [{"name": name}]},
    )


def retry_stage(root: Path, chains: CountingChains, reductions: list[str] | None = None) -> RetryStage:
    backlog = RetryBacklogStore(root / "backlog", max_items=10)

    async def reduce() -> Reduction:
        if reductions is not None:
            reductions.append("reduce")
        return Reduction.DONE

    return RetryStage([RetryBranch("session", backlog, {RetryKind.CHAIN: chains}, reduce)])  # type: ignore[dict-item]


def test_the_generations_retry_closing_never_tries_an_item(tmp_path) -> None:
    site, scene = fresh(tmp_path)
    chains = CountingChains()
    reductions: list[str] = []
    stage = retry_stage(tmp_path, chains, reductions)
    item = chain_item("昨天没补回的链", TODAY - timedelta(days=1))
    stage.branches[0].backlog.put(item)
    run = generation_on(tmp_path, site, scene, retry=stage)
    result = generate(run)
    assert result.complete
    assert chains.attempted == [] and reductions == []
    assert chains.abandoned == [item.item_id] and stage.branches[0].backlog.count() == 0
    step = result.step(RETRY_STEP)
    assert step is not None and step.outcome == STEP_DONE
    assert step.report["retry"]["unavailable"] == 1  # type: ignore[index]


def test_a1_6_a_queue_killed_in_the_middle_of_an_item_is_resumed_from_disk(tmp_path) -> None:
    site, scene = synced(tmp_path / "straight")
    assert asyncio.run(queue_on(tmp_path / "straight", scene, site).drain()).clear
    expected = disk(tmp_path / "straight")
    root = tmp_path / "killed"
    site, scene = synced(root)
    queue = queue_on(root, scene, site)

    def cut_version(version):  # type: ignore[no-untyped-def]
        raise asyncio.CancelledError

    scene.concepts.write_synced_version = cut_version  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(queue.drain())
    assert disk(root) != expected
    reopened = scene_step(root, site, catalog=scene.syncing.catalog)
    report = asyncio.run(queue_on(root, reopened, site).drain())
    assert report.clear and (SYNC, DONE) in done(report)
    assert disk(root) == expected


def test_a1_10_todays_retryable_item_is_tried_the_same_day_kept_while_the_model_is_down_and_dropped_at_sealing(
    tmp_path,
) -> None:
    site, scene = fresh(tmp_path / "recovered")
    chains = CountingChains()
    stage = retry_stage(tmp_path / "recovered", chains)
    backlog = stage.branches[0].backlog
    item = chain_item("今天出错的链", TODAY)
    backlog.put(item)
    queue = queue_on(
        tmp_path / "recovered", scene, site, retry=stage, sealed=lambda: None
    )
    report = asyncio.run(queue.drain())
    assert done(report) == [(RETRY, DONE)] and chains.attempted == [item.item_id]
    assert backlog.count() == 0 and backlog.through() is None

    site, scene = fresh(tmp_path / "down")
    chains = CountingChains(outcome=Attempt.UNAVAILABLE)
    stage = retry_stage(tmp_path / "down", chains)
    backlog = stage.branches[0].backlog
    backlog.put(item)
    clock = [NOW]
    queue = queue_on(tmp_path / "down", scene, site, retry=stage, clock=lambda: clock[0], sealed=lambda: None)
    report = asyncio.run(queue.drain())
    assert done(report) == [(RETRY, UNREACHABLE)] and not queue.state.down()
    assert done(asyncio.run(queue.drain())) == [(RETRY, UNREACHABLE)]
    assert backlog.count() == 1 and report.owed[RETRY] == 1 and chains.abandoned == []
    tried = len(chains.attempted)
    assert tried == 2

    clock[0] = NOW + timedelta(days=1)
    run = generation_on(
        tmp_path / "down",
        site,
        scene,
        retry=stage,
        clock=lambda: clock[0],
        closed_days=sealed_through(TODAY),
    )
    result = generate(run)
    assert result.complete and result.day == TODAY + timedelta(days=1)
    assert backlog.count() == 0 and chains.abandoned == [item.item_id] and len(chains.attempted) == tried
    step = result.step(RETRY_STEP)
    assert step is not None and step.report["retry"]["unavailable"] == 1  # type: ignore[index]
    clock[0] = NOW + timedelta(days=1, hours=2)
    assert asyncio.run(queue.drain()).owed[RETRY] == 0


def test_a1_11_health_degrades_on_a_backlog_with_counts_and_the_oldest_wait_and_clears_by_itself(tmp_path) -> None:
    clock = [NOW]
    site, scene = synced(tmp_path)
    queue = queue_on(
        tmp_path,
        scene,
        site,
        clock=lambda: clock[0],
        settings=QueueSettings(warning_items=1, warning_wait_seconds=3_600.0),
    )
    worker = ModelQueueWorker((queue,), shutdown_timeout_seconds=1.0)
    assert health_module._model_queue_checks(worker.queues[0]) == []

    real = scene.syncing.run

    async def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    scene.syncing.run = broken  # type: ignore[method-assign]
    report = asyncio.run(queue.drain())
    assert report.owed[SYNC] == 1
    checks = {check.name: check for check in health_module._model_queue_checks(worker.queues[0])}
    backlog = checks["model_queue_backlog"]
    assert backlog.status.value == "degraded" and backlog.critical is False
    assert "sync=1" in backlog.detail and "oldest waited" in backlog.detail and "owed 1" in backlog.detail

    scene.syncing.run = real  # type: ignore[method-assign]
    clock[0] = NOW + timedelta(hours=2)
    assert asyncio.run(queue.drain()).clear
    assert health_module._model_queue_checks(worker.queues[0]) == []


QUEUE_FIELDS = (
    "model_queue_poll_seconds",
    "model_queue_shutdown_timeout_seconds",
    "model_queue_backlog_warning_items",
    "model_queue_backlog_warning_seconds",
)


def test_a1_12_the_queue_settings_are_in_the_example_yaml_with_their_defaults_and_bad_ones_are_refused() -> None:
    example = (Path(__file__).resolve().parents[3] / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8")
    listed = {}
    for line in example.splitlines():
        text = line.strip().removeprefix("#").strip()
        name, _colon, rest = text.partition(":")
        if name in QUEUE_FIELDS:
            listed[name] = float(rest.split("#")[0].strip())
    defaults = SceneConfig()
    assert set(listed) == set(QUEUE_FIELDS)
    assert listed == {name: float(getattr(defaults, name)) for name in QUEUE_FIELDS}

    accepted = SceneConfig.from_mapping(
        {"enabled": True, "model_queue_poll_seconds": 5, "model_queue_backlog_warning_items": 7}
    )
    assert accepted.model_queue_poll_seconds == 5 and accepted.model_queue_backlog_warning_items == 7
    for name, bad in (
        ("model_queue_poll_seconds", 0),
        ("model_queue_poll_seconds", True),
        ("model_queue_poll_seconds", "60"),
        ("model_queue_poll_seconds", 86_401),
        ("model_queue_shutdown_timeout_seconds", 0),
        ("model_queue_shutdown_timeout_seconds", 3_601),
        ("model_queue_backlog_warning_items", 0),
        ("model_queue_backlog_warning_items", 2.5),
        ("model_queue_backlog_warning_items", "50"),
        ("model_queue_backlog_warning_seconds", 59),
        ("model_queue_backlog_warning_seconds", None),
    ):
        with pytest.raises(ConfigError):
            SceneConfig.from_mapping({name: bad})
    for unknown in (
        "model_queue_poll",
        "model_queue_backoff_seconds",
        "model_queue_enabled",
        "model_queue_backoff_base_seconds",
        "model_queue_backoff_max_seconds",
        "model_queue_unreachable_after_failures",
    ):
        with pytest.raises(ConfigError):
            SceneConfig.from_mapping({unknown: 60})


def test_a_corrupt_retry_item_neither_stalls_the_queue_nor_vanishes_uncounted(tmp_path) -> None:
    site, scene = fresh(tmp_path / "mixed")
    chains = CountingChains()
    stage = retry_stage(tmp_path / "mixed", chains)
    backlog = stage.branches[0].backlog
    good, bad = chain_item("好的链", TODAY), chain_item("坏的链", TODAY)
    backlog.put(good)
    backlog.put(bad)
    backlog._path(bad.item_id).write_bytes(b"{not json")
    report = asyncio.run(queue_on(tmp_path / "mixed", scene, site, retry=stage, sealed=lambda: None).drain())
    assert done(report) == [(RETRY, DONE)] and chains.attempted == [good.item_id] and backlog.count() == 0
    closed = stage.close(through=TODAY)
    assert (closed.recovered, closed.deterministic) == (1, 1)

    site, scene = fresh(tmp_path / "alone")
    chains = CountingChains()
    stage = retry_stage(tmp_path / "alone", chains)
    backlog = stage.branches[0].backlog
    backlog.put(bad)
    backlog._path(bad.item_id).write_bytes(b"{not json")
    queue = queue_on(tmp_path / "alone", scene, site, retry=stage)
    report = asyncio.run(queue.drain())
    assert report.clear and RETRY not in [category for category, _outcome in done(report)]
    assert chains.attempted == []
    closed = stage.close(through=TODAY)
    assert closed.deterministic == 1 and backlog.count() == 0


def test_an_item_cancelled_halfway_is_picked_up_again_by_the_same_queue(tmp_path) -> None:
    site, scene = synced(tmp_path / "straight")
    assert asyncio.run(queue_on(tmp_path / "straight", scene, site).drain()).clear
    expected = disk(tmp_path / "straight")
    root = tmp_path / "cancelled"
    site, scene = synced(root)
    queue = queue_on(root, scene, site)
    real = scene.concepts.write_synced_version
    armed = [True]

    def cut(version):  # type: ignore[no-untyped-def]
        if armed[0]:
            armed[0] = False
            raise asyncio.CancelledError
        real(version)

    scene.concepts.write_synced_version = cut  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(queue.drain())
    report = asyncio.run(queue.drain())
    assert not report.held_elsewhere and report.clear
    assert all(outcome == DONE for _category, outcome in done(report)) and (SYNC, DONE) in done(report)
    assert disk(root) == expected


def test_g4_what_is_owed_keeps_its_age_and_its_generations_across_midnight(tmp_path) -> None:
    site, scene = synced(tmp_path)
    marks = GenerationMarks(tmp_path / "scene" / "generation", artifact_root=tmp_path / "scene")
    marks.write(GenerationMark(day=TODAY, finished_at=NOW - timedelta(minutes=5)))
    clock: list[datetime] = [NOW]
    sealed: list[date | None] = [TODAY]
    queue = queue_on(
        tmp_path,
        scene,
        site,
        clock=lambda: clock[0],
        sealed=lambda: sealed[0],
        marks=marks,
        settings=QueueSettings(warning_items=1, warning_wait_seconds=3_600.0),
    )
    real = scene.syncing.run

    async def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    scene.syncing.run = broken  # type: ignore[method-assign]

    def problems() -> dict[str, str]:
        asyncio.run(queue.drain())
        return dict(health_module.queue_problems(queue.state, queue.settings, clock[0]))

    found = problems()
    assert "model_queue_backlog" in found and "model_queue_crossed" not in found and queue.state.since[SYNC] == NOW

    clock[0], sealed[0] = NOW + timedelta(hours=21, minutes=10), None
    found = problems()
    assert queue.state.owed_now()[SYNC] == 1 and queue.state.since[SYNC] == NOW
    assert "sync=1" in found["model_queue_backlog"]

    clock[0], sealed[0] = NOW + timedelta(hours=22), TODAY + timedelta(days=1)
    assert queue.state.since[SYNC] == NOW and "model_queue_backlog" in problems()
    marks.write(GenerationMark(day=TODAY + timedelta(days=1), finished_at=NOW + timedelta(hours=22, minutes=5)))
    clock[0] = NOW + timedelta(hours=34)
    assert problems()["model_queue_crossed"].endswith("sync×1")

    marks.write(GenerationMark(day=TODAY + timedelta(days=2), finished_at=NOW + timedelta(hours=46, minutes=5)))
    clock[0], sealed[0] = NOW + timedelta(hours=47), TODAY + timedelta(days=2)
    found = problems()
    assert found["model_queue_crossed"].endswith("sync×2") and queue.state.since[SYNC] == NOW
    assert "oldest waited 169200s" in found["model_queue_backlog"]

    scene.syncing.run = real  # type: ignore[method-assign]
    clock[0] = NOW + timedelta(hours=50)
    assert problems() == {} and SYNC not in queue.state.since and not queue.state.crossed


def test_g5_a_category_whose_backlog_cannot_be_read_does_not_stop_the_ones_after_it(tmp_path) -> None:
    site, scene = synced(tmp_path)
    broken = [True]
    queue = queue_on(tmp_path, scene, site, retry=UnreadableStage(tmp_path, broken))
    worker = ModelQueueWorker((queue,), shutdown_timeout_seconds=1.0)
    with pytest.raises(ValueError, match="retry backlog is corrupt"):
        asyncio.run(queue.drain())
    assert scene.concepts.synced_version() == scene.syncing.catalog.current().version
    assert queue.state.errors == {RETRY: "ValueError"}
    checks = {check.name: check for check in health_module._model_queue_checks(worker.queues[0])}
    assert "retry: ValueError" in checks["model_queue_scan"].detail
    assert checks["model_queue_scan"].status.value == "degraded" and checks["model_queue_scan"].critical is False

    broken[0] = False
    assert asyncio.run(queue.drain()).clear and queue.state.errors == {}
    assert health_module._model_queue_checks(worker.queues[0]) == []


class UnreadableStage(RetryStage):
    def __init__(self, root: Path, broken: list[bool]) -> None:
        super().__init__(retry_stage(root, CountingChains()).branches)
        self.broken = broken

    def due(self, *, through: date) -> tuple[RetryItem, ...]:
        if self.broken[0]:
            raise ValueError("retry backlog is corrupt")
        return super().due(through=through)


class SlowReduce:
    def __init__(self, first: str, landed: list[bool]) -> None:
        self.first = first
        self.runs = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.landed = landed

    async def __call__(self) -> Reduction:
        self.runs += 1
        if self.runs == 1 and self.first == "busy":
            return Reduction.BUSY
        if self.runs == 1:
            self.entered.set()
            await self.release.wait()
        self.landed.append(True)
        return Reduction.DONE


@pytest.mark.parametrize("first", ["in-flight", "busy"])
def test_g6_a_written_back_item_still_waiting_for_its_reduction_is_left_alone(tmp_path, first: str) -> None:
    yesterday = TODAY - timedelta(days=1)
    site, scene = fresh(tmp_path)
    chains = CountingChains()
    landed: list[bool] = []
    reduce = SlowReduce(first, landed)
    backlog = RetryBacklogStore(tmp_path / "backlog", max_items=10)
    stage = RetryStage([RetryBranch("session", backlog, {RetryKind.CHAIN: chains}, reduce)])  # type: ignore[dict-item]
    asyncio.run(queue_on(tmp_path, scene, site, sealed=lambda: None).drain())
    item = chain_item("昨天写回了的链", yesterday)
    backlog.put(item)
    clock = [NOW]
    queue = queue_on(tmp_path, scene, site, retry=stage, clock=lambda: clock[0], sealed=lambda: None)

    def generation() -> Generation:
        run = generation_on(
            tmp_path,
            site,
            scene,
            retry=stage,
            clock=lambda: clock[0],
            closed_days=sealed_through(clock[0].date() - timedelta(days=1)),
        )
        return run

    async def first_day():  # type: ignore[no-untyped-def]
        draining = asyncio.create_task(queue.drain())
        if first == "in-flight":
            await reduce.entered.wait()
        else:
            await draining
        result = await generation().run(TODAY)
        snapshot = (list(chains.abandoned), backlog.count(), backlog.through(), list(landed))
        late = chain_item("昨天另一条没试成的链", yesterday)
        backlog.put(late)
        reduce.release.set()
        await draining
        await queue.drain()
        return result, snapshot, late

    result, snapshot, late = asyncio.run(first_day())
    abandoned, count, through, landed_then = snapshot
    assert result.complete and result.held is None and generation().marks.finished(TODAY) is True
    assert abandoned == [] and count == 1 and through is None
    assert landed_then == []
    retry_step = result.step(RETRY_STEP)
    assert retry_step is not None and retry_step.outcome == STEP_DONE and retry_step.reason is None
    assert landed
    assert chains.attempted.count(item.item_id) == 1
    assert late.item_id in chains.attempted and backlog.count() == 0 and chains.abandoned == []

    clock[0] = NOW + timedelta(days=1)
    following = generate(generation())
    assert following.complete
    assert backlog.through() == TODAY
    assert following.step(RETRY_STEP).report["retry"]["recovered"] == 2  # type: ignore[index, union-attr]


def test_g7_items_left_by_a_kill_are_tried_again_after_a_restart_not_dropped_as_leftovers(tmp_path) -> None:
    site, scene = fresh(tmp_path)
    backlog_root = tmp_path

    class Killed(CountingChains):
        async def attempt(self, item: RetryItem) -> Attempt:
            self.attempted.append(item.item_id)
            raise asyncio.CancelledError

    item = chain_item("试到一半被杀的链", TODAY)
    stage = retry_stage(backlog_root, Killed())
    stage.branches[0].backlog.put(item)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(queue_on(tmp_path, scene, site, retry=stage, sealed=lambda: None).drain())
    assert stage.branches[0].backlog.count() == 1

    chains = CountingChains()
    restarted = retry_stage(backlog_root, chains)
    report = asyncio.run(queue_on(tmp_path, scene, site, retry=restarted, sealed=lambda: None).drain())
    assert done(report) == [(RETRY, DONE)] and chains.attempted == [item.item_id] and chains.abandoned == []
    closed = restarted.close(through=TODAY)
    assert (closed.recovered, closed.leftover, closed.unavailable) == (1, 0, 0)


def test_h2_a_round_cut_short_by_the_backoff_still_records_what_every_category_owes(tmp_path) -> None:
    site, scene = synced(tmp_path)
    breaker = chat_breaker([NOW])
    chains = BreakingChains(breaker, ModelTransportError("connection refused"))
    stage = retry_stage(tmp_path, chains)
    stage.branches[0].backlog.put(chain_item("模型调不通的链", TODAY))
    queue = queue_on(tmp_path, scene, site, retry=stage, state=ModelQueueState(breaker))
    report = asyncio.run(queue.drain())
    assert done(report) == [(RETRY, UNREACHABLE)] and queue.state.down()
    assert report.owed[SYNC] == 1


class BreakingChains(CountingChains):
    def __init__(self, breaker: CircuitBreaker, failure: ModelTransportError) -> None:
        super().__init__(Attempt.UNAVAILABLE)
        self.breaker = breaker
        self.failure = failure

    async def attempt(self, item: RetryItem) -> Attempt:
        self.breaker.record_failure(self.failure)
        return await super().attempt(item)


class PerItemChains(CountingChains):
    def __init__(self, outcomes: dict[str, Attempt]) -> None:
        super().__init__()
        self.outcomes = outcomes

    async def attempt(self, item: RetryItem) -> Attempt:
        self.attempted.append(item.item_id)
        return self.outcomes[item.payload["records"][0]["name"]]


def test_h3_a_retry_item_stuck_on_timeouts_is_kept_and_does_not_stop_the_others_or_the_later_categories(
    tmp_path,
) -> None:
    site, scene = synced(tmp_path / "timeout")
    chains = PerItemChains({"一直超时的链": Attempt.UNAVAILABLE, "好的链": Attempt.RESTORED})
    stage = retry_stage(tmp_path / "timeout", chains)
    backlog = stage.branches[0].backlog
    stuck, good = chain_item("一直超时的链", TODAY), chain_item("好的链", TODAY)
    backlog.put(stuck)
    backlog.put(good)
    clock = [NOW]
    queue = queue_on(tmp_path / "timeout", scene, site, retry=stage, clock=lambda: clock[0])
    report = asyncio.run(queue.drain())
    assert not queue.state.down() and report.backing_off_until is None
    assert (RETRY, UNREACHABLE) in done(report) and (SYNC, DONE) in done(report)
    assert good.item_id in chains.attempted and not backlog._path(good.item_id).exists()
    names = [path.name for path in backlog.directory.iterdir() if path.name.startswith(stuck.item_id)]
    assert names and backlog.count() == 1 and chains.abandoned == []
    assert report.owed[RETRY] == 1 and queue.retries.size() == 0
    tried = chains.attempted.count(stuck.item_id)
    again = asyncio.run(queue.drain())
    assert chains.attempted.count(stuck.item_id) == tried + 1 and done(again) == [(RETRY, UNREACHABLE)]
    clock[0] = NOW + timedelta(hours=2)
    chains.outcomes["一直超时的链"] = Attempt.RESTORED
    final = asyncio.run(queue.drain())
    assert done(final) == [(RETRY, DONE)] and backlog.count() == 0 and final.clear
    assert stage.close(through=TODAY).recovered == 2


def test_a_classification_timeout_swallowed_by_the_reduction_does_not_back_the_whole_queue_off(tmp_path) -> None:
    from types import SimpleNamespace

    from habitus.behavior.kinds.ids import Lane
    from habitus.behavior.reduction import BehaviorReductionReport
    from habitus.runtime.behavior import _reduce

    reductions: list[str] = []

    async def run_once() -> BehaviorReductionReport:
        reductions.append("reduce")
        return BehaviorReductionReport(0, 0, 0, 0, (), unavailable=1)

    site, scene = synced(tmp_path)
    chains = CountingChains(good=False)
    backlog = RetryBacklogStore(tmp_path / "backlog", max_items=10)
    branch = SimpleNamespace(lane=Lane.SESSION, reduction_runner=SimpleNamespace(run_once=run_once))
    stage = RetryStage([RetryBranch("session", backlog, {RetryKind.CHAIN: chains}, _reduce(branch))])  # type: ignore[arg-type,dict-item]
    item = chain_item("归类时超时的链", TODAY)
    backlog.put(item)
    clock = [NOW]
    queue = queue_on(tmp_path, scene, site, retry=stage, clock=lambda: clock[0])
    first = asyncio.run(queue.drain())
    assert (RETRY, UNREACHABLE) in done(first) and not queue.state.down() and first.backing_off_until is None
    assert (SYNC, DONE) in done(first)
    for minutes in range(10, 141, 10):
        clock[0] = NOW + timedelta(minutes=minutes)
        report = asyncio.run(queue.drain())
        assert not queue.state.down() and report.backing_off_until is None, minutes
        assert report.owed[RETRY] == 1 and report.owed[SYNC] == 0, minutes
    assert backlog.count() == 1 and chains.abandoned == [] and queue.retries.size() == 0
    assert len(reductions) >= 15

