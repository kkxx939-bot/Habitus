from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from habitus.behavior.fusion.config import FUSION_CONTEXT_LOOKBACK_SECONDS
from habitus.behavior.fusion.lanes.physical import PhysicalDeliveryError, PhysicalLane, UnitDisposition
from habitus.behavior.fusion.lanes.session import SessionLane
from habitus.behavior.model import BehaviorKind
from habitus.infrastructure.store.contracts import PathLock
from habitus.model_client import ModelResponse, ProviderCapabilities, ProviderFactory
from habitus.runtime import build_runtime
from habitus.runtime.runtime import RuntimeStateError
from tests.integration.test_runtime_assembly import (
    REPOSITORY_ROOT,
    prepare_chat_request,
    runtime_config,
    runtime_dependencies,
)
from tests.lock_store import ProcessLocalLockStore

SUBJECT = "家庭成员A"
CST = timezone(timedelta(hours=8))


def behavior_enabled_config(tmp_path: Path, **behavior: object):
    raw = yaml.safe_load((REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8"))
    raw["storage"]["root"] = str(tmp_path / "data")
    raw["observability"]["tracing"]["enabled"] = False
    raw["models"]["chat"]["route"].update(provider="fake", adapter="fake_chat", credential_ref="")
    raw["behavior"] = {"primary_subject": SUBJECT, **behavior}
    from habitus.config import HabitusConfig

    return HabitusConfig.from_mapping(raw)


class ScriptedChatProvider:
    capabilities = ProviderCapabilities()
    is_remote = False
    prepare = staticmethod(prepare_chat_request)

    def __init__(self, provider_name: str, model: str, bodies: list[dict]) -> None:
        self.provider_name = provider_name
        self.model = model
        self.bodies = bodies
        self.calls = 0

    async def complete_async(self, request) -> ModelResponse:
        body = self.bodies[min(self.calls, len(self.bodies) - 1)]
        self.calls += 1
        return ModelResponse(
            content=json.dumps(body, ensure_ascii=False),
            model=self.model,
            provider=self.provider_name,
            finish_reason="stop",
        )

    def complete(self, request) -> ModelResponse:
        raise NotImplementedError

    def stream(self, request):
        raise NotImplementedError

    def stream_async(self, request):
        raise NotImplementedError

    def health_check(self):
        return {}

    async def aclose(self) -> None:
        return None


def scripted_dependencies(bodies: list[dict]):
    providers = ProviderFactory()
    providers.register_adapter(
        "chat",
        "fake_chat",
        lambda context: ScriptedChatProvider(context.route.provider, context.route.model, bodies),
    )
    return providers


def physical_delivery() -> dict:
    base = (datetime.now(tz=CST) - timedelta(hours=3)).replace(microsecond=0)

    def at(seconds: int) -> str:
        return (base + timedelta(seconds=seconds)).isoformat()

    return {
        "source": "physical/s12",
        "device": "watch-01",
        "delivery_id": "delivery-e2e",
        "sent_at": at(1_900),
        "segments": [{"id": "seg-1", "behavior": "洗手", "started_at": at(60), "ended_at": at(98)}],
        "coverage": [
            {"started_at": at(0), "ended_at": at(600), "state": "observing"},
            {"started_at": at(600), "ended_at": at(1_800), "state": "charging"},
        ],
    }


PICK_BODY = {"pick": "missing", "new": None}


def test_behavior_stays_dark_until_a_subject_is_configured(tmp_path: Path) -> None:
    providers = runtime_dependencies()
    runtime = build_runtime(
        runtime_config(tmp_path),
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )
    assert runtime.components.behavior is None
    runtime.initialize()
    with pytest.raises(RuntimeStateError, match="behavior pipeline is not configured"):
        asyncio.run(runtime.deliver_physical(physical_delivery()))


def test_each_lane_gets_its_own_whole_pipeline_and_they_share_only_the_chat_client(tmp_path: Path) -> None:
    providers = runtime_dependencies()
    runtime = build_runtime(
        behavior_enabled_config(tmp_path),
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )
    branches = runtime.components.behavior
    assert branches is not None
    from habitus.behavior.reduction import DEFAULT_SWEEP_LOCK_TTL_SECONDS

    root = runtime.config.behavior_root
    tree_root = runtime.config.tree_root.resolve()
    assert [(branch.lane.value, branch.tree.root, branch.tree.lane) for branch in branches] == [
        ("session", tree_root, "session"),
        ("physical", tree_root, "physical"),
    ]
    assert isinstance(branches.session.fusion, SessionLane)
    assert isinstance(branches.physical.fusion, PhysicalLane)
    assert [branch.reduction_runner.dirty_days for branch in branches] == [None, None]
    (housekeeping,) = [
        item
        for item in runtime.components.workflow.lifecycle_worker._participants
        if item.name == "lifecycle-housekeeping"
    ]
    assert housekeeping.backlogs == ()
    assert [branch.retry_backlog for branch in branches] == [None, None]
    assert sorted(item.owner for item in housekeeping.retries) == ["conversation-source-recovery"]
    assert branches.session.fusion.describer.client is runtime.components.models.structured_chat
    assert (branches.session.reduction_runner.seal_on_arrival, branches.physical.reduction_runner.seal_on_arrival) == (
        True,
        False,
    )
    for behavior in branches:
        assert behavior.reduction_runner.context_lookback_seconds == FUSION_CONTEXT_LOOKBACK_SECONDS
        assert behavior.fusion.recorder.primary_subject == SUBJECT
        assert behavior.fusion.recorder.coverage is behavior.coverage
        assert behavior.kind_store.catalog_path == root / behavior.lane.value / "kinds.md"
        assert behavior.reduction_runner.kinds.lane is behavior.lane and behavior.picker.vocabulary.lane is behavior.lane
        assert behavior.picker.caller.client.client is runtime.components.models.structured_chat.client
        expected = None if behavior.lane.value == "session" else behavior.picker
        assert behavior.reduction_runner.kinds.picker is expected
        assert behavior.reduction_runner.sweep_lock_ttl_seconds == DEFAULT_SWEEP_LOCK_TTL_SECONDS
    for name in ("observations", "judgements", "receipts", "coverage", "tree", "kind_store", "reduction_runner"):
        assert getattr(branches.session, name) is not getattr(branches.physical, name)
    session_loop, physical_loop = runtime.components.behavior_loops
    assert session_loop.runner is branches.session.reduction_runner
    assert physical_loop.runner is branches.physical.reduction_runner
    from habitus.config.behavior import BehaviorConfig

    assert BehaviorConfig().context_lookback_seconds is None
    assert FUSION_CONTEXT_LOOKBACK_SECONDS == 3_600.0


def test_every_behaviour_override_reaches_the_component_that_uses_it(tmp_path: Path) -> None:
    providers = runtime_dependencies()
    runtime = build_runtime(
        behavior_enabled_config(
            tmp_path,
            physical_max_segments=7,
            session_max_step_chars=99,
            document_max_encoded_bytes=4096,
            write_lock_ttl_seconds=45,
        ),
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )
    branches = runtime.components.behavior
    assert branches is not None
    assert branches.physical.fusion.recorder.config.max_segments == 7
    assert branches.session.fusion.describer.config.max_step_chars == 99
    for branch in branches:
        runner = branch.reduction_runner
        assert branch.tree.document_config.max_encoded_bytes == 4096
        assert runner.write_config is not None and runner.write_config.lock_ttl_seconds == 45


def test_a_physical_delivery_reaches_the_tree_end_to_end_through_the_runtime(tmp_path: Path) -> None:
    providers = scripted_dependencies([PICK_BODY])
    runtime = build_runtime(
        behavior_enabled_config(tmp_path),
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )
    runtime.initialize()
    branches = runtime.components.behavior
    assert branches is not None
    behavior = branches.physical
    payload = physical_delivery()

    outcomes = asyncio.run(runtime.deliver_physical(payload))
    assert [item.disposition for item in outcomes] == [UnitDisposition.RECORDED, UnitDisposition.RECORDED]
    assert len(behavior.judgements.list()) == 2
    assert len(behavior.receipts.list()) == 2
    again = asyncio.run(runtime.deliver_physical({**payload, "delivery_id": "delivery-e2e-resend"}))
    assert {item.disposition for item in again} == {UnitDisposition.ALREADY_RECORDED}
    assert len(behavior.judgements.list()) == 2
    with pytest.raises(PhysicalDeliveryError, match="outside the contract"):
        asyncio.run(runtime.deliver_physical({**payload, "heart_rate": 92}))

    report = asyncio.run(behavior.reduction_runner.run_once())

    assert (report.published_occurrences, report.published_gaps) == (1, 1)
    addresses = behavior.tree.list_addresses(BehaviorKind.OCCURRENCE)
    assert [address.name for address in addresses] == ["洗手"]
    document = behavior.tree.read(addresses[0])
    assert document.fields["kind_token"] == "p-表外"
    (gap,) = behavior.tree.list_addresses(BehaviorKind.GAP)
    assert behavior.tree.read(gap).fields["gap_kind"] == "未观测"
    assert behavior.judgements.list() == ()
    assert behavior.observations.list() == ()
    late = asyncio.run(runtime.deliver_physical({**payload, "delivery_id": "delivery-e2e-late"}))
    assert {item.disposition for item in late} == {UnitDisposition.ALREADY_RECORDED}
    tree_root = runtime.config.tree_root
    assert [path.parts[-6:-4] for path in (tree_root / "occurrences").rglob("*.md")] == [("occurrences", "physical")]
    assert [path.parts[-6:-4] for path in (tree_root / "gaps").rglob("*.md")] == [("gaps", "physical")]
    assert not [path for path in tree_root.rglob(".*.md")]
    session = branches.session
    assert session.judgements.list() == () and session.receipts.list() == ()
    assert session.tree.list_addresses(BehaviorKind.OCCURRENCE) == ()
    assert session.tree.list_addresses(BehaviorKind.GAP) == ()
    assert asyncio.run(session.reduction_runner.run_once()).published_gaps == 0


def test_runtime_start_and_stop_manage_behavior_workers(tmp_path: Path) -> None:
    providers = scripted_dependencies([PICK_BODY])
    runtime = build_runtime(
        behavior_enabled_config(tmp_path),
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )

    async def scenario() -> None:
        await runtime.start()
        loops = runtime.components.behavior_loops
        assert len(loops) == 2 and all(loop.running for loop in loops)
        await runtime.stop()
        assert not any(loop.running for loop in loops)

    asyncio.run(scenario())


def test_a_behavior_branch_that_cannot_start_does_not_block_the_runtime_or_the_other_branch(tmp_path: Path) -> None:
    from habitus.runtime import RuntimeState

    providers = scripted_dependencies([PICK_BODY])
    runtime = build_runtime(
        behavior_enabled_config(tmp_path),
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )
    session_loop, physical_loop = runtime.components.behavior_loops

    async def broken() -> None:
        raise RuntimeError("physical branch cannot start")

    physical_loop.start = broken  # type: ignore[method-assign]

    async def scenario() -> None:
        await runtime.start()
        assert runtime.state is RuntimeState.RUNNING
        assert session_loop.running and not physical_loop.running
        await runtime.stop()

    asyncio.run(scenario())


def test_storage_layout_follows_each_stores_root_contract(tmp_path: Path) -> None:
    providers = scripted_dependencies([PICK_BODY])
    runtime = build_runtime(
        behavior_enabled_config(tmp_path),
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )
    runtime.initialize()
    assert runtime.components.behavior is not None
    asyncio.run(runtime.deliver_physical(physical_delivery()))

    root = runtime.config.behavior_root / "physical"
    assert (runtime.config.tree_root / "occurrences" / "session").is_dir()
    assert not (runtime.config.behavior_root / "session" / "tree").exists()
    assert not (runtime.config.behavior_root / "session" / "observations").exists()
    assert (root / "observations" / "envelopes").is_dir()
    assert (root / "fusion" / "judgements").is_dir()
    assert (root / "fusion" / "receipts").is_dir()
    assert (root / "fusion" / "coverage").is_dir()
    assert (root / "fusion" / "physical" / "segments").is_dir()
    assert not (root / "observations" / "observations").exists()
    assert not (root / "fusion" / "fusion").exists()


def test_close_stops_behavior_workers_like_stop_does(tmp_path: Path) -> None:
    providers = scripted_dependencies([PICK_BODY])
    runtime = build_runtime(
        behavior_enabled_config(tmp_path),
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )

    async def scenario() -> None:
        await runtime.start()
        loops = runtime.components.behavior_loops
        assert len(loops) == 2 and all(loop.running for loop in loops)
        await runtime.close()
        assert not any(loop.running for loop in loops)

    asyncio.run(scenario())


def test_component_group_rejects_foreign_instances(tmp_path: Path) -> None:
    from dataclasses import replace

    from habitus.behavior.fusion.store import BehaviorJudgementStore

    providers = scripted_dependencies([PICK_BODY])
    runtime = build_runtime(
        behavior_enabled_config(tmp_path),
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )
    branches = runtime.components.behavior
    assert branches is not None
    foreign = BehaviorJudgementStore(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="share one"):
        replace(branches.session, judgements=foreign)
    with pytest.raises(TypeError, match="physical lane's components"):
        replace(branches, physical=branches.session)


def test_reduction_worker_treats_lock_busy_as_a_skip_not_a_failure() -> None:
    from habitus.behavior.reduction import BehaviorReductionBusyError
    from habitus.runtime.behavior_loop import BehaviorLoop

    class _BusyRunner:
        def __init__(self) -> None:
            self.calls = 0

        async def run_once(self):
            self.calls += 1
            raise BehaviorReductionBusyError("lock busy")

    worker = BehaviorLoop(
        _BusyRunner(),  # type: ignore[arg-type]
        lane="session",
        gauge=None,
        generation=None,
        interval_seconds=1.0,
        shutdown_timeout_seconds=5.0,
    )

    async def scenario() -> None:
        await worker.start()
        await asyncio.sleep(0.05)
        await worker.stop()

    asyncio.run(scenario())
    assert worker.runner.calls >= 1  # type: ignore[attr-defined]
    assert worker.last_error is None


def test_the_behavior_participant_expires_physical_units_and_reports_words_in_use(tmp_path: Path) -> None:
    from datetime import UTC

    from habitus.behavior.fusion.lanes.physical.ledger import AcceptedSpan, SpanKind

    runtime = build_runtime(
        behavior_enabled_config(tmp_path),
        providers=runtime_dependencies(),
        path_lock=PathLock(ProcessLocalLockStore()),
    )
    branches = runtime.components.behavior
    assert branches is not None
    (participant,) = [
        item for item in runtime.components.workflow.lifecycle_worker._participants if item.name == "behavior"
    ]
    now = datetime.now(UTC)
    ledger = branches.physical.physical_ledger
    assert ledger is not None
    stale = now - timedelta(days=runtime.config.lifecycle.physical_max_backfill_days + 5)
    ledger.accept("watch-1", "u-1", "digest", AcceptedSpan(SpanKind.SEGMENT, stale, stale + timedelta(minutes=5)))

    class _Context:
        def __init__(self) -> None:
            self.now = now

        def assert_owned(self) -> None:
            return None

    report = participant._maintain_blocking(_Context())

    assert ledger.accepted("watch-1", "u-1", stale) is None
    readings = {reading.name: (reading.count, reading.limit) for reading in report.readings}
    assert readings == {"session_kinds_active": (0, 100), "physical_kinds_active": (0, 100)}
    assert report.released >= 1


def test_the_reduction_worker_skips_a_tick_when_a_real_runner_finds_the_sweep_lock_held(tmp_path: Path) -> None:
    from habitus.foundation.observability import ObservationEvent
    from habitus.runtime.behavior_loop import BehaviorLoop
    from tests.unit.behavior.test_reduction_runner import Harness

    class _Events:
        def __init__(self) -> None:
            self.events: list[ObservationEvent] = []

        def record(self, event: ObservationEvent) -> None:
            self.events.append(event)

    harness = Harness(tmp_path)
    events = _Events()
    worker = BehaviorLoop(
        harness.runner,
        lane="session",
        gauge=None,
        generation=None,
        interval_seconds=60.0,
        shutdown_timeout_seconds=5.0,
        observer=events,
    )

    async def scenario() -> None:
        with PathLock(harness.runner.lock_store).acquire(harness.runner._sweep_lock_key, ttl_seconds=30):
            await worker.start()
            await asyncio.sleep(0.2)
            await worker.stop()

    asyncio.run(scenario())
    sweeps = [event for event in events.events if event.operation == "reduction_sweep"]
    assert sweeps and all(event.attributes.get("skipped") == "lock_busy" for event in sweeps)
    assert worker.last_error is None

