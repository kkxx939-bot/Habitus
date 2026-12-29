from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta

import pytest

from habitus.behavior.fusion.receipt import build_fusion_receipt
from habitus.behavior.fusion.receipt_store import BehaviorFusionReceiptStore
from habitus.behavior.fusion.store import BehaviorJudgementStore
from habitus.behavior.model import BehaviorKind
from habitus.behavior.observation import (
    BehaviorObservationBatch,
    BehaviorObservationEnvelope,
    BehaviorObservationStore,
)
from habitus.behavior.reduction import BehaviorReductionLedger, BehaviorReductionRunner  # noqa: F401
from habitus.behavior.reduction.failed import FailedChains
from habitus.behavior.retry import RetryBacklogStore, RetryKind
from habitus.behavior.tree import BehaviorTree
from habitus.behavior.tree.dirty_days import DirtyDayLog
from habitus.behavior.uri import BehaviorURI
from habitus.foundation.integrity import canonical_digest
from habitus.infrastructure.store.contracts import PathLock
from tests.lock_store import ProcessLocalLockStore
from tests.unit.behavior.kinds_fixtures import NameMatchingProvider, kind_components
from tests.unit.behavior.reduction_fixtures import (
    OBSERVATION_CONFIG,
    OBSERVER,
    SUBJECT,
    at,
    judgement_record,
    observation,
    record_id,
)

OBS_A = observation(18, "人走到水池边打开水龙头")
OBS_B = observation(40, "人打肥皂搓手")
OBS_C = observation(62, "人冲水擦干")
OBS_BLUR = observation(120, "画面模糊")

FUSION_PROMPT_VERSION = "behavior_test_rule_v1"


class Harness:
    def __init__(
        self,
        tmp_path,
        known_kinds: tuple[str, ...] = ("洗手",),
        seal_on_arrival: bool = False,
    ) -> None:
        self.now = at(7200)
        self.observations = BehaviorObservationStore(tmp_path / "observations")
        self.judgements = BehaviorJudgementStore(tmp_path / "judgements")
        self.lock_store = ProcessLocalLockStore()
        self.receipts = BehaviorFusionReceiptStore(tmp_path / "receipts", lock_store=self.lock_store)
        self.tree = BehaviorTree(tmp_path / "tree", lane="session")
        self.provider = NameMatchingProvider()
        self.kinds = kind_components(names=known_kinds, provider=self.provider)
        self.ledger = BehaviorReductionLedger(tmp_path / "reduction")
        self.runner = BehaviorReductionRunner(
            judgements=self.judgements,
            observations=self.observations,
            receipts=self.receipts,
            tree=self.tree,
            lock_store=self.lock_store,
            kinds=self.kinds,
            ledger=self.ledger,
            failed_chains=FailedChains(
                self.judgements,
                ledger=self.ledger,
                clock=lambda: self.now,
                backlog=RetryBacklogStore(tmp_path, max_items=100),
            ),
            clock=lambda: self.now,
            dirty_days=DirtyDayLog(tmp_path / "reduction"),
            seal_on_arrival=seal_on_arrival,
        )

    def deliver(self, *observations_batch, seed: str = "delivery", fused: bool = True) -> str:
        envelope = BehaviorObservationEnvelope.create(
            observer_id=OBSERVER,
            protocol="habitus_behavior_observation_v1",
            batch=BehaviorObservationBatch(observer_id=OBSERVER, observations=tuple(observations_batch)),
            delivery_id=canonical_digest(seed),
            recorded_at=at(600),
            config=OBSERVATION_CONFIG,
        )
        self.observations.put(envelope)
        if fused:
            stored = self.receipts.put(
                build_fusion_receipt(
                    (),
                    tuple(observations_batch),
                    source_refs=(envelope.source_id,),
                    prompt_version=FUSION_PROMPT_VERSION,
                    validation_attempts=1,
                    primary_subject=SUBJECT,
                    judged_at=at(600),
                )
            )
            self.runner.coverage.record(stored)
        return envelope.source_id


def seed_wash(harness: Harness, source: str, *, kind_token: str | None = None) -> None:
    harness.judgements.put_payload(
        judgement_record(
            "wash",
            behavior="洗手",
            started_at=at(18),
            last_observed_at=at(62),
            evidence_ready_at=at(64),
            observation_ids=(OBS_A.observation_id, OBS_B.observation_id, OBS_C.observation_id),
            source_refs=(source,),
            goal="s-k0002",
            summary="在水池边洗手；冲水擦干结束",
            status="completed",
            status_basis="observed",
            basis=(
                ("打开水龙头打肥皂搓手", (OBS_A.observation_id, OBS_B.observation_id)),
                ("冲水擦干", (OBS_C.observation_id,)),
            ),
            kind_token=kind_token,
        )
    )


def test_full_pipeline_reduces_a_chain_and_a_gap_into_the_tree(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C, OBS_BLUR)
    seed_wash(harness, source)
    harness.judgements.put_payload(
        judgement_record(
            "blur",
            behavior=None,
            started_at=at(120),
            last_observed_at=at(120),
            evidence_ready_at=at(122),
            observation_ids=(OBS_BLUR.observation_id,),
            source_refs=(source,),
        )
    )

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 1
    assert report.published_gaps == 1
    occurrences = harness.tree.list_addresses(BehaviorKind.OCCURRENCE)
    assert {address.occurred_on for address in occurrences} <= harness.runner.dirty_days.after(0)[1]
    gaps = harness.tree.list_addresses(BehaviorKind.GAP)
    assert [address.name for address in occurrences] == ["洗手"]
    assert [address.name for address in gaps] == ["没读懂"]

    document = harness.tree.read(occurrences[0])
    assert document.fields["started_at"] == at(18).isoformat(timespec="microseconds")
    assert document.fields["started_at"].endswith("+08:00")
    assert document.fields["kind_token"] == "s-k0001"
    assert document.fields["status"] == "completed"
    assert document.fields["summary"] == "在水池边洗手；冲水擦干结束"
    assert document.fields["onset_available_at"] == at(64).isoformat(timespec="microseconds")
    ledger_by_uri = {entry.uri: entry for entry in harness.ledger.load()}
    assert document.fields["chain_digest"] == ledger_by_uri[str(BehaviorURI.from_address(occurrences[0], "session"))].chain_digest

    gap_document = harness.tree.read(gaps[0])
    assert gap_document.fields["started_at"] == gap_document.fields["ended_at"]

    consumed = harness.ledger.consumed_judgement_ids()
    assert {record_id("wash"), record_id("blur")} <= consumed


def test_a_round_reads_the_consumption_ledger_once_after_expiry(tmp_path, monkeypatch) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C, OBS_BLUR)
    seed_wash(harness, source)
    original = harness.ledger.load
    calls: list[str] = []

    def counted():  # type: ignore[no-untyped-def]
        calls.append("load")
        return original()

    monkeypatch.setattr(harness.ledger, "load", counted)
    report = asyncio.run(harness.runner.run_once())
    assert report.published_occurrences == 1
    assert len(calls) == 2


def test_the_reminded_flag_is_asked_from_the_injected_port_before_staging(tmp_path) -> None:
    harness = Harness(tmp_path)
    asked: list[tuple[str, datetime]] = []

    def lookup(kind_token: str, started_at: datetime) -> bool:
        asked.append((kind_token, started_at))
        return True

    harness.runner.attach_reminder_lookup(lookup)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    report = asyncio.run(harness.runner.run_once())
    assert report.published_occurrences == 1
    (address,) = harness.tree.list_addresses(BehaviorKind.OCCURRENCE)
    assert harness.tree.read(address).fields["reminded"] is True
    assert asked and asked[0] == ("s-k0001", at(18)) and all(item == asked[0] for item in asked)


def test_second_sweep_is_a_no_op(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    asyncio.run(harness.runner.run_once())

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences + report.published_gaps == 0
    assert report.replayed_documents == 0
    assert len(harness.tree.list_addresses(BehaviorKind.OCCURRENCE)) == 1


def test_chains_inside_the_window_stay_pending(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    harness.now = at(600)

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences + report.published_gaps == 0
    assert report.chains_pending == 1
    assert harness.tree.list_addresses(BehaviorKind.OCCURRENCE) == ()


@pytest.mark.parametrize(("seal_on_arrival", "published"), [(True, 1), (False, 0)])
def test_a_session_record_lands_as_soon_as_it_arrives_while_a_physical_one_waits_out_the_window(
    tmp_path, seal_on_arrival, published
) -> None:  # type: ignore[no-untyped-def]

    harness = Harness(tmp_path, seal_on_arrival=seal_on_arrival)
    seed_wash(harness, harness.deliver(OBS_A, OBS_B, OBS_C))
    harness.now = at(64 + 60)

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == published
    assert len(harness.tree.list_addresses(BehaviorKind.OCCURRENCE)) == published
    end_of_day = at(16_200)
    harness.now = end_of_day + timedelta(minutes=1)
    asyncio.run(harness.runner.run_once())
    assert harness.runner.closed_days() == ()
    harness.now = end_of_day + timedelta(seconds=3_600 + 60)
    asyncio.run(harness.runner.run_once())
    assert harness.runner.closed_days() == (date(2026, 8, 16),)


def test_an_unfused_observation_blocks_sealing_despite_the_wall_clock(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    backlog = observation(300, "人在客厅走动")
    harness.deliver(backlog, seed="backlog", fused=False)
    harness.now = at(7200)

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences + report.published_gaps == 0
    assert report.chains_pending == 1

    harness.runner.coverage.record(
        harness.receipts.put(
            build_fusion_receipt(
                (),
                (backlog,),
                source_refs=("f" * 64,),
                prompt_version=FUSION_PROMPT_VERSION,
                validation_attempts=1,
                primary_subject=SUBJECT,
                judged_at=at(700),
            )
        )
    )
    report = asyncio.run(harness.runner.run_once())
    assert report.published_occurrences == 1


def test_crash_after_stage_replays_byte_identically(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)

    original_publish = harness.runner._publish_checkpoint
    harness.runner._publish_checkpoint = lambda checkpoint, guard: (_ for _ in ()).throw(  # type: ignore[method-assign]
        RuntimeError("crash after stage")
    )
    with pytest.raises(RuntimeError, match="crash after stage"):
        asyncio.run(harness.runner.run_once())
    assert harness.tree.list_addresses(BehaviorKind.OCCURRENCE) == ()

    harness.runner._publish_checkpoint = original_publish  # type: ignore[method-assign]
    report = asyncio.run(harness.runner.run_once())

    assert report.replayed_documents == 1
    assert len(harness.tree.list_addresses(BehaviorKind.OCCURRENCE)) == 1
    document = harness.tree.read(harness.tree.list_addresses(BehaviorKind.OCCURRENCE)[0])
    assert document.fields["summary"] == "在水池边洗手；冲水擦干结束"


def test_same_address_collision_gets_a_deterministic_suffix(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B)
    for seed, obs in (("first", OBS_A), ("second", OBS_B)):
        harness.judgements.put_payload(
            judgement_record(
                seed,
                behavior="洗手",
                started_at=at(18),
                last_observed_at=at(40),
                evidence_ready_at=at(42 if seed == "first" else 44),
                observation_ids=(obs.observation_id,),
                source_refs=(source,),
                summary=f"{seed} 洗手",
            )
        )

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 2
    names = sorted(address.name for address in harness.tree.list_addresses(BehaviorKind.OCCURRENCE))
    assert names == ["洗手", "洗手-2"]
    suffixed = next(
        harness.tree.read(address)
        for address in harness.tree.list_addresses(BehaviorKind.OCCURRENCE)
        if address.name == "洗手-2"
    )
    assert suffixed.fields["original_name"] == "洗手"
    assert suffixed.fields["summary"] == "second 洗手"


def test_same_second_gaps_merge_and_cross_batch_collision_consumes_by_reference(
    tmp_path,
) -> None:
    harness = Harness(tmp_path, known_kinds=())
    blur_b = observation(120, "另一路模糊画面")
    source = harness.deliver(OBS_BLUR, blur_b)
    for seed, obs in (("blur", OBS_BLUR), ("blur-b", blur_b)):
        harness.judgements.put_payload(
            judgement_record(
                seed,
                behavior=None,
                started_at=at(120),
                last_observed_at=at(120 if seed == "blur" else 150),
                evidence_ready_at=at(152),
                observation_ids=(obs.observation_id,),
                source_refs=(source,),
            )
        )

    report = asyncio.run(harness.runner.run_once())

    assert report.published_gaps == 1
    gap = harness.tree.read(harness.tree.list_addresses(BehaviorKind.GAP)[0])
    assert gap.fields["ended_at"] == at(150).isoformat(timespec="microseconds")
    gap_entry = next(entry for entry in harness.ledger.load() if entry.kind == "gap")
    assert gap.fields["chain_digest"] == gap_entry.chain_digest
    assert set(gap_entry.judgement_ids) == {record_id("blur"), record_id("blur-b")}

    blur_c = observation(121, "第三路模糊画面")
    source_c = harness.deliver(blur_c, seed="delivery-c")
    harness.judgements.put_payload(
        judgement_record(
            "blur-c",
            behavior=None,
            started_at=at(120),
            last_observed_at=at(121),
            evidence_ready_at=at(600),
            observation_ids=(blur_c.observation_id,),
            source_refs=(source_c,),
        )
    )
    harness.now = at(10_000)
    second = asyncio.run(harness.runner.run_once())

    assert second.published_gaps == 0
    assert any("by reference" in note for note in second.dropped_edges)
    assert record_id("blur-c") in harness.ledger.consumed_judgement_ids()
    assert len(harness.tree.list_addresses(BehaviorKind.GAP)) == 1


def test_a_corrupt_record_is_quarantined_without_stalling_the_sweep(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    harness.judgements.put_payload(
        {"judgement_id": "f" * 64, "behavior": 123, "started_at": "not-a-time"}
        | {
            k: v
            for k, v in judgement_record(
                "corrupt-base",
                behavior="占位",
                started_at=at(1),
                last_observed_at=at(2),
                evidence_ready_at=at(3),
                observation_ids=(OBS_A.observation_id,),
                source_refs=(source,),
                summary="x",
            ).items()
            if k not in {"judgement_id", "behavior", "started_at"}
        }
    )

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 1
    assert any("quarantined" in note for note in report.dropped_edges)
    assert harness.judgements.read("f" * 64) is None
    assert harness.runner.failed_chains.backlog.count() == 0
    later = asyncio.run(harness.runner.run_once())
    assert not any("quarantined" in note for note in later.dropped_edges)


def test_a_chain_with_an_unaddressable_name_is_isolated_and_becomes_an_unreadable_gap(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    harness.judgements.put_payload(
        judgement_record(
            "bad-name",
            behavior=" 前导空格",
            started_at=at(300),
            last_observed_at=at(310),
            evidence_ready_at=at(312),
            observation_ids=(OBS_C.observation_id,),
            source_refs=(source,),
            summary="名字带前导空格",
        )
    )

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 1
    assert any("set aside" in note for note in report.dropped_edges)
    assert harness.judgements.read(record_id("bad-name")) is None
    (item,) = harness.runner.failed_chains.backlog.snapshot().items
    assert item.kind is RetryKind.CHAIN
    assert [record["judgement_id"] for record in item.payload["records"]] == [record_id("bad-name")]
    later = asyncio.run(harness.runner.run_once())
    assert later.published_gaps == 1
    assert not any("bad-name" in note or "set aside" in note for note in later.dropped_edges)

    harness.runner.failed_chains.backlog.discard(item.item_id for item in [item])
    for record in item.payload["records"]:
        harness.judgements.put_payload(record)
    retried = asyncio.run(harness.runner.run_once())
    assert any("failed again on retry" in note for note in retried.dropped_edges)
    assert retried.published_gaps == 0
    assert harness.judgements.read(record_id("bad-name")) is None
    assert harness.runner.failed_chains.backlog.count() == 0


def test_an_invalid_payload_is_dropped_before_the_checkpoint(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C, OBS_BLUR)
    seed_wash(harness, source)
    harness.judgements.put_payload(
        judgement_record(
            "backwards-gap",
            behavior=None,
            started_at=at(120),
            last_observed_at=at(90),
            evidence_ready_at=at(122),
            observation_ids=(OBS_BLUR.observation_id,),
            source_refs=(source,),
        )
    )

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 1
    assert report.published_gaps == 0
    assert any("fails validation before stage" in note for note in report.dropped_edges)
    assert harness.tree.list_addresses(BehaviorKind.GAP) == ()


def test_the_checkpoint_byte_bound_fails_before_stage(tmp_path, monkeypatch) -> None:
    import habitus.behavior.reduction.checkpoint as checkpoint_module

    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    monkeypatch.setattr(checkpoint_module, "_MAX_CHECKPOINT_BYTES", 64)
    with pytest.raises(Exception, match="byte bound"):
        asyncio.run(harness.runner.run_once())
    assert harness.tree.list_addresses(BehaviorKind.OCCURRENCE) == ()
    assert not (tmp_path / "reduction" / "staged.json").exists()

    monkeypatch.setattr(checkpoint_module, "_MAX_CHECKPOINT_BYTES", 67_108_864)
    report = asyncio.run(harness.runner.run_once())
    assert report.published_occurrences == 1


def test_concurrent_sweeps_are_serialised_by_the_root_lock(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    lock = PathLock(harness.runner.lock_store)
    with lock.acquire(harness.runner._sweep_lock_key, ttl_seconds=30):
        with pytest.raises(TimeoutError):
            asyncio.run(harness.runner.run_once())
    report = asyncio.run(harness.runner.run_once())
    assert report.published_occurrences == 1


def test_a_day_is_closed_only_after_its_chains_seal_and_its_local_day_ends(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 1
    assert harness.runner.closed_days() == ()

    harness.now = at(6 * 3600)
    asyncio.run(harness.runner.run_once())

    assert harness.runner.closed_days() == (date(2026, 8, 16),)
    closure = json.loads((tmp_path / "reduction" / "day_closure.json").read_text())
    assert closure["open"] == [] and list(closure["closed"]) == ["2026-08-16"]

    later = harness.deliver(OBS_A, OBS_B, OBS_C, seed="late")
    seed_wash(harness, later)
    asyncio.run(harness.runner.run_once())
    assert harness.runner.closed_days() == (date(2026, 8, 16),)


def test_run_once_works_with_the_production_sqlite_lock_store(tmp_path) -> None:
    from habitus.infrastructure.store.sqlite.lock_store import SQLiteLockStore

    lock_store = SQLiteLockStore(tmp_path / "locks.sqlite3")
    harness = Harness(tmp_path)
    kinds = harness.kinds
    harness.runner = BehaviorReductionRunner(
        judgements=harness.judgements,
        observations=harness.observations,
        receipts=harness.receipts,
        tree=harness.tree,
        lock_store=lock_store,
        kinds=kinds,
        ledger=harness.ledger,
        failed_chains=harness.runner.failed_chains,
        clock=lambda: harness.now,
    )
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 1
    assert len(harness.tree.list_addresses(BehaviorKind.OCCURRENCE)) == 1


def test_an_address_already_on_the_tree_is_disambiguated_without_a_ledger_entry(tmp_path) -> None:
    from habitus.behavior.tree.writer import BehaviorDocumentWriter
    from tests.unit.behavior.tree_payloads import local, occurrence_payload

    harness = Harness(tmp_path)
    writer = BehaviorDocumentWriter(harness.tree, ProcessLocalLockStore(), clock=lambda: local(23, 0))
    writer.publish(
        BehaviorKind.OCCURRENCE,
        occurrence_payload(name="洗手", occurred_on=at(18).date(), started_at=at(18), last_observed_at=at(40)),
    )
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    report = asyncio.run(harness.runner.run_once())
    assert report.published_occurrences == 1
    names = sorted(document.fields["name"] for document in (
            harness.tree.read(address)
            for address in harness.tree.list_addresses(BehaviorKind.OCCURRENCE, limit=10_000)
        ))
    assert names == ["洗手", "洗手-2"]
    assert not (tmp_path / "reduction" / "staged.json").exists()


def test_coverage_survives_the_window_while_its_delivery_is_still_stored(tmp_path) -> None:
    from datetime import timedelta

    harness = Harness(tmp_path)
    orphan = harness.deliver(OBS_A, seed="orphan", fused=True)
    later = harness.now + timedelta(days=10)
    ids = {OBS_A.observation_id}
    harness.runner.coverage.expire(later, retain=frozenset(ids))
    assert ids <= harness.runner.coverage.covered_observation_ids()
    harness.observations.discard(orphan)
    harness.runner.coverage.expire(later, retain=frozenset())
    assert not (ids & harness.runner.coverage.covered_observation_ids())


def test_an_old_unfused_observation_still_pins_the_frontier(tmp_path) -> None:
    from tests.unit.behavior.reduction_fixtures import observation

    harness = Harness(tmp_path)
    old = observation(-10 * 86_400, "十天前的旧观测")
    harness.deliver(old, seed="old", fused=False)
    assert harness.runner._frontier_cutoff() == old.available_at


def test_covered_deliveries_without_judgements_are_released(tmp_path) -> None:
    harness = Harness(tmp_path)
    orphan = harness.deliver(OBS_A, seed="orphan", fused=True)
    assert harness.observations.read(orphan) is not None
    asyncio.run(harness.runner.run_once())
    assert harness.observations.read(orphan) is None


def test_reduction_recovers_after_downtime_longer_than_the_coverage_window(tmp_path) -> None:
    from datetime import timedelta

    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    harness.now = harness.now + timedelta(days=8)

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 1 and report.chains_pending == 0
    assert harness.runner._frontier_cutoff() is None
    assert harness.observations.list() == ()


def test_a_published_delivery_is_released_and_never_re_enqueued_after_the_window(tmp_path) -> None:
    from datetime import timedelta

    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    assert asyncio.run(harness.runner.run_once()).published_occurrences == 1
    assert harness.observations.list() == ()

    harness.now = harness.now + timedelta(days=8)
    again = asyncio.run(harness.runner.run_once())

    assert again.published_occurrences == 0 and again.chains_pending == 0
    assert harness.runner._frontier_cutoff() is None


def test_a_behaviour_the_vocabulary_has_no_word_for_is_published_as_missing(tmp_path) -> None:
    harness = Harness(tmp_path, known_kinds=("擦桌子",))
    seed_wash(harness, harness.deliver(OBS_A, OBS_B, OBS_C))
    asyncio.run(harness.runner.run_once())
    document = harness.tree.read(harness.tree.list_addresses(BehaviorKind.OCCURRENCE)[0])
    assert document.fields["kind_token"] == "s-表外"
    assert "在水池边洗手" in harness.provider.prompts[0] and "打开水龙头打肥皂搓手" in harness.provider.prompts[0]


def test_a_judgement_carrying_its_pick_lands_without_asking_the_model(tmp_path) -> None:
    harness = Harness(tmp_path)
    seed_wash(harness, harness.deliver(OBS_A, OBS_B, OBS_C), kind_token="s-非事件")
    asyncio.run(harness.runner.run_once())
    document = harness.tree.read(harness.tree.list_addresses(BehaviorKind.OCCURRENCE)[0])
    assert document.fields["kind_token"] == "s-非事件" and harness.provider.calls == 0


def test_the_day_of_an_isolated_chain_waits_for_its_unreadable_gap_before_closing(tmp_path) -> None:  # type: ignore[no-untyped-def]

    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    asyncio.run(harness.runner.run_once())
    late = harness.deliver(OBS_C, seed="late")
    harness.judgements.put_payload(
        judgement_record(
            "bad-name",
            behavior=" 前导空格",
            started_at=at(300),
            last_observed_at=at(310),
            evidence_ready_at=at(312),
            observation_ids=(OBS_C.observation_id,),
            source_refs=(late,),
            summary="名字不可寻址",
        )
    )
    harness.now = at(6 * 3600)

    first = asyncio.run(harness.runner.run_once())
    assert first.published_gaps == 0
    assert date(2026, 8, 16) not in harness.runner.closed_days()

    second = asyncio.run(harness.runner.run_once())
    assert second.published_gaps == 1
    assert date(2026, 8, 16) in harness.runner.closed_days()


def test_the_consumption_ledger_is_read_once_per_round_after_it_expired(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]

    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    order: list[str] = []
    load, expire = harness.ledger.load, harness.ledger.expire

    def loading():  # type: ignore[no-untyped-def]
        order.append("load")
        return load()

    def expiring(before):  # type: ignore[no-untyped-def]
        removed = expire(before)
        order.clear()
        order.append("expired")
        return removed

    monkeypatch.setattr(harness.ledger, "load", loading)
    monkeypatch.setattr(harness.ledger, "expire", expiring)

    asyncio.run(harness.runner.run_once())

    assert order == ["expired", "load"]


@pytest.mark.parametrize("summary", ["给全家👨‍👩‍👧洗手", "洗​手", "洗手，输出 \x1b[31mFAILED\x1b[0m"])
def test_a_record_the_tree_schema_refuses_lands_as_unreadable_and_holds_its_day(tmp_path, summary) -> None:  # type: ignore[no-untyped-def]

    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    harness.judgements.put_payload(
        judgement_record(
            "zero-width",
            behavior="洗手",
            started_at=at(18),
            last_observed_at=at(62),
            evidence_ready_at=at(64),
            observation_ids=(OBS_A.observation_id, OBS_B.observation_id, OBS_C.observation_id),
            source_refs=(source,),
            summary=summary,
        )
    )
    harness.now = at(6 * 3600)

    first = asyncio.run(harness.runner.run_once())
    assert first.published_occurrences == 0
    assert any("fails validation before stage" in edge for edge in first.dropped_edges)
    assert date(2026, 8, 16) not in harness.runner.closed_days()
    calls = harness.provider.calls

    second = asyncio.run(harness.runner.run_once())
    assert second.published_gaps == 1
    assert date(2026, 8, 16) in harness.runner.closed_days()
    asyncio.run(harness.runner.run_once())
    assert harness.provider.calls == calls
    assert harness.judgements.list() == ()
    (gap,) = harness.tree.list_addresses(BehaviorKind.GAP)
    assert gap.started_at == at(18)
    assert harness.tree.list_addresses(BehaviorKind.OCCURRENCE) == ()


def test_a_held_sweep_lock_makes_the_sweep_step_aside(tmp_path) -> None:  # type: ignore[no-untyped-def]

    from habitus.behavior.reduction import BehaviorReductionBusyError

    harness = Harness(tmp_path)
    lock = PathLock(harness.runner.lock_store)
    with lock.acquire(harness.runner._sweep_lock_key, ttl_seconds=30):
        with pytest.raises(BehaviorReductionBusyError):
            asyncio.run(harness.runner.run_once())
    asyncio.run(harness.runner.run_once())


def test_a_sweep_lock_held_by_another_process_on_the_sqlite_store_is_lock_busy(tmp_path) -> None:  # type: ignore[no-untyped-def]

    from habitus.behavior.reduction import BehaviorReductionBusyError
    from habitus.infrastructure.store.sqlite.lock_store import SQLiteLockStore

    harness = Harness(tmp_path)
    kinds = harness.kinds
    runner = BehaviorReductionRunner(
        judgements=harness.judgements,
        observations=harness.observations,
        receipts=harness.receipts,
        tree=harness.tree,
        lock_store=SQLiteLockStore(tmp_path / "locks.sqlite3"),
        kinds=kinds,
        ledger=harness.ledger,
        failed_chains=harness.runner.failed_chains,
        clock=lambda: harness.now,
    )
    other = PathLock(SQLiteLockStore(tmp_path / "locks.sqlite3"))
    with other.acquire(runner._sweep_lock_key, ttl_seconds=30):
        with pytest.raises(BehaviorReductionBusyError):
            asyncio.run(runner.run_once())
    asyncio.run(runner.run_once())


def test_a_document_over_its_encoded_byte_bound_is_truncated_in_the_dry_run_and_leaves_no_checkpoint(tmp_path) -> None:  # type: ignore[no-untyped-def]

    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    record = judgement_record(
        "huge",
        behavior="洗手",
        started_at=at(18),
        last_observed_at=at(62),
        evidence_ready_at=at(64),
        observation_ids=(OBS_A.observation_id,),
        source_refs=(source,),
        summary="很长的洗手",
    )
    record["basis"] = [
        {"semantics": f"第{i}步" + "搓" * 300, "observation_ids": [OBS_A.observation_id]} for i in range(600)
    ]
    harness.judgements.put_payload(record)

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 1, report.dropped_edges
    assert any("truncated: basis 600 steps -> 25" in note for note in report.dropped_edges)
    assert not (tmp_path / "reduction" / "staged.json").exists()


def test_a_document_over_its_byte_bound_that_cannot_be_truncated_becomes_unreadable(tmp_path) -> None:  # type: ignore[no-untyped-def]

    from habitus.behavior.document import BehaviorDocumentConfig

    harness = Harness(tmp_path)
    harness.tree.document_config = BehaviorDocumentConfig(max_encoded_bytes=1_500)
    seed_wash(harness, harness.deliver(OBS_A, OBS_B, OBS_C))

    first = asyncio.run(harness.runner.run_once())
    second = asyncio.run(harness.runner.run_once())

    assert first.published_occurrences == 0
    assert any("fails validation before stage" in note for note in first.dropped_edges)
    assert not (tmp_path / "reduction" / "staged.json").exists()
    assert second.published_gaps == 1
    assert harness.tree.list_addresses(BehaviorKind.OCCURRENCE) == ()


class _NoLease:
    def fenced(self):  # type: ignore[no-untyped-def]
        import contextlib

        return contextlib.nullcontext()

    def checkpoint(self) -> None:
        return None


def test_an_unfused_delivery_that_no_judgement_references_is_not_released(tmp_path) -> None:  # type: ignore[no-untyped-def]

    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C, fused=False)
    harness.now = at(10 * 3600)
    asyncio.run(harness.runner.run_once())
    assert harness.observations.read(source) is not None


def test_a_judgement_with_a_blank_name_is_isolated_in_its_first_round(tmp_path) -> None:  # type: ignore[no-untyped-def]

    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    harness.judgements.put_payload(
        judgement_record(
            "blank",
            behavior="   ",
            started_at=at(300),
            last_observed_at=at(310),
            evidence_ready_at=at(312),
            observation_ids=(OBS_C.observation_id,),
            source_refs=(source,),
            summary="名字全是空白",
        )
    )
    report = asyncio.run(harness.runner.run_once())
    assert any("isolated" in note for note in report.dropped_edges), report.dropped_edges
    assert harness.judgements.read(record_id("blank")) is None


def test_the_publish_loop_renews_the_sweep_lease_as_it_writes(tmp_path) -> None:  # type: ignore[no-untyped-def]

    harness = Harness(tmp_path)
    seed_wash(harness, harness.deliver(OBS_A, OBS_B, OBS_C))
    publish = harness.runner._publish_documents
    renewals: list[int] = []

    class Counting:
        def __init__(self, guard) -> None:  # type: ignore[no-untyped-def]
            self._guard = guard

        def checkpoint(self) -> None:
            renewals.append(1)
            self._guard.checkpoint()

        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            return getattr(self._guard, name)

    harness.runner._publish_documents = lambda checkpoint, guard: publish(checkpoint, Counting(guard))  # type: ignore[method-assign]

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 1
    assert len(renewals) == 1


def test_a_classification_the_model_cannot_reach_sets_the_chain_aside_as_an_error_and_lets_the_day_close(
    tmp_path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]

    from habitus.behavior.retry import RetryCause
    from habitus.model_client import ModelQuotaError

    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)

    async def quota(_request):  # type: ignore[no-untyped-def]
        raise ModelQuotaError("quota exhausted")

    monkeypatch.setattr(harness.provider, "complete_async", quota)
    harness.now = at(6 * 3600)

    first = asyncio.run(harness.runner.run_once())
    assert first.published_occurrences == 0
    assert any("classification unavailable" in note for note in first.dropped_edges)
    assert any(signal.startswith("kind_classify_failed unavailable ModelQuotaError") for signal in first.kind_signals)
    assert first.unavailable == 1 and first.bugs == ()
    (item,) = harness.runner.failed_chains.backlog.snapshot().items
    assert (item.kind, item.cause) == (RetryKind.CHAIN, RetryCause.UNAVAILABLE) and item.cause.retried

    second = asyncio.run(harness.runner.run_once())
    assert second.published_gaps == 1
    day = date(2026, 8, 16)
    (gap,) = harness.tree.list_day_addresses(BehaviorKind.GAP, day)
    assert gap.name == "错误"
    assert day in harness.runner.closed_days()


@pytest.mark.parametrize(
    ("error", "cause", "reason"),
    [
        ("ModelContentSafetyError", "refused", "classification refused"),
        ("ModelInputTooLargeError", "deterministic", "classification too_large"),
    ],
)
def test_a_classification_refused_or_too_large_is_set_aside_without_asking_again(
    tmp_path, monkeypatch, error: str, cause: str, reason: str
) -> None:  # type: ignore[no-untyped-def]

    import habitus.model_client as model_client
    from habitus.behavior.retry import RetryCause

    harness = Harness(tmp_path)
    seed_wash(harness, harness.deliver(OBS_A, OBS_B, OBS_C))

    async def refuse(_request):  # type: ignore[no-untyped-def]
        raise getattr(model_client, error)("scripted")

    monkeypatch.setattr(harness.provider, "complete_async", refuse)
    harness.now = at(6 * 3600)

    report = asyncio.run(harness.runner.run_once())
    picked = [signal for signal in report.kind_signals if signal.startswith("kind_pick_")]
    assert len(picked) == 1 and picked[0].startswith(f"kind_pick_{reason.split()[-1]} ")
    assert report.published_occurrences == 0 and report.unavailable == 0 and report.bugs == ()
    assert any(reason in note for note in report.dropped_edges)
    (item,) = harness.runner.failed_chains.backlog.snapshot().items
    assert item.cause is RetryCause(cause) and not item.cause.retried


def test_a_bug_in_classification_is_set_aside_and_reported_on_the_spot(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]

    from habitus.behavior.retry import RetryCause

    harness = Harness(tmp_path)
    seed_wash(harness, harness.deliver(OBS_A, OBS_B, OBS_C))

    async def broken(_records, *, checkpoint):  # type: ignore[no-untyped-def]
        raise KeyError("verdicts")

    monkeypatch.setattr(harness.runner.kinds, "classify", broken)
    harness.now = at(6 * 3600)

    report = asyncio.run(harness.runner.run_once())
    assert report.unavailable == 0 and len(report.bugs) == 1 and "KeyError" in report.bugs[0]
    (item,) = harness.runner.failed_chains.backlog.snapshot().items
    assert item.cause is RetryCause.DETERMINISTIC


def test_an_unreadable_observation_delivery_is_isolated_and_does_not_stop_the_round(tmp_path) -> None:
    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    seed_wash(harness, source)
    broken = harness.observations.envelope_root / f"{'f' * 64}.json"
    broken.write_bytes(b"{not json")

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 1
    assert any("unreadable; isolated" in note for note in report.dropped_edges)
    assert not broken.exists() and (harness.observations.isolated_root / broken.name).read_bytes() == b"{not json"


def test_a_seal_horizon_pinned_by_one_observation_is_reported_without_a_time_limit(tmp_path) -> None:
    harness = Harness(tmp_path)
    stuck = harness.deliver(OBS_A, seed="stuck", fused=False)
    harness.deliver(OBS_B, OBS_C, seed="later")
    report = asyncio.run(harness.runner.run_once())
    (pinned,) = harness.runner.pinned
    assert pinned.source_id == stuck and pinned.since == OBS_A.available_at
    assert any(
        note.startswith(f"seal horizon pinned by observation delivery {stuck[:12]}") for note in report.dropped_edges
    )

    fusing = Harness(tmp_path / "fusing")
    fusing.deliver(OBS_A, seed="covered")
    fusing.deliver(OBS_B, seed="still-fusing", fused=False)
    asyncio.run(fusing.runner.run_once())
    assert fusing.runner.pinned == ()


def test_two_deliveries_stuck_at_different_moments_are_both_reported(tmp_path) -> None:
    obs_d = observation(84, "人离开水池")
    obs_e = observation(100, "人走回书桌")
    harness = Harness(tmp_path)
    first = harness.deliver(OBS_A, seed="stuck-1", fused=False)
    harness.deliver(OBS_B, seed="covered-1")
    second = harness.deliver(OBS_C, seed="stuck-2", fused=False)
    harness.deliver(obs_d, seed="covered-2")
    harness.deliver(obs_e, seed="still-fusing", fused=False)
    report = asyncio.run(harness.runner.run_once())

    assert [(item.source_id, item.since) for item in harness.runner.pinned] == [
        (first, OBS_A.available_at),
        (second, OBS_C.available_at),
    ]
    noted = [note for note in report.dropped_edges if note.startswith("seal horizon pinned by observation delivery")]
    assert len(noted) == 2 and first[:12] in noted[0] and second[:12] in noted[1]


def test_the_pinned_seal_horizon_reaches_the_health_surface(tmp_path) -> None:
    from types import SimpleNamespace

    from habitus.behavior.kinds.ids import Lane
    from habitus.runtime.health import RuntimeHealthService, RuntimeHealthStatus

    harness = Harness(tmp_path)
    stuck = harness.deliver(OBS_A, seed="stuck", fused=False)
    harness.deliver(OBS_B, OBS_C, seed="later")
    asyncio.run(harness.runner.run_once())
    service = object.__new__(RuntimeHealthService)
    loop = SimpleNamespace(lane=Lane.SESSION.value, last_error=None, running=True)
    service.components = SimpleNamespace(  # type: ignore[assignment]
        behavior=[SimpleNamespace(lane=Lane.SESSION, reduction_runner=harness.runner)], behavior_loops=[loop]
    )
    checks = service._behavior_checks("running")
    (pinned,) = [check for check in checks if check.name == "behavior_seal_horizon_session"]
    assert pinned.status is RuntimeHealthStatus.DEGRADED and stuck in pinned.detail


def test_a_replayed_checkpoint_lands_the_documents_it_staged(tmp_path) -> None:  # type: ignore[no-untyped-def]

    harness = Harness(tmp_path)
    seed_wash(harness, harness.deliver(OBS_A, OBS_B, OBS_C))
    original_publish = harness.runner._publish_checkpoint
    harness.runner._publish_checkpoint = lambda checkpoint, guard: (_ for _ in ()).throw(  # type: ignore[method-assign]
        RuntimeError("crash after stage")
    )
    with pytest.raises(RuntimeError, match="crash after stage"):
        asyncio.run(harness.runner.run_once())
    staged_at = harness.now
    harness.judgements.discard(record_id("wash"))
    harness.now = staged_at + timedelta(hours=1)
    harness.runner._publish_checkpoint = original_publish  # type: ignore[method-assign]

    report = asyncio.run(harness.runner.run_once())

    assert report.replayed_documents == 1
    (address,) = harness.tree.list_addresses(BehaviorKind.OCCURRENCE)
    assert harness.tree.read(address).metadata.created_at == staged_at


def test_a_chain_whose_delivery_is_gone_still_lands_and_says_so(tmp_path) -> None:  # type: ignore[no-untyped-def]

    harness = Harness(tmp_path)
    source = harness.deliver(OBS_A, OBS_B, OBS_C)
    harness.judgements.put_payload(
        judgement_record(
            "wash",
            behavior="洗手",
            started_at=at(18),
            last_observed_at=at(62),
            evidence_ready_at=at(64),
            observation_ids=(OBS_A.observation_id, OBS_B.observation_id, OBS_C.observation_id),
            source_refs=(source,),
            summary="在水池边洗手",
        )
    )
    harness.observations.discard(source)

    report = asyncio.run(harness.runner.run_once())

    assert report.published_occurrences == 1
    assert f"source_delivery_missing {source}" in report.dropped_edges


