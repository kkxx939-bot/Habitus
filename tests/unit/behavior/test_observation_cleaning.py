from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from habitus.behavior.observation import (
    BehaviorObservation,
    BehaviorObservationBatch,
    BehaviorObservationConfig,
    BehaviorObservationEnvelope,
    BehaviorObservationError,
    BehaviorObservationLimitError,
    BehaviorObservationStore,
)
from habitus.behavior.observation.model import _identity
from habitus.foundation.integrity import canonical_digest
from habitus.infrastructure.store.filesystem import restrict_file_to_owner
from tests.platform_helpers import deny_all_access

TZ8 = timezone(timedelta(hours=8))
NOW = datetime(2026, 8, 13, 20, 0, 0, tzinfo=TZ8)
CONFIG = BehaviorObservationConfig()
PROTOCOL = "habitus_behavior_observation_v1"
OBSERVER = "home-a/hall"


def raw_observation(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "occurred_at": NOW.isoformat(),
        "available_at": (NOW + timedelta(milliseconds=1500)).isoformat(),
        "modality": "physical",
        "semantics": "有人开门进入玄关",
        "participants": ["家庭成员A"],
        "knowledge_state": "observed",
        "confidence": 0.92,
        "evidence_refs": ["cam-front:frame-88213"],
    }
    payload.update(overrides)
    return payload


def adapt(*observations: dict[str, object], observer_id: str = OBSERVER) -> BehaviorObservationBatch:
    return BehaviorObservationBatch(
        observer_id=observer_id,
        observations=tuple(
            BehaviorObservation.create(observer_id=observer_id, config=CONFIG, **item)  # type: ignore[arg-type]
            for item in (observations or (raw_observation(),))
        ),
    )


def envelope(
    batch: BehaviorObservationBatch,
    *,
    delivery_seed: str = "delivery-1",
    protocol: str = PROTOCOL,
) -> BehaviorObservationEnvelope:
    return BehaviorObservationEnvelope.create(
        observer_id=batch.observer_id,
        protocol=protocol,
        batch=batch,
        delivery_id=canonical_digest(delivery_seed),
        recorded_at=NOW + timedelta(seconds=4),
        config=CONFIG,
    )


def observation(**overrides: object) -> BehaviorObservation:
    values: dict[str, object] = {
        "observer_id": OBSERVER,
        "occurred_at": NOW,
        "available_at": NOW,
        "modality": "physical",
        "semantics": "有人开门进入玄关",
        "participants": ["家庭成员A"],
        "knowledge_state": "observed",
        "confidence": 0.92,
        "evidence_refs": ["cam-front:frame-88213"],
    }
    values.update(overrides)
    return BehaviorObservation.create(config=CONFIG, **values)  # type: ignore[arg-type]


def test_available_at_is_required_and_cannot_precede_occurred_at() -> None:
    with pytest.raises(BehaviorObservationError):
        adapt(raw_observation(available_at=(NOW - timedelta(milliseconds=1)).isoformat()))
    same_moment = adapt(raw_observation(available_at=NOW.isoformat()))
    assert same_moment.observations[0].available_at == same_moment.observations[0].occurred_at


def test_dst_fold_cannot_bypass_the_available_at_invariant() -> None:
    new_york = ZoneInfo("America/New_York")
    later = datetime(2026, 11, 1, 1, 30, tzinfo=new_york, fold=1)
    earlier = datetime(2026, 11, 1, 1, 30, tzinfo=new_york, fold=0)
    assert earlier.astimezone(UTC) < later.astimezone(UTC)
    assert not (earlier < later)

    with pytest.raises(BehaviorObservationError):
        observation(occurred_at=later, available_at=earlier)


def test_local_calendar_day_survives_the_durable_round_trip() -> None:
    midnight = datetime(2026, 8, 13, 0, 30, tzinfo=TZ8)
    original = observation(occurred_at=midnight, available_at=midnight)
    assert original.utc_offset_minutes == 480

    record = original.to_dict()
    assert record["occurred_at"] == "2026-08-12T16:30:00.000000Z"
    restored = BehaviorObservation.from_dict(record, config=CONFIG)

    assert restored.local_occurred_at.isoformat() == "2026-08-13T00:30:00+08:00"
    assert restored.local_occurred_at.date().isoformat() == "2026-08-13"
    assert restored.to_dict() == record


def test_identity_covers_the_observer_so_independent_sensors_corroborate() -> None:
    front = observation(observer_id="home-a/cam-front")
    hall = observation(observer_id="home-a/mic-hall")
    assert front.observation_id != hall.observation_id


def test_identity_is_content_derived_and_normalizes_signed_zero() -> None:
    assert observation().observation_id == observation().observation_id
    assert observation(semantics="有人离开玄关").observation_id != observation().observation_id
    assert observation(confidence=-0.0).observation_id == observation(confidence=0.0).observation_id


def test_direct_construction_normalizes_types_and_rejects_illegal_content() -> None:
    fields: dict[str, object] = {
        "observer_id": OBSERVER,
        "occurred_at": NOW.astimezone(UTC),
        "available_at": NOW.astimezone(UTC),
        "utc_offset_minutes": 480,
        "modality": "physical",
        "semantics": "有人开门",
        "participants": ["家庭成员A"],
        "knowledge_state": "observed",
        "confidence": 0.9,
        "evidence_refs": ["cam:1"],
    }
    built = BehaviorObservation(observation_id=canonical_digest(_identity(fields)), **fields)  # type: ignore[arg-type]
    assert isinstance(built.participants, tuple)
    assert isinstance(built.evidence_refs, tuple)

    for illegal in (
        {"knowledge_state": "corrected"},
        {"confidence": 7.5},
        {"modality": "thermal"},
        {"available_at": (NOW - timedelta(hours=1)).astimezone(UTC)},
    ):
        broken = {**fields, **illegal}
        with pytest.raises(BehaviorObservationError):
            BehaviorObservation(observation_id=canonical_digest(_identity(broken)), **broken)  # type: ignore[arg-type]


def test_cleaning_keeps_low_confidence_observations() -> None:
    assert observation(confidence=0.01).confidence == 0.01
    for invalid in (-0.01, 1.01, True, "0.5", float("nan"), float("inf")):
        with pytest.raises(BehaviorObservationError):
            observation(confidence=invalid)


def test_observation_without_a_subject_is_not_a_behavior_observation() -> None:
    with pytest.raises(BehaviorObservationError):
        adapt(raw_observation(participants=[]))
    with pytest.raises(BehaviorObservationError):
        observation(participants=[])


def test_controlled_vocabularies_are_enforced() -> None:
    with pytest.raises(BehaviorObservationError):
        adapt(raw_observation(modality="thermal"))
    with pytest.raises(BehaviorObservationError):
        adapt(raw_observation(knowledge_state="guessed"))
    with pytest.raises(BehaviorObservationError):
        adapt(raw_observation(knowledge_state="corrected"))


def test_identifiers_are_normalized_so_idempotency_cannot_be_split() -> None:
    delivery = canonical_digest("delivery-1")
    baseline = BehaviorObservationEnvelope.source_identity(OBSERVER, delivery)
    for variant in (f" {OBSERVER}", f"{OBSERVER}\n", "home\x00a", ""):
        with pytest.raises(BehaviorObservationError):
            BehaviorObservationEnvelope.source_identity(variant, delivery)
    assert BehaviorObservationEnvelope.source_identity(OBSERVER, delivery) == baseline

    lower = envelope(adapt())
    upper = envelope(adapt(), protocol=PROTOCOL.upper())
    assert upper.protocol == PROTOCOL
    assert upper.record_digest == lower.record_digest


def test_extreme_timestamps_stay_inside_the_module_error_contract() -> None:
    for value in ("0001-01-01T00:00:00+08:00", "9999-12-31T23:59:59-08:00"):
        with pytest.raises(BehaviorObservationError):
            observation(occurred_at=value, available_at=value)
    for value in (12345, None, datetime(2026, 8, 13, 20, 0)):
        with pytest.raises(BehaviorObservationError):
            observation(occurred_at=value, available_at=value)
    with pytest.raises(BehaviorObservationError):
        odd = NOW.astimezone(timezone(timedelta(seconds=90)))
        observation(occurred_at=odd, available_at=odd)


def test_capacity_bounds_are_operational_not_semantic() -> None:
    with pytest.raises(BehaviorObservationLimitError):
        adapt(raw_observation(semantics="长" * (CONFIG.max_semantics_chars + 1)))
    with pytest.raises(BehaviorObservationLimitError):
        adapt(raw_observation(participants=[f"人{index}" for index in range(CONFIG.max_participants + 1)]))
    with pytest.raises(BehaviorObservationLimitError):
        adapt(raw_observation(evidence_refs=[f"e{index}" for index in range(CONFIG.max_evidence_refs + 1)]))
    with pytest.raises(BehaviorObservationError):
        adapt(raw_observation(evidence_refs=[]))
    assert issubclass(BehaviorObservationLimitError, BehaviorObservationError)


def test_batch_requires_one_observer_and_chronological_order() -> None:
    later = raw_observation(
        occurred_at=(NOW + timedelta(seconds=3)).isoformat(),
        available_at=(NOW + timedelta(seconds=4)).isoformat(),
        semantics="说了一句「我回来了」",
        modality="session",
        knowledge_state="reported",
    )
    with pytest.raises(BehaviorObservationError):
        adapt(later, raw_observation())
    assert len(adapt(raw_observation(), later).observations) == 2
    with pytest.raises(BehaviorObservationError):
        BehaviorObservationBatch(observer_id="home-b", observations=(observation(),))
    with pytest.raises(BehaviorObservationError):
        BehaviorObservationBatch(observer_id=OBSERVER, observations=())


def test_store_reuses_the_existing_record_when_a_delivery_is_replayed(tmp_path) -> None:
    store = BehaviorObservationStore(tmp_path, config=CONFIG)
    batch = adapt()
    first = store.put(envelope(batch))
    replayed = BehaviorObservationEnvelope.create(
        observer_id=batch.observer_id,
        protocol=PROTOCOL,
        batch=batch,
        delivery_id=canonical_digest("delivery-1"),
        recorded_at=NOW + timedelta(seconds=30),
        config=CONFIG,
    )
    assert replayed.record_digest != first.record_digest
    assert replayed.payload_digest == first.payload_digest
    assert store.put(replayed) == first
    assert store.list() == (first,)


def test_store_decodes_each_delivery_once_and_forgets_it_when_released(tmp_path) -> None:
    store = BehaviorObservationStore(tmp_path, config=CONFIG)
    first = store.put(envelope(adapt()))
    path = store._path(first.source_id)
    deny_all_access(path)
    try:
        assert store.list() == (first,) and store.read(first.source_id) == first
    finally:
        restrict_file_to_owner(path)
    other = BehaviorObservationStore(tmp_path, config=CONFIG)
    assert other.discard(first.source_id)
    assert store.read(first.source_id) is None and store.list() == ()
    second = store.put(envelope(adapt(), delivery_seed="delivery-2"))
    assert store.discard(second.source_id) and second.source_id not in store._decoded


def test_store_rejects_a_reused_delivery_id_carrying_other_content(tmp_path) -> None:
    store = BehaviorObservationStore(tmp_path, config=CONFIG)
    original = envelope(adapt())
    store.put(original)
    conflicting = envelope(adapt(raw_observation(semantics="有人离开玄关")))
    assert conflicting.source_id == original.source_id
    with pytest.raises(BehaviorObservationError):
        store.put(conflicting)


def test_store_enumeration_ignores_entries_it_did_not_write(tmp_path) -> None:
    store = BehaviorObservationStore(tmp_path, config=CONFIG)
    stored = store.put(envelope(adapt()))
    directory = store.envelope_root
    (directory / ".DS_Store").write_bytes(b"\x00")
    (directory / "notes.txt").write_text("scratch", encoding="utf-8")
    (directory / "nested").mkdir()
    assert store.list() == (stored,)


def test_store_refuses_to_persist_bytes_it_cannot_read_back(tmp_path) -> None:
    store = BehaviorObservationStore(tmp_path, config=CONFIG)
    oversized = BehaviorObservationStore(tmp_path, config=BehaviorObservationConfig(max_observations_per_batch=1))
    batch = adapt(
        raw_observation(),
        raw_observation(
            occurred_at=(NOW + timedelta(seconds=1)).isoformat(),
            available_at=(NOW + timedelta(seconds=2)).isoformat(),
            semantics="走向客厅",
        ),
    )
    with pytest.raises(BehaviorObservationError):
        oversized.put(envelope(batch))
    assert store.list() == ()
    assert list(store.envelope_root.glob("*.json")) == []


def test_store_round_trip_and_tampering_detection(tmp_path) -> None:
    store = BehaviorObservationStore(tmp_path, config=CONFIG)
    original = store.put(envelope(adapt()))
    assert store.read(original.source_id).to_dict() == original.to_dict()

    for field, value in (
        ("recorded_at", "2026-08-13T13:00:00.000000Z"),
        ("payload_digest", canonical_digest("forged")),
        ("record_digest", canonical_digest("forged")),
        ("delivery_id", canonical_digest("another-delivery")),
    ):
        tampered = {**original.to_dict(), field: value}
        with pytest.raises(BehaviorObservationError):
            BehaviorObservationEnvelope.from_dict(tampered, config=CONFIG)

    inner = original.to_dict()
    inner["batch"]["observations"][0]["semantics"] = "有人离开玄关"
    with pytest.raises(BehaviorObservationError):
        BehaviorObservationEnvelope.from_dict(inner, config=CONFIG)


@pytest.mark.parametrize(
    ("path", "bad", "message"),
    [
        (("source_id",), 1, "source_id must be lowercase SHA-256 text"),
        (("delivery_id",), None, "delivery_id must be lowercase SHA-256 text"),
        (("payload_digest",), 7, "payload_digest must be lowercase SHA-256 text"),
        (("record_digest",), ["x"], "record_digest must be lowercase SHA-256 text"),
        (("observer_id",), 1, "observer_id must be non-empty normalized text"),
        (("protocol",), 2, "protocol must be non-empty normalized text"),
        (("recorded_at",), 1, "recorded_at must be a datetime"),
        (("batch", "observer_id"), 1, "observer_id must be non-empty normalized text"),
    ],
)
def test_store_read_rejects_wrong_types_in_the_delivery_file(
    tmp_path, path: tuple[str, ...], bad: object, message: str
) -> None:
    store = BehaviorObservationStore(tmp_path, config=CONFIG)
    original = store.put(envelope(adapt()))
    record = original.to_dict()
    target = record
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad
    file = store._path(original.source_id)
    file.unlink()
    file.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(BehaviorObservationError, match="record is corrupt") as caught:
        BehaviorObservationStore(tmp_path, config=CONFIG).read(original.source_id)
    assert isinstance(caught.value.__cause__, BehaviorObservationError)
    assert message in str(caught.value.__cause__)
