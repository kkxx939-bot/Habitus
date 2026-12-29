from __future__ import annotations

from datetime import UTC, timedelta

import pytest

from habitus.behavior import BehaviorDocumentIntegrityError, BehaviorKind, BehaviorTree, BehaviorURI
from habitus.behavior.tree.writer import BehaviorDocumentWriter, BehaviorPublishConflictError
from tests.lock_store import ProcessLocalLockStore
from tests.unit.behavior.tree_payloads import (
    action_segment_payload,
    gap_payload,
    local,
    occurrence_payload,
)
from tests.unit.kind_ids import kind_id


def build_writer(tmp_path) -> tuple[BehaviorDocumentWriter, BehaviorTree]:
    tree = BehaviorTree(tmp_path / "behavior-tree", lane="session")
    writer = BehaviorDocumentWriter(tree, ProcessLocalLockStore(), clock=lambda: local(23, 0))
    return writer, tree


def test_publish_occurrence_and_read_back(tmp_path) -> None:
    writer, tree = build_writer(tmp_path)
    document = writer.publish(BehaviorKind.OCCURRENCE, occurrence_payload())
    assert tree.exists(document.address)
    loaded = tree.read(document.address)
    assert loaded == document
    assert loaded.fields["kind_token"] == kind_id("洗手")
    assert loaded.fields["started_at"].endswith("+08:00")
    assert loaded.metadata.revision == 1


def test_replay_semantics_three_ways(tmp_path) -> None:
    writer, tree = build_writer(tmp_path)
    first = writer.publish(BehaviorKind.OCCURRENCE, occurrence_payload())

    replayed = writer.publish(BehaviorKind.OCCURRENCE, occurrence_payload())
    assert replayed == first
    assert len(tree.list_addresses(BehaviorKind.OCCURRENCE)) == 1

    with pytest.raises(BehaviorPublishConflictError, match="different content"):
        writer.publish(BehaviorKind.OCCURRENCE, occurrence_payload(summary="换了一句话"))

    other_clock = BehaviorDocumentWriter(tree, ProcessLocalLockStore(), clock=lambda: local(23, 30))
    with pytest.raises(BehaviorPublishConflictError, match="different content"):
        other_clock.publish(BehaviorKind.OCCURRENCE, occurrence_payload())


def test_published_documents_carry_no_links_and_the_old_envelope_is_refused(tmp_path) -> None:
    writer, tree = build_writer(tmp_path)
    occurrence = writer.publish(BehaviorKind.OCCURRENCE, occurrence_payload())
    gap = writer.publish(BehaviorKind.GAP, gap_payload())
    for document in (occurrence, gap):
        loaded = tree.read(document.address)
        assert not hasattr(loaded, "links") and not hasattr(loaded, "backlinks")
        assert '"links"' not in tree.document_codec.encode(loaded)
    raw = tree.document_codec.encode(tree.read(occurrence.address))
    legacy = raw.replace('\n  "revision":', '\n  "links": [],\n  "revision":', 1)
    assert '"links": []' in legacy
    with pytest.raises(BehaviorDocumentIntegrityError, match="invalid shape"):
        tree.document_codec.decode(legacy, expected_address=occurrence.address)


def test_timeline_enumeration_interleaves_kinds_by_day(tmp_path) -> None:
    writer, tree = build_writer(tmp_path)
    writer.publish(BehaviorKind.OCCURRENCE, occurrence_payload())
    writer.publish(
        BehaviorKind.OCCURRENCE,
        action_segment_payload(
            started_at=local(20, 50),
            last_observed_at=local(20, 51),
            onset_available_at=local(20, 50, 2),
        ),
    )
    writer.publish(BehaviorKind.GAP, gap_payload())

    occurrences = tree.list_addresses(BehaviorKind.OCCURRENCE)
    gaps = tree.list_addresses(BehaviorKind.GAP)
    assert [address.name for address in occurrences] == ["洗了手", "起身走开"]
    assert [address.name for address in gaps] == ["没读懂"]

    timeline = sorted(
        (*occurrences, *gaps),
        key=lambda address: address.started_at.astimezone(tz=None),
    )
    assert [address.name for address in timeline] == ["洗了手", "没读懂", "起身走开"]


def test_cross_midnight_occurrence_lands_on_its_local_day(tmp_path) -> None:
    writer, tree = build_writer(tmp_path)
    small_hours = occurrence_payload(
        occurred_on=local(0, 30).date(),
        started_at=local(0, 30),
        last_observed_at=local(0, 39),
        onset_available_at=local(0, 31),
        basis=(),
        goal=None,
        name="起夜",
        kind_token="s-k0004",
        summary="起夜上了个厕所",
    )
    document = writer.publish(BehaviorKind.OCCURRENCE, small_hours)
    uri = BehaviorURI.from_address(document.address, "session")
    assert uri.segments[2:5] == ("2026", "08", "16")
    utc_day = document.address.started_at.astimezone(UTC).date()
    assert utc_day.isoformat() == "2026-08-15"
    assert document.address.started_at.utcoffset() == timedelta(hours=8)


def test_directory_capacity_holds_under_concurrent_publishes(tmp_path) -> None:
    import threading
    import time

    from habitus.behavior import BehaviorTreeConfig, BehaviorTreeIntegrityError

    tree = BehaviorTree(
        tmp_path / "behavior-tree",
        lane="session",
        tree_config=BehaviorTreeConfig(max_children_per_directory=2),
    )
    lock_store = ProcessLocalLockStore()
    writer = BehaviorDocumentWriter(tree, lock_store, clock=lambda: local(23, 0))

    outcomes: list[str] = []
    barrier = threading.Barrier(3)

    def publish(name: str) -> None:
        barrier.wait()
        payload = occurrence_payload(name=name, kind_token=kind_id(name), goal=None, basis=(), summary=name)
        for _attempt in range(50):
            try:
                writer.publish(BehaviorKind.OCCURRENCE, payload)
                outcomes.append("ok")
                return
            except TimeoutError:
                time.sleep(0.005)
            except BehaviorTreeIntegrityError:
                outcomes.append("capacity")
                return
        outcomes.append("lock_starved")

    threads = [threading.Thread(target=publish, args=(f"动作{i}",)) for i in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["capacity", "ok", "ok"]
    assert len(tree.list_addresses(BehaviorKind.OCCURRENCE)) == 2


def test_document_lock_rows_are_dropped_after_publishing_and_a_new_holder_still_excludes_others(tmp_path) -> None:
    from habitus.behavior.tree.writer import BehaviorDocumentLockKeyspace
    from habitus.behavior.uri import BehaviorURI

    tree = BehaviorTree(tmp_path / "behavior-tree", lane="session")
    lock_store = ProcessLocalLockStore()
    writer = BehaviorDocumentWriter(tree, lock_store, clock=lambda: local(23, 0))
    document = writer.publish(BehaviorKind.OCCURRENCE, occurrence_payload())
    assert not any(key.startswith("behavior-document:") for key in (*lock_store.locks, *lock_store.fences))
    key = BehaviorDocumentLockKeyspace(tree.root).key(BehaviorURI.from_address(document.address, "session"))
    held = lock_store.acquire(key, ttl_seconds=60)
    with pytest.raises(TimeoutError):
        lock_store.acquire(key, ttl_seconds=60)
    lock_store.release(held)
