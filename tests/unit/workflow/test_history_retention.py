from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta
from pathlib import Path

from habitus.memory.conversation import ConversationAddress
from habitus.memory.conversation.compaction import (
    ConversationSegmentSummaryCompactionConfig,
    ConversationSummaryCompactionConfig,
)
from habitus.memory.workflow import MemoryJobStatus
from habitus.pre.conversation import ConversationBatch, ConversationSegment
from habitus.runtime.consistency import MemoryConsistencyService, MemoryConsistencyState
from tests.helpers import BASE_TIME, closed_turn, segment_summary
from tests.unit.workflow.test_lifecycle_manager import lifecycle_manager

ADDRESS = ConversationAddress("conversation-1", date(2026, 7, 1))


def _at(manager, moment: datetime) -> None:  # type: ignore[no-untyped-def]
    manager.jobs.clock = lambda: moment


def _sealed(manager, start: int) -> ConversationSegment:  # type: ignore[no-untyped-def]
    manager.journal.append(ADDRESS, ConversationBatch("conversation-1", closed_turn(start_sequence=start)))
    return manager.journal.seal(ADDRESS, through_sequence=start + 1).segment


def _queued(manager, source: ConversationSegment):  # type: ignore[no-untyped-def]
    return manager.jobs.activate(manager.jobs.stage(ADDRESS, source))


def test_each_segment_is_released_when_its_own_job_has_been_terminal_long_enough(tmp_path: Path) -> None:
    manager = lifecycle_manager(tmp_path, compaction_enabled=False)
    _at(manager, BASE_TIME)
    earlier, later = _sealed(manager, 0), _sealed(manager, 2)
    earlier_job, later_job = _queued(manager, earlier), _queued(manager, later)
    _at(manager, BASE_TIME + timedelta(days=5))
    manager.jobs.complete(manager.jobs.claim(earlier_job, "worker"))
    _at(manager, BASE_TIME + timedelta(days=1))
    manager.jobs.complete(manager.jobs.claim(later_job, "worker"))

    result = asyncio.run(manager.maintain_once(ADDRESS, now=BASE_TIME + timedelta(days=11)))

    assert result.released_history_segment_ids == (later.segment_id,)
    assert manager.journal.list_history(ADDRESS) == (earlier,)

    result = asyncio.run(manager.maintain_once(ADDRESS, now=BASE_TIME + timedelta(days=15)))
    assert result.released_history_segment_ids == (earlier.segment_id,)
    assert manager.journal.list_history(ADDRESS) == ()


def test_failed_and_skipped_segments_without_summary_are_released_by_the_same_rule(tmp_path: Path) -> None:
    manager = lifecycle_manager(tmp_path, compaction_enabled=False)
    _at(manager, BASE_TIME)
    failed_source, skipped_source, pending_source = _sealed(manager, 0), _sealed(manager, 2), _sealed(manager, 4)
    failed_job = _queued(manager, failed_source)
    manager.jobs.fail(manager.jobs.claim(failed_job, "worker"), RuntimeError("broken"), retryable=False)
    skipped_job = _queued(manager, skipped_source)
    manager.jobs.skip(manager.jobs.claim(skipped_job, "worker"), "invalid_request: too long")
    _queued(manager, pending_source)
    assert manager.segment_store.list(ADDRESS) == ()

    early = asyncio.run(manager.maintain_once(ADDRESS, now=BASE_TIME + timedelta(days=9)))
    assert early.released_history_segment_ids == ()

    due = asyncio.run(manager.maintain_once(ADDRESS, now=BASE_TIME + timedelta(days=10)))
    assert set(due.released_history_segment_ids) == {failed_source.segment_id, skipped_source.segment_id}
    assert manager.journal.list_history(ADDRESS) == (pending_source,)


def test_failed_job_is_kept_while_its_history_remains_and_deleted_after_release_plus_retention(
    tmp_path: Path,
) -> None:
    manager = lifecycle_manager(tmp_path, compaction_enabled=False)
    _at(manager, BASE_TIME)
    source = _sealed(manager, 0)
    failed = manager.jobs.fail(
        manager.jobs.claim(_queued(manager, source), "worker"), RuntimeError("broken"), retryable=False
    )
    assert failed.status is MemoryJobStatus.FAILED
    retention = manager.retention

    assert retention.delete_expired_jobs(ADDRESS, BASE_TIME + timedelta(days=400)) == ()
    assert manager.jobs.list_for_conversation(ADDRESS) == (failed,)

    assert retention.release_expired_history(ADDRESS, BASE_TIME + timedelta(days=10)) == (source.segment_id,)
    assert retention.delete_expired_jobs(ADDRESS, BASE_TIME + timedelta(days=29)) == ()
    assert retention.delete_expired_jobs(ADDRESS, BASE_TIME + timedelta(days=30)) == (failed.memory_sequence,)
    assert manager.jobs.list_for_conversation(ADDRESS) == ()


def test_abandoned_job_releases_history_counted_from_its_abandonment(tmp_path: Path) -> None:
    manager = lifecycle_manager(tmp_path, compaction_enabled=False)
    _at(manager, BASE_TIME)
    source = _sealed(manager, 0)
    failed = manager.jobs.fail(
        manager.jobs.claim(_queued(manager, source), "worker"), RuntimeError("broken"), retryable=False
    )
    _at(manager, BASE_TIME + timedelta(days=3))
    manager.jobs.abandon_failed(failed, reason="人工确认这一段不要了")

    assert manager.retention.release_expired_history(ADDRESS, BASE_TIME + timedelta(days=12)) == ()
    assert manager.retention.release_expired_history(ADDRESS, BASE_TIME + timedelta(days=13)) == (source.segment_id,)


def test_compaction_crosses_a_released_summaryless_gap_but_not_a_retained_one(tmp_path: Path) -> None:
    config = ConversationSummaryCompactionConfig(
        enabled=True,
        segment_to_range=ConversationSegmentSummaryCompactionConfig(min_age_days=1, min_source_count=2),
    )
    manager = lifecycle_manager(tmp_path, compaction_enabled=True, compaction_config=config)
    first, gap, last = _sealed(manager, 0), _sealed(manager, 2), _sealed(manager, 4)
    for source in (first, last):
        manager.segment_store.create(ADDRESS, source, segment_summary(source))
    now = BASE_TIME + timedelta(days=30)

    assert manager.compactor._plan_under_lock(ADDRESS, now) is None

    assert manager.journal.release_history(ADDRESS, gap.segment_id, gap.digest)
    plan = manager.compactor._plan_under_lock(ADDRESS, now)
    assert plan is not None
    assert tuple(ref.summary_id for ref in plan.source_refs) == (first.segment_id, last.segment_id)


def test_abandonment_record_goes_with_its_released_history(tmp_path: Path) -> None:
    manager = lifecycle_manager(tmp_path, compaction_enabled=False)
    _at(manager, BASE_TIME)
    source = _sealed(manager, 0)
    failed = manager.jobs.fail(
        manager.jobs.claim(_queued(manager, source), "worker"), RuntimeError("broken"), retryable=False
    )
    record = manager.jobs.abandon_failed(failed, reason="人工确认这一段不要了")
    consistency = MemoryConsistencyService(manager.jobs)

    early = asyncio.run(manager.maintain_once(ADDRESS, now=BASE_TIME + timedelta(days=9)))
    assert early.released_history_segment_ids == () and early.deleted_memory_job_sequences == ()
    assert manager.jobs.list_abandonments() == (record,)
    assert consistency.inspect(failed).state is MemoryConsistencyState.ABANDONED

    due = asyncio.run(manager.maintain_once(ADDRESS, now=BASE_TIME + timedelta(days=10)))
    assert due.released_history_segment_ids == (source.segment_id,)
    assert due.deleted_memory_job_sequences == (record.memory_sequence,)
    assert manager.jobs.list_abandonments() == ()
    assert consistency.inspect(failed).state is MemoryConsistencyState.UNKNOWN


def test_abandonment_of_a_segment_never_published_as_history_is_deleted_after_the_same_days(tmp_path: Path) -> None:
    manager = lifecycle_manager(tmp_path, compaction_enabled=False)
    _at(manager, BASE_TIME)
    manager.journal.append(ADDRESS, ConversationBatch("conversation-1", closed_turn(start_sequence=0)))
    staged = manager.jobs.stage(ADDRESS, ConversationSegment("conversation-1", "000000000000-000000000001", closed_turn()))
    while staged.status is MemoryJobStatus.STAGED:
        staged = manager.jobs.record_staged_failure(staged, OSError(28, "No space left on device"))
    record = manager.jobs.abandon_failed(staged, reason="发布不出来，不要了")
    assert not manager.journal.history_retained(ADDRESS, record.segment_id)

    assert manager.retention.delete_expired_jobs(ADDRESS, BASE_TIME + timedelta(days=9)) == ()
    assert manager.retention.delete_expired_jobs(ADDRESS, BASE_TIME + timedelta(days=10)) == (record.memory_sequence,)
    assert manager.jobs.list_abandonments() == ()
