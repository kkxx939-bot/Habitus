"""语义树的生命周期参与者与重试账、重试的堆的统一回收。"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta


class _Context:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def assert_owned(self) -> None:
        return None

    def fence_token(self):  # type: ignore[no-untyped-def]
        raise AssertionError("not used")


def test_the_scene_participant_releases_nothing_on_an_empty_root(tmp_path) -> None:
    from habitus.runtime.lifecycle_scene import SceneParticipant
    from habitus.scene.relations.store import RelationStore

    relations = RelationStore(tmp_path / "scene")
    report = asyncio.run(SceneParticipant(relations, lane="session").maintain(_Context(datetime.now(UTC))))  # type: ignore[arg-type]
    assert report.released == 0


def test_housekeeping_expires_what_was_given_up_long_ago_and_reports_the_backlogs(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """重试账原先只进不出（L10.10）：放弃超过统一寿命的回收，还在重试的不动；每晚重试的堆只报容量（它自己试完就删，
    裁定 67）。"""

    from habitus.behavior.retry import RetryBacklogStore
    from habitus.foundation.lifecycle import BackoffPolicy, DeterministicFailure
    from habitus.infrastructure.lifecycle import RetryLedger
    from habitus.runtime.lifecycle_housekeeping import LifecycleHousekeepingParticipant

    class _Broken(DeterministicFailure, ValueError):
        pass

    long_ago = datetime(2026, 8, 1, tzinfo=UTC)
    now = long_ago + timedelta(days=45)
    clock = [long_ago]
    backlog = RetryBacklogStore(tmp_path / "session", max_items=50)
    retries = RetryLedger(
        tmp_path,
        owner="r",
        policy=BackoffPolicy(base_seconds=60.0, cap_seconds=60.0),
        max_attempts=3,
        clock=lambda: clock[0],
    )
    retries.record_failure("given-up", _Broken("bad"))
    retries.record_failure("retrying", ConnectionError("down"))
    clock[0] = now
    retries.record_failure("given-up-recently", _Broken("bad"))

    report = LifecycleHousekeepingParticipant((retries,), keep_days=30, backlogs=(backlog,))._maintain_blocking(
        _Context(now)
    )

    assert report.released == 1
    assert retries.entry("given-up") is None
    assert retries.entry("retrying") is not None and retries.entry("given-up-recently") is not None
    assert {(reading.name, reading.count, reading.limit) for reading in report.readings} == {
        ("retry_r", 2, retries.max_entries),
        ("retry_backlog_session", 0, 50),
        ("retry_backlog_session_refused_full", 0, None),
        ("retry_backlog_session_refused_late", 0, None),
    }
