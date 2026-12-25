from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from habitus.memory.model import MemoryKind
from habitus.memory.recall import (
    MemoryRecallCandidate,
    MemoryRecallLifecycle,
    MemoryRecallLifecycleConfig,
    MemoryRecallLifecycleError,
    MemoryRecallState,
    MemoryRecallTarget,
    MemoryTemperature,
    SQLiteMemoryRecallLifecycleStore,
    memory_hotness,
    memory_temperature,
)
from habitus.memory.uri import MemoryURI
from tests.helpers import document

NOW = datetime(2026, 7, 31, 8, 0, tzinfo=UTC)


def candidate(
    kind: MemoryKind = MemoryKind.PREFERENCE,
    *,
    updated_at: datetime = NOW,
    revision: int = 1,
    suffix: str = "a",
) -> MemoryRecallCandidate:
    fields = {
        MemoryKind.PREFERENCE: {"topic": f"回答风格-{suffix}", "content": "- 偏好简洁回答"},
        MemoryKind.ENTITY: {"category": "项目", "name": f"Habitus-{suffix}", "summary": "记忆系统。"},
    }.get(kind)
    item = document(kind, fields=fields, revision=revision, timestamp=updated_at)
    return MemoryRecallCandidate(
        MemoryRecallTarget(
            MemoryURI.from_address(item.address),
            item.metadata.revision,
            item.metadata.created_at,
        ),
        item.kind,
        item.metadata.updated_at,
    )


def lifecycle(tmp_path: Path, config: MemoryRecallLifecycleConfig | None = None) -> MemoryRecallLifecycle:
    resolved = config or MemoryRecallLifecycleConfig()
    return MemoryRecallLifecycle(
        SQLiteMemoryRecallLifecycleStore(tmp_path / "recall.sqlite3", config=resolved),
        config=resolved,
    )


def test_new_memory_is_warm_and_only_explicit_actual_use_makes_it_hot(tmp_path: Path) -> None:
    instance = lifecycle(tmp_path)
    item = candidate()

    initial = instance.rank((item,), now=NOW)[0]
    assert initial.hotness == pytest.approx(0.5)
    assert initial.temperature is MemoryTemperature.WARM
    assert instance.store.read_many((item.uri,)) == ()

    state = instance.record_use((item.target,), used_at=NOW)[0]
    used = instance.rank((item,), now=NOW)[0]
    assert state.useful_recall_count == 1
    assert used.hotness == pytest.approx(2 / 3)
    assert used.temperature is MemoryTemperature.HOT


def test_memory_dynamically_degrades_hot_warm_cold1_cold2_and_reheats_on_use(tmp_path: Path) -> None:
    config = MemoryRecallLifecycleConfig(preference_half_life_days=10)
    instance = lifecycle(tmp_path, config)
    item = candidate()
    instance.record_use((item.target,), used_at=NOW)

    assert instance.rank((item,), now=NOW)[0].temperature is MemoryTemperature.HOT
    assert instance.rank((item,), now=NOW + timedelta(days=10))[0].temperature is MemoryTemperature.WARM
    assert instance.rank((item,), now=NOW + timedelta(days=20))[0].temperature is MemoryTemperature.COLD_1
    assert instance.rank((item,), now=NOW + timedelta(days=40))[0].temperature is MemoryTemperature.COLD_2
    reheated = instance.record_use((item.target,), used_at=NOW + timedelta(days=40))[0]
    assert reheated.useful_recall_count == 2
    assert instance.rank((item,), now=NOW + timedelta(days=40))[0].temperature is MemoryTemperature.HOT


def test_memory_kinds_use_distinct_half_lives_without_fixed_hot_expiry() -> None:
    config = MemoryRecallLifecycleConfig()
    profile = candidate(MemoryKind.PROFILE, updated_at=NOW - timedelta(days=60))
    tool = candidate(MemoryKind.TOOL, updated_at=NOW - timedelta(days=60))

    profile_heat = memory_hotness(
        MemoryRecallState.initial(profile.uri, 1, profile.target.document_created_at),
        updated_at=profile.updated_at,
        now=NOW,
        half_life_days=config.half_life_days(profile.kind),
    )
    tool_heat = memory_hotness(
        MemoryRecallState.initial(tool.uri, 1, tool.target.document_created_at),
        updated_at=tool.updated_at,
        now=NOW,
        half_life_days=config.half_life_days(tool.kind),
    )
    assert profile_heat == pytest.approx(0.5 * 2 ** (-60 / 180))
    assert tool_heat == pytest.approx(0.5 * 2 ** (-60 / 30))
    assert profile_heat > tool_heat


@pytest.mark.parametrize(
    ("hotness", "expected"),
    [
        (0.079, MemoryTemperature.COLD_2),
        (0.08, MemoryTemperature.COLD_1),
        (0.199, MemoryTemperature.COLD_1),
        (0.2, MemoryTemperature.WARM),
        (0.6, MemoryTemperature.WARM),
        (0.601, MemoryTemperature.HOT),
    ],
)
def test_temperature_boundaries_are_explicit(hotness: float, expected: MemoryTemperature) -> None:
    assert (
        memory_temperature(
            hotness,
            cold2_threshold=0.08,
            cold1_threshold=0.2,
            hot_threshold=0.6,
        )
        is expected
    )


def test_rank_orders_candidates_by_hotness_highest_first(tmp_path: Path) -> None:
    config = MemoryRecallLifecycleConfig(preference_half_life_days=1)
    instance = lifecycle(tmp_path, config)
    cold = candidate(updated_at=NOW - timedelta(days=10), suffix="cold")
    warm = candidate(suffix="warm")
    used = candidate(suffix="used")
    instance.record_use((used.target,), used_at=NOW)

    ranked = instance.rank((cold, warm, used), now=NOW)

    assert tuple(item.candidate.uri for item in ranked) == (used.uri, warm.uri, cold.uri)
    assert tuple(item.temperature for item in ranked) == (
        MemoryTemperature.HOT,
        MemoryTemperature.WARM,
        MemoryTemperature.COLD_2,
    )
    assert instance.store.read_many((cold.uri, warm.uri)) == ()


def test_compacted_cold2_retires_after_inactivity_and_explicit_grace(
    tmp_path: Path,
) -> None:
    config = MemoryRecallLifecycleConfig(
        preference_half_life_days=1,
        preference_retire_days=5,
        retire_candidate_grace_days=1,
    )
    instance = lifecycle(tmp_path, config)
    item = candidate(updated_at=NOW - timedelta(days=20))
    compacted = instance.mark_compacted(
        item.target,
        lifecycle_activity_at=item.updated_at,
        compacted_at=NOW - timedelta(days=10),
        expected_version=0,
    )
    assert compacted.compacted_at == NOW - timedelta(days=10)
    ranking = instance.rank((item,), now=NOW)[0]
    assert instance.retirement_eligible(ranking, now=NOW)
    candidate_state = instance.mark_retire_candidate(
        item.target,
        marked_at=NOW,
        expected_version=compacted.version,
    )
    assert not instance.retirement_grace_elapsed(candidate_state, now=NOW)
    assert instance.retirement_grace_elapsed(candidate_state, now=NOW + timedelta(days=1))


def test_retirement_clock_needs_no_compaction_and_ignores_compaction_write_back(tmp_path: Path) -> None:
    config = MemoryRecallLifecycleConfig(preference_half_life_days=1, preference_retire_days=30)
    instance = lifecycle(tmp_path, config)
    last_activity = NOW - timedelta(days=20)
    never_compacted = candidate(updated_at=last_activity, suffix="plain")
    assert not instance.retirement_eligible(instance.rank((never_compacted,), now=NOW)[0], now=NOW)
    due = NOW + timedelta(days=10)
    assert instance.retirement_eligible(instance.rank((never_compacted,), now=due)[0], now=due)
    marked = instance.mark_retire_candidate(never_compacted.target, marked_at=due, expected_version=0)
    assert marked.compacted_at is None
    assert marked.retire_candidate_at == due

    source = candidate(updated_at=last_activity, suffix="compacted")
    written_back = replace(
        source,
        target=MemoryRecallTarget(source.uri, 2, source.target.document_created_at),
        updated_at=NOW,
    )
    instance.mark_compacted(
        written_back.target,
        lifecycle_activity_at=last_activity,
        compacted_at=NOW,
        expected_version=0,
    )
    before_due = due - timedelta(hours=1)
    assert not instance.retirement_eligible(instance.rank((written_back,), now=before_due)[0], now=before_due)
    assert instance.retirement_eligible(instance.rank((written_back,), now=due)[0], now=due)


def test_retire_candidate_on_revised_content_keeps_use_history(tmp_path: Path) -> None:
    instance = lifecycle(tmp_path)
    old = candidate(revision=1)
    used = instance.record_use((old.target,), used_at=NOW)[0]
    revised = MemoryRecallTarget(old.uri, 2, old.target.document_created_at)

    marked = instance.mark_retire_candidate(revised, marked_at=NOW + timedelta(days=1), expected_version=used.version)

    assert marked.document_revision == 2
    assert marked.useful_recall_count == 1
    assert marked.last_useful_recall_at == NOW
    assert marked.lifecycle_activity_at is None
    assert marked.retire_candidate_at == NOW + timedelta(days=1)


def test_new_business_revision_exits_old_compaction_and_keeps_use_history(tmp_path: Path) -> None:
    instance = lifecycle(tmp_path)
    old = candidate(revision=1)
    instance.record_use((old.target,), used_at=NOW)
    instance.mark_compacted(
        old.target,
        lifecycle_activity_at=NOW,
        compacted_at=NOW,
        expected_version=1,
    )
    revised = replace(
        old,
        target=MemoryRecallTarget(old.uri, 2, old.target.document_created_at),
        updated_at=NOW + timedelta(days=1),
    )

    ranking = instance.rank((revised,), now=NOW + timedelta(days=1))[0]
    assert ranking.state.useful_recall_count == 1
    assert ranking.state.compacted_at is None
    assert ranking.state.lifecycle_activity_at == revised.updated_at
    persisted = instance.record_use((revised.target,), used_at=NOW + timedelta(days=1))[0]
    assert persisted.document_revision == 2
    assert persisted.useful_recall_count == 2
    assert persisted.compacted_at is None


def test_use_on_new_revision_cannot_resurrect_old_compaction_or_retirement_state(
    tmp_path: Path,
) -> None:
    instance = lifecycle(tmp_path)
    old = candidate(revision=1)
    compacted = instance.mark_compacted(
        old.target,
        lifecycle_activity_at=NOW,
        compacted_at=NOW,
        expected_version=0,
    )
    candidate_state = instance.mark_retire_candidate(
        old.target,
        marked_at=NOW + timedelta(days=1),
        expected_version=compacted.version,
    )
    instance.mark_retired(
        old.target,
        retired_at=NOW + timedelta(days=2),
        expected_version=candidate_state.version,
    )
    revised = MemoryRecallTarget(old.uri, 2, old.target.document_created_at)

    state = instance.store.record_use((revised,), used_at=NOW + timedelta(days=3))[0]

    assert state.document_revision == 2
    assert state.compacted_at is None
    assert state.retire_candidate_at is None
    assert state.retired_at is None


def test_recreated_uri_does_not_inherit_previous_generation_heat(tmp_path: Path) -> None:
    instance = lifecycle(tmp_path)
    old = candidate()
    instance.record_use((old.target,), used_at=NOW)
    recreated = replace(
        old,
        target=MemoryRecallTarget(old.uri, 1, NOW + timedelta(days=1)),
        updated_at=NOW + timedelta(days=1),
    )
    ranking = instance.rank((recreated,), now=NOW + timedelta(days=1))[0]
    assert ranking.state.useful_recall_count == 0
    assert ranking.temperature is MemoryTemperature.WARM


def test_store_serializes_concurrent_actual_use_updates_without_lost_counts(tmp_path: Path) -> None:
    config = MemoryRecallLifecycleConfig(sqlite_timeout_seconds=10)
    store = SQLiteMemoryRecallLifecycleStore(tmp_path / "recall.sqlite3", config=config)
    item = candidate()
    with ThreadPoolExecutor(max_workers=8) as executor:
        states = tuple(executor.map(lambda _: store.record_use((item.target,), used_at=NOW)[0], range(32)))
    persisted = store.read_many((item.uri,))[0]
    assert persisted.useful_recall_count == 32
    assert persisted.version == 32
    assert {state.version for state in states} == set(range(1, 33))


def test_lowered_count_cap_never_makes_actual_use_count_go_backwards(tmp_path: Path) -> None:
    path = tmp_path / "recall.sqlite3"
    high = MemoryRecallLifecycleConfig(max_useful_recall_count=10)
    item = candidate()
    store = SQLiteMemoryRecallLifecycleStore(path, config=high)
    for index in range(6):
        store.record_use((item.target,), used_at=NOW + timedelta(seconds=index))
    lowered = SQLiteMemoryRecallLifecycleStore(
        path,
        config=MemoryRecallLifecycleConfig(max_useful_recall_count=5),
    )
    state = lowered.record_use((item.target,), used_at=NOW + timedelta(seconds=10))[0]
    assert state.useful_recall_count == 6


def test_store_rejects_conflicting_targets_oversized_batches_and_old_schema(tmp_path: Path) -> None:
    config = MemoryRecallLifecycleConfig(max_batch_size=1)
    store = SQLiteMemoryRecallLifecycleStore(tmp_path / "recall.sqlite3", config=config)
    first = candidate(suffix="one")
    second = candidate(suffix="two")
    with pytest.raises(ValueError, match="max_batch_size"):
        store.read_many((first.uri, second.uri))
    conflict_store = SQLiteMemoryRecallLifecycleStore(
        tmp_path / "conflict.sqlite3",
        config=MemoryRecallLifecycleConfig(max_batch_size=2),
    )
    with pytest.raises(ValueError, match="conflict"):
        conflict_store.record_use(
            (first.target, MemoryRecallTarget(first.uri, 2, first.target.document_created_at)),
            used_at=NOW,
        )
    invalid_path = tmp_path / "invalid.sqlite3"
    with closing(sqlite3.connect(invalid_path)) as connection:
        connection.execute("CREATE TABLE memory_recall_lifecycle (uri TEXT PRIMARY KEY)")
    with pytest.raises(MemoryRecallLifecycleError, match="schema is incompatible"):
        SQLiteMemoryRecallLifecycleStore(invalid_path)


def test_store_whose_table_differs_from_the_current_one_fails_on_open_and_names_the_file(tmp_path: Path) -> None:
    stale_path = tmp_path / "recall.sqlite3"
    with closing(sqlite3.connect(stale_path)) as connection:
        connection.execute(
            """
            CREATE TABLE memory_recall_lifecycle (
                uri TEXT PRIMARY KEY,
                document_revision INTEGER NOT NULL CHECK(document_revision > 0),
                document_created_at TEXT NOT NULL,
                useful_recall_count INTEGER NOT NULL CHECK(useful_recall_count >= 0),
                last_useful_recall_at TEXT,
                lifecycle_activity_at TEXT,
                cold2_probe_count INTEGER NOT NULL CHECK(cold2_probe_count >= 0),
                last_cold2_probe_at TEXT,
                compacted_at TEXT,
                retire_candidate_at TEXT,
                retired_at TEXT,
                version INTEGER NOT NULL CHECK(version > 0),
                CHECK((useful_recall_count = 0) = (last_useful_recall_at IS NULL)),
                CHECK((cold2_probe_count = 0) = (last_cold2_probe_at IS NULL)),
                CHECK(retire_candidate_at IS NULL OR compacted_at IS NOT NULL),
                CHECK(retired_at IS NULL OR retire_candidate_at IS NOT NULL)
            )
            """
        )
        connection.commit()
    before = stale_path.read_bytes()

    with pytest.raises(MemoryRecallLifecycleError) as raised:
        SQLiteMemoryRecallLifecycleStore(stale_path)

    assert str(raised.value) == f"memory recall lifecycle store schema is incompatible: {stale_path}"
    assert stale_path.read_bytes() == before


def test_disabled_lifecycle_neither_reads_nor_writes_store() -> None:
    class UnusedStore:
        def __getattr__(self, _name):
            def fail(*_args, **_kwargs):
                raise AssertionError("disabled lifecycle touched its store")

            return fail

    instance = MemoryRecallLifecycle(UnusedStore(), config=MemoryRecallLifecycleConfig(enabled=False))
    item = candidate()
    ranking = instance.rank((item,), now=NOW)[0]
    assert ranking.hotness is None
    assert ranking.temperature is None
    assert instance.record_use((item.target,), used_at=NOW) == ()
    assert (
        instance.rebind_relation_revision(
            item.uri, created_at=item.target.document_created_at, from_revision=1, to_revision=2
        )
        is None
    )
    assert instance.forget((item.uri,)) == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"ranking_alpha": 0.5},
        {"cold2_threshold": 0},
        {"cold2_threshold": 0.2, "cold1_threshold": 0.2},
        {"cold1_threshold": 0.61, "hot_threshold": 0.6},
        {"hot_threshold": 2 / 3},
        {"tool_half_life_days": 0},
        {"profile_retire_days": 0},
        {"cold2_probe_limit": 1},
        {"retire_candidate_grace_days": 0},
        {"max_cold2_probes_per_search": 1},
        {"sqlite_timeout_seconds": 61},
    ],
)
def test_lifecycle_config_rejects_invalid_policy(changes: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        MemoryRecallLifecycleConfig(**changes)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("column", "bad", "message"),
    [
        ("version", "x", "memory recall state version must be non-negative"),
        ("document_revision", 2.5, "memory recall state document_revision must be non-negative"),
        ("document_revision", "two", "memory recall state document_revision must be non-negative"),
    ],
)
def test_store_rejects_wrongly_typed_count_columns_read_back_from_sqlite(
    tmp_path: Path, column: str, bad: object, message: str
) -> None:
    """SQLite 行里类型错的计数列在行解码器就被拒（W16：类型检查在边界）。"""

    path = tmp_path / "recall.sqlite3"
    store = SQLiteMemoryRecallLifecycleStore(path)
    item = candidate()
    store.record_use((item.target,), used_at=NOW)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(f"UPDATE memory_recall_lifecycle SET {column} = ?", (bad,))
        connection.commit()

    with pytest.raises(MemoryRecallLifecycleError, match="failed to read memory recall lifecycle state") as raised:
        store.read_many((item.uri,))
    assert message in str(raised.value.__cause__)


def test_rebind_relation_revision_is_safe_when_uninitialized_or_mismatched_and_preserves_lifecycle(
    tmp_path: Path,
) -> None:
    item = candidate(updated_at=NOW - timedelta(days=30), revision=2)
    uninit_path = tmp_path / "never_created.sqlite3"
    uninit_store = SQLiteMemoryRecallLifecycleStore(uninit_path, initialize=False)
    uninit_lifecycle = MemoryRecallLifecycle(uninit_store)
    assert (
        uninit_lifecycle.rebind_relation_revision(
            item.uri, created_at=item.target.document_created_at, from_revision=2, to_revision=3
        )
        is None
    )
    assert not uninit_path.exists()

    empty_db_path = tmp_path / "empty_no_table.sqlite3"
    with closing(sqlite3.connect(empty_db_path)) as connection:
        connection.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
        connection.commit()
    empty_store = SQLiteMemoryRecallLifecycleStore(empty_db_path, initialize=False)
    assert (
        empty_store.rebind_relation_revision(
            item.uri, created_at=item.target.document_created_at, from_revision=2, to_revision=3
        )
        is None
    )

    instance = lifecycle(tmp_path)
    # 尚未有行记录 -> 返回 None
    assert (
        instance.rebind_relation_revision(
            item.uri, created_at=item.target.document_created_at, from_revision=2, to_revision=3
        )
        is None
    )

    used_at = NOW - timedelta(days=25)
    compacted_at = NOW - timedelta(days=10)
    candidate_at = NOW - timedelta(days=5)
    retired_at = NOW - timedelta(days=1)
    used = instance.record_use((item.target,), used_at=used_at)[0]
    compacted = instance.mark_compacted(
        item.target,
        lifecycle_activity_at=used_at,
        compacted_at=compacted_at,
        expected_version=used.version,
    )
    cand_state = instance.mark_retire_candidate(
        item.target,
        marked_at=candidate_at,
        expected_version=compacted.version,
    )
    retired = instance.mark_retired(
        item.target,
        retired_at=retired_at,
        expected_version=cand_state.version,
    )

    # revision / created_at 不匹配 -> 原行不受影响
    assert (
        instance.rebind_relation_revision(
            item.uri, created_at=item.target.document_created_at, from_revision=1, to_revision=3
        )
        is None
    )
    assert (
        instance.rebind_relation_revision(
            item.uri,
            created_at=item.target.document_created_at + timedelta(seconds=1),
            from_revision=2,
            to_revision=3,
        )
        is None
    )
    assert instance.store.read_many((item.uri,))[0] == retired

    # 精确匹配 -> 仅推进 document_revision 与 version，严格保留全部 6 个冷热/压缩/退休字段
    rebound = instance.rebind_relation_revision(
        item.uri,
        created_at=item.target.document_created_at,
        from_revision=2,
        to_revision=3,
    )
    assert rebound is not None
    assert rebound.document_revision == 3
    assert rebound.version == retired.version + 1
    assert rebound.useful_recall_count == retired.useful_recall_count == 1
    assert rebound.last_useful_recall_at == used_at
    assert rebound.lifecycle_activity_at == used_at
    assert rebound.compacted_at == compacted_at
    assert rebound.retire_candidate_at == candidate_at
    assert rebound.retired_at == retired_at
    assert instance.store.read_many((item.uri,))[0] == rebound
