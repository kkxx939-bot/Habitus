"""助手查记忆：清单 → 挑 → 找 → 判，三处来源、总时间上限、记账退路、模型不可用只给档案。"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior import BehaviorKind, BehaviorTree
from habitus.behavior.tree.writer import BehaviorDocumentWriter
from habitus.foundation.observability import ObservationEvent
from habitus.infrastructure.tree.metadata import DocumentMetadata
from habitus.memory.conversation import ConversationAddress, ConversationSummaryMatch, summary_reference
from habitus.memory.model import MemoryAddress, MemoryKind, MemoryLevel
from habitus.memory.recall import (
    MemoryRecallLifecycle,
    MemoryRecallLifecycleConfig,
    MemoryRecallTarget,
    SQLiteMemoryRecallLifecycleStore,
)
from habitus.memory.retrieval import (
    BehaviorRecord,
    BehaviorRecordBatch,
    ConversationSearchContext,
    MemoryCatalogReader,
    MemorySearchDegradationStage,
    MemorySearchServiceConfig,
    NoBehaviorRecords,
    SearchService,
)
from habitus.memory.retrieval.steps import SearchSteps
from habitus.memory.semantic import MemorySemanticConfig, MemorySemanticRefresher
from habitus.memory.snapshot import MemorySnapshotReader
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI
from habitus.model_client import ModelCircuitOpenError, ModelErrorKind, ModelStructuredOutputError
from habitus.pre.conversation import ConversationMessage, ConversationMessageRole
from habitus.runtime.behavior_records import BehaviorTreeRecords
from tests.helpers import codec, registry, segment_summary
from tests.lock_store import ProcessLocalLockStore
from tests.unit.behavior.tree_payloads import DAY, gap_payload, local, occurrence_payload

CST = timezone(timedelta(hours=8))
NOW = datetime(2026, 8, 20, 4, 0, tzinfo=UTC)
PROFILE_URI = MemoryURI.from_address(MemoryAddress.profile())


@dataclass
class _Response:
    value: object


@dataclass
class ScriptedClient:
    """按顺序回答"挑"与"判"；每次记下提示词。``delay`` 让某一步慢下来，``error`` 让它失败。"""

    answers: list[object]
    prompts: list[tuple[str, str]] = field(default_factory=list)
    delays: dict[int, float] = field(default_factory=dict)
    error: BaseException | None = None

    async def complete_json_async(self, request, *, schema, name, validator, context):  # type: ignore[no-untyped-def]
        index = len(self.prompts)
        self.prompts.append((name, request.messages[-1].content))
        if self.error is not None:
            raise self.error
        if index in self.delays:
            await asyncio.sleep(self.delays[index])
        return _Response(validator(self.answers[index]))


def pick(read=(), card_keywords=(), records=None, summaries=None) -> dict[str, object]:  # type: ignore[no-untyped-def]
    return {"read": list(read), "card_keywords": list(card_keywords), "records": records, "summaries": summaries}


def judge(use, *, enough: bool = True, last: bool = False, following=None) -> dict[str, object]:  # type: ignore[no-untyped-def]
    value: dict[str, object] = {"enough": enough, "use": list(use)}
    if not last:
        value["next"] = following
    return value


def source(date_from: str | None = None, date_to: str | None = None, keywords=()) -> dict[str, object]:  # type: ignore[no-untyped-def]
    return {"date_from": date_from, "date_to": date_to, "keywords": list(keywords)}


@dataclass
class FakeRecords:
    records: tuple[BehaviorRecord, ...]
    failing: tuple[date, ...] = ()

    def days(self) -> tuple[date, ...]:
        return tuple(sorted({record.day for record in self.records}))

    def read_days(self, days: tuple[date, ...]) -> BehaviorRecordBatch:
        wanted = set(days) - set(self.failing)
        return BehaviorRecordBatch(
            tuple(record for record in self.records if record.day in wanted),
            tuple(sorted(set(days) & set(self.failing))),
        )


@dataclass
class FakeSummaries:
    matches: tuple[ConversationSummaryMatch, ...] = ()
    config: Any = field(default_factory=lambda: type("C", (), {"max_record_chars": 16_000})())

    def walk(self) -> tuple[ConversationSummaryMatch, ...]:
        return self.matches


@dataclass
class FakeContextReader:
    config: MemorySearchServiceConfig
    value: ConversationSearchContext | None = None

    def read(self, _address):  # type: ignore[no-untyped-def]
        if self.value is None:
            raise AssertionError("these tests search without a Conversation")
        return self.value


class Recorder:
    def __init__(self) -> None:
        self.events: list[ObservationEvent] = []

    def record(self, event: ObservationEvent) -> None:
        self.events.append(event)


def record(name: str, hour: int, *, day: date = date(2026, 3, 31), summary: str = "", goal: str = "") -> BehaviorRecord:
    started = datetime(day.year, day.month, day.day, hour, 0, tzinfo=CST)
    return BehaviorRecord(
        address=f"habitus://occurrences/session/{day:%Y/%m/%d}/{name}",
        lane="session",
        day=day,
        started_at=started,
        name=name,
        goal=goal or None,
        summary=summary or name,
        steps=(f"{name}的步骤",),
    )


@dataclass
class World:
    tree: MemoryTree
    refresher: MemorySemanticRefresher
    lifecycle: MemoryRecallLifecycle

    def put(
        self, kind: MemoryKind, fields: dict[str, object], *, updated: datetime = NOW - timedelta(days=1)
    ) -> MemoryURI:
        document = codec().build(
            kind, fields, metadata=DocumentMetadata(revision=1, created_at=updated, updated_at=updated)
        )
        self.tree.write(document)
        self.refresher.refresh_for_many((document.address,))
        return MemoryURI.from_address(document.address)

    def service(
        self,
        client: ScriptedClient,
        *,
        records=None,  # type: ignore[no-untyped-def]
        summaries=None,  # type: ignore[no-untyped-def]
        config: MemorySearchServiceConfig | None = None,
        expander=None,  # type: ignore[no-untyped-def]
        summary_use_recorder=None,  # type: ignore[no-untyped-def]
        observer: Recorder | None = None,
        catalog: MemoryCatalogReader | None = None,
        conversation_context: ConversationSearchContext | None = None,
    ) -> SearchService:
        resolved = config or MemorySearchServiceConfig()
        return SearchService(
            catalog=catalog or self.catalog(resolved),
            snapshot_reader=MemorySnapshotReader(self.tree),
            client=client,  # type: ignore[arg-type]
            recall_lifecycle=self.lifecycle,
            conversation_context=FakeContextReader(resolved, conversation_context),  # type: ignore[arg-type]
            summaries=summaries or FakeSummaries(),  # type: ignore[arg-type]
            records=records or NoBehaviorRecords(),
            zone=CST,
            config=resolved,
            cold_probe_expander=expander,
            summary_use_recorder=summary_use_recorder,
            clock=lambda: NOW,
            observer=observer,
        )

    def catalog(self, config: MemorySearchServiceConfig) -> MemoryCatalogReader:
        return MemoryCatalogReader(
            self.tree,
            registry(),
            self.lifecycle,
            max_catalog_chars=config.max_catalog_chars,
            overview_max_bytes=1_000_000,
            max_unlisted_scan=config.max_unlisted_scan,
        )


def world(tmp_path: Path, *, semantic: MemorySemanticConfig | None = None) -> World:
    from habitus.infrastructure.store.contracts import PathLock

    tree = MemoryTree(tmp_path / "memory", document_codec=codec())
    tree.initialize()
    refresher = MemorySemanticRefresher(tree, registry(), PathLock(ProcessLocalLockStore()), config=semantic)
    config = MemoryRecallLifecycleConfig()
    lifecycle = MemoryRecallLifecycle(
        SQLiteMemoryRecallLifecycleStore(tmp_path / "recall.sqlite3", config=config), config=config
    )
    return World(tree, refresher, lifecycle)


def search(service: SearchService, query: str = "问题", **kwargs: Any):  # type: ignore[no-untyped-def]
    return asyncio.run(service.search(query, **kwargs))


PREFERENCE = {"topic": "方案文档表述与结构", "content": "- 方案措辞偏正式，便于评审\n- 先写核心结论"}


# ── 卡片 ─────────────────────────────────────────────────────────────────────


def test_a_card_in_the_list_is_picked_read_handed_over_and_counted_once(tmp_path: Path) -> None:
    w = world(tmp_path)
    uri = w.put(MemoryKind.PREFERENCE, PREFERENCE)
    client = ScriptedClient([pick(read=["preferences/方案文档表述与结构.md"]), judge(["c1"])])

    result = search(w.service(client))

    assert [str(memory.uri) for memory in result.memories] == [str(uri)]
    assert "方案措辞偏正式" in result.context
    pick_prompt = client.prompts[0][1]
    assert "preferences/方案文档表述与结构.md — 方案措辞偏正式，便于评审 先写核心结论" in pick_prompt
    assert "revision" not in pick_prompt and "r1\t" not in pick_prompt  # 冷热用的版本、时间不给模型看
    (state,) = w.lifecycle.store.read_many((uri,))
    assert state.useful_recall_count == 1
    assert result.rounds == 1 and len(client.prompts) == 2


def test_reading_a_path_that_is_not_in_the_list_is_refused(tmp_path: Path) -> None:
    w = world(tmp_path)
    w.put(MemoryKind.PREFERENCE, PREFERENCE)
    client = ScriptedClient([pick(read=["preferences/不存在.md", "entities/x/y.md"]), judge([])])

    result = search(w.service(client))

    assert result.memories == ()
    assert any("清单里没有 preferences/不存在.md" in note for note in result.notes)


def test_kinds_limit_the_list_and_limit_caps_the_cards_handed_over(tmp_path: Path) -> None:
    w = world(tmp_path)
    w.put(MemoryKind.PREFERENCE, PREFERENCE)
    w.put(MemoryKind.PREFERENCE, {"topic": "通知措辞", "content": "- 通知要客气"})
    w.put(MemoryKind.ENTITY, {"category": "项目", "name": "五一拉新方案", "summary": "方案放在 plans/campaign.md。"})
    client = ScriptedClient(
        [pick(read=["preferences/方案文档表述与结构.md", "preferences/通知措辞.md"]), judge(["c1", "c2"])]
    )

    result = search(w.service(client), kinds=(MemoryKind.PREFERENCE,), limit=1)

    assert "五一拉新方案" not in client.prompts[0][1]
    assert len(result.memories) == 1


# ── 每一轮的记录 ───────────────────────────────────────────────────────────────


def test_an_answer_only_in_the_turn_records_is_found_by_date_and_keyword_in_its_own_section(tmp_path: Path) -> None:
    w = world(tmp_path)
    records = FakeRecords(
        (
            record("核对昨日广告花费与转化", 9, summary="花费 13670 元，转化 396 个"),
            record("记录体重", 7, day=date(2026, 4, 8), summary="60.8 公斤"),
        )
    )
    client = ScriptedClient([pick(records=source("2026-03-31", "2026-03-31", ["广告", "花费"])), judge(["r1"])])

    result = search(w.service(client, records=records))

    assert [item.name for item in result.records] == ["核对昨日广告花费与转化"]
    assert "【每一轮的记录】" in result.context and "13670" in result.context
    assert "60.8" not in result.context
    judge_prompt = client.prompts[1][1]
    assert "[r1] 记录 2026-03-31 09:00 核对昨日广告花费与转化" in judge_prompt


def test_with_the_behaviour_side_off_the_search_still_answers_from_the_other_sources(tmp_path: Path) -> None:
    w = world(tmp_path)
    w.put(MemoryKind.PREFERENCE, PREFERENCE)
    client = ScriptedClient(
        [pick(read=["preferences/方案文档表述与结构.md"], records=source(None, None, ["方案"])), judge(["c1"])]
    )

    result = search(w.service(client, records=NoBehaviorRecords()))

    assert result.records == () and len(result.memories) == 1
    assert result.degradations == ()


def test_a_day_that_fails_to_read_is_skipped_and_the_rest_is_returned(tmp_path: Path) -> None:
    w = world(tmp_path)
    bad = date(2026, 3, 30)
    records = FakeRecords((record("周一例会", 9, day=bad), record("核对广告", 9)), failing=(bad,))
    client = ScriptedClient([pick(records=source("2026-03-30", "2026-03-31", ["广告", "例会"])), judge(["r1"])])

    result = search(w.service(client, records=records))

    assert [item.name for item in result.records] == ["核对广告"]
    assert any("2026-03-30" in note and "没读出来" in note for note in result.notes)


def test_unwatched_gaps_are_not_records_and_continuations_are_searchable(tmp_path: Path) -> None:
    """「未观测」「没读懂」是空白（gap），不进列出和搜索；名字照常的 occurrence（含续话这类）都读得到。"""

    tree = BehaviorTree(tmp_path / "behavior-tree", lane="session")
    writer = BehaviorDocumentWriter(tree, ProcessLocalLockStore(), clock=lambda: local(23, 0))
    writer.publish(BehaviorKind.OCCURRENCE, occurrence_payload())
    writer.publish(BehaviorKind.GAP, gap_payload(gap_kind="未观测", started_at=local(21, 0), ended_at=local(21, 30)))
    source_records = BehaviorTreeRecords((tree,))

    batch = source_records.read_days(source_records.days())

    assert [item.name for item in batch.records] == ["洗了手"]
    assert batch.records[0].day == DAY and batch.records[0].address.startswith("habitus://occurrences/session/")
    w = world(tmp_path)
    client = ScriptedClient([pick(records=source(DAY.isoformat(), DAY.isoformat(), ["未观测"])), judge([])])
    result = search(w.service(client, records=source_records))
    assert result.records == ()
    assert "未观测" not in client.prompts[1][1].split("到目前为止找到的材料")[1].split("请判断")[0]


# ── 会话摘要 ──────────────────────────────────────────────────────────────────


def summary_match() -> ConversationSummaryMatch:
    summary = segment_summary()
    address = ConversationAddress(summary.conversation_id, summary.started_at.date())
    return ConversationSummaryMatch(
        summary_reference(address, summary), summary, "overview: 转写出的文字稿叫 meeting_transcript.txt"
    )


def test_an_answer_only_in_a_summary_is_found_in_the_first_round(tmp_path: Path) -> None:
    w = world(tmp_path)
    match = summary_match()
    client = ScriptedClient([pick(summaries=source(None, None, ["转写"])), judge(["s1"])])

    result = search(w.service(client, summaries=FakeSummaries((match,))))

    assert [item.reference.identity for item in result.summaries] == [match.reference.identity]
    assert result.rounds == 1 and len(client.prompts) == 2
    assert "【会话摘要】" in result.context and "meeting_transcript.txt" in result.context


def test_the_judge_is_told_the_later_material_wins_and_every_material_carries_its_time(tmp_path: Path) -> None:
    w = world(tmp_path)
    w.put(MemoryKind.PREFERENCE, PREFERENCE)
    client = ScriptedClient(
        [
            pick(read=["preferences/方案文档表述与结构.md"], summaries=source(None, None, ["转写"])),
            judge(["c1", "s1"]),
        ]
    )

    search(w.service(client, summaries=FakeSummaries((summary_match(),))))

    judge_prompt = client.prompts[1][1]
    assert "以时间更晚的为准" in judge_prompt
    assert "（更新于 2026-08-19 12:00）" in judge_prompt
    assert "会话摘要（2026-07-01 16:00 到" in judge_prompt


def test_a_second_round_follows_the_judge_and_the_last_judge_cannot_ask_again(tmp_path: Path) -> None:
    w = world(tmp_path)
    records = FakeRecords((record("核对广告", 9),))
    client = ScriptedClient(
        [
            pick(),
            judge([], enough=False, following=pick(records=source(None, None, ["广告"]))),
            judge(["r1"], last=True),
        ]
    )

    result = search(w.service(client, records=records))

    assert result.rounds == 2 and len(client.prompts) == 3
    assert "最后一次可以再找" in client.prompts[1][1] and "已经不能再找了" in client.prompts[2][1]
    assert [item.name for item in result.records] == ["核对广告"]


# ── 时间上限与记账 ────────────────────────────────────────────────────────────


def test_at_the_time_limit_what_was_found_is_handed_over_within_the_limit(tmp_path: Path) -> None:
    w = world(tmp_path)
    w.put(MemoryKind.PREFERENCE, PREFERENCE)
    config = MemorySearchServiceConfig(time_limit_seconds=1.0, accounting_reserve_seconds=0.2)
    client = ScriptedClient([pick(read=["preferences/方案文档表述与结构.md"]), judge(["c1"])], delays={1: 5.0})

    started = time.monotonic()
    result = search(w.service(client, config=config))
    elapsed = time.monotonic() - started

    assert elapsed <= 1.0 + 0.15
    assert result.timed_out
    assert len(result.memories) == 1 and result.context
    assert any(item.stage is MemorySearchDegradationStage.TIME_LIMIT for item in result.degradations)


class SlowExpander:
    """记账一直拿不到锁：等过给它的时间。"""

    def __init__(self, *, hang: bool) -> None:
        self.hang = hang

    def expand_for_probe(self, document):  # type: ignore[no-untyped-def]
        return document

    async def record_context_use(self, targets, *, used_at=None, lock_wait_seconds=5.0):  # type: ignore[no-untyped-def]
        if self.hang:
            await asyncio.sleep(60)
        return type(
            "Receipt", (), {"documents": (), "rejected_uris": (), "skipped_uris": tuple(t.uri for t in targets)}
        )()


@pytest.mark.parametrize("hang", [True, False])
def test_accounting_that_cannot_get_the_lock_is_skipped_observed_and_the_cards_still_come_back(
    tmp_path: Path, hang: bool
) -> None:
    w = world(tmp_path)
    w.put(MemoryKind.PREFERENCE, PREFERENCE)
    observer = Recorder()
    config = MemorySearchServiceConfig(time_limit_seconds=1.0, accounting_reserve_seconds=0.3)
    client = ScriptedClient([pick(read=["preferences/方案文档表述与结构.md"]), judge(["c1"])])

    started = time.monotonic()
    result = search(w.service(client, config=config, expander=SlowExpander(hang=hang), observer=observer))

    assert time.monotonic() - started <= 1.0 + 0.15
    assert len(result.memories) == 1
    assert any(item.stage is MemorySearchDegradationStage.RECALL_LIFECYCLE for item in result.degradations)
    assert any(event.operation == "use_accounting" and event.attributes["skipped"] == 1 for event in observer.events)


# ── 清单读不出、模型不可用 ────────────────────────────────────────────────────


class FlakyCatalog:
    def __init__(self, inner: MemoryCatalogReader, failures: int) -> None:
        self.inner = inner
        self.tree = inner.tree
        self.failures = failures
        self.calls = 0

    def read(self, **kwargs: Any):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("memory overview cannot be read")
        return self.inner.read(**kwargs)

    def match_unlisted(self, *args: Any, **kwargs: Any):  # type: ignore[no-untyped-def]
        return self.inner.match_unlisted(*args, **kwargs)

    def match_cards(self, *args: Any, **kwargs: Any):  # type: ignore[no-untyped-def]
        return self.inner.match_cards(*args, **kwargs)


def test_an_unreadable_catalog_is_not_retried_and_the_other_sources_are_still_searched(tmp_path: Path) -> None:
    """阶段 3 去掉"提交窗口内拒读"后也去掉了为它加的短暂重试：清单读不出就读一次、照常查另外两处并说明。"""

    w = world(tmp_path)
    w.put(MemoryKind.PREFERENCE, PREFERENCE)
    config = MemorySearchServiceConfig()
    stuck = FlakyCatalog(w.catalog(config), failures=99)
    records = FakeRecords((record("核对广告", 9),))
    client = ScriptedClient([pick(records=source(None, None, ["广告"])), judge(["r1"])])
    result = search(w.service(client, config=config, catalog=stuck, records=records))  # type: ignore[arg-type]
    assert stuck.calls == 1
    assert "（没有卡片）" in client.prompts[0][1]
    assert [item.name for item in result.records] == ["核对广告"]
    assert any("清单这次读不出来" in note for note in result.notes)
    assert any(item.stage is MemorySearchDegradationStage.CATALOG for item in result.degradations)


def test_search_answers_normally_while_a_memory_job_is_writing(tmp_path: Path) -> None:
    """助手查记忆时正好有记忆任务写到一半（锁还拿着）：照常返回，没有拒读。"""

    from threading import Event, Thread

    from habitus.infrastructure.store.contracts import PathLock
    from habitus.memory.tree import MemoryDocumentLockKeyspace

    w = world(tmp_path)
    uri = w.put(MemoryKind.PREFERENCE, PREFERENCE)
    lock = PathLock(ProcessLocalLockStore())
    held, release = Event(), Event()

    def hold_the_card_lock() -> None:
        with lock.acquire(MemoryDocumentLockKeyspace(w.tree.root).key(uri), ttl_seconds=30):
            held.set()
            release.wait(timeout=5)

    writer = Thread(target=hold_the_card_lock)
    writer.start()
    assert held.wait(timeout=5)
    try:
        client = ScriptedClient([pick(read=["preferences/方案文档表述与结构.md"]), judge(["c1"])])
        result = search(w.service(client))
    finally:
        release.set()
        writer.join(timeout=5)
    assert [memory.uri for memory in result.memories] == [uri]
    assert not any(item.stage is MemorySearchDegradationStage.CATALOG for item in result.degradations)


def test_one_hop_expansion_skips_dangling_and_one_sided_relations_with_a_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """检索补一跳这条读路径：指向不存在文件的、对方没记另一边的关联跳过并记日志，好的那条照常带出。"""

    import logging

    from habitus.memory.document import MemoryLinkType, MemoryStoredLink

    w = world(tmp_path)
    seed = MemoryURI.parse("habitus://preferences/方案文档表述与结构.md")
    good = MemoryURI.parse("habitus://entities/项目/habitus.md")
    one_sided = MemoryURI.parse("habitus://entities/项目/看板.md")
    ghost = MemoryURI.parse("habitus://entities/项目/已删.md")
    links = tuple(
        sorted(
            (MemoryStoredLink(seed, target, MemoryLinkType.BELONGS_TO) for target in (good, one_sided, ghost)),
            key=lambda item: item.identity,
        )
    )
    meta = DocumentMetadata(revision=1, created_at=NOW - timedelta(days=1), updated_at=NOW - timedelta(days=1))
    w.tree.write(codec().build(MemoryKind.PREFERENCE, PREFERENCE, metadata=meta, links=links))
    w.tree.write(
        codec().build(
            MemoryKind.ENTITY,
            {"category": "项目", "name": "Habitus", "summary": "记忆系统。"},
            metadata=meta,
            backlinks=(MemoryStoredLink(seed, good, MemoryLinkType.BELONGS_TO),),
        )
    )
    w.tree.write(
        codec().build(MemoryKind.ENTITY, {"category": "项目", "name": "看板", "summary": "看板。"}, metadata=meta)
    )
    w.refresher.rebuild()
    client = ScriptedClient([pick(read=["preferences/方案文档表述与结构.md"]), judge(["c1"])])

    with caplog.at_level(logging.WARNING):
        result = search(w.service(client))

    assert [memory.uri for memory in result.memories][:1] == [seed]
    related = [item.relation.to_uri for memory in result.memories for item in memory.related]
    assert good in related and one_sided not in related and ghost not in related
    assert "missing L2 document" in caplog.text and "one-sided memory relation" in caplog.text


def test_with_the_model_breaker_open_only_the_profile_comes_back_with_the_reason(tmp_path: Path) -> None:
    w = world(tmp_path)
    w.put(MemoryKind.PROFILE, {"content": "- 用户是产品经理"})
    w.put(MemoryKind.PREFERENCE, PREFERENCE)
    error = ModelCircuitOpenError("open", opened_by=ModelErrorKind.QUOTA, retry_after_seconds=60.0)
    client = ScriptedClient([], error=error)

    result = search(w.service(client, records=FakeRecords((record("核对广告", 9),))))

    assert [memory.uri for memory in result.memories] == [PROFILE_URI]
    assert result.records == () and result.summaries == ()
    assert "额度或余额用完了" in result.notes[0] and "只交出了档案" in result.notes[0]
    assert "额度或余额用完了" in result.context
    assert any(item.stage is MemorySearchDegradationStage.PICK for item in result.degradations)


# ── 冷热 ─────────────────────────────────────────────────────────────────────


def test_the_coldest_cards_are_listed_apart_by_name_one_per_search_and_warm_up_once_used(tmp_path: Path) -> None:
    w = world(tmp_path)
    old = NOW - timedelta(days=400)
    w.put(MemoryKind.ENTITY, {"category": "人", "name": "老王", "summary": "老王是前同事。"}, updated=old)
    w.put(MemoryKind.ENTITY, {"category": "人", "name": "老李", "summary": "老李是房东。"}, updated=old)
    client = ScriptedClient([pick(read=["entities/人/老王.md", "entities/人/老李.md"]), judge(["c1", "c2"])])

    result = search(w.service(client))

    pick_prompt = client.prompts[0][1]
    cold_section = pick_prompt.split("## 很久没用到的卡片")[1]
    assert "- entities/人/老王.md\n" in cold_section + "\n" and "老王是前同事" not in pick_prompt
    assert len(result.memories) == 1  # 最冷那一组每次最多一张
    picked = result.memories[0].uri
    client = ScriptedClient([pick(), judge([])])
    search(w.service(client))
    normal = client.prompts[0][1].split("## 很久没用到的卡片")[0]
    assert str(picked).removeprefix("habitus://") in normal  # 用过一次回暖，回到普通清单


# ── 目录超出清单上限 ──────────────────────────────────────────────────────────


def test_a_directory_over_the_list_bound_says_how_many_are_missing_and_keywords_find_them(tmp_path: Path) -> None:
    w = world(tmp_path, semantic=MemorySemanticConfig(max_direct_entries=2))
    w.put(
        MemoryKind.PREFERENCE, {"topic": "最早的主题", "content": "- 早早定下的习惯"}, updated=NOW - timedelta(days=3)
    )
    w.put(MemoryKind.PREFERENCE, {"topic": "中间的主题", "content": "- 中间"}, updated=NOW - timedelta(days=2))
    w.put(MemoryKind.PREFERENCE, {"topic": "最新的主题", "content": "- 最新"}, updated=NOW - timedelta(days=1))
    overview = w.tree.read_layer(MemoryURI.parse("habitus://preferences").to_directory(), MemoryLevel.OVERVIEW)
    assert "（还有 1 张卡片没有列出）" in overview and "最早的主题" not in overview

    client = ScriptedClient([pick(card_keywords=["习惯"]), judge(["c1"])])
    result = search(w.service(client))

    assert "还有 1 张卡片没有列出" in client.prompts[0][1]
    assert [str(memory.uri) for memory in result.memories] == ["habitus://preferences/最早的主题.md"]


def test_a_card_written_without_refreshing_its_overview_appears_after_the_maintenance_rebuild(tmp_path: Path) -> None:
    w = world(tmp_path)
    w.put(MemoryKind.PREFERENCE, PREFERENCE)
    later = codec().build(
        MemoryKind.PREFERENCE,
        {"topic": "通知措辞", "content": "- 通知要客气"},
        metadata=DocumentMetadata(revision=1, created_at=NOW, updated_at=NOW),
    )
    w.tree.write(later)  # 写完卡片、刷概览之前进程没了

    client = ScriptedClient([pick(), judge([])])
    search(w.service(client))
    assert "通知措辞" not in client.prompts[0][1]

    w.refresher.rebuild()
    client = ScriptedClient([pick(), judge([])])
    search(w.service(client))
    assert "preferences/通知措辞.md — 通知要客气" in client.prompts[0][1]


def test_search_config_keeps_the_accounting_reserve_inside_the_time_limit() -> None:
    with pytest.raises(ValueError, match="accounting reserve"):
        MemorySearchServiceConfig(time_limit_seconds=1.0, accounting_reserve_seconds=1.0)
    assert MemorySearchServiceConfig().time_limit_seconds < 15.0  # 插件单个请求 15 秒就断


# ── codex 复核后补的几条 ──────────────────────────────────────────────────────


class FailingSecondCall(ScriptedClient):
    """ "挑"照常答，"判"那一步模型不可用。"""

    async def complete_json_async(self, request, *, schema, name, validator, context):  # type: ignore[no-untyped-def]
        if self.prompts:
            self.prompts.append((name, request.messages[-1].content))
            raise ModelCircuitOpenError("open", opened_by=ModelErrorKind.SERVICE, retry_after_seconds=30.0)
        return await super().complete_json_async(
            request, schema=schema, name=name, validator=validator, context=context
        )


def test_a_model_failure_at_the_judge_step_also_hands_over_only_the_profile(tmp_path: Path) -> None:
    w = world(tmp_path)
    w.put(MemoryKind.PROFILE, {"content": "- 用户是产品经理"})
    w.put(MemoryKind.PREFERENCE, PREFERENCE)
    client = FailingSecondCall([pick(read=["preferences/方案文档表述与结构.md"], records=source(None, None, ["广告"]))])

    result = search(w.service(client, records=FakeRecords((record("核对广告", 9),))))

    assert [memory.uri for memory in result.memories] == [PROFILE_URI]
    assert result.records == ()
    assert "只交出了档案" in result.notes[-1]
    assert any(item.stage is MemorySearchDegradationStage.JUDGE for item in result.degradations)


def test_reading_the_profile_after_the_model_failed_stays_within_the_time_limit(tmp_path: Path) -> None:
    w = world(tmp_path)
    w.put(MemoryKind.PROFILE, {"content": "- 用户是产品经理"})
    config = MemorySearchServiceConfig(time_limit_seconds=1.0, accounting_reserve_seconds=0.2)
    service = w.service(ScriptedClient([], error=RuntimeError("down")), config=config)
    slow = service.snapshot_reader.read

    def stuck(uri):  # type: ignore[no-untyped-def]
        time.sleep(3)
        return slow(uri)

    service.snapshot_reader.read = stuck  # type: ignore[method-assign]

    async def timed():  # type: ignore[no-untyped-def]
        # 在协程里量：asyncio.run 收尾时还会等那个仍在睡的线程，那不是查询本身的耗时
        started = time.monotonic()
        result = await service.search("问题")
        return result, time.monotonic() - started

    result, elapsed = asyncio.run(timed())
    assert elapsed <= 1.0 + 0.15
    assert result.memories == ()


def test_keyword_matches_among_unlisted_cards_skip_retired_ones_and_count_cold_ones_once(tmp_path: Path) -> None:
    w = world(tmp_path, semantic=MemorySemanticConfig(max_direct_entries=1))
    old = NOW - timedelta(days=500)
    w.put(MemoryKind.PREFERENCE, {"topic": "习惯甲", "content": "- 早年的习惯甲"}, updated=old)
    w.put(MemoryKind.PREFERENCE, {"topic": "习惯乙", "content": "- 早年的习惯乙"}, updated=old - timedelta(days=1))
    retired = w.put(
        MemoryKind.PREFERENCE, {"topic": "习惯丙", "content": "- 早年的习惯丙"}, updated=old - timedelta(days=2)
    )
    w.put(MemoryKind.PREFERENCE, {"topic": "最新", "content": "- 最新"}, updated=NOW - timedelta(days=1))
    target = MemoryRecallTarget(retired, 1, old - timedelta(days=2))
    w.lifecycle.store.mark_retire_candidate(target, marked_at=NOW - timedelta(days=40), expected_version=0)
    w.lifecycle.store.mark_retired(target, retired_at=NOW - timedelta(days=1), expected_version=1)
    client = ScriptedClient([pick(card_keywords=["习惯"]), judge(["c1", "c2"])])

    result = search(w.service(client))

    assert len(result.memories) == 1  # 三张都命中关键词：退休的不读，两张最冷的只读一张
    assert result.memories[0].uri != retired


def test_a_request_without_dates_or_keywords_lists_the_latest_records_and_summaries(tmp_path: Path) -> None:
    w = world(tmp_path)
    records = FakeRecords(
        tuple(record(f"事{index}", 9, day=date(2026, 3, 1) + timedelta(days=index)) for index in range(100))
    )
    config = MemorySearchServiceConfig(max_record_list=5)
    client = ScriptedClient([pick(records=source(), summaries=source()), judge([], last=False)])

    search(w.service(client, records=records, summaries=FakeSummaries((summary_match(),)), config=config))

    materials = client.prompts[1][1].split("到目前为止找到的材料")[1]
    assert "事99" in materials and "事95" in materials and "事94" not in materials
    assert "会话摘要（" in materials


def test_the_coldest_group_stays_within_the_list_character_bound(tmp_path: Path) -> None:
    w = world(tmp_path)
    old = NOW - timedelta(days=500)
    for index in range(80):
        w.put(
            MemoryKind.ENTITY,
            {"category": "人", "name": f"很久以前认识的人{index:02d}", "summary": "前同事。"},
            updated=old,
        )
    config = MemorySearchServiceConfig(max_catalog_chars=1_024)
    catalog = w.catalog(config).read(kinds=(), now=NOW, on_recall_failure=lambda _error: None)

    assert len(catalog.render()) <= config.max_catalog_chars
    assert catalog.cold and catalog.unlisted_count == 80 - len(catalog.cold)


def test_keyword_ties_in_turn_records_put_the_newer_first_and_keep_the_newer_under_the_limit() -> None:
    """用户 2026-11-23 定：命中词数相同时近的在前，超过条数上限留下的是近的；命中词更多的仍排最前。"""

    from habitus.memory.retrieval.records import search_records

    records = tuple(record(f"周报{index}", 9, day=date(2026, 3, 1) + timedelta(days=index)) for index in range(6))
    best = record("周报总结", 9, day=date(2026, 3, 1), summary="周报 总结")

    hits, total = search_records((*records, best), ("周报", "总结"), limit=3)

    assert total == 7
    assert [item.name for item in hits] == ["周报总结", "周报5", "周报4"]


def test_keyword_ties_in_summaries_put_the_newer_first(tmp_path: Path) -> None:
    from dataclasses import replace

    w = world(tmp_path)
    base = summary_match()
    matches = []
    for index, day in enumerate((5, 20, 12)):
        shift = timedelta(days=day)
        summary = replace(
            base.summary,
            segment_id=f"segment-{index}",
            started_at=base.summary.started_at + shift,
            ended_at=base.summary.ended_at + shift,
            generated_at=base.summary.generated_at + shift,
        )
        address = ConversationAddress(summary.conversation_id, summary.started_at.date())
        matches.append(ConversationSummaryMatch(summary_reference(address, summary), summary, base.content))
    config = MemorySearchServiceConfig(max_summary_hits=2)
    client = ScriptedClient([pick(summaries=source(None, None, ["转写"])), judge([], last=False)])

    search(w.service(client, summaries=FakeSummaries(tuple(matches)), config=config))

    materials = client.prompts[1][1].split("到目前为止找到的材料")[1]
    days = [f"{(base.summary.started_at + timedelta(days=day)).astimezone(CST):%Y-%m-%d}" for day in (20, 12, 5)]
    assert materials.index(days[0]) < materials.index(days[1]) and days[2] not in materials


# ── BUG-05 回归：拼装预算与第 2 轮过期 used ──────────────────────────────────


def _recent_messages(count: int, chars_each: int) -> tuple[ConversationMessage, ...]:
    return tuple(
        ConversationMessage(
            message_id=f"msg-{index + 1}",
            sequence=index + 1,
            role=ConversationMessageRole.PROMPT if index % 2 == 0 else ConversationMessageRole.COMPLETION,
            content=f'消息{index}："引用"与\n换行 ' + ("近" * chars_each),
            occurred_at=NOW - timedelta(minutes=count - index),
        )
        for index in range(count)
    )


def test_full_size_materials_catalog_summary_and_five_recent_messages_stay_within_max_prompt_chars(
    tmp_path: Path,
) -> None:
    """BUG-05① 回归：大材料 + 大清单 + 30k 摘要 + 5 条 4k recent_messages + 5k 问题拼装时，
    按 max_prompt_chars 动态分配预算，不撞本地 ValueError，也不把已查到的记忆误扔为 profile_only。"""

    from dataclasses import replace

    w = world(tmp_path)
    w.put(MemoryKind.PROFILE, {"content": "- 用户是产品经理"})
    target_uri = w.put(MemoryKind.PREFERENCE, {"topic": "关键偏好", "content": "- 核心结论优先\n" + ("细" * 5_500)})
    extra_uri = w.put(MemoryKind.PREFERENCE, {"topic": "补充偏好", "content": "- 补充条款\n" + ("补" * 5_500)})
    # 铺满接近 40k 的目录清单
    for index in range(260):
        w.put(
            MemoryKind.PREFERENCE,
            {"topic": f"目录项{index:03d}", "content": "- " + ("明" * 130)},
            updated=NOW - timedelta(days=2, minutes=index),
        )
    large_records = FakeRecords(
        tuple(
            record(
                f"大记录{index:02d}", 9, day=date(2026, 3, 1) + timedelta(days=index), summary="广告 " + ("录" * 3_500)
            )
            for index in range(15)
        )
    )
    base_summary = summary_match()
    large_summaries = FakeSummaries(
        tuple(
            ConversationSummaryMatch(
                summary_reference(
                    ConversationAddress(base_summary.summary.conversation_id, base_summary.summary.started_at.date()),
                    replace(base_summary.summary, segment_id=f"big-seg-{index}"),
                ),
                replace(base_summary.summary, segment_id=f"big-seg-{index}"),
                "转写 " + ("摘" * 15_500),
            )
            for index in range(5)
        )
    )
    context = ConversationSearchContext(
        conversation_id="conv-1",
        summary_context='{"overview":"' + ("摘" * 29_500) + '"}',
        recent_messages=_recent_messages(5, 3_950),
    )
    config = MemorySearchServiceConfig()
    client = ScriptedClient(
        [
            pick(
                read=["preferences/关键偏好.md", "preferences/补充偏好.md"],
                records=source(None, None, ["广告"]),
                summaries=source(None, None, ["转写"]),
            ),
            judge(["c1", "c2", "r1"]),
        ]
    )
    query = "请帮我查一下那份偏好" + ("问" * 4_900)

    result = search(
        w.service(
            client,
            records=large_records,
            summaries=large_summaries,
            config=config,
            conversation_context=context,
        ),
        query=query,
        conversation=ConversationAddress("conv-1", NOW.date()),
    )

    assert len(client.prompts) == 2
    assert all(len(prompt) <= config.max_prompt_chars for _name, prompt in client.prompts)
    # 验证 judge 阶段确实触发了动态材料裁切（否则 120k 材料 + 40k 清单 + 55k 对话 + 5k 问题会超 200k）
    assert "（后面的材料超出上限，没有给出）" in client.prompts[1][1]
    assert result.degradations == ()
    assert [memory.uri for memory in result.memories] == [target_uri, extra_uri]
    assert len(result.records) == 1
    assert "核心结论优先" in result.context


def test_tight_prompt_budget_keeps_valid_conversation_json_in_pick_and_judge() -> None:
    """即使对话上下文因 JSON 转义膨胀或预算很紧，pick 与 judge 都会严守 max_prompt_chars 且保持合法 JSON。"""

    import json

    config = MemorySearchServiceConfig(
        max_prompt_chars=2_048,
        max_catalog_chars=1_024,
        max_material_chars=1_024,
        max_summary_context_chars=1_500,
        max_recent_messages=5,
        max_recent_message_chars=500,
    )
    client = ScriptedClient([pick(), judge(["c1"], last=True)])
    steps = SearchSteps(client, config=config)  # type: ignore[arg-type]
    context = ConversationSearchContext(
        conversation_id="conv-tight",
        summary_context='"' * 1_400,
        recent_messages=_recent_messages(5, 450),
    )

    asyncio.run(steps.pick(background="背景", query="问题", catalog="清" * 1_000, context=context))
    asyncio.run(
        steps.judge(
            background="背景",
            query="问题",
            catalog="清" * 1_000,
            context=context,
            materials="[c1] 卡片\n" + ("材" * 1_000),
            last=True,
        )
    )

    for _name, prompt in client.prompts:
        assert len(prompt) <= config.max_prompt_chars
        if "当前这段对话" in prompt:
            raw_json = prompt.split(
                "当前这段对话（只用来弄清问题里“那个”“上次那份”指的是什么，不是要查的资料）：\n", 1
            )[1].split("\n\n记忆卡片清单：", 1)[0]
            decoded = json.loads(raw_json)
            assert set(decoded) == {"recent_messages", "summary"}


def test_local_judge_exception_does_not_discard_already_gathered_materials_as_profile_only(tmp_path: Path) -> None:
    """BUG-05① 兜底：已查到有效材料后，若 judge 出现非“模型不可用”的局部异常，不得扔掉材料回退到 profile_only。"""

    class LocalJudgeFailure(ScriptedClient):
        async def complete_json_async(self, request, *, schema, name, validator, context):  # type: ignore[no-untyped-def]
            if self.prompts:
                self.prompts.append((name, request.messages[-1].content))
                raise ModelStructuredOutputError("malformed verdict")
            return await super().complete_json_async(
                request, schema=schema, name=name, validator=validator, context=context
            )

    w = world(tmp_path)
    w.put(MemoryKind.PROFILE, {"content": "- 用户是产品经理"})
    pref_uri = w.put(MemoryKind.PREFERENCE, PREFERENCE)
    records = FakeRecords((record("核对广告", 9),))
    client = LocalJudgeFailure([pick(read=["preferences/方案文档表述与结构.md"], records=source(None, None, ["广告"]))])

    result = search(w.service(client, records=records))

    assert [memory.uri for memory in result.memories] == [pref_uri]
    assert [item.name for item in result.records] == ["核对广告"]
    assert any(item.stage is MemorySearchDegradationStage.JUDGE for item in result.degradations)
    assert not any("只交出了档案" in note for note in result.notes)


@pytest.mark.parametrize("round_one_use", [[], ["c2"]])
def test_round_two_timeout_after_round_one_enough_false_preserves_selected_and_new_materials(
    tmp_path: Path, round_one_use: list[str]
) -> None:
    """BUG-05② 回归：第 1 轮 judge 判 enough=False 并写下空或残缺 used，第 2 轮补查新卡片/记录/展开记录后
    第 2 轮 judge 超时，必须合并保留第 1 轮已选与第 2 轮新查/展开材料，不再静默丢弃。"""

    w = world(tmp_path)
    noise_uri = w.put(MemoryKind.PREFERENCE, {"topic": "无关卡片", "content": "- 无关内容"})
    kept_uri = w.put(MemoryKind.PREFERENCE, {"topic": "首轮有用", "content": "- 首轮有用线索"})
    round2_uri = w.put(MemoryKind.PREFERENCE, {"topic": "二轮目标", "content": "- 二轮真正答案"})
    records = FakeRecords(
        (
            record("按日列出的线索", 9, day=date(2026, 3, 31), summary="完整细节 9988"),
            record("二轮命中记录", 10, day=date(2026, 4, 1), summary="广告转化 500"),
        )
    )
    config = MemorySearchServiceConfig(time_limit_seconds=1.0, accounting_reserve_seconds=0.2)
    client = ScriptedClient(
        [
            pick(
                read=["preferences/无关卡片.md", "preferences/首轮有用.md"],
                records=source("2026-03-31", "2026-03-31"),
            ),
            judge(
                round_one_use,
                enough=False,
                following=pick(
                    read=["r1", "preferences/二轮目标.md"],
                    records=source("2026-04-01", "2026-04-01", ["广告"]),
                ),
            ),
            judge(["c3", "r1", "r2"], last=True),
        ],
        delays={2: 5.0},
    )

    result = search(w.service(client, records=records, config=config))

    assert result.timed_out
    assert result.rounds == 2
    returned_uris = [memory.uri for memory in result.memories]
    assert round2_uri in returned_uris
    assert noise_uri not in returned_uris
    if round_one_use:
        assert kept_uri in returned_uris
    else:
        assert kept_uri not in returned_uris
    assert {item.name for item in result.records} == {"按日列出的线索", "二轮命中记录"}
    assert "二轮真正答案" in result.context and "9988" in result.context and "500" in result.context


def test_round_two_judge_failure_merges_round_one_selected_and_round_two_new_materials(tmp_path: Path) -> None:
    """BUG-05② 回归：第 2 轮 judge 模型失败时，同样合并保留第 1 轮已选与第 2 轮新查材料，不回退 profile_only。"""

    class FailingThirdCall(ScriptedClient):
        async def complete_json_async(self, request, *, schema, name, validator, context):  # type: ignore[no-untyped-def]
            if len(self.prompts) == 2:
                self.prompts.append((name, request.messages[-1].content))
                raise ModelCircuitOpenError("open", opened_by=ModelErrorKind.SERVICE, retry_after_seconds=30.0)
            return await super().complete_json_async(
                request, schema=schema, name=name, validator=validator, context=context
            )

    w = world(tmp_path)
    w.put(MemoryKind.PROFILE, {"content": "- 用户是产品经理"})
    first_uri = w.put(MemoryKind.PREFERENCE, {"topic": "首轮有用", "content": "- 首轮线索"})
    second_uri = w.put(MemoryKind.PREFERENCE, {"topic": "二轮目标", "content": "- 二轮答案"})
    client = FailingThirdCall(
        [
            pick(read=["preferences/首轮有用.md"]),
            judge(["c1"], enough=False, following=pick(read=["preferences/二轮目标.md"])),
        ]
    )

    result = search(w.service(client))

    assert result.rounds == 2
    assert [memory.uri for memory in result.memories] == [first_uri, second_uri]
    assert any(item.stage is MemorySearchDegradationStage.JUDGE for item in result.degradations)
    assert not any("只交出了档案" in note for note in result.notes)


# ── BUG-12c/d、BUG-13、BUG-23 回归 ───────────────────────────────────────────


def test_relation_expander_skips_retired_neighbor_returns_active_and_degrades_on_store_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """BUG-12c：一跳邻居已退休时跳过不泄漏；非退休或已更新 revision 正常返回；冷热库异常时记日志安全放行。"""

    import logging

    from habitus.memory.document import MemoryLinkType, MemoryStoredLink
    from habitus.memory.retrieval.model import MemoryMatchedMemory
    from habitus.memory.retrieval.relations import RelationExpander

    w = world(tmp_path)
    old = NOW - timedelta(days=400)
    seed = MemoryURI.parse("habitus://preferences/方案文档表述与结构.md")
    retired_uri = MemoryURI.parse("habitus://entities/项目/已退休项目.md")
    active_uri = MemoryURI.parse("habitus://entities/项目/活跃项目.md")
    revived_uri = MemoryURI.parse("habitus://entities/项目/复活项目.md")
    links = tuple(
        sorted(
            (
                MemoryStoredLink(seed, target, MemoryLinkType.BELONGS_TO)
                for target in (retired_uri, active_uri, revived_uri)
            ),
            key=lambda item: item.identity,
        )
    )
    meta = DocumentMetadata(revision=1, created_at=old, updated_at=old)
    revived_meta = DocumentMetadata(revision=2, created_at=old, updated_at=NOW - timedelta(days=1))
    seed_doc = codec().build(MemoryKind.PREFERENCE, PREFERENCE, metadata=meta, links=links)
    w.tree.write(seed_doc)
    w.tree.write(
        codec().build(
            MemoryKind.ENTITY,
            {"category": "项目", "name": "已退休项目", "summary": "绝不应经一跳泄漏。"},
            metadata=meta,
            backlinks=(MemoryStoredLink(seed, retired_uri, MemoryLinkType.BELONGS_TO),),
        )
    )
    w.tree.write(
        codec().build(
            MemoryKind.ENTITY,
            {"category": "项目", "name": "活跃项目", "summary": "正常返回的一跳邻居。"},
            metadata=meta,
            backlinks=(MemoryStoredLink(seed, active_uri, MemoryLinkType.BELONGS_TO),),
        )
    )
    w.tree.write(
        codec().build(
            MemoryKind.ENTITY,
            {"category": "项目", "name": "复活项目", "summary": "revision 推进后不再算退休。"},
            metadata=revived_meta,
            backlinks=(MemoryStoredLink(seed, revived_uri, MemoryLinkType.BELONGS_TO),),
        )
    )
    w.refresher.rebuild()

    for uri in (retired_uri, revived_uri):
        target = MemoryRecallTarget(uri, 1, old)
        w.lifecycle.store.mark_retire_candidate(target, marked_at=NOW - timedelta(days=40), expected_version=0)
        w.lifecycle.store.mark_retired(target, retired_at=NOW - timedelta(days=1), expected_version=1)

    client = ScriptedClient([pick(read=["preferences/方案文档表述与结构.md"]), judge(["c1"])])
    result = search(w.service(client))

    related_uris = {item.relation.to_uri for memory in result.memories for item in memory.related}
    assert active_uri in related_uris
    assert revived_uri in related_uris
    assert retired_uri not in related_uris
    assert "绝不应经一跳泄漏" not in result.context

    # 冷热库读取抛异常时记 warning 并安全放行，不拖垮检索
    class BrokenStore:
        def read_many(self, _uris):  # type: ignore[no-untyped-def]
            raise RuntimeError("sqlite busy")

    broken_lifecycle = MemoryRecallLifecycle(BrokenStore(), config=MemoryRecallLifecycleConfig())  # type: ignore[arg-type]
    expander = RelationExpander(
        snapshot_reader=MemorySnapshotReader(w.tree),
        config=MemorySearchServiceConfig(),
        recall_lifecycle=broken_lifecycle,
    )
    with caplog.at_level(logging.WARNING):
        expanded = expander.expand((MemoryMatchedMemory(seed_doc),))
    degraded_uris = {item.relation.to_uri for item in expanded[0].related}
    assert degraded_uris == {retired_uri, active_uri, revived_uri}
    assert "failed to read recall lifecycle state" in caplog.text


def test_hand_over_accounts_only_for_budget_kept_cards_and_summaries(tmp_path: Path) -> None:
    """BUG-12d：max_context_chars 裁掉部分卡片或摘要时，只对实际交付的材料记账（如 8 份摘要预算容 7 份 -> 严格只记 7 份）。"""

    from dataclasses import replace

    class SummaryUseSpy:
        def __init__(self) -> None:
            self.recorded: list[tuple[Any, ...]] = []

        def record_use(self, references: tuple[Any, ...], *, used_at: datetime) -> tuple[Any, ...]:
            self.recorded.append(references)
            return ()

    # 1) 卡片按预算裁掉第 2 张 -> 第 2 张不记 useful_recall_count
    w = world(tmp_path)
    kept_uri = w.put(MemoryKind.PREFERENCE, {"topic": "保留卡片", "content": "- " + ("保" * 700)})
    dropped_uri = w.put(MemoryKind.PREFERENCE, {"topic": "裁掉卡片", "content": "- " + ("裁" * 700)})
    card_config = MemorySearchServiceConfig(max_context_chars=1_200)
    client = ScriptedClient([pick(read=["preferences/保留卡片.md", "preferences/裁掉卡片.md"]), judge(["c1", "c2"])])

    card_result = search(w.service(client, config=card_config))

    assert card_result.budget_exhausted
    assert [memory.uri for memory in card_result.memories] == [kept_uri]
    assert [state.useful_recall_count for state in w.lifecycle.store.read_many((kept_uri,))] == [1]
    assert w.lifecycle.store.read_many((dropped_uri,)) == ()

    # 2) 8 份摘要预算只容 7 份 -> summary_use_recorder 严格只记 7 份
    base = segment_summary()
    eight_matches = []
    for index in range(8):
        shift = timedelta(days=index)
        summary = replace(
            base,
            segment_id=f"{index * 2:012d}-{index * 2 + 1:012d}",
            started_at=base.started_at + shift,
            ended_at=base.ended_at + shift,
            generated_at=base.generated_at + shift,
            overview=f"第{index}份摘要：预算测试内容" + ("摘" * 240),
        )
        address = ConversationAddress(summary.conversation_id, summary.started_at.date())
        eight_matches.append(
            ConversationSummaryMatch(summary_reference(address, summary), summary, f"overview: {summary.overview}")
        )
    # 每条摘要块约 440 字符，头约 100 字符 -> 7 条约 3,180，8 条约 3,620
    summary_config = MemorySearchServiceConfig(max_summary_hits=8, max_context_chars=3_400)
    spy = SummaryUseSpy()
    summary_client = ScriptedClient(
        [pick(summaries=source(None, None, ["预算测试内容"])), judge([f"s{i}" for i in range(1, 9)])]
    )

    summary_result = search(
        w.service(
            summary_client,
            summaries=FakeSummaries(tuple(eight_matches)),
            config=summary_config,
            summary_use_recorder=spy,
        )
    )

    assert summary_result.budget_exhausted
    assert len(summary_result.summaries) == 7
    assert len(spy.recorded) == 1
    assert len(spy.recorded[0]) == 7
    assert spy.recorded[0] == tuple(item.reference for item in summary_result.summaries)


def test_hand_over_reassembles_after_card_rejection_and_accounts_final_summaries(tmp_path: Path) -> None:
    """BUG-12d：若记账阶段有卡片失去版本围栏被拒收，重装后只对最终交付的摘要集合记账。"""

    from dataclasses import replace

    class RejectCardExpander:
        def __init__(self, rejected: MemoryURI) -> None:
            self.rejected = rejected

        def expand_for_probe(self, document):  # type: ignore[no-untyped-def]
            return document

        async def record_context_use(self, targets, *, used_at=None, lock_wait_seconds=5.0):  # type: ignore[no-untyped-def]
            return type(
                "Receipt",
                (),
                {"documents": (), "rejected_uris": (self.rejected,), "skipped_uris": ()},
            )()

    class SummaryUseSpy:
        def __init__(self) -> None:
            self.recorded: list[tuple[Any, ...]] = []

        def record_use(self, references: tuple[Any, ...], *, used_at: datetime) -> tuple[Any, ...]:
            self.recorded.append(references)
            return ()

    w = world(tmp_path)
    rejected_uri = w.put(MemoryKind.PREFERENCE, {"topic": "过时卡片", "content": "- " + ("旧" * 600)})
    base = segment_summary()
    two_summaries = []
    for index in range(2):
        summary = replace(
            base,
            segment_id=f"{index * 2:012d}-{index * 2 + 1:012d}",
            started_at=base.started_at + timedelta(days=index),
            ended_at=base.ended_at + timedelta(days=index),
            generated_at=base.generated_at + timedelta(days=index),
            overview=f"重装摘要{index}：" + ("文" * 260),
        )
        address = ConversationAddress(summary.conversation_id, summary.started_at.date())
        two_summaries.append(
            ConversationSummaryMatch(summary_reference(address, summary), summary, f"overview: {summary.overview}")
        )
    # 含卡片时只能放进 1 份摘要；卡片被拒收重装后 2 份摘要都放得进，最终摘要记账必须与交付的 2 份完全一致
    config = MemorySearchServiceConfig(max_context_chars=1_350)
    spy = SummaryUseSpy()
    client = ScriptedClient(
        [
            pick(read=["preferences/过时卡片.md"], summaries=source(None, None, ["重装摘要"])),
            judge(["c1", "s1", "s2"]),
        ]
    )

    result = search(
        w.service(
            client,
            summaries=FakeSummaries(tuple(two_summaries)),
            config=config,
            expander=RejectCardExpander(rejected_uri),
            summary_use_recorder=spy,
        )
    )

    assert result.memories == ()
    assert not result.budget_exhausted
    assert len(result.summaries) == 2
    assert spy.recorded == [tuple(item.reference for item in result.summaries)]


def test_long_summary_tail_and_omitted_chronology_keywords_match_and_render_in_search(tmp_path: Path) -> None:
    """BUG-13：超 16k chronology 摘要末尾的 corrections/ending_state/open_threads 与中间被省略条目均 100% 命中并展示。"""

    from dataclasses import replace

    from habitus.memory.conversation.summary_reader import render_summary

    w = world(tmp_path)
    base = segment_summary()
    chronology = tuple(
        f"过程{index:02d}：{'中段隐秘校验码-XYZ ' if index == 20 else ''}" + ("程" * 520) for index in range(40)
    )
    long_summary = replace(
        base,
        overview="主线：梳理灰度迁移计划。",
        chronology=chronology,
        corrections=("重要纠正：取消自动回退，改为人工确认令牌-CORR。",),
        ending_state="收尾状态：等待 DBA 签字令牌-END。",
        open_threads=("未完事项：补做冷备演练令牌-OPEN。",),
    )
    address = ConversationAddress(long_summary.conversation_id, long_summary.started_at.date())
    initial_rendered = render_summary(long_summary, max_chars=16_000)
    assert "中段隐秘校验码-XYZ" not in initial_rendered
    match = ConversationSummaryMatch(summary_reference(address, long_summary), long_summary, initial_rendered)

    # 1) 搜索末尾 corrections / ending_state / open_threads 关键词 100% 命中且在最终上下文完整保留
    tail_client = ScriptedClient(
        [pick(summaries=source(None, None, ["令牌-CORR", "令牌-END", "令牌-OPEN"])), judge(["s1"])]
    )
    tail_result = search(w.service(tail_client, summaries=FakeSummaries((match,))))
    assert len(tail_result.summaries) == 1
    assert "令牌-CORR" in tail_result.context
    assert "令牌-END" in tail_result.context
    assert "令牌-OPEN" in tail_result.context

    # 2) 搜索在展示版被省略的中间 chronology 关键词：仍命中，并重排展示预算保留命中条目与全部核心尾字段
    mid_client = ScriptedClient([pick(summaries=source(None, None, ["中段隐秘校验码-XYZ"])), judge(["s1"])])
    mid_result = search(w.service(mid_client, summaries=FakeSummaries((match,))))
    assert len(mid_result.summaries) == 1
    assert len(mid_result.summaries[0].content) <= 16_000
    assert "中段隐秘校验码-XYZ" in mid_client.prompts[1][1]
    assert "中段隐秘校验码-XYZ" in mid_result.context
    assert "令牌-CORR" in mid_result.context and "令牌-END" in mid_result.context and "令牌-OPEN" in mid_result.context


def test_conversation_search_context_prunes_long_chronology_to_valid_json_with_core_fields(tmp_path: Path) -> None:
    """BUG-13：context.py 超预算时优先收缩 chronology（带 chronology_omitted）并保证合法 JSON 与核心字段保留。"""

    import json
    from dataclasses import replace

    from habitus.infrastructure.store.contracts import PathLock
    from habitus.memory.conversation import (
        ConversationMessageJournal,
        ConversationRangeSummaryGenerator,
        ConversationRangeSummaryStore,
        ConversationSummaryCompactor,
        ConversationSummaryStore,
    )
    from habitus.memory.retrieval import ConversationSearchContextReader
    from habitus.pre.conversation import ConversationBatch

    journal = ConversationMessageJournal(tmp_path, PathLock(ProcessLocalLockStore()))
    segment_store = ConversationSummaryStore(journal.layout)
    range_store = ConversationRangeSummaryStore(journal.layout)
    compactor = ConversationSummaryCompactor(
        journal,
        segment_store,
        range_store,
        ConversationRangeSummaryGenerator(object()),  # type: ignore[arg-type]
    )
    address = ConversationAddress("conv-long-ctx", date(2026, 7, 1))
    messages = (
        ConversationMessage(
            message_id="m0",
            sequence=0,
            role=ConversationMessageRole.PROMPT,
            occurred_at=datetime(2026, 7, 1, 8, 0, tzinfo=UTC),
            content="开始",
        ),
        ConversationMessage(
            message_id="m1",
            sequence=1,
            role=ConversationMessageRole.COMPLETION,
            occurred_at=datetime(2026, 7, 1, 8, 5, tzinfo=UTC),
            content="完成",
        ),
    )
    journal.append(address, ConversationBatch(address.conversation_id, messages))
    sealed = journal.seal(address, through_sequence=1).segment
    long_summary = replace(
        segment_summary(sealed),
        overview="本次会话确定了数据库切换与降级预案。",
        chronology=tuple(f"过程步骤{idx:02d}：" + ("长" * 500) for idx in range(40)),
        corrections=("纠正：不能跳过双写校验。",),
        ending_state="最终决定周六凌晨切换。",
        open_threads=("待确认回滚演练负责人。",),
    )
    segment_store.create(address, sealed, long_summary)

    # 1) 预算 1500：完整保留 overview/corrections/ending_state/open_threads，收缩 chronology 并附 chronology_omitted
    reader = ConversationSearchContextReader(
        journal, compactor, config=MemorySearchServiceConfig(max_summary_context_chars=1_500)
    )
    ctx = reader.read(address)
    assert len(ctx.summary_context) <= 1_500
    decoded = json.loads(ctx.summary_context)
    assert decoded["overview"] == long_summary.overview
    assert decoded["ending_state"] == long_summary.ending_state
    assert decoded["corrections"] == list(long_summary.corrections)
    assert decoded["open_threads"] == list(long_summary.open_threads)
    assert decoded["chronology_omitted"] > 0
    assert decoded["conversation_id"] == address.conversation_id

    # 2) 极紧预算（连核心字段都超预算，以及仅能装下最小对象 / "{}"）：只要能装下 JSON 对象就始终合法可解析
    for tight_limit in (320, 80, 20, 2):
        tight_reader = ConversationSearchContextReader(
            journal, compactor, config=MemorySearchServiceConfig(max_summary_context_chars=tight_limit)
        )
        tight_ctx = tight_reader.read(address)
        assert len(tight_ctx.summary_context) <= tight_limit
        parsed = json.loads(tight_ctx.summary_context)
        assert isinstance(parsed, dict)
        if tight_limit == 320:
            assert {"overview", "ending_state", "corrections", "open_threads"} <= set(parsed)


def test_search_service_pushes_date_bounds_to_date_aware_summary_reader(tmp_path: Path) -> None:
    """BUG-13：SearchService._find_summaries 把 date_from/date_to 下推给支持日期参数的 walk()。"""

    w = world(tmp_path)
    match = summary_match()
    received: list[tuple[date | None, date | None]] = []

    class DateAwareSummaries:
        config = type("C", (), {"max_record_chars": 16_000})()

        def walk(
            self,
            *,
            date_from: date | None = None,
            date_to: date | None = None,
        ) -> tuple[ConversationSummaryMatch, ...]:
            received.append((date_from, date_to))
            return (match,)

    client = ScriptedClient([pick(summaries=source("2026-07-01", "2026-07-02", ["转写"])), judge(["s1"])])
    result = search(w.service(client, summaries=DateAwareSummaries()))

    assert len(result.summaries) == 1
    assert received == [(date(2026, 7, 1), date(2026, 7, 2))]


def test_match_unlisted_searches_full_body_beyond_overview_line_while_keeping_overview_description(
    tmp_path: Path,
) -> None:
    """BUG-23：match_unlisted 读出概览省略卡片的全文时，关键词匹配正文（不限于前 160 字 overview_line），展示描述不变。"""

    w = world(tmp_path, semantic=MemorySemanticConfig(max_direct_entries=1))
    long_body = "- " + ("前导说明" * 60) + "\n- 尾部独家暗语-7788：只出现在 160 字概览之后"
    omitted_uri = w.put(
        MemoryKind.PREFERENCE,
        {"topic": "超长偏好卡片", "content": long_body},
        updated=NOW - timedelta(days=3),
    )
    w.put(MemoryKind.PREFERENCE, {"topic": "最新偏好卡片", "content": "- 占位"}, updated=NOW - timedelta(days=1))

    config = MemorySearchServiceConfig()
    catalog_reader = w.catalog(config)
    catalog = catalog_reader.read(kinds=(), now=NOW, on_recall_failure=lambda _e: None)
    matched = catalog_reader.match_unlisted(catalog, ("尾部独家暗语-7788",), limit=5, now=NOW)
    assert [card.uri for card in matched] == [omitted_uri]
    assert "尾部独家暗语-7788" not in matched[0].description  # description 仍保持简洁 overview_line

    client = ScriptedClient([pick(card_keywords=["尾部独家暗语-7788"]), judge(["c1"])])
    result = search(w.service(client, config=config))
    assert [memory.uri for memory in result.memories] == [omitted_uri]
    assert "尾部独家暗语-7788" in result.context


def test_picking_multiple_cold2_cards_records_skip_explanation_in_notes(tmp_path: Path) -> None:
    """BUG-23：同时挑多张 COLD_2 卡片（无论通过 plan.read 还是 match_unlisted），第 2 张被跳过且明确写入 notes。"""

    # 1) 通过 plan.read 挑 2 张最冷卡
    w = world(tmp_path)
    old = NOW - timedelta(days=400)
    w.put(MemoryKind.ENTITY, {"category": "人", "name": "老王", "summary": "老王是前同事。"}, updated=old)
    w.put(MemoryKind.ENTITY, {"category": "人", "name": "老李", "summary": "老李是房东。"}, updated=old)
    client = ScriptedClient([pick(read=["entities/人/老王.md", "entities/人/老李.md"]), judge(["c1"])])

    result = search(w.service(client))

    assert len(result.memories) == 1
    assert any("最冷卡片每次检索最多展开 1 张" in note and "entities/人/老李.md" in note for note in result.notes)
    assert "entities/人/老李.md" in client.prompts[1][1]  # judge 材料说明里也清晰可见

    # 2) 通过 match_unlisted 命中 2 张未列出的最冷卡
    w2 = world(tmp_path / "unlisted", semantic=MemorySemanticConfig(max_direct_entries=1))
    w2.put(MemoryKind.PREFERENCE, {"topic": "冷习惯甲", "content": "- 远古习惯"}, updated=old)
    w2.put(MemoryKind.PREFERENCE, {"topic": "冷习惯乙", "content": "- 远古习惯"}, updated=old - timedelta(days=1))
    w2.put(MemoryKind.PREFERENCE, {"topic": "热卡片", "content": "- 最新内容"}, updated=NOW - timedelta(days=1))
    client2 = ScriptedClient([pick(card_keywords=["远古习惯"]), judge(["c1"])])

    result2 = search(w2.service(client2))

    assert len(result2.memories) == 1
    assert any("最冷卡片每次检索最多展开 1 张" in note and "preferences/冷习惯" in note for note in result2.notes)


def test_mf3_rejected_card_is_scrubbed_from_surviving_memory_related_blocks(tmp_path: Path) -> None:
    """MF-3 回归：A 与 B 互相关联且同时命中，若 B 在记账阶段失去版本围栏被拒收，
    重装时必须从 A.related 中剔除 B，绝不能经 <related_memory> 反向泄漏 B 的完整正文。"""

    from habitus.memory.document import MemoryLinkType, MemoryStoredLink

    class RejectBExpander:
        def __init__(self, rejected: MemoryURI) -> None:
            self.rejected = rejected

        def expand_for_probe(self, document):  # type: ignore[no-untyped-def]
            return document

        async def record_context_use(self, targets, *, used_at=None, lock_wait_seconds=5.0):  # type: ignore[no-untyped-def]
            docs = tuple(w.tree.read(t.uri.to_address()) for t in targets if t.uri != self.rejected)
            return type(
                "Receipt",
                (),
                {"documents": docs, "rejected_uris": (self.rejected,), "skipped_uris": ()},
            )()

    w = world(tmp_path)
    uri_a = w.put(MemoryKind.PREFERENCE, {"topic": "保留卡片甲", "content": "- 正常留存内容"})
    uri_b = w.put(MemoryKind.ENTITY, {"category": "项目", "name": "被拒卡片乙", "summary": "涉密过期内容-LEAK-999"})
    link = MemoryStoredLink(uri_b, uri_a, MemoryLinkType.RELATED_TO)
    doc_a = w.tree.read(uri_a.to_address())
    doc_b = w.tree.read(uri_b.to_address())
    w.tree.write(
        w.tree.document_codec.build(
            doc_a.kind, doc_a.fields, metadata=doc_a.metadata.next_revision(NOW), backlinks=(link,)
        )
    )
    w.tree.write(
        w.tree.document_codec.build(doc_b.kind, doc_b.fields, metadata=doc_b.metadata.next_revision(NOW), links=(link,))
    )
    w.refresher.refresh_for_many((uri_a.to_address(), uri_b.to_address()))

    client = ScriptedClient(
        [
            pick(read=["preferences/保留卡片甲.md", "entities/项目/被拒卡片乙.md"]),
            judge(["c1", "c2"]),
        ]
    )
    result = search(w.service(client, expander=RejectBExpander(uri_b)))

    assert [memory.uri for memory in result.memories] == [uri_a]
    assert result.memories[0].related == ()
    assert "涉密过期内容-LEAK-999" not in result.context
    assert "<related_memory" not in result.context


def test_si3b_second_round_keyword_search_replaces_cached_summary_with_focused_content(tmp_path: Path) -> None:
    """SI-3b 回归：第 1 轮按纯日期查到超长摘要（中段条目被省略），第 2 轮用关键词再次命中同一摘要时，
    更新为聚焦重排后的摘要内容供第 2 轮 judge 与最终交付使用。"""

    from dataclasses import replace

    from habitus.memory.conversation.summary_reader import render_summary

    w = world(tmp_path)
    base = segment_summary()
    chronology = tuple(
        f"过程{index:02d}：{'二轮补查关键词-FOCUS77 ' if index == 20 else ''}" + ("程" * 520) for index in range(40)
    )
    long_summary = replace(
        base,
        overview="主线：多轮查摘要。",
        chronology=chronology,
        ending_state="收尾：完成。",
    )
    address = ConversationAddress(long_summary.conversation_id, long_summary.started_at.date())
    rendered = render_summary(long_summary, max_chars=16_000)
    assert "二轮补查关键词-FOCUS77" not in rendered
    match = ConversationSummaryMatch(summary_reference(address, long_summary), long_summary, rendered)

    day = long_summary.started_at.date().isoformat()
    client = ScriptedClient(
        [
            pick(summaries=source(day, day, ())),
            judge(
                ["s1"],
                enough=False,
                following=pick(summaries=source(day, day, ["二轮补查关键词-FOCUS77"])),
            ),
            judge(["s1"], last=True),
        ]
    )
    result = search(w.service(client, summaries=FakeSummaries((match,))))

    assert len(result.summaries) == 1
    assert "二轮补查关键词-FOCUS77" in client.prompts[2][1]
    assert "二轮补查关键词-FOCUS77" in result.context
