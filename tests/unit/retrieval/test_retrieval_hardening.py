"""回归测试：L2 共享只读检索原语、召回全卡 grep、超长 turn 防截断、压缩 turn 下钻与陈旧度提醒。"""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.infrastructure.tree.metadata import DocumentMetadata
from habitus.memory.conversation import (
    ConversationAddress,
    ConversationLayout,
    ConversationRangeSummaryStore,
    ConversationSummaryExpander,
    ConversationSummaryMatch,
    ConversationSummaryReaderConfig,
    ConversationSummaryStore,
    summary_reader,
    summary_reference,
)
from habitus.memory.conversation.interruption import INTERRUPTED_COMPLETION
from habitus.memory.document import MemoryLinkType, MemoryStoredLink
from habitus.memory.lookup import expand_cold_document, is_reciprocal_relation, search_l2_cards
from habitus.memory.model import MemoryKind
from habitus.memory.recall import (
    MemoryRecallTarget,
)
from habitus.memory.retrieval import (
    MemoryContextAssembler,
    MemoryMatchedMemory,
    MemoryRelatedMemory,
    MemorySearchServiceConfig,
    NoBehaviorRecords,
    SearchService,
)
from habitus.memory.retrieval.context import select_recent_messages
from habitus.memory.retrieval.materials import render_judge_materials
from habitus.memory.snapshot import MemorySnapshotReader
from habitus.pre.conversation import (
    ConversationMessage,
    ConversationMessageRole,
    ConversationRangeSummary,
    ConversationRangeSummaryStage,
    ConversationSegment,
    ConversationSegmentSummary,
    ConversationSummarySourceRef,
    ConversationToolResultContentMode,
    ConversationToolResultStatus,
)
from tests.unit.retrieval.test_search_service import (
    CST,
    NOW,
    FakeContextReader,
    FakeRecords,
    FakeSummaries,
    ScriptedClient,
    judge,
    pick,
    record,
    search,
    source,
    world,
)


def _msg(
    seq: int,
    role: ConversationMessageRole,
    content: str,
    *,
    message_id: str | None = None,
    tool_name: str | None = None,
    tool_call_id: str | None = None,
) -> ConversationMessage:
    kwargs: dict[str, Any] = {
        "message_id": message_id or f"m-{seq}",
        "sequence": seq,
        "role": role,
        "occurred_at": NOW - timedelta(minutes=30 - seq),
        "content": content,
    }
    if role is ConversationMessageRole.TOOL_CALL:
        kwargs["tool_name"] = tool_name or "git_cli"
        kwargs["tool_call_id"] = tool_call_id or f"c-{seq}"
    elif role is ConversationMessageRole.TOOL_RESULT:
        kwargs["tool_name"] = tool_name or "git_cli"
        kwargs["tool_call_id"] = tool_call_id or f"c-{seq - 1}"
        kwargs["tool_status"] = ConversationToolResultStatus.COMPLETED
        kwargs["content_mode"] = ConversationToolResultContentMode.INLINE
    return ConversationMessage(**kwargs)


# ── 1. 共享 L2 原语 + 召回 FullGrep_R1 ───────────────────────────────────────


def test_shared_l2_lookup_respects_kinds_max_scan_and_retired_filter(tmp_path: Path) -> None:
    w = world(tmp_path)
    active_uri = w.put(
        MemoryKind.ENTITY,
        {
            "category": "项目",
            "name": "星河网关",
            "summary": "内部 API 接入层重构项目。",
            "details": "## 参数\n- 限流 Redis 监听端口 6380，模块代号 Kestrel。",
        },
        updated=NOW - timedelta(days=2),
    )
    pref_uri = w.put(
        MemoryKind.PREFERENCE,
        {"topic": "端口偏好", "content": "- 同样提到 6380 的偏好卡片"},
        updated=NOW - timedelta(days=1),
    )
    retired_uri = w.put(
        MemoryKind.ENTITY,
        {"category": "项目", "name": "旧网关", "summary": "已下线。", "details": "曾用端口 6380。"},
        updated=NOW - timedelta(days=3),
    )
    target = MemoryRecallTarget(retired_uri, 1, NOW - timedelta(days=3))
    w.lifecycle.store.mark_retire_candidate(target, marked_at=NOW - timedelta(days=2), expected_version=0)
    w.lifecycle.store.mark_retired(target, retired_at=NOW - timedelta(days=1), expected_version=1)

    hits = search_l2_cards(w.tree, w.lifecycle, keywords=("6380",), kinds=(MemoryKind.ENTITY,), limit=5, now=NOW)
    assert [hit.uri for hit in hits] == [active_uri]
    assert "6380" in hits[0].snippet

    all_hits = search_l2_cards(w.tree, w.lifecycle, keywords=("6380",), limit=5, now=NOW)
    assert [hit.uri for hit in all_hits] == [pref_uri, active_uri]  # 同命中词数按最近更新排在前

    bounded = search_l2_cards(w.tree, w.lifecycle, keywords=("6380",), limit=5, max_scan=1, now=NOW)
    assert len(bounded) <= 1

    # 共享双向关联校验 + 非恒等冷卡展开包装
    doc_a = w.tree.read(active_uri.to_address())
    doc_b = w.tree.read(pref_uri.to_address())
    link = MemoryStoredLink(active_uri, pref_uri, MemoryLinkType.RELATED_TO)
    assert not is_reciprocal_relation(doc_a, doc_b, link)
    assert expand_cold_document(doc_a, None) == doc_a
    from dataclasses import replace as dc_replace

    expanded = expand_cold_document(doc_a, lambda d: dc_replace(d, markdown_body="EXPANDED_FULL_BODY\n"))
    assert expanded.markdown_body == "EXPANDED_FULL_BODY\n"
    assert expanded.metadata == doc_a.metadata
    # 展开器返回不匹配地址文档时安全忽略
    assert expand_cold_document(doc_a, lambda _d: doc_b) == doc_a


def test_recall_card_keywords_searches_listed_card_bodies_when_unlisted_is_zero(tmp_path: Path) -> None:
    """FullGrep_R1：即使 unlisted_count == 0，card_keywords 也能命中已列出卡片 160 字说明之后的正文细节。"""

    w = world(tmp_path)
    target_uri = w.put(
        MemoryKind.ENTITY,
        {
            "category": "项目",
            "name": "星河网关",
            "summary": "内部统一 API 接入层重构项目。",
            "details": "## 运行参数\n- 测试环境独立限流端口 6380，灰度模块代号 Kestrel。",
        },
        updated=NOW - timedelta(days=1),
    )
    w.put(
        MemoryKind.ENTITY,
        {"category": "项目", "name": "北极星调度", "summary": "离线任务编排平台。", "details": "无端口信息。"},
        updated=NOW - timedelta(days=2),
    )

    config = MemorySearchServiceConfig()
    cat = w.catalog(config).read(kinds=(), now=NOW, on_recall_failure=lambda _e: None)
    assert cat.unlisted_count == 0
    assert "6380" not in cat.render()

    client = ScriptedClient([pick(card_keywords=["6380"]), judge(["c1"])])
    result = search(w.service(client, config=config), query="6380 端口对应哪个项目？")

    assert [m.uri for m in result.memories] == [target_uri]
    assert "6380" in result.context
    assert "所有记忆卡片正文里字面查找" in client.prompts[0][1]


# ── 2. 超长 turn 防截断（live 保人话 + _materials 分桶 + assembler 主角优先）───


def test_select_recent_messages_preserves_user_prompt_past_tool_storm_and_skips_interruption() -> None:
    messages = (
        _msg(0, ConversationMessageRole.PROMPT, "先帮我核对青藤制造的报备规则"),
        _msg(1, ConversationMessageRole.COMPLETION, "收到，正在拉取配置和集群日志"),
        *(_msg(2 + i * 2, ConversationMessageRole.TOOL_CALL, f"cmd {i}") for i in range(6)),
        *(_msg(3 + i * 2, ConversationMessageRole.TOOL_RESULT, f"ok {i}") for i in range(6)),
    )
    # 按 sequence 交错排好
    ordered = tuple(sorted(messages, key=lambda m: m.sequence))
    with_interruption = (
        *ordered,
        _msg(
            14,
            ConversationMessageRole.COMPLETION,
            INTERRUPTED_COMPLETION,
            message_id="habitus-interrupted-completion-0123456789abcdef01234567",
        ),
    )

    selected = select_recent_messages(with_interruption, max_recent=5)
    assert len(selected) == 5
    assert [m.sequence for m in selected] == sorted(m.sequence for m in selected)
    assert any(m.role is ConversationMessageRole.PROMPT and "青藤制造" in str(m.content) for m in selected)
    assert any(m.role is ConversationMessageRole.COMPLETION and "正在拉取配置" in str(m.content) for m in selected)
    assert all(m.content != INTERRUPTED_COMPLETION for m in selected)


def test_bucketed_judge_materials_preserve_summary_and_notes_behind_bulky_cards(tmp_path: Path) -> None:
    w = world(tmp_path)
    docs = {}
    for i in range(4):
        uri = w.put(MemoryKind.PREFERENCE, {"topic": f"超长偏好{i}", "content": "- " + ("长" * 2_500)})
        docs[f"c{i + 1}"] = w.tree.read(uri.to_address())
    addr = ConversationAddress("conv-override", date(2026, 8, 19))
    seg = ConversationSegmentSummary(
        conversation_id=addr.conversation_id,
        segment_id="000000000000-000000000001",
        source_message_digest="a" * 64,
        start_sequence=0,
        end_sequence=1,
        started_at=NOW - timedelta(hours=5),
        ended_at=NOW - timedelta(hours=4),
        generated_at=NOW - timedelta(hours=4),
        starts_mid_turn=False,
        ends_mid_turn=False,
        overview="临时决定：发布窗口改到周四 20:00，口令 OVERRIDE_THU_20。",
        chronology=("拍板改期",),
        corrections=(),
        ending_state="锁定周四 20:00。",
        open_threads=(),
    )
    match = ConversationSummaryMatch(
        summary_reference(addr, seg), seg, summary_reader.render_summary(seg, max_chars=2_000)
    )

    rendered = render_judge_materials(
        cards=docs,
        records={"r1": record("巡检", 10, summary="常规巡检")},
        full_records={"r1"},
        summaries={"s1": match},
        notes=["重要说明：有更早记录未列出"],
        zone=CST,
        max_chars=3_000,
    )
    assert len(rendered) <= 3_000
    assert "OVERRIDE_THU_20" in rendered
    assert "重要说明：有更早记录未列出" in rendered
    assert "（后面的材料超出上限，没有给出）" in rendered


def test_assembler_prioritizes_judged_records_and_summaries_over_unjudged_one_hop_relations(tmp_path: Path) -> None:
    w = world(tmp_path)
    main_uri = w.put(MemoryKind.PREFERENCE, {"topic": "主卡", "content": "- 主卡核心内容"})
    neighbor_uri = w.put(MemoryKind.ENTITY, {"category": "手册", "name": "大邻居", "summary": "邻" * 1_500})
    main_doc = w.tree.read(main_uri.to_address())
    neighbor_doc = w.tree.read(neighbor_uri.to_address())
    link = MemoryStoredLink(main_uri, neighbor_uri, MemoryLinkType.RELATED_TO)
    matched = MemoryMatchedMemory(main_doc, related=(MemoryRelatedMemory(link, neighbor_doc),))

    addr = ConversationAddress("conv-s", date(2026, 8, 19))
    seg = ConversationSegmentSummary(
        conversation_id=addr.conversation_id,
        segment_id="000000000000-000000000001",
        source_message_digest="b" * 64,
        start_sequence=0,
        end_sequence=1,
        started_at=NOW - timedelta(hours=2),
        ended_at=NOW - timedelta(hours=1),
        generated_at=NOW - timedelta(hours=1),
        starts_mid_turn=False,
        ends_mid_turn=False,
        overview="关键会话结论：MUST_KEEP_SUMMARY_99。",
        chronology=("确认",),
        corrections=(),
        ending_state="已确认。",
        open_threads=(),
    )
    summary_match = ConversationSummaryMatch(
        summary_reference(addr, seg), seg, "overview: 关键会话结论：MUST_KEEP_SUMMARY_99。"
    )
    rec = record("关键记录", 11, summary="MUST_KEEP_RECORD_88")

    # 预算 1,400 放得下 主卡 + 记录 + 摘要，放不下 1,500 字的 1 跳邻居
    assembler = MemoryContextAssembler(zone=CST, config=MemorySearchServiceConfig(max_context_chars=1_400))
    assembly = assembler.assemble((matched,), records=(rec,), summaries=(summary_match,), now=NOW)

    assert len(assembly.memories) == 1
    assert assembly.memories[0].related == ()
    assert len(assembly.records) == 1
    assert len(assembly.summaries) == 1
    assert "MUST_KEEP_RECORD_88" in assembly.context
    assert "MUST_KEEP_SUMMARY_99" in assembly.context
    assert "<related_memory" not in assembly.context
    assert assembly.budget_exhausted


# ── 3. 被压缩 turn（Range/Archive 下钻 + 关键词优先展开）+ 92 天截断提示 ──────


def test_compressed_archive_drill_down_and_keyword_focused_leaf_expansion(tmp_path: Path) -> None:
    layout = ConversationLayout(tmp_path / "conv", max_conversation_tree_entries=10_000)
    seg_store = ConversationSummaryStore(layout)
    range_store = ConversationRangeSummaryStore(layout)
    expander = ConversationSummaryExpander(seg_store, range_store)

    addr = ConversationAddress("conv-arch", date(2026, 2, 10))
    base_dt = datetime(2026, 2, 10, 2, 0, tzinfo=UTC)
    filler = "例行同步微服务依赖拓扑与日常压测项核对。" * 15
    segs: list[ConversationSegmentSummary] = []
    for i in range(12):
        s0, s1 = i * 2, i * 2 + 1
        t0 = base_dt + timedelta(minutes=i * 10)
        t1 = t0 + timedelta(minutes=5)
        m0 = ConversationMessage(
            message_id=f"a-{s0}", sequence=s0, role=ConversationMessageRole.PROMPT, occurred_at=t0, content=f"p{i}"
        )
        m1 = ConversationMessage(
            message_id=f"a-{s1}", sequence=s1, role=ConversationMessageRole.COMPLETION, occurred_at=t1, content=f"c{i}"
        )
        seg = ConversationSegment(
            conversation_id=addr.conversation_id, segment_id=f"{s0:012d}-{s1:012d}", messages=(m0, m1)
        )
        if i == 10:
            ov = "最终验收归档确认。"
            ch = ("验收单号 ACC-2026-8812 由王副总签字归档。",)
            end = "ACC-2026-8812 归档完成。"
        else:
            ov = f"第 {i + 1} 段例行同步。"
            ch = (f"步骤 {i + 1}：{filler}",)
            end = f"第 {i + 1} 段完成。"
        summ = ConversationSegmentSummary(
            conversation_id=addr.conversation_id,
            segment_id=seg.segment_id,
            source_message_digest=seg.digest,
            start_sequence=s0,
            end_sequence=s1,
            started_at=t0,
            ended_at=t1,
            generated_at=t1 + timedelta(seconds=1),
            starts_mid_turn=False,
            ends_mid_turn=False,
            overview=ov,
            chronology=ch,
            corrections=(),
            ending_state=end,
            open_threads=(),
        )
        seg_store.create(addr, seg, summ)
        segs.append(summ)

    ranges: list[ConversationRangeSummary] = []
    for r_idx, chunk in enumerate((segs[:6], segs[6:])):
        rs = ConversationRangeSummary(
            conversation_id=addr.conversation_id,
            range_id=f"{chunk[0].start_sequence:012d}-{chunk[-1].end_sequence:012d}",
            stage=ConversationRangeSummaryStage.RANGE,
            source_refs=tuple(ConversationSummarySourceRef.from_summary(s) for s in chunk),
            start_sequence=chunk[0].start_sequence,
            end_sequence=chunk[-1].end_sequence,
            started_at=chunk[0].started_at,
            ended_at=chunk[-1].ended_at,
            generated_at=chunk[-1].generated_at + timedelta(seconds=1),
            starts_mid_turn=False,
            ends_mid_turn=False,
            overview=f"第 {r_idx + 1} 阶段汇总。",
            chronology=(f"汇总第 {r_idx + 1} 阶段。",),
            corrections=(),
            ending_state="阶段归档完成。",
            open_threads=(),
        )
        range_store.create(addr, rs, tuple(chunk))
        ranges.append(rs)

    archive = ConversationRangeSummary(
        conversation_id=addr.conversation_id,
        range_id=f"{ranges[0].start_sequence:012d}-{ranges[-1].end_sequence:012d}",
        stage=ConversationRangeSummaryStage.ARCHIVE,
        source_refs=tuple(ConversationSummarySourceRef.from_summary(r) for r in ranges),
        start_sequence=ranges[0].start_sequence,
        end_sequence=ranges[-1].end_sequence,
        started_at=ranges[0].started_at,
        ended_at=ranges[-1].ended_at,
        generated_at=ranges[-1].generated_at + timedelta(seconds=1),
        starts_mid_turn=False,
        ends_mid_turn=False,
        overview="2026年2月项目交付历史归档（不含具体单号细节）。",
        chronology=("汇总两阶段交付过程。",),
        corrections=(),
        ending_state="已归档。",
        open_threads=(),
    )
    range_store.create(addr, archive, tuple(ranges))
    arch_match = ConversationSummaryMatch(
        summary_reference(addr, archive), archive, summary_reader.render_summary(archive, max_chars=2_500)
    )
    assert "ACC-2026-8812" not in arch_match.content

    # 1) match_children 命中且严守读盘预算
    hits, reads = expander.match_children(arch_match, ("ACC-2026-8812",), max_reads=50)
    assert hits == 1 and reads > 0
    hits_capped, reads_capped = expander.match_children(arch_match, ("ACC-2026-8812",), max_reads=2)
    assert hits_capped == 0 and reads_capped == 2

    # 2) expand(keywords=...) 在 1,800 字紧预算下优先保住第 11 段命中叶子
    focused = expander.expand(arch_match, max_chars=1_800, keywords=("ACC-2026-8812",))
    assert "ACC-2026-8812" in focused.content and "王副总" in focused.content

    # 3) 端到端通过 SearchService 搜出外层不含关键词的 Archive 摘要
    class _Summaries:
        config = ConversationSummaryReaderConfig(max_record_chars=1_800)

        def walk(self, *, date_from=None, date_to=None):  # type: ignore[no-untyped-def]
            return (arch_match,)

    w = world(tmp_path / "mem")
    client = ScriptedClient([pick(summaries=source(None, None, ["ACC-2026-8812"])), judge(["s1"])])
    svc = SearchService(
        catalog=w.catalog(MemorySearchServiceConfig()),
        snapshot_reader=MemorySnapshotReader(w.tree),
        client=client,  # type: ignore[arg-type]
        recall_lifecycle=w.lifecycle,
        conversation_context=FakeContextReader(MemorySearchServiceConfig(), None),  # type: ignore[arg-type]
        summaries=_Summaries(),  # type: ignore[arg-type]
        records=NoBehaviorRecords(),
        zone=CST,
        summary_expander=expander,
        clock=lambda: NOW,
    )
    result = asyncio.run(svc.search("验收单 ACC-2026-8812 谁签的字？"))
    assert len(result.summaries) == 1
    assert "ACC-2026-8812" in result.context and "王副总" in result.context


def test_records_truncation_past_max_record_days_emits_explicit_note(tmp_path: Path) -> None:
    w = world(tmp_path)
    recs = tuple(
        record(f"任务{i}", 10, day=date(2026, 8, 1) + timedelta(days=i), summary=f"第{i}天任务") for i in range(6)
    )
    cfg = MemorySearchServiceConfig(max_record_days=3)
    # 两轮都触发相同截断时，note 明确给出 date_to 上界且不重复写入
    client = ScriptedClient(
        [
            pick(records=source(None, None, ["不存在"])),
            judge([], enough=False, following=pick(records=source(None, None, ["任务"]))),
            judge(["r1"], last=True),
        ]
    )

    result = search(w.service(client, records=FakeRecords(recs), config=cfg))

    trunc_notes = [note for note in result.notes if "单次最多查 3 天" in note]
    assert len(trunc_notes) == 1
    assert "2026-08-01" in trunc_notes[0]
    assert 'date_to="2026-08-03"' in trunc_notes[0]


def test_match_cards_exception_degrades_catalog_without_breaking_records_and_summaries(tmp_path: Path) -> None:
    """盘面字面搜卡片异常时应降级记录 CATALOG，不得中断 records 与 summaries 召回。"""

    from habitus.memory.retrieval import MemorySearchDegradationStage

    w = world(tmp_path)
    cfg = MemorySearchServiceConfig()
    real_catalog = w.catalog(cfg)

    class BrokenGrepCatalog:
        def read(self, **kwargs: Any):  # type: ignore[no-untyped-def]
            return real_catalog.read(**kwargs)

        def match_cards(self, *args: Any, **kwargs: Any):  # type: ignore[no-untyped-def]
            raise OSError("disk read failed during grep")

    recs = FakeRecords((record("关键事件", 10, summary="MATCH_ME_99"),))
    client = ScriptedClient(
        [pick(card_keywords=["触发盘面报错"], records=source(None, None, ["MATCH_ME_99"])), judge(["r1"])]
    )
    result = search(w.service(client, catalog=BrokenGrepCatalog(), records=recs, config=cfg))  # type: ignore[arg-type]

    assert [item.name for item in result.records] == ["关键事件"]
    assert any(
        d.stage is MemorySearchDegradationStage.CATALOG and d.error_type == "OSError" for d in result.degradations
    )


# ── 4. 陈旧度提醒与新旧冲突优先级 ────────────────────────────────────────────


def test_stale_and_cold_cards_emit_freshness_note_while_fresh_cards_stay_quiet(tmp_path: Path) -> None:
    w = world(tmp_path)
    fresh_uri = w.put(
        MemoryKind.PREFERENCE, {"topic": "新鲜偏好", "content": "- 昨天刚定"}, updated=NOW - timedelta(days=1)
    )
    stale_uri = w.put(
        MemoryKind.ENTITY,
        {"category": "项目", "name": "陈旧项目", "summary": "半年前的结论。"},
        updated=NOW - timedelta(days=120),
    )

    # 新鲜卡片：有冲突优先级头，无陈旧提醒
    c1 = ScriptedClient([pick(read=["preferences/新鲜偏好.md"]), judge(["c1"])])
    r1 = search(w.service(c1))
    assert [m.uri for m in r1.memories] == [fresh_uri]
    assert "不同材料相互矛盾时，以时间更晚的与当前对话为准" in r1.context
    assert "较久未更新" not in r1.context

    # 120 天未更新卡片：自动附带陈旧度提醒
    c2 = ScriptedClient([pick(read=["entities/项目/陈旧项目.md"]), judge(["c1"])])
    r2 = search(w.service(c2))
    assert [m.uri for m in r2.memories] == [stale_uri]
    assert "较久未更新" in r2.context and "entities/项目/陈旧项目.md（120 天前更新）" in r2.context


def test_cold2_restored_card_shows_cold_caveat_never_zero_days_and_rejected_stale_card_is_scrubbed(
    tmp_path: Path,
) -> None:
    """MF-2：COLD_2 卡在 RESTORE 后 updated_at 刷新为 now 时，显示「长期未用冷卡」而非矛盾的「0 天前更新」。"""

    from dataclasses import replace as dc_replace

    w = world(tmp_path)
    old_ts = NOW - timedelta(days=500)
    cold_uri = w.put(
        MemoryKind.ENTITY,
        {"category": "项目", "name": "远古冷卡", "summary": "旧摘要。"},
        updated=old_ts,
    )

    class RestoringExpander:
        def expand_for_probe(self, document):  # type: ignore[no-untyped-def]
            return document

        async def record_context_use(self, targets, *, used_at=None, lock_wait_seconds=5.0):  # type: ignore[no-untyped-def]
            doc = w.tree.read(cold_uri.to_address())
            restored = dc_replace(
                doc,
                metadata=DocumentMetadata(revision=2, created_at=old_ts, updated_at=NOW),
            )
            return type("Receipt", (), {"documents": (restored,), "rejected_uris": (), "skipped_uris": ()})()

    c = ScriptedClient([pick(read=["entities/项目/远古冷卡.md"]), judge(["c1"])])
    res = search(w.service(c, expander=RestoringExpander()))
    assert len(res.memories) == 1
    assert "entities/项目/远古冷卡.md（长期未用冷卡）" in res.context
    assert "0 天前更新" not in res.context

    class RejectingExpander:
        def expand_for_probe(self, document):  # type: ignore[no-untyped-def]
            return document

        async def record_context_use(self, targets, *, used_at=None, lock_wait_seconds=5.0):  # type: ignore[no-untyped-def]
            return type("Receipt", (), {"documents": (), "rejected_uris": (cold_uri,), "skipped_uris": ()})()

    c_rej = ScriptedClient([pick(read=["entities/项目/远古冷卡.md"]), judge(["c1"])])
    res_rej = search(w.service(c_rej, expander=RejectingExpander()))
    assert res_rej.memories == ()
    assert "远古冷卡" not in res_rej.context
    assert "较久未更新" not in res_rej.context


def test_select_recent_messages_strips_interruption_placeholders_even_on_early_return_and_zero_limit() -> None:
    """MF-6：即使尾部含 PROMPT 或总条数 <= max_recent，也先过滤中断占位消息；max_recent<=0 返回空。"""

    interrupted_res = _msg(
        4,
        ConversationMessageRole.TOOL_RESULT,
        "[系统记录] 没有结果：对话在这次调用之后中断，宿主没有送来它的结果。",
        message_id="habitus-interrupted-tool_result-0123456789abcdef01234567",
        tool_call_id="c-3",
    )
    interrupted_comp = _msg(
        5,
        ConversationMessageRole.COMPLETION,
        INTERRUPTED_COMPLETION,
        message_id="habitus-interrupted-completion-0123456789abcdef01234567",
    )
    stream = (
        _msg(0, ConversationMessageRole.PROMPT, "先看星河网关"),
        _msg(1, ConversationMessageRole.COMPLETION, "是星河网关"),
        _msg(2, ConversationMessageRole.PROMPT, "它的端口？"),
        _msg(3, ConversationMessageRole.TOOL_CALL, "check", tool_call_id="c-3"),
        interrupted_res,
        interrupted_comp,
    )
    assert select_recent_messages(stream, max_recent=0) == ()
    picked = select_recent_messages(stream, max_recent=5)
    assert [m.sequence for m in picked] == [0, 1, 2, 3]
    assert all(m.content != INTERRUPTED_COMPLETION for m in picked)

    short_stream = (stream[0], interrupted_comp)
    assert [m.sequence for m in select_recent_messages(short_stream, max_recent=5)] == [0]


def test_materials_high_item_bucket_and_steps_judge_room_preserve_summary_and_notes(tmp_path: Path) -> None:
    """MF-5：80 条记录在紧预算下不折叠为空串；SearchSteps._fit_judge_inputs 动态按 material_room 分桶不尾切摘要。"""

    w = world(tmp_path)
    docs = {}
    for i in range(4):
        uri = w.put(MemoryKind.PREFERENCE, {"topic": f"大卡{i}", "content": "- " + ("甲" * 1_200)})
        docs[f"c{i + 1}"] = w.tree.read(uri.to_address())
    eighty_records = {f"r{i + 1}": record(f"记录{i + 1}", 9, summary="内容" * 10) for i in range(80)}
    # 即使 80 条记录面对紧预算也不得坍缩成空，且严格 <= max_chars
    tight = render_judge_materials(
        cards={},
        records=eighty_records,
        full_records=set(),
        summaries={},
        notes=["重要说明"],
        zone=CST,
        max_chars=450,
    )
    assert len(tight) <= 450
    assert "[r1] 记录" in tight and "重要说明" in tight
    assert (
        render_judge_materials(
            cards=docs, records={}, full_records=set(), summaries={}, notes=[], zone=CST, max_chars=0
        )
        == ""
    )

    # 端到端通过 SearchService + SearchSteps：material_room < max_material_chars 时，摘要和说明依然保住不被尾切
    addr = ConversationAddress("conv-tight-judge", date(2026, 8, 19))
    seg = ConversationSegmentSummary(
        conversation_id=addr.conversation_id,
        segment_id="000000000000-000000000001",
        source_message_digest="c" * 64,
        start_sequence=0,
        end_sequence=1,
        started_at=NOW - timedelta(hours=3),
        ended_at=NOW - timedelta(hours=2),
        generated_at=NOW - timedelta(hours=2),
        starts_mid_turn=False,
        ends_mid_turn=False,
        overview="关键拍板：SURVIVE_JUDGE_FIT_777。",
        chronology=("确认",),
        corrections=(),
        ending_state="锁定。",
        open_threads=(),
    )
    sm = ConversationSummaryMatch(summary_reference(addr, seg), seg, "overview: 关键拍板：SURVIVE_JUDGE_FIT_777。")
    cfg = MemorySearchServiceConfig(max_prompt_chars=5_000, max_material_chars=4_800, max_catalog_chars=2_000)
    client = ScriptedClient(
        [
            pick(
                read=[f"preferences/大卡{i}.md" for i in range(4)],
                summaries=source(None, None, ["SURVIVE_JUDGE_FIT_777"]),
            ),
            judge(["s1"]),
        ]
    )
    res = search(w.service(client, summaries=FakeSummaries((sm,)), config=cfg))
    assert len(client.prompts[1][1]) <= cfg.max_prompt_chars
    assert "SURVIVE_JUDGE_FIT_777" in client.prompts[1][1]
    assert len(res.summaries) == 1


def test_expander_handles_full_outer_header_long_matching_leaf_and_propagates_corruption(tmp_path: Path) -> None:
    """MF-3 & MF-4：外层满载头仍给命中叶子留 2/3 预算；超长命中叶子聚焦渲染不被跳过；损坏子摘要必须抛错。"""

    from habitus.memory.conversation import ConversationSummaryExpansionError

    layout = ConversationLayout(tmp_path / "conv_edge", max_conversation_tree_entries=10_000)
    seg_store = ConversationSummaryStore(layout)
    range_store = ConversationRangeSummaryStore(layout)
    expander = ConversationSummaryExpander(seg_store, range_store)

    addr = ConversationAddress("conv-edge", date(2026, 3, 1))
    base_dt = datetime(2026, 3, 1, 2, 0, tzinfo=UTC)
    segs: list[ConversationSegmentSummary] = []
    for i in range(4):
        s0, s1 = i * 2, i * 2 + 1
        t0, t1 = base_dt + timedelta(minutes=i * 10), base_dt + timedelta(minutes=i * 10 + 5)
        m0 = ConversationMessage(
            message_id=f"e-{s0}", sequence=s0, role=ConversationMessageRole.PROMPT, occurred_at=t0, content=f"p{i}"
        )
        m1 = ConversationMessage(
            message_id=f"e-{s1}", sequence=s1, role=ConversationMessageRole.COMPLETION, occurred_at=t1, content=f"c{i}"
        )
        seg = ConversationSegment(
            conversation_id=addr.conversation_id, segment_id=f"{s0:012d}-{s1:012d}", messages=(m0, m1)
        )
        if i == 3:
            # 超长命中叶子：完整渲染超过 2,000 字
            ch = tuple(f"无关背景段 {k}：" + ("长" * 180) for k in range(12)) + (
                "核心关键码 LONG_LEAF_KEY_555 在此生效。",
            )
            summ = ConversationSegmentSummary(
                conversation_id=addr.conversation_id,
                segment_id=seg.segment_id,
                source_message_digest=seg.digest,
                start_sequence=s0,
                end_sequence=s1,
                started_at=t0,
                ended_at=t1,
                generated_at=t1 + timedelta(seconds=1),
                starts_mid_turn=False,
                ends_mid_turn=False,
                overview="超长命中段概述。",
                chronology=ch,
                corrections=(),
                ending_state="确认 LONG_LEAF_KEY_555。",
                open_threads=(),
            )
        else:
            summ = ConversationSegmentSummary(
                conversation_id=addr.conversation_id,
                segment_id=seg.segment_id,
                source_message_digest=seg.digest,
                start_sequence=s0,
                end_sequence=s1,
                started_at=t0,
                ended_at=t1,
                generated_at=t1 + timedelta(seconds=1),
                starts_mid_turn=False,
                ends_mid_turn=False,
                overview=f"短无关段 {i}",
                chronology=(f"短步骤 {i}",),
                corrections=(),
                ending_state="结束",
                open_threads=(),
            )
        seg_store.create(addr, seg, summ)
        segs.append(summ)

    parent = ConversationRangeSummary(
        conversation_id=addr.conversation_id,
        range_id=f"{segs[0].start_sequence:012d}-{segs[-1].end_sequence:012d}",
        stage=ConversationRangeSummaryStage.RANGE,
        source_refs=tuple(ConversationSummarySourceRef.from_summary(s) for s in segs),
        start_sequence=segs[0].start_sequence,
        end_sequence=segs[-1].end_sequence,
        started_at=segs[0].started_at,
        ended_at=segs[-1].ended_at,
        generated_at=segs[-1].generated_at + timedelta(seconds=1),
        starts_mid_turn=False,
        ends_mid_turn=False,
        overview="外层满载父摘要。",
        chronology=tuple(f"外层宏观条 {k}：" + ("外" * 160) for k in range(12)),
        corrections=(),
        ending_state="宏观收尾。",
        open_threads=(),
    )
    range_store.create(addr, parent, tuple(segs))
    full_outer = summary_reader.render_summary(parent, max_chars=2_000)
    assert len(full_outer) > 1_500  # 外层头几乎塞满 2,000 预算
    match = ConversationSummaryMatch(summary_reference(addr, parent), parent, full_outer)

    expanded = expander.expand(match, max_chars=2_000, keywords=("LONG_LEAF_KEY_555",))
    assert len(expanded.content) <= 2_000
    assert "LONG_LEAF_KEY_555" in expanded.content

    # MF-4：子文件缺失/损坏时 match_children 必须抛 ConversationSummaryExpansionError，不静默吞错
    from dataclasses import replace as dc_replace

    bad_ref = dc_replace(parent.source_refs[0], digest="0" * 64)
    corrupt_parent = dc_replace(parent, source_refs=(bad_ref, *parent.source_refs[1:]))
    corrupt_match = ConversationSummaryMatch(summary_reference(addr, corrupt_parent), corrupt_parent, "损坏父摘要")
    with pytest.raises(ConversationSummaryExpansionError):
        expander.match_children(corrupt_match, ("LONG_LEAF_KEY_555",), max_reads=10)


def test_match_cards_supports_max_unlisted_scan_zero_and_prevents_cold2_crowding_hot(tmp_path: Path) -> None:
    """SI-1：max_unlisted_scan=0 仍做内存目录匹配；多张 COLD_2 不会挤掉同关键词的热门卡。"""

    w = world(tmp_path)
    hot_uri = w.put(
        MemoryKind.PREFERENCE,
        {"topic": "热门关键词卡", "content": "- 关键词 MAGIC_TAG_1"},
        updated=NOW - timedelta(days=5),
    )
    old_ts = NOW - timedelta(days=500)
    # 模拟 3 张刚压缩过或旧的 COLD_2 卡
    for i in range(3):
        w.put(
            MemoryKind.ENTITY,
            {"category": "项目", "name": f"冷项目{i}", "summary": f"含 MAGIC_TAG_1 的旧项目{i}。"},
            updated=old_ts - timedelta(days=i),
        )

    # 1) max_unlisted_scan=0 时仍能在内存清单命中
    cfg0 = MemorySearchServiceConfig(max_unlisted_scan=0)
    reader0 = w.catalog(cfg0)
    cat0 = reader0.read(kinds=(), now=NOW, on_recall_failure=lambda _e: None)
    hits0 = reader0.match_cards(cat0, ("MAGIC_TAG_1",), limit=2, now=NOW)
    assert len(hits0) <= 2
    assert any(c.uri == hot_uri for c in hits0)
    assert hits0[0].uri == hot_uri  # 热门卡排在 COLD_2 前面，不被挤掉
