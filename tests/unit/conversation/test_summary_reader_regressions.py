"""BUG-13 回归：摘要全字段检索、结构化优先裁剪、关键词聚焦渲染与 walk() 日期下推。"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from habitus.infrastructure.store.contracts import PathLock
from habitus.memory.conversation import (
    ConversationAddress,
    ConversationMessageJournal,
    ConversationRangeSummaryGenerator,
    ConversationRangeSummaryStore,
    ConversationSummaryCompactor,
    ConversationSummaryReader,
    ConversationSummaryReaderConfig,
    ConversationSummaryStore,
)
from habitus.memory.conversation.summary_reader import (
    focus_summary_match,
    render_summary,
    summary_search_text,
    walk_summaries,
)
from habitus.memory.conversation.summary_reference import ConversationSummaryMatch, summary_reference
from habitus.pre.conversation import (
    ConversationBatch,
    ConversationMessage,
    ConversationMessageRole,
    ConversationSegmentSummary,
)
from tests.helpers import segment, segment_summary
from tests.lock_store import ProcessLocalLockStore


def _long_summary() -> ConversationSegmentSummary:
    base = segment_summary()
    chronology = tuple(
        f"步骤{index:02d}：{'绝密回滚口令-42 ' if index == 20 else ''}" + ("详" * 520) for index in range(40)
    )
    return replace(
        base,
        overview="讨论生产发布与数据库切换方案。",
        chronology=chronology,
        corrections=("用户明确纠正：上线日期改为 2026-09-15，不是 9 月 1 日。",),
        ending_state="最终采用蓝绿发布，切换窗口锁定在 2026-09-15 晚间。",
        open_threads=("待运维确认压测窗口与回滚演练清单。",),
    )


def test_summary_search_text_and_render_preserve_structured_tail_over_long_chronology() -> None:
    summary = _long_summary()
    searchable = summary_search_text(summary)
    assert "绝密回滚口令-42" in searchable
    assert "2026-09-15" in searchable
    assert "蓝绿发布" in searchable
    assert "回滚演练清单" in searchable

    rendered = render_summary(summary, max_chars=16_000)
    assert len(rendered) <= 16_000
    assert summary.overview in rendered
    assert summary.corrections[0] in rendered
    assert summary.ending_state in rendered
    assert summary.open_threads[0] in rendered
    assert "步骤00：" in rendered
    assert "步骤39：" in rendered
    assert "省略 " in rendered and "条过程记录" in rendered
    assert "绝密回滚口令-42" not in rendered

    address = ConversationAddress(summary.conversation_id, summary.started_at.date())
    match = ConversationSummaryMatch(summary_reference(address, summary), summary, rendered)
    focused = focus_summary_match(match, ("绝密回滚口令-42",), max_chars=16_000)
    assert len(focused.content) <= 16_000
    assert "绝密回滚口令-42" in focused.content
    assert summary.overview in focused.content
    assert summary.corrections[0] in focused.content
    assert summary.ending_state in focused.content
    assert summary.open_threads[0] in focused.content


def test_render_summary_tight_budgets_preserve_priority_fields_and_keyword_excerpt() -> None:
    base = segment_summary()
    summary = replace(
        base,
        overview="总览" + ("概" * 1_800),
        chronology=("过程A：" + ("甲" * 1_200) + "关键令牌-99" + ("乙" * 100),),
        corrections=("纠正：禁止全量覆盖。",),
        ending_state="状态：等待灰度结果。",
        open_threads=("待办：核对监控告警。",),
    )
    # 优先级字段本身超过 max_chars 时，不能因为超长 overview 把后面的 corrections/ending_state/open_threads 砍光
    tight = render_summary(summary, max_chars=500)
    assert len(tight) <= 500
    assert "禁止全量覆盖" in tight
    assert "等待灰度结果" in tight
    assert "核对监控告警" in tight

    # 关键词命中的单条 chronology 本身比剩余预算更长时，围绕关键词摘录保留命中词
    with_room = replace(summary, overview="简短总览。")
    excerpted = render_summary(with_room, max_chars=260, keywords=("关键令牌-99",))
    assert len(excerpted) <= 260
    assert "关键令牌-99" in excerpted
    assert "禁止全量覆盖" in excerpted
    assert "等待灰度结果" in excerpted

    for tiny in (10, 3, 1):
        out = render_summary(summary, max_chars=tiny)
        assert out.strip()
        assert len(out) <= tiny


def _seal_and_store(
    journal: ConversationMessageJournal,
    segment_store: ConversationSummaryStore,
    address: ConversationAddress,
    *,
    start_seq: int,
    started_at: datetime,
    overview: str,
) -> ConversationSegmentSummary:
    messages = (
        ConversationMessage(
            message_id=f"{address.conversation_id}-m-{start_seq}",
            sequence=start_seq,
            role=ConversationMessageRole.PROMPT,
            occurred_at=started_at,
            content=f"prompt {overview}",
        ),
        ConversationMessage(
            message_id=f"{address.conversation_id}-m-{start_seq + 1}",
            sequence=start_seq + 1,
            role=ConversationMessageRole.COMPLETION,
            occurred_at=started_at + timedelta(minutes=5),
            content=f"reply {overview}",
        ),
    )
    journal.append(address, ConversationBatch(address.conversation_id, messages))
    sealed = journal.seal(address, through_sequence=start_seq + 1).segment
    summary = replace(segment_summary(sealed), overview=overview)
    return segment_store.create(address, sealed, summary)


def test_walk_pushes_down_date_to_without_disk_reads_and_preserves_multiday_conversations(tmp_path: Path) -> None:
    journal = ConversationMessageJournal(tmp_path, PathLock(ProcessLocalLockStore()))
    segment_store = ConversationSummaryStore(journal.layout)
    range_store = ConversationRangeSummaryStore(journal.layout)
    compactor = ConversationSummaryCompactor(
        journal,
        segment_store,
        range_store,
        ConversationRangeSummaryGenerator(object()),  # type: ignore[arg-type]
    )

    # 1) 跨天长对话：6 月 1 日开始，但 7 月 5 日仍有新段——绝不能因 started_on < date_from 而误跳
    span_addr = ConversationAddress("conv-span", date(2026, 6, 1))
    _seal_and_store(
        journal,
        segment_store,
        span_addr,
        start_seq=0,
        started_at=datetime(2026, 6, 1, 9, 0, tzinfo=UTC),
        overview="六月开篇",
    )
    _seal_and_store(
        journal,
        segment_store,
        span_addr,
        start_seq=2,
        started_at=datetime(2026, 7, 5, 9, 0, tzinfo=UTC),
        overview="跨天七月五日续聊",
    )

    # 2) 时区边界对话：started_on = date_to + 1d (7 月 6 日 01:00Z = UTC-8 的 7 月 5 日 17:00)——必须保留在安全余量内
    tz_addr = ConversationAddress("conv-tz-edge", date(2026, 7, 6))
    _seal_and_store(
        journal,
        segment_store,
        tz_addr,
        start_seq=0,
        started_at=datetime(2026, 7, 6, 1, 0, tzinfo=UTC),
        overview="时区边界摘要",
    )

    # 3) 未来对话：started_on = 7 月 8 日 > date_to + 1d——必须直接跳过，绝不读盘
    future_addr = ConversationAddress("conv-future", date(2026, 7, 8))
    _seal_and_store(
        journal,
        segment_store,
        future_addr,
        start_seq=0,
        started_at=datetime(2026, 7, 8, 10, 0, tzinfo=UTC),
        overview="未来对话摘要",
    )

    visited: list[ConversationAddress] = []
    real_frontier = compactor.frontier

    def tracking_frontier(address: ConversationAddress):
        visited.append(address)
        return real_frontier(address)

    compactor.frontier = tracking_frontier  # type: ignore[method-assign]
    reader = ConversationSummaryReader(journal, compactor, config=ConversationSummaryReaderConfig())

    filtered = reader.walk(date_from=date(2026, 7, 4), date_to=date(2026, 7, 5))
    assert future_addr not in visited
    assert span_addr in visited and tz_addr in visited
    overviews = {item.summary.overview for item in filtered}
    assert overviews == {"跨天七月五日续聊", "时区边界摘要"}

    # 无参 walk() 100% 向后兼容
    visited.clear()
    all_matches = reader.walk()
    assert len(all_matches) == 4
    assert {item.summary.overview for item in all_matches} == {
        "六月开篇",
        "跨天七月五日续聊",
        "时区边界摘要",
        "未来对话摘要",
    }

    # 空倒置区间直接返回且不读盘
    visited.clear()
    assert reader.walk(date_from=date(2026, 7, 10), date_to=date(2026, 7, 5)) == ()
    assert visited == []


def test_walk_summaries_forwards_dates_when_supported_and_preserves_zero_arg_stubs() -> None:
    sample = segment_summary(segment())
    address = ConversationAddress(sample.conversation_id, sample.started_at.date())
    match = ConversationSummaryMatch(summary_reference(address, sample), sample, "overview: sample")

    class ZeroArgStub:
        def walk(self) -> tuple[ConversationSummaryMatch, ...]:
            return (match,)

    class DateAwareStub:
        def __init__(self) -> None:
            self.calls: list[tuple[date | None, date | None]] = []

        def walk(
            self,
            *,
            date_from: date | None = None,
            date_to: date | None = None,
        ) -> tuple[ConversationSummaryMatch, ...]:
            self.calls.append((date_from, date_to))
            return (match,)

    assert walk_summaries(ZeroArgStub(), date_from=date(2026, 7, 1), date_to=date(2026, 7, 2)) == (match,)  # type: ignore[arg-type]

    aware = DateAwareStub()
    assert walk_summaries(aware, date_from=date(2026, 7, 1), date_to=date(2026, 7, 2)) == (match,)  # type: ignore[arg-type]
    assert aware.calls == [(date(2026, 7, 1), date(2026, 7, 2))]


def test_si1_search_context_reader_returns_empty_instead_of_invalid_brace_when_budget_is_one(tmp_path: Path) -> None:
    """SI-1 回归：max_summary_context_chars=1 时不能产出非法单字符 '{'，应返回空串并保持 empty=True。"""

    from habitus.memory.retrieval.context import ConversationSearchContextReader
    from habitus.memory.retrieval.model import MemorySearchServiceConfig

    journal = ConversationMessageJournal(tmp_path, PathLock(ProcessLocalLockStore()))
    segment_store = ConversationSummaryStore(journal.layout)
    range_store = ConversationRangeSummaryStore(journal.layout)
    compactor = ConversationSummaryCompactor(
        journal,
        segment_store,
        range_store,
        ConversationRangeSummaryGenerator(object()),  # type: ignore[arg-type]
    )
    address = ConversationAddress("conv-si1", date(2026, 7, 1))
    _seal_and_store(
        journal,
        segment_store,
        address,
        start_seq=0,
        started_at=datetime(2026, 7, 1, 9, 0, tzinfo=UTC),
        overview="极紧预算测试摘要",
    )

    reader = ConversationSearchContextReader(
        journal,
        compactor,
        config=MemorySearchServiceConfig(max_summary_context_chars=1),
    )
    ctx = reader.read(address)
    assert ctx.summary_context == ""
    assert ctx.empty is True
