"""面向 Agent 的只读记忆检索：清单 → 挑 → 找 → 判，最多再走一轮。

能查三处：四类卡片、每一轮的记录、会话摘要。整次查询（含"被用到"的记账）有一个总时间上限，到点就把已经
找到的交出去，不返回空。模型不可用时只交出档案并写明原因，不拿关键词匹配顶替"挑"和"判"。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, tzinfo
from typing import Protocol

from habitus.foundation.observability import NullObserver, Observer
from habitus.memory.conversation import (
    ConversationAddress,
    ConversationSummaryMatch,
    ConversationSummaryReader,
)
from habitus.memory.document import MemoryDocument
from habitus.memory.lookup import expand_cold_document
from habitus.memory.model import MemoryAddress, MemoryKind
from habitus.memory.recall import MemoryRecallLifecycle, MemoryRecallTarget, MemoryTemperature
from habitus.memory.retrieval.acknowledgement import (
    MemoryColdProbeExpander,
    assemble_and_account,
    search_observation_event,
    skipped_accounting_event,
)
from habitus.memory.retrieval.assembler import MemoryContextAssembler
from habitus.memory.retrieval.catalog import CatalogCard, MemoryCatalog, MemoryCatalogReader
from habitus.memory.retrieval.context import ConversationSearchContext, ConversationSearchContextReader
from habitus.memory.retrieval.materials import render_judge_materials
from habitus.memory.retrieval.model import (
    MemoryMatchedMemory,
    MemorySearchDegradation,
    MemorySearchDegradationStage,
    MemorySearchResult,
    MemorySearchServiceConfig,
)
from habitus.memory.retrieval.records import (
    BehaviorRecord,
    BehaviorRecordSource,
    days_in_range_with_earliest,
    record_days_truncation_note,
    search_records,
)
from habitus.memory.retrieval.relations import RelationExpander
from habitus.memory.retrieval.request import MemorySearchRequestNormalizer
from habitus.memory.retrieval.steps import SearchPlan, SearchSteps, SourceQuery
from habitus.memory.retrieval.summaries import ConversationSummaryFallbackExpander, search_summaries
from habitus.memory.snapshot import MemorySnapshotReader
from habitus.memory.uri import MemoryURI
from habitus.model_client import BRIEFS, ModelErrorRule, StructuredChatClient, model_failure

_PROFILE_URI = MemoryURI.from_address(MemoryAddress.profile())


class ConversationSummaryUseRecorder(Protocol):
    def record_use(self, references: tuple, *, used_at: datetime) -> tuple: ...


@dataclass
class _Found:
    """一次查询里找到的材料；编号在整次查询里不变，给模型的"判"只写编号。"""

    now: datetime
    cards: dict[str, MemoryDocument] = field(default_factory=dict)
    card_temperatures: dict[MemoryURI, MemoryTemperature | None] = field(default_factory=dict)
    card_targets: dict[MemoryURI, MemoryRecallTarget] = field(default_factory=dict)
    records: dict[str, BehaviorRecord] = field(default_factory=dict)
    full_records: set[str] = field(default_factory=set)
    summaries: dict[str, ConversationSummaryMatch] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    degradations: list[MemorySearchDegradation] = field(default_factory=list)
    cold_picked: bool = False
    rounds: int = 0
    used: tuple[str, ...] | None = None
    prior_used: tuple[str, ...] | None = None
    judged: tuple[frozenset[str], frozenset[str]] = (frozenset(), frozenset())
    model_down: bool = False
    timed_out: bool = False

    def begin_next_round(self) -> None:
        self.prior_used, self.used = self.used, None
        self.judged = (frozenset((*self.cards, *self.records, *self.summaries)), frozenset(self.full_records))

    def fallback_keys(self) -> list[str]:
        all_keys = [*self.cards, *self.records, *self.summaries]
        if self.prior_used is None:
            return all_keys
        added = [k for k in all_keys if k not in self.judged[0] or k in (self.full_records - self.judged[1])]
        return [*self.prior_used, *added] or all_keys

    def degrade(self, stage: MemorySearchDegradationStage, error: BaseException | str) -> None:
        """每个阶段只记第一次的错误类型。"""

        name = error if isinstance(error, str) else type(error).__name__
        if all(item.stage is not stage for item in self.degradations):
            self.degradations.append(MemorySearchDegradation(stage, name))

    def card_id(self, document: MemoryDocument) -> str:
        uri = MemoryURI.from_address(document.address)
        for key, value in self.cards.items():
            if MemoryURI.from_address(value.address) == uri:
                return key
        key = f"c{len(self.cards) + 1}"
        self.cards[key] = document
        return key

    def record_id(self, record: BehaviorRecord, *, full: bool) -> str:
        for key, value in self.records.items():
            if value.address == record.address:
                if full:
                    self.full_records.add(key)
                return key
        self.records[key := f"r{len(self.records) + 1}"] = record
        if full:
            self.full_records.add(key)
        return key

    def summary_id(self, match: ConversationSummaryMatch, *, prefer_new: bool = False) -> str:
        for key, value in self.summaries.items():
            if value.reference.identity == match.reference.identity:
                if prefer_new and value.content != match.content:
                    self.summaries[key] = match
                return key
        self.summaries[key := f"s{len(self.summaries) + 1}"] = match
        return key

    def card_uris(self) -> tuple[MemoryURI, ...]:
        return tuple(MemoryURI.from_address(doc.address) for doc in self.cards.values())

    def note_once(self, note: str) -> None:
        if note not in self.notes:
            self.notes.append(note)

    def collect_card(self, card: CatalogCard, cards: list[CatalogCard], skipped_cold: list[str]) -> None:
        if card.temperature is MemoryTemperature.COLD_2:
            if card in cards or card.uri in self.card_targets:
                return
            if self.cold_picked:
                skipped_cold.append(card.path)
                return
            self.cold_picked = True
        cards.append(card)


class SearchService:
    """按"清单 → 挑 → 找 → 判"交出完整、可溯源、受预算约束的记忆上下文。"""

    def __init__(
        self,
        *,
        catalog: MemoryCatalogReader,
        snapshot_reader: MemorySnapshotReader,
        client: StructuredChatClient,
        recall_lifecycle: MemoryRecallLifecycle,
        conversation_context: ConversationSearchContextReader,
        summaries: ConversationSummaryReader,
        records: BehaviorRecordSource,
        zone: tzinfo,
        config: MemorySearchServiceConfig | None = None,
        cold_probe_expander: MemoryColdProbeExpander | None = None,
        summary_use_recorder: ConversationSummaryUseRecorder | None = None,
        summary_expander: ConversationSummaryFallbackExpander | None = None,
        clock: Callable[[], datetime] | None = None,
        observer: Observer | None = None,
    ) -> None:
        resolved = config or MemorySearchServiceConfig()
        if conversation_context.config != resolved:
            raise ValueError("SearchService and Conversation context reader must share one search config")
        self.catalog = catalog
        self.snapshot_reader = snapshot_reader
        self.recall_lifecycle = recall_lifecycle
        self.conversation_context = conversation_context
        self.summaries = summaries
        self.records = records
        self.zone = zone
        self.config = resolved
        self.steps = SearchSteps(client, config=resolved)
        self.assembler = MemoryContextAssembler(zone=zone, config=resolved)
        self.relation_expander = RelationExpander(
            snapshot_reader=snapshot_reader, config=resolved, recall_lifecycle=recall_lifecycle
        )
        self.cold_probe_expander = cold_probe_expander
        self.summary_use_recorder = summary_use_recorder
        self.summary_expander = summary_expander
        self.clock = clock or (lambda: datetime.now(UTC))
        self.observer = observer or NullObserver()
        self.request_normalizer = MemorySearchRequestNormalizer(resolved)

    async def search(
        self,
        query: str,
        *,
        conversation: ConversationAddress | None = None,
        limit: int | None = None,
        kinds: tuple[MemoryKind, ...] = (),
    ) -> MemorySearchResult:
        request = self.request_normalizer.normalize(query, limit=limit, kinds=kinds)
        started = time.monotonic()
        deadline = started + self.config.time_limit_seconds
        now = self._timestamp()
        found = _Found(now)
        try:
            async with asyncio.timeout(max(0.0, deadline - self.config.accounting_reserve_seconds - time.monotonic())):
                await self._look(request.query, request.kinds, conversation, now, found)
        except TimeoutError:
            found.timed_out = True
            found.degrade(MemorySearchDegradationStage.TIME_LIMIT, "TimeoutError")
            found.notes.append("查资料到了时间上限，交出的是到那时已经找到的全部材料。")
        selected = (
            (await self._profile_only(found, deadline), (), ())
            if found.model_down
            else self._selected(found, found.used, request.limit)
        )
        result = await self._hand_over(request.query, request.kinds, selected, found, now, deadline)
        self.observer.record(search_observation_event(result, started))
        return result

    async def _look(
        self,
        query: str,
        kinds: tuple[MemoryKind, ...],
        conversation: ConversationAddress | None,
        now: datetime,
        found: _Found,
    ) -> None:
        """清单 → 挑 → 找 → 判，不够最多再走一轮；挑这一步模型不可用就记下，由调用方只交档案。"""

        context = await self._conversation(conversation, found.degrade)
        catalog = await self._catalog(kinds, now, found, found.degrade)
        background, listing = _background(now, self.zone), catalog.render()
        try:
            plan = await self.steps.pick(background=background, query=query, catalog=listing, context=context)
        except Exception as exc:
            found.degrade(MemorySearchDegradationStage.PICK, exc)
            found.model_down = True
            found.notes.append(_model_down_note(exc))
            return
        await self._gather(plan, catalog, kinds, found, found.degrade)
        found.rounds = 1
        while True:
            last = found.rounds >= self.config.max_rounds
            try:
                verdict = await self.steps.judge(
                    background=background,
                    query=query,
                    catalog=listing,
                    context=context,
                    materials=lambda max_chars: self._materials(found, max_chars=max_chars),
                    last=last,
                )
            except Exception as exc:
                _record_judge_failure(found, exc)
                return
            found.used, found.prior_used = verdict.use, None
            if verdict.enough or last or verdict.next is None or verdict.next.empty:
                return
            # 补查轮开始前分离上一轮未结的 used，防止下一轮判超时或失败时丢掉新查材料
            found.begin_next_round()
            await self._gather(verdict.next, catalog, kinds, found, found.degrade)
            found.rounds += 1

    async def _hand_over(
        self,
        query: str,
        kinds: tuple[MemoryKind, ...],
        selected: tuple[
            tuple[MemoryMatchedMemory, ...], tuple[BehaviorRecord, ...], tuple[ConversationSummaryMatch, ...]
        ],
        found: _Found,
        now: datetime,
        deadline: float,
    ) -> MemorySearchResult:
        """补一跳关系、先按预算裁切再在剩下的时间里记账，最后交出上下文。"""

        memories, records, summaries = selected
        memories = await self._relations(memories, deadline)
        assembly, accounting = await assemble_and_account(
            memories,
            records=records,
            summaries=summaries,
            notes=tuple(found.notes),
            assembler=self.assembler,
            targets=found.card_targets,
            used_at=now,
            seconds=max(0.0, deadline - time.monotonic() - 0.05),
            recall_lifecycle=self.recall_lifecycle,
            expander=self.cold_probe_expander,
        )
        if accounting.skipped:
            found.degrade(MemorySearchDegradationStage.RECALL_LIFECYCLE, accounting.error_type or "TimeoutError")
            self.observer.record(skipped_accounting_event(accounting.skipped, accounting.error_type))
        await self._record_summary_use(assembly.summaries, now, deadline, found.degrade)
        return MemorySearchResult(
            query=query,
            kinds=kinds,
            memories=assembly.memories,
            records=assembly.records,
            summaries=assembly.summaries,
            context=assembly.context,
            budget_exhausted=assembly.budget_exhausted,
            rounds=found.rounds,
            timed_out=found.timed_out,
            notes=tuple(found.notes),
            degradations=tuple(found.degradations),
        )

    async def _conversation(
        self,
        address: ConversationAddress | None,
        degrade: Callable[[MemorySearchDegradationStage, BaseException | str], None],
    ) -> ConversationSearchContext | None:
        if address is None:
            return None
        try:
            return await asyncio.to_thread(self.conversation_context.read, address)
        except Exception as exc:
            degrade(MemorySearchDegradationStage.CONVERSATION_CONTEXT, exc)
            return None

    async def _catalog(
        self,
        kinds: tuple[MemoryKind, ...],
        now: datetime,
        found: _Found,
        degrade: Callable[[MemorySearchDegradationStage, BaseException | str], None],
    ) -> MemoryCatalog:
        """读各目录的概览拼清单；读不出就按没有卡片清单继续并说明。"""

        def recall_failed(error: BaseException) -> None:
            degrade(MemorySearchDegradationStage.RECALL_LIFECYCLE, error)

        try:
            catalog = await asyncio.to_thread(self.catalog.read, kinds=kinds, now=now, on_recall_failure=recall_failed)
        except Exception as exc:
            degrade(MemorySearchDegradationStage.CATALOG, exc)
            found.notes.append("记忆卡片清单这次读不出来（概览损坏），只查了每一轮的记录和会话摘要。")
            return MemoryCatalog((), ())
        found.notes.extend(catalog.notes)
        return catalog

    async def _gather(
        self,
        plan: SearchPlan,
        catalog: MemoryCatalog,
        kinds: tuple[MemoryKind, ...],
        found: _Found,
        degrade: Callable[[MemorySearchDegradationStage, BaseException | str], None],
    ) -> None:
        cards: list[CatalogCard] = []
        skipped_cold: list[str] = []
        for item in plan.read:
            if item in found.records:
                found.full_records.add(item)
                continue
            card = catalog.find(item)
            if card is None:
                found.notes.append(f"清单里没有 {item}，没有读。")
                continue
            found.collect_card(card, cards, skipped_cold)
        if plan.card_keywords:
            exclude = frozenset((*found.card_uris(), *(card.uri for card in cards)))
            try:
                matched = await asyncio.to_thread(
                    self.catalog.match_cards,
                    catalog,
                    plan.card_keywords,
                    self.config.max_reads_per_round,
                    kinds=kinds,
                    exclude=exclude,
                    now=found.now,
                )
            except Exception as exc:
                degrade(MemorySearchDegradationStage.CATALOG, exc)
                matched = ()
            for card in matched:
                found.collect_card(card, cards, skipped_cold)
        if skipped_cold:
            found.notes.append(f"最冷卡片每次检索最多展开 1 张，本次跳过：{'、'.join(dict.fromkeys(skipped_cold))}。")
        await self._read_cards(tuple(cards), found)
        if plan.records is not None:
            try:
                await self._find_records(plan.records, found)
            except Exception as exc:
                degrade(MemorySearchDegradationStage.RECORDS, exc)
        if plan.summaries is not None:
            try:
                await self._find_summaries(plan.summaries, found)
            except Exception as exc:
                degrade(MemorySearchDegradationStage.SUMMARIES, exc)

    async def _read_cards(self, cards: tuple[CatalogCard, ...], found: _Found) -> None:
        if not cards:
            return
        unique = tuple(dict.fromkeys(cards))
        batch = await asyncio.to_thread(self.snapshot_reader.read_many, tuple(card.uri for card in unique))
        for card in unique:
            snapshot = batch.get(str(card.uri))
            if snapshot is None or not snapshot.exists or snapshot.value is None:
                found.notes.append(f"{card.path} 读的时候已经不在了。")
                continue
            document = snapshot.value
            if card.temperature is MemoryTemperature.COLD_2 and self.cold_probe_expander is not None:
                document = await asyncio.to_thread(
                    expand_cold_document, document, self.cold_probe_expander.expand_for_probe
                )
            found.card_id(document)
            found.card_temperatures[card.uri] = card.temperature
            found.card_targets[card.uri] = MemoryRecallTarget(
                card.uri, snapshot.value.metadata.revision, snapshot.value.metadata.created_at
            )

    async def _find_records(self, query: SourceQuery, found: _Found) -> None:
        available = await asyncio.to_thread(self.records.days)
        days, earliest_dropped = days_in_range_with_earliest(
            available, query.date_from, query.date_to, max_days=self.config.max_record_days
        )
        if not days:
            return
        if earliest_dropped is not None:
            found.note_once(record_days_truncation_note(days, earliest_dropped, max_days=self.config.max_record_days))
        batch = await asyncio.to_thread(self.records.read_days, days)
        if batch.failed_days:
            found.notes.append(
                "这些日子的记录这次没读出来：" + "、".join(day.isoformat() for day in batch.failed_days) + "。"
            )
        records = tuple(sorted(batch.records, key=lambda record: (record.started_at, record.address)))
        if query.empty:  # 没给日期也没给关键词：列最近的
            for record in records[-self.config.max_record_list :]:
                found.record_id(record, full=False)
        elif query.date_from is not None or query.date_to is not None:
            for record in records[: self.config.max_record_list]:
                found.record_id(record, full=False)
        if len(records) > self.config.max_record_list and not query.keywords:
            where = "最近" if query.empty else "前"
            found.notes.append(
                f"{days[0]} 到 {days[-1]} 共 {len(records)} 条记录，只列出了{where} {self.config.max_record_list} 条。"
            )
        if query.keywords:
            hits, total = search_records(records, query.keywords, limit=self.config.max_record_hits)
            for record in hits:
                found.record_id(record, full=True)
            if total > len(hits):
                found.notes.append(f"关键词在记录里命中 {total} 条，只给了命中词最多的 {len(hits)} 条。")

    async def _find_summaries(self, query: SourceQuery, found: _Found) -> None:
        matches = await asyncio.to_thread(
            search_summaries,
            self.summaries,
            query=query,
            zone=self.zone,
            limit=self.config.max_summary_hits,
            expander=self.summary_expander,
        )
        for match in matches:
            found.summary_id(match, prefer_new=bool(query.keywords))

    def _materials(self, found: _Found, *, max_chars: int | None = None) -> str:
        return render_judge_materials(
            cards=found.cards,
            records=found.records,
            full_records=found.full_records,
            summaries=found.summaries,
            notes=found.notes,
            zone=self.zone,
            max_chars=self.config.max_material_chars if max_chars is None else max_chars,
        )

    def _selected(
        self,
        found: _Found,
        used: tuple[str, ...] | None,
        limit: int,
    ) -> tuple[tuple[MemoryMatchedMemory, ...], tuple[BehaviorRecord, ...], tuple[ConversationSummaryMatch, ...]]:
        """判断写了用哪些就交哪些；没走完判断（到点或判断失败）就交全部找到的。卡片按 ``limit`` 截。"""

        keys = list(used) if used is not None else found.fallback_keys()
        memories: list[MemoryMatchedMemory] = []
        records: list[BehaviorRecord] = []
        summaries: list[ConversationSummaryMatch] = []
        for key in dict.fromkeys(keys):
            if key in found.cards and len(memories) < limit:
                document = found.cards[key]
                uri = MemoryURI.from_address(document.address)
                memories.append(MemoryMatchedMemory(document, found.card_temperatures.get(uri)))
            elif key in found.records:
                records.append(found.records[key])
            elif key in found.summaries:
                summaries.append(found.summaries[key])
        return tuple(memories), tuple(records), tuple(summaries)

    async def _profile_only(self, found: _Found, deadline: float) -> tuple[MemoryMatchedMemory, ...]:
        """只交出档案；读档案也在总时间上限里，来不及就什么也不交。"""

        remaining = deadline - time.monotonic() - self.config.accounting_reserve_seconds / 2
        try:
            snapshot = await asyncio.wait_for(asyncio.to_thread(self.snapshot_reader.read, _PROFILE_URI), remaining)
        except Exception:
            return ()
        if not snapshot.exists or snapshot.value is None:
            return ()
        document = snapshot.value
        found.card_targets[_PROFILE_URI] = MemoryRecallTarget(
            _PROFILE_URI, document.metadata.revision, document.metadata.created_at
        )
        return (MemoryMatchedMemory(document),)

    async def _relations(
        self, memories: tuple[MemoryMatchedMemory, ...], deadline: float
    ) -> tuple[MemoryMatchedMemory, ...]:
        """一跳关系也在时间上限里补：来不及或读出错就不补。"""

        remaining = deadline - time.monotonic() - self.config.accounting_reserve_seconds / 2
        if not memories or remaining <= 0:
            return memories
        try:
            return await asyncio.wait_for(asyncio.to_thread(self.relation_expander.expand, memories), remaining)
        except Exception:
            return memories

    async def _record_summary_use(
        self,
        summaries: tuple[ConversationSummaryMatch, ...],
        now: datetime,
        deadline: float,
        degrade: Callable[[MemorySearchDegradationStage, BaseException | str], None],
    ) -> None:
        remaining = deadline - time.monotonic() - 0.02
        if self.summary_use_recorder is None or not summaries:
            return
        if remaining <= 0:
            degrade(MemorySearchDegradationStage.SUMMARIES, "TimeoutError")
            return
        try:
            await asyncio.wait_for(
                asyncio.to_thread(
                    self.summary_use_recorder.record_use,
                    tuple(item.reference for item in summaries),
                    used_at=now,
                ),
                remaining,
            )
        except Exception as exc:
            degrade(MemorySearchDegradationStage.SUMMARIES, exc)

    def _timestamp(self) -> datetime:
        timestamp = self.clock()
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("memory search clock must return a timezone-aware datetime")
        return timestamp.astimezone(UTC)


def _background(now: datetime, zone: tzinfo) -> str:
    local = now.astimezone(zone)
    offset = local.strftime("%z")
    return (
        f"今天是 {local:%Y-%m-%d}，时间都是当地时间（UTC{offset[:3]}:{offset[3:]}）。资料有三处：\n"
        "1. 记忆卡片：从过去对话里整理出的长期结论（档案、偏好、人和项目、工具），下面给出清单，每张一行：路径 — 说明。\n"
        "2. 每一轮的记录：用户每和助手说一轮话就有一条，有时刻、名字、目标、概要、步骤；同类事情会反复出现很多次。"
        "可以按日期范围列出（只给时刻和名字），也可以按关键词搜（给整条内容；关键词是子串匹配、任一命中即算）。\n"
        "3. 会话摘要：每段对话一份，比每一轮的记录多一些前后经过和收尾时的状态；可以按日期范围和关键词找。"
    )


def _record_judge_failure(found: _Found, error: BaseException) -> None:
    found.degrade(MemorySearchDegradationStage.JUDGE, error)
    failure = model_failure(error)
    if (found.cards or found.records or found.summaries) and (
        found.rounds > 1 or failure is None or failure.rule is ModelErrorRule.INPUT
    ):
        reason = f"未能完成：{BRIEFS[failure.cause_kind]}" if failure and failure.cause_kind else "出现异常，"
        found.notes.append(f"查资料的判断阶段{reason}交出的是已经找到的材料。")
        return
    found.model_down = True
    found.notes.append(_model_down_note(error))


def _model_down_note(error: BaseException) -> str:
    failure = model_failure(error)
    if failure is not None and failure.cause_kind is not None:
        return f"查资料用的模型这次没能用：{BRIEFS[failure.cause_kind]}所以只交出了档案。"
    return "查资料用的模型这次没给出能用的答复，所以只交出了档案。"


__all__ = ["ConversationSummaryFallbackExpander", "ConversationSummaryUseRecorder", "SearchService"]
