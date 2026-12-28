"""SearchService 的材料收集、卡片读取与关系后置交付执行原语。"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, tzinfo
from typing import Any, Protocol

from habitus.foundation.observability import Observer
from habitus.foundation.workspace import ScopePolicy
from habitus.memory.conversation import (
    ConversationSummaryMatch,
    ConversationSummaryReader,
    ConversationWorkspaceStore,
)
from habitus.memory.document import MemoryDocument
from habitus.memory.lookup import expand_cold_document
from habitus.memory.model import MemoryKind
from habitus.memory.recall import MemoryRecallLifecycle, MemoryRecallTarget, MemoryTemperature
from habitus.memory.retrieval.acknowledgement import (
    MemoryColdProbeExpander,
    assemble_and_account,
    skipped_accounting_event,
)
from habitus.memory.retrieval.assembler import MemoryContextAssembler
from habitus.memory.retrieval.catalog import CatalogCard, MemoryCatalog, MemoryCatalogReader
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
from habitus.memory.retrieval.scoping import (
    classify_search_outcome,
    collect_fence_neighbors,
    pin_neighbor_targets,
    verify_disk_memories,
    verify_l2_document,
    verify_relations_scoped,
)
from habitus.memory.retrieval.steps import SearchPlan, SourceQuery
from habitus.memory.retrieval.summaries import ConversationSummaryFallbackExpander, search_summaries
from habitus.memory.snapshot import MemorySnapshotReader
from habitus.memory.uri import MemoryURI


class ConversationSummaryUseRecorder(Protocol):
    def record_use(self, references: tuple, *, used_at: datetime) -> tuple: ...


@dataclass(frozen=True)
class SearchExecDeps:
    """SearchService 传递给执行原语的只读依赖集合。"""

    catalog: MemoryCatalogReader
    snapshot_reader: MemorySnapshotReader
    recall_lifecycle: MemoryRecallLifecycle
    summaries: ConversationSummaryReader
    records: BehaviorRecordSource
    relation_expander: RelationExpander
    assembler: MemoryContextAssembler
    config: MemorySearchServiceConfig
    zone: tzinfo
    observer: Observer
    cold_probe_expander: MemoryColdProbeExpander | None = None
    summary_use_recorder: ConversationSummaryUseRecorder | None = None
    summary_expander: ConversationSummaryFallbackExpander | None = None
    workspace_store: ConversationWorkspaceStore | None = None


@dataclass
class SearchFindings:
    """一次查询里找到的材料；编号在整次查询里不变，给模型的"判"只写编号。"""

    now: datetime
    cards: dict[str, MemoryDocument] = field(default_factory=dict)
    card_temperatures: dict[MemoryURI, MemoryTemperature | None] = field(default_factory=dict)
    card_targets: dict[MemoryURI, MemoryRecallTarget] = field(default_factory=dict)
    card_fields: dict[MemoryURI, dict[str, object]] = field(default_factory=dict)
    neighbor_targets: dict[MemoryURI, MemoryRecallTarget] = field(default_factory=dict)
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
    read_degraded: bool = False

    def begin_next_round(self) -> None:
        self.prior_used, self.used = self.used, None
        self.judged = (frozenset((*self.cards, *self.records, *self.summaries)), frozenset(self.full_records))

    def fallback_keys(self) -> list[str]:
        all_keys = [*self.cards, *self.records, *self.summaries]
        if self.prior_used is None:
            return all_keys
        added = [k for k in all_keys if k not in self.judged[0] or k in (self.full_records - self.judged[1])]
        return [*self.prior_used, *added] or all_keys

    def degrade(
        self, stage: MemorySearchDegradationStage, error: BaseException | str, *, read_stage: bool = True
    ) -> None:
        """每个阶段只记第一次的错误类型；读阶段降级单独记标，供 Fail-Closed 门禁裁决。"""

        if read_stage:
            self.read_degraded = True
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


async def gather_plan(
    deps: SearchExecDeps,
    plan: SearchPlan,
    catalog: MemoryCatalog,
    kinds: tuple[MemoryKind, ...],
    found: SearchFindings,
    *,
    policy: ScopePolicy,
    fail_closed: bool,
    kinds_exhausted: bool = False,
) -> None:
    cards = await _collect_planned_cards(
        deps, plan, catalog, kinds, found, policy=policy, fail_closed=fail_closed, kinds_exhausted=kinds_exhausted
    )
    await read_cards(deps, cards, found, policy=policy, fail_closed=fail_closed)
    if plan.records is not None and not policy.is_scoped:
        try:
            await find_records(deps, plan.records, found)
        except Exception as exc:
            found.degrade(MemorySearchDegradationStage.RECORDS, exc)
    if plan.summaries is not None:
        try:
            await find_summaries(deps, plan.summaries, found, policy=policy)
        except Exception as exc:
            found.degrade(MemorySearchDegradationStage.SUMMARIES, exc)


async def _collect_planned_cards(
    deps: SearchExecDeps,
    plan: SearchPlan,
    catalog: MemoryCatalog,
    kinds: tuple[MemoryKind, ...],
    found: SearchFindings,
    *,
    policy: ScopePolicy,
    fail_closed: bool,
    kinds_exhausted: bool = False,
) -> tuple[CatalogCard, ...]:
    cards: list[CatalogCard] = []
    skipped_cold: list[str] = []
    for item in plan.read:
        if item in found.records:
            found.full_records.add(item)
            continue
        card = catalog.find(item)
        if card is None:
            found.notes.append(f"清单里没有 {item}，没有读。")
            if fail_closed:
                found.degrade(MemorySearchDegradationStage.VERIFICATION, "UnknownCatalogPath")
            continue
        found.collect_card(card, cards, skipped_cold)
    if plan.card_keywords and not kinds_exhausted:
        exclude = frozenset((*found.card_uris(), *(card.uri for card in cards)))
        try:
            if policy.is_scoped or not policy.include_profile:
                matched = await asyncio.to_thread(
                    deps.catalog.match_cards,
                    catalog,
                    plan.card_keywords,
                    deps.config.max_reads_per_round,
                    kinds=kinds,
                    exclude=exclude,
                    now=found.now,
                    scope_policy=policy,
                    on_recall_failure=lambda err: found.degrade(MemorySearchDegradationStage.RECALL_LIFECYCLE, err),
                )
            else:
                matched = await asyncio.to_thread(
                    deps.catalog.match_cards,
                    catalog,
                    plan.card_keywords,
                    deps.config.max_reads_per_round,
                    kinds=kinds,
                    exclude=exclude,
                    now=found.now,
                )
        except Exception as exc:
            found.degrade(MemorySearchDegradationStage.CATALOG, exc)
            matched = ()
        for card in matched:
            found.collect_card(card, cards, skipped_cold)
    if skipped_cold:
        found.notes.append(f"最冷卡片每次检索最多展开 1 张，本次跳过：{'、'.join(dict.fromkeys(skipped_cold))}。")
    return tuple(cards)


async def read_cards(
    deps: SearchExecDeps,
    cards: tuple[CatalogCard, ...],
    found: SearchFindings,
    *,
    policy: ScopePolicy,
    fail_closed: bool,
) -> None:
    if not cards:
        return
    unique = tuple(dict.fromkeys(cards))
    try:
        batch = await asyncio.to_thread(deps.snapshot_reader.read_many, tuple(card.uri for card in unique))
    except Exception as exc:
        found.degrade(MemorySearchDegradationStage.CATALOG, exc)
        return
    for card in unique:
        snapshot = batch.get(str(card.uri))
        if snapshot is None or not snapshot.exists or snapshot.value is None:
            found.notes.append(f"{card.path} 读的时候已经不在了。")
            if fail_closed or policy.is_scoped:
                found.degrade(MemorySearchDegradationStage.VERIFICATION, "MissingCardSnapshot")
            continue
        document = snapshot.value
        if card.temperature is MemoryTemperature.COLD_2 and deps.cold_probe_expander is not None:
            try:
                expander_fn: Any = deps.cold_probe_expander.expand_for_probe
                supports_strict = "strict" in inspect.signature(expander_fn).parameters
                probe = (
                    (lambda doc, fn=expander_fn: fn(doc, strict=True))
                    if ((fail_closed or policy.is_scoped) and supports_strict)
                    else expander_fn
                )
                document = await asyncio.to_thread(expand_cold_document, document, probe)
            except Exception as exc:
                found.degrade(MemorySearchDegradationStage.VERIFICATION, exc)
                continue
        mismatch = verify_l2_document(document, card.target, policy)
        if mismatch is not None:
            found.degrade(MemorySearchDegradationStage.VERIFICATION, mismatch)
            continue
        found.card_id(document)
        found.card_temperatures[card.uri] = card.temperature
        found.card_fields[card.uri] = dict(document.fields)
        found.card_targets[card.uri] = MemoryRecallTarget(
            card.uri, snapshot.value.metadata.revision, snapshot.value.metadata.created_at
        )


async def find_records(deps: SearchExecDeps, query: SourceQuery, found: SearchFindings) -> None:
    available = await asyncio.to_thread(deps.records.days)
    days, earliest_dropped = days_in_range_with_earliest(
        available, query.date_from, query.date_to, max_days=deps.config.max_record_days
    )
    if not days:
        return
    if earliest_dropped is not None:
        found.note_once(record_days_truncation_note(days, earliest_dropped, max_days=deps.config.max_record_days))
    batch = await asyncio.to_thread(deps.records.read_days, days)
    if batch.failed_days:
        found.degrade(MemorySearchDegradationStage.RECORDS, "FailedRecordDays")
        found.notes.append(
            "这些日子的记录这次没读出来：" + "、".join(day.isoformat() for day in batch.failed_days) + "。"
        )
    records = tuple(sorted(batch.records, key=lambda record: (record.started_at, record.address)))
    if query.empty:
        for record in records[-deps.config.max_record_list :]:
            found.record_id(record, full=False)
    elif query.date_from is not None or query.date_to is not None:
        for record in records[: deps.config.max_record_list]:
            found.record_id(record, full=False)
    if len(records) > deps.config.max_record_list and not query.keywords:
        where = "最近" if query.empty else "前"
        found.notes.append(
            f"{days[0]} 到 {days[-1]} 共 {len(records)} 条记录，只列出了{where} {deps.config.max_record_list} 条。"
        )
    if query.keywords:
        hits, total = search_records(records, query.keywords, limit=deps.config.max_record_hits)
        for record in hits:
            found.record_id(record, full=True)
        if total > len(hits):
            found.notes.append(f"关键词在记录里命中 {total} 条，只给了命中词最多的 {len(hits)} 条。")


async def find_summaries(
    deps: SearchExecDeps,
    query: SourceQuery,
    found: SearchFindings,
    *,
    policy: ScopePolicy,
) -> None:
    matches = await asyncio.to_thread(
        search_summaries,
        deps.summaries,
        query=query,
        zone=deps.zone,
        limit=deps.config.max_summary_hits,
        expander=deps.summary_expander,
        workspace_store=deps.workspace_store,
        scope_policy=policy,
        on_verification_error=lambda err: found.degrade(MemorySearchDegradationStage.VERIFICATION, err),
    )
    for match in matches:
        found.summary_id(match, prefer_new=bool(query.keywords))


def select_findings(
    found: SearchFindings,
    used: tuple[str, ...] | None,
    limit: int,
    *,
    fail_closed: bool,
) -> tuple[tuple[MemoryMatchedMemory, ...], tuple[BehaviorRecord, ...], tuple[ConversationSummaryMatch, ...]]:
    keys = list(used) if used is not None else found.fallback_keys()
    memories: list[MemoryMatchedMemory] = []
    records: list[BehaviorRecord] = []
    summaries: list[ConversationSummaryMatch] = []
    for key in dict.fromkeys(keys):
        if key in found.cards:
            if len(memories) < limit:
                document = found.cards[key]
                uri = MemoryURI.from_address(document.address)
                memories.append(MemoryMatchedMemory(document, found.card_temperatures.get(uri)))
        elif key in found.records:
            records.append(found.records[key])
        elif key in found.summaries:
            summaries.append(found.summaries[key])
        elif fail_closed and used is not None:
            found.degrade(MemorySearchDegradationStage.VERIFICATION, "UnknownMaterialKey")
    return tuple(memories), tuple(records), tuple(summaries)


async def hand_over_result(
    deps: SearchExecDeps,
    query: str,
    kinds: tuple[MemoryKind, ...],
    selected: tuple[tuple[MemoryMatchedMemory, ...], tuple[BehaviorRecord, ...], tuple[ConversationSummaryMatch, ...]],
    found: SearchFindings,
    *,
    now: datetime,
    deadline: float,
    policy: ScopePolicy,
    fail_closed: bool,
) -> MemorySearchResult:
    """补一跳关系、L2 终验与 Fail-Closed 门禁，再按预算裁切与纯记账。"""

    memories, records, summaries = selected
    if not (fail_closed and found.read_degraded):
        memories = await _expand_relations(
            deps, memories, deadline, policy=policy, fail_closed=fail_closed, found=found
        )
        memories, rel_leaked = verify_relations_scoped(memories, policy)
        if rel_leaked:
            found.degrade(MemorySearchDegradationStage.VERIFICATION, "ForeignRelationLeak")
        found.neighbor_targets.update(pin_neighbor_targets(memories))
    if fail_closed and found.read_degraded:
        return _degraded_result(query, kinds, found)
    pre = deps.assembler.assemble(memories, records=records, summaries=summaries, notes=tuple(found.notes), now=now)
    orig_related = {m.uri: len(m.related) for m in memories}
    trimmed_rel_uris = frozenset(m.uri for m in pre.memories if len(m.related) < orig_related.get(m.uri, 0))
    memories_trimmed = len(pre.memories) < len(memories)
    memories = await _verify_memories(deps, pre.memories, found, policy=policy, fail_closed=fail_closed)
    if fail_closed and found.read_degraded:
        return _degraded_result(query, kinds, found)
    assembly, accounting = await assemble_and_account(
        memories, records=records, summaries=summaries, notes=tuple(found.notes), assembler=deps.assembler,
        targets=found.card_targets, used_at=now, seconds=max(0.0, deadline - time.monotonic() - 0.05),
        recall_lifecycle=deps.recall_lifecycle, expander=deps.cold_probe_expander, atomic=fail_closed or policy.is_scoped,
        fence_targets=collect_fence_neighbors(memories, found.neighbor_targets),
        snapshot_reader=deps.snapshot_reader if (fail_closed or policy.is_scoped) else None,
        policy=policy if policy.is_scoped else None,
    )  # fmt: skip
    assembly = await _finalize_assembly(deps, assembly, accounting, found, policy=policy, now=now, fail_closed=fail_closed, memories_trimmed=memories_trimmed, trimmed_rel_uris=trimmed_rel_uris)  # fmt: skip
    if fail_closed and found.read_degraded:
        return _degraded_result(query, kinds, found)
    await _record_summary_use(
        deps.summary_use_recorder, assembly.summaries, now, deadline, lambda stage, err: found.degrade(stage, err, read_stage=False),
    )  # fmt: skip
    return _final_result(query, kinds, assembly, found, fail_closed=fail_closed)


async def _finalize_assembly(
    deps: SearchExecDeps, assembly, accounting, found: SearchFindings, *, policy: ScopePolicy, now: datetime,
    fail_closed: bool, memories_trimmed: bool, trimmed_rel_uris: frozenset[MemoryURI] = frozenset(),
):  # fmt: skip
    if accounting.rejected:
        found.degrade(MemorySearchDegradationStage.VERIFICATION, "RevisionFenceLost")
    verified = await _verify_memories(deps, assembly.memories, found, policy=policy, fail_closed=fail_closed)
    if verified != assembly.memories:
        assembly = deps.assembler.assemble(verified, records=assembly.records, summaries=assembly.summaries, notes=tuple(found.notes), now=now)  # fmt: skip
    if (
        memories_trimmed or any(m.uri in trimmed_rel_uris for m in assembly.memories)
    ) and not assembly.budget_exhausted:
        assembly = replace(assembly, budget_exhausted=True)
    if not (fail_closed and found.read_degraded) and accounting.skipped:
        found.degrade(MemorySearchDegradationStage.RECALL_LIFECYCLE, accounting.error_type or "TimeoutError", read_stage=False)  # fmt: skip
        deps.observer.record(skipped_accounting_event(accounting.skipped, accounting.error_type))
    return assembly


async def _verify_memories(
    deps: SearchExecDeps,
    memories: tuple[MemoryMatchedMemory, ...],
    found: SearchFindings,
    *,
    policy: ScopePolicy,
    fail_closed: bool,
) -> tuple[MemoryMatchedMemory, ...]:
    return await verify_disk_memories(
        deps.snapshot_reader, memories, card_targets=found.card_targets, card_temperatures=found.card_temperatures,
        card_fields=found.card_fields, neighbor_targets=found.neighbor_targets, degrade=found.degrade,
        policy=policy, fail_closed=fail_closed,
    )  # fmt: skip


def _final_result(
    query: str, kinds: tuple[MemoryKind, ...], assembly, found: SearchFindings, *, fail_closed: bool = False
) -> MemorySearchResult:
    outcome, safe_to_use = classify_search_outcome(
        has_evidence=bool(assembly.memories or assembly.records or assembly.summaries),
        read_degraded=found.read_degraded,
    )
    context = "" if (fail_closed and outcome != "grounded") else assembly.context
    return MemorySearchResult(
        query=query,
        kinds=kinds,
        memories=assembly.memories,
        records=assembly.records,
        summaries=assembly.summaries,
        context=context,
        budget_exhausted=assembly.budget_exhausted,
        rounds=found.rounds,
        timed_out=found.timed_out,
        notes=tuple(found.notes),
        degradations=tuple(found.degradations),
        outcome=outcome,
        safe_to_use=safe_to_use,
    )


def _degraded_result(query: str, kinds: tuple[MemoryKind, ...], found: SearchFindings) -> MemorySearchResult:
    return MemorySearchResult(
        query=query,
        kinds=kinds,
        memories=(),
        records=(),
        summaries=(),
        context="",
        budget_exhausted=False,
        rounds=found.rounds,
        timed_out=found.timed_out,
        notes=tuple(found.notes),
        degradations=tuple(found.degradations),
        outcome="degraded",
        safe_to_use=False,
    )


async def _expand_relations(
    deps: SearchExecDeps,
    memories: tuple[MemoryMatchedMemory, ...],
    deadline: float,
    *,
    policy: ScopePolicy,
    fail_closed: bool,
    found: SearchFindings,
) -> tuple[MemoryMatchedMemory, ...]:
    remaining = deadline - time.monotonic() - deps.config.accounting_reserve_seconds / 2
    if not memories:
        return memories
    strict_relations = policy.is_scoped or fail_closed
    if remaining <= 0:
        if strict_relations:
            found.degrade(MemorySearchDegradationStage.RELATIONS, "TimeoutError")
        return memories
    try:
        if strict_relations:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    deps.relation_expander.expand,
                    memories,
                    scope_policy=policy,
                    on_recall_error=lambda err: found.degrade(MemorySearchDegradationStage.RECALL_LIFECYCLE, err),
                ),
                remaining,
            )
        return await asyncio.wait_for(asyncio.to_thread(deps.relation_expander.expand, memories), remaining)
    except Exception as exc:
        if strict_relations:
            found.degrade(MemorySearchDegradationStage.RELATIONS, exc)
        return memories


async def _record_summary_use(
    recorder: ConversationSummaryUseRecorder | None,
    summaries: tuple[ConversationSummaryMatch, ...],
    now: datetime,
    deadline: float,
    degrade: Callable[[MemorySearchDegradationStage, BaseException | str], None],
) -> None:
    remaining = deadline - time.monotonic() - 0.02
    if recorder is None or not summaries:
        return
    if remaining <= 0:
        degrade(MemorySearchDegradationStage.SUMMARIES, "TimeoutError")
        return
    try:
        await asyncio.wait_for(
            asyncio.to_thread(
                recorder.record_use,
                tuple(item.reference for item in summaries),
                used_at=now,
            ),
            remaining,
        )
    except Exception as exc:
        degrade(MemorySearchDegradationStage.SUMMARIES, exc)


__all__ = [
    "ConversationSummaryUseRecorder",
    "SearchExecDeps",
    "SearchFindings",
    "find_records",
    "find_summaries",
    "gather_plan",
    "hand_over_result",
    "read_cards",
    "select_findings",
]
