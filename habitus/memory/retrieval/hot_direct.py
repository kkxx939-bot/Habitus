"""小仓直通（HotDirect）预加载与完备布尔判定（M1）。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo

from habitus.foundation.workspace import ScopePolicy, WorkspaceScopeMode
from habitus.memory.conversation import (
    ConversationAddress,
    ConversationSummaryMatch,
    ConversationSummaryReader,
    ConversationWorkspaceStore,
    summary_reader,
)
from habitus.memory.retrieval.catalog import CatalogCard, MemoryCatalog
from habitus.memory.retrieval.materials import _ITEM_TRUNCATED_SUFFIX, _TRUNCATED_SUFFIX
from habitus.memory.retrieval.model import MemorySearchDegradationStage, MemorySearchServiceConfig
from habitus.memory.retrieval.scoping import verify_summary_match_scoped
from habitus.memory.retrieval.summaries import ConversationSummaryFallbackExpander, _expand_summary, _source_verifier
from habitus.pre.conversation import ConversationRangeSummary

_TRUNCATED_MARKERS = (
    _TRUNCATED_SUFFIX.strip(),
    _ITEM_TRUNCATED_SUFFIX.strip(),
    "- ...（省略 ",
)


@dataclass(frozen=True)
class HotDirectPreload:
    """小仓直通预加载结果。"""

    eligible: bool
    has_unfetched: bool
    skip_judge_empty: bool


def is_hot_direct_eligible(
    catalog: MemoryCatalog,
    *,
    policy: ScopePolicy,
    config: MemorySearchServiceConfig,
    read_degraded: bool,
) -> bool:
    """仅在严格作用域、无未列出卡片、正常卡片数未超阈值且无读降级时走 HotDirect。"""

    if not policy.is_scoped or read_degraded:
        return False
    if catalog.unlisted_count > 0:
        return False
    return len(catalog.cards) <= config.hot_direct_max_cards


async def run_hot_direct_preload(
    *,
    catalog: MemoryCatalog,
    policy: ScopePolicy,
    config: MemorySearchServiceConfig,
    now: datetime,
    zone: tzinfo,
    read_cards: Callable[[tuple[CatalogCard, ...]], Awaitable[None]],
    summaries_reader: ConversationSummaryReader,
    summary_expander: ConversationSummaryFallbackExpander | None,
    workspace_store: ConversationWorkspaceStore | None,
    record_summary: Callable[[ConversationSummaryMatch], object],
    degrade: Callable[[MemorySearchDegradationStage, BaseException | str], None],
    is_read_degraded: Callable[[], bool],
    materials_preview: Callable[[], str],
    has_any_materials: Callable[[], bool],
) -> HotDirectPreload:
    """跳过 pick，预加载全部本仓/全局常规卡片与近期本仓摘要，并给出精确完备布尔 ``has_unfetched``。"""

    if not is_hot_direct_eligible(catalog, policy=policy, config=config, read_degraded=is_read_degraded()):
        return HotDirectPreload(eligible=False, has_unfetched=True, skip_judge_empty=False)
    if catalog.cards:
        await read_cards(catalog.cards)
    has_unfetched_summaries = await _preload_workspace_summaries(
        policy=policy,
        config=config,
        now=now,
        zone=zone,
        summaries_reader=summaries_reader,
        summary_expander=summary_expander,
        workspace_store=workspace_store,
        record_summary=record_summary,
        degrade=degrade,
    )
    material_truncated = any(marker in materials_preview() for marker in _TRUNCATED_MARKERS)
    has_unfetched = (
        bool(catalog.cold or catalog.hidden or catalog.overview_omitted or catalog.notes)
        or has_unfetched_summaries
        or material_truncated
        or is_read_degraded()
    )
    return HotDirectPreload(
        eligible=True,
        has_unfetched=has_unfetched,
        skip_judge_empty=(not has_unfetched) and (not has_any_materials()),
    )


async def _preload_workspace_summaries(
    *,
    policy: ScopePolicy,
    config: MemorySearchServiceConfig,
    now: datetime,
    zone: tzinfo,
    summaries_reader: ConversationSummaryReader,
    summary_expander: ConversationSummaryFallbackExpander | None,
    workspace_store: ConversationWorkspaceStore | None,
    record_summary: Callable[[ConversationSummaryMatch], object],
    degrade: Callable[[MemorySearchDegradationStage, BaseException | str], None],
) -> bool:
    """仅扫描本仓索引命中的会话地址，用活跃摘要集合与已加载集合做精确差集证明完备性（零全库扫描、零时区盲区）。"""

    if policy.mode is not WorkspaceScopeMode.STRICT_WORKSPACE:
        return False
    if workspace_store is None:
        degrade(MemorySearchDegradationStage.VERIFICATION, "MissingWorkspaceStore")
        return True
    today = now.astimezone(zone).date()
    cutoff = today - timedelta(days=config.hot_direct_record_days - 1)
    try:
        matches, has_unfetched = await asyncio.to_thread(
            _collect_scoped_summaries,
            workspace_store=workspace_store,
            summaries_reader=summaries_reader,
            summary_expander=summary_expander,
            policy=policy,
            cutoff=cutoff,
            today=today,
            zone=zone,
            limit=config.max_summary_hits,
            on_verification_error=lambda err: degrade(MemorySearchDegradationStage.VERIFICATION, err),
        )
    except Exception as exc:
        degrade(MemorySearchDegradationStage.SUMMARIES, exc)
        return True
    for match in matches:
        record_summary(match)
    return has_unfetched


def _collect_scoped_summaries(
    *,
    workspace_store: ConversationWorkspaceStore,
    summaries_reader: ConversationSummaryReader,
    summary_expander: ConversationSummaryFallbackExpander | None,
    policy: ScopePolicy,
    cutoff: date,
    today: date,
    zone: tzinfo,
    limit: int,
    on_verification_error: Callable[[str], None],
) -> tuple[tuple[ConversationSummaryMatch, ...], bool]:
    addresses, degraded = workspace_store.scoped_addresses(policy)
    if degraded:
        on_verification_error("WorkspaceLedgerDegraded")
    allowed_source = _source_verifier(workspace_store, policy, on_verification_error)
    recent: list[ConversationSummaryMatch] = []
    has_unfetched = degraded
    for address in addresses:
        active = _read_active_safe(summaries_reader, address, on_verification_error)
        if active is None:
            has_unfetched = True
            continue
        for match in active:
            allowed, verify_degraded = verify_summary_match_scoped(match, workspace_store, policy)
            if verify_degraded:
                on_verification_error("SummaryWorkspaceVerificationError")
                has_unfetched = True
            if not allowed:
                continue
            start_day = match.started_at.astimezone(zone).date()
            end_day = match.ended_at.astimezone(zone).date()
            if start_day <= today and end_day >= cutoff:
                recent.append(match)
            else:
                has_unfetched = True
    recent.sort(key=lambda item: (-item.started_at.timestamp(), item.reference.identity))
    if len(recent) > limit:
        has_unfetched = True
    max_chars = summaries_reader.config.max_record_chars
    loaded: list[ConversationSummaryMatch] = []
    for match in recent[:limit]:
        focused = summary_reader.focus_summary_match(match, (), max_chars=max_chars)
        if summary_expander is not None:
            focused = _expand_summary(summary_expander, focused, max_chars, (), allowed_source=allowed_source)
        if _summary_incomplete(focused):
            has_unfetched = True
        loaded.append(focused)
    return tuple(loaded), has_unfetched


def _read_active_safe(
    summaries_reader: ConversationSummaryReader,
    address: ConversationAddress,
    on_verification_error: Callable[[str], None],
) -> tuple[ConversationSummaryMatch, ...] | None:
    try:
        return summaries_reader.active(address)
    except Exception:
        on_verification_error("SummaryReadError")
        return None


def _summary_incomplete(match: ConversationSummaryMatch) -> bool:
    if any(marker in match.content for marker in _TRUNCATED_MARKERS):
        return True
    if isinstance(match.summary, ConversationRangeSummary) and match.summary.source_refs:
        # Range/Archive 摘要在无关键词预加载下若存在子摘要，允许第 2 轮按关键词聚焦下钻
        return True
    return False


__all__ = ["HotDirectPreload", "is_hot_direct_eligible", "run_hot_direct_preload"]
