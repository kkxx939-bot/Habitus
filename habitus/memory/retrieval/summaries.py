"""召回阶段对会话摘要前沿的检索、Range/Archive 有界下钻与关键词优先展开。"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from datetime import date, tzinfo
from typing import Any, Protocol

from habitus.foundation.workspace import ScopePolicy, WorkspaceScopeMode
from habitus.memory.conversation import (
    ConversationAddress,
    ConversationSummaryMatch,
    ConversationSummaryReader,
    ConversationWorkspaceStore,
    summary_reader,
)
from habitus.memory.retrieval.records import keyword_hits
from habitus.memory.retrieval.scoping import verify_summary_match_scoped
from habitus.memory.retrieval.steps import SourceQuery
from habitus.pre.conversation import ConversationRangeSummary

_MAX_SUMMARY_CHILD_SCAN = 500


class ConversationSummaryFallbackExpander(Protocol):
    """把 Range/Archive 摘要按来源链临时补上子摘要语义（``ConversationSummaryExpander`` 满足它）。"""

    def expand(
        self,
        match: ConversationSummaryMatch,
        *,
        max_chars: int,
        keywords: tuple[str, ...] = (),
    ) -> ConversationSummaryMatch: ...


def search_summaries(
    reader: ConversationSummaryReader,
    *,
    query: SourceQuery,
    zone: tzinfo,
    limit: int,
    expander: ConversationSummaryFallbackExpander | None,
    workspace_store: ConversationWorkspaceStore | None = None,
    scope_policy: ScopePolicy | None = None,
    on_verification_error: Callable[[str], None] | None = None,
) -> tuple[ConversationSummaryMatch, ...]:
    """按日期与关键词搜索活跃摘要前沿；外层未命中时对 Range/Archive 做有界子摘要下钻，再按关键词聚焦展开。"""

    policy = scope_policy or ScopePolicy.unscoped()
    if policy.mode is WorkspaceScopeMode.GLOBAL_ONLY:
        return ()
    matches = summary_reader.walk_summaries(reader, date_from=query.date_from, date_to=query.date_to)
    allowed_source = _source_verifier(workspace_store, policy, on_verification_error) if policy.is_scoped else None
    selected: list[tuple[int, ConversationSummaryMatch]] = []
    unmatched_ranges: list[ConversationSummaryMatch] = []
    for match in matches:
        if not _overlaps(match, query.date_from, query.date_to, zone):
            continue
        if policy.is_scoped:
            allowed, degraded = verify_summary_match_scoped(match, workspace_store, policy)
            if degraded and on_verification_error is not None:
                on_verification_error("SummaryWorkspaceVerificationError")
            if not allowed:
                continue
        hits = _summary_hits(match, query.keywords)
        if hits:
            selected.append((hits, match))
        elif query.keywords and isinstance(match.summary, ConversationRangeSummary):
            unmatched_ranges.append(match)
    if unmatched_ranges and expander is not None:
        selected.extend(_drill_down_ranges(expander, unmatched_ranges, query.keywords, allowed_source=allowed_source))
    selected.sort(key=lambda item: (-item[0], -item[1].started_at.timestamp(), item[1].reference.identity))
    max_chars = reader.config.max_record_chars
    results: list[ConversationSummaryMatch] = []
    for _hits, match in selected[:limit]:
        focused = summary_reader.focus_summary_match(match, query.keywords, max_chars=max_chars)
        if expander is not None:
            focused = _expand_summary(expander, focused, max_chars, query.keywords, allowed_source=allowed_source)
        results.append(focused)
    return tuple(results)


def _overlaps(match: ConversationSummaryMatch, date_from: date | None, date_to: date | None, zone: tzinfo) -> bool:
    return (date_to is None or match.started_at.astimezone(zone).date() <= date_to) and (
        date_from is None or match.ended_at.astimezone(zone).date() >= date_from
    )


def _summary_hits(match: ConversationSummaryMatch, keywords: tuple[str, ...]) -> int:
    if not keywords:
        return 1
    return keyword_hits(summary_reader.summary_search_text(match.summary), keywords) or keyword_hits(
        summary_reader.strip_summary_chrome(match.content), keywords
    )


def _source_verifier(
    workspace_store: ConversationWorkspaceStore | None,
    policy: ScopePolicy,
    on_verification_error: Callable[[str], None] | None,
) -> Callable[[ConversationAddress, int, int], bool]:
    def allowed(address: ConversationAddress, start_seq: int, end_seq: int) -> bool:
        if workspace_store is None:
            if on_verification_error is not None:
                on_verification_error("MissingWorkspaceStore")
            return False
        verdict = workspace_store.verify_range(address, start_seq, end_seq, policy)
        if verdict.degraded and on_verification_error is not None:
            on_verification_error("SummaryChildWorkspaceVerificationError")
        return verdict.allowed

    return allowed


def _drill_down_ranges(
    expander: ConversationSummaryFallbackExpander,
    ranges: list[ConversationSummaryMatch],
    keywords: tuple[str, ...],
    *,
    allowed_source: Callable[[ConversationAddress, int, int], bool] | None = None,
) -> list[tuple[int, ConversationSummaryMatch]]:
    matcher = getattr(expander, "match_children", None)
    if matcher is None:
        return []
    supports_allowed = "allowed_source" in inspect.signature(matcher).parameters
    ordered = sorted(ranges, key=lambda item: (-item.started_at.timestamp(), item.reference.identity))
    remaining = _MAX_SUMMARY_CHILD_SCAN
    matched: list[tuple[int, ConversationSummaryMatch]] = []
    for item in ordered:
        if remaining <= 0:
            break
        if supports_allowed and allowed_source is not None:
            hits, reads = matcher(item, keywords, max_reads=remaining, allowed_source=allowed_source)
        else:
            hits, reads = matcher(item, keywords, max_reads=remaining)
        remaining -= max(0, int(reads))
        if hits > 0:
            matched.append((int(hits), item))
    return matched


def _expand_summary(
    expander: ConversationSummaryFallbackExpander,
    match: ConversationSummaryMatch,
    max_chars: int,
    keywords: tuple[str, ...],
    *,
    allowed_source: Callable[[ConversationAddress, int, int], bool] | None = None,
) -> ConversationSummaryMatch:
    params = inspect.signature(expander.expand).parameters
    expand_fn: Any = expander.expand
    if keywords and "keywords" in params and allowed_source is not None and "allowed_source" in params:
        return expand_fn(match, max_chars=max_chars, keywords=keywords, allowed_source=allowed_source)
    if keywords and "keywords" in params:
        return expander.expand(match, max_chars=max_chars, keywords=keywords)
    if allowed_source is not None and "allowed_source" in params:
        return expand_fn(match, max_chars=max_chars, allowed_source=allowed_source)
    return expander.expand(match, max_chars=max_chars)


__all__ = ["ConversationSummaryFallbackExpander", "_expand_summary", "_source_verifier", "search_summaries"]
