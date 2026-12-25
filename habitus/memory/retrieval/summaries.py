"""召回阶段对会话摘要前沿的检索、Range/Archive 有界下钻与关键词优先展开。"""

from __future__ import annotations

import inspect
from datetime import date, tzinfo
from typing import Protocol

from habitus.memory.conversation import ConversationSummaryMatch, ConversationSummaryReader, summary_reader
from habitus.memory.retrieval.records import keyword_hits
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
) -> tuple[ConversationSummaryMatch, ...]:
    """按日期与关键词搜索活跃摘要前沿；外层未命中时对 Range/Archive 做有界子摘要下钻，再按关键词聚焦展开。"""

    matches = summary_reader.walk_summaries(reader, date_from=query.date_from, date_to=query.date_to)
    selected: list[tuple[int, ConversationSummaryMatch]] = []
    unmatched_ranges: list[ConversationSummaryMatch] = []
    for match in matches:
        if not _overlaps(match, query.date_from, query.date_to, zone):
            continue
        hits = _summary_hits(match, query.keywords)
        if hits:
            selected.append((hits, match))
        elif query.keywords and isinstance(match.summary, ConversationRangeSummary):
            unmatched_ranges.append(match)
    if unmatched_ranges and expander is not None:
        selected.extend(_drill_down_ranges(expander, unmatched_ranges, query.keywords))
    selected.sort(key=lambda item: (-item[0], -item[1].started_at.timestamp(), item[1].reference.identity))
    max_chars = reader.config.max_record_chars
    results: list[ConversationSummaryMatch] = []
    for _hits, match in selected[:limit]:
        focused = summary_reader.focus_summary_match(match, query.keywords, max_chars=max_chars)
        if expander is not None:
            focused = _expand_summary(expander, focused, max_chars, query.keywords)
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


def _drill_down_ranges(
    expander: ConversationSummaryFallbackExpander,
    ranges: list[ConversationSummaryMatch],
    keywords: tuple[str, ...],
) -> list[tuple[int, ConversationSummaryMatch]]:
    matcher = getattr(expander, "match_children", None)
    if matcher is None:
        return []
    ordered = sorted(ranges, key=lambda item: (-item.started_at.timestamp(), item.reference.identity))
    remaining = _MAX_SUMMARY_CHILD_SCAN
    matched: list[tuple[int, ConversationSummaryMatch]] = []
    for item in ordered:
        if remaining <= 0:
            break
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
) -> ConversationSummaryMatch:
    if keywords and "keywords" in inspect.signature(expander.expand).parameters:
        return expander.expand(match, max_chars=max_chars, keywords=keywords)
    return expander.expand(match, max_chars=max_chars)


__all__ = ["ConversationSummaryFallbackExpander", "search_summaries"]
