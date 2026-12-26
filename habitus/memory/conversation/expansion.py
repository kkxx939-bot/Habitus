"""按不可变 source_refs/digest 临时展开 Summary 来源链，不改变活跃前沿。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace

from habitus.memory.conversation.compaction import ConversationRangeSummaryStore
from habitus.memory.conversation.layout import ConversationAddress
from habitus.memory.conversation.summary import ConversationSummaryStore
from habitus.memory.conversation.summary_reader import render_summary, summary_search_text
from habitus.memory.conversation.summary_reference import ConversationSummaryMatch
from habitus.pre.conversation import (
    ConversationRangeSummary,
    ConversationRangeSummaryStage,
    ConversationSegmentSummary,
    ConversationSummarySourceKind,
)


class ConversationSummaryExpansionError(RuntimeError):
    """Summary 来源链缺失、摘要被篡改或超过展开边界。"""


class ConversationSummaryExpander:
    """召回后按需补充子摘要语义；不恢复为永久活跃索引记录。"""

    def __init__(
        self,
        segment_store: ConversationSummaryStore,
        range_store: ConversationRangeSummaryStore,
        *,
        max_source_reads: int = 10_000,
    ) -> None:
        if segment_store.layout.root != range_store.layout.root:
            raise ValueError("Summary expander stores must share one Conversation root")
        if not 1 <= max_source_reads <= 100_000:
            raise ValueError("Summary expansion max_source_reads is outside its supported range")
        self.segment_store = segment_store
        self.range_store = range_store
        self.max_source_reads = max_source_reads

    def match_children(
        self,
        match: ConversationSummaryMatch,
        keywords: tuple[str, ...],
        *,
        max_reads: int,
        allowed_source: Callable[[ConversationAddress, int, int], bool] | None = None,
    ) -> tuple[int, int]:
        """在 ``max_reads`` 读盘预算内沿来源链下钻匹配子摘要关键词，返回 ``(最高命中词数, 已读数)``。

        存储损坏（缺件、摘要篡改、环）按原样抛出 ``ConversationSummaryExpansionError``，不静默掩盖。
        """

        folded = tuple(kw.casefold() for kw in keywords if kw)
        if not folded or max_reads <= 0 or isinstance(match.summary, ConversationSegmentSummary):
            return 0, 0
        best = 0
        reads = [0]
        seen: set[tuple[str, str]] = set()
        budget = min(max_reads, self.max_source_reads)
        for source in self._walk(match.reference.address, match.summary, seen, reads):
            if allowed_source is not None and not allowed_source(
                match.reference.address, source.start_sequence, source.end_sequence
            ):
                if reads[0] >= budget:
                    break
                continue
            hits = _keyword_hits(summary_search_text(source), folded)
            if hits > best:
                best = hits
                if best >= len(folded):
                    break
            if reads[0] >= budget:
                break
        return best, reads[0]

    def expand(
        self,
        match: ConversationSummaryMatch,
        *,
        max_chars: int,
        keywords: tuple[str, ...] = (),
        allowed_source: Callable[[ConversationAddress, int, int], bool] | None = None,
    ) -> ConversationSummaryMatch:
        if max_chars <= 0:
            raise ValueError("Summary expansion max_chars must be positive")
        if isinstance(match.summary, ConversationSegmentSummary):
            return match
        folded = tuple(kw.casefold() for kw in keywords if kw)
        if folded:
            return self._expand_focused(
                match, max_chars=max_chars, folded_keywords=folded, allowed_source=allowed_source
            )
        blocks = [match.content.strip()]
        used = len(blocks[0])
        seen: set[tuple[str, str]] = set()
        reads = [0]
        for source in self._walk(match.reference.address, match.summary, seen, reads):
            if allowed_source is not None and not allowed_source(
                match.reference.address, source.start_sequence, source.end_sequence
            ):
                continue
            block = self._block(source)
            required = len(block) + 1
            if used + required > max_chars:
                break
            blocks.append(block)
            used += required
        if len(blocks) == 1:
            return match
        return replace(match, content="\n".join(blocks))

    def _expand_focused(
        self,
        match: ConversationSummaryMatch,
        *,
        max_chars: int,
        folded_keywords: tuple[str, ...],
        allowed_source: Callable[[ConversationAddress, int, int], bool] | None = None,
    ) -> ConversationSummaryMatch:
        assert isinstance(match.summary, ConversationRangeSummary)
        leaves, intermediates = self._collect_descendants(
            match.reference.address, match.summary, allowed_source=allowed_source
        )
        candidates = _select_focused_candidates(leaves, intermediates, folded_keywords)
        ordered = _rank_for_keywords(candidates, folded_keywords)
        has_match = any(hits > 0 for hits, _idx, _item in ordered)
        header = match.content.strip()
        if has_match and len(header) > max_chars // 3:
            header = render_summary(match.summary, max_chars=max(1, max_chars // 3), keywords=folded_keywords).strip()
        used = len(header)
        chosen: list[tuple[int, str]] = []
        for hits, idx, item in ordered:
            remaining = max_chars - used - 1
            if remaining <= 0:
                break
            block = self._block(item)
            if len(block) > remaining:
                if hits == 0:
                    continue
                block = self._block_bounded(item, max_chars=remaining, keywords=folded_keywords)
                if not block:
                    continue
            chosen.append((idx, block))
            used += len(block) + 1
        if not chosen:
            return match
        chosen.sort(key=lambda pair: pair[0])
        return replace(match, content="\n".join([header, *(block for _idx, block in chosen)]))

    def _collect_descendants(
        self,
        address: ConversationAddress,
        parent: ConversationRangeSummary,
        *,
        allowed_source: Callable[[ConversationAddress, int, int], bool] | None = None,
    ) -> tuple[list[ConversationSegmentSummary], list[ConversationRangeSummary]]:
        seen: set[tuple[str, str]] = set()
        reads = [0]
        leaves: list[ConversationSegmentSummary] = []
        intermediates: list[ConversationRangeSummary] = []
        for source in self._walk(address, parent, seen, reads):
            if allowed_source is not None and not allowed_source(address, source.start_sequence, source.end_sequence):
                continue
            if isinstance(source, ConversationSegmentSummary):
                leaves.append(source)
            else:
                intermediates.append(source)
        return leaves, intermediates

    def _walk(
        self,
        address: ConversationAddress,
        parent: ConversationRangeSummary,
        seen: set[tuple[str, str]],
        reads: list[int],
    ) -> Iterator[ConversationSegmentSummary | ConversationRangeSummary]:
        for reference in parent.source_refs:
            if reads[0] >= self.max_source_reads:
                raise ConversationSummaryExpansionError("Summary expansion exceeds max_source_reads")
            key = (reference.kind.value, reference.summary_id)
            if key in seen:
                raise ConversationSummaryExpansionError("Summary source graph contains a cycle or duplicate")
            seen.add(key)
            source = self._read_source(address, reference.kind, reference.summary_id)
            reads[0] += 1
            if source.digest != reference.digest:
                raise ConversationSummaryExpansionError("Summary source digest does not match its parent")
            yield source
            if isinstance(source, ConversationRangeSummary):
                yield from self._walk(address, source, seen, reads)

    def _read_source(
        self,
        address: ConversationAddress,
        kind: ConversationSummarySourceKind,
        summary_id: str,
    ) -> ConversationSegmentSummary | ConversationRangeSummary:
        source: ConversationSegmentSummary | ConversationRangeSummary | None
        if kind is ConversationSummarySourceKind.SEGMENT:
            source = self.segment_store.try_read_by_id(address, summary_id)
        elif kind is ConversationSummarySourceKind.RANGE:
            source = self.range_store.try_read(address, ConversationRangeSummaryStage.RANGE, summary_id)
        else:
            raise ConversationSummaryExpansionError("Summary source reference kind is unsupported")
        if source is None:
            raise ConversationSummaryExpansionError("Summary source recovery artifact is missing")
        return source

    @staticmethod
    def _block(summary: ConversationSegmentSummary | ConversationRangeSummary) -> str:
        identifier = summary.segment_id if isinstance(summary, ConversationSegmentSummary) else summary.range_id
        stage = "segment" if isinstance(summary, ConversationSegmentSummary) else summary.stage.value
        lines = [
            f'<conversation_summary_source stage="{stage}" summary_id="{identifier}">',
            f"overview: {summary.overview}",
            "chronology:",
            *(f"- {item}" for item in summary.chronology),
        ]
        if summary.corrections:
            lines.extend(("corrections:", *(f"- {item}" for item in summary.corrections)))
        lines.append(f"ending_state: {summary.ending_state}")
        if summary.open_threads:
            lines.extend(("open_threads:", *(f"- {item}" for item in summary.open_threads)))
        lines.append("</conversation_summary_source>")
        return "\n".join(lines)

    @staticmethod
    def _block_bounded(
        summary: ConversationSegmentSummary | ConversationRangeSummary,
        *,
        max_chars: int,
        keywords: tuple[str, ...],
    ) -> str:
        identifier = summary.segment_id if isinstance(summary, ConversationSegmentSummary) else summary.range_id
        stage = "segment" if isinstance(summary, ConversationSegmentSummary) else summary.stage.value
        open_tag = f'<conversation_summary_source stage="{stage}" summary_id="{identifier}">'
        close_tag = "</conversation_summary_source>"
        inner_budget = max_chars - len(open_tag) - len(close_tag) - 2
        if inner_budget < 24:
            return ""
        body = render_summary(summary, max_chars=inner_budget, keywords=keywords).strip()
        if not body:
            return ""
        block = f"{open_tag}\n{body}\n{close_tag}"
        return block if len(block) <= max_chars else ""


def _keyword_hits(text: str, folded_keywords: Iterable[str]) -> int:
    lowered = text.casefold()
    return sum(1 for kw in folded_keywords if kw and kw in lowered)


def _select_focused_candidates(
    leaves: list[ConversationSegmentSummary],
    intermediates: list[ConversationRangeSummary],
    folded_keywords: tuple[str, ...],
) -> list[ConversationSegmentSummary | ConversationRangeSummary]:
    if leaves and any(_keyword_hits(summary_search_text(item), folded_keywords) > 0 for item in leaves):
        return list(leaves)
    if intermediates and any(_keyword_hits(summary_search_text(item), folded_keywords) > 0 for item in intermediates):
        return [*intermediates, *leaves]
    return list(leaves) if leaves else list(intermediates)


def _rank_for_keywords(
    candidates: list[ConversationSegmentSummary | ConversationRangeSummary],
    folded_keywords: tuple[str, ...],
) -> list[tuple[int, int, ConversationSegmentSummary | ConversationRangeSummary]]:
    scored = [
        (_keyword_hits(summary_search_text(item), folded_keywords), idx, item) for idx, item in enumerate(candidates)
    ]
    matched = sorted((s for s in scored if s[0] > 0), key=lambda x: (-x[0], -x[1]))
    unmatched = [s for s in scored if s[0] == 0]
    tail_head: list[tuple[int, int, ConversationSegmentSummary | ConversationRangeSummary]] = []
    lo, hi = 0, len(unmatched) - 1
    while lo <= hi:
        tail_head.append(unmatched[hi])
        if lo != hi:
            tail_head.append(unmatched[lo])
        lo += 1
        hi -= 1
    return [*matched, *tail_head]


__all__ = ["ConversationSummaryExpander", "ConversationSummaryExpansionError"]
