"""读取各 Conversation 当前有效的 Summary 前沿，供检索按日期或关键词查找。

Summary 文件是唯一真相源；这里只读，不建索引、不改生命周期。没有索引，一次查找要读全部当前有效的摘要。
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, replace
from datetime import UTC, date, timedelta
from typing import Protocol

from habitus.memory.conversation.compaction import ConversationSummaryCompactor
from habitus.memory.conversation.layout import ConversationAddress
from habitus.memory.conversation.messages import ConversationMessageJournal
from habitus.memory.conversation.summary_reference import (
    ConversationSummary,
    ConversationSummaryMatch,
    ConversationSummaryReference,
    summary_reference,
)

_OMISSION_PREFIX = "- ...（省略 "
_OMISSION_SUFFIX = " 条过程记录）"
_LABEL_PREFIXES = ("overview: ", "ending_state: ")
_LABEL_HEADERS = frozenset({"chronology:", "corrections:", "open_threads:"})


class ConversationSummaryRetirementFilter(Protocol):
    def hidden(self, reference: ConversationSummaryReference) -> bool: ...


@dataclass(frozen=True)
class ConversationSummaryReaderConfig:
    """限制一次遍历读多少份摘要、每份交给模型的文字多长。"""

    max_records: int = 100_000
    max_records_per_conversation: int = 30_000
    max_record_chars: int = 16_000

    def __post_init__(self) -> None:
        for name, value, minimum, maximum in (
            ("max_records", self.max_records, 1, 100_000_000),
            ("max_records_per_conversation", self.max_records_per_conversation, 1, 1_000_000),
            ("max_record_chars", self.max_record_chars, 1, 1_000_000),
        ):
            if not minimum <= value <= maximum:
                raise ValueError(f"summary reader {name} must be between {minimum} and {maximum}")
        if self.max_records_per_conversation > self.max_records:
            raise ValueError("summary records per Conversation cannot exceed total records")


class ConversationSummaryReader:
    """按 Conversation 读当前不重叠的活跃摘要前沿；退休中的 Archive 不出现。"""

    def __init__(
        self,
        journal: ConversationMessageJournal,
        compactor: ConversationSummaryCompactor,
        *,
        config: ConversationSummaryReaderConfig | None = None,
        retirement_store: ConversationSummaryRetirementFilter | None = None,
    ) -> None:
        if compactor.journal is not journal:
            raise ValueError("summary reader must share the Conversation journal")
        self.journal = journal
        self.compactor = compactor
        self.config = config or ConversationSummaryReaderConfig()
        self.retirement_store = retirement_store

    def active(self, address: ConversationAddress) -> tuple[ConversationSummaryMatch, ...]:
        """读取单个 Conversation 当前不重叠的活跃摘要前沿。"""

        summaries = self.compactor.frontier(address).active
        if len(summaries) > self.config.max_records_per_conversation:
            raise ValueError("active Conversation Summary frontier exceeds its reader bound")
        return tuple(
            self._match(address, summary)
            for summary in summaries
            if self.retirement_store is None or not self.retirement_store.hidden(summary_reference(address, summary))
        )

    def walk(
        self,
        *,
        date_from: date | None = None,
        date_to: date | None = None,
    ) -> tuple[ConversationSummaryMatch, ...]:
        """有界遍历活跃摘要；对 ``date_to`` 做目录级安全下推（留 1 天全球时区余量），不误跳跨天长对话。"""

        if date_from is not None and date_to is not None and date_from > date_to:
            return ()
        max_started_on = date_to + timedelta(days=1) if date_to is not None and date_to < date.max else None
        min_ended_on = date_from - timedelta(days=1) if date_from is not None and date_from > date.min else None
        matches: dict[str, ConversationSummaryMatch] = {}
        for address in self.journal.list_addresses():
            if max_started_on is not None and address.started_on > max_started_on:
                continue
            for match in self.active(address):
                if max_started_on is not None and match.started_at.astimezone(UTC).date() > max_started_on:
                    continue
                if min_ended_on is not None and match.ended_at.astimezone(UTC).date() < min_ended_on:
                    continue
                if match.reference.identity in matches:
                    raise ValueError("Conversation Summary identity is duplicated")
                matches[match.reference.identity] = match
                if len(matches) > self.config.max_records:
                    raise ValueError("Conversation Summary walk exceeded its record bound")
        return tuple(matches[identity] for identity in sorted(matches))

    def _match(self, address: ConversationAddress, summary: ConversationSummary) -> ConversationSummaryMatch:
        reference = summary_reference(address, summary)
        return ConversationSummaryMatch(
            reference,
            summary,
            render_summary(summary, max_chars=self.config.max_record_chars),
        )


def summary_search_text(summary: ConversationSummary) -> str:
    """拼接摘要全部未截断的结构化字段，供检索关键词匹配。"""

    return "\n".join(
        (
            summary.overview,
            *summary.chronology,
            *summary.corrections,
            summary.ending_state,
            *summary.open_threads,
        )
    )


def strip_summary_chrome(content: str) -> str:
    """去掉渲染标签与省略占位行，供兼容非标准 match.content 时的兜底关键词匹配。"""

    lines: list[str] = []
    for raw in content.splitlines():
        if raw in _LABEL_HEADERS or (raw.startswith(_OMISSION_PREFIX) and raw.endswith(_OMISSION_SUFFIX)):
            continue
        cleaned = raw
        for prefix in _LABEL_PREFIXES:
            if cleaned.startswith(prefix):
                cleaned = cleaned.removeprefix(prefix)
                break
        lines.append(cleaned)
    return "\n".join(lines)


def walk_summaries(
    reader: ConversationSummaryReader,
    *,
    date_from: date | None = None,
    date_to: date | None = None,
) -> tuple[ConversationSummaryMatch, ...]:
    """调用 ``reader.walk``，有日期筛选且目标支持参数时安全下推，保持无参测试桩兼容。"""

    if date_from is None and date_to is None:
        return reader.walk()
    parameters = inspect.signature(reader.walk).parameters
    if (
        "date_from" in parameters
        and "date_to" in parameters
        or any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values())
    ):
        return reader.walk(date_from=date_from, date_to=date_to)
    return reader.walk()


def focus_summary_match(
    match: ConversationSummaryMatch,
    keywords: tuple[str, ...],
    *,
    max_chars: int,
) -> ConversationSummaryMatch:
    """当关键词命中了展示文本里被省略的结构化内容或过程条目时，按关键词重排渲染预算。"""

    if not keywords:
        return match
    summary_hits = _keyword_hits(summary_search_text(match.summary), keywords)
    if not summary_hits:
        return match
    content_hits = _keyword_hits(strip_summary_chrome(match.content), keywords)
    missing_chronology = any(
        _keyword_hits(item, keywords) and item not in match.content for item in match.summary.chronology
    )
    if summary_hits > content_hits or missing_chronology:
        return replace(match, content=render_summary(match.summary, max_chars=max_chars, keywords=keywords))
    return match


def render_summary(
    summary: ConversationSummary,
    *,
    max_chars: int,
    keywords: tuple[str, ...] = (),
) -> str:
    """按字数上限渲染摘要：优先保留 overview/corrections/ending_state/open_threads，剩余配额再装 chronology。"""

    full = _render_full(summary)
    if len(full) <= max_chars:
        return full
    overview_block = f"overview: {summary.overview}"
    tail_blocks = _tail_blocks(summary)
    without_chronology = _join_sections(overview_block, (), tail_blocks)
    if len(without_chronology) <= max_chars:
        return _fit_chronology_section(
            overview_block=overview_block,
            chronology=summary.chronology,
            tail_blocks=tail_blocks,
            max_chars=max_chars,
            keywords=keywords,
        )
    return _fit_priority_sections(summary, max_chars)


def _render_full(summary: ConversationSummary) -> str:
    lines = [
        f"overview: {summary.overview}",
        "chronology:",
        *(f"- {item}" for item in summary.chronology),
    ]
    if summary.corrections:
        lines.extend(("corrections:", *(f"- {item}" for item in summary.corrections)))
    lines.append(f"ending_state: {summary.ending_state}")
    if summary.open_threads:
        lines.extend(("open_threads:", *(f"- {item}" for item in summary.open_threads)))
    return "\n".join(lines)


def _tail_blocks(summary: ConversationSummary) -> tuple[str, ...]:
    blocks: list[str] = []
    if summary.corrections:
        blocks.append("corrections:\n" + "\n".join(f"- {item}" for item in summary.corrections))
    blocks.append(f"ending_state: {summary.ending_state}")
    if summary.open_threads:
        blocks.append("open_threads:\n" + "\n".join(f"- {item}" for item in summary.open_threads))
    return tuple(blocks)


def _join_sections(overview_block: str, chronology_lines: tuple[str, ...], tail_blocks: tuple[str, ...]) -> str:
    parts = [overview_block]
    if chronology_lines:
        parts.append("chronology:\n" + "\n".join(chronology_lines))
    parts.extend(tail_blocks)
    return "\n".join(parts)


def _fit_chronology_section(
    *,
    overview_block: str,
    chronology: tuple[str, ...],
    tail_blocks: tuple[str, ...],
    max_chars: int,
    keywords: tuple[str, ...],
) -> str:
    matched_order = _matched_chronology_order(chronology, keywords)
    matched_set = set(matched_order)
    candidate_order = (*matched_order, *(idx for idx in _head_tail_order(len(chronology)) if idx not in matched_set))
    kept: set[int] = set()
    best: str | None = None
    omitted_only = _join_sections(overview_block, _chronology_lines(chronology, kept), tail_blocks)
    if len(omitted_only) <= max_chars:
        best = omitted_only
    for idx in candidate_order:
        trial = kept | {idx}
        rendered = _join_sections(overview_block, _chronology_lines(chronology, trial), tail_blocks)
        if len(rendered) <= max_chars:
            kept = trial
            best = rendered
    if matched_order and not (kept & matched_set):
        excerpted = _try_matched_excerpt(
            overview_block=overview_block,
            chronology=chronology,
            tail_blocks=tail_blocks,
            target_index=matched_order[0],
            keywords=keywords,
            max_chars=max_chars,
        )
        if excerpted is not None:
            return excerpted
    return best if best is not None else _join_sections(overview_block, (), tail_blocks)


def _try_matched_excerpt(
    *,
    overview_block: str,
    chronology: tuple[str, ...],
    tail_blocks: tuple[str, ...],
    target_index: int,
    keywords: tuple[str, ...],
    max_chars: int,
) -> str | None:
    shell_lines = _chronology_lines(chronology, {target_index}, override={target_index: ""})
    spare = max_chars - len(_join_sections(overview_block, shell_lines, tail_blocks))
    if spare < 8:
        return None
    excerpt = _excerpt_around_keyword(chronology[target_index], keywords, spare)
    lines = _chronology_lines(chronology, {target_index}, override={target_index: excerpt})
    rendered = _join_sections(overview_block, lines, tail_blocks)
    return rendered if len(rendered) <= max_chars else None


def _chronology_lines(
    chronology: tuple[str, ...],
    kept: set[int],
    *,
    override: dict[int, str] | None = None,
) -> tuple[str, ...]:
    if not kept:
        return (f"{_OMISSION_PREFIX}{len(chronology)}{_OMISSION_SUFFIX}",)
    ordered = sorted(kept)
    lines: list[str] = []
    previous = -1
    for idx in ordered:
        gap = idx - previous - 1
        if gap > 0:
            lines.append(f"{_OMISSION_PREFIX}{gap}{_OMISSION_SUFFIX}")
        item = override[idx] if override is not None and idx in override else chronology[idx]
        lines.append(f"- {item}")
        previous = idx
    tail_gap = len(chronology) - 1 - previous
    if tail_gap > 0:
        lines.append(f"{_OMISSION_PREFIX}{tail_gap}{_OMISSION_SUFFIX}")
    return tuple(lines)


def _fit_priority_sections(summary: ConversationSummary, max_chars: int) -> str:
    sections: list[tuple[str, str]] = [("overview", f"overview: {summary.overview}")]
    if summary.corrections:
        sections.append(("corrections", "corrections:\n" + "\n".join(f"- {item}" for item in summary.corrections)))
    sections.append(("ending_state", f"ending_state: {summary.ending_state}"))
    if summary.open_threads:
        sections.append(("open_threads", "open_threads:\n" + "\n".join(f"- {item}" for item in summary.open_threads)))
    separators = len(sections) - 1
    if max_chars <= separators + len(sections) * 4:
        return _bounded("\n".join(text for _name, text in sections), max_chars)
    budgets = _waterfill({name: len(text) for name, text in sections}, max_chars - separators)
    rendered = "\n".join(_bounded(text, budgets[name]) for name, text in sections if budgets[name] > 0)
    return _bounded(rendered, max_chars)


def _waterfill(lengths: dict[str, int], total: int) -> dict[str, int]:
    budgets = {name: 0 for name in lengths}
    pending = [name for name, length in lengths.items() if length > 0]
    spare = max(0, total)
    while pending and spare > 0:
        share = spare // len(pending)
        if share == 0:
            for name in pending:
                if spare <= 0:
                    break
                budgets[name] += 1
                spare -= 1
            break
        progressed = False
        next_pending: list[str] = []
        for name in pending:
            need = lengths[name] - budgets[name]
            if need <= share:
                budgets[name] += need
                spare -= need
                progressed = True
            else:
                next_pending.append(name)
        if not progressed:
            extra = spare % len(next_pending)
            for index, name in enumerate(next_pending):
                budgets[name] += share + (1 if index < extra else 0)
            break
        pending = next_pending
    return budgets


def _matched_chronology_order(chronology: tuple[str, ...], keywords: tuple[str, ...]) -> tuple[int, ...]:
    if not keywords:
        return ()
    scored = [(_keyword_hits(item, keywords), idx) for idx, item in enumerate(chronology)]
    matched = [item for item in scored if item[0] > 0]
    matched.sort(key=lambda item: (-item[0], -item[1]))
    return tuple(idx for _hits, idx in matched)


def _head_tail_order(count: int) -> tuple[int, ...]:
    order: list[int] = []
    left, right = 0, count - 1
    while left <= right:
        order.append(left)
        if right != left:
            order.append(right)
        left += 1
        right -= 1
    return tuple(order)


def _excerpt_around_keyword(text: str, keywords: tuple[str, ...], max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    folded = text.casefold()
    hit_pos = -1
    hit_len = 0
    for keyword in keywords:
        if not keyword:
            continue
        pos = folded.find(keyword.casefold())
        if pos != -1:
            hit_pos = pos
            hit_len = len(keyword)
            break
    if hit_pos < 0 or max_chars <= 6:
        return _bounded(text, max_chars)
    inner = max(1, max_chars - 6)
    start = max(0, hit_pos - max(0, (inner - hit_len) // 2))
    end = min(len(text), start + inner)
    start = max(0, end - inner)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}"


def _keyword_hits(text: str, keywords: tuple[str, ...]) -> int:
    folded = text.casefold()
    return sum(1 for keyword in keywords if keyword and keyword.casefold() in folded)


def _bounded(value: str, maximum: int) -> str:
    if len(value) <= maximum:
        return value
    if maximum <= 3:
        return value[:maximum]
    return value[: maximum - 3].rstrip() + "..."


def is_summary_truncated(match: ConversationSummaryMatch, *, max_chars: int | None = None) -> bool:
    """判断摘要展示文本是否被预算裁剪（含优先字段截断、极短前缀切分或过程条目省略），供 HotDirect 完备性精确判定。"""

    full = _render_full(match.summary)
    if match.content == full:
        return False
    if max_chars is not None and len(full) > max_chars:
        return True
    if match.content and len(match.content) <= 3 and len(match.content) < len(full) and full.startswith(match.content):
        return True
    if "\nchronology:\n" in full and "\nchronology:\n" not in match.content and "\nending_state:" in match.content:
        return True
    if _OMISSION_PREFIX in match.content and _OMISSION_PREFIX not in full:
        return True
    if match.content.rstrip().endswith("...") and not full.rstrip().endswith("..."):
        return True
    return any(
        line.rstrip().endswith("...") and line not in full
        for line in match.content.splitlines()
        if line.rstrip().endswith("...")
    )


__all__ = [
    "ConversationSummaryReader",
    "ConversationSummaryReaderConfig",
    "ConversationSummaryRetirementFilter",
    "focus_summary_match",
    "is_summary_truncated",
    "render_summary",
    "strip_summary_chrome",
    "summary_search_text",
    "walk_summaries",
]
