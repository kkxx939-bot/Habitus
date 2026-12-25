"""召回判断阶段（judge）的材料分桶渲染：公平水位分配预算，避免超长卡片或记录挤掉后面的摘要与说明。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import tzinfo

from habitus.memory.conversation.summary_reference import ConversationSummaryMatch
from habitus.memory.document import MemoryDocument
from habitus.memory.retrieval.context import _waterfill_budgets
from habitus.memory.retrieval.records import BehaviorRecord
from habitus.memory.uri import MemoryURI

_TRUNCATED_SUFFIX = "\n（后面的材料超出上限，没有给出）"
_ITEM_TRUNCATED_SUFFIX = "\n…（本条超出预算已截断）"
_MIN_ITEM_CHARS = 48


def render_judge_materials(
    *,
    cards: Mapping[str, MemoryDocument],
    records: Mapping[str, BehaviorRecord],
    full_records: set[str],
    summaries: Mapping[str, ConversationSummaryMatch],
    notes: list[str],
    zone: tzinfo,
    max_chars: int,
) -> str:
    """按卡片、记录、会话摘要、说明四桶公平分配 ``max_chars``，超预算时只裁超长桶，保住每类材料。"""

    if max_chars <= 0:
        return ""
    buckets: dict[str, list[str]] = {}
    if cards:
        buckets["cards"] = [
            f"[{key}] 卡片 {MemoryURI.from_address(doc.address)}（更新于 {doc.metadata.updated_at.astimezone(zone):%Y-%m-%d %H:%M}）\n"
            f"{doc.markdown_body.strip()}"
            for key, doc in cards.items()
        ]
    if records:
        buckets["records"] = [
            f"[{key}] 记录 " + (record.text() if key in full_records else record.line())
            for key, record in records.items()
        ]
    if summaries:
        buckets["summaries"] = [
            f"[{key}] 会话摘要（{match.started_at.astimezone(zone):%Y-%m-%d %H:%M} 到 "
            f"{match.ended_at.astimezone(zone):%Y-%m-%d %H:%M}）\n{match.content}"
            for key, match in summaries.items()
        ]
    if notes:
        buckets["notes"] = ["说明：\n" + "\n".join(f"- {note}" for note in notes)]
    if not buckets:
        return "（什么也没找到）"

    sections = {key: "\n\n".join(items) for key, items in buckets.items()}
    full = "\n\n".join(sections.values())
    if len(full) <= max_chars:
        return full

    return _fit_buckets(buckets, sections, max_chars=max_chars)


def _fit_buckets(
    buckets: dict[str, list[str]],
    sections: dict[str, str],
    *,
    max_chars: int,
) -> str:
    sep_cost = 2 * (len(sections) - 1)
    footer_cost = len(_TRUNCATED_SUFFIX)
    available = max_chars - sep_cost - footer_cost
    if available <= 0:
        return "\n\n".join(sections.values())[:max_chars]
    budgets = _waterfill_budgets({key: len(text) for key, text in sections.items()}, available)
    parts = [
        _fit_section(buckets[key], sections[key], budgets[key])
        for key in ("cards", "records", "summaries", "notes")
        if key in sections
    ]
    joined = "\n\n".join(part for part in parts if part)
    result = joined + _TRUNCATED_SUFFIX
    return result if len(result) <= max_chars else result[:max_chars]


def _fit_section(items: list[str], full_text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    if len(full_text) <= budget:
        return full_text
    if len(items) == 1:
        return _clip(full_text, budget)
    omission_reserve = 28
    max_items = max(1, (budget - omission_reserve + 2) // (_MIN_ITEM_CHARS + 2))
    if max_items < len(items):
        if max_items == 1:
            return _clip(items[0], budget)
        omitted = len(items) - max_items
        omission_note = f"\n…（其余 {omitted} 条超出预算已省略）"
        kept_items = items[:max_items]
        sep_cost = 2 * (len(kept_items) - 1)
        available = max(0, budget - sep_cost - len(omission_note))
        if available <= 0:
            return _clip(items[0], budget)
        item_budgets = _waterfill_budgets({str(idx): len(text) for idx, text in enumerate(kept_items)}, available)
        trimmed = [_clip(text, item_budgets[str(idx)]) for idx, text in enumerate(kept_items)]
        return "\n\n".join(part for part in trimmed if part) + omission_note
    sep_cost = 2 * (len(items) - 1)
    available = max(0, budget - sep_cost)
    item_budgets = _waterfill_budgets({str(idx): len(text) for idx, text in enumerate(items)}, available)
    trimmed = [_clip(text, item_budgets[str(idx)]) for idx, text in enumerate(items)]
    return "\n\n".join(part for part in trimmed if part)


def _clip(text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    if len(text) <= budget:
        return text
    if budget > len(_ITEM_TRUNCATED_SUFFIX) + 16:
        return text[: budget - len(_ITEM_TRUNCATED_SUFFIX)].rstrip() + _ITEM_TRUNCATED_SUFFIX
    return text[:budget]


__all__ = ["render_judge_materials"]
