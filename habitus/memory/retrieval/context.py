"""为 Agent 检索读取当前 Conversation 的活跃摘要前沿和最近消息。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from habitus.foundation.integrity import canonical_json
from habitus.foundation.workspace import ScopePolicy, WorkspaceScopeMode
from habitus.memory.conversation import (
    ConversationAddress,
    ConversationMessageJournal,
    ConversationSummaryCompactor,
    ConversationWorkspaceStore,
)
from habitus.memory.conversation.compaction import SummarySource
from habitus.memory.conversation.interruption import is_interruption_message
from habitus.memory.conversation.summary_reference import ConversationSummaryReference, summary_reference
from habitus.memory.conversation.workspace_ledger import (
    ConversationWorkspaceLedger,
    RangeScopeVerdict,
    verify_range_from_ledger,
)
from habitus.memory.retrieval.model import MemorySearchError, MemorySearchServiceConfig
from habitus.pre.conversation import ConversationMessage, ConversationMessageRole


@dataclass(frozen=True)
class ConversationSearchContext:
    """只用来补全问题里的指代、不会代替 Conversation 原文或写回记忆的临时上下文。"""

    conversation_id: str
    summary_context: str
    recent_messages: tuple[ConversationMessage, ...]

    def __post_init__(self) -> None:
        if not self.conversation_id.strip():
            raise ValueError("search context conversation_id must be non-empty")

    @property
    def empty(self) -> bool:
        return not self.summary_context and not self.recent_messages


class ConversationSummaryServingFilter(Protocol):
    def hidden(self, reference: ConversationSummaryReference) -> bool: ...


class ConversationSearchContextReader:
    """按照当前不可变摘要前沿和 live 尾部构造有界的指代补全上下文。"""

    def __init__(
        self,
        journal: ConversationMessageJournal,
        compactor: ConversationSummaryCompactor,
        *,
        config: MemorySearchServiceConfig | None = None,
        retirement_filter: ConversationSummaryServingFilter | None = None,
        workspace_store: ConversationWorkspaceStore | None = None,
    ) -> None:
        if compactor.journal is not journal:
            raise ValueError("search context reader must share the Conversation journal")
        self.journal = journal
        self.compactor = compactor
        self.config = config or MemorySearchServiceConfig()
        self.retirement_filter = retirement_filter
        self.workspace_store = workspace_store

    def read(
        self,
        address: ConversationAddress,
        *,
        scope_policy: ScopePolicy | None = None,
    ) -> ConversationSearchContext:
        """读取当前活跃摘要和 live 尾部；损坏数据不得伪装成空上下文。"""

        policy = scope_policy or ScopePolicy.unscoped()
        if policy.mode is WorkspaceScopeMode.GLOBAL_ONLY:
            return ConversationSearchContext(
                conversation_id=address.conversation_id, summary_context="", recent_messages=()
            )
        try:
            frontier = self.compactor.frontier(address)
            live = self.journal.read_live(address)
        except Exception as exc:
            raise MemorySearchError("failed to read Conversation context for memory search") from exc
        active = tuple(
            summary
            for summary in frontier.active
            if self.retirement_filter is None or not self.retirement_filter.hidden(summary_reference(address, summary))
        )
        live_msgs = () if live is None else live.messages
        if policy.is_scoped:
            active, live_msgs = _filter_scoped_context(address, active, live_msgs, self.workspace_store, policy)
        summary_context = self._summary_context(active)
        recent_messages = select_recent_messages(live_msgs, max_recent=self.config.max_recent_messages)
        return ConversationSearchContext(
            conversation_id=address.conversation_id,
            summary_context=summary_context,
            recent_messages=recent_messages,
        )

    def _summary_context(self, summaries: tuple[SummarySource, ...]) -> str:
        maximum = self.config.max_summary_context_chars
        selected: list[str] = []
        used = 0
        for summary in reversed(summaries):
            rendered = canonical_json(summary.to_dict())
            separator = 2 if selected else 0
            remaining = maximum - used - separator
            if remaining <= 0:
                break
            if len(rendered) > remaining:
                if not selected and (compacted := _compact_summary_json(summary, remaining)):
                    selected.append(compacted)
                break
            selected.append(rendered)
            used += len(rendered) + separator
        return "\n\n".join(reversed(selected))


def select_recent_messages(
    messages: tuple[ConversationMessage, ...],
    *,
    max_recent: int,
) -> tuple[ConversationMessage, ...]:
    """保留最近消息窗口；先跳过系统中断占位消息，若连续工具调用把用户原话挤出尾部则保留最近真实对话人话。"""

    if max_recent <= 0 or not messages:
        return ()
    active = tuple(msg for msg in messages if not is_interruption_message(msg))
    pool = active if active else messages
    if len(pool) <= max_recent:
        return pool
    tail = pool[-max_recent:]
    if any(msg.role is ConversationMessageRole.PROMPT for msg in tail):
        return tail
    dialogue_roles = (ConversationMessageRole.PROMPT, ConversationMessageRole.COMPLETION)
    kept: set[int] = set()
    for role in dialogue_roles:
        if len(kept) >= max_recent:
            break
        for idx in range(len(pool) - 1, -1, -1):
            if idx not in kept and pool[idx].role is role:
                kept.add(idx)
                break
    for only_dialogue in (True, False):
        for idx in range(len(pool) - 1, -1, -1):
            if len(kept) >= max_recent:
                break
            if idx not in kept and (not only_dialogue or pool[idx].role in dialogue_roles):
                kept.add(idx)
    return tuple(pool[idx] for idx in sorted(kept))


def render_recent_messages(
    messages: tuple[ConversationMessage, ...],
    *,
    max_message_chars: int,
) -> str:
    """严格保留角色、工具名和调用 ID，同时限制每条输入大小。"""

    rendered: list[str] = []
    for message in messages:
        content = canonical_json(message.content) if not isinstance(message.content, str) else message.content
        header = f"[{message.sequence}][{message.role.value}]"
        if message.tool_name is not None:
            header += f"[tool={message.tool_name}]"
        if message.tool_call_id is not None:
            header += f"[call={message.tool_call_id}]"
        if message.tool_status is not None:
            header += f"[status={message.tool_status.value}]"
        rendered.append(f"{header}: {_truncate(content, max_message_chars)}")
    return "\n".join(rendered)


def _filter_scoped_context(
    address: ConversationAddress,
    active: tuple[SummarySource, ...],
    live_messages: tuple[ConversationMessage, ...],
    workspace_store: ConversationWorkspaceStore | None,
    policy: ScopePolicy,
) -> tuple[tuple[SummarySource, ...], tuple[ConversationMessage, ...]]:
    if workspace_store is None:
        raise MemorySearchError("workspace store is required for scoped Conversation context verification")
    verify_fn = _context_range_verifier(address, workspace_store, policy)
    kept_summaries: list[SummarySource] = []
    for summary in active:
        verdict = verify_fn(summary.start_sequence, summary.end_sequence)
        if verdict.degraded:
            raise MemorySearchError("workspace ledger verification degraded for Conversation summary context")
        if verdict.allowed:
            kept_summaries.append(summary)
    kept_messages: list[ConversationMessage] = []
    if live_messages:
        # 先按整段校验，若包含混合消息则逐条过滤，保证不把异仓 live 消息带入当前上下文
        span_verdict = verify_fn(live_messages[0].sequence, live_messages[-1].sequence)
        if span_verdict.degraded:
            raise MemorySearchError("workspace ledger verification degraded for Conversation live messages")
        if span_verdict.allowed:
            kept_messages = list(live_messages)
        else:
            for msg in live_messages:
                item_verdict = verify_fn(msg.sequence, msg.sequence)
                if item_verdict.degraded:
                    raise MemorySearchError("workspace ledger verification degraded for Conversation live message")
                if item_verdict.allowed:
                    kept_messages.append(msg)
    return tuple(kept_summaries), tuple(kept_messages)


def _context_range_verifier(
    address: ConversationAddress,
    workspace_store: ConversationWorkspaceStore,
    policy: ScopePolicy,
) -> Callable[[int, int], RangeScopeVerdict]:
    """优先读取单份不可变账本快照做 O(1) 盘读一致性核验；无 read 接口的替身回退到带 revision 漂移守卫的 verify_range。"""

    read_fn = getattr(workspace_store, "read", None)
    if callable(read_fn):
        try:
            ledger = read_fn(address)
        except Exception as exc:
            raise MemorySearchError("workspace ledger read failed during Conversation context verification") from exc
        if ledger is None:
            return lambda _s, _e: RangeScopeVerdict(False, None, 0, False)
        if isinstance(ledger, ConversationWorkspaceLedger):
            return lambda start, end: verify_range_from_ledger(ledger, start, end, policy)
    seen_revision: int | None = None

    def _checked(start: int, end: int) -> RangeScopeVerdict:
        nonlocal seen_revision
        verdict = workspace_store.verify_range(address, start, end, policy)
        if seen_revision is None:
            seen_revision = verdict.revision
        elif verdict.revision != seen_revision:
            raise MemorySearchError("workspace ledger revision drifted during Conversation context verification")
        return verdict

    return _checked


def _truncate(value: str, maximum: int) -> str:
    if len(value) <= maximum:
        return value
    if maximum <= 3:
        return value[:maximum]
    return value[: maximum - 3].rstrip() + "..."


def _compact_summary_json(summary: SummarySource, maximum: int) -> str:
    """超预算时优先保住核心语义字段、按条收缩 chronology，并尽量产出合法 JSON。"""

    payload = summary.to_dict()
    metadata: dict[str, Any] = {
        "conversation_id": payload["conversation_id"],
        "started_at": payload["started_at"],
        "ended_at": payload["ended_at"],
    }
    if "segment_id" in payload:
        metadata["segment_id"] = payload["segment_id"]
    else:
        metadata["range_id"] = payload["range_id"]
        metadata["stage"] = payload["stage"]
    core: dict[str, Any] = {
        **metadata,
        "overview": payload["overview"],
        "ending_state": payload["ending_state"],
        "corrections": list(payload["corrections"]),
        "open_threads": list(payload["open_threads"]),
    }
    chronology = list(payload["chronology"])
    fitted = _fit_chronology_json(core, chronology, maximum)
    if fitted is not None:
        return fitted
    return _fit_core_json(metadata, core, len(chronology), maximum)


def _fit_chronology_json(core: dict[str, Any], chronology: list[str], maximum: int) -> str | None:
    base: dict[str, Any] = {**core, "chronology": []}
    if chronology:
        base["chronology_omitted"] = len(chronology)
    empty_rendered = canonical_json(base)
    if len(empty_rendered) > maximum:
        return None
    full_rendered = canonical_json({**core, "chronology": chronology})
    if len(full_rendered) <= maximum:
        return full_rendered
    kept: set[int] = set()
    best = empty_rendered
    for index in _head_tail_order(len(chronology)):
        trial = kept | {index}
        candidate: dict[str, Any] = {**core, "chronology": [chronology[i] for i in sorted(trial)]}
        omitted = len(chronology) - len(trial)
        if omitted:
            candidate["chronology_omitted"] = omitted
        rendered = canonical_json(candidate)
        if len(rendered) <= maximum:
            kept = trial
            best = rendered
    return best


def _fit_core_json(metadata: dict[str, Any], core: dict[str, Any], chronology_count: int, maximum: int) -> str:
    shell: dict[str, Any] = {
        **metadata,
        "chronology": [],
        "overview": "",
        "ending_state": "",
        "corrections": [],
        "open_threads": [],
    }
    if chronology_count:
        shell["chronology_omitted"] = chronology_count
    if len(canonical_json(shell)) <= maximum:
        return _fill_core_shell(shell, core, maximum)
    minimal: dict[str, Any] = {"overview": "", "ending_state": ""}
    if len(canonical_json(minimal)) <= maximum:
        return _fill_core_shell(minimal, core, maximum)
    tiny: dict[str, Any] = {"overview": ""}
    if len(canonical_json(tiny)) <= maximum:
        spare = maximum - len(canonical_json(tiny))
        return canonical_json({"overview": _fit_json_string(str(core["overview"]), spare)})
    return "{}" if maximum >= 2 else ""


def _fill_core_shell(shell: dict[str, Any], core: dict[str, Any], maximum: int) -> str:
    content_keys: tuple[str, ...] = tuple(
        key for key in ("overview", "ending_state", "corrections", "open_threads") if key in shell
    )
    spare = maximum - len(canonical_json(shell))
    costs = {key: len(canonical_json(core[key])) - 2 for key in content_keys}
    budgets = _waterfill_budgets(costs, spare)
    result = dict(shell)
    for key in content_keys:
        value = core[key]
        if isinstance(value, str):
            result[key] = _fit_json_string(value, budgets[key])
        else:
            result[key] = _fit_json_list(list(value), budgets[key])
    return canonical_json(result)


def _waterfill_budgets(costs: Mapping[str, int], total: int) -> dict[str, int]:
    budgets = {key: 0 for key in costs}
    remaining_keys = [key for key, cost in costs.items() if cost > 0]
    spare = max(0, total)
    while remaining_keys and spare > 0:
        share = spare // len(remaining_keys)
        if share == 0:
            for key in remaining_keys:
                if spare <= 0:
                    break
                budgets[key] += 1
                spare -= 1
            break
        progressed = False
        next_keys: list[str] = []
        for key in remaining_keys:
            need = costs[key] - budgets[key]
            if need <= share:
                budgets[key] += need
                spare -= need
                progressed = True
            else:
                next_keys.append(key)
        if not progressed:
            extra = spare % len(next_keys)
            for index, key in enumerate(next_keys):
                budgets[key] += share + (1 if index < extra else 0)
            break
        remaining_keys = next_keys
    return budgets


def _fit_json_string(text: str, budget: int) -> str:
    if len(canonical_json(text)) - 2 <= budget:
        return text
    if budget <= 0:
        return ""
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if len(canonical_json(_truncate(text, mid))) - 2 <= budget:
            low = mid
        else:
            high = mid - 1
    return _truncate(text, low)


def _fit_json_list(items: list[str], budget: int) -> list[str]:
    if not items or budget <= 0:
        return []
    if len(canonical_json(items)) - 2 <= budget:
        return items
    kept: list[str] = []
    for item in items:
        candidate = [*kept, item]
        if len(canonical_json(candidate)) - 2 <= budget:
            kept = candidate
        else:
            break
    if kept:
        return kept
    if budget <= 2:
        return []
    fitted = _fit_json_string(items[0], budget - 2)
    return [fitted] if fitted else []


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


__all__ = [
    "ConversationSearchContext",
    "ConversationSearchContextReader",
    "ConversationSummaryServingFilter",
    "render_recent_messages",
    "select_recent_messages",
]
