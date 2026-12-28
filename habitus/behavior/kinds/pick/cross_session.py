"""跨会话同任务线程判同（D2-v2，两段解耦；裁定 132 修订 ④）。

第一段是现行选词（``pick-v4``，提示词不动）；第二段只在三道硬门都过时问一次判同器：

- Gate A（真首轮）：这一轮是会话的第一轮，这场对话里之前没有轮，【最近的记录】里也没有这场对话的；
- Gate B（工作区）：这一轮有规范工作区（组合根按宿主给的目录归一，泛目录不算）；
- Gate C（候选线程）：同一本地日、同一工作区、词换算后完全相同、上次做完早于这一轮开口且不超过时间窗、创始轮确实已经
  记成（在这一轮读到的全部最近记录里）的别的会话的线程。

``shadow`` 只在这一轮记成之后判、只写审计，不改选词结果、不绑定会话；``active`` 在收词之前判，挂上了就答「续话」、指向线程的
词，不再收词（不碰词表状态）。判同器出任何错都只记审计，第一段的词照用。线程变更按轮暂存，这一轮记成后才生效。
模型只经 ``KindModelCaller`` 调。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from habitus.behavior.kinds.calls import KindModelCaller
from habitus.behavior.kinds.config import BehaviorKindConfig
from habitus.behavior.kinds.ids import ClassId
from habitus.behavior.kinds.model import Vocabulary
from habitus.behavior.kinds.pick.excerpt import format_d2_current, smart_clean_excerpt
from habitus.foundation.workspace import normalize_workspace_key

logger = logging.getLogger("habitus.cross_session")

VERIFIER_NAME = "behavior_cross_session_verify"
FIRST_CHARS = 400
LATEST_CHARS = 200
CURRENT_CHARS = 1600
MAX_CANDIDATES = 5
_MAX_PENDING = 256

ThreadKind = Literal["create", "advance", "attach"]
AuditOutcome = Literal["attached", "rejected", "gate_no_workspace", "gate_no_same_word_candidate", "error"]

D2V2_VERIFIER_SYSTEM = """你是严谨的「跨会话活跃任务线程判同器」（Dialogue-Level Assignment Verifier）。
你只做一件事：判断用户【当前新会话首轮】是否明确是在**续接**同工作区下另一场已结束会话中**同一个尚未办完的具体交付物**。

严格判定准则（宁漏勿误，误并代价远大于漏接）：
1. 必须同时满足全部 3 条才能挂载（attach 填对应编号）：
   - **同一具体交付物**：要产出的具体文件/功能/修复/翻译/排查目标与候选线程完全相同（例如重开新会话或换助手工具重贴同一未完任务、或紧接着调试同一脚本的同一目标）。
   - **同一方向、同一阶段、同一对象**：
     * 如果旧线程是“审阅/核对某个计划文档”，当前轮变成“按该计划开始执行/落地”或“基于该计划另写一个新计划”，**绝不能挂载（attach 必须为 null）**！
     * 如果旧线程是“正向计算分量 A”，当前轮改为“计算另一个分量 B”或“反向重建/反量化”，**绝不能挂载（attach 必须为 null）**！
     * 如果旧线程是配置/排查服务器 A 或工具 A，当前轮换成另一台服务器 B 或另一个工具 B，**绝不能挂载（attach 必须为 null）**！
   - **非独立并行子调研**：如果当前轮是在独立开一个新会话并行调研另一个具体子模块/文件/寄存器/功能，**绝不能挂载（attach 必须为 null）**！
2. 哪怕在同一个项目/代码库、甚至引用了同一个文件名或计划路径，只要阶段/方向/目标不同，一律返回 `{"attach": null, "reason": "..."}`。
3. 只能返回严格 JSON 对象：`{"attach": 整数编号或null, "reason": "20字以内简短理由"}`。"""

VERIFIER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "attach": {"anyOf": [{"type": "integer", "minimum": 1}, {"type": "null"}]},
        "reason": {"type": "string"},
    },
    "required": ["attach", "reason"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class ThreadCandidate:
    """一条可挂的线程：创始字段创建后不变，最近推进与做完时刻随已提交的推进单调前进。"""

    thread_id: str
    founding_turn_id: str
    founding_conversation: str
    founding_at: datetime
    founding_completed_at: datetime | None
    word_token: str
    workspace: str
    first_excerpt: str
    latest_excerpt: str
    last_completed_at: datetime
    turn_count: int
    bound_sessions: frozenset[str]


@dataclass(frozen=True)
class ThreadMutation:
    """按轮暂存的线程变更：建一条线程、同会话续话推进、跨会话挂上。"""

    turn_id: str
    conversation: str
    at: datetime
    completed_at: datetime | None
    kind: ThreadKind
    thread_id: str
    word_token: str
    workspace: str | None
    first_excerpt: str
    latest_excerpt: str


@dataclass(frozen=True)
class CrossSessionAudit:
    """一次判同（或被门挡下）的审计行。"""

    mode: str
    turn_id: str
    conversation: str
    at: datetime
    workspace: str | None
    stage1_word: str
    outcome: AuditOutcome
    applied: bool
    target_thread_id: str | None
    target_word_token: str | None
    candidate_count: int
    same_ws_other_word_count: int
    reason: str


@dataclass(frozen=True)
class ShadowTask:
    """影子模式在这一轮记成之后才跑的判同上下文（门已经在选词时按同一时点算好）。"""

    turn_id: str
    conversation: str
    at: datetime
    completed_at: datetime | None
    workspace: str | None
    word_token: str
    word_name: str
    raw_instruction: str
    candidates: tuple[ThreadCandidate, ...]
    same_ws_other_word_count: int
    gate_outcome: AuditOutcome | None


@runtime_checkable
class CrossSessionThreads(Protocol):
    """线程与审计的存储（实现在组合根 ``runtime/d2_threads.py``）。"""

    def bound_thread_ids(
        self, conversation: str, *, at: datetime, exclude_turn_id: str | None = None
    ) -> frozenset[str]: ...

    def candidates(
        self,
        *,
        conversation: str,
        at: datetime,
        workspace: str,
        word_token: str,
        window_minutes: int,
        resolve_token: Callable[[str], str],
        recorded_starts: frozenset[tuple[str, datetime]],
    ) -> tuple[tuple[ThreadCandidate, ...], int]: ...

    def stage_mutation(self, mutation: ThreadMutation) -> None: ...

    def commit_mutation(self, turn_id: str) -> None: ...

    def discard_mutation(self, turn_id: str) -> None: ...

    def record_audit(self, audit: CrossSessionAudit) -> None: ...


@dataclass(frozen=True)
class TurnFacts:
    """判同用到的这一轮的普通值；``opener`` 是 Gate A 的结论。"""

    conversation: str
    at: datetime
    completed_at: datetime | None
    turn_id: str | None
    workspace: str | None
    raw_instruction: str
    opener: bool


class _RecordStart(Protocol):
    @property
    def at(self) -> datetime: ...

    @property
    def conversation(self) -> str: ...


def thread_id_for(turn_id: str) -> str:
    """创始轮定线程编号（同一轮重做得同一个编号）。"""

    return "t-" + hashlib.sha256(turn_id.encode("utf-8")).hexdigest()[:20]


def workspace_label(workspace: str | None) -> str:
    """给判同器看的工作区：只给末段目录名，不给完整路径（保留 POSIX 目录名里的反斜杠）。"""

    if not workspace:
        return "（无）"
    name = normalize_workspace_key(workspace).rstrip("/").rsplit("/", 1)[-1]
    return name or "（无）"


def _window_label(minutes: int) -> str:
    return f"{minutes // 60} 小时" if minutes % 60 == 0 else f"{minutes} 分钟"


def render_verifier_user(
    *,
    workspace: str | None,
    word_name: str,
    current: str,
    candidates: Sequence[ThreadCandidate],
    at: datetime,
    window_minutes: int,
) -> str:
    """判同器的用户消息：候选给 400 字创始摘录与 200 字最近推进，当前首轮给 1600 字脱敏原话。"""

    label = workspace_label(workspace)
    blocks = []
    for number, thread in enumerate(candidates, start=1):
        gap = (at.timestamp() - thread.last_completed_at.timestamp()) / 60.0
        block = [
            f"候选线程 {number}（词：{word_name} | 距上次结束：{gap:.1f} 分钟 | 已有 {thread.turn_count} 轮 | 工作区：{label}）",
            f"  - 初始任务原文：{thread.first_excerpt}",
        ]
        latest = thread.latest_excerpt
        if thread.turn_count > 1 and latest != thread.first_excerpt[: len(latest)]:
            block.append(f"  - 最近一轮推进：{latest}")
        blocks.append("\n".join(block))
    return (
        f"【当前新会话首轮】（工作区：{label}，词：{word_name}）\n"
        f"{format_d2_current(current, CURRENT_CHARS)}\n\n"
        f"【同工作区 {_window_label(window_minutes)}内同词已结束的其他会话活跃线程】\n"
        + "\n\n".join(blocks)
        + "\n\n请严格判断【当前新会话首轮】是否明确在续接上述某条线程的**同一个未完具体交付物且阶段与方向完全一致**。"
        "是则 attach 填编号，否则填 null。"
    )


def resolve_picked(
    vocabulary: Vocabulary,
    picked: ClassId,
    proposals: Sequence[str],
    *,
    max_level: int,
    max_name_chars: int,
) -> ClassId:
    """纯只读预解析：沿提案名匹配同上级下已存在的活子节点，返回 ``settle`` 会复用到的最深已有活节点（不改词表、不建新词）。"""

    if picked not in vocabulary:
        return vocabulary.resolve(picked)
    current = picked
    for raw_name in proposals:
        name = raw_name.strip()
        parent = vocabulary.get(current)
        if len(name) > max_name_chars or parent.level + 1 > max_level:
            break
        same = vocabulary.named(name)
        if same is None or same.parent != current:
            break
        current = same.id
    return current


def validate_verifier(parsed: object, count: int) -> tuple[int | None, str]:
    """判同器答复：``attach`` 是 1..count 的整数或 null，``reason`` 是文字；不合格抛 ``ValueError`` 由结构化客户端重问。"""

    if not isinstance(parsed, Mapping) or set(parsed) != {"attach", "reason"}:
        raise ValueError("必须正好是 attach、reason 两个字段")
    attach, reason = parsed["attach"], parsed["reason"]
    if not isinstance(reason, str):
        raise ValueError("reason 必须是字符串")
    if attach is None:
        return None, reason.strip()[:120]
    if isinstance(attach, bool) or not isinstance(attach, int) or not 1 <= attach <= count:
        raise ValueError(f"attach={attach!r} 不在 1..{count}")
    return attach, reason.strip()[:120]


class CrossSessionJudge:
    """一支选词器的第二段：按模式过门、判同、暂存线程变更；``commit`` / ``discard`` 由这一轮记成与否决定。"""

    def __init__(
        self, *, mode: str, window_minutes: int, caller: KindModelCaller, threads: CrossSessionThreads
    ) -> None:
        self.mode = mode
        self.window_minutes = window_minutes
        self.caller = caller
        self.threads = threads
        self._audits: OrderedDict[str, CrossSessionAudit] = OrderedDict()
        self._shadows: OrderedDict[str, ShadowTask] = OrderedDict()
        self._uncommitted: OrderedDict[str, bool] = OrderedDict()

    async def bound(self, conversation: str, at: datetime, turn_id: str | None) -> frozenset[str]:
        """这场对话已挂上的线程（只有 ``active`` 才读；``shadow`` 不改第一段）。"""

        if self.mode != "active":
            return frozenset()
        return await asyncio.to_thread(self.threads.bound_thread_ids, conversation, at=at, exclude_turn_id=turn_id)

    async def advance(self, facts: TurnFacts, thread_id: str | None, token: str | None) -> str | None:
        """同会话「续话」续到一条有线程的记录：推进那条线程。"""

        if facts.turn_id is None or thread_id is None or token is None:
            return None
        return thread_id if await self._stage(facts, "advance", thread_id, token) else None

    async def create(self, facts: TurnFacts, token: str) -> str | None:
        """这一轮收成一个词：有工作区就建一条线程（没有工作区的线程永远当不了候选）。"""

        if facts.turn_id is None or facts.workspace is None:
            return None
        thread_id = thread_id_for(facts.turn_id)
        return thread_id if await self._stage(facts, "create", thread_id, token) else None

    async def before_settle(
        self,
        facts: TurnFacts,
        picked: str,
        vocabulary: Vocabulary,
        found: Sequence[_RecordStart],
        *,
        staged: bool = False,
    ) -> ThreadCandidate | None:
        """收词之前过三道门；``active`` 当场判同，挂上了返回目标线程，``shadow`` 只记下记成后要跑的判同。"""

        if facts.turn_id is None or not facts.opener:
            return None
        task = await self._build_task(facts, picked, vocabulary, found)
        if self.mode == "shadow":
            self._audits.pop(facts.turn_id, None)
            _keep(self._shadows, facts.turn_id, task)
            _keep(self._uncommitted, facts.turn_id, True) if staged else self._uncommitted.pop(facts.turn_id, None)
            return None
        audit = await self._judge(task)
        _keep(self._audits, facts.turn_id, audit)
        if audit.outcome != "attached":
            return None
        target = next(item for item in task.candidates if item.thread_id == audit.target_thread_id)
        if not await self._stage(facts, "attach", target.thread_id, target.word_token):
            _keep(
                self._audits,
                facts.turn_id,
                replace(
                    audit, outcome="error", applied=False, target_thread_id=None, target_word_token=None,
                    reason="stage_error",
                ),
            )  # fmt: skip
            return None
        return target

    async def _build_task(
        self, facts: TurnFacts, picked: str, vocabulary: Vocabulary, found: Sequence[_RecordStart]
    ) -> ShadowTask:
        assert facts.turn_id is not None
        word = ClassId.parse(vocabulary.resolve_token(picked))
        name = vocabulary.get(word).name if word in vocabulary else picked
        candidates: tuple[ThreadCandidate, ...] = ()
        others = 0
        gate: AuditOutcome | None = "gate_no_workspace" if facts.workspace is None else None
        if facts.workspace is not None:
            starts = frozenset((past.conversation, past.at.astimezone(UTC)) for past in found)
            candidates, others = await asyncio.to_thread(
                self.threads.candidates, conversation=facts.conversation, at=facts.at, workspace=facts.workspace,
                word_token=picked, window_minutes=self.window_minutes, resolve_token=vocabulary.resolve_token,
                recorded_starts=starts,
            )  # fmt: skip
            gate = None if candidates else "gate_no_same_word_candidate"
        return ShadowTask(
            facts.turn_id, facts.conversation, facts.at, facts.completed_at, facts.workspace, picked, name,
            facts.raw_instruction, candidates, others, gate,
        )  # fmt: skip

    async def _judge(self, task: ShadowTask) -> CrossSessionAudit:
        """被门挡下的直接记审计；否则问一次判同器。出任何错都记 ``error``，不往外抛。"""

        audit = CrossSessionAudit(
            self.mode, task.turn_id, task.conversation, task.at, task.workspace, task.word_token,
            task.gate_outcome or "rejected", False, None, None, len(task.candidates), task.same_ws_other_word_count, "",
        )  # fmt: skip
        if task.gate_outcome is not None:
            return audit
        user = render_verifier_user(
            workspace=task.workspace, word_name=task.word_name, current=task.raw_instruction,
            candidates=task.candidates, at=task.at, window_minutes=self.window_minutes,
        )  # fmt: skip
        count = len(task.candidates)
        try:
            attach, reason = await self.caller.call(
                system=D2V2_VERIFIER_SYSTEM, user=user, schema=VERIFIER_SCHEMA, name=VERIFIER_NAME,
                validator=lambda parsed: validate_verifier(parsed, count),
            )  # fmt: skip
        except Exception as exc:
            logger.warning("cross-session verifier failed for %s: %s", task.turn_id, type(exc).__name__)
            return replace(audit, outcome="error", reason=type(exc).__name__)
        if attach is None:
            return replace(audit, reason=reason)
        target = task.candidates[attach - 1]
        return replace(
            audit, outcome="attached", applied=self.mode == "active", target_thread_id=target.thread_id,
            target_word_token=target.word_token, reason=reason,
        )  # fmt: skip

    async def _stage(self, facts: TurnFacts, kind: ThreadKind, thread_id: str, token: str) -> bool:
        assert facts.turn_id is not None
        raw = facts.raw_instruction
        mutation = ThreadMutation(
            facts.turn_id, facts.conversation, facts.at, facts.completed_at, kind, thread_id, token, facts.workspace,
            smart_clean_excerpt(raw, FIRST_CHARS) if kind == "create" else "", smart_clean_excerpt(raw, LATEST_CHARS),
        )  # fmt: skip
        try:
            await asyncio.to_thread(self.threads.stage_mutation, mutation)
        except Exception:
            logger.warning("cross-session %s staging failed for %s", kind, facts.turn_id, exc_info=True)
            return False
        return True

    def commit(self, turn_id: str) -> None:
        """这一轮记成：线程变更生效，暂存的审计（``active`` 或延迟提交的 ``shadow``）一并落盘（幂等）。"""

        try:
            self.threads.commit_mutation(turn_id)
        except Exception:
            if self.mode == "active":
                raise
            self._flush_audit(turn_id)
            raise
        self._flush_audit(turn_id)

    def _flush_audit(self, turn_id: str) -> None:
        self._uncommitted.pop(turn_id, None)
        audit = self._audits.pop(turn_id, None)
        if audit is not None:
            self.threads.record_audit(audit)

    def discard(self, turn_id: str) -> None:
        """这一轮没记成：丢掉暂存的线程变更、审计与影子判同。"""

        self.threads.discard_mutation(turn_id)
        self._audits.pop(turn_id, None)
        self._shadows.pop(turn_id, None)
        self._uncommitted.pop(turn_id, None)

    async def run_shadow(self, turn_id: str) -> None:
        """影子判同（这一轮记成之后）：已提交的轮直接落审计，尚未提交的暂存轮（如重试编排 ``commit=False``）先把审计
        暂存到 ``_audits``，等 ``commit`` 确认落成时一并落盘（撤回时由 ``discard`` 丢弃，零泄漏）。"""

        task = self._shadows.pop(turn_id, None)
        if task is None:
            return
        audit = await self._judge(task)
        if turn_id in self._uncommitted:
            _keep(self._audits, turn_id, audit)
            return
        await asyncio.to_thread(self.threads.record_audit, audit)

    async def settle_now(self, turn_id: str) -> None:
        """不走 lane 暂存时（直接调选词器）：当场提交并跑影子判同。"""

        await asyncio.to_thread(self.commit, turn_id)
        await self.run_shadow(turn_id)


def build_judge(
    config: BehaviorKindConfig, caller: KindModelCaller, threads: CrossSessionThreads | None
) -> CrossSessionJudge | None:
    """没接线程存储、或模式是 ``off`` 时没有第二段。"""

    if threads is None or config.cross_session_mode == "off":
        return None
    mode, window = config.cross_session_mode, config.cross_session_window_minutes
    return CrossSessionJudge(mode=mode, window_minutes=window, caller=caller, threads=threads)


def _keep[T](pending: OrderedDict[str, T], key: str, value: T) -> None:
    pending.pop(key, None)
    pending[key] = value
    while len(pending) > _MAX_PENDING:
        pending.popitem(last=False)


__all__ = [
    "D2V2_VERIFIER_SYSTEM",
    "VERIFIER_NAME",
    "VERIFIER_SCHEMA",
    "CrossSessionAudit",
    "CrossSessionJudge",
    "CrossSessionThreads",
    "ShadowTask",
    "ThreadCandidate",
    "ThreadMutation",
    "TurnFacts",
    "build_judge",
    "render_verifier_user",
    "resolve_picked",
    "thread_id_for",
    "validate_verifier",
    "workspace_label",
]
