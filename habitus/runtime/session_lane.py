"""会话源 → 会话 lane 的桥：行为侧在会话源上的消费者。

这是一座桥，所以住在组合根：会话源不认识行为侧，行为侧的会话 lane（``behavior/fusion/lanes/session``）
也不认识会话源。桥上做三件事：

1. 把一份会话源信封里的消息翻成会话 lane 的输入形状，按"人说的话"拆成一轮一轮；
2. 一轮一轮交给会话 lane（描述 + 写判断）；
3. 给这份源留一份回执（``conversation/behavior_session``），供会话源的交付契约判定"处理完了"。

另有会话一支的量空当（``UnwatchedGauge``，裁定 121）：会话一支的归约循环每一轮开头调一次，把系统没在跑的那一段写成「未观测」。
会话 lane 的选词口（``SessionPicks``）也在这里：把选词器接成会话 lane 要的 ``TurnPicker``。

失败怎么办：某一轮的模型调用失败就让异常抛出去，这份源不落终态，由会话源的恢复按重试账之后重做；重做时已经写过判断的
轮会被认出来，不重复写。重试账放弃了（怎么失败的都一样）就走 ``abandon``：还没写进树的轮写成没读懂空白、落终态
（缺失必须记录，否则下游把"看了没读懂"读成"没做"）。
"""

# TODO(BHV-SESSION-LANE-001): 只挡得住子代理的会话，脚本调起、定时触发的会话还认不出来（裁定 37）。

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import datetime, timedelta

from habitus.behavior.fusion.errors import BehaviorFusionRefusedError
from habitus.behavior.fusion.lanes.session import (
    SESSION_FUSION_VERSION,
    AnsweredQuestion,
    NoReminders,
    PendingReminder,
    ReminderFeedback,
    ReminderResponse,
    ScopedReminderFeedback,
    SessionLane,
    SessionLaneConfig,
    SessionMessage,
    SessionMessageRole,
    SessionTurn,
    SessionUnwatchedRecorder,
    TurnDisposition,
    TurnOutcome,
    TurnPick,
    judge_unwatched,
    split_turns,
)
from habitus.behavior.kinds.calls import KindModelOutputError
from habitus.behavior.kinds.pick.picker import WordPicker
from habitus.conversation.behavior_session import (
    BEHAVIOR_SESSION_OUTPUT_SCHEMA_VERSION,
    BehaviorSessionOutput,
    BehaviorSessionOutputStore,
    BehaviorSessionTurnRecord,
)
from habitus.conversation.source import (
    ConversationConsumerExecutionLease,
    ConversationConsumerRunDisposition,
    ConversationConsumerRunResult,
    ConversationSourceConsumer,
    ConversationSourceEnvelope,
)
from habitus.foundation.ids import canonical_path_identity
from habitus.foundation.integrity import canonical_digest, canonical_json
from habitus.foundation.observability import NullObserver, ObservationStatus, Observer, record_observation
from habitus.pre.conversation import parse_question_replies
from habitus.pre.conversation.adapters import ConversationAdapterRegistry
from habitus.pre.conversation.messages import (
    ConversationMessage,
    ConversationMessageRole,
    ConversationToolResultStatus,
)
from habitus.runtime.foresight_outlet import ReminderOutlet
from habitus.runtime.pick_workspaces import WorkspaceLog
from habitus.runtime.session_order import SessionSequenceGate
from habitus.runtime.unwatched_mark import MARK_FILENAME, UnwatchedMark, UnwatchedMarkError

_FINGERPRINT_SCHEMA = "conversation_behavior_session_processor_fingerprint_v1"
# 子代理的会话不是这个人说的话。
_SUBAGENT_MARK = ".subagent."

SKIP_BEHAVIOR_DISABLED = "BEHAVIOR_DISABLED"
SKIP_SUBAGENT = "SUBAGENT_CONVERSATION"
SKIP_NO_TURNS = "NO_TURNS"


def answered_question_tools(registry: ConversationAdapterRegistry) -> Callable[[str], tuple[str, ...]]:
    """协议 → 那个宿主里"人对它的作答算一句人说的话"的提问工具名：协议适配器声明的提问工具里同步等作答的那些。"""

    def names(protocol: str) -> tuple[str, ...]:
        return tuple(tool.tool for tool in registry.question_tools(protocol) if not tool.replies_later)

    return names


def async_question_tools(registry: ConversationAdapterRegistry) -> Callable[[str], frozenset[str]]:
    """协议 → 那个宿主里作答晚到的提问工具名集合（与 ``question_evidence`` 完全同口径）。"""

    def names(protocol: str) -> frozenset[str]:
        return frozenset(tool.tool for tool in registry.question_tools(protocol) if tool.replies_later)

    return names


_BUILTIN_REGISTRY = ConversationAdapterRegistry.with_builtins()
_BUILTIN_QUESTION_TOOLS = answered_question_tools(_BUILTIN_REGISTRY)
_BUILTIN_ASYNC_QUESTION_TOOLS = async_question_tools(_BUILTIN_REGISTRY)


#: 记号里的时刻比此刻晚这么多以上，当成读不出来（钟被往回拨过、或文件被改坏）。
_MARK_FUTURE_SLACK = timedelta(seconds=60)

logger = logging.getLogger("habitus.behavior.unwatched")


class UnwatchedGauge:
    """会话一支的量空当（归约循环每一轮第 ① 步，裁定 121）：补完写到一半的 → 原样重写欠着的那一段 → 读记号 → 判法
    （``judge_unwatched``）→ 超过容差就写「未观测」→ 推记号。记号坏了、在一分钟以后：报出（WARNING 日志与一条观测事件）、
    当没有，不抛。写空判断或写记号没成就抛（这一轮不看换代）；写空判断没成的那一段记成欠着的，下一轮原样再写。

    "欠着的那一段"只在这个进程里；进程死了，写到一半的由补完认回来。全是同步的文件读写，循环放到线程里调。"""

    def __init__(
        self,
        recorder: SessionUnwatchedRecorder,
        mark: UnwatchedMark,
        *,
        tolerance: timedelta,
        observer: Observer | None = None,
    ) -> None:
        if tolerance <= timedelta(0):
            raise ValueError("the unwatched tolerance must be positive")
        self.recorder = recorder
        self.mark = mark
        self.tolerance = tolerance
        self.observer: Observer = observer if observer is not None else NullObserver()
        self._owed: tuple[datetime, datetime] | None = None
        self._watched: datetime | None = None

    def measure(self, finished: datetime | None) -> None:
        """量一次。``finished`` 是这个进程上一轮跑完的时刻（进程刚起来是 None）。"""

        now = self.recorder.clock().astimezone(self.recorder.zone)
        completed = [end for _start, end in self.recorder.complete()]
        if self._owed is not None:
            self.recorder.record(*self._owed)
            completed.append(self._owed[1])
            self._owed = None
        if self._watched is not None:
            completed.append(self._watched)
        verdict = judge_unwatched(
            now, filed=self._filed(now), finished=finished, completed=completed, tolerance=self.tolerance
        )
        if verdict.span is not None:
            try:
                self.recorder.record(*verdict.span)
            except Exception:
                self._owed = verdict.span
                raise
        self._watched = verdict.mark
        self.mark.write(verdict.mark)

    def _filed(self, now: datetime) -> datetime | None:
        try:
            filed = self.mark.read()
        except UnwatchedMarkError as exc:
            self._report("unreadable", str(exc))
            return None
        if filed is not None and filed - now > _MARK_FUTURE_SLACK:
            self._report("future", f"{self.mark.path} says {filed.isoformat()}, now is {now.isoformat()}")
            return None
        return filed

    def _report(self, reason: str, detail: str) -> None:
        logger.warning("unwatched mark %s: %s; measured as if there were no mark", reason, detail)
        record_observation(
            self.observer, "behavior", "unwatched_mark", ObservationStatus.DEGRADED, attributes={"reason": reason}
        )


def unwatched_gauge(lane: SessionLane, *, tolerance_seconds: float, observer: Observer | None = None) -> UnwatchedGauge:
    """会话一支的量空当：用这一支同一套判断、回执与覆盖存储写「未观测」空判断（由这一支的归约落树），记号在这一支的根下，
    钟是这一支记判断那一个。"""

    recorder = lane.recorder
    writer = SessionUnwatchedRecorder(
        observations=recorder.observations,
        judgements=recorder.judgements,
        receipts=recorder.receipts,
        coverage=recorder.coverage,
        primary_subject=recorder.primary_subject,
        zone=recorder.zone,
        clock=recorder.clock,
    )
    return UnwatchedGauge(
        writer,
        UnwatchedMark(recorder.observations.root),
        tolerance=timedelta(seconds=tolerance_seconds),
        observer=observer,
    )


def session_turns(
    envelope: ConversationSourceEnvelope,
    *,
    question_tools: tuple[str, ...] | None = None,
    async_tools: frozenset[str] | None = None,
    accepted_questions: frozenset[AnsweredQuestion] = frozenset(),
) -> tuple[SessionTurn, ...]:
    """把一份会话源信封拆成一轮一轮。子代理的会话一轮也不出。

    信封开头若是上一轮剩下的消息（没有人说的话打头），它们不属于这份信封里的任何一轮，丢掉。
    """

    if _SUBAGENT_MARK in envelope.conversation_id:
        return ()
    later = _BUILTIN_ASYNC_QUESTION_TOOLS(envelope.protocol) if async_tools is None else async_tools
    return split_turns(
        envelope.conversation_id,
        tuple(_message(item, later) for item in envelope.batch.messages),
        question_tools=_BUILTIN_QUESTION_TOOLS(envelope.protocol) if question_tools is None else question_tools,
        accepted_questions=accepted_questions,
    )


def _accepted_in_envelope(
    lane: SessionLane,
    envelope: ConversationSourceEnvelope,
    sync_tools: tuple[str, ...],
    async_tools: frozenset[str] = frozenset(),
) -> frozenset[AnsweredQuestion]:
    if not isinstance(lane.reminders, ScopedReminderFeedback) or not envelope.batch.messages:
        return frozenset()
    asking = frozenset(sync_tools)
    calls: set[str] = set()
    if asking:
        calls.update(
            item.tool_call_id
            for item in envelope.batch.messages
            if item.role is ConversationMessageRole.TOOL_RESULT
            and item.tool_call_id
            and (item.tool_name in asking or (envelope.protocol == "dsh" and item.tool_name in (None, "unknown")))
            and item.tool_status not in (ConversationToolResultStatus.ERROR, ConversationToolResultStatus.CANCELLED)
        )
    if async_tools:
        for item in envelope.batch.messages:
            if item.role is ConversationMessageRole.PROMPT and isinstance(item.content, str):
                calls.update(
                    reply.call_id for reply in parse_question_replies(item.content) if reply.tool in async_tools
                )
    if not calls:
        return frozenset()
    at = max(item.occurred_at for item in envelope.batch.messages)
    identity = canonical_path_identity(envelope.conversation_id, "conversation_id")
    return lane.reminders.accepted_questions(frozenset(calls), at, identity)


def _message(message: ConversationMessage, async_tools: frozenset[str]) -> SessionMessage:
    content = message.content if isinstance(message.content, str) else canonical_json(message.content)
    replies = (
        tuple(reply for reply in parse_question_replies(content) if reply.tool in async_tools)
        if message.role is ConversationMessageRole.PROMPT and async_tools
        else ()
    )
    return SessionMessage(
        sequence=message.sequence,
        occurred_at=message.occurred_at,
        role=SessionMessageRole(ConversationMessageRole(message.role).value),
        content=content,
        tool_name=message.tool_name,
        tool_call_id=message.tool_call_id,
        failed=message.tool_status in (ConversationToolResultStatus.ERROR, ConversationToolResultStatus.CANCELLED),
        mid_turn=message.mid_turn,
        answers=tuple((reply.call_id, reply.question, reply.answer) for reply in replies),
        answer_indices=tuple(reply.index if reply.index_explicit else None for reply in replies),
    )


class _OutletReminderFeedback:
    """提醒出口 → 会话 lane 反馈口的薄桥（裁定 133）：行为侧不认识出口，转换只发生在这座桥上。"""

    def __init__(self, outlet: ReminderOutlet) -> None:
        self.outlet = outlet

    def open(self, at: datetime) -> tuple[PendingReminder, ...]:
        return self.open_for(at, "")

    def open_for(self, at: datetime, conversation_id: str) -> tuple[PendingReminder, ...]:
        return tuple(
            PendingReminder(reminder_id, asked_at, text, deadline)
            for reminder_id, asked_at, text, deadline in self.outlet.open_reminders(at, conversation_id=conversation_id)
        )

    def respond(self, turn: str, response: ReminderResponse, *, at: datetime) -> None:
        self.outlet.record_response(response.reminder_id, response.polarity, turn_key=turn, at=at)

    def answered(self, calls: frozenset[str], at: datetime) -> frozenset[str]:
        return frozenset(item.call_id for item in self.answered_questions(calls, at, ""))

    def answered_questions(
        self, calls: frozenset[str], at: datetime, conversation_id: str
    ) -> frozenset[AnsweredQuestion]:
        return frozenset(
            AnsweredQuestion(call_id, index, question, question_id, asked_at, single_question=single_question)
            for call_id, index, question, question_id, asked_at, single_question in self.outlet.question_responses(
                calls, at, conversation_id=conversation_id
            )
        )

    def accepted_questions(
        self, calls: frozenset[str], at: datetime, conversation_id: str
    ) -> frozenset[AnsweredQuestion]:
        return frozenset(
            AnsweredQuestion(call_id, index, question, question_id, asked_at, single_question=single_question)
            for call_id, index, question, question_id, asked_at, single_question in self.outlet.question_responses(
                calls, at, conversation_id=conversation_id, polarity="正"
            )
        )

    def stage(self, turn: str, responses: tuple[ReminderResponse, ...], *, at: datetime) -> None:
        self.outlet.stage_responses(turn, tuple((item.reminder_id, item.polarity) for item in responses), at=at)

    def commit_staged(self, turn: str) -> None:
        self.outlet.commit_staged_responses(turn)

    def discard_staged(self, turn: str) -> None:
        self.outlet.discard_staged_responses(turn)


def build_session_reminders(outlet: ReminderOutlet | None) -> ReminderFeedback:
    """预测层开着时把提醒出口接进会话 lane，关着时给显式空实现。"""

    return NoReminders() if outlet is None else _OutletReminderFeedback(outlet)


class BehaviorSessionConsumer:
    """会话源的消费者：把一份源交给会话 lane，留一份回执。行为侧没启用时 ``lane`` 为 None，每份源都落"跳过"。"""

    consumer = ConversationSourceConsumer.BEHAVIOR_SESSION
    # 一轮一条、互不相认：同一个会话的几份源谁先处理都一样（跨会话判同 ``active`` 时进程里按会话排队，见 ``serialize``）。
    ordered_within_conversation = False
    # 已释放的源被重投时不再执行：覆盖记录会随源释放，重放就会写出重复的判断。
    skips_released_sources = True

    def __init__(
        self,
        lane: SessionLane | None,
        store: BehaviorSessionOutputStore,
        *,
        question_tools: Callable[[str], tuple[str, ...]] = _BUILTIN_QUESTION_TOOLS,
        async_tools: Callable[[str], frozenset[str]] = _BUILTIN_ASYNC_QUESTION_TOOLS,
        observe_envelope: Callable[[ConversationSourceEnvelope], None] | None = None,
        workspaces: WorkspaceLog | None = None,
        serialize_conversation: bool = False,
    ) -> None:
        self.lane = lane
        self.store = store
        #: 拆轮后按会话与开口序号回填工作区（跨会话判同关着时没有）。
        self.workspaces = workspaces
        #: 同一会话的几份源在进程里按序号排队处理：首轮的挂载落定之后，后面的批才选词（只有 ``active``）。
        self.serialize_conversation = serialize_conversation
        self.sequence_gate = SessionSequenceGate() if serialize_conversation else None
        self.output_store = store
        self.question_tools = question_tools
        self.async_tools = async_tools
        self.observe_envelope = observe_envelope
        config = SessionLaneConfig() if lane is None else lane.describer.config
        # 提示词、材料上限或回执形状变了，同一份源就该算另一种处理结果。
        self.processor_fingerprint = canonical_digest(
            {
                "schema_version": _FINGERPRINT_SCHEMA,
                "output_schema_version": BEHAVIOR_SESSION_OUTPUT_SCHEMA_VERSION,
                "fusion_version": SESSION_FUSION_VERSION,
                "config": asdict(config),
                "enabled": lane is not None,
                "accepted_reminder_split": 1,
            }
        )

    async def execute(
        self,
        envelope: ConversationSourceEnvelope,
        lease: ConversationConsumerExecutionLease,
    ) -> ConversationConsumerRunResult:
        async with self._queue(envelope, lease):
            turns = await self._prepare(envelope)
            if isinstance(turns, ConversationConsumerRunResult):
                return turns
            assert self.lane is not None
            # 一轮一次模型调用，可能很久：每轮之前确认租约还在，丢了就停，别和接手的那一方各写一遍。
            outcomes = await self.lane.consume(turns, before_each=lease.require_alive, sources=(envelope.source_id,))
            return await self._receipt(envelope, lease, outcomes)

    async def abandon(
        self,
        envelope: ConversationSourceEnvelope,
        lease: ConversationConsumerExecutionLease,
        *,
        reason: str,
    ) -> ConversationConsumerRunResult:
        """重试账放弃了这份源：不再问模型，还没写进树的轮写成没读懂，照常留回执、落终态（信封因此可以释放）。"""

        async with self._queue(envelope, lease):
            turns = await self._prepare(envelope)
            if isinstance(turns, ConversationConsumerRunResult):
                return turns
            assert self.lane is not None
            outcomes = await self.lane.abandon(
                turns, reason=reason, before_each=lease.require_alive, sources=(envelope.source_id,)
            )
            return await self._receipt(envelope, lease, outcomes)

    def _queue(
        self, envelope: ConversationSourceEnvelope, lease: ConversationConsumerExecutionLease
    ) -> contextlib.AbstractAsyncContextManager[None] | contextlib.nullcontext[None]:
        if self.sequence_gate is None:
            return contextlib.nullcontext()
        return self.sequence_gate.enter(
            envelope.conversation_id, envelope.source_id, envelope.batch.start_sequence, check_alive=lease.require_alive
        )

    async def _prepare(
        self, envelope: ConversationSourceEnvelope
    ) -> tuple[SessionTurn, ...] | ConversationConsumerRunResult:
        """这份源要处理的轮：行为没开、子代理直接跳过；其余先从原始信封提提醒展示与固定选项证据，再拆轮（避免无完整轮的
        批首作答或异步作答被 ``SKIP_NO_TURNS`` 吞掉，裁定 133）。"""

        if self.lane is None:
            return _skipped(SKIP_BEHAVIOR_DISABLED)
        if _SUBAGENT_MARK in envelope.conversation_id:
            return _skipped(SKIP_SUBAGENT)
        if self.observe_envelope is not None:
            await asyncio.to_thread(self.observe_envelope, envelope)
        sync_tools = self.question_tools(envelope.protocol)
        later_tools = self.async_tools(envelope.protocol)
        accepted = await asyncio.to_thread(_accepted_in_envelope, self.lane, envelope, sync_tools, later_tools)
        turns = session_turns(
            envelope,
            question_tools=sync_tools,
            async_tools=later_tools,
            accepted_questions=accepted,
        )
        return await asyncio.to_thread(with_workspaces, turns, self.workspaces) if turns else _skipped(SKIP_NO_TURNS)

    async def _receipt(
        self,
        envelope: ConversationSourceEnvelope,
        lease: ConversationConsumerExecutionLease,
        outcomes: tuple[TurnOutcome, ...],
    ) -> ConversationConsumerRunResult:
        records = [
            BehaviorSessionTurnRecord(
                start_sequence=outcome.turn.start_sequence,
                end_sequence=outcome.turn.end_sequence,
                instructed_at=outcome.turn.instructed_at,
                completed_at=outcome.turn.completed_at,
                recorded=outcome.disposition is not TurnDisposition.UNANSWERED,
            )
            for outcome in outcomes
        ]
        output = BehaviorSessionOutput.create(
            source=envelope,
            processor_fingerprint=self.processor_fingerprint,
            turns=tuple(records),
        )
        stored = await lease.run_fenced(lambda: self.store.put(envelope, output))
        return ConversationConsumerRunResult(
            disposition=ConversationConsumerRunDisposition.OUTPUT_WRITTEN,
            output_ref=self.store.ref(stored),
            skip_reason=None,
            runtime_result=stored,
        )


def session_salvager(
    lane: SessionLane | None,
    *,
    question_tools: Callable[[str], tuple[str, ...]] = _BUILTIN_QUESTION_TOOLS,
    async_tools: Callable[[str], frozenset[str]] = _BUILTIN_ASYNC_QUESTION_TOOLS,
    observe_envelope: Callable[[ConversationSourceEnvelope], None] | None = None,
    workspaces: WorkspaceLog | None = None,
) -> Callable[[ConversationSourceEnvelope], None]:
    """会话源"处理完了没有"的账坏了时由会话源那一侧调（``conversation.source.salvage``）：先提原始信封里的提醒展示与固定
    作答证据，再把这份源拆成轮交给会话 lane 逐轮补救（裁定 67、133）。行为侧没启用就什么都不做。"""

    if lane is None:
        return lambda _envelope: None
    session = lane

    def salvage(envelope: ConversationSourceEnvelope) -> None:
        if _SUBAGENT_MARK in envelope.conversation_id:
            return
        if observe_envelope is not None:
            observe_envelope(envelope)
        sync_tools = question_tools(envelope.protocol)
        later_tools = async_tools(envelope.protocol)
        accepted = _accepted_in_envelope(session, envelope, sync_tools, later_tools)
        turns = session_turns(
            envelope,
            question_tools=sync_tools,
            async_tools=later_tools,
            accepted_questions=accepted,
        )
        session.salvage(with_workspaces(turns, workspaces))

    return salvage


def with_workspaces(turns: tuple[SessionTurn, ...], workspaces: WorkspaceLog | None) -> tuple[SessionTurn, ...]:
    """按会话与开口序号给每一轮回填工作区（没有工作区记录就原样）。"""

    if workspaces is None:
        return turns
    return tuple(
        replace(turn, workspace=workspaces.resolve_for_turn(turn.identity, start_sequence=turn.start_sequence, at=turn.instructed_at))
        for turn in turns
    )  # fmt: skip


def _skipped(reason: str) -> ConversationConsumerRunResult:
    return ConversationConsumerRunResult(
        disposition=ConversationConsumerRunDisposition.SKIPPED, output_ref=None, skip_reason=reason, runtime_result=None
    )  # fmt: skip


class SessionPicks:
    """会话 lane 的选词口（``TurnPicker``）：内容被拦或超长转确定性失败，模型不可用原样抛出。线程生命周期（``ThreadLifecyclePicker``）
    转给选词器的跨会话判同；提交、丢弃写不成只写日志，不连累已经落盘的判断。"""

    def __init__(self, picker: WordPicker) -> None:
        self.picker = picker

    async def pick_turn(
        self,
        *,
        conversation: str,
        at: datetime,
        material: str,
        instruction: str | None = None,
        turn_id: str | None = None,
        completed_at: datetime | None = None,
        workspace: str | None = None,
        is_opener: bool | None = None,
        stage_thread: bool = False,
    ) -> TurnPick:
        try:
            picked = await self.picker.pick_turn_with_continued(
                conversation=conversation, at=at, material=material, instruction=instruction, turn_id=turn_id,
                completed_at=completed_at, workspace=workspace, is_opener=is_opener, stage_thread=stage_thread,
            )  # fmt: skip
        except KindModelOutputError as exc:
            raise BehaviorFusionRefusedError(str(exc)) from exc.__cause__
        return TurnPick(picked.kind_token, picked.continued_token)

    def commit_thread(self, turn_id: str) -> None:
        self._thread(turn_id, commit=True)

    def discard_thread(self, turn_id: str) -> None:
        self._thread(turn_id, commit=False)

    def _thread(self, turn_id: str, *, commit: bool) -> None:
        cross = self.picker.cross
        if cross is None:
            return
        if commit and cross.mode == "active":
            cross.commit(turn_id)
            return
        try:
            cross.commit(turn_id) if commit else cross.discard(turn_id)
        except Exception:
            logger.warning("cross-session thread change for %s was not settled", turn_id, exc_info=True)

    async def run_shadow(self, turn_id: str) -> None:
        if self.picker.cross is not None:
            await self.picker.cross.run_shadow(turn_id)


__all__ = [
    "MARK_FILENAME",
    "SKIP_BEHAVIOR_DISABLED",
    "SKIP_NO_TURNS",
    "SKIP_SUBAGENT",
    "BehaviorSessionConsumer",
    "SessionPicks",
    "UnwatchedGauge",
    "UnwatchedMark",
    "UnwatchedMarkError",
    "answered_question_tools",
    "async_question_tools",
    "build_session_reminders",
    "session_salvager",
    "session_turns",
    "unwatched_gauge",
    "with_workspaces",
]
