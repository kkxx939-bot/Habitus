"""会话 lane：一轮一轮地描述、选词并写成判断。

规则（选词见裁定 101）：
- 一轮出一条记录，不合并；"描述这一轮"之后用同一份材料在初始词表里选一个词（``picker``），结果随判断一起存，归约直接落。
  模型可以答"接着最近的某一条"（「续话」）：这一轮照常出记录、标「续话」，原来那条不改；
- 后台通知轮（叫醒通知打头、整轮没有他说的话）不调模型，由代码写一条「非事件」判断，走判断、回执、覆盖记录的现成路径，
  重放认得出它写过；
- 助手在这一轮里既没有答复也没有任何调用的（被打断、出错），不出记录；重发同一句话的情况由这一条覆盖；
- 同一轮重做时不重复写：写完了的跳过；上一次写到一半的（判断落了、回执没落）接着写完，连选词结果一起读回，不重问模型。
- 选词失败与描述失败是同一条路（模型用不了、内容被拦、输入超长都写成「错误」）：描述成了、选词没成时什么都不落，
  不留只有描述的半条判断；重试时描述与选词一起重做。
- 提醒的口（``reminders``；组合根现在不给，是什么都没有的 ``NoReminders``）：给了时每轮把他开口那一刻还开着的提醒带给模型，
  判出的回应在这一轮记录落定之后写回去。一轮只判一次、重放不重判：已经记录过的轮不再问模型，也就不再写回应；记录落定之后、
  回应写回之前断了，这一轮的回应就丢了，不为它重问模型。
- 这一轮记下来了的口（``turn_recorded``，裁定 119）：正常描述、选词、记成的那一轮，在 ``_consume`` 的 try/except 外面调一次，
  只交普通值（这一轮的 key、会话、选上的词、开口与最后一条消息的时刻、判断编号），等它做完再处理下一轮；由构造器交进来，不给
  是什么都不做的默认实现。重试成功、接着写完、写完了的、通知轮、放弃、落「错误」、补救都不调；口漏出的异常照常往上走，不会把刚记下的判断改写成
  「错误」（实现自己接住一切错误）。
- 写成「错误」的轮（系统出了问题没读成，裁定 94：确定性写不成，含内容安全拦下、输入超长，见 ``service``；
  模型此刻用不了或没配好（裁定 80：不抛给会话源等它重做，不然那一天照样到点定稿、下游把没看到的读成"没做"）、
  模型答了但格式不合，或重试账放弃了）只连累它自己，后面的轮照常判；它把这一轮本身放进重试堆（``backlog``，裁定 67），
  进来的原因（``RetryCause``）定重试试不试：能重试的由重试编排调 ``retry`` 再描述一次，成了就补一条判断（原「错误」不删，
  读的时候被它作废），没成就保持「错误」。重试编排（``behavior/retry``）对会话轮调的处理器是这里的 ``TurnHandler``：处理器
  跟着它试的东西走，重试包不反过来依赖 lane。

存储都是同步的文件读写，放到线程里做，不占着事件循环。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, tzinfo
from enum import Enum
from typing import Protocol

from habitus.behavior.fusion.errors import BehaviorFusionError
from habitus.behavior.fusion.lanes.session.config import SessionLaneConfig
from habitus.behavior.fusion.lanes.session.material import (
    ANSWERED_LABEL,
    question_calls,
    render_instruction,
    render_turn,
    without_answered,
)
from habitus.behavior.fusion.lanes.session.model import (
    SessionMessageRole,
    SessionTurn,
    decode_turn,
    encode_turn,
)
from habitus.behavior.fusion.lanes.session.picking import (
    NOTICE_DESCRIPTION,
    ThreadLifecyclePicker,
    TurnPick,
    TurnPicker,
)
from habitus.behavior.fusion.lanes.session.recorder import SessionTurnRecorder
from habitus.behavior.fusion.lanes.session.reminders import (
    ACCEPTED_ANSWERED_LABEL,
    AnsweredQuestion,
    NoReminders,
    PendingReminder,
    ReminderFeedback,
    ReminderResponse,
    ScopedReminderFeedback,
)
from habitus.behavior.fusion.lanes.session.service import (
    CONTENT_REFUSED,
    DESCRIBE_INVALID,
    DESCRIBE_UNAVAILABLE,
    RETRY_BUSY,
    RETRY_DETERMINISTIC,
    RETRY_INVALID,
    RETRY_UNAVAILABLE,
    DescribedTurn,
    SessionTurnDescriber,
)
from habitus.behavior.kinds.ids import Lane, not_event_token
from habitus.behavior.retry import (
    Admission,
    Attempt,
    NoRetryBacklog,
    RetryBacklog,
    RetryCause,
    RetryItem,
    RetryKind,
    retry_id,
)
from habitus.behavior.tree import BehaviorKind, BehaviorTree
from habitus.foundation.lifecycle import DeterministicFailure


class TurnDisposition(str, Enum):
    """一轮的去向。"""

    RECORDED = "recorded"  # 这次写了判断
    ALREADY_RECORDED = "already_recorded"  # 之前写过（重做时），包括上一次写到一半、这次接着写完的
    UNANSWERED = "unanswered"  # 助手没答复也没调用，不出记录
    ERROR = "error"  # 系统出了问题没读成：写成「错误」、放进重试堆，不再每次重做（裁定 94）


@dataclass(frozen=True)
class TurnOutcome:
    """一轮的处理结果，供回执与可观测用。"""

    turn: SessionTurn
    disposition: TurnDisposition
    judgement_id: str | None = None
    validation_attempts: int = 0
    #: 这一轮选上的词（选词的原样，没换算；只有这次描述、选词、记成的那一轮带）。
    kind_token: str | None = None
    #: 这一轮选「续话」时指向的那条最近记录的原始标记（瞬态，不落盘）。
    continued_token: str | None = None


class TurnRecorded(Protocol):
    """这一轮记下来了的口（组合根装会话 lane 时从构造器交进来）：只收普通值，行为层不认识实现。"""

    async def recorded(
        self,
        *,
        key: str,
        conversation: str,
        kind_token: str,
        instructed_at: datetime,
        completed_at: datetime,
        judgement_id: str,
        continued_token: str | None = None,
    ) -> None: ...


class NoTurnRecorded:
    """没接时的默认实现：什么都不做。"""

    async def recorded(
        self,
        *,
        key: str,
        conversation: str,
        kind_token: str,
        instructed_at: datetime,
        completed_at: datetime,
        judgement_id: str,
        continued_token: str | None = None,
    ) -> None:
        return None


async def _announce(recorded: TurnRecorded, outcome: TurnOutcome) -> None:
    """把刚记下的这一轮交给口（只有 ``_describe`` 正常返回的那一轮会到这里，词与判断编号一定都在）。"""

    turn = outcome.turn
    assert outcome.kind_token is not None and outcome.judgement_id is not None
    # 只有「续话」才带 continued_token：普通轮不传这个关键字，没加这个参数的旧实现照常可用
    if outcome.continued_token is None:
        await recorded.recorded(
            key=turn.key,
            conversation=turn.identity,
            kind_token=outcome.kind_token,
            instructed_at=turn.instructed_at,
            completed_at=turn.completed_at,
            judgement_id=outcome.judgement_id,
        )
        return
    await recorded.recorded(
        key=turn.key,
        conversation=turn.identity,
        kind_token=outcome.kind_token,
        instructed_at=turn.instructed_at,
        completed_at=turn.completed_at,
        judgement_id=outcome.judgement_id,
        continued_token=outcome.continued_token,
    )


class SessionLane:
    """把若干轮依次处理掉。某一轮的模型调用失败（模型用不了与确定性失败之外的）就整体抛出，由调用方（会话源的重做机制）
    之后重来；已经写过的轮重来时会被认出来、不重复写。"""

    def __init__(
        self,
        describer: SessionTurnDescriber,
        recorder: SessionTurnRecorder,
        reminders: ReminderFeedback | None = None,
        *,
        picker: TurnPicker,
        backlog: RetryBacklog | None = None,
        tree: BehaviorTree | None = None,
        turn_recorded: TurnRecorded | None = None,
    ) -> None:
        self.describer = describer
        self.recorder = recorder
        #: 选词（组合根注入词表包里的选词器）。
        self.picker = picker
        #: 开着的提醒从哪来、回应写到哪去（组合根在预测层装好之后接上；没接就是空实现）。
        self.reminders: ReminderFeedback = reminders if reminders is not None else NoReminders()
        #: 写成「错误」的轮放到哪里等重试（没接就只落「错误」）。
        self.backlog: RetryBacklog = backlog if backlog is not None else NoRetryBacklog()
        #: 这一支的行为树：补救时认"这一轮已经落树"（没给就只认覆盖记录与判断存储）。
        self.tree = tree
        #: 这一轮记下来了的口（组合根给；不给就什么都不做）。
        self.turn_recorded: TurnRecorded = turn_recorded if turn_recorded is not None else NoTurnRecorded()

    def attach_reminders(self, reminders: ReminderFeedback) -> None:
        """预测层装好之后把开着的提醒接进来（行为侧先装、预测层后装）。"""

        self.reminders = reminders

    async def consume(
        self,
        turns: Sequence[SessionTurn],
        *,
        before_each: Callable[[], None] | None = None,
        sources: tuple[str, ...] = (),
    ) -> tuple[TurnOutcome, ...]:
        """``before_each`` 在每一轮开始前调一次（调用方用它确认自己还该接着做），它抛错就停在这一轮之前。``sources`` 是这些轮
        所属的会话源（覆盖记录带上它，见 ``SessionTurnRecorder.record``）。"""

        return await self._each(turns, before_each, sources, given_up=None)

    async def abandon(
        self,
        turns: Sequence[SessionTurn],
        *,
        reason: str,
        before_each: Callable[[], None] | None = None,
        sources: tuple[str, ...] = (),
    ) -> tuple[TurnOutcome, ...]:
        """重试账对这份源放弃了（怎么失败的都一样）：还没写进树的轮不再问模型，写成一段「错误」；
        不留空白，下游就会把"看不到"读成"没做"。写完了的、写到一半的照常认回来。"""

        return await self._each(turns, before_each, sources, given_up=reason)

    async def _each(
        self,
        turns: Sequence[SessionTurn],
        before_each: Callable[[], None] | None,
        sources: tuple[str, ...],
        *,
        given_up: str | None,
    ) -> tuple[TurnOutcome, ...]:
        # 覆盖记录整批只读一次：每轮都读的话，读的量随已有记录数涨，一份长会话会越做越慢。
        covered = await asyncio.to_thread(self.recorder.covered)
        outcomes: list[TurnOutcome] = []
        for turn in turns:
            if before_each is not None:
                before_each()
            outcomes.append(await self._consume(turn, covered, sources, given_up))
        return tuple(outcomes)

    async def _consume(
        self, turn: SessionTurn, covered: frozenset[str], sources: tuple[str, ...], given_up: str | None
    ) -> TurnOutcome:
        if not turn.answered:
            return TurnOutcome(turn, TurnDisposition.UNANSWERED)
        if self.recorder.is_recorded(turn, covered):
            await asyncio.to_thread(_settle_recorded, self, turn)
            return TurnOutcome(turn, TurnDisposition.ALREADY_RECORDED)
        try:
            interrupted = await asyncio.to_thread(self.recorder.interrupted, turn)
            if interrupted is not None:
                judgement_id = await asyncio.to_thread(self.recorder.resume, turn, interrupted, sources=sources)
                await asyncio.to_thread(_settle_interrupted, self, turn.key, interrupted.unreadable)
                resumed = TurnDisposition.ERROR if interrupted.unreadable else TurnDisposition.ALREADY_RECORDED
                return TurnOutcome(turn, resumed, judgement_id)
            if turn.notice_only:
                return await self._notice(turn, sources)
            if given_up is not None:
                return await self._error(turn, RetryCause.GIVEN_UP, sources)
            outcome = await self._describe(turn, sources)
        except DeterministicFailure as exc:
            refused = isinstance(exc.__cause__, CONTENT_REFUSED)
            return await self._error(turn, RetryCause.REFUSED if refused else RetryCause.DETERMINISTIC, sources)
        except DESCRIBE_UNAVAILABLE:
            return await self._error(turn, RetryCause.UNAVAILABLE, sources)
        except DESCRIBE_INVALID:
            return await self._error(turn, RetryCause.INVALID, sources)
        # 在 try 外面：口漏出的错不会被当成描述失败、把刚记下的判断撤成「错误」；影子判同放在白天判之后
        if outcome.disposition is TurnDisposition.RECORDED:
            await _announce(self.turn_recorded, outcome)
            await _run_shadow(self.picker, turn.key)
        return outcome

    async def retry(self, turn: SessionTurn, *, commit: bool = True) -> TurnOutcome:
        """重试堆里的一轮（模型队列就近重试，裁定 97）：不看写没写过（它已经落了「错误」，覆盖记录
        会说"写过了"），再描述、选词一次，补一条判断。上一次重试写到一半就断了的（可读判断落了、还没归约），接着写完、不重问模型。
        经重试编排调时传 ``commit=False``，只暂存不立刻提交，等归约后 ``retried`` 确认落成再提交（封口撤回零泄漏）。
        失败就撤回这一次写下的（``withdraw``），错误照样抛给调用方（它按"模型用不了 / 内容不合格 / 确定性失败"计数）。"""

        if await asyncio.to_thread(_on_tree, self.tree, self.recorder, turn):
            if commit:
                await asyncio.to_thread(_commit_turn, self, turn.key)
            await _run_shadow(self.picker, turn.key)
            return TurnOutcome(turn, TurnDisposition.ALREADY_RECORDED)
        unfinished = await asyncio.to_thread(self.recorder.readable_unfinished, turn)
        if unfinished is not None:
            judgement_id = await asyncio.to_thread(self.recorder.resume, turn, unfinished)
            if commit:
                await asyncio.to_thread(_commit_turn, self, turn.key)
            await _run_shadow(self.picker, turn.key)
            return TurnOutcome(turn, TurnDisposition.RECORDED, judgement_id)
        try:
            outcome = await self._describe(turn, (), commit=commit)
        except Exception:
            # 被杀 / 取消（BaseException）不撤：留给下一次接着写完；上一次中途被杀剩下的由重试编排撤回（``abandon``）
            await asyncio.to_thread(self.withdraw, turn)
            raise
        await _run_shadow(self.picker, turn.key)
        return outcome

    def retried(self, turn: SessionTurn) -> bool:
        """``retry`` 写回的这一轮还在不在（落树或仍在待归约存储）；确认补回后幂等提交暂存的提醒反馈、线程变更与影子审计。"""

        found = self.recorder.readable_pending(turn) or _on_tree(self.tree, self.recorder, turn)
        if found:
            _commit_turn(self, turn.key)
        return found

    def withdraw(self, turn: SessionTurn) -> None:
        """撤回这一轮写到一半的重试，回到重试之前的样子（原「错误」不动）：重试失败时、上一次中途被杀剩下的那一项丢弃时。"""

        _discard_turn(self, turn.key)
        self.recorder.withdraw(turn)

    async def _describe(self, turn: SessionTurn, sources: tuple[str, ...], *, commit: bool = True) -> TurnOutcome:
        shown = await asyncio.to_thread(_strip_answered, self.reminders, turn)
        if not shown.answered and not turn.notice_only:
            return TurnOutcome(turn, TurnDisposition.UNANSWERED)
        open_at = _spoken_at(shown)
        pending = (
            () if open_at is None else await asyncio.to_thread(_open_reminders, self.reminders, open_at, turn.identity)
        )
        described = await self.describer.describe(shown, pending)
        kind_token, continued_token = await _pick(self.picker, turn, shown, self.describer.config, self.recorder.zone)
        resolved = tuple(ReminderResponse(pending[n - 1].reminder_id, p) for n, p in described.description.responses)
        await asyncio.to_thread(_stage_or_clear, self.reminders, turn.key, resolved, open_at)
        judgement_id = await asyncio.to_thread(_record_or_discard, self, turn, described, kind_token, sources)
        if commit and resolved and open_at is not None:
            await asyncio.to_thread(_commit_responses, self.reminders, turn.key, resolved, open_at)
        if commit and isinstance(self.picker, ThreadLifecyclePicker):
            await asyncio.to_thread(self.picker.commit_thread, turn.key)
        return TurnOutcome(
            turn, TurnDisposition.RECORDED, judgement_id, described.validation_attempts, kind_token, continued_token
        )

    async def _notice(self, turn: SessionTurn, sources: tuple[str, ...]) -> TurnOutcome:
        judgement_id = await asyncio.to_thread(
            self.recorder.record, turn, NOTICE_DESCRIPTION, kind_token=not_event_token(Lane.SESSION),
            validation_attempts=1, sources=sources,
        )  # fmt: skip
        return TurnOutcome(turn, TurnDisposition.RECORDED, judgement_id)

    async def _error(self, turn: SessionTurn, cause: RetryCause, sources: tuple[str, ...]) -> TurnOutcome:
        await asyncio.to_thread(_discard_turn, self, turn.key)
        failed = await asyncio.to_thread(self.recorder.record_error, turn, sources=sources)
        await asyncio.to_thread(self._keep, turn, cause)
        return TurnOutcome(turn, TurnDisposition.ERROR, failed)

    def salvage(self, turns: Sequence[SessionTurn]) -> tuple[TurnOutcome, ...]:
        """会话源"处理完了没有"的账坏了（信封完好，裁定 67）：逐轮看写没写过，没写过的落「错误」（数据坏了，
        裁定 94）、进重试堆（材料完好，由模型队列就近再描述一次，裁定 97；那一天已做过重试收尾的，堆按天拒收，
        裁定 68）。不问模型，全是同步的读写。

        "写过"三处任一认得出就算：覆盖记录、判断存储里凭据相同的判断（写了没归约；回执没落的照常接着写完）、树上
        （这一支那天有一条从这一轮开口那一刻开始的行为或空白）——覆盖记录可能早在判坏之前就随 Behavior"到终态"
        删掉了，只看它会把已经落树的轮重读一遍。"""

        covered = self.recorder.covered()
        outcomes: list[TurnOutcome] = []
        for turn in turns:
            if not turn.answered or (not turn.notice_only and not _strip_answered(self.reminders, turn).answered):
                outcomes.append(TurnOutcome(turn, TurnDisposition.UNANSWERED))
                continue
            if self.recorder.is_recorded(turn, covered) or self._landed(turn):
                _settle_recorded(self, turn)
                outcomes.append(TurnOutcome(turn, TurnDisposition.ALREADY_RECORDED))
                continue
            interrupted = self.recorder.interrupted(turn)
            if interrupted is not None:
                judgement_id = self.recorder.resume(turn, interrupted)
                _settle_interrupted(self, turn.key, interrupted.unreadable)
                outcomes.append(TurnOutcome(turn, TurnDisposition.ALREADY_RECORDED, judgement_id))
                continue
            _discard_turn(self, turn.key)
            failed = self.recorder.record_error(turn)
            self._keep(turn, RetryCause.DAMAGED)
            outcomes.append(TurnOutcome(turn, TurnDisposition.ERROR, failed))
        return tuple(outcomes)

    def _landed(self, turn: SessionTurn) -> bool:
        """这一支的树上，这一轮开口那一天有没有一条从这一刻开始的行为或空白（会话 lane 一轮一条，开口时刻精确到微秒）。"""

        if self.tree is None:
            return False
        return any(
            address.started_at == turn.instructed_at
            for kind in (BehaviorKind.OCCURRENCE, BehaviorKind.GAP)
            for address in self.tree.list_day_addresses(kind, _local_day(turn, self.recorder))
        )

    def _keep(self, turn: SessionTurn, cause: RetryCause) -> Admission:
        """这一轮放进重试堆；拒收的（满了、那天已过）它已经落了「错误」，堆自己记数（裁定 68）。"""

        return self.backlog.put(_retry_item(turn, cause, self.recorder))


def _local_day(turn: SessionTurn, recorder: SessionTurnRecorder) -> date:
    """这一轮开口那一刻在本地时区的日子。"""

    return turn.instructed_at.astimezone(recorder.zone).date()


def _spoken_at(turn: SessionTurn) -> datetime | None:
    """剔掉已按固定选项处理过的作答以后，这一轮里真正的人话最后一次开口的时刻；整轮没有真正人话给 None。"""

    prompts = [
        item.occurred_at
        for idx, item in enumerate(turn.messages)
        if item.role is SessionMessageRole.PROMPT
        and not (idx == 0 and (turn.woken or item.content.strip() in (ANSWERED_LABEL, ACCEPTED_ANSWERED_LABEL)))
    ]
    return max(prompts) if prompts else None


def _open_reminders(reminders: ReminderFeedback, at: datetime, conversation_id: str) -> tuple[PendingReminder, ...]:
    if isinstance(reminders, ScopedReminderFeedback):
        return reminders.open_for(at, conversation_id)
    return reminders.open(at)


def _strip_answered(reminders: ReminderFeedback, turn: SessionTurn) -> SessionTurn:
    return without_answered(turn, _answered_in(reminders, question_calls(turn), turn.last_said_at, turn.identity))


def _answered_in(
    reminders: ReminderFeedback, calls: frozenset[str], at: datetime, conversation_id: str
) -> frozenset[str] | frozenset[AnsweredQuestion]:
    if isinstance(reminders, ScopedReminderFeedback):
        return reminders.answered_questions(calls, at, conversation_id)
    return reminders.answered(calls, at)


def _stage_or_clear(
    reminders: ReminderFeedback, turn_key: str, responses: tuple[ReminderResponse, ...], at: datetime | None
) -> None:
    if isinstance(reminders, ScopedReminderFeedback):
        if responses and at is not None:
            reminders.stage(turn_key, responses, at=at)
        else:
            reminders.discard_staged(turn_key)


def _on_tree(tree: BehaviorTree | None, recorder: SessionTurnRecorder, turn: SessionTurn) -> bool:
    """这一轮是不是已经归约落成树上的一条可读行为（不含空白与未落树判断）。"""

    return tree is not None and any(
        address.started_at == turn.instructed_at
        for address in tree.list_day_addresses(BehaviorKind.OCCURRENCE, _local_day(turn, recorder))
    )


def _readable_recorded(recorder: SessionTurnRecorder, tree: BehaviorTree | None, turn: SessionTurn) -> bool:
    """这一轮已经落盘的是不是可读判断（拒绝「错误」判断与树上的空白 ``GAP``）。"""

    written = recorder._written(turn)
    if written:
        return any(item["behavior"] is not None for item in written)
    return True if tree is None else _on_tree(tree, recorder, turn)


def _settle_recorded(lane: SessionLane, turn: SessionTurn) -> None:
    if _readable_recorded(lane.recorder, lane.tree, turn):
        _commit_turn(lane, turn.key)
    else:
        _discard_turn(lane, turn.key)


def _commit_responses(
    reminders: ReminderFeedback, turn_key: str, responses: tuple[ReminderResponse, ...], at: datetime
) -> None:
    if isinstance(reminders, ScopedReminderFeedback):
        reminders.commit_staged(turn_key)
        return
    for response in responses:
        reminders.respond(turn_key, response, at=at)


def _settle_interrupted(lane: SessionLane, turn_key: str, unreadable: bool) -> None:
    (_discard_turn if unreadable else _commit_turn)(lane, turn_key)


def _commit_turn(lane: SessionLane, turn_key: str) -> None:
    if isinstance(lane.reminders, ScopedReminderFeedback):
        lane.reminders.commit_staged(turn_key)
    if isinstance(lane.picker, ThreadLifecyclePicker):
        lane.picker.commit_thread(turn_key)


def _discard_turn(lane: SessionLane, turn_key: str) -> None:
    if isinstance(lane.reminders, ScopedReminderFeedback):
        lane.reminders.discard_staged(turn_key)
    if isinstance(lane.picker, ThreadLifecyclePicker):
        lane.picker.discard_thread(turn_key)


def _record_or_discard(
    lane: SessionLane, turn: SessionTurn, described: DescribedTurn, kind_token: str, sources: tuple[str, ...]
) -> str:
    try:
        return lane.recorder.record(
            turn, described.description, kind_token=kind_token, validation_attempts=described.validation_attempts,
            sources=sources,
        )  # fmt: skip
    except Exception:
        if (
            isinstance(lane.picker, ThreadLifecyclePicker)
            and lane.recorder.interrupted(turn) is None
            and not lane.recorder.is_recorded(turn)
        ):
            lane.picker.discard_thread(turn.key)
        raise


async def _pick(
    picker: TurnPicker, turn: SessionTurn, shown: SessionTurn, config: SessionLaneConfig, zone: tzinfo
) -> tuple[str, str | None]:
    """选词：同一份材料、脱敏完整原话与轮次元数据；线程变更只暂存，等这一轮记成再提交。"""

    picked = await picker.pick_turn(
        conversation=turn.identity, at=turn.instructed_at.astimezone(zone), material=render_turn(shown, config=config),
        instruction=render_instruction(shown), turn_id=turn.key, completed_at=turn.completed_at.astimezone(zone),
        workspace=turn.workspace, is_opener=turn.start_sequence == 0, stage_thread=True,
    )  # fmt: skip
    return (picked.kind_token, picked.continued_token) if isinstance(picked, TurnPick) else (picked, None)


async def _run_shadow(picker: TurnPicker, turn_key: str) -> None:
    """这一轮判断落盘且通知白天判之后运行影子判同；出任何错只写日志，绝不连累已落盘的判断。"""

    if not isinstance(picker, ThreadLifecyclePicker):
        return
    try:
        await picker.run_shadow(turn_key)
    except Exception:
        logging.getLogger(__name__).warning("shadow cross-session check for %s failed", turn_key, exc_info=True)


def _retry_item(turn: SessionTurn, cause: RetryCause, recorder: SessionTurnRecorder) -> RetryItem:
    """这一轮放进重试堆的那一项（按开口那天进堆，裁定 68）。"""

    return RetryItem(
        retry_id(RetryKind.TURN, turn.key), RetryKind.TURN, cause, _local_day(turn, recorder), recorder.clock(),
        encode_turn(turn),
    )  # fmt: skip


class TurnHandler:
    """重试堆里会话轮的处理器（裁定 67、68）：交给会话 lane 再描述一次。"""

    def __init__(self, lane: SessionLane) -> None:
        self.lane = lane

    async def attempt(self, item: RetryItem) -> Attempt:
        try:
            turn = decode_turn(item.payload)
        except BehaviorFusionError:
            return Attempt.DETERMINISTIC
        try:
            await self.lane.retry(turn, commit=False)
        except RETRY_DETERMINISTIC:
            return Attempt.DETERMINISTIC
        except RETRY_UNAVAILABLE:
            return Attempt.UNAVAILABLE
        except RETRY_BUSY:
            return Attempt.BUSY
        except RETRY_INVALID:
            return Attempt.INVALID
        return Attempt.RECOVERED

    def recovered(self, item: RetryItem) -> bool:
        try:
            turn = decode_turn(item.payload)
        except BehaviorFusionError:
            return False
        return self.lane.retried(turn)

    def abandon(self, item: RetryItem) -> None:
        try:
            turn = decode_turn(item.payload)
        except BehaviorFusionError:
            return
        self.lane.withdraw(turn)


__all__ = ["NoTurnRecorded", "SessionLane", "TurnDisposition", "TurnHandler", "TurnOutcome", "TurnRecorded"]
