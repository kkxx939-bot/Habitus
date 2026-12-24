"""选词：一条记录一次模型调用，答复落成 ``kind_token``（裁定 101）。

| 模型答                  | ``kind_token``                         |
|-------------------------|----------------------------------------|
| 词的编号（整数）         | 这个词                                  |
| ``none``                | 「非事件」（只有会话 lane）             |
| ``continue`` + 记录编号  | 「续话」（只有会话 lane；原来那条不改） |
| ``missing``             | 「表外」                                |
| 重问之后仍不合格         | 「待定」                                |

答复还可以带一个新节点（``new``，裁定 101、102）：代码按 ``grow.settle`` 收它，节点在
这一刻写进这条 lane 的词表状态，记录挂在最终那个节点上（``kind_token`` 仍是一个编号）。每一条按此刻的词表状态拼提示词，后面的
记录马上能选到新节点。两条 lane 收节点、生命周期是同一套代码、同一组配置；物理 lane 没有 ``none``、``continue`` 与上文。

答复结构不合格（不是 JSON、字段不对、编号不在表里、标题当词、续的记录不在列表里）由结构化客户端带着错误重问，
次数是 ``pick_retries``；用尽记「待定」，不硬归。这一份内容被拦、输入超长抛 ``KindModelOutputError``（调用方按错误处理），
模型整个用不了的原样抛出。

会话 lane 的上文（裁定 132 及 2026-12-23 部分修订）：

- 【最近的记录】每一轮现读（``RecentRecords``，组合根从没落树的判断和树上的事件读，按开口时刻与结束时刻消歧对上行为这边按天
  过期的小文件里"是哪场对话"和去噪摘录，对不上的不列）；这里只按口径挑：开始早于这一轮、是词或「表外」，这一支最近
  ``recent_records`` 条加这场对话最近 ``recent_same_conversation`` 条，去重、分两段，且 ``continue`` 仅允许续接「这场对话里的」
  记录。每一轮选词时经 ``TurnNotes`` 写一行（脱敏完整原话经 ``extract_clean_excerpt`` 截到 ``said_stored_chars`` 个字）；
  清单展示时已清洗的 ``v2`` 行走纯头尾裁剪 ``head_tail_excerpt``，旧 ``v1`` 行走 ``extract_clean_excerpt``。
- 【这场对话里之前的几轮】进程里记完整渲染材料（不落盘，裁定 33）；当读口实现 ``EarlierTurns`` 时同时从按天过期的小文件
  冷读同会话脱敏摘录（旧 ``v1`` 行先经 ``extract_clean_excerpt`` 去噪），按实际时刻与结束时刻过滤、同轮热覆盖冷后取最近
  ``earlier_turns`` 轮。
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol, TypeVar, runtime_checkable

from habitus.behavior.kinds.calls import CallFailure, KindModelCaller, KindModelOutputError, call_failure
from habitus.behavior.kinds.grow import Proposal, settle
from habitus.behavior.kinds.ids import (
    ClassId,
    Lane,
    continued_token,
    is_word,
    missing_token,
    not_event_token,
    pending_token,
)
from habitus.behavior.kinds.model import Vocabulary
from habitus.behavior.kinds.pick.cross_session import CrossSessionThreads, TurnFacts, build_judge
from habitus.behavior.kinds.pick.excerpt import format_hot_earlier_turn, head_tail_excerpt, smart_clean_excerpt
from habitus.behavior.kinds.pick.prompt import (
    CONTINUE,
    NONE,
    PHYSICAL_FIXED,
    SESSION_FIXED,
    physical_system,
    physical_user,
    session_system,
    session_user,
)
from habitus.behavior.kinds.pick.recent import is_mine, select_records

T = TypeVar("T")


class VocabularyState(Protocol):
    """选词器用到的词表状态（生产里是这条 lane 的 ``BehaviorKindStore``）：此刻的词表、读改写回。"""

    @property
    def lane(self) -> Lane: ...

    def read(self) -> Vocabulary: ...

    def update(self, change: Callable[[Vocabulary], Vocabulary]) -> Vocabulary: ...


@dataclass(frozen=True)
class TurnPickResult:
    """会话 lane 一轮选词的瞬态结果：落盘的 ``kind_token``，以及选「续话」时指向的那条最近记录的原始 ``token``（不落盘）；
    ``thread_id`` 是所续那条记录所在的线程（只在选词器里用，不参与比较）。"""

    kind_token: str
    continued_token: str | None = None
    thread_id: str | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class PastRecord:
    """最近的一条记录（读口交回的普通值）：开口时刻（带本地偏移）、是哪场对话、他说的那一段、词（原样，没换算）；
    ``cleaned`` 标明 ``said`` 已在写盘时经去噪摘录（``v2`` 行）；``thread_id`` 是这一轮所在的跨会话任务线程。"""

    at: datetime
    conversation: str
    said: str
    token: str
    cleaned: bool = False
    thread_id: str | None = None


@dataclass(frozen=True)
class PastTurn:
    """冷读口交回的同一场对话里之前的一轮（普通值，只含按天过期小文件里的脱敏摘录）；``cleaned`` 标明 ``said`` 已在写盘时去噪（``v2`` 行）。"""

    at: datetime
    conversation: str
    said: str
    turn_id: str | None = None
    completed_at: datetime | None = None
    cleaned: bool = False


class RecentRecords(Protocol):
    """读最近的记录：``at`` 这一轮开口那一天往前几天里的全部记录（实现在组合根；读不出的部分它自己报出、少交）。"""

    def recent(self, at: datetime) -> Sequence[PastRecord]: ...


@runtime_checkable
class EarlierTurns(Protocol):
    """冷读同一场对话里之前的几轮（可选实现于读口；只从按天过期小文件返回脱敏摘录，不存完整材料）。"""

    def earlier(self, *, conversation: str, at: datetime, limit: int) -> Sequence[PastTurn]: ...


class TurnNotes(Protocol):
    """写这一轮的那一行：开口时刻、是哪场对话、他说的那一段与可选轮次元数据（实现在组合根；写不成它自己报出，不抛）。"""

    def note(
        self,
        *,
        at: datetime,
        conversation: str,
        said: str,
        turn_id: str | None = None,
        completed_at: datetime | None = None,
        workspace: str | None = None,
        thread_id: str | None = None,
    ) -> None: ...


class _NoRecords:
    """没接读口、写口时（物理一支、单测）：没有最近的记录，也不写。"""

    def recent(self, at: datetime) -> Sequence[PastRecord]:
        return ()

    def note(
        self,
        *,
        at: datetime,
        conversation: str,
        said: str,
        turn_id: str | None = None,
        completed_at: datetime | None = None,
        workspace: str | None = None,
        thread_id: str | None = None,
    ) -> None:
        return None


@dataclass(frozen=True)
class _Seen:
    """进程里记着的一轮（给【之前的几轮】）：哪个会话、什么时候、给模型看的材料与可选轮次元数据。"""

    conversation: str
    at: datetime
    material: str
    turn_id: str | None = None
    completed_at: datetime | None = None


_SLOT: dict[str, Any] = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "definition": {"type": "string"}},
    "required": ["definition", "name"],
    "additionalProperties": False,
}


def _schema(fixed: Sequence[str], *, continues: bool) -> dict[str, Any]:
    """``continues`` 只有会话 lane 有；``new`` 两条 lane 都有。"""

    properties: dict[str, Any] = {"pick": {"anyOf": [{"type": "integer"}, {"type": "string", "enum": list(fixed)}]}}
    if continues:
        properties["continues"] = {"type": ["integer", "null"]}
    properties["new"] = {
        "anyOf": [
            {"type": "null"},
            {
                "type": "object",
                "properties": {"first": _SLOT, "second": {"anyOf": [{"type": "null"}, _SLOT]}},
                "required": ["first", "second"],
                "additionalProperties": False,
            },
        ]
    }
    return {
        "type": "object",
        "properties": properties,
        "required": sorted(properties),
        "additionalProperties": False,
    }


def _proposals(new: object) -> tuple[Proposal, ...]:
    """答复里的 ``new``：null，或按顺序的 first、second（只填 second 不合格）。名字、定义要是一行非空文字；长度、层数、
    重名这些数得出来的由 ``grow.settle`` 查（不过就不建，不重问）。"""

    if new is None:
        return ()
    if not isinstance(new, Mapping) or set(new) != {"first", "second"}:
        raise ValueError("new 必须是 null 或正好带 first、second 的对象")
    if new["first"] is None:
        raise ValueError("要写新节点就必须填 first；不许只填 second")
    slots = [new["first"]] if new["second"] is None else [new["first"], new["second"]]
    found = []
    for slot in slots:
        if not isinstance(slot, Mapping) or set(slot) != {"name", "definition"}:
            raise ValueError("new 的每一格必须正好是 name、definition")
        for label in ("name", "definition"):
            value = slot[label]
            if not isinstance(value, str) or not value.strip() or any(not ch.isprintable() for ch in value):
                raise ValueError(f"new 的 {label} 必须是一行非空文字")
        found.append(Proposal(slot["name"], slot["definition"]))
    return tuple(found)


def _word_token(vocabulary: Vocabulary, pick: object) -> str:
    """答复里的词编号（整数）换成这条 lane 的编号；不在表里、不是整数都不合格。"""

    if isinstance(pick, bool) or not isinstance(pick, int) or pick <= 0:
        raise ValueError(f"pick 必须是词编号整数或固定选项之一，实际 {pick!r}")
    word_id = ClassId(vocabulary.lane, pick)
    if word_id not in vocabulary:
        raise ValueError(f"pick 编号 {pick} 不在词表里")
    return str(word_id)


class WordPicker:
    """一条 lane 的选词器。``vocabulary`` 是这条 lane 的初始词表（定 lane 用）；``state`` 是词表状态的存储（每一条从它读此刻的
    词表、把新节点写进去；两条 lane 都给）；``records``、``notes`` 是【最近的记录】的读口与写口（只有会话 lane 给）；
    ``threads`` 是跨会话线程的存储（只有会话 lane 给，``cross_session_mode`` 不是 ``off`` 才判同），判同经 ``verifier_caller``
    （不给就用 ``caller``）。"""

    def __init__(
        self,
        caller: KindModelCaller,
        vocabulary: Vocabulary,
        *,
        state: VocabularyState | None = None,
        records: RecentRecords | None = None,
        notes: TurnNotes | None = None,
        threads: CrossSessionThreads | None = None,
        verifier_caller: KindModelCaller | None = None,
    ) -> None:
        if state is not None and state.lane is not vocabulary.lane:
            raise ValueError("the vocabulary state belongs to another lane")
        self.caller = caller
        self.vocabulary = vocabulary
        self.state = state
        self.records: RecentRecords = records if records is not None else _NoRecords()
        self.notes: TurnNotes = notes if notes is not None else _NoRecords()
        self.config = caller.config
        #: 跨会话同任务线程的第二段（没接线程存储或模式是 ``off`` 时没有）。
        self.cross = build_judge(self.config, verifier_caller or caller, threads)
        lane = vocabulary.lane
        self._not_event, self._continued = not_event_token(lane), continued_token(lane)
        self._missing, self._pending = missing_token(lane), pending_token(lane)
        # 每场对话最近几轮（不管选成了什么），给【之前的几轮】，只在进程里
        self._by_conversation: dict[str, deque[_Seen]] = {}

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
    ) -> str:
        """会话 lane 的一轮：``material`` 是给"描述这一轮"的同一份材料，``at`` 是他开口的时刻（本地时刻；新节点"哪一刻写的"、
        "最后被选中"记它）。"""

        return (
            await self.pick_turn_with_continued(
                conversation=conversation,
                at=at,
                material=material,
                instruction=instruction,
                turn_id=turn_id,
                completed_at=completed_at,
                workspace=workspace,
                is_opener=is_opener,
                stage_thread=stage_thread,
            )
        ).kind_token

    async def pick_turn_with_continued(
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
    ) -> TurnPickResult:
        """同 ``pick_turn``，但在答复为 ``continue`` 时一并带出所续那条最近记录的原始 ``token``（不改变落盘结果、无实例可变态）。
        ``stage_thread`` 为真时线程变更只暂存、等 lane 在这一轮记成后提交；为假时当场提交、当场跑影子判同。"""

        if self.state is None:
            raise ValueError("the session picker needs the vocabulary state")
        vocabulary = self.state.read()
        found = await asyncio.to_thread(self.records.recent, at)
        bound = frozenset() if self.cross is None else await self.cross.bound(conversation, at, turn_id)
        listed = select_records(
            found, conversation, at, recent_records=self.config.recent_records,
            recent_same_conversation=self.config.recent_same_conversation, missing=self._missing, bound_thread_ids=bound,
        )  # fmt: skip
        # 编号连着排：先这场对话里的（含已挂上的线程），再别的对话里的（两段各按时间）；continues 按这个顺序换回记录
        records = [past for past in listed if is_mine(past, conversation, bound)]
        mine_count = len(records)
        records += [past for past in listed if not is_mine(past, conversation, bound)]
        earlier = await self._earlier(conversation, at, turn_id)
        shown = self.config.said_shown_chars
        lines = [_format_record_line(number, past, vocabulary, shown) for number, past in enumerate(records, start=1)]

        def validate(parsed: object) -> TurnPickResult | tuple[ClassId, tuple[Proposal, ...]]:
            return self._validate_turn(parsed, vocabulary, records, mine_count=mine_count)

        answer = await self._ask(
            system=session_system(vocabulary),
            user=session_user(material, earlier, lines[:mine_count], lines[mine_count:]),
            schema=_schema(SESSION_FIXED, continues=True),
            validator=validate,
        )
        raw = instruction if instruction is not None else _said(material)
        opener = is_opener is not False and not earlier and mine_count == 0
        result, thread_id = await self._finish(
            answer, vocabulary, found, TurnFacts(conversation, at, completed_at, turn_id, workspace, raw, opener)
        )
        _remember(
            self._by_conversation, _Seen(conversation, at, material, turn_id, completed_at), self.config.earlier_turns
        )
        said = smart_clean_excerpt(raw, self.config.said_stored_chars)
        await asyncio.to_thread(
            self.notes.note, at=at, conversation=conversation, said=said, turn_id=turn_id, completed_at=completed_at,
            workspace=workspace, thread_id=thread_id,
        )  # fmt: skip
        if self.cross is not None and turn_id is not None and not stage_thread:
            await self.cross.settle_now(turn_id)
        return result

    async def _finish(
        self, answer: object, vocabulary: Vocabulary, found: Sequence[PastRecord], facts: TurnFacts
    ) -> tuple[TurnPickResult, str | None]:
        """第一段的答复落成结果：「续话」推进所续记录的线程；选成词时先过第二段（``active`` 挂上就答「续话」、不收词），
        再收词、建线程。返回结果与这一轮所在的线程。"""

        cross = self.cross
        if isinstance(answer, TurnPickResult):
            thread = None if cross is None else await cross.advance(facts, answer.thread_id, answer.continued_token)
            return answer, thread
        if not isinstance(answer, tuple):
            return TurnPickResult(str(answer)), None
        picked, proposals = answer
        target = None if cross is None else await cross.before_settle(facts, str(picked), vocabulary, found)
        if target is not None:
            return TurnPickResult(self._continued, target.word_token), target.thread_id
        token = str(await self._settle(picked, proposals, at=facts.at))
        return TurnPickResult(token), None if cross is None else await cross.create(facts, token)

    def _validate_turn(
        self,
        parsed: object,
        vocabulary: Vocabulary,
        records: Sequence[PastRecord],
        *,
        mine_count: int,
    ) -> TurnPickResult | tuple[ClassId, tuple[Proposal, ...]]:
        if not isinstance(parsed, Mapping) or set(parsed) != {"pick", "continues", "new"}:
            raise ValueError("字段必须正好是 pick、continues、new")
        pick, continues = parsed["pick"], parsed["continues"]
        proposals = _proposals(parsed["new"])
        if isinstance(pick, str) and proposals:
            raise ValueError("pick 不是词编号时 new 必须是 null")
        if isinstance(pick, str):
            if pick not in SESSION_FIXED:
                raise ValueError(f"pick 是字符串时只能是 {list(SESSION_FIXED)}，实际 {pick!r}")
            if pick == CONTINUE:
                if isinstance(continues, bool) or not isinstance(continues, int):
                    raise ValueError("pick 为 continue 时 continues 必须是整数记录编号")
                if not 1 <= continues <= len(records):
                    raise ValueError(f"continues 编号 {continues} 不在【最近的记录】里")
                if continues > mine_count:
                    raise ValueError(
                        f"continues 编号 {continues} 属于「别的对话里的」记录，不能跨对话续接，请改选词编号、missing 或 none"
                    )
                return TurnPickResult(self._continued, records[continues - 1].token, records[continues - 1].thread_id)
            if continues is not None:
                raise ValueError("pick 不是 continue 时 continues 必须是 null")
            return TurnPickResult(self._not_event if pick == NONE else self._missing)
        if continues is not None:
            raise ValueError("pick 是词编号时 continues 必须是 null")
        return ClassId.parse(_word_token(vocabulary, pick)), proposals

    async def _settle(self, picked: ClassId, proposals: tuple[Proposal, ...], *, at: datetime) -> ClassId:
        """把选中的词与新节点收进此刻的词表状态（读、改、写回）；返回记录最终挂的节点。选中的是初始词、又没有新节点时不碰盘。
        写入要等词表状态的跨进程租约（最多一个租约时长），放到线程里做，不占着事件循环。"""

        assert self.state is not None
        final: list[ClassId] = []

        def change(vocabulary: Vocabulary) -> Vocabulary:
            settled, word_id = settle(vocabulary, picked, proposals, at=at, config=self.config)
            final.append(word_id)
            return settled

        await asyncio.to_thread(self.state.update, change)
        return final[0]

    async def pick_record(self, material: str, *, at: datetime) -> str:
        """物理 lane 的一条记录（上游送来的一段写成的判断：名字、概要、目标、步骤）。``at`` 是这一段开始的时刻（新节点"哪一刻写的"、
        "最后被选中"记它；在用计数按记录的日子算，同一个口）。按此刻的词表状态拼提示词，答复带新节点时同会话 lane 一样收进词表状态。"""

        if self.state is None:
            raise ValueError("the physical picker needs the vocabulary state")
        vocabulary = self.state.read()

        def validate(parsed: object) -> str | tuple[ClassId, tuple[Proposal, ...]]:
            if not isinstance(parsed, Mapping) or set(parsed) != {"pick", "new"}:
                raise ValueError("字段必须正好是 pick、new")
            pick = parsed["pick"]
            proposals = _proposals(parsed["new"])
            if isinstance(pick, str):
                if pick not in PHYSICAL_FIXED:
                    raise ValueError(f"pick 是字符串时只能是 {list(PHYSICAL_FIXED)}，实际 {pick!r}")
                if proposals:
                    raise ValueError("pick 不是词编号时 new 必须是 null")
                return self._missing
            return ClassId.parse(_word_token(vocabulary, pick)), proposals

        answer = await self._ask(
            system=physical_system(vocabulary),
            user=physical_user(material),
            schema=_schema(PHYSICAL_FIXED, continues=False),
            validator=validate,
        )
        return answer if isinstance(answer, str) else str(await self._settle(*answer, at=at))

    async def _ask(
        self, *, system: str, user: str, schema: Mapping[str, Any], validator: Callable[[object], T]
    ) -> T | str:
        """校验器的结果；重问用尽仍不合格是「待定」。"""

        try:
            return await self.caller.call(
                system=system, user=user, schema=schema, name="behavior_word_pick", validator=validator
            )
        except KindModelOutputError as exc:
            if call_failure(exc) is CallFailure.INVALID:
                return self._pending  # 重问用尽仍不合格：记「待定」，不硬归
            raise

    async def _earlier(self, conversation: str, at: datetime, turn_id: str | None) -> list[str]:
        """这场对话里这一轮之前的几轮：进程里的热轮，加读口实现 ``EarlierTurns`` 时从小文件冷读的。"""

        limit = self.config.earlier_turns
        cold: Sequence[PastTurn] = ()
        if limit > 0 and isinstance(self.records, EarlierTurns):
            cold = await asyncio.to_thread(self.records.earlier, conversation=conversation, at=at, limit=limit)
        hot = self._by_conversation.get(conversation, ())
        return _merge_earlier_turns(
            hot, cold, conversation=conversation, at=at, turn_id=turn_id, limit=limit, chars=self.config.earlier_chars
        )


#: 进程里最多记几个会话的【之前的几轮】（保护闸；超出时丢最久没用到的会话）。
_MAX_CONVERSATIONS = 256
_SECTION_HEADER_PREFIXES = ("助手干活时他又说（按先后）：", "助手中途说：", "助手调用：", "助手最后说：")


def _remember(by_conversation: dict[str, deque[_Seen]], seen: _Seen, earlier_turns: int) -> None:
    turns = by_conversation.pop(seen.conversation, None)
    if turns is None:
        turns = deque(maxlen=max(earlier_turns, 1))
    else:
        kept = [old for old in turns if not _same_turn(old, seen)]
        if len(kept) != len(turns):
            turns = deque(kept, maxlen=turns.maxlen)
    turns.append(seen)
    by_conversation[seen.conversation] = turns  # 最近用到的会话排到最后
    while len(by_conversation) > _MAX_CONVERSATIONS:
        del by_conversation[next(iter(by_conversation))]


def _same_turn(first: _Seen | PastTurn, second: _Seen | PastTurn) -> bool:
    """统一身份匹配：两边都有 ``turn_id`` 时比 ``turn_id``，任一边缺时退回比 ``(conversation, at_utc)``。"""

    if first.turn_id is not None and second.turn_id is not None:
        return first.turn_id == second.turn_id
    return first.conversation == second.conversation and first.at.astimezone(UTC) == second.at.astimezone(UTC)


def _display(vocabulary: Vocabulary, token: str | None) -> str:
    """最近的记录归到的词：删掉的节点显示它换算后的上级。"""

    if token is not None and is_word(token):
        word_id = ClassId.parse(vocabulary.resolve_token(token))
        if word_id in vocabulary:
            return vocabulary.get(word_id).name
    return "（表里没有）"


def _format_record_line(number: int, past: PastRecord, vocabulary: Vocabulary, shown: int) -> str:
    """【最近的记录】的一行：已清洗的 ``v2`` 摘录只做头尾裁剪，旧 ``v1`` 摘录先去噪。"""

    said = head_tail_excerpt(past.said, shown) if past.cleaned else smart_clean_excerpt(past.said, shown)
    return f"{number}. {past.at:%m-%d %H:%M} 他说「{said}」→ {_display(vocabulary, past.token)}"


def _merge_earlier_turns(
    hot: Iterable[_Seen],
    cold: Sequence[PastTurn],
    *,
    conversation: str,
    at: datetime,
    turn_id: str | None,
    limit: int,
    chars: int,
) -> list[str]:
    """这场对话里这一轮之前的几轮（冷热合并，最多 ``limit`` 轮，每轮截 ``chars`` 字；同轮热覆盖冷）。"""

    if limit <= 0:
        return []
    cutoff = at.timestamp()

    def eligible(item: _Seen | PastTurn) -> bool:
        if item.conversation != conversation:
            return False
        if turn_id is not None and item.turn_id == turn_id:
            return False
        if item.at.timestamp() >= cutoff:
            return False
        return item.completed_at is None or item.completed_at.timestamp() <= cutoff

    merged: list[_Seen | PastTurn] = [item for item in cold if eligible(item)]
    for seen in hot:
        if not eligible(seen):
            continue
        for index, existing in enumerate(merged):
            if _same_turn(existing, seen):
                merged[index] = seen
                break
        else:
            merged.append(seen)
    ordered = sorted(merged, key=lambda item: (item.at.timestamp(), (item.completed_at or item.at).timestamp()))
    return [_format_earlier_turn(item, chars) for item in _tail(ordered, limit)]


def _format_earlier_turn(item: _Seen | PastTurn, chars: int) -> str:
    """热轮走门控去噪/保真摘录；冷轮已清洗的 ``v2`` 摘录纯头尾裁剪，旧 ``v1`` 摘录先去噪再截。"""

    if isinstance(item, _Seen):
        return f"（{item.at:%H:%M}）\n{format_hot_earlier_turn(item.material, chars)}"
    said = head_tail_excerpt(item.said, chars) if item.cleaned else smart_clean_excerpt(item.said, chars)
    return f"（{item.at:%H:%M}）\n他说：{said}"


def _tail(items: list[T], count: int) -> list[T]:
    return items[-count:] if count > 0 else []


def _said(material: str) -> str:
    """从渲染材料提取"他说："之后的完整多行指令，到行首匹配助手分节头为止（无完整原话透传时的兜底）。"""

    if not material:
        return ""
    lines = material.splitlines()
    body = [lines[0].removeprefix("他说：")]
    for line in lines[1:]:
        if line.startswith(_SECTION_HEADER_PREFIXES):
            break
        body.append(line)
    return "\n".join(body)


__all__ = ["EarlierTurns", "PastRecord", "PastTurn", "RecentRecords", "TurnNotes", "TurnPickResult", "WordPicker"]
