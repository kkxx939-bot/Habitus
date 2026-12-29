"""选词：一条记录一次模型调用，答复落成 ``kind_token``。"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, tzinfo
from typing import Any, Protocol, TypeVar, runtime_checkable

from habitus.behavior.kinds.calls import CallFailure, KindModelCaller, KindModelOutputError, call_failure
from habitus.behavior.kinds.grow import Proposal, settle
from habitus.behavior.kinds.ids import ClassId, Lane, continued_token, missing_token, not_event_token, pending_token
from habitus.behavior.kinds.model import Vocabulary
from habitus.behavior.kinds.pick.cross_session import CrossSessionThreads, TurnFacts, build_judge, resolve_picked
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
from habitus.behavior.kinds.pick.recent import format_record_line, is_mine, select_records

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
    if isinstance(pick, bool) or not isinstance(pick, int) or pick <= 0:
        raise ValueError(f"pick 必须是词编号整数或固定选项之一，实际 {pick!r}")
    word_id = ClassId(vocabulary.lane, pick)
    if word_id not in vocabulary:
        raise ValueError(f"pick 编号 {pick} 不在词表里")
    return str(word_id)


class WordPicker:
    """一条 lane 的选词器。"""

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
        zone: tzinfo | None = None,
    ) -> None:
        if state is not None and state.lane is not vocabulary.lane:
            raise ValueError("the vocabulary state belongs to another lane")
        self.caller, self.vocabulary, self.state = caller, vocabulary, state
        self.records: RecentRecords = records if records is not None else _NoRecords()
        self.notes: TurnNotes = notes if notes is not None else _NoRecords()
        self.config = caller.config
        self._zone = zone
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
        # 只有「这场对话里的」（含已挂上的线程）按 1..M 编号供 continue 续接；「别的对话里的」用 `- ` 列出仅作参考
        mine = [past for past in listed if is_mine(past, conversation, bound)]
        others = [past for past in listed if not is_mine(past, conversation, bound)]
        earlier = await self._earlier(conversation, at, turn_id)
        shown = self.config.said_shown_chars
        mine_lines = [format_record_line(number, past, vocabulary, shown) for number, past in enumerate(mine, start=1)]
        other_lines = [format_record_line(None, past, vocabulary, shown) for past in others]

        answer = await self._ask(
            system=session_system(
                vocabulary, max_level=self.config.max_level, max_name_chars=self.config.max_name_chars
            ),
            user=session_user(material, earlier, mine_lines, other_lines),
            schema=_schema(SESSION_FIXED, continues=True),
            validator=lambda parsed: _validate_turn(
                parsed, vocabulary, mine, continued=self._continued, not_event=self._not_event, missing=self._missing
            ),
        )
        raw = instruction if instruction is not None else _said(material)
        opener = is_opener is not False and not earlier and not mine
        facts = TurnFacts(conversation, at, completed_at, turn_id, workspace, raw, opener)
        result, thread_id = await self._finish(answer, vocabulary, found, facts, stage_thread=stage_thread)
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
        self,
        answer: object,
        vocabulary: Vocabulary,
        found: Sequence[PastRecord],
        facts: TurnFacts,
        *,
        stage_thread: bool = False,
    ) -> tuple[TurnPickResult, str | None]:
        cross = self.cross
        if isinstance(answer, TurnPickResult):
            thread = None if cross is None else await cross.advance(facts, answer.thread_id, answer.continued_token)
            return answer, thread
        if not isinstance(answer, tuple):
            return TurnPickResult(str(answer)), None
        picked, proposals = answer
        if cross is not None:
            effective = resolve_picked(
                vocabulary, picked, [p.name for p in proposals],
                max_level=self.config.max_level, max_name_chars=self.config.max_name_chars,
            )  # fmt: skip
            target = await cross.before_settle(facts, str(effective), vocabulary, found, staged=stage_thread)
            if target is not None:
                return TurnPickResult(self._continued, target.word_token), target.thread_id
        token = str(await self._settle(picked, proposals, at=facts.at))
        return TurnPickResult(token), None if cross is None else await cross.create(facts, token)

    async def _settle(self, picked: ClassId, proposals: tuple[Proposal, ...], *, at: datetime) -> ClassId:
        assert self.state is not None
        final: list[ClassId] = []

        def change(vocabulary: Vocabulary) -> Vocabulary:
            settled, word_id = settle(vocabulary, picked, proposals, at=at, config=self.config, zone=self._zone)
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
            system=physical_system(
                vocabulary, max_level=self.config.max_level, max_name_chars=self.config.max_name_chars
            ),
            user=physical_user(material),
            schema=_schema(PHYSICAL_FIXED, continues=False),
            validator=validate,
        )
        return answer if isinstance(answer, str) else str(await self._settle(*answer, at=at))

    async def _ask(
        self, *, system: str, user: str, schema: Mapping[str, Any], validator: Callable[[object], T]
    ) -> T | str:
        try:
            return await self.caller.call(
                system=system, user=user, schema=schema, name="behavior_word_pick", validator=validator
            )
        except KindModelOutputError as exc:
            if call_failure(exc) is CallFailure.INVALID:
                return self._pending  # 重问用尽仍不合格：记「待定」，不硬归
            raise

    async def _earlier(self, conversation: str, at: datetime, turn_id: str | None) -> list[str]:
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
    if first.turn_id is not None and second.turn_id is not None:
        return first.turn_id == second.turn_id
    return first.conversation == second.conversation and first.at.astimezone(UTC) == second.at.astimezone(UTC)


def _validate_turn(
    parsed: object,
    vocabulary: Vocabulary,
    mine: Sequence[PastRecord],
    *,
    continued: str,
    not_event: str,
    missing: str,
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
            if not mine:
                raise ValueError("「这场对话里的」目前没有可续接的记录，不能选 continue，请改选词编号、missing 或 none")
            if not 1 <= continues <= len(mine):
                raise ValueError(
                    f"continues 编号 {continues} 不在「这场对话里的」编号 1..{len(mine)} 里，请改选词编号、missing 或 none"
                )
            return TurnPickResult(continued, mine[continues - 1].token, mine[continues - 1].thread_id)
        if continues is not None:
            raise ValueError("pick 不是 continue 时 continues 必须是 null")
        return TurnPickResult(not_event if pick == NONE else missing)
    if continues is not None:
        raise ValueError("pick 是词编号时 continues 必须是 null")
    return ClassId.parse(_word_token(vocabulary, pick)), proposals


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
    if isinstance(item, _Seen):
        return f"（{item.at:%H:%M}）\n{format_hot_earlier_turn(item.material, chars)}"
    said = head_tail_excerpt(item.said, chars) if item.cleaned else smart_clean_excerpt(item.said, chars)
    return f"（{item.at:%H:%M}）\n他说：{said}"


def _tail(items: list[T], count: int) -> list[T]:
    return items[-count:] if count > 0 else []


def _said(material: str) -> str:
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
