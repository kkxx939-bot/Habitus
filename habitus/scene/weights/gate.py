"""门禁（裁定 127）：到了线的提醒里哪些可以说出口。两个纯函数，线和每件事的状态只在晚上变。

- ``judge_open_segment``：白天，一段还开着的段到此刻为止能不能说。用昨晚的表，不看答案；按 1 → 2 → 4 → 3 的次序查。
- ``doing_now``：白天，这个词此刻是不是他正在做的（自己或下级仍在进行或刚结束在窗口内），正在做的不挂。
- ``settle_gate_day``：晚上，拿当天每一段的事实（含"说了"）按 (词, 段号) 记账、走状态，最后一起挪线、一晚只夹一次。
  说了的段以事实为准，不重判门禁；一开段就结束的段什么都不动。说了、做了、但取走时他已经开始做了（裁定 129）：占一次，
  结果不算、不进线、不动状态。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from habitus.scene.weights.gate_model import (
    Bucket,
    DaytimeVerdict,
    GateMoment,
    GateNight,
    GateRules,
    GateSegment,
    GateTable,
    Mode,
    Result,
    SaidFeedback,
    SegmentAccount,
    Verdict,
    WordGate,
    resolve_feedback,
)
from habitus.scene.weights.model import Answer, Event, WeightsError, require_aware


@dataclass(frozen=True)
class ActiveSpan:
    """白天正在进行的活跃区间（不进事件序列与切段，只供 ``doing_now`` 判定）。"""

    word: str
    started_at: datetime
    last_seen: datetime
    parents: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "parents", tuple(self.parents))
        require_aware("started_at", self.started_at)
        require_aware("last_seen", self.last_seen)
        if not self.word:
            raise WeightsError("word must be non-empty text")
        # 换成 UTC 比真实先后：同一 ZoneInfo 下按钟面比会误判夏令时回拨那一小时
        if self.last_seen.astimezone(UTC) < self.started_at.astimezone(UTC):
            raise WeightsError("last_seen cannot precede started_at")
        if any(not parent for parent in self.parents) or len(set(self.parents)) != len(self.parents):
            raise WeightsError("parents must be distinct non-empty words")
        if self.word in self.parents:
            raise WeightsError("an active span cannot be its own parent")


def first_reach(moments: Sequence[GateMoment], line: float) -> GateMoment | None:
    """按先后第一个把握不低于线的时刻；没有是 ``None``。"""

    for moment in moments:
        if moment[1] >= line:
            return moment
    return None


def _is_active(item: Event | ActiveSpan, word: str, moment: datetime, window_seconds: int) -> bool:
    if item.word != word and word not in item.parents:
        return False
    if item.started_at.astimezone(UTC) > moment:
        return False
    return (moment - item.last_seen.astimezone(UTC)).total_seconds() <= window_seconds


def doing_now(
    events: Iterable[Event],
    word: str,
    now: datetime,
    window_seconds: int,
    *,
    active: Iterable[ActiveSpan] = (),
) -> bool:
    """白天判的"他正在做"（裁定 131）：这个词自己、或它的下级（``parents`` 里有它）在 ``events`` 或 ``active`` 里有一条
    此刻已经开始（``started_at <= now``）且最后所见距 ``now`` 不超过 ``window_seconds`` 秒（两头都含，覆盖进行中与刚结束在
    窗口内；未来开始的不算）。统一换成 UTC 算真实经过的秒数，夏令时回拨那一小时也按真实秒数算。"""

    moment = now.astimezone(UTC)
    return any(_is_active(event, word, moment, window_seconds) for event in events) or any(
        _is_active(span, word, moment, window_seconds) for span in active
    )


def _at_limit(rules: GateRules, taken: int) -> bool:
    return rules.daily_limit is not None and taken >= rules.daily_limit


def judge_open_segment(
    rules: GateRules,
    last_night: GateTable,
    word: str,
    natural_count: int,
    moments: Sequence[GateMoment],
    taken_today: int,
) -> DaytimeVerdict:
    """``moments`` 是这一段到此刻为止的时刻；``taken_today`` 是这件事今天已经占了几次，由调用方数。
    一开段就结束的段调用方不送进来。"""

    if natural_count < rules.min_occurrences:
        return DaytimeVerdict(Verdict.TOO_FEW, None, None)
    reached = first_reach(moments, last_night.line)
    if reached is None:
        return DaytimeVerdict(Verdict.BELOW_LINE, None, None)
    if _at_limit(rules, taken_today):
        verdict = Verdict.DAILY_LIMIT
    elif last_night.gate_of(word).mode is Mode.SILENT:
        verdict = Verdict.SILENT
    else:
        verdict = Verdict.SAY
    return DaytimeVerdict(verdict, reached[0], reached[1])


def _ordered(segments: Iterable[GateSegment]) -> list[GateSegment]:
    ordered = sorted(segments, key=lambda item: (item.word, item.number))
    if len({(item.word, item.number) for item in ordered}) != len(ordered):
        raise WeightsError("a day holds each (word, segment number) once")
    if len({item.day for item in ordered}) > 1:
        raise WeightsError("a night settles the segments of one day")
    return ordered


def _miss(rules: GateRules, current: WordGate) -> WordGate:
    misses = current.misses + 1
    if current.mode is Mode.REMIND and misses >= rules.misses_to_silence:
        return WordGate(Mode.SILENT, misses, 0)
    return WordGate(current.mode, misses, current.hits)


def _said(
    rules: GateRules,
    current: WordGate,
    answer: Answer,
    after_start: bool,
    feedback: Sequence[SaidFeedback] = (),
    ended_at: datetime | None = None,
) -> tuple[Result, bool, bool | None, bool, WordGate]:
    """说了的段（P7a 解耦）：结果、进不进线、进线方向（True 降线 / False 升线 / None 不进）、是否显式撞车、走过以后的状态。

    优先级：显式撞车（做了且取走不早于开始）→ 有效显式反馈「负」（无论后来做没做一律说错升线）/「已做」（不算、不撞车、
    不动状态）→ 原有行为答案口径。进静默时连错不清零。"""

    if answer is Answer.DONE and after_start:
        return Result.UNCOUNTED, False, None, True, current
    effective = resolve_feedback(feedback, behavior_done=answer, ended_at=ended_at)
    if effective is not None and effective.polarity == "负":
        return Result.WRONG, True, False, False, _miss(rules, current)
    if effective is not None and effective.polarity == "已做":
        return Result.UNCOUNTED, False, None, False, current
    if answer is Answer.UNKNOWN:
        return Result.UNCOUNTED, False, None, False, current
    if answer is Answer.DONE:
        return Result.RIGHT, True, True, False, WordGate(current.mode, 0, current.hits)
    return Result.WRONG, True, False, False, _miss(rules, current)


def _silent(rules: GateRules, current: WordGate, answer: Answer, before: bool) -> tuple[Result, WordGate]:
    """早上静默、当晚还没恢复、没说的段：预测对 / 预测错 / 不算。连对到数就恢复、两个数都清零。"""

    if answer is Answer.DONE and before:
        hits = current.hits + 1
        if hits >= rules.hits_to_resume:
            return Result.PREDICTED, WordGate()
        return Result.PREDICTED, WordGate(current.mode, current.misses, hits)
    if answer is Answer.NOT_DONE:
        return Result.MISPREDICTED, WordGate(current.mode, current.misses, 0)
    return Result.UNCOUNTED, current


class _Night:
    """一晚的账本：当前的状态、今天占了几次、当晚已经恢复的事、进线的段（按先后，做了没有）。"""

    def __init__(self, rules: GateRules, last_night: GateTable) -> None:
        self.rules = rules
        self.last_night = last_night
        self.words: dict[str, WordGate] = dict(last_night.words)
        self.taken: dict[str, int] = {}
        self.resumed: set[str] = set()
        self.counted: list[bool] = []

    def account(self, segment: GateSegment) -> SegmentAccount:
        reached = first_reach(segment.moments, self.last_night.line)
        before = (
            None
            if reached is None
            else (segment.answer is Answer.DONE and reached[0].astimezone(UTC) < segment.ended_at.astimezone(UTC))
        )
        if segment.opened_at >= segment.ended_at:
            bucket, counted, result, line_outcome, after_start = Bucket.NEVER_OPEN, False, None, None, False
        elif segment.said:
            bucket, counted, result, line_outcome, after_start = self._said(segment)
        else:
            bucket, counted, result, line_outcome = self._unsaid(segment, reached, before)
            after_start = False
        if counted:
            assert line_outcome is not None
            self.counted.append(line_outcome)
        at, confidence = (None, None) if reached is None else reached
        return SegmentAccount(
            segment.word, segment.number, segment.said, bucket, counted, result, before, at, confidence, after_start
        )

    def _said(self, segment: GateSegment) -> tuple[Bucket, bool, Result, bool | None, bool]:
        word = segment.word
        self.taken[word] = self.taken.get(word, 0) + 1
        current = self.words.get(word, WordGate())
        result, counted, line_outcome, after_start, self.words[word] = _said(
            self.rules, current, segment.answer, segment.said_after_start, segment.feedback, segment.ended_at
        )
        return Bucket.SAID, counted, result, line_outcome, after_start

    def _unsaid(
        self, segment: GateSegment, reached: GateMoment | None, before: bool | None
    ) -> tuple[Bucket, bool, Result | None, bool | None]:
        word = segment.word
        if segment.natural_count < self.rules.min_occurrences:
            return Bucket.TOO_FEW, False, None, None
        if reached is None:
            return Bucket.BELOW_LINE, False, None, None
        if _at_limit(self.rules, self.taken.get(word, 0)):
            return Bucket.DAILY_LIMIT, False, None, None
        counted = segment.answer is Answer.NOT_DONE or (segment.answer is Answer.DONE and bool(before))
        line_outcome: bool | None = (segment.answer is Answer.DONE) if counted else None
        if self.last_night.gate_of(word).mode is Mode.REMIND:
            return Bucket.NOT_TAKEN, counted, Result.UNCOUNTED, line_outcome
        if word in self.resumed:
            return Bucket.AFTER_RESUME, counted, Result.UNCOUNTED, line_outcome
        result, after = _silent(self.rules, self.words.get(word, WordGate()), segment.answer, bool(before))
        self.words[word] = after
        if after.mode is Mode.REMIND:
            self.resumed.add(word)
        return Bucket.SILENT, counted, result, line_outcome

    def line(self) -> float:
        """昨晚的线按先后一段一段加完，再夹一次。"""

        value = self.last_night.line
        for done in self.counted:
            value = value + self.rules.step * ((0.0 if done else 1.0) - self.rules.target)
        return min(max(value, self.rules.floor), self.rules.ceiling)


def settle_gate_day(rules: GateRules, last_night: GateTable, segments: Iterable[GateSegment]) -> GateNight:
    """``segments`` 是同一天的全部段（每段带"说了"的事实）；返回每一段的账和今晚的表（目标记当晚规矩里的那一档）。"""

    night = _Night(rules, last_night)
    accounts = tuple(night.account(segment) for segment in _ordered(segments))
    return GateNight(accounts, GateTable(target=rules.target, line=night.line(), words=night.words))


__all__ = ["ActiveSpan", "doing_now", "first_reach", "judge_open_segment", "settle_gate_day"]
