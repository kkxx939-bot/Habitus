"""极简门禁（v2，G7_Fixed70_SoftOff + P7a「负」独立冷却，默认 7 天）：两个纯函数，每件事的软偏移与冷却截止日只在晚上更新。

- ``judge_open_segment``：白天，一段还开着的段到此刻为止能不能说。用昨晚的表，按 1（自然次数）→ 2（该词生效门槛
  ``min(ceiling, round(line + offset_w, 10))``）→ 4（当日上限）→ 3（显式「负」冷却 ``day <= muted_until``）的次序查。
- ``doing_now``：白天，这个词此刻是不是他正在做的（自己或下级仍在进行或刚结束在窗口内），正在做的不挂。
- ``settle_gate_day``：晚上，拿当天每一段的事实（含"说了"、显式反馈与未挂段有效显式反馈）按 (词, 段号) 记账并逐词独立更新软偏移与冷却：
  - 绝不维护全局单向棘轮，绝不用未说段的 ``NOT_DONE`` 污染任何词；
  - 显式有效 P7a「负」反馈（无论段长、自然次数、是否挂段、是否后续自然完成）：无条件抬高软偏移 ``offset ← min(offset_cap, offset + offset_step)``，
    若 ``reject_cooldown_days > 0`` 额外写入 ``muted_until = max(existing, day + reject_cooldown_days)``；
  - 说了且行为 ``NOT_DONE``（非撞车、非「已做」、满足第 1 关 ``natural_count >= min_occurrences``）：抬高软偏移；
  - 说了且行为 ``DONE``（非撞车、非「已做」/「负」、未处冷却期、满足第 1 关且事前把握达基准线）：回调软偏移 ``offset ← max(0, offset - offset_step)``；
  - 未说段但自然完成且事前把握已达基准线（满足第 1 关、未处冷却期、当日无任何说错或显式「负」惩罚）：仅平滑回调昨晚遗留的 ``offset``，
    绝不抵消当日任何段（无论先后或未挂段）触发的惩罚，同时杜绝历史偏移永久锁死；
  - 冷却期内自然完成绝不缩短或清除 ``muted_until``，也不削减 ``offset``；冷却期满当晚自动清除过期的 ``muted_until``。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from habitus.scene.weights.gate_model import (
    Bucket,
    DaytimeVerdict,
    GateMoment,
    GateNight,
    GateRules,
    GateSegment,
    GateTable,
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
    """按先后第一个把握不低于门槛的时刻；没有是 ``None``。"""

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


def _step_up(offset: float, rules: GateRules) -> float:
    raw = min(rules.offset_cap, offset + rules.offset_step)
    return min(rules.offset_cap, round(raw, 10))


def _step_down(offset: float, rules: GateRules) -> float:
    return round(max(0.0, offset - rules.offset_step), 10)


def _apply_reject(current: WordGate, rules: GateRules, day: date) -> WordGate:
    new_offset = _step_up(current.offset, rules)
    new_muted = current.muted_until
    if rules.reject_cooldown_days > 0:
        until = day + timedelta(days=rules.reject_cooldown_days)
        if new_muted is None or until > new_muted:
            new_muted = until
    return WordGate(offset=new_offset, muted_until=new_muted)


def _pre_action_hit_base(segment: GateSegment, base_line: float) -> bool:
    base_hit = first_reach(segment.moments, base_line)
    return base_hit is not None and base_hit[0].astimezone(UTC) < segment.ended_at.astimezone(UTC)


def judge_open_segment(
    rules: GateRules,
    last_night: GateTable,
    word: str,
    natural_count: int,
    moments: Sequence[GateMoment],
    taken_today: int,
    *,
    day: date | None = None,
) -> DaytimeVerdict:
    """``moments`` 是这一段到此刻为止的时刻；``taken_today`` 是这件事今天已经占了几次，由调用方数。
    ``day`` 是当前判定的本地日子（用于检查 ``muted_until`` 冷却期；省略时回退取到线时刻的本地日子）。
    一开段就结束的段调用方不送进来。"""

    if natural_count < rules.min_occurrences:
        return DaytimeVerdict(Verdict.TOO_FEW, None, None)
    threshold = last_night.threshold_of(word, ceiling=rules.ceiling)
    reached = first_reach(moments, threshold)
    if reached is None:
        return DaytimeVerdict(Verdict.BELOW_LINE, None, None)
    check_day = reached[0].date() if day is None else day
    if _at_limit(rules, taken_today):
        verdict = Verdict.DAILY_LIMIT
    elif last_night.gate_of(word).is_muted(check_day):
        verdict = Verdict.SILENT
    else:
        verdict = Verdict.SAY
    return DaytimeVerdict(verdict, reached[0], reached[1])


def _ordered(segments: Iterable[GateSegment], *, day: date | None = None) -> list[GateSegment]:
    ordered = sorted(segments, key=lambda item: (item.word, item.number))
    if len({(item.word, item.number) for item in ordered}) != len(ordered):
        raise WeightsError("a day holds each (word, segment number) once")
    days = {item.day for item in ordered}
    if len(days) > 1:
        raise WeightsError("a night settles the segments of one day")
    if day is not None and days and next(iter(days)) != day:
        raise WeightsError("all segments must belong to the settled day")
    return ordered


def _said(
    rules: GateRules,
    current: WordGate,
    *,
    day: date,
    answer: Answer,
    after_start: bool,
    was_muted: bool = False,
    eligible_for_offset: bool = True,
    pre_action_base_hit: bool = True,
    feedback: Sequence[SaidFeedback] = (),
    ended_at: datetime | None = None,
) -> tuple[Result, bool, bool, WordGate, bool]:
    """说了的段（P7a 解耦）：结果、是否有效计分、是否显式撞车、走过以后的词状态、是否触发了当晚惩罚。

    优先级：显式撞车（做了且取走不早于开始）→ 有效显式反馈「负」（无论后来做没做、自然次数多少一律说错，抬高软偏移并设独立冷却期）
    /「已做」（不算、不撞车、不动状态）→ 行为答案口径（满足第 1 关才更新行为偏移：说对且事前把握达基准线且入今日前未处冷却期时回调；
    说错抬高软偏移）。"""

    if answer is Answer.DONE and after_start:
        return Result.UNCOUNTED, False, True, current, False
    effective = resolve_feedback(feedback, behavior_done=answer, ended_at=ended_at)
    if effective is not None and effective.polarity == "负":
        return Result.WRONG, True, False, _apply_reject(current, rules, day), True
    if effective is not None and effective.polarity == "已做":
        return Result.UNCOUNTED, False, False, current, False
    if answer is Answer.UNKNOWN:
        return Result.UNCOUNTED, False, False, current, False
    if answer is Answer.DONE:
        if not eligible_for_offset or not pre_action_base_hit or was_muted:
            return Result.RIGHT, True, False, current, False
        return (
            Result.RIGHT,
            True,
            False,
            WordGate(offset=_step_down(current.offset, rules), muted_until=current.muted_until),
            False,
        )
    if not eligible_for_offset:
        return Result.WRONG, True, False, current, False
    return (
        Result.WRONG,
        True,
        False,
        WordGate(offset=_step_up(current.offset, rules), muted_until=current.muted_until),
        True,
    )


class _Night:
    """一晚的账本：每件事独立的软偏移与冷却截止日、今天已占次数。"""

    def __init__(self, rules: GateRules, last_night: GateTable) -> None:
        self.rules = rules
        self.last_night = last_night
        self.words: dict[str, WordGate] = {
            word: WordGate(offset=min(state.offset, rules.offset_cap), muted_until=state.muted_until)
            for word, state in last_night.words.items()
        }
        self.recoverable: dict[str, float] = {
            word: state.offset for word, state in self.words.items() if state.offset > 0.0
        }
        self.penalized_today: set[str] = set()
        self.deferred_rejects: list[tuple[str, date]] = []
        self.taken: dict[str, int] = {}

    def account(self, segment: GateSegment) -> SegmentAccount:
        threshold = self.last_night.threshold_of(segment.word, ceiling=self.rules.ceiling)
        reached = first_reach(segment.moments, threshold)
        before = (
            None
            if reached is None
            else (segment.answer is Answer.DONE and reached[0].astimezone(UTC) < segment.ended_at.astimezone(UTC))
        )
        if segment.opened_at.astimezone(UTC) >= segment.ended_at.astimezone(UTC):
            bucket, counted, result, after_start = Bucket.NEVER_OPEN, False, None, False
            if segment.said and not (segment.answer is Answer.DONE and segment.said_after_start):
                eff = resolve_feedback(segment.feedback, behavior_done=segment.answer, ended_at=segment.ended_at)
                if eff is not None and eff.polarity == "负":
                    self.deferred_rejects.append((segment.word, segment.day))
        elif segment.said:
            bucket, counted, result, after_start = self._said(segment)
        else:
            bucket, counted, result = self._unsaid(segment, reached)
            after_start = False
        at, confidence = (None, None) if reached is None else reached
        return SegmentAccount(
            segment.word, segment.number, segment.said, bucket, counted, result, before, at, confidence, after_start
        )

    def _said(self, segment: GateSegment) -> tuple[Bucket, bool, Result, bool]:
        word = segment.word
        self.taken[word] = self.taken.get(word, 0) + 1
        current = self.words.get(word, WordGate())
        eligible = segment.natural_count >= self.rules.min_occurrences
        pre_hit = segment.answer is Answer.DONE and _pre_action_hit_base(segment, self.last_night.line)
        result, counted, after_start, updated, penalized = _said(
            self.rules,
            current,
            day=segment.day,
            answer=segment.answer,
            after_start=segment.said_after_start,
            was_muted=self.last_night.gate_of(word).is_muted(segment.day),
            eligible_for_offset=eligible,
            pre_action_base_hit=pre_hit,
            feedback=segment.feedback,
            ended_at=segment.ended_at,
        )
        self.words[word] = updated
        if penalized:
            self.penalized_today.add(word)
        elif updated.offset < current.offset:
            self.recoverable[word] = _step_down(self.recoverable.get(word, 0.0), self.rules)
        return Bucket.SAID, counted, result, after_start

    def _unsaid(self, segment: GateSegment, reached: GateMoment | None) -> tuple[Bucket, bool, Result | None]:
        word = segment.word
        current = self.words.get(word, WordGate())
        # 未说段仅回调昨晚遗留的软偏移，绝不抵消当晚已发生的说错 / 显式「负」惩罚
        if (
            word not in self.penalized_today
            and self.recoverable.get(word, 0.0) > 0.0
            and segment.natural_count >= self.rules.min_occurrences
            and segment.answer is Answer.DONE
            and not current.is_muted(segment.day)
            and current.offset > 0.0
            and _pre_action_hit_base(segment, self.last_night.line)
        ):
            self.words[word] = WordGate(offset=_step_down(current.offset, self.rules), muted_until=current.muted_until)
            self.recoverable[word] = _step_down(self.recoverable[word], self.rules)
        if segment.natural_count < self.rules.min_occurrences:
            return Bucket.TOO_FEW, False, None
        if reached is None:
            return Bucket.BELOW_LINE, False, None
        if _at_limit(self.rules, self.taken.get(word, 0)):
            return Bucket.DAILY_LIMIT, False, None
        if self.last_night.gate_of(word).is_muted(segment.day):
            return Bucket.SILENT, False, Result.UNCOUNTED
        return Bucket.NOT_TAKEN, False, Result.UNCOUNTED

    def prescan_penalties(
        self,
        segments: Sequence[GateSegment],
        unplaced_feedback: Sequence[tuple[str, Sequence[SaidFeedback]]] = (),
    ) -> None:
        """整晚记账前先扫描当日所有有效惩罚（挂段、0 宽直接调用或未挂段的说错/显式「负」），确保未说自然 DONE 绝不抵消同日惩罚。"""

        for segment in segments:
            if not segment.said or (segment.answer is Answer.DONE and segment.said_after_start):
                continue
            effective = resolve_feedback(segment.feedback, behavior_done=segment.answer, ended_at=segment.ended_at)
            if effective is not None and effective.polarity == "负":
                self.penalized_today.add(segment.word)
            elif effective is not None and effective.polarity == "已做":
                continue
            elif (
                segment.opened_at.astimezone(UTC) < segment.ended_at.astimezone(UTC)
                and segment.answer is Answer.NOT_DONE
                and segment.natural_count >= self.rules.min_occurrences
            ):
                self.penalized_today.add(segment.word)
        for word, responses in unplaced_feedback:
            if not word:
                raise WeightsError("word must be non-empty text")
            effective = resolve_feedback(responses, behavior_done=Answer.UNKNOWN, ended_at=None)
            if effective is not None and effective.polarity == "负":
                self.penalized_today.add(word)

    def apply_unplaced_feedback(
        self, unplaced_feedback: Sequence[tuple[str, Sequence[SaidFeedback]]], settle_day: date | None
    ) -> None:
        """在常规段记账之后落地未挂段（及直接调用的 0 宽段）有效显式「负」反馈，避免提前改状态引发同日顺序不对称。"""

        for word, reject_day in self.deferred_rejects:
            self.words[word] = _apply_reject(self.words.get(word, WordGate()), self.rules, reject_day)
        if not unplaced_feedback:
            return
        if settle_day is None:
            raise WeightsError("day must be provided when settling unplaced feedback")
        for word, responses in unplaced_feedback:
            if not word:
                raise WeightsError("word must be non-empty text")
            effective = resolve_feedback(responses, behavior_done=Answer.UNKNOWN, ended_at=None)
            if effective is not None and effective.polarity == "负":
                self.words[word] = _apply_reject(self.words.get(word, WordGate()), self.rules, settle_day)

    def finalized_words(self, settle_day: date | None) -> dict[str, WordGate]:
        """按当前 ``offset_cap`` 夹紧、清掉截至 ``settle_day`` 已到期的冷却截止日，并略去已恢复默认的词。"""

        cleaned: dict[str, WordGate] = {}
        for word, state in sorted(self.words.items()):
            offset = min(state.offset, self.rules.offset_cap)
            muted = state.muted_until
            if settle_day is not None and muted is not None and muted <= settle_day:
                muted = None
            if offset > 0.0 or muted is not None:
                cleaned[word] = WordGate(offset=offset, muted_until=muted)
        return cleaned


def settle_gate_day(
    rules: GateRules,
    last_night: GateTable,
    segments: Iterable[GateSegment],
    *,
    day: date | None = None,
    unplaced_feedback: Sequence[tuple[str, Sequence[SaidFeedback]]] = (),
) -> GateNight:
    """``segments`` 是同一天的全部段（每段带"说了"的事实）；返回每一段的账和今晚的表（目标与校准基准线取当晚规矩）。"""

    ordered = _ordered(segments, day=day)
    settle_day = day if day is not None else (ordered[0].day if ordered else None)
    night = _Night(rules, last_night)
    # 先预扫全天惩罚（含挂段与未挂段），再逐段记账，最后落地未挂段显式「负」：确保同日未说不抵消惩罚且同日「说对+负」顺序对称
    night.prescan_penalties(ordered, unplaced_feedback)
    accounts = tuple(night.account(segment) for segment in ordered)
    night.apply_unplaced_feedback(unplaced_feedback, settle_day)
    return GateNight(
        accounts,
        GateTable(target=rules.target, line=rules.base_threshold, words=night.finalized_words(settle_day)),
    )


__all__ = ["ActiveSpan", "doing_now", "first_reach", "judge_open_segment", "settle_gate_day"]
