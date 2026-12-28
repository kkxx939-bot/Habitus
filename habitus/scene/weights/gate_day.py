"""一天的提醒表（v2，纯函数）：某一天完整的事 + 那一天用的权重表 + 上一晚的表 → 当天每一段的账和今晚的表；报告里的数。

- 切段用 ``cut_day``，转成门禁的事实只经 ``gate_facts``，算账只经 ``settle_gate_day``；到门槛的时刻和把握由账带出来，不另找。
- 记录：这一天白天判用的基准线（= 上一晚的 ``line``）、接的是哪一天的那份表、用的权重表的截止日、表里有的词每一段的账、
  当晚算出的表（基准线与每件事的独立软偏移及冷却截止日）。
- "说了"对不上：挂不到段上的（``unplaced``，见 ``gate_facts``）；挂上了、但按规矩重算这一段不会"说"的（``mismatched``）；
  挂上了、但落进来的那条的到线时刻和晚上这一段按上一晚该词生效门槛算出的不一样（含晚上没到门槛）的（``shifted``）。
- 说了、做了、但取走时他已经开始做了的段数（``after_start``，裁定 129）从记录里数。
- loss：到了该词当天生效门槛、答案是做了或没做的段，做了 −ln p、没做 −ln(1−p)，p 是到门槛那一刻的把握、先夹在
  [0.0001, 0.9999]；不知道的没有 loss，一开段就结束的段不算。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from habitus.scene.weights.config import WeightsConfig
from habitus.scene.weights.gate import judge_open_segment, settle_gate_day
from habitus.scene.weights.gate_facts import gate_facts_of_day
from habitus.scene.weights.gate_model import (
    Bucket,
    GateRules,
    GateSegment,
    GateTable,
    Result,
    SaidFeedback,
    SaidMoment,
    SegmentAccount,
    Verdict,
)
from habitus.scene.weights.model import Answer, DayCalendar, Event, Unseen, WeightsError, WeightTable, require_aware
from habitus.scene.weights.moments import cut_day

_FLOOR, _CEILING = 0.0001, 0.9999
_HEX_CHARS = frozenset("0123456789abcdef")
#: 空"说了"/终结显式反馈（``[]``）的规范 SHA-256 指纹（零外部库依赖常量）。
EMPTY_SAID_DIGEST = "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"

#: 报告里各归类、各结果的键（只有固定的字，进报告与 span）。
BUCKET_CODES = {
    Bucket.NEVER_OPEN: "never_open",
    Bucket.SAID: "said",
    Bucket.TOO_FEW: "too_few",
    Bucket.BELOW_LINE: "below_line",
    Bucket.DAILY_LIMIT: "daily_limit",
    Bucket.NOT_TAKEN: "not_taken",
    Bucket.SILENT: "silent",
}
RESULT_CODES = {
    Result.RIGHT: "right",
    Result.WRONG: "wrong",
    Result.UNCOUNTED: "uncounted",
}


@dataclass(frozen=True)
class GateEntry:
    """记录里的一段：开段、结束、答案、白天有没有说，和它的账（归类、是否有效计分、结果、到门槛的那一刻与把握、到门槛在不在他做之前）。"""

    word: str
    number: int
    opened_at: datetime
    ended_at: datetime
    answer: Answer
    said: bool
    bucket: Bucket
    counted: bool
    result: Result | None
    reached_at: datetime | None
    confidence: float | None
    before: bool | None
    said_after_start: bool = False

    def __post_init__(self) -> None:
        if not self.word:
            raise WeightsError("word must be non-empty text")
        if self.number < 1:
            raise WeightsError("segment number must be a positive integer")
        require_aware("opened_at", self.opened_at)
        require_aware("ended_at", self.ended_at)
        if self.reached_at is not None:
            require_aware("reached_at", self.reached_at)
        if self.confidence is not None:
            conf = float(self.confidence)
            if not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
                raise WeightsError("confidence must be a finite number in [0, 1]")
            object.__setattr__(self, "confidence", 0.0 if conf == 0.0 else conf)
        if self.said_after_start and (not self.said or self.answer is not Answer.DONE):
            raise WeightsError("said_after_start requires said=True and answer=DONE")


@dataclass(frozen=True)
class GateDay:
    """一条 lane 一天的提醒表记录。``line`` 是这一天白天判用的基准线；``previous`` 是接的那份表的日子（起步表是 ``None``）；
    ``table`` 是当晚算出的表（明天白天用）。段按 (词, 段号) 排、不重。"""

    lane: str
    day: date
    table_through: date
    previous: date | None
    line: float
    segments: tuple[GateEntry, ...]
    table: GateTable
    said_digest: str = EMPTY_SAID_DIGEST

    def __post_init__(self) -> None:
        object.__setattr__(self, "segments", tuple(self.segments))
        if not self.lane:
            raise WeightsError("lane must be non-empty text")
        if not math.isfinite(self.line) or not 0.0 < float(self.line) < 1.0:
            raise WeightsError("line must be a finite number in (0, 1)")
        if self.table_through >= self.day:
            raise WeightsError("a day is settled with a table that ends before it")
        if self.previous is not None and self.previous >= self.day:
            raise WeightsError("previous gate day must precede the settled day")
        if len(self.said_digest) != 64 or any(ch not in _HEX_CHARS for ch in self.said_digest):
            raise WeightsError("said_digest must be a 64-character lowercase hex digest")
        keys = [(item.word, item.number) for item in self.segments]
        if any(later <= earlier for earlier, later in zip(keys, keys[1:], strict=False)):
            raise WeightsError("a record holds each (word, segment number) once, in order")


@dataclass(frozen=True)
class SettledDay:
    """一天算出来的：记录本身，和不进记录的四个数（表里没有的词的段数、"说了"挂不上的、挂上了但重算不会说的、挂上了但
    到线时刻和晚上算出的不一样的）。"""

    record: GateDay
    unlisted: int
    unplaced: int
    mismatched: int
    shifted: int


def _entry(segment: GateSegment, account: SegmentAccount) -> GateEntry:
    return GateEntry(
        word=segment.word,
        number=segment.number,
        opened_at=segment.opened_at,
        ended_at=segment.ended_at,
        answer=segment.answer,
        said=segment.said,
        bucket=account.bucket,
        counted=account.counted,
        result=account.result,
        reached_at=account.reached_at,
        confidence=account.confidence,
        before=account.before,
        said_after_start=account.said_after_start,
    )


def _mismatched(rules: GateRules, last_night: GateTable, segments: Sequence[GateSegment]) -> int:
    """说了的段里，按规矩重算这一段不会"说"的条数；这件事今天已经占了几次 = 按段号排在前面、说了的段数。"""

    taken: dict[str, int] = {}
    found = 0
    for segment in sorted(segments, key=lambda item: (item.word, item.number)):
        if not segment.said:
            continue
        before = taken.get(segment.word, 0)
        verdict = judge_open_segment(
            rules, last_night, segment.word, segment.natural_count, segment.moments, before, day=segment.day
        ).verdict
        found += int(verdict is not Verdict.SAY)
        taken[segment.word] = before + 1
    return found


def settle_day(
    table: WeightTable,
    events: Sequence[Event],
    calendar: DayCalendar,
    unseen: Sequence[Unseen],
    config: WeightsConfig,
    rules: GateRules,
    last_night: GateTable,
    previous: date | None,
    said: Mapping[str, Sequence[SaidMoment]],
    *,
    feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]] | None = None,
    said_digest: str = EMPTY_SAID_DIGEST,
) -> SettledDay:
    """``events`` 是这条 lane 前一天、这一天、后一天的事；``table`` 是这一天用的权重表（截止日早于这一天）；
    ``last_night`` 是上一晚的表，``previous`` 是它的日子（起步表是 ``None``）；``said`` 是这一天每件事"说了"的
    （到线时刻, 被取走的时刻）；``feedback`` 可选，与 ``said`` 对齐的显式用户反馈。"""

    cut = cut_day(table, events, calendar, unseen, config)
    facts = gate_facts_of_day(table, cut, said, feedback=feedback)
    night = settle_gate_day(
        rules, last_night, facts.segments, day=calendar.day, unplaced_feedback=facts.unplaced_feedback
    )
    record = GateDay(
        lane=table.lane,
        day=calendar.day,
        table_through=table.through,
        previous=previous,
        line=last_night.line,
        segments=tuple(
            _entry(segment, account) for segment, account in zip(facts.segments, night.accounts, strict=True)
        ),
        table=night.table,
        said_digest=said_digest,
    )
    mismatched = _mismatched(rules, last_night, facts.segments)
    shifted = sum(
        1
        for item in record.segments
        if item.said and not _same_instant(facts.reached.get((item.word, item.number)), item.reached_at)
    )
    return SettledDay(record, unlisted=facts.unlisted, unplaced=facts.unplaced, mismatched=mismatched, shifted=shifted)


def _same_instant(left: datetime | None, right: datetime | None) -> bool:
    if left is None or right is None:
        return left is right
    return left.astimezone(UTC) == right.astimezone(UTC)


def _loss(item: GateEntry) -> float | None:
    if item.confidence is None or item.opened_at.astimezone(UTC) >= item.ended_at.astimezone(UTC):
        return None
    p = min(max(item.confidence, _FLOOR), _CEILING)
    if item.answer is Answer.DONE:
        return -math.log(p)
    if item.answer is Answer.NOT_DONE:
        return -math.log(1.0 - p)
    return None


def _after_start(item: GateEntry) -> bool:
    """显式撞车标记（P7a）：只读 ``said_after_start``，不再把「已做」等 ``DONE + UNCOUNTED`` 误算撞车。"""

    return item.said_after_start


def tally(days: Sequence[SettledDay]) -> dict[str, Any]:
    """几天的数加在一起：各归类、各结果的段数，表里没有的段数，"说了"一组（对不上的三个数、取走时他已经开始做了的段数），
    有 loss 的段数与 loss 之和；``line``、``target`` 是日子最晚那一晚算完的（一天都没有是 ``None``）。"""

    segments = dict.fromkeys(BUCKET_CODES.values(), 0)
    results = dict.fromkeys(RESULT_CODES.values(), 0)
    unlisted = unplaced = mismatched = shifted = after_start = loss_segments = 0
    loss_sum = 0.0
    for day in days:
        unlisted += day.unlisted
        unplaced += day.unplaced
        mismatched += day.mismatched
        shifted += day.shifted
        for item in day.record.segments:
            after_start += int(_after_start(item))
            segments[BUCKET_CODES[item.bucket]] += 1
            if item.result is not None:
                results[RESULT_CODES[item.result]] += 1
            loss = _loss(item)
            if loss is not None:
                loss_segments += 1
                loss_sum += loss
    last = max(days, key=lambda day: day.record.day).record.table if days else None
    return {
        "segments": segments,
        "results": results,
        "unlisted_segments": unlisted,
        "said": {"unplaced": unplaced, "mismatched": mismatched, "after_start": after_start, "shifted": shifted},
        "line": None if last is None else last.line,
        "target": None if last is None else last.target,
        "loss_segments": loss_segments,
        "loss_sum": loss_sum,
    }


__all__ = [
    "BUCKET_CODES",
    "EMPTY_SAID_DIGEST",
    "RESULT_CODES",
    "GateDay",
    "GateEntry",
    "SettledDay",
    "settle_day",
    "tally",
]
