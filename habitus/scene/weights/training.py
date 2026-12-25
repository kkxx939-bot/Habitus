"""把握、一段的更新、整份历史按先后放 K 遍，和一条 lane 的权重表。

一段结束（y = 1 做了，0 没做），这一段有 M 个时刻：
1. 用这一段更新之前的权重，算每个时刻的把握 p_s，差 d_s = p_s − y；
2. 每样信息的改动量 g = 它在场的那些时刻的 d_s 之和 ÷ M；常数项的 g = 全部 d_s 之和 ÷ M；
3. 每样各自：累计量 G ← G + g²，权重 ← 权重 − α ÷ (1 + √G) × g（先加累计量，再用加过的算步子）；常数项只有它自己的一份累计量。
这一段里没在场的信息不动；不知道的段不更新。整份历史放 K 遍，权重和累计量接着上一遍；不加惩罚、不往 0 收。
一张表的"今天过了多少"边界用截止日（含）以前的事算一次，历史里每一天都用这一份来切（不是那一天当年那一代的），并存进表。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta

from habitus.scene.weights.config import WeightsConfig
from habitus.scene.weights.model import (
    Answer,
    DayProgressBounds,
    LaneHistory,
    Segment,
    Signal,
    WeightsError,
    WeightTable,
    WordEntry,
    confidence_of,
)
from habitus.scene.weights.moments import (
    Occurrence,
    WordPrior,
    cut_word_day,
    day_order,
    merge_events,
    usual_count,
)
from habitus.scene.weights.progress import day_progress_bounds

_TRAINED = (Answer.DONE, Answer.NOT_DONE)


@dataclass
class WordState:
    """一个词训练中的权重和累计量，全部从 0 起。"""

    bias: float = 0.0
    bias_sum: float = 0.0
    weights: dict[Signal, float] = field(default_factory=dict)
    sums: dict[Signal, float] = field(default_factory=dict)

    def confidence(self, present: Sequence[Signal]) -> float:
        return confidence_of(self.bias, self.weights, present)


def update_segment(state: WordState, segment: Segment, step: float) -> None:
    """一段做了 / 没做的段更新 ``state``（就地改）。"""

    if segment.answer not in _TRAINED:
        raise WeightsError("only segments answered done or not done update the weights")
    target = 1.0 if segment.answer is Answer.DONE else 0.0
    count = len(segment.moments)
    gaps = [state.confidence(moment.present) - target for moment in segment.moments]
    change: dict[Signal, float] = {}
    for moment, gap in zip(segment.moments, gaps, strict=True):
        for signal in moment.present:
            change[signal] = change.get(signal, 0.0) + gap
    for signal in segment.signals:
        grad = change[signal] / count
        state.sums[signal] = state.sums.get(signal, 0.0) + grad * grad
        state.weights[signal] = state.weights.get(signal, 0.0) - step / (1.0 + math.sqrt(state.sums[signal])) * grad
    grad = sum(gaps) / count
    state.bias_sum += grad * grad
    state.bias -= step / (1.0 + math.sqrt(state.bias_sum)) * grad


def train_word(segments: Sequence[Segment], *, step: float, passes: int) -> WordState:
    """一个词按时间先后的段放 ``passes`` 遍。"""

    state = WordState()
    used = [segment for segment in segments if segment.answer in _TRAINED]
    for _ in range(passes):
        for segment in used:
            update_segment(state, segment, step)
    return state


@dataclass
class _WordLog:
    """一个词到某一天为止的历史。"""

    done_days: list[date] = field(default_factory=list)
    counts: dict[date, int] = field(default_factory=dict)
    first_natural: date | None = None
    natural_count: int = 0

    def prior(self) -> WordPrior:
        last = self.done_days[-1] if self.done_days else None
        return WordPrior(tuple(self.done_days[-7:]), last, usual_count(list(self.counts.values())), self.first_natural)


def _record_day(logs: dict[str, _WordLog], day: date, ordered: Sequence[Occurrence]) -> None:
    """记下这一天：自己做过（自然的和被提醒的）、当天切了几次段（含下级做了）、自然发生。"""

    for item in ordered:
        if item.word is None:
            continue
        log = logs.setdefault(item.word, _WordLog())
        if not log.done_days or log.done_days[-1] != day:
            log.done_days.append(day)
        log.counts[day] = log.counts.get(day, 0) + 1
        if not item.reminded:
            log.natural_count += 1
            log.first_natural = log.first_natural or day
        for parent in item.parents:
            other = logs.setdefault(parent, _WordLog())
            other.counts[day] = other.counts.get(day, 0) + 1


def lane_segments(history: LaneHistory, config: WeightsConfig, *, through: date) -> Mapping[str, tuple[Segment, ...]]:
    """截止日（含）以前每个词全部的段，按时间先后。"""

    segments, _, _ = _walk(history, config, through=through)
    return {word: tuple(found) for word, found in segments.items()}


def _walk(
    history: LaneHistory, config: WeightsConfig, *, through: date
) -> tuple[dict[str, list[Segment]], dict[str, _WordLog], DayProgressBounds | None]:

    events = [event for event in history.events if event.day <= through]
    bounds = day_progress_bounds(events, through, config)
    by_day: dict[date, list[Occurrence]] = {}
    for item in merge_events(events, window_seconds=config.merge_window_seconds):
        by_day.setdefault(item.day, []).append(item)
    logs: dict[str, _WordLog] = {}
    segments: dict[str, list[Segment]] = {}
    for day in sorted(by_day):
        ordered = day_order(by_day[day])
        words = set(logs) | {item.word for item in ordered if item.word is not None}
        words |= {parent for item in ordered for parent in item.parents}
        start, end = ordered[0].started_at, max(item.last_seen for item in ordered)
        spans = [span for span in history.unseen if span.ended_at > start and span.started_at < end]
        for word in sorted(words):
            prior = logs[word].prior() if word in logs else WordPrior.of(None)
            calendar = history.calendars[day]
            cut = cut_word_day(
                word, ordered, prior, calendar, spans, config, closed=True, bounds=bounds, advance_progress=False
            )
            if history.excluded_segments:
                cut = tuple(
                    replace(seg, answer=Answer.UNKNOWN) if (day, word, seg.number) in history.excluded_segments else seg
                    for seg in cut
                )
            segments.setdefault(word, []).extend(cut)
        _record_day(logs, day, ordered)
    return segments, logs, bounds


def train_table(history: LaneHistory, config: WeightsConfig, *, through: date) -> WeightTable:
    """用截止日（含）以前的历史训练出这条 lane 的权重表，给截止日之后的日子用。"""

    segments, logs, bounds = _walk(history, config, through=through)
    words = {}
    for word, log in logs.items():
        own = segments.get(word, [])
        state = train_word(own, step=config.step, passes=config.passes)
        last = log.done_days[-1] if log.done_days else None
        words[word] = WordEntry(
            word=word,
            bias=state.bias,
            weights=state.weights,
            presence=_presence(own),
            natural_count=log.natural_count,
            usual_per_day=usual_count(list(log.counts.values())),
            last_day=last,
            recent_days=tuple(day for day in log.done_days if day > through - timedelta(days=7)),
            first_natural=log.first_natural,
        )
    return WeightTable(
        lane=history.lane,
        through=through,
        step=config.step,
        passes=config.passes,
        words=words,
        day_progress_bounds=bounds,
    )


def _presence(segments: Sequence[Segment]) -> dict[Signal, tuple[int, int]]:
    found: dict[Signal, tuple[int, int]] = {}
    for segment in segments:
        if segment.answer not in _TRAINED:
            continue
        done = int(segment.answer is Answer.DONE)
        for signal in segment.signals:
            seen, hits = found.get(signal, (0, 0))
            found[signal] = (seen + 1, hits + done)
    return found


__all__ = ["WordState", "lane_segments", "train_table", "train_word", "update_segment"]
