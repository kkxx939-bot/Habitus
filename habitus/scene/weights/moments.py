"""一个词的一天切成段和时刻，每个时刻在场哪些信息。换代训练、切某一天、白天读都走这里的 ``cut_word_day``。

- 同一个词相邻两条开始相差不超过窗口就并成一次（``temporal.merge_starts``，一条接一条往下连，跨午夜照并、归到开始那天）；
  并完的最后所见取几条里最晚的，算不算被提醒看第一条，上级取几条的并集。
- 给一个词切段时，它自己、它的下级、没选上词的事用并好的一次；别的词按没并的每一条算（日子、算不算下级都跟它所在那一次）。
- 严格因果切段（``NoLeak_B``，不偷看未来非目标事件的开始时刻）：
  - 目标词自己或它的下级按开始时刻结束本段，新段开在它的最后所见；若晚于下一条目标/下级的开始，则收口到下一条的开始
    （0 宽段，守住段起点单调不倒流）。
  - 非目标事件在真实完成（最后所见）落入本段 ``[段起, 段止)``（最后一段闭区间 ``[段起, 段止]``，``closed=False`` 为
    ``[段起, +∞)``）时推进时刻，按 ``(最后所见, 开始时刻, 词)`` 升序严格单调处理。只有开始时刻不早于本段起点的非目标有词
    事件才注入"今天做过"（早于本段起点的跨段陈旧交叠完成事件绝不注入"今天做过"，避免污染跨段权重）。
- 一天开始那一刻（当天第一件事的开始）开第 1 段，在场的是一天开始就有的那几样（昨天/前2–7天/离上次分档/周几/日型；
  已移除高维噪声特征"几号"与旧"今天过了"特征）；不是这个词的事做完，"今天做过它"在这一段第一次出现；这个词自然做完，这一段
  做了；被提醒才做的，开关 ``learn_reminded`` 开着是做了、关着是不知道（段上的事实 ``reminded`` 都为真，裁定 130）；下级
  做了，这一段不知道；几种都在做完那一刻开下一段，新段只有"自己今天做过"那一样。当天结束是全部的事最后所见里最晚的那一刻，
  最后一段到这时还没做就是没做（扣掉看不到的时段以后一点在场的时间都不剩是不知道）。
- 一个词第一次自然发生的那天之前不切段；那一天到第一次自然做完为止的段也不要（被提醒才做的不算；留下的段号、"今天已经
  做了几次"不重排）。
- 没选上词的事不切段、不当"今天做过"信息，算进一天开始、当天结束；开启推理拨钟时也参与推进生存桶。
- 日夜同构生存桶拨钟（``survival_buckets``）：训练端（``advance_progress=False``）绝不补记纯时钟时刻；日间推理与夜间结算
  （``advance_progress=True``）在重复旧词、没选上词的事或跨段陈旧事件完成并跨入更晚的生存时段桶时，于完成时刻补记一条
  ``new=()``、``present`` 不变的纯时钟时刻，使全段尾生存曲线在日间与夜间逐刻同构生效。
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from habitus.conditions import WEEKDAY_NAMES
from habitus.scene.weights.config import WeightsConfig
from habitus.scene.weights.model import (
    Answer,
    DayCalendar,
    Event,
    Moment,
    Segment,
    Signal,
    Unseen,
    WeightsError,
    WeightTable,
    WordEntry,
)
from habitus.scene.weights.progress import hour_bucket
from habitus.temporal import merge_starts

TODAY_DID = "今天做过"
SELF_YESTERDAY = "自己昨天做过"
SELF_DAYS_2_TO_7 = "自己前2–7天做过"
SELF_SINCE = "自己离上次"
WEEKDAY = "周几"
DAY_TYPE = "日型"
SELF_TODAY = "自己今天做过"
BELOW_USUAL = "还没到平时"
REACHED_USUAL = "已经到了平时"


@dataclass(frozen=True)
class Occurrence:
    """并完的一次。``word`` 是 ``None`` 的是没选上词的事，每条自己一次。

    ``members``：并进这一次的每一条，各自的开始、最后所见、被提醒，日子和上级取这一次的（它们自己的 ``members`` 是空的）。
    没选上词的事不当信息，不带。
    """

    word: str | None
    day: date
    started_at: datetime
    last_seen: datetime
    reminded: bool
    parents: tuple[str, ...]
    members: tuple[Occurrence, ...] = ()


@dataclass(frozen=True)
class WordPrior:
    """切某一天之前这个词的历史：自己做过的日子（至少含最近 7 天里的和最近一次）、最近一次、平时一天几次、第一次自然发生。"""

    done_days: tuple[date, ...]
    last_day: date | None
    usual_per_day: float
    first_natural: date | None

    @classmethod
    def of(cls, entry: WordEntry | None) -> WordPrior:
        """从权重表里的一项取；表里没有这个词就是没有历史。"""

        if entry is None:
            return cls((), None, 1.0, None)
        days = entry.recent_days if entry.last_day is None else (*entry.recent_days, entry.last_day)
        return cls(days, entry.last_day, entry.usual_per_day, entry.first_natural)


def merge_events(events: Sequence[Event], *, window_seconds: int) -> tuple[Occurrence, ...]:
    """同一个词按开始时刻排，相邻两条开始相差不超过窗口就并进同一次。"""

    groups: dict[str | None, list[Event]] = {}
    for event in events:
        groups.setdefault(event.word, []).append(event)
    found: list[Occurrence] = []
    for word, items in groups.items():
        items.sort(key=lambda item: (_utc(item.started_at), _utc(item.last_seen)))
        if word is None:
            found.extend(Occurrence(None, e.day, e.started_at, e.last_seen, False, ()) for e in items)
            continue
        for group in merge_starts([item.started_at for item in items], window_seconds=window_seconds):
            members = [items[index] for index in group]
            parents: list[str] = []
            for member in members:
                parents.extend(parent for parent in member.parents if parent not in parents)
            first = members[0]
            last_seen = max((member.last_seen for member in members), key=_utc)
            raw = tuple(
                Occurrence(word, first.day, member.started_at, member.last_seen, member.reminded, tuple(parents))
                for member in members
            )
            found.append(Occurrence(word, first.day, first.started_at, last_seen, first.reminded, tuple(parents), raw))
    return tuple(found)


def day_order(occurrences: Sequence[Occurrence]) -> tuple[Occurrence, ...]:
    """当天的事按真实开始时刻排（同一刻再按真实最后所见、词）。"""

    return tuple(sorted(occurrences, key=lambda item: (_utc(item.started_at), _utc(item.last_seen), item.word or "")))


def day_occurrences(lane: str, events: Sequence[Event], day: date, config: WeightsConfig) -> tuple[Occurrence, ...]:
    """一条 lane 的事并好以后，开始在 ``day`` 的那些次按当天的顺序排。可以带前一天的事（跨午夜并成一次要用）。"""

    if any(event.lane != lane for event in events):
        raise WeightsError("events must all belong to the table's lane")
    merged = merge_events(events, window_seconds=config.merge_window_seconds)
    return day_order([item for item in merged if item.day == day])


def word_day(word: str, ordered: Sequence[Occurrence]) -> tuple[Occurrence, ...]:
    """给 ``word`` 切段用的那一串：它自己、它的下级、没选上词的用并好的一次，别的词用没并的每一条，再按当天的顺序排。"""

    own = [item for item in ordered if item.word is None or item.word == word or word in item.parents]
    others = [member for item in ordered if item.word != word and word not in item.parents for member in item.members]
    return day_order(own + others)


def finish_moments(ordered: Sequence[Occurrence]) -> tuple[datetime, ...]:
    """保留兼容的旧辅助函数（生产切段 ``NoLeak_B`` 已改用真实 ``last_seen``，不再回退到 ``started_at``）。"""

    found = []
    for index, item in enumerate(ordered):
        overlapped = index + 1 < len(ordered) and _utc(item.last_seen) > _utc(ordered[index + 1].started_at)
        found.append(item.started_at if overlapped else item.last_seen)
    return tuple(found)


def usual_count(counts: Sequence[int]) -> float:
    """平时一天几次：做过的日子里一天几次的中位数；还没有这样的日子时是 1。"""

    done = [count for count in counts if count > 0]
    return float(statistics.median(done)) if done else 1.0


def opening_signals(prior: WordPrior, calendar: DayCalendar, config: WeightsConfig) -> list[Signal]:
    """一天开始就有的那几样：自己昨天、前 2–7 天做过，离上次隔多久，周几、日型（不含高维稀疏特征「几号」）。"""

    today = calendar.day
    if prior.last_day is not None and prior.last_day >= today:
        raise WeightsError("the history must end before the day being cut")
    done = set(prior.done_days)
    found: list[Signal] = []
    if today - timedelta(days=1) in done:
        found.append((SELF_YESTERDAY,))
    if any(today - timedelta(days=back) in done for back in range(2, 8)):
        found.append((SELF_DAYS_2_TO_7,))
    since = None if prior.last_day is None else (today - prior.last_day).days
    found.append((SELF_SINCE, config.band_of(since)))
    found.append((WEEKDAY, WEEKDAY_NAMES[today.weekday()]))
    if calendar.day_type is not None:
        found.append((DAY_TYPE, calendar.day_type))
    return found


class _DayCutter:
    """一个词一天的段，边看边记。"""

    def __init__(self, word: str, day: date, usual: float, survival_buckets: int) -> None:
        self.word, self.day, self.usual, self.survival_buckets = word, day, usual, survival_buckets
        self.done: list[Segment] = []
        self.count = 0
        self.started_at: datetime | None = None
        self.moments: list[Moment] = []
        self.current_bucket = -1

    def open(self, at: datetime, source: datetime, opening: list[Signal] | None) -> None:
        self.started_at, self.moments, self.current_bucket = at, [], -1
        if opening is None:
            opening = [(SELF_TODAY, BELOW_USUAL if self.count < self.usual else REACHED_USUAL)]
        self.see(at, opening, source)

    def see(self, at: datetime, signals: list[Signal], source: datetime) -> None:
        """记一个时刻，并记录最后时刻所在生存桶（跟踪当前桶而非历史高水位，避免夏令时回拨或跨时区偏移下降后漏拨钟）。"""

        present = self.moments[-1].present if self.moments else ()
        if self.survival_buckets > 0:
            self.current_bucket = hour_bucket(at, self.day, self.survival_buckets)
        new = tuple(signal for signal in dict.fromkeys(signals) if signal not in present)
        self.moments.append(Moment(at=at, new=new, present=present + new, source_started_at=source))

    def seen(self, signal: Signal) -> bool:
        return bool(self.moments) and signal in self.moments[-1].present

    def advance_clock(self, at: datetime, source: datetime) -> None:
        """无新事件信号时的推理拨钟：相对最后一个时刻跨入严格更晚的生存时段桶才补记一条纯时钟时刻（``new=()``）。"""

        if self.survival_buckets <= 0:
            return
        bucket = hour_bucket(at, self.day, self.survival_buckets)
        if bucket > self.current_bucket:
            self.see(at, [], source)

    def close(self, at: datetime | None, answer: Answer | None, reminded: bool = False) -> None:
        assert self.started_at is not None
        number = len(self.done) + 1
        self.done.append(
            Segment(self.word, self.day, number, self.started_at, at, answer, tuple(self.moments), self.count, reminded)
        )


@dataclass(frozen=True)
class _SegmentSpan:
    started_at: datetime
    source_started_at: datetime
    ended_at: datetime | None
    is_final: bool
    closer: Occurrence | None


_SegmentEvent = tuple[datetime, int, datetime, str, Occurrence]


def ends_segment(word: str, item: Occurrence) -> bool:
    """``item`` 结束 ``word`` 的一段：它自己做的，或它的下级做的。"""

    return item.word == word or word in item.parents


def _utc(moment: datetime) -> datetime:
    return moment.astimezone(UTC)


def _segment_spans(
    targets: Sequence[Occurrence], day_start: datetime, day_end: datetime, *, closed: bool
) -> list[_SegmentSpan]:
    """按目标/下级事件切出单调不倒流的各段起止边界；两目标交叠时下一段收口为 0 宽段。"""

    spans: list[_SegmentSpan] = []
    cur_start, cur_source = day_start, day_start
    count = len(targets)
    for index, target in enumerate(targets):
        spans.append(_SegmentSpan(cur_start, cur_source, target.started_at, False, target))
        if index + 1 < count:
            next_start = targets[index + 1].started_at
            raw_next = target.last_seen if _utc(target.last_seen) <= _utc(next_start) else next_start
        else:
            raw_next = target.last_seen
        cur_start = raw_next if _utc(raw_next) >= _utc(cur_start) else cur_start
        cur_source = target.started_at
    spans.append(_SegmentSpan(cur_start, cur_source, day_end if closed else None, True, None))
    return spans


def _in_segment(finish_utc: datetime, start_utc: datetime, end_utc: datetime | None, *, is_final: bool) -> bool:
    if finish_utc < start_utc:
        return False
    if not is_final:
        assert end_utc is not None
        return finish_utc < end_utc
    return end_utc is None or finish_utc <= end_utc


def _segment_events(
    span: _SegmentSpan, non_targets: Sequence[Occurrence], *, advance_clock: bool
) -> list[_SegmentEvent]:
    """收集落入本段的非目标完成事件（``NoLeak_B``：早于本段起点的跨段陈旧事件不注入 ``TODAY_DID``，仅在开启拨钟时推钟）。"""

    start_utc = _utc(span.started_at)
    end_utc = None if span.ended_at is None else _utc(span.ended_at)
    found: list[_SegmentEvent] = []
    for item in non_targets:
        finish_utc = _utc(item.last_seen)
        if not _in_segment(finish_utc, start_utc, end_utc, is_final=span.is_final):
            continue
        item_start_utc = _utc(item.started_at)
        if item.word is not None and item_start_utc >= start_utc:
            found.append((finish_utc, 0, item_start_utc, item.word, item))
        elif advance_clock:
            found.append((finish_utc, 1, item_start_utc, "", item))
    found.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    return found


def _apply_segment_events(cutter: _DayCutter, events: Sequence[_SegmentEvent], *, advance_clock: bool) -> None:
    """按完成时刻严格单调推进本段时刻；同一完成时刻优先注入新 ``TODAY_DID``，否则按需纯拨钟。"""

    index, total = 0, len(events)
    while index < total:
        current = events[index][0]
        end = index
        while end < total and events[end][0] == current:
            end += 1
        emitted = False
        for pos in range(index, end):
            _, priority, _, word, item = events[pos]
            if priority == 0 and not cutter.seen((TODAY_DID, word)):
                cutter.see(item.last_seen, [(TODAY_DID, word)], item.started_at)
                emitted = True
        if advance_clock and not emitted:
            best = max(
                (events[pos][4] for pos in range(index, end)),
                key=lambda item: hour_bucket(item.last_seen, cutter.day, cutter.survival_buckets),
            )
            cutter.advance_clock(best.last_seen, best.started_at)
        index = end


def _close_span(
    cutter: _DayCutter,
    span: _SegmentSpan,
    word: str,
    day_end: datetime,
    unseen: Sequence[Unseen],
    config: WeightsConfig,
    *,
    closed: bool,
) -> None:
    if not span.is_final:
        assert span.closer is not None
        reminded = span.closer.word == word and span.closer.reminded
        learned = span.closer.word == word and (not span.closer.reminded or config.learn_reminded)
        cutter.close(span.closer.started_at, Answer.DONE if learned else Answer.UNKNOWN, reminded)
        cutter.count += 1
    elif closed:
        assert cutter.started_at is not None
        cutter.close(day_end, _unfinished_answer(cutter.started_at, day_end, unseen))
    else:
        cutter.close(None, None)


def cut_word_day(
    word: str,
    ordered: Sequence[Occurrence],
    prior: WordPrior,
    calendar: DayCalendar,
    unseen: Sequence[Unseen],
    config: WeightsConfig,
    *,
    closed: bool,
    survival_buckets: int = 0,
    advance_progress: bool = False,
) -> tuple[Segment, ...]:
    """``ordered``：这条 lane 这一天（到此刻为止）并好的事，已按当天的顺序排。``closed`` 为假时最后一段不结束（白天读）。
    ``survival_buckets``：推理与夜间拨钟所用的生存桶数（``<= 0`` 或 ``advance_progress=False`` 时不补纯时钟刻）。
    ``advance_progress``：是否允许重复旧词、没选上词的事及跨段陈旧完成事件在跨入新生存桶时补记纯时钟时刻（训练关闭、推理与夜间开启）。

    今天是这个词第一次自然发生的那天（``prior`` 里还没有）时，到第一次自然做完为止的段不要。
    """

    if not ordered:
        return ()
    first_day = prior.first_natural is None
    if first_day and not any(item.word == word and not item.reminded for item in ordered):
        return ()
    chain = word_day(word, ordered)
    if not chain:
        return ()
    targets = sorted(
        (item for item in chain if item.word is not None and ends_segment(word, item)),
        key=lambda item: (_utc(item.started_at), _utc(item.last_seen), item.word or ""),
    )
    non_targets = [item for item in chain if item.word is None or not ends_segment(word, item)]
    day_start = min(chain, key=lambda item: _utc(item.started_at)).started_at
    day_end = max(chain, key=lambda item: _utc(item.last_seen)).last_seen
    buckets = survival_buckets if advance_progress and survival_buckets > 0 else 0
    cutter = _DayCutter(word, calendar.day, prior.usual_per_day, buckets)
    opening = opening_signals(prior, calendar, config)
    advance_clock = buckets > 0
    for index, span in enumerate(_segment_spans(targets, day_start, day_end, closed=closed)):
        cutter.open(span.started_at, span.source_started_at, opening if index == 0 else None)
        seg_events = _segment_events(span, non_targets, advance_clock=advance_clock)
        _apply_segment_events(cutter, seg_events, advance_clock=advance_clock)
        _close_span(cutter, span, word, day_end, unseen, config, closed=closed)
    if first_day:
        first = next(
            index for index, item in enumerate(cutter.done) if item.answer is Answer.DONE and not item.reminded
        )
        return tuple(cutter.done[first + 1 :])
    return tuple(cutter.done)


def _unfinished_answer(start: datetime, end: datetime, unseen: Sequence[Unseen]) -> Answer:
    """最后一段到当天结束都没做：段里没有看不到的时段是没做；有，扣完还剩在场的时间是没做，一点不剩是不知道。"""

    start_utc, end_utc = _utc(start), _utc(end)
    pieces = sorted(
        (max(start_utc, _utc(span.started_at)), min(end_utc, _utc(span.ended_at)))
        for span in unseen
        if min(end_utc, _utc(span.ended_at)) > max(start_utc, _utc(span.started_at))
    )
    if not pieces:
        return Answer.NOT_DONE
    covered = timedelta()
    low, high = pieces[0]
    for begin, finish in pieces[1:]:
        if begin > high:
            covered += high - low
            low, high = begin, finish
        else:
            high = max(high, finish)
    covered += high - low
    return Answer.NOT_DONE if end_utc - start_utc > covered else Answer.UNKNOWN


def cut_day(
    table: WeightTable,
    events: Sequence[Event],
    calendar: DayCalendar,
    unseen: Sequence[Unseen],
    config: WeightsConfig,
    *,
    advance_progress: bool = True,
) -> Mapping[str, tuple[Segment, ...]]:
    """某一天完整的事 → 每个词这一天的段（切不了段的词不出现）。历史和生存桶数取自 ``table``（截止日早于这一天）。

    ``events`` 是这条 lane 的事，可以带前后一天的（跨午夜并成一次要用）；只切开始在这一天的那些次。
    默认开启推理拨钟（``advance_progress=True``），与白天读 ``open_segments`` / ``read_moment`` 严格同构。
    """

    if calendar.day <= table.through:
        raise WeightsError("a table is used only for days after its cutoff")
    ordered = day_occurrences(table.lane, events, calendar.day, config)
    words = set(table.words) | {item.word for item in ordered if item.word is not None}
    words |= {parent for item in ordered for parent in item.parents}
    spans = [span for span in unseen if span.lane == table.lane]
    found = {}
    for word in sorted(words):
        prior = WordPrior.of(table.words.get(word))
        segments = cut_word_day(
            word,
            ordered,
            prior,
            calendar,
            spans,
            config,
            closed=True,
            survival_buckets=table.survival_buckets if table.survival_beta > 0.0 else 0,
            advance_progress=advance_progress,
        )
        if segments:
            found[word] = segments
    return found


__all__ = [
    "BELOW_USUAL",
    "DAY_TYPE",
    "REACHED_USUAL",
    "SELF_DAYS_2_TO_7",
    "SELF_SINCE",
    "SELF_TODAY",
    "SELF_YESTERDAY",
    "TODAY_DID",
    "WEEKDAY",
    "Occurrence",
    "WordPrior",
    "cut_day",
    "cut_word_day",
    "day_occurrences",
    "day_order",
    "ends_segment",
    "finish_moments",
    "merge_events",
    "opening_signals",
    "usual_count",
    "word_day",
]
