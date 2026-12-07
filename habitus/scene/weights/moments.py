"""一个词的一天切成段和时刻，每个时刻在场哪些信息。换代训练、切某一天、白天读都走这里的 ``cut_word_day``。

- 同一个词相邻两条开始相差不超过窗口就并成一次（``temporal.merge_starts``，一条接一条往下连，跨午夜照并、归到开始那天）；
  并完的最后所见取几条里最晚的，算不算被提醒看第一条，上级取几条的并集。
- 给一个词切段时，它自己、它的下级、没选上词的事用并好的一次；别的词按没并的每一条算（日子、算不算下级都跟它所在那一次）。
- 一件事做完的那一刻是它的最后所见；晚于当天下一件事的开始（两件交叠）时取它自己的开始。
- 一天开始那一刻（当天第一件事的开始）开第 1 段，在场的是一天开始就有的那几样；不是这个词的事做完，"今天做过它"在这一段
  第一次出现；这个词自然做完，这一段做了；被提醒才做的，开关 ``learn_reminded`` 开着是做了、关着是不知道（段上的事实
  ``reminded`` 都为真，裁定 130）；下级做了，这一段不知道；几种都在做完那一刻开下一段，新段只有"自己今天做过"那一样。
  当天结束是全部的事最后所见里最晚的那一刻，最后一段到这时还没做就是没做（扣掉看不到的时段以后一点在场的时间都不剩是
  不知道）。
- 一个词第一次自然发生的那天之前不切段；那一天到第一次自然做完为止的段也不要（被提醒才做的不算；留下的段号、"今天已经
  做了几次"不重排）。
- 没选上词的事不切段、不当信息，只算进一天开始、当天结束和交叠判断里的"下一件"。
- 今天过了多少（``progress``，裁定 125）：给了这一代的边界时，一段里到此为止各时刻钟点的最大值不低于某条边界，"今天过了 …"
  就在这一刻新出现（排在这一刻原有的新信息后面）；挂在已有的时刻上，不新开时刻，每段从头判。边界只从调用方给的那一份来。
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from habitus.conditions import WEEKDAY_NAMES
from habitus.scene.weights.config import WeightsConfig
from habitus.scene.weights.model import (
    Answer,
    DayCalendar,
    DayProgressBounds,
    Event,
    Moment,
    Segment,
    Signal,
    Unseen,
    WeightsError,
    WeightTable,
    WordEntry,
)
from habitus.scene.weights.progress import hour_of
from habitus.temporal import merge_starts

TODAY_DID = "今天做过"
SELF_YESTERDAY = "自己昨天做过"
SELF_DAYS_2_TO_7 = "自己前2–7天做过"
SELF_SINCE = "自己离上次"
WEEKDAY = "周几"
DAY_TYPE = "日型"
DAY_OF_MONTH = "几号"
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
        items.sort(key=lambda item: (item.started_at, item.last_seen))
        if word is None:
            found.extend(Occurrence(None, e.day, e.started_at, e.last_seen, False, ()) for e in items)
            continue
        for group in merge_starts([item.started_at for item in items], window_seconds=window_seconds):
            members = [items[index] for index in group]
            parents: list[str] = []
            for member in members:
                parents.extend(parent for parent in member.parents if parent not in parents)
            first = members[0]
            last_seen = max(member.last_seen for member in members)
            raw = tuple(
                Occurrence(word, first.day, member.started_at, member.last_seen, member.reminded, tuple(parents))
                for member in members
            )
            found.append(Occurrence(word, first.day, first.started_at, last_seen, first.reminded, tuple(parents), raw))
    return tuple(found)


def day_order(occurrences: Sequence[Occurrence]) -> tuple[Occurrence, ...]:
    """当天的事按开始时刻排（同一刻再按最后所见、词）。"""

    return tuple(sorted(occurrences, key=lambda item: (item.started_at, item.last_seen, item.word or "")))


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
    """每一件做完的那一刻；晚于下一件的开始时取它自己的开始。"""

    found = []
    for index, item in enumerate(ordered):
        overlapped = index + 1 < len(ordered) and item.last_seen > ordered[index + 1].started_at
        found.append(item.started_at if overlapped else item.last_seen)
    return tuple(found)


def usual_count(counts: Sequence[int]) -> float:
    """平时一天几次：做过的日子里一天几次的中位数；还没有这样的日子时是 1。"""

    done = [count for count in counts if count > 0]
    return float(statistics.median(done)) if done else 1.0


def opening_signals(prior: WordPrior, calendar: DayCalendar, config: WeightsConfig) -> list[Signal]:
    """一天开始就有的那几样：自己昨天、前 2–7 天做过，离上次隔多久，周几、日型、几号。"""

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
    found.append((DAY_OF_MONTH, str(today.day)))
    return found


class _DayCutter:
    """一个词一天的段，边看边记。"""

    def __init__(self, word: str, day: date, usual: float, bounds: DayProgressBounds | None) -> None:
        self.word, self.day, self.usual, self.bounds = word, day, usual, bounds or ()
        self.done: list[Segment] = []
        self.count = 0
        self.started_at: datetime | None = None
        self.moments: list[Moment] = []
        self.latest_hour = -math.inf

    def open(self, at: datetime, source: datetime, opening: list[Signal] | None) -> None:
        self.started_at, self.moments, self.latest_hour = at, [], -math.inf
        if opening is None:
            opening = [(SELF_TODAY, BELOW_USUAL if self.count < self.usual else REACHED_USUAL)]
        self.see(at, opening, source)

    def see(self, at: datetime, signals: list[Signal], source: datetime) -> None:
        """记一个时刻；这一段到此为止各时刻钟点的最大值过了哪几条边界，那几样"今天过了 …"也算进来（只加不减）。"""

        present = self.moments[-1].present if self.moments else ()
        if self.bounds:
            self.latest_hour = max(self.latest_hour, hour_of(at, self.day))
            signals = signals + [signal for signal, hours in self.bounds if self.latest_hour >= hours]
        new = tuple(signal for signal in dict.fromkeys(signals) if signal not in present)
        self.moments.append(Moment(at=at, new=new, present=present + new, source_started_at=source))

    def seen(self, signal: Signal) -> bool:
        return bool(self.moments) and signal in self.moments[-1].present

    def close(self, at: datetime | None, answer: Answer | None, reminded: bool = False) -> None:
        assert self.started_at is not None
        number = len(self.done) + 1
        self.done.append(
            Segment(self.word, self.day, number, self.started_at, at, answer, tuple(self.moments), self.count, reminded)
        )


def ends_segment(word: str, item: Occurrence) -> bool:
    """``item`` 结束 ``word`` 的一段：它自己做的，或它的下级做的。"""

    return item.word == word or word in item.parents


def cut_word_day(
    word: str,
    ordered: Sequence[Occurrence],
    prior: WordPrior,
    calendar: DayCalendar,
    unseen: Sequence[Unseen],
    config: WeightsConfig,
    *,
    closed: bool,
    bounds: DayProgressBounds | None,
) -> tuple[Segment, ...]:
    """``ordered``：这条 lane 这一天（到此刻为止）并好的事，已按当天的顺序排。``closed`` 为假时最后一段不结束（白天读）。
    ``bounds``：这一天用的那张表的"今天过了多少"边界（训练时是正在训练的那张），``None`` 时不加那几样。

    今天是这个词第一次自然发生的那天（``prior`` 里还没有）时，到第一次自然做完为止的段不要。
    """

    if not ordered:
        return ()
    first_day = prior.first_natural is None
    if first_day and not any(item.word == word and not item.reminded for item in ordered):
        return ()
    ordered = word_day(word, ordered)
    cutter = _DayCutter(word, calendar.day, prior.usual_per_day, bounds)
    cutter.open(ordered[0].started_at, ordered[0].started_at, opening_signals(prior, calendar, config))
    for item, finish in zip(ordered, finish_moments(ordered), strict=True):
        if item.word is None:
            continue
        if ends_segment(word, item):
            reminded = item.word == word and item.reminded
            learned = item.word == word and (not item.reminded or config.learn_reminded)
            cutter.close(item.started_at, Answer.DONE if learned else Answer.UNKNOWN, reminded)
            cutter.count += 1
            cutter.open(finish, item.started_at, None)
        elif not cutter.seen((TODAY_DID, item.word)):
            cutter.see(finish, [(TODAY_DID, item.word)], item.started_at)
    if closed:
        assert cutter.started_at is not None
        end = max(item.last_seen for item in ordered)
        cutter.close(end, _unfinished_answer(cutter.started_at, end, unseen))
    else:
        cutter.close(None, None)
    if first_day:
        first = next(
            index for index, item in enumerate(cutter.done) if item.answer is Answer.DONE and not item.reminded
        )
        return tuple(cutter.done[first + 1 :])
    return tuple(cutter.done)


def _unfinished_answer(start: datetime, end: datetime, unseen: Sequence[Unseen]) -> Answer:
    """最后一段到当天结束都没做：段里没有看不到的时段是没做；有，扣完还剩在场的时间是没做，一点不剩是不知道。"""

    pieces = sorted(
        (max(start, span.started_at), min(end, span.ended_at))
        for span in unseen
        if min(end, span.ended_at) > max(start, span.started_at)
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
    return Answer.NOT_DONE if end - start > covered else Answer.UNKNOWN


def cut_day(
    table: WeightTable,
    events: Sequence[Event],
    calendar: DayCalendar,
    unseen: Sequence[Unseen],
    config: WeightsConfig,
) -> Mapping[str, tuple[Segment, ...]]:
    """某一天完整的事 → 每个词这一天的段（切不了段的词不出现）。历史和"今天过了多少"的边界取自 ``table``（截止日早于这一天）。

    ``events`` 是这条 lane 的事，可以带前后一天的（跨午夜并成一次要用）；只切开始在这一天的那些次。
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
            word, ordered, prior, calendar, spans, config, closed=True, bounds=table.day_progress_bounds
        )
        if segments:
            found[word] = segments
    return found


__all__ = [
    "BELOW_USUAL",
    "DAY_OF_MONTH",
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
