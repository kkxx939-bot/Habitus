"""权重表进来、出去的纯值：事、看不到的时段、某一天的日历、一条 lane 的历史，和每条 lane 一张的权重表。

一样"信息"是一个字符串元组：第一个字是哪一类，后面是取值，例如 ``("今天做过", "看邮件")``、``("自己昨天做过",)``、
``("自己离上次", "2–8 天")``。名字会写进权重表文件和给人看的卡片，所以是中文原样。常数项不算一样信息，单独存。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from types import MappingProxyType

Signal = tuple[str, ...]
#: 一代"今天过了多少"的边界：每条一个 (信息, 小时)，按分位从小到大（裁定 125）。
DayProgressBounds = tuple[tuple[Signal, float], ...]


class WeightsError(ValueError):
    """进来的数据或配置不合规矩。"""


def require_aware(label: str, moment: datetime) -> None:
    if moment.utcoffset() is None:
        raise WeightsError(f"{label} must carry its local offset")


@dataclass(frozen=True)
class Event:
    """一条记录（还没并成一次）。

    ``word`` 是 ``None`` 的是没选上词的事（「表外」「待定」）：不切段、不当信息，只算进一天开始、当天结束和交叠判断。
    ``parents``：这件事对哪些上级词算"下级做了"（调用方给的，已经只剩在用的上级）。
    ``reminded``：被提醒才做的；生产上只由 ``lane_history`` 按"说了"现标（``reminded.mark_reminded``，裁定 130）。
    """

    word: str | None
    lane: str
    day: date
    started_at: datetime
    last_seen: datetime
    reminded: bool = False
    parents: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "parents", tuple(self.parents))
        require_aware("started_at", self.started_at)
        require_aware("last_seen", self.last_seen)
        if not self.lane:
            raise WeightsError("lane must be non-empty text")
        if self.started_at.date() != self.day:
            raise WeightsError("an event's day is the local date it started on")
        if self.last_seen < self.started_at:
            raise WeightsError("last_seen cannot precede started_at")
        if self.word is not None and not self.word:
            raise WeightsError("word is either None or non-empty text")
        if self.word is None and (self.parents or self.reminded):
            raise WeightsError("an event without a word has no parents and is never reminded")
        if any(not parent for parent in self.parents) or len(set(self.parents)) != len(self.parents):
            raise WeightsError("parents must be distinct non-empty words")
        if self.word is not None and self.word in self.parents:
            raise WeightsError("an event cannot be its own parent")


@dataclass(frozen=True)
class Unseen:
    """一段看不到的时段（真实时刻）。"""

    lane: str
    started_at: datetime
    ended_at: datetime

    def __post_init__(self) -> None:
        require_aware("started_at", self.started_at)
        require_aware("ended_at", self.ended_at)
        if not self.lane:
            raise WeightsError("lane must be non-empty text")
        if self.ended_at < self.started_at:
            raise WeightsError("an unseen span cannot end before it starts")


@dataclass(frozen=True)
class DayCalendar:
    """某一天的日历：周几、几号从日子来；日型答不出时是 ``None``。"""

    day: date
    day_type: str | None

    def __post_init__(self) -> None:
        if self.day_type is not None and not self.day_type:
            raise WeightsError("day_type is either None or non-empty text")


@dataclass(frozen=True)
class LaneHistory:
    """一条 lane 的历史：事、看不到的时段、日历。有事的日子都得有日历。

    ``excluded_segments``：训练侧显式屏蔽为 ``Answer.UNKNOWN`` 的 ``(日子, 词, 段号)``（如 P7a 有效「已做」反馈段），
    不影响 ``cut_day`` 供给门禁的真实行为答案。
    """

    lane: str
    events: tuple[Event, ...]
    unseen: tuple[Unseen, ...]
    calendars: Mapping[date, DayCalendar]
    excluded_segments: frozenset[tuple[date, str, int]] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "unseen", tuple(self.unseen))
        object.__setattr__(self, "calendars", MappingProxyType(dict(self.calendars)))
        object.__setattr__(self, "excluded_segments", frozenset(self.excluded_segments))
        if any(item.lane != self.lane for item in self.events) or any(item.lane != self.lane for item in self.unseen):
            raise WeightsError("a lane history holds only its own lane")
        if any(day != calendar.day for day, calendar in self.calendars.items()):
            raise WeightsError("calendars are keyed by their own day")
        missing = sorted({item.day for item in self.events} - set(self.calendars))
        if missing:
            raise WeightsError(f"days with events but no calendar: {missing[0]}")


@dataclass(frozen=True)
class WordEntry:
    """一个词在权重表里的全部内容。

    ``presence``：每样信息 → (在场过几段, 其中做了几段)，只数答案是做了 / 没做的段。
    ``recent_days``：截止日往前 7 天里（含截止日）这个词自己做过的日子；``last_day`` 是最近一次。
    """

    word: str
    bias: float
    weights: Mapping[Signal, float]
    presence: Mapping[Signal, tuple[int, int]]
    natural_count: int
    usual_per_day: float
    last_day: date | None
    recent_days: tuple[date, ...]
    first_natural: date | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
        object.__setattr__(self, "presence", MappingProxyType(dict(self.presence)))
        object.__setattr__(self, "recent_days", tuple(self.recent_days))
        if not self.word:
            raise WeightsError("word must be non-empty text")
        if not self.usual_per_day > 0:
            raise WeightsError("usual_per_day must be positive")
        if self.natural_count < 0:
            raise WeightsError("natural_count cannot be negative")
        if any(not 0 <= done <= seen for seen, done in self.presence.values()):
            raise WeightsError("presence counts are (segments, done) with 0 <= done <= segments")
        if list(self.recent_days) != sorted(set(self.recent_days)):
            raise WeightsError("recent_days must be sorted and distinct")
        if self.recent_days and (self.last_day is None or self.recent_days[-1] != self.last_day):
            raise WeightsError("the latest recent day is the last day")

    def confidence(self, present: Sequence[Signal]) -> float:
        """把握 = 1 ÷ (1 + e^−(常数项 + 在场各样权重之和))；没学过的信息权重是 0。"""

        return confidence_of(self.bias, self.weights, present)


@dataclass(frozen=True)
class WeightTable:
    """一条 lane 一张：用截止日（含）以前的历史训练，给截止日之后的日子用；``step``、``passes`` 是这一代用的 α、K。

    ``day_progress_bounds``：这一代"今天过了多少"的边界（训练、事后切、白天读都只从这里取）；没有边界是 ``None``。
    """

    lane: str
    through: date
    step: float
    passes: int
    words: Mapping[str, WordEntry]
    day_progress_bounds: DayProgressBounds | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "words", MappingProxyType(dict(self.words)))
        if not self.lane:
            raise WeightsError("lane must be non-empty text")
        if any(name != entry.word for name, entry in self.words.items()):
            raise WeightsError("words are keyed by their own word")
        bounds = self.day_progress_bounds
        if bounds is not None:
            bounds = tuple((tuple(signal), float(hours)) for signal, hours in bounds)
            object.__setattr__(self, "day_progress_bounds", bounds)
            if not bounds or len({signal for signal, _ in bounds}) != len(bounds):
                raise WeightsError("day progress bounds are distinct signals, or None when there are none")
            if any(not math.isfinite(hours) or hours < 0 for _, hours in bounds):
                raise WeightsError("day progress bounds are finite hours that are not negative")
            if any(later < earlier for (_, earlier), (_, later) in zip(bounds, bounds[1:], strict=False)):
                raise WeightsError("day progress bounds go from the smallest to the largest")


class Answer(str, Enum):
    """一段的答案。只有做了 / 没做的段参与训练和"在场过几段"的计数。"""

    DONE = "做了"
    NOT_DONE = "没做"
    UNKNOWN = "不知道"


@dataclass(frozen=True)
class Moment:
    """一段里的一个时刻：``new`` 是这一刻新出现的那几样，``present`` 是到这一刻为止这一段出现过的全部（按出现先后）。

    ``source_started_at``：带出这个时刻的那件事的开始时刻（一天开始那一刻是当天第一件事的开始）。
    """

    at: datetime
    new: tuple[Signal, ...]
    present: tuple[Signal, ...]
    source_started_at: datetime

    @property
    def without_new(self) -> tuple[Signal, ...]:
        return tuple(signal for signal in self.present if signal not in self.new)


@dataclass(frozen=True)
class Segment:
    """一个词某一天的一段。``ended_at``、``answer`` 在这一段还没结束时（白天读）是 ``None``。

    ``done_before``：开这一段时今天已经切了几次段（自己做的、被提醒的、下级做了的都算）。
    ``reminded``：这一段以他被提醒才做这件事结束（只有这个词自己直接的那一次才可能为真，不看开关；裁定 130）。
    """

    word: str
    day: date
    number: int
    started_at: datetime
    ended_at: datetime | None
    answer: Answer | None
    moments: tuple[Moment, ...]
    done_before: int
    reminded: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "moments", tuple(self.moments))
        if not self.moments:
            raise WeightsError("a segment has at least one moment")
        if (self.ended_at is None) != (self.answer is None):
            raise WeightsError("a segment ends exactly when it has an answer")
        if self.reminded and self.ended_at is None:
            raise WeightsError("only a segment that has ended can end with a reminded occurrence")

    @property
    def signals(self) -> tuple[Signal, ...]:
        """这一段里出现过的全部信息（按出现先后）。"""

        return self.moments[-1].present


@dataclass(frozen=True)
class Reading:
    """白天某个词这一刻的把握，和去掉这一刻新出现的信息以后的把握。"""

    word: str
    at: datetime
    confidence: float
    without_new: float
    new: tuple[Signal, ...]
    present: tuple[Signal, ...]
    segment_number: int


def confidence_of(bias: float, weights: Mapping[Signal, float], present: Sequence[Signal]) -> float:
    """训练和读表共用的那一个算把握的函数。"""

    total = bias
    for signal in present:
        total += weights.get(signal, 0.0)
    return sigmoid(total)


def sigmoid(value: float) -> float:
    """两边都不会溢出的 1 ÷ (1 + e^−x)。"""

    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


__all__ = [
    "Answer",
    "DayCalendar",
    "DayProgressBounds",
    "Event",
    "LaneHistory",
    "Moment",
    "Reading",
    "Segment",
    "Signal",
    "Unseen",
    "WeightTable",
    "WeightsError",
    "WordEntry",
    "confidence_of",
    "sigmoid",
]
