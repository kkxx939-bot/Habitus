"""极简门禁（v2）进来、出去的纯值：规矩、每晚一张的表、一段的事实，白天判和晚上算的结果。

- 基准线由目标档位直接校准：``base_threshold = 0.90 - target``（0.15 → 0.75、0.20 → 0.70、0.25 → 0.65），不再使用全局单向棘轮。
- 每个词独立维护行为软阈值偏移 ``offset ∈ [0, offset_cap]``（生效门槛 ``min(ceiling, line + offset)``）与显式「负」反馈冷却截止日
  ``muted_until``（自然完成绝不缩短冷却，避免「负」后 2 天反复复燃）。表里没列的词等价于 ``offset=0.0, muted_until=None``。
- 一段的答案用 ``Answer``，但"做了"不管有没有被提醒（被提醒才做的也是做了），所以由调用方另给。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import Enum
from types import MappingProxyType

from habitus.scene.weights.model import Answer, WeightsError, require_aware

#: 目标（说错不超过几成）只许这三档。
TARGETS = (0.15, 0.20, 0.25)
#: 关掉一条提醒的显式反馈方向（非终结「中」忽略）。
CLOSING_POLARITIES = ("正", "负", "已做")
#: 一段的时刻：(那一刻, 把握)，按先后。
GateMoment = tuple[datetime, float]
#: 一条"说了"：(到线时刻, 被取走的时刻)。
SaidMoment = tuple[datetime, datetime]


def base_threshold_for(target: float) -> float:
    """由目标误报率档位映射校准基准门槛：0.15 → 0.75、0.20 → 0.70、0.25 → 0.65。"""

    if target not in TARGETS:
        raise WeightsError("target must be one of 0.15, 0.20, 0.25")
    return round(0.90 - target, 10)


@dataclass(frozen=True)
class SaidFeedback:
    """挂在一条"说了"上的显式用户反馈（对应审计流水 ``event == "responded"``）。"""

    polarity: str
    source: str
    at: datetime

    def __post_init__(self) -> None:
        require_aware("at", self.at)
        if not self.polarity:
            raise WeightsError("feedback polarity must be non-empty text")
        if not self.source:
            raise WeightsError("feedback source must be non-empty text")


def resolve_feedback(
    responses: Sequence[SaidFeedback],
    *,
    behavior_done: Answer,
    ended_at: datetime | None,
) -> SaidFeedback | None:
    """裁定一条"说了"的有效显式反馈（P7a）：忽略非终结「中」；若行为已做则忽略 ``at >= ended_at`` 的晚到回应；
    固定选项 ``option`` 严格优先于模型判出 ``model``，同档按 UTC 取最早的一条。"""

    cutoff = ended_at.astimezone(UTC) if behavior_done is Answer.DONE and ended_at is not None else None
    valid = [
        item
        for item in responses
        if item.polarity in CLOSING_POLARITIES and (cutoff is None or item.at.astimezone(UTC) < cutoff)
    ]
    if not valid:
        return None
    options = [item for item in valid if item.source == "option"]
    return min(options or valid, key=lambda item: item.at.astimezone(UTC))


def _at_least(name: str, value: int, minimum: int, *, maximum: int | None = None) -> None:
    if value < minimum:
        raise WeightsError(f"{name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise WeightsError(f"{name} must be at most {maximum}")


@dataclass(frozen=True)
class GateRules:
    """极简门禁的全部数。``daily_limit`` 是一件事一天最多说几次，``None`` 是不限。"""

    min_occurrences: int = 5
    target: float = 0.20
    ceiling: float = 0.95
    offset_step: float = 0.08
    offset_cap: float = 0.30
    reject_cooldown_days: int = 7
    daily_limit: int | None = 1

    def __post_init__(self) -> None:
        for name in ("target", "ceiling", "offset_step", "offset_cap"):
            if not math.isfinite(getattr(self, name)):
                raise WeightsError(f"{name} must be a finite number")
        if self.target not in TARGETS:
            raise WeightsError("target must be one of 0.15, 0.20, 0.25")
        base = base_threshold_for(self.target)
        if not base <= self.ceiling < 1.0:
            raise WeightsError("ceiling must satisfy base_threshold <= ceiling < 1")
        if not 0.0 <= self.offset_step < 1.0:
            raise WeightsError("offset_step must be in [0, 1)")
        if not 0.0 <= self.offset_cap < 1.0:
            raise WeightsError("offset_cap must be in [0, 1)")
        _at_least("min_occurrences", self.min_occurrences, 0)
        _at_least("reject_cooldown_days", self.reject_cooldown_days, 0, maximum=365)
        if self.daily_limit is not None:
            _at_least("daily_limit", self.daily_limit, 1)

    @property
    def base_threshold(self) -> float:
        return base_threshold_for(self.target)


@dataclass(frozen=True)
class WordGate:
    """一件事的独立状态：行为软阈值偏移 ``offset``（非负）与显式「负」冷却截止日 ``muted_until``（含当日）。"""

    offset: float = 0.0
    muted_until: date | None = None

    def __post_init__(self) -> None:
        value = float(self.offset)
        if not math.isfinite(value) or value < 0.0 or value >= 1.0:
            raise WeightsError("offset must be a finite number in [0, 1)")
        object.__setattr__(self, "offset", 0.0 if value == 0.0 else value)

    def is_muted(self, day: date) -> bool:
        """``day`` 当天是否处于显式「负」冷却期内（含 ``muted_until`` 当日，次日起解冻）。"""

        return self.muted_until is not None and day <= self.muted_until


@dataclass(frozen=True)
class GateTable:
    """每晚一张：目标档位、校准基准线、每件事的独立软偏移与冷却截止日。白天整天只读昨晚那张。"""

    target: float
    line: float
    words: Mapping[str, WordGate] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "words", MappingProxyType(dict(self.words)))
        if self.target not in TARGETS:
            raise WeightsError("target must be one of 0.15, 0.20, 0.25")
        if not math.isfinite(self.line) or float(self.line) != base_threshold_for(self.target):
            raise WeightsError("the line must match base_threshold_for(target)")
        if any(not word for word in self.words):
            raise WeightsError("words are non-empty text")

    def gate_of(self, word: str) -> WordGate:
        return self.words.get(word, WordGate())

    def threshold_of(self, word: str, *, ceiling: float = 0.95) -> float:
        """这个词今天实际生效的触发门槛：``min(ceiling, round(line + offset_w, 10))``。"""

        return min(ceiling, round(self.line + self.gate_of(word).offset, 10))


def starting_table(rules: GateRules) -> GateTable:
    """还没有任何一晚时的表：配置的目标、校准基准线、没有列任何事。"""

    return GateTable(target=rules.target, line=rules.base_threshold, words={})


class Verdict(str, Enum):
    """白天判的结果；几关都不过时报按 1 → 2 → 4 → 3 的次序第一个不过的。"""

    SAY = "说"
    TOO_FEW = "第1关"
    BELOW_LINE = "第2关"
    DAILY_LIMIT = "第4关"
    SILENT = "第3关"


@dataclass(frozen=True)
class DaytimeVerdict:
    """白天判一段：判定，和第一次到该词生效门槛的那一刻与把握（没到门槛是 ``None``）。"""

    verdict: Verdict
    reached_at: datetime | None
    confidence: float | None


@dataclass(frozen=True)
class GateSegment:
    """晚上算用的一段的事实。

    ``opened_at`` 不早于 ``ended_at`` 的是一开段就结束的段；答案是做了时 ``ended_at`` 是他这一次开始做的那一刻。
    ``natural_count``：今天以前自然做过几次（被提醒的不数）。``said``：白天这一段有没有一条提醒被取走。
    ``said_after_start``：说了的时候他已经开始做了（答案是做了、取走的时刻不早于 ``ended_at``；只有晚上用，离线恒为假）。
    """

    word: str
    day: date
    number: int
    opened_at: datetime
    ended_at: datetime
    answer: Answer
    natural_count: int
    moments: tuple[GateMoment, ...]
    said: bool
    said_after_start: bool = False
    feedback: tuple[SaidFeedback, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "moments", tuple((at, float(confidence)) for at, confidence in self.moments))
        object.__setattr__(self, "feedback", tuple(self.feedback))
        if not self.word:
            raise WeightsError("word must be non-empty text")
        if self.number < 1:
            raise WeightsError("segment number must be a positive integer")
        require_aware("opened_at", self.opened_at)
        require_aware("ended_at", self.ended_at)
        if self.natural_count < 0:
            raise WeightsError("natural_count cannot be negative")


class Bucket(str, Enum):
    """晚上一段归哪一类。"""

    NEVER_OPEN = "开段就结束"
    SAID = "说了"
    TOO_FEW = "第1关"
    BELOW_LINE = "第2关"
    DAILY_LIMIT = "第4关"
    NOT_TAKEN = "提醒没说"
    SILENT = "静默"


class Result(str, Enum):
    """一段的结果。"""

    RIGHT = "说对"
    WRONG = "说错"
    UNCOUNTED = "不算"


@dataclass(frozen=True)
class SegmentAccount:
    """一段的账：归类、是否有效计分、结果（没有是 ``None``）、到门槛在不在他做之前；按该词当日生效门槛第一次到达的那一刻和
    那一刻的把握（没到门槛时后三样都是 ``None``）。"""

    word: str
    number: int
    said: bool
    bucket: Bucket
    counted: bool
    result: Result | None
    before: bool | None
    reached_at: datetime | None
    confidence: float | None
    said_after_start: bool = False


@dataclass(frozen=True)
class GateNight:
    """晚上算的结果：每一段的账（按词、段号排）和今晚的表。"""

    accounts: tuple[SegmentAccount, ...]
    table: GateTable


__all__ = [
    "CLOSING_POLARITIES",
    "TARGETS",
    "Bucket",
    "DaytimeVerdict",
    "GateMoment",
    "GateNight",
    "GateRules",
    "GateSegment",
    "GateTable",
    "Result",
    "SaidFeedback",
    "SaidMoment",
    "SegmentAccount",
    "Verdict",
    "WordGate",
    "base_threshold_for",
    "resolve_feedback",
    "starting_table",
]
