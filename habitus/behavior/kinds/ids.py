"""词的编号与四个占位标记。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Lane(str, Enum):
    """数据从哪条入口进来；每个词只属于一条 lane。"""

    SESSION = "session"
    PHYSICAL = "physical"

    @property
    def prefix(self) -> str:
        return _PREFIXES[self]


_PREFIXES = {Lane.SESSION: "s", Lane.PHYSICAL: "p"}
_LANE_OF_PREFIX = {prefix: lane for lane, prefix in _PREFIXES.items()}
_PENDING = "待定"
_NOT_EVENT = "非事件"
_CONTINUED = "续话"
_MISSING = "表外"
_CLASS_ID = re.compile(r"^(?P<prefix>[a-z])-k(?P<number>\d{4,})$")
_MARKER = re.compile(rf"^(?P<prefix>[a-z])-(?P<marker>{_PENDING}|{_NOT_EVENT}|{_CONTINUED}|{_MISSING})$")


class KindIdError(ValueError):
    pass


@dataclass(frozen=True, order=True)
class ClassId:
    """一个词的编号。"""

    lane: Lane
    number: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "lane", Lane(self.lane))
        if self.number <= 0:
            raise KindIdError("class number must be a positive integer")

    def __str__(self) -> str:
        return f"{self.lane.prefix}-k{self.number:04d}"

    @classmethod
    def parse(cls, text: object) -> ClassId:
        """只认规范写法：``s-k0000``（序号 0）与 ``s-k00007``（多补了 0）都不是编号——前者让下游解析时崩，
        后者会和 ``s-k0007`` 被当成两个词。"""

        match = _CLASS_ID.match(text) if isinstance(text, str) else None
        if match is None or match["prefix"] not in _LANE_OF_PREFIX:
            raise KindIdError(f"not a behavior class id: {text!r}")
        number = int(match["number"])
        if number <= 0:
            raise KindIdError(f"not a behavior class id: {text!r}")
        found = cls(_LANE_OF_PREFIX[match["prefix"]], number)
        if str(found) != text:
            raise KindIdError(f"behavior class id is not canonically written: {text!r} (expected {str(found)!r})")
        return found


def pending_token(lane: Lane) -> str:
    return f"{Lane(lane).prefix}-{_PENDING}"


def not_event_token(lane: Lane) -> str:
    return f"{Lane(lane).prefix}-{_NOT_EVENT}"


def continued_token(lane: Lane) -> str:
    return f"{Lane(lane).prefix}-{_CONTINUED}"


def missing_token(lane: Lane) -> str:
    return f"{Lane(lane).prefix}-{_MISSING}"


def is_word(token: object) -> bool:
    """``kind_token`` 是不是一个词的编号（形状上；在不在词表里由词表判）：只有它才算归了类。"""

    try:
        ClassId.parse(token)
    except KindIdError:
        return False
    return True


def lane_of_token(token: object) -> Lane:
    """任一合法 ``kind_token``（编号或占位标记）属于哪条 lane；别的字符串硬失败。"""

    if not isinstance(token, str):
        raise KindIdError(f"not a kind token: {token!r}")
    marker = _MARKER.match(token)
    if marker is not None and marker["prefix"] in _LANE_OF_PREFIX:
        return _LANE_OF_PREFIX[marker["prefix"]]
    return ClassId.parse(token).lane


__all__ = [
    "ClassId",
    "KindIdError",
    "Lane",
    "continued_token",
    "is_word",
    "lane_of_token",
    "missing_token",
    "not_event_token",
    "pending_token",
]
