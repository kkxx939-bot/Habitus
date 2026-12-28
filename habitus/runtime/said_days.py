"""换代读"说了"的流水（裁定 130）：算权重表、算提醒表两步用的同一份读法。

按给的日子逐天读这一支的流水（``SaidLog.read``），转成 ``{日子: {词: [(到线时刻, 取走时刻), …]}}``（流水里的先后），读不出的
行按天计数。没接流水（``None``）、那一天没有文件是空的。某一天的文件读不了（不是"没有这个文件"）不在这里抛，作为事实交出去
（``failed``，那一天的错原样留着）：两步都把那一天按没有算、计数。
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from habitus.runtime.foresight_feedback import FEEDBACK_SCHEMA, FeedbackLog
from habitus.runtime.foresight_said import SaidLog
from habitus.scene.weights.gate_model import SaidFeedback, SaidMoment
from habitus.series import EventSeries

_POLARITIES = frozenset({"正", "负", "已做", "中"})
_SOURCES = frozenset({"option", "model"})


@dataclass(frozen=True)
class SaidDays:
    """读回的几天：``moments`` 只放读得出行的日子，``unreadable`` 只放有读不出的行的日子，``failed`` 是"说了"流水整份读不了的日子
    和读的时候的错，``feedback`` 是按 ``request_id`` 与 ``moments`` 同下标对齐的显式用户反馈，``feedback_failed`` 是反馈流水
    整份读盘失败（非缺失）的日子与错。"""

    moments: Mapping[date, Mapping[str, list[SaidMoment]]]
    unreadable: Mapping[date, int]
    failed: Mapping[date, OSError]
    feedback: Mapping[date, Mapping[str, list[tuple[SaidFeedback, ...]]]] = field(default_factory=dict)
    feedback_failed: Mapping[date, OSError] = field(default_factory=dict)

    def of(self, day: date) -> Mapping[str, list[SaidMoment]]:
        """那一天的 ``{词: [(到线, 取走), …]}``；没有是空的。"""

        return self.moments.get(day, {})

    def feedback_of(self, day: date) -> Mapping[str, list[tuple[SaidFeedback, ...]]]:
        """那一天与 ``of(day)`` 同下标对齐的显式反馈；没有是空的。"""

        return self.feedback.get(day, {})

    def unreadable_on(self, days: Iterable[date]) -> int:
        """这几天里读不出的行数。"""

        return sum(self.unreadable.get(day, 0) for day in days)


def lane_days(series: EventSeries, lane: str) -> set[date]:
    """序列里这一支有记录的日子。"""

    return {record.day for record in series.records if record.lane == lane}


def _decode_feedback_line(raw: str, *, lane: str, day_text: str) -> tuple[str | None, str, SaidFeedback] | None:
    try:
        payload: Any = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    if (
        payload.get("schema") != FEEDBACK_SCHEMA
        or payload.get("event") != "responded"
        or payload.get("lane") != lane
        or payload.get("day") != day_text
    ):
        return None
    request_id, polarity, source, occurred, event_id = (
        payload.get("request_id"),
        payload.get("polarity"),
        payload.get("source"),
        payload.get("occurred_at"),
        payload.get("event_id"),
    )
    if (
        not isinstance(request_id, str)
        or not request_id
        or not isinstance(polarity, str)
        or polarity not in _POLARITIES
        or not isinstance(source, str)
        or source not in _SOURCES
        or not isinstance(occurred, str)
    ):
        return None
    try:
        at = datetime.fromisoformat(occurred)
    except ValueError:
        return None
    if at.utcoffset() is None:
        return None
    key = event_id if isinstance(event_id, str) and event_id else None
    return key, request_id, SaidFeedback(polarity=polarity, source=source, at=at)


def _read_feedback_day(log: FeedbackLog, day: date) -> tuple[dict[str, list[SaidFeedback]], OSError | None]:
    path = log.path(day)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError as exc:
        directory = getattr(log, "directory", None)
        if os.path.lexists(path) or (directory is not None and os.path.lexists(directory) and not directory.is_dir()):
            return {}, exc
        return {}, None
    except OSError as exc:
        return {}, exc
    day_text = day.isoformat()
    seen: set[str] = set()
    seen_anonymous: set[tuple[str, str, str, datetime]] = set()
    found: dict[str, list[SaidFeedback]] = {}
    for raw in text.splitlines():
        if not raw.strip():
            continue
        decoded = _decode_feedback_line(raw, lane=log.lane, day_text=day_text)
        if decoded is None:
            continue
        event_id, request_id, item = decoded
        if event_id is not None:
            if event_id in seen:
                continue
            seen.add(event_id)
        else:
            anon_key = (request_id, item.polarity, item.source, item.at.astimezone(UTC))
            if anon_key in seen_anonymous:
                continue
            seen_anonymous.add(anon_key)
        found.setdefault(request_id, []).append(item)
    return found, None


def read_feedback(log: FeedbackLog | None, days: Iterable[date]) -> dict[date, dict[str, list[SaidFeedback]]]:
    """逐天读 ``days`` 里审计流水的 ``responded`` 反馈（按 ``request_id`` 归组）；缺失、坏行或读盘失败安全降级。"""

    if log is None:
        return {}
    found: dict[date, dict[str, list[SaidFeedback]]] = {}
    for day in sorted(set(days)):
        items, _err = _read_feedback_day(log, day)
        if items:
            found[day] = items
    return found


def read_said(log: SaidLog | None, days: Iterable[date], feedback: FeedbackLog | None = None) -> SaidDays:
    """逐天读 ``days`` 里每一天的流水；``log`` 是 None（没接）时什么都不读。接了 ``feedback`` 时按 ``request_id`` 关联回应。"""

    if log is None:
        return SaidDays({}, {}, {})
    moments: dict[date, dict[str, list[SaidMoment]]] = {}
    attached: dict[date, dict[str, list[tuple[SaidFeedback, ...]]]] = {}
    unreadable: dict[date, int] = {}
    failed: dict[date, OSError] = {}
    feedback_failed: dict[date, OSError] = {}
    for day in sorted(set(days)):
        try:
            read = log.read(day)
        except OSError as exc:
            failed[day] = exc
            continue
        day_fb: dict[str, list[SaidFeedback]] = {}
        if feedback is not None and read.lines:
            day_fb, fb_err = _read_feedback_day(feedback, day)
            if fb_err is not None:
                feedback_failed[day] = fb_err
        for line in read.lines:
            moments.setdefault(day, {}).setdefault(line.word, []).append((line.reached_at, line.claimed_at))
            if feedback is not None:
                attached.setdefault(day, {}).setdefault(line.word, []).append(tuple(day_fb.get(line.request_id, ())))
        if read.unreadable:
            unreadable[day] = read.unreadable
    return SaidDays(moments, unreadable, failed, attached, feedback_failed)


__all__ = ["SaidDays", "lane_days", "read_feedback", "read_said"]
