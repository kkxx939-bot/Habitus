"""过线记录的落盘形状：一条 lane 一天一份规范 JSON（``foundation.integrity.canonical_json``：键排序、紧凑、不转义中文）。

时刻写成带时差的 ISO 字符串，日子写成 ISO 字符串，信息写成列表，答案和类写成它们的中文原样。只认当前这一版
（``CROSSING_SCHEMA``），别的版本直接拒。读的时候按"版本 → 字段 → lane 和日子与文件名一致 → 重新编码和原文逐字节相同"查。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

from habitus.foundation.integrity import CanonicalSerializationError, canonical_json
from habitus.scene.weights.crossings import Crossing, DayCrossings, Kind, SegmentCrossing
from habitus.scene.weights.model import Answer, WeightsError

CROSSING_SCHEMA = "habitus.scene.crossings/v1"


class CrossingDocumentError(ValueError):
    """过线记录文件和我们自己写出的形状对不上。"""


def encode_day(record: DayCrossings) -> str:
    body = {
        "schema": CROSSING_SCHEMA,
        "lane": record.lane,
        "day": record.day,
        "table_through": record.table_through,
        "line": float(record.line),
        "min_occurrences": record.min_occurrences,
        "segments": [_segment(item) for item in record.segments],
    }
    try:
        return canonical_json(body)
    except CanonicalSerializationError as exc:
        raise CrossingDocumentError(f"crossing record cannot be encoded: {exc}") from exc


def decode_day(text: str, *, lane: str, day: date) -> DayCrossings:
    """``lane``、``day`` 是文件名说的那一条 lane、那一天；文件里写的必须和它们一致。"""

    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise CrossingDocumentError(f"crossing record is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise CrossingDocumentError("crossing record must be a JSON object")
    schema = payload.get("schema")
    if schema != CROSSING_SCHEMA:
        raise CrossingDocumentError(f"crossing record has an unsupported schema: {schema!r}")
    try:
        record = DayCrossings(
            lane=str(payload["lane"]),
            day=date.fromisoformat(payload["day"]),
            table_through=date.fromisoformat(payload["table_through"]),
            line=float(payload["line"]),
            min_occurrences=int(payload["min_occurrences"]),
            segments=tuple(_segment_from(item) for item in payload["segments"]),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise CrossingDocumentError(f"crossing record is not valid: {exc}") from exc
    if record.lane != lane or record.day != day:
        raise CrossingDocumentError(
            f"crossing record is for lane {record.lane!r} on {record.day}, not the file's {lane!r} {day}"
        )
    if encode_day(record) != text:
        raise CrossingDocumentError("crossing record is not in canonical form")
    return record


def _segment(item: SegmentCrossing) -> dict[str, Any]:
    crossing = item.crossing
    return {
        "word": item.word,
        "number": item.number,
        "started_at": item.started_at.isoformat(),
        "ended_at": item.ended_at.isoformat(),
        "answer": item.answer.value,
        "done_before": item.done_before,
        "crossing": None
        if crossing is None
        else {
            "at": crossing.at.isoformat(),
            "kind": crossing.kind.value,
            "confidence": float(crossing.confidence),
            "without_new": float(crossing.without_new),
            "new": [list(signal) for signal in crossing.new],
            "enough": crossing.enough,
            "loss": None if crossing.loss is None else float(crossing.loss),
        },
    }


def _segment_from(body: Mapping[str, Any]) -> SegmentCrossing:
    raw = body["crossing"]
    try:
        return SegmentCrossing(
            word=str(body["word"]),
            number=int(body["number"]),
            started_at=_moment(body["started_at"]),
            ended_at=_moment(body["ended_at"]),
            answer=Answer(body["answer"]),
            done_before=int(body["done_before"]),
            crossing=None
            if raw is None
            else Crossing(
                at=_moment(raw["at"]),
                kind=Kind(raw["kind"]),
                confidence=float(raw["confidence"]),
                without_new=float(raw["without_new"]),
                new=tuple(tuple(str(part) for part in signal) for signal in raw["new"]),
                enough=_flag(raw["enough"]),
                loss=None if raw["loss"] is None else float(raw["loss"]),
            ),
        )
    except WeightsError as exc:
        raise CrossingDocumentError(f"segment is not valid: {exc}") from exc


def _moment(value: Any) -> datetime:
    moment = datetime.fromisoformat(value)
    if moment.utcoffset() is None:
        raise ValueError("a moment must carry its local offset")
    return moment


def _flag(value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError("enough must be true or false")
    return value


__all__ = ["CROSSING_SCHEMA", "CrossingDocumentError", "decode_day", "encode_day"]
