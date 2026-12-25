"""提醒表记录的落盘形状（裁定 128）：一条 lane 一天一份规范 JSON（``foundation.integrity.canonical_json``：键排序、紧凑、
不转义中文）。

时刻写成带时差的 ISO 字符串，日子写成 ISO 字符串，答案、归类、结果、状态写成它们的中文原样。只认当前这一版
（``GATE_SCHEMA``），别的版本直接拒。读的时候按"版本 → 字段 → lane 和日子与文件名一致 → 重新编码和原文逐字节相同"查。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

from habitus.foundation.integrity import CanonicalSerializationError, canonical_json
from habitus.scene.weights.gate_day import GateDay, GateEntry
from habitus.scene.weights.gate_model import Bucket, GateTable, Mode, Result, WordGate
from habitus.scene.weights.model import Answer

GATE_SCHEMA = "habitus.scene.gate/v1"


class GateDocumentError(ValueError):
    """提醒表记录文件和我们自己写出的形状对不上。"""


def encode_day(record: GateDay) -> str:
    return _encode_day(record, include_after_start=True)


def _encode_day(record: GateDay, *, include_after_start: bool) -> str:
    body = {
        "schema": GATE_SCHEMA,
        "lane": record.lane,
        "day": record.day,
        "table_through": record.table_through,
        "previous": record.previous,
        "line": float(record.line),
        "segments": [_segment(item, include_after_start=include_after_start) for item in record.segments],
        "table": _table(record.table),
    }
    try:
        return canonical_json(body)
    except CanonicalSerializationError as exc:
        raise GateDocumentError(f"gate record cannot be encoded: {exc}") from exc


def decode_day(text: str, *, lane: str, day: date) -> GateDay:
    """``lane``、``day`` 是文件名说的那一条 lane、那一天；文件里写的必须和它们一致。兼容缺 ``said_after_start`` 的旧盘文件。"""

    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise GateDocumentError(f"gate record is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise GateDocumentError("gate record must be a JSON object")
    schema = payload.get("schema")
    if schema != GATE_SCHEMA:
        raise GateDocumentError(f"gate record has an unsupported schema: {schema!r}")
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list):
        raise GateDocumentError("gate record segments must be a list")
    legacy = bool(raw_segments) and all(
        isinstance(item, dict) and "said_after_start" not in item for item in raw_segments
    )
    try:
        previous = payload["previous"]
        record = GateDay(
            lane=str(payload["lane"]),
            day=date.fromisoformat(payload["day"]),
            table_through=date.fromisoformat(payload["table_through"]),
            previous=None if previous is None else date.fromisoformat(previous),
            line=float(payload["line"]),
            segments=tuple(_segment_from(item, legacy=legacy) for item in raw_segments),
            table=_table_from(payload["table"]),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise GateDocumentError(f"gate record is not valid: {exc}") from exc
    if record.lane != lane or record.day != day:
        raise GateDocumentError(
            f"gate record is for lane {record.lane!r} on {record.day}, not the file's {lane!r} {day}"
        )
    if _encode_day(record, include_after_start=not legacy) != text:
        raise GateDocumentError("gate record is not in canonical form")
    return record


def _segment(item: GateEntry, *, include_after_start: bool = True) -> dict[str, Any]:
    encoded: dict[str, Any] = {
        "word": item.word,
        "number": item.number,
        "opened_at": item.opened_at.isoformat(),
        "ended_at": item.ended_at.isoformat(),
        "answer": item.answer.value,
        "said": item.said,
        "bucket": item.bucket.value,
        "counted": item.counted,
        "result": None if item.result is None else item.result.value,
        "reached_at": None if item.reached_at is None else item.reached_at.isoformat(),
        "confidence": None if item.confidence is None else float(item.confidence),
        "before": item.before,
    }
    if include_after_start:
        encoded["said_after_start"] = item.said_after_start
    return encoded


def _table(table: GateTable) -> dict[str, Any]:
    return {
        "target": float(table.target),
        "line": float(table.line),
        "words": {
            word: {"mode": state.mode.value, "misses": state.misses, "hits": state.hits}
            for word, state in table.words.items()
        },
    }


def _legacy_after_start(said: bool, answer: Answer, result: Result | None) -> bool:
    """兼容旧盘文件缺 ``said_after_start`` 栏时的回退口径。"""

    return said and answer is Answer.DONE and result is Result.UNCOUNTED


def _segment_from(body: Mapping[str, Any], *, legacy: bool = False) -> GateEntry:
    result_raw, reached_at, confidence, before = body["result"], body["reached_at"], body["confidence"], body["before"]
    answer = Answer(body["answer"])
    said = _flag(body["said"])
    result = None if result_raw is None else Result(result_raw)
    after_start = _legacy_after_start(said, answer, result) if legacy else _flag(body["said_after_start"])
    return GateEntry(
        word=str(body["word"]),
        number=int(body["number"]),
        opened_at=_moment(body["opened_at"]),
        ended_at=_moment(body["ended_at"]),
        answer=answer,
        said=said,
        bucket=Bucket(body["bucket"]),
        counted=_flag(body["counted"]),
        result=result,
        reached_at=None if reached_at is None else _moment(reached_at),
        confidence=None if confidence is None else float(confidence),
        before=None if before is None else _flag(before),
        said_after_start=after_start,
    )


def _table_from(body: Mapping[str, Any]) -> GateTable:
    return GateTable(
        target=float(body["target"]),
        line=float(body["line"]),
        words={
            str(word): WordGate(mode=Mode(state["mode"]), misses=int(state["misses"]), hits=int(state["hits"]))
            for word, state in body["words"].items()
        },
    )


def _moment(value: Any) -> datetime:
    moment = datetime.fromisoformat(value)
    if moment.utcoffset() is None:
        raise ValueError("a moment must carry its local offset")
    return moment


def _flag(value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError("said, counted and before must be true or false")
    return value


__all__ = ["GATE_SCHEMA", "GateDocumentError", "decode_day", "encode_day"]
