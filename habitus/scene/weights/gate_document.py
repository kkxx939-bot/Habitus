"""提醒表记录的落盘形状（v2）：一条 lane 一天一份规范 JSON（``foundation.integrity.canonical_json``：键排序、紧凑、不转义中文）。

时刻写成带时差的 ISO 字符串，日子写成 ISO 字符串，答案、归类、结果写成它们的中文原样；每件事的门禁状态写成
``{"muted_until": null | "YYYY-MM-DD", "offset": float}``。只认当前这一版（``GATE_SCHEMA = "habitus.scene.gate/v2"``），
旧版（含 v1）直接拒（存储 ``latest()`` 自动跳过旧版、从极简门禁起步表重新开始）。读的时候按"版本 → 字段 → lane 和日子与
文件名一致 → 重新编码和原文逐字节相同"查。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

from habitus.foundation.integrity import CanonicalSerializationError, canonical_json
from habitus.scene.weights.gate_day import GateDay, GateEntry
from habitus.scene.weights.gate_model import Bucket, GateTable, Result, WordGate
from habitus.scene.weights.model import Answer

GATE_SCHEMA = "habitus.scene.gate/v2"


class GateDocumentError(ValueError):
    """提醒表记录文件和我们自己写出的形状对不上。"""


def encode_day(record: GateDay) -> str:
    body = {
        "schema": GATE_SCHEMA,
        "lane": record.lane,
        "day": record.day,
        "table_through": record.table_through,
        "previous": record.previous,
        "line": float(record.line),
        "said_digest": record.said_digest,
        "segments": [_segment(item) for item in record.segments],
        "table": _table(record.table),
    }
    try:
        return canonical_json(body)
    except CanonicalSerializationError as exc:
        raise GateDocumentError(f"gate record cannot be encoded: {exc}") from exc


def decode_day(text: str, *, lane: str, day: date) -> GateDay:
    """``lane``、``day`` 是文件名说的那一条 lane、那一天；文件里写的必须和它们一致。"""

    try:
        payload = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise GateDocumentError(f"gate record is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise GateDocumentError("gate record must be a JSON object")
    schema = payload.get("schema")
    if schema != GATE_SCHEMA:
        raise GateDocumentError(f"gate record has an unsupported schema: {schema!r}")
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list):
        raise GateDocumentError("gate record segments must be a list")
    try:
        previous = payload["previous"]
        said_digest = payload["said_digest"]
        if not isinstance(said_digest, str):
            raise TypeError("said_digest must be a string")
        record = GateDay(
            lane=str(payload["lane"]),
            day=date.fromisoformat(payload["day"]),
            table_through=date.fromisoformat(payload["table_through"]),
            previous=None if previous is None else date.fromisoformat(previous),
            line=_strict_float(payload["line"], "line"),
            segments=tuple(_segment_from(item) for item in raw_segments),
            table=_table_from(payload["table"]),
            said_digest=said_digest,
        )
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise GateDocumentError(f"gate record is not valid: {exc}") from exc
    if record.lane != lane or record.day != day:
        raise GateDocumentError(
            f"gate record is for lane {record.lane!r} on {record.day}, not the file's {lane!r} {day}"
        )
    if encode_day(record) != text:
        raise GateDocumentError("gate record is not in canonical form")
    return record


def _strict_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    return float(value)


def _segment(item: GateEntry) -> dict[str, Any]:
    return {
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
        "said_after_start": item.said_after_start,
    }


def _table(table: GateTable) -> dict[str, Any]:
    return {
        "target": float(table.target),
        "line": float(table.line),
        "words": {
            word: {
                "offset": float(state.offset),
                "muted_until": None if state.muted_until is None else state.muted_until.isoformat(),
            }
            for word, state in table.words.items()
        },
    }


def _segment_from(body: Mapping[str, Any]) -> GateEntry:
    result_raw, reached_at, confidence, before = body["result"], body["reached_at"], body["confidence"], body["before"]
    number = body["number"]
    if isinstance(number, bool) or not isinstance(number, int):
        raise TypeError("segment number must be an integer")
    return GateEntry(
        word=str(body["word"]),
        number=number,
        opened_at=_moment(body["opened_at"]),
        ended_at=_moment(body["ended_at"]),
        answer=Answer(body["answer"]),
        said=_flag(body["said"]),
        bucket=Bucket(body["bucket"]),
        counted=_flag(body["counted"]),
        result=None if result_raw is None else Result(result_raw),
        reached_at=None if reached_at is None else _moment(reached_at),
        confidence=None if confidence is None else _strict_float(confidence, "confidence"),
        before=None if before is None else _flag(before),
        said_after_start=_flag(body["said_after_start"]),
    )


def _table_from(body: Mapping[str, Any]) -> GateTable:
    words: dict[str, WordGate] = {}
    for word, state in body["words"].items():
        if not isinstance(state, Mapping):
            raise TypeError("word gate state must be a mapping")
        offset = _strict_float(state["offset"], "offset")
        muted_raw = state["muted_until"]
        muted = None if muted_raw is None else date.fromisoformat(muted_raw)
        words[str(word)] = WordGate(offset=offset, muted_until=muted)
    return GateTable(
        target=_strict_float(body["target"], "target"),
        line=_strict_float(body["line"], "line"),
        words=words,
    )


def _moment(value: Any) -> datetime:
    moment = datetime.fromisoformat(value)
    if moment.utcoffset() is None:
        raise ValueError("a moment must carry its local offset")
    return moment


def _flag(value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError("said, counted, before and said_after_start must be true or false")
    return value


__all__ = ["GATE_SCHEMA", "GateDocumentError", "decode_day", "encode_day"]
