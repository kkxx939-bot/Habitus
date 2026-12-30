"""提醒表记录的落盘形状（v2）：一条 lane 一天一份规范 JSON（``foundation.integrity.canonical_json``：键排序、紧凑、不转义中文）。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

from habitus.foundation.integrity import CanonicalSerializationError, canonical_digest, canonical_json
from habitus.scene.weights.gate_day import GateDay, GateEntry, GateReplayState
from habitus.scene.weights.gate_model import Bucket, GateTable, Result, WordGate
from habitus.scene.weights.model import Answer

GATE_SCHEMA = "habitus.scene.gate/v2"
REPLAY_SCHEMA = "habitus.scene.gate_replay/v1"


class GateDocumentError(ValueError):
    """提醒表记录文件和我们自己写出的形状对不上。"""


def _encode_body(record: GateDay, *, include_previous_digest: bool) -> str:
    body: dict[str, Any] = {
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
    if include_previous_digest:
        body["previous_digest"] = record.previous_digest
    if record.carried_input is not None:
        body["carried_input"] = _table(record.carried_input)
        body["bypassed_digest"] = record.bypassed_digest
    if record.evidence_counts is not None:
        body["evidence_counts"] = [record.evidence_counts[0], record.evidence_counts[1]]
    if record.previous_evidence_counts is not None:
        body["previous_evidence_counts"] = [
            record.previous_evidence_counts[0],
            record.previous_evidence_counts[1],
        ]
    try:
        return canonical_json(body)
    except CanonicalSerializationError as exc:
        raise GateDocumentError(f"gate record cannot be encoded: {exc}") from exc


def _validate_carried_digest(record: GateDay) -> None:
    if record.carried_input is not None and canonical_digest(_table(record.carried_input)) != record.previous_digest:
        raise GateDocumentError("carried_input digest does not match previous_digest")


def encode_day(record: GateDay) -> str:
    if record.previous is not None and record.previous_digest is None:
        raise GateDocumentError("non-root gate record requires previous_digest")
    _validate_carried_digest(record)
    return _encode_body(record, include_previous_digest=True)


def _decode_day_record(payload: dict[str, Any], raw_segments: list[Any]) -> tuple[GateDay, bool]:
    has_previous_digest = "previous_digest" in payload
    has_carried = "carried_input" in payload
    has_bypassed = "bypassed_digest" in payload
    if has_carried != has_bypassed:
        raise GateDocumentError("gate record must include carried_input and bypassed_digest together")
    try:
        previous = payload["previous"]
        previous_digest = payload["previous_digest"] if has_previous_digest else None
        if previous_digest is not None and not isinstance(previous_digest, str):
            raise TypeError("previous_digest must be a string or null")
        if has_previous_digest and previous is not None and previous_digest is None:
            raise ValueError("non-root gate record requires previous_digest")
        carried_input = _table_from(payload["carried_input"]) if has_carried else None
        bypassed_digest = payload["bypassed_digest"] if has_bypassed else None
        if has_bypassed and not isinstance(bypassed_digest, str):
            raise TypeError("bypassed_digest must be a string")
        evidence_counts = (
            _counts_from(payload["evidence_counts"], "evidence_counts") if "evidence_counts" in payload else None
        )
        previous_evidence_counts = (
            _counts_from(payload["previous_evidence_counts"], "previous_evidence_counts")
            if "previous_evidence_counts" in payload
            else None
        )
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
            previous_digest=previous_digest,
            carried_input=carried_input,
            bypassed_digest=bypassed_digest,
            evidence_counts=evidence_counts,
            previous_evidence_counts=previous_evidence_counts,
        )
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise GateDocumentError(f"gate record is not valid: {exc}") from exc
    return record, has_previous_digest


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
    record, has_previous_digest = _decode_day_record(payload, raw_segments)
    if record.lane != lane or record.day != day:
        raise GateDocumentError(
            f"gate record is for lane {record.lane!r} on {record.day}, not the file's {lane!r} {day}"
        )
    _validate_carried_digest(record)
    expected = encode_day(record) if has_previous_digest else _encode_body(record, include_previous_digest=False)
    if expected != text:
        raise GateDocumentError("gate record is not in canonical form")
    return record


def _strict_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    return float(value)


def _counts_from(value: Any, name: str) -> tuple[int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
    ):
        raise TypeError(f"{name} must be a two-integer list")
    return (value[0], value[1])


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


def encode_replay(state: GateReplayState) -> str:
    body: dict[str, Any] = {
        "schema": REPLAY_SCHEMA,
        "lane": state.lane,
        "from_day": state.from_day,
        "base_day": state.base_day,
        "base_table": _table(state.base_table),
        "old_base_table": None if state.old_base_table is None else _table(state.old_base_table),
        "old_from_table": None if state.old_from_table is None else _table(state.old_from_table),
    }
    try:
        return canonical_json(body)
    except CanonicalSerializationError as exc:
        raise GateDocumentError(f"gate replay checkpoint cannot be encoded: {exc}") from exc


def decode_replay(text: str, *, lane: str) -> GateReplayState:
    try:
        payload = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise GateDocumentError(f"gate replay checkpoint is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise GateDocumentError("gate replay checkpoint must be a JSON object")
    schema = payload.get("schema")
    if schema != REPLAY_SCHEMA:
        raise GateDocumentError(f"gate replay checkpoint has an unsupported schema: {schema!r}")
    try:
        base_day_raw = payload["base_day"]
        old_raw = payload["old_base_table"]
        old_from_raw = payload["old_from_table"]
        state = GateReplayState(
            lane=str(payload["lane"]),
            from_day=date.fromisoformat(payload["from_day"]),
            base_day=None if base_day_raw is None else date.fromisoformat(base_day_raw),
            base_table=_table_from(payload["base_table"]),
            old_base_table=None if old_raw is None else _table_from(old_raw),
            old_from_table=None if old_from_raw is None else _table_from(old_from_raw),
        )
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise GateDocumentError(f"gate replay checkpoint is not valid: {exc}") from exc
    if state.lane != lane:
        raise GateDocumentError(f"gate replay checkpoint is for lane {state.lane!r}, not {lane!r}")
    if encode_replay(state) != text:
        raise GateDocumentError("gate replay checkpoint is not in canonical form")
    return state


__all__ = [
    "GATE_SCHEMA",
    "REPLAY_SCHEMA",
    "GateDocumentError",
    "decode_day",
    "decode_replay",
    "encode_day",
    "encode_replay",
]
