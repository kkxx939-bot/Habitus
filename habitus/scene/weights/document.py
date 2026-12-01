"""权重表的落盘形状：一条 lane 一代一份规范 JSON（``foundation.integrity.canonical_json``：键排序、紧凑、不转义中文）。

信息是字符串元组，写成列表；以信息为键的权重、在场计数写成按信息排好的 ``[信息, 值]`` 列表；日子写成 ISO 字符串。
"今天过了多少"的边界写成按分位从小到大的 ``[信息, 小时]`` 列表，没有边界是 ``null``（裁定 125）。
只认当前这一版（``SCHEMA``），别的版本直接拒（表每代整张重写，不迁移）。读的时候按"版本 → 字段 → lane 和日子与文件名一致 →
重新编码和原文逐字节相同"查，哪一步不对都是坏文件，不做"尽力解析"。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from typing import Any

from habitus.foundation.integrity import CanonicalSerializationError, canonical_json
from habitus.scene.weights.model import DayProgressBounds, WeightsError, WeightTable, WordEntry

SCHEMA = "habitus.scene.weights/v2"


class WeightDocumentError(ValueError):
    """权重表文件和我们自己写出的形状对不上。"""


def encode_table(table: WeightTable) -> str:
    body = {
        "schema": SCHEMA,
        "lane": table.lane,
        "through": table.through,
        "step": float(table.step),
        "passes": table.passes,
        "words": {word: _entry(entry) for word, entry in table.words.items()},
        "day_progress_bounds": _bounds(table.day_progress_bounds),
    }
    try:
        return canonical_json(body)
    except CanonicalSerializationError as exc:
        raise WeightDocumentError(f"weight table cannot be encoded: {exc}") from exc


def decode_table(text: str, *, lane: str, through: date) -> WeightTable:
    """``lane``、``through`` 是文件名说的那一条 lane、那一天；文件里写的必须和它们一致。"""

    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise WeightDocumentError(f"weight table is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise WeightDocumentError("weight table must be a JSON object")
    schema = payload.get("schema")
    if schema != SCHEMA:
        raise WeightDocumentError(f"weight table has an unsupported schema: {schema!r}")
    try:
        table = WeightTable(
            lane=str(payload["lane"]),
            through=date.fromisoformat(payload["through"]),
            step=float(payload["step"]),
            passes=int(payload["passes"]),
            words={str(word): _entry_from(str(word), body) for word, body in payload["words"].items()},
            day_progress_bounds=_bounds_from(payload["day_progress_bounds"]),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise WeightDocumentError(f"weight table is not valid: {exc}") from exc
    if table.lane != lane or table.through != through:
        raise WeightDocumentError(
            f"weight table is for lane {table.lane!r} through {table.through}, not the file's {lane!r} {through}"
        )
    if encode_table(table) != text:
        raise WeightDocumentError("weight table is not in canonical form")
    return table


def _entry(entry: WordEntry) -> dict[str, Any]:
    return {
        "bias": float(entry.bias),
        "weights": [[list(signal), float(value)] for signal, value in sorted(entry.weights.items())],
        "presence": [[list(signal), list(count)] for signal, count in sorted(entry.presence.items())],
        "natural_count": entry.natural_count,
        "usual_per_day": float(entry.usual_per_day),
        "last_day": entry.last_day,
        "recent_days": list(entry.recent_days),
        "first_natural": entry.first_natural,
    }


def _entry_from(word: str, body: Mapping[str, Any]) -> WordEntry:
    try:
        return WordEntry(
            word=word,
            bias=float(body["bias"]),
            weights={tuple(str(part) for part in signal): float(value) for signal, value in body["weights"]},
            presence={
                tuple(str(part) for part in signal): (int(seen), int(done)) for signal, (seen, done) in body["presence"]
            },
            natural_count=int(body["natural_count"]),
            usual_per_day=float(body["usual_per_day"]),
            last_day=_day(body["last_day"]),
            recent_days=tuple(date.fromisoformat(day) for day in body["recent_days"]),
            first_natural=_day(body["first_natural"]),
        )
    except WeightsError as exc:
        raise WeightDocumentError(f"word {word!r} is not valid: {exc}") from exc


def _bounds(bounds: DayProgressBounds | None) -> list[Any] | None:
    return None if bounds is None else [[list(signal), float(hours)] for signal, hours in bounds]


def _bounds_from(value: Any) -> DayProgressBounds | None:
    if value is None:
        return None
    return tuple((tuple(str(part) for part in signal), float(hours)) for signal, hours in value)


def _day(value: Any) -> date | None:
    return None if value is None else date.fromisoformat(value)


__all__ = ["SCHEMA", "WeightDocumentError", "decode_table", "encode_table"]
