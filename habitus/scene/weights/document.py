"""权重表的落盘形状：一条 lane 一代一份规范 JSON（``foundation.integrity.canonical_json``：键排序、紧凑、不转义中文）。

信息是字符串元组，写成列表；以信息为键的权重、在场计数写成按信息排好的 ``[信息, 值]`` 列表；日子写成 ISO 字符串；
全段经验贝叶斯尾生存曲线写成按时段桶从 0 到 B−1 排好的浮点列表 ``survival`` / ``survival_repeat``。
只认当前这一版（``SCHEMA = "habitus.scene.weights/v3"``），别的版本（含 v1 / v2）直接拒（表每代整张重写，不迁移）。
读的时候按"版本 → 字段 → lane 和日子与文件名一致 → 重新编码和原文逐字节相同"查，哪一步不对都是坏文件，不做"尽力解析"。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from typing import Any

from habitus.foundation.integrity import CanonicalSerializationError, canonical_json
from habitus.scene.weights.model import WeightsError, WeightTable, WordEntry

SCHEMA = "habitus.scene.weights/v3"


class WeightDocumentError(ValueError):
    """权重表文件和我们自己写出的形状对不上。"""


def encode_table(table: WeightTable) -> str:
    body = {
        "schema": SCHEMA,
        "lane": table.lane,
        "through": table.through,
        "l2": float(table.l2),
        "bias_l2": float(table.bias_l2),
        "decay_gamma": float(table.decay_gamma),
        "ccd_sweeps": table.ccd_sweeps,
        "survival_buckets": table.survival_buckets,
        "survival_beta": float(table.survival_beta),
        "words": {word: _entry(entry) for word, entry in table.words.items()},
    }
    try:
        return canonical_json(body)
    except CanonicalSerializationError as exc:
        raise WeightDocumentError(f"weight table cannot be encoded: {exc}") from exc


def decode_table(text: str, *, lane: str, through: date) -> WeightTable:
    """``lane``、``through`` 是文件名说的那一条 lane、那一天；文件里写的必须和它们一致。"""

    try:
        payload = json.loads(text)
    except (ValueError, RecursionError) as exc:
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
            l2=_strict_float(payload["l2"], "l2"),
            bias_l2=_strict_float(payload["bias_l2"], "bias_l2"),
            decay_gamma=_strict_float(payload["decay_gamma"], "decay_gamma"),
            ccd_sweeps=_strict_int(payload["ccd_sweeps"], "ccd_sweeps"),
            survival_buckets=_strict_int(payload["survival_buckets"], "survival_buckets"),
            survival_beta=_strict_float(payload["survival_beta"], "survival_beta"),
            words={str(word): _entry_from(str(word), body) for word, body in payload["words"].items()},
        )
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise WeightDocumentError(f"weight table is not valid: {exc}") from exc
    if table.lane != lane or table.through != through:
        raise WeightDocumentError(
            f"weight table is for lane {table.lane!r} through {table.through}, not the file's {lane!r} {through}"
        )
    if encode_table(table) != text:
        raise WeightDocumentError("weight table is not in canonical form")
    return table


def _strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _strict_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    return float(value)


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
        "survival": [float(value) for value in entry.survival],
        "survival_repeat": [float(value) for value in entry.survival_repeat],
    }


def _entry_from(word: str, body: Mapping[str, Any]) -> WordEntry:
    try:
        return WordEntry(
            word=word,
            bias=_strict_float(body["bias"], "bias"),
            weights={
                tuple(str(part) for part in signal): _strict_float(value, "weight")
                for signal, value in body["weights"]
            },
            presence={
                tuple(str(part) for part in signal): (
                    _strict_int(seen, "seen"),
                    _strict_int(done, "done"),
                )
                for signal, (seen, done) in body["presence"]
            },
            natural_count=_strict_int(body["natural_count"], "natural_count"),
            usual_per_day=_strict_float(body["usual_per_day"], "usual_per_day"),
            last_day=_day(body["last_day"]),
            recent_days=tuple(date.fromisoformat(day) for day in body["recent_days"]),
            first_natural=_day(body["first_natural"]),
            survival=tuple(_strict_float(value, "survival") for value in body["survival"]),
            survival_repeat=tuple(_strict_float(value, "survival_repeat") for value in body["survival_repeat"]),
        )
    except WeightsError as exc:
        raise WeightDocumentError(f"word {word!r} is not valid: {exc}") from exc


def _day(value: Any) -> date | None:
    return None if value is None else date.fromisoformat(value)


__all__ = ["SCHEMA", "WeightDocumentError", "decode_table", "encode_table"]
