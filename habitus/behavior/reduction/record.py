"""判断存储记录的归约侧只读视图。

存储的线格式是字典（见 ``behavior.fusion.derivation.judgement_payload``）；归约把它解析成带
真正时间对象的不可变值，之后的全部机械规则只面对这个视图。解析即校验：字段缺失或时间格式不对
说明有人绕过融合层写了存储，立即失败优于带病归约。

时间的两种约定在这里显式分开（与融合层同一纪律）："何时成立/何时可知"是 UTC 时刻
（``evidence_ready_at``），"行为何时发生"是带本地偏移的时刻（``started_at`` /
``last_observed_at``）——后者解析后原样保留偏移，归约在物化 payload 时才做唯一一次换算。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from habitus.behavior.reduction.errors import BehaviorReductionError
from habitus.foundation.integrity import canonical_digest


def _text(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise BehaviorReductionError(f"judgement record field {key} must be non-empty text")
    return value


def _optional_text(record: Mapping[str, Any], key: str) -> str | None:
    value = record.get(key)
    if value is not None and not isinstance(value, str):
        raise BehaviorReductionError(f"judgement record field {key} must be text or null")
    return value


def _texts(record: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = record.get(key)
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise BehaviorReductionError(f"judgement record field {key} must be an array")
    resolved = tuple(value)
    if any(not isinstance(item, str) or not item for item in resolved):
        raise BehaviorReductionError(f"judgement record field {key} must contain non-empty text")
    return resolved


def _instant(record: Mapping[str, Any], key: str) -> datetime:
    """UTC 时刻（"我们什么时候知道的"）；存储写成 ``...Z``。"""

    raw = _text(record, key)
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise BehaviorReductionError(f"judgement record field {key} is not a timestamp") from exc
    if parsed.utcoffset() is None:
        raise BehaviorReductionError(f"judgement record field {key} must be timezone-aware")
    return parsed


def _local(record: Mapping[str, Any], key: str) -> datetime:
    """行为时刻；存储保留本地偏移，这里原样还原、不折 UTC。

    零偏移与树的裁定同口径在门口现形（+00:00 = 上游折 UTC 的事故信号）——放行的话会在
    stage/publish 最深处才被树硬拒，把点故障放大成整轮失败。
    """

    raw = _text(record, key)
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise BehaviorReductionError(f"judgement record field {key} is not a timestamp") from exc
    offset = parsed.utcoffset()
    if offset is None or not offset:
        raise BehaviorReductionError(f"judgement record field {key} must carry a non-zero local offset")
    return parsed


def _contents(record: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...] | None:
    """形状与文字规矩由判断存储读时校过；这里只认 null 或对象数组，原样带到落树。"""

    value = record.get("contents")
    if value is None:
        return None
    if (
        isinstance(value, str | bytes)
        or not isinstance(value, Sequence)
        or any(not isinstance(item, Mapping) for item in value)
    ):
        raise BehaviorReductionError("judgement record field contents must be null or an array of objects")
    return tuple(dict(item) for item in value)


@dataclass(frozen=True)
class ReducibleJudgement:
    """一条待归约的判断；字段语义与耐久记录一致，只是类型换成了可计算的值。

    一条可读判断归约成一条 occurrence，一条空判断归约成一段空白——判断之间不互相指向，没有并链。
    """

    judgement_id: str
    evidence_ready_at: datetime
    started_at: datetime
    last_observed_at: datetime
    observation_ids: tuple[str, ...]
    source_refs: tuple[str, ...]
    subjects: tuple[str, ...]
    behavior: str | None
    goal: str | None
    summary: str | None
    basis: tuple[tuple[str, tuple[str, ...]], ...]
    status: str | None
    status_basis: str | None
    fusion_version: str
    #: 判断上带着的选词结果（会话 lane 带、物理 lane 不带）：带着的归约直接落，没带的在归约里选（裁定 101）。
    kind_token: str | None = None
    #: 判断上记下的内容（裁定 117，只记不用）：每条一个五格字典；None 是没记。落树时照抄进事件的 ``contents``。
    contents: tuple[Mapping[str, Any], ...] | None = None

    @property
    def is_readable(self) -> bool:
        return self.behavior is not None

    @property
    def order_key(self) -> tuple[datetime, str]:
        """落树顺序：行为时刻优先、身份定序。"""

        return (self.started_at, self.judgement_id)

    @property
    def chain_digest(self) -> str:
        """它归约成的那个节点在消费账本与树上的身份（字段名 ``chain_digest``）：所消费判断身份集合的摘要。"""

        return canonical_digest({"judgement_ids": [self.judgement_id]})


def parse_judgement_record(record: Mapping[str, Any]) -> ReducibleJudgement:
    if not isinstance(record, Mapping):
        raise BehaviorReductionError("judgement record must be a mapping")
    basis_raw = record.get("basis")
    if isinstance(basis_raw, str | bytes) or not isinstance(basis_raw, Sequence):
        raise BehaviorReductionError("judgement record field basis must be an array")
    basis: list[tuple[str, tuple[str, ...]]] = []
    for index, item in enumerate(basis_raw, start=1):
        if not isinstance(item, Mapping):
            raise BehaviorReductionError(f"judgement record basis[{index}] must be a mapping")
        basis.append((_text(item, "semantics"), _texts(item, "observation_ids")))
    subjects_raw = record.get("subjects")
    if isinstance(subjects_raw, str | bytes) or not isinstance(subjects_raw, Sequence):
        raise BehaviorReductionError("judgement record field subjects must be an array")
    subjects = tuple(item for item in subjects_raw if isinstance(item, str) and item)
    if len(subjects) != len(subjects_raw):
        raise BehaviorReductionError("judgement record subjects must contain non-empty text")
    resolved = ReducibleJudgement(
        judgement_id=_text(record, "judgement_id"),
        evidence_ready_at=_instant(record, "evidence_ready_at"),
        started_at=_local(record, "started_at"),
        last_observed_at=_local(record, "last_observed_at"),
        observation_ids=_texts(record, "observation_ids"),
        source_refs=_texts(record, "source_refs"),
        subjects=subjects,
        behavior=_optional_text(record, "behavior"),
        goal=_optional_text(record, "goal"),
        summary=_optional_text(record, "summary"),
        basis=tuple(basis),
        status=_optional_text(record, "status"),
        status_basis=_optional_text(record, "status_basis"),
        fusion_version=_text(record, "fusion_version"),
        kind_token=_optional_text(record, "kind_token"),
        contents=_contents(record),
    )
    # 融合层不变量在门口复核：可读判断必带摘要/状态/主体。缺了说明存储被绕写，
    # 快失败优于让 "None" 之类的字面值一路走进树的正文。
    if resolved.is_readable and (
        resolved.summary is None or resolved.status is None or resolved.status_basis is None or not resolved.subjects
    ):
        raise BehaviorReductionError("a readable judgement record must carry summary, status and subjects")
    return resolved


__all__ = ["ReducibleJudgement", "parse_judgement_record"]
