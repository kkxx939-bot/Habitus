"""把封口的判断物化成行为树 payload：一条可读判断一条 occurrence，一条空判断一段空白。

纯函数、零发明：语义逐字来自判断；时间在这里做唯一一次换算（本地+偏移进树，树内与读侧零换算）。
产出为 JSON 可序列化的字典（时间全部是 ISO 字符串）：同一份 payload 既直接过 schema 校验，也
能逐字节写进 staged 检查点，这是崩溃重试逐字节重放的前提。

取数规则：goal 与 basis 的空非空互不约束；basis 每步的时间从观测物化：起止取覆盖观测 ``occurred_at`` 的最小/最大（按各自的本地偏移
还原），``available_at`` 取覆盖观测的最大值、用末观测的偏移表达；判断存储会释放，这些时间必须在此自足。
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

from habitus.behavior.model import BehaviorAddress
from habitus.behavior.observation import BehaviorObservation
from habitus.behavior.reduction.errors import BehaviorReductionError
from habitus.behavior.reduction.record import ReducibleJudgement
from habitus.behavior.schema.vocabulary import ERROR_GAP, UNREADABLE_GAP

REDUCTION_VERSION = "behavior_reduction_v1"

UNREADABLE_GAP_KIND = UNREADABLE_GAP
UNOBSERVED_GAP_KIND = "未观测"
ERROR_GAP_KIND = ERROR_GAP
# 空判断上写着这个依据的，是上游说"这段时间没在看"（物理 lane 的覆盖时段），不是看了没读懂。
_UNOBSERVED_BASIS = "unobserved"
# 空判断上写着这个依据的，是系统出了问题没读成（裁定 94），不是模型读了给不出结论。
ERROR_BASIS = "error"


def gap_kind_of(record: ReducibleJudgement) -> str:
    """一条空判断落成哪种空白：上游说没在看的是「未观测」，系统出了问题的是「错误」，其余是「没读懂」。"""

    if record.status_basis == _UNOBSERVED_BASIS:
        return UNOBSERVED_GAP_KIND
    return ERROR_GAP_KIND if record.status_basis == ERROR_BASIS else UNREADABLE_GAP_KIND


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="microseconds")


def occurrence_address(record: ReducibleJudgement, name: str) -> BehaviorAddress:
    """一条可读判断在树上的地址；撞车消歧时以后缀名重算。"""

    started_at = record.started_at
    return BehaviorAddress.occurrence(started_at.date(), name, started_at)


def occurrence_payload(
    record: ReducibleJudgement,
    *,
    name: str,
    original_name: str | None,
    kind_token: str,
    observations: Mapping[str, BehaviorObservation],
    reminded: bool = False,
    prompted_by: str | None = None,
) -> dict[str, Any]:
    """一条可读判断的 occurrence payload。``name`` 已含可能的消歧后缀；``reminded`` 是调用方在 stage 之前
    对着预测层账本查好的"开始前有没有被提醒过"（本层对预测层零知识，只收一个布尔）。``prompted_by`` 是谁发起的
    （裁定 54）；不知道是 None、不写这个字段。系统提醒过的就是 system。"""

    if record.behavior is None or record.status is None or record.status_basis is None or record.summary is None:
        raise BehaviorReductionError("an occurrence chain must be built from readable judgements")
    # "何时可知"存储为 UTC；进树换算成行为开始时刻的本地偏移——occurrence 上只有一种时间约定。
    onset = record.evidence_ready_at.astimezone(record.started_at.tzinfo)
    basis = [_basis_step(semantics, observation_ids, observations) for semantics, observation_ids in record.basis]
    # 溯源只留节点身份：原料在发布后即释放，逐条观测 id 只会是死引用
    return {
        "occurred_on": record.started_at.date().isoformat(),
        "name": name,
        "started_at": _iso(record.started_at),
        "kind_token": kind_token,
        "status": record.status,
        "status_basis": record.status_basis,
        "last_observed_at": _iso(record.last_observed_at),
        "onset_available_at": _iso(onset),
        # 开始前窗口内是否提醒过：由 runner 经组合根注入的端口查预测层账本，在 stage 前定格。
        "reminded": bool(reminded),
        "goal": record.goal,
        "summary": record.summary,
        # 共同行动的人都保住，按首次出现的顺序、不重复。
        "subjects": list(dict.fromkeys(record.subjects)),
        # 上游契约缺口：place 等观测侧提供后由此填入。
        "place": None,
        "original_name": original_name,
        "basis": basis,
        **({"prompted_by": "system" if reminded else prompted_by} if (reminded or prompted_by is not None) else {}),
        # 记下的内容（裁定 117）：没记的不写这个字段（旧事件、物理一支、通知轮同样不写），记了、这一轮没有的写空数组
        **({"contents": [dict(item) for item in record.contents]} if record.contents is not None else {}),
        "chain_digest": record.chain_digest,
        "fusion_version": record.fusion_version,
        "reduction_version": REDUCTION_VERSION,
    }


def gap_payload(record: ReducibleJudgement, *, chain_digest: str) -> dict[str, Any]:
    """一段观测空白（没读懂或未观测）；字段逐字来自那条空判断，起止同刻是合法的单观测段。

    ``chain_digest`` 是消费账本里这段空白的条目身份（同刻合并时由合并后的判断集合派生）。
    """

    if record.is_readable:
        raise BehaviorReductionError("a gap payload must be built from an unreadable judgement")
    return {
        "occurred_on": record.started_at.date().isoformat(),
        "gap_kind": gap_kind_of(record),
        "started_at": _iso(record.started_at),
        "ended_at": _iso(record.last_observed_at),
        "chain_digest": chain_digest,
        "reduction_version": REDUCTION_VERSION,
    }


def _basis_step(
    semantics: str,
    observation_ids: tuple[str, ...],
    observations: Mapping[str, BehaviorObservation],
) -> dict[str, Any]:
    resolved: list[BehaviorObservation] = []
    for observation_id in observation_ids:
        observation = observations.get(observation_id)
        if observation is None:
            raise BehaviorReductionError(
                f"basis step references an observation that is no longer stored: {observation_id}"
            )
        resolved.append(observation)
    first = min(resolved, key=lambda item: (item.occurred_at, item.observation_id))
    last = max(resolved, key=lambda item: (item.occurred_at, item.observation_id))
    available = max(item.available_at for item in resolved)
    last_offset = timezone(timedelta(minutes=last.utc_offset_minutes))
    return {
        "semantics": semantics,
        "started_at": _iso(first.local_occurred_at),
        "ended_at": _iso(last.local_occurred_at),
        "available_at": _iso(available.astimezone(last_offset)),
    }


__all__ = [
    "REDUCTION_VERSION",
    "UNOBSERVED_GAP_KIND",
    "ERROR_BASIS",
    "ERROR_GAP_KIND",
    "UNREADABLE_GAP_KIND",
    "gap_kind_of",
    "gap_payload",
    "occurrence_address",
    "occurrence_payload",
]
