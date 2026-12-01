"""换代各步原有报告的落盘摘要：只有数、日期与固定文案，进完成标记（``runtime.generation_marks``）、每代报告文件与 span 属性。

各段的报告对象（``RetryReport``、``SceneStepReport``）原样摊成 JSON 能存的字典，不另算什么；语义树的材料（复现）不进摘要。
"""

from __future__ import annotations

import re
from datetime import date
from typing import cast

from habitus.behavior.retry import RetryReport, RetryStage
from habitus.runtime.scene_step import SceneStepReport

#: 只进本地每代报告、不进 span 属性（OTLP）的报告键：信号是给人看的句子，带概念名这类用户派生文字。
LOCAL_ONLY_KEYS = frozenset({"signals"})
#: 失败原因里"模型调不通"后面跟的是异常文字（可能带供应商返回的内容）：span 上只留这个原因码，全文在每代报告里。
#: ``runtime.generation`` 记"模型调不通"用的就是这一句。
UNREACHABLE = "模型调不通"
_UNREACHABLE_DETAIL = re.compile(rf"{re.escape(UNREACHABLE)}: [^）]*")


def reason_code(reason: str | None) -> str:
    """span 上的原因：固定文案与异常类型名原样，"模型调不通: <异常文字>"收成"模型调不通"。"""

    return "" if reason is None else _UNREACHABLE_DETAIL.sub(UNREACHABLE, reason)[:256]


#: 信号逐条进报告，但一段最多留这么多条（报告文件有上限）。
_SIGNALS_KEPT = 200


def pending_by_branch(retry: RetryStage, through: date) -> dict[str, int]:
    """重试收尾开始前各支重试堆里属于这一代（``through`` 及以前）的项数：就近没补回、封口时要丢弃的。"""

    return {branch.name: len(branch.backlog.snapshot(through=through).ids) for branch in retry.branches}


def retry_summary(report: RetryReport) -> dict[str, object]:
    return {
        "taken": report.taken,
        "recovered": report.recovered,
        "unavailable": report.unavailable,
        "invalid": report.invalid,
        "deterministic": report.deterministic,
        "leftover": report.leftover,
        "refused": report.refused,
        "waiting": list(report.waiting),
        "reduction_unreachable": report.reduction_unreachable,
    }


def scene_summary(report: SceneStepReport) -> dict[str, object]:
    return {
        "through": report.through.isoformat(),
        "concepts": report.concepts,
        "signals": list(report.signals[:_SIGNALS_KEPT]),
    }


def kept_errors(retried: object) -> str | None:
    """重试收尾之后仍保持「错误·看不到」、要人看的（裁定 96 第 4 条）：我们自己处理不了的是 bug，内容安全拦下的单独列，格式不合
    再试仍不合的也列出来；都没有是 None。读的是这一代重试收尾那一步报告的重试计数（含模型队列就近试出的）。"""

    if not isinstance(retried, dict):
        return None
    counts = {name: retried.get(name, 0) for name in ("deterministic", "refused", "invalid")}
    if not any(isinstance(value, int) and value for value in counts.values()):
        return None
    return f"处理不了 {counts['deterministic']}，内容安全 {counts['refused']}，格式不合 {counts['invalid']}"


def flatten(value: object, prefix: str = "") -> dict[str, object]:
    """报告摊成 span 属性：嵌套键用点连，列表记条数（短的字符串列表另记一份逗号连起来的），None 不记；``LOCAL_ONLY_KEYS``
    里的键（信号文字）整段跳过。"""

    found: dict[str, object] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            if key in LOCAL_ONLY_KEYS:
                continue  # 带用户派生文字（概念名、关系两端、迁移原因）：只进本地每代报告，不进 span
            found.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list | tuple):
        found[f"{prefix}.count"] = len(value)
        if value and all(isinstance(item, str) for item in value):
            found[prefix] = ",".join(cast(list[str], list(value)))[:1_000]
        elif value and all(isinstance(item, dict) for item in value):
            for index, item in enumerate(value):
                found.update(flatten(item, f"{prefix}.{index}"))
    elif value is not None:
        found[prefix] = value
    return found


__all__ = [
    "LOCAL_ONLY_KEYS",
    "UNREACHABLE",
    "flatten",
    "reason_code",
    "kept_errors",
    "pending_by_branch",
    "retry_summary",
    "scene_summary",
]
