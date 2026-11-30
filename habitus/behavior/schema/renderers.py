"""把已经校验完成的领域字段确定性渲染为人类可读的 L2 正文。

正文只呈现语义面与一行数字面摘要；system（溯源）角色不进正文，只存在于末尾结构块。
守卫测试保证每个非 system 字段都出现在渲染结果里。例外是词编号：``kind_token`` 与记下的内容里指向的词都是统计用的
编号，正文不写它们（裁定 19）。
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from habitus.behavior.model import BehaviorKind

_STATUS_TEXT = {
    "ongoing": "还在进行",
    "completed": "做完了",
    "interrupted": "被打断",
    "abandoned": "放弃了",
}
_BASIS_TEXT = {
    "observed": "看到了",
    "inferred": "推断的",
    "observation_lost": "之后没看到",
}


def render_markdown(kind: BehaviorKind, payload: Mapping[str, Any]) -> str:
    """同一份字段永远渲染出同一段正文；正文是字段的确定性函数。"""

    if kind is BehaviorKind.OCCURRENCE:
        return _render_occurrence(payload)
    return _render_gap(payload)


_RENDERED_STEPS_HEAD = 20
_RENDERED_STEPS_TAIL = 5


_PROMPTER_TEXT = {"system": "系统提醒了他", "host_agent": "宿主助手先通知了他", "self": "他自己"}


def _render_occurrence(payload: Mapping[str, Any]) -> str:
    status_text = _STATUS_TEXT[payload["status"]]
    basis_text = _BASIS_TEXT[payload["status_basis"]]
    lines = [
        f"# {payload['name']}",
        "",
        f"**时间** {_local(payload['started_at'])} — 最后所见 {_local(payload['last_observed_at'])}",
        f"**结束** {status_text}（{basis_text}）",
        f"**首次可知** {_local(payload['onset_available_at'])}" + ("　·　此前被提醒过" if payload["reminded"] else ""),
    ]
    if payload["original_name"] is not None:
        lines.append(f"**原始名** {payload['original_name']}　·　撞车消歧的重复记录，统计不计入")
    if payload["goal"] is not None:
        lines.append(f"**目标** {payload['goal']}")
    if payload["place"] is not None:
        lines.append(f"**地点** {payload['place']}")
    if payload.get("prompted_by") is not None:
        prompter = payload["prompted_by"]
        lines.append(f"**发起** {_PROMPTER_TEXT[prompter]}（{prompter}）")
    lines.extend(["", str(payload["summary"])])
    lines.extend(["", f"**主体** {'、'.join(payload['subjects'])}"])
    if payload["basis"]:
        steps = payload["basis"]
        lines.extend(["", f"## 步骤（共 {len(steps)} 步）"])
        # 正文只是字段的可读投影，字段才是真相：长链只渲染首尾，中间留计数，不把每一步复制一遍撑大文档。
        shown = (
            list(enumerate(steps, start=1))
            if len(steps) <= _RENDERED_STEPS_HEAD + _RENDERED_STEPS_TAIL
            else [
                *list(enumerate(steps, start=1))[:_RENDERED_STEPS_HEAD],
                None,
                *list(enumerate(steps, start=1))[-_RENDERED_STEPS_TAIL:],
            ]
        )
        for item in shown:
            if item is None:
                lines.append(f"…（省略 {len(steps) - _RENDERED_STEPS_HEAD - _RENDERED_STEPS_TAIL} 步）")
                continue
            index, step = item
            lines.append(
                f"{index}. {step['semantics']}"
                f"（{_local_time(step['started_at'])}–{_local_time(step['ended_at'])}，"
                f"可知于 {_local_time(step['available_at'])}）"
            )
    if "contents" in payload:
        lines.extend(_contents(payload["contents"]))
    return "\n".join(lines).rstrip() + "\n"


def _contents(contents: Any) -> list[str]:
    """记下的内容（裁定 117）：原话、一句话、谁提出来的、期限；指向的词是编号，不写。记了、这一轮没有的也写一行。"""

    if not contents:
        return ["", "## 压在他身上的事", "这一轮没有。"]
    lines = ["", f"## 压在他身上的事（共 {len(contents)} 条）"]
    for index, entry in enumerate(contents, start=1):
        deadline = "" if entry["deadline"] is None else f"，期限「{entry['deadline']}」"
        lines.append(f"{index}. {entry['text']}（{entry['raised_by']}{deadline}）")
        lines.append(f"   原话「{entry['quote']}」")
    return lines


_GAP_TEXT = {
    "未观测": "这段时间我们不知道发生了什么。",
    "没读懂": "这段时间观测到了内容，但没能读懂。",
    "错误": "这段时间观测到了内容，但系统出了问题没读成。",
}


def _render_gap(payload: Mapping[str, Any]) -> str:
    lines = [
        f"# {payload['gap_kind']}",
        "",
        f"**时段** {_local(payload['started_at'])} — {_local(payload['ended_at'])}",
        "",
        _GAP_TEXT[payload["gap_kind"]],
    ]
    return "\n".join(lines).rstrip() + "\n"


def _local(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def _local_time(value: datetime) -> str:
    return value.strftime("%H:%M:%S")


__all__ = ["render_markdown"]
