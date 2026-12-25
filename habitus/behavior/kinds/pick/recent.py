"""会话 lane 选词【最近的记录】的挑法（裁定 132；跨会话挂上的线程算这场对话的，裁定 132 修订 ④）。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, TypeVar

from habitus.behavior.kinds.ids import ClassId, Lane, is_word, missing_token, pending_token
from habitus.behavior.kinds.model import Vocabulary
from habitus.behavior.kinds.pick.excerpt import head_tail_excerpt, smart_clean_excerpt

_PENDING_TOKENS = frozenset(pending_token(lane) for lane in Lane)
_MISSING_TOKENS = frozenset(missing_token(lane) for lane in Lane)


class Listed(Protocol):
    """读口交回的一条记录里挑选时用到的几样。"""

    @property
    def at(self) -> datetime: ...

    @property
    def conversation(self) -> str: ...

    @property
    def token(self) -> str: ...

    @property
    def thread_id(self) -> str | None: ...


class Displayed(Listed, Protocol):
    """渲染到【最近的记录】里还需要原话摘录与清洗标记。"""

    @property
    def said(self) -> str: ...

    @property
    def cleaned(self) -> bool: ...


R = TypeVar("R", bound=Listed)


def is_mine(past: Listed, conversation: str, bound: frozenset[str]) -> bool:
    """算「这场对话里的」：这场对话自己的，或这场对话已挂上的线程里的（``bound`` 只在 ``active`` 下非空）。"""

    return past.conversation == conversation or (past.thread_id is not None and past.thread_id in bound)


def _is_listable(token: str, missing: str) -> bool:
    """只有词编号或「表外」可进【最近的记录】；「待定」（``pending``）等占位标记绝不列出。"""

    if token in _PENDING_TOKENS:
        return False
    return is_word(token) or (token == missing and token in _MISSING_TOKENS)


def select_records(
    found: Sequence[R],
    conversation: str,
    at: datetime,
    *,
    recent_records: int,
    recent_same_conversation: int,
    missing: str,
    bound_thread_ids: frozenset[str] = frozenset(),
) -> list[R]:
    """这条 lane 上这一轮之前最近 ``recent_records`` 条词或「表外」，加这场对话（含已挂上的线程，在截取之前就算进来）这一轮
    之前最近 ``recent_same_conversation`` 条，去重、按时间排（按开口时刻取：晚到的一轮挤不掉时刻更新的记录）；「待定」绝不列出。"""

    # 按时刻比（换成 UTC 的时间戳）：同一时区对象下夏令时回拨的那一小时按钟面比会排错
    recent = sorted(
        (past for past in found if past.at.timestamp() < at.timestamp() and _is_listable(past.token, missing)),
        key=lambda past: past.at.timestamp(),
    )
    mine = [past for past in recent if is_mine(past, conversation, bound_thread_ids)]
    chosen = {id(past): past for past in _tail(recent, recent_records)}
    chosen.update({id(past): past for past in _tail(mine, recent_same_conversation)})
    return sorted(chosen.values(), key=lambda past: past.at.timestamp())


def _display_word(vocabulary: Vocabulary, token: str | None) -> str:
    """最近的记录归到的词：删掉的节点显示它换算后的上级。"""

    if token is not None and is_word(token):
        word_id = ClassId.parse(vocabulary.resolve_token(token))
        if word_id in vocabulary:
            return vocabulary.get(word_id).name
    return "（表里没有）"


def format_record_line(number: int | None, past: Displayed, vocabulary: Vocabulary, shown: int) -> str:
    """【最近的记录】的一行：``number`` 给了按 ``1. `` 编号，``None`` 用 ``- ``；``v2`` 纯头尾裁剪，``v1`` 先去噪。"""

    said = head_tail_excerpt(past.said, shown) if past.cleaned else smart_clean_excerpt(past.said, shown)
    prefix = f"{number}." if number is not None else "-"
    return f"{prefix} {past.at:%m-%d %H:%M} 他说「{said}」→ {_display_word(vocabulary, past.token)}"


def _tail(items: list[R], count: int) -> list[R]:
    return items[-count:] if count > 0 else []


__all__ = ["Displayed", "Listed", "format_record_line", "is_mine", "select_records"]
