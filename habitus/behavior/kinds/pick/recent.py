"""会话 lane 选词【最近的记录】的挑法（裁定 132；跨会话挂上的线程算这场对话的，裁定 132 修订 ④）。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, TypeVar

from habitus.behavior.kinds.ids import is_word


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


R = TypeVar("R", bound=Listed)


def is_mine(past: Listed, conversation: str, bound: frozenset[str]) -> bool:
    """算「这场对话里的」：这场对话自己的，或这场对话已挂上的线程里的（``bound`` 只在 ``active`` 下非空）。"""

    return past.conversation == conversation or (past.thread_id is not None and past.thread_id in bound)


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
    之前最近 ``recent_same_conversation`` 条，去重、按时间排（按开口时刻取：晚到的一轮挤不掉时刻更新的记录）。"""

    # 按时刻比（换成 UTC 的时间戳）：同一时区对象下夏令时回拨的那一小时按钟面比会排错
    recent = sorted(
        (
            past
            for past in found
            if past.at.timestamp() < at.timestamp() and (is_word(past.token) or past.token == missing)
        ),
        key=lambda past: past.at.timestamp(),
    )
    mine = [past for past in recent if is_mine(past, conversation, bound_thread_ids)]
    chosen = {id(past): past for past in _tail(recent, recent_records)}
    chosen.update({id(past): past for past in _tail(mine, recent_same_conversation)})
    return sorted(chosen.values(), key=lambda past: past.at.timestamp())


def _tail(items: list[R], count: int) -> list[R]:
    return items[-count:] if count > 0 else []


__all__ = ["Listed", "is_mine", "select_records"]
