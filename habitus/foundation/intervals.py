"""时间区间上的小判断（纯函数）。

观测空白的读法收在这里一处（``standing_pieces``）：事件序列、按天读树的视图、行为层的当日叙述、预测层白天那一拍都用它，
行为层读不了 ``series``，所以规则放在两边都能 import 的这一层。
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Collection, Sequence
from datetime import date, datetime, time, timedelta


def starts_within(begin: datetime, end: datetime, starts: Sequence[datetime]) -> bool:
    """``starts``（升序）里有没有一个落在 ``[begin, end)``；零宽段（``begin == end``）匹配恰好等于 ``begin`` 的时刻。"""

    index = bisect_left(starts, begin)
    if index >= len(starts):
        return False
    if end <= begin:
        return starts[index] == begin
    return starts[index] < end


def span_recovered(begin: datetime, end: datetime, recovered: Collection[tuple[datetime, datetime]]) -> bool:
    """``recovered`` 里有没有与 ``[begin, end]`` 起止精确同刻的恢复证据（按同一瞬间比，零宽段同样适用）。"""

    if (begin, end) in recovered:
        return True
    return any(start == begin and finish == end for start, finish in recovered)


def day_pieces(begin: datetime, end: datetime) -> tuple[tuple[datetime, datetime], ...]:
    """把 ``[begin, end)`` 按本地日切开（日界按 ``begin`` 自己的偏移算），每一天一段；零宽的留在它那一天。"""

    if end <= begin:
        return ((begin, end),)
    pieces: list[tuple[datetime, datetime]] = []
    start_of_day = datetime.combine(begin.date(), time(), tzinfo=begin.tzinfo)
    while start_of_day < end:
        following = start_of_day + timedelta(days=1)
        piece = (max(begin, start_of_day), min(end, following))
        if piece[1] > piece[0]:
            pieces.append(piece)
        start_of_day = following
    return tuple(pieces)


def standing_pieces(
    begin: datetime,
    end: datetime,
    *,
    voidable: bool,
    starts_on: Callable[[date], Sequence[datetime]],
    recovered_on: Callable[[date], Collection[tuple[datetime, datetime]]] | None = None,
) -> tuple[tuple[datetime, datetime], ...]:
    """一段观测空白里还站得住的那几段。

    - 先按本地日切开（``day_pieces``）：每一天那一段只由那一天的记录判。这样第 N 代读到的空白只取决于 N 之前的日子，
      之后追加的记录改不了已封口那天的读法（截止日不变量）；跨午夜的空白前一天那半段与后一天那半段各判各的。
    - ``voidable`` 且提供 ``recovered_on``（如 ``ERROR`` 空白）：只认同起止的精准恢复证据（含续话、非事件与零长轮），
      绝不因并行其他会话的无关记录跨会话整段抹除未恢复的真实空白。
    - ``voidable`` 且未提供 ``recovered_on``（在看却没读懂）：这一段里读出了一条行为的起点（``starts_on(那一天)`` 给那一天
      算数的行为起点，升序），这一段整段作废——它断言的正是"这段读不出行为"，读出来就被证伪了。
    - 不可作废的（没在看）原样保留：里面出现了记录是上游自相矛盾，这里不消解。
    """

    pieces = day_pieces(begin, end)
    if not voidable:
        return pieces
    if recovered_on is not None:
        return () if span_recovered(begin, end, recovered_on(begin.date())) else pieces
    return tuple(piece for piece in pieces if not starts_within(*piece, starts_on(piece[0].date())))


__all__ = ["day_pieces", "span_recovered", "standing_pieces", "starts_within"]
