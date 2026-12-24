"""会话一支在 ``active`` 跨会话判同下的进程内按序号门闸（裁定 132 修订 ④）。

``BehaviorSessionConsumer`` 保持 ``ordered_within_conversation = False``，避免前序 ``SKIP_NO_TURNS`` / ``SKIP_SUBAGENT``
批次触发交付层的 ``ConversationOrderedPredecessorBrokenError``；同时在 ``active`` 模式下，于
``ConversationSourceCoordinator.on_start``（``create_task`` 之前）同步登记每份源的 ``(conversation, source_id, start_sequence)``，
在前台任务结束（``on_task_done``，含进入 ``execute`` 前失败退出）或退出 ``enter`` 时立刻精确注销该 ``source_id``，
避免后批抢跑，也杜绝残留前序拖垮后续周期恢复批。
"""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress

from habitus.foundation.ids import canonical_path_identity

_POLL_SECONDS = 0.05


class SessionSequenceGate:
    """进程内同会话按 ``start_sequence`` 串行门闸（支持多事件循环，单任务结束即注销防死锁）。"""

    def __init__(self, *, poll_seconds: float = _POLL_SECONDS) -> None:
        self._poll_seconds = poll_seconds
        self._inflight: dict[str, dict[str, int]] = {}
        self._active: set[str] = set()
        self._conds: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Condition] = (
            weakref.WeakKeyDictionary()
        )
        self._notifiers: set[asyncio.Task[None]] = set()

    def register(self, conversation_id: str, source_id: str, start_sequence: int) -> None:
        """在 ``on_start``（``create_task`` 之前）同步登记一份源。"""

        key = canonical_path_identity(conversation_id, "conversation_id")
        self._inflight.setdefault(key, {})[source_id] = start_sequence

    def unregister(self, conversation_id: str, source_id: str) -> None:
        """前台单任务结束（含进入 ``execute`` 前失败退出）时精确注销该源并唤醒本循环等待者。"""

        key = canonical_path_identity(conversation_id, "conversation_id")
        pending = self._inflight.get(key)
        if pending is None or pending.pop(source_id, None) is None:
            return
        if not pending:
            self._inflight.pop(key, None)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        cond = self._conds.get(loop)
        if cond is not None:
            task = loop.create_task(_notify(cond))
            self._notifiers.add(task)
            task.add_done_callback(self._notifiers.discard)

    def _cond(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        cond = self._conds.get(loop)
        if cond is None:
            cond = asyncio.Condition()
            self._conds[loop] = cond
        return cond

    def _has_earlier(self, key: str, source_id: str, start_sequence: int) -> bool:
        pending = self._inflight.get(key)
        return pending is not None and any(sid != source_id and seq < start_sequence for sid, seq in pending.items())

    @asynccontextmanager
    async def enter(
        self,
        conversation_id: str,
        source_id: str,
        start_sequence: int,
        *,
        check_alive: Callable[[], None] | None = None,
    ) -> AsyncIterator[None]:
        key = canonical_path_identity(conversation_id, "conversation_id")
        self._inflight.setdefault(key, {}).setdefault(source_id, start_sequence)
        cond = self._cond()
        acquired = False
        try:
            async with cond:
                while key in self._active or self._has_earlier(key, source_id, start_sequence):
                    if check_alive is not None:
                        check_alive()
                    with suppress(TimeoutError):
                        await asyncio.wait_for(cond.wait(), timeout=self._poll_seconds)
                if check_alive is not None:
                    check_alive()
                self._active.add(key)
                acquired = True
            yield
        finally:
            if acquired:
                self._active.discard(key)
            pending = self._inflight.get(key)
            if pending is not None:
                pending.pop(source_id, None)
                if not pending:
                    self._inflight.pop(key, None)
            async with cond:
                cond.notify_all()


async def _notify(cond: asyncio.Condition) -> None:
    async with cond:
        cond.notify_all()


__all__ = ["SessionSequenceGate"]
