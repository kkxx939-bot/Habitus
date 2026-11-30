"""语义树写锁（由语义树根派生）：换代读语义树时读到的是一份停住的样子。

- 换代的语义树一步整步持有（``held``）：同步词表、算复现都在它里面。
- 模型队列写语义树的那一类活（记下同步到的版本）每一项在它里面做（``writing``）。

拿锁的先后固定（``runtime.generation_lease``）：队列租约 → 预测根租约 → sweep 锁 → 语义树写锁。它总是最里面的一把：持有它
的那一段不再去拿别的锁。

同一个实例在同一进程的换代与模型队列之间共用（``Lease`` 自带进程内那把锁）；另一个进程的队列靠跨进程的那一把挡住。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from habitus.runtime.generation_lease import Lease, LeaseBusyError


class SceneWriteLock:
    def __init__(self, lease: Lease) -> None:
        self.lease = lease
        #: 模型队列此刻持着锁的那一次持有。
        self._holding: AbstractAsyncContextManager[object] | None = None

    def held(self) -> AbstractAsyncContextManager[object]:
        """换代的语义树一步：整步持有。等一个租期还拿不到（另一个进程的队列正写着）抛 ``LeaseBusyError``。"""

        return self.lease.held()

    @property
    def writing_now(self) -> bool:
        """模型队列的某一项此刻持着锁（测试与排查用）。"""

        return self._holding is not None

    @asynccontextmanager
    async def writing(self) -> AsyncIterator[None]:
        """模型队列的一项：整项在锁内。换代的语义树一步正做着就等它做完。"""

        if self._holding is not None:
            raise RuntimeError("the scene write lock is already held by a queue item")
        await self._take()
        try:
            yield
        except BaseException as error:
            # 这一项抛了（含续不上租约时的取消）：把它交回那一次持有——续不上的取消在那里换成 ``LeaseLostError``
            await self._drop(error)
            raise
        await self._drop()

    async def _take(self) -> None:
        while True:
            holding = self.lease.held()
            try:
                await holding.__aenter__()
            except LeaseBusyError:
                continue  # 换代的语义树一步、或另一个进程的队列正持着：接着等（停机取消照常打断）
            self._holding = holding
            return

    async def _drop(self, error: BaseException | None = None) -> None:
        holding, self._holding = self._holding, None
        if holding is None:
            return
        if error is None:
            await holding.__aexit__(None, None, None)
        else:
            await holding.__aexit__(type(error), error, error.__traceback__)


__all__ = ["SceneWriteLock"]
