"""常驻 Worker 的循环骨架：启停、唤醒、可观测事件。"""

from __future__ import annotations

import asyncio
from contextlib import suppress

from habitus.foundation.observability import (
    NullObserver,
    ObservationStatus,
    Observer,
    record_observation,
)


class ResidentWorker:
    """一个可启停、可唤醒的后台循环。子类只实现 ``_run_loop``。"""

    _task_name = "habitus-worker"
    _observation_category = "runtime"

    def __init__(self, *, shutdown_timeout_seconds: float, observer: Observer | None) -> None:
        self.shutdown_timeout_seconds = float(shutdown_timeout_seconds)
        self.observer: Observer = observer if observer is not None else NullObserver()
        self._stop_requested = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._loop_task: asyncio.Task[None] | None = None
        self.last_error: BaseException | None = None

    @property
    def running(self) -> bool:
        return self._loop_task is not None and not self._loop_task.done()

    async def start(self) -> None:
        if self.running:
            return
        self._stop_requested.clear()
        self._wake_event.clear()
        self.last_error = None
        self._loop_task = asyncio.create_task(self._run_loop(), name=self._task_name)
        await asyncio.sleep(0)

    async def stop(self) -> None:
        task = self._loop_task
        if task is None or task.done():
            return
        self._stop_requested.set()
        self._wake_event.set()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=self.shutdown_timeout_seconds)
        except TimeoutError:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    def wake(self) -> None:
        self._wake_event.set()

    async def _wait(self, timeout: float) -> None:
        self._wake_event.clear()
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._wake_event.wait(), timeout=timeout)

    def _succeeded(self) -> None:
        self.last_error = None

    def _observe(
        self,
        operation: str,
        status: ObservationStatus,
        attributes: dict[str, str | int | float | bool],
        *,
        started: float | None = None,
    ) -> None:
        record_observation(
            self.observer, self._observation_category, operation, status, started=started, attributes=attributes
        )

    async def _run_loop(self) -> None:  # pragma: no cover - 子类实现
        raise NotImplementedError


__all__ = ["ResidentWorker"]
