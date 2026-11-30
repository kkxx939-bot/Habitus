"""那一拍（每槽一拍，对齐槽边界）：推水位、写没在看的时段、给还没封口的判断选词。

没在看的时段：每拍开头读水位，离系统确知在看的那一刻（``ticked_at`` 与最后一段空白的结尾里晚的那个）超过容差
（``unwatched_tolerance_slots`` 槽），就把这一段交会话一支写成一条「未观测」空判断（由归约落树，这里不碰行为树）；写不成这一拍
报出、水位不推（下一拍再写，不会漏）。第一次启动、盘上没有水位时不写（不知道之前在不在跑）。

选词：还没封口、判断上没带选词结果的（物理一支）交未封口的桥选词（``UnsealedReader.prepare``，模型此刻用不了就留到下一拍）。

整拍持预测根租约。常驻 worker 把换代的那一眼交进来（``run_once`` 的 ``before``）：拿到租约之后先做它、再做这一拍，同一次持有之内
串行——换代那一槽的这一拍顺延到换代做完，``lateness_seconds`` 里含换代用时；换代占用的那一段系统是在看的，不算进没在看的时段
（空当只量到进这一槽的那一刻）。
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

from habitus.foresight import UnsealedReader
from habitus.foundation.observability import NullObserver, ObservationEvent, ObservationStatus, Observer
from habitus.foundation.tracing import TraceSink, open_trace, set_attributes, span
from habitus.runtime.generation_lease import Lease, LeaseBusyError
from habitus.runtime.generation_watermark import TickTrack, TickWatermark

#: 预测根租约被另一个持有者（另一个进程的换代与这一拍）拿着、等到时限也没拿到：这一槽不换代、这一拍不做，水位不推。
LEDGER_BUSY = "预测根租约被占"


@dataclass(frozen=True)
class TickReport:
    at: datetime
    #: 这一拍为什么没做（做了是 None）。
    skipped: str | None = None
    #: 这一拍开头写成「未观测」的那一段（没有是 None）。
    unwatched: tuple[datetime, datetime] | None = None
    #: 这一拍离上一拍（落盘的系统确知在看到的那一刻）隔了几拍：正常 1，上一拍拖过了槽边界、被挤掉一拍是 2；不知道（第一次
    #: 启动、没接水位）是 None。被挤掉的拍在 ``lateness_seconds`` 里看不到（常驻循环不补跑拖过的边界）。
    ticks_since_previous: int | None = None


class ForesightTick:
    def __init__(
        self,
        unsealed: UnsealedReader,
        *,
        zone: ZoneInfo,
        lane: str = "session",
        observer: Observer | None = None,
        clock: Callable[[], datetime] | None = None,
        trace: Callable[[date], TraceSink] | None = None,
        track: TickTrack | None = None,
        lease: Lease | None = None,
    ) -> None:
        if not lane:
            raise ValueError("lane must be non-empty text")
        self.unsealed = unsealed
        self.zone = zone
        self.lane = lane
        self.observer: Observer = observer if observer is not None else NullObserver()
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)
        #: 这一拍的 span 落哪儿（``runtime.generation_trace.TraceFiles.sink``，按当地日子一天一份）；没接就不记 span。
        self.trace = trace
        #: 落盘的水位与没在看的时段（``TickTrack``）；没接就不写没在看的时段。预测根租约整拍持有。
        self.track, self.lease = track, lease

    async def run_once(
        self, *, scheduled: datetime | None = None, before: Callable[[], Awaitable[object]] | None = None
    ) -> TickReport:
        """跑一拍。``scheduled`` 是这一拍该开始的槽边界（常驻 worker 给）：span 上记离它晚了多少。``before`` 是拿到预测根租约
        之后、这一拍之前先做的事（换代的那一眼）：同一次持有之内串行，它自己的 span 排在 ``foresight.tick`` 之前。"""

        try:
            async with self._held():
                entered = self._clock()
                if before is not None:
                    await before()
                return await self._traced(scheduled, entered)
        except LeaseBusyError:
            return await self._traced(scheduled, None)

    async def _traced(self, scheduled: datetime | None, entered: datetime | None) -> TickReport:
        """这一拍的 span 与观测；``entered`` 是拿到预测根租约的那一刻，None 是租约被占（这一拍不做）。"""

        started = time.monotonic()
        now = self._clock().astimezone(self.zone)
        traced = open_trace(self.trace(now.date())) if self.trace is not None else nullcontext()
        with traced, span("foresight.tick", {"at": now.isoformat(), "lane": self.lane}) as attributes:
            if scheduled is not None:
                # 这一拍离它该开始的槽边界晚了多少（换代那一槽含换代用时）
                attributes["lateness_seconds"] = max(0.0, (now - scheduled).total_seconds())
            try:
                report = TickReport(now, skipped=LEDGER_BUSY) if entered is None else await self._run(now, entered)
            except Exception as exc:
                observe_foresight(
                    self.observer, "tick", ObservationStatus.FAILURE, {"error_type": type(exc).__name__}, started
                )
                raise
            readings = {
                **_attributes(report),
                **{key: attributes[key] for key in ("lateness_seconds",) if key in attributes},
            }
            set_attributes(
                attributes, {"gate_open": report.skipped is None, "tick_seconds": time.monotonic() - started}
            )
            set_attributes(attributes, readings)
        observe_foresight(self.observer, "tick", ObservationStatus.SUCCESS, readings, started)
        return report

    def _held(self) -> AbstractAsyncContextManager[object]:
        return self.lease.held() if self.lease is not None else nullcontext()

    async def _run(self, now: datetime, entered: datetime) -> TickReport:
        mark, gap = await self.track.begin(now, entered) if self.track is not None else (TickWatermark(), None)
        previous = gap[0] if gap is not None else mark.watched_until  # 刚写了「未观测」：``begin`` 已把水位推到此刻
        ticks = None if previous is None or self.track is None else round((now - previous) / self.track.slot)
        await self.unsealed.prepare(until=now)
        if self.track is not None:
            await self.track.write(mark.ticked(now))
        return TickReport(now, unwatched=gap, ticks_since_previous=ticks)


def observe_foresight(
    observer: Observer,
    operation: str,
    status: ObservationStatus,
    attributes: dict[str, str | int | float | bool],
    started: float,
) -> None:
    """记一笔预测层的观测；观测本身出错不许影响这一拍。"""

    try:
        observer.record(
            ObservationEvent(
                category="foresight",
                operation=operation,
                status=status,
                duration_seconds=max(0.0, time.monotonic() - started),
                attributes=attributes,
            )
        )
    except Exception:  # noqa: BLE001 - 观测不许影响这一拍
        pass


def _attributes(report: TickReport) -> dict[str, str | int | float | bool]:
    """观测事件带的读数：没做的原因、没在看的那一段、离上一拍隔了几拍。"""

    gap = report.unwatched
    return {
        "skipped": report.skipped or "",
        "unwatched_spans": 0 if gap is None else 1,
        "unwatched_minutes": 0.0 if gap is None else round((gap[1] - gap[0]).total_seconds() / 60, 3),
        # 离上一拍隔了几拍（被挤掉一拍是 2；不知道是 -1）
        "ticks_since_previous": -1 if report.ticks_since_previous is None else report.ticks_since_previous,
    }


__all__ = ["LEDGER_BUSY", "ForesightTick", "TickReport", "observe_foresight"]
