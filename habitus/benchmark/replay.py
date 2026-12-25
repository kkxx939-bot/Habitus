"""历史数据集回放时的写入时钟与并发安全检索时钟对齐工具。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta

from habitus.benchmark.model import BenchmarkQuestion, BenchmarkSample, BenchmarkSession
from habitus.runtime import Runtime

_SEARCH_CLOCK: ContextVar[datetime | None] = ContextVar("habitus_benchmark_search_clock", default=None)
_FALLBACK_ORIGIN = datetime(2000, 1, 1, tzinfo=UTC)


class ReplayClock:
    """单调不倒退的历史 UTC 时钟，用于回放时写入卡片与生成摘要。"""

    def __init__(self, initial: datetime) -> None:
        self._current = initial.astimezone(UTC)

    def __call__(self) -> datetime:
        return self._current

    def advance_to(self, target: datetime) -> datetime:
        """把时钟推进到 ``target``；若目标不晚于当前时刻则推进 1 微秒以保单调。"""

        normalized = target.astimezone(UTC)
        self._current = normalized if normalized > self._current else self._current + timedelta(microseconds=1)
        return self._current


def session_end_time(session: BenchmarkSession) -> datetime:
    """返回一个 Session 的结束时刻（优先最后一条消息时刻，空消息时退回起始时刻）。"""

    return session.messages[-1].occurred_at if session.messages else session.started_at


def question_clock_time(sample: BenchmarkSample, question: BenchmarkQuestion) -> datetime:
    """返回一道题的查询参考时刻（缺省时退回样本最后一段会话的结束时刻）。"""

    if question.question_time is not None:
        return question.question_time.astimezone(UTC)
    if sample.sessions:
        return session_end_time(sample.sessions[-1]).astimezone(UTC)
    return datetime.now(UTC)


def _read_search_clock() -> datetime:
    current = _SEARCH_CLOCK.get()
    return datetime.now(UTC) if current is None else current


@contextmanager
def scoped_search_clock(at: datetime) -> Iterator[None]:
    """仅在当前协程任务内绑定检索时钟，避免同一样本并发问答互相串味。"""

    token = _SEARCH_CLOCK.set(at.astimezone(UTC))
    try:
        yield
    finally:
        _SEARCH_CLOCK.reset(token)


def bind_replay_clocks(runtime: Runtime, sample: BenchmarkSample) -> ReplayClock:
    """绑定历史回放的写入与检索时钟；MemoryJobStore 维持墙钟以保证租约语义。"""

    origin = sample.sessions[0].started_at - timedelta(seconds=1) if sample.sessions else _FALLBACK_ORIGIN
    write_clock = ReplayClock(origin)
    runtime.components.memory.editor.writer.clock = write_clock
    runtime.components.conversation.summaries.generator.clock = write_clock
    runtime.components.conversation.summary_compactor.generator.clock = write_clock
    runtime.components.memory.search.clock = _read_search_clock
    return write_clock


__all__ = [
    "ReplayClock",
    "bind_replay_clocks",
    "question_clock_time",
    "scoped_search_clock",
    "session_end_time",
]
