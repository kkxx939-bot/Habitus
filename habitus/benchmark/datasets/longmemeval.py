"""LongMemEval 官方 JSON 到 Habitus 记忆基准模型的 Adapter。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from habitus.benchmark.datasets.common import (
    list_value,
    object_value,
    ordered_times,
    parse_time,
    read_json_array,
    safe_identifier,
    text_value,
)
from habitus.benchmark.model import (
    BenchmarkDataset,
    BenchmarkDatasetName,
    BenchmarkMessage,
    BenchmarkQuestion,
    BenchmarkSample,
    BenchmarkSession,
)
from habitus.memory.conversation.interruption import INTERRUPTED_COMPLETION

_LONGMEMEVAL_TIME_FORMATS = ("%Y/%m/%d (%a) %H:%M", "%Y/%m/%d %H:%M", "%Y-%m-%d")
_EMPTY_MESSAGE_PLACEHOLDER = "[empty message]"
_LEADING_CONTINUATION_PROMPT = "[conversation excerpt continues]"


def load_longmemeval(
    path: str | Path,
    *,
    sample_indices: tuple[int, ...] = (),
    question_limit: int | None = None,
) -> BenchmarkDataset:
    """直接读取 LongMemEval 原始数据，每个问题保持自己的 haystack。"""

    raw_samples = read_json_array(path)
    selected = _selected_indices(len(raw_samples), sample_indices)
    if question_limit is not None:
        if question_limit <= 0:
            raise ValueError("question_limit must be positive")
        selected = selected[:question_limit]
    samples = tuple(_sample(raw_samples[index], index) for index in selected)
    return BenchmarkDataset(
        name=BenchmarkDatasetName.LONGMEMEVAL,
        source_path=str(Path(path).expanduser().resolve()),
        samples=samples,
    )


def _sample(raw: object, index: int) -> BenchmarkSample:
    item = object_value(raw, f"longmemeval[{index}]")
    source_id = text_value(item.get("question_id"), "LongMemEval question_id")
    sample_id = f"sample-{index:05d}-{safe_identifier(source_id, fallback='question')[:80]}"
    raw_sessions = list_value(item.get("haystack_sessions"), f"{sample_id}.haystack_sessions")
    raw_dates = list_value(item.get("haystack_dates", []), f"{sample_id}.haystack_dates")
    raw_ids = list_value(item.get("haystack_session_ids", []), f"{sample_id}.haystack_session_ids")
    fallback = datetime(2000, 1, 1, tzinfo=UTC)
    sessions: list[BenchmarkSession] = []
    session_evidence: dict[str, str] = {}
    prev_end: datetime | None = None
    for session_index, raw_session in enumerate(raw_sessions):
        messages_raw = list_value(raw_session, f"{sample_id}.session[{session_index}]")
        date_value = raw_dates[session_index] if session_index < len(raw_dates) else ""
        raw_started = parse_time(
            date_value, _LONGMEMEVAL_TIME_FORMATS, fallback=fallback + timedelta(days=session_index)
        )
        started_at = _monotonic_start(raw_started, prev_end)
        source_session_id = (
            str(raw_ids[session_index]) if session_index < len(raw_ids) else f"session_{session_index + 1}"
        )
        messages = _session_messages(
            messages_raw,
            sample_id=sample_id,
            session_index=session_index,
            started_at=started_at,
        )
        if messages:
            prev_end = messages[-1].occurred_at
        sessions.append(
            BenchmarkSession(
                session_id=f"session-{session_index + 1:04d}",
                started_at=started_at,
                messages=messages,
                source_label=source_session_id,
            )
        )
        session_evidence[source_session_id] = "\n".join(str(message.content) for message in messages)
    question_time = parse_time(
        item.get("question_date"),
        _LONGMEMEVAL_TIME_FORMATS,
        fallback=sessions[-1].started_at if sessions else fallback,
    )
    answer_session_ids = tuple(
        str(value) for value in list_value(item.get("answer_session_ids", []), "LongMemEval answer_session_ids")
    )
    question = BenchmarkQuestion(
        question_id="q0000",
        question=text_value(item.get("question"), "LongMemEval question"),
        reference_answer=_answer_text(item.get("answer")),
        question_type=text_value(item.get("question_type", "unknown"), "LongMemEval question_type"),
        question_time=question_time,
        evidence_refs=answer_session_ids,
        evidence_texts=tuple(
            session_evidence[session_id] for session_id in answer_session_ids if session_id in session_evidence
        ),
        metadata={"question_id": source_id},
    )
    return BenchmarkSample(
        sample_id=sample_id,
        source_id=source_id,
        sessions=tuple(sessions),
        questions=(question,),
    )


def _answer_text(value: object) -> str:
    """官方 LongMemEval 计数题的 answer 可能是 int/float，统一转为非空字符串。"""

    if type(value) in {int, float}:
        return str(value)
    return text_value(value, "LongMemEval answer")


def _monotonic_start(raw_started: datetime, prev_end: datetime | None) -> datetime:
    """保持原始会话顺序，仅对同日随机时分倒流在当日内做单调夹逼。"""

    if prev_end is None or raw_started > prev_end:
        return raw_started
    day_cap = datetime(raw_started.year, raw_started.month, raw_started.day, 23, 59, 50, tzinfo=UTC)
    bumped = prev_end + timedelta(seconds=1)
    return bumped if bumped <= day_cap else prev_end + timedelta(microseconds=1)


def _session_messages(
    messages_raw: list[object],
    *,
    sample_id: str,
    session_index: int,
    started_at: datetime,
) -> tuple[BenchmarkMessage, ...]:
    """规范化空消息、首条 assistant 切片与未闭合尾轮，保证每段满足完整轮次契约。"""

    times = ordered_times(started_at, len(messages_raw) + 2)
    messages: list[BenchmarkMessage] = []
    time_cursor = 0
    if messages_raw:
        first = object_value(messages_raw[0], f"{sample_id}.session[{session_index}][0]")
        if text_value(first.get("role", "user"), "LongMemEval message role") == "assistant":
            messages.append(
                BenchmarkMessage(
                    message_id=f"s{session_index + 1:04d}-m0000-lead",
                    role="prompt",
                    content=_LEADING_CONTINUATION_PROMPT,
                    occurred_at=times[time_cursor],
                )
            )
            time_cursor += 1
    for message_index, raw_message in enumerate(messages_raw):
        message = object_value(raw_message, f"{sample_id}.session[{session_index}][{message_index}]")
        source_role = text_value(message.get("role", "user"), "LongMemEval message role")
        if source_role not in {"user", "assistant"}:
            raise ValueError("LongMemEval supports only user and assistant messages")
        raw_content = text_value(message.get("content"), "LongMemEval message content", allow_empty=True)
        content = raw_content if raw_content.strip() else _EMPTY_MESSAGE_PLACEHOLDER
        messages.append(
            BenchmarkMessage(
                message_id=f"s{session_index + 1:04d}-m{message_index + 1:04d}",
                role="prompt" if source_role == "user" else "completion",
                content=content,
                occurred_at=times[time_cursor],
            )
        )
        time_cursor += 1
    if messages and messages[-1].role == "prompt":
        messages.append(
            BenchmarkMessage(
                message_id=f"s{session_index + 1:04d}-m{len(messages_raw) + 1:04d}-interrupted",
                role="completion",
                content=INTERRUPTED_COMPLETION,
                occurred_at=times[time_cursor],
            )
        )
    return tuple(messages)


def _selected_indices(size: int, requested: tuple[int, ...]) -> tuple[int, ...]:
    if not requested:
        return tuple(range(size))
    if len(set(requested)) != len(requested) or any(index < 0 or index >= size for index in requested):
        raise ValueError("LongMemEval sample indices must be unique and in range")
    return requested


__all__ = ["load_longmemeval"]
