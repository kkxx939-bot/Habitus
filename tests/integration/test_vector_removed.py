"""没有向量与重排：不配向量也能起来、健康面没有向量项；摘要模型看当地时间。"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from habitus.infrastructure.store.contracts import PathLock
from habitus.memory.conversation import ConversationSummaryGenerator
from habitus.pre.conversation import ConversationMessageRole
from habitus.runtime import build_runtime
from tests.helpers import message, segment
from tests.integration.test_runtime_assembly import runtime_config, runtime_dependencies
from tests.lock_store import ProcessLocalLockStore
from tests.unit.conversation.test_summary_generation import RecordingProvider, content_dict, structured


def test_a_config_without_any_vector_or_rerank_model_starts_and_reports_healthy(tmp_path: Path) -> None:
    runtime = build_runtime(
        runtime_config(tmp_path), providers=runtime_dependencies(), path_lock=PathLock(ProcessLocalLockStore())
    )

    async def scenario() -> None:
        runtime.initialize()
        report = await runtime.health()
        names = {check.name for check in report.checks}
        assert "model_chat" in names
        assert not names & {"memory_vector", "summary_vector", "model_embedding", "model_rerank"}
        assert report.ready
        await runtime.close()

    asyncio.run(scenario())


def test_the_summary_model_sees_the_local_time_of_a_morning_conversation() -> None:
    """当地 03-24 早上 07:31 的对话：给摘要模型的时刻是 07:31+08:00，不是 UTC 的前一天 23:31。"""

    morning = datetime(2026, 3, 23, 23, 31, tzinfo=UTC)
    source = segment(
        messages=(
            replace(message(0, ConversationMessageRole.PROMPT, "记一下体重 62.7"), occurred_at=morning),
            replace(
                message(1, ConversationMessageRole.COMPLETION, "记好了"), occurred_at=morning + timedelta(seconds=5)
            ),
        )
    )
    provider = RecordingProvider([content_dict()])
    generator = ConversationSummaryGenerator(structured(provider), zone=timezone(timedelta(hours=8)))

    asyncio.run(generator.generate(source))

    prompt = provider.requests[0].messages[-1].content
    assert "2026-03-24T07:31:00+08:00" in prompt
    assert "2026-03-23T23:31" not in prompt
    assert "当地时间" in provider.requests[0].messages[-2].content
