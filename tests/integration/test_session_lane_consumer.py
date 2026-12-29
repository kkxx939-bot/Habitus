from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.fusion.lanes.session import SessionMessageRole
from habitus.conversation import (
    BehaviorSessionOutput,
    ConversationConsumerDeliveryState,
    ConversationConsumerOutcomeState,
    ConversationSourceConsumer,
    ConversationSourceEnvelope,
    conversation_source_request_digest,
)
from habitus.conversation.source.recovery import recovery_key
from habitus.foundation.lifecycle import DeterministicFailure
from habitus.pre.conversation import ConversationBatch, ConversationMessage, ConversationToolResultStatus
from habitus.runtime.session_lane import (
    SKIP_BEHAVIOR_DISABLED,
    SKIP_NO_TURNS,
    SKIP_SUBAGENT,
    BehaviorSessionConsumer,
    session_turns,
)
from tests.helpers import closed_turn, tool_turn
from tests.unit.behavior.session_fixtures import Stores, description, lane
from tests.unit.conversation.source_v2_helpers import NOW, delivery, stores
from tests.unit.conversation.source_v2_helpers import recovery as source_recovery

STARTED_ON = date(2026, 7, 1)


def envelope(conversation_id: str, messages: tuple[ConversationMessage, ...]) -> ConversationSourceEnvelope:
    batch = ConversationBatch(conversation_id, messages)
    request_digest = conversation_source_request_digest(
        conversation_id=conversation_id,
        started_on=STARTED_ON,
        protocol="normalized",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
    )
    return ConversationSourceEnvelope.create(
        conversation_id=conversation_id,
        started_on=STARTED_ON,
        protocol="normalized",
        batch=batch,
        after_turn=True,
        omit_tool_call_ids=frozenset(),
        delivery_id=request_digest,
        request_digest=request_digest,
        recorded_at=datetime(2026, 7, 1, 9, 0, tzinfo=UTC),
    )


def wired(tmp_path: Path, bodies: list[dict[str, Any]] | None):  # type: ignore[no-untyped-def]

    conversation_root = tmp_path / "conversation"
    _sources, _outcomes, _memory_outputs, behavior_outputs = stores(conversation_root)
    behavior = Stores(tmp_path / "behavior")
    if bodies is None:
        consumer, provider = BehaviorSessionConsumer(None, behavior_outputs), None
    else:
        session, provider = lane(behavior, bodies)
        consumer = BehaviorSessionConsumer(session, behavior_outputs)
    service, _memory, _behavior = delivery(conversation_root, behavior=consumer)  # type: ignore[arg-type]
    return service, behavior, provider


def test_each_turn_in_a_source_becomes_one_judgement_and_the_source_gets_a_receipt(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, behavior, provider = wired(tmp_path, [description("确认回答风格"), description("检查项目状态")])
        source = service.sources.put(envelope("two-turns", (*closed_turn(), *tool_turn(start_sequence=2))))

        ensured = await service.ensure_outcome(source, ConversationSourceConsumer.BEHAVIOR_SESSION)

        assert ensured.outcome.state is ConversationConsumerOutcomeState.COMMITTED
        receipt = service.restore_terminal(source, ConversationSourceConsumer.BEHAVIOR_SESSION)
        assert isinstance(receipt, BehaviorSessionOutput)
        assert [(turn.start_sequence, turn.end_sequence, turn.recorded) for turn in receipt.turns] == [
            (0, 1, True),
            (2, 5, True),
        ]
        assert provider.calls == 2
        assert sorted(item["behavior"] for item in behavior.judgements.list()) == ["检查项目状态", "确认回答风格"]
        assert all("relations" not in item for item in behavior.judgements.list())
        assert "请记住我喜欢简洁回答" not in str(receipt.to_dict())
        import json

        records = [
            json.loads(path.read_text()) for path in (tmp_path / "behavior" / "fusion" / "coverage").rglob("*.json")
        ]
        assert len(records) == 2 and all(item["source_refs"] == [source.source_id] for item in records)

    asyncio.run(scenario())


def test_without_behaviour_every_source_is_skipped_and_nothing_is_written(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, behavior, _provider = wired(tmp_path, None)
        source = service.sources.put(envelope("behaviour-off", closed_turn()))

        ensured = await service.ensure_outcome(source, ConversationSourceConsumer.BEHAVIOR_SESSION)

        assert ensured.outcome.state is ConversationConsumerOutcomeState.SKIPPED
        assert ensured.outcome.skip_reason == SKIP_BEHAVIOR_DISABLED
        assert behavior.judgements.list() == ()

    asyncio.run(scenario())


def test_subagent_conversations_are_not_the_person_speaking(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, behavior, provider = wired(tmp_path, [description()])
        source = service.sources.put(envelope("3f2a.subagent.reviewer", closed_turn()))

        ensured = await service.ensure_outcome(source, ConversationSourceConsumer.BEHAVIOR_SESSION)

        assert ensured.outcome.skip_reason == SKIP_SUBAGENT
        assert provider.calls == 0
        assert behavior.judgements.list() == ()
        assert session_turns(source) == ()

    asyncio.run(scenario())


def test_a_source_without_any_instruction_has_no_turns(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, _behavior, provider = wired(tmp_path, [description()])
        leftover = closed_turn()[1:]
        source = service.sources.put(envelope("leftover-only", leftover))

        ensured = await service.ensure_outcome(source, ConversationSourceConsumer.BEHAVIOR_SESSION)

        assert ensured.outcome.skip_reason == SKIP_NO_TURNS
        assert provider.calls == 0

    asyncio.run(scenario())


def test_a_failed_turn_leaves_the_source_pending_and_recovery_does_not_repeat_finished_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        service, behavior, provider = wired(tmp_path, [description("确认回答风格"), description("检查项目状态")])
        consumer = service.consumers[ConversationSourceConsumer.BEHAVIOR_SESSION]
        real = consumer.lane.describer.describe
        calls = {"n": 0}

        async def drops_once(turn, reminders=()):  # type: ignore[no-untyped-def]
            calls["n"] += 1
            if calls["n"] == 2:
                raise ConnectionError("connection reset")
            return await real(turn, reminders)

        monkeypatch.setattr(consumer.lane.describer, "describe", drops_once)
        source = service.sources.put(envelope("fails-once", (*closed_turn(), *tool_turn(start_sequence=2))))

        try:
            await service.ensure_outcome(source, ConversationSourceConsumer.BEHAVIOR_SESSION)
        except ConnectionError:
            pass
        else:
            raise AssertionError("the failing turn must surface")
        assert service.inspect(source, ConversationSourceConsumer.BEHAVIOR_SESSION).state is (
            ConversationConsumerDeliveryState.PENDING
        )
        assert [item["behavior"] for item in behavior.judgements.list()] == ["确认回答风格"]

        results = await source_recovery(service).recover_pending()

        assert [
            result.error for result in results if result.consumer is ConversationSourceConsumer.BEHAVIOR_SESSION
        ] == [None]
        assert service.inspect(source, ConversationSourceConsumer.BEHAVIOR_SESSION).state is (
            ConversationConsumerDeliveryState.COMMITTED
        )
        assert provider.calls == 2 and calls["n"] == 3
        assert sorted(item["behavior"] for item in behavior.judgements.list()) == ["检查项目状态", "确认回答风格"]

    asyncio.run(scenario())


def _model_down(service, monkeypatch: pytest.MonkeyPatch) -> list[object]:  # type: ignore[no-untyped-def]

    calls: list[object] = []

    async def down(turn: object, reminders: object = ()) -> object:
        calls.append(turn)
        raise ConnectionError("model quota exhausted")

    consumer = service.consumers[ConversationSourceConsumer.BEHAVIOR_SESSION]
    monkeypatch.setattr(consumer.lane.describer, "describe", down)
    return calls


def test_a_source_the_retry_ledger_gives_up_on_is_written_as_unreadable_and_reaches_a_terminal_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        service, behavior, _provider = wired(tmp_path, [description()])
        source = service.sources.put(envelope("quota-out", (*closed_turn(), *tool_turn(start_sequence=2))))
        calls = _model_down(service, monkeypatch)
        now = [NOW]
        recovering = source_recovery(service, max_attempts=2, clock=lambda: now[0])

        await recovering.recover_pending()
        assert service.inspect(source, ConversationSourceConsumer.BEHAVIOR_SESSION).state is (
            ConversationConsumerDeliveryState.PENDING
        )
        now[0] += timedelta(hours=2)
        await recovering.recover_pending()

        assert len(calls) == 2
        assert service.inspect(source, ConversationSourceConsumer.BEHAVIOR_SESSION).state is (
            ConversationConsumerDeliveryState.COMMITTED
        )
        receipt = service.restore_terminal(source, ConversationSourceConsumer.BEHAVIOR_SESSION)
        assert isinstance(receipt, BehaviorSessionOutput) and all(turn.recorded for turn in receipt.turns)
        judgements = behavior.judgements.list()
        assert len(judgements) == 2 and all(item["behavior"] is None for item in judgements)
        assert (
            recovering.retries.entry(recovery_key(source.source_id, ConversationSourceConsumer.BEHAVIOR_SESSION))
            is None
        )

    asyncio.run(scenario())


def test_a_give_up_that_never_became_unreadable_is_finished_on_the_next_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        service, behavior, _provider = wired(tmp_path, [description()])
        source = service.sources.put(envelope("given-up", closed_turn()))
        calls = _model_down(service, monkeypatch)
        recovering = source_recovery(service)
        key = recovery_key(source.source_id, ConversationSourceConsumer.BEHAVIOR_SESSION)
        recovering.retries.record_failure(key, _Doomed("given up before the crash"))

        await recovering.recover_pending()

        assert calls == []
        assert service.inspect(source, ConversationSourceConsumer.BEHAVIOR_SESSION).state is (
            ConversationConsumerDeliveryState.COMMITTED
        )
        assert [item["behavior"] for item in behavior.judgements.list()] == [None]

    asyncio.run(scenario())


class _Doomed(DeterministicFailure):
    pass


def test_tool_calls_and_failures_cross_the_bridge_in_the_lane_s_own_shape() -> None:
    (turn,) = session_turns(envelope("tool-turn", tool_turn(status=ConversationToolResultStatus.ERROR)))

    roles = [item.role for item in turn.messages]
    assert roles == [
        SessionMessageRole.PROMPT,
        SessionMessageRole.TOOL_CALL,
        SessionMessageRole.TOOL_RESULT,
        SessionMessageRole.COMPLETION,
    ]
    tool_call, tool_result = turn.messages[1], turn.messages[2]
    assert (tool_call.tool_name, tool_call.content) == ("workspace.inspect", '{"path":"."}')
    assert tool_result.failed
    assert turn.answered


def test_the_session_lane_consumer_skips_sources_that_were_already_released() -> None:
    from habitus.memory.workflow.conversation_consumer import MemoryConversationConsumer
    from habitus.runtime.session_lane import BehaviorSessionConsumer

    assert BehaviorSessionConsumer.skips_released_sources is True
    assert MemoryConversationConsumer.skips_released_sources is False


def test_question_tools_follow_the_conversation_protocol() -> None:
    from habitus.pre.conversation import ConversationAdapterRegistry
    from habitus.runtime.session_lane import answered_question_tools

    names = answered_question_tools(ConversationAdapterRegistry.with_builtins())
    assert names("opencode") == ("question",)
    assert names("codex_rollout") == ("request_user_input",)
    assert names("openai_chat_completions") == ()


def test_the_bridge_from_a_codex_source_keeps_his_interjections_in_the_same_round() -> None:
    from habitus.pre.conversation import ConversationAdapterContext, ConversationAdapterRegistry

    def say(role: str, text: str) -> dict[str, Any]:
        kind = "input_text" if role == "user" else "output_text"
        return {
            "type": "response_item",
            "payload": {"type": "message", "role": role, "content": [{"type": kind, "text": text}]},
        }

    records = [
        {"type": "event_msg", "payload": {"type": "task_started"}},
        say("user", "看一下能不能写个脚本连我的云电脑"),
        say("assistant", "我先检查客户端。"),
        say("user", "还是暂停吧"),
        say("assistant", "已暂停。"),
    ]
    adapted = ConversationAdapterRegistry.with_builtins().adapt(
        "codex_rollout", records, ConversationAdapterContext("codex-x", 0, datetime(2026, 7, 1, 9, 0, tzinfo=UTC))
    )
    (turn,) = session_turns(envelope("codex-x", adapted.batch.messages))
    assert turn.instruction == "看一下能不能写个脚本连我的云电脑"
    assert [m.content for m in turn.messages if m.role is SessionMessageRole.PROMPT][1:] == ["还是暂停吧"]


def test_memory_and_the_session_lane_cut_a_claude_code_transcript_into_the_same_rounds() -> None:
    from habitus.memory.conversation import ConversationRetentionPlanner, ConversationSegmentationConfig
    from habitus.pre.conversation import ConversationAdapterContext, ConversationAdapterRegistry
    from tests.unit.conversation.test_protocol_adapters import claude_code_host_messages

    adapted = ConversationAdapterRegistry.with_builtins().adapt(
        "claude_code",
        {"records": claude_code_host_messages()},
        ConversationAdapterContext("claude-x", 0, datetime(2026, 7, 1, 9, 0, tzinfo=UTC)),
    )
    memory_starts = [item.sequence for item in adapted.batch.messages if item.starts_turn]
    lane_starts = [turn.start_sequence for turn in session_turns(envelope("claude-x", adapted.batch.messages))]

    assert memory_starts == lane_starts == [0, 6, 7]
    ConversationRetentionPlanner(ConversationSegmentationConfig(commit_token_threshold=1)).plan(
        adapted.batch, after_turn=True
    )
