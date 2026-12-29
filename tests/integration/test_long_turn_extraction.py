from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path

import yaml

from habitus.config import HabitusConfig
from habitus.infrastructure.store.contracts import PathLock
from habitus.memory.conversation import ConversationAddress
from habitus.memory.workflow import MemoryJobStatus
from habitus.model_client import ModelResponse
from habitus.model_client.adapters.openai_compatible_chat import OpenAICompatibleChatProvider
from habitus.pre.conversation import (
    ConversationBatch,
    ConversationMessageRole,
    ConversationToolResultContentMode,
    ConversationToolResultStatus,
)
from habitus.runtime import build_runtime
from tests.helpers import message, summary_content
from tests.lock_store import ProcessLocalLockStore

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONVERSATION = "conversation-long-turn"
OPENING = "把仓库里每个模块的源码都读一遍，然后告诉我哪里写得不好"


class ScriptedChat(OpenAICompatibleChatProvider):
    def __init__(self, config) -> None:
        super().__init__(config, api_key="test-no-network")
        self.estimates: list[tuple[str, int]] = []
        self.candidate_payloads: list[dict[str, object]] = []

    async def complete_async(self, request):
        return self.complete(request)

    def complete(self, request):
        chat_request = request.request
        name = chat_request.response_format.name
        self.estimates.append((name, request.estimated_input_tokens))
        summary = summary_content()
        payloads: dict[str, object] = {
            "conversation_segment_summary_field_operations": {
                "operations": [
                    {"field": "overview", "operation": "update", "content": summary.overview},
                    {"field": "chronology", "operation": "append", "items": list(summary.chronology)},
                    {"field": "ending_state", "operation": "update", "content": summary.ending_state},
                ]
            },
            "memory_retrieval_decision": {
                "status": "irrelevant",
                "action": "finish",
                "directory": None,
                "uris": [],
                "keywords": [],
                "reason": "当前没有相关旧记忆。",
            },
            "memory_candidate_batch": {
                "profile": [],
                "preferences": [],
                "entities": [],
                "tools": [],
                "identity_proposals": [],
                "relations": [],
            },
        }
        if name == "memory_candidate_batch":
            self.candidate_payloads.append(json.loads(str(chat_request.messages[-1].content).split("\n", 1)[1]))
        return ModelResponse(json.dumps(payloads[name], ensure_ascii=False), self.model, self.provider_name)


def runtime_and_chat(tmp_path: Path, *, max_segment_tokens: int | None = None):
    from habitus.model_client import ProviderFactory

    payload = yaml.safe_load((REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    payload["observability"]["tracing"]["enabled"] = False
    payload["models"]["chat"]["route"]["credential_ref"] = ""
    if max_segment_tokens is not None:
        payload["conversation"]["segmentation"].update(
            max_segment_tokens=max_segment_tokens, retained_message_token_budget=max_segment_tokens
        )
    config = HabitusConfig.from_mapping(payload)

    chats: list[ScriptedChat] = []

    def chat_builder(context):
        chat = ScriptedChat(context.config)
        chats.append(chat)
        return chat

    providers = ProviderFactory()
    providers.register_adapter("chat", "openai_compatible_chat", chat_builder)
    runtime = build_runtime(config, providers=providers, path_lock=PathLock(ProcessLocalLockStore()))
    runtime.initialize()
    return runtime, chats[0]


def reading_turn(pairs: int, *, lines: int = 330, start: int = 0):
    messages = [message(start, ConversationMessageRole.PROMPT, OPENING)]
    sequence = start + 1
    for index in range(pairs):
        call_id = f"call-{start}-{index}"
        body = "\n".join(
            f"module_{index}.py line {line}: def handler_{line}(value): return value * {line}" for line in range(330)
        )
        messages.append(
            message(
                sequence,
                ConversationMessageRole.TOOL_CALL,
                {"path": f"module_{index}.py"},
                tool_call_id=call_id,
                tool_name="Read",
            )
        )
        messages.append(
            message(
                sequence + 1,
                ConversationMessageRole.TOOL_RESULT,
                body,
                tool_call_id=call_id,
                tool_name="Read",
                tool_status=ConversationToolResultStatus.COMPLETED,
                content_mode=ConversationToolResultContentMode.INLINE,
            )
        )
        sequence += 2
    messages.append(message(sequence, ConversationMessageRole.COMPLETION, "读完了，问题集中在错误处理。"))
    return tuple(messages)


def drain(runtime) -> None:
    while True:
        oldest = runtime.components.workflow.jobs.oldest_unfinished()
        if oldest is None or oldest.status is not MemoryJobStatus.QUEUED:
            return
        result = asyncio.run(runtime.run_next())
        assert result.job is not None and result.job.status is MemoryJobStatus.COMMITTED


def test_an_oversized_turn_is_extracted_segment_by_segment_within_the_request_budget(tmp_path: Path) -> None:
    runtime, chat = runtime_and_chat(tmp_path)
    address = ConversationAddress(CONVERSATION, date(2026, 7, 1))
    turn = reading_turn(14)
    enqueuer = runtime.components.workflow.enqueuer
    appended = enqueuer.append_and_maybe_enqueue(address, ConversationBatch(CONVERSATION, turn), after_turn=True)
    assert appended.jobs and runtime.components.conversation.journal.read_live(address) is not None
    drain(runtime)
    enqueuer.flush(address)
    drain(runtime)

    journal = runtime.components.conversation.journal
    history = journal.list_history(address)
    whole = journal.read_editor_turn(address, history[0]).whole
    assert len(history) > 1 and whole.messages == turn
    assert not runtime.components.memory.editor.turn_fits_whole(whole)

    limit = runtime.config.memory.extraction.max_input_tokens
    assert chat.estimates and max(tokens for _name, tokens in chat.estimates) <= limit
    assert len(chat.candidate_payloads) == len(history)
    for index, (payload, segment) in enumerate(zip(chat.candidate_payloads, history, strict=True)):
        assert payload["conversation_segment"]["segment_id"] == segment.segment_id
        context = payload["turn_context"]
        assert len(context["earlier_segment_summaries"]) + context["omitted_earlier_segment_count"] == index
        if index == 0:
            assert context["opening_prompts"] == []
        else:
            assert [item["content"] for item in context["opening_prompts"]] == [OPENING]
            assert context["earlier_segment_summaries"]


def test_a_turn_that_fits_is_still_extracted_once_as_a_whole_without_turn_context(tmp_path: Path) -> None:
    runtime, chat = runtime_and_chat(tmp_path, max_segment_tokens=2_000)
    address = ConversationAddress(CONVERSATION, date(2026, 7, 1))
    turn = reading_turn(4, lines=60)
    runtime.components.workflow.enqueuer.append_and_maybe_enqueue(
        address, ConversationBatch(CONVERSATION, turn), after_turn=True
    )
    runtime.components.workflow.enqueuer.flush(address)
    drain(runtime)

    history = runtime.components.conversation.journal.list_history(address)
    assert len(history) > 1
    assert len(chat.candidate_payloads) == 1
    (payload,) = chat.candidate_payloads
    assert "turn_context" not in payload
    assert payload["conversation_segment"]["segment_id"] == f"{0:012d}-{len(turn) - 1:012d}"
