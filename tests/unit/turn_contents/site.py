"""记内容（每轮第三次模型调用，把压在他身上的事记在事件上）测试共用的现场。

测试按共享说明第 3 段写成对公开入口的断言：

- 第三次调用本身：``SessionContentsNoter``（``habitus.behavior.fusion.lanes.session``），给一轮、交回几条内容或 None（没记成）；
- 整条链：组合根 ``build_runtime`` 装出的会话一支，轮交给 ``branches.session.fusion.consume``，归约 ``run_once``，看判断记录、
  行为树、序列。

模型替身沿用 ``tests/unit/word_pick/site.py`` 的 ``Router``，多认一种调用：结构化输出名 ``behavior_session_contents``，按脚本答。
所有对话都是造的。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from habitus.behavior.fusion.lanes.session import SessionLaneConfig, SessionMessage, SessionTurn, split_turns
from habitus.behavior.kinds.ids import Lane
from habitus.behavior.kinds.model import Vocabulary
from habitus.behavior.kinds.words import initial_words
from habitus.model_client import ChatClient, ChatModelConfig, ModelResponse, ProviderConfig, StructuredChatClient
from tests.model_helpers import prepare_chat_request
from tests.unit.word_pick.site import Call, Raw, Router, Site

CONTENTS_NAME = "behavior_session_contents"
#: 初始会话词表里用到的词：序号（给模型看的）→ 编号（落盘的）。
REPLY_MAIL, WRITE_QUOTE, WRITE_PLAN = 46, 214, 4


class Vocab:
    """词表状态替身：只读此刻的词表。"""

    def __init__(self, vocabulary: Vocabulary | None = None) -> None:
        self.vocabulary = vocabulary if vocabulary is not None else initial_words(Lane.SESSION)
        self.reads = 0

    def read(self) -> Vocabulary:
        self.reads += 1
        return self.vocabulary


class ContentsRouter(Router):
    """``Router`` 多认第三次调用（按结构化输出名），答复按 ``contents`` 脚本依次用掉，用完了答"这一轮没有"。"""

    def __init__(self) -> None:
        super().__init__()
        self.contents: list[object] = []

    async def complete_async(self, prepared: Any) -> ModelResponse:
        request = prepared.request
        name = request.response_format.name if request.response_format is not None else ""
        if name != CONTENTS_NAME:
            return await super().complete_async(prepared)
        text = "\n".join(message.content or "" for message in request.messages)
        messages = tuple((str(message.role), message.content or "") for message in request.messages)
        self.calls.append(Call("contents", name, text, messages, dict(request.response_format.schema)))
        scripted = self.contents.pop(0) if self.contents else {"contents": []}
        if isinstance(scripted, BaseException):
            raise scripted
        if isinstance(scripted, Raw):
            return ModelResponse(
                content=scripted.text, model=self.model, provider=self.provider_name, finish_reason="stop"
            )
        if isinstance(scripted, Truncated):
            return ModelResponse(
                content='{"contents": [', model=self.model, provider=self.provider_name, finish_reason="length"
            )
        return ModelResponse(
            content=json.dumps(scripted, ensure_ascii=False),
            model=self.model,
            provider=self.provider_name,
            finish_reason="stop",
        )


class Truncated:
    """答到一半被截断（``finish_reason == "length"``）。"""


class ContentsSite(Site):
    """``word_pick`` 的现场，模型换成认得第三次调用的 ``ContentsRouter``。"""

    def __init__(self, tmp_path: Path, **options: Any) -> None:
        from tests.unit.word_pick import site as pick_site

        original = pick_site.Router
        pick_site.Router = ContentsRouter  # type: ignore[misc]
        try:
            super().__init__(tmp_path, **options)
        finally:
            pick_site.Router = original  # type: ignore[misc]
        assert isinstance(self.router, ContentsRouter)
        self.contents_router: ContentsRouter = self.router


def item(
    quote: str,
    text: str,
    raised_by: str = "别人要他做",
    words: Sequence[object] = (),
    deadline: str | None = None,
) -> dict[str, Any]:
    """模型交回的一条（五格）。"""

    return {"quote": quote, "text": text, "raised_by": raised_by, "words": list(words), "deadline": deadline}


def answer(*items: dict[str, Any]) -> dict[str, Any]:
    return {"contents": list(items)}


class ScriptedChat:
    """第三次调用单测用的模型后端：按脚本依次答，记下每一次请求。"""

    provider_name = "fake"
    model = "fake-1"
    is_remote = False
    prepare = staticmethod(prepare_chat_request)

    def __init__(self, answers: Sequence[object]) -> None:
        from habitus.model_client import ProviderCapabilities

        self.capabilities = ProviderCapabilities(structured_output_mode="json_schema")
        self.answers = list(answers)
        self.requests: list[Any] = []

    async def complete_async(self, prepared: Any) -> ModelResponse:
        self.requests.append(prepared.request)
        scripted = self.answers.pop(0) if self.answers else answer()
        if isinstance(scripted, BaseException):
            raise scripted
        if isinstance(scripted, Raw):
            return ModelResponse(
                content=scripted.text, model=self.model, provider=self.provider_name, finish_reason="stop"
            )
        if isinstance(scripted, Truncated):
            return ModelResponse(
                content='{"contents": [', model=self.model, provider=self.provider_name, finish_reason="length"
            )
        return ModelResponse(
            content=json.dumps(scripted, ensure_ascii=False),
            model=self.model,
            provider=self.provider_name,
            finish_reason="stop",
        )

    def complete(self, request: Any) -> ModelResponse:  # pragma: no cover
        raise NotImplementedError

    def stream(self, request: Any) -> Any:  # pragma: no cover
        raise NotImplementedError

    def stream_async(self, request: Any) -> Any:  # pragma: no cover
        raise NotImplementedError

    def health_check(self) -> dict[str, object]:  # pragma: no cover
        return {}

    async def aclose(self) -> None:  # pragma: no cover
        return None


def structured(chat: ScriptedChat, *, validation_retries: int = 1) -> StructuredChatClient:
    config = ChatModelConfig(
        route=ProviderConfig(
            provider="fake",
            adapter="openai_compatible_chat",
            model="fake-1",
            base_url="https://example.invalid",
            credential_ref="FAKE_KEY",
        ),
        context_window_tokens=128_000,
        max_output_tokens=8_000,
        structured_output_mode="json_schema",
    )
    return StructuredChatClient(ChatClient(config, chat), validation_retries=validation_retries)


def one_turn(conversation: str, messages: Sequence[SessionMessage]) -> SessionTurn:
    (turn,) = split_turns(conversation, messages)
    return turn


__all__ = [
    "CONTENTS_NAME",
    "REPLY_MAIL",
    "WRITE_PLAN",
    "WRITE_QUOTE",
    "ContentsRouter",
    "ContentsSite",
    "Raw",
    "ScriptedChat",
    "SessionLaneConfig",
    "Truncated",
    "Vocab",
    "answer",
    "item",
    "one_turn",
    "structured",
    "datetime",
]
