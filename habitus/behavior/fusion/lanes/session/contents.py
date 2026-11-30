"""记内容：会话 lane 每轮的第三次模型调用（裁定 117），把这一轮里压在他身上、还没了结的事记成几条。

只记、不拿来算：结果随这一轮的判断落盘、落到事件的 ``contents`` 上，没有读者。描述、选词那两次调用不知道它。

交回三种结果，在盘上分得开：

- 几条内容：记了；
- 空元组：记了，这一轮没有；
- None：没记成——整份不合格重问用尽（含被截断）、模型用不了、内容被拦、确定性失败。这一轮照常落树，不是「错误」，不进重试堆。

给模型看的：这一轮、整张词表，和这场对话里之前的几轮（只当背景，用选词那次的同一份：lane 在选词之前用 ``earlier_turns``
读出、交给 ``note``；没接就写"没有"）。
"原话"仍只认这一轮他说的话（决定 521）。

某一条不合（见 ``contents_prompt``）：带着每一条的错误重问 ``content_repairs`` 次，最后仍不合的那几条丢掉、其余照记。重问那次
整个失败的，退回上一次答复里合格的几条。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import datetime, tzinfo
from typing import Any, Protocol, cast

from habitus.behavior.fusion.judgement import BehaviorContent
from habitus.behavior.fusion.lanes.session.config import SessionLaneConfig
from habitus.behavior.fusion.lanes.session.contents_prompt import (
    checked,
    contents_json_schema,
    contents_shape,
    contents_system,
    contents_user,
    repair_note,
)
from habitus.behavior.fusion.lanes.session.material import render_turn, spoken
from habitus.behavior.fusion.lanes.session.model import SessionTurn
from habitus.behavior.kinds.model import Vocabulary
from habitus.model_client import (
    MODEL_DETERMINISTIC,
    MODEL_REFUSED,
    MODEL_UNAVAILABLE,
    ChatMessage,
    ChatRequest,
    ModelStructuredOutputError,
    StructuredChatClient,
)

#: 这一次调用失败的几种：都按"没记成"处理，不连累这一轮的描述与选词。
NOT_NOTED: tuple[type[BaseException], ...] = (
    ModelStructuredOutputError,
    *MODEL_UNAVAILABLE,
    *MODEL_REFUSED,
    *MODEL_DETERMINISTIC,
)
_NAME = "behavior_session_contents"
_LOGGER = logging.getLogger(__name__)


class VocabularyReader(Protocol):
    """此刻的词表（生产里是这一支的词表状态存储）。"""

    def read(self) -> Vocabulary: ...


class EarlierReader(Protocol):
    """这场对话里时刻早于 ``at`` 的几轮，每轮一段已拼好的文字（生产里是选词器进程里记着的那一份）。"""

    def earlier(self, conversation: str, at: datetime) -> Sequence[str]: ...


class SessionContentsNoter:
    """每轮第三次调用：一轮进，几条内容（或 None）出。材料只在这一次调用里用，不落盘（裁定 33）。"""

    def __init__(
        self,
        client: StructuredChatClient,
        vocabulary: VocabularyReader,
        *,
        zone: tzinfo,
        config: SessionLaneConfig | None = None,
        earlier: EarlierReader | None = None,
    ) -> None:
        self.client = client
        self.vocabulary = vocabulary
        self.zone = zone
        self.config = config or SessionLaneConfig()
        #: 之前的几轮从哪读（组合根接选词器；没接就当没有）。
        self.earlier = earlier

    def earlier_turns(self, turn: SessionTurn) -> tuple[str, ...] | None:
        """这场对话里这一轮之前的几轮（没接就是空的）。要在选词之前读：选完词选词器把这一轮记进去，这场对话记满了时会
        挤掉最早的一轮，之后再读就和选词那次看到的不一样了。读不出（我们自己这一侧的毛病）是 None：这一轮没记成，写进日志，
        不连累描述与选词。"""

        if self.earlier is None:
            return ()
        try:
            return tuple(self.earlier.earlier(turn.identity, turn.instructed_at.astimezone(self.zone)))
        except Exception as exc:
            _LOGGER.warning("session contents not noted for turn %s: %s: %s", turn.key, type(exc).__name__, exc)
            return None

    async def note(self, turn: SessionTurn, earlier: tuple[str, ...] | None) -> tuple[BehaviorContent, ...] | None:
        """``turn`` 是给描述看的同一份（出口已记过回话的提问已剔掉），``earlier`` 是选词之前用 ``earlier_turns`` 读的。
        没料到的异常（我们自己这一侧的毛病）同样只让这一轮没记成、写进日志：这一步只记不用，不能连累这一轮的描述与选词
        （被杀 / 取消照常往上走）。"""

        if earlier is None:
            return None
        try:
            return await self._note(turn, earlier)
        except Exception as exc:
            _LOGGER.warning("session contents not noted for turn %s: %s: %s", turn.key, type(exc).__name__, exc)
            return None

    async def _note(self, turn: SessionTurn, earlier: tuple[str, ...]) -> tuple[BehaviorContent, ...] | None:
        vocabulary = self.vocabulary.read()
        local = turn.instructed_at.astimezone(self.zone)
        user = contents_user(earlier, f"{local:%Y-%m-%d %H:%M}", render_turn(turn, config=self.config))
        request = ChatRequest(
            messages=(
                ChatMessage(role="system", content=contents_system(vocabulary)),
                ChatMessage(role="user", content=user),
            ),
            max_output_tokens=self.config.contents_max_output_tokens,
        )
        said = spoken(turn, config=self.config)
        try:
            answer = await self._ask(request)
        except NOT_NOTED:
            return None
        result = checked(answer[1], said=said, vocabulary=vocabulary, config=self.config)
        for _ in range(self.config.content_repairs):
            if not result.problems:
                break
            repair = ChatRequest(
                messages=(
                    *request.messages,
                    ChatMessage(role="assistant", content=answer[0]),
                    ChatMessage(role="user", content=repair_note(result.problems)),
                ),
                max_output_tokens=self.config.contents_max_output_tokens,
            )
            try:
                answer = await self._ask(repair)
            except NOT_NOTED:
                break  # 重问那次整个失败：退回上一次答复里合格的几条
            request = repair
            result = checked(answer[1], said=said, vocabulary=vocabulary, config=self.config)
        return result.kept

    async def _ask(self, request: ChatRequest) -> tuple[str, tuple[Mapping[str, Any], ...]]:
        response = await self.client.complete_json_async(
            request, schema=contents_json_schema(), name=_NAME, validator=contents_shape
        )
        return response.raw_text, cast(tuple[Mapping[str, Any], ...], response.value)


__all__ = ["NOT_NOTED", "EarlierReader", "SessionContentsNoter", "VocabularyReader"]
