"""从同一不可变 ConversationSegment 并行生成工作流产品。"""

from __future__ import annotations

import inspect
from asyncio import gather
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any

from habitus.memory.conversation import ConversationAddress
from habitus.memory.conversation.summary import ConversationSummaryService
from habitus.memory.editor.engine import MemoryEditor, MemoryEditorPlan
from habitus.memory.editor.extraction import MemoryTurnContext
from habitus.pre.conversation import ConversationSegment, ConversationSegmentSummary

_USE_SOURCE_SEGMENT = object()


@dataclass(frozen=True)
class MemorySegmentProducts:
    """一次 Segment 对应的过程摘要和长期记忆纯计划。"""

    summary: ConversationSegmentSummary
    editor_plan: MemoryEditorPlan


class MemorySegmentProductBuilder:
    """并行计算两个只读同一不可变 Segment 的独立产品。"""

    def __init__(
        self,
        summary_service: ConversationSummaryService,
        editor: MemoryEditor,
    ) -> None:
        self.summary_service = summary_service
        self.editor = editor

    async def build(
        self,
        address: ConversationAddress,
        segment: ConversationSegment,
        *,
        editor_segment: ConversationSegment | None | object = _USE_SOURCE_SEGMENT,
        turn_context: MemoryTurnContext | None = None,
    ) -> MemorySegmentProducts:
        """等待两个分支全部收束后返回，任一失败都不产生可提交结果。"""

        if editor_segment is _USE_SOURCE_SEGMENT:
            resolved_editor_segment = segment
        elif editor_segment is None:
            resolved_editor_segment = None
        elif isinstance(editor_segment, ConversationSegment):
            resolved_editor_segment = editor_segment
        else:
            raise TypeError("editor_segment must be ConversationSegment or None")
        if resolved_editor_segment is None:
            summary = await self.summary_service.get_or_create(address, segment)
            return MemorySegmentProducts(
                summary=summary,
                editor_plan=MemoryEditorPlan.deferred_until_turn_boundary(),
            )
        plan_fn: Any = self.editor.plan
        plan_coro: Awaitable[MemoryEditorPlan] = (
            plan_fn(resolved_editor_segment, turn_context=turn_context, address=address)
            if "address" in inspect.signature(self.editor.plan).parameters
            else plan_fn(resolved_editor_segment, turn_context=turn_context)
        )
        summary_result, plan_result = await gather(
            self.summary_service.get_or_create(address, segment),
            plan_coro,
            return_exceptions=True,
        )
        if isinstance(summary_result, BaseException):
            raise summary_result
        if isinstance(plan_result, BaseException):
            raise plan_result
        return MemorySegmentProducts(summary=summary_result, editor_plan=plan_result)


__all__ = ["MemorySegmentProductBuilder", "MemorySegmentProducts"]
