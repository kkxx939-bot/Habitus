"""一轮太长、按段分开抽取时，给这一段带上的同轮上下文。"""

from __future__ import annotations

from dataclasses import dataclass, replace

from habitus.pre.conversation import (
    ConversationMessage,
    ConversationMessageRole,
    ConversationSegmentSummary,
)


@dataclass(frozen=True)
class MemoryTurnContext:
    """同一轮里本段以外的材料，只帮模型理解这一段在做什么，不是事实来源。"""

    opening_prompts: tuple[ConversationMessage, ...]
    earlier_summaries: tuple[ConversationSegmentSummary, ...]
    earlier_segment_count: int

    def __post_init__(self) -> None:
        if any(message.role is not ConversationMessageRole.PROMPT for message in self.opening_prompts):
            raise TypeError("opening_prompts must be a tuple of PROMPT messages")
        if self.earlier_segment_count < len(self.earlier_summaries):
            raise ValueError("earlier_segment_count must cover every earlier summary")

    @property
    def omitted_earlier_segment_count(self) -> int:
        return self.earlier_segment_count - len(self.earlier_summaries)

    def without_oldest_summary(self) -> MemoryTurnContext:
        """去掉最早的一份段摘要：预算放不下时先舍远的，离本段最近的留到最后。"""

        if not self.earlier_summaries:
            raise ValueError("turn context has no earlier summary left to omit")
        return replace(self, earlier_summaries=self.earlier_summaries[1:])


__all__ = ["MemoryTurnContext"]
