"""同一 Source Consumer 出现多个孤儿 Output 时的显式人工修复入口。"""

from __future__ import annotations

from dataclasses import dataclass

from habitus.conversation.source.delivery import ConversationConsumerDelivery
from habitus.conversation.source.model import ConversationSourceEnvelope, ConversationSourceError
from habitus.conversation.source.receipt import ConversationSourceConsumer


class ConversationSourceRepairError(ConversationSourceError):
    """当前状态不满足显式修复的前提。"""


@dataclass(frozen=True)
class ConversationSourceRepairResult:
    """一次修复保留和删除了哪些 Output；供运维审计。"""

    source_id: str
    consumer: ConversationSourceConsumer
    retained_output_id: str
    removed_output_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "consumer", ConversationSourceConsumer(self.consumer))
        if not self.removed_output_ids:
            raise ValueError("repair result must record at least one removed output")
        if self.retained_output_id in self.removed_output_ids:
            raise ValueError("retained output cannot also be removed")


class ConversationSourceOutputRepair:
    """只处理"无 Outcome 且存在多个 Output"这一种确定性可修复的损坏。"""

    def __init__(self, delivery: ConversationConsumerDelivery) -> None:
        self.delivery = delivery

    def repair(
        self,
        source: ConversationSourceEnvelope,
        consumer: ConversationSourceConsumer,
    ) -> ConversationSourceRepairResult:
        """按当前 Processor 身份保留唯一吻合的 Output，删除其余陈旧 Output。"""

        resolved = ConversationSourceConsumer(consumer)
        implementation = self.delivery.consumers[resolved]
        outputs = implementation.output_store
        if self.delivery.outcomes.read(source.source_id, resolved) is not None:
            raise ConversationSourceRepairError("repair only applies before a durable outcome exists")
        existing = outputs.list(source)
        if len(existing) < 2:
            raise ConversationSourceRepairError("repair requires more than one orphan output")
        expected = outputs.expected_output_id(source, implementation.processor_fingerprint)
        retained = tuple(output for output in existing if outputs.ref(output).output_id == expected)
        if len(retained) != 1:
            raise ConversationSourceRepairError(
                "no orphan output matches the current processor fingerprint; "
                "resolve it manually before retrying delivery"
            )
        removed: list[str] = []
        for output in existing:
            output_id = outputs.ref(output).output_id
            if output_id == expected:
                continue
            outputs.remove(source, output_id)
            removed.append(output_id)
        return ConversationSourceRepairResult(
            source_id=source.source_id,
            consumer=resolved,
            retained_output_id=expected,
            removed_output_ids=tuple(sorted(removed)),
        )


__all__ = [
    "ConversationSourceOutputRepair",
    "ConversationSourceRepairError",
    "ConversationSourceRepairResult",
]
