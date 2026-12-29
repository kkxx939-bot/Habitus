"""行为侧"处理完了没有"的账坏了的会话源（BROKEN_OUTCOME / CORRUPTED）。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path

from habitus.conversation.source.model import ConversationSourceEnvelope
from habitus.conversation.source.receipt import ConversationSourceConsumer
from habitus.infrastructure.store.filesystem import (
    DurablePathIntegrityError,
    ImmutableArtifactConflictError,
    atomic_create_bytes,
    durable_unlink,
)


class SourceSalvage:
    def __init__(
        self,
        root: str | Path,
        *,
        salvagers: Mapping[ConversationSourceConsumer, Callable[[ConversationSourceEnvelope], object]],
    ) -> None:
        resolved = {ConversationSourceConsumer(key): value for key, value in salvagers.items()}
        self.root = Path(root).expanduser().absolute()
        self.directory = self.root / "lifecycle" / "salvaged"
        self.salvagers = resolved

    def salvages(self, consumer: ConversationSourceConsumer) -> bool:
        return ConversationSourceConsumer(consumer) in self.salvagers

    def salvage(self, envelope: ConversationSourceEnvelope, consumer: ConversationSourceConsumer) -> None:
        if not self.salvages(consumer):
            raise ValueError(f"{ConversationSourceConsumer(consumer).value} sources are not salvaged")
        self.salvagers[ConversationSourceConsumer(consumer)](envelope)
        payload = json.dumps(
            {"source_id": envelope.source_id, "consumer": ConversationSourceConsumer(consumer).value}, sort_keys=True
        ).encode("utf-8")
        try:
            atomic_create_bytes(self._path(envelope.source_id, consumer), payload, artifact_root=self.root)
        except (ImmutableArtifactConflictError, DurablePathIntegrityError):
            pass  # 已经记过

    def contains(self, source_id: str, consumer: ConversationSourceConsumer) -> bool:
        return self.salvages(consumer) and self._path(source_id, consumer).is_file()

    def discard(self, source_id: str) -> int:
        """这份源释放了：它的标记一起删。"""

        return sum(
            1 for consumer in self.salvagers if durable_unlink(self._path(source_id, consumer), artifact_root=self.root)
        )

    def _path(self, source_id: str, consumer: ConversationSourceConsumer) -> Path:
        key = f"{source_id}/{ConversationSourceConsumer(consumer).value}"
        return self.directory / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]}.json"


__all__ = ["SourceSalvage"]
