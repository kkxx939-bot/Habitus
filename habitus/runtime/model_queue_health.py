"""模型队列在健康面上要人看的（``runtime.health`` 读；都是 non-critical，清完、恢复后各项自己消掉）。"""

from __future__ import annotations

from datetime import datetime

from habitus.runtime.model_queue_state import ModelQueueState, QueueSettings


def queue_problems(state: ModelQueueState, settings: QueueSettings, now: datetime) -> list[tuple[str, str]]:
    """（检查项的名字, 说明）；没有要报的是空。"""

    owed = {category: count for category, count in state.owed_now().items() if count}
    found: list[tuple[str, str]] = []
    waited = state.oldest_wait_seconds(now)
    if sum(owed.values()) >= settings.warning_items or (owed and waited >= settings.warning_wait_seconds):
        counts = ", ".join(f"{category}={count}" for category, count in owed.items())
        found.append(("model_queue_backlog", f"owed {sum(owed.values())}: {counts}; oldest waited {waited:.0f}s"))
    crossed = {category: count for category, count in state.crossed.items() if count and owed.get(category)}
    if crossed:
        detail = ", ".join(f"{category}×{count}" for category, count in sorted(crossed.items()))
        found.append(("model_queue_crossed", f"work owed across generations: {detail}"))
    if state.errors:
        detail = ", ".join(f"{category}: {code}" for category, code in sorted(state.errors.items()))
        found.append(("model_queue_scan", f"cannot read what is owed: {detail}"))
    return found


__all__ = ["queue_problems"]
