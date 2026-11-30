"""每代报告文件 ``<scene_root>/generation/reports/<日子>.json``（数据逻辑看这里，不开 OTLP 也能看）：

- 每一步：结局、原因、耗时、起止、调模型次数（按触点）、这一步原有的报告；
- 各个退路的计数（放假数据没重读成、语义树里没做成的段……）；
- 换代时模型队列各类还欠着几项（``queue_owed``：出错重试、未封口判断的选词、同步词表；没接队列是 null）；
- 这一代读到的输入是哪一代（序列截止日、词表版本），截止日之前还没归约的空判断条数；
- 昨天没在看的时段（「未观测」空白，从这一代读到的序列里取）。

一代一份，没写成的那一代也写（看得见停在哪一步）；与完成标记同一保留期。写报告失败只记观测，不挡换代。
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

from habitus.infrastructure.store.filesystem import atomic_replace_bytes, read_regular_bytes
from habitus.runtime.generation_result import FALLBACKS, GenerationResult
from habitus.runtime.generation_trace import prune_dated

_SCHEMA = "generation_report_v1"
_MAX_BYTES = 64 * 1024 * 1024


class GenerationReports:
    def __init__(self, root: str | Path, *, artifact_root: str | Path, lane: str = "") -> None:
        self.root = Path(root)
        #: 这是哪一支的报告（两支各写各的根，报告里也写明，裁定 42）。
        self.lane = lane
        self.artifact_root = Path(artifact_root)

    def path(self, day: date) -> Path:
        return self.root / f"{day.isoformat()}.json"

    def read(self, day: date) -> dict[str, object] | None:
        try:
            raw = read_regular_bytes(self.path(day), artifact_root=self.artifact_root, max_bytes=_MAX_BYTES)
        except FileNotFoundError:
            return None
        loaded = json.loads(raw.decode("utf-8"))
        return loaded if isinstance(loaded, dict) else None

    def write(self, result: GenerationResult, *, now: datetime) -> None:
        """写这一代的报告。"""

        payload = {
            "schema": _SCHEMA,
            "lane": self.lane,
            "day": result.day.isoformat(),
            "generated_at": now.isoformat(),
            "complete": result.complete,
            "failed_step": result.failed,
            "reason": result.reason,
            "nothing": result.nothing,
            "started_at": result.started_at.isoformat(),
            "finished_at": None if result.finished_at is None else result.finished_at.isoformat(),
            "lag_seconds": result.lag_seconds,
            "inputs": {
                "series_cutoff": None if result.series_cutoff is None else result.series_cutoff.isoformat(),
                "vocabulary_version": result.vocabulary_version,
                "active_words": result.active_words,
                "waiting_words": result.waiting_words,
                "deleted_words": result.deleted_words,
                "exited_words": result.exited_words,
                "candidate_words": result.candidate_words,
                "unreduced_gaps": result.unreduced_gaps,
            },
            "fallbacks": {kind: result.fallbacks.get(kind, 0) for kind in FALLBACKS},
            "queue_owed": None if result.queue_owed is None else dict(sorted(result.queue_owed.items())),
            "unwatched": [
                {"started_at": start.isoformat(), "ended_at": end.isoformat()} for start, end in result.unwatched
            ],
            "problems": list(result.problems),
            "steps": {
                item.step: {
                    "outcome": item.outcome,
                    "reason": item.reason,
                    "duration_seconds": round(item.duration_seconds, 3),
                    "started_at": item.started_at.isoformat(),
                    "finished_at": item.finished_at.isoformat(),
                    "model_calls": item.report.get("model_calls", {}),
                    "report": {key: value for key, value in item.report.items() if key != "model_calls"},
                }
                for item in result.steps
            },
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        atomic_replace_bytes(self.path(result.day), encoded, artifact_root=self.artifact_root)

    def prune(self, newest: date, kept_days: int) -> int:
        return prune_dated(self.root, self.artifact_root, newest - timedelta(days=kept_days), suffix=".json")


__all__ = ["GenerationReports"]
