"""每代报告文件 ``<scene_root>/<lane>/generation/reports/<日子>.json``（数据逻辑看这里，不开 OTLP 也能看）。"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

from habitus.infrastructure.store.filesystem import atomic_replace_bytes, read_regular_bytes
from habitus.runtime.dated_files import prune_dated
from habitus.runtime.generation_result import GenerationResult

_SCHEMA = "generation_report_v2"
_MAX_BYTES = 64 * 1024 * 1024


class GenerationReports:
    def __init__(self, root: str | Path, *, artifact_root: str | Path, lane: str = "") -> None:
        self.root = Path(root)
        #: 这是哪一支的报告（两支各写各的根，报告里也写明）。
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
                    "report": dict(item.report),
                }
                for item in result.steps
            },
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        atomic_replace_bytes(self.path(result.day), encoded, artifact_root=self.artifact_root)

    def prune(self, newest: date, kept_days: int) -> int:
        return prune_dated(self.root, self.artifact_root, newest - timedelta(days=kept_days), suffix=".json")


__all__ = ["GenerationReports"]
