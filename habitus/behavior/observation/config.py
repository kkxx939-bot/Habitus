"""行为观测清洗层的统一容量边界。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BehaviorObservationConfig:
    max_observations_per_batch: int = 512
    max_semantics_chars: int = 2_000
    max_participants: int = 32
    max_evidence_refs: int = 64
    max_reference_chars: int = 512
    max_identifier_chars: int = 256
    max_file_bytes: int = 2_000_000
    max_files: int = 100_000

    def __post_init__(self) -> None:
        for name, value in {
            "max_observations_per_batch": self.max_observations_per_batch,
            "max_semantics_chars": self.max_semantics_chars,
            "max_participants": self.max_participants,
            "max_evidence_refs": self.max_evidence_refs,
            "max_reference_chars": self.max_reference_chars,
            "max_identifier_chars": self.max_identifier_chars,
            "max_file_bytes": self.max_file_bytes,
            "max_files": self.max_files,
        }.items():
            if value <= 0:
                raise ValueError(f"{name} must be a positive integer")


__all__ = ["BehaviorObservationConfig"]
