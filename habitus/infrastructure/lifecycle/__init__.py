"""生命周期的基础设施：参与者协议、重试账、容量快照。"""

from habitus.infrastructure.lifecycle.capacity import CapacityReading, CapacitySnapshot, CapacitySnapshotStore
from habitus.infrastructure.lifecycle.participant import LifecycleContext, LifecycleParticipant, ParticipantReport
from habitus.infrastructure.lifecycle.retry import (
    FailureKind,
    RetryDecision,
    RetryEntry,
    RetryLedger,
    RetryLedgerFullError,
)

__all__ = [
    "CapacityReading",
    "CapacitySnapshot",
    "CapacitySnapshotStore",
    "FailureKind",
    "LifecycleContext",
    "LifecycleParticipant",
    "ParticipantReport",
    "RetryDecision",
    "RetryEntry",
    "RetryLedger",
    "RetryLedgerFullError",
]
