"""归约写入层：封口的判断 → 行为树文档。"""

from habitus.behavior.reduction.errors import BehaviorReductionBusyError, BehaviorReductionError
from habitus.behavior.reduction.ledger import BehaviorReductionEntry, BehaviorReductionLedger
from habitus.behavior.reduction.payloads import (
    REDUCTION_VERSION,
    UNOBSERVED_GAP_KIND,
    UNREADABLE_GAP_KIND,
    gap_payload,
    occurrence_address,
    occurrence_payload,
)
from habitus.behavior.reduction.pending import PendingJudgements, pending_judgements
from habitus.behavior.reduction.record import ReducibleJudgement, parse_judgement_record
from habitus.behavior.reduction.runner import (
    DEFAULT_SWEEP_LOCK_TTL_SECONDS,
    BehaviorReductionReport,
    BehaviorReductionRunner,
)
from habitus.behavior.reduction.sealing import arrival_horizon, seal_horizon, sealed_gaps, sealed_indexes

__all__ = [
    "DEFAULT_SWEEP_LOCK_TTL_SECONDS",
    "REDUCTION_VERSION",
    "UNOBSERVED_GAP_KIND",
    "UNREADABLE_GAP_KIND",
    "BehaviorReductionEntry",
    "BehaviorReductionBusyError",
    "BehaviorReductionError",
    "BehaviorReductionLedger",
    "BehaviorReductionReport",
    "BehaviorReductionRunner",
    "PendingJudgements",
    "ReducibleJudgement",
    "pending_judgements",
    "gap_payload",
    "occurrence_address",
    "occurrence_payload",
    "parse_judgement_record",
    "arrival_horizon",
    "seal_horizon",
    "sealed_gaps",
    "sealed_indexes",
]
