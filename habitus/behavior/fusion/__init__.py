"""事件融合：把上游送来的一个单位写成一条"这里发生了什么"的判断。"""

from habitus.behavior.fusion.config import BehaviorFusionConfig
from habitus.behavior.fusion.coverage import BehaviorCoverageIndex
from habitus.behavior.fusion.derivation import (
    FUSION_IMPLEMENTATION_VERSION,
    FUSION_VERSION,
    DurableFact,
    DurableJudgement,
    derive_judgements,
    judgement_payload,
)
from habitus.behavior.fusion.errors import BehaviorFusionError, BehaviorFusionLimitError
from habitus.behavior.fusion.judgement import (
    BehaviorClaim,
    BehaviorFact,
    BehaviorJudgement,
    BehaviorJudgementBatch,
    JudgementStatus,
    JudgementStatusBasis,
)
from habitus.behavior.fusion.receipt import (
    RECEIPT_SCHEMA_VERSION,
    BehaviorFusionReceipt,
    build_fusion_receipt,
    receipt_identity,
    segment_identity,
)
from habitus.behavior.fusion.receipt_store import BehaviorFusionReceiptStore
from habitus.behavior.fusion.store import JUDGEMENT_SCHEMA_VERSION, BehaviorJudgementStore

__all__ = [
    "FUSION_IMPLEMENTATION_VERSION",
    "FUSION_VERSION",
    "JUDGEMENT_SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "BehaviorClaim",
    "BehaviorCoverageIndex",
    "BehaviorFact",
    "BehaviorFusionConfig",
    "BehaviorFusionError",
    "BehaviorFusionLimitError",
    "BehaviorFusionReceipt",
    "BehaviorFusionReceiptStore",
    "BehaviorJudgement",
    "BehaviorJudgementBatch",
    "BehaviorJudgementStore",
    "DurableFact",
    "DurableJudgement",
    "JudgementStatus",
    "JudgementStatusBasis",
    "build_fusion_receipt",
    "derive_judgements",
    "judgement_payload",
    "receipt_identity",
    "segment_identity",
]
