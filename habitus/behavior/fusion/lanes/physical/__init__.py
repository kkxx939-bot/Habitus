"""物理 lane 的融合：上游送来一段行为，写一条判断。"""

# TODO(BHV-PHYSICAL-LANE-001): 输入形状未对过上游真实样例；没有 HTTP 端点，"没在看"的原因落树后看不到。

from habitus.behavior.fusion.lanes.physical.config import PhysicalLaneConfig
from habitus.behavior.fusion.lanes.physical.lane import PhysicalLane, UnitOutcome
from habitus.behavior.fusion.lanes.physical.ledger import AcceptedSpan, PhysicalSegmentLedger, SpanKind
from habitus.behavior.fusion.lanes.physical.model import (
    CoverageSpan,
    CoverageState,
    PhysicalDelivery,
    PhysicalDeliveryError,
    PhysicalSegment,
    parse_delivery,
)
from habitus.behavior.fusion.lanes.physical.protocol import PHYSICAL_PROTOCOL
from habitus.behavior.fusion.lanes.physical.recorder import (
    PHYSICAL_FUSION_VERSION,
    PHYSICAL_RULE_VERSION,
    PhysicalSegmentRecorder,
    UnitDisposition,
    physical_observer,
)

__all__ = [
    "PHYSICAL_FUSION_VERSION",
    "PHYSICAL_PROTOCOL",
    "PHYSICAL_RULE_VERSION",
    "AcceptedSpan",
    "CoverageSpan",
    "CoverageState",
    "PhysicalDelivery",
    "PhysicalDeliveryError",
    "PhysicalLane",
    "PhysicalLaneConfig",
    "PhysicalSegment",
    "PhysicalSegmentLedger",
    "PhysicalSegmentRecorder",
    "SpanKind",
    "UnitDisposition",
    "UnitOutcome",
    "parse_delivery",
    "physical_observer",
]
