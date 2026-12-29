"""还没归约的判断的只读读法（跨包的桥，所以住在组合根）：判断存储里尚未归约的（存储里有且账本里没有，``reduction.pending_judgements``——归约每轮第一步用的同一个函数）。"""

from __future__ import annotations

from datetime import date, tzinfo

from habitus.behavior.fusion.store import BehaviorJudgementStore
from habitus.behavior.reduction.ledger import BehaviorReductionLedger
from habitus.behavior.reduction.pending import pending_judgements


class WordedFromJudgements:
    """白天判读没落树的判断：判断存储 + 消费账本，不问模型。"""

    def __init__(self, judgements: BehaviorJudgementStore, ledger: BehaviorReductionLedger) -> None:
        self.judgements = judgements
        self.ledger = ledger

    def worded(self) -> tuple[dict[str, object], ...]:
        """还没归约、判断上带着选词结果的可读判断（会话一支），每条交普通值：节点身份 ``chain_digest``、``name``、``summary``、
        ``started_at``、``last_observed_at``（带本地偏移）、``kind_token``（换算前的原样）。不问模型。"""

        return tuple(
            {
                "chain_digest": record.chain_digest,
                "name": record.behavior,
                "summary": record.summary,
                "started_at": record.started_at,
                "last_observed_at": record.last_observed_at,
                "kind_token": record.kind_token,
            }
            for record in pending_judgements(self.judgements, self.ledger).occurrences
            if record.kind_token is not None
        )


def unreduced_gaps(
    judgements: BehaviorJudgementStore, ledger: BehaviorReductionLedger, *, cutoff: date, zone: tzinfo
) -> int:
    """截止日之前（本地日）还没归约的空判断条数：不是 0 时换代不做（读序列会漏掉没在看的空白）。"""

    return sum(
        1 for gap in pending_judgements(judgements, ledger).gaps if gap.started_at.astimezone(zone).date() < cutoff
    )


__all__ = ["WordedFromJudgements", "unreduced_gaps"]
