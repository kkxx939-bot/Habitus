"""还没封口的判断的选词：判断存储里尚未归约、判断上没带选词结果的（物理 lane），提前用归约的同一个选词器选好，按节点身份缓存。

这是一座桥，所以住在组合根：behavior 对 foresight 零知识，foresight 不读行为侧的任何存储（架构测试钉死）。桥上一个判断都不发明：

- 哪些判断算"没封口"：``reduction.pending_judgements``——归约每轮第一步用的同一个函数（存储里有且账本里没有；坏记录隔离）。
- 选的哪个词（裁定 101）：判断上带着选词结果的（会话 lane）不选；没带的（物理 lane）用归约的同一个选词器选、按节点身份缓存。
  归约封口时照常再选一次，这里的结果不写回任何地方。

选词要调模型：``prepare``（异步，那一拍与模型队列调）选新出现的没带结果的判断。模型此刻用不了就留着下一拍再选（模型调不通不停
一天）。这一份被内容安全拦下、输入超长（``KindModelOutputError``）同一份再问也一样：按错误处理，记进缓存为"选不出"、不再问、
不算欠（裁定 102）。缓存只在进程里，重启后会再问一次。模型队列按 ``unclassified`` 认欠账。

白天实时记过线（裁定 119）另有一个只读的读法 ``WordedFromJudgements.worded``：还没归约、判断上带着选词结果的可读判断，只交
普通值，不剔除、不换算、不认词（那几条规矩在 ``series.reader``，这里不抄第二份）。它只要判断存储和消费账本、不要选词器，行为侧装
会话一支时就造，不借那一拍与模型队列用的这座桥。
"""

from __future__ import annotations

from datetime import date, datetime, tzinfo

from habitus.behavior.fusion.store import BehaviorJudgementStore
from habitus.behavior.kinds.calls import KindModelOutputError
from habitus.behavior.reduction.kinds_step import KindStamping, record_material
from habitus.behavior.reduction.ledger import BehaviorReductionLedger
from habitus.behavior.reduction.pending import pending_judgements
from habitus.behavior.reduction.record import ReducibleJudgement
from habitus.model_client import MODEL_UNAVAILABLE

#: 缓存里"选不出"（被拦、超长）的记法：不是任何 lane 的编号。
_UNPICKABLE = ""


class UnsealedFromJudgements:
    """``UnsealedReader`` 的生产实现：判断存储 + 消费账本 + 归约的选词器。"""

    def __init__(
        self,
        judgements: BehaviorJudgementStore,
        ledger: BehaviorReductionLedger,
        stamping: KindStamping,
    ) -> None:
        self.judgements = judgements
        self.ledger = ledger
        self.stamping = stamping
        #: 节点身份 → 选词结果（只缓存判断上没带结果的；只留还没封口的）。被拦、超长的记 ``_UNPICKABLE``。
        self._picked: dict[str, str] = {}
        #: 最近一次 ``prepare`` 因模型此刻用不了没选成时的那个异常（选成了、或没有要选的是 None）：模型队列读它，
        #: 好分清是整体性的故障还是这一项自己没做成。
        self.unavailable: BaseException | None = None

    async def prepare(self, *, until: datetime) -> None:
        """把判断上没带选词结果、还没选过的未封口判断交选词器。模型这一拍不可用（``MODEL_UNAVAILABLE``）就留着不选（下一拍
        再试），不让这一拍因此失败；这一份被拦、输入超长的这一拍跳过；配置错误照样抛出来——吞掉它会让每一拍都悄悄选不上。"""

        if until.utcoffset() is None:
            raise ValueError("until must be a timezone-aware datetime")
        self.unavailable = None
        picker = self.stamping.picker
        if picker is None:
            return
        for record in self._unpicked():
            material = record_material(record, max_steps=picker.config.prompt_max_steps)
            if material is None:
                continue
            try:
                self._picked[record.chain_digest] = await picker.pick_record(material, at=record.started_at)
            except MODEL_UNAVAILABLE as exc:
                self.unavailable = exc
                return
            except KindModelOutputError:
                # 这一份被拦、输入超长：按错误处理，不再问（同一份再问也一样）；此刻场景里这一行不带词，归约封口时照常处理
                self._picked[record.chain_digest] = _UNPICKABLE

    def _unpicked(self) -> list[ReducibleJudgement]:
        """还没选过词的未封口判断（判断上没带结果、缓存里也没有）；已封口的从缓存里清掉。不问模型。"""

        records = pending_judgements(self.judgements, self.ledger).occurrences
        alive = {record.chain_digest for record in records}
        self._picked = {key: value for key, value in self._picked.items() if key in alive}
        return [record for record in records if record.kind_token is None and record.chain_digest not in self._picked]

    def unclassified(self) -> int:
        """还没选过词的未封口判断条数（会话 lane 的判断都带着结果，不算）。"""

        return 0 if self.stamping.picker is None else len(self._unpicked())


class WordedFromJudgements:
    """白天实时记过线读没落树的判断：判断存储 + 消费账本，不问模型。"""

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
    """截止日之前（本地日）还没归约的空判断条数：换代按槽留余量，等这几槽里归约把没在看的空白落树——这个数正常应为 0。"""

    return sum(
        1 for gap in pending_judgements(judgements, ledger).gaps if gap.started_at.astimezone(zone).date() < cutoff
    )


__all__ = ["UnsealedFromJudgements", "WordedFromJudgements", "unreduced_gaps"]
