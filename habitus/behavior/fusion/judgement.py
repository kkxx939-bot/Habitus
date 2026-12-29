"""行为判断：融合层的唯一产物。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from habitus.behavior.fusion.errors import BehaviorFusionError
from habitus.behavior.kinds.ids import KindIdError, lane_of_token
from habitus.behavior.model import BehaviorNameTooLongError, behavior_name


class JudgementStatus(str, Enum):
    """这次行为在这条判断成立的时刻处于什么状态。"""

    ONGOING = "ongoing"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    ABANDONED = "abandoned"


class JudgementStatusBasis(str, Enum):
    """这个状态是怎么知道的。"""

    OBSERVED = "observed"
    INFERRED = "inferred"
    OBSERVATION_LOST = "observation_lost"
    # 只用在 behavior 为空的判断上：这段时间不是"看了没读懂"，而是上游说它没在看（没戴、充电、没数据）。
    # 归约据此把这段落成「未观测」的空白，而不是「没读懂」。
    UNOBSERVED = "unobserved"
    # 只用在 behavior 为空的判断上：在看，但系统出了问题没读成（模型调不通、抛异常、材料坏）。
    # 归约据此落成「错误」的空白，而不是「没读懂」（模型读了、给不出结论）。
    ERROR = "error"


@dataclass(frozen=True)
class BehaviorFact:
    """构成一个目标行为事件的一条行为事实。"""

    semantics: str
    fragment_nos: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.semantics.strip():
            raise BehaviorFusionError("a behavior fact must carry semantics")
        if not self.fragment_nos:
            raise BehaviorFusionError("a behavior fact must reference at least one fragment")


@dataclass(frozen=True)
class BehaviorClaim:
    """判断的内容。"""

    behavior: str | None
    goal: str | None
    summary: str | None
    basis: tuple[BehaviorFact, ...]
    kind_token: str | None = None

    def __post_init__(self) -> None:
        if self.behavior is None:
            # 读不懂的那一层：不能同时又说得出目标或摘要。
            if self.goal is not None or self.summary is not None or self.basis or self.kind_token is not None:
                raise BehaviorFusionError("an unreadable claim must not carry goal, summary, basis or a kind token")
            return
        if self.kind_token is not None:
            try:
                lane_of_token(self.kind_token)
            except KindIdError as exc:
                raise BehaviorFusionError(f"kind token is neither a word id nor a marker: {self.kind_token!r}") from exc
        # behavior 名将来就是行为树的地址身份；不合格的名字若放行落盘，会在归约封口后才炸、
        # 且无自愈路径（正确性不依赖模型：在这里打回，模型换个说法重试即可）。
        try:
            behavior_name(self.behavior)
        except BehaviorNameTooLongError as exc:
            raise BehaviorFusionError(
                "behavior name is too long for a tree address; describe the behaviour in fewer words"
            ) from exc
        except (TypeError, ValueError) as exc:
            raise BehaviorFusionError(f"behavior name is not usable as a tree address ({exc}); rephrase it") from exc
        if self.summary is None:
            raise BehaviorFusionError("a readable claim must carry a summary")
        # goal 与 basis 的空非空互不约束：锁门、喝水说不出目标却有步骤；一次交谈有目标却未必
        # 分得出步骤。它们描述的是现实的形状，不是我们产物的自洽。

    @property
    def is_readable(self) -> bool:
        return self.behavior is not None


@dataclass(frozen=True)
class BehaviorJudgement:
    """一条行为判断。"""

    judgement_no: int
    covers: tuple[int, ...]
    subjects: tuple[str, ...]
    claim: BehaviorClaim
    status: JudgementStatus | None
    status_basis: JudgementStatusBasis | None

    def __post_init__(self) -> None:
        if self.judgement_no <= 0:
            raise BehaviorFusionError("judgement_no must be a positive integer")
        if not self.covers:
            raise BehaviorFusionError("a judgement must cover at least one fragment")
        if not self.claim.is_readable:
            if self.subjects or self.status is not None:
                raise BehaviorFusionError("an unreadable judgement must not carry subjects or a status")
            if self.status_basis not in (None, JudgementStatusBasis.UNOBSERVED, JudgementStatusBasis.ERROR):
                raise BehaviorFusionError("a judgement without a behaviour can only say it was unobserved or failed")
        else:
            if not self.subjects:
                raise BehaviorFusionError("a readable judgement must name at least one subject")
            if len(set(self.subjects)) != len(self.subjects):
                raise BehaviorFusionError("subjects must not repeat")
            if self.status is None or self.status_basis is None:
                raise BehaviorFusionError("a readable judgement must carry a status and its basis")
            if self.status_basis in (JudgementStatusBasis.UNOBSERVED, JudgementStatusBasis.ERROR):
                raise BehaviorFusionError("a readable judgement cannot be unobserved or failed")
        # ``basis`` 引用的帧必须落在本判断覆盖的范围内——这是我们自己的产物是否自洽，不是在
        # 规定现实中的动作该覆盖哪些帧。
        covered = set(self.covers)
        for fact in self.claim.basis:
            outside = sorted(set(fact.fragment_nos) - covered)
            if outside:
                raise BehaviorFusionError(
                    f"judgement[{self.judgement_no}] basis references fragments it does not cover: {outside}"
                )


@dataclass(frozen=True)
class BehaviorJudgementBatch:
    """一次融合产出的全部判断。"""

    judgements: tuple[BehaviorJudgement, ...]

    @property
    def readable(self) -> tuple[BehaviorJudgement, ...]:
        return tuple(item for item in self.judgements if item.claim.is_readable)


__all__ = [
    "BehaviorClaim",
    "BehaviorFact",
    "BehaviorJudgement",
    "BehaviorJudgementBatch",
    "JudgementStatus",
    "JudgementStatusBasis",
]
