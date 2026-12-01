"""会话一支的「未观测」：系统没在跑的那一段（关机、合盖、进程没起来）写成一条空判断（裁定 99、121）。

会话一支的归约循环每一轮先量空当（``judge_unwatched`` 是判法），离确知在看到的那一刻超过容差，就把 ``[那一刻, 此刻)`` 交到
这里：一条 behavior 为空、依据写着"没在看"（``unobserved``）的判断，两条凭据（这一段的开头与结尾），回执与覆盖照常落——与物理
一支写没在看的时段同一种写法（``fusion/writing.py``），之后由会话一支的归约落成「未观测」空白（``reduction.payloads``）。这里
不碰行为树，也不拿 sweep 锁。

身份只由这一段的起止派生（判定时刻取结尾），同一段重写幂等；凭据已被回执覆盖的不再写。写到一半的（凭据落了、覆盖记录没落）
由 ``complete`` 沿用盘上那份信封补完：只落了凭据的那一份会一直钉住封口视界。
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo

from habitus.behavior.fusion.coverage import BehaviorCoverageIndex
from habitus.behavior.fusion.judgement import BehaviorClaim, BehaviorJudgement, JudgementStatusBasis
from habitus.behavior.fusion.lanes.session.protocol import SESSION_PROTOCOL
from habitus.behavior.fusion.lanes.session.recorder import session_observer
from habitus.behavior.fusion.receipt_store import BehaviorFusionReceiptStore
from habitus.behavior.fusion.store import BehaviorJudgementStore
from habitus.behavior.fusion.writing import FusionVersions, publish_judgement
from habitus.behavior.observation import (
    BehaviorObservation,
    BehaviorObservationBatch,
    BehaviorObservationEnvelope,
    BehaviorObservationStore,
)

#: 这条写法不调模型、没有提示词：版本只标"这条记录是哪一版规则写的"。
UNWATCHED_FUSION_VERSION = "behavior_session_unwatched_v1"
UNWATCHED_RULE_VERSION = "behavior_session_unwatched_rule_v1"
#: 凭据的来源身份：不是哪个会话，是系统自己（会话号不会带冒号前缀的这一段）。
UNWATCHED_OBSERVER = session_observer("system:unwatched")
#: 凭据 ``evidence_refs`` 里这一段起止的写法：``unwatched#<开头 UTC>#<结尾 UTC>``。
_KEY_TAG = "unwatched"


@dataclass(frozen=True)
class UnwatchedVerdict:
    """量一次空当的结论：要写成「未观测」的那一段（没有是 None），与写成以后记号推到哪一刻。"""

    span: tuple[datetime, datetime] | None
    mark: datetime


def judge_unwatched(
    now: datetime,
    *,
    filed: datetime | None,
    finished: datetime | None,
    completed: Iterable[datetime],
    tolerance: timedelta,
) -> UnwatchedVerdict:
    """确知在看到的那一刻取三样里最晚的：记号里的时刻 ``filed``、这个进程上一轮跑完的时刻 ``finished``、这一轮补完的各段的结尾
    ``completed``。三样都没有是第一次启动：不写，记号写成此刻。此刻离那一刻超过 ``tolerance``（正好等于、此刻早于那一刻都不算）
    就写 ``[那一刻, 此刻)``；没超过时记号只往前推（此刻与 ``filed`` 里晚的那个）。"""

    known = [value for value in (filed, finished, *completed) if value is not None]
    if not known:
        return UnwatchedVerdict(None, now)
    watched = max(known)
    if now - watched > tolerance:
        return UnwatchedVerdict((watched, now), now)
    return UnwatchedVerdict(None, now if filed is None else max(now, filed))


class SessionUnwatchedRecorder:
    """一段没在看的时间 → 两条凭据 + 一条空判断（依据 ``unobserved``）+ 一份回执。"""

    def __init__(
        self,
        *,
        observations: BehaviorObservationStore,
        judgements: BehaviorJudgementStore,
        receipts: BehaviorFusionReceiptStore,
        coverage: BehaviorCoverageIndex,
        primary_subject: str,
        zone: tzinfo,
        clock: Callable[[], datetime],
    ) -> None:
        if not primary_subject:
            raise ValueError("primary_subject must be non-empty text")
        self.observations = observations
        self.judgements = judgements
        self.receipts = receipts
        self.coverage = coverage
        self.primary_subject = primary_subject
        self.zone = zone
        self.clock = clock

    def record(self, started_at: datetime, ended_at: datetime) -> str | None:
        """写 ``[started_at, ended_at)`` 这一段；返回判断编号，已经写完过的返回 None。"""

        if started_at.utcoffset() is None or ended_at.utcoffset() is None:
            raise ValueError("an unwatched span needs timezone-aware bounds")
        if not started_at < ended_at:
            raise ValueError("an unwatched span must end after it starts")
        key = f"{_KEY_TAG}#{_instant(started_at)}#{_instant(ended_at)}"
        evidence = self._evidence(key, started_at, ended_at)
        if {item.observation_id for item in evidence} <= self.coverage.covered_observation_ids():
            return None
        envelope = BehaviorObservationEnvelope.create(
            observer_id=UNWATCHED_OBSERVER,
            protocol=SESSION_PROTOCOL,
            batch=BehaviorObservationBatch(observer_id=UNWATCHED_OBSERVER, observations=evidence),
            delivery_id=hashlib.sha256(key.encode("utf-8")).hexdigest(),
            recorded_at=max(self.clock(), ended_at),
            config=self.observations.config,
        )
        return self._publish(envelope, ended_at)

    def complete(self) -> tuple[tuple[datetime, datetime], ...]:
        """把写到一半的「未观测」补完：观察者是 ``system:unwatched``、凭据还没全被覆盖的信封，沿用盘上那一份把判断、回执、
        覆盖记录补齐（重造的话，写到一半以后改过配置时区，凭据内容不同、交付身份相同，会撞身份）。返回补完的那些段的起止；
        没有要补的是空的。别的写入方的信封不碰；坏了被存储隔离的那一份看不见，补不了。"""

        covered = self.coverage.covered_observation_ids()
        done: list[tuple[datetime, datetime]] = []
        for envelope in self.observations.list():
            if envelope.observer_id != UNWATCHED_OBSERVER:
                continue
            evidence = envelope.batch.observations
            if {item.observation_id for item in evidence} <= covered:
                continue
            started_at, ended_at = _span_of(envelope)
            self._publish(envelope, ended_at)
            done.append((started_at, ended_at))
        return tuple(done)

    def _publish(self, envelope: BehaviorObservationEnvelope, ended_at: datetime) -> str:
        judgement = BehaviorJudgement(
            judgement_no=1,
            covers=(1, 2),
            subjects=(),
            claim=BehaviorClaim(behavior=None, goal=None, summary=None, basis=()),
            status=None,
            status_basis=JudgementStatusBasis.UNOBSERVED,
        )
        return publish_judgement(
            observations=self.observations,
            judgements=self.judgements,
            receipts=self.receipts,
            coverage=self.coverage,
            envelope=envelope,
            judgement=judgement,
            versions=FusionVersions(UNWATCHED_FUSION_VERSION, UNWATCHED_RULE_VERSION),
            # 判定时刻取这一段的结尾：重写时身份不变
            judged_at=ended_at,
            validation_attempts=1,
            primary_subject=self.primary_subject,
        )

    def _evidence(
        self, key: str, started_at: datetime, ended_at: datetime
    ) -> tuple[BehaviorObservation, BehaviorObservation]:
        """两条凭据：这一段的开头与结尾。两条都在结尾那一刻才可用（那时才知道这一段没在看）。"""

        available = ended_at.astimezone(self.zone)

        def mark(occurred_at: datetime, edge: str) -> BehaviorObservation:
            return BehaviorObservation.create(
                observer_id=UNWATCHED_OBSERVER,
                occurred_at=occurred_at.astimezone(self.zone),
                available_at=available,
                modality="session",
                semantics=f"系统没在看的时段{edge}",
                participants=[self.primary_subject],
                knowledge_state="observed",
                confidence=1.0,
                evidence_refs=[key],
                config=self.observations.config,
            )

        return mark(started_at, "开始"), mark(ended_at, "结束")


def _span_of(envelope: BehaviorObservationEnvelope) -> tuple[datetime, datetime]:
    """一份「未观测」信封记着的那一段起止（凭据 ``evidence_refs`` 里的 ``unwatched#起#止``，UTC）。"""

    keys = {ref for item in envelope.batch.observations for ref in item.evidence_refs if ref.startswith(f"{_KEY_TAG}#")}
    if len(keys) != 1:
        raise ValueError(f"unwatched delivery {envelope.source_id} carries {len(keys)} span keys")
    parts = next(iter(keys)).split("#")
    if len(parts) != 3:
        raise ValueError(f"unwatched delivery {envelope.source_id} carries a malformed span key")
    return datetime.fromisoformat(parts[1]), datetime.fromisoformat(parts[2])


def _instant(value: datetime) -> str:
    """一个瞬间的规范写法（UTC），不随调用方用哪个偏移写而变。"""

    return value.astimezone(UTC).isoformat(timespec="microseconds")


__all__ = [
    "UNWATCHED_FUSION_VERSION",
    "UNWATCHED_OBSERVER",
    "UNWATCHED_RULE_VERSION",
    "SessionUnwatchedRecorder",
    "UnwatchedVerdict",
    "judge_unwatched",
]
