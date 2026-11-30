"""未封口的桥：按归约自己的口径（存储里有、账本里没有）认哪些判断还没封口；判断上带着选词结果的不问，没带的用归约自己的
选词器提前选（封口之前、按链缓存，裁定 101）。"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import pytest

from habitus.behavior.fusion.store import BehaviorJudgementStore
from habitus.behavior.kinds.config import BehaviorKindConfig
from habitus.behavior.reduction.ledger import BehaviorReductionEntry, BehaviorReductionLedger
from habitus.model_client import ModelQuotaError, ModelTransportError
from habitus.runtime.unsealed import UnsealedFromJudgements
from tests.unit.behavior.kinds_fixtures import NameMatchingProvider, ScriptedProvider, kind_components
from tests.unit.behavior.reduction_fixtures import at, judgement_record, record_id

PLAY, WASH = "s-k0001", "s-k0002"


def reader(
    tmp_path: Path, *, names: tuple[str, ...] = ("打球", "洗手"), provider: ScriptedProvider | None = None
) -> tuple[UnsealedFromJudgements, BehaviorJudgementStore, BehaviorReductionLedger, ScriptedProvider]:
    """测试词表是 ``names``（打球 = s-k0001、洗手 = s-k0002）；假模型按名字与词名逐字相同选词，没有就答 ``missing``。"""

    root = tmp_path / "behavior"
    judgements = BehaviorJudgementStore(root)
    ledger = BehaviorReductionLedger(root / "reduction")
    resolved = provider if provider is not None else NameMatchingProvider()
    stamping = kind_components(names=names, provider=resolved, config=BehaviorKindConfig())
    return UnsealedFromJudgements(judgements, ledger, stamping), judgements, ledger, resolved


def prepared(unsealed: UnsealedFromJudgements, until: datetime) -> None:
    asyncio.run(unsealed.prepare(until=until))


def record(seed: str, *, behavior: str | None, start: int, end: int, **overrides):
    return judgement_record(
        seed,
        behavior=behavior,
        started_at=at(start),
        last_observed_at=at(end),
        evidence_ready_at=at(end + 10),
        observation_ids=(f"obs-{seed}",),
        source_refs=(f"src-{seed}",),
        **overrides,
    )


def test_only_pending_judgements_without_a_carried_word_are_picked(tmp_path) -> None:
    """已封口（账本里有）的不选；判断上带着选词结果的（会话 lane）不问模型；剩下的那一条问一次。"""

    unsealed, judgements, ledger, provider = reader(tmp_path)
    judgements.put_payload(record("play", behavior="打球", start=0, end=600))
    judgements.put_payload(record("wash", behavior="洗手", start=610, end=640, kind_token=WASH))
    judgements.put_payload(record("done", behavior="收拾球包", start=-900, end=-600))
    ledger.append(
        BehaviorReductionEntry(
            chain_digest="a" * 64,
            kind="occurrence",
            uri="habitus://occurrences/session/2026/08/16/收拾球包--x.md",
            judgement_ids=(record_id("done"),),
            staged_at="2026-08-16T12:00:00Z",
            reduction_version="test",
        )
    )
    assert unsealed.unclassified() == 1
    prepared(unsealed, at(3600))
    assert provider.calls == 1 and unsealed.unclassified() == 0


def test_the_bridge_insists_on_an_aware_moment(tmp_path) -> None:
    unsealed, _judgements, _ledger, _provider = reader(tmp_path)
    with pytest.raises(ValueError, match="until"):
        prepared(unsealed, datetime(2026, 8, 16, 19))


def test_each_judgement_is_classified_once(tmp_path) -> None:
    """按节点身份缓存：同一条下一拍不再问模型；新来一条才问。"""

    unsealed, judgements, _ledger, provider = reader(tmp_path)
    judgements.put_payload(record("first", behavior="打球", start=0, end=600))
    prepared(unsealed, at(700))
    prepared(unsealed, at(800))
    assert provider.calls == 1
    judgements.put_payload(record("second", behavior="打球", start=1200, end=1800))
    prepared(unsealed, at(1900))
    assert provider.calls == 2 and unsealed.unclassified() == 0


def test_a_model_outage_leaves_the_judgement_unpicked_and_retries_next_tick(tmp_path) -> None:
    """模型这一拍不可用：不抛，链留着下一拍再选；``unavailable`` 记下那个异常（模型队列读它）。"""

    provider = ScriptedProvider([ModelTransportError("down")])
    unsealed, judgements, _ledger, _provider = reader(tmp_path, provider=provider)
    judgements.put_payload(record("play", behavior="打球", start=0, end=600))
    prepared(unsealed, at(700))
    assert unsealed.unclassified() == 1 and isinstance(unsealed.unavailable, ModelTransportError)
    first = provider.calls
    prepared(unsealed, at(800))
    assert provider.calls > first  # 没缓存失败的结果：下一拍又试


def test_an_exhausted_answer_is_kept_as_pending_like_the_reduction_does(tmp_path) -> None:
    """答复重问用尽：选词器记「待定」（与归约同一口径）；它就是这一条的结果，下一拍不再问。"""

    provider = ScriptedProvider([{"items": []}])
    unsealed, judgements, _ledger, _provider = reader(tmp_path, provider=provider)
    judgements.put_payload(record("play", behavior="打球", start=0, end=600))
    prepared(unsealed, at(700))
    first = provider.calls
    prepared(unsealed, at(800))
    assert provider.calls == first and unsealed.unclassified() == 0


@pytest.mark.parametrize("error", [ModelQuotaError("quota exhausted"), ModelTransportError("down")])
def test_an_unusable_model_never_raises_from_the_tick(tmp_path, error: Exception) -> None:
    """实时化方案第 2 节"模型调不通不停一天"：配额用完、调不通，这一拍不选、不抛，留着下一拍再试（E12）。"""

    unsealed, judgements, _ledger, _provider = reader(tmp_path, provider=ScriptedProvider([error]))
    judgements.put_payload(record("play", behavior="打球", start=0, end=600))
    prepared(unsealed, at(700))
    assert unsealed.unclassified() == 1
