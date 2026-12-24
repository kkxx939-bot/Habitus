"""归约里的词表一步（``reduction.kinds_step``）：判断上带着选词结果的直接落；没带的一条一次选词，没问出结论的放一边
（裁定 101）。"""

from __future__ import annotations

import asyncio
from typing import Any

from habitus.behavior.kinds.calls import CallFailure
from habitus.behavior.kinds.ids import Lane
from habitus.behavior.reduction.kinds_step import KindStamping
from habitus.behavior.reduction.record import parse_judgement_record
from habitus.model_client import ModelContentSafetyError
from tests.unit.behavior.kinds_fixtures import NameMatchingProvider, ScriptedProvider, kind_components
from tests.unit.behavior.reduction_fixtures import at, judgement_record


def _record(seed: str, behavior: str, *, kind_token: str | None = None) -> Any:
    return parse_judgement_record(
        judgement_record(
            seed,
            behavior=behavior,
            started_at=at(0),
            last_observed_at=at(60),
            evidence_ready_at=at(70),
            observation_ids=(f"obs-{seed}",),
            source_refs=(f"src-{seed}",),
            kind_token=kind_token,
        )
    )


def _stamp(stamping: KindStamping, records: list[Any], beats: list[int]) -> Any:
    return asyncio.run(stamping.classify(records, checkpoint=lambda: beats.append(1)))


def test_a_carried_pick_lands_as_is_and_the_rest_are_picked_one_call_each() -> None:
    provider = NameMatchingProvider()
    stamping = kind_components(names=("修改代码", "调研"), provider=provider)
    beats: list[int] = []
    carried, edit, other = _record("a", "随便", kind_token="s-续话"), _record("b", "修改代码"), _record("c", "做饭")
    stamps = _stamp(stamping, [carried, edit, other], beats)
    assert stamps.tokens == {
        carried.chain_digest: "s-续话",
        edit.chain_digest: "s-k0001",
        other.chain_digest: "s-表外",
    }
    assert provider.calls == stamps.model_calls == 2 and beats == [1, 1]  # 每问一条续一次租约


def test_a_refused_pick_is_set_aside_and_a_lane_without_a_picker_never_asks() -> None:
    stamping = kind_components(names=("修改代码",), provider=ScriptedProvider([ModelContentSafetyError("blocked")]))
    record = _record("a", "修改代码")
    stamps = _stamp(stamping, [record], [])
    assert stamps.tokens == {} and stamps.set_aside == {record.chain_digest: CallFailure.REFUSED}
    unpicked = KindStamping(None, lane=Lane.SESSION)
    stamps = _stamp(unpicked, [record, _record("b", "调研", kind_token="s-k0002")], [])
    assert stamps.set_aside == {record.chain_digest: CallFailure.BUG} and stamps.model_calls == 0


def test_vocabulary_lock_timeout_and_conflict_yield_as_retriable_without_destroying_batch(tmp_path) -> None:
    """BUG-16②：词表状态锁 TimeoutError / BehaviorKindConflictError 归为可重试暂避（UNAVAILABLE），
    保留本批已选记录与自带词记录，绝不判成 BUG→DETERMINISTIC 永久销毁整批。"""

    import pytest

    from habitus.behavior.kinds.store import BehaviorKindConflictError
    from habitus.behavior.retry import RetryCause
    from tests.unit.behavior.test_reduction_runner import OBS_A, OBS_B, OBS_C, Harness, seed_wash

    for exc_type in (TimeoutError, BehaviorKindConflictError):
        provider = NameMatchingProvider()
        stamping = kind_components(names=("修改代码", "调研"), provider=provider)
        assert stamping.picker is not None
        real_pick = stamping.picker.pick_record
        seen = 0

        async def flaky_pick(material: str, *, at: Any, _real=real_pick, _exc=exc_type) -> str:
            nonlocal seen
            seen += 1
            if seen == 2:
                raise _exc("vocabulary lock busy")
            return await _real(material, at=at)

        stamping.picker.pick_record = flaky_pick  # type: ignore[method-assign]
        first = _record("r1", "修改代码")
        second = _record("r2", "调研")
        third = _record("r3", "修改代码")
        carried = _record("r4", "随便", kind_token="s-k0001")
        stamps = _stamp(stamping, [first, second, third, carried], [])
        assert stamps.tokens == {first.chain_digest: "s-k0001", carried.chain_digest: "s-k0001"}
        assert stamps.set_aside == {
            second.chain_digest: CallFailure.UNAVAILABLE,
            third.chain_digest: CallFailure.UNAVAILABLE,
        }
        assert stamps.model_calls == 2  # r2 超时即让路，r3 不白调模型
        assert any(sig.startswith("kind_pick_lock_busy ") for sig in stamps.signals)

    # 端到端走 BehaviorReductionRunner：锁超时进入 RetryCause.UNAVAILABLE（可重试），report.bugs 为空
    harness = Harness(tmp_path / "runner_lock_busy")
    seed_wash(harness, harness.deliver(OBS_A, OBS_B, OBS_C))
    assert harness.kinds.picker is not None

    async def lock_timeout(*_args: Any, **_kwargs: Any) -> str:
        raise TimeoutError("Timed out waiting for lock behavior-kinds-state")

    harness.kinds.picker.pick_record = lock_timeout  # type: ignore[method-assign]
    report = asyncio.run(harness.runner.run_once())
    assert report.bugs == () and report.unavailable == 1 and report.published_occurrences == 0
    (item,) = harness.runner.failed_chains.backlog.snapshot().items
    assert item.cause is RetryCause.UNAVAILABLE and item.cause.retried
    assert pytest is not None
