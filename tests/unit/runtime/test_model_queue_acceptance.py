"""模型队列的验收（实时化阶段 2 · A1；测试工程师写，独立于实现者的 ``test_model_queue.py``）。

对着 ``立项-第二部分.md`` 第 4 节的预期表，一行至少一条（A1-5 … A1-12），用确定性替身模型；另加三处回放证明不了、要单元测试
守着"换代不调它们"的：探模型、迁移改了编号的日子、重试收尾；以及对抗（坏的重试项、口径不对的命中、不规范的先验缓存、两个队列
挂同一个根、一项做到一半被取消）。

2026-11-14 概念层只留词表节点之后，队列里没有映射、写概念这两类。预测重做片 2b 起也没有先验补问：语义树那一类只剩"记下
同步到的版本"（不调模型）；原来拿先验当"会调模型的那一项"的几条删了（同样的机制在 ``test_model_queue.py`` 里用出错重试、
同步词表两类守着），其余把先验那一类换成同步词表。

每条的文档串写：预期出处、这条测试撤掉哪一处会变红。
"""

from __future__ import annotations

import asyncio
import inspect
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from habitus.behavior.retry import (
    Attempt,
    Reduction,
    RetryBranch,
    RetryCause,
    RetryItem,
    RetryKind,
    RetryStage,
    retry_id,
)
from habitus.behavior.retry.store import RetryBacklogStore
from habitus.config import ConfigError
from habitus.config.scene import SceneConfig
from habitus.foundation.lifecycle import BackoffPolicy
from habitus.infrastructure.lifecycle import RetryLedger
from habitus.model_client import CallFailureConfig, ModelTransportError
from habitus.model_client.breaker import CircuitBreaker
from habitus.runtime import health as health_module
from habitus.runtime.generation import Generation
from habitus.runtime.generation_lease import Lease
from habitus.runtime.generation_marks import GenerationMark, GenerationMarks
from habitus.runtime.generation_result import (
    DONE as STEP_DONE,
)
from habitus.runtime.generation_result import (
    RETRY as RETRY_STEP,
)
from habitus.runtime.generation_result import STEPS
from habitus.runtime.model_queue import (
    DONE,
    RETRY,
    SYNC,
    UNREACHABLE,
    ModelQueue,
    ModelQueueState,
    QueueJournal,
    QueueSettings,
)
from habitus.runtime.model_queue_worker import ModelQueueWorker
from habitus.series.reader import SeriesReader
from tests.lock_store import ProcessLocalLockStore
from tests.unit.runtime.test_generation import assembled_with, generate, sealed_through
from tests.unit.runtime.test_model_queue import site_and_scene
from tests.unit.runtime.test_scene_night import NOW, nightly, publish_tonight
from tests.unit.scene.fixtures import CST, Site

TODAY = NOW.date()


# ── 现场 ────────────────────────────────────────────────────────────────


def fresh(root: Path):  # type: ignore[no-untyped-def]
    """今晚封口的两条记录；返回（树的现场, 语义树）。"""

    site = Site(root, now=NOW)
    publish_tonight(site)
    return site, nightly(root, site)


def synced(root: Path):  # type: ignore[no-untyped-def]
    """换代已把概念同步好、在用状态的修订号又进了一版：队列的同步词表一项欠着（``test_model_queue.site_and_scene``）。"""

    root.mkdir(parents=True, exist_ok=True)
    return site_and_scene(root)


def queue_on(root: Path, scene, site, *, clock=lambda: NOW, sealed=lambda: TODAY, **options) -> ModelQueue:  # type: ignore[no-untyped-def]
    """一个全新的队列对象（没有任何内存状态）；重试账、流水都落在 ``root`` 这份盘上。"""

    values = dict(
        scene=scene,
        series=SeriesReader(site.behavior_tree, name="model_queue"),
        today=lambda: clock().astimezone(CST).date(),
        sealed_day=sealed,
        retries=RetryLedger(
            root / "scene",
            owner="model-queue",
            policy=BackoffPolicy(base_seconds=60.0, cap_seconds=3600.0),
            max_attempts=3,
            clock=clock,
        ),
        lease=Lease(ProcessLocalLockStore(), "scene:model-queue:acceptance", ttl_seconds=60.0, heartbeat_seconds=20.0),
        journal=QueueJournal(root / "scene" / "model_queue", artifact_root=root / "scene", zone=CST),
        clock=clock,
    )
    values.update(options)
    return ModelQueue(**values)  # type: ignore[arg-type]


def disk(root: Path) -> dict[str, bytes]:
    """语义树的产物（概念与同步到的版本）；不含队列自己的流水、换代自己的账与各本重试账。"""

    found = {}
    for path in sorted((root / "scene").rglob("*")):
        relative = path.relative_to(root / "scene").as_posix()
        if not path.is_file() or relative.startswith(("model_queue/", "generation/", "lifecycle/")):
            continue
        if "retry" in relative:
            continue
        found[relative] = path.read_bytes()
    return found


def done(report) -> list[tuple[str, str]]:  # type: ignore[no-untyped-def]
    return [(item.category, item.outcome) for item in report.done]


def chat_breaker(clock: list, threshold: int = 1, cap: float = 3_600.0) -> CircuitBreaker:  # type: ignore[type-arg]
    """时间跟着测试钟走的对话熔断（裁定 108：队列的整体退避就是它）；队列状态读它。"""

    return CircuitBreaker(
        CallFailureConfig(
            breaker_failure_threshold=threshold, breaker_reset_base_seconds=60.0, breaker_reset_max_seconds=cap
        ),
        monotonic=lambda: (clock[0] - NOW).total_seconds(),
    )


def generation_on(root: Path, site, scene, **options) -> Generation:  # type: ignore[no-untyped-def]
    """真的语义树装成一个换代。"""

    return assembled_with(root, site, scene, **options)


# ── A1-5：换代时模型客户端一调就抛 ──────────────────────────────────────


def test_a1_5_a_generation_writes_the_mark_while_the_queue_has_done_nothing(tmp_path) -> None:
    """A1-5（共享说明第 3 节"换代那一刻……这一代照样写出完成标记"）：队列一项都没做，这一代仍 complete——完成标记写出；
    步骤表里没有探模型、数词表之外的调模型步骤。"""

    site, scene = fresh(tmp_path)
    queue = queue_on(tmp_path, scene, site)
    run = generation_on(tmp_path, site, scene, queue_owed=queue.state.owed_now)
    result = generate(run)
    assert result.complete and result.failed is None
    assert run.marks.finished(TODAY) is True
    assert [item.step for item in result.steps] == list(STEPS) and "probe" not in STEPS and "vocabulary" not in STEPS


# ── 回放证明不了的三处：探模型、迁移牵到的重映射、重试收尾 ──────────────


def test_neither_the_generation_nor_the_queue_probes_the_model(tmp_path) -> None:
    """探模型（这份回放数据上本来就是 0 次调用）：换代没有探针这个口，做一代时一次模型都不碰；队列也不接探针——模型调用
    失败只看连着几项没成（按通用规则改过：原来守的是"探的是队列"）。

    撤回即失败：把探模型放回换代（``Generation(probe=…)`` 或在步骤里调探针），断言变红。"""

    assert "probe" not in inspect.signature(Generation.__init__).parameters
    assert "probe" not in inspect.signature(ModelQueue.__init__).parameters
    site, scene = fresh(tmp_path)
    queue = queue_on(tmp_path, scene, site)
    run = generation_on(tmp_path, site, scene, queue_owed=queue.state.owed_now)
    assert generate(run).complete
    assert asyncio.run(queue.drain()).clear


class CountingChains:
    """链处理器的替身：数被试了几次、撤回了谁。"""

    def __init__(self, outcome: Attempt = Attempt.RESTORED, good: bool = True) -> None:
        self.outcome = outcome
        self.good = good
        self.attempted: list[str] = []
        self.abandoned: list[str] = []

    async def attempt(self, item: RetryItem) -> Attempt:
        self.attempted.append(item.item_id)
        return self.outcome

    def recovered(self, item: RetryItem) -> bool:
        return self.good

    def abandon(self, item: RetryItem) -> None:
        self.abandoned.append(item.item_id)


def chain_item(name: str, day: date, cause: RetryCause = RetryCause.UNAVAILABLE) -> RetryItem:
    return RetryItem(
        retry_id(RetryKind.CHAIN, name),
        RetryKind.CHAIN,
        cause,
        day,
        datetime(2026, 8, 18, 12, 0, tzinfo=UTC),
        {"records": [{"name": name}]},
    )


def retry_stage(root: Path, chains: CountingChains, reductions: list[str] | None = None) -> RetryStage:
    backlog = RetryBacklogStore(root / "backlog", max_items=10)

    async def reduce() -> Reduction:
        if reductions is not None:
            reductions.append("reduce")
        return Reduction.DONE

    return RetryStage([RetryBranch("session", backlog, {RetryKind.CHAIN: chains}, reduce)])  # type: ignore[dict-item]


def test_the_generations_retry_closing_never_tries_an_item(tmp_path) -> None:
    """重试收尾（回放数据上 0 次调用）：昨天的可重试项到换代时还在堆里——换代不试它（处理器的 ``attempt`` 一次都没被调、
    归约没跑），只丢弃、撤回、计数，这一代照常写成。

    撤回即失败：把换代的重试收尾改回 ``run_once``，``attempted`` 不再是空。"""

    site, scene = fresh(tmp_path)
    chains = CountingChains()
    reductions: list[str] = []
    stage = retry_stage(tmp_path, chains, reductions)
    item = chain_item("昨天没补回的链", TODAY - timedelta(days=1))
    stage.branches[0].backlog.put(item)
    run = generation_on(tmp_path, site, scene, retry=stage)
    result = generate(run)
    assert result.complete
    assert chains.attempted == [] and reductions == []
    assert chains.abandoned == [item.item_id] and stage.branches[0].backlog.count() == 0
    step = result.step(RETRY_STEP)
    assert step is not None and step.outcome == STEP_DONE
    assert step.report["retry"]["unavailable"] == 1  # type: ignore[index]


# ── A1-6：队列做到一半杀进程，重起 ──────────────────────────────────────


def test_a1_6_a_queue_killed_in_the_middle_of_an_item_is_resumed_from_disk(tmp_path) -> None:
    """A1-6（共享说明第 3 节"队列做到一半进程被杀：重起后不读任何做到哪了的账，从盘上重新认欠账，接着做，结果相同"）：
    在一项做到一半时取消（同步到的版本记下之前），然后**整套对象重开**（新的存储、新的队列，没有任何内存状态），做到没有
    欠账——盘面与不中断的逐字节相同。

    撤回即失败：队列重起后只做内存里记的欠账，重开的那一个什么都不做，盘面不同。

    概念只由换代的同步词表写，队列的同步词表一项只剩"记下同步到的版本"。现场是"换代已把概念同步好、词表另记着一条迁移"
    （``test_model_queue.site_and_scene``），切在"同步到的版本还没记"那一刻。"""

    site, scene = synced(tmp_path / "straight")
    assert asyncio.run(queue_on(tmp_path / "straight", scene, site).drain()).clear
    expected = disk(tmp_path / "straight")
    root = tmp_path / "killed"
    site, scene = synced(root)
    queue = queue_on(root, scene, site)

    def cut_version(version):  # type: ignore[no-untyped-def]
        raise asyncio.CancelledError

    scene.concepts.write_synced_version = cut_version  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(queue.drain())
    assert disk(root) != expected  # 真的停在了半路
    reopened = nightly(root, site, catalog=scene.syncing.catalog)
    report = asyncio.run(queue_on(root, reopened, site).drain())
    assert report.clear and (SYNC, DONE) in done(report)
    assert disk(root) == expected


# ── A1-10：重试堆里有今天的可重试项 ─────────────────────────────────────


def test_a1_10_todays_retryable_item_is_tried_the_same_day_kept_while_the_model_is_down_and_dropped_at_sealing(
    tmp_path,
) -> None:
    """A1-10（方案第 4 节"出错重试就近""模型此刻用不了不算试过，留到下一次；那天封口时还没成的才丢"）：

    - 今天进堆的可重试项，队列当天就试（不等那天封口），补回了就从堆里删掉；
    - 试的时候模型用不了：这一次不算试过，项还在堆里，下一趟再试（裁定 108：队列不按项在进程里退避）；
    - 那天封口后，换代的重试收尾把还没成的丢掉、撤回、计一项没补回——换代自己不试。

    撤回即失败：队列不试今天的项（只留给换代），第一段 ``attempted`` 是空。"""

    # 当天就试、补回
    site, scene = fresh(tmp_path / "recovered")
    chains = CountingChains()
    stage = retry_stage(tmp_path / "recovered", chains)
    backlog = stage.branches[0].backlog
    item = chain_item("今天出错的链", TODAY)
    backlog.put(item)
    queue = queue_on(
        tmp_path / "recovered", scene, site, retry=stage, sealed=lambda: None
    )  # 还没到能做已封口的活的时候
    report = asyncio.run(queue.drain())
    assert done(report) == [(RETRY, DONE)] and chains.attempted == [item.item_id]
    assert backlog.count() == 0 and backlog.through() is None  # 就近试不推"重试到哪一天"

    # 模型用不了的那一次：项还在
    site, scene = fresh(tmp_path / "down")
    chains = CountingChains(outcome=Attempt.UNAVAILABLE)
    stage = retry_stage(tmp_path / "down", chains)
    backlog = stage.branches[0].backlog
    backlog.put(item)
    clock = [NOW]
    queue = queue_on(tmp_path / "down", scene, site, retry=stage, clock=lambda: clock[0], sealed=lambda: None)
    report = asyncio.run(queue.drain())
    assert done(report) == [(RETRY, UNREACHABLE)] and not queue.state.down()
    assert done(asyncio.run(queue.drain())) == [(RETRY, UNREACHABLE)]  # 下一趟照试，仍不算试过
    assert backlog.count() == 1 and report.owed[RETRY] == 1 and chains.abandoned == []
    tried = len(chains.attempted)
    assert tried == 2

    # 那天封口了：换代的重试收尾丢掉没成的，自己不试
    clock[0] = NOW + timedelta(days=1)
    run = generation_on(
        tmp_path / "down",
        site,
        scene,
        retry=stage,
        clock=lambda: clock[0],
        closed_days=sealed_through(TODAY),
    )
    result = generate(run)
    assert result.complete and result.day == TODAY + timedelta(days=1)
    assert backlog.count() == 0 and chains.abandoned == [item.item_id] and len(chains.attempted) == tried
    step = result.step(RETRY_STEP)
    assert step is not None and step.report["retry"]["unavailable"] == 1  # type: ignore[index]
    clock[0] = NOW + timedelta(days=1, hours=2)
    assert asyncio.run(queue.drain()).owed[RETRY] == 0  # 封口之后队列不再认它欠着


# ── A1-11：健康面 ───────────────────────────────────────────────────────


def test_a1_11_health_degrades_on_a_backlog_with_counts_and_the_oldest_wait_and_clears_by_itself(tmp_path) -> None:
    """A1-11：欠账到了阈值，健康面多一项 non-critical 的降级，带各类条数与最老一项等了多久；清完自己消掉。读的是运行时
    健康面真的会调的那个函数（``runtime.health._model_queue_checks``）。

    C+D 改过：现场换成"换代已把概念同步好、词表另记着一条迁移"（``test_model_queue.site_and_scene``）——概念只由换代写之后，
    原来的现场在换代之前队列不欠同步词表。"""

    clock = [NOW]
    site, scene = synced(tmp_path)
    queue = queue_on(
        tmp_path,
        scene,
        site,
        clock=lambda: clock[0],
        settings=QueueSettings(warning_items=1, warning_wait_seconds=3_600.0),
    )
    worker = ModelQueueWorker((queue,), shutdown_timeout_seconds=1.0)
    assert health_module._model_queue_checks(worker.queues[0]) == []

    real = scene.syncing.run

    async def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    scene.syncing.run = broken  # type: ignore[method-assign]
    report = asyncio.run(queue.drain())
    assert report.owed[SYNC] == 1
    checks = {check.name: check for check in health_module._model_queue_checks(worker.queues[0])}
    backlog = checks["model_queue_backlog"]
    assert backlog.status.value == "degraded" and backlog.critical is False
    assert "sync=1" in backlog.detail and "oldest waited" in backlog.detail and "owed 1" in backlog.detail

    scene.syncing.run = real  # type: ignore[method-assign]
    clock[0] = NOW + timedelta(hours=2)
    assert asyncio.run(queue.drain()).clear
    assert health_module._model_queue_checks(worker.queues[0]) == []


# ── A1-12：配置 ─────────────────────────────────────────────────────────

QUEUE_FIELDS = (
    "model_queue_poll_seconds",
    "model_queue_shutdown_timeout_seconds",
    "model_queue_backlog_warning_items",
    "model_queue_backlog_warning_seconds",
)


def test_a1_12_the_queue_settings_are_in_the_example_yaml_with_their_defaults_and_bad_ones_are_refused() -> None:
    """A1-12：新字段逐个列在示例 YAML 里、写的值就是代码里的默认值；未知字段、越界、类型不对都被拒；合法值进得来。
    整体退避的几个字段并进了 ``models.call_failures``（裁定 108），在语义树这一段按未知字段拒收。"""

    example = (Path(__file__).resolve().parents[3] / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8")
    listed = {}
    for line in example.splitlines():
        text = line.strip().removeprefix("#").strip()
        name, _colon, rest = text.partition(":")
        if name in QUEUE_FIELDS:
            listed[name] = float(rest.split("#")[0].strip())
    defaults = SceneConfig()
    assert set(listed) == set(QUEUE_FIELDS)
    assert listed == {name: float(getattr(defaults, name)) for name in QUEUE_FIELDS}

    accepted = SceneConfig.from_mapping(
        {"enabled": True, "model_queue_poll_seconds": 5, "model_queue_backlog_warning_items": 7}
    )
    assert accepted.model_queue_poll_seconds == 5 and accepted.model_queue_backlog_warning_items == 7
    for name, bad in (
        ("model_queue_poll_seconds", 0),
        ("model_queue_poll_seconds", True),
        ("model_queue_poll_seconds", "60"),
        ("model_queue_poll_seconds", 86_401),
        ("model_queue_shutdown_timeout_seconds", 0),
        ("model_queue_shutdown_timeout_seconds", 3_601),
        ("model_queue_backlog_warning_items", 0),
        ("model_queue_backlog_warning_items", 2.5),
        ("model_queue_backlog_warning_items", "50"),
        ("model_queue_backlog_warning_seconds", 59),
        ("model_queue_backlog_warning_seconds", None),
    ):
        with pytest.raises(ConfigError):
            SceneConfig.from_mapping({name: bad})
    for unknown in (
        "model_queue_poll",
        "model_queue_backoff_seconds",
        "model_queue_enabled",
        "model_queue_backoff_base_seconds",
        "model_queue_backoff_max_seconds",
        "model_queue_unreachable_after_failures",
    ):
        with pytest.raises(ConfigError):
            SceneConfig.from_mapping({unknown: 60})


# ── 对抗 ────────────────────────────────────────────────────────────────


def test_a_corrupt_retry_item_neither_stalls_the_queue_nor_vanishes_uncounted(tmp_path) -> None:
    """重试堆里一项文件损坏：读得了的那一项照试；坏的那一项不卡队列，被丢弃时按"我们自己处理不了的"计数（不静默消失）——
    与好的项一起时就近丢、只有它自己时留到那天封口由重试收尾丢。"""

    site, scene = fresh(tmp_path / "mixed")
    chains = CountingChains()
    stage = retry_stage(tmp_path / "mixed", chains)
    backlog = stage.branches[0].backlog
    good, bad = chain_item("好的链", TODAY), chain_item("坏的链", TODAY)
    backlog.put(good)
    backlog.put(bad)
    backlog._path(bad.item_id).write_bytes(b"{not json")
    report = asyncio.run(queue_on(tmp_path / "mixed", scene, site, retry=stage, sealed=lambda: None).drain())
    assert done(report) == [(RETRY, DONE)] and chains.attempted == [good.item_id] and backlog.count() == 0
    closed = stage.close(through=TODAY)
    assert (closed.recovered, closed.deterministic) == (1, 1)  # 坏的那一项计进了那天的报告

    site, scene = fresh(tmp_path / "alone")
    chains = CountingChains()
    stage = retry_stage(tmp_path / "alone", chains)
    backlog = stage.branches[0].backlog
    backlog.put(bad)
    backlog._path(bad.item_id).write_bytes(b"{not json")
    queue = queue_on(tmp_path / "alone", scene, site, retry=stage)
    report = asyncio.run(queue.drain())
    assert report.clear and RETRY not in [category for category, _outcome in done(report)]  # 不卡队列
    assert chains.attempted == []
    closed = stage.close(through=TODAY)
    assert closed.deterministic == 1 and backlog.count() == 0


def test_an_item_cancelled_halfway_is_picked_up_again_by_the_same_queue(tmp_path) -> None:
    """队列一项做到一半被取消（停机超时）后，同一个队列对象重新 ``drain``：租约已经放开（不会一直 ``held_elsewhere``）、
    取消的那一项没记成失败（不进退避）、从盘上重新认出来做完，盘面与不中断的相同。"""

    site, scene = synced(tmp_path / "straight")
    assert asyncio.run(queue_on(tmp_path / "straight", scene, site).drain()).clear
    expected = disk(tmp_path / "straight")
    root = tmp_path / "cancelled"
    site, scene = synced(root)
    queue = queue_on(root, scene, site)
    real = scene.concepts.write_synced_version
    armed = [True]

    def cut(version):  # type: ignore[no-untyped-def]
        if armed[0]:
            armed[0] = False
            raise asyncio.CancelledError
        real(version)

    scene.concepts.write_synced_version = cut  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(queue.drain())
    report = asyncio.run(queue.drain())
    assert not report.held_elsewhere and report.clear
    assert all(outcome == DONE for _category, outcome in done(report)) and (SYNC, DONE) in done(report)
    assert disk(root) == expected


# ── 修复轮（04-修复清单-A1）G1、G4、G5、G6、G7 ───────────────────────────


def test_g4_what_is_owed_keeps_its_age_and_its_generations_across_midnight(tmp_path) -> None:
    """G4（用户 11-11：跨夜的欠账要在健康面看得见，清完才消）：一类活一直欠着，中间过了零点（今天还不能做已封口的活的那一段）
    ——"从什么时候起欠着"不变、告警不消；之后又写成一代"跨了几代"是 1，再一代是 2；清完才都归零。

    C+D 改过（实时化阶段 2「生效时点」）：同步词表（迁移牵到的重判）现在是今天这一代完成之后才算欠着的活——现场换成"换代
    已把概念同步好、词表另记着一条迁移"（``test_model_queue.site_and_scene``），今天这一代的完成标记先写上；跨代的数从
    欠账开始之后写成的那几代数起，所以是 1、2（原来第一份标记写在欠账开始之后，是 1、2 的前一格）。"""

    site, scene = synced(tmp_path)
    marks = GenerationMarks(tmp_path / "scene" / "generation", artifact_root=tmp_path / "scene")
    marks.write(GenerationMark(day=TODAY, finished_at=NOW - timedelta(minutes=5)))
    clock: list[datetime] = [NOW]
    sealed: list[date | None] = [TODAY]
    queue = queue_on(
        tmp_path,
        scene,
        site,
        clock=lambda: clock[0],
        sealed=lambda: sealed[0],
        marks=marks,
        settings=QueueSettings(warning_items=1, warning_wait_seconds=3_600.0),
    )
    real = scene.syncing.run

    async def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    scene.syncing.run = broken  # type: ignore[method-assign]

    def problems() -> dict[str, str]:
        asyncio.run(queue.drain())
        return dict(health_module.queue_problems(queue.state, queue.settings, clock[0]))

    found = problems()
    assert "model_queue_backlog" in found and "model_queue_crossed" not in found and queue.state.since[SYNC] == NOW

    # 过零点：今天还不能做已封口的活
    clock[0], sealed[0] = NOW + timedelta(hours=21, minutes=10), None
    found = problems()
    assert queue.state.owed_now()[SYNC] == 1 and queue.state.since[SYNC] == NOW
    assert "sync=1" in found["model_queue_backlog"]

    # 第二天封口、这一代还没做完（同步词表这时不看，原来的数留着）；这一代写成之后跨了一代
    clock[0], sealed[0] = NOW + timedelta(hours=22), TODAY + timedelta(days=1)
    assert queue.state.since[SYNC] == NOW and "model_queue_backlog" in problems()
    marks.write(GenerationMark(day=TODAY + timedelta(days=1), finished_at=NOW + timedelta(hours=22, minutes=5)))
    clock[0] = NOW + timedelta(hours=34)
    assert problems()["model_queue_crossed"].endswith("sync×1")

    marks.write(GenerationMark(day=TODAY + timedelta(days=2), finished_at=NOW + timedelta(hours=46, minutes=5)))
    clock[0], sealed[0] = NOW + timedelta(hours=47), TODAY + timedelta(days=2)
    found = problems()
    assert found["model_queue_crossed"].endswith("sync×2") and queue.state.since[SYNC] == NOW
    assert "oldest waited 169200s" in found["model_queue_backlog"]  # 47 小时

    scene.syncing.run = real  # type: ignore[method-assign]
    clock[0] = NOW + timedelta(hours=50)
    assert problems() == {} and SYNC not in queue.state.since and not queue.state.crossed


def test_g5_a_category_whose_backlog_cannot_be_read_does_not_stop_the_ones_after_it(tmp_path) -> None:
    """G5（"一条卡住不挡后面的"对读盘出错同样成立；出错不能静默）：排在前面的出错重试那一类认欠账时读盘抛了——这一类记失败，
    后面的同步词表这一趟照做完；健康面报出哪一类、原因码；这一趟做完后 ``drain()`` 仍把那个读盘的错抛出来。坏的地方修好后，
    下一趟自己恢复、健康面那一项消掉。（原来借未封口那一类，裁定 120 删了它，改借出错重试；测的通用行为不变。）

    撤回即失败：认欠账抛了就中断这一趟，后面的同步词表没做。"""

    site, scene = synced(tmp_path)
    broken = [True]
    queue = queue_on(tmp_path, scene, site, retry=UnreadableStage(tmp_path, broken))
    worker = ModelQueueWorker((queue,), shutdown_timeout_seconds=1.0)
    with pytest.raises(ValueError, match="retry backlog is corrupt"):
        asyncio.run(queue.drain())
    assert scene.concepts.synced_version() == scene.syncing.catalog.current().version  # 后面的类做完了
    assert queue.state.errors == {RETRY: "ValueError"}
    checks = {check.name: check for check in health_module._model_queue_checks(worker.queues[0])}
    assert "retry: ValueError" in checks["model_queue_scan"].detail
    assert checks["model_queue_scan"].status.value == "degraded" and checks["model_queue_scan"].critical is False

    broken[0] = False
    assert asyncio.run(queue.drain()).clear and queue.state.errors == {}
    assert health_module._model_queue_checks(worker.queues[0]) == []


class UnreadableStage(RetryStage):
    """重试堆读不出的重试编排：``broken`` 为真时认欠账（``due``）读盘抛错；修好后是一个空堆。"""

    def __init__(self, root: Path, broken: list[bool]) -> None:
        super().__init__(retry_stage(root, CountingChains()).branches)
        self.broken = broken

    def due(self, *, through: date) -> tuple[RetryItem, ...]:
        if self.broken[0]:
            raise ValueError("retry backlog is corrupt")
        return super().due(through=through)


class SlowReduce:
    """一支的归约替身：第一次按 ``first`` 的做法（等放行 / 锁被占），之后做成；``landed`` 记每次做成落树。"""

    def __init__(self, first: str, landed: list[bool]) -> None:
        self.first = first
        self.runs = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.landed = landed

    async def __call__(self) -> Reduction:
        self.runs += 1
        if self.runs == 1 and self.first == "busy":
            return Reduction.BUSY
        if self.runs == 1:
            self.entered.set()
            await self.release.wait()
        self.landed.append(True)  # 这一刻写回的判断落树
        return Reduction.DONE


@pytest.mark.parametrize("first", ["in-flight", "busy"])
def test_g6_a_written_back_item_still_waiting_for_its_reduction_is_left_alone(tmp_path, first: str) -> None:
    """G6：队列就近重试写回了昨天的一项、还在等归约——归约正做到一半（``in-flight``），或归约的锁被占、项留着（``busy``）——
    这时换代来了：

    - 重试收尾不动那一项（不撤回、不丢弃、不推"重试到哪一天"），这一步照常做成，各步照做、照写完成标记；
    - 之后归约把那条判断落了树；
    - 昨天另一项没试成的仍会被就近试（日子没推）；
    - 下一代：重试收尾推了日子。

    撤回即失败：重试收尾不管有没有在等归约的项都照丢，``abandoned`` 不空。"""

    yesterday = TODAY - timedelta(days=1)
    site, scene = fresh(tmp_path)
    chains = CountingChains()
    landed: list[bool] = []
    reduce = SlowReduce(first, landed)
    backlog = RetryBacklogStore(tmp_path / "backlog", max_items=10)
    stage = RetryStage([RetryBranch("session", backlog, {RetryKind.CHAIN: chains}, reduce)])  # type: ignore[dict-item]
    asyncio.run(queue_on(tmp_path, scene, site, sealed=lambda: None).drain())
    item = chain_item("昨天写回了的链", yesterday)
    backlog.put(item)
    clock = [NOW]
    queue = queue_on(tmp_path, scene, site, retry=stage, clock=lambda: clock[0], sealed=lambda: None)

    def generation() -> Generation:
        run = generation_on(
            tmp_path,
            site,
            scene,
            retry=stage,
            clock=lambda: clock[0],
            closed_days=sealed_through(clock[0].date() - timedelta(days=1)),
        )
        return run

    async def first_day():  # type: ignore[no-untyped-def]
        draining = asyncio.create_task(queue.drain())
        if first == "in-flight":
            await reduce.entered.wait()
        else:
            await draining
        result = await generation().run(TODAY)
        snapshot = (list(chains.abandoned), backlog.count(), backlog.through(), list(landed))
        late = chain_item("昨天另一条没试成的链", yesterday)
        backlog.put(late)  # 日子没推：昨天的项照收
        reduce.release.set()
        await draining
        await queue.drain()
        return result, snapshot, late

    result, snapshot, late = asyncio.run(first_day())
    abandoned, count, through, landed_then = snapshot
    assert result.complete and result.held is None and generation().marks.finished(TODAY) is True
    assert abandoned == [] and count == 1 and through is None  # 重试收尾没动
    assert landed_then == []  # 那条判断还没落树
    retry_step = result.step(RETRY_STEP)
    assert retry_step is not None and retry_step.outcome == STEP_DONE and retry_step.reason is None
    # 之后归约落了树
    assert landed
    assert chains.attempted.count(item.item_id) == 1  # 写回的那一项没有再问一次模型
    assert late.item_id in chains.attempted and backlog.count() == 0 and chains.abandoned == []

    # 下一代：推日子
    clock[0] = NOW + timedelta(days=1)
    following = generate(generation())
    assert following.complete
    assert backlog.through() == TODAY
    assert following.step(RETRY_STEP).report["retry"]["recovered"] == 2  # type: ignore[index, union-attr]


def test_g7_items_left_by_a_kill_are_tried_again_after_a_restart_not_dropped_as_leftovers(tmp_path) -> None:
    """G7：就近试到一半进程被杀（一项正在试），重起后（新的重试编排对象，同一个堆）这一项照常再试、补回；到封口时计成补回，
    不是"上一次剩下的"直接丢。"""

    site, scene = fresh(tmp_path)
    backlog_root = tmp_path

    class Killed(CountingChains):
        async def attempt(self, item: RetryItem) -> Attempt:
            self.attempted.append(item.item_id)
            raise asyncio.CancelledError

    item = chain_item("试到一半被杀的链", TODAY)
    stage = retry_stage(backlog_root, Killed())
    stage.branches[0].backlog.put(item)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(queue_on(tmp_path, scene, site, retry=stage, sealed=lambda: None).drain())
    assert stage.branches[0].backlog.count() == 1

    chains = CountingChains()
    restarted = retry_stage(backlog_root, chains)
    report = asyncio.run(queue_on(tmp_path, scene, site, retry=restarted, sealed=lambda: None).drain())
    assert done(report) == [(RETRY, DONE)] and chains.attempted == [item.item_id] and chains.abandoned == []
    closed = restarted.close(through=TODAY)
    assert (closed.recovered, closed.leftover, closed.unavailable) == (1, 0, 0)


# ── 第二轮修复 H1、H2、H3 ───────────────────────────────────────────────


def test_h2_a_round_cut_short_by_the_backoff_still_records_what_every_category_owes(tmp_path) -> None:
    """H2：熔断打开让一轮中途到此为止（这里出错重试那一项的模型调用失败、熔断配成 1 次就开，裁定 108）——排在后面的各类
    "还欠几项"仍从盘上认一遍再记：健康面与换代报告读到的不是上一次的旧数。（原来借未封口那一类，裁定 120 删了它，改借
    出错重试；测的通用行为不变。）"""

    site, scene = synced(tmp_path)
    breaker = chat_breaker([NOW])
    chains = BreakingChains(breaker, ModelTransportError("connection refused"))
    stage = retry_stage(tmp_path, chains)
    stage.branches[0].backlog.put(chain_item("模型调不通的链", TODAY))
    queue = queue_on(tmp_path, scene, site, retry=stage, state=ModelQueueState(breaker))
    report = asyncio.run(queue.drain())
    assert done(report) == [(RETRY, UNREACHABLE)] and queue.state.down()
    # 排在后面的同步词表这一轮没做，"还欠几项"照样从盘上认过、记下了
    assert report.owed[SYNC] == 1


class BreakingChains(CountingChains):
    """链处理器的替身：试的时候模型调不通（像归约里的选词那样把这次失败记进同一个对话熔断），这一项"模型用不了"。"""

    def __init__(self, breaker: CircuitBreaker, failure: ModelTransportError) -> None:
        super().__init__(Attempt.UNAVAILABLE)
        self.breaker = breaker
        self.failure = failure

    async def attempt(self, item: RetryItem) -> Attempt:
        self.breaker.record_failure(self.failure)
        return await super().attempt(item)


class PerItemChains(CountingChains):
    """链处理器的替身：按项的名字给不同的结局。"""

    def __init__(self, outcomes: dict[str, Attempt]) -> None:
        super().__init__()
        self.outcomes = outcomes

    async def attempt(self, item: RetryItem) -> Attempt:
        self.attempted.append(item.item_id)
        return self.outcomes[item.payload["records"][0]["name"]]


def test_h3_a_retry_item_stuck_on_timeouts_is_kept_and_does_not_stop_the_others_or_the_later_categories(
    tmp_path,
) -> None:
    """H3：出错重试里一项一直卡在"模型用不了"上（不分起因）——熔断没开时这一项留在堆里、不算试过、不进落盘的重试账；
    同一趟里同步词表照做，堆里别的项也照试；下一趟照试那一项（裁定 108：队列不按项在进程里退避）。

    撤回即失败：出错重试一报"模型用不了"就让队列停下，同步词表这一趟做不到。"""

    site, scene = synced(tmp_path / "timeout")
    chains = PerItemChains({"一直超时的链": Attempt.UNAVAILABLE, "好的链": Attempt.RESTORED})
    stage = retry_stage(tmp_path / "timeout", chains)
    backlog = stage.branches[0].backlog
    stuck, good = chain_item("一直超时的链", TODAY), chain_item("好的链", TODAY)
    backlog.put(stuck)
    backlog.put(good)
    clock = [NOW]
    queue = queue_on(tmp_path / "timeout", scene, site, retry=stage, clock=lambda: clock[0])
    report = asyncio.run(queue.drain())
    assert not queue.state.down() and report.backing_off_until is None
    assert (RETRY, UNREACHABLE) in done(report) and (SYNC, DONE) in done(report)  # 后面的类这一趟照做
    assert good.item_id in chains.attempted and not backlog._path(good.item_id).exists()  # 别的项照试、补回了
    names = [path.name for path in backlog.directory.iterdir() if path.name.startswith(stuck.item_id)]
    assert names and backlog.count() == 1 and chains.abandoned == []  # 卡住的那一项留在堆里
    assert report.owed[RETRY] == 1 and queue.retries.size() == 0
    tried = chains.attempted.count(stuck.item_id)
    again = asyncio.run(queue.drain())
    assert chains.attempted.count(stuck.item_id) == tried + 1 and done(again) == [(RETRY, UNREACHABLE)]  # 下一趟照试
    clock[0] = NOW + timedelta(hours=2)
    chains.outcomes["一直超时的链"] = Attempt.RESTORED
    final = asyncio.run(queue.drain())
    assert done(final) == [(RETRY, DONE)] and backlog.count() == 0 and final.clear
    assert stage.close(through=TODAY).recovered == 2  # 那一项不算试坏过：补回计一次


# ── 通用规则（第二次复验确认的两处）：模型调用失败不磨项，整体退避只看连着几项没成 ──────────────


def test_a_classification_timeout_swallowed_by_the_reduction_does_not_back_the_whole_queue_off(tmp_path) -> None:
    """复验 A：出错重试里放回的链，归约给它归类时超时——归约不抛，只在报告里记"模型用不了"。熔断没开时（归约里的调用经过的
    那个熔断才管整体）队列不停；140 分钟里一趟一趟来，同步词表第一趟就做完，那一项一直留在堆里、每一趟照试、没有被放弃。

    撤回即失败：归约报出的"模型用不了"直接让队列停下，同步词表一项都做不到。"""

    from types import SimpleNamespace

    from habitus.behavior.kinds.ids import Lane
    from habitus.behavior.reduction import BehaviorReductionReport
    from habitus.runtime.behavior import _reduce

    reductions: list[str] = []

    async def run_once() -> BehaviorReductionReport:
        reductions.append("reduce")
        return BehaviorReductionReport(0, 0, 0, 0, (), unavailable=1)  # 归类超时被归约吞了

    site, scene = synced(tmp_path)
    chains = CountingChains(good=False)  # 归类没成：放回的链没有落树
    backlog = RetryBacklogStore(tmp_path / "backlog", max_items=10)
    branch = SimpleNamespace(lane=Lane.SESSION, reduction_runner=SimpleNamespace(run_once=run_once))
    stage = RetryStage([RetryBranch("session", backlog, {RetryKind.CHAIN: chains}, _reduce(branch))])  # type: ignore[arg-type,dict-item]
    item = chain_item("归类时超时的链", TODAY)
    backlog.put(item)
    clock = [NOW]
    queue = queue_on(tmp_path, scene, site, retry=stage, clock=lambda: clock[0])
    first = asyncio.run(queue.drain())
    assert (RETRY, UNREACHABLE) in done(first) and not queue.state.down() and first.backing_off_until is None
    assert (SYNC, DONE) in done(first)  # 后面的类第一趟就做了
    for minutes in range(10, 141, 10):
        clock[0] = NOW + timedelta(minutes=minutes)
        report = asyncio.run(queue.drain())
        assert not queue.state.down() and report.backing_off_until is None, minutes
        assert report.owed[RETRY] == 1 and report.owed[SYNC] == 0, minutes
    assert backlog.count() == 1 and chains.abandoned == [] and queue.retries.size() == 0  # 留着，没有被放弃
    assert len(reductions) >= 15  # 每一趟都照试（队列不按项退避；整体的等待交给熔断）

