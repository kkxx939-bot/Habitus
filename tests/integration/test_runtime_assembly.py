"""顶层 Runtime 对所有领域组件的唯一组装与初始化主链测试。"""

import asyncio
import os
import sqlite3
import sys
from contextlib import closing
from dataclasses import replace
from datetime import date
from pathlib import Path

import httpx
import pytest
import yaml

from habitus.config import HabitusConfig
from habitus.infrastructure.store.contracts import PathLock
from habitus.integrations.http_api import create_http_app
from habitus.integrations.http_api.handlers import RuntimeHTTPHandlers
from habitus.integrations.local_service import ServiceInstanceLock
from habitus.memory.browse import MemoryBrowseNotFoundError
from habitus.memory.conversation import ConversationAddress
from habitus.memory.model import MemoryKind
from habitus.memory.recall import (
    SQLiteMemoryRecallLifecycleStore,
)
from habitus.model_client import (
    ModelResponse,
    ProviderCapabilities,
    ProviderFactory,
)
from habitus.pre.conversation import ConversationAdapterRegistry
from habitus.runtime import (
    LifecycleWorkerState,
    MemoryWorkerState,
    RuntimeState,
    RuntimeStateError,
    build_runtime,
)
from tests.helpers import BASE_TIME
from tests.lock_store import ProcessLocalLockStore
from tests.model_helpers import prepare_chat_request

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class FakeChatProvider:
    capabilities = ProviderCapabilities()
    is_remote = False

    def __init__(self, provider_name: str, model: str) -> None:
        self.provider_name = provider_name
        self.model = model
        self.closed = False

    prepare = staticmethod(prepare_chat_request)

    def complete(self, _request):
        return ModelResponse("{}", self.model, self.provider_name)

    async def complete_async(self, request):
        return self.complete(request)

    def stream(self, _request):
        return iter(())

    async def stream_async(self, _request):
        if False:
            yield None

    def health_check(self):
        return {"ok": True}

    async def aclose(self):
        self.closed = True


def runtime_dependencies() -> ProviderFactory:
    providers = ProviderFactory()
    providers.register_adapter(
        "chat",
        "fake_chat",
        lambda context: FakeChatProvider(context.route.provider, context.route.model),
    )
    return providers


def runtime_config(tmp_path: Path, *, with_credentials: bool = False) -> HabitusConfig:
    payload = yaml.safe_load((REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    # 单测不往 127.0.0.1:4318 真导出：没关掉的 Runtime 会留下每 10 秒导出一次的线程，串进后面设了代理环境变量的测试
    payload["observability"]["tracing"]["enabled"] = False
    payload["models"]["chat"]["route"].update(
        provider="fake",
        adapter="fake_chat",
        credential_ref="chat" if with_credentials else "",
    )
    if with_credentials:
        payload["credentials"]["chat"]["api_key"] = "chat-secret"
    return HabitusConfig.from_mapping(payload)


def test_assembly_resolves_the_chat_credential_by_reference(tmp_path: Path) -> None:
    model_credentials: dict[str, str] = {}
    providers = ProviderFactory()

    def chat_builder(context):
        model_credentials["chat"] = context.api_key
        return FakeChatProvider(context.route.provider, context.route.model)

    providers.register_adapter("chat", "fake_chat", chat_builder)
    build_runtime(
        runtime_config(tmp_path, with_credentials=True),
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )

    assert model_credentials == {"chat": "chat-secret"}


def test_assembly_wires_one_shared_chain_without_touching_storage(tmp_path: Path) -> None:
    config = runtime_config(tmp_path)
    providers = runtime_dependencies()

    runtime = build_runtime(
        config,
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )

    components = runtime.components
    assert runtime.state is RuntimeState.CREATED
    assert not config.storage_root.exists()
    assert components.workflow.enqueuer.conversations is components.conversation.journal
    assert components.workflow.runner.executor.editor is components.memory.editor
    assert components.memory.search.summaries is components.conversation.summary_reader
    assert components.memory.search.steps.client is components.models.structured_chat
    assert components.memory.search.recall_lifecycle.config is config.memory.recall_lifecycle
    recall_store = components.memory.search.recall_lifecycle.store
    assert isinstance(recall_store, SQLiteMemoryRecallLifecycleStore)
    assert recall_store.path == config.workflow_root / "memory_recall_lifecycle.sqlite3"
    assert not recall_store.initialized
    assert not recall_store.path.exists()
    assert components.workflow.worker.runner is components.workflow.runner


def test_memory_workflow_state_is_injected_from_the_configured_workflow_root(tmp_path: Path) -> None:
    """记忆侧树外状态由组装注入 ``config.workflow_root``；默认配置下路径与"记忆根的兄弟 workflow 目录"逐字相同。"""

    config = runtime_config(tmp_path)
    providers = runtime_dependencies()
    runtime = build_runtime(
        config,
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )

    lifecycle = runtime.components.memory.lifecycle
    sibling = lifecycle.tree.root.parent / "workflow"
    assert config.workflow_root == sibling
    assert lifecycle.committer.writer is runtime.components.memory.editor.writer
    assert lifecycle.recovery_store.root == sibling / "lifecycle" / "l2_recovery"
    assert lifecycle.operation_store.root == sibling / "lifecycle" / "l2_operations"
    assert lifecycle.scan_store.path == sibling / "lifecycle" / "l2_scan_state.json"
    assert not config.storage_root.exists()


def test_assembly_accepts_an_external_harness_protocol_registry(tmp_path: Path) -> None:
    class FutureHarnessAdapter:
        protocol = "future_harness"

        def adapt(self, _payload, _context):
            raise AssertionError("protocol listing must not invoke adaptation")

    config = runtime_config(tmp_path)
    providers = runtime_dependencies()
    adapters = ConversationAdapterRegistry()
    adapters.register(FutureHarnessAdapter())

    runtime = build_runtime(
        config,
        providers=providers,
        conversation_adapters=adapters,
        path_lock=PathLock(ProcessLocalLockStore()),
    )

    assert runtime.conversation_protocols() == ("future_harness",)


def test_default_runtime_keeps_one_lock_database_and_no_vector_store(tmp_path: Path) -> None:
    config = runtime_config(tmp_path)
    runtime = build_runtime(config, providers=runtime_dependencies())

    assert runtime.components.infrastructure.path_lock.lock_store.path == config.workflow_root / "locks.sqlite3"
    assert not hasattr(runtime.components.memory, "vector_index")
    assert not hasattr(runtime.components.models, "embedder")
    assert not config.storage_root.exists()


def test_initialize_is_idempotent_and_creates_only_local_durable_roots(tmp_path: Path) -> None:
    config = runtime_config(tmp_path)
    providers = runtime_dependencies()
    runtime = build_runtime(
        config,
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )

    first = runtime.initialize()
    second = runtime.initialize()

    assert first is second
    assert first.tree_root == config.tree_root
    assert runtime.state is RuntimeState.READY
    assert config.tree_root.is_dir()
    assert config.workflow_root.is_dir()
    recall_store = runtime.components.memory.search.recall_lifecycle.store
    assert isinstance(recall_store, SQLiteMemoryRecallLifecycleStore)
    assert recall_store.initialized
    assert runtime.components.conversation.summary_use.initialized
    assert runtime.components.memory.lifecycle.operation_store.pending() == ()
    assert recall_store.path.exists()
    assert runtime.components.conversation.summary_use.path.exists()
    assert runtime.components.workflow.jobs.state_path.exists()  # 永久序号高水位在初始化时建立
    assert not config.conversation_root.exists()


def test_disabled_recall_lifecycle_ignores_bad_store_and_skips_batch_constraint(tmp_path: Path) -> None:
    base = runtime_config(tmp_path)
    lifecycle_config = replace(
        base.memory.recall_lifecycle,
        enabled=False,
        max_batch_size=1,
    )
    config = replace(
        base,
        memory=replace(base.memory, recall_lifecycle=lifecycle_config),
    )
    path = config.workflow_root / "memory_recall_lifecycle.sqlite3"
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE memory_recall_lifecycle (uri TEXT PRIMARY KEY)")

    providers = runtime_dependencies()
    runtime = build_runtime(
        config,
        providers=providers,
        path_lock=PathLock(ProcessLocalLockStore()),
    )
    runtime.initialize()

    assert runtime.state is RuntimeState.READY
    recall_store = runtime.components.memory.search.recall_lifecycle.store
    assert isinstance(recall_store, SQLiteMemoryRecallLifecycleStore)
    assert not recall_store.initialized


def test_runtime_start_stop_restart_and_close_coordinate_both_workers(tmp_path: Path) -> None:
    async def scenario() -> None:
        providers = runtime_dependencies()
        runtime = build_runtime(
            runtime_config(tmp_path),
            providers=providers,
            path_lock=PathLock(ProcessLocalLockStore()),
        )

        await runtime.start()
        await runtime.start()
        assert runtime.state is RuntimeState.RUNNING
        assert runtime.components.workflow.worker.state is MemoryWorkerState.RUNNING
        assert runtime.components.workflow.lifecycle_worker.state is LifecycleWorkerState.RUNNING
        deep_health = await runtime.health(deep=True)
        names = {check.name for check in deep_health.checks}
        assert "chat_model" in names
        assert not {"memory_index_consistency", "summary_index_consistency"} & names
        with pytest.raises(RuntimeStateError, match="worker stopped"):
            await runtime.run_next()

        await runtime.stop()
        assert runtime.state is RuntimeState.READY
        assert runtime.components.workflow.worker.state is MemoryWorkerState.STOPPED
        assert runtime.components.workflow.lifecycle_worker.state is LifecycleWorkerState.STOPPED

        await runtime.start()
        assert runtime.state is RuntimeState.RUNNING
        await runtime.close()
        await runtime.close()
        assert runtime.state is RuntimeState.CLOSED
        assert runtime.components.models.chat.provider.closed
        with pytest.raises(RuntimeStateError, match="closed runtime"):
            await runtime.start()

    asyncio.run(scenario())


def test_runtime_public_conversation_interface_returns_pending_consistency_handle(tmp_path: Path) -> None:
    async def scenario() -> None:
        providers = runtime_dependencies()
        runtime = build_runtime(
            runtime_config(tmp_path),
            providers=providers,
            path_lock=PathLock(ProcessLocalLockStore()),
        )
        runtime.initialize()
        address = ConversationAddress("conversation-public", date(2026, 7, 28))
        assert await runtime.conversation_cursor(address) == 0
        payload = {
            "messages": [
                {"role": "user", "content": "记住我喜欢简洁回答"},
                {"role": "assistant", "content": "好的"},
            ]
        }
        result = await runtime.append_protocol_conversation(
            address,
            protocol="openai_chat_completions",
            payload=payload,
            start_sequence=0,
            occurred_at=BASE_TIME,
            after_turn=False,
            delivery_id="a" * 64,
        )
        assert result.ingest.jobs == ()
        assert result.effective_after_turn is False
        assert result.next_sequence == 2
        assert await runtime.conversation_cursor(address) == 2
        replayed = await runtime.append_protocol_conversation(
            address,
            protocol="openai_chat_completions",
            payload=payload,
            start_sequence=0,
            occurred_at=BASE_TIME,
            after_turn=False,
            delivery_id="a" * 64,
        )
        # Source 重放正式返回首次耐久 Memory Output，而不是从当前 Journal 猜测新结果。
        assert replayed.ingest.append.status.value == "created"
        assert replayed.next_sequence == 2
        second_payload = {
            "messages": [
                {"role": "user", "content": "第二轮"},
                {"role": "assistant", "content": "继续保持简洁"},
            ]
        }
        second = await runtime.append_protocol_conversation(
            address,
            protocol="openai_chat_completions",
            payload=second_payload,
            start_sequence=2,
            occurred_at=BASE_TIME,
            after_turn=False,
        )
        assert second.next_sequence == 4
        stale_replay = await runtime.append_protocol_conversation(
            address,
            protocol="openai_chat_completions",
            payload=payload,
            start_sequence=0,
            occurred_at=BASE_TIME,
            after_turn=False,
        )
        assert stale_replay.ingest.append.status.value == "unchanged"
        assert stale_replay.next_sequence == 4
        assert await runtime.conversation_cursor(address) == 4
        flushed = await runtime.flush_conversation(address)
        assert len(flushed.jobs) == 1
        consistency = await runtime.memory_consistency(flushed.jobs[0])
        assert consistency.state.value == "pending"
        assert await runtime.read_live_conversation(address) is None
        assert len(await runtime.list_conversation_history(address)) == 1
        assert runtime.conversation_protocols() == (
            "anthropic_messages",
            "claude_code",
            "codex_rollout",
            "dsh",
            "openai_chat_completions",
            "openai_responses",
            "openclaw",
            "opencode",
            "pi",
            "zcode",
        )
        # 记忆树的公开浏览经同一棵树：初始化后根下只有固定分支、还没有文档
        root = await runtime.list_memory()
        assert str(root.uri) == "habitus://" and root.documents == ()
        assert "habitus://preferences" in {str(item) for item in root.directories}
        with pytest.raises(MemoryBrowseNotFoundError):
            await runtime.read_memory("habitus://profile.md")
        report = await runtime.health()
        assert report.status.value in {"healthy", "degraded"}
        assert "habitus_" in runtime.prometheus_metrics()
        http = RuntimeHTTPHandlers(runtime)
        capabilities = http.capabilities()
        assert capabilities.api_version == "1.0"
        assert capabilities.protocols == list(runtime.conversation_protocols())
        assert "remember_idempotency_v1" in capabilities.features
        # 预测层没开：取口恒为空，不公布提醒出口（裁定 80 第 1 条）
        assert not runtime.reminders_enabled() and "reminders_v1" not in capabilities.features
        status, readiness = await http.readiness()
        assert status in {200, 503}
        assert readiness.status in {"healthy", "degraded", "unhealthy"}

        # 插件经 HTTP 走的同一条链：写一轮、会话关闭时 flush 封段
        transport = httpx.ASGITransport(app=create_http_app(runtime))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as client:
            turn = {
                "conversation_id": "conversation-hook-runtime",
                "started_on": "2026-07-28",
                "protocol": "openai_chat_completions",
                "payload": payload,
                "start_sequence": 0,
                "occurred_at": BASE_TIME.isoformat(),
                "after_turn": False,
            }
            remembered = await client.post("/api/v1/memory/remember", json=turn)
            assert remembered.status_code == 200, remembered.text
            assert remembered.json()["result"]["next_sequence"] == 2
            closed = await client.post(
                "/api/v1/memory/flush",
                json={"conversation_id": "conversation-hook-runtime", "started_on": "2026-07-28"},
            )
            assert len(closed.json()["result"]["jobs"]) == 1

            # 第一次写入的响应丢了，插件原样重投同一轮（同一 start_sequence）：服务端不重复追加
            retry_turn = {**turn, "conversation_id": "conversation-hook-retry"}
            assert (await client.post("/api/v1/memory/remember", json=retry_turn)).status_code == 200
            retry_address = ConversationAddress("conversation-hook-retry", date(2026, 7, 28))
            assert await runtime.conversation_cursor(retry_address) == 2
            replayed_turn = await client.post("/api/v1/memory/remember", json=retry_turn)
            assert replayed_turn.status_code == 200, replayed_turn.text
            assert replayed_turn.json()["result"]["next_sequence"] == 2
            retry_live = await runtime.read_live_conversation(retry_address)
            assert retry_live is not None and len(retry_live.messages) == 2
            retry_closed = await client.post(
                "/api/v1/memory/flush",
                json={"conversation_id": "conversation-hook-retry", "started_on": "2026-07-28"},
            )
            assert len(retry_closed.json()["result"]["jobs"]) == 1
        await runtime.close()

    asyncio.run(scenario())


def test_runtime_memory_search_facade_uses_the_real_search_service_and_lifecycle_gate(tmp_path: Path) -> None:
    async def scenario() -> None:
        runtime = build_runtime(
            runtime_config(tmp_path),
            providers=runtime_dependencies(),
            path_lock=PathLock(ProcessLocalLockStore()),
        )

        with pytest.raises(RuntimeStateError, match="initialized runtime"):
            await runtime.search_memory("之前如何决定")

        runtime.initialize()
        # 假的对话模型只回 "{}"："挑"那一步通不过结构校验，只交出档案（这里还没有档案）并写明原因
        result = await runtime.search_memory("  回答偏好  ", limit=2, kinds=(MemoryKind.PREFERENCE,))
        assert result.query == "回答偏好"
        assert result.kinds == (MemoryKind.PREFERENCE,)
        assert result.memories == ()
        assert any("只交出了档案" in note for note in result.notes)
        await runtime.close()

    asyncio.run(scenario())


def _fully_enabled_runtime(  # type: ignore[no-untyped-def]
    tmp_path: Path, *, lifecycle: dict | None = None, foresight: bool = True, behavior: dict | None = None
):
    payload = yaml.safe_load((REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8"))
    if lifecycle:
        payload["lifecycle"] = {**payload.get("lifecycle", {}), **lifecycle}
    payload["storage"]["root"] = str(tmp_path / "data")
    # 单测不往 127.0.0.1:4318 真导出（同 ``runtime_config``）
    payload["observability"]["tracing"]["enabled"] = False
    for route, adapter in ((payload["models"]["chat"]["route"], "fake_chat"),):
        route.update(provider="fake", adapter=adapter, credential_ref="")
    payload["behavior"] = {"primary_subject": "家庭成员A", **(behavior or {})}
    payload["scene"] = {"enabled": True}
    payload["foresight"] = {"enabled": foresight}
    config = HabitusConfig.from_mapping(payload)
    providers = runtime_dependencies()
    return build_runtime(config, providers=providers, path_lock=PathLock(ProcessLocalLockStore()))


def test_the_whole_derived_chain_assembles_with_every_layer_switched_on(tmp_path: Path) -> None:
    """四组全开走一遍组合根。

    这条路径此前**零覆盖**：语义层与预测层的接线测试都直接调各自的 build，从不经过
    ``build_runtime``，于是一处恒不成立的实例同一性校验让生产配置起不来，而 634 条相关测试全绿。
    """

    runtime = _fully_enabled_runtime(tmp_path)
    branches = runtime.components.behavior
    pipeline = runtime.components.pipeline("session")
    assert branches is not None and pipeline is not None
    worker = pipeline.generation
    # 两支各一条下游管线（裁定 42，丙二）；这里看会话那一支，物理一支的另见 ``tests/unit/physical_downstream``。预测树删了（裁定 59）。
    # 换代不是常驻 worker：这一支的归约循环每一轮归约之后调它（裁定 121）。
    assert [item.lane for item in runtime.components.pipelines] == ["session", "physical"]
    behavior = branches.session
    generation = worker.generation
    scene_root = runtime.config.scene_root / "session"
    assert generation.marks.root == scene_root / "generation"
    assert worker.reports is not None and worker.reports.root == scene_root / "generation" / "reports"
    # span 交给组合根那一份 OTel 一侧（不落本地 trace 文件，裁定 122）；换代与模型队列各拿这一支的那一个 sink
    assert worker.spans is not None and worker.spans.backend is runtime.components.infrastructure.managed_observability
    assert pipeline.queue.spans is worker.spans
    # 两把锁都在组合根共用的那一份 SQLite 锁库上；运维数都来自 ``config.scene.generation_*``。换代租约、预测根租约没有了：
    # 语义树写锁沿用它的键，换代与模型队列共用同一个实例
    scene_lock = generation.scene_lock
    queue_worker = runtime.components.model_queue
    assert scene_lock is not None and queue_worker is not None and pipeline.queue.scene_lock is scene_lock
    assert scene_lock.lease.lock_store is runtime.components.infrastructure.path_lock.lock_store
    assert scene_lock.lease.key.startswith("scene:generation:")
    assert pipeline.queue.lease.key.startswith("scene:model-queue:")
    assert worker.settings.kept_days == runtime.config.scene.generation_kept_days
    # 各支的归约循环（裁定 121）：会话在前；会话一支带量空当、物理一支不带；各带这一支换代的那一眼
    session_loop, physical_loop = runtime.components.behavior_loops
    assert session_loop.lane == "session" and session_loop.runner is branches.session.reduction_runner
    assert session_loop.generation is worker and session_loop.gauge is not None
    assert physical_loop.gauge is None and physical_loop.generation is runtime.components.pipelines[1].generation
    assert session_loop.interval_seconds == runtime.config.behavior.reduction_sweep_interval_seconds
    assert generation.generating == pipeline.queue.state.set_generating  # 换代在做的标志立在队列读的那一份状态上
    # 换代开头的重试收尾接着两支各自的重试堆（裁定 67）；会话一支连同它的会话 lane
    retry = generation.retry
    assert retry is not None
    from habitus.behavior.fusion.lanes.session import TurnHandler
    from habitus.behavior.reduction.failed import ChainHandler
    from habitus.behavior.retry import RetryKind

    # 一支的换代只编排自己那一支的重试堆（丙二：原来会话一支的换代也收物理一支的堆）
    assert [(item.name, item.backlog, sorted(item.handlers)) for item in retry.branches] == [
        ("session", branches.session.retry_backlog, [RetryKind.CHAIN, RetryKind.TURN]),
    ]
    physical = runtime.components.pipeline("physical")
    assert physical is not None and physical.generation.generation.retry is not None
    assert [(item.name, item.backlog) for item in physical.generation.generation.retry.branches] == [
        ("physical", branches.physical.retry_backlog)
    ]
    session_handlers = retry.branches[0].handlers
    assert isinstance(session_handlers[RetryKind.TURN], TurnHandler)
    assert session_handlers[RetryKind.TURN].lane is branches.session.fusion
    assert isinstance(session_handlers[RetryKind.CHAIN], ChainHandler)
    assert session_handlers[RetryKind.CHAIN].failed is branches.session.reduction_runner.failed_chains
    assert branches.session.fusion.tree is branches.session.tree  # 补救时认"已经落树"（裁定 68 第 5 条）
    assert runtime.reminders_enabled()
    # 提醒出口（裁定 64）只剩传输：两支共用一个（丙二 D4），传输状态按支存；会话源的行为侧消费者不再包着它
    from habitus.conversation import ConversationSourceConsumer
    from habitus.runtime.foresight_outlet import ReminderOutlet
    from habitus.runtime.session_lane import BehaviorSessionConsumer

    outlet = runtime.components.outlet
    assert isinstance(outlet, ReminderOutlet)
    assert outlet.store.of("session").root == runtime.config.foresight_root / "session" / "outlet"
    assert outlet.store.of("physical").root == runtime.config.foresight_root / "physical" / "outlet"
    consumer = runtime.components.conversation.behavior_session_consumer
    assert isinstance(consumer, BehaviorSessionConsumer) and consumer.lane is branches.session_lane
    assert (
        runtime.components.conversation.source_delivery.consumers[ConversationSourceConsumer.BEHAVIOR_SESSION]
        is consumer
    )
    # 换代：语义树读同一棵行为树；"今天"按主体所在地算
    from habitus.runtime.generation import Generation

    assert isinstance(generation, Generation)
    assert generation.behavior_tree is behavior.tree and generation.zone == runtime.config.locale.zone()
    assert generation.refresh_calendar is not None
    assert generation.scene.behavior_tree is behavior.tree and generation.scene.concepts.directory.parent == scene_root
    assert generation.closed_days == behavior.reduction_runner.closed_days
    # 模型队列（A1）：做的是换代那棵语义树的活，换代读它的状态认"各类还欠着几项"；与换代共用重试堆的编排、
    # 完成标记；租约与语义树写锁不同键
    queue_worker = runtime.components.model_queue
    assert queue_worker is not None
    queue = pipeline.queue
    assert queue_worker.queues == (queue, physical.queue)
    assert queue.scene is generation.scene and queue.sealed_day == generation.sealed_day
    assert generation.queue_owed == queue.state.owed_now
    assert queue.daily.retry is generation.retry
    assert queue.marks is generation.marks
    assert queue.lease.key.startswith("scene:model-queue:") and queue.lease.key != scene_lock.lease.key
    assert queue.settings.poll_seconds == runtime.config.scene.model_queue_poll_seconds
    assert queue_worker.shutdown_timeout_seconds == runtime.config.scene.model_queue_shutdown_timeout_seconds
    assert queue.sealed.reader.tree is behavior.tree and queue.sealed.reader.name == "model_queue"
    assert generation.vocabulary.store is branches.session.kind_store
    assert worker.settings.retry_base_seconds == runtime.config.scene.generation_retry_base_seconds
    # 量空当的记号在会话一支的根下，「未观测」写进会话一支同一套存储；触发换代看没归约的空判断（裁定 121）
    gauge = session_loop.gauge
    assert gauge.mark.path == runtime.config.behavior_root / "session" / "unwatched_mark.json"  # type: ignore[attr-defined]
    assert gauge.recorder.judgements is branches.session.judgements  # type: ignore[attr-defined]
    assert gauge.tolerance.total_seconds() == runtime.config.behavior.unwatched_tolerance_seconds  # type: ignore[attr-defined]
    assert generation.unreduced_gaps is not None and not hasattr(generation, "watermark")
    # 序列读者按名字记脏日水位（实时化缺陷 5）
    assert generation.series.name == "generation" and generation.series.logs == (behavior.reduction_runner.dirty_days,)
    # 模型队列不再给还没封口的判断提前选词（裁定 120）：哪儿都没有那座桥
    assert not hasattr(queue.daily, "bridge") and not hasattr(pipeline, "unsealed")


def test_with_the_scene_on_and_foresight_off_the_behavior_loops_drive_the_generation(tmp_path: Path) -> None:
    """只开语义树、不开预测层（配置校验允许）：换代没有自己的循环，由各支的归约循环每一轮看一眼（裁定 121）。漏接的话进程照常、
    健康全绿，一代都不会做——组件校验拒掉；Runtime 起停各支的循环，健康面看它们活着。"""

    import asyncio

    runtime = _fully_enabled_runtime(tmp_path, foresight=False)
    components = runtime.components
    assert components.outlet is None and len(components.pipelines) == 2
    for pipeline, loop in zip(components.pipelines, components.behavior_loops, strict=True):
        assert loop.lane == pipeline.lane and loop.generation is pipeline.generation
    with pytest.raises(ValueError, match="each behaviour branch has one loop"):
        replace(components, behavior_loops=())
    session_loop, physical_loop = components.behavior_loops
    with pytest.raises(ValueError, match="must drive the physical generation"):
        replace(components, behavior_loops=(session_loop, replace_loop(physical_loop, generation=None)))
    with pytest.raises(ValueError, match="only the session loop measures"):
        replace(components, behavior_loops=(replace_loop(session_loop, gauge=None), physical_loop))
    with pytest.raises(ValueError, match="must reduce the session branch"):
        replace(components, behavior_loops=(replace_loop(session_loop, runner=physical_loop.runner), physical_loop))

    async def scenario() -> None:
        await runtime.start()
        await asyncio.sleep(0.05)
        assert all(loop.running for loop in components.behavior_loops)
        report = await runtime.health()
        names = {item.name: item.status.value for item in report.checks}
        assert names["behavior_reduction_worker_session"] == "healthy"
        assert "generation_slots" not in names and "foresight_worker" not in names and "foresight" not in names
        await runtime.stop()
        assert not any(loop.running for loop in components.behavior_loops)

    asyncio.run(scenario())


@pytest.mark.parametrize("foresight", [True, False])
def test_the_reminder_outlet_is_built_once_before_the_behavior_side_and_only_with_foresight_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, foresight: bool
) -> None:
    """出口全进程只造一个（白天的口以后和取口要用同一个实例，两边靠实例里那把锁串起来）；开关关着时不造。组装不碰盘。
    出口给宿主看的类名按各支自己的词表取：会话一支的词编号在会话一支有名字、在物理一支没有。"""

    from habitus.behavior.kinds.words import initial_words
    from habitus.runtime.foresight_outlet import ReminderOutlet

    built: list[ReminderOutlet] = []
    real_init = ReminderOutlet.__init__

    def counting_init(self: ReminderOutlet, *args: object, **kwargs: object) -> None:
        built.append(self)
        real_init(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ReminderOutlet, "__init__", counting_init)
    runtime = _fully_enabled_runtime(tmp_path, foresight=foresight)
    outlet = runtime.components.outlet
    assert not runtime.config.storage_root.exists()
    if not foresight:
        assert built == [] and outlet is None
        return
    assert len(built) == 1 and outlet is built[0]
    branches = runtime.components.behavior
    assert branches is not None
    for lane, other in (("session", "physical"), ("physical", "session")):
        vocabulary = branches.of(lane).kind_store.read()
        word = initial_words(branches.of(lane).lane).words[0]
        token = str(word.id)
        assert vocabulary.get(word.id).name == word.name
        assert outlet._label(lane, token) == word.name
        assert outlet._label(other, token) == token


@pytest.mark.parametrize("foresight", [True, False])
def test_the_outlet_and_the_session_gate_share_the_said_directory_only_with_foresight_on(
    tmp_path: Path, foresight: bool
) -> None:
    """提醒"说了"的流水（裁定 129、130）：出口按支各一份（写），换代的算权重表、提醒表两步只有会话一支各接一份（读），和出口
    写的是同一个目录；物理一支两步都不接；开关关着时两支都不接、组装不碰盘。"""

    runtime = _fully_enabled_runtime(tmp_path, foresight=foresight)
    generations = {pipeline.lane: pipeline.generation.generation for pipeline in runtime.components.pipelines}
    gates = {lane: generation.gate for lane, generation in generations.items()}
    weights = {lane: generation.weights for lane, generation in generations.items()}
    assert all(gate is not None for gate in gates.values()) and all(item is not None for item in weights.values())
    session_gate, physical_gate = gates["session"], gates["physical"]
    session_weights, physical_weights = weights["session"], weights["physical"]
    assert session_gate is not None and physical_gate is not None and physical_gate.said is None
    assert session_weights is not None and physical_weights is not None and physical_weights.said is None
    assert not runtime.config.storage_root.exists()
    outlet = runtime.components.outlet
    if not foresight:
        assert outlet is None and session_gate.said is None and session_weights.said is None
        return
    assert session_weights.said is not None
    assert session_weights.said.directory == runtime.config.foresight_root / "session" / "said"
    assert outlet is not None and session_gate.said is not None
    root = runtime.config.foresight_root
    assert {lane: log.directory for lane, log in outlet.said.items()} == {
        "session": root / "session" / "said",
        "physical": root / "physical" / "said",
    }
    assert session_gate.said.directory == outlet.said["session"].directory
    assert session_gate.said is not outlet.said["session"]


@pytest.mark.parametrize("foresight", [True, False])
def test_the_daytime_hook_publishes_into_the_outlet_the_claim_reads(tmp_path: Path, foresight: bool) -> None:
    """白天判的口（裁定 129）写的出口就是 ``components.outlet``——取口用的那一个，同一把锁串起写清单和取；开关关着时没有口、
    不建出口，组装不碰盘。"""

    from habitus.behavior.fusion.lanes.session.lane import NoTurnRecorded
    from habitus.runtime.daytime_gate import DaytimeGate

    runtime = _fully_enabled_runtime(tmp_path, foresight=foresight)
    branches = runtime.components.behavior
    assert branches is not None
    hook = branches.session_lane.turn_recorded
    assert not runtime.config.storage_root.exists()
    if not foresight:
        assert runtime.components.outlet is None and isinstance(hook, NoTurnRecorded)
        return
    assert isinstance(hook, DaytimeGate) and hook.outlet is runtime.components.outlet
    assert hook.said.directory == runtime.config.foresight_root / "session" / "said"
    assert hook.kinds is branches.session.kind_store


def test_each_branch_hands_its_reduction_and_fusion_the_parameters_that_have_defaults(tmp_path: Path) -> None:
    """装一支时那几个有默认值、漏传了也不报错的参数，逐个看拿到的是组合根给的那一份：观测者是包过这一支的 ``LaneObserver``；
    封口视界、sweep 租约、物理一支的上限用了不是默认值的配置，漏传就会退回默认值；写锁配置、脏日日志漏传就是 None；会话
    一支一送到就封口、物理一支不。"""

    from habitus.behavior.fusion.lanes.physical import PhysicalLaneConfig
    from habitus.behavior.kinds.ids import Lane
    from habitus.runtime.behavior import LaneObserver, behavior_domain_configs

    overrides = {
        "context_lookback_seconds": 1234,
        "reduction_sweep_lock_ttl_seconds": 777,
        "physical_max_summary_chars": 123,
    }
    runtime = _fully_enabled_runtime(tmp_path, behavior=overrides)
    branches = runtime.components.behavior
    assert branches is not None
    shared_observer = runtime.components.infrastructure.observer
    domain = behavior_domain_configs(runtime.config.behavior)
    assert PhysicalLaneConfig().max_summary_chars != 123
    for branch in branches:
        runner = branch.reduction_runner
        assert isinstance(runner.observer, LaneObserver)
        assert runner.observer._observer is shared_observer and runner.observer._lane == branch.lane.value
        assert runner.context_lookback_seconds == 1234.0
        assert runner.sweep_lock_ttl_seconds == 777
        assert runner.write_config is not None and runner.write_config == domain.write
        assert runner.seal_on_arrival is (branch.lane is Lane.SESSION)
        assert runner.dirty_days is not None
        assert runner.dirty_days.root == (runtime.config.behavior_root / branch.lane.value / "reduction").resolve()
    assert branches.physical_lane.recorder.config.max_summary_chars == 123


def test_the_behavior_assembly_hands_its_clock_to_both_reductions(tmp_path: Path) -> None:
    """组合根生产上不给时钟（各组件取 UTC 此刻）；给了时，两支的归约和它们的失败链拿的都是这一个。"""

    from datetime import UTC, datetime

    from habitus.runtime.behavior import build_behavior_components, vocabulary_stores

    runtime = _fully_enabled_runtime(tmp_path)
    config = runtime.config

    def clock() -> datetime:
        return datetime(2026, 4, 6, tzinfo=UTC)

    lock_store = ProcessLocalLockStore()
    branches = build_behavior_components(
        config,
        structured_chat=runtime.components.models.structured_chat,
        lock_store=lock_store,
        clock=clock,
        calendar=None,
        kind_stores=vocabulary_stores(config, lock_store),
        outlet=None,
    )
    assert branches is not None
    for branch in branches:
        assert branch.reduction_runner.clock is clock
        assert branch.reduction_runner.failed_chains._clock is clock


def replace_loop(loop, **changes):  # type: ignore[no-untyped-def]
    """同一个循环换掉一样部件（构造器参数），别的照旧。"""

    from habitus.runtime.behavior_loop import BehaviorLoop

    values = dict(
        runner=loop.runner,
        lane=loop.lane,
        gauge=loop.gauge,
        generation=loop.generation,
        interval_seconds=loop.interval_seconds,
        shutdown_timeout_seconds=loop.shutdown_timeout_seconds,
    )
    values.update(changes)
    runner = values.pop("runner")
    return BehaviorLoop(runner, **values)


def test_a_pipeline_whose_parts_are_not_wired_together_is_refused(tmp_path: Path) -> None:
    """接线漏了的话，进程照常启动、health 全绿、新语义树的各步一代都不会跑，而配置里还开着——无处可查。"""

    runtime = _fully_enabled_runtime(tmp_path)
    components = runtime.components
    pipeline = components.pipeline("physical")
    assert pipeline is not None
    generation = pipeline.generation.generation
    # A1：模型队列随换代一起有、一起没有
    with pytest.raises(ValueError, match="come with the pipelines"):
        replace(components, pipelines=())
    with pytest.raises(ValueError, match="model queue worker must drive every pipeline"):
        replace(components, model_queue=None)
    # 换代没有自己的循环，驱动它的必须是这一支的归约循环（裁定 121）；语义树写锁换代与队列必须是同一把
    with pytest.raises(ValueError, match="each behaviour branch has one loop"):
        replace(components, behavior_loops=components.behavior_loops[:1])
    generation.scene_lock = None
    with pytest.raises(ValueError, match="share one scene write lock"):
        replace(pipeline)
    # 一支的管线的部件必须读那一支（接反了：物理的换代读会话的树）；模型队列 worker 按支的先后驱动各支的队列
    session = components.pipeline("session")
    assert session is not None
    with pytest.raises(ValueError, match="the physical generation must read the physical behaviour tree"):
        replace(session, behavior=pipeline.behavior)
    with pytest.raises(ValueError, match="drive every pipeline.s queue in order"):
        replace(components, pipelines=(pipeline, session))


def test_the_runtime_starts_and_stops_the_generation_worker(tmp_path: Path) -> None:
    """换代没有自己的循环：Runtime 起停的是各支的归约循环（每一轮看一眼换代，裁定 121）与模型队列；健康面上没有
    ``generation_worker`` 一项（A2-12），循环存活看 ``behavior_reduction_worker_<支>``。"""

    import asyncio
    runtime = _fully_enabled_runtime(tmp_path)
    pipeline = runtime.components.pipeline("session")
    assert pipeline is not None
    worker = pipeline.generation
    queue_worker, loops = runtime.components.model_queue, runtime.components.behavior_loops
    assert queue_worker is not None and loops

    def check(report, name):  # type: ignore[no-untyped-def]
        return next(item for item in report.checks if item.name == name)

    async def scenario() -> None:
        await runtime.start()
        await asyncio.sleep(0.05)
        assert all(loop.running for loop in loops) and queue_worker.running  # A1：模型队列的 worker 也由 Runtime 起停
        report = await runtime.health()
        assert not [item for item in report.checks if item.name == "generation_worker"]
        assert check(report, "behavior_reduction_worker_session").status.value == "healthy"
        assert check(report, "model_queue_worker").status.value == "healthy"
        await runtime.stop()
        assert not any(loop.running for loop in loops) and not queue_worker.running

    asyncio.run(scenario())
    # 放假数据有年份读不了：健康面报出来（非关键），进程照常
    worker.generation.scene.calendar.problems = ("2027.json: 写坏了",)  # type: ignore[attr-defined]
    calendar_check = check(asyncio.run(runtime.health()), "calendar")
    assert (
        calendar_check.status.value == "degraded"
        and "2027.json" in calendar_check.detail
        and not calendar_check.critical
    )
    worker.generation.scene.calendar.problems = ()  # type: ignore[attr-defined]
    assert not [item for item in asyncio.run(runtime.health()).checks if item.name.startswith("opportunities")]


def test_a_host_transcript_with_parallel_tools_whose_times_go_backwards_is_remembered_over_http(tmp_path: Path) -> None:
    """ZCode / OpenCode 并行工具的时刻倒退（调用 2 早于结果 1 开始、结果 2 早于结果 1 结束）：宿主自己合法的转写，
    本地服务收下（不是不可重试的 400、插件不会挡住这个会话），按转写顺序存、时刻不降。"""

    async def scenario() -> None:
        providers = runtime_dependencies()
        runtime = build_runtime(
            runtime_config(tmp_path), providers=providers, path_lock=PathLock(ProcessLocalLockStore())
        )
        runtime.initialize()
        start = 1_790_000_000_000

        def tool(call_id: str, begin: int, end: int) -> dict:
            return {
                "type": "tool", "callID": call_id, "tool": "WebSearch",
                "state": {"status": "completed", "input": {"q": call_id}, "output": call_id, "time": {"start": start + begin, "end": start + end}},
            }

        records = [
            {"info": {"role": "user", "time": {"created": start}}, "parts": [{"type": "text", "text": "查一下", "time": {"end": start}}]},
            {"info": {"role": "assistant", "time": {"created": start + 50}}, "parts": [
                tool("a", 100, 5000), tool("b", 200, 4000), {"type": "text", "text": "好了", "time": {"end": start + 5200}},
            ]},
        ]
        transport = httpx.ASGITransport(app=create_http_app(runtime))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as client:
            remembered = await client.post(
                "/api/v1/memory/remember",
                json={
                    "conversation_id": "zcode-parallel-tools",
                    "started_on": "2026-10-01",
                    "protocol": "zcode",
                    "payload": {"records": records},
                    "start_sequence": 0,
                    "occurred_at": BASE_TIME.isoformat(),
                    "after_turn": True,
                },
            )
        assert remembered.status_code == 200, remembered.text
        live = await runtime.read_live_conversation(ConversationAddress("zcode-parallel-tools", date(2026, 10, 1)))
        assert live is not None
        assert [(item.role.value, item.tool_call_id) for item in live.messages] == [
            ("prompt", None), ("tool_call", "a"), ("tool_result", "a"), ("tool_call", "b"), ("tool_result", "b"), ("completion", None)
        ]
        assert all(left.occurred_at <= right.occurred_at for left, right in zip(live.messages, live.messages[1:], strict=False))
        await runtime.close()

    asyncio.run(scenario())


def test_rounds_a_host_ended_with_a_quota_error_are_remembered_and_do_not_hold_up_the_next_one(tmp_path: Path) -> None:
    """真实 ZCode 形状（裁定 76 第 2 条）：两次工具之后 429、"继续"之后直接 429（这一轮只有他那句话），报错只在
    ``info.error``；两轮都照出一条答复封口，后面正常的一轮照常进记忆，没有一批被挡在前一批后面。"""

    async def scenario() -> None:
        providers = runtime_dependencies()
        runtime = build_runtime(
            runtime_config(tmp_path), providers=providers, path_lock=PathLock(ProcessLocalLockStore())
        )
        runtime.initialize()
        start = 1_791_467_400_000
        busy = {
            "name": "StartPlanBusyAutoRetryExhaustedError",
            "data": {"message": "Start Plan is busy and automatic model stream recovery reached the maximum retry count.",
                     "code": "model_rate_limited"},
        }

        def user(at: int, text: str) -> dict:
            return {"info": {"role": "user", "time": {"created": start + at}}, "parts": [{"type": "text", "text": text}]}

        def bash(call_id: str, at: int) -> dict:
            return {"type": "tool", "callID": call_id, "tool": "Bash",
                    "state": {"status": "completed", "input": {"command": "ls"}, "output": "a.txt", "time": {"start": start + at, "end": start + at + 10}}}

        batches = [
            [user(0, "看下目录"),
             {"info": {"role": "assistant", "time": {"created": start + 5}}, "parts": [{"type": "step-start"}, bash("b1", 10), bash("b2", 30)]},
             {"info": {"role": "assistant", "time": {"created": start + 60, "completed": start + 170}, "error": busy}, "parts": [{"type": "step-start"}]}],
            [user(1_000, "继续"),
             {"info": {"role": "assistant", "time": {"created": start + 1_010, "completed": start + 1_100}, "error": busy}, "parts": [{"type": "step-start"}]}],
            [user(2_000, "再试一次"),
             {"info": {"role": "assistant", "time": {"created": start + 2_010}}, "parts": [{"type": "text", "text": "好了"}]}],
        ]
        sequence = 0
        transport = httpx.ASGITransport(app=create_http_app(runtime))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as client:
            for records in batches:
                remembered = await client.post(
                    "/api/v1/memory/remember",
                    json={
                        "conversation_id": "zcode-quota",
                        "started_on": "2026-10-01",
                        "protocol": "zcode",
                        "payload": {"records": records},
                        "start_sequence": sequence,
                        "occurred_at": BASE_TIME.isoformat(),
                        "after_turn": True,
                    },
                )
                assert remembered.status_code == 200, remembered.text
                sequence = await runtime.conversation_cursor(ConversationAddress("zcode-quota", date(2026, 10, 1)))
        assert sequence == 10  # 6 + 2 + 2：每一批都进了 journal，一批也没被挡住
        await runtime.close()

    asyncio.run(scenario())


def _extreme_base(tmp_path: Path, shape: str) -> Path:
    if shape == "chinese-space-user":
        return tmp_path / "Users" / "张三 李四"
    base = tmp_path / "Users" / "张三 李四"
    while len(str(base)) < 230:
        base = base / ("深层-" + "d" * 30)
    return base


def _real_storage_config(base: Path) -> HabitusConfig:
    payload = yaml.safe_load((REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(base / "data")
    # 单测不往 127.0.0.1:4318 真导出（同 ``runtime_config``）
    payload["observability"]["tracing"]["enabled"] = False
    payload["models"]["chat"]["route"].update(provider="fake", adapter="fake_chat", credential_ref="")
    return HabitusConfig.from_mapping(payload)


def _all_paths(root: Path) -> list[str]:
    """列出根下全部路径；Windows 上用 ``\\\\?\\`` 扩展路径枚举，测试自己不先撞上 MAX_PATH。"""

    walk_root = str(root)
    if sys.platform == "win32":
        walk_root = "\\\\?\\" + walk_root
    found: list[str] = []
    for directory, names, files in os.walk(walk_root):
        found.extend(os.path.join(directory, name).removeprefix("\\\\?\\") for name in (*names, *files))
    return found


@pytest.mark.parametrize("with_service_lock", [True, False], ids=["serve-order", "runtime-only"])
@pytest.mark.parametrize("shape", ["chinese-space-user", "beyond-max-path"])
def test_runtime_remembers_a_turn_under_extreme_storage_roots(tmp_path: Path, shape: str, with_service_lock: bool) -> None:
    """阶段 3 极限用例：用户名含中文与空格、存储根深到其下文件超过 Windows 260 字符时，照 ``serve`` 的顺序先取实例锁、
    再初始化 Runtime（建根、打开 SQLite 锁库与召回状态库），收录一轮并读回。``runtime-only`` 一组不取实例锁，
    让 Windows 上实例锁那一层若先断，Runtime 建根与 SQLite 这两层仍各自被测到。

    全用真实存储：实例锁、SQLite 锁库与召回状态库。windows-latest 上关掉了系统长路径支持，这条用例在那里
    如实反映不经耐久写入层的部分能否越过 MAX_PATH。"""

    base = _extreme_base(tmp_path, shape)
    config = _real_storage_config(base)

    async def scenario() -> None:
        providers = runtime_dependencies()
        lock = ServiceInstanceLock(config.storage_root / "service" / "http.lock")
        if with_service_lock:
            lock.acquire()
        runtime = build_runtime(config, providers=providers)
        try:
            runtime.initialize()
            await _remember_one_turn(runtime)
            live = await runtime.read_live_conversation(ConversationAddress("极限-路径-会话", date(2026, 10, 1)))
            assert live is not None
            assert [item.role.value for item in live.messages] == ["prompt", "completion"]
        finally:
            await runtime.close()
            lock.release()  # 没取到时是空操作

    asyncio.run(scenario())
    paths = _all_paths(base / "data")
    sqlite_files = [path for path in paths if ".sqlite" in os.path.basename(path)]
    assert sqlite_files, paths
    if shape == "beyond-max-path":
        assert max(len(path) for path in sqlite_files) > 260
        assert max(len(path) for path in paths) > 260


async def _remember_one_turn(runtime: object) -> None:
    start = 1_790_000_000_000
    records = [
        {"info": {"role": "user", "time": {"created": start}}, "parts": [{"type": "text", "text": "记住我叫张三", "time": {"end": start}}]},
        {"info": {"role": "assistant", "time": {"created": start + 50}}, "parts": [{"type": "text", "text": "好的", "time": {"end": start + 60}}]},
    ]
    transport = httpx.ASGITransport(app=create_http_app(runtime))  # type: ignore[arg-type]
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as client:
        remembered = await client.post(
            "/api/v1/memory/remember",
            json={
                "conversation_id": "极限-路径-会话",
                "started_on": "2026-10-01",
                "protocol": "zcode",
                "payload": {"records": records},
                "start_sequence": 0,
                "occurred_at": BASE_TIME.isoformat(),
                "after_turn": True,
            },
        )
    assert remembered.status_code == 200, remembered.text


def test_refreshing_observability_publishes_worker_and_source_gauges_and_a_snapshot_event(tmp_path: Path) -> None:
    """可观测刷新只读：队列与锁的聚合值进一条 snapshot 事件，两个 Worker 的状态按每个状态一个 gauge 发；交付恢复之后
    每个 Source Consumer 还卡着几条也是 gauge（漏看一次事件不等于永远看不到）。"""

    from habitus.foundation.observability import ObservationStatus

    async def scenario() -> None:
        providers = runtime_dependencies()
        runtime = build_runtime(
            runtime_config(tmp_path),
            providers=providers,
            path_lock=PathLock(ProcessLocalLockStore()),
        )
        runtime.initialize()
        await runtime.recover_conversation_sources()
        snapshot = await runtime.refresh_observability()

        assert snapshot.gauges["memory_worker_state[worker_state=created]"] == 1.0
        assert snapshot.gauges["memory_worker_state[worker_state=running]"] == 0.0
        assert snapshot.gauges["lifecycle_worker_state[worker_state=created]"] == 1.0
        assert snapshot.gauges["conversation_source_delivery_stuck[consumer=memory]"] == 0.0
        (event,) = [item for item in snapshot.recent_events if item.category == "observability"][-1:]
        assert event.operation == "snapshot" and event.status is ObservationStatus.SUCCESS
        assert {"queue_queued", "queue_high_watermark", "active_locks", "hanging_locks"} <= set(event.attributes)

    asyncio.run(scenario())


def test_initialize_refuses_an_old_format_job_file(tmp_path: Path) -> None:
    """版本不对的任务文件（memory_job_v4）在启动时就报出看得懂的错。"""

    import json

    config = runtime_config(tmp_path)
    runtime = build_runtime(config, providers=runtime_dependencies(), path_lock=PathLock(ProcessLocalLockStore()))
    jobs_root = config.workflow_root / "jobs"
    jobs_root.mkdir(parents=True)
    (jobs_root / f"{'a' * 64}.json").write_text(json.dumps({"schema": "memory_job_v4"}), encoding="utf-8")

    with pytest.raises(Exception, match="memory_job_v4.*only reads"):
        runtime.initialize()
