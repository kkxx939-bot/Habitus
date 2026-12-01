"""换代与模型队列的 span 交给谁：开了 OTLP 时进 OTel（``ManagedObservability``），不落本地文件。

- ``SpanSink`` 给 ``foundation.tracing.open_trace`` 用：活的 span 开始时进 OTel 的当前 span（子 span、模型调用都挂在它下面），结束时
  把子 span 里的模型调用次数折进这个 span 的属性、一并挂上；没有 backend 时只折次数（模型队列一项调了几次模型靠它数）。
- ``ModelCallTracer`` 是一个观测后端：调用链上有 span 时，每一次模型调用（``model`` 类事件）补一个 ``model.call`` 子 span，挂在
  发起它的那一项下面，并把调用次数按（触点, 后端, 模型）累计到各级父 span 上（没成的另计 ``model_calls_failed``）；同时按
  （模型队列的那一类, 触点）记一条指标事件。
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from contextlib import AbstractContextManager
from datetime import timedelta
from typing import Protocol

from habitus.foundation.observability import ObservationEvent, ObservationStatus, Observer, record_observation
from habitus.foundation.tracing import SpanRecord, ancestors, record_child, tracing_active

#: 换代每一步的 span 名前缀（``generation.<步>``）。
STEP_SPAN_PREFIX = "generation."
#: 换代那一个父 span（各步的子 span 挂在它下面）。
GENERATION_SPAN = "generation.run"
#: 模型队列一项的 span（``runtime.model_queue.ITEM_SPAN``；类别在属性 ``category`` 上）。
QUEUE_ITEM_SPAN = "model_queue.item"


class SpanBackend(Protocol):
    """OTel 那一侧（``ManagedObservability``）：开一个当前 span、事后补一个已结束的 span。"""

    def start_span(
        self,
        category: str,
        operation: str,
        *,
        attributes: Mapping[str, str | int | float | bool] | None = None,
        traceparent: str | None = None,
    ) -> AbstractContextManager[MutableMapping[str, str | int | float | bool] | None]: ...

    def record_span(
        self,
        name: str,
        *,
        start_ns: int,
        end_ns: int,
        attributes: Mapping[str, str | int | float | bool],
        error_type: str | None = None,
    ) -> None: ...


class SpanSink:
    """span 的落地处（``foundation.tracing.TraceSink``）：``backend`` 是 OTel 那一侧，没有就只折模型调用次数。"""

    def __init__(self, backend: SpanBackend | None = None) -> None:
        self.backend = backend

    def started(self, record: SpanRecord) -> object:
        backend = self.backend
        if backend is None or record.ended_at is not None:
            return None
        category, _, operation = record.name.partition(".")
        manager = backend.start_span(category, operation or category, attributes=dict(record.attributes))
        late = manager.__enter__()
        return (manager, late)

    def finished(self, record: SpanRecord, handle: object) -> None:
        _fold_model_calls(record)
        backend = self.backend
        if isinstance(handle, tuple):
            manager, late = handle
            if isinstance(late, dict):
                late.update(record.attributes)
            manager.__exit__(None, None, None)
        elif backend is not None and record.ended_at is not None and record.name == "model.call":
            backend.record_span(
                record.name,
                start_ns=int(record.started_at.timestamp() * 1_000_000_000),
                end_ns=int(record.ended_at.timestamp() * 1_000_000_000),
                attributes=dict(record.attributes),
                error_type=record.error_type,
            )


def _fold_model_calls(record: SpanRecord) -> None:
    """子 span 里的模型调用摊进这个 span 的属性：总数、按触点、按后端 / 模型。"""

    if record.name == "model.call":
        return
    by_touch: dict[str, int] = {}
    by_model: dict[str, int] = {}
    for (touch, provider, model), count in record.model_calls.items():
        by_touch[touch] = by_touch.get(touch, 0) + count
        by_model[f"{provider}/{model}"] = by_model.get(f"{provider}/{model}", 0) + count
    record.attributes["model_calls"] = sum(by_touch.values())
    for touch, count in sorted(by_touch.items()):
        record.attributes[f"model_calls.touch.{touch}"[:128]] = count
    for model, count in sorted(by_model.items()):
        record.attributes[f"model_calls.model.{model}"[:128]] = count


class ModelCallTracer:
    """观测后端：把模型调用变成 ``model.call`` 子 span（只在调用链上有 span 时）。``metrics`` 收按（类别, 触点）的计数事件。"""

    def __init__(self, metrics: Observer | None = None) -> None:
        self.metrics = metrics

    def record(self, event: ObservationEvent) -> None:
        if event.category != "model" or event.operation not in ("complete", "complete_async") or not tracing_active():
            return
        attributes = event.attributes
        touch = str(attributes.get("touch") or "chat")
        # 后端与模型记实际作答的那一对（答复上带的）；没有答复（失败）时只有路由配置的那一对
        provider = str(attributes.get("response_provider") or attributes.get("provider") or "unknown")
        model = str(attributes.get("response_model") or attributes.get("model") or "unknown")
        retries = attributes.get("retry_count")
        failed = event.status is ObservationStatus.FAILURE
        record_child(
            "model.call",
            started_at=event.occurred_at - timedelta(seconds=event.duration_seconds),
            ended_at=event.occurred_at,
            attributes={
                **{
                    key: value
                    for key, value in attributes.items()
                    if key not in ("retry_count", "provider", "model", "response_provider", "response_model")
                },
                "touch": touch,
                "provider": provider,
                "model": model,
                "route_provider": str(attributes.get("provider") or "unknown"),
                "route_model": str(attributes.get("model") or "unknown"),
                "attempts": (retries if isinstance(retries, int) else 0) + 1,
                "duration_seconds": event.duration_seconds,
                "succeeded": not failed,
                **({"error_type": str(attributes.get("error_code") or "model_error")} if failed else {}),
            },
            error_type=str(attributes.get("error_code") or "model_error") if failed else None,
        )
        chain = ancestors()
        for item in chain:
            item.count_model_call(touch, provider, model)
            if failed:
                _bump(item, "model_calls_failed")  # 没成的调用数（不分种类：超时、连不上、额度、答得不合格……）
        if self.metrics is not None:
            self._count(chain, event.status, touch)

    def _count(self, chain: tuple[SpanRecord, ...], status: ObservationStatus, touch: str) -> None:
        """按（模型队列的那一类, 触点）记一条指标事件。"""

        assert self.metrics is not None
        category = next(
            (str(item.attributes.get("category") or "") for item in reversed(chain) if item.name == QUEUE_ITEM_SPAN),
            None,
        )
        if category:
            attributes: dict[str, str | int | float | bool] = {"category": category, "touch": touch}
            record_observation(self.metrics, "model_queue", "model_call", status, attributes=attributes)


def _bump(record: SpanRecord, name: str) -> None:
    value = record.attributes.get(name, 0)
    record.attributes[name] = (value if isinstance(value, int) else 0) + 1


__all__ = [
    "GENERATION_SPAN",
    "QUEUE_ITEM_SPAN",
    "STEP_SPAN_PREFIX",
    "ModelCallTracer",
    "SpanBackend",
    "SpanSink",
]
