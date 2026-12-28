"""预测重做片 5c：换代外面只为"给人看"、又和别处重复的东西削掉以后，留下来的行为还在。

- 走了退路还看得见：某一步抛错，这一代照常写成，完成标记里这一步是 ``degraded`` 带原因，健康面 ``generation_fallbacks`` 报出它；
  结果、完成标记、报告、指标事件里都不再有"退路几次"；
- 卡住看到就报、好了就消：第一眼看到定稿日不连续就报那一天，下一眼连续了就消；
- span 照样到 OTel：换代的 ``generation.run`` 与十步、模型队列一项与它下面的 ``model.call`` 都交给 backend；队列一项调了几次模型照样
  数得对（不给 backend 时也对）；盘上没有 ``traces`` 目录；
- 清旧文件在一处：这一代写成以后清完成标记、报告、提醒表记录、白天判的文件；一代没写成一样都不清；
- 完成标记只有该有的栏（``generation_mark_v4``）；配置里再写 ``scene.generation_stuck_ticks`` 是未知字段。

各条用到的新名字在函数里 import：改动之前每条各自失败，看得出是哪一条。
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import fields
from datetime import timedelta
from pathlib import Path

import pytest

from habitus.behavior.retry import Attempt, RetryItem
from habitus.config import ConfigError
from habitus.config.scene import SceneConfig
from habitus.foundation.observability import ObservationEvent, ObservationStatus
from habitus.runtime import generation_result
from habitus.runtime.daytime_log import DaytimeLog
from habitus.runtime.generation_marks import GenerationMark, GenerationMarkError, GenerationMarks
from habitus.runtime.generation_report import GenerationReports
from habitus.runtime.generation_result import DEGRADED, DONE, MARK, STEPS, WEIGHTS, GenerationResult
from habitus.runtime.generation_runner import GenerationRunner, GenerationSettings
from habitus.runtime.generation_trace import ModelCallTracer
from habitus.runtime.health import _generation_state_checks
from habitus.runtime.model_queue import RETRY
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.store import WeightStore
from tests.unit.runtime.test_generation import NOW, TODAY, wired
from tests.unit.runtime.test_generation_gate import CONFIG as GATE_CONFIG
from tests.unit.runtime.test_generation_gate import RULES
from tests.unit.runtime.test_generation_weights import wired as wired_with_weights
from tests.unit.runtime.test_model_queue_acceptance import (
    CountingChains,
    chain_item,
    fresh,
    generation_on,
    queue_on,
    retry_stage,
)
from tests.unit.runtime.test_scene_step import publish_step_day

YESTERDAY = TODAY - timedelta(days=1)


class Recorder:
    def __init__(self) -> None:
        self.events: list[ObservationEvent] = []

    def record(self, event: ObservationEvent) -> None:
        self.events.append(event)


class Backend:
    """记下自己收到什么的 OTel 一侧：开过的 span（名字、结束时挂上的属性）与事后补的 span。"""

    def __init__(self) -> None:
        self.started: list[tuple[str, dict[str, str | int | float | bool]]] = []
        self.recorded: list[tuple[str, dict[str, str | int | float | bool]]] = []

    @contextmanager
    def start_span(
        self,
        category: str,
        operation: str,
        *,
        attributes: Mapping[str, str | int | float | bool] | None = None,
        traceparent: str | None = None,
    ) -> Iterator[MutableMapping[str, str | int | float | bool] | None]:
        late: dict[str, str | int | float | bool] = dict(attributes or {})
        self.started.append((f"{category}.{operation}", late))
        yield late

    def record_span(
        self,
        name: str,
        *,
        start_ns: int,
        end_ns: int,
        attributes: Mapping[str, str | int | float | bool],
        error_type: str | None = None,
    ) -> None:
        self.recorded.append((name, dict(attributes)))


def runner(run, tmp_path: Path, **options) -> GenerationRunner:  # type: ignore[no-untyped-def]
    return GenerationRunner(
        run,
        reports=GenerationReports(tmp_path / "scene" / "generation" / "reports", artifact_root=tmp_path),
        **options,
    )


# ── 走了退路还看得见 ──────────────────────────────────────────────────────


def test_a_step_that_falls_back_is_still_visible_but_nothing_counts_fallbacks_any_more(tmp_path: Path) -> None:
    site, run = wired_with_weights(tmp_path)
    publish_step_day(site)

    def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    run.weights.refresh = broken  # type: ignore[method-assign, union-attr]
    recorder = Recorder()
    worker = runner(run, tmp_path, observer=recorder)
    result = asyncio.run(worker.look())
    assert result is not None and result.complete
    mark = run.marks.read(TODAY)
    assert mark is not None and mark.steps[WEIGHTS]["outcome"] == DEGRADED
    assert "权重表出错" in (mark.steps[WEIGHTS]["reason"] or "")
    check = {item.name: item for item in _generation_state_checks(worker)}["generation_fallbacks"]
    assert check.detail.startswith(f"{TODAY} ") and "weights: 权重表出错: OSError" in check.detail
    # 全仓不再记"退路几次"：结果、口径、完成标记、报告、指标事件里都没有
    assert "fallbacks" not in {item.name for item in fields(GenerationResult)}
    assert not [name for name in dir(generation_result) if name.startswith("FALLBACK")]
    written = json.loads(run.marks.path(TODAY).read_text(encoding="utf-8"))
    assert "fallbacks" not in written
    report = worker.reports.read(TODAY)  # type: ignore[union-attr]
    assert report is not None and "fallbacks" not in report
    assert all("model_calls" not in step for step in report["steps"].values())  # type: ignore[union-attr]
    assert not [event for event in recorder.events if event.operation == "fallback"]


# ── 卡住看到就报、好了就消 ────────────────────────────────────────────────


def test_a_stuck_day_is_reported_at_the_first_look_and_cleared_at_the_next_contiguous_one(tmp_path: Path) -> None:
    gap = YESTERDAY - timedelta(days=1)
    closed = [YESTERDAY - timedelta(days=2), YESTERDAY]
    run = wired(tmp_path, [], closed_days=lambda: tuple(closed))
    worker = runner(run, tmp_path)
    assert "stuck_ticks" not in {item.name for item in fields(GenerationSettings)}
    assert asyncio.run(worker.look()) is None
    assert worker.stuck == gap
    check = {item.name: item for item in _generation_state_checks(worker)}["generation_stuck"]
    assert str(gap) in check.detail
    closed.append(gap)  # 那一天定稿了：连续到昨天
    assert asyncio.run(worker.look()) is not None
    assert worker.stuck is None
    assert "generation_stuck" not in {item.name for item in _generation_state_checks(worker)}


# ── span 照样到 OTel、队列的模型调用次数照样对 ──────────────────────────────


def test_a_generation_hands_its_run_span_and_the_ten_step_spans_to_the_backend(tmp_path: Path) -> None:
    from habitus.runtime.generation_trace import SpanSink

    backend = Backend()
    run = wired(tmp_path, [])
    worker = runner(run, tmp_path, spans=SpanSink(backend))
    result = asyncio.run(worker.look())
    assert result is not None and result.complete
    steps = [(name, late) for name, late in backend.started if name.startswith("generation.")]  # 语义树一步里另有子 span
    assert [name for name, _late in steps] == ["generation.run", *(f"generation.{step}" for step in STEPS)]
    assert backend.started[0][0] == "generation.run"
    # 每一步的 span 带着这一步的结局（与结果里的一样）
    assert [late["outcome"] for _name, late in steps[1:]] == [item.outcome for item in result.steps]
    assert result.step(MARK).outcome == DONE  # type: ignore[union-attr]
    assert backend.started[0][1]["complete"] is True
    assert not [path for path in tmp_path.rglob("*") if path.name == "traces"]


class CallingChains(CountingChains):
    """链处理器的替身：试一次就调两次模型（模型客户端发给观测后端的那两条 ``model`` 事件）。"""

    def __init__(self, tracer: ModelCallTracer) -> None:
        super().__init__()
        self.tracer = tracer

    async def attempt(self, item: RetryItem) -> Attempt:
        for touch in ("describe", "pick"):
            self.tracer.record(
                ObservationEvent(
                    "model",
                    "complete",
                    ObservationStatus.SUCCESS,
                    0.5,
                    attributes={"touch": touch, "provider": "fake", "model": "m"},
                )
            )
        return await super().attempt(item)


def _drain_one_retry(root: Path, spans: object) -> list[dict[str, object]]:
    site, scene = fresh(root)
    chains = CallingChains(ModelCallTracer())
    stage = retry_stage(root, chains)
    stage.branches[0].backlog.put(chain_item("今天出错的链", TODAY))
    queue = queue_on(root, scene, site, retry=stage, sealed=lambda: None, spans=spans)
    report = asyncio.run(queue.drain())
    assert [(item.category, item.outcome) for item in report.done] == [(RETRY, DONE)]
    assert report.done[0].model_calls == 2
    assert queue.journal is not None
    return [dict(line) for line in queue.journal.read(TODAY)]


def test_a_queue_item_hands_its_span_and_its_model_calls_to_the_backend_and_counts_them(tmp_path: Path) -> None:
    from habitus.runtime.generation_trace import SpanSink

    backend = Backend()
    (line,) = _drain_one_retry(tmp_path, SpanSink(backend))
    assert line["category"] == RETRY and line["model_calls"] == 2
    assert [name for name, _late in backend.started] == ["model_queue.item"]
    late = backend.started[0][1]
    assert late["model_calls"] == 2 and late["model_calls.touch.describe"] == 1 and late["model_calls.touch.pick"] == 1
    assert [name for name, _attributes in backend.recorded] == ["model.call", "model.call"]
    assert {attributes["touch"] for _name, attributes in backend.recorded} == {"describe", "pick"}
    assert not [path for path in tmp_path.rglob("*") if path.name == "traces"]


def test_without_a_backend_a_queue_item_still_counts_its_model_calls(tmp_path: Path) -> None:
    from habitus.runtime.generation_trace import SpanSink

    (line,) = _drain_one_retry(tmp_path, SpanSink())
    assert line["model_calls"] == 2
    assert not [path for path in tmp_path.rglob("*") if path.name == "traces"]


def test_nothing_writes_a_traces_directory_after_a_generation_and_queue_items(tmp_path: Path) -> None:
    from habitus.runtime.generation_trace import SpanSink

    sink = SpanSink(Backend())
    site, scene = fresh(tmp_path)
    run = generation_on(tmp_path, site, scene)
    asyncio.run(runner(run, tmp_path, spans=sink).look())
    assert run.marks.finished(TODAY) is True
    _drain_one_retry(tmp_path / "queue", sink)
    assert not [path for path in tmp_path.rglob("*") if path.name == "traces"]


# ── 清旧文件在一处 ────────────────────────────────────────────────────────


def _old_files(tmp_path: Path, gate: GateStore, daytime: DaytimeLog, marks: GenerationMarks) -> dict[str, Path]:
    """四样各放一份早于保留天数的、一份没过期的（内容不要紧：清只看文件名里的日子）。"""

    stale, fresh_day = TODAY - timedelta(days=20), TODAY - timedelta(days=2)
    reports = tmp_path / "scene" / "generation" / "reports"
    found = {
        "mark_stale": marks.path(stale),
        "mark_fresh": marks.path(fresh_day),
        "report_stale": reports / f"{stale}.json",
        "report_fresh": reports / f"{fresh_day}.json",
        "gate_stale": gate.path(stale),
        "gate_fresh": gate.path(fresh_day),
        "daytime_stale": daytime.path(stale),
        "daytime_fresh": daytime.path(fresh_day),
    }
    for path in found.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    return found


def _with_gate(tmp_path: Path):  # type: ignore[no-untyped-def]
    from habitus.runtime.generation_gate import LaneGate

    weights = WeightStore(tmp_path / "scene", lane="session", fallback_generations=2)
    gate = GateStore(tmp_path / "scene", lane="session")
    daytime = DaytimeLog(tmp_path / "foresight" / "session", lane="session")
    lane = LaneGate(weights, gate, GATE_CONFIG, RULES, daytime=daytime)
    site, run = wired_with_weights(tmp_path, gate=lane)
    publish_step_day(site)
    return run, gate, daytime


def test_a_written_generation_prunes_all_four_kinds_even_when_the_gate_step_failed(tmp_path: Path) -> None:
    run, gate, daytime = _with_gate(tmp_path)

    def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    run.gate.refresh = broken  # type: ignore[method-assign, union-attr]  # 提醒表这一步没成：清旧文件不靠它
    files = _old_files(tmp_path, gate, daytime, run.marks)
    result = asyncio.run(runner(run, tmp_path, settings=GenerationSettings(kept_days=10)).look())
    assert result is not None and result.complete and result.step("gate").outcome == DEGRADED  # type: ignore[union-attr]
    assert {name: path.exists() for name, path in files.items()} == {
        name: name.endswith("_fresh") for name in files
    }


def test_a_written_generation_keeps_said_lines_older_than_the_kept_days(tmp_path: Path) -> None:
    """流水（"说了"）不按天数清（裁定 130）：这一代写成以后，早于保留天数的流水还在，提醒表记录、白天判的文件照清。"""

    from habitus.runtime.foresight_said import SaidLog
    from habitus.runtime.generation_gate import LaneGate

    weights = WeightStore(tmp_path / "scene", lane="session", fallback_generations=2)
    gate = GateStore(tmp_path / "scene", lane="session")
    daytime = DaytimeLog(tmp_path / "foresight" / "session", lane="session")
    said = SaidLog(tmp_path / "foresight" / "session", lane="session")
    site, run = wired_with_weights(
        tmp_path, gate=LaneGate(weights, gate, GATE_CONFIG, RULES, daytime=daytime, said=said)
    )
    publish_step_day(site)
    files = _old_files(tmp_path, gate, daytime, run.marks)
    stale, fresh_day = TODAY - timedelta(days=20), TODAY - timedelta(days=2)
    kept = {"said_stale": said.path(stale), "said_fresh": said.path(fresh_day)}
    for path in kept.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    result = asyncio.run(runner(run, tmp_path, settings=GenerationSettings(kept_days=10)).look())
    assert result is not None and result.complete
    assert {name: path.exists() for name, path in files.items()} == {name: name.endswith("_fresh") for name in files}
    assert all(path.exists() for path in kept.values())


def test_a_generation_that_is_not_written_prunes_nothing(tmp_path: Path) -> None:
    run, gate, daytime = _with_gate(tmp_path)

    def unreadable(*, cutoff):  # type: ignore[no-untyped-def]
        raise OSError("behaviour tree")

    run.series.read = unreadable  # type: ignore[method-assign]  # 读序列（必须成）没成：今天没有这一代
    files = _old_files(tmp_path, gate, daytime, run.marks)
    result = asyncio.run(runner(run, tmp_path, settings=GenerationSettings(kept_days=10)).look())
    assert result is not None and not result.complete and result.failed == "series"
    assert all(path.exists() for path in files.values())


# ── 完成标记、配置 ────────────────────────────────────────────────────────


def test_a_mark_has_only_its_own_fields_and_an_older_shape_is_refused_naming_the_file(tmp_path: Path) -> None:
    marks = GenerationMarks(tmp_path / "scene" / "generation", artifact_root=tmp_path)
    mark = GenerationMark(
        day=TODAY,
        finished_at=NOW,
        steps={MARK: {"outcome": DONE, "reason": None}},
        problems=("错误·看不到：处理不了 1，内容安全 0，格式不合 0",),
    )
    marks.write(mark)
    assert marks.read(TODAY) == mark
    written = json.loads(marks.path(TODAY).read_text(encoding="utf-8"))
    assert written["schema"] == "generation_mark_v4"
    assert set(written) == {"schema", "day", "finished_at", "steps", "problems"}
    assert {item.name for item in fields(GenerationMark)} == {"day", "finished_at", "steps", "problems"}
    older = {
        "schema": "generation_mark_v3",
        "day": YESTERDAY.isoformat(),
        "finished_at": NOW.isoformat(),
        "series_cutoff": YESTERDAY.isoformat(),
        "vocabulary_version": 1,
        "steps": {},
        "fallbacks": {},
        "problems": [],
    }
    marks.path(YESTERDAY).write_text(json.dumps(older), encoding="utf-8")
    with pytest.raises(GenerationMarkError, match=re.escape(str(marks.path(YESTERDAY)))):
        marks.read(YESTERDAY)


def test_the_stuck_ticks_key_is_an_unknown_scene_field() -> None:
    with pytest.raises(ConfigError, match=r"unknown config field 'config\.scene\.generation_stuck_ticks'"):
        SceneConfig.from_mapping({"generation_stuck_ticks": 3})


def test_a_generation_still_writes_its_report_inputs(tmp_path: Path) -> None:
    """完成标记删掉的序列截止日、词表版本在每代报告的 ``inputs`` 里还在。"""

    run = wired(tmp_path, [])
    worker = runner(run, tmp_path)
    result = asyncio.run(worker.look())
    assert result is not None and result.complete
    report = worker.reports.read(TODAY)  # type: ignore[union-attr]
    assert report is not None
    assert report["inputs"]["series_cutoff"] == TODAY.isoformat()  # type: ignore[index]
    assert report["inputs"]["vocabulary_version"] == 1  # type: ignore[index]
