"""把数据集完整会话送入真实 Habitus Runtime 并执行记忆问答。"""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

from habitus.benchmark.context import select_answer_context
from habitus.benchmark.isolation import isolated_config
from habitus.benchmark.metrics import evidence_recall
from habitus.benchmark.model import (
    BenchmarkAnswerRecord,
    BenchmarkDataset,
    BenchmarkMessage,
    BenchmarkQuestion,
    BenchmarkSample,
    BenchmarkSession,
)
from habitus.benchmark.persistence import (
    append_jsonl,
    build_ingest_record,
    file_sha256,
    ingest_identity_of,
    prepare_resume_manifest,
    read_jsonl,
    read_jsonl_unique_keys,
    reuse_ingested_sample,
    write_json,
    write_manifest,
)
from habitus.benchmark.prompts import answer_prompt
from habitus.benchmark.protocol import PUBLIC_ANSWER_CONTEXT_CHARS, PUBLIC_RETRIEVAL_LIMIT
from habitus.benchmark.replay import (
    ReplayClock,
    bind_replay_clocks,
    question_clock_time,
    scoped_search_clock,
    session_end_time,
)
from habitus.config import HabitusConfig
from habitus.memory.conversation import ConversationAddress
from habitus.memory.model import MemoryKind
from habitus.memory.uri import MemoryURI
from habitus.memory.workflow import MemoryJobStatus
from habitus.model_client import ChatCallContext, ChatMessage, ChatRequest
from habitus.pre.conversation import (
    ConversationBatch,
    ConversationMessage,
    ConversationMessageRole,
    ConversationToolResultContentMode,
    ConversationToolResultStatus,
)
from habitus.runtime import Runtime, build_runtime


class BenchmarkRunError(RuntimeError):
    """基准无法保证样本隔离、完整导入或结果耐久性。"""


class BenchmarkRunner:
    """按样本隔离记忆根，顺序导入 Session，并并发回答该样本的问题。"""

    def __init__(
        self,
        config: HabitusConfig,
        dataset: BenchmarkDataset,
        *,
        output_directory: str | Path,
        work_directory: str | Path,
        top_k: int = PUBLIC_RETRIEVAL_LIMIT,
        max_answer_context_chars: int = PUBLIC_ANSWER_CONTEXT_CHARS,
        question_concurrency: int = 8,
        resume: bool = False,
    ) -> None:
        if not isinstance(config, HabitusConfig):
            raise TypeError("benchmark config must be HabitusConfig")
        if not isinstance(dataset, BenchmarkDataset):
            raise TypeError("benchmark dataset must be BenchmarkDataset")
        if not 1 <= top_k <= config.memory.search_service.max_limit:
            raise ValueError("benchmark top_k exceeds SearchService limits")
        if not 1 <= question_concurrency <= 256:
            raise ValueError("question_concurrency must be between one and 256")
        if (
            isinstance(max_answer_context_chars, bool)
            or not isinstance(max_answer_context_chars, int)
            or max_answer_context_chars <= 0
        ):
            raise ValueError("max_answer_context_chars must be a positive integer")
        self.base_config = config
        self.dataset = dataset
        self.output_directory = Path(output_directory).expanduser().resolve()
        self.work_directory = Path(work_directory).expanduser().resolve()
        self.top_k = top_k
        self.max_answer_context_chars = max_answer_context_chars
        self.question_concurrency = question_concurrency
        self.resume = resume
        self.answers_path = self.output_directory / "answers.jsonl"
        self.ingest_path = self.output_directory / "ingest.jsonl"
        self.manifest_path = self.output_directory / "run.json"

    async def run(self) -> tuple[BenchmarkAnswerRecord, ...]:
        """执行全部选定样本，逐条耐久写出答案以支持中断续跑。"""

        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.work_directory.mkdir(parents=True, exist_ok=True)
        identity = self._run_identity()
        sample_manifests = tuple(
            self.work_directory / self.dataset.name.value / sample.sample_id / "benchmark_ingest.json"
            for sample in self.dataset.samples
        )
        started_at = prepare_resume_manifest(
            manifest_path=self.manifest_path,
            existing_outputs=(self.answers_path, self.ingest_path, *sample_manifests),
            identity=identity,
            resume=self.resume,
            label="benchmark",
            error_type=BenchmarkRunError,
        )
        existing = self._existing_answers() if self.resume else {}
        ingested_ids = (
            read_jsonl_unique_keys(
                self.ingest_path, field="sample_id", label="ingest.jsonl", error_type=BenchmarkRunError
            )
            if self.resume
            else set()
        )
        ingest_identity = ingest_identity_of(identity)
        schema = "habitus_benchmark_run_v2"
        write_manifest(self.manifest_path, schema, "running", started_at, identity)
        completed: list[BenchmarkAnswerRecord] = []
        try:
            for sample in self.dataset.samples:
                completed.extend(await self._run_sample(sample, existing, ingested_ids, ingest_identity))
        except BaseException as exc:
            write_manifest(
                self.manifest_path, schema, "failed", started_at, identity, error=f"{type(exc).__name__}: {exc}"
            )
            raise
        write_manifest(
            self.manifest_path,
            schema,
            "completed",
            started_at,
            identity,
            answer_count=len(completed),
            answer_error_count=sum(bool(record.error) for record in completed),
        )
        return tuple(completed)

    def _run_identity(self) -> Mapping[str, object]:
        chat = self.base_config.models.chat.route
        revision = _source_revision()
        return {
            "dataset": self.dataset.name.value,
            "dataset_source": self.dataset.source_path,
            "dataset_sha256": file_sha256(Path(self.dataset.source_path)),
            "work_directory": str(self.work_directory),
            "selected_sample_digests": [sample.digest for sample in self.dataset.samples],
            "sample_count": len(self.dataset.samples),
            "question_count": sum(len(sample.questions) for sample in self.dataset.samples),
            "top_k": self.top_k,
            "max_answer_context_chars": self.max_answer_context_chars,
            "benchmark_protocol": {
                "name": "public-memory-benchmark-v1",
            },
            "question_concurrency": self.question_concurrency,
            "config_fingerprint": hashlib.sha256(repr(self.base_config).encode()).hexdigest(),
            "chat": {
                "provider": chat.provider,
                "adapter": chat.adapter,
                "model": chat.model,
            },
            "code_revision": revision,
            "source_tree_sha256": _source_tree_sha256(),
        }

    async def _run_sample(
        self,
        sample: BenchmarkSample,
        existing: Mapping[tuple[str, str], BenchmarkAnswerRecord],
        ingested_ids: set[str],
        ingest_identity: Mapping[str, object],
    ) -> tuple[BenchmarkAnswerRecord, ...]:
        sample_root = self.work_directory / self.dataset.name.value / sample.sample_id
        sample_config = isolated_config(self.base_config, storage_root=sample_root)
        runtime = build_runtime(sample_config)
        write_clock = bind_replay_clocks(runtime, sample)
        try:
            runtime.initialize()
            await self._ingest_sample(runtime, sample, sample_root, write_clock, ingested_ids, ingest_identity)
            pending = [
                question for question in sample.questions if (sample.sample_id, question.question_id) not in existing
            ]
            semaphore = asyncio.Semaphore(self.question_concurrency)

            async def answer(question: BenchmarkQuestion) -> BenchmarkAnswerRecord:
                async with semaphore:
                    return await self._answer(runtime, sample, question)

            generated = tuple(await asyncio.gather(*(answer(question) for question in pending)))
            for record in generated:
                append_jsonl(self.answers_path, record.to_dict())
            retained = tuple(
                existing[(sample.sample_id, question.question_id)]
                for question in sample.questions
                if (sample.sample_id, question.question_id) in existing
            )
            return (*retained, *generated)
        finally:
            await runtime.close()

    async def _ingest_sample(
        self,
        runtime: Runtime,
        sample: BenchmarkSample,
        sample_root: Path,
        write_clock: ReplayClock,
        ingested_ids: set[str],
        ingest_identity: Mapping[str, object],
    ) -> None:
        manifest_path = sample_root / "benchmark_ingest.json"
        if reuse_ingested_sample(
            manifest_path=manifest_path,
            ingest_path=self.ingest_path,
            sample_id=sample.sample_id,
            sample_digest=sample.digest,
            resume=self.resume,
            ingested_ids=ingested_ids,
            ingest_identity=ingest_identity,
            error_type=BenchmarkRunError,
        ):
            return
        if sample.sample_id in ingested_ids:
            raise BenchmarkRunError(f"ingest.jsonl contains sample without work manifest: {sample.sample_id}")
        _assert_clean_work_tree(runtime, sample.sample_id)

        started = time.perf_counter()
        job_count = message_count = committed_jobs = 0
        for session in sample.sessions:
            write_clock.advance_to(session_end_time(session))
            address = ConversationAddress(f"{sample.sample_id}-{session.session_id}", session.started_at.date())
            batch = conversation_batch(address.conversation_id, session)
            message_count += len(batch.messages)
            ingest = runtime.components.workflow.enqueuer.append_and_maybe_enqueue(address, batch, after_turn=True)
            flushed = runtime.components.workflow.enqueuer.flush(address)
            job_count += len(ingest.jobs) + len(flushed.jobs)
            if runtime.components.conversation.journal.read_live(address) is not None:
                raise BenchmarkRunError(
                    f"dataset session is not a complete flushable conversation: {sample.sample_id}/{session.session_id}"
                )
            while True:
                result = await runtime.run_next()
                if result.job is None:
                    break
                committed_jobs += result.job.status is MemoryJobStatus.COMMITTED

        addresses = runtime.components.memory.tree.list_addresses(limit=10_000)
        ingest_record = build_ingest_record(
            dataset=self.dataset.name.value,
            sample_id=sample.sample_id,
            source_id=sample.source_id,
            sample_digest=sample.digest,
            ingest_identity=ingest_identity,
            session_count=len(sample.sessions),
            kind_names=tuple(addr.kind.value for addr in addresses),
            message_count=message_count,
            job_count=job_count,
            committed_jobs=committed_jobs,
            latency_ms=(time.perf_counter() - started) * 1_000,
        )
        write_json(manifest_path, ingest_record)
        append_jsonl(self.ingest_path, ingest_record)
        ingested_ids.add(sample.sample_id)

    async def _answer(
        self,
        runtime: Runtime,
        sample: BenchmarkSample,
        question: BenchmarkQuestion,
    ) -> BenchmarkAnswerRecord:
        retrieval_started = time.perf_counter()
        kinds, expected_summary, expected_related = _retrieval_options(question)
        try:
            with scoped_search_clock(question_clock_time(sample, question)):
                search = await runtime.search_memory(question.question, limit=self.top_k, kinds=kinds)
            retrieval_latency_ms = (time.perf_counter() - retrieval_started) * 1_000
            answer_context = select_answer_context(search, max_content_chars=self.max_answer_context_chars)
            context = answer_context.text
            retrieved_uris = tuple(str(item.uri) for item in search.memories)
            related_uris = tuple(
                sorted(
                    {
                        str(MemoryURI.from_address(related.document.address))
                        for memory in search.memories
                        for related in memory.related
                    }
                )
            )
            summary_ids = tuple(item.reference.identity for item in search.summaries)
            # 检索没有单独的"够不够"评估与 Summary 后备：会话摘要第一轮就能查，交出了就算用到了
            summaries_used = bool(search.summaries)
            sufficient = None
        except Exception as exc:
            return _answer_error(
                self.dataset.name.value,
                sample,
                question,
                stage="retrieval",
                error=exc,
                retrieval_latency_ms=(time.perf_counter() - retrieval_started) * 1_000,
                answer_context_limit_chars=self.max_answer_context_chars,
                expected_summary_fallback=expected_summary,
                expected_related_memory=expected_related,
            )

        answer_started = time.perf_counter()
        try:
            response = await runtime.components.models.chat.complete_async(
                ChatRequest(
                    messages=(
                        ChatMessage(
                            role="user",
                            content=answer_prompt(self.dataset.name, question, context),
                        ),
                    ),
                    temperature=0.0,
                    max_output_tokens=2_000,
                ),
                context=ChatCallContext(
                    prompt_version="habitus_benchmark_answer_v2",
                    metadata={
                        "dataset": self.dataset.name.value,
                        "sample_id": sample.sample_id,
                        "question_id": question.question_id,
                    },
                ),
            )
            if not response.content or not response.content.strip():
                raise BenchmarkRunError("answer model returned empty content")
        except Exception as exc:
            return _answer_error(
                self.dataset.name.value,
                sample,
                question,
                stage="answer",
                error=exc,
                retrieval_latency_ms=retrieval_latency_ms,
                context_chars=len(context),
                retrieved_uris=retrieved_uris,
                related_uris=related_uris,
                summary_fallback_ids=summary_ids,
                answer_memory_uris=answer_context.memory_uris,
                answer_related_uris=answer_context.related_uris,
                answer_summary_ids=answer_context.summary_ids,
                skipped_context_ids=answer_context.skipped_ids,
                answer_context_limit_chars=self.max_answer_context_chars,
                summary_fallback_attempted=summaries_used,
                retrieval_sufficient=sufficient,
                expected_summary_fallback=expected_summary,
                expected_related_memory=expected_related,
                answer_latency_ms=(time.perf_counter() - answer_started) * 1_000,
            )
        usage = response.usage
        prompt_evidence_recall = evidence_recall(context, question.evidence_texts)
        return BenchmarkAnswerRecord(
            dataset=self.dataset.name.value,
            sample_id=sample.sample_id,
            source_id=sample.source_id,
            question_id=question.question_id,
            question_type=question.question_type,
            question=question.question,
            reference_answer=question.reference_answer,
            response=response.content.strip(),
            question_time=(question.question_time.isoformat() if question.question_time else ""),
            retrieved_uris=retrieved_uris,
            related_uris=related_uris,
            summary_fallback_ids=summary_ids,
            answer_memory_uris=answer_context.memory_uris,
            answer_related_uris=answer_context.related_uris,
            answer_summary_ids=answer_context.summary_ids,
            skipped_context_ids=answer_context.skipped_ids,
            answer_context_limit_chars=self.max_answer_context_chars,
            summary_fallback_attempted=summaries_used,
            retrieval_sufficient=sufficient,
            evidence_count=len(question.evidence_texts),
            evidence_recall=prompt_evidence_recall,
            expected_summary_fallback=expected_summary,
            expected_related_memory=expected_related,
            summary_fallback_route_correct=(None if expected_summary is None else summaries_used is expected_summary),
            related_memory_route_correct=(None if expected_related is None else bool(related_uris) is expected_related),
            context_chars=len(context),
            context_tokens_approx=max(0, len(context) // 4),
            answer_input_tokens=usage.input_tokens,
            answer_output_tokens=usage.output_tokens,
            answer_total_tokens=usage.total_tokens,
            retrieval_latency_ms=retrieval_latency_ms,
            answer_latency_ms=(time.perf_counter() - answer_started) * 1_000,
        )

    def _existing_answers(self) -> dict[tuple[str, str], BenchmarkAnswerRecord]:
        if not self.answers_path.exists():
            return {}
        result: dict[tuple[str, str], BenchmarkAnswerRecord] = {}
        for value in read_jsonl(self.answers_path, error_type=BenchmarkRunError):
            record = answer_record_from_mapping(value)
            key = (record.sample_id, record.question_id)
            if key in result:
                raise BenchmarkRunError("answers.jsonl contains duplicate question results")
            result[key] = record
        return result


def answer_record_from_mapping(value: Mapping[str, object]) -> BenchmarkAnswerRecord:
    """从耐久 JSONL 恢复回答记录，拒绝缺失的关键字段。"""

    required = {
        "dataset",
        "sample_id",
        "source_id",
        "question_id",
        "question_type",
        "question",
        "reference_answer",
        "response",
        "question_time",
        "retrieved_uris",
        "related_uris",
        "summary_fallback_ids",
        "answer_memory_uris",
        "answer_related_uris",
        "answer_summary_ids",
        "skipped_context_ids",
        "answer_context_limit_chars",
        "summary_fallback_attempted",
        "retrieval_sufficient",
        "evidence_count",
        "evidence_recall",
        "expected_summary_fallback",
        "expected_related_memory",
        "summary_fallback_route_correct",
        "related_memory_route_correct",
        "context_chars",
        "context_tokens_approx",
        "answer_input_tokens",
        "answer_output_tokens",
        "answer_total_tokens",
        "retrieval_latency_ms",
        "answer_latency_ms",
        "error",
    }
    if not required <= set(value):
        raise BenchmarkRunError("answer record is missing required fields")
    return BenchmarkAnswerRecord(
        dataset=str(value["dataset"]),
        sample_id=str(value["sample_id"]),
        source_id=str(value["source_id"]),
        question_id=str(value["question_id"]),
        question_type=str(value["question_type"]),
        question=str(value["question"]),
        reference_answer=str(value["reference_answer"]),
        response=str(value["response"]),
        question_time=str(value["question_time"]),
        retrieved_uris=tuple(str(item) for item in _list_field(value, "retrieved_uris")),
        related_uris=tuple(str(item) for item in _list_field(value, "related_uris")),
        summary_fallback_ids=tuple(str(item) for item in _list_field(value, "summary_fallback_ids")),
        answer_memory_uris=tuple(str(item) for item in _list_field(value, "answer_memory_uris")),
        answer_related_uris=tuple(str(item) for item in _list_field(value, "answer_related_uris")),
        answer_summary_ids=tuple(str(item) for item in _list_field(value, "answer_summary_ids")),
        skipped_context_ids=tuple(str(item) for item in _list_field(value, "skipped_context_ids")),
        answer_context_limit_chars=_int_value(
            value["answer_context_limit_chars"],
            "answer_context_limit_chars",
        ),
        summary_fallback_attempted=_required_bool(
            value["summary_fallback_attempted"],
            "summary_fallback_attempted",
        ),
        retrieval_sufficient=_optional_bool(value["retrieval_sufficient"], "retrieval_sufficient"),
        evidence_count=_int_value(value["evidence_count"], "evidence_count"),
        evidence_recall=(
            None if value["evidence_recall"] is None else _float_value(value["evidence_recall"], "evidence_recall")
        ),
        expected_summary_fallback=_optional_bool(
            value["expected_summary_fallback"],
            "expected_summary_fallback",
        ),
        expected_related_memory=_optional_bool(
            value["expected_related_memory"],
            "expected_related_memory",
        ),
        summary_fallback_route_correct=_optional_bool(
            value["summary_fallback_route_correct"],
            "summary_fallback_route_correct",
        ),
        related_memory_route_correct=_optional_bool(
            value["related_memory_route_correct"],
            "related_memory_route_correct",
        ),
        context_chars=_int_value(value["context_chars"], "context_chars"),
        context_tokens_approx=_int_value(value["context_tokens_approx"], "context_tokens_approx"),
        answer_input_tokens=_int_value(value["answer_input_tokens"], "answer_input_tokens"),
        answer_output_tokens=_int_value(value["answer_output_tokens"], "answer_output_tokens"),
        answer_total_tokens=_int_value(value["answer_total_tokens"], "answer_total_tokens"),
        retrieval_latency_ms=_float_value(value["retrieval_latency_ms"], "retrieval_latency_ms"),
        answer_latency_ms=_float_value(value["answer_latency_ms"], "answer_latency_ms"),
        error=str(value["error"]),
    )


def load_answer_records(path: str | Path) -> tuple[BenchmarkAnswerRecord, ...]:
    """读取 answers.jsonl，并确保题目身份不重复。"""

    records = tuple(answer_record_from_mapping(value) for value in read_jsonl(Path(path), error_type=BenchmarkRunError))
    identities = tuple((record.sample_id, record.question_id) for record in records)
    if len(set(identities)) != len(identities):
        raise BenchmarkRunError("answers JSONL contains duplicate question identities")
    return records


def conversation_batch(
    conversation_id: str,
    session: BenchmarkSession,
    *,
    start_sequence: int = 0,
) -> ConversationBatch:
    """把数据集 Session 转成严格保留角色和工具边界的 ConversationBatch。"""

    if isinstance(start_sequence, bool) or not isinstance(start_sequence, int) or start_sequence < 0:
        raise ValueError("start_sequence must be a non-negative integer")
    messages = tuple(
        _conversation_message(message, start_sequence + offset) for offset, message in enumerate(session.messages)
    )
    return ConversationBatch(conversation_id=conversation_id, messages=messages)


def _conversation_message(message: BenchmarkMessage, sequence: int) -> ConversationMessage:
    role = ConversationMessageRole(message.role)
    if role is ConversationMessageRole.TOOL_RESULT:
        if message.tool_status is None:
            raise BenchmarkRunError("tool_result benchmark message lost its terminal status")
        return ConversationMessage(
            message_id=message.message_id,
            sequence=sequence,
            role=role,
            occurred_at=message.occurred_at,
            content=message.content,
            tool_call_id=message.tool_call_id,
            tool_name=message.tool_name,
            tool_status=ConversationToolResultStatus(message.tool_status),
            content_mode=ConversationToolResultContentMode.INLINE,
            source_ref=message.source_ref,
        )
    return ConversationMessage(
        message_id=message.message_id,
        sequence=sequence,
        role=role,
        occurred_at=message.occurred_at,
        content=message.content,
        tool_call_id=message.tool_call_id,
        tool_name=message.tool_name,
    )


def _answer_error(
    dataset: str,
    sample: BenchmarkSample,
    question: BenchmarkQuestion,
    *,
    stage: str,
    error: Exception,
    retrieval_latency_ms: float,
    context_chars: int = 0,
    retrieved_uris: tuple[str, ...] = (),
    related_uris: tuple[str, ...] = (),
    summary_fallback_ids: tuple[str, ...] = (),
    answer_memory_uris: tuple[str, ...] = (),
    answer_related_uris: tuple[str, ...] = (),
    answer_summary_ids: tuple[str, ...] = (),
    skipped_context_ids: tuple[str, ...] = (),
    answer_context_limit_chars: int = 0,
    summary_fallback_attempted: bool = False,
    retrieval_sufficient: bool | None = None,
    expected_summary_fallback: bool | None = None,
    expected_related_memory: bool | None = None,
    answer_latency_ms: float = 0.0,
) -> BenchmarkAnswerRecord:
    return BenchmarkAnswerRecord(
        dataset=dataset,
        sample_id=sample.sample_id,
        source_id=sample.source_id,
        question_id=question.question_id,
        question_type=question.question_type,
        question=question.question,
        reference_answer=question.reference_answer,
        response="",
        question_time=question.question_time.isoformat() if question.question_time else "",
        retrieved_uris=retrieved_uris,
        related_uris=related_uris,
        summary_fallback_ids=summary_fallback_ids,
        answer_memory_uris=answer_memory_uris,
        answer_related_uris=answer_related_uris,
        answer_summary_ids=answer_summary_ids,
        skipped_context_ids=skipped_context_ids,
        answer_context_limit_chars=answer_context_limit_chars,
        summary_fallback_attempted=summary_fallback_attempted,
        retrieval_sufficient=retrieval_sufficient,
        evidence_count=len(question.evidence_texts),
        evidence_recall=None,
        expected_summary_fallback=expected_summary_fallback,
        expected_related_memory=expected_related_memory,
        summary_fallback_route_correct=None,
        related_memory_route_correct=None,
        context_chars=context_chars,
        context_tokens_approx=max(0, context_chars // 4),
        answer_input_tokens=0,
        answer_output_tokens=0,
        answer_total_tokens=0,
        retrieval_latency_ms=retrieval_latency_ms,
        answer_latency_ms=answer_latency_ms,
        error=f"{stage}: {type(error).__name__}: {error}",
    )


def _list_field(value: Mapping[str, object], name: str) -> list[object]:
    selected = value[name]
    if not isinstance(selected, list):
        raise BenchmarkRunError(f"answer record {name} must be an array")
    return selected


def _int_value(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BenchmarkRunError(f"answer record {label} must be an integer")
    return value


def _float_value(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise BenchmarkRunError(f"answer record {label} must be numeric")
    return float(value)


def _optional_bool(value: object, label: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise BenchmarkRunError(f"answer record {label} must be boolean or null")
    return value


def _required_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise BenchmarkRunError(f"answer record {label} must be boolean")
    return value


def _retrieval_options(
    question: BenchmarkQuestion,
) -> tuple[tuple[MemoryKind, ...], bool | None, bool | None]:
    raw_kinds = question.metadata.get("kinds", ())
    if not isinstance(raw_kinds, list | tuple) or any(not isinstance(item, str) for item in raw_kinds):
        raise BenchmarkRunError("question metadata kinds must be a string array")
    try:
        kinds = tuple(MemoryKind(item) for item in raw_kinds)
    except ValueError as exc:
        raise BenchmarkRunError("question metadata kinds contains an unsupported memory kind") from exc
    if len(kinds) != len(set(kinds)):
        raise BenchmarkRunError("question metadata kinds must be unique")
    return (
        kinds,
        _metadata_optional_bool(question.metadata, "expect_summary_fallback"),
        _metadata_optional_bool(question.metadata, "expect_related_memory"),
    )


def _metadata_optional_bool(metadata: Mapping[str, object], name: str) -> bool | None:
    value = metadata.get(name)
    if value is not None and not isinstance(value, bool):
        raise BenchmarkRunError(f"question metadata {name} must be boolean")
    return value


def _assert_clean_work_tree(runtime: Runtime, sample_id: str) -> None:
    has_conversation_data = runtime.config.conversation_root.exists() and any(
        runtime.config.conversation_root.rglob("*.jsonl")
    )
    if (
        runtime.components.workflow.jobs.high_watermark() != 0
        or runtime.components.memory.tree.list_addresses(limit=10_000)
        or has_conversation_data
    ):
        raise BenchmarkRunError(f"sample work tree contains an incomplete prior import: {sample_id}")


def _source_revision() -> str:
    # 本文件是 habitus/benchmark/runner.py，parents[2] 才是仓库根。
    root = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return revision or "unknown"


def _source_tree_sha256() -> str:
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    files: list[Path] = []
    for name in (
        "habitus/config",
        "habitus/model_client",
        "habitus/runtime",
        "habitus/benchmark",
        "habitus/foundation",
        "habitus/infrastructure",
        "habitus/memory",
        "habitus/pre",
    ):
        directory = root / name
        if directory.exists():
            benchmark_results = root / "habitus" / "benchmark" / "results"
            files.extend(
                path
                for path in directory.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and not path.is_relative_to(benchmark_results)
                and path.suffix in {".json", ".md", ".py", ".yaml", ".yml"}
            )
    for path in sorted(files):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


__all__ = [
    "BenchmarkRunError",
    "BenchmarkRunner",
    "answer_record_from_mapping",
    "conversation_batch",
    "load_answer_records",
]
