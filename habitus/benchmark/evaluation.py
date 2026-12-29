"""将 answers.jsonl 交给独立 Judge，并耐久保存评分记录。"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast

from habitus.benchmark.judge import BenchmarkJudge
from habitus.benchmark.model import BenchmarkAnswerRecord, BenchmarkDataset, BenchmarkJudgeRecord
from habitus.benchmark.persistence import append_jsonl, file_sha256, prepare_resume_manifest, write_manifest
from habitus.benchmark.protocol import BenchmarkJudgePolicy, resolve_judge_policy
from habitus.benchmark.runner import BenchmarkRunError, load_answer_records
from habitus.config import HabitusConfig
from habitus.model_client import ProviderFactory, StructuredChatClient
from habitus.model_client.adapters import register_builtin_adapters


async def judge_answers(
    *,
    answers_path: str | Path,
    output_path: str | Path,
    dataset: BenchmarkDataset,
    judge_config: HabitusConfig,
    concurrency: int = 16,
    include_evidence: bool = False,
    judge_policy: BenchmarkJudgePolicy = BenchmarkJudgePolicy.DATASET_DEFAULT,
    resume: bool = False,
) -> tuple[BenchmarkJudgeRecord, ...]:
    """独立评分全部回答；Judge 故障与回答错误分别记录。"""

    if not 1 <= concurrency <= 256:
        raise ValueError("judge concurrency must be between one and 256")
    effective_policy = resolve_judge_policy(dataset.name, judge_policy)
    answers = load_answer_records(answers_path)
    questions = {
        (sample.sample_id, question.question_id): question
        for sample in dataset.samples
        for question in sample.questions
    }
    if set((answer.sample_id, answer.question_id) for answer in answers) - set(questions):
        raise BenchmarkRunError("answers contain questions outside the selected dataset")
    destination = Path(output_path).expanduser().resolve()
    manifest_path = destination.with_suffix(f"{destination.suffix}.manifest.json")

    route = judge_config.models.chat.route
    identity: dict[str, object] = {
        "answers_sha256": file_sha256(Path(answers_path)),
        "selected_sample_digests": [sample.digest for sample in dataset.samples],
        "include_evidence": include_evidence,
        "judge_policy": effective_policy.value,
        "concurrency": concurrency,
        "judge": {
            "provider": route.provider,
            "adapter": route.adapter,
            "model": route.model,
        },
        "config_fingerprint": hashlib.sha256(repr(judge_config).encode()).hexdigest(),
    }
    started_at = prepare_resume_manifest(
        manifest_path=manifest_path,
        existing_outputs=(destination,),
        identity=identity,
        resume=resume,
        label="judge",
        error_type=BenchmarkRunError,
    )
    existing = _existing_judgements(destination) if resume else {}
    judge = BenchmarkJudge(_judge_client(judge_config), policy=effective_policy)
    semaphore = asyncio.Semaphore(concurrency)
    schema = "habitus_benchmark_judge_run_v2"
    write_manifest(manifest_path, schema, "running", started_at, identity)

    async def grade(answer: BenchmarkAnswerRecord) -> BenchmarkJudgeRecord:
        key = (answer.sample_id, answer.question_id)
        if key in existing:
            return existing[key]
        if answer.error:
            return BenchmarkJudgeRecord(
                answer=answer,
                verdict="wrong",
                reasoning=f"Answer pipeline failed: {answer.error}",
            )
        evidence = questions[key].evidence_texts if include_evidence else ()
        async with semaphore:
            return await judge.grade(answer, evidence_texts=evidence)

    try:
        records = tuple(await asyncio.gather(*(grade(answer) for answer in answers)))
        for record in records:
            if (record.answer.sample_id, record.answer.question_id) not in existing:
                append_jsonl(destination, record.to_dict())
    except BaseException as exc:
        write_manifest(manifest_path, schema, "failed", started_at, identity, error=f"{type(exc).__name__}: {exc}")
        raise
    write_manifest(
        manifest_path,
        schema,
        "completed",
        started_at,
        identity,
        record_count=len(records),
        judge_error_count=sum(record.verdict == "judge_error" for record in records),
    )
    return records


async def validate_judge_config(judge_config: HabitusConfig) -> None:
    """在执行耗时的回答阶段前校验 Judge 适配器、凭据与出站网络配置。"""

    structured = _judge_client(judge_config)
    await structured.client.aclose()


def load_judge_records(path: str | Path) -> tuple[Mapping[str, object], ...]:
    """读取 Judge JSONL 供统计；保留原始字段避免二次丢失。"""

    source = Path(path).expanduser().resolve(strict=True)
    result: list[Mapping[str, object]] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BenchmarkRunError(f"judge JSONL is invalid at line {line_number}") from exc
        if not isinstance(value, Mapping):
            raise BenchmarkRunError(f"judge JSONL line {line_number} must be an object")
        result.append(value)
    return tuple(result)


def _judge_client(judge_config: HabitusConfig) -> StructuredChatClient:
    factory = ProviderFactory()
    register_builtin_adapters(factory)
    route = judge_config.models.chat.route
    chat = factory.create_chat_client(
        judge_config.models.chat,
        credentials=judge_config.credentials.resolve(route.credential_ref),
        outbound=judge_config.network,
        failures=judge_config.models.call_failures,
    )
    return StructuredChatClient(
        chat,
        allow_json_repair=judge_config.models.structured_output.allow_json_repair,
        validation_retries=judge_config.models.structured_output.validation_retries,
    )


def _existing_judgements(path: Path) -> dict[tuple[str, str], BenchmarkJudgeRecord]:
    if not path.exists():
        return {}
    result: dict[tuple[str, str], BenchmarkJudgeRecord] = {}
    for value in load_judge_records(path):
        answer = _answer_from_judge(value)
        verdict = str(value.get("verdict", ""))
        if verdict not in {"correct", "wrong", "judge_error"}:
            raise BenchmarkRunError("judge record contains an invalid verdict")
        record = BenchmarkJudgeRecord(
            answer=answer,
            verdict=cast(Literal["correct", "wrong", "judge_error"], verdict),
            reasoning=str(value.get("judge_reasoning", "")),
            judge_input_tokens=_int_value(value.get("judge_input_tokens", 0), "judge_input_tokens"),
            judge_output_tokens=_int_value(value.get("judge_output_tokens", 0), "judge_output_tokens"),
            judge_total_tokens=_int_value(value.get("judge_total_tokens", 0), "judge_total_tokens"),
            judge_latency_ms=_float_value(value.get("judge_latency_ms", 0.0), "judge_latency_ms"),
        )
        key = (answer.sample_id, answer.question_id)
        if key in result:
            raise BenchmarkRunError("judge JSONL contains duplicate question identities")
        result[key] = record
    return result


def _answer_from_judge(value: Mapping[str, object]) -> BenchmarkAnswerRecord:
    from habitus.benchmark.runner import answer_record_from_mapping

    return answer_record_from_mapping(value)


def _int_value(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BenchmarkRunError(f"judge record {label} must be an integer")
    return value


def _float_value(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise BenchmarkRunError(f"judge record {label} must be numeric")
    return float(value)


__all__ = ["judge_answers", "load_judge_records", "validate_judge_config"]
