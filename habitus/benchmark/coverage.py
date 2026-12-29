"""把 benchmark 代码能力与实际数据场景分开审计，避免用“支持”冒充“已覆盖”。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

from habitus.benchmark.model import BenchmarkDataset
from habitus.benchmark.protocol import (
    PUBLIC_ANSWER_CONTEXT_CHARS,
    PUBLIC_JUDGE_POLICIES,
    PUBLIC_RETRIEVAL_LIMIT,
)

REQUIRED_NATIVE_SCENARIOS = (
    "profile",
    "preference",
    "entity",
    "tool_success",
    "tool_failure_recovery",
    "memory_update",
    "memory_correction",
    "explicit_forget",
    "fully_invalidated",
    "duplicate_merge",
    "cross_conversation_order",
    "relation_add",
    "relation_remove",
    "relation_merge_migration",
    "hierarchical_retrieval",
    "relation_one_hop",
    "summary_fallback",
    "insufficient_no_answer",
    "temporal_reasoning",
    "multilingual",
    "long_context",
    "adversarial",
)


def benchmark_suite_matrix() -> tuple[Mapping[str, object], ...]:
    """返回 Habitus 支持的基准评测套件矩阵。"""

    return (
        _suite(
            "long_term_memory_qa",
            "implemented",
            f"LoCoMo、LongMemEval；Top-{PUBLIC_RETRIEVAL_LIMIT}、{PUBLIC_ANSWER_CONTEXT_CHARS} 字符回答预算、数据集专用 Answer/Judge 协议",
        ),
        _suite("retrieval_effectiveness", "implemented", "证据 Recall、Answer Judge、关系一跳和会话摘要"),
        _suite("retrieval_performance", "implemented", "稳态并发阶梯、Recall、QPS、p50/p95/p99 与饱和拐点"),
        _suite("runtime_contention", "implemented", "读写比例矩阵、MemoryJob 队列深度/年龄、排空和资源增长"),
        _suite("http_service", "implemented", "真实 HTTP 预热、稳态并发、写入任务跟踪和端到端长尾"),
        _suite("conversation_lifecycle", "implemented", "正式策略下按 Session 规模测量压缩、归档、清理和磁盘变化"),
        _suite("memory_semantic_evolution", "implemented", "仓库 native 数据覆盖四类节点、更新删除合并和关系"),
        _suite("boundary_aggregation", "implemented", "显式预算、独立运行 median/MAD、并发和规模双边界判定"),
    )


def audit_dataset_coverage(dataset: BenchmarkDataset) -> Mapping[str, object]:
    """统计一份实际数据覆盖了哪些复杂记忆场景；未标注就明确视为未覆盖。"""

    if not isinstance(dataset, BenchmarkDataset):
        raise TypeError("dataset must be BenchmarkDataset")
    scenarios: Counter[str] = Counter()
    question_types: Counter[str] = Counter()
    for sample in dataset.samples:
        for question in sample.questions:
            question_types[question.question_type] += 1
            question_scenarios: set[str] = set()
            declared = question.metadata.get("scenarios", ())
            if isinstance(declared, str):
                declared = (declared,)
            if isinstance(declared, list | tuple):
                for value in declared:
                    if isinstance(value, str) and value.strip():
                        question_scenarios.add(value.strip())
            if question.question_type in REQUIRED_NATIVE_SCENARIOS:
                question_scenarios.add(question.question_type)
            scenarios.update(question_scenarios)
    missing = tuple(name for name in REQUIRED_NATIVE_SCENARIOS if scenarios[name] == 0)
    return {
        "schema_version": "habitus_benchmark_coverage_v2",
        "public_protocol": {
            "retrieval_limit": PUBLIC_RETRIEVAL_LIMIT,
            "answer_context_chars": PUBLIC_ANSWER_CONTEXT_CHARS,
            "judge_policies": [policy.value for policy in PUBLIC_JUDGE_POLICIES],
        },
        "dataset": dataset.name.value,
        "sample_count": len(dataset.samples),
        "question_count": sum(question_types.values()),
        "question_types": dict(sorted(question_types.items())),
        "required_native_scenario_count": len(REQUIRED_NATIVE_SCENARIOS),
        "covered_native_scenario_count": len(REQUIRED_NATIVE_SCENARIOS) - len(missing),
        "scenario_counts": {name: scenarios[name] for name in REQUIRED_NATIVE_SCENARIOS},
        "missing_native_scenarios": list(missing),
        "native_scenarios_complete": not missing,
        "suite_matrix": list(benchmark_suite_matrix()),
    }


def _suite(name: str, status: str, evidence: str) -> Mapping[str, object]:
    return {"suite": name, "status": status, "evidence": evidence}


__all__ = [
    "REQUIRED_NATIVE_SCENARIOS",
    "audit_dataset_coverage",
    "benchmark_suite_matrix",
]
