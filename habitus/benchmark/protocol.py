"""与公开记忆基准对齐的可审计运行协议。"""

from __future__ import annotations

from enum import Enum

from habitus.benchmark.model import BenchmarkDatasetName

PUBLIC_RETRIEVAL_LIMIT = 10
PUBLIC_ANSWER_CONTEXT_CHARS = 4_000


class BenchmarkJudgePolicy(str, Enum):
    """公开数据集支持默认宽松口径，也可显式采用严格口径。"""

    DATASET_DEFAULT = "dataset-default"
    PUBLIC_LENIENT = "public-lenient"
    STRICT = "strict"


PUBLIC_JUDGE_POLICIES: tuple[BenchmarkJudgePolicy, ...] = (
    BenchmarkJudgePolicy.PUBLIC_LENIENT,
    BenchmarkJudgePolicy.STRICT,
)


def resolve_judge_policy(
    dataset: str | BenchmarkDatasetName,
    requested: str | BenchmarkJudgePolicy,
) -> BenchmarkJudgePolicy:
    """把自动策略解析为写入 Judge 清单的固定策略。"""

    dataset_name = BenchmarkDatasetName(dataset)
    policy = BenchmarkJudgePolicy(requested)
    if policy is BenchmarkJudgePolicy.PUBLIC_LENIENT and dataset_name is BenchmarkDatasetName.HABITUS:
        raise ValueError("public-lenient judge policy is only defined for LoCoMo and LongMemEval")
    if policy is not BenchmarkJudgePolicy.DATASET_DEFAULT:
        return policy
    if dataset_name in {BenchmarkDatasetName.LOCOMO, BenchmarkDatasetName.LONGMEMEVAL}:
        return BenchmarkJudgePolicy.PUBLIC_LENIENT
    return BenchmarkJudgePolicy.STRICT


__all__ = [
    "BenchmarkJudgePolicy",
    "PUBLIC_ANSWER_CONTEXT_CHARS",
    "PUBLIC_JUDGE_POLICIES",
    "PUBLIC_RETRIEVAL_LIMIT",
    "resolve_judge_policy",
]
