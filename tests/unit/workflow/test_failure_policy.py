from datetime import date
from pathlib import Path

import pytest

from habitus.infrastructure.store.contracts import PathLock
from habitus.memory.conversation import ConversationAddress
from habitus.memory.editor import (
    MemoryCommitConflictError,
    MemoryCommitError,
    MemoryMutationReadConflictError,
    MemoryRelationReadConflictError,
)
from habitus.memory.editor.extraction import (
    MemoryExtractionCapacityError,
    MemoryExtractionError,
    MemoryExtractionPermanentError,
)
from habitus.memory.editor.retrieval import MemoryRetrievalError
from habitus.memory.workflow.failure import MemoryJobFailureKind, memory_job_failure_kind
from habitus.memory.workflow.jobs import MemoryJobConfig, MemoryJobError, MemoryJobLeaseLostError, MemoryJobStore
from habitus.model_client import (
    ModelAuthenticationError,
    ModelConfigurationError,
    ModelContentSafetyError,
    ModelInputTooLargeError,
    ModelPermissionError,
    ModelQuotaError,
    ModelRateLimitError,
    ModelResponseError,
    ModelStructuredOutputError,
    ModelTransportError,
)
from habitus.runtime.consistency import MemoryConsistencyService, MemoryConsistencyState
from tests.helpers import closed_turn, segment
from tests.lock_store import ProcessLocalLockStore

WAITS = MemoryJobFailureKind.WAITS_FOR_MODEL
RETRY = MemoryJobFailureKind.RETRYABLE
PERMANENT = MemoryJobFailureKind.PERMANENT


def wrapped(outer: BaseException, cause: BaseException) -> BaseException:
    outer.__cause__ = cause
    return outer


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (TimeoutError("slow"), RETRY),
        (MemoryCommitConflictError("changed"), RETRY),
        (MemoryMutationReadConflictError("old memory changed before mutation planning"), RETRY),
        (wrapped(MemoryMutationReadConflictError("changed"), ValueError("old memory changed")), RETRY),
        (MemoryRelationReadConflictError("memory changed before relation planning"), RETRY),
        (MemoryCommitError("stopped part-way"), RETRY),
        (wrapped(MemoryRetrievalError("memory read failed"), ModelTransportError("network")), WAITS),
        (wrapped(MemoryExtractionError("memory read failed"), ModelTransportError("network")), WAITS),
        (wrapped(MemoryRetrievalError("memory read failed"), RuntimeError("unknown")), RETRY),
        (wrapped(MemoryRetrievalError("memory read failed"), ValueError("bad hit")), RETRY),
        (wrapped(MemoryExtractionPermanentError("invalid"), ModelTransportError("network")), PERMANENT),
        (ModelTransportError("network"), WAITS),
        (ModelRateLimitError("rate limit"), WAITS),
        (ModelQuotaError("Insufficient Balance"), WAITS),
        (ModelAuthenticationError("invalid key"), WAITS),
        (ModelPermissionError("denied"), WAITS),
        (ModelResponseError("invalid"), WAITS),
        (ModelStructuredOutputError("model failed json_schema validation after 2 attempt(s)"), RETRY),
        (ModelInputTooLargeError("too large"), PERMANENT),
        (ModelContentSafetyError("blocked"), PERMANENT),
        (ModelConfigurationError("missing dependency"), WAITS),
        (MemoryExtractionCapacityError("too large"), PERMANENT),
        (MemoryExtractionPermanentError("invalid candidates"), PERMANENT),
        (MemoryJobLeaseLostError("lost"), PERMANENT),
        (MemoryJobError("invalid state"), PERMANENT),
        (ValueError("bad input"), PERMANENT),
        (RuntimeError("unknown runtime fault"), RETRY),
    ],
)
def test_failure_policy_waits_for_the_model_retries_transient_faults_and_stops_on_deterministic_ones(
    error: BaseException,
    kind: MemoryJobFailureKind,
) -> None:
    assert memory_job_failure_kind(error) is kind


def test_consistency_follows_job_status_and_reports_unknown_after_job_is_gone(
    tmp_path: Path,
) -> None:
    jobs = MemoryJobStore(
        tmp_path / "workflow",
        PathLock(ProcessLocalLockStore()),
        memory_root=tmp_path / "memory",
        config=MemoryJobConfig(),
    )
    address = ConversationAddress("conversation-1", date(2026, 7, 1))
    source_segment = segment(
        conversation_id=address.conversation_id,
        segment_id="000000000000-000000000001",
        messages=closed_turn(),
    )
    queued = jobs.activate(jobs.stage(address, source_segment))
    lease = jobs.claim(queued, "worker-1")
    consistency = MemoryConsistencyService(jobs)

    assert consistency.inspect(queued).state is MemoryConsistencyState.PENDING
    committed = jobs.complete(lease)
    assert consistency.inspect(queued).state is MemoryConsistencyState.COMMITTED
    assert jobs.discard_committed(committed)
    assert consistency.inspect(queued).state is MemoryConsistencyState.UNKNOWN
