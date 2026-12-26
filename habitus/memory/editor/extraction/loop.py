"""Conversation 到严格候选和初步字段计划的受控解析流程。"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from dataclasses import replace
from datetime import tzinfo
from pathlib import Path
from typing import TypeVar

from habitus.infrastructure.editor.snapshot import SnapshotBatch, VersionedSnapshot
from habitus.memory.conversation import ConversationAddress, ConversationWorkspaceStore
from habitus.memory.document import MemoryDocument
from habitus.memory.editor.candidate import MemoryCandidateBatch, MemoryCandidateError, MemoryCandidateViolation
from habitus.memory.editor.extraction.config import MemoryExtractionConfig
from habitus.memory.editor.extraction.context import MemoryExtractionContext
from habitus.memory.editor.extraction.model import (
    MemoryExtractionCapacityError,
    MemoryExtractionPermanentError,
    MemoryExtractionResult,
    MemoryRetrievalAction,
    MemoryRetrievalDecision,
    MemoryRetrievalFinalDecision,
    MemoryRetrievalObservation,
    MemoryRetrievalStatus,
)
from habitus.memory.editor.extraction.prompt import MemoryExtractionPromptBuilder
from habitus.memory.editor.extraction.targets import read_unread_targets, repair_notes, stale_new_targets
from habitus.memory.editor.extraction.turn import MemoryTurnContext
from habitus.memory.editor.mutation import (
    MemoryFieldMergeError,
    MemoryMutationPlanner,
    MemoryMutationPlanningError,
    MemoryMutationReadSetLoader,
    MemoryNodeMatchError,
)
from habitus.memory.editor.retrieval import MemoryRelatedContext, MemoryRelatedRetriever
from habitus.memory.editor.scope_guard import (
    document_visible_for_workspace,
    resolve_extraction_workspace,
    scope_candidate_violations,
    uri_visible_for_workspace,
)
from habitus.memory.model import MemoryAddress
from habitus.memory.uri import MemoryURI
from habitus.model_client import (
    ChatCallContext,
    ChatMessage,
    ChatRequest,
    ModelInputTooLargeError,
    ModelStructuredOutputError,
    StructuredChatClient,
    StructuredResponse,
    estimate_utf8_bytes_tokens,
)
from habitus.pre.conversation import ConversationMessageRole, ConversationSegment

T = TypeVar("T")
_RETRIEVAL_PROMPT_VERSION = "memory_retrieval_grader_v4"
_CANDIDATE_PROMPT_VERSION = "memory_candidate_extraction_v4"


class MemoryExtractionLoop:
    """串联受控检索、模型候选生成和确定性初步字段计划。"""

    def __init__(
        self,
        *,
        client: StructuredChatClient,
        retriever: MemoryRelatedRetriever,
        zone: tzinfo,
        config: MemoryExtractionConfig | None = None,
        mutation_reader: MemoryMutationReadSetLoader | None = None,
        mutation_planner: MemoryMutationPlanner | None = None,
        cold_expander: Callable[[MemoryDocument], MemoryDocument] | None = None,
        workspace_store: ConversationWorkspaceStore | None = None,
    ) -> None:
        self.client = client
        self.retriever = retriever
        self.config = config or MemoryExtractionConfig()
        self.cold_expander = cold_expander
        self.workspace_store = workspace_store
        self.mutation_reader = mutation_reader or MemoryMutationReadSetLoader(retriever.snapshot_reader)
        self.mutation_planner = mutation_planner or MemoryMutationPlanner(
            retriever.schema_registry, cold_expander=cold_expander
        )
        self.prompt_builder = MemoryExtractionPromptBuilder(self.config, zone=zone, cold_expander=cold_expander)

    def turn_fits_whole(self, whole: ConversationSegment) -> bool:
        """整轮拼起来能不能一次抽取：对话材料（不带旧记忆的检索判定与候选两种请求，按真实请求投影估）放得进
        ``max_input_tokens`` 减去旧记忆预算 ``max_old_memory_tokens`` 与名字清单预算 ``max_listing_tokens`` 剩下的那部分。

        旧记忆按自己的预算另行装入（``_fit_initial_context``），所以只有这样估，读到多少旧记忆都不会让请求超限；
        配置里这两个数的关系本来就是"旧记忆之外留给对话与提示词"（``config/root.py`` 校验）。只看这一轮的消息与配置，
        同一轮里每一段的 Job 判出来都一样。
        """

        return self._material_fits(whole, None)

    async def extract(
        self,
        segment: ConversationSegment,
        *,
        turn_context: MemoryTurnContext | None = None,
        address: ConversationAddress | None = None,
    ) -> MemoryExtractionResult:
        """解析完整片段；检索、规划失败明确终止，候选通不过来源校验时修补一轮、仍不过只剔除那几条。"""

        if turn_context is not None:
            while turn_context.earlier_summaries and not self._material_fits(segment, turn_context):
                turn_context = turn_context.without_oldest_summary()
        context, active_ws = await _prepare_extraction_context(self, segment, address, turn_context)
        decisions: list[MemoryRetrievalDecision] = []
        observations: list[MemoryRetrievalObservation] = []
        ended_at_limit = False
        for iteration in range(1, self.config.max_retrieval_iterations):
            req = self._retrieval_request(
                segment,
                context,
                decisions,
                observations,
                allow_action=True,
                turn_context=turn_context,
                active_workspace=active_ws,
            )
            decision = (
                await self._complete_model(
                    req,
                    model_class=MemoryRetrievalDecision,
                    name="memory_retrieval_decision",
                    prompt_version=_RETRIEVAL_PROMPT_VERSION,
                )
            ).value
            decisions.append(decision)
            if decision.action is MemoryRetrievalAction.FINISH:
                break
            observations.append(await context.execute(decision, iteration=iteration))
        else:
            ended_at_limit = await self._final_retrieval_round(
                segment, context, decisions, observations, turn_context=turn_context, active_workspace=active_ws
            )

        candidates, rejections = await _candidate_batch(
            self, segment, context, turn_context, active_workspace=active_ws
        )
        old_memories, page_ids = context.snapshots, context.page_ids
        try:
            mutation_read_set = self.mutation_reader.load(candidates, old_memories)
            mutations = self.mutation_planner.plan(candidates, mutation_read_set, page_ids)
        except (MemoryFieldMergeError, MemoryMutationPlanningError, MemoryNodeMatchError) as exc:
            raise MemoryExtractionPermanentError("memory candidate batch failed preliminary mutation planning") from exc
        return MemoryExtractionResult(
            conversation_id=segment.conversation_id,
            segment_id=segment.segment_id,
            source_segment_digest=segment.digest,
            candidates=candidates,
            mutations=mutations,
            old_memories=old_memories,
            page_ids=page_ids.copy(),
            retrieval_decisions=tuple(decisions),
            retrieval_observations=tuple(observations),
            retrieval_ended_at_limit=ended_at_limit,
            source_rejections=rejections,
        )

    async def _repaired_candidates(
        self,
        request: ChatRequest,
        response: StructuredResponse[MemoryCandidateBatch],
        notes: tuple[str, ...],
    ) -> MemoryCandidateBatch:
        """把要改的条目与原因发回模型改一次（照 OpenViking ``extract_loop.py`` 的修补轮）：来源校验不过的，和写到
        已有旧卡片却没读过的地址的（那张旧卡片已补进请求）。

        修补轮走同一个结构化客户端与同一份输入预算；请求放不下、或答复用完结构纠错仍不合格时，退回第一次的
        答复，由调用方只剔除不合格的条目。
        """

        listing = "\n".join(f"- {note}" for note in notes)
        repair = replace(
            request,
            messages=(
                *request.messages,
                ChatMessage(role="assistant", content=response.raw_text),
                ChatMessage(
                    role="user",
                    content=(
                        "上一次输出的 MemoryCandidateBatch 里，下列条目要改（没通过来源校验的，冒号后是违反的规则）：\n"
                        f"{listing}\n"
                        "重新输出一个完整的 MemoryCandidateBatch：能依据完整事实与旧记忆改对的条目改对，"
                        "缺少来源、改不对的条目删掉；其余条目原样保留。不得为通过校验编造事实。"
                    ),
                ),
            ),
        )
        try:
            repaired = await self._complete_model(
                repair,
                model_class=MemoryCandidateBatch,
                name="memory_candidate_batch",
                prompt_version=_CANDIDATE_PROMPT_VERSION,
            )
        except (MemoryExtractionCapacityError, ModelStructuredOutputError):
            return response.value
        return repaired.value

    async def _final_retrieval_round(
        self,
        segment: ConversationSegment,
        context: MemoryExtractionContext,
        decisions: list[MemoryRetrievalDecision],
        observations: list[MemoryRetrievalObservation],
        *,
        turn_context: MemoryTurnContext | None,
        active_workspace: str | None = None,
    ) -> bool:
        """轮次用完后只问一次结束决策，返回检索是否在轮次上限处结束。

        这一轮不执行任何工具，候选生成只用已读到的旧记忆：判定不足、或答复用完结构纠错
        仍不合格，都不让 Job 失败，只记为在上限处结束。搜索与读取本身的失败发生在前面的
        动作轮，照常明确失败。
        """

        try:
            response = await self._complete_model(
                self._retrieval_request(
                    segment,
                    context,
                    decisions,
                    observations,
                    allow_action=False,
                    turn_context=turn_context,
                    active_workspace=active_workspace,
                ),
                model_class=MemoryRetrievalFinalDecision,
                name="memory_retrieval_decision",
                prompt_version=_RETRIEVAL_PROMPT_VERSION,
            )
        except ModelStructuredOutputError:
            return True
        decision = response.value
        decisions.append(decision)
        return decision.status is MemoryRetrievalStatus.INSUFFICIENT

    def _retrieval_request(
        self,
        segment: ConversationSegment,
        context: MemoryExtractionContext,
        decisions: list[MemoryRetrievalDecision],
        observations: list[MemoryRetrievalObservation],
        *,
        allow_action: bool,
        turn_context: MemoryTurnContext | None,
        active_workspace: str | None = None,
    ) -> ChatRequest:
        return self.prompt_builder.retrieval_request(
            segment,
            context,
            decisions=tuple(decisions),
            observations=tuple(observations),
            allow_action=allow_action,
            turn_context=turn_context,
            active_workspace=active_workspace,
        )

    def _material_fits(self, segment: ConversationSegment, turn_context: MemoryTurnContext | None) -> bool:
        """不带旧记忆与名字清单的两种请求是否都放得进留给对话与提示词的那部分预算。"""

        budget = self.config.max_input_tokens - self.config.max_old_memory_tokens - self.config.max_listing_tokens
        try:
            retrieval = self.prompt_builder.retrieval_request(
                segment, None, decisions=(), observations=(), allow_action=True, turn_context=turn_context
            )
            candidate = self.prompt_builder.candidate_request(segment, None, turn_context=turn_context)
        except MemoryExtractionCapacityError:
            return False
        return (
            self.client.estimate_model_input_tokens(
                retrieval, model_class=MemoryRetrievalDecision, name="memory_retrieval_decision"
            )
            <= budget
            and self.client.estimate_model_input_tokens(
                candidate, model_class=MemoryCandidateBatch, name="memory_candidate_batch"
            )
            <= budget
        )

    async def _complete_model(
        self,
        request: ChatRequest,
        *,
        model_class: type[T],
        name: str,
        prompt_version: str,
    ) -> StructuredResponse[T]:
        try:
            return await self.client.complete_model_async(
                request,
                model_class=model_class,
                name=name,
                context=ChatCallContext(
                    prompt_version=prompt_version,
                    input_token_limit=self.config.max_input_tokens,
                ),
            )
        except ModelInputTooLargeError as exc:
            raise MemoryExtractionCapacityError(
                "model-visible extraction request exceeds its configured token limit"
            ) from exc


async def _prepare_extraction_context(
    loop: MemoryExtractionLoop,
    segment: ConversationSegment,
    address: ConversationAddress | None,
    turn_context: MemoryTurnContext | None,
) -> tuple[MemoryExtractionContext, str | None]:
    active_workspace = await asyncio.to_thread(
        resolve_extraction_workspace, loop.workspace_store, address, segment, turn_context
    )
    doc_filter = (
        None
        if loop.workspace_store is None
        else (lambda doc, ws=active_workspace: document_visible_for_workspace(doc, ws))
    )
    uri_filter = (
        None
        if loop.workspace_store is None
        else (lambda uri, ws=active_workspace: uri_visible_for_workspace(loop.retriever.tree, uri, ws))
    )
    initial = _fit_initial_context(loop.config, segment, await loop.retriever.retrieve(segment, uri_filter=uri_filter))
    context = MemoryExtractionContext(
        initial,
        snapshot_reader=loop.retriever.snapshot_reader,
        config=loop.config,
        searcher=lambda keywords, directory, limit: loop.retriever.search(
            keywords, directory, limit=limit, document_filter=doc_filter
        ),
        document_filter=doc_filter,
        uri_filter=uri_filter,
    )
    return context, active_workspace


def _fit_initial_context(
    config: MemoryExtractionConfig,
    segment: ConversationSegment,
    initial: MemoryRelatedContext,
) -> MemoryRelatedContext:
    """完整保留档案与本段工具卡片；放不下明确失败。"""

    by_identity = {snapshot.identity: snapshot for snapshot in initial.snapshots.snapshots}
    essential = {str(MemoryURI.from_address(MemoryAddress.profile()))}
    for message in segment.messages:
        if message.role is ConversationMessageRole.TOOL_CALL:
            assert message.tool_name is not None
            essential.add(str(MemoryURI.from_address(MemoryAddress.tool(message.tool_name))))

    priority: list[str] = []
    seen: set[str] = set()
    for identity in sorted(essential):
        if identity in by_identity and identity not in seen:
            priority.append(identity)
            seen.add(identity)
    priority.extend(identity for identity in sorted(by_identity) if identity not in seen)

    selected: list[VersionedSnapshot[MemoryDocument]] = []
    total_bytes = 0
    total_tokens = 0
    for identity in priority:
        snapshot = by_identity[identity]
        next_bytes = total_bytes + snapshot.size_bytes
        next_tokens = total_tokens + estimate_utf8_bytes_tokens(snapshot.size_bytes)
        fits = (
            len(selected) < config.max_old_memory_items
            and next_bytes <= config.max_old_memory_bytes
            and next_tokens <= config.max_old_memory_tokens
        )
        if not fits:
            if identity in essential and snapshot.exists:
                raise MemoryExtractionCapacityError(
                    "required profile or tool memory cannot fit the extraction input budget"
                )
            continue
        selected.append(snapshot)
        total_bytes = next_bytes
        total_tokens = next_tokens

    return MemoryRelatedContext(
        conversation_id=initial.conversation_id,
        segment_id=initial.segment_id,
        source_segment_digest=initial.source_segment_digest,
        listing=initial.listing,
        omitted_listing_entries=initial.omitted_listing_entries,
        omitted_by_directory=initial.omitted_by_directory,
        snapshots=SnapshotBatch(
            snapshots=tuple(sorted(selected, key=lambda snapshot: snapshot.identity)),
            total_bytes=total_bytes,
        ),
    )


async def _candidate_batch(
    loop: MemoryExtractionLoop,
    segment: ConversationSegment,
    context: MemoryExtractionContext,
    turn_context: MemoryTurnContext | None,
    *,
    active_workspace: str | None = None,
) -> tuple[MemoryCandidateBatch, tuple[MemoryCandidateViolation, ...]]:
    """生成候选；来源校验不过的、工作区越界的、写到已有旧卡片却没读过的地址的，一起交回修补轮改一次，仍不合格的只剔掉那几条。"""

    request = loop.prompt_builder.candidate_request(
        segment, context, turn_context=turn_context, active_workspace=active_workspace
    )
    response = await loop._complete_model(
        request,
        model_class=MemoryCandidateBatch,
        name="memory_candidate_batch",
        prompt_version=_CANDIDATE_PROMPT_VERSION,
    )
    known_workspaces = await asyncio.to_thread(_collect_known_workspaces, loop.workspace_store, active_workspace)
    try:
        candidates = response.value
        unread, blocked_collisions = await asyncio.to_thread(read_unread_targets, context, candidates)
        old_memories, page_ids = context.snapshots, context.page_ids
        violations = candidates.context_violations(segment, old_memories, page_ids, cold_expander=loop.cold_expander)
        scope_violations = scope_candidate_violations(
            candidates, context, active_workspace=active_workspace, known_workspaces=known_workspaces
        )
        if violations or scope_violations or unread or blocked_collisions:
            if unread:  # 补读进来的旧卡片要出现在修补请求里
                request = loop.prompt_builder.candidate_request(
                    segment, context, turn_context=turn_context, active_workspace=active_workspace
                )
            notes = (
                *(violation.describe() for violation in violations),
                *(violation.describe() for violation in scope_violations),
                *repair_notes(context, unread, blocked_collisions),
            )
            candidates = await loop._repaired_candidates(request, response, notes)
        candidates, rejections = candidates.without_context_violations(
            segment, old_memories, page_ids, cold_expander=loop.cold_expander
        )
        candidates, scope_rejections = candidates.without(
            scope_candidate_violations(
                candidates, context, active_workspace=active_workspace, known_workspaces=known_workspaces
            )
        )
        candidates, stale = candidates.without(await asyncio.to_thread(stale_new_targets, context, candidates))
        candidates.validate_context(segment, old_memories, page_ids, cold_expander=loop.cold_expander)
    except MemoryCandidateError as exc:
        raise MemoryExtractionPermanentError("memory candidate batch failed source-context validation") from exc
    return candidates, (*rejections, *scope_rejections, *stale)


def _collect_known_workspaces(
    workspace_store: ConversationWorkspaceStore | None, active_workspace: str | None
) -> frozenset[str]:
    found = set(workspace_store.known_workspaces()) if workspace_store is not None else set()
    if active_workspace is None:
        return frozenset(found)
    parent = Path(active_workspace).parent
    if parent == Path(active_workspace):
        return frozenset(found)
    try:
        with os.scandir(parent) as entries:
            for idx, entry in enumerate(entries):
                if idx >= 128:
                    break
                if not entry.is_dir(follow_symlinks=False):
                    continue
                if os.path.exists(os.path.join(entry.path, ".git")):
                    found.add(Path(entry.path).as_posix() if os.name != "nt" else entry.path)
    except OSError:
        pass
    return frozenset(found)


__all__ = ["MemoryExtractionLoop"]
