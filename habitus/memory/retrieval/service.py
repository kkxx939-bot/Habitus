"""面向 Agent 的只读记忆检索：清单 → 挑（或 HotDirect 预加载）→ 找 → 判，最多再走一轮。

能查三处：四类卡片、每一轮的记录、会话摘要。整次查询（含"被用到"的记账）有一个总时间上限，到点就把已经
找到的交出去，不返回空（fail_closed 模式下读降级则交付 degraded + 空上下文）。模型不可用时只交出档案并写明原因，
不拿关键词匹配顶替"挑"和"判"。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from datetime import UTC, datetime, tzinfo

from habitus.foundation.observability import NullObserver, Observer
from habitus.foundation.workspace import ScopePolicy
from habitus.memory.conversation import (
    ConversationAddress,
    ConversationSummaryMatch,
    ConversationSummaryReader,
    ConversationWorkspaceStore,
)
from habitus.memory.model import MemoryAddress, MemoryKind
from habitus.memory.recall import MemoryRecallLifecycle, MemoryRecallTarget
from habitus.memory.retrieval.acknowledgement import MemoryColdProbeExpander, search_observation_event
from habitus.memory.retrieval.assembler import MemoryContextAssembler
from habitus.memory.retrieval.catalog import MemoryCatalog, MemoryCatalogReader
from habitus.memory.retrieval.context import ConversationSearchContext, ConversationSearchContextReader
from habitus.memory.retrieval.hot_direct import HotDirectPreload, run_hot_direct_preload
from habitus.memory.retrieval.materials import render_judge_materials, render_judge_materials_with_status
from habitus.memory.retrieval.model import (
    MemoryMatchedMemory,
    MemorySearchDegradationStage,
    MemorySearchResult,
    MemorySearchServiceConfig,
)
from habitus.memory.retrieval.records import BehaviorRecord, BehaviorRecordSource
from habitus.memory.retrieval.relations import RelationExpander
from habitus.memory.retrieval.request import MemorySearchRequestNormalizer
from habitus.memory.retrieval.scoping import kinds_for_policy
from habitus.memory.retrieval.search_exec import (
    ConversationSummaryUseRecorder,
    SearchExecDeps,
    SearchFindings,
    gather_plan,
    hand_over_result,
    read_cards,
    select_findings,
)
from habitus.memory.retrieval.steps import SearchSteps, judge_materials_truncated
from habitus.memory.retrieval.summaries import ConversationSummaryFallbackExpander
from habitus.memory.snapshot import MemorySnapshotReader
from habitus.memory.uri import MemoryURI
from habitus.model_client import BRIEFS, ModelErrorRule, StructuredChatClient, model_failure

_PROFILE_URI = MemoryURI.from_address(MemoryAddress.profile())
_Found = SearchFindings


class SearchService:
    """按"清单 → 挑 → 找 → 判"交出完整、可溯源、受预算约束的记忆上下文。"""

    def __init__(
        self,
        *,
        catalog: MemoryCatalogReader,
        snapshot_reader: MemorySnapshotReader,
        client: StructuredChatClient,
        recall_lifecycle: MemoryRecallLifecycle,
        conversation_context: ConversationSearchContextReader,
        summaries: ConversationSummaryReader,
        records: BehaviorRecordSource,
        zone: tzinfo,
        config: MemorySearchServiceConfig | None = None,
        cold_probe_expander: MemoryColdProbeExpander | None = None,
        summary_use_recorder: ConversationSummaryUseRecorder | None = None,
        summary_expander: ConversationSummaryFallbackExpander | None = None,
        workspace_store: ConversationWorkspaceStore | None = None,
        clock: Callable[[], datetime] | None = None,
        observer: Observer | None = None,
    ) -> None:
        resolved = config or MemorySearchServiceConfig()
        if conversation_context.config != resolved:
            raise ValueError("SearchService and Conversation context reader must share one search config")
        self.catalog = catalog
        self.snapshot_reader = snapshot_reader
        self.recall_lifecycle = recall_lifecycle
        self.conversation_context = conversation_context
        self.summaries = summaries
        self.records = records
        self.zone = zone
        self.config = resolved
        self.steps = SearchSteps(client, config=resolved)
        self.assembler = MemoryContextAssembler(zone=zone, config=resolved)
        self.relation_expander = RelationExpander(
            snapshot_reader=snapshot_reader, config=resolved, recall_lifecycle=recall_lifecycle
        )
        self.cold_probe_expander = cold_probe_expander
        self.summary_use_recorder = summary_use_recorder
        self.summary_expander = summary_expander
        self.workspace_store = workspace_store
        self.clock = clock or (lambda: datetime.now(UTC))
        self.observer = observer or NullObserver()
        self.request_normalizer = MemorySearchRequestNormalizer(resolved)

    def _exec_deps(self) -> SearchExecDeps:
        return SearchExecDeps(
            catalog=self.catalog,
            snapshot_reader=self.snapshot_reader,
            recall_lifecycle=self.recall_lifecycle,
            summaries=self.summaries,
            records=self.records,
            relation_expander=self.relation_expander,
            assembler=self.assembler,
            config=self.config,
            zone=self.zone,
            observer=self.observer,
            cold_probe_expander=self.cold_probe_expander,
            summary_use_recorder=self.summary_use_recorder,
            summary_expander=self.summary_expander,
            workspace_store=self.workspace_store,
        )

    async def search(
        self,
        query: str,
        *,
        conversation: ConversationAddress | None = None,
        limit: int | None = None,
        kinds: tuple[MemoryKind, ...] = (),
        scope_policy: ScopePolicy | None = None,
        fail_closed: bool = False,
    ) -> MemorySearchResult:
        policy = scope_policy or ScopePolicy.unscoped()
        request = self.request_normalizer.normalize(query, limit=limit, kinds=kinds)
        effective_kinds = kinds_for_policy(request.kinds, policy)
        kinds_exhausted = bool(request.kinds) and not effective_kinds
        started = time.monotonic()
        deadline = started + self.config.time_limit_seconds
        now = self._timestamp()
        found = SearchFindings(now)
        try:
            async with asyncio.timeout(max(0.0, deadline - self.config.accounting_reserve_seconds - time.monotonic())):
                await self._look(
                    request.query, effective_kinds, conversation, now, found, policy, fail_closed, kinds_exhausted
                )
        except TimeoutError:
            found.timed_out = True
            found.degrade(MemorySearchDegradationStage.TIME_LIMIT, "TimeoutError")
            found.notes.append("查资料到了时间上限，交出的是到那时已经找到的全部材料。")
        if fail_closed and found.read_degraded:
            selected: tuple[
                tuple[MemoryMatchedMemory, ...], tuple[BehaviorRecord, ...], tuple[ConversationSummaryMatch, ...]
            ] = ((), (), ())
        elif found.model_down:
            selected = (
                await self._profile_only(found, deadline)
                if _allow_profile(policy, effective_kinds, kinds_exhausted)
                else (),
                (),
                (),
            )
        else:
            selected = select_findings(found, found.used, request.limit, fail_closed=fail_closed)
        result = await hand_over_result(
            self._exec_deps(),
            request.query,
            request.kinds,
            selected,
            found,
            now=now,
            deadline=deadline,
            policy=policy,
            fail_closed=fail_closed,
        )
        self.observer.record(search_observation_event(result, started))
        return result

    async def _look(
        self,
        query: str,
        kinds: tuple[MemoryKind, ...],
        conversation: ConversationAddress | None,
        now: datetime,
        found: SearchFindings,
        policy: ScopePolicy,
        fail_closed: bool,
        kinds_exhausted: bool = False,
    ) -> None:
        deps = self._exec_deps()
        context = await self._conversation(conversation, policy, found.degrade)
        catalog = (
            MemoryCatalog((), ()) if kinds_exhausted else await self._catalog(kinds, now, found, policy, found.degrade)
        )
        background, listing = _background(now, self.zone), catalog.render()
        preload = await _preload_hot_direct(
            self, deps, catalog, now, found, policy, fail_closed, background, query, listing, context
        )
        if preload.eligible:
            if preload.skip_judge_empty:
                found.used = ()
                return
            stop_first = not preload.has_unfetched
        else:
            stop_first = False
            try:
                plan = await self.steps.pick(background=background, query=query, catalog=listing, context=context)
            except Exception as exc:
                found.degrade(MemorySearchDegradationStage.PICK, exc)
                found.model_down = True
                found.notes.append(_model_down_note(exc))
                return
            await gather_plan(
                deps,
                plan,
                catalog,
                kinds,
                found,
                policy=policy,
                fail_closed=fail_closed,
                kinds_exhausted=kinds_exhausted,
            )
        await _run_judge_loop(
            self,
            deps=deps,
            background=background,
            query=query,
            catalog=catalog,
            listing=listing,
            context=context,
            kinds=kinds,
            found=found,
            policy=policy,
            fail_closed=fail_closed,
            stop_first=stop_first,
            kinds_exhausted=kinds_exhausted,
        )

    async def _conversation(
        self,
        address: ConversationAddress | None,
        policy: ScopePolicy,
        degrade: Callable[[MemorySearchDegradationStage, BaseException | str], None],
    ) -> ConversationSearchContext | None:
        if address is None:
            return None
        try:
            if policy.is_scoped:
                return await asyncio.to_thread(self.conversation_context.read, address, scope_policy=policy)
            return await asyncio.to_thread(self.conversation_context.read, address)
        except Exception as exc:
            degrade(MemorySearchDegradationStage.CONVERSATION_CONTEXT, exc)
            return None

    async def _catalog(
        self,
        kinds: tuple[MemoryKind, ...],
        now: datetime,
        found: SearchFindings,
        policy: ScopePolicy,
        degrade: Callable[[MemorySearchDegradationStage, BaseException | str], None],
    ) -> MemoryCatalog:
        def recall_failed(error: BaseException) -> None:
            degrade(MemorySearchDegradationStage.RECALL_LIFECYCLE, error)

        try:
            if policy.is_scoped or not policy.include_profile:
                catalog = await asyncio.to_thread(
                    self.catalog.read,
                    kinds=kinds,
                    now=now,
                    on_recall_failure=recall_failed,
                    scope_policy=policy,
                    on_verification_failure=lambda err: degrade(MemorySearchDegradationStage.VERIFICATION, err),
                )
            else:
                catalog = await asyncio.to_thread(
                    self.catalog.read, kinds=kinds, now=now, on_recall_failure=recall_failed
                )
        except Exception as exc:
            degrade(MemorySearchDegradationStage.CATALOG, exc)
            found.notes.append("记忆卡片清单这次读不出来（概览损坏），只查了每一轮的记录和会话摘要。")
            return MemoryCatalog((), ())
        found.notes.extend(catalog.notes)
        return catalog

    def _materials(self, found: SearchFindings, *, max_chars: int | None = None) -> str:
        return render_judge_materials(
            cards=found.cards,
            records=found.records,
            full_records=found.full_records,
            summaries=found.summaries,
            notes=found.notes,
            zone=self.zone,
            max_chars=self.config.max_material_chars if max_chars is None else max_chars,
        )

    async def _profile_only(self, found: SearchFindings, deadline: float) -> tuple[MemoryMatchedMemory, ...]:
        remaining = deadline - time.monotonic() - self.config.accounting_reserve_seconds / 2
        try:
            snapshot = await asyncio.wait_for(asyncio.to_thread(self.snapshot_reader.read, _PROFILE_URI), remaining)
        except Exception:
            return ()
        if not snapshot.exists or snapshot.value is None:
            return ()
        document = snapshot.value
        found.card_targets[_PROFILE_URI] = MemoryRecallTarget(
            _PROFILE_URI, document.metadata.revision, document.metadata.created_at
        )
        return (MemoryMatchedMemory(document),)

    def _timestamp(self) -> datetime:
        timestamp = self.clock()
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("memory search clock must return a timezone-aware datetime")
        return timestamp.astimezone(UTC)


def _allow_profile(policy: ScopePolicy, kinds: tuple[MemoryKind, ...], kinds_exhausted: bool = False) -> bool:
    return policy.include_profile and not kinds_exhausted and (not kinds or MemoryKind.PROFILE in kinds)


async def _preload_hot_direct(
    service: SearchService,
    deps: SearchExecDeps,
    catalog: MemoryCatalog,
    now: datetime,
    found: SearchFindings,
    policy: ScopePolicy,
    fail_closed: bool,
    background: str,
    query: str,
    listing: str,
    context: ConversationSearchContext | None,
) -> HotDirectPreload:
    def _is_truncated() -> bool:
        return judge_materials_truncated(
            service.steps,
            background=background,
            query=query,
            catalog=listing,
            context=context,
            materials_with_status=lambda max_chars: render_judge_materials_with_status(
                cards=found.cards,
                records=found.records,
                full_records=found.full_records,
                summaries=found.summaries,
                notes=found.notes,
                zone=service.zone,
                max_chars=max_chars,
            ),
            last=True,
        )

    return await run_hot_direct_preload(
        catalog=catalog,
        policy=policy,
        config=service.config,
        now=now,
        zone=service.zone,
        read_cards=lambda cards: read_cards(deps, cards, found, policy=policy, fail_closed=fail_closed),
        summaries_reader=service.summaries,
        summary_expander=service.summary_expander,
        workspace_store=service.workspace_store,
        record_summary=lambda match: found.summary_id(match, prefer_new=False),
        degrade=found.degrade,
        is_read_degraded=lambda: found.read_degraded,
        materials_truncated=_is_truncated,
        has_any_materials=lambda: bool(found.cards or found.summaries or found.records),
    )


async def _run_judge_loop(
    service: SearchService,
    *,
    deps: SearchExecDeps,
    background: str,
    query: str,
    catalog: MemoryCatalog,
    listing: str,
    context: ConversationSearchContext | None,
    kinds: tuple[MemoryKind, ...],
    found: SearchFindings,
    policy: ScopePolicy,
    fail_closed: bool,
    stop_first: bool,
    kinds_exhausted: bool = False,
) -> None:
    found.rounds = 1
    while True:
        last = (stop_first and found.rounds == 1) or found.rounds >= service.config.max_rounds
        try:
            verdict = await service.steps.judge(
                background=background,
                query=query,
                catalog=listing,
                context=context,
                materials=lambda max_chars: service._materials(found, max_chars=max_chars),
                last=last,
            )
        except Exception as exc:
            _record_judge_failure(found, exc)
            return
        found.used, found.prior_used = verdict.use, None
        if verdict.enough or last or verdict.next is None or verdict.next.empty:
            return
        found.begin_next_round()
        await gather_plan(
            deps,
            verdict.next,
            catalog,
            kinds,
            found,
            policy=policy,
            fail_closed=fail_closed,
            kinds_exhausted=kinds_exhausted,
        )
        found.rounds += 1


def _background(now: datetime, zone: tzinfo) -> str:
    local = now.astimezone(zone)
    offset = local.strftime("%z")
    return (
        f"今天是 {local:%Y-%m-%d}，时间都是当地时间（UTC{offset[:3]}:{offset[3:]}）。资料有三处：\n"
        "1. 记忆卡片：从过去对话里整理出的长期结论（档案、偏好、人和项目、工具），下面给出清单，每张一行：路径 — 说明。\n"
        "2. 每一轮的记录：用户每和助手说一轮话就有一条，有时刻、名字、目标、概要、步骤；同类事情会反复出现很多次。"
        "可以按日期范围列出（只给时刻和名字），也可以按关键词搜（给整条内容；关键词是子串匹配、任一命中即算）。\n"
        "3. 会话摘要：每段对话一份，比每一轮的记录多一些前后经过和收尾时的状态；可以按日期范围和关键词找。"
    )


def _record_judge_failure(found: SearchFindings, error: BaseException) -> None:
    found.degrade(MemorySearchDegradationStage.JUDGE, error)
    failure = model_failure(error)
    if (found.cards or found.records or found.summaries) and (
        found.rounds > 1 or failure is None or failure.rule is ModelErrorRule.INPUT
    ):
        reason = f"未能完成：{BRIEFS[failure.cause_kind]}" if failure and failure.cause_kind else "出现异常，"
        found.notes.append(f"查资料的判断阶段{reason}交出的是已经找到的材料。")
        return
    found.model_down = True
    found.notes.append(_model_down_note(error))


def _model_down_note(error: BaseException) -> str:
    failure = model_failure(error)
    if failure is not None and failure.cause_kind is not None:
        return f"查资料用的模型这次没能用：{BRIEFS[failure.cause_kind]}所以只交出了档案。"
    return "查资料用的模型这次没给出能用的答复，所以只交出了档案。"


__all__ = ["ConversationSummaryFallbackExpander", "ConversationSummaryUseRecorder", "SearchService"]
