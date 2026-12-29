"""一支行为的词表部件：词表状态与选词器，分两步造（组合根在行为侧之前先造两支的词表状态，提醒出口要它们取类名；选词器在``runtime.behavior`` 装配那一支时造）。"""

from __future__ import annotations

from dataclasses import replace
from datetime import tzinfo
from pathlib import Path
from typing import TYPE_CHECKING

from habitus.behavior.kinds.calls import KindModelCaller
from habitus.behavior.kinds.ids import Lane
from habitus.behavior.kinds.pick.cross_session import CrossSessionThreads
from habitus.behavior.kinds.pick.picker import RecentRecords, TurnNotes, WordPicker
from habitus.behavior.kinds.store import BehaviorKindStore
from habitus.behavior.kinds.words import initial_words
from habitus.infrastructure.store.contracts.lock import LockStore
from habitus.model_client import ChatClient, StructuredChatClient

if TYPE_CHECKING:
    from habitus.runtime.behavior import BehaviorDomainConfigs


def vocabulary_store(lane: Lane, root: Path, domain: BehaviorDomainConfigs, lock_store: LockStore) -> BehaviorKindStore:
    """这一支的词表状态（``root`` 是这一支在树外的根 ``behavior/<lane>``）。构造不碰盘。"""

    return BehaviorKindStore(
        root, lane=lane, lock_store=lock_store, lock_ttl_seconds=domain.write.lock_ttl_seconds, config=domain.kinds
    )


def vocabulary_picker(
    chat: StructuredChatClient,
    lane: Lane,
    store: BehaviorKindStore,
    domain: BehaviorDomainConfigs,
    *,
    ports: tuple[RecentRecords, TurnNotes, CrossSessionThreads | None] | None = None,
    zone: tzinfo | None = None,
) -> WordPicker:
    """这一支的选词器：答复结构不合格时带着错误重问 ``pick_retries`` 次（另起一个结构化客户端，只换重问次数）；两支的选词器
    都拿这一支的词表状态（每一条现读、写新节点）；【最近的记录】的读口、写口与跨会话线程的存储只有会话一支给
    （``runtime.pick_records``）。"""

    kinds = domain.kinds
    picking = StructuredChatClient(
        chat.client, allow_json_repair=chat.allow_json_repair, validation_retries=kinds.pick_retries
    )
    records, notes, threads = ports if ports is not None else (None, None, None)
    return WordPicker(
        KindModelCaller(picking, config=kinds),
        initial_words(lane),
        state=store,
        records=records,
        notes=notes,
        threads=threads,
        verifier_caller=None if threads is None else KindModelCaller(_verifier_client(chat), config=kinds),
        zone=zone,
    )


def _verifier_client(chat: StructuredChatClient) -> StructuredChatClient:
    client = chat.client
    config = replace(client.config, route=replace(client.config.route, max_retries=0))
    isolated = ChatClient(config, client.provider, failures=client.failures)
    return StructuredChatClient(isolated, allow_json_repair=chat.allow_json_repair, validation_retries=0)


__all__ = ["vocabulary_picker", "vocabulary_store"]
