"""记忆提取阶段的工作区读隔离、跨仓碰撞防护与候选层作用域守卫（M2-V3）。"""

from __future__ import annotations

import re

from habitus.foundation.workspace import (
    GLOBAL_SCOPE,
    WORKSPACE_SCOPE_PREFIX,
    _is_unc,
    _is_windows_drive,
    format_workspace_scope,
    is_valid_card_scope,
    normalize_card_scope,
)
from habitus.memory.conversation import ConversationAddress, ConversationWorkspaceStore
from habitus.memory.document import MemoryDocument
from habitus.memory.editor.candidate import (
    MemoryCandidate,
    MemoryCandidateBatch,
    MemoryCandidateViolation,
    MemoryIdentityProposal,
    MemoryIdentityProposalType,
    MemoryRelationCandidate,
)
from habitus.memory.editor.extraction.context import MemoryExtractionContext
from habitus.memory.editor.extraction.turn import MemoryTurnContext
from habitus.memory.editor.page_id import EXISTING_PAGE_ID_MAX
from habitus.memory.model import MemoryKind
from habitus.memory.tree import MemoryTree
from habitus.memory.uri import MemoryURI
from habitus.pre.conversation import ConversationSegment

_PROJECT_CATEGORIES = frozenset({"project", "projects", "repo", "repository", "codebase", "项目", "仓库", "工程"})
_SECRET_TOKENS = (
    "_token",
    "_secret",
    "secret=",
    "secret_key",
    "token=",
    "/srv/",
    "password",
    "api_key",
    "api-key",
    "bearer ",
    "private_key",
    "ghp_",
    "sk-",
    ".env",
    "deploy-private",
    "-internal",
    "-private",
)
_COMMAND_FIELDS = ("invocation", "verification")
_REPO_LOCAL_CMD = re.compile(
    r"(?:^|[\s;&|`'\"])(?:make|just)\s+[a-z0-9_.:/-]+"
    r"|(?:\./|\bscripts/)[a-z0-9_./-]+"
    r"|\b(?:npm|pnpm|yarn|uv|poetry)\s+run\s+(?:scripts/|deploy|release|db:|migrate)",
    re.IGNORECASE,
)


def document_visible_for_workspace(document: MemoryDocument, active_workspace: str | None) -> bool:
    """单仓提取时只暴露 global 与本仓偏好/实体卡，隐藏他仓与未标注旧卡；无明确单仓时隐藏 workspace:* 卡；档案与工具卡照常直读。"""

    if document.kind in {MemoryKind.PROFILE, MemoryKind.TOOL}:
        return True
    scope = document.fields.get("scope")
    if active_workspace is None:
        return not (type(scope) is str and scope.startswith(WORKSPACE_SCOPE_PREFIX))
    if scope == GLOBAL_SCOPE:
        return True
    if type(scope) is str and scope.startswith(WORKSPACE_SCOPE_PREFIX):
        expected = format_workspace_scope(active_workspace)
        return (
            is_valid_card_scope(scope)
            and is_valid_card_scope(expected)
            and (normalize_card_scope(scope) == normalize_card_scope(expected))
        )
    return False


def uri_visible_for_workspace(tree: MemoryTree, uri: MemoryURI, active_workspace: str | None) -> bool:
    """按 L2 实读文档判定给定 URI 在当前提取工作区下是否可见。"""

    address = uri.to_address()
    if address.kind in {MemoryKind.PROFILE, MemoryKind.TOOL}:
        return True
    if not tree.exists(address):
        return False
    return document_visible_for_workspace(tree.read(address), active_workspace)


def resolve_extraction_workspace(
    workspace_store: ConversationWorkspaceStore | None,
    address: ConversationAddress | None,
    segment: ConversationSegment,
    turn_context: MemoryTurnContext | None,
) -> str | None:
    """按整轮物理序号区间识别唯一归属工作区；缺账本、缺地址、跨仓或泛目录均返回 None。"""

    if workspace_store is None or address is None or not segment.messages:
        return None
    start_seq = segment.start_sequence
    if turn_context is not None:
        for prompt in turn_context.opening_prompts:
            start_seq = min(start_seq, prompt.sequence)
    return workspace_store.resolve_range_workspace(address, start_seq, segment.end_sequence)


def scope_candidate_violations(
    candidates: MemoryCandidateBatch,
    context: MemoryExtractionContext,
    *,
    active_workspace: str | None,
    known_workspaces: frozenset[str],
) -> tuple[MemoryCandidateViolation, ...]:
    """在候选层拦截越权写入、提权、跨仓 MERGE、兄弟仓实体抢注与共享工具污染。"""

    violations: list[MemoryCandidateViolation] = []
    old_scopes = _old_node_scopes(context)
    candidate_scopes = _candidate_effective_scopes(candidates, old_scopes)
    for candidate in candidates.iter_candidates():
        reason = _candidate_violation_reason(
            candidate,
            old_scopes=old_scopes,
            active_workspace=active_workspace,
            known_workspaces=known_workspaces,
        )
        if reason is not None:
            violations.append(MemoryCandidateViolation(candidate, reason))
    for proposal in candidates.identity_proposals:
        reason = _proposal_violation_reason(proposal, old_scopes, candidate_scopes, active_workspace)
        if reason is not None:
            violations.append(MemoryCandidateViolation(proposal, reason))
    for relation in candidates.relations:
        reason = _relation_violation_reason(relation, old_scopes, candidate_scopes, active_workspace)
        if reason is not None:
            violations.append(MemoryCandidateViolation(relation, reason))
    return tuple(violations)


def _old_node_scopes(context: MemoryExtractionContext) -> dict[int, str | None]:
    result: dict[int, str | None] = {}
    snapshots = {snap.identity: snap for snap in context.snapshots.snapshots if snap.exists and snap.value is not None}
    for page_id, uri in context.page_ids.existing_items():
        snap = snapshots.get(uri)
        if snap is None or snap.value is None:
            continue
        raw_scope = snap.value.fields.get("scope")
        result[page_id] = normalize_card_scope(raw_scope) if type(raw_scope) is str else None
    return result


def _candidate_effective_scopes(
    candidates: MemoryCandidateBatch, old_scopes: dict[int, str | None]
) -> dict[int, str | None]:
    scopes = dict(old_scopes)
    for candidate in candidates.iter_candidates():
        raw_scope = candidate.fields.get("scope")
        if type(raw_scope) is str:
            scopes[candidate.page_id] = normalize_card_scope(raw_scope)
        elif candidate.page_id not in scopes:
            scopes[candidate.page_id] = None
    return scopes


def _candidate_violation_reason(
    candidate: MemoryCandidate,
    *,
    old_scopes: dict[int, str | None],
    active_workspace: str | None,
    known_workspaces: frozenset[str],
) -> str | None:
    expected_tag = None if active_workspace is None else format_workspace_scope(active_workspace)
    new_scope = candidate.fields.get("scope")
    new_scope_str = new_scope if type(new_scope) is str else None
    new_scope_norm = None if new_scope_str is None else normalize_card_scope(new_scope_str)

    if candidate.page_id <= EXISTING_PAGE_ID_MAX:
        old_scope = old_scopes.get(candidate.page_id)
        if old_scope is not None and old_scope.startswith(WORKSPACE_SCOPE_PREFIX):
            if expected_tag is None or old_scope != expected_tag:
                return f"cannot modify foreign workspace card ({old_scope})"
            if new_scope_str == GLOBAL_SCOPE:
                return f"cannot widen workspace card ({old_scope}) to global"
            if new_scope_norm is not None and new_scope_norm != old_scope:
                return f"cannot retag workspace card from {old_scope} to {new_scope_str}"
        elif old_scope == GLOBAL_SCOPE:
            if new_scope_str is not None and new_scope_str != GLOBAL_SCOPE:
                return f"cannot privatize global card to {new_scope_str}"
        elif candidate.kind in {MemoryKind.PREFERENCE, MemoryKind.ENTITY} and new_scope_str is not None:
            return f"cannot retag legacy unscoped card to {new_scope_str} without explicit migration"

    if candidate.kind is MemoryKind.TOOL and _pollutes_shared_tool(candidate, active_workspace, known_workspaces):
        return "cannot write repository-private paths, commands or secrets into shared tools/"

    if active_workspace is None:
        if new_scope_str is not None and new_scope_str.startswith(WORKSPACE_SCOPE_PREFIX):
            return "cannot assign a workspace scope without a confirmed single active workspace"
        return None

    if new_scope_str is not None and new_scope_str.startswith(WORKSPACE_SCOPE_PREFIX):
        comparable = new_scope_norm if candidate.page_id <= EXISTING_PAGE_ID_MAX else new_scope_str
        if comparable != expected_tag:
            return f"cannot assign foreign workspace scope {new_scope_str} from active workspace {active_workspace}"

    if (
        candidate.page_id > EXISTING_PAGE_ID_MAX
        and candidate.kind in {MemoryKind.PREFERENCE, MemoryKind.ENTITY}
        and new_scope_str is None
    ):
        return f"new {candidate.kind.value} card in active workspace must set scope to 'global' or '{expected_tag}'"

    if candidate.kind is MemoryKind.ENTITY and _steals_sibling_repo_entity(
        candidate, active_workspace, known_workspaces
    ):
        return "cannot create or overwrite a sibling repository project entity from another workspace"
    return None


def _proposal_violation_reason(
    proposal: MemoryIdentityProposal,
    old_scopes: dict[int, str | None],
    candidate_scopes: dict[int, str | None],
    active_workspace: str | None,
) -> str | None:
    expected_tag = None if active_workspace is None else format_workspace_scope(active_workspace)
    src_scope = old_scopes.get(proposal.source_page_id)
    if src_scope is not None and src_scope.startswith(WORKSPACE_SCOPE_PREFIX):
        if expected_tag is None or src_scope != expected_tag:
            return f"cannot propose identity action on foreign workspace card ({src_scope})"
    if proposal.proposal_type is MemoryIdentityProposalType.SAME_MEMORY and proposal.target_page_id is not None:
        tgt_scope = candidate_scopes.get(proposal.target_page_id)
        if tgt_scope is not None and tgt_scope.startswith(WORKSPACE_SCOPE_PREFIX):
            if expected_tag is None or tgt_scope != expected_tag:
                return f"cannot merge into foreign workspace card ({tgt_scope})"
        if src_scope != tgt_scope:
            return f"cannot merge cards across different scopes ({src_scope!r} vs {tgt_scope!r})"
    return None


def _relation_violation_reason(
    relation: MemoryRelationCandidate,
    old_scopes: dict[int, str | None],
    candidate_scopes: dict[int, str | None],
    active_workspace: str | None,
) -> str | None:
    expected_tag = None if active_workspace is None else format_workspace_scope(active_workspace)
    left = candidate_scopes.get(relation.from_page_id, old_scopes.get(relation.from_page_id))
    right = candidate_scopes.get(relation.to_page_id, old_scopes.get(relation.to_page_id))
    for endpoint in (left, right):
        if endpoint is not None and endpoint.startswith(WORKSPACE_SCOPE_PREFIX):
            if expected_tag is None or endpoint != expected_tag:
                return f"cannot link foreign workspace card ({endpoint})"
    left_is_ws = left is not None and left.startswith(WORKSPACE_SCOPE_PREFIX)
    right_is_ws = right is not None and right.startswith(WORKSPACE_SCOPE_PREFIX)
    if left_is_ws != right_is_ws:
        return f"cannot link workspace-scoped card with global/shared card ({left!r} vs {right!r})"
    if left_is_ws and right_is_ws and left != right:
        return f"cannot link cards across distinct workspaces ({left} vs {right})"
    return None


def _norm_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "-", text.casefold()).strip("-")


def _workspace_basename(workspace: str) -> str:
    if _is_windows_drive(workspace) or _is_unc(workspace):
        return workspace.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return workspace.rstrip("/").rsplit("/", 1)[-1]


def _steals_sibling_repo_entity(
    candidate: MemoryCandidate, active_workspace: str, known_workspaces: frozenset[str]
) -> bool:
    name_raw = candidate.fields.get("name")
    cat_raw = candidate.fields.get("category")
    if type(name_raw) is not str:
        return False
    name_slug = _norm_slug(name_raw)
    if not name_slug:
        return False
    active_slug = _norm_slug(_workspace_basename(active_workspace))
    if name_slug == active_slug:
        return False
    is_project_cat = type(cat_raw) is str and cat_raw.strip().casefold() in _PROJECT_CATEGORIES
    padded_name = f"-{name_slug}-"
    for ws in known_workspaces:
        other_slug = _norm_slug(_workspace_basename(ws))
        if not other_slug or other_slug == active_slug:
            continue
        if name_slug == other_slug:
            return True
        if is_project_cat and len(other_slug) >= 4 and other_slug not in active_slug:
            if f"-{other_slug}-" in padded_name:
                return True
    return False


def _pollutes_shared_tool(
    candidate: MemoryCandidate, active_workspace: str | None, known_workspaces: frozenset[str]
) -> bool:
    joined = "\n".join(str(value) for value in candidate.fields.values() if type(value) is str).casefold()
    if any(token in joined for token in _SECRET_TOKENS):
        return True
    cmd_text = "\n".join(str(candidate.fields[k]) for k in _COMMAND_FIELDS if type(candidate.fields.get(k)) is str)
    if cmd_text and _REPO_LOCAL_CMD.search(cmd_text):
        return True
    joined_norm = joined.replace("\\", "/")
    workspaces = known_workspaces if active_workspace is None else (*known_workspaces, active_workspace)
    for ws in workspaces:
        is_win = _is_windows_drive(ws) or _is_unc(ws)
        haystack = joined_norm if is_win else joined
        lowered = (ws.replace("\\", "/") if is_win else ws).casefold()
        if lowered in haystack:
            return True
        base = _workspace_basename(ws).casefold()
        if len(base) >= 2 and (f"/{base}" in haystack or f"{base}/" in haystack):
            return True
    return False


__all__ = [
    "document_visible_for_workspace",
    "resolve_extraction_workspace",
    "scope_candidate_violations",
    "uri_visible_for_workspace",
]
