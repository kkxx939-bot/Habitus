"""阶段 2（D2-v2）：两段解耦跨会话活跃任务线程（``off | shadow | active``，默认 ``shadow``；裁定 132 修订 ④）。

覆盖 5 大类核心契约与 Codex-41 三条重点验收链：
1. 配置默认值（``shadow`` / ``120``）、合法值与 YAML 裸 ``off`` 拒绝；
2. 5/6 宿主服务端 ``cwd`` 提取、``canonicalize_workspace``（含 git 根/worktree/``$HOME/.git`` 防护）及
   **验收链 1**：跨天增量继承遇显式泛目录 ``null`` 立即阻断继承、且 ``Runtime.append_protocol_conversation``
   通过 ``on_start`` 同步落盘（拒收不落盘）；
3. ``shadow`` 模式完整隔离（不改 ``kind_token`` / ``continued_token`` / 树，在 ``recorder.record()`` 之后执行，
   Stage 2 失败或熔断绝不影响判断落盘也不污染生产 ``ChatClient.breaker``）与 ``"off"`` 模式完全跳过；
4. ``active`` 模式端到端链路（命中跳过 ``_settle()`` 不刷 ``last_picked`` 不误建新节点、触发 ``turn_recorded``
   ``continued_token``、**验收链 3**：创始轮早于全局最近 8 条 + ``completed_at == turn2.at`` 同秒可见与合法续接、
   非首轮换任务立新锚、异词 Gate C 零调用与 ``same_ws_other_word_count``、跨日/超窗/泛目录/在途/已删词归并）；
5. 崩溃/重试/并发/重启一致性（**验收链 2**：首轮 ``active`` 挂载后 ``recorder.record()`` 失败丢弃暂存且后续轮无
   幽灵绑定；判断落盘后中断再 ``resume()`` 幂等提交；``active`` 消费者同会话串行且 ``SKIP_NO_TURNS`` 不破序；
   重启恢复线程与绑定、重放不重复加 ``turn_count``、晚到旧轮不倒拨 ``last_completed_at``、未落盘创始轮不进 Gate C）。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

from habitus.behavior.fusion.lanes.session import (
    SessionMessage,
    SessionMessageRole,
    SessionTurn,
    TurnDisposition,
    split_turns,
)
from habitus.behavior.kinds.config import BehaviorKindConfig
from habitus.behavior.kinds.ids import ClassId
from habitus.behavior.kinds.pick.cross_session import ThreadMutation, thread_id_for
from habitus.behavior.model import BehaviorKind
from habitus.config import BehaviorConfig, ConfigError, HabitusConfig
from habitus.conversation.source import (
    ConversationConsumerOutcomeState,
    ConversationSourceConsumer,
    ConversationSourceEnvelope,
    conversation_source_request_digest,
)
from habitus.memory.conversation import ConversationAddress, ConversationJournalError
from habitus.model_client import ModelServiceError
from habitus.pre.conversation import ConversationAdapterContext, ConversationAdapterRegistry
from habitus.pre.conversation.workspaces import extract_batch_workspaces
from habitus.runtime.behavior import behavior_domain_configs
from habitus.runtime.d2_threads import AUDIT_DIRECTORY, STAGED_DIRECTORY, THREAD_DIRECTORY, D2ThreadStore
from habitus.runtime.pick_workspaces import (
    WORKSPACE_REVOKE_SCHEMA,
    WorkspaceLog,
    _walk_real_case,
    canonicalize_workspace,
    staging_key,
)
from tests.unit.word_pick.site import (
    CST,
    Continue,
    Raw,
    Router,
    Site,
    Verify,
    Word,
    at,
    config,
    example_mapping,
    record_lines,
    runtime_of,
    section,
)

D12, D13, D14 = date(2026, 4, 12), date(2026, 4, 13), date(2026, 4, 14)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _turn(
    site: Site,
    conversation: str,
    moment: datetime,
    said: str,
    *,
    workspace: str | None = None,
    duration_minutes: float = 1.0,
    reply: str = "好的，已经办好了。",
) -> SessionTurn:
    start = site._sequences.get(conversation, 0)
    messages = (
        SessionMessage(start, moment, SessionMessageRole.PROMPT, said),
        SessionMessage(start + 1, moment + timedelta(minutes=duration_minutes), SessionMessageRole.COMPLETION, reply),
    )
    site._sequences[conversation] = start + 2
    (built,) = split_turns(conversation, messages)
    return replace(built, workspace=workspace)


def _record(
    site: Site,
    conversation: str,
    moment: datetime,
    said: str,
    pick: object,
    *,
    workspace: str | None = None,
    duration_minutes: float = 1.0,
    verify: object | None = None,
    reduce: bool = False,
) -> tuple[SessionTurn, Any]:
    site.router.picks.append(pick)
    if verify is not None:
        site.router.verifies.append(verify)
    turn = _turn(site, conversation, moment, said, workspace=workspace, duration_minutes=duration_minutes)
    (outcome,) = site.consume(turn)
    if reduce:
        site.reduce()
    return turn, outcome


def _audit_rows(site: Site, day: date) -> list[dict[str, Any]]:
    path = site.session.observations.root / AUDIT_DIRECTORY / f"{day.isoformat()}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _thread_rows(site: Site, day: date) -> list[dict[str, Any]]:
    path = site.session.observations.root / THREAD_DIRECTORY / f"{day.isoformat()}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _staged_files(site: Site) -> list[Path]:
    directory = site.session.observations.root / THREAD_DIRECTORY / STAGED_DIRECTORY
    return sorted(directory.glob("*.json")) if directory.exists() else []


def _mine_section(pick_text: str) -> list[str]:
    block = section(pick_text, "【最近的记录】")
    assert block[0] == "这场对话里的："
    other_idx = block.index("别的对话里的：")
    return block[1:other_idx]


def _occurrences(site: Site, day: date) -> list[dict[str, Any]]:
    return [
        dict(site.session.tree.read(address).fields)
        for address in site.session.tree.list_day_addresses(BehaviorKind.OCCURRENCE, day)
    ]


# ── 1. 配置与 YAML 校验 ────────────────────────────────────────────────────────


def test_1_config_defaults_valid_values_and_yaml_bare_off_rejected(tmp_path: Path) -> None:
    defaults = BehaviorKindConfig()
    assert defaults.cross_session_mode == "shadow"
    assert defaults.cross_session_window_minutes == 120

    for mode in ("off", "shadow", "active"):
        assert BehaviorKindConfig(cross_session_mode=mode).cross_session_mode == mode
    assert BehaviorKindConfig(cross_session_window_minutes=5).cross_session_window_minutes == 5
    assert BehaviorKindConfig(cross_session_window_minutes=720).cross_session_window_minutes == 720

    for bad_mode in ("enabled", "", "OFF", False):
        with pytest.raises(ValueError, match="cross_session_mode"):
            BehaviorKindConfig(cross_session_mode=bad_mode)  # type: ignore[arg-type]
    for bad_window in (4, 721, 0):
        with pytest.raises(ValueError, match="cross_session_window_minutes"):
            BehaviorKindConfig(cross_session_window_minutes=bad_window)

    # BehaviorConfig 直接构造时布尔 False 也被 require_override_types 拒绝
    with pytest.raises(ValueError, match="kinds_cross_session_mode must be text"):
        BehaviorConfig(primary_subject="家庭成员A", kinds_cross_session_mode=False)  # type: ignore[arg-type]

    # 真实 YAML：裸写 off 被 YAML 1.1 SafeLoader 读成布尔 False，必须在加载边界报类型错；加引号 "off" 合法
    base = example_mapping(tmp_path)
    base["behavior"] = {"primary_subject": "家庭成员A"}
    bare_yaml = tmp_path / "bare_off.yaml"
    bare_text = yaml.safe_dump(base, allow_unicode=True)
    bare_text = bare_text.replace(
        "primary_subject: 家庭成员A\n",
        "primary_subject: 家庭成员A\n  kinds_cross_session_mode: off\n",
    )
    bare_yaml.write_text(bare_text, encoding="utf-8")
    with pytest.raises(ConfigError, match="kinds_cross_session_mode must be text"):
        HabitusConfig.from_file(bare_yaml)

    quoted_yaml = tmp_path / "quoted_off.yaml"
    quoted_yaml.write_text(
        bare_text.replace("kinds_cross_session_mode: off", 'kinds_cross_session_mode: "off"'),
        encoding="utf-8",
    )
    loaded = HabitusConfig.from_file(quoted_yaml)
    assert loaded.behavior.kinds_cross_session_mode == "off"
    assert behavior_domain_configs(loaded.behavior).kinds.cross_session_mode == "off"

    # 非法字符串模式在组合根领域校验报配置键
    bad_cfg = config(tmp_path / "bad", behavior={"kinds_cross_session_mode": "bogus"})
    with pytest.raises(ConfigError, match="config.behavior.kinds_cross_session_mode"):
        behavior_domain_configs(bad_cfg.behavior)


# ── 2. 5/6 宿主 cwd 提取 + 规范路径/仓库根 + 泛目录门 + 验收链 1 ────────────────


def test_2a_extract_batch_workspaces_for_all_six_hosts() -> None:
    registry = ConversationAdapterRegistry.with_builtins()
    now = at(D13, 9)

    def adapt(protocol: str, payload: object, *, conv: str = "conv-host", start_sequence: int = 0) -> Any:
        ctx = ConversationAdapterContext(conversation_id=conv, start_sequence=start_sequence, occurred_at=now)
        return registry.adapt(protocol, payload, ctx).batch

    # 1) codex_rollout: session_meta + 无 cwd 的 turn_context（不冲掉已有 cwd）+ 切换 cwd + 忽略宿主上下文
    codex_payload = {
        "records": [
            {"type": "session_meta", "payload": {"cwd": "/work/repo-a"}},
            {"type": "turn_context", "payload": {"model": "gpt-5"}},
            {
                "type": "response_item",
                "timestamp": "2026-04-13T01:00:00Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": "<environment_context>ignore</environment_context>",
                },
            },
            {"type": "event_msg", "timestamp": "2026-04-13T01:00:01Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-04-13T01:00:02Z",
                "payload": {"type": "message", "role": "user", "content": "修一下构建脚本"},
            },
            {
                "type": "response_item",
                "timestamp": "2026-04-13T01:01:00Z",
                "payload": {"type": "message", "role": "assistant", "content": "已修复。"},
            },
            {"type": "turn_context", "payload": {"cwd": "/work/repo-b"}},
            {"type": "event_msg", "timestamp": "2026-04-13T01:02:00Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-04-13T01:02:01Z",
                "payload": {"type": "message", "role": "user", "content": "切到另一个仓库看日志"},
            },
            {
                "type": "response_item",
                "timestamp": "2026-04-13T01:03:00Z",
                "payload": {"type": "message", "role": "assistant", "content": "看完了。"},
            },
        ]
    }
    codex_batch = adapt("codex_rollout", codex_payload, start_sequence=10)
    codex_ws = extract_batch_workspaces("codex_rollout", codex_payload, codex_batch)
    assert codex_ws.session_cwd == "/work/repo-a"
    assert codex_ws.session_explicit is True
    assert codex_ws.prompt_cwds == ((10, "/work/repo-a", True), (12, "/work/repo-b", True))

    # 2) claude_code: record.cwd + 过滤 sidechain/isMeta
    claude_payload = {
        "records": [
            {
                "type": "user",
                "isSidechain": True,
                "cwd": "/work/wrong",
                "message": {"role": "user", "content": "子代理消息"},
                "origin": {"kind": "human"},
            },
            {
                "type": "user",
                "cwd": "/work/claude-a",
                "timestamp": "2026-04-13T01:00:00Z",
                "message": {"role": "user", "content": "检查测试失败"},
                "origin": {"kind": "human"},
            },
            {
                "type": "assistant",
                "cwd": "/work/claude-a",
                "timestamp": "2026-04-13T01:01:00Z",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "查到了。"}]},
            },
            {
                "type": "user",
                "cwd": "/work/claude-b",
                "timestamp": "2026-04-13T01:02:00Z",
                "message": {"role": "user", "content": "跑另一个仓库的 lint"},
                "origin": {"kind": "human"},
            },
            {
                "type": "assistant",
                "cwd": "/work/claude-b",
                "timestamp": "2026-04-13T01:03:00Z",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "通过了。"}]},
            },
        ]
    }
    claude_batch = adapt("claude_code", claude_payload, start_sequence=4)
    claude_ws = extract_batch_workspaces("claude_code", claude_payload, claude_batch)
    assert claude_ws.prompt_cwds == ((4, "/work/claude-a", True), (6, "/work/claude-b", True))

    # 2b) claude_code 回归：含纯空白 text 块的用户记录不产生 PROMPT，绝不导致多仓逐句工作区错位
    claude_blank_payload = {
        "records": [
            {
                "type": "user",
                "cwd": "/work/claude-a",
                "timestamp": "2026-04-13T01:00:00Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "   \n\t  "}]},
                "origin": {"kind": "human"},
            },
            {
                "type": "user",
                "cwd": "/work/claude-a",
                "timestamp": "2026-04-13T01:00:10Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "第一句真实提问"}]},
                "origin": {"kind": "human"},
            },
            {
                "type": "assistant",
                "cwd": "/work/claude-a",
                "timestamp": "2026-04-13T01:01:00Z",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "收到。"}]},
            },
            {
                "type": "user",
                "cwd": "/work/claude-b",
                "timestamp": "2026-04-13T01:02:00Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "切到 B 仓干活"}]},
                "origin": {"kind": "human"},
            },
        ]
    }
    claude_blank_batch = adapt("claude_code", claude_blank_payload, start_sequence=10)
    claude_blank_ws = extract_batch_workspaces("claude_code", claude_blank_payload, claude_blank_batch)
    assert claude_blank_ws.prompt_cwds == ((10, "/work/claude-a", True), (12, "/work/claude-b", True))

    # 2c) claude_code 回归（Codex P0-1）：type 带空白（" text "）时与适配器 _clean_text 口径严格一致，绝不把 A 仓消息错归 B 仓
    claude_padded_type_payload = {
        "records": [
            {
                "type": "user",
                "cwd": "/work/claude-a",
                "timestamp": "2026-04-13T02:00:00Z",
                "message": {"role": "user", "content": [{"type": " text ", "text": "A 仓原话"}]},
                "origin": {"kind": "human"},
            },
            {
                "type": "user",
                "cwd": "/work/claude-b",
                "timestamp": "2026-04-13T02:00:10Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "B 仓原话"}]},
                "origin": {"kind": "human"},
            },
        ]
    }
    claude_padded_batch = adapt("claude_code", claude_padded_type_payload, start_sequence=10)
    claude_padded_ws = extract_batch_workspaces("claude_code", claude_padded_type_payload, claude_padded_batch)
    assert claude_padded_ws.prompt_cwds == ((10, "/work/claude-a", True), (11, "/work/claude-b", True))

    # 3) opencode: 优先 info.path.root，缺省回退紧邻助手消息的 info.path.cwd
    oc_payload = {
        "records": [
            {
                "info": {"role": "user", "path": {"root": "/work/oc-root", "cwd": "/work/oc-root/sub"}},
                "parts": [{"type": "text", "text": "修一下配置"}],
            },
            {
                "info": {"role": "assistant", "path": {"cwd": "/work/oc-root/sub"}},
                "parts": [{"type": "text", "text": "改好了。"}],
            },
            {
                "info": {"role": "user"},
                "parts": [{"type": "text", "text": "再跑一次测试"}],
            },
            {
                "info": {"role": "assistant", "path": {"cwd": "/work/oc-second"}},
                "parts": [{"type": "text", "text": "全绿。"}],
            },
        ]
    }
    oc_batch = adapt("opencode", oc_payload)
    oc_ws = extract_batch_workspaces("opencode", oc_payload, oc_batch)
    assert oc_ws.prompt_cwds == ((0, "/work/oc-root", True), (2, "/work/oc-second", True))

    # 4) zcode: 剔除 hook additional context 后对齐
    zcode_payload = {
        "records": [
            {
                "info": {"role": "user", "path": {"root": "/work/z-repo"}},
                "parts": [
                    {"type": "text", "text": "UserPromptSubmit hook additional context: ignore me"},
                    {"type": "text", "text": "帮我补单测"},
                ],
            },
            {
                "info": {"role": "assistant", "path": {"root": "/work/z-repo"}},
                "parts": [{"type": "text", "text": "补好了。"}],
            },
        ]
    }
    zcode_batch = adapt("zcode", zcode_payload)
    zcode_ws = extract_batch_workspaces("zcode", zcode_payload, zcode_batch)
    assert zcode_ws.prompt_cwds == ((0, "/work/z-repo", True),)

    # 5) pi: 首批带 type == "session" cwd，后续批无头返回空（由 WorkspaceLog 跨批继承）
    pi_first = {
        "records": [
            {"type": "session", "id": "s-pi", "cwd": "/work/pi-repo"},
            {
                "type": "message",
                "timestamp": "2026-04-13T01:00:00Z",
                "message": {"role": "user", "content": "看下报错"},
            },
            {
                "type": "message",
                "timestamp": "2026-04-13T01:01:00Z",
                "message": {"role": "assistant", "content": "好了"},
            },
        ]
    }
    pi_first_batch = adapt("pi", pi_first)
    pi_ws1 = extract_batch_workspaces("pi", pi_first, pi_first_batch)
    assert pi_ws1.session_cwd == "/work/pi-repo" and pi_ws1.session_explicit is True
    assert pi_ws1.prompt_cwds == ((0, "/work/pi-repo", True),)

    pi_second = {
        "records": [
            {"type": "message", "timestamp": "2026-04-13T01:05:00Z", "message": {"role": "user", "content": "继续改"}},
            {"type": "message", "timestamp": "2026-04-13T01:06:00Z", "message": {"role": "assistant", "content": "行"}},
        ]
    }
    pi_second_batch = adapt("pi", pi_second, start_sequence=2)
    assert extract_batch_workspaces("pi", pi_second, pi_second_batch).empty is True

    # 6) dsh: 默认无 cwd 关 Gate B；若带 session 头则提取
    dsh_no_cwd = {
        "records": [
            {"type": "user/message", "time": 1776042000000, "data": {"source": {"kind": "user"}, "content": "你好"}},
            {
                "type": "assistant/message",
                "time": 1776042060000,
                "data": {"message": {"content": [{"type": "text", "text": "你好"}]}},
            },
        ]
    }
    dsh_batch = adapt("dsh", dsh_no_cwd)
    assert extract_batch_workspaces("dsh", dsh_no_cwd, dsh_batch).empty is True


def test_2b_canonicalize_workspace_generics_git_root_worktree_and_home_git(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()

    # 拒绝非法、相对路径、泛名与系统/家目录泛路径
    for rejected in (
        None,
        "",
        "   ",
        "unknown",
        "tmp",
        "home",
        "relative/path",
        "./local",
        "C:relative",
        "/work/bad\nline",
        "/work/bad\x00null",
        "/",
        "/tmp",
        "/private/tmp",
        "/var/tmp",
        str(home),
        str(home.parent),
        str(home / "Desktop"),
        str(home / "Downloads"),
        str(home / "Documents"),
        str(home / "tmp"),
        str(home / "TEMP"),
    ):
        assert canonicalize_workspace(rejected, home=home) is None, f"expected None for {rejected!r}"

    # git 仓库子目录 / 软链 / 未建子目录均归并到仓库根
    repo = home / "projects" / "app"
    (repo / ".git").mkdir(parents=True)
    sub = repo / "src" / "api"
    sub.mkdir(parents=True)
    from tests.platform_helpers import make_directory_alias

    link = tmp_path / "app-link"
    make_directory_alias(link, sub)
    expected_repo = repo.resolve().as_posix()
    assert canonicalize_workspace(str(sub), home=home) == expected_repo
    assert canonicalize_workspace(str(link), home=home) == expected_repo
    assert canonicalize_workspace(str(repo / "missing" / "deep"), home=home) == expected_repo

    # git worktree（.git 是文件）保留各自 worktree 根，不合并到主仓
    worktree = home / "projects" / "app-wt"
    (worktree / "pkg").mkdir(parents=True)
    (worktree / ".git").write_text(f"gitdir: {repo / '.git' / 'worktrees' / 'app-wt'}\n", encoding="utf-8")
    expected_wt = worktree.resolve().as_posix()
    assert canonicalize_workspace(str(worktree / "pkg"), home=home) == expected_wt
    assert expected_wt != expected_repo

    # $HOME/.git 存在时绝不把普通项目目录误归并成家目录（也不因停在家目录而返回 None）
    (home / ".git").mkdir()
    plain = home / "notes" / "sub"
    plain.mkdir(parents=True)
    assert canonicalize_workspace(str(plain), home=home) == plain.resolve().as_posix()


def test_2c_codex41_chain1_cross_day_inheritance_explicit_generic_blocks_and_runtime_on_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex-41 验收链 1：跨天增量继承 + 显式切入泛目录 null 阻断继承 + Runtime on_start 同步落盘（拒收不落盘）。"""

    home = tmp_path / "home"
    repo = home / "work" / "habitus"
    (repo / ".git").mkdir(parents=True)
    expected_repo = repo.resolve().as_posix()

    # 1) WorkspaceLog 跨天继承与显式泛目录阻断
    log = WorkspaceLog(tmp_path / "session", zone=CST, recent_days=2, home=home)
    registry = ConversationAdapterRegistry.with_builtins()

    def make_env(source_id: str, conv: str, proto: str, payload: object, seq: int, moment: datetime) -> Any:
        batch = registry.adapt(proto, payload, ConversationAdapterContext(conv, seq, moment)).batch
        started = moment.astimezone(CST).date()
        env = ConversationSourceEnvelope.create(
            conversation_id=conv,
            started_on=started,
            protocol=proto,
            batch=batch,
            after_turn=True,
            omit_tool_call_ids=frozenset(),
            delivery_id=_sha(source_id),
            request_digest=conversation_source_request_digest(
                conversation_id=conv,
                started_on=started,
                protocol=proto,
                batch=batch,
                after_turn=True,
                omit_tool_call_ids=frozenset(),
            ),
            recorded_at=moment,
        )
        return env, extract_batch_workspaces(proto, payload, batch)

    # Day 1 23:50: Pi 首批带 cwd=repo
    p1 = {
        "records": [
            {"type": "session", "id": "pi-1", "cwd": str(repo)},
            {
                "type": "message",
                "timestamp": "2026-04-12T15:50:00Z",
                "message": {"role": "user", "content": "开始干活"},
            },
            {"type": "message", "timestamp": "2026-04-12T15:51:00Z", "message": {"role": "assistant", "content": "好"}},
        ]
    }
    env1, ws1 = make_env("src-1", "Pi-Long", "pi", p1, 0, at(D12, 23, 50))
    log.stage(staging_key(env1.conversation_id, env1.batch), ws1)
    log.commit_on_start(env1)

    # Day 2 00:10（跨午夜！）: Pi 续批无 cwd → 继承 Day 1 的 repo
    assert log.resolve_for_turn("pi-long", start_sequence=2, at=at(D13, 0, 10)) == expected_repo

    # Day 2 00:20: 同会话显式切入泛目录 /tmp → explicit=True, workspace=None 阻断后续继承！
    p3 = {
        "records": [
            {"type": "turn_context", "payload": {"cwd": "/tmp"}},
            {"type": "event_msg", "timestamp": "2026-04-12T16:20:00Z", "payload": {"type": "task_started"}},
            {
                "type": "response_item",
                "timestamp": "2026-04-12T16:20:01Z",
                "payload": {"type": "message", "role": "user", "content": "在临时目录测点东西"},
            },
            {
                "type": "response_item",
                "timestamp": "2026-04-12T16:21:00Z",
                "payload": {"type": "message", "role": "assistant", "content": "测完了。"},
            },
        ]
    }
    env3, ws3 = make_env("src-3", "Pi-Long", "codex_rollout", p3, 4, at(D13, 0, 20))
    log.stage(staging_key(env3.conversation_id, env3.batch), ws3)
    log.commit_on_start(env3)

    assert log.resolve_for_turn("pi-long", start_sequence=4, at=at(D13, 0, 20)) is None
    assert log.resolve_for_turn("pi-long", start_sequence=6, at=at(D13, 0, 25)) is None
    # 回放更早的序号 2 仍看到当时的 repo
    assert log.resolve_for_turn("pi-long", start_sequence=2, at=at(D13, 0, 25)) == expected_repo
    # 超过保留窗口（8 天后）返回 None（关闭 Gate B）
    assert log.resolve_for_turn("pi-long", start_sequence=2, at=at(date(2026, 4, 21), 9)) is None

    # 2) Runtime.append_protocol_conversation 完整接通 on_start 同步落盘；源写入拒收时不落盘且清理暂存
    router = Router()
    router.picks.extend([Word("s-k0002"), Word("s-k0002")])
    runtime, _ = runtime_of(config(tmp_path / "rt", scene=False), router)
    try:
        consumer = runtime.components.conversation.behavior_session_consumer
        assert consumer.workspaces is not None
        consumer.workspaces.home = home

        # 模拟 sources.put 拒收/抛错：绝不落盘、且 staged 表清空
        orig_put = runtime.components.conversation.sources.put

        def fail_put(_env: Any) -> Any:
            raise RuntimeError("source store rejected")

        monkeypatch.setattr(runtime.components.conversation.sources, "put", fail_put)
        with pytest.raises(RuntimeError, match="source store rejected"):
            asyncio.run(
                runtime.append_protocol_conversation(
                    ConversationAddress("pi-rt", D12),
                    protocol="pi",
                    payload=p1,
                    start_sequence=0,
                    occurred_at=at(D12, 23, 50),
                )
            )
        assert not consumer.workspaces.path(D12).exists()
        assert len(consumer.workspaces._staged) == 0

        # 恢复 sources.put：Day 1 首批通过 on_start 落盘；Day 2 续批无 cwd 经 WorkspaceLog 继承 repo 并喂给 SessionTurn
        monkeypatch.setattr(runtime.components.conversation.sources, "put", orig_put)
        seen_by_seq: dict[int, str | None] = {}
        orig_consume = runtime.components.behavior.session_lane.consume

        async def spy_consume(turns: Any, **kwargs: Any) -> Any:
            for turn in turns:
                seen_by_seq[turn.start_sequence] = turn.workspace
            return await orig_consume(turns, **kwargs)

        monkeypatch.setattr(runtime.components.behavior.session_lane, "consume", spy_consume)

        async def run_both() -> None:
            await runtime.append_protocol_conversation(
                ConversationAddress("pi-rt", D12),
                protocol="pi",
                payload=p1,
                start_sequence=0,
                occurred_at=at(D12, 23, 50),
                delivery_id=_sha("d-pi-1"),
            )
            p2 = {
                "records": [
                    {
                        "type": "message",
                        "timestamp": "2026-04-12T16:10:00Z",
                        "message": {"role": "user", "content": "跨天接着写"},
                    },
                    {
                        "type": "message",
                        "timestamp": "2026-04-12T16:11:00Z",
                        "message": {"role": "assistant", "content": "好的。"},
                    },
                ]
            }
            await runtime.append_protocol_conversation(
                ConversationAddress("pi-rt", D12),
                protocol="pi",
                payload=p2,
                start_sequence=2,
                occurred_at=at(D13, 0, 10),
                delivery_id=_sha("d-pi-2"),
            )
            assert await runtime.components.conversation.source_coordinator.wait_for_idle(5.0)

        asyncio.run(run_both())
        assert consumer.workspaces.path(D12).exists()
        assert seen_by_seq == {0: expected_repo, 2: expected_repo}
    finally:
        asyncio.run(runtime.close())


def test_2d_workspace_log_revokes_409_sequence_conflict_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P2 修复验证：HTTP 409 序号冲突被主链拒收的批次撤销其 WorkspaceLog 写入，不污染后续无 cwd 批次的继承。"""

    home = tmp_path / "home"
    repo = home / "work" / "habitus"
    (repo / ".git").mkdir(parents=True)
    expected_repo = repo.resolve().as_posix()

    router = Router()
    router.picks.extend([Word("s-k0002"), Word("s-k0002")])
    runtime, _ = runtime_of(config(tmp_path / "rt-409", scene=False), router)
    try:
        consumer = runtime.components.conversation.behavior_session_consumer
        assert consumer.workspaces is not None
        consumer.workspaces.home = home

        seen_by_seq: dict[int, str | None] = {}
        orig_consume = runtime.components.behavior.session_lane.consume

        async def spy_consume(turns: Any, **kwargs: Any) -> Any:
            for turn in turns:
                seen_by_seq[turn.start_sequence] = turn.workspace
            return await orig_consume(turns, **kwargs)

        monkeypatch.setattr(runtime.components.behavior.session_lane, "consume", spy_consume)

        p1 = {
            "records": [
                {"type": "session", "id": "pi-409", "cwd": str(repo)},
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:00:00Z",
                    "message": {"role": "user", "content": "开始写周报"},
                },
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:01:00Z",
                    "message": {"role": "assistant", "content": "好的。"},
                },
            ]
        }
        conflict_tmp = {
            "records": [
                {"type": "turn_context", "payload": {"cwd": "/tmp"}},
                {"type": "event_msg", "timestamp": "2026-04-13T01:02:00Z", "payload": {"type": "task_started"}},
                {
                    "type": "response_item",
                    "timestamp": "2026-04-13T01:02:01Z",
                    "payload": {"type": "message", "role": "user", "content": "冲突批次切泛目录"},
                },
                {
                    "type": "response_item",
                    "timestamp": "2026-04-13T01:02:30Z",
                    "payload": {"type": "message", "role": "assistant", "content": "不应生效。"},
                },
            ]
        }
        p2 = {
            "records": [
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:05:00Z",
                    "message": {"role": "user", "content": "无 cwd 续批"},
                },
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:06:00Z",
                    "message": {"role": "assistant", "content": "收到。"},
                },
            ]
        }

        async def scenario() -> None:
            await runtime.append_protocol_conversation(
                ConversationAddress("conv-409", D13),
                protocol="pi",
                payload=p1,
                start_sequence=0,
                occurred_at=at(D13, 9, 0),
                delivery_id=_sha("409-b1"),
            )
            # 越号 start_sequence=5 + 新 delivery_id，携带泛目录 /tmp 触发主链序号冲突（409）拒收
            with pytest.raises(ConversationJournalError):
                await runtime.append_protocol_conversation(
                    ConversationAddress("conv-409", D13),
                    protocol="codex_rollout",
                    payload=conflict_tmp,
                    start_sequence=5,
                    occurred_at=at(D13, 9, 2),
                    delivery_id=_sha("409-conflict"),
                )
            assert consumer.workspaces is not None
            raw_rows = [
                json.loads(line)
                for line in consumer.workspaces.path(D13).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert any(row["schema"] == WORKSPACE_REVOKE_SCHEMA for row in raw_rows)
            # 冲突批次已被墓碑撤销：即使在 start_sequence=6（>= 冲突序号 5）处解析，也绝不被 /tmp 阻断继承！
            assert consumer.workspaces.resolve_for_turn("conv-409", start_sequence=6, at=at(D13, 9, 5)) == expected_repo
            await runtime.append_protocol_conversation(
                ConversationAddress("conv-409", D13),
                protocol="pi",
                payload=p2,
                start_sequence=2,
                occurred_at=at(D13, 9, 5),
                delivery_id=_sha("409-b2"),
            )
            assert await runtime.components.conversation.source_coordinator.wait_for_idle(5.0)

        asyncio.run(scenario())
        assert seen_by_seq[0] == expected_repo
        assert seen_by_seq[2] == expected_repo

        # 同 source_id 被墓碑撤销后，若后续补齐缺口并用同一 source_id 重新成功写入新行，按时间顺序重放应恢复生效
        repo_b = home / "work" / "habitus-b"
        (repo_b / ".git").mkdir(parents=True)
        expected_repo_b = repo_b.resolve().as_posix()
        log_direct = WorkspaceLog(tmp_path / "revoke-replay", zone=CST, recent_days=2, home=home)
        registry = ConversationAdapterRegistry.with_builtins()
        batch_b = registry.adapt(
            "pi",
            {
                "records": [
                    {"type": "session", "id": "pi-rep", "cwd": str(repo_b)},
                    {
                        "type": "message",
                        "timestamp": "2026-04-13T02:00:00Z",
                        "message": {"role": "user", "content": "重投"},
                    },
                    {
                        "type": "message",
                        "timestamp": "2026-04-13T02:01:00Z",
                        "message": {"role": "assistant", "content": "好"},
                    },
                ]
            },
            ConversationAdapterContext("conv-rep", 0, at(D13, 10, 0)),
        ).batch
        env_b = ConversationSourceEnvelope.create(
            conversation_id="conv-rep",
            started_on=D13,
            protocol="pi",
            batch=batch_b,
            after_turn=True,
            omit_tool_call_ids=frozenset(),
            delivery_id=_sha("same-sid"),
            request_digest=conversation_source_request_digest(
                conversation_id="conv-rep",
                started_on=D13,
                protocol="pi",
                batch=batch_b,
                after_turn=True,
                omit_tool_call_ids=frozenset(),
            ),
            recorded_at=at(D13, 10, 0),
        )
        ws_b = extract_batch_workspaces(
            "pi",
            {"records": [{"type": "session", "id": "pi-rep", "cwd": str(repo_b)}]},
            batch_b,
        )
        log_direct.stage(staging_key(env_b.conversation_id, env_b.batch), ws_b)
        log_direct.commit_on_start(env_b)
        assert log_direct.resolve_for_turn("conv-rep", start_sequence=0, at=at(D13, 10, 5)) == expected_repo_b
        log_direct.revoke(env_b.source_id, at(D13, 10, 0))
        assert log_direct.resolve_for_turn("conv-rep", start_sequence=0, at=at(D13, 10, 5)) is None
        # 同一 source_id 再次成功写入：按文件顺序排在墓碑之后，恢复可见！
        log_direct.stage(staging_key(env_b.conversation_id, env_b.batch), ws_b)
        log_direct.commit_on_start(env_b)
        assert log_direct.resolve_for_turn("conv-rep", start_sequence=0, at=at(D13, 10, 5)) == expected_repo_b
    finally:
        asyncio.run(runtime.close())


def test_2e_canonicalize_workspace_normalizes_case_insensitive_aliases(tmp_path: Path) -> None:
    """P3 修复验证：大小写不敏感卷上（macOS APFS 等）家目录别名被泛目录门拦下、同仓库大小写变体归一成同一键。"""

    home = tmp_path / "CaseHome"
    downloads = home / "Downloads"
    repo = home / "Projects" / "HabitusApp"
    sub = repo / "Src" / "Api"
    downloads.mkdir(parents=True)
    (repo / ".git").mkdir(parents=True)
    sub.mkdir(parents=True)

    # 仅在当前文件系统为大小写不敏感时存在大小写别名（macOS 默认 APFS 为大小写不敏感）
    home_alias = Path(str(home).lower())
    if not home_alias.exists():
        pytest.skip("current filesystem is case-sensitive")

    assert canonicalize_workspace(str(home_alias), home=home) is None
    assert canonicalize_workspace(str(downloads).lower(), home=home) is None
    expected_repo = canonicalize_workspace(str(repo), home=home)
    assert expected_repo is not None
    assert canonicalize_workspace(str(repo).lower(), home=home) == expected_repo
    assert canonicalize_workspace(str(sub).lower(), home=home) == expected_repo
    assert canonicalize_workspace(str(repo / "MissingSub").lower(), home=home) == expected_repo
    # 跨平台回退 _walk_real_case 同样把大小写变体归一到真实目录名
    assert _walk_real_case(Path(str(sub).lower()).resolve(strict=False)) == sub.resolve()

    # POSIX 无写端 FIFO：_canonical_existing 携带 O_DIRECTORY | O_NONBLOCK 立即失败回退，绝不阻塞
    if hasattr(os, "mkfifo"):
        fifo = home / "Projects" / "hanging.fifo"
        os.mkfifo(fifo)
        assert canonicalize_workspace(str(fifo), home=home) == fifo.resolve().as_posix()


# ── 3. shadow 模式完整隔离 + "off" 模式完全跳过 ────────────────────────────────


def test_3a_shadow_mode_runs_after_record_preserves_results_and_isolates_breaker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 默认配置即为 shadow；调低熔断阈值便于触发 Stage 2 熔断验证隔离
    def lower_breaker(raw: dict[str, Any]) -> None:
        raw.setdefault("models", {}).setdefault("call_failures", {})["breaker_failure_threshold"] = 2

    site = Site(tmp_path, scene=False, edit=lower_breaker)
    try:
        picker = site.session.picker
        assert picker.config.cross_session_mode == "shadow"
        assert picker.cross is not None
        prod_client = picker.caller.client.client
        verifier_client = picker.cross.caller.client.client
        assert verifier_client is not prod_client
        assert verifier_client.breaker is not prod_client.breaker
        assert verifier_client.config.route.max_retries == 0

        ws = str(tmp_path / "repo")
        # 线程 1：同工作区同词（写周报）；线程 2：同工作区异词（写方案）
        t_a1, _ = _record(
            site, "conv-a", at(D13, 9, 0), "帮我写本周项目周报", Word("s-k0002"), workspace=ws, reduce=True
        )
        _record(site, "conv-other", at(D13, 9, 5), "起草架构改造方案", Word("s-k0004"), workspace=ws, reduce=True)

        # 记录调用顺序：验证 Stage 2 判同发生在 recorder.record() 与 turn_recorded（白天判）之后
        events: list[str] = []
        orig_record = site.session.fusion.recorder.record

        def tracked_record(*args: Any, **kwargs: Any) -> str:
            result = orig_record(*args, **kwargs)
            events.append("recorded")
            return result

        monkeypatch.setattr(site.session.fusion.recorder, "record", tracked_record)
        orig_turn_recorded = site.session.fusion.turn_recorded

        class _OrderSpy:
            async def recorded(self, **kwargs: Any) -> None:
                events.append("turn_recorded")
                await orig_turn_recorded.recorded(**kwargs)

        site.session.fusion.turn_recorded = _OrderSpy()

        def scripted_verify(_text: str) -> Verify:
            events.append("verified")
            return Verify(attach=1, reason="同一份本周周报")

        _t_b1, out_b1 = _record(
            site,
            "conv-b",
            at(D13, 9, 30),
            "接着补完本周周报的风险节",
            Word("s-k0002"),
            workspace=ws,
            verify=scripted_verify,
            reduce=True,
        )
        assert events == ["recorded", "turn_recorded", "verified"]
        # shadow 不改 kind_token / continued_token / 树
        assert out_b1.disposition is TurnDisposition.RECORDED
        assert out_b1.kind_token == "s-k0002"
        assert out_b1.continued_token is None
        assert sorted(str(item["kind_token"]) for item in _occurrences(site, D13)) == ["s-k0002", "s-k0002", "s-k0004"]

        audits = _audit_rows(site, D13)
        attached = [row for row in audits if row["conversation"] == "conv-b"]
        assert len(attached) == 1
        assert attached[0]["mode"] == "shadow"
        assert attached[0]["outcome"] == "attached"
        assert attached[0]["applied"] is False
        assert attached[0]["target_thread_id"] == thread_id_for(t_a1.key)
        assert attached[0]["same_ws_other_word_count"] == 1
        assert attached[0]["reason"] == "同一份本周周报"

        # shadow 不绑定后续轮：conv-b 第 2 轮「这场对话里的」看不到 conv-a 的创始轮
        _record(site, "conv-b", at(D13, 9, 40), "再润色一下周报措辞", Word("s-k0002"), workspace=ws)
        mine = _mine_section(site.router.texts("pick")[-1])
        assert any("接着补完本周周报的风险节" in line for line in mine)
        assert not any("帮我写本周项目周报" in line for line in mine)

        # Stage 2 连续异常并打爆独立熔断器：绝不失败该轮，也不污染生产 ChatClient.breaker
        for idx, minute in enumerate((45, 50, 55), start=1):
            _, out_err = _record(
                site,
                f"conv-err-{idx}",
                at(D13, 9, minute),
                f"继续本周周报第{idx}段",
                Word("s-k0002"),
                workspace=ws,
                verify=ModelServiceError("verifier down"),
            )
            assert out_err.disposition is TurnDisposition.RECORDED
            assert out_err.kind_token == "s-k0002"

        err_audits = [row for row in _audit_rows(site, D13) if row["conversation"].startswith("conv-err-")]
        assert len(err_audits) == 3 and all(row["outcome"] == "error" and row["applied"] is False for row in err_audits)
        # 独立熔断器已熔断，但生产 ChatClient.breaker 保持健康且后续正常选词畅通
        assert verifier_client.breaker.snapshot().state.value == "open"
        assert prod_client.breaker.snapshot().state.value == "closed"
        assert prod_client.breaker.snapshot().consecutive_failures == 0
        _, out_ok = _record(site, "conv-healthy", at(D13, 10, 5), "写一篇新总结", Word("s-k0003"), workspace=ws)
        assert out_ok.disposition is TurnDisposition.RECORDED and out_ok.kind_token == "s-k0003"

        # shadow 模式下 stage_mutation 抛 OSError 绝不中断主链路，判断与 turn_recorded 照常完成
        assert picker.cross is not None
        monkeypatch.setattr(
            picker.cross.threads,
            "stage_mutation",
            lambda _mut: (_ for _ in ()).throw(OSError("readonly staged dir")),
        )
        events.clear()
        _, out_stage_err = _record(
            site, "conv-stage-err", at(D13, 10, 10), "写一份应急报告", Word("s-k0005"), workspace=ws
        )
        assert out_stage_err.disposition is TurnDisposition.RECORDED
        assert out_stage_err.kind_token == "s-k0005"
        assert events == ["recorded", "turn_recorded"]
    finally:
        site.close()


def test_3b_off_mode_skips_workspaces_threads_and_verifier_completely(tmp_path: Path) -> None:
    site = Site(tmp_path, scene=False, behavior={"kinds_cross_session_mode": "off"})
    try:
        consumer = site.runtime.components.conversation.behavior_session_consumer
        assert consumer.workspaces is None
        assert consumer.serialize_conversation is False
        assert site.session.picker.cross is None

        ws = str(tmp_path / "repo")
        _record(site, "conv-a", at(D13, 9, 0), "帮我写周报", Word("s-k0002"), workspace=ws, reduce=True)
        _, out_b = _record(site, "conv-b", at(D13, 9, 10), "继续写周报", Word("s-k0002"), workspace=ws, reduce=True)
        assert out_b.kind_token == "s-k0002" and out_b.continued_token is None
        assert site.router.count("verify") == 0
        assert not (site.session.observations.root / THREAD_DIRECTORY).exists()
        assert not (site.session.observations.root / AUDIT_DIRECTORY).exists()
    finally:
        site.close()


# ── 4. active 模式端到端链路 + 验收链 3 ────────────────────────────────────────


def test_4a_active_skips_settle_notifies_daytime_and_codex41_chain3_same_second_beyond_8(tmp_path: Path) -> None:
    """active 跳过 _settle() + 触发 turn_recorded(continued_token) + Codex-41 验收链 3（早于全局 8 条 + 同秒可见）。"""

    site = Site(tmp_path, scene=False, behavior={"kinds_cross_session_mode": "active"})
    try:
        recorded_events: list[tuple[str, str, str | None]] = []

        class _SpyRecorded:
            async def recorded(
                self,
                *,
                key: str,
                conversation: str,
                kind_token: str,
                instructed_at: datetime,
                completed_at: datetime,
                judgement_id: str,
                continued_token: str | None = None,
            ) -> None:
                del key, instructed_at, completed_at, judgement_id
                recorded_events.append((conversation, kind_token, continued_token))

        site.session.fusion.turn_recorded = _SpyRecorded()
        ws = str(tmp_path / "repo-pay")
        other_ws = str(tmp_path / "repo-other")

        # Part A: 验证命中 attach 时跳过 _settle()（不更新已有自长词 last_picked，也不误建新提案节点）
        grow_first = Raw(
            json.dumps(
                {
                    "pick": 1,
                    "continues": None,
                    "new": {"first": {"name": "写规格", "definition": "写产品功能规格书"}, "second": None},
                },
                ensure_ascii=False,
            )
        )
        t_grow, out_grow = _record(site, "conv-grow-a", at(D13, 8, 0), "起草支付规格书", grow_first, workspace=ws)
        grown_id = ClassId.parse(out_grow.kind_token)
        assert grown_id.number == 280
        before_vocab = site.session.kind_store.read()
        before_last_picked = before_vocab.get(grown_id).last_picked
        assert before_last_picked == at(D13, 8, 0)

        # 新会话 Stage 1 选同一个自长词并附带一个新子提案「写细则」；Stage 2 命中挂载 → 跳过 _settle()！
        grow_attach = Raw(
            json.dumps(
                {
                    "pick": 280,
                    "continues": None,
                    "new": {"first": {"name": "写细则", "definition": "不应被创建的子节点"}, "second": None},
                },
                ensure_ascii=False,
            )
        )
        _, out_attach = _record(
            site,
            "conv-grow-b",
            at(D13, 8, 10),
            "继续完善支付规格书",
            grow_attach,
            workspace=ws,
            verify=Verify(attach=1, reason="同一份支付规格书"),
        )
        assert out_attach.kind_token == "s-续话"
        assert out_attach.continued_token == str(grown_id)
        assert recorded_events[-1] == ("conv-grow-b", "s-续话", str(grown_id))
        after_vocab = site.session.kind_store.read()
        assert after_vocab.get(grown_id).last_picked == before_last_picked  # 未刷 last_picked
        assert all(word.name != "写细则" for word in after_vocab.words)  # 未误建新节点
        assert any(
            row["conversation"] == "conv-grow-b"
            and row["outcome"] == "attached"
            and row["applied"] is True
            and row["target_thread_id"] == thread_id_for(t_grow.key)
            for row in _audit_rows(site, D13)
        )

        # Part B: Codex-41 验收链 3（创始轮 T 早于全局最近 8 条 + 1021.completed_at == 1022.at 同秒可见 + 合法续接）
        t_founder, _ = _record(
            site, "conv-origin", at(D13, 9, 0), "修支付接口超时问题", Word("s-k0004"), workspace=ws, duration_minutes=5
        )
        # 穿插 9 场别的会话，把创始轮 T 完全挤出全局最近 8 条
        for idx in range(1, 10):
            _record(
                site,
                f"conv-noise-{idx}",
                at(D13, 9, 5 + idx * 4),
                f"杂项报告第{idx}份",
                Word("s-k0005"),
                workspace=other_ws,
            )

        # 新会话 conv-new 首轮（1021）：10:00–10:05，挂载到创始轮 T
        t_1021, out_1021 = _record(
            site,
            "conv-new",
            at(D13, 10, 0),
            "接着排查支付接口超时日志",
            Word("s-k0004"),
            workspace=ws,
            duration_minutes=5,
            verify=Verify(attach=1, reason="续查支付接口超时"),
        )
        assert t_1021.completed_at == at(D13, 10, 5)
        assert out_1021.kind_token == "s-续话"
        assert out_1021.continued_token == "s-k0004"

        # 同会话第 2 轮（1022）：at == 10:05（与 1021.completed_at 同秒！）
        _, out_1022 = _record(
            site,
            "conv-new",
            at(D13, 10, 5),
            "再测一下超时重试逻辑",
            Continue(said="修支付接口超时问题"),
            workspace=ws,
            duration_minutes=2,
        )
        assert out_1022.kind_token == "s-续话"
        assert out_1022.continued_token == "s-k0004"
        pick_1022 = site.router.texts("pick")[-1]
        mine_1022 = _mine_section(pick_1022)
        assert len(mine_1022) == 1
        # 创始轮 T 不但没被全局 8 条挤掉，而且保留不可变 founding_at（09:00）
        assert "04-13 09:00" in mine_1022[0] and "修支付接口超时问题" in mine_1022[0]
        assert len(record_lines(pick_1022)) == 9  # 1 条绑定创始轮 + 8 条全局最近

        # 同会话第 3 轮换新任务：非首轮（Gate A 不调判同器），正常立新锚
        verify_before = site.router.count("verify")
        t_1023, out_1023 = _record(
            site, "conv-new", at(D13, 10, 10), "改做别的，帮我写本周周报", Word("s-k0002"), workspace=ws
        )
        assert site.router.count("verify") == verify_before
        assert out_1023.kind_token == "s-k0002" and out_1023.continued_token is None
        assert any(
            row["kind"] == "create" and row["turn_id"] == t_1023.key and row["word_token"] == "s-k0002"
            for row in _thread_rows(site, D13)
        )
        # 确认原始线程创始字段未变且 turn_count 已推进到 3（create + attach + advance）
        store = D2ThreadStore(site.session.observations.root, zone=CST, recent_days=2)
        origin_thread = store.threads(at(D13, 10, 20))[thread_id_for(t_founder.key)]
        assert origin_thread.founding_at == at(D13, 9, 0)
        assert origin_thread.founding_conversation == "conv-origin"
        assert len(origin_thread.seen_turn_ids) == 3
    finally:
        site.close()


def test_4b_active_gates_block_other_word_generic_window_cross_day_in_flight_and_handle_reject_error(
    tmp_path: Path,
) -> None:
    site = Site(tmp_path, scene=False, behavior={"kinds_cross_session_mode": "active"})
    try:
        ws = str(tmp_path / "repo")
        # 两个同工作区候选线程：写周报（09:00–09:05）、写方案（09:02–09:06）
        _record(site, "conv-w1", at(D13, 9, 0), "写本周周报", Word("s-k0002"), workspace=ws, duration_minutes=5)
        _record(site, "conv-w2", at(D13, 9, 2), "写新方案", Word("s-k0004"), workspace=ws, duration_minutes=4)
        # 在途线程：10:00–10:20（写总结）
        _record(site, "conv-inflight", at(D13, 10, 0), "写季度总结", Word("s-k0003"), workspace=ws, duration_minutes=20)
        verify_base = site.router.count("verify")

        # 1) 异词 Gate C 零调用 + same_ws_other_word_count 准确审计（09:30 时只有 w1、w2 已结束）
        _record(site, "conv-other-word", at(D13, 9, 30), "写调研报告", Word("s-k0005"), workspace=ws)
        assert site.router.count("verify") == verify_base
        row_other = [r for r in _audit_rows(site, D13) if r["conversation"] == "conv-other-word"][-1]
        assert row_other["outcome"] == "gate_no_same_word_candidate"
        assert row_other["same_ws_other_word_count"] == 2

        # 2) 泛目录 / 无 workspace：Gate B 零调用
        _record(site, "conv-no-ws", at(D13, 9, 35), "写周报没工作区", Word("s-k0002"), workspace=None)
        assert site.router.count("verify") == verify_base
        row_nows = [r for r in _audit_rows(site, D13) if r["conversation"] == "conv-no-ws"][-1]
        assert row_nows["outcome"] == "gate_no_workspace"

        # 3) 在途未完成（10:15 < 10:20 与 10:20 == 10:20）均被 Gate C 拦截（先测 10:20 同秒，避免 10:15 新建线程干扰）
        _record(site, "conv-same-sec", at(D13, 10, 20), "同秒总结", Word("s-k0003"), workspace=ws)
        _record(site, "conv-during", at(D13, 10, 15), "另一场总结", Word("s-k0003"), workspace=ws)
        assert site.router.count("verify") == verify_base

        # 4) 超 120 分钟窗（09:05 + 121m = 11:06）被 Gate C 拦截
        _record(site, "conv-expired", at(D13, 11, 6), "超时周报", Word("s-k0002"), workspace=ws)
        assert site.router.count("verify") == verify_base

        # 5) 跨日（即使仅隔 35 分钟：04-13 23:35 -> 04-14 00:10）被同日门拦截
        _record(site, "conv-night", at(D13, 23, 30), "深夜写周报", Word("s-k0002"), workspace=ws, duration_minutes=5)
        verify_before_cross_day = site.router.count("verify")
        _record(site, "conv-nextday", at(D14, 0, 10), "凌晨继续写周报", Word("s-k0002"), workspace=ws)
        assert site.router.count("verify") == verify_before_cross_day

        # 6) 判同器拒绝与判同器异常均降级走 _settle()，保住 Stage 1 合法词
        _, out_rej = _record(
            site,
            "conv-rej",
            at(D13, 9, 40),
            "换阶段落地",
            Word("s-k0002"),
            workspace=ws,
            verify=Verify(None, "阶段方向不同"),
        )
        assert out_rej.kind_token == "s-k0002" and out_rej.continued_token is None
        row_rej = [r for r in _audit_rows(site, D13) if r["conversation"] == "conv-rej"][-1]
        assert row_rej["outcome"] == "rejected" and row_rej["applied"] is False

        _, out_err = _record(
            site,
            "conv-verr",
            at(D13, 9, 45),
            "判同超时兜底",
            Word("s-k0002"),
            workspace=ws,
            verify=ModelServiceError("timeout"),
        )
        assert out_err.kind_token == "s-k0002" and out_err.continued_token is None
        row_err = [r for r in _audit_rows(site, D13) if r["conversation"] == "conv-verr"][-1]
        assert row_err["outcome"] == "error" and row_err["applied"] is False

        # 7) 已删自长词经 resolve_token 归并上级后仍能匹配同词候选
        grow_child = Raw(
            json.dumps(
                {
                    "pick": 1,
                    "continues": None,
                    "new": {"first": {"name": "写细纲", "definition": "写文档细纲"}, "second": None},
                },
                ensure_ascii=False,
            )
        )
        ws_retired = str(tmp_path / "repo-retired")
        t_ret, out_ret = _record(
            site, "conv-ret-a", at(D13, 9, 1), "起草接口细纲", grow_child, workspace=ws_retired, duration_minutes=4
        )
        retired_id = ClassId.parse(out_ret.kind_token)
        site.session.kind_store.update(lambda vocab: vocab.without(retired_id, on=D13))
        assert site.session.kind_store.read().resolve_token(str(retired_id)) == "s-k0001"
        _, out_ret_b = _record(
            site,
            "conv-ret-b",
            at(D13, 9, 10),
            "继续完善接口细纲",
            Word("s-k0001"),
            workspace=ws_retired,
            verify=Verify(attach=1, reason="已删词归并同上级"),
        )
        assert out_ret_b.kind_token == "s-续话"
        assert out_ret_b.continued_token == str(retired_id)
        assert any(
            r["conversation"] == "conv-ret-b"
            and r["outcome"] == "attached"
            and r["target_thread_id"] == thread_id_for(t_ret.key)
            for r in _audit_rows(site, D13)
        )
    finally:
        site.close()


def test_4c_active_excludes_thread_with_in_flight_advance_and_degrades_on_stage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2 修复验证：创始轮已结束但有在途推进（09:10–09:30）时，09:20 新会话整条线程被 Gate C 排除；active 暂存失败降级保词。"""

    site = Site(tmp_path, scene=False, behavior={"kinds_cross_session_mode": "active"})
    try:
        ws = str(tmp_path / "repo")
        t1, _ = _record(
            site, "conv-a", at(D13, 9, 0), "排查队列积压", Word("s-k0002"), workspace=ws, duration_minutes=5
        )
        # 同会话第 2 轮推进：09:10–09:30（持续 20 分钟）
        _record(
            site,
            "conv-a",
            at(D13, 9, 10),
            "继续查消费者滞后",
            Continue(said="排查队列积压"),
            workspace=ws,
            duration_minutes=20,
        )

        # 09:20 处于 09:10–09:30 推进在途区间：整条线程必须从 Gate C 排除，零判同调用
        verify_before = site.router.count("verify")
        _, out_during = _record(site, "conv-mid", at(D13, 9, 20), "另一场排查队列", Word("s-k0002"), workspace=ws)
        assert site.router.count("verify") == verify_before
        assert out_during.kind_token == "s-k0002"

        # 09:35（推进 09:30 已结束）：线程 t1 重新进入 Gate C 候选，conv-after 正常挂载到 t1
        _, out_attached = _record(
            site,
            "conv-after",
            at(D13, 9, 35),
            "接着修队列积压",
            Word("s-k0002"),
            workspace=ws,
            verify=Verify(attach=1, reason="同一队列排查"),
        )
        assert out_attached.kind_token == "s-续话" and out_attached.continued_token == "s-k0002"
        assert any(
            r["conversation"] == "conv-after"
            and r["outcome"] == "attached"
            and r["target_thread_id"] == thread_id_for(t1.key)
            for r in _audit_rows(site, D13)
        )

        # 09:40：若 active 下 attach 暂存抛 OSError，降级为 Stage 1 合法词且记 error 审计，绝不炸主流程
        assert site.session.picker.cross is not None
        orig_stage = site.session.picker.cross.threads.stage_mutation

        def fail_attach_stage(mut: ThreadMutation) -> None:
            if mut.kind == "attach":
                raise OSError("disk full on attach stage")
            orig_stage(mut)

        monkeypatch.setattr(site.session.picker.cross.threads, "stage_mutation", fail_attach_stage)
        _, out_degraded = _record(
            site,
            "conv-stage-fail",
            at(D13, 9, 40),
            "继续修队列积压",
            Word("s-k0002"),
            workspace=ws,
            verify=Verify(attach=1, reason="同一队列排查"),
        )
        assert out_degraded.kind_token == "s-k0002" and out_degraded.continued_token is None
        assert any(
            r["conversation"] == "conv-stage-fail" and r["outcome"] == "error" and r["reason"] == "stage_error"
            for r in _audit_rows(site, D13)
        )
    finally:
        site.close()


# ── 5. 崩溃 / 重试 / 并发 / 重启一致性 + 验收链 2 ──────────────────────────────


def test_5a_codex41_chain2_record_failure_discards_staged_and_interrupted_resume_commits_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex-41 验收链 2：首轮 active 挂载后 recorder.record() 失败丢弃暂存无幽灵绑定；判断落盘后中断 resume() 幂等提交。"""

    site = Site(tmp_path, scene=False, behavior={"kinds_cross_session_mode": "active"})
    ws = str(tmp_path / "repo")
    try:
        t_a1, _ = _record(
            site, "conv-a", at(D13, 9, 0), "排查数据库连接泄漏", Word("s-k0004"), workspace=ws, duration_minutes=5
        )

        # Part A: 首轮 active 挂载暂存后 recorder.record() 失败（未写判断）→ 暂存立即丢弃，后一轮无幽灵绑定
        orig_record = site.session.fusion.recorder.record

        def fail_before_judgement(*_args: Any, **_kwargs: Any) -> str:
            raise OSError("disk full before judgement")

        monkeypatch.setattr(site.session.fusion.recorder, "record", fail_before_judgement)
        site.router.picks.append(Word("s-k0004"))
        site.router.verifies.append(Verify(attach=1, reason="同一连接泄漏排查"))
        t_b1 = _turn(site, "conv-b", at(D13, 9, 10), "继续看连接池泄漏", workspace=ws, duration_minutes=5)
        with pytest.raises(OSError, match="disk full"):
            site.consume(t_b1)
        monkeypatch.setattr(site.session.fusion.recorder, "record", orig_record)

        assert _staged_files(site) == []  # 暂存已清理
        assert not any(row["conversation"] == "conv-b" for row in _thread_rows(site, D13))

        # conv-b 后一轮绝不会读到失败首轮的幽灵绑定
        store = D2ThreadStore(site.session.observations.root, zone=CST, recent_days=2)
        assert store.bound_thread_ids("conv-b", at=at(D13, 9, 20)) == frozenset()
        _record(site, "conv-b", at(D13, 9, 20), "写一份新周报", Word("s-k0002"), workspace=ws)
        assert _mine_section(site.router.texts("pick")[-1]) == ["（还没有）"]

        # Part B: 判断落盘后、写回执时崩溃（interrupted）→ 暂存保留 → 进程重启后 resume() 幂等提交生效
        orig_receipt_put = site.session.receipts.put

        def fail_on_receipt(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("crash after judgement landed")

        monkeypatch.setattr(site.session.receipts, "put", fail_on_receipt)
        site.router.picks.append(Word("s-k0004"))
        site.router.verifies.append(Verify(attach=1, reason="同一连接泄漏排查"))
        t_c1 = _turn(site, "conv-c", at(D13, 9, 30), "另一会话续查连接泄漏", workspace=ws, duration_minutes=5)
        with pytest.raises(RuntimeError, match="crash after judgement landed"):
            site.consume(t_c1)
        monkeypatch.setattr(site.session.receipts, "put", orig_receipt_put)

        # 判断已落盘、暂存保留、但尚未提交到 d2_threads/<day>.jsonl
        assert site.session.fusion.recorder.interrupted(t_c1) is not None
        assert len(_staged_files(site)) == 1
        assert store.bound_thread_ids("conv-c", at=at(D13, 9, 35)) == frozenset()
    finally:
        site.close()

    # 模拟进程重启：全新 Site（内存清空）续写 t_c1 → resume() 幂等提交暂存绑定！
    restarted = Site(tmp_path, scene=False, behavior={"kinds_cross_session_mode": "active"})
    try:
        (out_resumed,) = restarted.consume(t_c1)
        assert out_resumed.disposition is TurnDisposition.ALREADY_RECORDED
        assert _staged_files(restarted) == []
        store_after = D2ThreadStore(restarted.session.observations.root, zone=CST, recent_days=2)
        expected_tid = thread_id_for(t_a1.key)
        assert store_after.bound_thread_ids("conv-c", at=at(D13, 9, 35)) == frozenset({expected_tid})
        assert len(store_after.threads(at(D13, 9, 36))[expected_tid].seen_turn_ids) == 2

        # 再次重放 t_c1（ALREADY_RECORDED）：幂等，turn_count 绝不重复加
        (out_again,) = restarted.consume(t_c1)
        assert out_again.disposition is TurnDisposition.ALREADY_RECORDED
        assert len(store_after.threads(at(D13, 9, 36))[expected_tid].seen_turn_ids) == 2
    finally:
        restarted.close()


def test_5b_active_consumer_serializes_same_conversation_and_keeps_skip_no_turns_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """active 模式下 BehaviorSessionConsumer 按会话串行（shadow/off 不串行），同时保持 SKIP_NO_TURNS 前序不破序。"""

    # 校验各模式标志位
    for mode, expected_serialize in (("off", False), ("shadow", False), ("active", True)):
        rt, _ = runtime_of(config(tmp_path / f"flag-{mode}", scene=False, behavior={"kinds_cross_session_mode": mode}))
        try:
            consumer = rt.components.conversation.behavior_session_consumer
            assert consumer.serialize_conversation is expected_serialize
            assert consumer.ordered_within_conversation is False
        finally:
            asyncio.run(rt.close())

    # 端到端 active 运行时：1) SKIP_NO_TURNS 前序批不导致后批报 ConversationOrderedPredecessorBrokenError；
    # 2) 同会话第 1 批（慢速挂载）与第 2 批并发投递时按序执行，第 2 批看到第 1 批刚提交的绑定！
    home = tmp_path / "home"
    repo = home / "work" / "proj"
    (repo / ".git").mkdir(parents=True)
    router = Router()
    runtime, _ = runtime_of(
        config(tmp_path / "rt-active", scene=False, behavior={"kinds_cross_session_mode": "active"}),
        router,
    )
    try:
        consumer = runtime.components.conversation.behavior_session_consumer
        assert consumer.workspaces is not None
        consumer.workspaces.home = home

        # 1) 真实流式切批：第 1 批含人话+工具调用（未结束），第 2 批仅含后续助手答复（行为侧 SKIP_NO_TURNS），
        #    第 3 批新开一轮正常人话：前序 SKIP_NO_TURNS 绝不导致后批报 ConversationOrderedPredecessorBrokenError
        router.picks.extend([Word("s-k0002"), Word("s-k0004")])
        b0_payload = {
            "records": [
                {"type": "session", "id": "s-skip", "cwd": str(repo)},
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:00:00Z",
                    "message": {"role": "user", "content": "帮我写本周周报"},
                },
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:00:10Z",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "toolCall", "id": "tc-1", "name": "read", "arguments": {"path": "a.md"}}],
                    },
                },
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:00:20Z",
                    "message": {"role": "toolResult", "toolCallId": "tc-1", "toolName": "read", "content": "ok"},
                },
            ]
        }
        skip_payload = {
            "records": [
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:00:30Z",
                    "message": {"role": "assistant", "content": "已读完并整理好初稿。"},
                },
            ]
        }
        normal_payload = {
            "records": [
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:01:00Z",
                    "message": {"role": "user", "content": "再补一节下周计划"},
                },
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:02:00Z",
                    "message": {"role": "assistant", "content": "补好了。"},
                },
            ]
        }

        async def run_skip_then_normal() -> None:
            await runtime.append_protocol_conversation(
                ConversationAddress("conv-skip-first", D13),
                protocol="pi",
                payload=b0_payload,
                start_sequence=0,
                occurred_at=at(D13, 9, 0),
                delivery_id=_sha("d-skip-0"),
            )
            await runtime.append_protocol_conversation(
                ConversationAddress("conv-skip-first", D13),
                protocol="pi",
                payload=skip_payload,
                start_sequence=3,
                occurred_at=at(
                    D13,
                    9,
                    0,
                ),
                delivery_id=_sha("d-skip-1"),
            )
            await runtime.append_protocol_conversation(
                ConversationAddress("conv-skip-first", D13),
                protocol="pi",
                payload=normal_payload,
                start_sequence=4,
                occurred_at=at(D13, 9, 1),
                delivery_id=_sha("d-skip-2"),
            )
            assert await runtime.components.conversation.source_coordinator.wait_for_idle(5.0)

        asyncio.run(run_skip_then_normal())
        assert len(runtime.components.behavior.session.judgements.list()) == 2
        skip_outcomes = [
            runtime.components.conversation.source_outcomes.read(
                marker.source_id, ConversationSourceConsumer.BEHAVIOR_SESSION
            )
            for marker in runtime.components.conversation.source_ledger.index.markers_in(
                runtime.components.conversation.source_ledger.index.address_directories()[0]
            )
        ]
        assert any(
            outcome is not None
            and outcome.state is ConversationConsumerOutcomeState.SKIPPED
            and outcome.skip_reason == "NO_TURNS"
            for outcome in skip_outcomes
        )

        # 2) 复现 Codex-42 精确反例：seq=0 批在进入 execute 前（fence.acquire 阶段）阻塞，同时投递 seq=2 批：
        #    seq=2 必须被 SessionSequenceGate 挡在 seq=0 后面，绝不抢先选词，严格按 [0, 2] 顺序执行并看到创始轮！
        b1_fence_entered = asyncio.Event()
        release_b1_fence = asyncio.Event()
        order: list[int] = []
        orig_acquire = runtime.components.conversation.source_fence.acquire

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def gated_acquire(source: Any, consumer_id: Any, *, conversation_ordered: bool = False) -> Any:
            if (
                consumer_id is ConversationSourceConsumer.BEHAVIOR_SESSION
                and source.conversation_id == "conv-serial"
                and source.batch.start_sequence == 0
            ):
                b1_fence_entered.set()
                await release_b1_fence.wait()
            async with orig_acquire(source, consumer_id, conversation_ordered=conversation_ordered) as lease:
                yield lease

        monkeypatch.setattr(runtime.components.conversation.source_fence, "acquire", gated_acquire)
        orig_describe = runtime.components.behavior.session_lane.describer.describe

        async def record_seq_describe(turn: SessionTurn, pending: Any = ()) -> Any:
            if turn.identity == "conv-serial":
                order.append(turn.start_sequence)
            return await orig_describe(turn, pending)

        monkeypatch.setattr(runtime.components.behavior.session_lane.describer, "describe", record_seq_describe)
        router.picks.extend([Word("s-k0002"), Continue(said="帮我写本周周报")])
        router.verifies.append(Verify(attach=1, reason="续写本周周报"))

        b1_payload = {
            "records": [
                {"type": "session", "id": "s-ser", "cwd": str(repo)},
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:10:00Z",
                    "message": {"role": "user", "content": "新会话接着补周报"},
                },
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:12:00Z",
                    "message": {"role": "assistant", "content": "补好了。"},
                },
            ]
        }
        b2_payload = {
            "records": [
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:12:00Z",
                    "message": {"role": "user", "content": "再检查周报数据"},
                },
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:14:00Z",
                    "message": {"role": "assistant", "content": "无误。"},
                },
            ]
        }

        async def run_serialized() -> None:
            await runtime.append_protocol_conversation(
                ConversationAddress("conv-serial", D13),
                protocol="pi",
                payload=b1_payload,
                start_sequence=0,
                occurred_at=at(D13, 9, 10),
                delivery_id=_sha("d-ser-1"),
            )
            await asyncio.wait_for(b1_fence_entered.wait(), timeout=2.0)
            await runtime.append_protocol_conversation(
                ConversationAddress("conv-serial", D13),
                protocol="pi",
                payload=b2_payload,
                start_sequence=2,
                occurred_at=at(D13, 9, 12),
                delivery_id=_sha("d-ser-2"),
            )
            # seq=2 的 fence.acquire 已立刻完成并进入 execute，但被 SessionSequenceGate 挡在 seq=0 后
            await asyncio.sleep(0.08)
            assert order == []
            release_b1_fence.set()
            assert await runtime.components.conversation.source_coordinator.wait_for_idle(5.0)

        asyncio.run(run_serialized())
        assert order == [0, 2]
        # 第 2 批在「这场对话里的」看到了 conv-skip-first 的创始轮，并合法续接成功
        mine_b2 = _mine_section(router.texts("pick")[-1])
        assert any("帮我写本周周报" in line for line in mine_b2)
        judgements = runtime.components.behavior.session.judgements.list()
        assert len(judgements) == 4
        serial_tokens = [
            item["kind_token"]
            for item in judgements
            if any(obs.get("observer") == "session/conv-serial" for obs in item.get("evidence", ()))
            or item.get("kind_token") == "s-续话"
        ]
        assert serial_tokens.count("s-续话") == 2

        # 3) 防死锁验证：seq=0 在进入 execute 前抛错退出（fence.acquire 失败），seq=2 自动识别前序不再在途并放行！
        @asynccontextmanager
        async def fail_seq0_acquire(source: Any, consumer_id: Any, *, conversation_ordered: bool = False) -> Any:
            if (
                consumer_id is ConversationSourceConsumer.BEHAVIOR_SESSION
                and source.conversation_id == "conv-nodeadlock"
                and source.batch.start_sequence == 0
            ):
                raise RuntimeError("fence acquire failed before execute")
            async with orig_acquire(source, consumer_id, conversation_ordered=conversation_ordered) as lease:
                yield lease

        monkeypatch.setattr(runtime.components.conversation.source_fence, "acquire", fail_seq0_acquire)
        router.picks.append(Word("s-k0003"))
        nd_b1 = {
            "records": [
                {"type": "session", "id": "s-nd", "cwd": str(repo)},
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:20:00Z",
                    "message": {"role": "user", "content": "失败前批"},
                },
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:21:00Z",
                    "message": {"role": "assistant", "content": "好。"},
                },
            ]
        }
        nd_b2 = {
            "records": [
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:22:00Z",
                    "message": {"role": "user", "content": "后批不死锁"},
                },
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:23:00Z",
                    "message": {"role": "assistant", "content": "完成。"},
                },
            ]
        }

        async def run_no_deadlock() -> None:
            await runtime.append_protocol_conversation(
                ConversationAddress("conv-nodeadlock", D13),
                protocol="pi",
                payload=nd_b1,
                start_sequence=0,
                occurred_at=at(D13, 9, 20),
                delivery_id=_sha("d-nd-1"),
            )
            await runtime.append_protocol_conversation(
                ConversationAddress("conv-nodeadlock", D13),
                protocol="pi",
                payload=nd_b2,
                start_sequence=2,
                occurred_at=at(D13, 9, 22),
                delivery_id=_sha("d-nd-2"),
            )
            assert await runtime.components.conversation.source_coordinator.wait_for_idle(5.0)

        asyncio.run(run_no_deadlock())
        assert len(runtime.components.behavior.session.judgements.list()) == 5

        # 4) 周期恢复批防互等死锁：前台 seq=0 失败退出（on_task_done 已精确注销）后，同一批恢复任务经
        #    coordinator.dispatch 恢复 seq=0 和 seq=2（此时 seq=0 仍在 pending_deliveries 中），两者均正常完成不互等卡死！
        monkeypatch.setattr(runtime.components.conversation.source_fence, "acquire", orig_acquire)
        assert consumer.sequence_gate is not None
        assert consumer.sequence_gate._inflight == {}
        router.picks.append(Word("s-k0003"))

        async def run_recovery_dispatch() -> None:
            plan = await asyncio.to_thread(runtime.components.conversation.source_recovery.plan)
            nd_entries = [
                entry
                for entry in plan.attempt
                if entry.envelope.conversation_id == "conv-nodeadlock"
                and entry.consumer is ConversationSourceConsumer.BEHAVIOR_SESSION
            ]
            assert len(nd_entries) == 1 and nd_entries[0].envelope.batch.start_sequence == 0
            # 把同一会话的新批 seq=4 与待恢复的 seq=0 一同挂入 coordinator.dispatch 模拟周期恢复批
            nd_b3_batch = (
                ConversationAdapterRegistry.with_builtins()
                .adapt(
                    "pi",
                    {
                        "records": [
                            {
                                "type": "message",
                                "timestamp": "2026-04-13T01:24:00Z",
                                "message": {"role": "user", "content": "恢复批同会话后批"},
                            },
                            {
                                "type": "message",
                                "timestamp": "2026-04-13T01:25:00Z",
                                "message": {"role": "assistant", "content": "好了。"},
                            },
                        ]
                    },
                    ConversationAdapterContext("conv-nodeadlock", 4, at(D13, 9, 24)),
                )
                .batch
            )
            nd_b3_env = runtime.components.conversation.sources.put(
                ConversationSourceEnvelope.create(
                    conversation_id="conv-nodeadlock",
                    started_on=D13,
                    protocol="pi",
                    batch=nd_b3_batch,
                    after_turn=True,
                    omit_tool_call_ids=frozenset(),
                    delivery_id=_sha("d-nd-3"),
                    request_digest=conversation_source_request_digest(
                        conversation_id="conv-nodeadlock",
                        started_on=D13,
                        protocol="pi",
                        batch=nd_b3_batch,
                        after_turn=True,
                        omit_tool_call_ids=frozenset(),
                    ),
                    recorded_at=at(D13, 9, 24),
                )
            )
            router.picks.append(Word("s-k0003"))
            deliveries = (
                (nd_entries[0].envelope.source_id, ConversationSourceConsumer.BEHAVIOR_SESSION),
                (nd_b3_env.source_id, ConversationSourceConsumer.BEHAVIOR_SESSION),
            )

            async def recover_pair() -> None:
                # 故意先跑 seq=4 再跑 seq=0：seq=0 在 coordinator.pending_deliveries 里但已由 on_task_done 注销，绝不互等死锁
                await runtime.components.conversation.source_delivery.ensure_outcome(
                    nd_b3_env, ConversationSourceConsumer.BEHAVIOR_SESSION
                )
                await runtime.components.conversation.source_delivery.ensure_outcome(
                    nd_entries[0].envelope, ConversationSourceConsumer.BEHAVIOR_SESSION
                )

            task = runtime.components.conversation.source_coordinator.dispatch(deliveries, recover_pair())
            await asyncio.wait_for(task, timeout=3.0)

        asyncio.run(run_recovery_dispatch())
        assert len(runtime.components.behavior.session.judgements.list()) == 7
    finally:
        asyncio.run(runtime.close())


def test_5d_active_commit_thread_failure_blocks_receipt_and_recovers_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2 修复验证：active 下 commit_thread 失败不吞异常、阻止发布 BehaviorSessionOutput 回执，重试走 ALREADY_RECORDED 补提交成功。"""

    home = tmp_path / "home"
    repo = home / "work" / "proj"
    (repo / ".git").mkdir(parents=True)
    router = Router()
    runtime, _ = runtime_of(
        config(tmp_path / "rt-commit-err", scene=False, behavior={"kinds_cross_session_mode": "active"}),
        router,
    )
    try:
        consumer = runtime.components.conversation.behavior_session_consumer
        assert consumer.workspaces is not None
        consumer.workspaces.home = home

        # Session A 建线程
        router.picks.append(Word("s-k0002"))
        a_payload = {
            "records": [
                {"type": "session", "id": "sa", "cwd": str(repo)},
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:00:00Z",
                    "message": {"role": "user", "content": "整理季度周报"},
                },
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:01:00Z",
                    "message": {"role": "assistant", "content": "整理完毕。"},
                },
            ]
        }

        async def ingest_a() -> None:
            await runtime.append_protocol_conversation(
                ConversationAddress("conv-a", D13),
                protocol="pi",
                payload=a_payload,
                start_sequence=0,
                occurred_at=at(D13, 9, 0),
                delivery_id=_sha("commit-a"),
            )
            assert await runtime.components.conversation.source_coordinator.wait_for_idle(5.0)

        asyncio.run(ingest_a())

        # Session B 首轮挂载：在 d2_threads 追加时注入 OSError，确认阻止发布回执且暂存保留
        cross = runtime.components.behavior.session.picker.cross
        assert cross is not None
        store = cross.threads
        assert isinstance(store, D2ThreadStore)
        orig_append = store._append

        def fail_thread_append(directory: Path, day: date, row: Any) -> None:
            if directory == store.directory:
                raise OSError("disk full committing thread")
            orig_append(directory, day, row)

        monkeypatch.setattr(store, "_append", fail_thread_append)
        router.picks.append(Word("s-k0002"))
        router.verifies.append(Verify(attach=1, reason="同一份季度周报"))
        b_payload = {
            "records": [
                {"type": "session", "id": "sb", "cwd": str(repo)},
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:10:00Z",
                    "message": {"role": "user", "content": "接着补充季度周报"},
                },
                {
                    "type": "message",
                    "timestamp": "2026-04-13T01:12:00Z",
                    "message": {"role": "assistant", "content": "已补充。"},
                },
            ]
        }

        async def ingest_b_fail() -> None:
            await runtime.append_protocol_conversation(
                ConversationAddress("conv-b", D13),
                protocol="pi",
                payload=b_payload,
                start_sequence=0,
                occurred_at=at(D13, 9, 10),
                delivery_id=_sha("commit-b"),
            )
            assert await runtime.components.conversation.source_coordinator.wait_for_idle(5.0)

        asyncio.run(ingest_b_fail())

        # 找到 conv-b 的 source_id：BehaviorSession Outcome 必须尚未提交，暂存文件保留，绑定未生效
        ledger = runtime.components.conversation.source_ledger
        b_markers = [
            m
            for d in ledger.index.address_directories()
            for m in ledger.index.markers_in(d)
            if m.address.conversation_id == "conv-b"
        ]
        assert len(b_markers) == 1
        b_source_id = b_markers[0].source_id
        assert (
            runtime.components.conversation.source_outcomes.read(
                b_source_id, ConversationSourceConsumer.BEHAVIOR_SESSION
            )
            is None
        )
        assert list(store.staged_directory.glob("*.json")) != []
        assert store.bound_thread_ids("conv-b", at=at(D13, 9, 15)) == frozenset()

        # 恢复磁盘后重试交付同一源：走 ALREADY_RECORDED → _settle_recorded → commit_thread 幂等补提交并发布回执
        monkeypatch.setattr(store, "_append", orig_append)
        b_env = runtime.components.conversation.sources.read(b_source_id)
        assert b_env is not None
        ensured = asyncio.run(
            runtime.components.conversation.source_delivery.ensure_outcome(
                b_env, ConversationSourceConsumer.BEHAVIOR_SESSION
            )
        )
        assert ensured.outcome.state is ConversationConsumerOutcomeState.COMMITTED
        assert list(store.staged_directory.glob("*.json")) == []
        assert len(store.bound_thread_ids("conv-b", at=at(D13, 9, 15))) == 1
    finally:
        asyncio.run(runtime.close())


def test_5c_restart_idempotent_replay_monotonic_completed_at_and_unrecorded_founder_excluded(
    tmp_path: Path,
) -> None:
    """重启恢复 + 重放不重复加 turn_count + 晚到旧轮不倒拨 last_completed_at + 未落盘创始轮不进 Gate C。"""

    ws = str(tmp_path / "repo")
    # 1) D2ThreadStore 幂等重放与单调 last_completed_at、不可变创始字段
    store = D2ThreadStore(tmp_path / "unit_store", zone=CST, recent_days=2)
    tid = thread_id_for("conv-a#0-1")
    create_mut = ThreadMutation(
        "conv-a#0-1",
        "conv-a",
        at(D13, 9, 0),
        at(D13, 9, 5),
        "create",
        tid,
        "s-k0002",
        ws,
        "原始创始任务",
        "原始创始任务",
    )
    store.stage_mutation(create_mut)
    store.commit_mutation("conv-a#0-1")
    # 模拟重复追加同一轮事件（崩溃在 append 后、unlink 前）
    store.stage_mutation(create_mut)
    store.commit_mutation("conv-a#0-1")

    newer = ThreadMutation(
        "conv-a#4-5", "conv-a", at(D13, 9, 20), at(D13, 9, 30), "advance", tid, "s-k0002", ws, "", "较新推进"
    )
    older_late = ThreadMutation(
        "conv-a#2-3", "conv-a", at(D13, 9, 10), at(D13, 9, 15), "advance", tid, "s-k0002", ws, "", "晚到旧轮"
    )
    # 故意先写较新轮、再写晚到旧轮，且把较新轮重复提交一次
    for mut in (newer, newer, older_late):
        store.stage_mutation(mut)
        store.commit_mutation(mut.turn_id)

    reloaded = D2ThreadStore(tmp_path / "unit_store", zone=CST, recent_days=2)
    built = reloaded.threads(at(D13, 9, 40))[tid]
    assert built.founding_at == at(D13, 9, 0)
    assert built.first_excerpt == "原始创始任务"
    assert built.last_completed_at == at(D13, 9, 30)  # 晚到旧轮绝不倒拨
    assert built.latest_excerpt == "较新推进"
    assert len(built.seen_turn_ids) == 3  # 重放绝不重复计数

    # 2) 重启恢复线程与绑定 + 未落盘创始轮不进 Gate C
    site1 = Site(tmp_path / "restart", scene=False, behavior={"kinds_cross_session_mode": "active"})
    try:
        _record(site1, "conv-a", at(D13, 9, 0), "整理接口文档", Word("s-k0001"), workspace=ws, duration_minutes=5)
        _record(
            site1,
            "conv-b",
            at(D13, 9, 10),
            "继续补接口文档",
            Word("s-k0001"),
            workspace=ws,
            duration_minutes=5,
            verify=Verify(attach=1, reason="同一接口文档"),
        )
        # 往 d2_threads 里写一条「创始轮从未落盘（不在 judgements/tree 中）」的孤儿线程
        ghost_store = D2ThreadStore(site1.session.observations.root, zone=CST, recent_days=2)
        ghost_tid = thread_id_for("conv-ghost#0-1")
        ghost_mut = ThreadMutation(
            "conv-ghost#0-1",
            "conv-ghost",
            at(D13, 9, 12),
            at(D13, 9, 14),
            "create",
            ghost_tid,
            "s-k0006",
            ws,
            "未落盘论文",
            "未落盘论文",
        )
        ghost_store.stage_mutation(ghost_mut)
        ghost_store.commit_mutation(ghost_mut.turn_id)
    finally:
        site1.close()

    # 全新进程重启：conv-b 第 2 轮仍看到绑定线程；conv-c 查 s-k0006 时绝不把未落盘创始轮送进 Gate C
    site2 = Site(tmp_path / "restart", scene=False, behavior={"kinds_cross_session_mode": "active"})
    try:
        site2._sequences["conv-b"] = 2
        _, out_b2 = _record(
            site2, "conv-b", at(D13, 9, 20), "文档再加示例", Continue(said="整理接口文档"), workspace=ws
        )
        assert out_b2.kind_token == "s-续话" and out_b2.continued_token == "s-k0001"
        assert any("整理接口文档" in line for line in _mine_section(site2.router.texts("pick")[-1]))

        verify_before = site2.router.count("verify")
        _, out_c = _record(site2, "conv-c", at(D13, 9, 25), "写一篇新论文", Word("s-k0006"), workspace=ws)
        assert site2.router.count("verify") == verify_before  # 未落盘创始轮被 recorded_starts 拦下，零 LLM 调用
        assert out_c.kind_token == "s-k0006"
    finally:
        site2.close()


def test_5d_d2_verifier_and_thread_excerpts_preserve_code_error_and_avoid_1600_cliff(tmp_path: Path) -> None:
    """BUG-09 (A3)：D2-v2 判同当前首轮无 1,600 悬崖、脏壳去噪保报错；线程首/末轮线索写盘保住短代码/报错核心。"""

    from habitus.behavior.kinds.pick.cross_session import ThreadCandidate, render_verifier_user

    ws = str(tmp_path / "repo")
    candidate = ThreadCandidate(
        thread_id="t-1",
        founding_turn_id="conv-old#0-1",
        founding_conversation="conv-old",
        founding_at=at(D13, 9, 0),
        founding_completed_at=at(D13, 9, 2),
        word_token="s-k0005",
        workspace=ws,
        first_excerpt="排查登录模块报错",
        latest_excerpt="检查 token 校验",
        last_completed_at=at(D13, 9, 5),
        turn_count=2,
        bound_sessions=frozenset({"conv-old"}),
    )
    prefix = "排查登录报错：\n```python\n# file: src/auth/login.py\n"
    suffix = "\nraise KeyError('user_id')\n```\n请定位根因。"
    clean_long = prefix + ("a" * (1601 - len(prefix) - len(suffix))) + suffix
    rendered = render_verifier_user(
        current=clean_long,
        at=at(D13, 9, 10),
        workspace=ws,
        word_name="查错",
        candidates=(candidate,),
        window_minutes=120,
    )
    assert "src/auth/login.py" in rendered and "KeyError('user_id')" in rendered

    noisy_code = (
        "<ide_opened_file>The user opened /repo/src/auth/login.py</ide_opened_file>\n"
        "帮我看下这段报错：\n"
        "```python\n"
        "src/auth/login.py:42 KeyError: 'user_id'\n"
        "```"
    )
    site = Site(tmp_path / "d2-a3", scene=False, behavior={"kinds_cross_session_mode": "active"})
    try:
        _record(site, "conv-code", at(D13, 9, 0), noisy_code, Word("s-k0005"), workspace=ws)
        rows = _thread_rows(site, D13)
        assert len(rows) == 1
        assert "<ide_opened_file>" not in rows[0]["first_excerpt"]
        assert "src/auth/login.py:42" in rows[0]["first_excerpt"]
        assert "KeyError: 'user_id'" in rows[0]["first_excerpt"]
        assert rows[0]["latest_excerpt"] == rows[0]["first_excerpt"]
    finally:
        site.close()


# ── BUG-21③：before_settle 预解析已有活子词号（active 与 shadow） ───────────────


def test_bug21_3_resolve_picked_and_before_settle_match_existing_child_word(tmp_path: Path) -> None:
    """模型选父词并在 new 里写出已存在的同上级活子词（1 层与 2 层）时，before_settle 拿到实际复用子词号命中线程。"""

    from habitus.behavior.kinds.ids import Lane
    from habitus.behavior.kinds.pick.cross_session import resolve_picked
    from habitus.behavior.kinds.words import initial_words

    # 1) 纯函数 resolve_picked：1 层/2 层复用、首尾空白、异父同名阻断、超字数/超层数阻断
    vocab0 = initial_words(Lane.SESSION)
    doc_id = ClassId(Lane.SESSION, 1)  # 写文档（1 层）
    weekly_id = ClassId(Lane.SESSION, 2)  # 写周报（2 层，父=写文档）
    assert resolve_picked(vocab0, doc_id, (), max_level=3, max_name_chars=6) == doc_id
    assert resolve_picked(vocab0, doc_id, (" 写周报 ",), max_level=3, max_name_chars=6) == weekly_id
    assert resolve_picked(vocab0, doc_id, ("写周报",), max_level=3, max_name_chars=2) == doc_id  # 超字数不复用
    assert resolve_picked(vocab0, doc_id, ("写周报",), max_level=1, max_name_chars=6) == doc_id  # 超层数不复用
    assert resolve_picked(vocab0, doc_id, ("查数据",), max_level=3, max_name_chars=6) == doc_id  # 异父同名不复用
    assert resolve_picked(vocab0, doc_id, ("全新子词",), max_level=3, max_name_chars=6) == doc_id

    # 2) active 模式端到端：1 层与 2 层已有自长子词命中线程并跳过 _settle()
    ws = str(tmp_path / "repo-bug21-3")
    active_site = Site(tmp_path / "active", scene=False, behavior={"kinds_cross_session_mode": "active"})
    try:
        grow_l2 = Raw(
            json.dumps(
                {
                    "pick": 1,
                    "continues": None,
                    "new": {"first": {"name": "写规格", "definition": "写产品功能规格书"}, "second": None},
                },
                ensure_ascii=False,
            )
        )
        t_l2, out_l2 = _record(active_site, "conv-a", at(D13, 8, 0), "起草支付规格书", grow_l2, workspace=ws)
        l2_id = ClassId.parse(out_l2.kind_token)
        assert l2_id.number == 280
        l2_last_before = active_site.session.kind_store.read().get(l2_id).last_picked

        # 新会话模型仍选父词 1 + new.first="写规格"（已存在的活子词 280）：必须命中 280 线程、答续话且不碰词表
        _, out_b = _record(
            active_site,
            "conv-b",
            at(D13, 8, 10),
            "继续完善支付规格书",
            grow_l2,
            workspace=ws,
            verify=Verify(attach=1, reason="同一份支付规格书"),
        )
        assert out_b.kind_token == "s-续话"
        assert out_b.continued_token == str(l2_id)
        assert active_site.session.kind_store.read().get(l2_id).last_picked == l2_last_before
        assert any(
            r["conversation"] == "conv-b"
            and r["stage1_word"] == str(l2_id)
            and r["outcome"] == "attached"
            and r["target_thread_id"] == thread_id_for(t_l2.key)
            for r in _audit_rows(active_site, D13)
        )

        # 2 层复用：新建第 3 层 "写接口规格"（281），新会话选父词 1 + first="写规格" + second="写接口规格" 命中 281 线程
        grow_l3 = Raw(
            json.dumps(
                {
                    "pick": 1,
                    "continues": None,
                    "new": {
                        "first": {"name": "写规格", "definition": "写产品功能规格书"},
                        "second": {"name": "写接口规格", "definition": "写接口字段规格"},
                    },
                },
                ensure_ascii=False,
            )
        )
        t_l3, out_l3 = _record(active_site, "conv-c", at(D13, 8, 20), "起草支付接口规格", grow_l3, workspace=ws)
        l3_id = ClassId.parse(out_l3.kind_token)
        assert l3_id.number == 281
        _, out_d = _record(
            active_site,
            "conv-d",
            at(D13, 8, 30),
            "继续完善支付接口规格",
            grow_l3,
            workspace=ws,
            verify=Verify(attach=1, reason="同一份接口规格"),
        )
        assert out_d.kind_token == "s-续话" and out_d.continued_token == str(l3_id)
        assert any(
            r["conversation"] == "conv-d"
            and r["stage1_word"] == str(l3_id)
            and r["outcome"] == "attached"
            and r["target_thread_id"] == thread_id_for(t_l3.key)
            for r in _audit_rows(active_site, D13)
        )
    finally:
        active_site.close()

    # 3) shadow 模式端到端：预解析出已有子词号，影子审计不漏配
    shadow_site = Site(tmp_path / "shadow", scene=False, behavior={"kinds_cross_session_mode": "shadow"})
    try:
        grow_l2 = Raw(
            json.dumps(
                {
                    "pick": 1,
                    "continues": None,
                    "new": {"first": {"name": "写规格", "definition": "写产品功能规格书"}, "second": None},
                },
                ensure_ascii=False,
            )
        )
        t_sa, out_sa = _record(shadow_site, "conv-sa", at(D13, 9, 0), "起草订单规格书", grow_l2, workspace=ws)
        _, out_sb = _record(
            shadow_site,
            "conv-sb",
            at(D13, 9, 10),
            "继续完善订单规格书",
            grow_l2,
            workspace=ws,
            verify=Verify(attach=1, reason="同一份订单规格书"),
        )
        assert out_sb.kind_token == out_sa.kind_token
        assert any(
            r["conversation"] == "conv-sb"
            and r["stage1_word"] == out_sa.kind_token
            and r["outcome"] == "attached"
            and r["applied"] is False
            and r["target_thread_id"] == thread_id_for(t_sa.key)
            for r in _audit_rows(shadow_site, D13)
        )
    finally:
        shadow_site.close()


# ── BUG-21④：retry(commit=False) -> retried() 不丢影子审计且撤回零泄漏 ─────────


def test_bug21_4_retry_stage_retried_commits_thread_and_shadow_audit_and_withdraw_leaks_nothing(
    tmp_path: Path,
) -> None:
    """经 RetryStage（retry(commit=False) -> reduce -> retried()）补回的轮次正确提交线程且落盘 shadow 审计；
    未落成被 withdraw() 撤回时线程与审计均零泄漏；重复 retried() 幂等不写双条审计。"""

    import time

    from habitus.behavior.retry import RetryReport
    from habitus.model_client import ModelAuthenticationError
    from habitus.runtime.behavior import retry_stage_of

    site = Site(tmp_path, scene=True, behavior={"kinds_cross_session_mode": "shadow"})
    ws = str(tmp_path / "repo-bug21-4")
    try:
        t_a, _ = _record(
            site, "conv-a", at(D13, 9, 0), "帮我写本周项目周报", Word("s-k0002"), workspace=ws, reduce=True
        )

        # 1) conv-b 正常消费时选词遇鉴权错 -> 落 ERROR 进重试堆
        site.router.picks.append(ModelAuthenticationError("auth down"))
        t_b = _turn(site, "conv-b", at(D13, 9, 20), "接着补完本周项目周报", workspace=ws)
        (err_out,) = site.consume(t_b)
        assert err_out.disposition is TurnDisposition.ERROR
        assert not any(r["conversation"] == "conv-b" for r in _audit_rows(site, D13))

        # 恢复熔断，经真实 RetryStage（retry(commit=False) -> reduce -> retried()）补回
        breaker = site.runtime.components.models.chat.breaker
        breaker._monotonic = lambda: time.monotonic() + 86_400.0
        site.router.picks.append(Word("s-k0002"))
        site.router.verifies.append(Verify(attach=1, reason="重试补回的同一份周报"))
        stage = retry_stage_of((site.session,))
        assert stage is not None
        report = asyncio.run(stage.run_once(through=D13))
        assert report == RetryReport(taken=1, recovered=1)
        assert _staged_files(site) == []
        assert any(r["conversation"] == "conv-b" and r["kind"] == "create" for r in _thread_rows(site, D13))
        b_audits = [r for r in _audit_rows(site, D13) if r["conversation"] == "conv-b"]
        assert len(b_audits) == 1
        assert b_audits[0]["mode"] == "shadow"
        assert b_audits[0]["outcome"] == "attached"
        assert b_audits[0]["applied"] is False
        assert b_audits[0]["target_thread_id"] == thread_id_for(t_a.key)
        assert b_audits[0]["reason"] == "重试补回的同一份周报"

        # 重复同步调 retried() 幂等：审计不重复写
        assert site.session.fusion.retried(t_b) is True
        assert len([r for r in _audit_rows(site, D13) if r["conversation"] == "conv-b"]) == 1

        # 2) retry(commit=False) 后被 withdraw() 撤回：线程变更与影子审计均零泄漏
        t_c = _turn(site, "conv-c", at(D13, 9, 30), "未提交被撤回的周报", workspace=ws)
        asyncio.run(site.session.fusion.abandon((t_c,), reason="temporary"))
        site.router.picks.append(Word("s-k0002"))
        site.router.verifies.append(Verify(attach=1, reason="不应落盘的审计"))
        asyncio.run(site.session.fusion.retry(t_c, commit=False))
        # commit=False 在 retried() 前既未提交线程、也未写审计到盘
        assert len(_staged_files(site)) == 1
        assert not any(r["conversation"] == "conv-c" for r in _thread_rows(site, D13))
        assert not any(r["conversation"] == "conv-c" for r in _audit_rows(site, D13))

        site.session.fusion.withdraw(t_c)
        assert _staged_files(site) == []
        assert not any(r["conversation"] == "conv-c" for r in _thread_rows(site, D13))
        assert not any(r["conversation"] == "conv-c" for r in _audit_rows(site, D13))
    finally:
        site.close()
