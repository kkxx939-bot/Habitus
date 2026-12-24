"""选词 1a 确定性去噪头尾摘录与脱敏顺序测试。

覆盖：
- ``head_tail_excerpt`` 纯头尾裁剪边界（``<= 0``、``<= len``、``<= 12``、``> 12``，不跑任何正则）；
- ``extract_clean_excerpt`` 噪声行、围栏代码块、引用文件 dump 截断、纯附件/日志兜底绝不泄漏 dump（整段以 dump
  开头返回空串）、只整行跳过纯进度行而混合行保留人话、行内图片标记 / 进度条 / shell 提示符清洗；
- Codex 反例回归：头尾拼成 ``100%|…| 2/2`` 在 ``v2`` 展示走 ``head_tail_excerpt`` 不被二次清洗破坏（含写盘 200 字裁剪
  本身拼出这一段的情形）；
- 旧 ``v1`` 盘上含噪声的摘录在展示时仍自动清洗；
- 经 ``SessionLane`` 多行指令第 2 行含密钥：脱敏在摘录之前，密钥不进 ``PickTurnLog`` 也不进选词提示词；
- ``_said(material)`` 行首分节识别，正文内出现「助手调用：」等字样不误截断。
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path

from habitus.behavior.fusion.lanes.session.redaction import REDACTED
from habitus.behavior.kinds.pick.excerpt import (
    extract_clean_excerpt,
    format_d2_current,
    format_hot_earlier_turn,
    head_tail_excerpt,
    smart_clean_excerpt,
)
from habitus.behavior.kinds.pick.picker import _said
from habitus.runtime.pick_records import PICK_TURN_SCHEMA_V1
from tests.unit.word_pick.site import Site, Word, at, record_lines

DAY = date(2026, 4, 13)


# ── head_tail_excerpt 纯裁剪 ─────────────────────────────────────────────────


def test_head_tail_excerpt_boundaries_and_no_regex() -> None:
    assert head_tail_excerpt("", 60) == ""
    assert head_tail_excerpt("写周报", 0) == ""
    assert head_tail_excerpt("写周报", -5) == ""
    assert head_tail_excerpt("写周报", 60) == "写周报"
    assert head_tail_excerpt("一二三四五六七八九十甲乙丙", 12) == "一二三四五六七八九十甲乙"
    assert head_tail_excerpt("一二三四五六七八九十甲乙丙", 4) == "一二三四"

    text = "甲" * 40 + "乙" * 40 + "丙" * 40
    cut = head_tail_excerpt(text, 60)
    assert len(cut) == 60
    assert cut == f"{text[:36]}…{text[-23:]}"

    # 纯裁剪绝不跑正则：即使文本含图片标记或进度条形状也原样保留
    verbatim = "[Image: source: /tmp/a.png] 100%|…| 2/2 保留原样"
    assert head_tail_excerpt(verbatim, 60) == verbatim


# ── extract_clean_excerpt 噪声过滤、代码块、dump 截断与兜底 ───────────────────


def test_extract_clean_excerpt_strips_noise_lines_fences_and_ref_dump() -> None:
    raw = "\n".join(
        [
            "[Image: source: /tmp/screenshot.png]",
            "Epoch 1: 42%|████████  | 42/100 [00:10<00:13]",
            "Traceback (most recent call last):",
            '  File "/app/service.py", line 88, in handle',
            "    at processTicks (node:internal/process/task_queues:95:5)",
            "/Users/alice/project/src/main.py",
            r"C:\Users\alice\project\main.py",
            "https://example.com/logs/12345",
            "------",
            "======",
            "```python",
            "def noisy_code():",
            "    return '不要进摘录'",
            "```",
            "帮我修一下登录接口超时的问题",
            "顺便把单元测试补齐",
            "--- Content from referenced files ---",
            "这里是被引用文件的秘密正文，绝不能进入摘录",
        ]
    )
    excerpt = extract_clean_excerpt(raw, 200)
    assert excerpt == "帮我修一下登录接口超时的问题 顺便把单元测试补齐"
    assert "noisy_code" not in excerpt
    assert "被引用文件" not in excerpt


def test_extract_clean_excerpt_inline_cleaning_for_image_progress_and_shell_prompt() -> None:
    raw = "\n".join(
        [
            "[Image: source: /tmp/ui.png] 帮我看看这张图里的报错",
            "下载进度50%|████| 5/10 [00:01<00:01] 为什么一直卡住",
            "再检查一下 50%|█| 5/10 这步状态",
            "(venv) alice@dev-box:~/workspace/habitus$ pytest tests/unit/word_pick",
        ]
    )
    excerpt = extract_clean_excerpt(raw, 200)
    assert excerpt == "帮我看看这张图里的报错 下载进度 为什么一直卡住 再检查一下 这步状态 pytest tests/unit/word_pick"


def test_extract_clean_excerpt_pure_noise_fallback_never_leaks_ref_dump() -> None:
    raw = "\n".join(
        [
            "[Image: source: /tmp/only-attachment.png]",
            "```log",
            "ERROR: connection reset by peer",
            "```",
            "--- Content from referenced files ---",
            "DUMP_SECRET_CONTENT_MUST_NOT_LEAK",
        ]
    )
    excerpt = extract_clean_excerpt(raw, 200)
    assert "only-attachment.png" in excerpt
    assert "connection reset by peer" in excerpt
    assert "DUMP_SECRET_CONTENT_MUST_NOT_LEAK" not in excerpt


def test_extract_clean_excerpt_starts_with_ref_dump_returns_empty_without_leaking_dump() -> None:
    raw = "--- Content from referenced files ---\n文件第一行内容\n文件第二行内容"
    assert extract_clean_excerpt(raw, 30) == ""
    assert extract_clean_excerpt("  \n" + raw, 200) == ""


def test_extract_clean_excerpt_drops_only_pure_progress_lines_and_keeps_words_on_mixed_lines() -> None:
    assert extract_clean_excerpt("Epoch 1: 42%|████████  | 42/100 [00:10<00:13]\n帮我看看训练", 200) == "帮我看看训练"
    assert extract_clean_excerpt("  50%|████| 5/10  \n训练卡住了", 200) == "训练卡住了"
    mixed = "帮我排查为什么卡在 50%|████| 5/10\n并给出修复方案"
    assert extract_clean_excerpt(mixed, 200) == "帮我排查为什么卡在 并给出修复方案"
    assert extract_clean_excerpt("Downloading: 100%|████| 10/10\n继续下载", 200) == "继续下载"
    # 冒号前是英文正文或非进度词（如 Investigate:）时不整行跳过，行内只抹进度条本身
    assert extract_clean_excerpt("Investigate: 50%|████| 5/10\n保留下一行", 200) == "Investigate: 保留下一行"
    assert extract_clean_excerpt("Please investigate: 50%|████| 5/10", 200) == "Please investigate:"
    assert extract_clean_excerpt("Please investigate: 50%|████| 5/10\n帮我看看训练", 200) == (
        "Please investigate: 帮我看看训练"
    )


# ── Codex 反例回归：v2 展示不二次清洗 ────────────────────────────────────────


def test_v2_display_uses_pure_head_tail_so_joined_ellipsis_is_not_corrupted(tmp_path: Path) -> None:
    """写盘时保留的 ``100%| ... | ... | 2/2`` 经 60 字头尾裁剪会拼出 ``100%|…| 2/2``；
    ``v2`` 展示走 ``head_tail_excerpt`` 不二次清洗，避免把合法内容当行内进度条抹掉。"""

    # 前半段末尾落到 "100%|"（恰好第 36 字），后半段开头落到 "| 2/2"（恰好倒数第 23 字），中间夹 "|" 避开写盘一轮的进度条正则
    head_part = "请核对本周测试覆盖率统计结果达到100%|"
    middle_part = "模块甲完成度正常|模块乙完成度正常|模块丙完成度正常|模块丁完成度正常"
    tail_part = "| 2/2项全部通过验收并且整理成报告发给我了"
    assert len(head_part) == 21 and len(tail_part) == 23
    raw = f"{'请' * 15}{head_part}{middle_part}{tail_part}"
    stored = extract_clean_excerpt(raw, 200)
    assert stored == raw  # 一轮写盘未触发误杀
    expected_shown = head_tail_excerpt(stored, 60)
    assert "100%|…| 2/2" in expected_shown
    # 若错误地对已裁剪文本二次跑 extract_clean_excerpt，则会把 "100%|…| 2/2" 当进度条删掉
    assert "100%|…| 2/2" not in extract_clean_excerpt(expected_shown, 60)

    site = Site(tmp_path)
    try:
        site.record("conv-codex", at(DAY, 9), raw, Word("s-k0002"))
        site.record("conv-codex", at(DAY, 9, 10), "帮我再复核一下周报", Word("s-k0002"))
        (line,) = record_lines(site.router.texts("pick")[-1])
        assert f"他说「{expected_shown}」" in line
    finally:
        site.close()


def test_v2_display_keeps_a_progress_shape_that_the_200_char_write_cut_itself_produced(tmp_path: Path) -> None:
    """原话超过 200 字：写盘的 200 字头尾裁剪本身拼出 ``100%|…| 2/2``，盘上 ``v2`` 摘录就含这一段；展示若对它再跑
    ``extract_clean_excerpt`` 会把它当进度条抹掉，``head_tail_excerpt`` 则完整保留。给看的字数设成 200（不超过存的），
    否则这一段落在给看的头尾之外、两种展示分不出来。"""

    # 200 字裁剪留前 123 字、后 76 字：前半末尾是 "100%|"，后半开头是 "| 2/2"，中间夹 "|" 避开写盘一轮的进度条正则
    head_part = "请" * 102 + "请核对本周测试覆盖率统计结果达到100%|"
    middle_part = "模块甲完成度正常|模块乙完成度正常|模块丙完成度正常|模块丁完成度正常"
    tail_part = "| 2/2项全部通过验收并且整理成报告发给我了" + "谢" * 53
    assert len(head_part) == 123 and len(tail_part) == 76
    raw = f"{head_part}{middle_part}{tail_part}"
    assert len(raw) > 200
    assert extract_clean_excerpt(raw, len(raw)) == raw  # 写盘一轮的清洗不误杀
    stored = extract_clean_excerpt(raw, 200)
    assert stored == f"{head_part}…{tail_part}"
    assert "100%|…| 2/2" in stored
    assert head_tail_excerpt(stored, 200) == stored
    assert "100%|…| 2/2" not in extract_clean_excerpt(stored, 200)

    site = Site(tmp_path, behavior={"kinds_said_shown_chars": 200})
    try:
        site.record("conv-cut", at(DAY, 9), raw, Word("s-k0002"))
        (log_path,) = (tmp_path / "data" / "behavior" / "session" / "pick_turns").iterdir()
        assert json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])["said"] == stored
        site.record("conv-cut", at(DAY, 9, 10), "帮我再复核一下周报", Word("s-k0002"))
        (line,) = record_lines(site.router.texts("pick")[-1])
        assert f"他说「{stored}」" in line
        assert "100%|…| 2/2" in line
    finally:
        site.close()


# ── 旧 v1 盘上噪声行在展示时仍自动清洗 ───────────────────────────────────────


def test_legacy_v1_noisy_line_on_disk_is_cleaned_on_display(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        site.record("conv-v1", at(DAY, 9), "占位原话", Word("s-k0002"))
        (log_path,) = (tmp_path / "data" / "behavior" / "session" / "pick_turns").iterdir()
        noisy_v1 = {
            "schema": PICK_TURN_SCHEMA_V1,
            "at": at(DAY, 9).isoformat(),
            "conversation": "conv-v1",
            "said": "[Image: source: /tmp/a.png]\n(venv) dev@mac:~/app$ 帮我排查构建脚本报错",
        }
        log_path.write_text(json.dumps(noisy_v1, ensure_ascii=False) + "\n", encoding="utf-8")

        site.record("conv-v1", at(DAY, 9, 10), "继续排查", Word("s-k0002"))
        (line,) = record_lines(site.router.texts("pick")[-1])
        assert "他说「帮我排查构建脚本报错」" in line
        assert "[Image:" not in line and "dev@mac" not in line
    finally:
        site.close()


# ── SessionLane 多行指令：先脱敏后摘录，密钥不落盘也不进选词提示词 ──────────────


def test_session_lane_redacts_multiline_secret_before_excerpting(tmp_path: Path) -> None:
    secret = "sk-live-secret1234567890abcdef9999"
    # 故意把密钥放在第 2 行并且长度接近截断边界，验证先抹密钥后摘录（连前半截前缀都不会漏出）
    multiline = "\n".join(
        [
            "[Image: source: /tmp/auth.png]",
            f"帮我排查线上鉴权报错，当前配置是 {secret} 请顺便核对环境变量",
            "```bash",
            f"export API_KEY={secret}",
            "```",
        ]
    )
    site = Site(tmp_path, behavior={"kinds_said_stored_chars": 80, "kinds_said_shown_chars": 40})
    try:
        site.record("conv-sec", at(DAY, 10), multiline, Word("s-k0005"))
        (log_path,) = (tmp_path / "data" / "behavior" / "session" / "pick_turns").iterdir()
        disk_text = log_path.read_text(encoding="utf-8")
        assert secret not in disk_text and "sk-live-" not in disk_text
        assert REDACTED in disk_text and "帮我排查线上鉴权报错" in disk_text

        site.record("conv-sec", at(DAY, 10, 5), "把鉴权修复结论写成报告", Word("s-k0005"))
        prompt_text = site.router.texts("pick")[-1]
        assert secret not in prompt_text and "sk-live-" not in prompt_text
        (line,) = record_lines(prompt_text)
        assert "帮我排查线上鉴权报错" in line
    finally:
        site.close()


# ── _said(material) 行首分节识别 ─────────────────────────────────────────────


def test_said_extracts_multiline_instruction_and_stops_only_at_line_start_section_headers(tmp_path: Path) -> None:
    material = "\n".join(
        [
            "他说：请核对下面几条日志规则",
            "正文里提到 助手调用：read_file 和 助手最后说：ok 不应截断",
            "第三行仍是人的指令",
            "助手调用：",
            "  - bash pytest",
            "助手最后说：已经检查完成。",
        ]
    )
    assert _said(material) == "\n".join(
        [
            "请核对下面几条日志规则",
            "正文里提到 助手调用：read_file 和 助手最后说：ok 不应截断",
            "第三行仍是人的指令",
        ]
    )

    for header in ("助手干活时他又说（按先后）：", "助手中途说：", "助手调用：", "助手最后说：完成"):
        sample = f"他说：第一行\n第二行\n{header}\n不该被包含"
        assert _said(sample) == "第一行\n第二行"

    # 行首分节头后面紧跟内容（如「助手调用：pytest」）同样截断；正文中间出现的不截断
    for header in ("助手干活时他又说（按先后）：顺便看下", "助手中途说：我先读文件", "助手调用：pytest"):
        sample = f"他说：第一行\n正文里提到 助手调用：read_file\n{header}\n不该被包含"
        assert _said(sample) == "第一行\n正文里提到 助手调用：read_file"

    # 直接调用 WordPicker.pick_turn（未传 instruction）走 _said(material) 兜底并去噪落盘
    site = Site(tmp_path)
    try:
        site.router.picks.append(Word("s-k0005"))
        asyncio.run(site.session.picker.pick_turn(conversation="conv-direct", at=at(DAY, 11), material=material))
        (log_path,) = (tmp_path / "data" / "behavior" / "session" / "pick_turns").iterdir()
        row = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
        assert "正文里提到 助手调用：read_file" in row["said"]
        assert "第三行仍是人的指令" in row["said"]
        assert "bash pytest" not in row["said"]
        assert "已经检查完成" not in row["said"]
    finally:
        site.close()


# ── BUG-09 (A3)：门控、代码/报错证据回填、1600 无悬崖与冷热一致 ────────────────


def test_smart_clean_excerpt_preserves_short_code_error_across_clean_noisy_and_over_budget() -> None:
    core = "帮我看下这段报错：\n```python\nsrc/auth/login.py:42 KeyError: 'user_id'\n```"
    noisy = f"<ide_opened_file>The user opened /app/src/auth/login.py</ide_opened_file>\n{core}"

    # 干净短轮：保留代码与报错核心
    clean_short = smart_clean_excerpt(core, 200)
    assert "src/auth/login.py:42" in clean_short and "KeyError: 'user_id'" in clean_short

    # 带脏壳短代码/报错轮：剥壳并回填路径与报错核心
    noisy_cleaned = smart_clean_excerpt(noisy, 200)
    assert "<ide_opened_file>" not in noisy_cleaned
    assert "src/auth/login.py:42" in noisy_cleaned and "KeyError: 'user_id'" in noisy_cleaned

    # 超预算时仍保报错尾核心且严格 <= budget
    tight = smart_clean_excerpt(noisy, 50)
    assert len(tight) <= 50 and "KeyError: 'user_id'" in tight

    # 纯 ref-dump 开头返回空串
    assert smart_clean_excerpt("--- Content from referenced files ---\nsecret body", 200) == ""


def test_format_d2_current_has_no_1600_cliff_on_clean_long_code_opener() -> None:
    prefix = "请排查认证模块登录失败的问题：\n```python\n# file: src/auth/login.py\n"
    suffix = "\nraise KeyError('user_id')\n```\n请定位根因并给出修复方案。"
    clean_short = prefix + "x = 1\n" * 20 + suffix
    assert len(clean_short) < 1600
    assert format_d2_current(clean_short, 1600) == clean_short  # 干净短轮原样无损

    # 1,601+ 字干净长首轮直接头尾裁剪，绝不因过 1,600 阈值就剃光代码块
    pad_len = 1601 - len(prefix) - len(suffix)
    clean_long = prefix + ("a" * pad_len) + suffix
    assert len(clean_long) == 1601
    shown = format_d2_current(clean_long, 1600)
    assert len(shown) == 1600
    assert "src/auth/login.py" in shown and "KeyError('user_id')" in shown

    # 含脏壳 + dump 时剥壳、截断 dump 并回填报错核心
    noisy = (
        "<ide_opened_file>opened /repo/a.py</ide_opened_file>\n"
        "帮我查下报错：\n```python\nsrc/auth/login.py:42 KeyError: 'user_id'\n```\n"
        "--- Content from referenced files ---\nDUMP_SHOULD_NOT_LEAK"
    )
    cleaned = format_d2_current(noisy, 1600)
    assert "<ide_opened_file>" not in cleaned and "DUMP_SHOULD_NOT_LEAK" not in cleaned
    assert "src/auth/login.py:42" in cleaned and "KeyError: 'user_id'" in cleaned


def test_format_hot_earlier_turn_and_v2_disk_keep_code_error_consistent(tmp_path: Path) -> None:
    core = "帮我看下这段报错：\n```python\nsrc/auth/login.py:42 KeyError: 'user_id'\n```"
    clean_mat = f"他说：{core}\n助手最后说：已定位到 session 缺失。"
    assert format_hot_earlier_turn(clean_mat, 600) == clean_mat

    noisy_mat = f"他说：<ide_opened_file>/repo/a.py</ide_opened_file>\n{core}\n助手调用：\n  - bash pytest\n助手最后说：已定位。"
    hot = format_hot_earlier_turn(noisy_mat, 600)
    assert len(hot) <= 600
    assert "<ide_opened_file>" not in hot
    assert "src/auth/login.py:42" in hot and "KeyError: 'user_id'" in hot
    assert "助手最后说：已定位。" in hot

    # 经 Site 写盘（v2）再加载，热/冷口径一致保住路径与报错核心
    site = Site(tmp_path)
    try:
        site.record("conv-a3", at(DAY, 11), f"<ide_opened_file>/repo/a.py</ide_opened_file>\n{core}", Word("s-k0005"))
        (log_path,) = (tmp_path / "data" / "behavior" / "session" / "pick_turns").iterdir()
        stored = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])["said"]
        assert "<ide_opened_file>" not in stored
        assert "src/auth/login.py:42" in stored and "KeyError: 'user_id'" in stored
    finally:
        site.close()


def test_format_hot_earlier_turn_preserves_multiline_interjection_body_and_strips_multiline_shell() -> None:
    """BUG-09 (A3) 复审回归：多行插话不得按单行切碎，防止末条改口退化为残余围栏或闭合标签。"""

    long_instr = "先帮我核对整个模块接口与数据库迁移方案 " + ("说明" * 200)
    fenced_mat = (
        f"他说：{long_instr}\n"
        "助手干活时他又说（按先后）：\n"
        "  - 等等，还是报错：\n"
        "```python\n"
        "src/auth.py:42 ValueError: bad\n"
        "```\n"
        "助手最后说：我再检查一下。"
    )
    hot_fenced = format_hot_earlier_turn(fenced_mat, 600)
    assert len(hot_fenced) <= 600
    assert "末条改口：```" not in hot_fenced
    assert "ValueError: bad" in hot_fenced

    shell_mat = (
        f"他说：{long_instr}\n"
        "助手干活时他又说（按先后）：\n"
        "  - 改用方案 B\n"
        "<system-reminder>\n"
        "injected host reminder text\n"
        "</system-reminder>\n"
        "助手最后说：好的，切换方案 B。"
    )
    hot_shell = format_hot_earlier_turn(shell_mat, 600)
    assert len(hot_shell) <= 600
    assert "</system-reminder>" not in hot_shell
    assert "injected host reminder text" not in hot_shell
    assert "末条改口：改用方案 B" in hot_shell
