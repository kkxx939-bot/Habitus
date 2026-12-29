"""提醒"说了"的流水（裁定 129）：``<foresight_root>/<lane>/said/<那一天>.jsonl``，一行一条 JSON（键排序、带版本号），只往后加；
读回时读不出的行（形状、版本、时刻、``day`` 和文件名不一致、半行）另数、不算失败；没有文件是"没有"；不按天清（裁定 130）。"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from habitus.foresight import ForesightError
from habitus.runtime.foresight_said import SAID_SCHEMA, SaidLine, SaidLog

CST = timezone(timedelta(hours=8))
DAY = date(2026, 3, 21)


def at(clock: str, day: date = DAY) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=CST)


def a_line(number: int = 1, *, word: str = "s-k0002", day: date = DAY) -> SaidLine:
    return SaidLine(
        request_id=f"session.{day:%Y%m%d}.{word}.{number}",
        word=word,
        day=day,
        reached_at=at("9:00", day),
        claimed_at=at("9:05", day),
    )


def log_of(tmp_path: Path) -> SaidLog:
    return SaidLog(tmp_path / "foresight" / "session", lane="session")


def test_lines_round_trip_one_json_object_per_line_with_sorted_keys(tmp_path: Path) -> None:
    log = log_of(tmp_path)
    first, second = a_line(1), a_line(1, word="s-k0007")
    log.append(first)
    log.append(second)
    assert log.path(DAY) == tmp_path / "foresight" / "session" / "said" / "2026-03-21.jsonl"
    read = log.read(DAY)
    assert read.lines == (first, second) and read.unreadable == 0 and read.found
    raw = log.path(DAY).read_text(encoding="utf-8").splitlines()
    assert json.loads(raw[0]) == {
        "schema": SAID_SCHEMA,
        "request_id": "session.20260321.s-k0002.1",
        "word": "s-k0002",
        "day": "2026-03-21",
        "reached_at": "2026-03-21T09:00:00+08:00",
        "claimed_at": "2026-03-21T09:05:00+08:00",
    }
    assert list(json.loads(raw[0])) == sorted(json.loads(raw[0]))


def test_no_file_means_nothing_said(tmp_path: Path) -> None:
    read = log_of(tmp_path).read(DAY)
    assert read.lines == () and read.unreadable == 0 and not read.found
    assert not (tmp_path / "foresight").exists()


def test_a_dangling_link_is_unreadable_not_missing(tmp_path: Path) -> None:
    """那一天的文件项在、却是指向不存在处的符号链接：不跟随直接拒收，往上抛 OSError(ELOOP)，不当成"没有"（裁定 130）。"""

    import errno

    log = log_of(tmp_path)
    log.directory.mkdir(parents=True)
    log.path(DAY).symlink_to(tmp_path / "nowhere.jsonl")
    with pytest.raises(OSError) as err:
        log.read(DAY)
    assert err.value.errno == errno.ELOOP


@pytest.mark.parametrize("spoil", ["dangling link", "file"])
def test_a_said_directory_that_is_not_a_directory_is_unreadable_not_missing(tmp_path: Path, spoil: str) -> None:
    """``said/`` 这一项在、却是指向不存在处的链接或一个普通文件：每一天都读不了，往上抛，不当成"没有"（裁定 130）；
    ``said/`` 不存在仍是"没有"。"""

    log = log_of(tmp_path)
    log.root.mkdir(parents=True)
    assert not log.read(DAY).found
    if spoil == "dangling link":
        log.directory.symlink_to(tmp_path / "nowhere")
    else:
        log.directory.write_text("", encoding="utf-8")
    with pytest.raises(OSError):
        log.read(DAY)


@pytest.mark.parametrize(
    "spoil",
    [
        lambda raw: "{坏",
        lambda raw: json.dumps({**raw, "schema": "habitus.said/v0"}),
        lambda raw: json.dumps({key: value for key, value in raw.items() if key != "claimed_at"}),
        lambda raw: json.dumps({**raw, "extra": 1}),
        lambda raw: json.dumps({**raw, "claimed_at": "2026-03-21T09:05:00"}),
        lambda raw: json.dumps({**raw, "reached_at": "不是时刻"}),
        lambda raw: json.dumps({**raw, "word": 7}),
        lambda raw: json.dumps({**raw, "request_id": ""}),
        lambda raw: json.dumps({**raw, "day": "2026-03-22"}),  # 和文件名不一致
        lambda raw: json.dumps([raw]),
    ],
)
def test_unreadable_lines_are_counted_apart_and_the_rest_still_read(tmp_path: Path, spoil) -> None:  # type: ignore[no-untyped-def]
    log = log_of(tmp_path)
    log.append(a_line(1))
    raw = json.loads(log.path(DAY).read_text(encoding="utf-8"))
    with log.path(DAY).open("a", encoding="utf-8") as handle:
        handle.write(spoil(raw) + "\n\n")
    log.append(a_line(1, word="s-k0007"))
    read = log.read(DAY)
    assert [line.word for line in read.lines] == ["s-k0002", "s-k0007"] and read.unreadable == 1


def test_a_half_written_line_spoils_itself_and_the_line_appended_after_it(tmp_path: Path) -> None:
    """盘满之类只写进半行：下一次追加接在半行后面、落在同一行上，两条"说了"都读不出，数进读不出（一个物理行）。"""

    log = log_of(tmp_path)
    log.append(a_line(1))
    whole = log.path(DAY).read_text(encoding="utf-8")
    with log.path(DAY).open("a", encoding="utf-8") as handle:
        handle.write(whole[: len(whole) // 2])
    log.append(a_line(1, word="s-k0007"))
    log.append(a_line(1, word="s-k0009"))
    read = log.read(DAY)
    assert [line.word for line in read.lines] == ["s-k0002", "s-k0009"] and read.unreadable == 1


def test_a_line_checks_its_own_values(tmp_path: Path) -> None:
    with pytest.raises(ForesightError, match="request_id"):
        SaidLine("", "s-k0002", DAY, at("9:00"), at("9:05"))
    with pytest.raises(ForesightError, match="word"):
        SaidLine("e1", "", DAY, at("9:00"), at("9:05"))
    with pytest.raises(ForesightError, match="timezone"):
        SaidLine("e1", "s-k0002", DAY, at("9:00").replace(tzinfo=None), at("9:05"))
    with pytest.raises(ForesightError, match="timezone"):
        SaidLine("e1", "s-k0002", DAY, at("9:00"), at("9:05").replace(tzinfo=None))


def test_duplicate_request_ids_keep_first_line_and_short_write_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import habitus.runtime.foresight_said as module

    log = log_of(tmp_path)
    first = a_line(1)
    second = SaidLine(first.request_id, first.word, first.day, first.reached_at, at("9:20"))
    log.append(first)
    log.append(second)
    read = log.read(DAY)
    assert read.lines == (first,) and read.unreadable == 0

    monkeypatch.setattr(module.os, "write", lambda _fd, data: len(data) // 2)
    with pytest.raises(OSError, match="only"):
        log.append(a_line(2, word="s-k0009"))


def test_torn_line_recovery_and_claimbook_settle_guards_unwritable_claim(tmp_path: Path) -> None:
    """回归 Helium Bugs 8/9 + Codex Block 26：
    1. 崩盘半行残留（无尾换行）后，再次 append_line（SaidLog 与 FeedbackLog 共用）自动补前置换行，新行完整可读；
    2. ClaimBook.settle() 遇到不可写 claim（磁盘满/只读）时不向 sweep() 泄漏 OSError，后续 claim 照常处理。"""

    from habitus.foundation.observability import ObservationStatus
    from habitus.runtime.foresight_claims import Asked, ClaimRecord, OpenRequest, Response
    from habitus.runtime.foresight_feedback import (
        FEEDBACK_SCHEMA,
        ClaimBook,
        FeedbackLog,
        add_response,
        confirm_asked,
    )

    # 1. SaidLog（锁内 heal_tail）与 FeedbackLog 半行残尾自动换行隔离
    log = log_of(tmp_path)
    log.directory.mkdir(parents=True, exist_ok=True)
    log.path(DAY).write_bytes(b'{"schema":"habitus.sa')
    valid_line = a_line(1)
    log.heal_tail(DAY)
    log.append(valid_line)
    read = log.read(DAY)
    assert read.lines == (valid_line,) and read.unreadable == 1

    fb = FeedbackLog(tmp_path, lane="session")
    fb.directory.mkdir(parents=True, exist_ok=True)
    fb.path(DAY).write_bytes(b'{"schema":"habitus.reminder')
    fb.append_missing(
        [
            {
                "schema": FEEDBACK_SCHEMA,
                "event_id": "e_after_torn",
                "event": "responded",
                "request_id": valid_line.request_id,
                "lane": "session",
                "day": DAY.isoformat(),
                "word": valid_line.word,
                "occurred_at": at("9:15").isoformat(),
                "observed_at": at("9:15").isoformat(),
                "polarity": "负",
                "source": "option",
            }
        ]
    )
    assert "e_after_torn" in fb.event_ids(DAY)

    # 2. ClaimBook.settle() 在 write_claim 抛 OSError 时记观测、返回 False，不中断 sweep()
    t = at("9:00")
    req1 = OpenRequest("session.20260302.s-k0001.r1", "s-k0001", "q1", t + timedelta(hours=2), t, 1, DAY, "session", 1, 0.8)
    req2 = OpenRequest("session.20260302.s-k0002.r1", "s-k0002", "q2", t + timedelta(hours=2), t, 1, DAY, "session", 1, 0.8)
    c1, c2 = ClaimRecord(req1, "t"), ClaimRecord(req2, "t")
    confirm_asked(c1, Asked(t, t, "h", "s", "call1", 0, "q1"))
    add_response(c1, Response("ev1", "负", "option", t, t, call_id="call1", question_index=0), host="h", session="s")
    confirm_asked(c2, Asked(t, t, "h", "s", "call2", 0, "q2"))

    class _FlakyStore:
        def __init__(self) -> None:
            self.written: list[str] = []

        def claims(self) -> dict[str, dict[str, object]]:
            from habitus.runtime.foresight_claims import encode_claim

            return {req1.request_id: encode_claim(c1), req2.request_id: encode_claim(c2)}

        def write_claim(self, request_id: str, payload: dict[str, object]) -> None:
            if request_id == req1.request_id:
                raise OSError("disk full")
            self.written.append(request_id)

        def remove_claim(self, request_id: str) -> None:
            return None

    obs: list[tuple[ObservationStatus, str]] = []
    said2 = SaidLog(tmp_path / "book", lane="session")
    book = ClaimBook(_FlakyStore(), {"session": said2}, observe=lambda st, op, _a: obs.append((st, op)))  # type: ignore[arg-type]
    book.sweep(t + timedelta(minutes=1))
    assert any(st is ObservationStatus.FAILURE and op == "settle" for st, op in obs)
    assert req2.request_id in {line.request_id for line in said2.read(DAY).lines}


def test_needs_leading_newline_win32_branch_uses_open_regular_file_for_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """本地跨平台回归：验证 win32 分支经 extended_path 调 windows_api.open_regular_file_for_read（O_BINARY + NOFOLLOW + SHARE_DELETE）。"""

    import os
    import sys
    from types import SimpleNamespace

    import habitus.infrastructure.store.filesystem as fs_pkg
    import habitus.runtime.foresight_said as module

    log = log_of(tmp_path)
    log.directory.mkdir(parents=True, exist_ok=True)
    target = log.path(DAY)
    target.write_bytes(b'{"schema":"torn"')

    opened: list[str] = []

    def _fake_ext(p: object) -> str:
        text = str(p)
        if text.startswith("\\\\?\\"):
            return text
        if text.startswith("\\\\"):
            return "\\\\?\\UNC\\" + text[2:]
        return "\\\\?\\" + text

    def fake_open_regular(ext_path: str) -> int:
        opened.append(ext_path)
        actual = ext_path if os.name == "nt" else ext_path.removeprefix("\\\\?\\")
        return os.open(actual, os.O_RDONLY | getattr(os, "O_BINARY", 0))

    real_lstat = os.lstat

    def fake_lstat(p: object) -> os.stat_result:
        text = str(p)
        actual = text if os.name == "nt" else text.removeprefix("\\\\?\\")
        return real_lstat(actual)

    fake_win = SimpleNamespace(
        extended_path=_fake_ext,
        open_regular_file_for_read=fake_open_regular,
    )
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(module.os, "lstat", fake_lstat)
    monkeypatch.setattr(fs_pkg, "windows_api", fake_win, raising=False)
    monkeypatch.setitem(sys.modules, "habitus.infrastructure.store.filesystem.windows_api", fake_win)

    assert module._needs_leading_newline(log.root, target, label="said lines") is True
    assert opened and opened[-1].startswith("\\\\?\\")
    target.write_bytes(b'{"schema":"complete"}\n')
    assert module._needs_leading_newline(log.root, target, label="said lines") is False


def test_tail_inspection_failure_propagates_and_readable_symlink_cannot_bypass_dedupe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回归 Codex P1 & P2-5：
    1. 残尾文件遇到瞬时读尾 PermissionError 时，_needs_leading_newline 必须上抛而不是返回 False 静默把新行拼烂在残行尾部，
       ClaimBook.settle() 保持未结算并在下一次重试成功后完整落盘；
    2. 目录冒充文件时 _needs_leading_newline 显式拒收；
    3. 存活可读软链含匹配 request_id/event_id 时，SaidLog.read / FeedbackLog._field_values 必须拒收而不被骗过跳过追加。"""

    import habitus.runtime.foresight_said as module
    from habitus.foundation.observability import ObservationStatus
    from habitus.infrastructure.store.filesystem import DurablePathIntegrityError
    from habitus.runtime.foresight_claims import Asked, ClaimRecord, OpenRequest, encode_claim
    from habitus.runtime.foresight_feedback import FEEDBACK_SCHEMA, ClaimBook, FeedbackLog, confirm_asked

    # 1. 残尾 + 一次瞬时 PermissionError：绝不静默拼烂行，重试后成功落盘
    t = at("9:00")
    req = OpenRequest("session.20260321.s-k0002.1", "s-k0002", "q1", t + timedelta(hours=2), t, 1, DAY, "session", 1, 0.8)
    claim = ClaimRecord(req, "tok")
    confirm_asked(claim, Asked(t, t, "h", "s", "call1", 0, "q1"))

    class _MemStore:
        def __init__(self) -> None:
            self.data: dict[str, dict[str, object]] = {req.request_id: encode_claim(claim)}

        def claims(self) -> dict[str, dict[str, object]]:
            return dict(self.data)

        def write_claim(self, request_id: str, payload: dict[str, object]) -> None:
            self.data[request_id] = payload

        def remove_claim(self, request_id: str) -> None:
            self.data.pop(request_id, None)

    said = SaidLog(tmp_path / "retry_said", lane="session")
    said.directory.mkdir(parents=True)
    said.path(DAY).write_bytes(b'{"schema":"habitus.sa')
    obs: list[tuple[ObservationStatus, str]] = []
    book = ClaimBook(_MemStore(), {"session": said}, observe=lambda st, op, _a: obs.append((st, op)))  # type: ignore[arg-type]

    real_open = module._open_regular_read
    fail_once = [True]
    calls = {"n": 0}

    def flaky_open_for_tail(root: Path, path: Path, *, label: str) -> int:
        if label == "said lines":
            calls["n"] += 1
            # 第 1 次是 log.read()，第 2 次是 heal_tail() -> _needs_leading_newline()
            if calls["n"] == 2 and fail_once[0]:
                fail_once[0] = False
                raise PermissionError("transient lock")
        return real_open(root, path, label=label)

    monkeypatch.setattr(module, "_open_regular_read", flaky_open_for_tail)
    assert book.settle(claim) is False
    assert claim.asked is not None and claim.asked.said_projected is False and claim.unsettled() is True
    assert any(st is ObservationStatus.FAILURE and op == "settle" for st, op in obs)
    # 残行原样未污染，新行未丢失
    assert said.path(DAY).read_bytes() == b'{"schema":"habitus.sa'
    # 第二次重试成功，残行被换行隔离，新记录完整可读
    assert book.settle(claim) is True
    assert claim.asked.said_projected is True and claim.unsettled() is False
    after = said.read(DAY)
    assert [line.request_id for line in after.lines] == [req.request_id] and after.unreadable == 1

    # 2. 目录冒充目标文件时 _needs_leading_newline 显式拒收
    dir_log = SaidLog(tmp_path / "dir_case", lane="session")
    dir_log.path(DAY).mkdir(parents=True)
    with pytest.raises(DurablePathIntegrityError):
        module._needs_leading_newline(dir_log.root, dir_log.path(DAY), label="said lines")

    # 3. 存活可读软链含匹配 request_id/event_id：读与去重均拒收，绝不跳过落盘并标为完成
    alias_root = tmp_path / "alias_case"
    outside_said = tmp_path / "outside_said.jsonl"
    outside_said.write_text(
        json.dumps(
            {
                "schema": SAID_SCHEMA,
                "request_id": req.request_id,
                "word": req.kind_token,
                "day": DAY.isoformat(),
                "reached_at": t.isoformat(),
                "claimed_at": t.isoformat(),
            }
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    alias_said = SaidLog(alias_root, lane="session")
    alias_said.directory.mkdir(parents=True)
    alias_said.path(DAY).symlink_to(outside_said)
    with pytest.raises(OSError):
        alias_said.read(DAY)

    outside_fb = tmp_path / "outside_fb.jsonl"
    outside_fb.write_text(
        json.dumps({"schema": FEEDBACK_SCHEMA, "event_id": "ev-spoof", "event": "asked"}) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    alias_fb = FeedbackLog(alias_root, lane="session")
    alias_fb.directory.mkdir(parents=True)
    alias_fb.path(DAY).symlink_to(outside_fb)
    with pytest.raises(OSError):
        alias_fb.event_ids(DAY)

    # 端到端 ClaimBook.settle() 面对含同 request_id 的可读软链必须失败且保持 said_projected=False
    claim2 = ClaimRecord(req, "tok2")
    confirm_asked(claim2, Asked(t, t, "h", "s", "call2", 0, "q1"))
    claim2.pending_events = []
    book2 = ClaimBook(_MemStore(), {"session": alias_said}, observe=lambda *_a: None)
    assert book2.settle(claim2) is False
    assert claim2.asked is not None and claim2.asked.said_projected is False

    # 4. 回归 Codex Round-2 P2-1 & Round-3 P2-1：上级目录（foresight/）或根内目录（said/）为软链时，
    # 即使检查中途遭遇单次瞬时 ENOENT，read_regular_text 与 _needs_leading_newline 也绝不能绕过软链检查读出目标
    from types import SimpleNamespace

    from tests.platform_helpers import call_within_seconds, make_directory_alias

    ext_foresight = tmp_path / "ext_foresight"
    (ext_foresight / "session" / "said").mkdir(parents=True)
    (ext_foresight / "session" / "said" / f"{DAY.isoformat()}.jsonl").write_bytes(outside_said.read_bytes())
    ancestor_link = tmp_path / "linked_foresight"
    make_directory_alias(ancestor_link, ext_foresight)
    ancestor_said = SaidLog(ancestor_link / "session", lane="session")
    with pytest.raises(OSError):
        ancestor_said.read(DAY)

    # 4b. 祖先软链 / 根内软链 / 指向空目录的祖先软链 + 单次瞬时 ENOENT 故障注入（POSIX os.open & win32 os.lstat）
    import sys as _sys

    import habitus.infrastructure.store.filesystem as _fs_pkg

    real_os_open = module.os.open
    real_os_lstat = module.os.lstat

    for target_name, test_log in (
        ("linked_foresight", ancestor_said),
        ("said", None),
    ):
        if test_log is None:
            inner_root = tmp_path / "inner_symlink_root"
            inner_root.mkdir()
            ext_said_dir = tmp_path / "ext_said_dir"
            ext_said_dir.mkdir()
            (ext_said_dir / f"{DAY.isoformat()}.jsonl").write_bytes(outside_said.read_bytes())
            make_directory_alias(inner_root / "said", ext_said_dir)
            test_log = SaidLog(inner_root, lane="session")

        # POSIX 路径：os.open 命中目标段时注入 1 次瞬时 ENOENT，随后确认不得落空也不得读出软链目标
        if _sys.platform != "win32":
            for op_name in ("read", "tail"):
                fired = [False]

                def flaky_open(
                    path_arg: object, flags: int, *args: object, _t: str = target_name, _f: list[bool] = fired, **kwargs: object
                ) -> int:
                    if not _f[0] and str(path_arg) == _t:
                        _f[0] = True
                        raise FileNotFoundError("transient open enoent")
                    return real_os_open(path_arg, flags, *args, **kwargs)  # type: ignore[arg-type]

                with monkeypatch.context() as mp:
                    mp.setattr(module.os, "open", flaky_open)
                    if op_name == "read":
                        with pytest.raises(OSError):
                            test_log.read(DAY)
                    else:
                        with pytest.raises((OSError, DurablePathIntegrityError)):
                            module._needs_leading_newline(test_log.root, test_log.path(DAY), label="said lines")
                assert fired[0] is True

        # Win32 路径（原生 Windows 与 POSIX 模拟均执行）：os.lstat 命中目标段时注入 1 次瞬时 ENOENT，绝不放行给 open_regular_file_for_read
        for op_name in ("read", "tail"):
            fired_win = [False]
            win_opened = [False]

            def flaky_win_lstat(p: object, _t: str = target_name, _f: list[bool] = fired_win) -> object:
                text = str(p)
                actual = text if module.os.name == "nt" else text.removeprefix("\\\\?\\")
                if not _f[0] and Path(actual).name == _t:
                    _f[0] = True
                    raise FileNotFoundError("transient win32 lstat enoent")
                return real_os_lstat(actual)

            def fail_if_opened(_ext: str, _o: list[bool] = win_opened) -> int:
                _o[0] = True
                raise AssertionError("open_regular_file_for_read must not be called through an alias")

            def _fake_ext_path(p: object) -> str:
                raw = str(p)
                if raw.startswith("\\\\?\\"):
                    return raw
                if raw.startswith("\\\\"):
                    return "\\\\?\\UNC\\" + raw[2:]
                return "\\\\?\\" + raw

            fake_win = SimpleNamespace(
                extended_path=_fake_ext_path,
                open_regular_file_for_read=fail_if_opened,
            )
            with monkeypatch.context() as mp:
                mp.setattr(module, "sys", SimpleNamespace(platform="win32"))
                mp.setattr(module.os, "lstat", flaky_win_lstat)
                mp.setattr(_fs_pkg, "windows_api", fake_win, raising=False)
                mp.setitem(_sys.modules, "habitus.infrastructure.store.filesystem.windows_api", fake_win)
                if op_name == "read":
                    with pytest.raises(OSError):
                        test_log.read(DAY)
                else:
                    with pytest.raises((OSError, DurablePathIntegrityError)):
                        module._needs_leading_newline(test_log.root, test_log.path(DAY), label="said lines")
            assert fired_win[0] is True and win_opened[0] is False

    # 指向空目录的祖先软链 + 单次瞬时 ENOENT：read_regular_text 仍必须拒收，绝不误判"无文件"返回 None
    empty_ext = tmp_path / "empty_ext_foresight"
    (empty_ext / "session" / "said").mkdir(parents=True)
    empty_link = tmp_path / "empty_linked_foresight"
    make_directory_alias(empty_link, empty_ext)
    empty_ancestor_said = SaidLog(empty_link / "session", lane="session")
    fired_empty = [False]
    if _sys.platform != "win32":

        def flaky_open_empty(path_arg: object, flags: int, *args: object, **kwargs: object) -> int:
            if not fired_empty[0] and str(path_arg) == "empty_linked_foresight":
                fired_empty[0] = True
                raise FileNotFoundError("transient empty ancestor enoent")
            return real_os_open(path_arg, flags, *args, **kwargs)  # type: ignore[arg-type]

        with monkeypatch.context() as mp:
            mp.setattr(module.os, "open", flaky_open_empty)
            with pytest.raises(OSError):
                empty_ancestor_said.read(DAY)
    else:

        def flaky_lstat_empty(p: object) -> object:
            if not fired_empty[0] and Path(str(p)).name == "empty_linked_foresight":
                fired_empty[0] = True
                raise FileNotFoundError("transient empty ancestor enoent")
            return real_os_lstat(str(p))

        with monkeypatch.context() as mp:
            mp.setattr(module.os, "lstat", flaky_lstat_empty)
            with pytest.raises(OSError):
                empty_ancestor_said.read(DAY)
    assert fired_empty[0] is True

    # 5. 回归 Codex Round-2 P2-2：目标残尾文件仍在盘上却触发瞬时 FileNotFoundError(ENOENT) 时，绝不误当"不存在"静默拼烂
    enoent_said = SaidLog(tmp_path / "enoent_case", lane="session")
    enoent_said.directory.mkdir(parents=True)
    enoent_said.path(DAY).write_bytes(b'{"schema":"habitus.sa')
    claim3 = ClaimRecord(req, "tok3")
    confirm_asked(claim3, Asked(t, t, "h", "s", "call3", 0, "q1"))
    book3 = ClaimBook(_MemStore(), {"session": enoent_said}, observe=lambda *_a: None)
    enoent_calls = {"n": 0}

    def transient_enoent(root: Path, path: Path, *, label: str) -> int:
        if label == "said lines":
            enoent_calls["n"] += 1
            if enoent_calls["n"] == 2:
                raise FileNotFoundError("transient enoent")
        return real_open(root, path, label=label)

    monkeypatch.setattr(module, "_open_regular_read", transient_enoent)
    assert book3.settle(claim3) is False
    assert claim3.asked is not None and claim3.asked.said_projected is False
    assert enoent_said.path(DAY).read_bytes() == b'{"schema":"habitus.sa'
    assert book3.settle(claim3) is True
    recovered = enoent_said.read(DAY)
    assert [line.request_id for line in recovered.lines] == [req.request_id] and recovered.unreadable == 1

    # 5b. 回归 Codex Round-3 P2-2：must_exist=False 直调 heal_tail/read 先遇 ENOENT 且复查 lstat 遇 EIO 时，绝不吞错静默拼烂
    import errno as _errno

    eio_said = SaidLog(tmp_path / "eio_case", lane="session")
    eio_said.directory.mkdir(parents=True)
    eio_said.path(DAY).write_bytes(b'{"schema":"habitus.sa')
    for direct_op in ("heal_tail", "read"):
        lstat_eio_fired = [False]

        def fail_open_enoent(root: Path, path: Path, *, label: str) -> int:
            raise FileNotFoundError(_errno.ENOENT, "transient enoent", str(path))

        def flaky_lstat_eio(p: object, _fired: list[bool] = lstat_eio_fired) -> object:
            if not _fired[0] and str(p).endswith(f"{DAY.isoformat()}.jsonl"):
                _fired[0] = True
                raise OSError(_errno.EIO, "transient i/o error")
            return real_os_lstat(str(p))

        with monkeypatch.context() as mp:
            mp.setattr(module, "_open_regular_read", fail_open_enoent)
            mp.setattr(module.os, "lstat", flaky_lstat_eio)
            with pytest.raises(OSError) as eio_err:
                if direct_op == "heal_tail":
                    eio_said.heal_tail(DAY)
                else:
                    eio_said.read(DAY)
            assert eio_err.value.errno == _errno.EIO
        assert lstat_eio_fired[0] is True
    assert eio_said.path(DAY).read_bytes() == b'{"schema":"habitus.sa'
    claim4 = ClaimRecord(req, "tok4")
    confirm_asked(claim4, Asked(t, t, "h", "s", "call4", 0, "q1"))
    book4 = ClaimBook(_MemStore(), {"session": eio_said}, observe=lambda *_a: None)
    assert book4.settle(claim4) is True
    eio_recovered = eio_said.read(DAY)
    assert [line.request_id for line in eio_recovered.lines] == [req.request_id] and eio_recovered.unreadable == 1

    # 6. 回归 Codex Round-2 P2-3 & Round-3 P3：POSIX 无写端 FIFO 必须带 O_NONBLOCK 立即拒收（且绝不把 TimeoutError 当通过）
    import os

    if hasattr(os, "mkfifo"):
        fifo_said = SaidLog(tmp_path / "fifo_case", lane="session")
        fifo_said.directory.mkdir(parents=True)
        os.mkfifo(fifo_said.path(DAY))
        with pytest.raises(OSError) as fifo_read_err:
            call_within_seconds(2.0, lambda: fifo_said.read(DAY))
        assert not isinstance(fifo_read_err.value, TimeoutError)
        assert fifo_read_err.value.errno == _errno.EINVAL
        with pytest.raises(DurablePathIntegrityError):
            call_within_seconds(
                2.0, lambda: module._needs_leading_newline(fifo_said.root, fifo_said.path(DAY), label="said lines")
            )


def test_round4_regressions_repeated_enoent_no_post_reject_probe_fd_leak_and_win32_long_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回归 Codex Round-4 全部 4 项：
    1. [P2-1] 同一轮已读到残尾文件后，残尾检查连续遭遇 2 次 ENOENT，SaidLog 与 FeedbackLog 结算均中止并保留原残尾，重试后完整恢复；
    2. [P2-2] 词法越界、祖先软链、叶软链（悬空/存活）拒绝后，绝不再次调用 lstat/stat 跟随或探测边界外路径；
    3. [P3-1] POSIX 父目录 dir_fd 关闭失败时，已打开的叶文件 FD 必须回收，不泄漏；
    4. [P3-2] Windows 290+ 字符普通祖先目录不调 _ismount，超长别名祖先经扩展路径调用 _ismount。"""

    import errno
    import os
    import stat as _stat
    import sys
    from types import SimpleNamespace

    import habitus.infrastructure.store.filesystem as fs_pkg
    import habitus.runtime.foresight_said as module
    from habitus.runtime.foresight_claims import Asked, ClaimRecord, OpenRequest, encode_claim
    from habitus.runtime.foresight_feedback import ClaimBook, confirm_asked
    from tests.platform_helpers import make_directory_alias

    # 1. [P2-1] 连续 ENOENT：SaidLog 与 FeedbackLog 均因 must_exist=True 拒绝结算、保留残尾、重试恢复
    t = at("9:00")
    req = OpenRequest("session.20260321.s-k0002.r4", "s-k0002", "q1", t + timedelta(hours=2), t, 1, DAY, "session", 1, 0.8)

    class _MemStore:
        def __init__(self, c: ClaimRecord) -> None:
            self.data: dict[str, dict[str, object]] = {c.request.request_id: encode_claim(c)}

        def claims(self) -> dict[str, dict[str, object]]:
            return dict(self.data)

        def write_claim(self, request_id: str, payload: dict[str, object]) -> None:
            self.data[request_id] = payload

        def remove_claim(self, request_id: str) -> None:
            self.data.pop(request_id, None)

    real_open_reg = module._open_regular_read
    real_lstat = module.os.lstat

    # 1a. SaidLog：log.read() 读到残尾后，heal_tail 遇到连续 ENOENT（open + lstat 全报 ENOENT）
    said_dir = tmp_path / "r4_said"
    said = SaidLog(said_dir, lane="session")
    said.directory.mkdir(parents=True)
    said.path(DAY).write_bytes(b'{"schema":"habitus.sa')
    claim_s = ClaimRecord(req, "tok_s")
    confirm_asked(claim_s, Asked(t, t, "h", "s", "call_s", 0, "q1"))
    claim_s.pending_events = []
    book_s = ClaimBook(_MemStore(claim_s), {"session": said}, observe=lambda *_a: None)
    said_calls = {"n": 0}

    def repeated_enoent_said(root: Path, path: Path, *, label: str) -> int:
        if label == "said lines":
            said_calls["n"] += 1
            if said_calls["n"] == 2:
                raise FileNotFoundError(errno.ENOENT, "first enoent", str(path))
        return real_open_reg(root, path, label=label)

    def repeated_enoent_lstat(p: object) -> os.stat_result:
        if said_calls["n"] == 2:
            raise FileNotFoundError(errno.ENOENT, "second enoent", str(p))
        return real_lstat(str(p))

    with monkeypatch.context() as mp:
        mp.setattr(module, "_open_regular_read", repeated_enoent_said)
        mp.setattr(module.os, "lstat", repeated_enoent_lstat)
        assert book_s.settle(claim_s) is False
        assert claim_s.asked is not None and claim_s.asked.said_projected is False
        assert said.path(DAY).read_bytes() == b'{"schema":"habitus.sa'
    assert book_s.settle(claim_s) is True
    got_s = said.read(DAY)
    assert [line.request_id for line in got_s.lines] == [req.request_id] and got_s.unreadable == 1

    # 1b. FeedbackLog：event_ids() 读到残尾后，append_line(heal_tail=True, must_exist=True) 遇连续 ENOENT
    fb_root = tmp_path / "r4_fb"
    said_fb = SaidLog(fb_root, lane="session")
    claim_f = ClaimRecord(req, "tok_f")
    confirm_asked(claim_f, Asked(t, t, "h", "s", "call_f", 0, "q1"))
    book_f = ClaimBook(_MemStore(claim_f), {"session": said_fb}, observe=lambda *_a: None)
    fb_log = book_f.feedback["session"]
    fb_log.directory.mkdir(parents=True)
    fb_log.path(DAY).write_bytes(b'{"schema":"habitus.reminder')
    fb_calls = {"n": 0}

    def repeated_enoent_fb(root: Path, path: Path, *, label: str) -> int:
        if label == "reminder events":
            fb_calls["n"] += 1
            if fb_calls["n"] == 2:
                raise FileNotFoundError(errno.ENOENT, "first fb enoent", str(path))
        return real_open_reg(root, path, label=label)

    def repeated_enoent_fb_lstat(p: object) -> os.stat_result:
        if fb_calls["n"] == 2:
            raise FileNotFoundError(errno.ENOENT, "second fb enoent", str(p))
        return real_lstat(str(p))

    with monkeypatch.context() as mp:
        mp.setattr(module, "_open_regular_read", repeated_enoent_fb)
        mp.setattr(module.os, "lstat", repeated_enoent_fb_lstat)
        assert book_f.settle(claim_f) is False
        assert len(claim_f.pending_events) == 1
        assert fb_log.path(DAY).read_bytes() == b'{"schema":"habitus.reminder'
    assert book_f.settle(claim_f) is True
    assert f"{req.request_id}:asked" in fb_log.event_ids(DAY)

    # 2. [P2-2] 越界、祖先软链、叶软链（悬空与存活）拒绝后均不再触发任何 lstat/stat 探测
    outside = tmp_path / "outside_secret.jsonl"
    outside.write_text("secret\n", encoding="utf-8", newline="\n")
    inner_root = tmp_path / "probe_root"
    (inner_root / "said").mkdir(parents=True)
    dangling_leaf = inner_root / "said" / "dangling.jsonl"
    dangling_leaf.symlink_to(tmp_path / "no_such_target.jsonl")
    alive_leaf = inner_root / "said" / "alive.jsonl"
    alive_leaf.symlink_to(outside)
    ext_dir = tmp_path / "probe_ext"
    (ext_dir / "session" / "said").mkdir(parents=True)
    (ext_dir / "session" / "said" / "2026-03-21.jsonl").write_text("x\n", encoding="utf-8", newline="\n")
    anc_link = tmp_path / "probe_anc_link"
    make_directory_alias(anc_link, ext_dir)

    stat_calls: list[str] = []
    lstat_calls: list[str] = []
    real_stat = module.os.stat

    def spy_stat(p: object, *args: object, **kwargs: object) -> os.stat_result:
        stat_calls.append(str(p))
        return real_stat(p, *args, **kwargs)  # type: ignore[arg-type]

    def spy_lstat(p: object, *args: object, **kwargs: object) -> os.stat_result:
        lstat_calls.append(str(p))
        return real_lstat(p, *args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as mp:
        mp.setattr(module.os, "stat", spy_stat)
        mp.setattr(module.os, "lstat", spy_lstat)
        # 2a. 词法越界：零 stat、零 lstat
        with pytest.raises(OSError):
            module.read_regular_text(inner_root, outside, label="said lines")
        assert stat_calls == [] and lstat_calls == []
        # 2b. 悬空叶软链、存活叶软链、祖先软链：零 stat；POSIX 上亦零 lstat
        for r, target in (
            (inner_root, dangling_leaf),
            (inner_root, alive_leaf),
            (anc_link / "session", anc_link / "session" / "said" / "2026-03-21.jsonl"),
        ):
            with pytest.raises(OSError):
                module.read_regular_text(r, target, label="said lines")
        assert stat_calls == []
        if sys.platform != "win32":
            assert lstat_calls == []

    # 3. [P3-1] POSIX 父目录 dir_fd 关闭抛出 EIO 时，已打开的叶文件 FD 必须立即关闭，无泄漏
    if sys.platform != "win32":
        fd_said = SaidLog(tmp_path / "fd_leak_case", lane="session")
        fd_said.directory.mkdir(parents=True)
        fd_said.path(DAY).write_bytes(b'{"a":1}\n')
        real_open = module.os.open
        real_close = module.os.close
        for mode_name in ("read", "tail"):
            tracked_leaf_fd: list[int] = []
            fail_next_close = [False]

            def spy_open(
                p: object,
                flags: int,
                *args: object,
                _tracked: list[int] = tracked_leaf_fd,
                _fail: list[bool] = fail_next_close,
                **kwargs: object,
            ) -> int:
                fd = real_open(p, flags, *args, **kwargs)  # type: ignore[arg-type]
                if str(p) == f"{DAY.isoformat()}.jsonl":
                    _tracked.append(fd)
                    _fail[0] = True
                return fd

            def flaky_close(
                fd: int,
                _tracked: list[int] = tracked_leaf_fd,
                _fail: list[bool] = fail_next_close,
            ) -> None:
                if _fail[0] and fd not in _tracked:
                    _fail[0] = False
                    real_close(fd)
                    raise OSError(errno.EIO, "parent dir close failed")
                real_close(fd)

            with monkeypatch.context() as mp:
                mp.setattr(module.os, "open", spy_open)
                mp.setattr(module.os, "close", flaky_close)
                with pytest.raises(OSError) as close_err:
                    if mode_name == "read":
                        fd_said.read(DAY)
                    else:
                        module._needs_leading_newline(fd_said.root, fd_said.path(DAY), label="said lines")
                assert close_err.value.errno == errno.EIO
            assert len(tracked_leaf_fd) == 1
            with pytest.raises(OSError) as badf_err:
                os.fstat(tracked_leaf_fd[0])
            assert badf_err.value.errno == errno.EBADF

    # 4. [P3-2] Windows 超长普通祖先目录不调卷查询，超长别名祖先用 \\?\ 扩展路径查卷并拒收
    long_base = tmp_path / ("d" * 60) / ("e" * 60) / ("f" * 60) / ("g" * 60)
    long_root = long_base / "session"
    long_target = long_root / "said" / f"{DAY.isoformat()}.jsonl"
    assert len(str(long_base)) >= 248

    def _fake_ext_win(p: object) -> str:
        raw = str(p)
        if raw.startswith("\\\\?\\"):
            return raw
        if raw.startswith("\\\\"):
            return "\\\\?\\UNC\\" + raw[2:]
        return "\\\\?\\" + raw

    vol_seen: list[str] = []
    dir_stat = SimpleNamespace(st_mode=_stat.S_IFDIR | 0o700, st_file_attributes=0, st_reparse_tag=0)
    alias_stat = SimpleNamespace(
        st_mode=_stat.S_IFLNK | 0o777,
        st_file_attributes=0x400,
        st_reparse_tag=0xA0000003,
    )

    def fake_getvol_reject(p: str) -> str:
        vol_seen.append(p)
        return "\\\\?\\C:\\"

    fake_win_api = SimpleNamespace(
        extended_path=_fake_ext_win,
        open_regular_file_for_read=lambda _p: (_ for _ in ()).throw(FileNotFoundError(errno.ENOENT, "missing", _p)),
    )
    with monkeypatch.context() as mp:
        import ntpath as _ntpath

        import habitus.infrastructure.store.filesystem.path_safety as ps_mod

        mp.setattr(module, "sys", SimpleNamespace(platform="win32"))
        mp.setattr(ps_mod, "sys", SimpleNamespace(platform="win32"))
        mp.setattr(_ntpath, "_getvolumepathname", fake_getvol_reject, raising=False)
        mp.setattr(fs_pkg, "windows_api", fake_win_api, raising=False)
        mp.setitem(sys.modules, "habitus.infrastructure.store.filesystem.windows_api", fake_win_api)
        # 4a. 普通超长目录（全部非别名）：绝不发起卷查询
        mp.setattr(
            module,
            "_lstat_or_missing",
            lambda p: None if str(p).endswith(".jsonl") else dir_stat,
        )
        assert module.read_regular_text(long_root, long_target, label="said lines") is None
        assert vol_seen == []
        # 4b. 超长别名祖先：必须经 \\?\ 扩展路径查卷并拒收
        mp.setattr(
            module,
            "_lstat_or_missing",
            lambda p: alias_stat if p.name == "g" * 60 else dir_stat,
        )
        with pytest.raises(OSError) as win_alias_err:
            module.read_regular_text(long_root, long_target, label="said lines")
        assert win_alias_err.value.errno == errno.ELOOP
        assert vol_seen and vol_seen[-1].startswith("\\\\?\\")


def test_round5_regressions_all_read_enoent_guard_and_win32_extended_volume_mounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回归 Codex Round-5 & Round-6：
    1. [P2-1] 首次读取 + 复查 + 残尾检查全遇 ENOENT（仅注入读取层，不污染 Windows 写入层 os.lstat），
       落盘阶段 append_regular_bytes(require_empty=True) 实际打开目标后触发 FileExistsError 中止结算、
       绝不把新行拼进残尾，观测记录确为 FileExistsError，恢复后重试完整落盘；直调 append_line(heal_tail=True) 同理。
    2. [P2-2 / P3-1] 基础设施层 path_safety.is_windows_volume_mount 统一读写双方判定：短路径、短扩展路径、
       301 字符普通长路径、305 字符扩展长路径上的合法卷挂载点在读取（foresight_said）与追加（windows_file）
       两侧全部一致放行，非挂载联接与边界根自身双侧拒收，普通超长目录零卷查询。"""

    import errno
    import importlib.util
    import ntpath
    import stat as _stat
    import sys
    from pathlib import PureWindowsPath
    from types import SimpleNamespace

    import habitus.infrastructure.store.filesystem as fs_pkg
    import habitus.infrastructure.store.filesystem.path_safety as ps_mod
    import habitus.runtime.foresight_said as module
    from habitus.foundation.observability import ObservationStatus
    from habitus.infrastructure.store.filesystem import DurablePathIntegrityError
    from habitus.runtime.foresight_claims import Asked, ClaimRecord, OpenRequest, encode_claim
    from habitus.runtime.foresight_feedback import ClaimBook, confirm_asked

    # 1. [P2-1] 仅向读取层注入持续 ENOENT（绝不替换进程全局 os.lstat），确保 Windows 与 POSIX 均真实命中原子 require_empty 守卫
    torn = b'{"schema":"incom'
    t = at("9:00")
    req = OpenRequest("session.20260321.s-k0002.r5", "s-k0002", "q1", t + timedelta(hours=2), t, 1, DAY, "session", 1, 0.8)

    class _MemStore:
        def __init__(self, c: ClaimRecord) -> None:
            self.data: dict[str, dict[str, object]] = {c.request.request_id: encode_claim(c)}

        def claims(self) -> dict[str, dict[str, object]]:
            return dict(self.data)

        def write_claim(self, request_id: str, payload: dict[str, object]) -> None:
            self.data[request_id] = payload

        def remove_claim(self, request_id: str) -> None:
            self.data.pop(request_id, None)

    def always_enoent_open(root: Path, path: Path, *, label: str) -> int:
        raise FileNotFoundError(errno.ENOENT, "injected open enoent", str(path))

    def read_layer_missing(_p: Path) -> None:
        return None

    # 1a. SaidLog 全阶段读 ENOENT：settle 返回 False、观测错误确为 FileExistsError、残尾未改、重试恢复
    said = SaidLog(tmp_path / "r5_said", lane="session")
    said.directory.mkdir(parents=True)
    said.path(DAY).write_bytes(torn)
    claim_s = ClaimRecord(req, "tok_s")
    confirm_asked(claim_s, Asked(t, t, "h", "s", "call_s", 0, "q1"))
    claim_s.pending_events = []
    obs_s: list[tuple[ObservationStatus, str, dict[str, object]]] = []
    book_s = ClaimBook(
        _MemStore(claim_s),
        {"session": said},
        observe=lambda st, op, attrs: obs_s.append((st, op, dict(attrs))),
    )
    with monkeypatch.context() as mp:
        mp.setattr(module, "_open_regular_read", always_enoent_open)
        mp.setattr(module, "_lstat_or_missing", read_layer_missing)
        assert book_s.settle(claim_s) is False
        assert claim_s.asked is not None and claim_s.asked.said_projected is False
        assert claim_s.unsettled() is True
        assert obs_s[-1] == (ObservationStatus.FAILURE, "settle", {"error": "FileExistsError"})
        assert said.path(DAY).read_bytes() == torn
    assert book_s.settle(claim_s) is True
    assert claim_s.unsettled() is False
    got_s = said.read(DAY)
    assert [line.request_id for line in got_s.lines] == [req.request_id] and got_s.unreadable == 1

    # 1b. FeedbackLog 全阶段读 ENOENT：观测错误确为 FileExistsError、保留 pending_events 与残尾、重试恢复
    said_fb = SaidLog(tmp_path / "r5_fb", lane="session")
    claim_f = ClaimRecord(req, "tok_f")
    confirm_asked(claim_f, Asked(t, t, "h", "s", "call_f", 0, "q1"))
    obs_f: list[tuple[ObservationStatus, str, dict[str, object]]] = []
    book_f = ClaimBook(
        _MemStore(claim_f),
        {"session": said_fb},
        observe=lambda st, op, attrs: obs_f.append((st, op, dict(attrs))),
    )
    fb_log = book_f.feedback["session"]
    fb_log.directory.mkdir(parents=True)
    fb_log.path(DAY).write_bytes(torn)
    with monkeypatch.context() as mp:
        mp.setattr(module, "_open_regular_read", always_enoent_open)
        mp.setattr(module, "_lstat_or_missing", read_layer_missing)
        assert book_f.settle(claim_f) is False
        assert len(claim_f.pending_events) == 1
        assert claim_f.unsettled() is True
        assert obs_f[-1] == (ObservationStatus.FAILURE, "settle", {"error": "FileExistsError"})
        assert fb_log.path(DAY).read_bytes() == torn
    assert book_f.settle(claim_f) is True
    assert claim_f.unsettled() is False
    assert f"{req.request_id}:asked" in fb_log.event_ids(DAY)

    # 1c. 直调 append_line(heal_tail=True) 在 _inspect_tail 遭遇连续 ENOENT 时必须命中原子守卫抛 FileExistsError
    direct_root = tmp_path / "r5_direct"
    direct_path = direct_root / "said" / f"{DAY.isoformat()}.jsonl"
    direct_path.parent.mkdir(parents=True)
    direct_path.write_bytes(torn)
    with monkeypatch.context() as mp:
        mp.setattr(module, "_open_regular_read", always_enoent_open)
        mp.setattr(module, "_lstat_or_missing", read_layer_missing)
        with pytest.raises(FileExistsError):
            module.append_line(direct_root, direct_path, b'{"ok":1}\n', label="said lines", heal_tail=True)
    assert direct_path.read_bytes() == torn

    # 2. [P2-2 / P3-1] Windows 读写双侧卷挂载点一致性：覆盖短、短扩展、301B 普通长、305B 扩展长 4 组路径
    def _fake_ext(p: object) -> str:
        raw = str(p).replace("/", "\\")
        if raw.startswith("\\\\?\\"):
            return raw
        if raw.startswith("\\\\"):
            return "\\\\?\\UNC\\" + raw[2:]
        return "\\\\?\\" + raw

    fake_win_api = SimpleNamespace(
        extended_path=_fake_ext,
        create_owner_only_directory=lambda _p: (_ for _ in ()).throw(FileExistsError()),
        open_regular_file_for_read=lambda _p: (_ for _ in ()).throw(FileNotFoundError(errno.ENOENT, "missing", _p)),
        open_regular_file_for_append=lambda _p: -1,
    )
    dir_stat = SimpleNamespace(st_mode=_stat.S_IFDIR | 0o700, st_file_attributes=0, st_reparse_tag=0)
    mount_alias_stat = SimpleNamespace(
        st_mode=_stat.S_IFDIR | 0o700,
        st_file_attributes=0x400,
        st_reparse_tag=0xA0000003,
    )

    short_mount = "C:\\mnt"
    short_ext_mount = "\\\\?\\C:\\mnt"
    long_prefix = "C:\\" + "\\".join("p" * 58 for _ in range(5))
    long_mount = f"{long_prefix}\\mnt"
    long_ext_mount = f"\\\\?\\{long_mount}"
    assert len(long_mount) >= 295 and len(long_ext_mount) >= 299

    with monkeypatch.context() as mp:
        mp.setattr(module, "sys", SimpleNamespace(platform="win32"))
        mp.setattr(ps_mod, "sys", SimpleNamespace(platform="win32"))
        mp.setattr(fs_pkg, "windows_api", fake_win_api, raising=False)
        mp.setitem(sys.modules, "habitus.infrastructure.store.filesystem.windows_api", fake_win_api)

        def _cpython_getvol(p: str, *, is_mount: bool, seen: list[str] | None = None) -> str:
            """按 CPython posixmodule.c（buflen = Py_MAX(len(p), 260)）与微软 GetVolumePathNameW 契约模拟：
            - 未带 \\\\?\\ 且 >=260 字符报 ENAMETOOLONG；
            - 缓冲区够长（len(root)+1 <= buflen）返回带尾反斜杠卷根；
            - 缓冲区恰好少 1 字符（len(root) == buflen）省略尾反斜杠返回；
            - 缓冲区少 2+ 字符直接报错（回归 Codex Round-7 P2-1）。"""

            if not p.startswith("\\\\?\\") and len(p) >= 260:
                raise OSError(errno.ENAMETOOLONG, "path too long", p)
            if seen is not None:
                seen.append(p)
            buflen = max(len(p), 260)
            target_root = (p.rstrip("\\") + "\\") if is_mount else "\\\\?\\C:\\"
            if len(target_root) + 1 <= buflen:
                return target_root
            if len(target_root) == buflen:
                return target_root.rstrip("\\")
            raise OSError(errno.ENAMETOOLONG, "buffer too small for GetVolumePathNameW", p)

        for candidate_str in (short_mount, short_ext_mount, long_mount, long_ext_mount):
            seen_vol_queries: list[str] = []

            mp.setattr(
                ntpath,
                "_getvolumepathname",
                lambda p, _s=seen_vol_queries: _cpython_getvol(p, is_mount=True, seen=_s),
                raising=False,
            )
            assert module._is_allowed_win_mount(Path(candidate_str), is_strict_ancestor=True) is True
            assert len(seen_vol_queries) == 1
            if candidate_str.startswith("\\\\?\\") or len(candidate_str) >= 248:
                assert seen_vol_queries[0].startswith("\\\\?\\") and seen_vol_queries[0].endswith("\\")
            assert module._is_allowed_win_mount(Path(candidate_str), is_strict_ancestor=False) is False

            seen_vol_queries.clear()
            mp.setattr(
                ntpath,
                "_getvolumepathname",
                lambda p, _s=seen_vol_queries: _cpython_getvol(p, is_mount=False, seen=_s),
                raising=False,
            )
            assert module._is_allowed_win_mount(Path(candidate_str), is_strict_ancestor=True) is False
            assert len(seen_vol_queries) == 1
            if candidate_str.startswith("\\\\?\\") or len(candidate_str) >= 248:
                assert seen_vol_queries[0].startswith("\\\\?\\") and seen_vol_queries[0].endswith("\\")

        # UNC 路径（含正斜杠与扩展 UNC 形态，回归 Round-7 P3-1）直接拒收且零卷查询
        unc_queries: list[str] = []
        mp.setattr(ntpath, "_getvolumepathname", lambda p: (unc_queries.append(p), p)[1], raising=False)
        for unc_sample in (
            "\\\\server\\share",
            "//server/share",
            "//?/UNC/server/share/",
            "\\\\?\\UNC\\server\\share\\sub",
        ):
            assert ps_mod.is_windows_volume_mount(unc_sample) is False
        assert unc_queries == []

        # 读写双侧端到端一致性：加载真实 windows_file.py，按 CPython 真实缓冲区限制对比 4 组挂载祖先的读写放行与拒收
        assert fs_pkg.__file__ is not None
        wf_path = Path(fs_pkg.__file__).resolve().parent / "durable_io" / "windows_file.py"
        with monkeypatch.context() as wf_mp:
            if sys.platform == "win32":
                import habitus.infrastructure.store.filesystem.durable_io.windows_file as wf_mod
            else:
                wf_mp.setattr(sys, "platform", "win32")
                spec = importlib.util.spec_from_file_location("_test_windows_file_parity", wf_path)
                assert spec is not None and spec.loader is not None
                wf_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(wf_mod)

            class _SimWinPath(PureWindowsPath):
                def expanduser(self) -> _SimWinPath:
                    return self

                def absolute(self) -> _SimWinPath:
                    return self

                def resolve(self) -> _SimWinPath:
                    return self

            for mount_str in (short_mount, short_ext_mount, long_mount, long_ext_mount):
                mount_norm = mount_str.removeprefix("\\\\?\\").casefold()
                boundary_p = _SimWinPath(f"{mount_str}\\session")
                target_p = boundary_p / "said" / f"{DAY.isoformat()}.jsonl"
                file_stat = SimpleNamespace(
                    st_mode=_stat.S_IFREG | 0o600, st_size=16, st_file_attributes=0, st_reparse_tag=0
                )

                def sim_lstat(p: object, _m: str = mount_norm, _f: object = file_stat) -> object:
                    norm = str(p).replace("/", "\\").removeprefix("\\\\?\\").rstrip("\\").casefold()
                    if norm.endswith(".jsonl"):
                        return _f
                    if norm == _m:
                        return mount_alias_stat
                    return dir_stat

                opened_for_append: list[str] = []

                def sim_open_append(ext_p: str, _log: list[str] = opened_for_append) -> int:
                    _log.append(ext_p)
                    return 777

                def sim_fstat(_fd: int, _f: object = file_stat) -> object:
                    return _f

                wf_mp.setattr(wf_mod, "Path", _SimWinPath)
                wf_mp.setattr(wf_mod, "_lstat", lambda p, _ls=sim_lstat: _ls(_fake_ext(p)))
                wf_mp.setattr(wf_mod, "_try_restrict_directory", lambda _p: None)
                wf_mp.setattr(
                    wf_mod,
                    "windows_api",
                    SimpleNamespace(
                        extended_path=_fake_ext,
                        create_owner_only_directory=lambda _p: (_ for _ in ()).throw(FileExistsError()),
                        open_regular_file_for_append=sim_open_append,
                    ),
                )
                wf_mp.setattr(wf_mod, "require_safe_artifact_path", lambda _r, p, *, label: p)
                wf_mp.setattr(wf_mod.os, "fstat", sim_fstat)
                wf_mp.setattr(wf_mod.os, "close", lambda _fd: None)
                wf_mp.setattr(ps_mod, "is_path_alias", lambda _p: False)
                wf_mp.setattr(wf_mod, "is_path_alias", lambda _p: False)

                # 合法卷挂载点（含真实 CPython 缓冲区限制）：读取与写入均放行，append 到达原子守卫抛 FileExistsError
                wf_mp.setattr(
                    ntpath, "_getvolumepathname", lambda p: _cpython_getvol(p, is_mount=True), raising=False
                )
                wf_mod._walk_boundary(boundary_p, create=False)
                opened_for_append.clear()
                with pytest.raises(FileExistsError):
                    wf_mod.append_regular_bytes(
                        target_p, b'{"x":1}\n', artifact_root=boundary_p, label="said lines", require_empty=True
                    )
                assert len(opened_for_append) == 1 and opened_for_append[0].startswith("\\\\?\\")

                # 普通联接（非挂载点）：写入 _walk_boundary 与 append_regular_bytes 均拒收且绝不打开目标文件
                wf_mp.setattr(
                    ntpath, "_getvolumepathname", lambda p: _cpython_getvol(p, is_mount=False), raising=False
                )
                opened_for_append.clear()
                with pytest.raises(DurablePathIntegrityError):
                    wf_mod._walk_boundary(boundary_p, create=False)
                with pytest.raises(DurablePathIntegrityError):
                    wf_mod.append_regular_bytes(
                        target_p, b'{"x":1}\n', artifact_root=boundary_p, label="said lines", require_empty=True
                    )
                assert opened_for_append == []

                # 边界根自身即挂载点：写入 _walk_boundary 同样拒收（仅严格上级放行）
                wf_mp.setattr(
                    ntpath, "_getvolumepathname", lambda p: _cpython_getvol(p, is_mount=True), raising=False
                )
                with pytest.raises(DurablePathIntegrityError):
                    wf_mod._walk_boundary(_SimWinPath(mount_str), create=False)

        # 端到端 read_regular_text：300+ 字符合法挂载祖先（真实缓冲区限制）放行，300+ 字符普通目录零卷查询
        long_anc_dir = tmp_path / ("m" * 60) / ("n" * 60) / ("o" * 60) / ("q" * 60)
        e2e_root = long_anc_dir / "session"
        e2e_target = e2e_root / "said" / f"{DAY.isoformat()}.jsonl"
        assert len(str(long_anc_dir)) >= 248

        e2e_queries: list[str] = []
        mp.setattr(
            ntpath,
            "_getvolumepathname",
            lambda p: _cpython_getvol(p, is_mount=True, seen=e2e_queries),
            raising=False,
        )
        mp.setattr(
            module,
            "_lstat_or_missing",
            lambda p: None if str(p).endswith(".jsonl") else dir_stat,
        )
        assert module.read_regular_text(e2e_root, e2e_target, label="said lines") is None
        assert e2e_queries == []
        mp.setattr(
            module,
            "_lstat_or_missing",
            lambda p: (
                None
                if str(p).endswith(".jsonl")
                else (mount_alias_stat if p.name == "q" * 60 else dir_stat)
            ),
        )
        assert module.read_regular_text(e2e_root, e2e_target, label="said lines") is None
        assert len(e2e_queries) == 2 and all(q.startswith("\\\\?\\") and q.endswith("\\") for q in e2e_queries)


def test_read_and_tail_exception_contracts_for_permission_dir_and_junction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回归 Windows 移除 BACKUP_SEMANTICS 后的异常契约：
    1. _open_regular_read 抛 PermissionError / IsADirectoryError / DurablePathIntegrityError 时，
       read_regular_text 与 _needs_leading_newline（must_exist=False/True）分别维持精确异常契约；
    2. 真实叶目录联接（make_directory_alias）与无权限文件（deny_all_access）在双平台均按契约拒收。"""

    import errno
    import os
    import sys

    import habitus.runtime.foresight_said as module
    from habitus.infrastructure.store.filesystem import DurablePathIntegrityError, restrict_file_to_owner
    from tests.platform_helpers import deny_all_access, make_directory_alias

    log = log_of(tmp_path)
    target = log.path(DAY)

    # 1. 参数化异常契约核对
    perm = PermissionError(errno.EACCES, "denied", str(target))
    with monkeypatch.context() as mp:
        mp.setattr(module, "_open_regular_read", lambda *_a, **_kw: (_ for _ in ()).throw(perm))
        with pytest.raises(PermissionError) as r_err:
            module.read_regular_text(log.root, target, label="said lines")
        assert r_err.value is perm
        for must_exist in (False, True):
            with pytest.raises(PermissionError) as t_err:
                module._needs_leading_newline(log.root, target, label="said lines", must_exist=must_exist)
            assert t_err.value is perm

    is_dir = IsADirectoryError(errno.EISDIR, "is dir", str(target))
    with monkeypatch.context() as mp:
        mp.setattr(module, "_open_regular_read", lambda *_a, **_kw: (_ for _ in ()).throw(is_dir))
        with pytest.raises(IsADirectoryError) as r_dir:
            module.read_regular_text(log.root, target, label="said lines")
        assert r_dir.value is is_dir
        for must_exist in (False, True):
            with pytest.raises(DurablePathIntegrityError):
                module._needs_leading_newline(log.root, target, label="said lines", must_exist=must_exist)

    integrity = DurablePathIntegrityError("alias rejected")
    with monkeypatch.context() as mp:
        mp.setattr(module, "_open_regular_read", lambda *_a, **_kw: (_ for _ in ()).throw(integrity))
        with pytest.raises(OSError) as r_int:
            module.read_regular_text(log.root, target, label="said lines")
        assert r_int.value.errno == errno.ELOOP
        for must_exist in (False, True):
            with pytest.raises(DurablePathIntegrityError) as t_int:
                module._needs_leading_newline(log.root, target, label="said lines", must_exist=must_exist)
            assert t_int.value is integrity

    # 2. 真实目录联接作为叶目标：read_regular_text -> ELOOP，_needs_leading_newline -> DurablePathIntegrityError
    junc_log = SaidLog(tmp_path / "leaf_junc_case", lane="session")
    junc_log.directory.mkdir(parents=True)
    ext_dir = tmp_path / "ext_junc_target"
    ext_dir.mkdir()
    make_directory_alias(junc_log.path(DAY), ext_dir)
    with pytest.raises(OSError) as j_read:
        junc_log.read(DAY)
    assert j_read.value.errno == errno.ELOOP
    with pytest.raises(DurablePathIntegrityError):
        module._needs_leading_newline(junc_log.root, junc_log.path(DAY), label="said lines")

    # 3. 真实无权限普通文件（POSIX 非 root 与 Windows 全账号含管理员）：read 与 tail 均抛 PermissionError
    if sys.platform == "win32" or os.geteuid() != 0:
        locked_log = SaidLog(tmp_path / "locked_case", lane="session")
        locked_log.append(a_line(1))
        locked = locked_log.path(DAY)
        deny_all_access(locked)
        try:
            with pytest.raises(PermissionError):
                locked_log.read(DAY)
            with pytest.raises(PermissionError):
                module._needs_leading_newline(locked_log.root, locked, label="said lines")
        finally:
            restrict_file_to_owner(locked)
