from __future__ import annotations

import pytest

from habitus.foundation.redaction import redact_secrets, redact_sensitive_text


def test_redaction_keeps_cause_after_path() -> None:
    assert redact_sensitive_text("failed to open /tmp/x.json: permission denied") == (
        "failed to open [PATH]: permission denied"
    )


def test_redaction_keeps_text_between_multiple_paths() -> None:
    redacted = redact_sensitive_text('copy /Users/Alice Smith/a.txt: denied; moved "/srv/b c/d.txt" ok')

    assert redacted == 'copy [PATH]: denied; moved "[PATH]" ok'


@pytest.mark.parametrize(
    "path",
    [
        r"C:\Users\Alice Smith\secret.txt",
        "C:/Users/Alice Smith/secret.txt",
        r"\\server\Private Share\Alice Smith\secret.txt",
        r"\Users\Alice Smith\secret.txt",
        r"C:Users\Alice Smith\secret.txt",
        "//server/share/Alice Smith/secret.txt",
        "file://server/share/Alice Smith/secret.txt",
        "smb://server/Alice Smith/secret.txt",
    ],
)
def test_redaction_keeps_cause_after_windows_and_network_paths(path: str) -> None:
    redacted = redact_sensitive_text(f"failed at {path}: access denied")

    assert redacted == "failed at [PATH]: access denied"


def test_redaction_keeps_last_line_of_multiline_traceback() -> None:
    traceback_text = (
        "Traceback (most recent call last):\n"
        '  File "/Users/alice/project/habitus/app.py", line 10, in lifespan\n'
        "    await runtime.start()\n"
        '  File "/Users/alice/project/habitus/client.py", line 42, in start\n'
        '    raise RuntimeError("provider check failed: 401 Unauthorized")\n'
        "RuntimeError: provider check failed: 401 Unauthorized"
    )

    redacted = redact_sensitive_text(traceback_text)

    assert "/Users/alice" not in redacted
    assert 'File "[PATH]", line 42, in start' in redacted
    assert redacted.endswith("RuntimeError: provider check failed: 401 Unauthorized")


def test_redaction_still_hides_secrets_split_across_lines() -> None:
    redacted = redact_sensitive_text("Authorization: Bearer\n  secret-value\napi_key:\n  sk-private")

    assert "secret-value" not in redacted
    assert "sk-private" not in redacted


def test_redaction_ends_an_unquoted_path_at_the_end_of_its_line() -> None:
    """路径逐行识别：行尾的路径不吞下一行（下一行常是真正的报错）。"""

    redacted = redact_sensitive_text("cannot open /Users/alice/notes.txt\nPermissionError denied")

    assert redacted == "cannot open [PATH] PermissionError denied"


@pytest.mark.parametrize("name", ["api_key", "api-key", "apikey", "authorization", "password", "secret", "token"])
def test_redaction_hides_named_secret_values(name: str) -> None:
    redacted = redact_sensitive_text(f"connect failed {name}=hunter2-value; retry")

    assert redacted == f"connect failed {name}=[REDACTED]; retry"


@pytest.mark.parametrize(
    "echoed",
    [
        "The security token[AKLTabc123XYZ] included in the request is invalid.",
        "The AccessKey[AKLTabc123XYZ] is not valid",
        "access_key_id [AKLTabc123XYZ] was rejected",
        "secret key[AKLTabc123XYZ] mismatch",
    ],
)
def test_a_credential_echoed_in_brackets_by_a_cloud_error_is_hidden(echoed: str) -> None:
    """云服务 401 回包把被拒的凭据夹在方括号里（例如 ``security token[…]``）：日志与启动失败那一行都去掉它。"""

    for redact in (redact_secrets, redact_sensitive_text):
        redacted = redact(f"provider request failed: 401 InvalidAccessKey: {echoed}")
        assert "AKLTabc123XYZ" not in redacted
        assert "[REDACTED]" in redacted
        assert redacted.startswith("provider request failed: 401 InvalidAccessKey: ")


def test_redact_secrets_keeps_paths_and_layout() -> None:
    """只清凭据的那一种给本机终端看：路径与换行原样留着。"""

    assert redact_secrets("lock /tmp/a b/http.lock held; api_key=sk-x\nnext") == "lock /tmp/a b/http.lock held; api_key=[REDACTED]\nnext"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("密钥是sk-bff31c8581df478187656abcd。", "密钥是[REDACTED]。"),
        (r"prefix\nsk-bff31c8581df478187656abcd", r"prefix\n[REDACTED]"),
        (r"prefix\tsk-bff31c8581df478187656abcd", r"prefix\t[REDACTED]"),
        (r"prefix\bsk-bff31c8581df478187656abcd", r"prefix\b[REDACTED]"),
        (r"prefix\fsk-bff31c8581df478187656abcd", r"prefix\f[REDACTED]"),
        (r"prefix\u662fsk-bff31c8581df478187656abcd", r"prefix\u662f[REDACTED]"),
        ("task-abcdefghijklmnopqrstu", "task-abcdefghijklmnopqrstu"),
    ],
)
def test_redact_secrets_catches_chinese_adjacent_and_escaped_control_prefixes(raw: str, expected: str) -> None:
    assert redact_secrets(raw) == expected


@pytest.mark.parametrize(
    "token",
    [
        "ark-71e28876-20e7-4a4b-9f3c-0123456789ab",
        "gho_abcdefghijklmnopqrstuvwxyz0123456789",
        "ghs_abcdefghijklmnopqrstuvwxyz0123456789",
        "AKIAIOSFODNN7EXAMPLE",
        "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe",
        "hf_abcdefghijklmnopqrstuvwxyz123456",
        "glpat-abcdefghijklmnopqrst",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N",
    ],
)
def test_redact_secrets_covers_cloud_and_jwt_prefixes(token: str) -> None:
    assert redact_secrets(f"凭据:{token} end") == "凭据:[REDACTED] end"


def test_redact_secrets_masks_pem_variants_without_swallowing_adjacent_json_keys() -> None:
    pem_body = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7"
    full = f'{{"key":"-----BEGIN PRIVATE KEY-----\\n{pem_body}\\n-----END PRIVATE KEY-----","file_path":"/repo/a.py"}}'
    unclosed = f'{{"key":"-----BEGIN RSA PRIVATE KEY-----\\n{pem_body}","file_path":"/repo/b.py"}}'
    orphan = f"{pem_body}\n-----END PRIVATE KEY-----\nnext_key=ok"

    for sample, kept in ((full, '"/repo/a.py"'), (unclosed, '"/repo/b.py"'), (orphan, "next_key=ok")):
        cleaned = redact_secrets(sample)
        assert pem_body not in cleaned
        assert "PRIVATE KEY" not in cleaned
        assert "[REDACTED]" in cleaned
        assert kept in cleaned


def test_foundation_redaction_never_imports_behavior() -> None:
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[3] / "habitus" / "foundation" / "redaction.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("habitus.behavior")
        elif isinstance(node, ast.Import):
            assert all(not alias.name.startswith("habitus.behavior") for alias in node.names)
