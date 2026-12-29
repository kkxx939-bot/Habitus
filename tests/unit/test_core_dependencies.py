from __future__ import annotations

import re
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

REQUIRED = {
    "tzdata": "Windows 没有系统 IANA 时区库，habitus/config/locale.py 构造时就调 ZoneInfo",
    "truststore": "network.trust_store: system 读操作系统证书库",
    "certifi": "network.trust_store: bundled 直接用它（habitus/foundation/network.py）",
    "tzlocal": "habitus-server init 检测系统时区，Windows 上把注册表时区名换成 IANA 名",
}


def test_core_runtime_packages_are_direct_dependencies() -> None:
    declared = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["dependencies"]
    names = {re.split(r"[\s<>=!~;\[]", item, maxsplit=1)[0].casefold() for item in declared}
    missing = {name: reason for name, reason in REQUIRED.items() if name not in names}
    assert not missing, f"pyproject.toml dependencies 缺少：{missing}"
