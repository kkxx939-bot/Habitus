"""预测不等换代（2026-11-16）：原来守换代余量（``预期.md`` D2、C10）。裁定 121 删了那一拍、水位与余量，余量与水位那几条随之删掉；
留下"预测层没有新增的键"这一条，字段集跟着改成删掉四个键以后的样子。
"""

from __future__ import annotations

import dataclasses

from habitus.config.foresight import ForesightConfig
from tests.integration.test_runtime_assembly import REPOSITORY_ROOT

#: ``ForesightConfig`` 的全部字段（D2：没有新增的键；旧预测层那些键已删，预测重做片 2a；半衰期预测重做片 2b 删；那一拍的四个键
#: 裁定 121 删）。
FIELDS = {
    "doing_now_minutes",
    "enabled",
    "outlet_claim_limit",
    "outlet_lease_minutes",
    "store",
}
def _example_foresight_keys() -> dict[str, str]:
    """``example.yaml`` 里注释掉的 ``foresight:`` 那一组的顶层键 → 那一行的值（含注释）。"""

    lines = (REPOSITORY_ROOT / "habitus" / "config" / "example.yaml").read_text(encoding="utf-8").splitlines()
    start = lines.index("# foresight:")
    found: dict[str, str] = {}
    for line in lines[start + 1 :]:
        if not line.startswith("#   "):
            if line.startswith("#     "):
                continue
            break
        if line.startswith("#     "):
            continue
        key, _, rest = line[4:].partition(":")
        found[key.strip()] = rest.strip()
    return found


def test_d2_no_foresight_key_was_added() -> None:
    assert {item.name for item in dataclasses.fields(ForesightConfig)} == FIELDS
    assert set(_example_foresight_keys()) == FIELDS
