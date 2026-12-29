from __future__ import annotations

import dataclasses

from habitus.config.foresight import ForesightConfig
from tests.integration.test_runtime_assembly import REPOSITORY_ROOT

FIELDS = {
    "doing_now_minutes",
    "enabled",
    "outlet_claim_limit",
    "outlet_lease_minutes",
    "store",
}
def _example_foresight_keys() -> dict[str, str]:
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
