from __future__ import annotations

import re
from pathlib import Path

_SECTION = re.compile(r"^#? ?(?P<name>[a-z_]+):\s*(#.*)?$")
_KEY = re.compile(r"^#?(?P<indent> +)(?P<key>[a-z_][a-z0-9_]*):\s*(?P<value>[^\s#][^#]*?)?\s*(#.*)?$")


def listed_keys(path: Path) -> dict[tuple[str, str], str]:
    found: dict[tuple[str, str], str] = {}
    section: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        head = _SECTION.match(line)
        if head is not None and not line.startswith(("#  ", "  ")):
            section = head["name"]
            continue
        match = _KEY.match(line)
        if match is None or section is None:
            continue
        indent = len(match["indent"])
        if line.startswith("#"):
            indent -= 1
        if indent != 2 or not match["value"]:
            continue
        found[(section, match["key"])] = match["value"].strip()
    return found


BASELINE_EXAMPLE = Path(__file__).with_name("baseline_example.yaml.txt")


RETIRED_BEHAVIOR_KEYS: dict[str, object] = {
    "kinds_recurrence_min_count": 2,
    "kinds_recurrence_min_days": 2,
    "kinds_max_pending": 5000,
    "kinds_nightly_max_new": 200,
    "kinds_recall_per_entry": 3,
    "kinds_revision_weekday": 2,
    "kinds_merge_evidence_runs": 2,
    "kinds_cooldown_days": 14,
    "kinds_max_changes_per_revision": 3,
    "kinds_anchors_per_class": 8,
    "kinds_max_anchor_pull": 0.02,
    "kinds_revision_samples_per_class": 8,
    "kinds_revision_window_days": 120,
    "kinds_grouping_min_members": 6,
    "kinds_grouping_batch_size": 60,
    "kinds_sample_max_steps": 4,
}


def added_keys(path: Path) -> dict[tuple[str, str], str]:
    before = listed_keys(BASELINE_EXAMPLE)
    return {item: value for item, value in listed_keys(path).items() if item not in before}


__all__ = ["BASELINE_EXAMPLE", "RETIRED_BEHAVIOR_KEYS", "added_keys", "listed_keys"]
