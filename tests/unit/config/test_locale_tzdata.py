import subprocess
import sys

_SCRIPT = """
import zoneinfo
zoneinfo.reset_tzpath(to=[])
from habitus.config.locale import LocaleConfig
for name in ("Asia/Shanghai", "Asia/Singapore", "America/Los_Angeles"):
    LocaleConfig(timezone=name)
LocaleConfig()
print("ok")
"""


def test_locale_loads_from_tzdata_without_a_system_time_zone_database() -> None:
    result = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True, timeout=60, check=False)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
