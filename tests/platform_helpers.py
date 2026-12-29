from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

from habitus.infrastructure.store.filesystem.owner_access import grants_group_or_other_access

IS_WINDOWS = sys.platform == "win32"


def _windows_dacl(path: Path) -> tuple[str, str]:
    assert sys.platform == "win32"
    from habitus.infrastructure.store.filesystem import windows_api

    return windows_api.dacl_sddl(windows_api.extended_path(path.absolute())), windows_api.current_user_sid()


def is_private_file(path: Path) -> bool:
    if sys.platform == "win32":
        return not grants_group_or_other_access(path)
    return stat.S_IMODE(os.stat(path).st_mode) == 0o600


def is_private_directory(path: Path) -> bool:
    if sys.platform == "win32":
        sddl, _sid = _windows_dacl(path)
        return not grants_group_or_other_access(path) and "OICI" in sddl
    return stat.S_IMODE(os.stat(path).st_mode) == 0o700


def long_path(path: Path) -> Path:
    if sys.platform == "win32":
        from habitus.infrastructure.store.filesystem import windows_api

        return Path(windows_api.extended_path(path.absolute()))
    return path


def configured_storage_root(path: Path) -> Path:
    resolved = path.resolve()
    if sys.platform == "win32":
        from habitus.infrastructure.store.filesystem import windows_api

        return Path(windows_api.extended_path(resolved))
    return resolved


def dacl_is_protected(path: Path) -> bool:
    sddl, _sid = _windows_dacl(path)
    return sddl.startswith("D:P")


def deny_all_access(path: Path) -> None:
    if sys.platform == "win32":
        from habitus.infrastructure.store.filesystem import windows_api

        windows_api.set_dacl_from_sddl(windows_api.extended_path(path.absolute()), "D:P")
    else:
        os.chmod(path, 0)


def make_directory_alias(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def grant_everyone_read(path: Path) -> None:
    if sys.platform == "win32":
        from habitus.infrastructure.store.filesystem import windows_api

        sid = windows_api.current_user_sid()
        windows_api.set_dacl_from_sddl(
            windows_api.extended_path(path.absolute()),
            f"D:AI(A;OICI;FA;;;{sid})(A;OICI;GR;;;WD)",
        )
    else:
        os.chmod(path, 0o755 if path.is_dir() else 0o644)


def grant_group_read(path: Path) -> None:
    if sys.platform == "win32":
        from habitus.infrastructure.store.filesystem import windows_api

        sid = windows_api.current_user_sid()
        windows_api.set_dacl_from_sddl(windows_api.extended_path(path.absolute()), f"D:P(A;;FA;;;{sid})(A;;FR;;;BU)")
    else:
        os.chmod(path, 0o640)


def call_within_seconds(seconds: float, call):  # type: ignore[no-untyped-def]

    import threading

    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["value"] = call()
        except BaseException as exc:
            outcome["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise TimeoutError(f"did not return within {seconds} s")
    if "error" in outcome:
        raise outcome["error"]  # type: ignore[misc]
    return outcome["value"]
