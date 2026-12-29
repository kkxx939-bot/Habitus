"""崩溃安全且独立于领域的本地持久化原语。"""

import sys

from habitus.infrastructure.store.filesystem.durable_io.common import (
    DurableDirectoryEntry,
    ImmutableArtifactConflictError,
    atomic_temporary_destination,
)

if sys.platform == "win32":
    from habitus.infrastructure.store.filesystem.durable_io.windows_file import (
        append_regular_bytes,
        atomic_create_bytes,
        atomic_replace_bytes,
        durable_rmdir,
        durable_unlink,
        ensure_real_directory,
        list_real_directory,
        read_regular_bytes,
        real_directory_exists,
        regular_file_exists,
    )
else:
    from habitus.infrastructure.store.filesystem.durable_io.atomic_file import (
        append_regular_bytes,
        atomic_create_bytes,
        atomic_replace_bytes,
        durable_rmdir,
        durable_unlink,
        ensure_real_directory,
        list_real_directory,
        read_regular_bytes,
        real_directory_exists,
        regular_file_exists,
    )

__all__ = [
    "DurableDirectoryEntry",
    "ImmutableArtifactConflictError",
    "append_regular_bytes",
    "atomic_create_bytes",
    "atomic_replace_bytes",
    "atomic_temporary_destination",
    "durable_rmdir",
    "durable_unlink",
    "ensure_real_directory",
    "list_real_directory",
    "real_directory_exists",
    "read_regular_bytes",
    "regular_file_exists",
]
