# SPDX-License-Identifier: Apache-2.0

"""Process locks for the index, DuckLake, lexical stores and scheduled jobs."""

from __future__ import annotations

import os
import sys

if sys.platform == "win32":
    from atif_platform.windows import lock_range, process_alive, unlock_range
else:
    import fcntl


def lock_exclusive(fd: int, *, blocking: bool = True) -> None:
    """Lock a dedicated file until unlock or close. Contention raises BlockingIOError."""
    if sys.platform == "win32":
        lock_range(fd, 0, 1, exclusive=True, blocking=blocking)
    else:
        fcntl.flock(fd, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)


def unlock(fd: int) -> None:
    """Release an exclusive lock before closing its descriptor."""
    if sys.platform == "win32":
        unlock_range(fd, 0, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


def pid_alive(pid: int) -> bool:
    """Keep staging files unless the owning process is known to be gone."""
    if sys.platform == "win32":
        return process_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True
