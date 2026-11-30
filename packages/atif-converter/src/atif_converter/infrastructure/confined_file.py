# SPDX-License-Identifier: Apache-2.0

"""Open regular native sources beneath their registered roots."""

from __future__ import annotations

import fcntl
import os
import sqlite3
import stat
import struct
import sys
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

from atif_converter.domain.errors import InvalidSessionInput


def confined_fds(path: Path, root: Path, stack: ExitStack) -> tuple[int, int]:
    """Pin the parent directory and the regular file until the caller closes the stack."""
    path = path.absolute()
    if ".." in path.parts or not path.is_relative_to(root.absolute()):
        msg = f"source outside registered root: {path}"
        raise InvalidSessionInput(msg)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    directory = os.open(path.anchor, flags | os.O_DIRECTORY)
    stack.callback(os.close, directory)
    for part in path.parts[1:-1]:
        directory = os.open(part, flags | os.O_DIRECTORY, dir_fd=directory)
        stack.callback(os.close, directory)
    fd = os.open(path.name, flags, dir_fd=directory)
    stack.callback(os.close, fd)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        msg = f"not a regular source file: {path}"
        raise InvalidSessionInput(msg)
    return directory, fd


_FLOCK = "hhqqii"  # struct flock on 64-bit Linux
_SQLITE_HEADER = 100
_WAL_HEADER = 32
_SHM_HEADER = 136


def _range_locked(fd: int, start: int, length: int, *, lock_type: int = fcntl.F_WRLCK) -> bool:
    """Whether another process holds a conflicting POSIX lock over the byte range."""
    probe = struct.pack(_FLOCK, lock_type, os.SEEK_SET, start, length, 0, 0)
    return struct.unpack(_FLOCK, fcntl.fcntl(fd, fcntl.F_GETLK, probe))[0] != fcntl.F_UNLCK


def _require_whole_main_file(directory: int, name: str) -> None:
    """Refuse a main file that a WAL checkpoint may be rewriting page by page."""
    try:
        wal = os.stat(f"{name}-wal", dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(wal.st_mode):
        msg = "non-regular SQLite WAL file"
        raise sqlite3.DatabaseError(msg)
    if wal.st_size <= _WAL_HEADER:
        return
    recovery = "SQLite WAL recovery required before immutable read"
    try:
        shm = os.open(f"{name}-shm", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
    except OSError:
        raise sqlite3.DatabaseError(recovery) from None
    try:
        info = os.fstat(shm)
        if not stat.S_ISREG(info.st_mode) or info.st_size < _SHM_HEADER:
            raise sqlite3.DatabaseError(recovery)
        if _range_locked(shm, 121, 2):  # WAL_CKPT_LOCK, WAL_RECOVER_LOCK
            msg = "SQLite checkpoint in progress"
            raise sqlite3.DatabaseError(msg)
        header = os.pread(shm, _SHM_HEADER, 0)
    finally:
        os.close(shm)
    if header[:48] != header[48:96] or header[12] != 1:
        raise sqlite3.DatabaseError(recovery)
    max_frame = int.from_bytes(header[16:20], sys.byteorder)
    backfilled = int.from_bytes(header[96:100], sys.byteorder)
    if 0 < backfilled < max_frame:
        msg = "SQLite main file holds a partial WAL checkpoint"
        raise sqlite3.DatabaseError(msg)


def immutable_database(directory: int, name: str, fd: int, stack: ExitStack) -> sqlite3.Connection:
    """Expose the pinned main database to SQLite in a private directory without its journals."""
    copied = False

    def state() -> tuple[int, int, int, int, bytes]:
        info = os.fstat(fd)
        # Any link or unlink of this inode, ours or a concurrent reader's, bumps its ctime.
        ctime = info.st_ctime_ns if copied else 0
        return (info.st_ino, info.st_size, info.st_mtime_ns, ctime, os.pread(fd, _SQLITE_HEADER, 0))

    if _range_locked(fd, 0x40000000, 512, lock_type=fcntl.F_RDLCK):
        msg = "SQLite database is locked by a writer"
        raise sqlite3.DatabaseError(msg)
    _require_whole_main_file(directory, name)
    before = state()

    def verify_unchanged() -> None:
        _require_whole_main_file(directory, name)
        if state() != baseline:
            msg = "SQLite main file changed while reading"
            raise sqlite3.DatabaseError(msg)

    private = Path(stack.enter_context(TemporaryDirectory(prefix="atif-sqlite-")))
    dest = private / "main.db"
    private_fd = os.open(private, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    stack.callback(os.close, private_fd)
    try:
        os.link(name, dest.name, src_dir_fd=directory, dst_dir_fd=private_fd, follow_symlinks=False)
    except OSError:
        offset = 0
        with dest.open("xb") as copy:
            while offset < before[1]:
                chunk = os.pread(fd, min(1024 * 1024, before[1] - offset), offset)
                if not chunk:
                    msg = "SQLite main file truncated while copying"
                    raise sqlite3.DatabaseError(msg) from None
                copy.write(chunk)
                offset += len(chunk)
        copied = True
        baseline = state()
        if baseline[:3] != before[:3] or baseline[4] != before[4]:
            msg = "SQLite main file changed while copying"
            raise sqlite3.DatabaseError(msg) from None
        verify_unchanged()
    else:
        baseline = state()
        if baseline != before or not os.path.samestat(
            os.fstat(fd), dest.stat(follow_symlinks=False)
        ):
            msg = "SQLite source changed before linking"
            raise sqlite3.DatabaseError(msg)
        # SQLite skips locks for immutable databases. Discard results if a writer changed this inode.
        stack.callback(verify_unchanged)
    return stack.enter_context(
        closing(sqlite3.connect(dest.as_uri() + "?mode=ro&immutable=1", uri=True))
    )
