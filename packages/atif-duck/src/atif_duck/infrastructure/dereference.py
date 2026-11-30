# SPDX-License-Identifier: Apache-2.0

"""Resolve one Arrow batch of index pointers against the registered source roots."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import sqlite3
import stat
import struct
import sys
from collections import defaultdict
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Any

import duckdb
import zstandard

type DecodeSpan = Callable[[dict[str, Any], object], str]
type Span = tuple[int, int]
_CHUNK = 64 * 1024
_BAD_REF = (KeyError, IndexError, TypeError, ValueError, OverflowError, RecursionError)


@dataclass(slots=True)
class DereferenceWarnings:
    """Count missing cells across Arrow batches until the query consumes its result."""

    stale: int = 0

    def report(self) -> None:
        """Emit one query-level warning after fetch, then reset for the next query."""
        if self.stale:
            sys.stderr.write(
                f"warning: {self.stale} stale or missing index source refs returned NULL\n"
            )
            self.stale = 0


@contextmanager
def _open_source(path: Path, roots: Sequence[Path]) -> Generator[tuple[int, IO[bytes]]]:
    # Roots in the index are canonical paths from the writer. Walk even their
    # ancestors without following links: replacing a directory after indexing
    # must never grant an entirely different tree to the query process.
    if (
        not path.is_absolute()
        or ".." in path.parts
        or not any(path == root or root in path.parents for root in roots)
    ):
        msg = "source outside registered roots"
        raise PermissionError(msg)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with ExitStack() as files:
        directory = os.open("/", flags | os.O_DIRECTORY)
        files.callback(os.close, directory)
        for part in path.parts[1:-1]:
            directory = os.open(part, flags | os.O_DIRECTORY, dir_fd=directory)
            files.callback(os.close, directory)
        fd = os.open(path.name, flags, dir_fd=directory)
        stream = files.enter_context(os.fdopen(fd, "rb"))
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            msg = "source is not a regular file"
            raise ValueError(msg)
        yield directory, stream


def _compressed_spans(stream: IO[bytes], spans: Sequence[Span]) -> Iterator[tuple[Span, bytes]]:
    with zstandard.ZstdDecompressor().stream_reader(stream, read_across_frames=True) as reader:
        cursor = 0
        for offset, length in spans:
            if offset < cursor:
                continue
            while cursor < offset:
                discarded = reader.read(min(offset - cursor, _CHUNK))
                if not discarded:
                    return
                cursor += len(discarded)
            data = bytearray()
            while len(data) < length:
                chunk = reader.read(min(length - len(data), _CHUNK))
                if not chunk:
                    return
                data.extend(chunk)
            cursor += length
            yield (offset, length), bytes(data)


def _plain_spans(stream: IO[bytes], spans: Sequence[Span]) -> Iterator[tuple[Span, bytes]]:
    fd = stream.fileno()
    size = os.fstat(fd).st_size
    for offset, length in spans:
        if offset + length <= size:
            yield (offset, length), os.pread(fd, length, offset)


def _sqlite_value(db: sqlite3.Connection, ref: dict[str, Any], decode: DecodeSpan) -> str:
    table, key, value = (ref[k] for k in ("table", "key_col", "val_col"))
    if not all(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", s) for s in (table, key, value)):
        msg = "invalid SQLite identifier"
        raise ValueError(msg)
    if not db.execute(
        "SELECT 1 FROM pragma_table_list(?) WHERE schema = 'main' AND type = 'table'", (table,)
    ).fetchone():
        msg = "expected an ordinary SQLite table"
        raise ValueError(msg)
    visible = ""
    if ref.get("active_only"):
        columns = {r[0] for r in db.execute("SELECT name FROM pragma_table_info(?)", (table,))}
        if not {"active", "compacted"} <= columns:
            msg = "expected visibility columns in the SQLite table"
            raise ValueError(msg)
        visible = "AND NOT (COALESCE(t.active, 1) = 0 AND COALESCE(t.compacted, 0) = 0)"
    row = db.execute(
        f'SELECT t."{value}" FROM main."{table}" AS t WHERE t."{key}" = ? {visible} LIMIT 1',  # noqa: S608  # nosec B608 - validated ASCII identifiers, key value bound
        (ref["key_val"],),
    ).fetchone()
    if (
        not row
        or not isinstance(row[0], str)
        or hashlib.sha256(row[0].encode("utf-8")).hexdigest() != ref["sha256"]
    ):
        msg = "missing or stale SQLite text value"
        raise ValueError(msg)
    if ref.get("encoding") == "hermes_content":
        return decode({"content": row[0]}, "hermes_content")
    return json.dumps(row[0], ensure_ascii=False) if ref.get("encoding") == "json" else row[0]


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


def _immutable_database(directory: int, name: str, fd: int, stack: ExitStack) -> sqlite3.Connection:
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


def _sqlite_rows(
    directory: int, name: str, fd: int, rows: list[tuple[int, dict[str, Any]]], decode: DecodeSpan
) -> list[tuple[int, str]]:
    values: list[tuple[int, str]] = []
    with ExitStack() as files:
        db = _immutable_database(directory, name, fd, files)
        for setting in (
            sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA,
            sqlite3.SQLITE_DBCONFIG_ENABLE_VIEW,
        ):
            db.setconfig(setting, False)  # noqa: FBT003 - positional-only sqlite3 API
        for i, ref in rows:
            with suppress(sqlite3.Error, *_BAD_REF):
                values.append((i, _sqlite_value(db, ref, decode)))
    return values


def _batch(
    values: Sequence[str | None], roots: Sequence[Path], decode: DecodeSpan
) -> list[str | None]:
    out: list[str | None] = [None] * len(values)
    pieces: dict[int, list[str | None]] = {}
    files: dict[tuple[Path, str], dict[Span, list[tuple[int, int, str, object]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    databases: dict[Path, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for i, value in enumerate(values):
        if value is None:
            continue
        with suppress(*_BAD_REF):
            ref = json.loads(value)
            if not isinstance(ref, dict) or ref["v"] != 1:
                continue
            if ref.get("kind") == "sqlite":
                databases[Path(ref["path"])].append((i, ref))
                continue
            spans = ref["spans"]
            if not isinstance(spans, list) or not spans:
                continue
            pieces[i] = [None] * len(spans)
            for j, span in enumerate(spans):
                kind, path = span["kind"], Path(span["path"])
                offset, length = span["off"], span["len"]
                if (
                    kind not in {"jsonl", "jsonl_zst"}
                    or type(offset) is not int
                    or type(length) is not int
                    or offset < 0
                    or length <= 0
                ):
                    break
                files[path, kind][offset, length].append((i, j, span["sha256"], span["sel"]))
    for (path, kind), requests in files.items():
        with (
            suppress(OSError, zstandard.ZstdError, *_BAD_REF),
            _open_source(path, roots) as (_, stream),
        ):
            read = _compressed_spans if kind == "jsonl_zst" else _plain_spans
            for span, raw in read(stream, sorted(requests)):
                digest = hashlib.sha256(raw).hexdigest()
                matching = [r for r in requests[span] if r[2] == digest and len(raw) == span[1]]
                if not matching:
                    continue
                for i, j, _, sel in matching:
                    with suppress(*_BAD_REF):
                        # The converter rewrites media parts in the selected record.
                        record = json.loads(raw.decode("utf-8"))
                        if isinstance(record, dict):
                            pieces[i][j] = decode(record, sel)
    for i, parts in pieces.items():
        if None not in parts:
            out[i] = "\n\n".join(p for p in parts if p is not None)
    for path, rows in databases.items():
        with (
            suppress(OSError, sqlite3.Error, *_BAD_REF),
            _open_source(path, roots) as (directory, stream),
        ):
            for i, resolved in _sqlite_rows(directory, path.name, stream.fileno(), rows, decode):
                out[i] = resolved
    return out


def register_dereference(
    con: duckdb.DuckDBPyConnection, roots: Sequence[Path], decode: DecodeSpan
) -> DereferenceWarnings:
    """Register the index reader before hardening and return its warning counter."""
    import pyarrow as pa
    from duckdb.func import ARROW, SPECIAL

    warnings = DereferenceWarnings()

    def dereference(batch: Any) -> Any:
        values = batch.to_numpy(zero_copy_only=False)
        result = _batch(values, roots, decode)
        warnings.stale += result.count(None) - batch.null_count
        return pa.array(result, type=pa.string())

    con.create_function(
        "_deref_ref",
        dereference,
        ["VARCHAR"],
        "VARCHAR",
        type=ARROW,
        null_handling=SPECIAL,
        side_effects=True,
    )
    return warnings
