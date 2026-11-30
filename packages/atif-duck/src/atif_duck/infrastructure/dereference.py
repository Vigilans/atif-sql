# SPDX-License-Identifier: Apache-2.0

"""Resolve one Arrow batch of index pointers against the registered source roots."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
import sys
from collections import defaultdict
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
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
def _open_source(path: Path, roots: Sequence[Path]) -> Generator[IO[bytes]]:
    # Roots in the index are canonical paths from the writer. Walk even their
    # ancestors without following links: replacing a directory after indexing
    # must never grant an entirely different tree to the query process.
    if (
        not path.is_absolute()
        or ".." in path.parts
        or not any(root in path.parents for root in roots)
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
        yield stream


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


def _sqlite_value(db: sqlite3.Connection, ref: dict[str, Any]) -> str:
    table, key, value = (ref[k] for k in ("table", "key_col", "val_col"))
    if not all(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", s) for s in (table, key, value)):
        msg = "invalid SQLite identifier"
        raise ValueError(msg)
    if not db.execute(
        "SELECT 1 FROM pragma_table_list(?) WHERE schema = 'main' AND type = 'table'", (table,)
    ).fetchone():
        msg = "expected an ordinary SQLite table"
        raise ValueError(msg)
    row = db.execute(
        f'SELECT t."{value}" FROM main."{table}" AS t WHERE t."{key}" = ? LIMIT 1',  # noqa: S608  # nosec B608 - validated ASCII identifiers, key value bound
        (ref["key_val"],),
    ).fetchone()
    if (
        not row
        or not isinstance(row[0], str)
        or hashlib.sha256(row[0].encode("utf-8")).hexdigest() != ref["sha256"]
    ):
        msg = "missing or stale SQLite text value"
        raise ValueError(msg)
    return row[0]


def _sqlite_rows(
    stream: IO[bytes], rows: list[tuple[int, dict[str, Any]]], out: list[str | None]
) -> None:
    # immutable=1 restricts SQLite to the main file. Journal and shared-memory
    # names in the source directory must not grant additional filesystem access.
    uri = f"file:/proc/self/fd/{stream.fileno()}?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for setting in (
            sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA,
            sqlite3.SQLITE_DBCONFIG_ENABLE_VIEW,
        ):
            db.setconfig(setting, False)  # noqa: FBT003 - positional-only sqlite3 API
        for i, ref in rows:
            with suppress(sqlite3.Error, *_BAD_REF):
                out[i] = _sqlite_value(db, ref)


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
        with suppress(OSError, zstandard.ZstdError, *_BAD_REF), _open_source(path, roots) as stream:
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
        with suppress(OSError, sqlite3.Error, *_BAD_REF), _open_source(path, roots) as stream:
            _sqlite_rows(stream, rows, out)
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
