# SPDX-License-Identifier: Apache-2.0

"""The corpora's DuckLake: write it, rebuild it, verify it, compact it, read it.

Tables, partitions and schema identity are declared in
:mod:`atif_duck.domain.lake`; this module does the I/O.

Layout
------
One lake root (default ``~/.atif-sql/lake/``, see
:class:`atif_duck.infrastructure.lake_settings.LakeSettings`) holds::

    catalog.duckdb          the writer's DuckLake catalog (DuckDB file)
    catalog.reader.duckdb   the published copy every reader attaches
    data/                   the parquet data and delete files

plus a sibling lock file, ``<root>.lock``, held by whichever process writes.

Why readers attach a published copy rather than the catalog itself
------------------------------------------------------------------
The query sandbox runs SQL an agent composed, so the reader may only load
extensions whose table functions respect ``enable_external_access``. A SQLite
catalog needs the ``sqlite`` extension in the reader, and its
``sqlite_scan`` / ``sqlite_attach`` read any SQLite file on the host after
lockdown (measured on DuckDB 1.5.5: both ignore the allowlist), which is the
arbitrary-file read the sandbox exists to refuse. A DuckDB-file catalog needs
nothing but ``ducklake``, but DuckDB locks the file while a writer holds it,
so a reader could not attach during a write. The writer therefore keeps
``catalog.duckdb`` to itself, and after every commit (still under the lock,
catalog detached so it is checkpointed) copies it to a temporary name and
renames that over ``catalog.reader.duckdb``. A reader attaches the copy
``READ_ONLY``: it never waits on a writer, sees the last committed state, and
a query in flight keeps the file it opened when the next copy lands.

Why readers get per-file grants
-------------------------------
DuckDB grants a directory read-write. With ``data/`` granted,
``ducklake_cleanup_old_files`` run from caller SQL on a READ_ONLY attach
deleted the files scheduled for deletion before it failed on the metadata
write (measured). Granting each data and delete file of the current snapshot
through ``allowed_paths`` instead lets every scan open what it needs and
refuses every delete, rewrite and merge at the filesystem layer. ``COPY`` to a
granted path is the statement gate's to refuse, as for the per-session parquet.

The writer
----------
:class:`DuckLakeSessionSink` is the adapter atif-cli plugs into atif-corpus's
``SessionSink`` port. materialize calls it once per pass in the PARENT
process, after the sessions' directories were swapped into place. It compares
every session's ``meta.json`` with the lake's ``session_meta`` row
(:func:`pending_session_ids`) and replaces the rows of the sessions that
differ, a batch at a time: one transaction deletes the batch's rows from
every table and inserts them again from the registry's raw relations over
the published artifacts (:func:`atif_duck.infrastructure.registry.register_raw`
with a session filter), so the lake holds exactly what the per-session path
would read.

A missing lake is not an error: the sink does nothing until
``atif-sql lake rebuild`` creates one. A lake whose recorded schema differs
from this code's is rebuilt by the first sink call that finds it so. A corpus
the lake does not hold yet is loaded whole by the first sink call for it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from atif_duck.domain.artifacts import SESSION_EVENTS_JSONL, TRAJECTORY_JSON
from atif_duck.domain.lake import (
    AGENT_COLUMN,
    ARTIFACT_HASH_SQL,
    BOOTSTRAP_CREATE_SQL,
    CORPORA_TABLE,
    CREATE_TABLE_SQL,
    DELETE_CORPUS_SQL,
    DELETE_SESSIONS_SQL,
    INDEX_READER_SQL,
    INDEX_SCHEMA,
    INDEX_SOURCE_PREFIX,
    INSERT_SQL,
    LAKE_ALIAS,
    LAKE_HASH_SQL,
    LAKE_INFO_TABLE,
    LAKE_METADATA_ALIAS,
    LAKE_ROW_GROUP_SIZE,
    LAKE_TABLES,
    PARTITION_SQL,
    READER_SELECT_SQL,
    SOURCE_ORDERED_TABLES,
    expected_lake_info,
    lake_info_mismatches,
)
from atif_duck.domain.lake_sessions import SESSION_FRESHNESS_SQL, is_current, session_freshness
from atif_duck.domain.raw_readers import CORPUS_COLUMN
from atif_duck.domain.session_id import session_id_rejection
from atif_duck.domain.sql_literal import SqlFragment, sql_literal
from atif_duck.infrastructure.fts import PointerUpdate, fts_needs_sync, fts_snapshot, sync_fts
from atif_duck.infrastructure.stored_artifacts import read_bytes, stored_artifact
from atif_platform.locks import lock_exclusive, pid_alive, unlock

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence
    from concurrent.futures import Executor

    import duckdb

    from atif_duck.infrastructure.registry import RawSources

#: The DuckDB extension that reads and writes the lake.
DUCKLAKE_EXTENSION: str = "ducklake"

#: The agent a session's ``meta.json`` names when it predates the ``agent``
#: key: no session from before Codex support is a Codex one.
DEFAULT_AGENT: str = "claude-code"

#: Sessions per transaction when materialize hands the sink its published
#: sessions. Measured on the copied corpora (see the PR): per-batch cost is
#: dominated by the fixed attach/commit/publish overhead up to about this size.
DEFAULT_SYNC_BATCH_SIZE: int = 64

#: Sessions per transaction when a whole corpus is loaded (rebuild, or a
#: corpus the lake does not hold yet). Bounds the TEMP tables the registry
#: builds per batch (edges, loss reports, JSON-path trajectories).
DEFAULT_LOAD_BATCH_SIZE: int = 512

#: Processes that stage parquet from trajectories while the lake loads a
#: batch (``ATIF_SQL_LAKE_STAGE_WORKERS``). Each holds one decoded document
#: at a time; measured on the copied corpora in the PR that added it.
DEFAULT_STAGE_WORKERS: int = min(4, os.cpu_count() or 1)

#: How long a writer waits for another writer's lock before giving up. A
#: materialize tick that gives up records its sessions as pending and the
#: next tick retries them.
DEFAULT_LOCK_TIMEOUT_SECONDS: float = 600.0

#: Files ``lake compact`` scheduled for deletion, or found orphaned, are
#: removed only once they are this old, so a reader that opened the previous
#: published catalog a moment ago still finds every file it names.
CLEANUP_GRACE_HOURS: int = 1
_INDEX_MAINTENANCE_SNAPSHOTS = 8

#: The writer's DuckDB memory cap (lowered further by the caller's host- and
#: cgroup-derived cap). Measured on the copied corpora: loading every corpus
#: peaks at 3.5 GB RSS under a 2 GiB cap against 6.3 GB under 4 GiB, in about
#: the same time; spilling covers the rest.
DEFAULT_WRITER_MEMORY_BYTES: int = 2 * 1024**3

#: DuckDB threads for the writer's connection.
_WRITER_THREADS: int = 4

#: DuckDB threads while DuckLake merges or rewrites files. Each thread holds
#: its own share of the files being merged, and ``tool_results`` rows carry
#: whole tool outputs: under the 2 GiB cap, merging the copied corpora ran out
#: of memory at two threads and four, and finished at one (1.9 GB RSS).
_MAINTENANCE_THREADS: int = 1

#: Who the lake's snapshots name as their author.
_COMMIT_AUTHOR: str = "atif-sql"

_LOCK_POLL_SECONDS: float = 0.2


class LakeError(RuntimeError):
    """The lake could not be written or read as asked."""


class LakeExtensionMissingError(LakeError):
    """The ``ducklake`` DuckDB extension is not installed (``atif-sql lake rebuild`` installs it)."""


class LakeLockTimeoutError(LakeError):
    """Another process held the lake's writer lock for longer than the timeout."""


class LakeCorpusConflictError(LakeError):
    """Two corpus roots share a name, or a registered corpus moved; the lake keys corpora by name."""


# ---------------------------------------------------------------------------
# Layout, lock, connections
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LakeLayout:
    """Every path under one lake root. Pure path arithmetic."""

    root: Path

    @property
    def catalog_path(self) -> Path:
        """The writer's catalog, never opened by a reader."""
        return self.root / "catalog.duckdb"

    @property
    def reader_catalog_path(self) -> Path:
        """The catalog copy readers attach ``READ_ONLY``."""
        return self.root / "catalog.reader.duckdb"

    @property
    def data_dir(self) -> Path:
        """The data and delete files."""
        return self.root / "data"

    @property
    def lock_path(self) -> Path:
        """Beside the root rather than in it, because a rebuild swaps the root."""
        return self.root.with_name(f"{self.root.name}.lock")

    def exists(self) -> bool:
        """True when a lake has been built here (both catalogs present)."""
        return self.catalog_path.is_file() and self.reader_catalog_path.is_file()


@dataclass(frozen=True, slots=True)
class LakeCorpus:
    """One corpus the lake holds: its root and the agents its sessions record."""

    root: Path
    #: The agent each session's ``meta.json`` names, comma-joined in sorted
    #: order when the corpus is shared by several. A load records what it
    #: found; the value passed in labels a corpus with no sessions.
    agent: str

    @property
    def name(self) -> str:
        """The corpus directory's name, which is how the lake keys a corpus."""
        return self.root.name


def corpus_agent(corpus_root: Path, *, probe: int = 8) -> str:
    """The agent a corpus's first readable ``meta.json`` names: a corpus's label before a load.

    A meta without the key answers :data:`DEFAULT_AGENT`, and an empty corpus
    does too. A load replaces the label with every agent its sessions record.
    """
    import json

    sessions = corpus_root / "sessions"
    if not sessions.is_dir():
        return DEFAULT_AGENT
    for session_dir in sorted(sessions.iterdir())[:probe]:
        try:
            meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        agent = meta.get(AGENT_COLUMN) if isinstance(meta, dict) else None
        return agent if isinstance(agent, str) and agent else DEFAULT_AGENT
    return DEFAULT_AGENT


def _session_agent(corpus_root: Path, session_id: str) -> str:
    """The agent a session's ``meta.json`` names, :data:`DEFAULT_AGENT` when it names none."""
    import json

    try:
        meta = json.loads(
            (corpus_root / "sessions" / session_id / "meta.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return DEFAULT_AGENT
    agent = meta.get(AGENT_COLUMN) if isinstance(meta, dict) else None
    return agent if isinstance(agent, str) and agent else DEFAULT_AGENT


def _by_agent(corpus_root: Path, session_ids: Sequence[str]) -> dict[str, list[str]]:
    """``session_ids`` grouped by the agent each session records, agents sorted, ids in order."""
    groups: dict[str, list[str]] = {}
    for session_id in session_ids:
        groups.setdefault(_session_agent(corpus_root, session_id), []).append(session_id)
    return dict(sorted(groups.items()))


def corpus_session_ids(corpus_root: Path) -> list[str]:
    """Complete, well-named session dirs of a corpus, sorted (what a load registers)."""
    sessions = corpus_root / "sessions"
    if not sessions.is_dir():
        return []
    return sorted(
        entry.name
        for entry in sessions.iterdir()
        if entry.is_dir()
        and session_id_rejection(entry.name) is None
        and (entry / "meta.json").is_file()
    )


def _read_meta(session_dir: Path) -> object:
    """A session's parsed ``meta.json``, ``None`` when it cannot be read."""
    import json

    try:
        return json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pending_session_ids(con: duckdb.DuckDBPyConnection, corpus_root: Path) -> tuple[str, ...]:
    """The corpus's sessions whose lake rows are missing or older than their ``meta.json``, sorted.

    ``con`` has the lake attached as :data:`LAKE_ALIAS`. A session counts as
    current when its ``session_meta`` row says what its ``meta.json`` says now
    (:func:`atif_duck.domain.lake_sessions.is_current`); every other one is
    pending, whichever pass published it, with or without the lake.
    """
    recorded = session_freshness(con.execute(SESSION_FRESHNESS_SQL, [corpus_root.name]).fetchall())
    sessions = corpus_root / "sessions"
    current = set(corpus_session_ids(corpus_root))
    pending = {
        sid for sid in current if not is_current(_read_meta(sessions / sid), recorded.get(sid))
    }
    missing = recorded.keys() - current
    if missing:
        import json

        # A missing directory can also be an interrupted artifact swap awaiting repair.
        try:
            empty = json.loads((corpus_root / "empty_sessions.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            empty = {}
        if isinstance(empty, dict):
            pending.update(
                sid
                for sid in missing & empty.keys()
                if isinstance(empty[sid], dict)
                and session_id_rejection(sid) is None
                and not (sessions / sid).is_dir()
            )
    return tuple(sorted(pending))


def _published_pending(
    layout: LakeLayout, corpus_root: Path, *, check_fts: bool = False
) -> tuple[str, ...] | None:
    """Return pending session ids, or None if the writer must inspect or backfill the lake."""
    import duckdb

    from atif_duck.infrastructure.registry import lance_extension_installed

    con = duckdb.connect()
    try:
        if not isinstance(
            attach_lake_for_query(con, layout, corpus_root=corpus_root, all_corpora=False),
            LakeReader,
        ):
            return None
        if check_fts and (
            layout.catalog_path.stat().st_mtime_ns > layout.reader_catalog_path.stat().st_mtime_ns
            or (lance_extension_installed(con) and fts_needs_sync(corpus_root, con))
        ):
            return None
        return pending_session_ids(con, corpus_root)
    except duckdb.Error:
        return None
    finally:
        con.close()


def lake_pending_session_ids(layout: LakeLayout, corpus_root: Path) -> tuple[str, ...]:
    """:func:`pending_session_ids` over the published catalog.

    Empty when the lake cannot serve the corpus (:func:`attach_lake_for_query`
    says why): the lake's state reports that, and the next materialize loads
    the corpus whole.
    """
    return _published_pending(layout, corpus_root) or ()


def _check_lake_root(root: Path) -> None:
    if "?" in str(root):
        # DuckDB reads everything after a '?' in a database path as options,
        # so the catalog's WAL lands at a different path than the catalog
        # and every commit fails (measured on 1.5.5).
        msg = f"the lake root may not contain '?': {root}"
        raise LakeError(msg)


@contextlib.contextmanager
def writer_lock(layout: LakeLayout, *, timeout_seconds: float) -> Generator[None]:
    """Hold the lake's writer lock (``flock`` on ``<root>.lock``), waiting up to the timeout."""
    _check_lake_root(layout.root)
    layout.lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(layout.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        deadline = time.monotonic() + timeout_seconds
        while True:
            try:
                lock_exclusive(fd, blocking=False)
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES):
                    raise
                if time.monotonic() >= deadline:
                    msg = f"another process held {layout.lock_path} for over {timeout_seconds:.0f}s"
                    raise LakeLockTimeoutError(msg) from exc
                time.sleep(_LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            unlock(fd)
    finally:
        os.close(fd)


def ducklake_extension_installed(con: duckdb.DuckDBPyConnection) -> bool:
    """True when the ducklake extension is in the local extension directory (no network)."""
    row = con.execute(
        "SELECT installed FROM duckdb_extensions() WHERE extension_name = ?", [DUCKLAKE_EXTENSION]
    ).fetchone()
    return row is not None and bool(row[0])


def install_ducklake_extension() -> None:
    """Download the ducklake extension if it is absent. The one place the lake reaches the network."""
    import duckdb

    con = duckdb.connect()
    try:
        if not ducklake_extension_installed(con):
            logger.info("lake: installing the {} DuckDB extension", DUCKLAKE_EXTENSION)
            con.execute(f"INSTALL {DUCKLAKE_EXTENSION};")
    finally:
        con.close()


def load_ducklake(con: duckdb.DuckDBPyConnection) -> None:
    """``LOAD ducklake``, never installing it; raise when it is absent."""
    if not ducklake_extension_installed(con):
        msg = (
            f"the {DUCKLAKE_EXTENSION} DuckDB extension is not installed; "
            "`atif-sql lake rebuild` installs it"
        )
        raise LakeExtensionMissingError(msg)
    con.execute(f"LOAD {DUCKLAKE_EXTENSION};")


@contextlib.contextmanager
def _writer_connection(
    memory_limit_bytes: int | None,
) -> Generator[duckdb.DuckDBPyConnection]:
    """An in-memory connection for writing: ducklake loaded, spill dir private and removed after."""
    import duckdb

    spill = Path(tempfile.mkdtemp(prefix="atif-sql-lake-"))
    con = duckdb.connect()
    try:
        con.execute(f"SET threads={int(_WRITER_THREADS)}")
        cap = min(memory_limit_bytes or DEFAULT_WRITER_MEMORY_BYTES, DEFAULT_WRITER_MEMORY_BYTES)
        con.execute(f"SET memory_limit='{int(cap)}B'")
        con.execute(f"SET temp_directory={sql_literal(str(spill))}")
        con.execute("SET autoinstall_known_extensions=false")
        con.execute("SET autoload_known_extensions=false")
        load_ducklake(con)
        yield con
    finally:
        con.close()
        shutil.rmtree(spill, ignore_errors=True)


@contextlib.contextmanager
def _file_maintenance(con: duckdb.DuckDBPyConnection) -> Generator[None]:
    """Run DuckLake's file merges and rewrites at :data:`_MAINTENANCE_THREADS`."""
    con.execute(f"SET threads={int(_MAINTENANCE_THREADS)}")
    try:
        yield
    finally:
        con.execute(f"SET threads={int(_WRITER_THREADS)}")


@contextlib.contextmanager
def _source_order(con: duckdb.DuckDBPyConnection, table: str) -> Generator[None]:
    """Insert a :data:`~atif_duck.domain.lake.SOURCE_ORDERED_TABLES` table on one thread.

    A parallel partitioned insert interleaves its threads' rows, and those
    tables' within-step order exists only as insertion order (``rowid``).
    Measured on the copied corpora, one thread makes a whole rebuild take
    about 2.5 times as long, which a rebuild can afford and a reader cannot
    work around.
    """
    if table not in SOURCE_ORDERED_TABLES:
        yield
        return
    con.execute("SET threads=1")
    try:
        yield
    finally:
        con.execute(f"SET threads={int(_WRITER_THREADS)}")


def _attach(
    con: duckdb.DuckDBPyConnection, catalog: Path, data_dir: Path, *, read_only: bool
) -> None:
    """Attach a lake catalog as :data:`LAKE_ALIAS` with its data path pinned to ``data_dir``.

    ``OVERRIDE_DATA_PATH`` on every attach: the catalog records the data path
    it was created with, and a rebuild creates it under a temporary name
    before swapping the directory into place. File paths are stored relative
    to the data path, so the override is all a moved lake needs. ``ATTACH``
    cannot be prepared, so both paths enter through :func:`sql_literal`.
    """
    _check_lake_root(catalog.parent)
    options = [
        f"DATA_PATH {sql_literal(str(data_dir) + os.sep)}",
        "OVERRIDE_DATA_PATH true",
        "READ_ONLY" if read_only else "DATA_INLINING_ROW_LIMIT 0",
    ]
    con.execute(
        f"ATTACH {sql_literal('ducklake:' + str(catalog))} AS {LAKE_ALIAS} ({', '.join(options)});"
    )


def _detach(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"DETACH {LAKE_ALIAS};")


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish_reader_catalog(layout: LakeLayout) -> None:
    """Copy the (detached, checkpointed) writer catalog over the reader copy, atomically."""
    wal = layout.catalog_path.with_name(layout.catalog_path.name + ".wal")
    if wal.exists():
        msg = f"refusing to publish {layout.catalog_path}: it still has a WAL ({wal})"
        raise LakeError(msg)
    tmp = layout.root / f".{layout.reader_catalog_path.name}.tmp-{os.getpid()}"
    shutil.copyfile(layout.catalog_path, tmp)
    fd = os.open(tmp, os.O_RDWR if os.name == "nt" else os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    tmp.chmod(0o444)
    if sys.platform == "win32":
        from atif_platform.windows import replace_readonly

        try:
            replace_readonly(tmp, layout.reader_catalog_path)
        except OSError:
            tmp.chmod(0o600)
            tmp.unlink(missing_ok=True)
            raise
    else:
        tmp.replace(layout.reader_catalog_path)
    _fsync_dir(layout.root)


# ---------------------------------------------------------------------------
# Schema and bookkeeping
# ---------------------------------------------------------------------------


def _create_schema(
    con: duckdb.DuckDBPyConnection, *, index: bool = False, rebuilding: bool = False
) -> None:
    """Create every table in a fresh lake and record this code's schema identity."""
    con.execute(f"CALL {LAKE_ALIAS}.set_option('parquet_compression', 'zstd');")
    con.execute(f"CALL {LAKE_ALIAS}.set_option('data_inlining_row_limit', 0);")
    con.execute(
        f"CALL {LAKE_ALIAS}.set_option('parquet_row_group_size', {int(LAKE_ROW_GROUP_SIZE)});"
    )
    # One transaction, one snapshot: each DDL statement on its own is a
    # catalog commit, which made schema creation most of a small rebuild.
    con.execute("BEGIN TRANSACTION")
    if rebuilding:
        con.execute(f"DROP SCHEMA {LAKE_ALIAS}.main CASCADE")
        con.execute(f"CREATE SCHEMA {LAKE_ALIAS}.main")
    for statement in BOOTSTRAP_CREATE_SQL:
        con.execute(statement)
    for table in LAKE_TABLES:
        con.execute(CREATE_TABLE_SQL[table.name])
        con.execute(PARTITION_SQL[table.name])
    info = expected_lake_info()
    if index:
        con.execute(f"ALTER TABLE {LAKE_ALIAS}.steps ADD COLUMN _reasoning_ref VARCHAR")
        con.execute(f"ALTER TABLE {LAKE_ALIAS}.tool_results ADD COLUMN _content_ref VARCHAR")
        info["index_schema"] = "rebuilding" if rebuilding else INDEX_SCHEMA
    con.executemany(
        f"INSERT INTO {LAKE_ALIAS}.{LAKE_INFO_TABLE} VALUES (?, ?)",  # noqa: S608  # nosec B608 - constants only
        sorted(info.items()),
    )
    if not rebuilding:
        con.execute("COMMIT")


def _read_info(con: duckdb.DuckDBPyConnection) -> dict[str, str]:
    rows = con.execute(f"SELECT key, value FROM {LAKE_ALIAS}.{LAKE_INFO_TABLE}").fetchall()  # noqa: S608  # nosec B608 - constants only
    return {str(key): str(value) for key, value in rows}


def _read_corpora(con: duckdb.DuckDBPyConnection) -> dict[str, LakeCorpus]:
    rows = con.execute(
        f"SELECT {CORPUS_COLUMN}, {AGENT_COLUMN}, corpus_root FROM {LAKE_ALIAS}.{CORPORA_TABLE}"  # noqa: S608  # nosec B608 - constants only
    ).fetchall()
    return {
        str(name): LakeCorpus(root=Path(str(root)), agent=str(agent)) for name, agent, root in rows
    }


def _register_corpus(
    con: duckdb.DuckDBPyConnection, corpus: LakeCorpus, registered_at: str
) -> None:
    con.execute(
        f"DELETE FROM {LAKE_ALIAS}.{CORPORA_TABLE} WHERE {CORPUS_COLUMN} = ?",  # noqa: S608  # nosec B608 - constants only
        [corpus.name],
    )
    con.execute(
        f"INSERT INTO {LAKE_ALIAS}.{CORPORA_TABLE} VALUES (?, ?, ?, ?)",  # noqa: S608  # nosec B608 - constants only
        [corpus.name, corpus.agent, str(corpus.root), registered_at],
    )


def _commit_message(con: duckdb.DuckDBPyConnection, message: str) -> None:
    con.execute(
        f"CALL ducklake_set_commit_message({sql_literal(LAKE_ALIAS)}, ?, ?)",
        [_COMMIT_AUTHOR, message],
    )


def _now_iso() -> str:
    from datetime import UTC, datetime

    return datetime.now(tz=UTC).isoformat()


def _index_schema_mismatches(info: dict[str, str]) -> tuple[str, ...]:
    if "index_schema" not in info:
        msg = "the target is a durable lake; choose a separate --index-root"
        raise LakeError(msg)
    return (
        *lake_info_mismatches(info),
        *(("index_schema",) if info["index_schema"] != INDEX_SCHEMA else ()),
    )


def published_fts_needs_sync(layout: LakeLayout, corpus_root: Path) -> bool:
    """Whether the published pointer catalog needs a lexical backfill on an idle index pass."""
    from atif_duck.infrastructure.registry import lance_extension_installed

    with _writer_connection(None) as con:
        if not lance_extension_installed(con):
            return False
        _attach(con, layout.reader_catalog_path, layout.data_dir, read_only=True)
        return fts_needs_sync(corpus_root, con)


def index_lake_needs_rebuild(layout: LakeLayout) -> bool:
    """Check the writer and its published copy under the index lock. Refuse durable lakes."""
    if not layout.catalog_path.exists():
        return False
    with _writer_connection(None) as con:
        stale = False
        for catalog in (layout.catalog_path, layout.reader_catalog_path):
            if not catalog.exists():
                return True
            _attach(con, catalog, layout.data_dir, read_only=True)
            stale |= bool(_index_schema_mismatches(_read_info(con)))
            _detach(con)
        return stale


def checkpoint_index_batch(
    con: duckdb.DuckDBPyConnection, layout: LakeLayout, *, rebuilding: bool
) -> None:
    """Commit a completed batch. During a schema replacement only the final catalog is published."""
    con.execute("COMMIT")
    if not rebuilding:
        _detach(con)
        _publish_reader_catalog(layout)
        _attach(con, layout.catalog_path, layout.data_dir, read_only=False)
    con.execute("BEGIN TRANSACTION")


@contextlib.contextmanager
def index_transaction(
    layout: LakeLayout,
    *,
    rebuild: bool = False,
    changed: Mapping[str, Sequence[str]] | None = None,
    install_fts: bool = False,
) -> Generator[duckdb.DuckDBPyConnection]:
    """Publish a transaction of pointer rows under the index lock. A rebuild also replaces its schema."""
    layout.data_dir.mkdir(parents=True, exist_ok=True)
    with _writer_connection(None) as con:
        _attach(con, layout.catalog_path, layout.data_dir, read_only=False)
        exists = con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_catalog=? AND table_name=?",
            [LAKE_ALIAS, LAKE_INFO_TABLE],
        ).fetchone()
        if exists is None or not exists[0]:
            _create_schema(con, index=True)
        info = _read_info(con)
        stale = _index_schema_mismatches(info)
        prior = fts_snapshot(con)
        if rebuild:
            # Keep the writer marked stale across batch commits until every partition is ready.
            # Already attached readers retain their catalog and data files.
            _create_schema(con, index=True, rebuilding=True)
        elif stale:
            msg = (
                f"the index schema is stale ({', '.join(stale)}); run atif-sql index to rebuild it"
            )
            raise LakeError(msg)
        else:
            con.execute("BEGIN TRANSACTION")
        con.execute("SET threads=1")  # Preserve the array order of each step's calls and results.
        yield con
        if rebuild:
            con.execute(
                f"UPDATE {LAKE_ALIAS}.{LAKE_INFO_TABLE} SET value = ? WHERE key = 'index_schema'",  # noqa: S608  # nosec B608 - catalog constants
                [INDEX_SCHEMA],
            )
        con.execute("COMMIT")
        maintain = _snapshot_count(con) >= _INDEX_MAINTENANCE_SNAPSHOTS
        if maintain:
            _compact_files(con)
            con.execute(
                f"CALL ducklake_expire_snapshots({sql_literal(LAKE_ALIAS)}, older_than => now() - INTERVAL {int(CLEANUP_GRACE_HOURS)} HOUR);"
            )
            _cleanup_old_files(con)
        current = fts_snapshot(con)
        for name, corpus in _read_corpora(con).items():
            ids = None if rebuild or changed is None else changed.get(name, [])
            sync_fts(
                con,
                corpus.root,
                pointer=PointerUpdate(current, ids, prior),
                maintain=maintain,
                install=install_fts,
            )
        _detach(con)
    _publish_reader_catalog(layout)


@contextlib.contextmanager
def index_writer(
    layout: LakeLayout,
    corpus: LakeCorpus,
    source_root: Path,
    *,
    changed: Sequence[str],
    install_fts: bool,
    transaction: duckdb.DuckDBPyConnection | None = None,
) -> Generator[duckdb.DuckDBPyConnection]:
    """Register a partition in its own transaction or the index-wide rebuild transaction."""
    with (
        contextlib.nullcontext(transaction)
        if transaction is not None
        else index_transaction(layout, changed={corpus.name: changed}, install_fts=install_fts)
    ) as con:
        key = INDEX_SOURCE_PREFIX + corpus.name
        root = str(source_root.resolve())
        if _read_info(con).get(key) != root:
            con.execute(
                f"DELETE FROM {LAKE_ALIAS}.{LAKE_INFO_TABLE} WHERE key = ?",  # noqa: S608  # nosec B608 - catalog constants
                [key],
            )
            con.execute(
                f"INSERT INTO {LAKE_ALIAS}.{LAKE_INFO_TABLE} VALUES (?, ?)",  # noqa: S608  # nosec B608 - catalog constants
                [key, root],
            )
        if _read_corpora(con).get(corpus.name) != corpus:
            _register_corpus(con, corpus, _now_iso())
        yield con


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Staging:
    """Where the loader stages a batch's parquet, and how many processes stage it."""

    root: Path
    workers: int = 1
    #: The process pool staging runs on, opened by :func:`_stage_pool` for a
    #: whole load (``None``: stage in this process).
    pool: Executor | None = None

    @classmethod
    def beside(cls, layout: LakeLayout, *, workers: int = 1) -> Staging:
        """``<root>.load-<pid>``, a sibling of the lake root (swept if a dead process left it)."""
        return cls(layout.root.with_name(f"{layout.root.name}.load-{os.getpid()}"), workers)


@contextlib.contextmanager
def _stage_pool(staging: Staging) -> Generator[Staging]:
    """``staging`` with a spawn-context process pool of ``staging.workers``, for a whole load.

    One pool for every batch of a load, so workers start once rather than
    once per batch. With one worker, staging runs in this process.
    """
    if staging.workers <= 1 or staging.pool is not None:
        yield staging
        return
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(
        max_workers=staging.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        yield dataclasses.replace(staging, pool=pool)


def _stage_session(corpus_root: Path, stage_root: Path, session_id: str) -> bool:
    """Write one session's five parquet files under ``stage_root/<id>/`` from its stored trajectory.

    Module-level so a spawned pool worker can run it. ``False`` when the
    session has no readable trajectory document (the registry then reads it
    through the JSON path, which reports the problem).
    """
    import json

    from atif_duck.infrastructure.columnar import ColumnarArtifactProducer

    session_dir = corpus_root / "sessions" / session_id
    trajectory_file = stored_artifact(session_dir, TRAJECTORY_JSON)
    if trajectory_file is None:
        return False
    trajectory = json.loads(read_bytes(trajectory_file))
    if not isinstance(trajectory, dict):
        return False
    target = stage_root / session_id
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    ColumnarArtifactProducer(durable=False).produce(
        target,
        session_id=session_id,
        trajectory=trajectory,
        events_path=stored_artifact(session_dir, SESSION_EVENTS_JSONL),
    )
    return True


@contextlib.contextmanager
def _staged_columnar(
    staging: Staging, corpus_root: Path
) -> Generator[Callable[[Sequence[str]], dict[str, Path]]]:
    """A ``stage_columnar`` callback for :func:`register_raw`, and the cleanup of what it staged.

    For each session the registry would read through DuckDB's JSON reader,
    the callback decodes the stored trajectory in Python and hands it to the
    columnar producer, which writes the session's five parquet files under
    ``<staging root>/<id>/``: the same rows the JSON reader yields (the producer
    is held to that by the columnar parity tests), typed in bounded memory.
    DuckDB's JSON reader needs several times a document's size to parse it,
    which on the largest sessions is more than the writer's whole memory cap.

    With a pool (:func:`_stage_pool`) and more than one session, the
    sessions are staged in parallel, one per task so a large one doesn't hold
    up a chunk of small ones (each worker holds one document at a time); the
    files, and so the rows the batch inserts, are the same either way. The
    files are deleted when the batch is done with them.
    """
    stage_root, pool = staging.root, staging.pool

    def stage(session_ids: Sequence[str]) -> dict[str, Path]:
        ids = list(session_ids)
        if pool is not None and len(ids) > 1:
            done = list(
                pool.map(_stage_session, [corpus_root] * len(ids), [stage_root] * len(ids), ids)
            )
        else:
            done = [_stage_session(corpus_root, stage_root, sid) for sid in ids]
        return {sid: stage_root / sid for sid, ok in zip(ids, done, strict=True) if ok}

    shutil.rmtree(stage_root, ignore_errors=True)
    try:
        yield stage
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


def _load_batch(
    con: duckdb.DuckDBPyConnection,
    corpus: LakeCorpus,
    session_ids: Sequence[str],
    *,
    agent: str,
    staging: Staging,
    replace_corpus: bool = False,
    delete: bool = True,
    register_at: str | None = None,
) -> None:
    """Replace ``session_ids``' rows (or, with ``replace_corpus``, the corpus's) in one transaction.

    The batch's rows carry ``agent``, the agent every one of its sessions
    records (:func:`_by_agent`).

    ``delete=False`` skips the per-session DELETE for a batch the caller
    knows has no rows yet (a whole-corpus load after its first batch cleared
    the corpus); each DELETE costs a scan of the table's files even when it
    matches nothing.

    The registry binds the batch's raw relations first (TEMP tables and
    lazy parquet views in the in-memory catalog): a DuckDB transaction may
    write to one database only, and the lake is that one. A session with
    current parquet artifacts of its own is read from them; every other one
    from parquet staged from its trajectory (:func:`_staged_columnar`).
    """
    with _staged_columnar(staging, corpus.root) as stage:
        _insert_batch(
            con,
            corpus,
            session_ids,
            agent=agent,
            stage=stage,
            replace_corpus=replace_corpus,
            delete=delete,
            register_at=register_at,
        )


def _insert_batch(
    con: duckdb.DuckDBPyConnection,
    corpus: LakeCorpus,
    session_ids: Sequence[str],
    *,
    agent: str,
    stage: Callable[[Sequence[str]], Mapping[str, Path]],
    replace_corpus: bool,
    delete: bool,
    register_at: str | None,
) -> None:
    from atif_duck.infrastructure.registry import register_raw

    register_raw(con, corpus.root, session_ids=session_ids, stage_columnar=stage)
    con.execute("BEGIN TRANSACTION")
    try:
        for table in LAKE_TABLES:
            if replace_corpus:
                con.execute(DELETE_CORPUS_SQL[table.name], [corpus.name])
            elif delete:
                con.execute(DELETE_SESSIONS_SQL[table.name], [corpus.name, list(session_ids)])
            with _source_order(con, table.name):
                con.execute(INSERT_SQL[table.name], [corpus.name, agent])
        if register_at is not None:
            _register_corpus(con, corpus, register_at)
        _commit_message(con, f"{corpus.name}: {len(session_ids)} session(s)")
        con.execute("COMMIT")
    except BaseException:
        with contextlib.suppress(Exception):
            con.execute("ROLLBACK")
        raise


def _load_corpus(
    con: duckdb.DuckDBPyConnection, corpus: LakeCorpus, *, batch_size: int, staging: Staging
) -> tuple[LakeCorpus, list[str]]:
    """Load a whole corpus in batches; the corpus is registered by the LAST batch's transaction.

    The first batch also deletes every row the corpus had, so a corpus a
    crashed load left half-written starts clean. Until the last batch
    commits the corpus is unregistered and a reader falls back to the
    per-session path for it. Each batch holds one agent's sessions, and the
    corpus is registered with every agent they record. Returns the corpus as
    registered and the session ids it holds.
    """
    ids = corpus_session_ids(corpus.root)
    groups = _by_agent(corpus.root, ids)
    batches = [
        (agent, group[i : i + batch_size])
        for agent, group in groups.items()
        for i in range(0, len(group), batch_size)
    ] or [(corpus.agent, [])]
    if groups:
        corpus = dataclasses.replace(corpus, agent=",".join(groups))
    registered_at = _now_iso()
    with _stage_pool(staging) as pooled:
        for index, (agent, batch) in enumerate(batches):
            _load_batch(
                con,
                corpus,
                batch,
                agent=agent,
                staging=pooled,
                replace_corpus=index == 0,
                delete=False,
                register_at=registered_at if index == len(batches) - 1 else None,
            )
    logger.info("lake: loaded corpus {} ({} session(s))", corpus.name, len(ids))
    return corpus, ids


# ---------------------------------------------------------------------------
# Rebuild
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RebuildReport:
    """What ``lake rebuild`` did."""

    root: Path
    corpora: tuple[tuple[str, str, int], ...]
    seconds: float
    data_files: int


def _discard_tree(root: Path) -> None:
    """Clear the Windows read-only attribute on a retired reader catalog before removal."""
    if sys.platform == "win32":
        catalog = LakeLayout(root).reader_catalog_path
        with contextlib.suppress(OSError):
            if not root.is_symlink() and not root.is_junction() and not catalog.is_symlink():
                catalog.chmod(0o600)
    shutil.rmtree(root, ignore_errors=True)


def _retire_lake(layout: LakeLayout, old: Path) -> None:
    """Move the old tree aside while an attached reader can still hold its catalog."""
    try:
        layout.root.replace(old)
    except PermissionError:
        catalog = layout.reader_catalog_path
        if sys.platform != "win32" or not catalog.is_file():
            raise
        from atif_platform.windows import replace_readonly

        # NTFS refuses to move a directory containing an open file. Replacing the
        # published snapshot with identical bytes detaches the reader's old handle
        # from the tree. Preserve the timestamp used by the freshness check.
        with tempfile.TemporaryDirectory(dir=layout.root.parent) as directory:
            copy = Path(directory) / catalog.name
            shutil.copy2(catalog, copy)
            replace_readonly(copy, catalog)
        layout.root.replace(old)


def _sweep_siblings(layout: LakeLayout) -> None:
    """Remove ``<root>.rebuild-<pid>`` / ``.old-<pid>`` / ``.load-<pid>`` left by a dead process."""
    parent = layout.root.parent
    if not parent.is_dir():
        return
    for suffix in ("rebuild", "old", "load"):
        for entry in parent.glob(f"{layout.root.name}.{suffix}-*"):
            tail = entry.name.rsplit("-", 1)[-1]
            if tail.isdigit() and not pid_alive(int(tail)):
                logger.info("lake: removing {} left by a dead process", entry)
                _discard_tree(entry)


def _count_live_files(con: duckdb.DuckDBPyConnection) -> int:
    row = con.execute(
        f"SELECT count(*) FROM {LAKE_METADATA_ALIAS}.ducklake_data_file WHERE end_snapshot IS NULL"  # noqa: S608  # nosec B608 - constants only
    ).fetchone()
    return int(row[0]) if row else 0


def _check_unique_names(corpora: Sequence[LakeCorpus]) -> None:
    seen: dict[str, Path] = {}
    for corpus in corpora:
        other = seen.get(corpus.name)
        if other is not None and other != corpus.root:
            msg = f"two corpora share the name {corpus.name!r}: {other} and {corpus.root}"
            raise LakeCorpusConflictError(msg)
        seen[corpus.name] = corpus.root


def _rebuild_locked(
    layout: LakeLayout,
    corpora: Sequence[LakeCorpus],
    *,
    batch_size: int,
    memory_limit_bytes: int | None,
    stage_workers: int = 1,
    sync_lexical: bool = True,
) -> RebuildReport:
    """Build a fresh lake beside the old one, then swap it in. Caller holds the lock."""
    started = time.perf_counter()
    unique = {corpus.root: corpus for corpus in corpora}
    ordered = sorted(unique.values(), key=lambda corpus: (corpus.name, str(corpus.root)))
    _check_unique_names(ordered)
    _sweep_siblings(layout)
    build = LakeLayout(layout.root.with_name(f"{layout.root.name}.rebuild-{os.getpid()}"))
    _discard_tree(build.root)
    build.data_dir.mkdir(parents=True)
    loaded: list[tuple[str, str, int]] = []
    try:
        with _writer_connection(memory_limit_bytes) as con:
            _attach(con, build.catalog_path, build.data_dir, read_only=False)
            _create_schema(con)
            for corpus in ordered:
                registered, ids = _load_corpus(
                    con,
                    corpus,
                    batch_size=batch_size,
                    staging=Staging.beside(layout, workers=stage_workers),
                )
                loaded.append((registered.name, registered.agent, len(ids)))
            # A load in batches leaves several small files per partition.
            with _file_maintenance(con):
                con.execute(f"CALL ducklake_merge_adjacent_files({sql_literal(LAKE_ALIAS)});")
            con.execute(
                f"CALL ducklake_expire_snapshots({sql_literal(LAKE_ALIAS)}, older_than => now());"
            )
            con.execute(
                f"CALL ducklake_cleanup_old_files({sql_literal(LAKE_ALIAS)}, cleanup_all => true);"
            )
            data_files = _count_live_files(con)
            if sync_lexical:
                for corpus in ordered:
                    sync_fts(con, corpus.root)
            _detach(con)
        _publish_reader_catalog(build)
        old = layout.root.with_name(f"{layout.root.name}.old-{os.getpid()}")
        if layout.root.exists():
            _retire_lake(layout, old)
        build.root.replace(layout.root)
        _fsync_dir(layout.root.parent)
        _discard_tree(old)
    except BaseException:
        _discard_tree(build.root)
        raise
    seconds = time.perf_counter() - started
    logger.info("lake: rebuilt {} with {} corpora in {:.1f}s", layout.root, len(loaded), seconds)
    return RebuildReport(
        root=layout.root, corpora=tuple(loaded), seconds=seconds, data_files=data_files
    )


def registered_corpora(layout: LakeLayout) -> dict[str, LakeCorpus]:
    """The corpora the published lake holds (empty when there is no lake or it cannot be read)."""
    import duckdb

    if not layout.exists():
        return {}
    con = duckdb.connect()
    try:
        load_ducklake(con)
        _attach(con, layout.reader_catalog_path, layout.data_dir, read_only=True)
        return _read_corpora(con)
    except (duckdb.Error, LakeError) as exc:
        logger.warning("lake: cannot read the corpora {} holds: {}", layout.root, exc)
        return {}
    finally:
        con.close()


def rebuild_lake(
    layout: LakeLayout,
    corpora: Sequence[LakeCorpus],
    *,
    batch_size: int = DEFAULT_LOAD_BATCH_SIZE,
    lock_timeout_seconds: float = DEFAULT_LOCK_TIMEOUT_SECONDS,
    memory_limit_bytes: int | None = None,
    stage_workers: int = 1,
) -> RebuildReport:
    """Load every corpus's per-session artifacts into a fresh lake and swap it into place.

    The new lake is built at ``<root>.rebuild-<pid>`` and renamed over the old
    root only once complete, so a reader sees the whole old lake or the whole
    new one (or, for the instant between the two renames, none, and falls
    back to the per-session path). The writer lock is held throughout, so no
    materialize pass writes to the lake being replaced.
    """
    with writer_lock(layout, timeout_seconds=lock_timeout_seconds):
        return _rebuild_locked(
            layout,
            corpora,
            batch_size=batch_size,
            memory_limit_bytes=memory_limit_bytes,
            stage_workers=stage_workers,
        )


# ---------------------------------------------------------------------------
# The materialize sink
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DuckLakeSessionSink:
    """Keep a corpus's rows in the lake equal to its published artifacts: atif-corpus's ``SessionSink``.

    Satisfies the port structurally (the two packages may not import each
    other). Runs in materialize's parent process only; nothing here is
    pickled into a pool worker.
    """

    layout: LakeLayout
    lock_timeout_seconds: float = DEFAULT_LOCK_TIMEOUT_SECONDS
    load_batch_size: int = DEFAULT_LOAD_BATCH_SIZE
    #: Sessions per transaction when pending sessions are replaced.
    sync_batch_size: int = DEFAULT_SYNC_BATCH_SIZE
    memory_limit_bytes: int | None = None
    #: Processes that stage a batch's parquet from its trajectories.
    stage_workers: int = 1
    #: How many sync calls wrote rows (for tests and the report).
    writes: int = field(default=0)
    sync_lexical: bool = True

    def sync_corpus(self, *, corpus_root: Path, agent: str) -> int:
        """Replace the rows of every pending session of the corpus; return how many sessions were written.

        A session is pending when its lake rows are missing or older than its
        ``meta.json`` (:func:`pending_session_ids`). They are replaced
        ``sync_batch_size`` at a time, one transaction and one published reader
        catalog per batch. A corpus the lake does not hold yet is loaded
        whole, and a lake whose recorded schema is stale is rebuilt.

        Returns 0 without taking the writer lock when there is no lake
        (``lake rebuild`` loads everything when one is made) or the published
        catalog shows nothing pending. Raises on anything else; the next call
        compares again.
        """
        if not self.layout.catalog_path.is_file():
            logger.debug("lake: no lake at {}; nothing to sync", self.layout.root)
            return 0
        if _published_pending(self.layout, corpus_root, check_fts=self.sync_lexical) == ():
            return 0
        corpus = LakeCorpus(root=corpus_root, agent=agent)
        with writer_lock(self.layout, timeout_seconds=self.lock_timeout_seconds):
            action, known = self._plan(corpus)
            if action == "rebuild":
                logger.warning(
                    "lake: {} was written by another schema; rebuilding it", self.layout.root
                )
                report = _rebuild_locked(
                    self.layout,
                    [*known.values(), corpus],
                    batch_size=self.load_batch_size,
                    memory_limit_bytes=self.memory_limit_bytes,
                    stage_workers=self.stage_workers,
                    sync_lexical=self.sync_lexical,
                )
                self.writes += 1
                return next((n for name, _, n in report.corpora if name == corpus.name), 0)
            with _writer_connection(self.memory_limit_bytes) as con:
                _attach(con, self.layout.catalog_path, self.layout.data_dir, read_only=False)
                if action == "load_corpus":
                    staging = Staging.beside(self.layout, workers=self.stage_workers)
                    _, written = _load_corpus(
                        con, corpus, batch_size=self.load_batch_size, staging=staging
                    )
                    if self.sync_lexical:
                        sync_fts(con, corpus.root)
                    _detach(con)
                    _publish_reader_catalog(self.layout)
                    self.writes += 1
                    return len(written)
                pending = pending_session_ids(con, corpus.root)
                if not pending and self.sync_lexical and fts_needs_sync(corpus.root):
                    sync_fts(con, corpus.root)
                _detach(con)
            if not pending:
                _publish_reader_catalog(self.layout)
            for start in range(0, len(pending), self.sync_batch_size):
                batch = pending[start : start + self.sync_batch_size]
                self._replace(corpus, batch, final=start + len(batch) == len(pending))
            if pending:
                self.writes += 1
            return len(pending)

    def _replace(self, corpus: LakeCorpus, session_ids: Sequence[str], *, final: bool) -> None:
        """One transaction per agent replacing ``session_ids``' rows, then publish the reader catalog."""
        with _writer_connection(self.memory_limit_bytes) as con:
            _attach(con, self.layout.catalog_path, self.layout.data_dir, read_only=False)
            staging = Staging.beside(self.layout, workers=self.stage_workers)
            # A pool only pays for its start-up on more sessions than workers.
            if len(session_ids) <= self.stage_workers:
                staging = Staging(staging.root)
            with _stage_pool(staging) as pooled:
                for group_agent, group in _by_agent(corpus.root, session_ids).items():
                    _load_batch(con, corpus, group, agent=group_agent, staging=pooled)
                if final and self.sync_lexical:
                    sync_fts(con, corpus.root)
            _detach(con)
        _publish_reader_catalog(self.layout)

    def _plan(self, corpus: LakeCorpus) -> tuple[str, dict[str, LakeCorpus]]:
        """``rebuild`` (stale schema), ``load_corpus`` (not registered yet) or ``sync``."""
        with _writer_connection(self.memory_limit_bytes) as con:
            _attach(con, self.layout.catalog_path, self.layout.data_dir, read_only=False)
            known = _read_corpora(con)
            stale = lake_info_mismatches(_read_info(con))
            _detach(con)
        if stale:
            return "rebuild", known
        current = known.get(corpus.name)
        if current is None:
            return "load_corpus", known
        if current.root.resolve() != corpus.root.resolve():
            msg = (
                f"the lake already holds a corpus named {corpus.name!r} from {current.root}, "
                f"not {corpus.root}; run `atif-sql lake rebuild` with the roots you mean"
            )
            raise LakeCorpusConflictError(msg)
        return "sync", known


# ---------------------------------------------------------------------------
# Reading (the query path)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LakeReader:
    """A lake attached to a query connection, and what the sandbox must grant."""

    #: The corpus the views are scoped to, or ``None`` for every corpus.
    corpus: str | None
    #: Every data and delete file of the attached snapshot.
    grants: tuple[Path, ...]
    #: The corpora the lake holds.
    corpora: tuple[str, ...]
    #: Directory containing the storage for this lake.
    root: Path
    #: Their roots, in corpus-name order: where each corpus's analytics
    #: parquets live, which an every-corpus registration reads from all of.
    corpus_roots: tuple[Path, ...] = ()
    #: The live transcript roots the attached pointer snapshot authorizes.
    index_source_roots: tuple[Path, ...] = ()


@dataclass(frozen=True, slots=True)
class LakeUnavailable:
    """Why the query path cannot use the lake (it falls back to the per-session path)."""

    reason: str


def _snapshot_files(con: duckdb.DuckDBPyConnection) -> tuple[Path, ...]:
    paths: set[str] = set()
    for table in (LAKE_INFO_TABLE, CORPORA_TABLE, *(t.name for t in LAKE_TABLES)):
        rows = con.execute(
            "SELECT data_file, delete_file FROM ducklake_list_files(?, ?)", [LAKE_ALIAS, table]
        ).fetchall()
        for data_file, delete_file in rows:
            paths.add(str(data_file))
            if delete_file:
                paths.add(str(delete_file))
    return tuple(Path(path) for path in sorted(paths))


def attach_lake_for_query(
    con: duckdb.DuckDBPyConnection,
    layout: LakeLayout,
    *,
    corpus_root: Path,
    all_corpora: bool,
    index: bool = False,
    index_agent: str | None = None,
) -> LakeReader | LakeUnavailable:
    """Attach the published lake ``READ_ONLY`` for ``query``, or say why not.

    Never installs anything: a missing extension is a reason to fall back.
    Must run before the sandbox locks the connection, because ``ATTACH``
    is one of the statements the lockdown refuses.
    """
    import duckdb as _duckdb

    if not layout.exists():
        return LakeUnavailable(f"no lake at {layout.root} (run `atif-sql lake rebuild`)")
    if not ducklake_extension_installed(con):
        return LakeUnavailable(f"the {DUCKLAKE_EXTENSION} extension is not installed")
    try:
        con.execute(f"LOAD {DUCKLAKE_EXTENSION};")
        _attach(con, layout.reader_catalog_path, layout.data_dir, read_only=True)
    except _duckdb.Error as exc:
        return LakeUnavailable(f"the lake at {layout.root} did not attach: {exc}")
    info = _read_info(con)
    stale = lake_info_mismatches(info)
    known = _read_corpora(con)
    selected = None if all_corpora else corpus_root.name
    reason: str | None = None
    if index != ("index_schema" in info):
        reason = f"unexpected lake format at {layout.root}"
    elif index and (stale_index := _index_schema_mismatches(info)):
        reason = f"the index schema is stale ({', '.join(stale_index)}); run atif-sql index to rebuild it"
    elif stale:
        reason = f"the lake's schema is stale ({', '.join(stale)}); materialize rebuilds it"
    elif index_agent is not None and not all_corpora:
        known = {name: item for name, item in known.items() if item.agent == index_agent}
        preferred = known.get(corpus_root.name)
        if preferred is not None:
            known = {preferred.name: preferred}
        if not known:
            reason = f"the index holds no corpus for agent {index_agent!r}"
        selected = next(iter(known)) if len(known) == 1 else None
    elif not all_corpora:
        current = known.get(corpus_root.name)
        if current is None:
            reason = f"the lake holds no corpus {corpus_root.name!r}"
        elif current.root.resolve() != corpus_root.resolve():
            reason = f"the lake's corpus {corpus_root.name!r} is {current.root}, not {corpus_root}"
    if reason is not None:
        _detach(con)
        return LakeUnavailable(reason)
    return LakeReader(
        root=layout.root,
        corpus=selected,
        grants=_snapshot_files(con),
        corpora=tuple(sorted(known)),
        corpus_roots=tuple(known[name].root for name in sorted(known)),
        index_source_roots=tuple(
            Path(info[INDEX_SOURCE_PREFIX + name])
            for name in sorted(known)
            if index and (selected is None or name == selected)
        ),
    )


def register_lake_raw(con: duckdb.DuckDBPyConnection, reader: LakeReader) -> RawSources:
    """Bind every raw relation the views read as a view over its lake table.

    Scoped to ``reader.corpus`` unless it is ``None``. The corpus name enters
    the view text through :func:`sql_literal` (``CREATE VIEW`` cannot be
    prepared). Nothing is loaded eagerly: every view is a lake scan at
    caller-query time.
    """
    from atif_duck.infrastructure.registry import RawSources

    where = (
        SqlFragment("")
        if reader.corpus is None
        else SqlFragment(f" WHERE {CORPUS_COLUMN} = {sql_literal(reader.corpus)}")
    )
    if reader.index_source_roots and reader.corpus is None:
        names = ", ".join(sql_literal(name) for name in reader.corpora)
        where = SqlFragment(f" WHERE {CORPUS_COLUMN} IN ({names})")
    for table in LAKE_TABLES:
        projection = (
            INDEX_READER_SQL[table.name]
            if reader.index_source_roots
            else READER_SELECT_SQL[table.name]
        )
        con.execute(
            f"CREATE OR REPLACE VIEW {table.relation} AS {projection}{where};"  # nosec B608 - constants; the corpus is a sql_literal
        )
    return RawSources(
        columnar_session_ids=(),
        json_session_ids=(),
        lazy_read_paths=reader.grants,
        lake_corpus=reader.corpus,
        from_lake=True,
    )


# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LakeMismatch:
    """One (table, session) whose lake rows differ from its artifacts' rows."""

    corpus: str
    table: str
    session_id: str
    artifact_rows: int
    lake_rows: int


@dataclass(frozen=True, slots=True)
class VerifyReport:
    """What ``lake verify`` compared and what differed."""

    stale: tuple[str, ...]
    corpora: tuple[tuple[str, int], ...]
    mismatches: tuple[LakeMismatch, ...]

    @property
    def clean(self) -> bool:
        """True when the schema is current and every session matched."""
        return not self.stale and not self.mismatches


def _hashes(
    con: duckdb.DuckDBPyConnection, sql: SqlFragment, params: list[Any]
) -> dict[str, tuple[int, int]]:
    return {str(k): (int(n), int(h or 0)) for k, n, h in con.execute(sql, params).fetchall()}


def verify_lake(
    layout: LakeLayout,
    corpora: Sequence[LakeCorpus] | None = None,
    *,
    memory_limit_bytes: int | None = None,
    use_session_parquet: bool = True,
    batch_size: int = DEFAULT_LOAD_BATCH_SIZE,
    stage_workers: int = 1,
) -> VerifyReport:
    """Compare every session's rows, table by table, between the lake and its artifacts.

    Per (table, session): the row count and an order-free content hash
    (``sum(hash(columns))``) of the lake rows against the same over the
    registry's raw relation for that corpus, bound batch by batch exactly as
    a load binds it (a session's own current parquet, else parquet staged
    from its trajectory). A session present on one side only differs by
    construction. Reads the published catalog, so it needs no lock and can
    run beside a writer (a write that lands mid-verify can show up as a
    difference; run it again).

    ``use_session_parquet=False`` reads every session from its trajectory,
    ignoring the parquet artifacts: what the corpus holds once they're gone,
    which is what ``corpus slim`` checks before it deletes them.
    """
    if not layout.exists():
        return VerifyReport(stale=("no lake",), corpora=(), mismatches=())
    from atif_duck.infrastructure.registry import register_raw

    mismatches: list[LakeMismatch] = []
    checked: list[tuple[str, int]] = []
    with _writer_connection(memory_limit_bytes) as con, contextlib.ExitStack() as stack:
        _attach(con, layout.reader_catalog_path, layout.data_dir, read_only=True)
        stale = lake_info_mismatches(_read_info(con))
        known = _read_corpora(con)
        targets = list(corpora) if corpora is not None else list(known.values())
        if stale:
            return VerifyReport(stale=stale, corpora=(), mismatches=())
        staging = stack.enter_context(_stage_pool(Staging.beside(layout, workers=stage_workers)))
        for corpus in sorted(targets, key=lambda c: c.name):
            ids = corpus_session_ids(corpus.root)
            batches = [ids[i : i + batch_size] for i in range(0, len(ids), batch_size)] or [[]]
            artifacts: dict[str, dict[str, tuple[int, int]]] = {t.name: {} for t in LAKE_TABLES}
            for batch in batches:
                with _staged_columnar(staging, corpus.root) as stage:
                    register_raw(
                        con,
                        corpus.root,
                        session_ids=batch,
                        use_session_parquet=use_session_parquet,
                        stage_columnar=stage,
                    )
                    for table in LAKE_TABLES:
                        artifacts[table.name].update(
                            _hashes(con, ARTIFACT_HASH_SQL[table.name], [])
                        )
            sessions: set[str] = set()
            for table in LAKE_TABLES:
                artifact = artifacts[table.name]
                lake = _hashes(con, LAKE_HASH_SQL[table.name], [corpus.name])
                sessions.update(artifact)
                sessions.update(lake)
                for session_id in sorted(set(artifact) | set(lake)):
                    left, right = artifact.get(session_id), lake.get(session_id)
                    if left != right:
                        mismatches.append(
                            LakeMismatch(
                                corpus=corpus.name,
                                table=table.name,
                                session_id=session_id,
                                artifact_rows=left[0] if left else 0,
                                lake_rows=right[0] if right else 0,
                            )
                        )
            checked.append((corpus.name, len(sessions)))
    return VerifyReport(stale=(), corpora=tuple(checked), mismatches=tuple(mismatches))


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LakeStatus:
    """What ``lake status`` (and the lake block of ``status``) reports."""

    root: Path
    present: bool
    extension_installed: bool
    stale: tuple[str, ...] = ()
    schema: dict[str, str] = field(default_factory=dict)
    corpora: tuple[tuple[str, str, str, int], ...] = ()
    snapshots: int = 0
    data_files: int = 0
    delete_files: int = 0
    data_bytes: int = 0
    last_write: str | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return {
            "root": str(self.root),
            "present": self.present,
            "extension_installed": self.extension_installed,
            "schema_current": self.present and not self.stale and self.error is None,
            "stale": list(self.stale),
            "schema": self.schema,
            "corpora": [
                {"corpus": name, "agent": agent, "corpus_root": root, "sessions": sessions}
                for name, agent, root, sessions in self.corpora
            ],
            "snapshots": self.snapshots,
            "data_files": self.data_files,
            "delete_files": self.delete_files,
            "data_bytes": self.data_bytes,
            "last_write": self.last_write,
            "error": self.error,
        }


def lake_status(layout: LakeLayout) -> LakeStatus:
    """Read the published catalog: schema identity, corpora, snapshots, files, last write."""
    import duckdb

    con = duckdb.connect()
    try:
        installed = ducklake_extension_installed(con)
        if not layout.exists() or not installed:
            return LakeStatus(
                root=layout.root, present=layout.exists(), extension_installed=installed
            )
        try:
            con.execute(f"LOAD {DUCKLAKE_EXTENSION};")
            _attach(con, layout.reader_catalog_path, layout.data_dir, read_only=True)
            info = _read_info(con)
            known = _read_corpora(con)
            counts = dict(
                con.execute(
                    f"SELECT {CORPUS_COLUMN}, count(*) FROM {LAKE_ALIAS}.session_meta GROUP BY 1"  # noqa: S608  # nosec B608 - constants only
                ).fetchall()
            )
            snap = con.execute(
                f"SELECT count(*), max(snapshot_time) FROM ducklake_snapshots({sql_literal(LAKE_ALIAS)})"  # noqa: S608  # nosec B608 - constants only
            ).fetchone()
            files = con.execute(
                f"SELECT count(*), coalesce(sum(file_size_bytes), 0) FROM {LAKE_METADATA_ALIAS}.ducklake_data_file WHERE end_snapshot IS NULL"  # noqa: S608  # nosec B608 - constants only
            ).fetchone()
            deletes = con.execute(
                f"SELECT count(*) FROM {LAKE_METADATA_ALIAS}.ducklake_delete_file WHERE end_snapshot IS NULL"  # noqa: S608  # nosec B608 - constants only
            ).fetchone()
        except duckdb.Error as exc:
            return LakeStatus(
                root=layout.root, present=True, extension_installed=installed, error=str(exc)
            )
        return LakeStatus(
            root=layout.root,
            present=True,
            extension_installed=True,
            stale=lake_info_mismatches(info),
            schema=info,
            corpora=tuple(
                (name, corpus.agent, str(corpus.root), int(counts.get(name, 0)))
                for name, corpus in sorted(known.items())
            ),
            snapshots=int(snap[0]) if snap else 0,
            last_write=snap[1].isoformat() if snap and snap[1] is not None else None,
            data_files=int(files[0]) if files else 0,
            data_bytes=int(files[1]) if files else 0,
            delete_files=int(deletes[0]) if deletes else 0,
        )
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Compact
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CompactReport:
    """File and snapshot counts before and after ``lake compact``."""

    files_before: int
    files_after: int
    snapshots_before: int
    snapshots_after: int
    seconds: float


def _snapshot_count(con: duckdb.DuckDBPyConnection) -> int:
    row = con.execute(
        f"SELECT count(*) FROM ducklake_snapshots({sql_literal(LAKE_ALIAS)})"  # noqa: S608  # nosec B608 - constants only
    ).fetchone()
    return int(row[0]) if row else 0


def _compact_files(con: duckdb.DuckDBPyConnection) -> None:
    alias = sql_literal(LAKE_ALIAS)
    with _file_maintenance(con):
        con.execute(f"CALL ducklake_merge_adjacent_files({alias});")
        con.execute(f"CALL ducklake_rewrite_data_files({alias});")
        con.execute(f"CALL ducklake_merge_adjacent_files({alias});")


def _cleanup_old_files(con: duckdb.DuckDBPyConnection) -> None:
    alias = sql_literal(LAKE_ALIAS)
    con.execute(
        f"CALL ducklake_cleanup_old_files({alias}, older_than => now() - INTERVAL {int(CLEANUP_GRACE_HOURS)} HOUR);"
    )
    con.execute(
        f"CALL ducklake_delete_orphaned_files({alias}, older_than => now() - INTERVAL {int(CLEANUP_GRACE_HOURS)} HOUR);"
    )


def compact_lake(
    layout: LakeLayout,
    *,
    expire_older_than_days: int = 30,
    lock_timeout_seconds: float = DEFAULT_LOCK_TIMEOUT_SECONDS,
    memory_limit_bytes: int | None = None,
) -> CompactReport:
    """Merge small files, rewrite delete-heavy ones, expire old snapshots, remove unreferenced files.

    Snapshots older than ``expire_older_than_days`` are expired; the files
    only they referenced, and any orphaned file, are then removed once
    :data:`CLEANUP_GRACE_HOURS` old, so a reader holding the previous
    published catalog keeps every file it names.
    """
    if not layout.exists():
        msg = f"no lake at {layout.root}"
        raise LakeError(msg)
    started = time.perf_counter()
    alias = sql_literal(LAKE_ALIAS)
    with writer_lock(layout, timeout_seconds=lock_timeout_seconds):
        with _writer_connection(memory_limit_bytes) as con:
            _attach(con, layout.catalog_path, layout.data_dir, read_only=False)
            files_before, snapshots_before = _count_live_files(con), _snapshot_count(con)
            _compact_files(con)
            con.execute(
                f"CALL ducklake_expire_snapshots({alias}, older_than => now() - INTERVAL {int(expire_older_than_days)} DAY);"
            )
            _cleanup_old_files(con)
            files_after, snapshots_after = _count_live_files(con), _snapshot_count(con)
            for corpus in _read_corpora(con).values():
                sync_fts(
                    con, corpus.root, maintain=True, raw=bool(pending_session_ids(con, corpus.root))
                )
            _detach(con)
        _publish_reader_catalog(layout)
    return CompactReport(
        files_before=files_before,
        files_after=files_after,
        snapshots_before=snapshots_before,
        snapshots_after=snapshots_after,
        seconds=time.perf_counter() - started,
    )


__all__ = [
    "CLEANUP_GRACE_HOURS",
    "DEFAULT_LOAD_BATCH_SIZE",
    "DEFAULT_LOCK_TIMEOUT_SECONDS",
    "DEFAULT_STAGE_WORKERS",
    "DEFAULT_SYNC_BATCH_SIZE",
    "DEFAULT_WRITER_MEMORY_BYTES",
    "DUCKLAKE_EXTENSION",
    "CompactReport",
    "DuckLakeSessionSink",
    "LakeCorpus",
    "LakeCorpusConflictError",
    "LakeError",
    "LakeExtensionMissingError",
    "LakeLayout",
    "LakeLockTimeoutError",
    "LakeMismatch",
    "LakeReader",
    "LakeStatus",
    "LakeUnavailable",
    "RebuildReport",
    "Staging",
    "VerifyReport",
    "attach_lake_for_query",
    "compact_lake",
    "corpus_agent",
    "corpus_session_ids",
    "ducklake_extension_installed",
    "install_ducklake_extension",
    "lake_pending_session_ids",
    "lake_status",
    "load_ducklake",
    "pending_session_ids",
    "rebuild_lake",
    "register_lake_raw",
    "registered_corpora",
    "verify_lake",
    "writer_lock",
]
