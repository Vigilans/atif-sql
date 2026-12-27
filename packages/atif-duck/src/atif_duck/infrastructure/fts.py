# SPDX-License-Identifier: Apache-2.0

"""Per-corpus Lance inverted indexes over normalized step messages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loguru import logger

from atif_duck.domain.lake import LAKE_ALIAS
from atif_duck.domain.sql_literal import SqlFragment, sql_literal
from atif_platform.locks import lock_exclusive

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import duckdb


_TABLE = "lance_fts_store.main.steps"
_MAX_HITS = 10_000
_SHAPE = "uuid VARCHAR, session_id VARCHAR, trajectory_id VARCHAR, step_id BIGINT, score DOUBLE"
EMPTY_FTS = SqlFragment(
    "SELECT NULL::VARCHAR AS uuid, NULL::VARCHAR AS session_id, NULL::VARCHAR AS trajectory_id, "
    "NULL::BIGINT AS step_id, NULL::DOUBLE AS score WHERE false"
)


def _spaced(text: SqlFragment) -> SqlFragment:
    return SqlFragment(
        rf"trim(regexp_replace(regexp_replace({text}, '([\p{{Han}}\p{{Hiragana}}\p{{Katakana}}\p{{Hangul}}])', ' \1 ', 'g'), '\s+', ' ', 'g'))"
    )


_INSERT = (
    f"INSERT INTO {_TABLE} SELECT session_id, trajectory_id, step_id, "  # noqa: S608  # nosec B608 - normalized column constants
    f"json_extract_string(source_uuids, '$[0]'), {_spaced(SqlFragment('message'))} "
    "FROM fts_source WHERE message IS NOT NULL AND length(trim(message)) > 0"
)


def fts_snapshot(con: duckdb.DuckDBPyConnection) -> str:
    """Identify the attached pointer snapshot across schema rebuilds."""
    [(number, time)] = con.execute(
        "SELECT snapshot_id, epoch_us(snapshot_time) FROM ducklake_snapshots(?) "
        "ORDER BY snapshot_id DESC LIMIT 1",
        [LAKE_ALIAS],
    ).fetchall()
    return f"lake:{number}:{time}"


def _ready_snapshot(marker: Path) -> str | None:
    try:
        return marker.read_text(encoding="ascii")
    except (FileNotFoundError, UnicodeError):
        return None


def _manifest(root: Path) -> dict[str, int]:
    from atif_duck.infrastructure.lake import corpus_session_ids

    # Materialization commits a session by publishing its meta.json last.
    return {
        sid: (root / "sessions" / sid / "meta.json").stat().st_mtime_ns
        for sid in corpus_session_ids(root)
    }


def _current_marker(root: Path, con: duckdb.DuckDBPyConnection | None) -> str | None:
    namespace = root / "fts_lance"
    marker = _ready_snapshot(namespace / ".ready")
    if not marker or not (namespace / "steps.lance").is_dir():
        return None
    if marker.startswith("lake:"):
        return marker if con is None or marker == fts_snapshot(con) else None
    return marker if marker == json.dumps(_manifest(root)) else None


def fts_needs_sync(root: Path, con: duckdb.DuckDBPyConnection | None = None) -> bool:
    """Check the corpus store against its sessions or the attached pointer catalog."""
    return _current_marker(root, con) is None


@dataclass(frozen=True)
class _Update:
    marker: str
    ids: Sequence[str] | None  # None replaces every row.


@dataclass(frozen=True)
class PointerUpdate(_Update):
    """A partition delta between two published pointer snapshots."""

    previous: str


def _materialized_update(root: Path, prior: str | None) -> _Update:
    current = _manifest(root)
    try:
        previous = json.loads(prior or "null")
    except ValueError:
        previous = None
    ids = None
    if isinstance(previous, dict):
        ids = sorted(
            sid for sid in current.keys() | previous.keys() if current.get(sid) != previous.get(sid)
        )
    return _Update(json.dumps(current), ids)


def _write_rows(con: duckdb.DuckDBPyConnection, namespace: Path, ids: Sequence[str] | None) -> None:
    if ids is None:
        if (namespace / "steps.lance").is_dir():
            con.execute(f"DELETE FROM {_TABLE}")  # noqa: S608  # nosec B608 - constant table
        else:
            con.execute(
                f"CREATE TABLE {_TABLE} (session_id VARCHAR, trajectory_id VARCHAR, step_id BIGINT, uuid VARCHAR, text VARCHAR) WITH (data_storage_version = '2.2')"
            )
        con.execute(_INSERT)
        con.execute(f"CREATE INDEX step_text ON {_TABLE}(text) USING INVERTED WITH (replace=true)")
    elif ids:
        con.execute(
            f"MERGE INTO {_TABLE} AS target USING (SELECT unnest(?::VARCHAR[]) AS session_id) AS gone ON target.session_id = gone.session_id WHEN MATCHED THEN DELETE",
            [list(ids)],
        )
        con.execute(f"{_INSERT} AND list_contains(?, session_id)", [list(ids)])
        con.execute(f"ALTER INDEX step_text ON {_TABLE} OPTIMIZE")


def sync_fts(
    con: duckdb.DuckDBPyConnection,
    root: Path,
    *,
    pointer: PointerUpdate | None = None,
    maintain: bool = False,
    raw: bool = False,
    install: bool = False,
) -> None:
    """Publish the per-corpus index only after its committed Lance rows and index agree."""
    import duckdb

    from atif_duck.infrastructure.registry import (
        install_lance_extension,
        load_lance_extension,
        register_raw,
    )

    namespace = root / "fts_lance"
    ready = namespace / ".ready"
    try:
        if not load_lance_extension(con):
            if not install:
                logger.warning("Skipping lexical index sync: the lance extension is unavailable")
                return
            install_lance_extension(con)
        namespace.mkdir(parents=True, exist_ok=True)
        with (namespace / ".lock").open("a") as lock:
            lock_exclusive(lock.fileno())
            prior = _ready_snapshot(ready) if (namespace / "steps.lance").is_dir() else None
            update = pointer or _materialized_update(root, prior)
            if pointer and prior != pointer.previous:
                update = _Update(pointer.marker, None)
            if not maintain and prior == update.marker and update.ids == []:
                return
            if not maintain and not update.ids and update.ids is not None:
                # A pointer transaction advanced the catalog without changing this corpus.
                ready.write_text(update.marker, encoding="ascii")
                return
            ready.unlink(missing_ok=True)
            if raw:
                register_raw(
                    con,
                    root,
                    session_ids=update.ids if update.ids is not None else list(_manifest(root)),
                )
                con.execute("CREATE OR REPLACE TEMP VIEW fts_source AS SELECT * FROM v_raw_steps")
            else:
                con.execute(
                    f"CREATE OR REPLACE TEMP VIEW fts_source AS SELECT * FROM {LAKE_ALIAS}.steps "  # noqa: S608  # nosec B608 - constant table and quoted corpus name
                    f"WHERE corpus = {sql_literal(root.name)}"
                )
            con.execute(f"ATTACH {sql_literal(str(namespace))} AS lance_fts_store (TYPE LANCE)")
            try:
                _write_rows(con, namespace, update.ids)
                if maintain:
                    con.execute(f"OPTIMIZE {_TABLE}")
                    con.execute(f"ALTER INDEX step_text ON {_TABLE} OPTIMIZE")
                    con.execute(f"VACUUM LANCE {_TABLE} WITH (older_than_seconds = 3600)")
            finally:
                con.execute("DETACH lance_fts_store")
            ready.write_text(update.marker, encoding="ascii")
    except (OSError, duckdb.Error) as exc:
        logger.warning("Skipping lexical index sync at {}: {}", namespace, exc)


def sync_materialized_fts(root: Path) -> None:
    """Update changed sessions from the local corpus using the installed extension."""
    import duckdb

    with duckdb.connect(
        config={"autoinstall_known_extensions": False, "autoload_known_extensions": False}
    ) as con:
        sync_fts(con, root, raw=True)


def _bind_stores(reader: duckdb.DuckDBPyConnection, roots: Sequence[Path]) -> None:
    searches = []
    for i, root in enumerate(roots):
        alias = f"fts_{int(i)}"
        reader.execute(f"ATTACH {sql_literal(str(root / 'fts_lance'))} AS {alias} (TYPE LANCE)")
        searches.append(
            "SELECT uuid, session_id, trajectory_id, step_id, _score::DOUBLE AS score "  # noqa: S608  # nosec B608 - private catalog alias
            f"FROM lance_fts({sql_literal(alias + '.main.steps')}, 'text', "
            f"{_spaced(SqlFragment('query_text'))}, k := k)"
        )
    reader.execute(
        f"CREATE MACRO bm25_search(query_text, k) AS TABLE ({' UNION ALL '.join(searches)} ORDER BY score DESC, session_id, step_id LIMIT k)"
    )


def register_fts(
    con: duckdb.DuckDBPyConnection, roots: Sequence[Path], *, pointer: bool = False
) -> SqlFragment:
    """Bind ready stores in an isolated reader and expose only their scoped top-k results."""
    import duckdb

    from atif_duck.infrastructure.registry import load_lance_extension

    if con.execute(
        "SELECT 1 FROM duckdb_functions() WHERE function_name = '_atif_bm25_hits'"
    ).fetchall():
        con.remove_function("_atif_bm25_hits")
    markers = {
        root: marker
        for root in roots
        if (marker := _current_marker(root, con if pointer else None))
    }
    if not markers:
        return EMPTY_FTS
    [(memory_limit, temp_directory)] = con.execute(
        "SELECT current_setting('memory_limit'), current_setting('temp_directory')"
    ).fetchall()
    reader = duckdb.connect(
        config={
            "threads": 1,
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
        }
    )
    try:
        reader.execute("SET memory_limit = ?", [memory_limit])
        reader.execute("SET temp_directory = ?", [temp_directory])
        if not load_lance_extension(reader):
            reader.close()
            return EMPTY_FTS
        _bind_stores(reader, tuple(markers))
        reader.execute(
            "SET allowed_directories = ?", [[temp_directory]] if temp_directory else [[]]
        )
        reader.execute("SET allowed_paths=[]")
        reader.execute("SET enable_external_access=false")
        reader.execute("SET lock_configuration=true")
    except duckdb.Error as exc:
        reader.close()
        logger.warning("Skipping lexical index registration: {}", exc)
        return EMPTY_FTS

    def current() -> bool:
        return all(
            _ready_snapshot(root / "fts_lance" / ".ready") == marker
            for root, marker in markers.items()
        )

    def hits(query: str, k: int) -> list[tuple[Any, ...]]:
        if k <= 0 or not query.strip() or not current():
            return []
        if k > _MAX_HITS:
            msg = f"bm25_search k must be at most {_MAX_HITS}"
            raise ValueError(msg)
        with reader.cursor() as cursor:
            rows = cursor.execute("SELECT * FROM bm25_search(?, ?)", [query, k]).fetchall()
        return rows if current() else []

    con.create_function(
        "_atif_bm25_hits", hits, ["VARCHAR", "BIGINT"], f"STRUCT({_SHAPE})[]", side_effects=True
    )
    return SqlFragment(
        "SELECT hit.* FROM (SELECT unnest(_atif_bm25_hits(query_text, k)) AS hit FROM (SELECT 1 WHERE random() >= 0)) ORDER BY hit.score DESC, hit.session_id, hit.step_id"
    )
