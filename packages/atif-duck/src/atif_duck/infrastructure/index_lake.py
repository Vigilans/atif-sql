# SPDX-License-Identifier: Apache-2.0

"""Project converted sessions directly into the live pointer lake."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING, Any

from atif_duck.domain.columnar import SESSION_COLUMNS
from atif_duck.domain.lake import DELETE_SESSIONS_SQL, INSERT_SQL, LAKE_ALIAS
from atif_duck.domain.raw_readers import EDGE_COLUMNS, LOSS_REPORT_COLUMNS, META_COLUMNS
from atif_duck.domain.sql_literal import sql_literal
from atif_duck.infrastructure.columnar import owned_steps, string_batches, string_schema
from atif_duck.infrastructure.lake import index_writer
from atif_duck.infrastructure.projections import (
    CALL_COLUMNS,
    EVENT_COLUMNS,
    RESULT_COLUMNS,
    WHOLE_STEP,
    render,
    step_columns,
    step_key_columns,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    import duckdb

    from atif_duck.infrastructure.lake import LakeCorpus, LakeLayout


@dataclass(frozen=True, slots=True)
class IndexSession:
    """A converted session with heavy cells replaced by source selectors."""

    session_id: str
    trajectory: Mapping[str, Any]
    edges_lines: Sequence[str]
    events_lines: Sequence[str]
    loss_report: Mapping[str, Any]
    meta: Mapping[str, Any]


# Each source is a batch of in-memory Arrow strings. Use the same JSON
# projections as the corpus reader so timestamps, structs and JSON values
# keep their exact DuckDB types and serialization on both paths.
_RAW_VIEWS = {
    "sessions": (
        "CREATE OR REPLACE TEMP VIEW v_raw_trajectories AS SELECT session_id_path, "  # noqa: S608  # nosec B608 - catalog and projection constants
        f"directory || {sql_literal(os.sep + 'trajectory.json')} AS trajectory_path, "
        f"unnest(json_transform(header, {sql_literal(json.dumps(dict(SESSION_COLUMNS[1:])))})) FROM idx_heads"
    ),
    "loss_reports": (
        "CREATE OR REPLACE TEMP VIEW v_raw_loss_reports AS SELECT session_id_path, "  # noqa: S608  # nosec B608 - catalog and projection constants
        f"directory || {sql_literal(os.sep + 'loss_report.json')} AS report_path, "
        f"unnest(json_transform(loss, {sql_literal(json.dumps(LOSS_REPORT_COLUMNS))})) FROM idx_heads"
    ),
    "session_meta": (
        "CREATE OR REPLACE TEMP VIEW v_raw_meta AS SELECT session_id_path, "  # noqa: S608  # nosec B608 - catalog and projection constants
        f"unnest(json_transform(meta, {sql_literal(json.dumps(META_COLUMNS))})) FROM idx_heads"
    ),
    "edges": (
        "CREATE OR REPLACE TEMP VIEW v_raw_edges AS SELECT session_id_path, "  # noqa: S608  # nosec B608 - catalog and projection constants
        f"unnest(json_transform(edge, {sql_literal(json.dumps(EDGE_COLUMNS))})) FROM idx_edges"
    ),
    "session_events": f"CREATE OR REPLACE TEMP VIEW v_raw_session_events AS SELECT session_id, {render(EVENT_COLUMNS)} FROM idx_events",  # noqa: S608  # nosec B608 - catalog and projection constants
    "steps": (
        f"CREATE OR REPLACE TEMP VIEW v_raw_steps AS SELECT session_id, {render(step_columns(WHOLE_STEP))}, "  # noqa: S608  # nosec B608 - catalog and projection constants
        "json_extract_string(step, '$._reasoning_ref') AS _reasoning_ref FROM idx_steps"
    ),
    "tool_calls": (
        "CREATE OR REPLACE TEMP VIEW v_raw_tool_calls AS "  # noqa: S608  # nosec B608 - catalog and projection constants
        f"SELECT session_id, {render(step_key_columns(WHOLE_STEP))}, {render(CALL_COLUMNS)} "  # nosec B608 - projection constants
        "FROM (SELECT *, unnest(json_extract(step, '$.tool_calls[*]')) AS call FROM idx_steps)"
    ),
    "tool_results": (
        "CREATE OR REPLACE TEMP VIEW v_raw_tool_results AS "  # noqa: S608  # nosec B608 - catalog and projection constants
        f"SELECT session_id, {render(step_key_columns(WHOLE_STEP))}, {render(RESULT_COLUMNS)}, "  # nosec B608 - projection constants
        "json_extract_string(res, '$._content_ref') AS _content_ref "
        "FROM (SELECT *, unnest(json_extract(step, '$.observation.results[*]')) AS res FROM idx_steps)"
    ),
}
_INDEX_INSERTS = INSERT_SQL | {
    name: f"INSERT INTO {LAKE_ALIAS}.{name} BY NAME SELECT ? AS corpus, ? AS agent, * FROM v_raw_{name}"  # noqa: S608  # nosec B608 - catalog and projection constants
    for name in ("steps", "tool_results")
}


def _insert_rows(
    con: duckdb.DuckDBPyConnection,
    corpus: LakeCorpus,
    table: str,
    columns: tuple[str, ...],
    rows: Iterable[tuple[str | None, ...]],
    targets: tuple[str, ...],
) -> None:
    for batch in string_batches(rows, string_schema(columns)):
        if not batch.num_rows:
            continue
        con.register(table, batch)
        try:
            for name in targets:
                if name == "sessions":
                    # The session projection takes min(ts) across all of its step batches.
                    con.execute(
                        f"CREATE OR REPLACE TEMP VIEW v_raw_steps AS SELECT session_id, ts FROM {LAKE_ALIAS}.steps "  # noqa: S608  # nosec B608 - catalog constant
                        "WHERE (corpus, session_id) IN (SELECT corpus, session_id_path FROM idx_heads)"
                    )
                con.execute(_RAW_VIEWS[name])
                con.execute(_INDEX_INSERTS[name], [corpus.name, corpus.agent])
        finally:
            con.unregister(table)


def _load(
    con: duckdb.DuckDBPyConnection, corpus: LakeCorpus, batch: Sequence[IndexSession]
) -> None:
    _insert_rows(
        con,
        corpus,
        "idx_steps",
        ("session_id", "trajectory_key", "embedded", "step"),
        (
            (s.session_id, key, embedded, json.dumps(step, separators=(",", ":")))
            for s in batch
            for key, embedded, step in owned_steps(s.trajectory, s.session_id)
        ),
        ("steps", "tool_calls", "tool_results"),
    )
    _insert_rows(
        con,
        corpus,
        "idx_heads",
        ("corpus", "session_id_path", "directory", "header", "loss", "meta"),
        (
            (
                corpus.name,
                s.session_id,
                str(corpus.root / "sessions" / s.session_id),
                json.dumps(
                    {k: s.trajectory[k] for k, _ in SESSION_COLUMNS[1:] if k in s.trajectory}
                ),
                json.dumps(s.loss_report),
                json.dumps(s.meta),
            )
            for s in batch
        ),
        ("sessions", "loss_reports", "session_meta"),
    )
    _insert_rows(
        con,
        corpus,
        "idx_edges",
        ("session_id_path", "edge"),
        ((s.session_id, line) for s in batch for line in s.edges_lines),
        ("edges",),
    )
    _insert_rows(
        con,
        corpus,
        "idx_events",
        ("session_id", "ev"),
        ((s.session_id, line) for s in batch for line in s.events_lines),
        ("session_events",),
    )


def sync_index_lake(
    layout: LakeLayout,
    *,
    corpus: LakeCorpus,
    source_root: Path,
    sessions: Iterable[IndexSession | str],
    deleted: Sequence[str],
    transaction: duckdb.DuckDBPyConnection | None = None,
    install_fts: bool = False,
) -> None:
    """Replace changed sessions and remove deleted sessions in one published snapshot."""
    changed = list(deleted)
    with index_writer(
        layout,
        corpus,
        source_root,
        changed=changed,
        install_fts=install_fts,
        transaction=transaction,
    ) as con:
        if deleted:
            for statement in DELETE_SESSIONS_SQL.values():
                con.execute(statement, [corpus.name, list(deleted)])
        for batch in batched(sessions, 16, strict=False):
            # A previously populated transcript can now have no convertible records.
            ids = [s if isinstance(s, str) else s.session_id for s in batch]
            changed.extend(ids)
            for statement in DELETE_SESSIONS_SQL.values():
                con.execute(statement, [corpus.name, ids])
            populated = [s for s in batch if isinstance(s, IndexSession)]
            if populated:
                _load(con, corpus, populated)


__all__ = ["IndexSession", "sync_index_lake"]
