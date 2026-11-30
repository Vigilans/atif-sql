# SPDX-License-Identifier: Apache-2.0

"""A single-session, read-only snapshot of a Copilot or Hermes database."""

from __future__ import annotations

import sqlite3
from contextlib import ExitStack, closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from atif_converter.domain.errors import InvalidSessionInput
from atif_converter.infrastructure.confined_file import confined_fds, immutable_database

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class SqliteSession:
    """The selected header and its ordered child rows, from one read transaction."""

    session_id: str
    header: dict[str, Any]
    rows: list[dict[str, Any]]
    key_col: str
    has_visibility: bool


def _columns(db: sqlite3.Connection, table: str) -> dict[str, int]:
    if not db.execute(
        "SELECT 1 FROM pragma_table_list(?) WHERE schema='main' AND type='table'", (table,)
    ).fetchone():
        msg = f"expected ordinary SQLite table {table!r}"
        raise InvalidSessionInput(msg)
    return dict(db.execute("SELECT name, pk FROM pragma_table_info(?)", (table,)))


def _choose(columns: dict[str, int], *choices: str) -> str:
    for column in choices:
        if column in columns:
            return column
    msg = f"expected one of these columns: {', '.join(choices)}"
    raise InvalidSessionInput(msg)


def _session_header(db: sqlite3.Connection, session_id: str | None) -> tuple[str, dict[str, Any]]:
    pk = _choose(_columns(db, "sessions"), "id", "session_id")
    if session_id is None:
        rows = db.execute("SELECT * FROM main.sessions LIMIT 2").fetchall()
        if len(rows) != 1:
            msg = "select a session in the database with --session-id"
            raise InvalidSessionInput(msg)
        row = rows[0]
    else:
        row = db.execute(
            f'SELECT * FROM main.sessions WHERE "{pk}" = ?',  # noqa: S608  # nosec B608 - pk chosen from literal column names
            (session_id,),
        ).fetchone()
        if row is None:
            msg = f"session {session_id!r} absent from database"
            raise InvalidSessionInput(msg)
    return str(row[pk]), dict(row)


def read_sqlite_session(
    path: Path, *, copilot: bool, session_id: str | None, confined_root: Path | None
) -> SqliteSession:
    """Read the requested session and messages under the same SQLite snapshot."""
    table = "turns" if copilot else "messages"
    try:
        with ExitStack() as stack:
            if confined_root is None:
                db = stack.enter_context(
                    closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True))
                )
            else:
                directory, fd = confined_fds(path, confined_root, stack)
                db = immutable_database(directory, path.name, fd, stack)
            db.setconfig(sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA, False)  # noqa: FBT003 - positional-only sqlite3 API
            db.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_VIEW, False)  # noqa: FBT003 - positional-only sqlite3 API
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            sid, header = _session_header(db, session_id)
            cols = _columns(db, table)
            fk = _choose(cols, "session_id", "session")
            order = (
                _choose(cols, "turn_index")
                if copilot
                else _choose(cols, "position", "id", "timestamp", "created_at")
            )
            # A rowid stays unambiguous even when a schema numbers message ids per session.
            key = "id" if cols.get("id") == 1 and sum(cols.values()) == 1 else "rowid"
            hidden = "0"
            fields = ["t.*"]
            has_visibility = not copilot and {"active", "compacted"} <= cols.keys()
            if has_visibility:
                hidden = "(COALESCE(t.active, 1) = 0 AND COALESCE(t.compacted, 0) = 0)"
                fields = [f"t.{col}" for col in ("timestamp", "created_at") if col in cols]
                fields.extend(
                    f"CASE WHEN NOT {hidden} THEN t.{col} END AS {col}"
                    for col in (
                        "role",
                        "content",
                        "text",
                        "reasoning_content",
                        "reasoning",
                        "tool_calls",
                        "tool_call_id",
                    )
                    if col in cols
                )
            projection = ", ".join(
                (f"t.{key} AS _atif_key", f"{hidden} AS _atif_withdrawn", *fields)
            )
            query = f"SELECT {projection} FROM main.{table} AS t WHERE t.{fk} = ? ORDER BY t.{order}, t.{key}"  # noqa: S608  # nosec B608 - identifiers selected from fixed literals, session bound
            rows = [dict(row) for row in db.execute(query, (sid,))]
            return SqliteSession(sid, header, rows, key, has_visibility)
    except (OSError, sqlite3.Error) as exc:
        msg = f"cannot read session database {path}: {exc}"
        raise InvalidSessionInput(msg) from exc
