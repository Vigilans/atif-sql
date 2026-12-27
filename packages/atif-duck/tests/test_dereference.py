# SPDX-License-Identifier: Apache-2.0

"""The Python index UDF obeys the query sandbox and DuckDB projection pruning."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import duckdb
import pytest
import zstandard

from atif_duck.infrastructure import dereference


def _span(path: Path, offset: int, raw: bytes, selector: str) -> dict[str, object]:
    return {
        "path": str(path),
        "kind": "jsonl_zst" if path.suffix == ".zst" else "jsonl",
        "off": offset,
        "len": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "sel": selector,
    }


def _ref(*spans: dict[str, object]) -> str:
    return json.dumps({"v": 1, "spans": spans})


def _decode(record: dict[str, Any], selector: object) -> str:
    return str(record.pop(str(selector)))


def test_read_only_query_prunes_projection_and_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "main.jsonl"
    lines = [json.dumps({"msg": f"output {i}"}).encode() + b"\n" for i in range(6)]
    path.write_bytes(b"".join(lines))
    batches: list[list[str | None]] = []
    original = dereference._batch

    def observed(
        values: Sequence[str | None], roots: Sequence[Path], decode: dereference.DecodeSpan
    ) -> list[str | None]:
        batches.append(list(values))
        return original(values, roots, decode)

    monkeypatch.setattr(dereference, "_batch", observed)
    with duckdb.connect() as con:
        dereference.register_dereference(con, [tmp_path], _decode)
        con.execute(
            "CREATE TABLE payloads(session_id VARCHAR, step_id INT, tool_use_id VARCHAR, is_error BOOLEAN, ref VARCHAR)"
        )
        refs = [
            _ref(_span(path, sum(map(len, lines[:i])), line, "msg")) for i, line in enumerate(lines)
        ]
        con.executemany(
            "INSERT INTO payloads VALUES ('abc', ?, 'tool', false, ?)", list(enumerate(refs))
        )
        con.execute(
            "CREATE VIEW tool_results AS SELECT * EXCLUDE(ref), _deref_ref(ref) AS content FROM payloads"
        )
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
        assert con.execute(
            "SELECT session_id, step_id, tool_use_id, is_error FROM tool_results"
        ).fetchall() == [("abc", i, "tool", False) for i in range(6)]
        assert batches == []
        assert con.execute(
            "SELECT content FROM tool_results WHERE session_id = 'abc' AND step_id = 3"
        ).fetchall() == [("output 3",)]
        assert batches == [[refs[3]]]


def test_batch_groups_compressed_spans_and_stops_at_last_requested_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "rollout.jsonl.zst"
    first, second = b'{"answer":"a"}\n', b'{"answer":"b"}\n'
    compressor = zstandard.ZstdCompressor()
    tail = json.dumps({"answer": os.urandom(4 << 20).hex()}).encode() + b"\n"
    path.write_bytes(b"".join(map(compressor.compress, (first, second, tail))))
    a = _span(path, 0, first, "answer")
    b = _span(path, len(first), second, "answer")
    endings: list[int] = []
    original = dereference._compressed_spans

    def observed(stream: Any, spans: Sequence[dereference.Span]) -> Any:
        with os.fdopen(os.dup(stream.fileno()), "rb") as probe:
            yield from original(stream, spans)
            endings.append(probe.tell())

    monkeypatch.setattr(dereference, "_compressed_spans", observed)
    assert dereference._batch([_ref(b, a), _ref(a), _ref(b)], [tmp_path], _decode) == [
        "b\n\na",
        "a",
        "b",
    ]
    assert len(endings) == 1
    assert endings[0] < path.stat().st_size // 4


def test_stale_spans_and_selectors_counted_once_per_query(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = b'{"a":"reply"}\n'
    valid = tmp_path / "valid.jsonl"
    valid.write_bytes(raw)
    short, changed = tmp_path / "short.jsonl", tmp_path / "changed.jsonl"
    short.write_bytes(raw[:-3])
    changed.write_bytes(raw.replace(b"reply", b"wrong"))
    invalid = tmp_path / "bad.jsonl"
    invalid.write_bytes(b"corrupt\n")
    refs = [_ref(_span(path, 0, raw, "a")) for path in (short, changed, tmp_path / "missing.jsonl")]
    refs.extend((_ref(_span(valid, 0, raw, "bad key")), _ref(_span(invalid, 0, b"corrupt\n", "a"))))
    with duckdb.connect() as con:
        warnings = dereference.register_dereference(con, [tmp_path], _decode)
        results = con.execute(
            "SELECT _deref_ref(r) FROM unnest(?::VARCHAR[]) AS t(r)",
            [[*refs * 500, None, _ref(_span(valid, 0, raw, "a"))]],
        ).fetchall()
        assert results == [(None,)] * 2501 + [("reply",)]
        warnings.report()
        warnings.report()
    assert capsys.readouterr().err.splitlines() == [
        "warning: 2500 stale or missing index source refs returned NULL"
    ]


def test_direct_sql_cannot_open_outside_roots(tmp_path: Path) -> None:
    root = tmp_path / "sources"
    root.mkdir()
    outside = tmp_path / "ungranted.jsonl"
    raw = b'{"value":"ungranted"}\n'
    outside.write_bytes(raw)
    link = root / "alias.jsonl"
    link.symlink_to(outside)
    subdir = root / "sidechains"
    subdir.symlink_to(tmp_path, target_is_directory=True)
    with duckdb.connect() as con:
        dereference.register_dereference(con, [root], _decode)
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
        for path in (
            Path("/etc/passwd"),
            outside,
            link,
            root / ".." / outside.name,
            subdir / outside.name,
        ):
            assert con.execute(
                "SELECT _deref_ref(?)", [_ref(_span(path, 0, raw, "value"))]
            ).fetchone() == (None,)


def test_sqlite_points_are_read_only_and_identifiers_are_data(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    path = root / ("sessions %3F;#.db" if os.name == "nt" else "sessions ?;#.db")
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE sessions(key TEXT PRIMARY KEY, payload VARCHAR)")
        db.execute("INSERT INTO sessions VALUES (?, ?)", ("x' OR 1=1--", "point lookup"))
        db.commit()
    base = {
        "v": 1,
        "kind": "sqlite",
        "path": str(path),
        "table": "sessions",
        "key_col": "key",
        "key_val": "x' OR 1=1--",
        "val_col": "payload",
        "sha256": hashlib.sha256(b"point lookup").hexdigest(),
    }
    alias = root / "alias.db"
    alias.symlink_to(path)
    with duckdb.connect() as con:
        dereference.register_dereference(con, [root], _decode)
        changes = [
            {},
            {"key_val": "bogus"},
            {"table": 'sessions"; DELETE FROM sessions --'},
            {"val_col": "unknown"},
            {"path": str(alias)},
        ]
        refs = [json.dumps(base | change) for change in changes]
        refs += [
            json.dumps(base | {"sha256": "0" * 64}),
            json.dumps({k: v for k, v in base.items() if k != "sha256"}),
        ]
        assert con.execute("SELECT _deref_ref(r) FROM unnest(?) AS t(r)", [refs]).fetchall() == [
            ("point lookup",),
            (None,),
            (None,),
            (None,),
            (None,),
            (None,),
            (None,),
        ]
    assert sorted(root.iterdir()) == sorted([path, alias])
