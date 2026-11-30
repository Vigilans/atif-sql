# SPDX-License-Identifier: Apache-2.0

"""Pointer lake row parity, UDF pruning, and atomic replacement."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pytest
from duck_fixtures import SESSION_IDS, build_corpus
from duckdb.func import PythonUDFType
from sql_text_audit import audit_source

from atif_duck.domain.catalog import VIEW_NAMES, VIEW_SCHEMA
from atif_duck.infrastructure import index_lake
from atif_duck.infrastructure.index_lake import IndexSession, sync_index_lake
from atif_duck.infrastructure.lake import LakeCorpus, LakeLayout, LakeReader, attach_lake_for_query
from atif_duck.infrastructure.registry import register


def _session(corpus: Path, session_id: str, values: dict[str, str]) -> IndexSession:
    directory = corpus / "sessions" / session_id
    trajectory = json.loads((directory / "trajectory.json").read_bytes())
    for step in trajectory["steps"]:
        if "reasoning_content" in step:
            key = str(len(values))
            values[key] = step.pop("reasoning_content")
            step["_reasoning_ref"] = key
        for result in step.get("observation", {}).get("results", []):
            key = str(len(values))
            values[key] = json.dumps(result.pop("content"))
            result["_content_ref"] = key
    return IndexSession(
        session_id,
        trajectory,
        (directory / "edges.jsonl").read_text().splitlines(),
        (directory / "session_events.jsonl").read_text().splitlines()
        if (directory / "session_events.jsonl").exists()
        else [],
        json.loads((directory / "loss_report.json").read_bytes()),
        json.loads((directory / "meta.json").read_bytes()),
    )


def test_pointer_views_preserve_rows_and_only_read_projected_cells(tmp_path: Path) -> None:
    corpus = LakeCorpus(build_corpus(tmp_path / "reference"), "claude-code")
    layout = LakeLayout(tmp_path / "index" / "lake")
    values: dict[str, str] = {}
    sessions = [_session(corpus.root, sid, values) for sid in SESSION_IDS]
    source = tmp_path / "source"
    sync_index_lake(layout, corpus=corpus, source_root=source, sessions=sessions, deleted=[])
    calls: list[list[str]] = []

    def deref(refs: Any) -> Any:
        keys = refs.to_pylist()
        calls.append(keys)
        return pa.array([values[key] for key in keys])

    with duckdb.connect() as pointer, duckdb.connect() as reference:
        register(reference, corpus.root)
        reader = attach_lake_for_query(
            pointer, layout, corpus_root=corpus.root, all_corpora=False, index=True
        )
        assert isinstance(reader, LakeReader)
        assert reader.index_source_roots == (source,)
        pointer.create_function(
            "_deref_ref", deref, ["VARCHAR"], "VARCHAR", type=PythonUDFType.ARROW
        )
        register(pointer, corpus.root, lake=reader)
        pointer.execute(
            "SELECT session_id, step_id, tool_use_id, is_error FROM tool_results"
        ).fetchall()
        pointer.execute("SELECT message FROM steps").fetchall()
        assert calls == []
        rows = pointer.execute(
            "SELECT content FROM tool_results WHERE session_id=? AND step_id=2", [SESSION_IDS[0]]
        ).fetchall()
        assert sorted(row[0] for row in rows) == sorted(
            [json.dumps("Todos have been modified successfully"), json.dumps("Agent started")]
        )
        assert sorted(key for batch in calls for key in batch) == ["0", "1"]
        for view in VIEW_NAMES:
            schema = pointer.execute(f"DESCRIBE {view}").fetchall()
            assert tuple(row[:2] for row in schema) == VIEW_SCHEMA[view], view
            query = f"SELECT * FROM {view}"
            assert sorted(pointer.execute(query).fetchall(), key=repr) == sorted(
                reference.execute(query).fetchall(), key=repr
            ), view
        assert pointer.execute(
            "SELECT count(content), count(_content_ref) FROM atif_lake.tool_results"
        ).fetchone() == (
            0,
            len(values)
            - sum(
                "_reasoning_ref" in step
                for session in sessions
                for step in session.trajectory["steps"]
            ),
        )
        assert pointer.execute(
            "SELECT count(reasoning_content) FROM atif_lake.steps"
        ).fetchone() == (0,)


def test_load_releases_each_byte_bounded_arrow_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atif_duck.infrastructure import columnar
    from atif_duck.infrastructure.lake import index_transaction

    corpus = LakeCorpus(build_corpus(tmp_path / "reference"), "codex")
    layout = LakeLayout(tmp_path / "index/lake")
    session = _session(corpus.root, SESSION_IDS[0], {})
    budget = 512
    monkeypatch.setattr(columnar, "_BATCH_BYTES", budget)
    registrations: list[str] = []
    register_arrow = duckdb.DuckDBPyConnection.register

    def record(con: duckdb.DuckDBPyConnection, name: str, batch: Any) -> duckdb.DuckDBPyConnection:
        assert not con.execute(
            "SELECT view_name FROM duckdb_views() WHERE view_name LIKE 'idx_%'"
        ).fetchall()
        rows = batch.to_pylist()
        assert (
            len(rows) == 1
            or sum(len(v.encode()) for row in rows for v in row.values() if v) <= budget
        )
        registrations.append(name)
        return register_arrow(con, name, batch)

    monkeypatch.setattr(duckdb.DuckDBPyConnection, "register", record)
    with index_transaction(layout) as con:
        sync_index_lake(
            layout,
            corpus=corpus,
            source_root=tmp_path,
            sessions=[session],
            deleted=[],
            transaction=con,
        )
        assert not con.execute(
            "SELECT view_name FROM duckdb_views() WHERE view_name LIKE 'idx_%'"
        ).fetchall()
        assert (
            con.execute("SELECT started_at FROM atif_lake.sessions").fetchall()
            == con.execute("SELECT min(ts) FROM atif_lake.steps").fetchall()
        )
    assert registrations.count("idx_steps") > 1


def test_failed_replacement_preserves_reader_and_writer(tmp_path: Path) -> None:
    corpus = LakeCorpus(build_corpus(tmp_path / "reference"), "claude-code")
    layout = LakeLayout(tmp_path / "index" / "lake")
    session = _session(corpus.root, SESSION_IDS[0], {})
    sync_index_lake(layout, corpus=corpus, source_root=tmp_path, sessions=[session], deleted=[])

    def interrupted() -> IndexSession:
        msg = "synthetic conversion failure"
        raise ValueError(msg)

    with pytest.raises(ValueError, match="synthetic conversion failure"):
        sync_index_lake(
            layout,
            corpus=corpus,
            source_root=tmp_path,
            sessions=(interrupted() for _ in range(1)),
            deleted=[session.session_id],
        )
    sync_index_lake(layout, corpus=corpus, source_root=tmp_path, sessions=[], deleted=[])
    with duckdb.connect() as con:
        assert isinstance(
            attach_lake_for_query(
                con, layout, corpus_root=corpus.root, all_corpora=False, index=True
            ),
            LakeReader,
        )
        assert con.execute("SELECT session_id FROM atif_lake.sessions").fetchall() == [
            (session.session_id,)
        ]


def test_agent_scope_selects_all_matching_custom_roots_or_one_preferred_root(
    tmp_path: Path,
) -> None:
    layout = LakeLayout(tmp_path / "index/lake")
    source = build_corpus(tmp_path / "fixture")
    for name, agent in (("a", "codex"), ("b", "codex"), ("c", "claude-code")):
        sync_index_lake(
            layout,
            corpus=LakeCorpus(tmp_path / "index/corpus" / name, agent),
            source_root=tmp_path / f"source-{name}",
            sessions=[_session(source, SESSION_IDS[0], {})],
            deleted=[],
        )
    for preferred, names in (("default", ["a", "b"]), ("a", ["a"])):
        with duckdb.connect() as con:
            reader = attach_lake_for_query(
                con,
                layout,
                corpus_root=tmp_path / preferred,
                all_corpora=False,
                index=True,
                index_agent="codex",
            )
            assert isinstance(reader, LakeReader)
            assert reader.corpus_roots == tuple(tmp_path / "index/corpus" / name for name in names)
            assert reader.index_source_roots == tuple(tmp_path / f"source-{name}" for name in names)
            con.create_function("_deref_ref", str.upper, ["VARCHAR"], "VARCHAR")
            register(con, tmp_path / preferred, lake=reader, skip_vss=True)
            assert con.execute("SELECT corpus FROM sessions ORDER BY 1").fetchall() == [
                (name,) for name in names
            ]


def test_repeated_refresh_reclaims_expired_files_and_keeps_open_reader(tmp_path: Path) -> None:
    from atif_duck.infrastructure.lake import lake_status

    corpus = LakeCorpus(build_corpus(tmp_path / "reference"), "claude-code")
    layout = LakeLayout(tmp_path / "index/lake")
    first, second = (_session(corpus.root, sid, {}) for sid in SESSION_IDS[:2])

    def publish(session: IndexSession, deleted: tuple[str, ...] = ()) -> None:
        sync_index_lake(
            layout, corpus=corpus, source_root=tmp_path, sessions=[session], deleted=deleted
        )

    publish(first)
    initial_live = lake_status(layout).data_files
    for _ in range(8):
        publish(first)
    before = lake_status(layout)
    assert before.data_files <= 2 * initial_live
    # Simulate a dormant index. A reader opening its last published catalog
    # today still needs yesterday's files after the writer replaces its rows.
    with duckdb.connect(str(layout.catalog_path)) as catalog:
        catalog.execute("UPDATE ducklake_snapshot SET snapshot_time = now() - INTERVAL 2 HOUR")
    past = time.time() - 7200
    old_files = set(layout.data_dir.rglob("*.parquet"))
    for path in old_files:
        os.utime(path, (past, past))
    with duckdb.connect() as reader:
        binding = attach_lake_for_query(
            reader, layout, corpus_root=corpus.root, all_corpora=False, index=True
        )
        assert isinstance(binding, LakeReader)
        publish(second, (first.session_id,))
        assert lake_status(layout).snapshots < before.snapshots
        assert set(binding.grants) <= set(layout.data_dir.rglob("*.parquet"))
        assert reader.execute("SELECT session_id FROM atif_lake.sessions").fetchall() == [
            (first.session_id,)
        ]
    # The deletion queue's grace starts at retirement, independently of each file's mtime.
    with duckdb.connect(str(layout.catalog_path)) as catalog:
        catalog.execute(
            "UPDATE ducklake_files_scheduled_for_deletion SET schedule_start = now() - INTERVAL 2 HOUR"
        )
    for _ in range(8):
        publish(second)
    remaining = set(layout.data_dir.rglob("*.parquet"))
    assert len(remaining & old_files) <= initial_live
    assert lake_status(layout).data_files <= 2 * initial_live


def test_index_statement_text_is_constant() -> None:
    audit = audit_source(Path(index_lake.__file__).read_text())
    assert audit.audited
    assert not audit.violations, audit.violations
