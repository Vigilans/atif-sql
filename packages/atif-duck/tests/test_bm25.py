# SPDX-License-Identifier: Apache-2.0

"""Step-level lexical retrieval over the durable lake and the pointer index."""

from __future__ import annotations

import json
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pytest
from duck_fixtures import SESSION_IDS, build_corpus, republish
from test_index_lake import _session

from atif_cli.index import run_index
from atif_corpus.infrastructure.settings import CorpusSettings
from atif_duck.domain.sql_literal import sql_literal
from atif_duck.infrastructure import lake, registry
from atif_duck.infrastructure.fts import fts_needs_sync, sync_materialized_fts
from atif_duck.infrastructure.index_lake import sync_index_lake
from atif_duck.infrastructure.lake import (
    DuckLakeSessionSink,
    LakeCorpus,
    LakeLayout,
    LakeReader,
    attach_lake_for_query,
    compact_lake,
    index_transaction,
    rebuild_lake,
)
from atif_duck.infrastructure.registry import register


@contextmanager
def _reader(
    layout: LakeLayout,
    root: Path,
    *,
    all_corpora: bool = False,
    index_agent: str | None = None,
) -> Generator[duckdb.DuckDBPyConnection]:
    with duckdb.connect() as con:
        reader = attach_lake_for_query(
            con,
            layout,
            corpus_root=root,
            all_corpora=all_corpora,
            index=index_agent is not None,
            index_agent=index_agent,
        )
        assert isinstance(reader, LakeReader), reader
        if index_agent is not None:
            con.create_function("_deref_ref", str.upper, ["VARCHAR"], "VARCHAR")
        register(con, root, lake=reader, skip_vss=True)
        con.execute("SET allowed_paths = ?", [[str(path) for path in reader.grants]])
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")
        yield con


def _hits(
    con: duckdb.DuckDBPyConnection, query: str, k: int = 20
) -> list[tuple[str | None, str, str, int]]:
    cursor = con.execute(f"SELECT * FROM bm25_search({sql_literal(query)}, {k})")
    assert [(name, str(dtype)) for name, dtype, *_ in cursor.description] == [
        ("uuid", "VARCHAR"),
        ("session_id", "VARCHAR"),
        ("trajectory_id", "VARCHAR"),
        ("step_id", "BIGINT"),
        ("score", "DOUBLE"),
    ]
    rows = cursor.fetchall()
    assert all(score > 0 for _, _, _, _, score in rows)
    assert rows == sorted(rows, key=lambda row: (-row[4], row[1], row[3]))
    assert len(rows) <= k
    return [(uuid, sid, tid, step) for uuid, sid, tid, step, _ in rows]


def test_rebuild_sync_and_compact_lexical_steps(tmp_path: Path) -> None:
    corpus = LakeCorpus(build_corpus(tmp_path / "team's corpus"), "claude-code")
    layout = LakeLayout(tmp_path / "lake")
    sid = SESSION_IDS[0]
    directory = corpus.root / "sessions" / sid
    path = directory / "trajectory.json"
    trajectory = json.loads(path.read_bytes())
    trajectory["trajectory_id"] = "root-trajectory"
    messages = [
        "实测潮汐储能效率",
        "配置权限缓存策略",
        "cacheflow\tNUMAあア한",
        "OOM killer",
        None,
        "   ",
    ]
    for step, message in zip(trajectory["steps"], messages, strict=False):
        step["message"] = message
    trajectory["steps"][0]["extra"].pop("source_uuids")
    path.write_text(json.dumps(trajectory))
    rebuild_lake(layout, [corpus])
    namespace = corpus.root / "fts_lance"
    assert (namespace / "steps.lance").is_dir()
    with duckdb.connect() as store:
        store.execute("LOAD lance")
        store.execute(f"ATTACH {sql_literal(str(namespace))} AS fts (TYPE LANCE)")
        assert store.execute(
            "SELECT step_id, text FROM fts.main.steps WHERE session_id=? AND step_id<=6 ORDER BY 1",
            [sid],
        ).fetchall() == [
            (1, "实 测 潮 汐 储 能 效 率"),
            (2, "配 置 权 限 缓 存 策 略"),
            (3, "cacheflow NUMA あ ア 한"),
            (4, "OOM killer"),
        ]
    with _reader(layout, corpus.root) as con:
        assert con.execute(
            "SELECT count(*) FROM duckdb_functions() WHERE function_name='lance_fts'"
        ).fetchone() == (0,)
        for query, uuid, step_id in (
            ("潮汐储能", None, 1),
            ("权限缓存", "a-1", 2),
            ("cacheflow NUMA", "su-1", 3),
            ("NUMAあア한", "su-1", 3),
            ("OOM killer", "sa-1", 4),
        ):
            assert _hits(con, query) == [(uuid, sid, "root-trajectory", step_id)]

    trajectory["steps"][0]["message"] = "replacementword"
    path.write_text(json.dumps(trajectory))
    republish(directory)
    assert DuckLakeSessionSink(layout).sync_corpus(corpus_root=corpus.root, agent=corpus.agent) == 1
    compact_lake(layout)
    with _reader(layout, corpus.root) as con:
        assert _hits(con, "潮汐储能") == []
        assert _hits(con, "replacementword") == [(None, sid, "root-trajectory", 1)]
        assert _hits(con, "权限缓存") == [("a-1", sid, "root-trajectory", 2)]


def test_pointer_partitions_filter_before_top_k_and_follow_deletes_and_rebuild(
    tmp_path: Path,
) -> None:
    layout = LakeLayout(tmp_path / "index" / "lake")
    source = build_corpus(tmp_path / "source")
    sid = SESSION_IDS[0]
    partitions = [
        LakeCorpus(tmp_path / name, agent)
        for name, agent in (
            ("one's", "codex"),
            ("two", "codex"),
            ("other", "claude-code"),
        )
    ]
    for corpus in partitions:
        session = _session(source, sid, {})
        first = session.trajectory["steps"][0]
        first["message"] = "quasar" if corpus.agent == "claude-code" else "quasar faint and distant"
        first["extra"]["source_uuids"] = [corpus.name]
        sync_index_lake(layout, corpus=corpus, source_root=source, sessions=[session], deleted=[])

    for corpus in partitions:
        with _reader(layout, corpus.root, index_agent=corpus.agent) as con:
            assert _hits(con, "quasar", 1) == [(corpus.name, sid, sid, 1)]
    with _reader(layout, tmp_path / "default", index_agent="codex") as con:
        assert {hit[0] for hit in _hits(con, "quasar", 2)} == {"one's", "two"}
    with _reader(layout, source, all_corpora=True, index_agent="codex") as con:
        assert {hit[0] for hit in _hits(con, "quasar")} == {"one's", "two", "other"}

    with _reader(layout, source, all_corpora=True, index_agent="codex") as old:
        sync_index_lake(
            layout, corpus=partitions[0], source_root=source, sessions=[], deleted=[sid]
        )
        assert _hits(old, "quasar") == []
    with _reader(layout, source, all_corpora=True, index_agent="codex") as con:
        assert {hit[0] for hit in _hits(con, "quasar")} == {"two", "other"}
    with index_transaction(layout, rebuild=True) as txn:
        sync_index_lake(
            layout,
            corpus=partitions[1],
            source_root=source,
            sessions=[_session(source, sid, {})],
            deleted=[],
            transaction=txn,
        )
    with _reader(layout, source, all_corpora=True, index_agent="codex") as con:
        assert _hits(con, "quasar") == []
        assert _hits(con, "frobnicate") == [("su-1", sid, sid, 3)]


def test_rebuild_without_lance_still_publishes_lake_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def absent(_con: duckdb.DuckDBPyConnection) -> bool:
        return False

    monkeypatch.setattr(registry, "lance_extension_installed", absent)
    corpus = LakeCorpus(build_corpus(tmp_path / "corpus"), "claude-code")
    layout = LakeLayout(tmp_path / "lake")
    rebuild_lake(layout, [corpus])
    with _reader(layout, corpus.root) as con:
        assert con.execute("SELECT count(*) FROM sessions").fetchone() == (len(SESSION_IDS),)
        assert _hits(con, "frobnicate") == []


def test_per_session_query_has_typed_empty_lexical_results(corpus_root: Path) -> None:
    with duckdb.connect() as con:
        register(con, corpus_root)
        assert _hits(con, "frobnicate") == []


def test_offline_corpus_updates_its_lexical_index(corpus_root: Path, tmp_path: Path) -> None:
    sid = SESSION_IDS[0]
    directory = corpus_root / "sessions" / sid
    sync_materialized_fts(corpus_root)
    with duckdb.connect() as con:
        register(con, corpus_root)
        assert _hits(con, "frobnicate") == [("su-1", sid, sid, 3)]

    trajectory = directory / "trajectory.json"
    data = json.loads(trajectory.read_bytes())
    data["steps"][2]["message"] = "replacementword"
    trajectory.write_text(json.dumps(data))
    republish(directory)
    assert fts_needs_sync(corpus_root)
    sync_materialized_fts(corpus_root)
    with duckdb.connect() as con:
        register(con, corpus_root)
        assert _hits(con, "frobnicate") == []
        assert _hits(con, "replacementword") == [("su-1", sid, sid, 3)]
    directory.rename(tmp_path / "removed")
    sync_materialized_fts(corpus_root)
    with duckdb.connect() as con:
        register(con, corpus_root)
        assert _hits(con, "replacementword") == []


def test_lagging_ready_marker_hides_fts_until_next_sync_rebuilds(tmp_path: Path) -> None:
    corpus = LakeCorpus(build_corpus(tmp_path / "corpus"), "claude-code")
    layout = LakeLayout(tmp_path / "lake")
    sid = SESSION_IDS[0]
    rebuild_lake(layout, [corpus])

    ready = corpus.root / "fts_lance" / ".ready"
    ready.write_text("0:0", encoding="ascii")
    with _reader(layout, corpus.root) as con:
        assert _hits(con, "frobnicate") == []

    assert DuckLakeSessionSink(layout).sync_corpus(corpus_root=corpus.root, agent=corpus.agent) == 0
    with _reader(layout, corpus.root) as con:
        assert _hits(con, "frobnicate") == [("su-1", sid, sid, 3)]

    ready.write_text("0:0", encoding="ascii")
    directory = corpus.root / "sessions" / sid
    path = directory / "trajectory.json"
    trajectory = json.loads(path.read_bytes())
    trajectory["steps"][0]["message"] = "lagrecoveredword"
    path.write_text(json.dumps(trajectory))
    republish(directory)
    assert DuckLakeSessionSink(layout).sync_corpus(corpus_root=corpus.root, agent=corpus.agent) == 1
    with _reader(layout, corpus.root) as con:
        assert _hits(con, "lagrecoveredword") == [("u-1", sid, sid, 1)]
        assert _hits(con, "frobnicate") == [("su-1", sid, sid, 3)]


def test_pointer_refresh_replaces_ten_sessions_in_one_lexical_delta(tmp_path: Path) -> None:
    root = tmp_path / "index"
    settings = CorpusSettings(
        source_root=tmp_path / "projects",
        corpus_root=tmp_path / "corpus",
        quiesce_seconds=0,
        materialize_workers=1,
    )
    project = settings.source_root / "project"
    project.mkdir(parents=True)
    ids = [f"s{i}" for i in range(10)]
    for message in ("originalquasar", "updatedquasar"):
        for sid in ids:
            record = {
                "type": "user",
                "uuid": f"u-{sid}",
                "sessionId": sid,
                "timestamp": "2026-08-22T00:00:01Z",
                "message": {"role": "user", "content": message},
            }
            (project / f"{sid}.jsonl").write_text(json.dumps(record) + "\n")
        assert run_index(root, [settings], only=None, force=False)["indexed"] == len(ids)
        with _reader(
            LakeLayout(root / "lake"), settings.corpus_root, index_agent=settings.agent.value
        ) as con:
            assert [hit[1] for hit in _hits(con, message)] == ids
            if message == "updatedquasar":
                assert _hits(con, "originalquasar") == []


def test_idle_pointer_index_repairs_lagging_ready_marker(tmp_path: Path) -> None:
    root = tmp_path / "index"
    layout = LakeLayout(root / "lake")
    settings = CorpusSettings(
        source_root=tmp_path / "projects", corpus_root=tmp_path / "corpus", quiesce_seconds=0
    )
    project = settings.source_root / "project"
    project.mkdir(parents=True)
    (project / "first.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "uuid": "u-1",
                "sessionId": "first",
                "timestamp": "2026-08-22T00:00:01Z",
                "message": {"role": "user", "content": "quasar"},
            }
        )
        + "\n"
    )
    assert run_index(root, [settings], only=None, force=False)["indexed"] == 1
    ready = settings.corpus_root / "fts_lance" / ".ready"
    ready.write_text("0:0", encoding="ascii")
    counts = run_index(root, [settings], only=None, force=False)
    assert counts["indexed"] == 0
    assert counts["up_to_date"] == 1
    with _reader(layout, settings.corpus_root, index_agent=settings.agent.value) as con:
        assert _hits(con, "quasar") == [("u-1", "first", "first", 1)]


@pytest.mark.parametrize("interrupted_at", ["sync_fts", "_publish_reader_catalog"])
def test_interrupted_publication_recovers_committed_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupted_at: str
) -> None:
    corpus = LakeCorpus(build_corpus(tmp_path / "corpus"), "claude-code")
    layout = LakeLayout(tmp_path / "lake")
    rebuild_lake(layout, [corpus])
    sid = SESSION_IDS[0]
    directory = corpus.root / "sessions" / sid
    path = directory / "trajectory.json"
    trajectory = json.loads(path.read_bytes())
    trajectory["steps"][2]["message"] = "updatedquasar"
    path.write_text(json.dumps(trajectory))
    republish(directory)
    sink = DuckLakeSessionSink(layout)

    def interrupt(*args: object, **kwargs: object) -> None:
        msg = "interrupted publication"
        raise RuntimeError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(lake, interrupted_at, interrupt)
        with pytest.raises(RuntimeError, match="interrupted publication"):
            sink.sync_corpus(corpus_root=corpus.root, agent=corpus.agent)
    if interrupted_at == "sync_fts":
        compact_lake(layout)
    else:
        assert sink.sync_corpus(corpus_root=corpus.root, agent=corpus.agent) == 0
    with _reader(layout, corpus.root) as con:
        assert _hits(con, "updatedquasar") == [("su-1", sid, sid, 3)]
        assert _hits(con, "frobnicate") == []
        assert con.execute(
            "SELECT message FROM steps WHERE session_id=? AND step_id=3", [sid]
        ).fetchone() == ("updatedquasar",)


def test_private_reader_limits_and_correlated_top_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = LakeCorpus(build_corpus(tmp_path / "corpus"), "claude-code")
    layout = LakeLayout(tmp_path / "lake")
    rebuild_lake(layout, [corpus])
    private = []
    load = registry.load_lance_extension

    def capture(reader: duckdb.DuckDBPyConnection) -> bool:
        private.append(reader)
        return load(reader)

    monkeypatch.setattr(registry, "load_lance_extension", capture)
    with duckdb.connect() as con:
        con.execute("SET memory_limit='256MiB'")
        spill = str(tmp_path / "spill")
        con.execute("SET temp_directory = ?", [spill])
        reader = attach_lake_for_query(con, layout, corpus_root=corpus.root, all_corpora=False)
        assert isinstance(reader, LakeReader)
        register(con, corpus.root, lake=reader, skip_vss=True)
        settings = "SELECT current_setting('memory_limit'), current_setting('temp_directory')"
        assert private[0].execute(settings).fetchone() == con.execute(settings).fetchone()
        assert con.execute(
            "SELECT q.k, hit.uuid FROM (VALUES ('frobnicate', 1), ('frobnicate', 0), ('frobnicate', -1)) "
            "q(term, k), LATERAL bm25_search(q.term, q.k) hit"
        ).fetchall() == [(1, "su-1")]
        with pytest.raises(duckdb.Error, match="k must be at most 10000"):
            con.execute("SELECT * FROM bm25_search('frobnicate', 10001)").fetchall()


def test_pointer_maintenance_backfills_a_missed_delta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = build_corpus(tmp_path / "source")
    layout = LakeLayout(tmp_path / "index" / "lake")
    corpus = LakeCorpus(tmp_path / "corpus", "codex")

    def sync(sid: str, message: str) -> None:
        session = _session(source, sid, {})
        session.trajectory["steps"][0]["message"] = message
        sync_index_lake(layout, corpus=corpus, source_root=source, sessions=[session], deleted=[])

    def skip_fts(*args: object, **kwargs: object) -> None:
        pass

    first, second = SESSION_IDS
    sync(first, "originalquasar")
    with monkeypatch.context() as patch:
        patch.setattr(lake, "sync_fts", skip_fts)
        sync(first, "updatedquasar")
    monkeypatch.setattr(lake, "_INDEX_MAINTENANCE_SNAPSHOTS", 1)
    sync(second, "recentquasar")
    with _reader(layout, corpus.root, index_agent=corpus.agent) as con:
        assert [hit[1] for hit in _hits(con, "updatedquasar")] == [first]
        assert [hit[1] for hit in _hits(con, "recentquasar")] == [second]
        assert _hits(con, "originalquasar") == []
