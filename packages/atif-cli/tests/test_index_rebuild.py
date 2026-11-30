# SPDX-License-Identifier: Apache-2.0

"""Pointer schema upgrades preserve open readers and rebuild every source partition."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import duckdb
import pytest
from cli_fixtures import write_synthetic_session
from test_codex_cli import write_rollout

from atif_cli import index
from atif_corpus.domain.agents import AgentSource
from atif_corpus.infrastructure.settings import CorpusSettings
from atif_duck.domain import lake as schema
from atif_duck.infrastructure import lake

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("marker", ["index", "lake"])
def test_schema_upgrade_rebuilds_all_agents_and_preserves_open_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker: str
) -> None:
    root = tmp_path / "cache"
    layout = lake.LakeLayout(root / "lake")
    cc = CorpusSettings(
        agent=AgentSource.CLAUDE_CODE,
        source_root=tmp_path / "projects",
        corpus_root=root / "corpus/claude",
        materialize_workers=1,
    )
    cx = CorpusSettings(
        agent=AgentSource.CODEX,
        source_root=tmp_path / "rollouts",
        corpus_root=root / "corpus/codex",
        materialize_workers=1,
    )
    write_synthetic_session(cc.source_root, "first")
    write_rollout(cx.source_root, "12345678-1234-1234-1234-123456789012")
    assert index.run_index(root, [cc, cx], only=None, force=False)["indexed"] == 2
    assert {p.name for p in root.iterdir()} == {"lake", "corpus"}
    assert (layout.root / "refreshed").is_file()
    assert (cc.corpus_root / "index_state.json").is_file()
    with duckdb.connect() as before:
        assert isinstance(
            lake.attach_lake_for_query(
                before, layout, corpus_root=cc.corpus_root, all_corpora=True, index=True
            ),
            lake.LakeReader,
        )
        rows = before.execute("SELECT session_id FROM atif_lake.sessions ORDER BY 1").fetchall()
        write_synthetic_session(cc.source_root, "second")
        if marker == "index":
            monkeypatch.setattr(lake, "INDEX_SCHEMA", "upgraded")
        else:
            monkeypatch.setattr(schema, "LAKE_SCHEMA_VERSION", schema.LAKE_SCHEMA_VERSION + 1)
        with duckdb.connect() as stale:
            unavailable = lake.attach_lake_for_query(
                stale, layout, corpus_root=cc.corpus_root, all_corpora=True, index=True
            )
            assert isinstance(unavailable, lake.LakeUnavailable)
            assert "run atif-sql index to rebuild it" in unavailable.reason
        original = index.sync_index_lake

        def fail_second_partition(*args: Any, **kwargs: Any) -> None:
            if kwargs["corpus"].agent == "codex":
                msg = "interrupted rebuild"
                raise OSError(msg)
            original(*args, **kwargs)

        published = layout.reader_catalog_path.read_bytes()
        with monkeypatch.context() as patch:
            patch.setattr(index, "sync_index_lake", fail_second_partition)
            with pytest.raises(OSError, match="interrupted rebuild"):
                index.run_index(root, [cc], only={"first"}, force=False)
        assert layout.reader_catalog_path.read_bytes() == published
        assert lake.index_lake_needs_rebuild(layout)
        assert index.run_index(root, [cc], only={"first"}, force=False)["indexed"] == 3
        assert (
            before.execute("SELECT session_id FROM atif_lake.sessions ORDER BY 1").fetchall()
            == rows
        )
    assert not lake.index_lake_needs_rebuild(layout)
    assert index.run_index(root, [cc, cx], only=None, force=False)["up_to_date"] == 3
    with duckdb.connect() as after:
        assert isinstance(
            lake.attach_lake_for_query(
                after, layout, corpus_root=cc.corpus_root, all_corpora=True, index=True
            ),
            lake.LakeReader,
        )
        assert after.execute(
            "SELECT session_id FROM atif_lake.sessions ORDER BY 1"
        ).fetchall() == sorted([*rows, ("second",)])


def test_interrupted_first_index_resumes_after_published_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cache"
    settings = CorpusSettings(source_root=tmp_path / "projects", corpus_root=root / "corpus/claude")
    for sid in ("first", "second", "third"):
        write_synthetic_session(settings.source_root, sid)
    monkeypatch.setattr(index, "_BATCH_SOURCE_BYTES", 1)
    load = index.sync_index_lake
    calls = 0

    def interrupt(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            msg = "interrupted index"
            raise OSError(msg)
        load(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(index, "sync_index_lake", interrupt)
        with pytest.raises(OSError, match="interrupted index"):
            index.run_index(root, [settings], only=None, force=False)
    layout = lake.LakeLayout(root / "lake")
    with duckdb.connect() as con:
        assert isinstance(
            lake.attach_lake_for_query(
                con, layout, corpus_root=settings.corpus_root, all_corpora=True, index=True
            ),
            lake.LakeReader,
        )
        assert con.execute("SELECT count(*) FROM atif_lake.sessions").fetchone() == (1,)
    report = index.run_index(root, [settings], only=None, force=False)
    assert (report["up_to_date"], report["indexed"]) == (1, 2)


def test_index_refuses_a_durable_lake_even_when_forced(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    layout = lake.LakeLayout(root / "lake")
    lake.rebuild_lake(layout, [])
    snapshot = layout.reader_catalog_path.read_bytes()
    settings = CorpusSettings(source_root=tmp_path / "projects", corpus_root=root / "corpus/claude")
    with pytest.raises(lake.LakeError, match="durable lake"):
        index.run_index(root, [settings], only=None, force=True)
    assert layout.reader_catalog_path.read_bytes() == snapshot
    assert not list(root.glob("corpus/*/index_state.json"))
