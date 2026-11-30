# SPDX-License-Identifier: Apache-2.0

"""Search a real DuckLake and Lance store with deterministic offline vectors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from cli_fixtures import truncate_newest_manifest, write_synthetic_session
from test_app import _write_lance_store
from test_codex_cli import write_rollout
from test_vss_commands import DIM, _FakeCohere, _write_contract_corpus

from atif_cli.app import app, embed, query, search
from atif_cli.index import index_root
from atif_cli.lake import rebuild
from atif_cli.output import OutputFormat
from atif_embed.domain.errors import (
    EmbeddingProviderMismatch,
    EmbeddingProviderNotInstalled,
    EmbeddingProviderUnavailable,
)

CJK = "潮汐储能效率"
SID = "11111111-1111-1111-1111-111111111111"
QUERY = "atif_embed.application.embed.embed_query"


def _search(capsys: pytest.CaptureFixture[str], text: str, **kwargs: Any) -> list[dict[str, Any]]:
    search(text, fmt=OutputFormat.JSON, **kwargs)
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def corpus(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> Path:
    root = _write_contract_corpus(tmp_path / "corpus")
    path = root / "sessions" / SID / "trajectory.json"
    doc = json.loads(path.read_text())
    messages = [
        CJK,
        "quasar",
        "quasar observations from the telescope overnight",
        "The distant galaxy is brighter than usual.",
        *(["background"] * 12),
    ]
    doc["steps"] = [
        dict(
            doc["steps"][0],
            step_id=i,
            message=text,
            extra={"source_uuids": [f"u-{i}"]} if i > 1 else {},
        )
        for i, text in enumerate(messages, 1)
    ]
    path.write_text(json.dumps(doc))
    rebuild(corpus_root=[root], fmt=OutputFormat.JSON)
    capsys.readouterr()
    monkeypatch.setattr(
        "atif_embed.infrastructure.cohere_bedrock.CohereBedrockEmbedder", _FakeCohere
    )
    return root


def test_durable_lex_and_hybrid_without_embeddings(
    corpus: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = Mock(side_effect=AssertionError("unexpected embedding"))
    monkeypatch.setattr(QUERY, sentinel)
    with monkeypatch.context() as isolated:
        isolated.setenv("ATIF_SQL_EMBED_PROVIDER", "invalid")
        isolated.setenv("ATIF_SQL_OPENAI_BASE_URL", "invalid")
        isolated.setattr("atif_cli.app._embed_settings", sentinel)
        hits = _search(capsys, CJK, corpus_root=corpus, mode="lex", all_corpora=True)
    (hit,) = hits
    assert hit == {
        "session_id": SID,
        "trajectory_id": SID,
        "step_id": 1,
        "snippet": CJK,
        "sim": None,
        "corpus": corpus.name,
        "score": hit["score"],
    }
    assert hit["score"] >= 3
    assert _search(capsys, CJK, corpus_root=corpus, all_corpora=True) == hits
    single = {key: value for key, value in hit.items() if key != "corpus"}
    monkeypatch.setenv("ATIF_SQL_ALL_CORPORA", "true")
    for lake in (True, False):
        assert _search(capsys, CJK, corpus_root=corpus, lake=lake, mode="lex") == [single]
        assert _search(capsys, CJK, corpus_root=corpus, lake=lake) == [single]
    monkeypatch.setenv("ATIF_SQL_CORPUS_ROOT", str(corpus))
    monkeypatch.setenv("ATIF_SQL_LAKE_ROOT", str(corpus.parent / "absent-lake"))
    assert _search(capsys, CJK, mode="lex", lake=False) == [single]
    assert _search(capsys, CJK, corpus_root=corpus) == [single]
    query("SELECT uuid FROM bm25_search('潮汐储能效率', 1)", lake=False, fmt=OutputFormat.JSON)
    assert json.loads(capsys.readouterr().out) == [{"uuid": None}]
    with pytest.raises(SystemExit) as exc:
        _search(capsys, CJK, corpus_root=corpus, mode="vec")
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().err)["error"]["kind"] == "no_embeddings"
    sentinel.assert_not_called()


def test_dominance_and_rank_fusion(
    corpus: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    embed(all_steps=True, corpus_root=corpus, fmt=OutputFormat.JSON)
    assert json.loads(capsys.readouterr().out)["rows_processed"] == 2
    probe = Mock(return_value=[1.0] + [0.0] * (DIM - 1))
    monkeypatch.setattr(QUERY, probe)
    (dominant,) = _search(capsys, CJK, corpus_root=corpus)
    assert dominant["score"] >= 3 and dominant["sim"] is None
    probe.assert_not_called()
    lexical = _search(capsys, "quasar", corpus_root=corpus, mode="lex")
    assert [row["step_id"] for row in lexical] == [2, 3]
    assert lexical[0]["score"] < 3 or lexical[0]["score"] < 2 * lexical[1]["score"]
    fused = _search(capsys, "quasar", corpus_root=corpus, all_corpora=True)
    assert [row["step_id"] for row in fused] == [3, 2, 4]
    assert [row["sim"] for row in fused] == [1, None, 1]
    assert [row["score"] for row in fused] == pytest.approx([1 / 62 + 1 / 61, 1 / 61, 1 / 62])
    assert {row["corpus"] for row in fused} == {corpus.name}
    probe.assert_called_once()
    vector = _search(capsys, "unmatched", corpus_root=corpus)
    assert len(vector) == 2
    assert all(
        set(row) == {"session_id", "trajectory_id", "step_id", "snippet", "sim", "score"}
        and row["sim"] == 1
        for row in vector
    )
    assert probe.call_count == 2


def test_provider_and_store_errors_with_ready_lexical_index(
    corpus: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    embed(all_steps=True, corpus_root=corpus, fmt=OutputFormat.JSON)
    capsys.readouterr()
    probe = Mock(side_effect=EmbeddingProviderUnavailable("offline"))
    monkeypatch.setattr(QUERY, probe)
    rows = _search(capsys, "quasar", corpus_root=corpus)
    assert rows == _search(capsys, "quasar", corpus_root=corpus, mode="lex")
    for failure, mode, code, kind in [
        (EmbeddingProviderUnavailable("offline"), "vec", 70, "runtime_error"),
        (EmbeddingProviderMismatch("wrong width"), "hybrid", 65, "embedding_mismatch"),
        (EmbeddingProviderNotInstalled("missing extra"), "hybrid", 78, "terminal_state"),
    ]:
        probe.side_effect = failure
        with pytest.raises(SystemExit) as exc:
            _search(capsys, "quasar", corpus_root=corpus, mode=mode)
        assert exc.value.code == code
        assert json.loads(capsys.readouterr().err)["error"]["kind"] == kind
    probe.side_effect = None
    probe.return_value = [1.0, 0.0]
    with pytest.raises(SystemExit) as exc:
        _search(capsys, "quasar", corpus_root=corpus, mode="vec")
    assert exc.value.code == 65
    assert json.loads(capsys.readouterr().err)["error"]["kind"] == "embedding_mismatch"
    with monkeypatch.context() as config:
        config.setenv("ATIF_SQL_EMBED_MODEL_ID", "wrong")
        with pytest.raises(SystemExit) as exc:
            _search(capsys, CJK, corpus_root=corpus)
        assert exc.value.code == 65
    truncate_newest_manifest(corpus / "embeddings_lance")
    with pytest.raises(SystemExit) as exc:
        _search(capsys, CJK, corpus_root=corpus)
    assert exc.value.code == 78


def test_copied_session_keeps_its_own_corpus_hits(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = _write_contract_corpus(tmp_path / "other")
    path = other / "sessions" / SID / "trajectory.json"
    doc = json.loads(path.read_text())
    doc["steps"][0].update(
        step_id=3,
        message="another copy of the same quasar observation",
        extra={"source_uuids": ["u-3"]},
    )
    path.write_text(json.dumps(doc))
    rebuild(corpus_root=[corpus, other], fmt=OutputFormat.JSON)
    for root in (corpus, other):
        embed(all_steps=True, corpus_root=root, fmt=OutputFormat.JSON)
    capsys.readouterr()
    args = {"corpus_root": corpus, "all_corpora": True}
    (unique,) = _search(capsys, "another", mode="lex", **args)
    assert unique["corpus"] == other.name and unique["snippet"].startswith("another copy")
    fused = _search(capsys, "quasar", **args)
    assert {(row["corpus"], row["step_id"]) for row in fused} == {
        (corpus.name, 2),
        (corpus.name, 3),
        (corpus.name, 4),
        (other.name, 3),
    }
    assert len(fused) == 4
    assert all(
        row["snippet"].startswith("another copy") == (row["corpus"] == other.name) for row in fused
    )
    probe = Mock(return_value=[1.0] + [0.0] * (DIM - 1))
    monkeypatch.setattr(QUERY, probe)
    vector_only = _search(capsys, "unmatched", **args)
    assert {(row["corpus"], row["step_id"]) for row in vector_only} == {
        (corpus.name, 3),
        (corpus.name, 4),
        (other.name, 3),
    }
    assert len(vector_only) == 3
    assert all(
        row["snippet"].startswith("another copy") == (row["corpus"] == other.name)
        and set(row)
        == {"session_id", "trajectory_id", "step_id", "snippet", "sim", "corpus", "score"}
        for row in vector_only
    )
    probe.reset_mock()
    truncate_newest_manifest(other / "embeddings_lance")
    with pytest.raises(SystemExit) as exc:
        _search(capsys, "quasar", **args)
    assert exc.value.code == 78
    assert json.loads(capsys.readouterr().err)["error"]["kind"] == "terminal_state"
    probe.assert_not_called()


@pytest.fixture
def pointer_sources(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> dict[str, Path]:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    sources = {"codex": tmp_path / "codex/sessions", "claude-code": tmp_path / "claude/projects"}
    write_rollout(sources["codex"], SID)
    write_synthetic_session(sources["claude-code"], "another")
    write_synthetic_session(sources["claude-code"], "target")
    for agent in sources:
        app(
            ["index", "--agent", agent, "--workers", "1"],
            result_action="return_value",
        )
    capsys.readouterr()
    return sources


@pytest.mark.usefixtures("pointer_sources")
def test_pointer_agent_and_session_scope(capsys: pytest.CaptureFixture[str]) -> None:
    app(
        ["search", "ok", "--mode", "lex", "--agent", "codex", "--format", "json"],
        result_action="return_value",
    )
    codex = json.loads(capsys.readouterr().out)
    assert {row["session_id"] for row in codex} == {SID}
    args = {"mode": "lex", "all_corpora": True, "k": 1}
    (first,) = _search(capsys, "hello", **args)
    (other,) = {"another", "target"} - {first["session_id"]}
    (scoped,) = _search(capsys, "hello", session_id=other, **args)
    assert scoped["session_id"] == other
    assert scoped["corpus"] == first["corpus"]


@pytest.mark.usefixtures("pointer_sources")
def test_configured_all_corpora_cli_scope(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ATIF_SQL_ALL_CORPORA", "true")
    for flags, sessions in (
        ([], {"another", "target", SID}),
        (["--agent", "codex"], {SID}),
        (["--no-all-corpora"], {"another", "target"}),
        (["--agent", "codex", "--all-corpora"], {"another", "target", SID}),
    ):
        app(
            ["query", "SELECT session_id FROM sessions", *flags, "--format", "json"],
            result_action="return_value",
        )
        assert {row["session_id"] for row in json.loads(capsys.readouterr().out)} == sessions
        app(
            ["search", "ok", "--mode", "lex", *flags, "--format", "json"],
            result_action="return_value",
        )
        hits = json.loads(capsys.readouterr().out)
        assert {row["session_id"] for row in hits} == sessions.intersection({SID})
        assert all(("corpus" in row) == (len(sessions) == 3) for row in hits)


def test_pointer_vectors_follow_the_selected_partitions(
    pointer_sources: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from atif_corpus.domain.slug import corpus_slug

    uuids: dict[str, str] = {}
    coordinates: dict[str, tuple[str, str, int]] = {}
    for agent, source in pointer_sources.items():
        query(
            "SELECT session_id, trajectory_id, step_id, json_extract_string(source_uuids, '$[0]') AS uuid FROM steps "
            "WHERE source = 'user' ORDER BY session_id, step_id LIMIT 1",
            agent=agent,
            fmt=OutputFormat.JSON,
        )
        step = json.loads(capsys.readouterr().out)[0]
        uuid = step["uuid"]
        slug = corpus_slug(source)
        _write_lance_store(index_root() / "corpus" / slug / "embeddings_lance", uuid=uuid)
        uuids[slug] = uuid
        coordinates[slug] = step["session_id"], step["trajectory_id"], step["step_id"]

    monkeypatch.setattr(QUERY, Mock(return_value=[1.0] + [0.0] * (DIM - 1)))
    for all_corpora in (False, True):
        expected = (
            set(uuids.values()) if all_corpora else {uuids[corpus_slug(pointer_sources["codex"])]}
        )
        query(
            "SELECT uuid FROM semantic_search((SELECT embedding FROM message_embeddings LIMIT 1), 10)",
            agent="codex",
            all_corpora=all_corpora,
            fmt=OutputFormat.JSON,
        )
        assert {row["uuid"] for row in json.loads(capsys.readouterr().out)} == expected
        for mode in ("vec", "hybrid"):
            hits = _search(capsys, "unmatched", agent="codex", all_corpora=all_corpora, mode=mode)
            codex = corpus_slug(pointer_sources["codex"])
            assert {
                row.get("corpus", codex): (row["session_id"], row["trajectory_id"], row["step_id"])
                for row in hits
            } == (coordinates if all_corpora else {codex: coordinates[codex]})
            columns = [
                "session_id",
                "trajectory_id",
                "step_id",
                "snippet",
                "sim",
                *(["corpus"] if all_corpora else []),
                *(["score"] if mode == "hybrid" else []),
            ]
            assert all(row["sim"] == 1 and list(row) == columns for row in hits)


def test_lexical_availability_errors(
    corpus: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (corpus / "fts_lance/.ready").unlink()
    with pytest.raises(SystemExit) as exc:
        _search(capsys, CJK, corpus_root=corpus, mode="lex")
    assert exc.value.code == 78
    assert json.loads(capsys.readouterr().err)["error"]["kind"] == "terminal_state"
    monkeypatch.setattr(
        "atif_duck.infrastructure.registry.lance_extension_installed", Mock(return_value=False)
    )
    with pytest.raises(SystemExit) as exc:
        _search(capsys, CJK, corpus_root=corpus, mode="lex")
    assert exc.value.code == 78
    assert json.loads(capsys.readouterr().err)["error"]["kind"] == "extension_missing"


@pytest.mark.parametrize(
    "kwargs", [{"mode": "typo"}, {"k": 10001}, {"all_corpora": True, "lake": False}]
)
def test_invalid_options(kwargs: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        _search(capsys, "x", **kwargs)
    assert exc.value.code == 64
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["kind"] == "invalid_input"
    if kwargs.get("mode") == "typo":
        assert error["hint"] == "expected one of: hybrid, lex, vec"


@pytest.mark.parametrize("env", ["ATIF_SQL_QUERY_MEMORY_LIMIT", "ATIF_SQL_QUERY_THREADS"])
def test_invalid_resource_budget(
    env: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(env, "invalid")
    with pytest.raises(SystemExit) as exc:
        _search(capsys, "x")
    assert exc.value.code == 64
    assert json.loads(capsys.readouterr().err)["error"]["kind"] == "invalid_input"


def test_empty_window_and_missing_lake(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = Mock(side_effect=AssertionError("unexpected embedding"))
    monkeypatch.setattr(QUERY, probe)
    assert _search(capsys, "x", k=0) == []
    probe.assert_not_called()
    with pytest.raises(SystemExit) as exc:
        _search(capsys, "x", mode="lex", corpus_root=tmp_path / "missing")
    assert exc.value.code == 78
    assert json.loads(capsys.readouterr().err)["error"]["kind"] == "terminal_state"
