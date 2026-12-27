# SPDX-License-Identifier: Apache-2.0

"""Exercise the pointer index through the CLI over two local transcript formats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pytest
import zstandard
from cli_fixtures import write_synthetic_session
from test_codex_cli import write_rollout

from atif_cli.app import app
from atif_corpus.domain.slug import corpus_slug
from atif_duck.domain.catalog import VIEW_NAMES, VIEW_SCHEMA

CLAUDE = "11111111-1111-1111-1111-111111111111"
CODEX = "01a149e0-1f11-71d3-989c-2f36b98a004a"
SEGMENT = "01a158c3-25de-70a3-b159-33361d98a15a"
REASON = "thought-marker-" * 512
RESULT = 'result-marker-λ\n"' * 512


@pytest.fixture
def index_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Keep native DuckDB's installed extension directory available while directing
    # every transcript, archive, watermark and reader snapshot into tmp_path.
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    for var in (
        "ATIF_SQL_SOURCE_ROOT",
        "ATIF_SQL_CORPUS_ROOT",
        "ATIF_SQL_AGENT",
        "ATIF_SQL_LANCE_URI",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("ATIF_SQL_INDEX_ROOT", str(tmp_path / "index"))
    monkeypatch.setenv("ATIF_SQL_INDEX_REFRESH_INTERVAL_SECONDS", "3600")
    monkeypatch.setenv("ATIF_SQL_ALLOW_ROOT", "1")
    return tmp_path / "index"


def _run(capsys: pytest.CaptureFixture[str], *args: str) -> Any:
    app([*args, "--format", "json"], result_action="return_value")
    return json.loads(capsys.readouterr().out)


def _claude(root: Path) -> None:
    main = write_synthetic_session(root, CLAUDE)
    records = [json.loads(line) for line in main.read_bytes().splitlines()]
    records[1]["message"]["content"].extend(
        [
            {"type": "thinking", "thinking": REASON},
            {"type": "thinking", "thinking": "second thought"},
            {"type": "tool_use", "id": "photo", "name": "Read", "input": {}},
        ]
    )
    results = records[2]["message"]["content"]
    results[0]["content"] = RESULT
    results.append(
        {
            "type": "tool_result",
            "tool_use_id": "photo",
            "content": [
                {"type": "text", "text": "image follows"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "AQIDBA=="},
                },
            ],
        }
    )
    main.write_text("\n".join(map(json.dumps, records)) + "\n")
    child = main.with_suffix("") / "subagents" / "agent-helper.jsonl"
    child.parent.mkdir(parents=True)
    reply = {
        **records[-1],
        "uuid": "child-a",
        "agentId": "helper",
        "isSidechain": True,
        "message": {
            **records[-1]["message"],
            "id": "helper-reply",
            "content": [
                {"type": "thinking", "thinking": "helper thought"},
                {"type": "text", "text": "helper reply"},
            ],
        },
    }
    child.write_text(json.dumps(reply) + "\n")


def _codex(root: Path) -> None:
    main = write_rollout(root, CODEX)
    records = [json.loads(line) for line in main.read_bytes().splitlines()]
    for i, record in enumerate(records):
        record["ordinal"] = i
    main.write_text("\n".join(map(json.dumps, records)) + "\n")
    continuation = main.with_name(main.stem + f"_{SEGMENT}.jsonl.zst")
    header = records[0]
    header["payload"]["history_base"] = {"thread_id": CODEX, "end_ordinal_exclusive": len(records)}
    items = [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": REASON}]},
        {"type": "function_call", "call_id": "cmd", "name": "exec_command", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "cmd", "output": RESULT},
    ]
    continuation_rows = [
        header,
        records[1],
        *(
            {
                "timestamp": "2026-09-11T17:28:00Z",
                "type": "response_item",
                "payload": item,
                "ordinal": i,
            }
            for i, item in enumerate(items, start=len(records))
        ),
        {
            "timestamp": "2026-09-11T17:29:00Z",
            "type": "event_msg",
            "payload": {"type": "warning", "message": "test warning"},
        },
    ]
    continuation.write_bytes(
        zstandard.ZstdCompressor().compress("\n".join(map(json.dumps, continuation_rows)).encode())
    )


def _view_rows(
    capsys: pytest.CaptureFixture[str], corpus_parent: Path, *args: str
) -> dict[str, list[dict[str, Any]]]:
    # Cast each JSON column to text so escape sequences and formatting participate
    # in equality too. Sort after the UNION to compare multisets, including duplicates.
    statements: list[str] = []
    for view in VIEW_NAMES:
        columns = ", ".join(
            f"{col}::VARCHAR AS {col}" if typ == "JSON" else col for col, typ in VIEW_SCHEMA[view]
        )
        statements.append(
            f"SELECT '{view}' AS name, to_json(r)::VARCHAR AS row_data FROM (SELECT {columns} FROM {view}) r"
        )
    rows = _run(capsys, "query", " UNION ALL ".join(statements) + " ORDER BY 1, 2", *args)
    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in VIEW_NAMES}
    for row in rows:
        grouped[row["name"]].append(json.loads(row["row_data"]))
    for view, column in (("sessions", "trajectory_path"), ("loss_reports", "report_path")):
        for item in grouped[view]:
            item[column] = str(Path(item[column]).relative_to(corpus_parent))
    return grouped


@pytest.mark.integration
def test_index_matches_materialize_for_both_agents(
    tmp_path: Path, index_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    roots = {"claude-code": tmp_path / "claude/projects", "codex": tmp_path / "codex/sessions"}
    _claude(roots["claude-code"])
    _codex(roots["codex"])
    _run(capsys, "index", "--all-agents", "--workers", "1")
    indexed = _view_rows(capsys, index_root / "corpus", "--all-corpora")
    assert {(row["session_id"], row["agent"]) for row in indexed["sessions"]} == {
        (CLAUDE, "claude-code"),
        (CODEX, "codex"),
    }
    assert {row["reasoning_content"] for row in indexed["steps"]} >= {
        REASON,
        REASON + "\n\nsecond thought",
        "helper thought",
    }
    assert {
        row["session_id"]
        for row in indexed["tool_results"]
        if RESULT in str(json.loads(row["content"]))
    } == {CLAUDE, CODEX}
    assert any(isinstance(json.loads(row["content"]), list) for row in indexed["tool_results"])
    assert indexed["subagent_steps"] and indexed["session_events"] and indexed["images"]

    assert not list(index_root.rglob("*.zst"))
    assert not list(index_root.rglob("blobs"))
    assert not list(index_root.rglob("trajectory.json"))
    files = list((index_root / "lake/data").rglob("*.parquet"))
    assert files
    with duckdb.connect() as con:
        for path in files:
            # Reading logical rows also detects leaked values in compressed columns.
            content = repr(con.read_parquet(str(path)).fetchall())
            assert "thought-marker-" not in content and "result-marker-" not in content, path

    expected: dict[str, list[dict[str, Any]]] = {name: [] for name in VIEW_NAMES}
    for agent, root in roots.items():
        report = _run(
            capsys, "materialize", "--agent", agent, "--workers", "1", "--quiesce-seconds", "0"
        )
        assert report["materialized"] == 1 and report["failed"] == 0
        corpus = tmp_path / ".atif-sql/corpus" / corpus_slug(root)
        rows = _view_rows(capsys, corpus.parent, "--corpus-root", str(corpus), "--no-lake")
        for view in VIEW_NAMES:
            expected[view].extend(rows[view])
    for view in VIEW_NAMES:
        assert sorted(indexed[view], key=repr) == sorted(expected[view], key=repr), view


def test_environment_selects_agent_and_index_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from atif_cli.index import index_root

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("ATIF_SQL_INDEX_ROOT", raising=False)
    assert index_root() == tmp_path / "cache/atif-sql"
    monkeypatch.setenv("ATIF_SQL_INDEX_ROOT", str(tmp_path / "other"))
    monkeypatch.setenv("ATIF_SQL_AGENT", "codex")
    monkeypatch.setenv("ATIF_SQL_SOURCE_ROOT", str(tmp_path / "rollouts"))
    write_rollout(tmp_path / "rollouts", CODEX)
    root = tmp_path / "explicit"
    args = ("index", "--index-root", str(root))
    assert _run(capsys, *args)["indexed"] == 1
    assert _run(capsys, *args)["up_to_date"] == 1
    assert _run(capsys, *args, "--force")["indexed"] == 1
    assert (root / "lake/catalog.reader.duckdb").is_file()
    assert not index_root().exists()


@pytest.mark.integration
def test_recent_transcript_partial_refresh_and_deletion(
    tmp_path: Path, index_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "claude/projects"
    first = write_synthetic_session(root, "first")
    second = write_synthetic_session(root, "second")
    second.touch()
    args = (
        "index",
        "--agent",
        "claude-code",
        "--source-root",
        str(root),
        "--index-root",
        str(index_root),
        "--workers",
        "2",
    )
    query = ("query", "SELECT session_id FROM sessions ORDER BY 1")
    assert _run(capsys, *args)["indexed"] == 2
    assert _run(capsys, *query) == [{"session_id": "first"}, {"session_id": "second"}]
    first.unlink()
    _run(capsys, *args, "--sessions", "second", "--force")
    assert _run(capsys, *query) == [{"session_id": "first"}, {"session_id": "second"}]
    assert _run(capsys, "query", "SELECT content FROM tool_results WHERE session_id='first'") == [
        {"content": None}
    ]
    _run(capsys, *args)
    assert _run(capsys, *query) == [{"session_id": "second"}]
    second.unlink()
    _run(capsys, *args)
    assert _run(capsys, *query) == []


@pytest.mark.integration
def test_query_prefers_explicit_and_durable_corpora(
    tmp_path: Path, index_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    custom = tmp_path / "custom/projects"
    write_synthetic_session(custom, "indexed")
    _run(capsys, "index", "--source-root", str(custom), "--workers", "1")
    query = ("query", "SELECT session_id FROM sessions")
    assert _run(capsys, *query) == [{"session_id": "indexed"}]

    explicit = tmp_path / "explicit"
    write_synthetic_session(tmp_path / "claude/projects", "archived")
    _run(capsys, "materialize", "--corpus-root", str(explicit), "--workers", "1")
    assert _run(capsys, *query, "--corpus-root", str(explicit)) == [{"session_id": "archived"}]
    assert _run(capsys, *query) == [{"session_id": "indexed"}]
    _run(capsys, "materialize", "--workers", "1")
    assert _run(capsys, *query) == [{"session_id": "archived"}]
    durable = tmp_path / ".atif-sql/corpus" / corpus_slug(tmp_path / "claude/projects")
    _run(capsys, "lake", "rebuild", "--corpus-root", str(durable))
    durable.rename(tmp_path / "offline-corpus")
    assert _run(capsys, *query) == [{"session_id": "archived"}]


@pytest.mark.integration
def test_query_selects_index_for_agent_absent_from_durable_lake(
    tmp_path: Path,
    index_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "claude/projects"
    write_synthetic_session(source, "archived")
    _run(capsys, "materialize", "--workers", "1")
    corpus = tmp_path / ".atif-sql/corpus" / corpus_slug(source)
    _run(capsys, "lake", "rebuild", "--corpus-root", str(corpus))
    write_rollout(tmp_path / "codex/sessions", CODEX)
    _run(capsys, "index", "--agent", "codex", "--workers", "1")

    query = ("query", "SELECT session_id FROM sessions", "--agent", "codex")
    assert _run(capsys, *query) == [{"session_id": CODEX}]
    assert _run(capsys, *query, "--all-corpora") == [{"session_id": "archived"}]
    assert _run(capsys, *query, "--corpus-root", str(corpus)) == [{"session_id": "archived"}]

    unbuilt_lake = tmp_path / "unbuilt"
    unbuilt_lake.mkdir()
    monkeypatch.setenv("ATIF_SQL_LAKE_ROOT", str(unbuilt_lake))
    assert _run(capsys, *query, "--all-corpora") == [{"session_id": CODEX}]


@pytest.mark.integration
def test_refresh_exception_keeps_published_index_queryable(
    tmp_path: Path,
    index_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from atif_cli import index

    write_synthetic_session(tmp_path / "claude/projects", "published")
    _run(capsys, "index", "--workers", "1")

    def fail_refresh(root: Path) -> None:
        assert root == index_root
        msg = "refresh lock inaccessible"
        raise PermissionError(msg)

    monkeypatch.setattr(index, "refresh_index_if_stale", fail_refresh)
    assert _run(capsys, "query", "SELECT session_id FROM sessions") == [{"session_id": "published"}]
    with pytest.raises(SystemExit) as exc:
        app(["search", "example", "--format", "json"], result_action="return_value")
    assert exc.value.code == 2
    assert '"no_embeddings"' in capsys.readouterr().err


@pytest.mark.integration
def test_stale_index_reads_published_snapshot_while_refresh_lock_is_busy(
    tmp_path: Path,
    index_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from atif_platform.locks import lock_exclusive

    root = tmp_path / "claude/projects"
    path = write_synthetic_session(root, "removed")
    _run(capsys, "index", "--workers", "1")
    query = ("query", "SELECT session_id FROM sessions")
    path.unlink()
    monkeypatch.delenv("ATIF_SQL_INDEX_REFRESH_INTERVAL_SECONDS")
    assert _run(capsys, *query) == [{"session_id": "removed"}]

    lock = index_root.with_name(index_root.name + ".lock")
    monkeypatch.setenv("ATIF_SQL_INDEX_REFRESH_INTERVAL_SECONDS", "0")
    with lock.open("a+b") as handle:
        lock_exclusive(handle.fileno())
        assert _run(capsys, *query) == [{"session_id": "removed"}]
        app(
            ["query", "SELECT content FROM tool_results", "--format", "json"],
            result_action="return_value",
        )
        captured = capsys.readouterr()
        assert json.loads(captured.out) == [{"content": None}]
        assert sum("stale" in line for line in captured.err.splitlines()) == 1
    assert _run(capsys, *query) == []


@pytest.mark.parametrize("workers", [1, 2])
def test_conversion_failure_isolated_and_retried(
    tmp_path: Path,
    index_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    workers: int,
) -> None:
    from atif_cli import index

    source = tmp_path / "claude/projects"
    bad = write_synthetic_session(source, "bad")
    write_synthetic_session(source, "good")
    convert = index.convert_and_audit

    def fail_one(path: Path, *, pointer: bool) -> Any:
        if path == bad:
            raise KeyError(path.stem)
        return convert(path, pointer=pointer)

    args = ("index", "--workers", str(workers))
    with monkeypatch.context() as patch:
        patch.setattr(index, "convert_and_audit", fail_one)
        report = _run(capsys, *args)
    assert (report["failed"], report["indexed"]) == (1, 1)
    assert _run(capsys, "query", "SELECT session_id FROM sessions") == [{"session_id": "good"}]
    retried = _run(capsys, *args)
    assert (retried["up_to_date"], retried["indexed"]) == (1, 1)


@pytest.mark.parametrize("stale", ["state", "lake", "lock"])
def test_auto_refresh_keeps_last_snapshot(
    tmp_path: Path,
    index_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    stale: str,
) -> None:
    from atif_cli import index

    source = tmp_path / "claude/projects"
    write_synthetic_session(source, "published")
    _run(capsys, "index", "--workers", "1")
    write_synthetic_session(source, "pending")
    monkeypatch.setenv("ATIF_SQL_INDEX_REFRESH_INTERVAL_SECONDS", "0")
    if stale == "state":
        monkeypatch.setattr(index, "CONVERTER_SCHEMA_VERSION", index.CONVERTER_SCHEMA_VERSION + 1)
    elif stale == "lake":
        from atif_duck.infrastructure.lake import LakeLayout

        def needs_rebuild(layout: LakeLayout) -> bool:
            return layout.root == index_root / "lake"

        monkeypatch.setattr(index, "index_lake_needs_rebuild", needs_rebuild)
    else:
        lock = index_root.with_name(index_root.name + ".lock")
        lock.unlink()
        lock.mkdir()
    before = (index_root / "lake/catalog.reader.duckdb").read_bytes()
    index.refresh_index_if_stale(index_root)
    assert (index_root / "lake/catalog.reader.duckdb").read_bytes() == before
    assert _run(capsys, "query", "SELECT session_id FROM sessions") == [{"session_id": "published"}]


def test_background_refresh_continues_past_bad_partition(
    tmp_path: Path,
    index_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "claude/projects"
    write_synthetic_session(source, "first")
    _run(capsys, "index", "--workers", "1")
    broken = index_root / "corpus/000-broken"
    broken.mkdir()
    (broken / "index_state.json").write_text("{}")
    write_synthetic_session(source, "second")
    monkeypatch.setenv("ATIF_SQL_INDEX_REFRESH_INTERVAL_SECONDS", "0")
    assert _run(capsys, "query", "SELECT session_id FROM sessions ORDER BY 1") == [
        {"session_id": "first"},
        {"session_id": "second"},
    ]


def test_cold_query_names_both_initialization_commands(
    index_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from atif_cli.app import query
    from atif_cli.output import OutputFormat

    with pytest.raises(SystemExit) as exc:
        query("SELECT 1", fmt=OutputFormat.JSON)
    assert exc.value.code == 70
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["kind"] == "runtime_error"
    assert "atif-sql index" in err["hint"] and "atif-sql materialize" in err["hint"]
    assert not index_root.exists()


@pytest.mark.integration
def test_mutation_during_conversion_preserves_published_rows(
    tmp_path: Path,
    index_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from atif_converter.infrastructure import raw_records

    main = write_synthetic_session(tmp_path / "claude/projects", "changing")
    args = ("index", "--index-root", str(index_root), "--workers", "1")
    _run(capsys, *args)
    query = ("query", "SELECT message FROM steps WHERE source='user'")
    published = _run(capsys, *query)
    assert published == [{"message": "hello please run a tool"}]
    main.write_text(main.read_text().replace("hello please run a tool", "updated dialogue"))
    fingerprint = raw_records._fingerprint

    def append_before_recheck(path: Path) -> raw_records.FileFingerprint:
        with path.open("ab") as handle:
            handle.write(b"\n")
        return fingerprint(path)

    with monkeypatch.context() as patch:
        patch.setattr(raw_records, "_fingerprint", append_before_recheck)
        report = _run(capsys, *args)
        assert report["indexed"] == report["failed"] == 0
    assert _run(capsys, *query) == published
    calls = 0

    def append_once(path: Path) -> raw_records.FileFingerprint:
        nonlocal calls
        calls += 1
        return append_before_recheck(path) if calls == 1 else fingerprint(path)

    monkeypatch.setattr(raw_records, "_fingerprint", append_once)
    assert _run(capsys, *args)["indexed"] == 1
    assert calls == 2
    assert _run(capsys, *query) == [{"message": "updated dialogue"}]
