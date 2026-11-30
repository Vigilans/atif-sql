# SPDX-License-Identifier: Apache-2.0

"""Exercise the pointer index through the CLI over two local transcript formats."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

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
    monkeypatch.setenv("COPILOT_HOME", str(tmp_path / "copilot"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("OPENCLAW_HOME", str(tmp_path / "openclaw-home"))
    monkeypatch.setenv("OPENCLAW_STATE_DIR", str(tmp_path / "openclaw"))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi-agent"))
    monkeypatch.setenv("PI_CODING_AGENT_SESSION_DIR", str(tmp_path / "pi"))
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


def _jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(map(json.dumps, records)) + "\n")


def _extra_sources(root: Path) -> dict[str, set[str]]:
    _jsonl(
        root / "copilot/session-state/events-id/events.jsonl",
        [
            {"type": "session.start", "data": {"sessionId": "events-id"}},
            {
                "type": "user.message",
                "data": {"content": "question", "transformedContent": "injected"},
            },
            {
                "type": "assistant.message",
                "data": {
                    "content": "reply",
                    "reasoningText": REASON,
                    "toolRequests": [
                        {"name": "read", "toolCallId": "copilot-call", "arguments": {}}
                    ],
                },
            },
            {
                "type": "tool.execution_complete",
                "data": {"toolCallId": "copilot-call", "result": {"content": RESULT}},
            },
        ],
    )
    with closing(sqlite3.connect(root / "copilot/session-store.db")) as db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY);
            CREATE TABLE turns(id INTEGER PRIMARY KEY, session_id TEXT, turn_index INTEGER,
                               user_message TEXT, assistant_response TEXT, timestamp TEXT);
            INSERT INTO sessions VALUES ('events-id'), ('store-id');
            INSERT INTO turns VALUES (1,'events-id',0,'shadowed','shadowed',NULL),
                                     (2,'store-id',0,'store question','store reply',NULL);
        """)
    (root / "hermes").mkdir()
    with closing(sqlite3.connect(root / "hermes/state.db")) as db, db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY);
            CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
                                  reasoning_content TEXT, tool_calls TEXT, tool_call_id TEXT);
            INSERT INTO sessions VALUES ('hermes-id'), ('sibling');
            INSERT INTO messages VALUES (1, 'hermes-id', 'user', 'question', NULL, NULL, NULL),
                                        (2, 'sibling', 'user', 'sibling question', NULL, NULL, NULL);
        """)
        db.execute(
            "INSERT INTO messages VALUES (3, 'hermes-id', 'assistant', 'reply', ?, ?, NULL)",
            (
                REASON,
                json.dumps(
                    [{"id": "hermes-call", "function": {"name": "read", "arguments": "{}"}}]
                ),
            ),
        )
        db.execute(
            "INSERT INTO messages VALUES (4, 'hermes-id', 'tool', ?, NULL, NULL, 'hermes-call')",
            ("\x00json:" + json.dumps([{"type": "text", "text": RESULT}]),),
        )
    for sid in ("claw", "claw-topic-7"):
        _jsonl(
            root / f"openclaw/agents/test/sessions/{sid}.jsonl",
            [
                {
                    "type": "message",
                    "id": "user",
                    "message": {"role": "user", "content": "question"},
                },
                {
                    "type": "message",
                    "id": "reply",
                    "parentId": "user",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "reply"},
                            {"type": "thinking", "thinking": REASON},
                            {
                                "type": "toolCall",
                                "id": "claw-call",
                                "name": "read",
                                "arguments": {},
                            },
                        ],
                    },
                },
                {
                    "type": "message",
                    "id": "result",
                    "parentId": "reply",
                    "message": {"role": "toolResult", "toolCallId": "claw-call", "content": RESULT},
                },
            ],
        )
    pi = "2026-01-02T03-04-05_00000000-0000-4000-8000-000000000000"
    _jsonl(
        root / f"pi/--test--/{pi}.jsonl",
        [
            {"type": "session", "id": "header", "cwd": "/test", "version": 3},
            {
                "type": "message",
                "id": "root",
                "parentId": None,
                "message": {"role": "user", "content": "question"},
            },
            {
                "type": "message",
                "id": "old",
                "parentId": "root",
                "message": {"role": "assistant", "content": "abandoned"},
            },
            {
                "type": "message",
                "id": "new",
                "parentId": "root",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": REASON},
                        {"type": "toolCall", "id": "pi-call", "name": "read", "arguments": {}},
                    ],
                },
            },
            {
                "type": "message",
                "id": "tool",
                "parentId": "new",
                "message": {"role": "toolResult", "toolCallId": "pi-call", "content": RESULT},
            },
            {
                "type": "message",
                "id": "bash",
                "parentId": "tool",
                "message": {
                    "role": "bashExecution",
                    "command": "pwd",
                    "output": RESULT + "shell",
                    "exitCode": 0,
                },
            },
            {"type": "compaction", "id": "end", "parentId": "bash", "summary": "short summary"},
        ],
    )
    return {
        "copilot": {"events-id", "store-id"},
        "hermes": {"hermes-id", "sibling"},
        "openclaw": {"claw", "claw-topic-7"},
        "pi": {pi},
    }


@pytest.mark.integration
def test_extra_agent_index_matches_materialize(
    tmp_path: Path, index_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sessions = _extra_sources(tmp_path)
    options = ("--workers", "1")
    report = _run(capsys, "index", "--all-agents", *options)
    assert report["indexed"] == 7 and report["failed"] == 0
    for agent, ids in sessions.items():
        indexed = _view_rows(capsys, index_root / "corpus", "--agent", agent)
        assert {(r["agent"], r["session_id"]) for r in indexed["sessions"]} == {
            (agent, sid) for sid in ids
        }
        assert all(
            r["message"] not in {"shadowed", "injected", "abandoned"} for r in indexed["steps"]
        )
        if agent == "pi":
            assert indexed["sessions"][0]["cwd"] == "/test"
        assert REASON in {r["reasoning_content"] for r in indexed["steps"]}
        outputs = [(r["session_id"], json.loads(r["content"])) for r in indexed["tool_results"]]
        expected_outputs = [(sid, RESULT) for sid in ids - {"sibling", "store-id"}]
        if agent == "pi":
            (sid,) = ids
            expected_outputs.append((sid, RESULT + "shell"))
        assert sorted(outputs) == sorted(expected_outputs)
        report = _run(capsys, "materialize", "--agent", agent, *options, "--quiesce-seconds", "0")
        assert report["materialized"] == len(ids) and report["failed"] == 0
        status = _run(capsys, "status", "--agent", agent)
        assert status["agent"] == agent and status["source_sessions"] == len(ids)
        expected = _view_rows(
            capsys,
            Path(status["corpus_root"]).parent,
            "--corpus-root",
            status["corpus_root"],
            "--no-lake",
        )
        for view in VIEW_NAMES:
            assert indexed[view] == expected[view], (agent, view)
    with duckdb.connect() as con:
        for path in (index_root / "lake/data").rglob("*.parquet"):
            rows = repr(con.read_parquet(str(path)).fetchall())
            assert "result-marker-" not in rows and "thought-marker-" not in rows, path


@pytest.mark.integration
@pytest.mark.parametrize(
    ("command", "written"), [("materialize", "materialized"), ("index", "indexed")]
)
def test_sqlite_quiescence_is_per_session(
    tmp_path: Path, index_root: Path, capsys: pytest.CaptureFixture[str], command: str, written: str
) -> None:
    root = tmp_path / "copilot"
    root.mkdir()
    store = root / "session-store.db"
    now = datetime.now(UTC)
    quiet = (now - timedelta(minutes=10)).isoformat()
    with closing(sqlite3.connect(store)) as db, db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY, updated_at TEXT);
            CREATE TABLE turns(session_id TEXT, turn_index INTEGER, user_message TEXT, timestamp TEXT);
        """)
        db.executemany(
            "INSERT INTO sessions VALUES (?, ?)", [("quiet", quiet), ("active", now.isoformat())]
        )
        db.executemany(
            "INSERT INTO turns VALUES (?, 0, 'question', ?)", [("quiet", quiet), ("active", quiet)]
        )
    args = (command, "--agent", "copilot", "--workers", "1")
    first = _run(capsys, *args)
    assert first[written] == (2 if command == "index" else 1)
    assert first["up_to_date"] == 0
    with closing(sqlite3.connect(store)) as db, db:
        db.execute(
            "INSERT INTO turns VALUES ('active', 1, 'another turn', ?)",
            (datetime.now(UTC).isoformat(),),
        )
    second = _run(capsys, *args)
    assert second[written] == (1 if command == "index" else 0)
    assert second["up_to_date"] == 1
    if command == "index":
        [(state)] = index_root.glob("corpus/*/index_state.json")
        assert json.loads(state.read_text())["marks"].keys() == {"quiet", "active"}
    else:
        assert first["skipped_live"] == second["skipped_live"] == 1
        meta = tmp_path / ".atif-sql/corpus" / corpus_slug(root) / "sessions/quiet/meta.json"
        assert json.loads(meta.read_text())["source_files"] == [str(store)]


@pytest.mark.integration
def test_shared_database_partial_refresh(
    tmp_path: Path,
    index_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _extra_sources(tmp_path)
    store = tmp_path / "hermes/state.db"
    monkeypatch.setenv("ATIF_SQL_SOURCE_ROOT", str(store))
    out = tmp_path / "converted.json"
    app(
        [
            "convert",
            str(store),
            "--agent",
            "hermes",
            "--session-id",
            "sibling",
            "--trajectory-out",
            str(out),
        ],
        result_action="return_value",
    )
    capsys.readouterr()
    assert [s["message"] for s in json.loads(out.read_text())["steps"]] == ["sibling question"]
    query = (
        "query",
        "SELECT message FROM steps WHERE source='user' ORDER BY 1",
        "--agent",
        "hermes",
    )
    for command in ("index", "materialize"):
        args = (
            command,
            "--agent",
            "hermes",
            "--source-root",
            str(store),
            "--workers",
            "1",
            *(("--quiesce-seconds", "0") if command == "materialize" else ()),
        )
        key = "indexed" if command == "index" else "materialized"
        assert _run(capsys, *args)[key] == 2
        result = _run(capsys, "query", "SELECT content FROM tool_results", "--agent", "hermes")
        assert [json.loads(row["content"]) for row in result] == [RESULT]
        with closing(sqlite3.connect(store)) as db, db:
            db.execute(
                "UPDATE messages SET content = session_id || ? WHERE role='user'", (command,)
            )
        assert _run(capsys, *args, "--sessions", "hermes-id")[key] == 1
        assert _run(capsys, *args)[key] == 1
        assert _run(capsys, *query) == [
            {"message": "hermes-id" + command},
            {"message": "sibling" + command},
        ]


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
    (hit,) = _run(capsys, "search", "hello")
    assert (
        hit["session_id"],
        hit["trajectory_id"],
        hit["step_id"],
        hit["snippet"],
        hit["sim"],
    ) == (
        "published",
        "published",
        1,
        "hello please run a tool",
        None,
    )
    assert hit["score"] > 0
    with pytest.raises(SystemExit) as exc:
        app(
            ["search", "example", "--mode", "vec", "--format", "json"], result_action="return_value"
        )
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


def _embeddable_session(source: Path, session_id: str) -> Path:
    path = write_synthetic_session(source, session_id)
    text = f"Please embed the user message in synthetic session {session_id}."
    path.write_text(path.read_text().replace("hello please run a tool", text))
    return path


@pytest.fixture
def embed_provider(monkeypatch: pytest.MonkeyPatch) -> Mock:
    def vectors(texts: list[str]) -> list[list[float]]:
        return [[1.0] * 256 for _ in texts]

    provider = Mock(model_id="global.cohere.embed-v4:0", dimension=256)
    provider.embed_documents = AsyncMock(side_effect=vectors)
    build = Mock(return_value=provider)
    monkeypatch.setenv("ATIF_SQL_EMBED_PROVIDER", "cohere")
    monkeypatch.setenv("ATIF_SQL_OUTPUT_DIMENSION", "256")
    monkeypatch.setattr("atif_embed.infrastructure.providers.build_embedder", build)
    return build


@pytest.mark.integration
def test_index_embedding_opt_in_and_bounded_catchup(
    tmp_path: Path,
    index_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    embed_provider: Mock,
) -> None:
    source = tmp_path / "claude/projects"
    first = _embeddable_session(source, "first")
    index = ("index", "--workers", "1")
    embed = ("embed", "--agent", "claude-code")
    with monkeypatch.context() as env:
        env.setenv("ATIF_SQL_OUTPUT_DIMENSION", "invalid")
        assert _run(capsys, *index)["indexed"] == 1
    assert _run(capsys, *index)["up_to_date"] == 1
    store = index_root / "corpus" / corpus_slug(source) / "embeddings_lance"
    plan = _run(capsys, *embed, "--dry-run")
    assert (plan["discovery"], plan["store"], plan["candidates"]) == ("lake-full", str(store), 1)
    assert not store.exists()
    embed_provider.assert_not_called()

    assert _run(capsys, *embed, "--all")["rows_processed"] == 1
    assert (store / "embeddings.lance").is_dir()
    watermark = store / "lake_watermark.json"
    initial = json.loads(watermark.read_bytes())
    assert initial["stored_rows"] == 1
    documents = embed_provider.return_value.embed_documents
    documents.reset_mock()
    _embeddable_session(source, "second")
    _embeddable_session(source, "third")
    monkeypatch.setenv("ATIF_SQL_INDEX_EMBED_LIMIT", "1")
    assert _run(capsys, *index)["indexed"] == 2
    assert len(documents.call_args.args[0]) == 1
    assert _run(capsys, *embed, "--dry-run")["candidates"] == 1
    assert json.loads(watermark.read_bytes()) == initial

    assert _run(capsys, *index)["up_to_date"] == 3
    assert documents.call_count == 2
    _run(capsys, *index)
    caught_up = json.loads(watermark.read_bytes())
    assert caught_up["snapshot_id"] > initial["snapshot_id"]
    assert caught_up["stored_rows"] == 3
    assert documents.call_count == 2
    assert not (tmp_path / ".atif-sql/corpus" / corpus_slug(source)).exists()

    first.unlink()
    _run(capsys, *index)
    preview = _run(capsys, *embed, "--prune-orphans")
    assert (preview["orphans"], preview["deleted"], preview["pending_sessions"]) == (1, 0, 0)
    assert _run(capsys, *embed, "--prune-orphans", "--no-dry-run")["deleted"] == 1
    assert documents.call_count == 2


@pytest.mark.integration
def test_read_refresh_and_disabled_index_leave_embedding_to_explicit_index(
    tmp_path: Path,
    index_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    embed_provider: Mock,
) -> None:
    from atif_embed.domain.errors import EmbeddingProviderUnavailable

    source = tmp_path / "custom-projects"
    _embeddable_session(source, "initial")
    index = ("index", "--source-root", str(source), "--workers", "1")
    _run(capsys, *index)
    assert _run(capsys, "embed", "--agent", "claude-code", "--all")["rows_processed"] == 1
    store = index_root / "corpus" / corpus_slug(source) / "embeddings_lance"
    watermark = store / "lake_watermark.json"
    initial = watermark.read_bytes()
    documents = embed_provider.return_value.embed_documents
    documents.reset_mock()
    _embeddable_session(source, "next")
    monkeypatch.setenv("ATIF_SQL_INDEX_REFRESH_INTERVAL_SECONDS", "0")
    assert _run(capsys, "query", "SELECT count(*) AS n FROM sessions") == [{"n": 2}]
    _run(capsys, "search", "synthetic", "--mode", "lex")
    monkeypatch.setenv("ATIF_SQL_INDEX_EMBED_LIMIT", "0")
    assert _run(capsys, *index)["up_to_date"] == 2
    documents.assert_not_called()
    monkeypatch.delenv("ATIF_SQL_INDEX_EMBED_LIMIT")
    documents.side_effect = EmbeddingProviderUnavailable("synthetic outage")
    assert _run(capsys, *index)["up_to_date"] == 2
    documents.assert_awaited_once()
    assert watermark.read_bytes() == initial
    assert _run(capsys, "embed", "--agent", "claude-code", "--dry-run")["candidates"] == 1


@pytest.mark.integration
def test_embed_all_indexed_agents_and_scope_errors(
    tmp_path: Path, index_root: Path, capsys: pytest.CaptureFixture[str], embed_provider: Mock
) -> None:
    claude = tmp_path / "claude/projects"
    codex = tmp_path / "codex/sessions"
    _embeddable_session(claude, "claude-one")
    rollout = write_rollout(codex, CODEX)
    rollout.write_text(
        rollout.read_text().replace("say ok", "Please embed the sole synthetic Codex user message.")
    )
    _run(capsys, "index", "--all-agents", "--workers", "1")
    slugs = {corpus_slug(claude), corpus_slug(codex)}
    report = _run(capsys, "embed", "--all-agents", "--dry-run")
    assert {entry["corpus"] for entry in report["corpora"]} == slugs
    for entry in report["corpora"]:
        assert entry["store"] == str(index_root / "corpus" / entry["corpus"] / "embeddings_lance")
        assert entry["candidates"] == 1
    embed_provider.assert_not_called()
    report = _run(capsys, "embed", "--all-agents", "--all")
    assert {
        entry["corpus"]: entry["rows_processed"] for entry in report["corpora"]
    } == dict.fromkeys(slugs, 1)
    report = _run(capsys, "embed", "--all-agents", "--prune-orphans")
    assert {entry["corpus"]: entry["orphans"] for entry in report["corpora"]} == dict.fromkeys(
        slugs, 0
    )
    for flags in (("--agent", "codex"), ("--corpus-root", str(tmp_path / "override"))):
        with pytest.raises(SystemExit) as exc:
            _run(capsys, "embed", "--all-agents", "--dry-run", *flags)
        assert exc.value.code == 64
        assert json.loads(capsys.readouterr().err)["error"]["kind"] == "invalid_input"
    with pytest.raises(SystemExit):
        _run(capsys, "embed", "--agent", "codex", "--no-lake", "--dry-run")
    assert json.loads(capsys.readouterr().err)["error"]["message"]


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
    convert = index._convert

    def fail_one(source: Any, **kwargs: Any) -> Any:
        if Path(source.session_jsonl) == bad:
            raise KeyError(bad.stem)
        return convert(source, **kwargs)

    args = ("index", "--workers", str(workers))
    with monkeypatch.context() as patch:
        patch.setattr(index, "_convert", fail_one)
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


@pytest.mark.integration
def test_hermes_malformed_structured_text(
    tmp_path: Path, index_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "hermes"
    root.mkdir()
    malformed = "\x00json:{bad"
    with closing(sqlite3.connect(root / "state.db")) as db, db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY);
            CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT);
            INSERT INTO sessions VALUES ('s');
            INSERT INTO messages VALUES (1,'s','user','question');
        """)
        db.execute("INSERT INTO messages VALUES (2,'s','tool',?)", (malformed,))
    for command, written in (("index", "indexed"), ("materialize", "materialized")):
        assert (
            _run(
                capsys,
                command,
                "--agent",
                "hermes",
                "--workers",
                "1",
                *(("--quiesce-seconds", "0") if command == "materialize" else ()),
            )[written]
            == 1
        )
        mode = ("--no-lake",) if command == "materialize" else ()
        rows = _run(capsys, "query", "SELECT content FROM tool_results", "--agent", "hermes", *mode)
        assert [json.loads(row["content"]) for row in rows] == [malformed]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("command", "written"), [("materialize", "materialized"), ("index", "indexed")]
)
def test_hermes_rewind_without_timestamp_change(
    command: str, written: str, tmp_path: Path, index_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "hermes"
    root.mkdir()
    store = root / "state.db"
    with closing(sqlite3.connect(store)) as db, db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY);
            CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
                                  timestamp REAL, active INTEGER, compacted INTEGER);
            INSERT INTO sessions VALUES ('s');
            INSERT INTO messages VALUES (1, 's', 'user', 'first', 1000, 1, 0),
                                        (2, 's', 'assistant', 'second', 1000, 1, 0);
        """)
    args = (command, "--agent", "hermes", "--workers", "1")
    query = ("query", "SELECT message FROM steps ORDER BY step_id", "--agent", "hermes")
    if command == "materialize":
        query += ("--no-lake",)
    assert _run(capsys, *args)[written] == 1
    assert _run(capsys, *query) == [{"message": "first"}, {"message": "second"}]
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("UPDATE messages SET active=0, compacted=0 WHERE id=2")
    assert _run(capsys, *args)[written] == 1
    assert _run(capsys, *query) == [{"message": "first"}]
    assert _run(capsys, *args)["up_to_date"] == 1


@pytest.mark.integration
def test_hermes_rewound_rows_do_not_dereference_withdrawn_text(
    tmp_path: Path, index_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "hermes"
    root.mkdir()
    store = root / "state.db"
    with closing(sqlite3.connect(store)) as db, db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY);
            CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
                                  reasoning_content TEXT, tool_calls TEXT, tool_call_id TEXT,
                                  timestamp REAL, active INTEGER, compacted INTEGER);
            INSERT INTO sessions VALUES ('s');
        """)
        calls = json.dumps([{"id": "c", "function": {"name": "read", "arguments": "{}"}}])
        db.execute(
            "INSERT INTO messages VALUES (1,'s','assistant','reply','withdrawn thought',?,NULL,1000,1,0)",
            (calls,),
        )
        db.execute(
            "INSERT INTO messages VALUES (2,'s','tool','withdrawn output',NULL,NULL,'c',1000,1,0)"
        )
    args = ("--agent", "hermes", "--workers", "1")
    assert _run(capsys, "index", *args)["indexed"] == 1
    reasoning = ("query", "SELECT reasoning_content AS v FROM steps", "--agent", "hermes")
    output = ("query", "SELECT content AS v FROM tool_results", "--agent", "hermes")
    assert _run(capsys, *reasoning) == [{"v": "withdrawn thought"}]
    assert _run(capsys, *output) == [{"v": '"withdrawn output"'}]
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("UPDATE messages SET active=0, compacted=0")
    assert _run(capsys, *reasoning) == [{"v": None}]
    assert _run(capsys, *output) == [{"v": None}]
    assert "withdrawn" not in capsys.readouterr().out


@pytest.mark.integration
def test_vacuum_renumbering_rowids_refreshes_pointers(
    tmp_path: Path, index_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "hermes"
    root.mkdir()
    store = root / "state.db"
    with closing(sqlite3.connect(store)) as db, db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY);
            CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT);
            INSERT INTO sessions VALUES ('s'), ('other');
            INSERT INTO messages VALUES (1,'other','user','gone'),
                                        (1,'s','user','question'),
                                        (2,'s','tool','tool text');
        """)
    args = ("--agent", "hermes", "--workers", "1")
    query = ("query", "SELECT content AS v FROM tool_results", "--agent", "hermes")
    assert _run(capsys, "index", *args)["indexed"] == 2
    assert _run(capsys, *query) == [{"v": '"tool text"'}]
    with closing(sqlite3.connect(store)) as db:
        db.execute("DELETE FROM messages WHERE session_id = 'other'")
        db.commit()
        db.execute("VACUUM")
    assert _run(capsys, "index", *args)["indexed"] >= 1
    assert _run(capsys, *query) == [{"v": '"tool text"'}]
