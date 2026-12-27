# SPDX-License-Identifier: Apache-2.0

"""Synthetic SQLite histories, including a schema with session-local message ids."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from atif_converter.application.convert_sqlite import convert_sqlite_and_audit
from atif_converter.domain.errors import InvalidSessionInput

if TYPE_CHECKING:
    from pathlib import Path


def test_copilot_shared_store(tmp_path: Path) -> None:
    path = tmp_path / "session store #1.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        CREATE TABLE sessions(id TEXT PRIMARY KEY, cwd TEXT, branch TEXT, created_at TEXT, updated_at TEXT);
        CREATE TABLE turns(id INTEGER PRIMARY KEY, session_id TEXT, turn_index INTEGER,
                           user_message TEXT, assistant_response TEXT, timestamp TEXT);
        INSERT INTO sessions VALUES ('s', '/example', 'topic', '2025-01-01', '2025-01-02'),
                                    ('other', NULL, NULL, NULL, NULL);
        INSERT INTO turns VALUES (1,'s',1,'next','done','2025-01-02'),
                                 (2,'other',0,'unrelated',NULL,NULL),
                                 (3,'s',0,'start','ok','2025-01-01');
        """)
    with pytest.raises(InvalidSessionInput, match="--session-id"):
        convert_sqlite_and_audit(path, agent="copilot")
    result, report = convert_sqlite_and_audit(path, agent="copilot", session_id="s")
    assert result.is_valid, result.validation_errors
    assert [s["message"] for s in result.trajectory["steps"]] == ["start", "ok", "next", "done"]
    assert result.trajectory["agent"]["extra"]["git"]["branch"] == "topic"
    assert (
        report.records_total
        == report.records_converted + report.records_captured + report.records_dropped
        == len(result.edges_lines)
        == 5
    )
    raw_ids = [json.loads(edge)["uuid"] for edge in result.edges_lines]
    assert raw_ids == ["session:s", "s:3:user", "s:3:agent", "s:1:user", "s:1:agent"]
    for step in result.trajectory["steps"]:
        assert step["extra"]["source_uuids"][0] in raw_ids
    assert json.loads(result.events_lines[0])["payload"]["created_at"] == "2025-01-01"


def test_hermes_cells_and_message_order(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    calls = json.dumps([{"id": "call", "function": {"name": "read", "arguments": '{"n":1}'}}])
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        CREATE TABLE sessions(session_id TEXT PRIMARY KEY, title TEXT);
        CREATE TABLE messages(session_id TEXT, position INTEGER, id INTEGER, role TEXT, content TEXT,
                              reasoning_content TEXT, tool_calls TEXT, tool_call_id TEXT, timestamp REAL);
        INSERT INTO sessions VALUES ('s','example');
        INSERT INTO messages VALUES ('s',0,5,'system','context',NULL,NULL,NULL,3),
                                    ('s',1,4,'user','question',NULL,NULL,NULL,4),
                                    ('s',3,2,'tool','spécimen',NULL,NULL,'call',6),
                                    ('s',4,1,'unknown','discarded',NULL,NULL,NULL,7);
        """)
        db.execute(
            "INSERT INTO messages VALUES ('s',2,3,'assistant','answer','réason',?,NULL,5)", (calls,)
        )
        db.commit()
    result, report = convert_sqlite_and_audit(path, agent="hermes")
    assert result.is_valid, result.validation_errors
    assert [s["source"] for s in result.trajectory["steps"]] == ["system", "user", "agent"]
    step = result.trajectory["steps"][-1]
    assert step["reasoning_content"] == "réason"
    assert step["tool_calls"] == [
        {"tool_call_id": "call", "function_name": "read", "arguments": {"n": 1}}
    ]
    assert step["observation"]["results"] == [{"source_call_id": "call", "content": "spécimen"}]
    assert report.to_json()["gaps_observed"] == ["hermes_records_dropped"]
    assert (
        report.records_captured == 1
        and report.records_converted == 4
        and report.records_dropped == 1
    )
    pointer, _ = convert_sqlite_and_audit(path, agent="hermes", pointer=True, confined_root=path)
    indexed = pointer.trajectory["steps"][-1]
    assert (
        "reasoning_content" not in indexed and "content" not in indexed["observation"]["results"][0]
    )
    for encoded, expected in (
        (indexed["_reasoning_ref"], "réason"),
        (indexed["observation"]["results"][0]["_content_ref"], "spécimen"),
    ):
        ref = json.loads(encoded)
        assert ref["kind"] == "sqlite" and ref["path"] == str(path) and ref["key_col"] == "rowid"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            value = db.execute(
                "SELECT reasoning_content, content FROM messages WHERE rowid=?", (ref["key_val"],)
            ).fetchone()[0 if ref["val_col"] == "reasoning_content" else 1]
        assert value == expected
        assert ref["sha256"] == hashlib.sha256(expected.encode()).hexdigest()


def test_hermes_tool_arguments_and_invalid_containers(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    args = ["[1,2]", "42", "null", False, [], None, "unfinished {"]
    calls = [
        {"id": str(i), "function": {"name": "read", "arguments": a}} for i, a in enumerate(args)
    ]
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY);
            CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
                                  tool_calls TEXT, timestamp REAL);
            INSERT INTO sessions VALUES ('s');
        """)
        db.execute(
            "INSERT INTO messages VALUES (1,'s','assistant','',?,1756684800.125)",
            (json.dumps(calls),),
        )
        db.commit()
        result, _ = convert_sqlite_and_audit(path, agent="hermes")
        assert result.is_valid, result.validation_errors
        (step,) = result.trajectory["steps"]
        assert (
            step["timestamp"]
            == json.loads(result.edges_lines[-1])["ts"]
            == "2025-09-01T00:00:00.125000+00:00"
        )
        assert [call["arguments"] for call in step["tool_calls"]] == [
            {"value": [1, 2]},
            {"value": 42},
            {"value": None},
            {"value": False},
            {"value": []},
            {},
            {"input": "unfinished {"},
        ]
        for malformed in ("[", "{}", "[{}]"):
            db.execute("UPDATE messages SET tool_calls=?", (malformed,))
            db.commit()
            with pytest.raises(InvalidSessionInput, match=r"messages\.tool_calls"):
                convert_sqlite_and_audit(path, agent="hermes")


def test_hermes_structured_content_and_withdrawn_rows(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    content = "\x00json:" + json.dumps(
        [
            {"type": "text", "text": "visible"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,private"}},
        ]
    )
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE sessions(id TEXT PRIMARY KEY);
            INSERT INTO sessions VALUES ('s');
            CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
                                  active INTEGER, compacted INTEGER);
            INSERT INTO messages VALUES (1,'s','user','rewound',0,0),
                                        (2,'s','user','compacted',0,1),
                                        (3,'s','assistant','active',NULL,NULL);
        """)
        db.execute("INSERT INTO messages VALUES (4,'s','user',?,1,0)", (content,))
        db.execute("INSERT INTO messages VALUES (5,'s','tool',?,1,0)", (content,))
    for confined in (None, tmp_path):
        result, report = convert_sqlite_and_audit(path, agent="hermes", confined_root=confined)
        assert result.is_valid, result.validation_errors
        steps = result.trajectory["steps"]
        assert [step["message"] for step in steps] == [
            "compacted",
            "active",
            "visible\n[image_url]",
            "",
        ]
        assert steps[-1]["observation"]["results"][0]["content"] == "visible\n[image_url]"
        assert report.records_dropped == 1 and len(result.edges_lines) == report.records_total == 6
        assert report.record_counts["withdrawn"] == 1
        edge = json.loads(result.edges_lines[1])
        assert (edge["uuid"], edge["type"], edge["tool_use_ids"]) == ("s:1", "withdrawn", [])
        assert "rewound" not in str(result)
        assert report.to_json()["gaps_observed"] == ["hermes_records_dropped"]


def test_confined_database_rejects_symlinked_file_and_parent(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    real = outside / "state.db"
    with closing(sqlite3.connect(real)) as db:
        db.executescript("CREATE TABLE sessions(id TEXT); INSERT INTO sessions VALUES ('s');")
    root = tmp_path / "registered"
    root.mkdir()
    (root / "state.db").symlink_to(real)
    (root / "dir").symlink_to(outside, target_is_directory=True)
    for path in (root / "state.db", root / "dir" / "state.db"):
        with pytest.raises(InvalidSessionInput, match="cannot read session database"):
            convert_sqlite_and_audit(path, agent="hermes", pointer=True, confined_root=root)


@pytest.mark.parametrize("cross_device", [False, True])
def test_pinned_sqlite_main_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, cross_device: bool
) -> None:
    import errno
    import os
    import tempfile
    from contextlib import ExitStack
    from pathlib import Path

    from atif_converter.infrastructure.confined_file import confined_fds, immutable_database

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    source = tmp_path / "checkpointed.db"
    with closing(sqlite3.connect(source)) as db:
        db.executescript(
            "PRAGMA journal_mode=WAL; CREATE TABLE data(x); INSERT INTO data VALUES (7)"
        )
    if cross_device:

        def refuse_link(*args: object, **kwargs: object) -> None:
            raise OSError(errno.EXDEV, "cross-device link")

        monkeypatch.setattr(os, "link", refuse_link)
        with source.open("ab") as stream:
            stream.truncate(2 * 1024 * 1024)
    else:
        # A sparse main file above SQLITE_LIMIT_LENGTH must still open without copying it into RAM.
        with source.open("ab") as stream:
            stream.truncate(3 * 1024**3)
    with ExitStack() as stack:
        directory, fd = confined_fds(source, tmp_path, stack)
        db = immutable_database(directory, source.name, fd, stack)
        private = Path(db.execute("PRAGMA database_list").fetchone()[2])
        if os.name != "nt":
            assert private.parent.stat().st_mode & 0o777 == 0o700
        assert private.samefile(source) is not cross_device
        assert db.execute("SELECT * FROM data").fetchall() == [(7,)]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM data")
        assert set(private.parent.iterdir()) == {private}
    assert not private.parent.exists()


@pytest.mark.parametrize(
    ("backfilled", "refused"), [(4, True), (0, False), (10, False)], ids=["partial", "none", "all"]
)
def test_partial_wal_checkpoint_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, backfilled: int, refused: bool
) -> None:
    import sys
    import tempfile
    from contextlib import ExitStack

    from atif_converter.infrastructure.confined_file import confined_fds, immutable_database

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    source = tmp_path / "state.db"
    with closing(sqlite3.connect(source)) as db:
        db.executescript("CREATE TABLE data(x); INSERT INTO data VALUES (7)")
    header = bytearray(48)
    header[12] = 1
    header[16:20] = (10).to_bytes(4, sys.byteorder)
    shm = bytearray(136)
    shm[:48] = header
    shm[48:96] = header
    shm[96:100] = backfilled.to_bytes(4, sys.byteorder)
    (tmp_path / "state.db-wal").write_bytes(bytes(64))
    (tmp_path / "state.db-shm").write_bytes(bytes(shm))
    with ExitStack() as stack:
        directory, fd = confined_fds(source, tmp_path, stack)
        if refused:
            with pytest.raises(sqlite3.DatabaseError, match="partial WAL checkpoint"):
                immutable_database(directory, source.name, fd, stack)
        else:
            db = immutable_database(directory, source.name, fd, stack)
            assert db.execute("SELECT * FROM data").fetchall() == [(7,)]


def test_wal_shared_reader_allows_immutable_snapshot_while_writer_lock_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import sys
    import tempfile
    from contextlib import ExitStack

    from atif_converter.infrastructure.confined_file import confined_fds, immutable_database

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    source = tmp_path / "live.db"
    with closing(sqlite3.connect(source)) as db:
        db.executescript(
            "PRAGMA journal_mode=WAL; CREATE TABLE data(x); INSERT INTO data VALUES (42);"
            "PRAGMA wal_checkpoint(TRUNCATE);"
        )
    holder = subprocess.Popen(  # noqa: S603 - fixed python snippet over tmp_path database
        [
            sys.executable,
            "-c",
            (
                "import sqlite3, sys; "
                "db = sqlite3.connect(sys.argv[1]); "
                "db.execute('SELECT * FROM data').fetchall(); "
                "sys.stdout.write('ready\\n'); sys.stdout.flush(); "
                "sys.stdin.readline()"
            ),
            str(source),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "ready"
        with ExitStack() as stack:
            directory, fd = confined_fds(source, tmp_path, stack)
            db = immutable_database(directory, source.name, fd, stack)
            assert db.execute("SELECT * FROM data").fetchall() == [(42,)]
    finally:
        if holder.stdin is not None:
            holder.stdin.close()
        holder.wait(timeout=5)

    writer = subprocess.Popen(  # noqa: S603 - fixed python snippet over tmp_path database
        [
            sys.executable,
            "-c",
            (
                "import os, sys; "
                "fd = os.open(sys.argv[1], os.O_RDWR); "
                "os.lseek(fd, 0x40000000, os.SEEK_SET)\n"
                "if os.name == 'nt':\n"
                "    import msvcrt\n"
                "    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)\n"
                "else:\n"
                "    import fcntl\n"
                "    fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, 0, os.SEEK_CUR)\n"
                "sys.stdout.write('locked\\n'); sys.stdout.flush(); "
                "sys.stdin.readline()"
            ),
            str(source),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert writer.stdout is not None and writer.stdout.readline().strip() == "locked"
        with ExitStack() as stack:
            directory, fd = confined_fds(source, tmp_path, stack)
            with pytest.raises(sqlite3.DatabaseError, match="locked by a writer"):
                immutable_database(directory, source.name, fd, stack)
    finally:
        if writer.stdin is not None:
            writer.stdin.close()
        writer.wait(timeout=5)
