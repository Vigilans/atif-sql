# SPDX-License-Identifier: Apache-2.0

"""Native source roots, inventory and independent session checkpoints."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING, Any

import pytest

from atif_corpus.application.materialize import Provenance, materialize
from atif_corpus.domain.agents import AgentSource
from atif_corpus.domain.slug import corpus_slug
from atif_corpus.domain.source_layout import layout_for
from atif_corpus.infrastructure.fake_converter import FakeConverter
from atif_corpus.infrastructure.scanner import scan_sources
from atif_corpus.infrastructure.settings import CorpusSettings

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from atif_corpus.application.materialize import MaterializationReport


@pytest.mark.parametrize(
    ("agent", "variable", "subdir"),
    [
        (AgentSource.COPILOT, "COPILOT_HOME", ""),
        (AgentSource.HERMES, "HERMES_HOME", ""),
        (AgentSource.OPENCLAW, "OPENCLAW_STATE_DIR", "agents"),
        (AgentSource.PI, "PI_CODING_AGENT_SESSION_DIR", ""),
    ],
)
def test_native_source_root(
    agent: AgentSource, variable: str, subdir: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(variable, str(tmp_path))
    monkeypatch.delenv("ATIF_SQL_SOURCE_ROOT", raising=False)
    monkeypatch.delenv("ATIF_SQL_CORPUS_ROOT", raising=False)
    settings = CorpusSettings(agent=agent)
    assert settings.source_root == tmp_path / subdir
    assert settings.corpus_root.name == corpus_slug(settings.source_root)


def test_openclaw_home_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ATIF_SQL_SOURCE_ROOT", raising=False)
    monkeypatch.delenv("OPENCLAW_STATE_DIR", raising=False)
    monkeypatch.setenv("OPENCLAW_HOME", str(tmp_path))
    assert CorpusSettings(agent=AgentSource.OPENCLAW).source_root == tmp_path / ".openclaw/agents"
    monkeypatch.setenv("OPENCLAW_STATE_DIR", str(tmp_path / "state"))
    assert CorpusSettings(agent=AgentSource.OPENCLAW).source_root == tmp_path / "state/agents"


def test_pi_agent_directory_selects_its_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ATIF_SQL_SOURCE_ROOT", raising=False)
    monkeypatch.delenv("PI_CODING_AGENT_SESSION_DIR", raising=False)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))
    assert CorpusSettings(agent=AgentSource.PI).source_root == tmp_path / "sessions"


def _inventory(path: Path) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE sessions(id TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO sessions VALUES (?)", [("first",), ("second",)])


@pytest.mark.parametrize("file_root", [True, False])
def test_shared_store_checkpoints_a_success_independently(
    tmp_path: Path, *, file_root: bool
) -> None:
    store = tmp_path / "state.db"
    _inventory(store)
    root = store if file_root else tmp_path
    layout = layout_for(AgentSource.HERMES)
    converter = FakeConverter()

    def run(only: list[str] | None = None) -> int:
        report = materialize(
            source_root=root,
            corpus_root=tmp_path / "corpus",
            converter=converter,
            source_layout=layout,
            provenance=Provenance("2026-01-01T00:00:00Z", "test", "test"),
            quiesce_seconds=0,
            session_ids=only,
        )
        assert report.failures == ()
        return report.materialized_count

    assert run() == 2
    assert run() == 0
    info = store.stat()
    os.utime(store, ns=(info.st_atime_ns, info.st_mtime_ns - 1))
    assert run(["first"]) == 1
    assert run() == 1
    assert converter.converted[-1] == store / "second"
    assert run() == 0
    assert not (tmp_path / "corpus/sessions/second/source").exists()


def test_equal_length_edit_advances_session_checkpoint(tmp_path: Path) -> None:
    store = tmp_path / "state.db"
    _inventory(store)
    with closing(sqlite3.connect(store)) as db:
        db.executescript("""
            CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, text TEXT, timestamp REAL);
            INSERT INTO messages VALUES (1, 'first', 'old!', 42), (2, 'second', 'same', 42);
        """)
    layout = layout_for(AgentSource.HERMES)
    converter = FakeConverter()

    def run() -> int:
        report = materialize(
            source_root=store,
            corpus_root=tmp_path / "corpus",
            converter=converter,
            source_layout=layout,
            provenance=Provenance("2026-01-01T00:00:00Z", "test", "test"),
            quiesce_seconds=0,
        )
        assert not report.failures
        return report.materialized_count

    before = scan_sources(store, layout).sessions
    assert run() == 2
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("UPDATE messages SET text = 'new!' WHERE id = 1")
    after = scan_sources(store, layout).sessions
    assert before[0].newest_mtime_ns == after[0].newest_mtime_ns
    assert before[0].session_stamp != after[0].session_stamp
    assert before[1].watermark_mtimes == after[1].watermark_mtimes
    assert run() == 1 and converter.converted[-1] == store / "first"
    assert run() == 0


def test_copilot_retains_events_archive_over_empty_store(tmp_path: Path) -> None:
    store = tmp_path / "session-store.db"
    _inventory(store)
    with closing(sqlite3.connect(store)) as db:
        db.execute("CREATE TABLE turns(session_id TEXT, turn_index INTEGER, user_message TEXT)")
    events = tmp_path / "session-state/first/events.jsonl"
    events.parent.mkdir(parents=True)
    events.write_text('{"type":"user.message","data":{"content":"original"}}\n')
    corpus = tmp_path / "corpus"
    converter = FakeConverter(empty_sessions=frozenset({"first", "second"}))

    def run(day: int, *, force: bool = False):
        return materialize(
            source_root=tmp_path,
            corpus_root=corpus,
            converter=converter,
            source_layout=layout_for(AgentSource.COPILOT),
            provenance=Provenance(f"2026-01-{day:02d}T00:00:00Z", "test", "test"),
            quiesce_seconds=0,
            force=force,
        )

    initial = run(1)
    assert initial.materialized_count == 1 and initial.empty_session_ids == ("second",)
    session = corpus / "sessions/first"
    archive = session / "source/events.jsonl.zst"
    trajectory = session / "trajectory.json.zst"
    original = (archive.read_bytes(), trajectory.read_bytes())
    manifest = json.loads((session / "meta.json").read_bytes())["source_archive"]
    events.unlink()
    removed = run(2)
    assert removed.removed_session_ids == ("first",) and not removed.archive_session_ids
    assert removed.retained_count == 1 and removed.materialized_count == 0
    assert not removed.failures and not removed.empty_session_ids
    assert (archive.read_bytes(), trajectory.read_bytes()) == original
    idle = run(3)
    assert idle.up_to_date_count == 2 and idle.retained_count == 1
    assert idle.materialized_count == 0 and not idle.failures
    forced = run(4, force=True)
    assert forced.archive_session_ids == ("first",) and forced.materialized_count == 1
    assert not forced.failures and forced.empty_session_ids == ("second",)
    assert "events.jsonl" in {path.name for path in converter.converted[-3:]}
    assert (archive.read_bytes(), trajectory.read_bytes()) == original
    meta = json.loads((session / "meta.json").read_bytes())
    assert meta["source_files"] == [str(events)] and meta["source_archive"] == manifest
    assert meta["source_present"] is False and meta["source_removed_at"] == "2026-01-02T00:00:00Z"
    assert meta["materialized_at"] == "2026-01-04T00:00:00Z"
    assert set(json.loads((corpus / "empty_sessions.json").read_bytes())) == {"second"}
    # A live turn the store gains later outranks the archived events.
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("INSERT INTO turns VALUES ('first', 1, 'live question')")
    converter = FakeConverter(empty_sessions=frozenset({"second"}))
    live = run(5)
    assert live.materialized_count == 1 and not live.failures and not live.archive_session_ids
    assert store / "first" in converter.converted
    live_meta = json.loads((session / "meta.json").read_bytes())
    assert live_meta["source_present"] is True and live_meta["materialized_at"].startswith(
        "2026-01-05"
    )
    assert live.retained_count == 0


def test_copilot_events_win_over_store_and_unsafe_ids_are_rejected(tmp_path: Path) -> None:
    store = tmp_path / "session-store.db"
    _inventory(store)
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("INSERT INTO sessions VALUES ('../escape')")
    events = tmp_path / "session-state/first/events.jsonl"
    events.parent.mkdir(parents=True)
    events.touch()
    scan = scan_sources(tmp_path, layout_for(AgentSource.COPILOT), rollout_cache={})
    assert [s.session_jsonl for s in scan.sessions] == [str(events), str(store / "second")]
    assert scan.rejected_session_ids == ("../escape",)


def test_unlistable_copilot_session_excludes_sqlite_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pathlib

    _inventory(tmp_path / "session-store.db")
    events = tmp_path / "session-state/first/events.jsonl"
    events.parent.mkdir(parents=True)
    events.touch()
    list_entries = pathlib.Path.iterdir

    def list_readable(path: Path):
        if path == events.parent:
            raise PermissionError
        return list_entries(path)

    monkeypatch.setattr(pathlib.Path, "iterdir", list_readable)
    scan = scan_sources(tmp_path, layout_for(AgentSource.COPILOT))
    assert scan.unreadable == {"first": str(events)}
    assert [source.session_id for source in scan.sessions] == ["second"]


@pytest.mark.parametrize("directory", [".", "session-state"])
def test_unlistable_copilot_parent_defers_sqlite_fallback(
    directory: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atif_corpus.infrastructure import scanner

    _inventory(tmp_path / "session-store.db")
    (tmp_path / "session-state/first").mkdir(parents=True)
    blocked = tmp_path / directory
    list_dir = scanner._list_dir

    def list_readable(path: Path) -> list[Path] | None:
        return None if path == blocked else list_dir(path)

    monkeypatch.setattr(scanner, "_list_dir", list_readable)
    scan = scan_sources(tmp_path, layout_for(AgentSource.COPILOT))
    assert scan.sessions == ()
    assert scan.unlistable_dirs == (str(blocked),)


def test_confined_store_inventory_refuses_symlink(tmp_path: Path) -> None:
    root = tmp_path / "profile"
    root.mkdir()
    db = tmp_path / "outside.db"
    _inventory(db)
    (root / "state.db").symlink_to(db)
    scan = scan_sources(root, layout_for(AgentSource.HERMES), rollout_cache={})
    assert not scan.sessions
    assert scan.unlistable_dirs == (str(root / "state.db"),)


@pytest.mark.parametrize(
    ("agent", "path", "other"),
    [
        (AgentSource.OPENCLAW, "agent/sessions/abc-topic-1.jsonl", "agent/memory/bad.jsonl"),
        (AgentSource.PI, "--project--/timestamp_abc.jsonl", "misc/bad.jsonl"),
        (AgentSource.PI, "timestamp_abc.jsonl", "misc/bad.jsonl"),
    ],
)
def test_jsonl_layout(agent: AgentSource, path: str, other: str, tmp_path: Path) -> None:
    main = tmp_path / path
    stray = tmp_path / other
    for transcript in (main, stray):
        transcript.parent.mkdir(parents=True, exist_ok=True)
        transcript.touch()
    sessions = scan_sources(tmp_path, layout_for(agent)).sessions
    assert [s.session_id for s in sessions] == [main.stem]
    assert sessions[0].source_files == (str(main),)


def test_openclaw_shared_index_does_not_hold_back_quiet_siblings(tmp_path: Path) -> None:
    sessions = tmp_path / "agent/sessions"
    sessions.mkdir(parents=True)
    old = 1_700_000_000
    for name in ("a", "b"):
        (sessions / f"{name}.jsonl").write_text("{}\n")
        os.utime(sessions / f"{name}.jsonl", (old, old))
    index = sessions / "sessions.json"
    index.write_text("[]")
    layout = layout_for(AgentSource.OPENCLAW)
    found = scan_sources(tmp_path, layout).sessions
    assert {s.newest_mtime_ns for s in found} == {old * 1_000_000_000}
    assert all(str(index) in s.source_mtimes for s in found)
    report = materialize(
        source_root=tmp_path,
        corpus_root=tmp_path / "corpus",
        converter=FakeConverter(),
        source_layout=layout,
        provenance=Provenance("2026-01-01T00:00:00Z", "test", "test"),
        quiesce_seconds=300,
    )
    assert report.materialized_count == 2 and report.skipped_live_count == 0


class _Passthrough:
    def apply(self, output: Any, *, session_id: str) -> Any:
        return output


class _Sink:
    def __init__(self, corpus: Path, *, fail: bool = False) -> None:
        self.corpus = corpus
        self.fail = fail
        self.seen: list[dict[str, dict[str, object]]] = []

    def sync_corpus(self, *, corpus_root: Path, agent: str) -> int:
        self.seen.append(json.loads((self.corpus / "empty_sessions.json").read_bytes()))
        if self.fail:
            msg = "lake unavailable"
            raise RuntimeError(msg)
        return 0


def _pi_session(
    tmp_path: Path,
) -> tuple[Path, str, Path, Callable[..., MaterializationReport]]:
    source = tmp_path / "source"
    source.mkdir()
    transcript = source / "timestamp_s.jsonl"
    transcript.write_text("{}\n")
    sid = transcript.stem
    corpus = tmp_path / "corpus"

    def run(converter: FakeConverter, **options: Any) -> MaterializationReport:
        stamp = (tmp_path / "ticks").read_text() if (tmp_path / "ticks").exists() else "0"
        (tmp_path / "ticks").write_text(str(int(stamp) + 1))
        if transcript.exists():
            os.utime(transcript, (1_700_000_000 + int(stamp), 1_700_000_000 + int(stamp)))
        return materialize(
            source_root=source,
            corpus_root=corpus,
            converter=converter,
            source_layout=layout_for(AgentSource.PI),
            provenance=Provenance("2026-01-01T00:00:00Z", "test", "test"),
            quiesce_seconds=0,
            **options,
        )

    return transcript, sid, corpus, run


def test_withdrawal_survives_no_lake_pass_and_source_deletion(tmp_path: Path) -> None:
    transcript, sid, corpus, run = _pi_session(tmp_path)
    assert run(FakeConverter()).materialized_count == 1
    empty = FakeConverter(empty_sessions=frozenset({sid}))
    assert run(empty).empty_session_ids == (sid,)
    assert not (corpus / "sessions" / sid).exists()
    record = json.loads((corpus / "empty_sessions.json").read_bytes())
    assert record[sid]["withdrawn"] is True
    transcript.unlink()
    failing = _Sink(corpus, fail=True)
    assert run(FakeConverter(), session_sink=failing).sink_error
    assert failing.seen[0][sid]["withdrawn"] is True
    assert json.loads((corpus / "empty_sessions.json").read_bytes())[sid]["withdrawn"] is True
    sink = _Sink(corpus)
    assert run(FakeConverter(), session_sink=sink).sink_error is None
    assert sink.seen[0][sid]["withdrawn"] is True
    assert not (corpus / "empty_sessions.json").exists() or sid not in json.loads(
        (corpus / "empty_sessions.json").read_bytes()
    )


def test_filtered_protection_survives_an_empty_withdrawal(tmp_path: Path) -> None:
    _transcript, sid, corpus, run = _pi_session(tmp_path)
    assert run(FakeConverter(), artifact_filter=_Passthrough()).materialized_count == 1
    assert json.loads((corpus / "sessions" / sid / "meta.json").read_bytes())["filtered"] is True
    empty = FakeConverter(empty_sessions=frozenset({sid}))
    assert run(empty, artifact_filter=_Passthrough()).empty_session_ids == (sid,)
    assert not (corpus / "sessions" / sid).exists()
    assert json.loads((corpus / "empty_sessions.json").read_bytes())[sid]["filtered"] is True
    resumed = run(FakeConverter())
    assert [f.session_id for f in resumed.failures] == [sid]
    assert "FilteredSessionError" in resumed.failures[0].error
    assert not (corpus / "sessions" / sid).exists()
    assert json.loads((corpus / "empty_sessions.json").read_bytes())[sid]["filtered"] is True
    assert run(FakeConverter(), artifact_filter=_Passthrough()).materialized_count == 1


def test_failed_conversion_keeps_the_published_session_and_archive(tmp_path: Path) -> None:
    _transcript, sid, corpus, run = _pi_session(tmp_path)
    assert run(FakeConverter()).materialized_count == 1
    session = corpus / "sessions" / sid
    kept = {p: p.read_bytes() for p in session.rglob("*") if p.is_file()}
    report = run(FakeConverter(fail_sessions=frozenset({sid})))
    assert [f.session_id for f in report.failures] == [sid] and not report.empty_session_ids
    assert {p: p.read_bytes() for p in session.rglob("*") if p.is_file()} == kept
