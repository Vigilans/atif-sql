# SPDX-License-Identifier: Apache-2.0

"""Read Codex's local store without writing state or conflating policy with discovery."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from atif_converter.domain.codex_history import parent_thread_id, payload
from atif_converter.infrastructure.raw_records import physical_records
from atif_corpus.domain.source_layout import parse_rollout_name

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


@dataclass(slots=True)
class CodexThread:
    """A thread in state, on disk, or both. Empty files means a missing transcript."""

    thread_id: str
    cwd: str | None = None
    git_branch: str | None = None
    parent_id: str | None = None
    thread_source: str | None = None
    memory_mode: str | None = None
    guardian_review: bool = False
    files: dict[str, Path] = field(default_factory=dict)
    locations: list[tuple[str, str | None]] = field(default_factory=list)
    summary: str | None = None


@dataclass(slots=True)
class CodexStore:
    """Thread ids, direct parent edges, and the physical segments of each thread."""

    threads: dict[str, CodexThread]

    def families(self) -> Iterator[list[CodexThread]]:
        """Yield roots followed by descendants, parents before children."""
        grouped: dict[str, list[tuple[int, str]]] = {}
        for tid in self.threads:
            cur = tid
            path: set[str] = set()
            while (parent := self.threads[cur].parent_id) is not None:
                if cur in path:
                    msg = f"cycle in Codex thread ancestry for {tid}"
                    raise ValueError(msg)
                path.add(cur)
                cur = parent
            grouped.setdefault(cur, []).append((len(path), tid))
        for root in sorted(grouped):
            yield [self.threads[tid] for _, tid in sorted(grouped[root])]


def locations(family: Sequence[CodexThread]) -> Iterator[tuple[str | None, str | None]]:
    """State records the latest cwd. Each segment can retain a different initial one."""
    for thread in family:
        yield thread.cwd, thread.git_branch
    for thread in family:
        yield from thread.locations


def _guardian(source: object) -> bool:
    if isinstance(source, str):
        if source in ("guardian", "guardian_review"):
            return True
        if source.lstrip().startswith("{"):
            try:
                source = json.loads(source)
            except ValueError:
                return False
    if not isinstance(source, dict):
        return False
    agent = source.get("subagent")
    return bool(
        agent == "guardian" or (isinstance(agent, dict) and agent.get("other") == "guardian")
    )


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[0]) for row in db.execute("SELECT name FROM pragma_table_info(?)", [table])}


def _remember_file(thread: CodexThread, recorded: object) -> None:
    if not isinstance(recorded, str) or not recorded:
        return
    for path in (Path(recorded), Path(recorded + ".zst")):
        name = parse_rollout_name(path.name)
        if name and name.thread_id == thread.thread_id and path.is_file():
            current = thread.files.get(name.rollout_id)
            if current is None or current.suffix == ".zst" or not name.compressed:
                thread.files[name.rollout_id] = path
            break


def _state(path: Path, threads: dict[str, CodexThread]) -> None:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        columns = _columns(db, "threads")
        if "id" in columns:
            fields = (
                "id",
                "cwd",
                "rollout_path",
                "source",
                "thread_source",
                "git_branch",
                "memory_mode",
            )
            selected = ", ".join(k for k in fields if k in columns)
            for row in db.execute("SELECT " + selected + " FROM threads"):  # noqa: S608  # nosec B608 - allowlisted column names
                info = dict(row)
                if not isinstance(tid := info["id"], str) or not tid:
                    continue
                thread = threads.setdefault(tid, CodexThread(tid))
                thread.cwd = info.get("cwd")
                thread.git_branch = info.get("git_branch")
                thread.memory_mode = info.get("memory_mode")
                thread.thread_source = info.get("thread_source")
                thread.guardian_review = thread.thread_source == "guardian_review" or _guardian(
                    info.get("source")
                )
                _remember_file(thread, info.get("rollout_path"))
        if {"parent_thread_id", "child_thread_id"} <= _columns(db, "thread_spawn_edges"):
            for parent, child in db.execute(
                "SELECT parent_thread_id, child_thread_id FROM thread_spawn_edges"
            ):
                if child in threads and isinstance(parent, str) and parent:
                    threads[child].parent_id = parent


def _summaries(path: Path, threads: dict[str, CodexThread]) -> None:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if {"thread_id", "rollout_summary"} <= _columns(db, "stage1_outputs"):
            for tid, summary in db.execute(
                "SELECT thread_id, rollout_summary FROM stage1_outputs WHERE rollout_summary IS NOT NULL"
            ):
                if tid in threads and isinstance(summary, str) and summary.strip():
                    threads[tid].summary = summary.strip()


def _header(thread: CodexThread, path: Path) -> None:
    first = next(physical_records(path, end=1), None)
    if not first or first.get("type") != "session_meta":
        return
    meta = payload(first)
    thread.parent_id = thread.parent_id or parent_thread_id(meta)
    thread.guardian_review |= _guardian(meta.get("source"))
    if isinstance(cwd := meta.get("cwd"), str):
        git = meta.get("git")
        branch = git.get("branch") if isinstance(git, dict) else None
        thread.locations.append((cwd, branch))
        if not thread.cwd:
            thread.cwd, thread.git_branch = cwd, branch


def discover(root: Path, *, include_summaries: bool = False) -> CodexStore:
    """Combine recorded paths, active rollouts and flat archives, preferring uncompressed copies.

    The root is CODEX_HOME or an explicit sessions/archived_sessions directory.
    State and optional summaries are consulted only for a home directory.
    """
    threads: dict[str, CodexThread] = {}
    directories = (
        [root]
        if root.name in {"sessions", "archived_sessions"}
        else [root / "sessions", root / "archived_sessions"]
    )
    for base in directories:
        for path in sorted(base.rglob("rollout-*.jsonl*")):
            name = parse_rollout_name(path.name)
            if name is None or not path.is_file():
                continue
            tid = name.thread_id
            thread = threads.setdefault(tid, CodexThread(tid))
            previous = thread.files.get(name.rollout_id)
            if previous is None or (previous.suffix == ".zst" and not name.compressed):
                thread.files[name.rollout_id] = path
    if (state := root / "state_5.sqlite").is_file():
        _state(state, threads)
    for thread in list(threads.values()):
        for path in thread.files.values():
            _header(thread, path)
        if thread.parent_id and thread.parent_id not in threads:
            threads[thread.parent_id] = CodexThread(thread.parent_id, cwd=thread.cwd)
    if include_summaries and (memory := root / "memories_1.sqlite").is_file():
        _summaries(memory, threads)
    return CodexStore(threads)
