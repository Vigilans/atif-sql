# SPDX-License-Identifier: Apache-2.0

"""Filesystem discovery: sessions + side-files with their ``st_mtime_ns``.

The one place atif-corpus stats the source corpus. WHERE it looks comes from a
:class:`~atif_corpus.domain.source_layout.SourceLayout` — one per agent, so
this module walks one algorithm instead of carrying a branch per transcript
shape. Discovery follows CONTRACT.md exactly:

* transcripts sit ``layout.transcript_depth`` directory levels under the source
  root: ``<source_root>/<project>/<session>.jsonl`` for Claude Code,
  ``<source_root>/<YYYY>/<MM>/<DD>/rollout-<ts>-<uuid>.jsonl`` for Codex;
* the session id comes from the FILENAME via ``layout.session_id`` — the whole
  stem for Claude Code, the trailing uuid for a Codex rollout — and must pass
  :func:`~atif_corpus.domain.session_id.session_id_rejection` before it is
  used for anything: it becomes a directory name in the corpus and, from
  there, part of the paths atif-duck opens. A name that fails is REJECTED:
  skipped this pass, logged with the reason, and reported in
  :attr:`SourceScan.rejected_session_ids` so the skip is visible;
* side-files are found by ``rglob`` over the session dir (the directory
  named after the session stem) filtered to ``*.jsonl`` and ``*.meta.json``
  — the rglob deliberately does NOT hardcode ``subagents/`` vs
  ``subagents/workflows/wf_*/`` so any deeper future nesting is still
  watermarked. The ``agent-*.meta.json`` sidecars are watched because the
  converter reads them (subagent type and description), so a sidecar that
  changes on its own has to make the session stale; the other files under the
  side dir (``tool-results/`` spills) are archived but not watched. Only layouts that HAVE side-files are walked for them: a Codex
  sub-agent writes its own rollout under its own session id, so a rollout is
  always alone and looking for siblings would be a stat per session for a
  directory that cannot exist.

A Codex session is every rollout that records it. A thread's continuation
segments (``rollout-<ts>-<thread>_<segment>.jsonl``) sit in the date
directories of the days they were written, and a spawned sub-agent thread
writes rollouts of its own whose ``session_meta`` names the root thread in
``session_id``. The scanner reads each rollout's first record to file it under
its root session; the session's main transcript is the root thread's first
rollout, and every rollout of the group is in its watermark. A rollout is
plain JSONL or zstd-compressed ``.jsonl.zst``; when both forms of one rollout
are present, the plain file is the one read.

A scan reports two kinds of absence and they must never be conflated. A
session whose main transcript is genuinely GONE is marked source-removed:
its corpus dir is kept and its meta says the source is gone. A session whose
``stat`` merely FAILED (EIO, ESTALE, an NFS or permission blip) is only
unreadable this pass and its source may well still be there — marking it
would record a live session as deleted over a transient error. :class:`SourceScan` keeps the two in
separate fields so a caller cannot accidentally treat one as the other.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import stat
import struct
import sys
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import IO, TYPE_CHECKING, Any, TypedDict

import zstandard
from loguru import logger

from atif_corpus.domain.agents import AgentSource
from atif_corpus.domain.session_id import session_id_rejection
from atif_corpus.domain.sessions import SessionSource
from atif_corpus.domain.source_layout import (
    CLAUDE_CODE_LAYOUT,
    RolloutName,
    SourceLayout,
    parse_rollout_name,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from io import BufferedReader

#: The side-dir files whose mtimes are part of a session's watermark: the
#: side-file transcripts, and the ``agent-*.meta.json`` sidecars the converter
#: reads beside them.
WATCHED_SIDE_FILE_GLOBS: tuple[str, ...] = ("*.jsonl", "*.meta.json")

#: Shared empty default; a frozen dataclass must not hand out a mutable dict.
_NO_UNREADABLE: Mapping[str, str] = MappingProxyType[str, str]({})


class RolloutHeader(TypedDict):
    """The two grouping keys from a rollout's first record at this file fingerprint."""

    fingerprint: list[int]
    thread_id: str | None
    session_id: str | None


type RolloutCache = dict[str, RolloutHeader]


@dataclass(frozen=True, slots=True)
class SourceScan:
    """One scan of the source root: sessions found, plus sessions it could not read."""

    #: Sessions discovered this pass, sorted by session id.
    sessions: tuple[SessionSource, ...] = ()
    #: ``{session_id: main_jsonl}`` for sessions whose sources raised a
    #: non-``FileNotFoundError`` ``OSError``. Absent from ``sessions`` (nothing
    #: converts without an mtime), so callers MUST exclude them from source-removal
    #: removal and retain their watermark entries — the main path is carried
    #: because retention scopes entries by it. Wrapped read-only so the frozen
    #: dataclass is actually frozen rather than frozen-except-this-field.
    unreadable: Mapping[str, str] = field(default_factory=lambda: _NO_UNREADABLE)
    #: Directories whose CONTENTS could not be listed at all (a project dir at
    #: mode 000). Their sessions cannot appear in ``unreadable`` — that map is
    #: keyed by discovered session, and nothing was discovered — so the
    #: directory is reported instead and the caller resolves it to session ids
    #: through the watermark.
    unlistable_dirs: tuple[str, ...] = ()
    #: Transcript names whose derived session id failed the boundary check
    #: (:mod:`atif_corpus.domain.session_id`), sorted. Nothing from them is
    #: materialized, they are never marked source-removed, and they are reported so an
    #: operator can see why a transcript is missing from the corpus.
    rejected_session_ids: tuple[str, ...] = ()

    @property
    def unreadable_session_ids(self) -> frozenset[str]:
        """Ids of the sessions this scan could not read."""
        return frozenset(self.unreadable)

    def with_unreadable(self, extra: Mapping[str, str]) -> SourceScan:
        """A copy of this scan carrying more unreadable ``{session_id: main_jsonl}``.

        Lets a caller that resolved :attr:`unlistable_dirs` to session ids
        fold them in, so source-removal marking, watermark retention and the pass
        report all read one unreadable set instead of three.
        """
        if not extra:
            return self
        return SourceScan(
            sessions=self.sessions,
            unreadable=MappingProxyType({**self.unreadable, **extra}),
            unlistable_dirs=self.unlistable_dirs,
            rejected_session_ids=self.rejected_session_ids,
        )


def _mtime_ns(path: Path) -> int | None:
    """``st_mtime_ns`` for ``path``; ``None`` when it vanished mid-scan.

    Every other ``OSError`` propagates so the caller can tell "deleted" from
    "could not read".
    """
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        # A transcript deleted between glob and stat is a normal race on a
        # live corpus, not an error: it simply isn't part of this scan.
        logger.debug("scan: {} vanished mid-scan; skipping", path)
        return None


def _session_mtimes(
    main_jsonl: Path, layout: SourceLayout, *, confined: bool
) -> dict[str, int] | None:
    """``{path: mtime_ns}`` for one session, or ``None`` when its main file vanished.

    Side-files are the transcripts and ``*.meta.json`` sidecars under the
    session dir (:data:`WATCHED_SIDE_FILE_GLOBS`). A vanished SIDE-file is
    simply omitted: the session is still part of the scan, and the missing entry is exactly the staleness signal that makes it
    re-materialize. Raises ``OSError`` when any source could not be stat'd.
    """
    if confined and not main_jsonl.is_file(follow_symlinks=False):
        return None
    main_mtime = _mtime_ns(main_jsonl)
    if main_mtime is None:
        return None
    mtimes = {str(main_jsonl): main_mtime}

    if not layout.has_side_files:
        return mtimes
    side_dir = main_jsonl.parent / main_jsonl.stem
    if confined and side_dir.is_symlink():
        msg = f"symlinked session directory {side_dir}"
        raise PermissionError(msg)
    if side_dir.is_dir():
        watched = {path for pattern in WATCHED_SIDE_FILE_GLOBS for path in side_dir.rglob(pattern)}
        for side_file in sorted(watched):
            if confined and not side_file.is_file(follow_symlinks=False):
                # The converter discovers these files again. Omitting only the
                # symlink here would let conversion read its target.
                msg = f"non-regular session side file {side_file}"
                raise PermissionError(msg)
            side_mtime = _mtime_ns(side_file)
            if side_mtime is not None:
                mtimes[str(side_file)] = side_mtime
    return mtimes


def _list_dir(directory: Path) -> list[Path] | None:
    """Sorted entries of ``directory``; ``[]`` if it vanished, ``None`` if unlistable.

    ``Path.glob`` swallows a ``PermissionError`` on a directory it cannot
    open and simply yields nothing, which is indistinguishable from an empty
    directory — and "empty" makes every session under it look deleted. Listing each
    level explicitly is what keeps the two apart.
    """
    try:
        return sorted(directory.iterdir())
    except FileNotFoundError:
        logger.debug("scan: directory {} vanished mid-scan; skipping", directory)
        return []
    except OSError as error:
        logger.warning(
            "scan: cannot list directory {} ({}); its sessions are unreadable "
            "this pass and are NOT treated as deleted",
            directory,
            error,
        )
        return None


def _transcript_dirs(
    source_root: Path, layout: SourceLayout, *, confined: bool
) -> tuple[list[Path], list[str]]:
    """The directories that hold transcripts, plus every dir that would not list.

    Descends exactly ``layout.transcript_depth`` levels, listing each one, so an
    unopenable directory at ANY level is reported as unlistable instead of
    reading as empty. Claude Code stops at the project dirs; Codex walks
    year -> month -> day.
    """
    level = [source_root]
    unlistable: list[str] = []
    for depth in range(layout.transcript_depth):
        next_level: list[Path] = []
        for directory in level:
            entries = _list_dir(directory)
            if entries is None:
                unlistable.append(str(directory))
                continue
            next_level.extend(
                entry
                for entry in entries
                if layout.accepts_directory(entry.name, depth)
                and entry.is_dir(follow_symlinks=not confined)
            )
        level = sorted(next_level)
    if layout.agent is AgentSource.PI and str(source_root) not in unlistable:
        level.append(source_root)
    return level, unlistable


def _transcripts(transcript_dir: Path, layout: SourceLayout) -> list[Path] | None:
    """List one dir's transcript files for this agent, or ``None`` if unlistable."""
    entries = _list_dir(transcript_dir)
    if entries is None:
        return None
    return [entry for entry in entries if layout.is_transcript(entry.name)]


def scan_sources(
    source_root: Path,
    layout: SourceLayout = CLAUDE_CODE_LAYOUT,
    *,
    rollout_cache: RolloutCache | None = None,
) -> SourceScan:
    """Discover every session under ``source_root``, separating unreadable and rejected ones.

    Sessions come back sorted by session id so the scan itself is
    deterministic input to :func:`atif_corpus.domain.sessions.build_plan`.
    An absent or empty root yields an empty scan — a fresh machine is not an
    error condition.

    Absence is separated from unreadability at EVERY level: a session whose
    ``stat`` failed lands in :attr:`SourceScan.unreadable`, and any directory
    that could not be LISTED — the root, a Claude Code project dir, a Codex
    year/month/day dir — lands in :attr:`SourceScan.unlistable_dirs`. Its
    sessions were never discovered, so only the caller's watermark knows which
    ids they were.

    Pointer index callers pass their root's ``rollout_cache``. The scan avoids
    symlinked transcripts and directories and reuses unchanged Codex headers.
    """
    confined = rollout_cache is not None
    database = source_root / layout.database_name if layout.database_name else None
    file_root = layout.agent is AgentSource.HERMES and source_root.is_file(
        follow_symlinks=not confined
    )
    if file_root:
        database = source_root
    elif not source_root.is_dir(follow_symlinks=not confined):
        if rollout_cache is not None:
            rollout_cache.clear()
        logger.debug("scan: source root {} does not exist", source_root)
        return SourceScan()

    transcript_dirs, unlistable = (
        ([], [])
        if layout.agent is AgentSource.HERMES
        else _transcript_dirs(source_root, layout, confined=confined)
    )
    if layout.agent is AgentSource.CODEX:
        return _scan_codex(source_root, transcript_dirs, unlistable, rollout_cache)

    if layout.agent is AgentSource.COPILOT and unlistable:
        # Until session-state can be listed, any database row might have a richer events file.
        database = None
    sessions: list[SessionSource] = []
    unreadable: dict[str, str] = {}
    rejected: list[str] = []
    for transcript_dir in transcript_dirs:
        transcripts = _transcripts(transcript_dir, layout)
        if transcripts is None:
            unlistable.append(str(transcript_dir))
            if layout.agent is AgentSource.COPILOT:
                unreadable[transcript_dir.name] = str(transcript_dir / "events.jsonl")
            continue
        for main_jsonl in transcripts:
            session_id = layout.session_id(main_jsonl.name, parent=transcript_dir.name)
            if session_id is None:
                logger.debug(
                    "scan: {} is not a {} transcript name; skipping",
                    main_jsonl,
                    layout.agent.value,
                )
                continue
            rejection = session_id_rejection(session_id)
            if rejection is not None:
                # The one outside influence on a corpus path. A name that fails
                # here never becomes a directory, a watermark key, or a SQL
                # parameter; it is reported instead of guessed at.
                logger.warning(
                    "scan: rejecting session name {!r} from {} ({}); nothing from it "
                    "is materialized",
                    session_id,
                    main_jsonl,
                    rejection,
                )
                rejected.append(session_id)
                continue
            try:
                mtimes = _session_mtimes(main_jsonl, layout, confined=confined)
                shared: tuple[str, ...] = ()
                transcript_mtime: int | None = None
                if mtimes is not None and layout.agent is AgentSource.OPENCLAW:
                    metadata = transcript_dir / "sessions.json"
                    if confined and metadata.is_symlink():
                        msg = f"symlinked session index {metadata}"
                        raise PermissionError(msg)
                    if (mtime := _mtime_ns(metadata)) is not None:
                        # The shared index changes with every sibling's chat; only the
                        # transcript's own writes keep this session from being quiet.
                        transcript_mtime = max(mtimes.values())
                        mtimes[str(metadata)] = mtime
                        shared = (str(metadata),)
            except OSError as error:
                logger.warning(
                    "scan: cannot stat sources of session {} ({}); skipping this pass "
                    "and NOT treating it as deleted",
                    session_id,
                    error,
                )
                unreadable[session_id] = str(main_jsonl)
                continue
            if mtimes is None:
                continue
            sessions.append(
                SessionSource(
                    session_id=session_id,
                    session_jsonl=str(main_jsonl),
                    source_mtimes=mtimes,
                    shared_files=shared,
                    session_timestamp_ns=transcript_mtime,
                )
            )
    if database is not None:
        covered = {s.session_id for s in sessions} | unreadable.keys()
        try:
            rows, db_mtimes = _database_inventory(database, layout.agent, confined=confined)
        except FileNotFoundError:
            pass
        except (sqlite3.Error, OSError) as error:
            logger.warning("scan: cannot read session inventory {} ({})", database, error)
            unlistable.append(str(database))
        else:
            for row_id, (timestamp, revision) in rows.items():
                if not isinstance(row_id, str) or session_id_rejection(row_id):
                    rejected.append(str(row_id))
                elif row_id not in covered:
                    sessions.append(
                        SessionSource(
                            row_id,
                            str(database / row_id),
                            db_mtimes,
                            tuple(db_mtimes),
                            timestamp,
                            revision,
                        )
                    )
    sessions.sort(key=lambda s: s.session_id)
    logger.debug(
        "scan: {} sessions ({} unreadable, {} unlistable dirs, {} rejected names) under {} as {}",
        len(sessions),
        len(unreadable),
        len(unlistable),
        len(rejected),
        source_root,
        layout.agent.value,
    )
    return SourceScan(
        sessions=tuple(sessions),
        unreadable=MappingProxyType(dict(unreadable)),
        unlistable_dirs=tuple(unlistable),
        rejected_session_ids=tuple(sorted(rejected)),
    )


#: How much of a rollout's first line is read for its ``session_meta``. The
#: record carries the model instructions and tool list, so it runs to tens of
#: kilobytes; a first line longer than this is treated as carrying no ids.
_SESSION_META_MAX_BYTES = 4 * 1024 * 1024


def _first_line(stream: IO[bytes] | zstandard.ZstdDecompressionReader) -> bytes:
    """Bytes up to the first newline of a binary stream, at most :data:`_SESSION_META_MAX_BYTES`."""
    chunks: list[bytes] = []
    total = 0
    while total < _SESSION_META_MAX_BYTES:
        chunk = stream.read(64 * 1024)
        if not chunk:
            break
        newline = chunk.find(b"\n")
        if newline >= 0:
            chunks.append(chunk[:newline])
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def _confined_file(path: Path, files: ExitStack) -> tuple[int, BufferedReader]:
    """Pin each directory before opening its child, including the final regular file."""
    absolute = path.absolute()
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    directory = os.open(absolute.anchor, flags | os.O_DIRECTORY)
    files.callback(os.close, directory)
    for part in absolute.parts[1:-1]:
        directory = os.open(part, flags | os.O_DIRECTORY, dir_fd=directory)
        files.callback(os.close, directory)
    fd = os.open(absolute.name, flags, dir_fd=directory)
    raw = files.enter_context(open(fd, "rb"))  # noqa: PTH123, SIM115 - ExitStack owns the pinned fd
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        msg = f"non-regular source {path}"
        raise PermissionError(msg)
    return directory, raw


_FLOCK = "hhqqii"  # struct flock on 64-bit Linux
_SQLITE_HEADER = 100
_WAL_HEADER = 32
_SHM_HEADER = 136


def _range_locked(fd: int, start: int, length: int, *, lock_type: int = fcntl.F_WRLCK) -> bool:
    """Whether another process holds a conflicting POSIX lock over the byte range."""
    probe = struct.pack(_FLOCK, lock_type, os.SEEK_SET, start, length, 0, 0)
    return struct.unpack(_FLOCK, fcntl.fcntl(fd, fcntl.F_GETLK, probe))[0] != fcntl.F_UNLCK


def _require_whole_main_file(directory: int, name: str) -> None:
    """Refuse a main file that a WAL checkpoint may be rewriting page by page."""
    try:
        wal = os.stat(f"{name}-wal", dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(wal.st_mode):
        msg = "non-regular SQLite WAL file"
        raise sqlite3.DatabaseError(msg)
    if wal.st_size <= _WAL_HEADER:
        return
    recovery = "SQLite WAL recovery required before immutable read"
    try:
        shm = os.open(f"{name}-shm", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
    except OSError:
        raise sqlite3.DatabaseError(recovery) from None
    try:
        info = os.fstat(shm)
        if not stat.S_ISREG(info.st_mode) or info.st_size < _SHM_HEADER:
            raise sqlite3.DatabaseError(recovery)
        if _range_locked(shm, 121, 2):  # WAL_CKPT_LOCK, WAL_RECOVER_LOCK
            msg = "SQLite checkpoint in progress"
            raise sqlite3.DatabaseError(msg)
        header = os.pread(shm, _SHM_HEADER, 0)
    finally:
        os.close(shm)
    if header[:48] != header[48:96] or header[12] != 1:
        raise sqlite3.DatabaseError(recovery)
    max_frame = int.from_bytes(header[16:20], sys.byteorder)
    backfilled = int.from_bytes(header[96:100], sys.byteorder)
    if 0 < backfilled < max_frame:
        msg = "SQLite main file holds a partial WAL checkpoint"
        raise sqlite3.DatabaseError(msg)


def _immutable_database(directory: int, name: str, fd: int, stack: ExitStack) -> sqlite3.Connection:
    """Expose the pinned main database to SQLite in a private directory without its journals."""
    copied = False

    def state() -> tuple[int, int, int, int, bytes]:
        info = os.fstat(fd)
        # Any link or unlink of this inode, ours or a concurrent reader's, bumps its ctime.
        ctime = info.st_ctime_ns if copied else 0
        return (info.st_ino, info.st_size, info.st_mtime_ns, ctime, os.pread(fd, _SQLITE_HEADER, 0))

    if _range_locked(fd, 0x40000000, 512, lock_type=fcntl.F_RDLCK):
        msg = "SQLite database is locked by a writer"
        raise sqlite3.DatabaseError(msg)
    _require_whole_main_file(directory, name)
    before = state()

    def verify_unchanged() -> None:
        _require_whole_main_file(directory, name)
        if state() != baseline:
            msg = "SQLite main file changed while reading"
            raise sqlite3.DatabaseError(msg)

    private = Path(stack.enter_context(TemporaryDirectory(prefix="atif-sqlite-")))
    dest = private / "main.db"
    private_fd = os.open(private, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    stack.callback(os.close, private_fd)
    try:
        os.link(name, dest.name, src_dir_fd=directory, dst_dir_fd=private_fd, follow_symlinks=False)
    except OSError:
        offset = 0
        with dest.open("xb") as copy:
            while offset < before[1]:
                chunk = os.pread(fd, min(1024 * 1024, before[1] - offset), offset)
                if not chunk:
                    msg = "SQLite main file truncated while copying"
                    raise sqlite3.DatabaseError(msg) from None
                copy.write(chunk)
                offset += len(chunk)
        copied = True
        baseline = state()
        if baseline[:3] != before[:3] or baseline[4] != before[4]:
            msg = "SQLite main file changed while copying"
            raise sqlite3.DatabaseError(msg) from None
        verify_unchanged()
    else:
        baseline = state()
        if baseline != before or not os.path.samestat(
            os.fstat(fd), dest.stat(follow_symlinks=False)
        ):
            msg = "SQLite source changed before linking"
            raise sqlite3.DatabaseError(msg)
        # SQLite skips locks for immutable databases. Discard results if a writer changed this inode.
        stack.callback(verify_unchanged)
    return stack.enter_context(
        closing(sqlite3.connect(dest.as_uri() + "?mode=ro&immutable=1", uri=True))
    )


def _timestamp_ns(value: object) -> int | None:
    """Native Unix seconds (Hermes) or an ISO timestamp (Copilot)."""
    try:
        if isinstance(value, str):
            instant = datetime.fromisoformat(value)
            value = (instant if instant.tzinfo else instant.replace(tzinfo=UTC)).timestamp()
        if isinstance(value, int | float):
            return int(value * 1_000_000_000)
    except (OverflowError, ValueError):
        pass
    return None


def _inventory_columns(db: sqlite3.Connection, table: str) -> dict[str, int]:
    if not db.execute(
        "SELECT 1 FROM pragma_table_list(?) WHERE schema='main' AND type='table'", (table,)
    ).fetchone():
        return {}
    return dict(db.execute("SELECT name, pk FROM pragma_table_info(?)", (table,)))


def _database_inventory(
    path: Path, agent: AgentSource, *, confined: bool
) -> tuple[dict[object, tuple[int | None, int]], dict[str, int]]:
    with ExitStack() as files:
        if confined:
            directory, raw = _confined_file(path, files)
            mtimes = {str(path): os.fstat(raw.fileno()).st_mtime_ns}
            db = _immutable_database(directory, path.name, raw.fileno(), files)
        else:
            mtimes = {str(path): path.stat().st_mtime_ns}
            wal = path.with_name(path.name + "-wal")
            if (mtime := _mtime_ns(wal)) is not None:
                mtimes[str(wal)] = mtime
            uri = f"{path.absolute().as_uri()}?mode=ro"
            db = files.enter_context(closing(sqlite3.connect(uri, uri=True)))
        db.setconfig(sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA, False)  # noqa: FBT003 - positional-only API
        db.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_VIEW, False)  # noqa: FBT003 - positional-only API
        db.execute("BEGIN")
        columns = _inventory_columns(db, "sessions")
        if not columns:
            msg = "expected a sessions table"
            raise sqlite3.DatabaseError(msg)
        key = "id" if "id" in columns else "session_id"
        times = [
            col for col in ("updated_at", "created_at", "ended_at", "started_at") if col in columns
        ]
        metadata = [col for col in ("cwd", "branch", "title", "name", "platform") if col in columns]
        projection = ", ".join((key, *times, *metadata))
        sql = f"SELECT {projection} FROM main.sessions"  # noqa: S608  # nosec B608 - fixed column names
        activity: dict[object, int | None] = {}
        revisions: dict[object, hashlib.blake2b] = {}
        for row in db.execute(sql):
            activity[row[0]] = max(
                (
                    ns
                    for value in row[1 : 1 + len(times)]
                    if (ns := _timestamp_ns(value)) is not None
                ),
                default=None,
            )
            revisions[row[0]] = hashlib.blake2b(repr(row).encode(), digest_size=8)
        table = "turns" if agent is AgentSource.COPILOT else "messages"
        children = _inventory_columns(db, table)
        fk = next((col for col in ("session_id", "session") if col in children), None)
        if fk:
            timestamp = next(
                (col for col in ("timestamp", "created_at") if col in children), "NULL"
            )
            row_key = "id" if children.get("id") == 1 and sum(children.values()) == 1 else "rowid"
            fields = [
                col
                for col in (
                    "id",
                    "role",
                    "position",
                    "turn_index",
                    "active",
                    "compacted",
                    "tool_call_id",
                )
                if col in children and col != row_key
            ]
            payloads = (
                "content",
                "text",
                "reasoning_content",
                "reasoning",
                "tool_calls",
                "user_message",
                "assistant_response",
            )

            def cell_digest(cell: bytes | None) -> bytes | None:
                return None if cell is None else hashlib.blake2b(cell, digest_size=16).digest()

            db.create_function("_atif_digest", 1, cell_digest, deterministic=True)
            visible = "1"
            if table == "messages" and {"active", "compacted"} <= children.keys():
                visible = "NOT (COALESCE(active, 1) = 0 AND COALESCE(compacted, 0) = 0)"
            digests = [
                f"CASE WHEN {visible} THEN _atif_digest(CAST({col} AS BLOB)) END"
                for col in payloads
                if col in children
            ]
            projection = ", ".join((fk, timestamp, visible, row_key, *fields, *digests))
            sql = f"SELECT {projection} FROM main.{table} ORDER BY {row_key}"  # noqa: S608  # nosec B608 - fixed table and column names
            for row in db.execute(sql):
                sid, value = row[:2]
                if sid in revisions:
                    revisions[sid].update(repr(row if row[2] else row[:4]).encode())
                    ns = _timestamp_ns(value)
                    previous = activity[sid]
                    if ns is not None and (previous is None or ns > previous):
                        activity[sid] = ns
        return {
            sid: (activity[sid], int.from_bytes(digest.digest()))
            for sid, digest in revisions.items()
        }, mtimes


def _first_record(path: Path, *, confined: bool) -> dict[str, Any] | None:
    """The rollout's first JSON record, or ``None`` when it does not parse as one.

    Raises ``OSError`` when the file cannot be read, so the caller can tell an
    unreadable rollout from one that records no ids.
    """
    with ExitStack() as files:
        raw = _confined_file(path, files)[1] if confined else files.enter_context(path.open("rb"))
        try:
            if path.name.endswith(".zst"):
                line = _first_line(zstandard.ZstdDecompressor().stream_reader(raw))
            else:
                line = _first_line(raw)
        except zstandard.ZstdError:
            return None
    try:
        record = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return record if isinstance(record, dict) else None


def _recorded_ids(record: dict[str, Any] | None) -> tuple[str | None, str | None]:
    """``(thread id, root session id)`` from a ``session_meta`` record, each ``None`` if absent."""
    if record is None or record.get("type") != "session_meta":
        return None, None
    payload = record.get("payload")
    if not isinstance(payload, dict):
        return None, None
    thread_id = payload.get("id")
    session_id = payload.get("session_id")
    return (
        thread_id if isinstance(thread_id, str) and thread_id else None,
        session_id if isinstance(session_id, str) and session_id else None,
    )


@dataclass(frozen=True, slots=True)
class _Rollout:
    path: Path
    name: RolloutName
    #: The session the rollout's ``session_meta`` files it under (its own
    #: thread when it records none).
    parent_session: str


def _codex_rollouts(
    transcript_dirs: list[Path], unlistable: list[str], cache: RolloutCache | None
) -> tuple[list[_Rollout], dict[str, str]]:
    """Every rollout under the day dirs, one per rollout id, plus the unreadable ones."""
    refreshed: RolloutCache = {}
    by_rollout: dict[str, _Rollout] = {}
    unreadable: dict[str, str] = {}
    for transcript_dir in transcript_dirs:
        entries = _list_dir(transcript_dir)
        if entries is None:
            unlistable.append(str(transcript_dir))
            continue
        for path in entries:
            name = parse_rollout_name(path.name)
            if name is None:
                logger.debug("scan: {} is not a codex transcript name; skipping", path)
                continue
            previous = by_rollout.get(name.rollout_id)
            if previous is not None and not previous.name.compressed:
                continue  # the plain form of a rollout wins over its compressed copy
            try:
                if cache is None:
                    thread_id, session_id = _recorded_ids(_first_record(path, confined=False))
                else:
                    info = path.stat(follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    key = str(path)
                    fingerprint = [
                        info.st_dev,
                        info.st_ino,
                        info.st_size,
                        info.st_mtime_ns,
                        info.st_ctime_ns,
                    ]
                    header = cache.get(key)
                    if header is None or header["fingerprint"] != fingerprint:
                        thread_id, session_id = _recorded_ids(_first_record(path, confined=True))
                        header = RolloutHeader(
                            fingerprint=fingerprint, thread_id=thread_id, session_id=session_id
                        )
                    refreshed[key] = header
                    thread_id, session_id = header["thread_id"], header["session_id"]
            except OSError as error:
                logger.warning(
                    "scan: cannot read {} ({}); its session is unreadable this pass "
                    "and NOT treated as deleted",
                    path,
                    error,
                )
                unreadable.setdefault(name.thread_id, str(path))
                continue
            if thread_id is not None and thread_id != name.thread_id:
                logger.warning(
                    "scan: {} records thread {} but its name says {}; skipping",
                    path,
                    thread_id,
                    name.thread_id,
                )
                continue
            by_rollout[name.rollout_id] = _Rollout(
                path=path, name=name, parent_session=session_id or name.thread_id
            )
    if cache is not None:
        cache.clear()
        cache.update(refreshed)
    return sorted(by_rollout.values(), key=lambda r: str(r.path)), unreadable


def _root_session(thread_id: str, parents: dict[str, str]) -> str:
    """Follow recorded sessions up to the thread that records itself as its own.

    A thread whose recorded session is not among the rollouts ends the walk
    there: the group is named after the absent root and holds no rollout of it.
    """
    seen: set[str] = set()
    current = thread_id
    while current in parents and parents[current] != current and current not in seen:
        seen.add(current)
        current = parents[current]
    return current


def _scan_codex(
    source_root: Path,
    transcript_dirs: list[Path],
    unlistable: list[str],
    cache: RolloutCache | None,
) -> SourceScan:
    """The Codex scan: rollouts grouped under the root session that records them."""
    rollouts, unreadable = _codex_rollouts(transcript_dirs, unlistable, cache)
    parents = {r.name.thread_id: r.parent_session for r in rollouts}
    groups: dict[str, list[_Rollout]] = {}
    for rollout in rollouts:
        groups.setdefault(_root_session(rollout.name.thread_id, parents), []).append(rollout)

    sessions: list[SessionSource] = []
    rejected: list[str] = []
    for session_id, members in sorted(groups.items()):
        own = [r for r in members if r.name.thread_id == session_id]
        if not own:
            logger.debug(
                "scan: rollouts of session {} without its own thread's rollout; skipping",
                session_id,
            )
            continue
        rejection = session_id_rejection(session_id)
        if rejection is not None:
            logger.warning(
                "scan: rejecting session name {!r} ({}); nothing from it is materialized",
                session_id,
                rejection,
            )
            rejected.append(session_id)
            continue
        first = [r for r in own if r.name.rollout_id == session_id]
        main = (first or sorted(own, key=lambda r: r.path.name))[0].path
        if session_id in unreadable:
            unreadable[session_id] = str(main)
            continue
        mtimes: dict[str, int] = {}
        try:
            for rollout in members:
                mtime = _mtime_ns(rollout.path)
                if mtime is not None:
                    mtimes[str(rollout.path)] = mtime
        except OSError as error:
            logger.warning(
                "scan: cannot stat sources of session {} ({}); skipping this pass "
                "and NOT treating it as deleted",
                session_id,
                error,
            )
            unreadable[session_id] = str(main)
            continue
        if str(main) not in mtimes:
            continue
        sessions.append(
            SessionSource(session_id=session_id, session_jsonl=str(main), source_mtimes=mtimes)
        )
    logger.debug(
        "scan: {} sessions ({} unreadable, {} unlistable dirs, {} rejected names) under {} as codex",
        len(sessions),
        len(unreadable),
        len(unlistable),
        len(rejected),
        source_root,
    )
    return SourceScan(
        sessions=tuple(sessions),
        unreadable=MappingProxyType(dict(unreadable)),
        unlistable_dirs=tuple(unlistable),
        rejected_session_ids=tuple(sorted(rejected)),
    )


def scan_source_root(
    source_root: Path,
    layout: SourceLayout = CLAUDE_CODE_LAYOUT,
) -> tuple[SessionSource, ...]:
    """The sessions found under ``source_root`` — :func:`scan_sources` without diagnostics.

    For read-only callers that plan but never mark: only source-removal
    marking needs ``unreadable_session_ids``, and a caller that marks must
    reach for :func:`scan_sources` and handle it. Dropping the
    diagnostics loses no operator signal here — :func:`scan_sources` logs each
    unreadable session and unlistable directory at WARNING, and the CLI's sink
    is WARNING-and-up on stderr, so an unreadable source still announces
    itself alongside the status output.
    """
    return scan_sources(source_root, layout).sessions
