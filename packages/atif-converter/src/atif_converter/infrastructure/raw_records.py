# SPDX-License-Identifier: Apache-2.0

"""Read the raw records of a session, main JSONL plus every side-file, in one pass.

The single raw-record reader the converter, the census, the edges emitter and
the enrichment pass share. Discovery mirrors the contract: rglob over the
session's sibling dir filtered to ``*.jsonl`` (``*.meta.json`` excluded by the
suffix filter), which includes workflow-nested
``subagents/workflows/wf_*/agent-*.jsonl``. A Codex session's other rollouts
are named by the caller instead (``extra_files``). A ``.jsonl.zst`` file is
parsed through zstd decompression, and its fingerprint is of the compressed
bytes on disk. File reads only: no harbor, no env, no network.

ONE READ, ONE PARSE. :func:`load_session` opens each discovered file once and
streams its bytes through a digest on the way to the JSON parser, so the
fingerprint it records is the fingerprint of exactly the bytes that were
parsed. The parsed records are handed to the converter AND to the audit
(census, edges, enrichment), so the three artifacts cannot describe different
bytes: they come from one list. Before this pass existed the converter and the
audit each parsed the files and the snapshot hashed them separately, three
hash passes and two parses of a 135 MB session.

SIDECARS. Claude Code writes one ``agent-<id>.meta.json`` beside each subagent
transcript, recording the subagent's type, its description and the
``toolUseId`` of the Task/Agent call that spawned it. They are not JSONL and
carry no records, so they stay out of :attr:`LoadedSession.records_by_file`
(the census and edges count records, and a sidecar is not one). The same pass
reads each one once, fingerprints it, and parses it into
:attr:`LoadedSession.sidecars`, and the snapshot re-check covers them too, so a
sidecar rewritten mid-conversion refuses the session exactly as a transcript
would.

A :class:`SessionSnapshot` names a fixed set of source files and carries the
change evidence for each, an mtime/size/content-digest fingerprint, and
NOTHING else. Claude Code appends to a live session at any moment, so the
snapshot is re-checked with :func:`mutated_files` once the artifacts are
built; an unchanged fingerprint set is the evidence that the session held
still for the whole window, including while it was being read. The digest is
what catches a same-length rewrite inside one mtime tick, so the re-check
hashes the bytes again rather than trusting the stat pair.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, override

import zstandard
from loguru import logger

from atif_converter.domain.errors import SourceMutatedDuringConversion
from atif_converter.domain.source_refs import SourceRecord
from atif_converter.infrastructure.confined_file import confined_fds

if TYPE_CHECKING:
    from collections.abc import Buffer, Callable, Generator, Iterable, Iterator

    from atif_converter.infrastructure.source_archive import SourceArchiveWriter


def session_base(session_jsonl: Path, files: Iterable[Path] = ()) -> Path:
    """The directory every file of a session is named relative to.

    The main transcript's parent, which also holds its side dir; when some
    files lie elsewhere (a Codex thread spanning several date directories),
    the deepest directory holding all of them. The same rule as
    ``atif_corpus.domain.ports.source_base``, which names the archive.
    """
    base = session_jsonl.parent
    for path in files:
        while base not in path.parents and base != base.parent:
            base = base.parent
    return base


def text_stream(binary: io.RawIOBase | io.BufferedIOBase, path: Path) -> io.TextIOWrapper:
    """``binary`` as UTF-8 text, through zstd decompression for a ``.zst`` file."""
    stream: Any = binary
    if path.name.endswith(".zst"):
        stream = zstandard.ZstdDecompressor().stream_reader(stream, read_across_frames=True)
    return io.TextIOWrapper(
        io.BufferedReader(stream, _HASH_CHUNK_BYTES), encoding="utf-8", newline=""
    )


def physical_records(
    path: Path, *, start: int = 1, end: int | None = None
) -> Iterator[dict[str, Any]]:
    """Read an inclusive range of physical JSONL lines, plain or zstd-compressed.

    Unlike the permissive materializer, a range reader cannot skip malformed
    records without renumbering later evidence. A writer's incomplete final
    record is left for the next snapshot. LF alone separates JSON values.
    """
    if start < 1 or (end is not None and end < 0):
        msg = "expected a positive start and a nonnegative end"
        raise ValueError(msg)
    try:
        yield from _physical_records(path, start, end)
    except zstandard.ZstdError as exc:
        msg = f"invalid compressed transcript: {path}"
        raise ValueError(msg) from exc


def _physical_records(path: Path, start: int, end: int | None) -> Iterator[dict[str, Any]]:
    with ExitStack() as files:
        source = files.enter_context(path.open("rb"))
        stream = source
        if path.suffix == ".zst":
            reader = zstandard.ZstdDecompressor().stream_reader(source, read_across_frames=True)
            stream = files.enter_context(io.BufferedReader(reader))
        for line, raw in enumerate(islice(stream, start - 1, end), start):
            try:
                event = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if not raw.endswith(b"\n"):
                    return
                msg = f"invalid record: {path}#L{line}"
                raise ValueError(msg) from exc
            if not isinstance(event, dict):
                msg = f"expected object: {path}#L{line}"
                raise TypeError(msg)
            yield event


def physical_snapshot(path: Path, end_line: int) -> list[dict[str, Any]]:
    """Read the exact inventoried prefix. Refuse truncation and ignore subsequent appends."""
    rows = list(physical_records(path, end=end_line))
    if len(rows) != end_line:
        msg = f"{path} ended before inventoried #L{end_line}"
        raise ValueError(msg)
    return rows


def discover_session_files(session_jsonl: Path) -> list[Path]:
    """The main session JSONL plus every ``*.jsonl`` under its sibling dir.

    Deterministic order: main file first, then sorted side-files.
    """
    files = [session_jsonl]
    side_dir = session_jsonl.parent / session_jsonl.stem
    if side_dir.is_dir():
        files.extend(sorted(side_dir.rglob("*.jsonl")))
    return files


def discover_sidecar_files(session_jsonl: Path) -> list[Path]:
    """Every subagent ``agent-*.meta.json`` under the session's sibling dir, sorted.

    Workflow-nested sidecars (``subagents/workflows/wf_*/agent-*.meta.json``)
    included, as the transcripts they describe are.
    """
    side_dir = session_jsonl.parent / session_jsonl.stem
    if not side_dir.is_dir():
        return []
    return sorted(side_dir.rglob("agent-*.meta.json"))


class FileFingerprint(NamedTuple):
    """Change evidence for one source file: mtime, size, and content digest.

    Each field covers a case the others miss.

    Size catches the append that mtime misses: two appends inside one
    filesystem timestamp tick share an ``st_mtime_ns``, and a session resuming
    mid-conversion is exactly that fast, but an append always changes size.

    mtime catches most in-place edits that leave the length alone.

    The digest catches what neither does: a same-length rewrite landing inside
    one mtime tick. That is not hypothetical here: on the xfs volume this runs
    on, 45 consecutive same-size rewrites were absorbed into a single
    ``st_mtime_ns``, so ``{"uuid": "aaa"}`` becoming ``{"uuid": "bbb"}`` is
    invisible to the stat pair. Different bytes behind an identical stat is
    precisely the state this snapshot exists to refuse, so the bytes are read.
    """

    mtime_ns: int
    size: int
    content_hash: bytes


class _Digest(Protocol):
    """The two methods of a ``hashlib`` object this module uses."""

    def update(self, data: Buffer, /) -> None: ...

    def digest(self) -> bytes: ...


def _new_digest() -> _Digest:
    """A fresh content digest.

    sha256 rather than blake2b: the digest is never persisted or compared
    across hosts, so only its speed matters, and sha256 has hardware
    instructions on current x86 (SHA-NI) and arm64 (SHA2) while blake2b does
    not. Measured on the 76 MB benchmark session: 1.6 GB/s against 0.9 GB/s.
    """
    return hashlib.sha256()


#: Digest chunk size; the transcripts are streamed rather than read whole.
_HASH_CHUNK_BYTES = 1024 * 1024


class _DigestingReader(io.RawIOBase):
    """A raw byte stream that folds every byte it hands out into a digest.

    Sits between the file and the text decoder so the one read that feeds the
    JSON parser also produces the content fingerprint. The digest is complete
    once the reader has been drained, which iterating the wrapping text handle
    to its end guarantees.
    """

    def __init__(self, raw: io.RawIOBase, digest: _Digest) -> None:
        super().__init__()
        self._raw = raw
        self._digest = digest

    @override
    def readable(self) -> bool:
        return True

    @override
    def readinto(self, buffer: Buffer, /) -> int | None:
        count = self._raw.readinto(buffer)
        if count is None:
            return None
        if count:
            self._digest.update(memoryview(buffer)[:count])
        return int(count)

    @override
    def close(self) -> None:
        self._raw.close()
        super().close()


def _content_hash(path: Path, tee: Callable[[bytes], object] | None = None) -> bytes:
    """Digest of ``path``'s bytes; each chunk also goes to ``tee`` when one is given."""
    with path.open("rb") as handle:
        return _stream_hash(handle, tee)


def _stream_hash(
    handle: io.BufferedReader | io.FileIO, tee: Callable[[bytes], object] | None = None
) -> bytes:
    digest = _new_digest()
    for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
        digest.update(chunk)
        if tee is not None:
            tee(chunk)
    return digest.digest()


def _fingerprint(path: Path, tee: Callable[[bytes], object] | None = None) -> FileFingerprint:
    stat = path.stat()
    return FileFingerprint(
        mtime_ns=stat.st_mtime_ns,
        size=stat.st_size,
        content_hash=_content_hash(path, tee),
    )


class JsonlRecords(list[Any]):
    """Parsed records plus the count of non-blank lines that were not JSON."""

    malformed: int = 0


def parse_jsonl_records(lines: Iterable[str], path: Path, *, pointer: bool = False) -> JsonlRecords:
    """Parse JSONL lines the way harbor's reading loop does.

    Blank lines are skipped; a line that is not JSON is logged at debug and
    skipped rather than failing the session. A line that IS JSON but not an
    object is kept as-is, as harbor keeps it (the converter fails on it later,
    in the same place harbor fails); the audit readers filter to objects.

    Iterating a text handle splits on newlines only, where ``str.splitlines``
    would also split on U+2028 / U+2029 / form feed, which are legal unescaped
    inside a JSON string. Callers pass the handle, never ``read().splitlines()``.
    """
    records = JsonlRecords()
    offset = 0
    absolute_path = str(path.absolute()) if pointer else ""
    for line in lines:
        data = line.encode("utf-8") if pointer else b""
        start = offset
        offset += len(data)
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
            if pointer and isinstance(record, dict):
                span = {
                    "path": absolute_path,
                    "kind": "jsonl_zst" if path.suffix == ".zst" else "jsonl",
                    "off": start,
                    "len": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                record = SourceRecord(record, span)
            records.append(record)
        except json.JSONDecodeError as exc:
            records.malformed += 1
            logger.debug("Skipping malformed JSONL line in {}: {}", path, exc)
    return records


def _read_and_fingerprint(
    path: Path, *, pointer: bool = False, confined_root: Path | None = None
) -> tuple[FileFingerprint, list[Any]]:
    """One pass over ``path``: stat, then hash and parse the same bytes.

    The stat is taken BEFORE the read so an append that lands between the two
    still shows as movement when the post-conversion re-check compares stats;
    the digest covers the bytes the parser actually saw.
    """
    digest = _new_digest()
    with (
        native_source_file(path, confined_root) as raw,
        text_stream(_DigestingReader(raw, digest), path) as handle,
    ):
        stat = os.fstat(raw.fileno())
        records = (
            parse_jsonl_records(handle, path, pointer=True)
            if pointer
            else parse_jsonl_records(handle, path)
        )
    fingerprint = FileFingerprint(
        mtime_ns=stat.st_mtime_ns,
        size=stat.st_size,
        content_hash=digest.digest(),
    )
    return fingerprint, records


@contextmanager
def native_source_file(path: Path, root: Path | None) -> Generator[io.FileIO]:
    """Read the regular file pinned beneath the registered root in confined mode."""
    with ExitStack() as stack:
        raw = (
            path.open("rb", buffering=0)
            if root is None
            else io.FileIO(confined_fds(path, root, stack)[1], "rb", closefd=False)
        )
        with raw:
            yield raw


@contextmanager
def native_transcript(
    path: Path, *, pointer: bool, archive: SourceArchiveWriter | None, confined_root: Path | None
) -> Generator[list[Any]]:
    """Read just this transcript, then re-check and optionally archive its bytes."""
    before, records = _read_and_fingerprint(path, pointer=pointer, confined_root=confined_root)
    yield records
    with native_source_file(path, confined_root) as raw:
        stat = os.fstat(raw.fileno())
        if archive is None:
            digest = _stream_hash(raw)
        else:
            with archive.member(path) as sink:
                digest = _stream_hash(raw, sink)
            archive.record(path, size=stat.st_size, sha256=digest)
        after = FileFingerprint(stat.st_mtime_ns, stat.st_size, digest)
    if after != before:
        raise SourceMutatedDuringConversion(path, (path,))


def _parse_sidecar(data: bytes, path: Path) -> Any:
    """A sidecar's JSON, or ``None`` (logged at debug) when it is not valid UTF-8 JSON.

    An unreadable sidecar does not fail the session: it only adds linkage and
    the subagent's type, and the subagent's transcript converts without it.
    """
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.debug("Skipping unreadable sidecar {}: {}", path, exc)
        return None


def read_sidecar(path: Path) -> Any:
    """One sidecar's parsed JSON, as :func:`load_session` parses it, with no fingerprint."""
    return _parse_sidecar(path.read_bytes(), path)


def _read_sidecar(path: Path) -> tuple[FileFingerprint, Any]:
    """One pass over a small JSON sidecar: stat, then hash and parse the same bytes."""
    stat = path.stat()
    data = path.read_bytes()
    digest = _new_digest()
    digest.update(data)
    fingerprint = FileFingerprint(
        mtime_ns=stat.st_mtime_ns,
        size=stat.st_size,
        content_hash=digest.digest(),
    )
    return fingerprint, _parse_sidecar(data, path)


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    """The fixed file list of one session plus each file's change evidence.

    Holds no records. A :class:`LoadedSession` pairs one with the records
    parsed from those same bytes; :func:`read_snapshot_records` re-parses
    exactly the snapshot's file list for a caller that holds only the snapshot.
    """

    session_jsonl: Path

    #: Fingerprint per discovered file, sampled by the read that parsed it (or
    #: by :func:`take_session_snapshot`, which reads for the digest alone).
    fingerprints: dict[Path, FileFingerprint]

    #: Fingerprint per discovered ``agent-*.meta.json`` sidecar. Kept apart
    #: from :attr:`fingerprints` because :attr:`files` is the RECORD-bearing
    #: file list every JSONL reader walks, and a sidecar holds no records.
    sidecar_fingerprints: dict[Path, FileFingerprint] = field(default_factory=dict)

    @property
    def files(self) -> tuple[Path, ...]:
        """Every discovered file, main first then sorted side-files."""
        return tuple(self.fingerprints)

    @property
    def base(self) -> Path:
        """The directory each file's ``source_file`` name is relative to (:func:`session_base`)."""
        return session_base(self.session_jsonl, self.fingerprints)


@dataclass(frozen=True, slots=True)
class LoadedSession:
    """One session's snapshot plus every record parsed from those same bytes.

    ``records_by_file`` keeps each file's records in file order under the
    file's path, main first then sorted side-files, so the converter can
    address the main transcript and the staged side-files by name while the
    audit walks every record of every file. Values are whatever JSON the lines
    held, objects or not, as harbor keeps them; :meth:`record_pairs` is the
    objects-only view the census, edges and enrichment consume.
    """

    snapshot: SessionSnapshot
    records_by_file: dict[Path, list[Any]]

    #: Each ``agent-*.meta.json`` sidecar's parsed JSON (``None`` when it did
    #: not parse), keyed by path, sorted. Read in the same pass as the records.
    sidecars: dict[Path, Any] = field(default_factory=dict)

    @property
    def main_records(self) -> list[Any]:
        """The main transcript's records, in file order."""
        return self.records_by_file[self.snapshot.session_jsonl]

    def record_pairs(self) -> list[tuple[dict[str, Any], str]]:
        """Every OBJECT record with its source file, in file order.

        ``source_file`` is relative to :attr:`SessionSnapshot.base` (the
        session JSONL's parent directory unless the session's files span
        several), the contract's edge field. Non-object JSON values are dropped here, as
        the audit never counted them.
        """
        base = self.snapshot.base
        pairs: list[tuple[dict[str, Any], str]] = []
        for path, records in self.records_by_file.items():
            source_file = path.relative_to(base).as_posix()
            pairs.extend((record, source_file) for record in records if isinstance(record, dict))
        return pairs


def _session_files(session_jsonl: Path, extra_files: Iterable[Path]) -> list[Path]:
    files = discover_session_files(session_jsonl)
    files.extend(path for path in sorted(extra_files) if path not in files)
    return files


def load_session(
    session_jsonl: Path, extra_files: Iterable[Path] = (), *, pointer: bool = False
) -> LoadedSession:
    """Read every discovered file once: fingerprint and parse in a single pass.

    ``extra_files`` are the session's transcripts outside the main one's side
    dir (a Codex thread's other rollouts), read after the discovered ones.

    Raises
    ------
        OSError: a discovered file cannot be opened or read.
        UnicodeDecodeError: a file is not UTF-8.
    """
    fingerprints: dict[Path, FileFingerprint] = {}
    records_by_file: dict[Path, list[Any]] = {}
    for path in _session_files(session_jsonl, extra_files):
        fingerprints[path], records_by_file[path] = (
            _read_and_fingerprint(path, pointer=True) if pointer else _read_and_fingerprint(path)
        )
    sidecar_fingerprints: dict[Path, FileFingerprint] = {}
    sidecars: dict[Path, Any] = {}
    for path in discover_sidecar_files(session_jsonl):
        sidecar_fingerprints[path], sidecars[path] = _read_sidecar(path)
    return LoadedSession(
        snapshot=SessionSnapshot(
            session_jsonl=session_jsonl,
            fingerprints=fingerprints,
            sidecar_fingerprints=sidecar_fingerprints,
        ),
        records_by_file=records_by_file,
        sidecars=sidecars,
    )


def take_session_snapshot(session_jsonl: Path, extra_files: Iterable[Path] = ()) -> SessionSnapshot:
    """Fingerprint every discovered file; holds digests, never parsed records.

    The use cases go through :func:`load_session`, which fingerprints as a
    by-product of the read. This is for a caller that wants the change
    evidence alone.
    """
    return SessionSnapshot(
        session_jsonl=session_jsonl,
        fingerprints={
            path: _fingerprint(path) for path in _session_files(session_jsonl, extra_files)
        },
        sidecar_fingerprints={
            path: _fingerprint(path) for path in discover_sidecar_files(session_jsonl)
        },
    )


def read_snapshot_records(snapshot: SessionSnapshot) -> list[tuple[dict[str, Any], str]]:
    """Parse every object record of exactly the snapshot's file list.

    Returns ``(record, source_file)`` pairs in file order, ``source_file``
    relative to :attr:`SessionSnapshot.base` (the contract's edge field). Malformed lines are skipped (same policy as harbor itself). Files
    added since the snapshot are NOT read: the snapshot's list is the whole
    input, and :func:`mutated_files` reports the newcomer afterwards.
    """
    base = snapshot.base
    pairs: list[tuple[dict[str, Any], str]] = []
    for path in snapshot.files:
        source_file = path.relative_to(base).as_posix()
        with path.open("rb") as raw, text_stream(raw, path) as handle:
            records = parse_jsonl_records(handle, path)
        pairs.extend((record, source_file) for record in records if isinstance(record, dict))
    return pairs


def mutated_files(
    snapshot: SessionSnapshot,
    *,
    archive: SourceArchiveWriter | None = None,
) -> tuple[Path, ...]:
    """Files that changed, vanished, or appeared since the snapshot was taken.

    Re-stats AND re-hashes every file: the digest is the half of the evidence
    that catches a same-length rewrite inside one mtime tick. A newly APPEARED
    side-file counts: it carries records the snapshot never saw, so artifacts
    derived from the snapshot are already incomplete.

    With ``archive``, every byte this re-hash reads is also streamed into the
    session's source archive, so archiving costs no extra open. The archive is
    only meaningful when the result is empty: an unchanged digest is what proves
    the archived bytes are the bytes that were parsed. A caller that gets a
    non-empty result must discard it.
    """
    moved: list[Path] = []
    for path, fingerprint in (
        *snapshot.fingerprints.items(),
        *snapshot.sidecar_fingerprints.items(),
    ):
        try:
            if archive is None:
                current = _fingerprint(path)
            else:
                with archive.member(path) as sink:
                    current = _fingerprint(path, sink)
                archive.record(path, size=current.size, sha256=current.content_hash)
            if current != fingerprint:
                moved.append(path)
        except OSError:
            moved.append(path)
    moved.extend(
        path
        for path in discover_session_files(snapshot.session_jsonl)
        if path not in snapshot.fingerprints
    )
    moved.extend(
        path
        for path in discover_sidecar_files(snapshot.session_jsonl)
        if path not in snapshot.sidecar_fingerprints
    )
    return tuple(moved)
