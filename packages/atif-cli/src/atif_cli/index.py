# SPDX-License-Identifier: Apache-2.0

"""Incremental local transcript index. The outer flock covers discovery through publication."""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from functools import partial
from itertools import batched, zip_longest
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from atif_cli.converter_adapter import RealConverter
from atif_converter.domain.errors import (
    EmptySessionError,
    SourceMutatedDuringConversion,
)
from atif_converter.domain.schema_version import CONVERTER_SCHEMA_VERSION
from atif_corpus.domain.agents import AgentSource
from atif_corpus.domain.sessions import SessionSource
from atif_corpus.domain.source_layout import layout_for
from atif_corpus.infrastructure.atomic import write_json_atomic
from atif_corpus.infrastructure.scanner import RolloutCache, scan_sources
from atif_duck.infrastructure.fts import fts_needs_sync
from atif_duck.infrastructure.index_lake import IndexSession, sync_index_lake
from atif_duck.infrastructure.lake import (
    LakeCorpus,
    LakeLayout,
    checkpoint_index_batch,
    index_lake_needs_rebuild,
    index_transaction,
    install_ducklake_extension,
    published_fts_needs_sync,
)
from atif_platform.locks import lock_exclusive

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import duckdb

    from atif_corpus.infrastructure.settings import CorpusSettings


def index_root() -> Path:
    """Resolve the local pointer index independently of the durable corpus."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return Path(os.environ.get("ATIF_SQL_INDEX_ROOT") or (cache / "atif-sql")).expanduser()


@dataclass
class _State:
    agent: str
    source: str
    corpus: str
    workers: int
    marks: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    rollouts: RolloutCache = field(default_factory=dict)
    schema: int = CONVERTER_SCHEMA_VERSION

    @classmethod
    def read(cls, path: Path) -> _State:
        return cls(**json.loads(path.read_bytes()))


def _convert(
    source: SessionSource, *, converter: RealConverter, root: Path
) -> IndexSession | str | None:
    main = Path(source.session_jsonl)
    for _ in range(2):
        try:
            result, report = converter.audit(
                main,
                source_files=[Path(p) for p in source.source_files if p != str(main)],
                confined_root=root,
                pointer=True,
            )
        except EmptySessionError:
            return source.session_id
        except SourceMutatedDuringConversion:
            continue
        except FileNotFoundError:
            return None
        break
    else:
        return None
    if result.validation_errors:
        raise ValueError("; ".join(result.validation_errors))
    return IndexSession(
        source.session_id,
        result.trajectory,
        result.edges_lines,
        result.events_lines,
        report.to_json(),
        {
            "session_id": source.session_id,
            "agent": converter.agent.value,
            "source_files": source.source_files,
            "source_mtime_ns": source.newest_mtime_ns,
            "source_present": True,
            "converter_schema": CONVERTER_SCHEMA_VERSION,
        },
    )


def _fingerprints(source: SessionSource) -> dict[str, list[int]]:
    if source.session_stamp is not None:
        return {source.session_jsonl: [source.newest_mtime_ns, source.session_stamp]}
    marks: dict[str, list[int]] = {}
    for path, mtime in source.source_mtimes.items():
        stat = Path(path).lstat()
        marks[path] = [mtime, stat.st_size, stat.st_ino, stat.st_ctime_ns]
    return marks


type _Job = tuple[SessionSource, dict[str, list[int]]]

_BATCH_SESSIONS = 16
_BATCH_SOURCE_BYTES = 8 * 1024 * 1024


def _job_batches(jobs: list[_Job]) -> Iterator[list[_Job]]:
    """Bound concurrent conversions and writes by on-disk input size, keeping each session atomic."""
    batch: list[_Job] = []
    size = 0
    for source, marks in jobs:
        # A shared database gives us a session revision rather than a per-session byte count.
        source_bytes = (
            _BATCH_SOURCE_BYTES
            if source.session_stamp is not None
            else sum(m[1] for m in marks.values())
        )
        if batch and (len(batch) >= _BATCH_SESSIONS or size + source_bytes > _BATCH_SOURCE_BYTES):
            yield batch
            batch = []
            size = 0
        batch.append((source, marks))
        size += source_bytes
    yield batch  # An empty partition still needs its registration.


def _changes(
    jobs: Sequence[_Job], state: _State, counts: Counter[str], changed: list[str]
) -> Iterator[IndexSession | str]:
    convert = partial(_convert, converter=RealConverter(agent=state.agent), root=Path(state.source))
    workers = min(len(jobs), state.workers)
    with ThreadPoolExecutor(workers) if workers > 1 else nullcontext(None) as pool:
        for group in batched(jobs, max(1, workers), strict=False):
            futures = [pool.submit(convert, source) for source, _ in group] if pool else []
            for i, (source, marks) in enumerate(group):
                try:
                    session = futures[i].result() if pool else convert(source)
                except Exception as exc:  # noqa: BLE001 - one transcript must not roll back its siblings
                    logger.warning("index: conversion failed for {}: {}", source.session_id, exc)
                    counts["failed"] += 1
                    continue
                if session is None:
                    continue
                state.marks[source.session_id] = marks
                changed.append(source.session_id)
                counts["empty" if isinstance(session, str) else "indexed"] += 1
                yield session


def _sync(
    root: Path,
    state: _State,
    *,
    only: set[str] | None,
    force: bool,
    transaction: duckdb.DuckDBPyConnection | None = None,
    install_fts: bool = False,
) -> Counter[str]:
    counts: Counter[str] = Counter(
        dict.fromkeys(
            (
                "indexed",
                "up_to_date",
                "removed",
                "empty",
                "failed",
                "unreadable",
                "rejected",
            ),
            0,
        )
    )
    source_root = Path(state.source)
    if source_root.resolve() != source_root:
        msg = f"registered source directory changed target: {source_root}"
        raise ValueError(msg)
    corpus = LakeCorpus(Path(state.corpus), state.agent)
    state_path = corpus.root / "index_state.json"
    initial = not state_path.exists()
    layout = LakeLayout(root / "lake")
    scan = scan_sources(
        source_root, layout_for(AgentSource(state.agent)), rollout_cache=state.rollouts
    )
    if transaction is not None:
        state.marks.clear()
    if state.schema != CONVERTER_SCHEMA_VERSION or not layout.exists():
        state.marks = {sid: {} for sid in state.marks}
        state.schema = CONVERTER_SCHEMA_VERSION
    absent = set(state.marks).difference(scan.unreadable)
    if only is not None:
        absent.intersection_update(only)
    if scan.unlistable_dirs:
        absent.clear()
    jobs: list[tuple[SessionSource, dict[str, list[int]]]] = []
    counts["unreadable"] = len(scan.unreadable)
    counts["rejected"] = len(scan.rejected_session_ids)
    for source in scan.sessions:
        sid = source.session_id
        absent.discard(sid)
        if only is not None and sid not in only:
            continue
        try:
            mark = _fingerprints(source)
        except OSError:
            counts["unreadable"] += 1
            continue
        if not force and state.marks.get(sid) == mark:
            counts["up_to_date"] += 1
            continue
        jobs.append((source, mark))
    backfill = install_fts and fts_needs_sync(corpus.root)
    if not backfill and not jobs and not absent and transaction is None and layout.exists():
        backfill = published_fts_needs_sync(layout, corpus.root)
    if initial or jobs or absent or transaction is not None or not layout.exists() or backfill:
        # Record every possibly published id before opening the transaction. If killed
        # after catalog publication, the next scan retries or deletes these rows.
        for source, _ in jobs:
            state.marks[source.session_id] = {}
        corpus.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json_atomic(state_path, asdict(state), compact=True)
        changed = sorted(absent)
        with (
            nullcontext(transaction)
            if transaction is not None
            else index_transaction(layout, changed={corpus.name: changed}, install_fts=install_fts)
        ) as con:
            removed = batched(sorted(absent), _BATCH_SESSIONS, strict=False)
            for i, (batch, deleted) in enumerate(zip_longest(_job_batches(jobs), removed)):
                if i:
                    checkpoint_index_batch(con, layout, rebuilding=transaction is not None)
                    if transaction is None:
                        write_json_atomic(state_path, asdict(state), compact=True)
                sync_index_lake(
                    layout,
                    corpus=corpus,
                    source_root=source_root,
                    sessions=_changes(batch or (), state, counts, changed),
                    deleted=deleted or (),
                    transaction=con,
                )
                for sid in deleted or ():
                    del state.marks[sid]
            if transaction is not None:
                checkpoint_index_batch(con, layout, rebuilding=True)
        counts["removed"] = len(absent)
    if transaction is None:
        write_json_atomic(state_path, asdict(state), compact=True)
    return counts


def run_index(
    root: Path,
    settings: Sequence[CorpusSettings],
    *,
    only: set[str] | None,
    force: bool,
    all_agents: bool = False,
) -> Counter[str]:
    """Publish changed sessions for each selected source under one writer lock."""
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    total: Counter[str] = Counter()
    with root.with_name(root.name + ".lock").open("ab") as lock:
        lock_exclusive(lock.fileno())
        layout = LakeLayout(root / "lake")
        rebuild = index_lake_needs_rebuild(layout)
        states = (
            {path: _State.read(path) for path in sorted(root.glob("corpus/*/index_state.json"))}
            if rebuild
            else {}
        )
        for config in settings:
            source = config.source_root.resolve()
            if (
                config.agent
                in (AgentSource.COPILOT, AgentSource.HERMES, AgentSource.OPENCLAW, AgentSource.PI)
                and source != config.source_root.absolute()
            ):
                msg = f"expected a source root without symlinks: {config.source_root}"
                raise ValueError(msg)
            corpus = config.corpus_root.resolve()
            state = _State(
                config.agent.value,
                str(source),
                str(corpus),
                config.materialize_workers,
            )
            path = corpus / "index_state.json"
            if all_agents and not config.source_root.exists() and not path.exists():
                continue
            if path.exists():
                stored = _State.read(path)
                if (stored.agent, stored.source, stored.corpus) != (
                    state.agent,
                    str(source),
                    str(corpus),
                ):
                    msg = f"index partition {corpus.name!r} already belongs to {stored.source} ({stored.agent})"
                    raise ValueError(msg)
                stored.workers = state.workers
                state = stored
            states[path] = state
        if states and not layout.exists():
            install_ducklake_extension()
        with (
            index_transaction(layout, rebuild=True, install_fts=True)
            if rebuild
            else nullcontext(None)
        ) as transaction:
            for state in states.values():
                total.update(
                    _sync(
                        root,
                        state,
                        only=None if rebuild else only,
                        force=force,
                        transaction=transaction,
                        install_fts=True,
                    )
                )
        if rebuild:
            for state_path, state in states.items():
                write_json_atomic(state_path, asdict(state), compact=True)
        if layout.exists():
            (layout.root / "refreshed").touch()
    return total


def refresh_index_if_stale(root: Path) -> None:
    """Refresh registered sources when due, unless another writer is active."""
    try:
        _refresh_if_due(root.resolve())
    except Exception as exc:  # noqa: BLE001 - reads can still use the last published snapshot
        logger.warning("index: background refresh skipped: {}", exc)


def _refresh_if_due(root: Path) -> None:
    stamp = root / "lake" / "refreshed"
    interval = float(os.environ.get("ATIF_SQL_INDEX_REFRESH_INTERVAL_SECONDS", "60"))

    def fresh() -> bool:
        return stamp.exists() and time.time() - stamp.stat().st_mtime < interval

    if fresh():
        return
    with root.with_name(root.name + ".lock").open("ab") as lock:
        try:
            lock_exclusive(lock.fileno(), blocking=False)
        except BlockingIOError:
            return
        if fresh():
            return
        layout = LakeLayout(root / "lake")
        if not layout.exists() or index_lake_needs_rebuild(layout):
            logger.warning(
                "index: background refresh skipped for stale lake schema. Run atif-sql index to rebuild"
            )
        else:
            for path in sorted(root.glob("corpus/*/index_state.json")):
                try:
                    state = _State.read(path)
                    if state.schema != CONVERTER_SCHEMA_VERSION:
                        logger.warning(
                            "index: converter schema changed for {}. Run atif-sql index to rebuild",
                            path.parent.name,
                        )
                        continue
                    _sync(root, state, only=None, force=False)
                except Exception as exc:  # noqa: BLE001 - other partitions may still refresh
                    logger.warning(
                        "index: background refresh skipped for {}: {}", path.parent.name, exc
                    )
            stamp.touch()
