# SPDX-License-Identifier: Apache-2.0

"""One Codex session from its rollouts: continuation segments and spawned threads.

A Codex thread is written as one or more rollouts. Its first rollout is
``rollout-<ts>-<thread>.jsonl``; each later segment is
``rollout-<ts>-<thread>_<segment>.jsonl``, written on the day it started, and
its ``session_meta`` names the rollout it continues in ``history_base``
(``thread_id`` is that rollout's id, ``end_ordinal_exclusive`` the first
ordinal it does NOT continue from). A thread spawned as a sub-agent writes its
own rollouts, whose ``session_meta`` names the root thread in ``session_id``
and the spawning thread in ``parent_thread_id``, and whose records before
``subagent_history_start_ordinal`` are a copy of the parent's history.

:func:`assemble_codex_session` turns the rollouts of one session into the
single record stream the converter reads, with what each record is:

* the root thread's rollouts come first, oldest first, then each spawned
  thread's, in the order the threads began;
* the newest rollout of a thread is its live history. Walking its
  ``history_base`` chain cuts each ancestor at ``end_ordinal_exclusive``: the
  ancestor's records from that ordinal on are a branch the thread left, and
  are REVERTED. A rollout of the thread that the chain never reaches is
  reverted in full;
* a spawned thread's copied parent history is dropped, since the parent's own
  records already carry it.

:func:`thread_records` splits that stream back into each thread's own
records, which convert into one trajectory per thread
(:mod:`atif_converter.domain.codex_nesting` nests a spawned thread's
trajectory under the thread that spawned it), and :func:`spawn_links` names
the call that spawned each thread. :func:`mark_codex_session` then writes the
rest onto the converted trajectories: ``extra.reverted`` on a step whose
records are all reverted, and one ``trajectory.extra.subagents`` entry per
spawned thread on the root.

A child opened alone follows the same boundary rules as a nested child.

Pure module: no filesystem access, no env, no logging.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from atif_converter.domain.codex_history import (
    Boundary,
    ParentHistory,
    ReadParent,
    parent_history,
    parent_thread_id,
    rollout_boundary,
)
from atif_converter.domain.trajectory_tree import iter_steps
from atif_converter.domain.transcript import Gap

if TYPE_CHECKING:
    from collections.abc import Sequence

#: ``rollout-<ts>-<thread>[_<segment>].jsonl[.zst]``; each id is five
#: hyphen-separated groups and the timestamp takes everything before them.
_ROLLOUT_NAME = re.compile(
    r"^rollout-.+-(?P<thread>[^-_/]+(?:-[^-_/]+){4})"
    r"(?:_(?P<segment>[^-_/]+(?:-[^-_/]+){4}))?\.jsonl(?:\.zst)?$"
)


def _rollout_name(source_file: str) -> str:
    return PurePosixPath(source_file.replace("\\", "/")).name


def rollout_ids(name: str) -> tuple[str, str] | None:
    """``(thread id, rollout id)`` a rollout filename carries, or ``None`` for any other name.

    The rollout id is what ``history_base.thread_id`` refers to: the segment
    id of a continuation, the thread id of a thread's first rollout.
    """
    match = _ROLLOUT_NAME.match(_rollout_name(name))
    if match is None:
        return None
    thread_id = str(match.group("thread"))
    segment = match.group("segment")
    return thread_id, str(segment) if segment else thread_id


@dataclass(frozen=True, slots=True)
class RolloutFile:
    """One rollout of the session: its name relative to the session base and its records."""

    source_file: str
    #: The file's object records, in file order.
    records: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class SpawnedThread:
    """A sub-agent thread of the session, as its ``session_meta`` describes it."""

    thread_id: str
    #: The thread that spawned it, when its rollout says.
    parent_thread_id: str | None
    agent_role: str | None
    spawn_depth: int | None
    #: The task name the spawning thread gave it (``thread_spawn.agent_path``).
    agent_path: str | None = None
    agent_nickname: str | None = None


@dataclass(frozen=True, slots=True)
class CodexSessionStream:
    """The session's records in conversion order, with what each one is."""

    root_thread_id: str
    #: ``(record, source_file)`` pairs in the order the converter reads them.
    records: list[tuple[dict[str, Any], str]]
    #: Per entry of :attr:`records`: whether the record is on a branch its
    #: thread left.
    reverted: list[bool]
    #: The thread each rollout file belongs to, keyed by ``source_file``.
    thread_of_file: dict[str, str]
    #: One-based source positions before any copied records were removed.
    lines: list[int]
    #: Each physical file's ownership boundary or the gap that prevented a cut.
    history: dict[str, Boundary | Gap]
    #: The spawned threads, in the order they began.
    spawned: tuple[SpawnedThread, ...] = ()
    #: The rollout files of the spawned threads.
    sidechain_files: frozenset[str] = frozenset()
    #: Copied parent-history records dropped from spawned threads.
    copied_records_dropped: int = 0


def _session_meta(records: list[dict[str, Any]]) -> dict[str, Any]:
    first = records[0] if records else None
    if first is None or first.get("type") != "session_meta":
        return {}
    payload = first.get("payload")
    return payload if isinstance(payload, dict) else {}


def _str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@dataclass(slots=True)
class _Rollout:
    file: RolloutFile
    thread_id: str
    rollout_id: str
    meta: dict[str, Any]


def _cutoffs(rollouts: list[_Rollout]) -> dict[str, int]:
    """Rollout id -> first reverted ordinal, for one thread's rollouts (oldest first)."""
    cutoffs: dict[str, int] = {}
    if not rollouts:
        return cutoffs
    by_id = {r.rollout_id: r for r in rollouts}
    head = rollouts[-1]
    live = {head.rollout_id}
    current = head
    while True:
        base = current.meta.get("history_base")
        base_id = _str(base.get("thread_id")) if isinstance(base, dict) else None
        end = _int(base.get("end_ordinal_exclusive")) if isinstance(base, dict) else None
        if base_id is None or end is None or base_id in live or base_id not in by_id:
            break
        live.add(base_id)
        cutoffs[base_id] = end
        current = by_id[base_id]
    for rollout in rollouts:
        if rollout.rollout_id not in live:
            cutoffs[rollout.rollout_id] = 0
    return cutoffs


def assemble_codex_session(
    files: Sequence[RolloutFile],
    *,
    read_parent: ReadParent | None = None,
    root_role: str | None = None,
) -> CodexSessionStream:
    """The session's record stream (module docstring) from its rollout files.

    The first file is the root thread's first rollout; the rest come in any
    order. A file's thread is its ``session_meta`` id, else its filename's
    thread id, else the root thread.
    """
    threads: dict[str, list[_Rollout]] = {}
    root_thread_id = ""
    for index, file in enumerate(files):
        meta = _session_meta(file.records)
        ids = rollout_ids(file.source_file)
        thread_id = _str(meta.get("id")) or (ids[0] if ids else root_thread_id)
        if index == 0:
            root_thread_id = thread_id
        rollout_id = ids[1] if ids else thread_id
        threads.setdefault(thread_id, []).append(_Rollout(file, thread_id, rollout_id, meta))
    for rollouts in threads.values():
        rollouts.sort(key=lambda r: _rollout_name(r.file.source_file))

    spawned_ids = sorted(
        (thread_id for thread_id in threads if thread_id != root_thread_id),
        key=lambda thread_id: _rollout_name(threads[thread_id][0].file.source_file),
    )
    records: list[tuple[dict[str, Any], str]] = []
    reverted: list[bool] = []
    history: dict[str, Boundary | Gap] = {}
    lines: list[int] = []
    parents: dict[str, ParentHistory] = {}

    def resolve_parent(tid: str) -> ParentHistory | Gap:
        if read_parent is not None:
            return read_parent(tid)
        if tid not in threads:
            return Gap(f"missing parent rollout for {tid}")
        if tid not in parents:
            parents[tid] = parent_history(
                [(r.file.source_file, r.file.records) for r in threads[tid]]
            )
        return parents[tid]

    dropped = 0
    for thread_id in [root_thread_id, *spawned_ids]:
        rollouts = threads.get(thread_id, [])
        cutoffs = _cutoffs(rollouts)
        for rollout in rollouts:
            cutoff = cutoffs.get(rollout.rollout_id)
            role = "spawn" if thread_id != root_thread_id else root_role
            if role is None:
                role = "spawn" if parent_thread_id(rollout.meta) else "root"
            boundary = rollout_boundary(rollout.file.records, role, resolve_parent)
            history[rollout.file.source_file] = boundary
            first_line = boundary.first_line if isinstance(boundary, Boundary) else 1
            for line, record in enumerate(rollout.file.records, 1):
                ordinal = _int(record.get("ordinal"))
                # Some rollouts carry an unnumbered model context before the copied turns.
                context = ordinal is None and record.get("type") == "turn_context"
                if line < first_line and record.get("type") != "session_meta" and not context:
                    dropped += 1
                    continue
                lines.append(line)
                records.append((record, rollout.file.source_file))
                reverted.append(
                    cutoff == 0
                    or (cutoff is not None and ordinal is not None and ordinal >= cutoff)
                )

    spawned: list[SpawnedThread] = []
    for thread_id in spawned_ids:
        meta = threads[thread_id][0].meta
        source = meta.get("source")
        subagent = source.get("subagent") if isinstance(source, dict) else None
        spawn = subagent.get("thread_spawn") if isinstance(subagent, dict) else None
        spawn = spawn if isinstance(spawn, dict) else {}
        spawned.append(
            SpawnedThread(
                thread_id=thread_id,
                parent_thread_id=parent_thread_id(meta),
                agent_role=_str(meta.get("agent_role")) or _str(spawn.get("agent_role")),
                spawn_depth=_int(spawn.get("depth")),
                agent_path=_str(spawn.get("agent_path")),
                agent_nickname=_str(spawn.get("agent_nickname")),
            )
        )
    return CodexSessionStream(
        root_thread_id=root_thread_id,
        records=records,
        reverted=reverted,
        lines=lines,
        history=history,
        thread_of_file={
            r.file.source_file: thread_id for thread_id, rs in threads.items() for r in rs
        },
        spawned=tuple(spawned),
        copied_records_dropped=dropped,
        sidechain_files=frozenset(
            r.file.source_file for thread_id in spawned_ids for r in threads[thread_id]
        ),
    )


def _output_text(output: object) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts: list[str] = [
            text
            for block in output
            if isinstance(block, dict) and isinstance(text := block.get("text"), str)
        ]
        return "\n".join(parts)
    return json.dumps(output)


def thread_records(stream: CodexSessionStream) -> dict[str, list[int]]:
    """Thread id -> the positions of its records in :attr:`CodexSessionStream.records`.

    The root thread first, then each spawned thread in the order it began;
    each list keeps stream order, so a thread's records read as its own
    rollouts in conversion order.
    """
    positions: dict[str, list[int]] = {stream.root_thread_id: []}
    for thread in stream.spawned:
        positions.setdefault(thread.thread_id, [])
    for position, (_record, source_file) in enumerate(stream.records):
        thread_id = stream.thread_of_file.get(source_file, stream.root_thread_id)
        positions.setdefault(thread_id, []).append(position)
    return positions


_AGENT_ID = re.compile(r'"agent_id"\s*:\s*"([^"\\]+)"')


def spawn_evidence(record: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Yield the (agent id, tool call id, link source) triples observed in one rollout item."""
    body = record.get("payload")
    if not isinstance(body, dict) or not (call_id := _str(body.get("call_id"))):
        return []
    item = body.get("type")
    if record.get("type") == "event_msg" and item == "collab_agent_spawn_end":
        child = _str(body.get("new_thread_id"))
        return [(child, call_id, "spawn_event")] if child else []
    if record.get("type") == "response_item" and item in (
        "function_call_output",
        "custom_tool_call_output",
    ):
        text = _output_text(body.get("output"))
        return [(child, call_id, "tool_output") for child in _AGENT_ID.findall(text)]
    return []


def spawn_links(stream: CodexSessionStream) -> dict[str, tuple[str, str]]:
    """Spawned thread id -> ``(spawning tool call id, link source)``.

    ``spawn_event``: the spawning thread's ``collab_agent_spawn_end`` event
    names the new thread and its call. ``tool_output``: the first output in
    the spawning thread that reports the new thread as an ``agent_id`` (the
    ``spawn_agent`` result, also when a code-mode script made the call).
    """
    parents = {
        thread.thread_id: thread.parent_thread_id or stream.root_thread_id
        for thread in stream.spawned
    }
    links: dict[str, tuple[str, str]] = {}
    if not parents:
        return links
    for record, source_file in stream.records:
        thread_id = stream.thread_of_file.get(source_file)
        for child, call_id, kind in spawn_evidence(record):
            if child in parents and parents[child] == thread_id:
                links.setdefault(child, (call_id, kind))
    return links


def _mark_history(trajectory: dict[str, Any], stream: CodexSessionStream) -> None:
    """Persist lineage separately from child-local boundaries, including unresolved evidence."""
    if not stream.records:
        return
    meta = _session_meta([stream.records[0][0]])
    lineage: dict[str, Any] = {}
    if fork := _str(meta.get("forked_from_id")):
        lineage["forked_from_id"] = fork
    if (end := _int(meta.get("forked_from_ordinal_exclusive"))) is not None and end >= 0:
        lineage["forked_from_ordinal_exclusive"] = end
    if parent := parent_thread_id(meta):
        lineage["parent_thread_id"] = parent
    if stream.copied_records_dropped:
        lineage["copied_records_dropped"] = stream.copied_records_dropped
    gaps = {name: item.reason for name, item in stream.history.items() if isinstance(item, Gap)}
    if gaps:
        lineage["history_gaps"] = gaps
    if lineage:
        trajectory["extra"] = {**(trajectory.get("extra") or {}), **lineage}


def mark_codex_session(
    trajectory: dict[str, Any], stream: CodexSessionStream, record_ids: Sequence[str]
) -> dict[str, Any]:
    """Write reverted marks and the subagent list onto ``trajectory`` in place.

    ``record_ids`` are the edge ids of :attr:`CodexSessionStream.records`, in
    the same order: the ids the enrichment pass wrote into each step's
    ``extra.source_uuids``, in the root trajectory and in every subagent
    trajectory embedded in it.
    """
    reverted = dict(zip(record_ids, stream.reverted, strict=True))
    for step in iter_steps(trajectory):
        extra = step.get("extra")
        uuids = extra.get("source_uuids") if isinstance(extra, dict) else None
        facts = [
            reverted[uuid]
            for uuid in (uuids if isinstance(uuids, list) else [])
            if isinstance(uuid, str) and uuid in reverted
        ]
        if facts and all(facts) and isinstance(extra, dict):
            extra["reverted"] = True

    _mark_history(trajectory, stream)
    if stream.spawned:
        links = spawn_links(stream)
        entries: list[dict[str, Any]] = []
        for thread in stream.spawned:
            entry: dict[str, Any] = {"agent_id": thread.thread_id}
            if thread.agent_role is not None:
                entry["agent_type"] = thread.agent_role
            link = links.get(thread.thread_id)
            if link is not None:
                entry["parent_tool_call_id"], entry["link_source"] = link
            if thread.spawn_depth is not None:
                entry["spawn_depth"] = thread.spawn_depth
            if thread.parent_thread_id not in {None, stream.root_thread_id}:
                entry["parent_agent_id"] = thread.parent_thread_id
            entries.append(entry)
        extra = trajectory.get("extra")
        if not isinstance(extra, dict):
            extra = {}
            trajectory["extra"] = extra
        extra["subagents"] = entries
    return trajectory


__all__ = [
    "CodexSessionStream",
    "RolloutFile",
    "SpawnedThread",
    "assemble_codex_session",
    "mark_codex_session",
    "rollout_ids",
    "spawn_evidence",
    "spawn_links",
    "thread_records",
]
