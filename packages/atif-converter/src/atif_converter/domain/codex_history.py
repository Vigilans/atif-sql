# SPDX-License-Identifier: Apache-2.0

"""Recover the locally owned suffix of one Codex physical rollout.

A child ordinal belongs to this file. A fork ordinal belongs to an external
parent. Migrated rollouts can retain a cutoff from an earlier numbering, so
only a cutoff witnessed in the current file can remove a prefix. Older forks
need parent evidence. A Gap leaves conversion lossless and lets a reader
withhold a completion watermark.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from atif_converter.domain.transcript import Gap

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

type Record = dict[str, Any]
type Message = tuple[Any, Any]
type ReadParent = Callable[[str], ParentHistory | Gap]


@dataclass(frozen=True, slots=True)
class Boundary:
    """One-based, inclusive file position, optionally with a parent source location."""

    kind: str
    first_line: int = 1
    forked_from: str | None = None


@dataclass(slots=True)
class ParentHistory:
    """The parent's real turn ids and ordered messages per physical file."""

    turns: set[str]
    segments: list[tuple[str, list[tuple[int, Message]]]]


def payload(event: Record) -> Record:
    """Return an object payload or an empty mapping for other shapes."""
    value = event.get("payload")
    return value if isinstance(value, dict) else {}


def parent_thread_id(meta: Record) -> str | None:
    """Codex writes the spawning parent either directly or inside source."""
    if isinstance(parent := meta.get("parent_thread_id"), str) and parent:
        return parent
    match meta.get("source"):
        case {"subagent": {"thread_spawn": {"parent_thread_id": str(parent)}}} if parent:
            return parent
        case _:
            return None


def turn_id(event: Record) -> str | None:
    """Synthetic rollout- ids are local to a replay and cannot identify a shared turn."""
    tid = payload(event).get("turn_id")
    return tid if isinstance(tid, str) and tid and not tid.startswith("rollout-") else None


def messages(events: Sequence[Record]) -> Iterator[tuple[int, Message]]:
    """Index messages by physical line, including duplicate bodies."""
    for line, event in enumerate(events, 1):
        match event:
            case {
                "type": "response_item",
                "payload": {"type": "message", "role": role, "content": content},
            }:
                yield line, (role, content)
            case _:
                continue


def parent_history(files: Sequence[tuple[str, Sequence[Record]]]) -> ParentHistory:
    """Build evidence for a legacy fork, keeping each segment separate."""
    return ParentHistory(
        {tid for _, events in files for event in events if (tid := turn_id(event))},
        [(source, list(messages(events))) for source, events in files],
    )


def _closed_import(prefix: Sequence[Record], parent: ParentHistory) -> bool:
    """A synthetic replay must close all tasks and preserve parent message order and counts."""
    if not prefix or payload(prefix[-1]).get("type") != "task_complete":
        return False
    active = None
    copied: list[Message] = []
    for event in prefix:
        tid = payload(event).get("turn_id")
        match event:
            case {"type": "event_msg", "payload": {"type": "task_started"}}:
                if active is not None or not isinstance(tid, str) or not tid.startswith("rollout-"):
                    return False
                active = tid
            case {"type": "event_msg", "payload": {"type": "task_complete"}}:
                if active is None or tid != active:
                    return False
                active = None
            case {"type": "event_msg", "payload": {"type": "item_completed"}} if (
                active and tid == active
            ):
                continue
            case {
                "type": "event_msg",
                "payload": {"type": "token_count" | "thread_settings_applied"},
            } if active and tid is None:
                continue
            case {
                "type": "response_item",
                "payload": {"type": "message", "role": role, "content": content},
            } if tid is None:
                copied.append((role, content))
            case _:
                return False
    return _in_parent(copied, parent)


def _in_parent(copied: list[Message], parent: ParentHistory) -> bool:
    for _, segment in parent.segments:
        items = (item for _, item in segment)
        if all(msg in items for msg in copied):
            return True
    return not copied


def _dialogue(event: Record) -> bool:
    match event:
        case {"type": "compacted"} | {
            "type": "response_item",
            "payload": {
                "type": "message"
                | "agent_message"
                | "encrypted_content"
                | "function_call"
                | "custom_tool_call"
                | "mcp_call"
                | "web_search_call"
                | "local_shell_call"
            },
        }:
            return True
        case _:
            return False


def _starts_task(event: Record) -> bool:
    return bool(event.get("type") == "event_msg" and payload(event).get("type") == "task_started")


def _shared_turn_boundary(
    events: Sequence[Record],
    anchors: list[tuple[int, str]],
    parent: ParentHistory,
    kind: str,
) -> Boundary | Gap:
    own = next((i for i, tid in anchors if tid not in parent.turns), None)
    if own is None:
        if any(_dialogue(row) for row in events[anchors[-1][0] :]):
            return Gap("no distinct suffix of child-owned turns")
        return Boundary(kind, len(events) + 1)
    if any(i >= own and tid in parent.turns for i, tid in anchors):
        return Gap("no distinct suffix of child-owned turns")
    if _starts_task(events[own - 1]):
        return Boundary(kind, own)
    return Gap("first independent turn has no verified start")


def _message_boundary(events: Sequence[Record], parent: ParentHistory, kind: str) -> Boundary | Gap:
    matches: list[tuple[str, int, int]] = []
    child_messages = list(messages(events))
    if len(child_messages) != len(events) - 1:
        return Gap("unverified fork message prefix")
    for locator, parent_messages in parent.segments:
        last = None
        for (child_line, child), (parent_line, ancestor) in zip(
            child_messages, parent_messages, strict=False
        ):
            if child != ancestor:
                break
            last = child_line, parent_line
        if last:
            matches.append((locator, *last))
    if len(matches) != 1:
        return Gap("unverified fork message prefix")
    locator, child_line, parent_line = matches[0]
    return Boundary(kind, child_line + 1, f"{locator}#L{parent_line}")


def fork_boundary(events: Sequence[Record], parent: ParentHistory, kind: str) -> Boundary | Gap:
    """Resolve a legacy fork by shared turns, an explicit compaction or a verified replay."""
    anchors = [(i, tid) for i, row in enumerate(events, 1) if (tid := turn_id(row))]
    if any(tid in parent.turns for _, tid in anchors):
        return _shared_turn_boundary(events, anchors, parent, kind)
    if len(events) > 1 and events[1].get("type") == "compacted":
        return Boundary(kind)
    if not anchors:
        return _message_boundary(events, parent, kind)
    first, _ = anchors[0]
    prefix = events[1 : first - 1]
    if _starts_task(events[first - 1]) and (not prefix or _closed_import(prefix, parent)):
        return Boundary(kind, first)
    return Gap("first independent turn has no verified start")


def _ordinal_boundary(events: Sequence[Record], cutoff: object) -> Boundary | Gap | None:
    if type(cutoff) is not int or cutoff < 0:
        return Gap("invalid child ordinal boundary")
    first = None
    numbered = False
    missing = False
    for i, row in enumerate(events, 1):
        ordinal = row.get("ordinal")
        if type(ordinal) is not int:
            if first is None and row.get("type") not in ("session_meta", "turn_context"):
                missing = True
            continue
        numbered = True
        if ordinal >= cutoff:
            if missing:
                return Gap("inconsistent child ordinal boundary")
            first = first or i
        elif first is not None:
            return Gap("inconsistent child ordinal boundary")
    if first is not None:
        return Boundary("bounded_child", first)
    return None if numbered else Gap("child cutoff without physical ordinals")


def rollout_boundary(
    events: Sequence[Record], role: str, read_parent: ReadParent
) -> Boundary | Gap:
    """Locate the first owned record, preserving the original physical coordinate system."""
    meta = payload(events[0]) if events and events[0].get("type") == "session_meta" else {}
    cutoff = meta.get("subagent_history_start_ordinal")
    if role == "root" and (cutoff is not None or parent_thread_id(meta)):
        return Gap("child rollout without a verified spawn relationship")
    if role == "spawn" and cutoff is not None:
        boundary = _ordinal_boundary(events, cutoff)
        if boundary is not None:
            return boundary
    return _legacy_boundary(events, role, read_parent, meta)


def _legacy_boundary(
    events: Sequence[Record], role: str, read_parent: ReadParent, meta: Record
) -> Boundary | Gap:
    external_end = meta.get("forked_from_ordinal_exclusive")
    if isinstance(meta.get("history_base"), dict) or (
        type(external_end) is int and external_end >= 0
    ):
        return Boundary("root" if role == "root" else "continuation")
    if isinstance(fork := meta.get("forked_from_id"), str) and fork:
        parent = read_parent(fork)
        if isinstance(parent, Gap):
            return parent
        return fork_boundary(events, parent, "legacy_forked_child" if role == "spawn" else "fork")
    return _child_start(events) if role == "spawn" else Boundary("root")


def _child_start(events: Sequence[Record]) -> Boundary | Gap:
    if len(events) > 1:
        if events[1].get("type") == "compacted":
            return Boundary("compacted_child")
        if _starts_task(events[1]) and turn_id(events[1]):
            return Boundary("legacy_standalone_child")
    return Gap("unverified standalone child start")
