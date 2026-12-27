# SPDX-License-Identifier: Apache-2.0

"""Codex native reading by physical rollout, with a shared ownership and rollback model."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from atif_cli.transcripts.model import (
    Compaction,
    Prompt,
    Reply,
    Step,
    Tool,
    TranscriptIndex,
    prompt,
)
from atif_converter.domain.codex_history import (
    ParentHistory,
    parent_history,
    parent_thread_id,
    payload,
)
from atif_converter.domain.codex_protocol import (
    decode_agent_message,
    external_tool,
    has_encrypted_block,
)
from atif_converter.domain.codex_threads import RolloutFile, assemble_codex_session, spawn_evidence
from atif_converter.domain.transcript import Gap, text_blocks
from atif_converter.infrastructure.raw_records import physical_records, physical_snapshot

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from pathlib import Path

    from atif_cli.transcripts.model import DialogueItem
    from atif_converter.domain.codex_history import ReadParent, Record


SUMMARY_PREFIX = (
    "Another language model started to solve this problem and produced a summary of its thinking process. "
    "You also have access to the state of the tools that were used by that language model. "
    "Use this to build on the work that has already been done and avoid duplicating work. "
    "Here is the summary produced by the other language model, use the information in this summary to assist with your own analysis:"
)
_TOOL_ITEMS = (
    "function_call",
    "custom_tool_call",
    "mcp_call",
    "web_search_call",
    "local_shell_call",
)
_TOOL_RESULTS = ("function_call_output", "custom_tool_call_output")
_MEM_CITATION = re.compile(r"<oai-mem-citation>.*?</oai-mem-citation>", re.DOTALL)


def _delivery(body: Record, role: str) -> Iterator[DialogueItem]:
    mail = decode_agent_message(body)
    if mail.gap:
        yield Gap(mail.gap)
    if mail.gap == "unrecognized agent_message envelope":
        return
    if mail.message_type == "NEW_TASK" or (
        mail.message_type == "MESSAGE" and role == "spawn" and mail.from_parent
    ):
        yield Prompt(mail.display_text, "queued_command")
    else:
        yield Reply(
            mail.display_text,
            "final_answer" if mail.message_type == "FINAL_ANSWER" else "agent_message",
        )


def _message(body: Record) -> Iterator[DialogueItem]:
    text = text_blocks(body.get("content")).strip()
    if not text or external_tool(text):
        return
    if body.get("role") == "assistant":
        phase = body.get("phase")
        yield Reply(text, phase if isinstance(phase, str) else None)
    elif body.get("role") == "user":
        if re.fullmatch(r"<summary>\s*.+?\s*</summary>", text, re.DOTALL):
            yield Compaction()
        else:
            yield from prompt(text, child=False)


def items(event: Record, role: str) -> Iterator[DialogueItem]:
    """Decode a single item, retaining reply phase and the direction of inter-agent deliveries."""
    if event.get("type") == "compacted":
        yield Compaction()
    elif event.get("type") == "response_item":
        body = payload(event)
        kind = body.get("type")
        if kind == "message":
            yield from _message(body)
        elif kind == "agent_message":
            yield from _delivery(body, role)
        elif kind in _TOOL_ITEMS:
            name = body.get("name") or kind
            call = body.get("call_id")
            yield Tool(str(name), call if isinstance(call, str) else None)


def inline_summaries(rows: Iterable[tuple[int, Record]]) -> set[int]:
    """Identify a compactor's assistant message only when the saved summary matches it."""
    result: set[int] = set()
    previous: tuple[int, str] | None = None
    for line, event in rows:
        body = payload(event)
        if event.get("type") == "event_msg":
            continue
        if (
            event.get("type") == "response_item"
            and body.get("type") == "message"
            and body.get("role") == "assistant"
        ):
            text = text_blocks(body.get("content")).strip()
            previous = (line, text) if text and not external_tool(text) else None
            continue
        summary = body.get("message")
        if (
            event.get("type") == "compacted"
            and previous
            and isinstance(summary, str)
            and summary.startswith(SUMMARY_PREFIX)
        ):
            pos, text = previous
            if (
                _MEM_CITATION.sub("", text).strip()
                == _MEM_CITATION.sub("", summary.removeprefix(SUMMARY_PREFIX)).strip()
            ):
                result.add(pos)
        previous = None
    return result


def _waited(output: object) -> Iterator[str]:
    if not isinstance(output, dict):
        try:
            output = json.loads(text_blocks(output))
        except ValueError:
            return
    if isinstance(output, dict) and isinstance(status := output.get("status"), dict):
        yield from (tid for tid in status if isinstance(tid, str))


def _tools(index: TranscriptIndex, row: Record, line: int) -> None:
    body = payload(row)
    call = body.get("call_id")
    if not isinstance(call, str) or not call:
        return
    kind = body.get("type")
    if row.get("type") == "response_item" and kind in _TOOL_ITEMS:
        index.add_call(call, str(body.get("name") or kind), line)
        return
    if row.get("type") == "response_item" and kind in _TOOL_RESULTS:
        invocation = index.add_result(call, line)
        if invocation.name in ("wait", "wait_agent"):
            for child in _waited(body.get("output")):
                index.link(child, call, "wait_status")
            return
    for agent_id, tool_call_id, source in spawn_evidence(row):
        index.add_result(tool_call_id, line)
        index.link(agent_id, tool_call_id, source)


def _metadata(index: TranscriptIndex, meta: Record) -> None:
    fork = meta.get("forked_from_id")
    index.forked_from_id = fork if isinstance(fork, str) else None
    end = meta.get("forked_from_ordinal_exclusive")
    index.forked_from_ordinal_exclusive = end if type(end) is int and end >= 0 else None
    base = meta.get("history_base")
    index.history_base = base if isinstance(base, dict) else None
    index.requires_verification |= bool(
        fork or parent_thread_id(meta) or "subagent_history_start_ordinal" in meta
    )
    if isinstance(git := meta.get("git"), dict):
        index.git_branch = git.get("branch")


def probe(path: Path) -> TranscriptIndex:
    """Count every physical record and collect file, reply and tool facts in one pass."""
    index = TranscriptIndex(path)
    for line, row in enumerate(physical_records(path), 1):
        index.end_line = line
        body = payload(row)
        if index.cwd is None and isinstance(cwd := body.get("cwd"), str):
            index.cwd = cwd
        if line == 1 and row.get("type") == "session_meta":
            _metadata(index, body)
        if row.get("type") == "response_item":
            if body.get("type") in ("agent_message", "encrypted_content"):
                index.requires_verification = True
            elif body.get("type") == "message" and body.get("role") in ("user", "assistant"):
                index.requires_verification |= has_encrypted_block(body.get("content"))
                if body.get("role") == "assistant" and not index.has_reply:
                    text = text_blocks(body.get("content")).strip()
                    index.has_reply = bool(text) and external_tool(text) is None
        _tools(index, row, line)
    return index


@dataclass(frozen=True, slots=True)
class Snapshot:
    """One inventoried segment. A covered file can still supply a history_base edge."""

    path: Path
    end_line: int
    thread_id: str
    label: str
    segment_id: str | None = None
    history_base: dict[str, Any] | None = None


def parent_reader(files: Iterable[Snapshot]) -> ReadParent:
    """Resolve parent evidence lazily, without admitting those files to the selected dialogue."""
    by_thread: dict[str, list[Snapshot]] = {}
    for entry in files:
        by_thread.setdefault(entry.thread_id, []).append(entry)

    @lru_cache(maxsize=4)
    def read(tid: str) -> ParentHistory | Gap:
        segments = by_thread.get(tid, [])
        available = {s.segment_id or tid for s in segments}
        if tid not in available or any(
            (s.history_base or {}).get("thread_id", tid) not in available for s in segments
        ):
            return Gap(f"missing parent rollout for {tid}")
        try:
            return parent_history(
                [(s.label, physical_snapshot(s.path, s.end_line)) for s in segments]
            )
        except (OSError, ValueError, TypeError):
            return Gap(f"unavailable parent snapshot for {tid}")

    return read


def _project(index: TranscriptIndex, rows: list[tuple[int, Record]], role: str) -> None:
    summaries = inline_summaries(rows)
    cwd = index.cwd
    for line, row in rows:
        if row.get("type") in ("session_meta", "turn_context") and isinstance(
            loc := payload(row).get("cwd"), str
        ):
            cwd = loc
        if line in summaries:
            continue
        _tools(index, row, line)
        for item in items(row, role):
            index.steps.append(Step(line, cwd, item))
            index.has_reply |= isinstance(item, Reply)


def index_thread(
    files: Sequence[Snapshot],
    *,
    selected: set[Path] | None = None,
    role: str = "root",
    read_parent: ReadParent | None = None,
    cwd: str | None = None,
) -> Iterator[TranscriptIndex]:
    """Index the selected snapshots in one thread, using all segments to determine rollbacks.

    Each result keeps the original file's end_line even if all evidence is
    copied, reverted or opaque. A Gap marks a range that cannot be verified.
    """
    rollouts: list[RolloutFile] = []
    pending: dict[str, TranscriptIndex] = {}
    for entry in files:
        name = entry.path.as_posix()
        events: list[Record] = [
            {
                "type": "session_meta",
                "payload": {"id": entry.thread_id, "history_base": entry.history_base},
            }
        ]
        if selected is None or entry.path in selected:
            result = TranscriptIndex(entry.path, end_line=entry.end_line, cwd=cwd)
            pending[name] = result
            try:
                events = physical_snapshot(entry.path, entry.end_line)
            except FileNotFoundError:
                result.boundary = Gap("inventoried rollout is missing")
            else:
                if events and events[0].get("type") == "session_meta":
                    _metadata(result, payload(events[0]))
        rollouts.append(RolloutFile(name, events))
    stream = assemble_codex_session(rollouts, read_parent=read_parent, root_role=role)
    live: dict[str, list[tuple[int, Record]]] = {}
    for (row, source), line, reverted in zip(
        stream.records, stream.lines, stream.reverted, strict=True
    ):
        if source in pending and not reverted:
            live.setdefault(source, []).append((line, row))
    for name, index in pending.items():
        index.boundary = index.boundary or stream.history[name]
        if not isinstance(index.boundary, Gap):
            _project(index, live.get(name, []), role)
        yield index
