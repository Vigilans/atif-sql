# SPDX-License-Identifier: Apache-2.0

"""Claude Code project directories, side-file tool links and physical transcript blocks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from atif_analytics.domain.authorship import strip_injected_context
from atif_cli.transcripts.model import (
    Compaction,
    Prompt,
    Reply,
    Step,
    Tool,
    TranscriptIndex,
    clean_user_text,
    matches_cwd,
    prompt,
)
from atif_converter.domain.codex_protocol import external_tool
from atif_converter.domain.transcript import text_blocks
from atif_converter.infrastructure.raw_records import physical_records

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping, Sequence
    from pathlib import Path

    from atif_cli.transcripts.model import DialogueItem


@dataclass(frozen=True, slots=True)
class ClaudeSession:
    """The main transcript and locally available agents, or a history-only id."""

    session_id: str
    path: Path | None
    subagents: dict[str, Path]
    cwd: str | None = None

    def meta_calls(self) -> dict[str, str]:
        """Resolve a sidecar's toolUseId without assuming a corresponding result exists."""
        result: dict[str, str] = {}
        for aid, path in self.subagents.items():
            meta = path.with_suffix(".meta.json")
            if meta.is_file():
                obj = json.loads(meta.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and isinstance(call := obj.get("toolUseId"), str) and call:
                    result[call] = aid
        return result


def _candidate(roots: Sequence[str]) -> re.Pattern[bytes] | None:
    if not roots:
        return None
    prefixes = b"|".join(
        re.escape(json.dumps(root, ensure_ascii=False)[1:-1].encode()) for root in roots
    )
    # Any escaped value needs JSON decoding. This also covers Windows separators.
    return re.compile(
        rb'"(?:c|\\u0063)(?:w|\\u0077)(?:d|\\u0064)"\s*:\s*"(?:' + prefixes + rb'|[^"\\]*\\)',
        re.IGNORECASE,
    )


def discover(
    root: Path, *, roots: Sequence[str] = (), session_ids: Collection[str] | None = None
) -> Iterator[ClaudeSession]:
    """Discover physical streams and audit history.jsonl for missing transcripts.

    A cheap negative cwd filter runs before parsing. Call index with the
    same roots to resolve the actual cwd, including changes after launch.
    """
    projects = root / "projects" if (root / "projects").is_dir() else root
    pattern = _candidate(roots)
    seen: set[str] = set()
    for path in sorted(projects.glob("*/*.jsonl")):
        sid = path.stem
        if session_ids is not None and sid not in session_ids:
            continue
        seen.add(sid)
        if pattern is not None:
            with path.open("rb") as raw:
                if not any(pattern.search(line) for line in raw):
                    continue
        agents = path.parent / sid / "subagents"
        yield ClaudeSession(
            sid,
            path,
            {p.stem.removeprefix("agent-"): p for p in sorted(agents.glob("agent-*.jsonl"))},
        )
    history = (projects.parent if projects.name == "projects" else root) / "history.jsonl"
    if history.is_file():
        for event in physical_records(history):
            sid = event.get("sessionId")
            cwd = event.get("project")
            if not isinstance(sid, str) or not sid or sid in seen:
                continue
            if session_ids is not None and sid not in session_ids:
                continue
            if matches_cwd(cwd, roots):
                seen.add(sid)
                yield ClaudeSession(sid, None, {}, cwd)


def _content(row: dict[str, Any]) -> Any:
    message = row.get("message")
    return message.get("content") if isinstance(message, dict) else None


def _assistant(content: object) -> Iterator[Reply | Tool]:
    if isinstance(content, str):
        if content.strip() and not external_tool(content):
            yield Reply(content.strip())
    elif isinstance(content, list):
        for block in content:
            match block:
                case {"type": "text", "text": str(text)} if text.strip() and not external_tool(
                    text
                ):
                    yield Reply(text.strip())
                case {"type": "tool_use", "name": str(name)}:
                    call_id = block.get("id")
                    yield Tool(name, call_id if isinstance(call_id, str) else None)
                case _:
                    continue


def _compacted(content: object) -> Iterator[Prompt | Compaction]:
    yield Compaction()
    if isinstance(content, list):
        # The first non-wrapper block is the summary. Keep any subsequent user input.
        texts = (text_blocks([block]) for block in content)
        for raw in texts:
            if strip_injected_context(raw):
                break
        if text := "\n".join(part for raw in texts if (part := clean_user_text(raw))):
            yield Prompt(text)


def _result_child(row: dict[str, Any]) -> str | None:
    result = row.get("toolUseResult")
    child = result.get("agentId") if isinstance(result, dict) else None
    return child if isinstance(child, str) and child else None


def items(event: dict[str, Any], role: str) -> Iterator[DialogueItem]:
    """Emit dialogue and activity in physical block order for one Claude record."""
    content = _content(event)
    if event.get("type") == "user":
        if event.get("isCompactSummary") is True:
            yield from _compacted(content)
        else:
            if _result_child(event):
                yield Tool("Agent", next(_result_calls(content), None))
            yield from prompt(text_blocks(content), child=role == "subagent")
    elif event.get("type") == "assistant":
        yield from _assistant(content)


def _result_calls(content: object) -> Iterator[str]:
    if isinstance(content, list):
        for block in content:
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_result"
                and isinstance(call := block.get("tool_use_id"), str)
            ):
                yield call


def index(
    path: Path,
    *,
    roots: Sequence[str] = (),
    role: str = "root",
    meta_calls: Mapping[str, str] | None = None,
    end_line: int | None = None,
    probe: bool = False,
) -> TranscriptIndex:
    """Index one file in a single pass, optionally retaining only discovery and tool evidence."""
    result = TranscriptIndex(path)
    for line, row in enumerate(physical_records(path, end=end_line), 1):
        result.end_line = line
        cwd = row.get("cwd")
        if result.cwd is None and isinstance(cwd, str) and matches_cwd(cwd, roots):
            result.cwd = cwd
        branch = row.get("gitBranch")
        if (not roots or result.cwd == cwd) and isinstance(branch, str) and branch:
            result.git_branch = result.git_branch or branch
        for item in items(row, role):
            if not probe:
                result.steps.append(Step(line, cwd, item))
            if row.get("type") == "assistant":
                result.has_reply = True
                if isinstance(item, Tool) and item.tool_call_id:
                    call = item.tool_call_id
                    result.add_call(call, item.name, line)
                    if item.name in ("Agent", "Task") and meta_calls and call in meta_calls:
                        result.link(meta_calls[call], call, "meta")
        if row.get("type") == "user":
            for call in _result_calls(_content(row)):
                result.add_result(call, line)
                if child := _result_child(row):
                    result.link(child, call, "tool_result")
    if end_line is not None and end_line != result.end_line:
        msg = f"{path} ended before inventoried #L{end_line}"
        raise ValueError(msg)
    return result
