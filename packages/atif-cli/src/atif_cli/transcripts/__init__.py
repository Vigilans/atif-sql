# SPDX-License-Identifier: Apache-2.0

"""Read local Claude Code and Codex dialogue, tool calls and subagent links by physical line."""

from __future__ import annotations

from typing import TYPE_CHECKING

from atif_cli.transcripts import claude, codex, codex_store
from atif_cli.transcripts.model import (
    Compaction,
    DialogueItem,
    Prompt,
    Reply,
    Step,
    SubagentRef,
    Tool,
    ToolCall,
    TranscriptIndex,
    clean_user_text,
    matches_cwd,
)
from atif_converter.domain.codex_history import Boundary, ParentHistory, fork_boundary, messages
from atif_converter.domain.transcript import Gap
from atif_converter.infrastructure.raw_records import physical_records as records

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def preview(agent: str, path: Path, start: int, end: int) -> Iterator[Step]:
    """Decode exactly one physical range, without consulting store metadata or adjoining lines."""
    decode = {"claude-code": claude.items, "codex": codex.items}[agent]
    line = start - 1
    for line, event in enumerate(records(path, start=start, end=end), start):
        for item in decode(event, "root"):
            yield Step(line, None, item)
    if line != end:
        msg = "preview range exceeds available records"
        raise ValueError(msg)


__all__ = [
    "Boundary",
    "Compaction",
    "DialogueItem",
    "Gap",
    "ParentHistory",
    "Prompt",
    "Reply",
    "Step",
    "SubagentRef",
    "Tool",
    "ToolCall",
    "TranscriptIndex",
    "claude",
    "clean_user_text",
    "codex",
    "codex_store",
    "fork_boundary",
    "matches_cwd",
    "messages",
    "preview",
    "records",
]
