# SPDX-License-Identifier: Apache-2.0

"""A dialogue index whose coordinates survive filtering, bundling and continuation joins."""

from __future__ import annotations

import ntpath
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from atif_analytics.domain.authorship import step_author, strip_injected_context
from atif_converter.domain.codex_history import Boundary
from atif_converter.domain.transcript import Gap

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class Prompt:
    """User-side input, including a delivery to a child agent."""

    text: str
    author: str = "human"


@dataclass(frozen=True, slots=True)
class Reply:
    """Agent text, retaining a phase if the source supplied one."""

    text: str
    phase: str | None = None


@dataclass(frozen=True, slots=True)
class Tool:
    """An activity boundary in the original block order."""

    name: str
    tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class Compaction:
    """A context compaction boundary."""


type DialogueItem = Prompt | Reply | Tool | Gap | Compaction


@dataclass(frozen=True, slots=True)
class Step:
    """One dialogue item in a physical file. Several blocks can share one line."""

    line: int
    cwd: str | None
    item: DialogueItem


@dataclass(slots=True)
class ToolCall:
    """A tool invocation and its result, indexed by tool_call_id within a file."""

    tool_call_id: str
    name: str | None = None
    lines: tuple[int, ...] = ()
    result_lines: tuple[int, ...] = ()

    @property
    def line(self) -> int | None:
        """First observed invocation, including when history later replays this call."""
        return self.lines[0] if self.lines else None

    @property
    def result_line(self) -> int | None:
        """First observed result, which can exist even when the invocation is absent."""
        return self.result_lines[0] if self.result_lines else None


@dataclass(frozen=True, slots=True)
class SubagentRef:
    """A structured launch or wait edge. The tool call supplies the physical positions."""

    agent_id: str
    tool_call_id: str
    link_source: str


@dataclass(slots=True)
class TranscriptIndex:
    """One physical stream. A probe retains metadata and links without retaining the dialogue."""

    path: Path
    end_line: int = 0
    cwd: str | None = None
    git_branch: str | None = None
    has_reply: bool = False
    requires_verification: bool = False
    history_base: dict[str, object] | None = None
    forked_from_id: str | None = None
    forked_from_ordinal_exclusive: int | None = None
    boundary: Boundary | Gap | None = None
    steps: list[Step] = field(default_factory=list)
    tool_calls: dict[str, ToolCall] = field(default_factory=dict)
    subagent_refs: list[SubagentRef] = field(default_factory=list)

    def add_call(self, call_id: str, name: str, line: int) -> None:
        """Bind a call site, including a call for which a result was observed first."""
        call = self.tool_calls.setdefault(call_id, ToolCall(call_id))
        if not call.lines:
            call.name = name
        if not call.lines or call.lines[-1] != line:
            call.lines += (line,)

    def add_result(self, call_id: str, line: int) -> ToolCall:
        """A single record can supply both a tool result and explicit spawn evidence."""
        call = self.tool_calls.setdefault(call_id, ToolCall(call_id))
        if not call.result_lines or call.result_lines[-1] != line:
            call.result_lines += (line,)
        return call

    def link(self, agent_id: str, call_id: str, source: str) -> None:
        """Record each call-to-agent edge once, preferring the first explicit evidence."""
        if call_id not in self.tool_calls:
            return
        if not any(
            r.agent_id == agent_id and r.tool_call_id == call_id for r in self.subagent_refs
        ):
            self.subagent_refs.append(SubagentRef(agent_id, call_id, source))

    def items(self, start: int, end: int) -> Iterator[tuple[int, str | None, DialogueItem]]:
        """Read a closed physical interval, preserving same-line block order."""
        for step in self.steps:
            if start <= step.line <= end:
                yield step.line, step.cwd, step.item


def clean_user_text(raw: str) -> str:
    """Return user text after removing paired harness context and whole-message injections."""
    text = strip_injected_context(raw)
    return text if step_author("user", text) == "human" else ""


def prompt(raw: str, *, child: bool) -> Iterator[Prompt]:
    """Keep human prompts and child follow-ups under distinct author labels."""
    text = strip_injected_context(raw)
    author = step_author("user", text, is_sidechain=child)
    if author in ("human", "queued_command"):
        yield Prompt(text, author)


def _strip_windows_extended_prefix(path: str) -> str:
    """Drop Win32 verbatim prefixes before Windows drive checks."""
    if path.startswith(("\\\\?\\UNC\\", "\\\\?\\unc\\")):
        return "\\\\" + path[8:]
    if path.startswith("\\\\?\\"):
        return path[4:]
    return path


def matches_cwd(cwd: str | None, roots: Sequence[str]) -> bool:
    """Compare recorded paths in their own OS syntax, even when reading a mounted store."""
    if not roots:
        return True
    if not cwd:
        return False
    norm_cwd = _strip_windows_extended_prefix(cwd)
    for root in roots:
        norm_root = _strip_windows_extended_prefix(root)
        if ntpath.splitdrive(norm_root)[0]:
            base = ntpath.normcase(ntpath.normpath(norm_root)).rstrip("\\")
            path = ntpath.normcase(ntpath.normpath(norm_cwd))
            if path == base or path.startswith(base + "\\"):
                return True
        else:
            base = root.rstrip("/")
            if cwd.rstrip("/") == base or cwd.startswith(base + "/"):
                return True
    return False
