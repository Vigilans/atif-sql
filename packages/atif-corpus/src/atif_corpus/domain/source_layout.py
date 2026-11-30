# SPDX-License-Identifier: Apache-2.0

"""Where an agent's transcripts live, as one value object per agent.

Discovery used to be a single hardcoded shape — project directories one level
under the source root, one JSONL per session — because Claude Code was the only
agent. Codex CLI writes nothing like it: rollouts sit three levels deep under
``$CODEX_HOME/sessions/<YYYY>/<MM>/<DD>/`` and the session id is a uuid inside
the FILENAME rather than the whole stem. Both shapes are now described here, as
pure data plus pure functions, so the scanner walks one algorithm and the
per-agent knowledge lives in exactly one place.

Pure module: no filesystem access, no env, no logging. Everything it returns is
derived from a path's TEXT.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePath, PurePosixPath

from atif_corpus.domain.agents import AgentSource

#: A Codex rollout filename: ``rollout-<ts>-<thread-uuid>[_<segment-uuid>].jsonl``,
#: optionally zstd-compressed (``.jsonl.zst``). A continuation segment names the
#: thread it continues and its own segment id; a thread's first rollout names
#: the thread alone. Each uuid is five hyphen-separated groups, and the
#: timestamp takes everything before the thread uuid.
_ROLLOUT_NAME = re.compile(
    r"^rollout-.+-(?P<thread>[^-_/]+(?:-[^-_/]+){4})"
    r"(?:_(?P<segment>[^-_/]+(?:-[^-_/]+){4}))?\.jsonl(?P<zst>\.zst)?$"
)


@dataclass(frozen=True, slots=True)
class RolloutName:
    """What a Codex rollout filename says about the rollout it holds."""

    #: The thread the rollout belongs to: a continuation segment and the
    #: thread's first rollout carry the same one.
    thread_id: str
    #: The id ``history_base.thread_id`` refers to: the segment id for a
    #: continuation, the thread id for the thread's first rollout.
    rollout_id: str
    #: Whether the file is the zstd-compressed ``.jsonl.zst`` form.
    compressed: bool


def parse_rollout_name(name: str) -> RolloutName | None:
    """The thread and rollout ids a rollout filename carries, or ``None`` for any other name."""
    match = _ROLLOUT_NAME.match(name)
    if match is None:
        return None
    thread_id = match.group("thread")
    return RolloutName(
        thread_id=thread_id,
        rollout_id=match.group("segment") or thread_id,
        compressed=match.group("zst") is not None,
    )


def rollout_thread_id(path: str) -> str | None:
    """The thread id of the rollout file at ``path``, or ``None`` when it is not one."""
    parsed = parse_rollout_name(PurePath(path).name)
    return None if parsed is None else parsed.thread_id


@dataclass(frozen=True, slots=True)
class SourceLayout:
    """How one agent's transcripts are arranged under a source root.

    ``transcript_depth`` is how many directory levels sit between the source
    root and a transcript file: 1 for Claude Code (``<project>/<session>.jsonl``)
    and 3 for Codex (``<YYYY>/<MM>/<DD>/rollout-*.jsonl[.zst]``). The scanner descends
    exactly that many levels, listing each one explicitly, which is what keeps a
    directory it could not OPEN distinguishable from an empty one at every level
    rather than only at the first.

    ``has_side_files`` says whether a session can own a sibling directory of
    additional transcripts. Claude Code sessions do (subagent and workflow
    side-files, which the watermark must notice). A Codex session's other
    rollouts (continuation segments and spawned sub-agent threads) sit beside
    its first rollout in the date tree instead, and the scanner groups them by
    the ids they record.
    """

    agent: AgentSource
    transcript_depth: int
    has_side_files: bool = False

    database_name: str | None = None

    def accepts_directory(self, name: str, depth: int) -> bool:
        """Which directory names at this zero-based depth can contain transcripts."""
        if self.agent is AgentSource.COPILOT and depth == 0:
            return name == "session-state"
        if self.agent is AgentSource.OPENCLAW and depth == 1:
            return name == "sessions"
        if self.agent is AgentSource.PI:
            return name.startswith("--") and name.endswith("--")
        return True

    def is_transcript(self, name: str) -> bool:
        """Whether a filename in a transcript directory is one of this agent's."""
        if self.agent is AgentSource.CODEX:
            return parse_rollout_name(name) is not None
        if self.agent is AgentSource.COPILOT:
            return name == "events.jsonl"
        return self.agent is not AgentSource.HERMES and name.endswith(".jsonl")

    def session_id(self, name: str, *, parent: str = "") -> str | None:
        """The session id a transcript filename carries, or ``None`` if it carries none.

        Claude Code names the file after the session, so the stem IS the id.
        Codex prefixes a timestamp, so the id is the filename's thread uuid —
        and a name whose shape does not yield one is not a session this layout
        can materialize, which the caller must skip rather than guess at. A
        spawned sub-agent thread's rollout carries its own thread id here; the
        scanner files it under its root session from the ids it records.
        """
        if not self.is_transcript(name):
            return None
        if self.agent is AgentSource.CODEX:
            parsed = parse_rollout_name(name)
            return None if parsed is None else parsed.thread_id
        if self.agent is AgentSource.COPILOT:
            return parent or None
        return name.removesuffix(".jsonl") or None

    def session_from_watermark_path(self, source_root: str, path: str) -> tuple[str, str] | None:
        """``(session_id, main transcript path)`` for a recorded watermark path.

        Used when a directory could not be LISTED: nothing was discovered
        there, so the watermark is the only record of which sessions lived
        inside it, and each recorded path must resolve back to a session id
        WITHOUT touching the filesystem.

        Returns ``None`` when the path is not under ``source_root`` or its shape
        does not name a session.
        """
        root = PurePosixPath(source_root) if source_root.startswith("/") else PurePath(source_root)
        try:
            segments = type(root)(path).relative_to(root).parts
        except ValueError:
            return None
        if self.database_name is not None and (
            segments[:1] == (self.database_name,) or self.agent is AgentSource.HERMES
        ):
            # Database stamps use <db>/<id>. Physical fallback marks append the DB or WAL name.
            directory = root
            if segments and segments[0] == self.database_name:
                directory /= self.database_name
                segments = segments[1:]
            if segments and segments[1:] in {(), (directory.name,), (f"{directory.name}-wal",)}:
                return segments[0], str(directory / segments[0])
        depth = 0 if self.agent is AgentSource.PI and len(segments) == 1 else self.transcript_depth
        if len(segments) <= depth:
            return None
        parts = segments[: depth + 1]
        entry = parts[-1]
        if self.has_side_files:
            # A side file under <project>/<id>/ belongs to <project>/<id>.jsonl.
            session_id = entry.removesuffix(".jsonl")
            main = root.joinpath(*parts[:-1], f"{session_id}.jsonl")
        else:
            main = root.joinpath(*parts)
            session_id = self.session_id(entry, parent=main.parent.name)
        return (session_id, str(main)) if session_id else None


#: Claude Code: `<source_root>/<project>/<session>.jsonl` plus a side-file tree
#: under `<source_root>/<project>/<session>/`.
CLAUDE_CODE_LAYOUT = SourceLayout(
    agent=AgentSource.CLAUDE_CODE,
    transcript_depth=1,
    has_side_files=True,
)

#: Codex CLI: `<source_root>/<YYYY>/<MM>/<DD>/rollout-<ts>-<uuid>[_<segment>].jsonl[.zst]`,
#: one or more rollouts per session and no side-files.
CODEX_LAYOUT = SourceLayout(
    agent=AgentSource.CODEX,
    transcript_depth=3,
    has_side_files=False,
)

_LAYOUTS: dict[AgentSource, SourceLayout] = {
    AgentSource.CLAUDE_CODE: CLAUDE_CODE_LAYOUT,
    AgentSource.CODEX: CODEX_LAYOUT,
    AgentSource.COPILOT: SourceLayout(AgentSource.COPILOT, 2, database_name="session-store.db"),
    AgentSource.HERMES: SourceLayout(AgentSource.HERMES, 0, database_name="state.db"),
    AgentSource.OPENCLAW: SourceLayout(AgentSource.OPENCLAW, 2),
    AgentSource.PI: SourceLayout(AgentSource.PI, 1),
}


def layout_for(agent: AgentSource) -> SourceLayout:
    """The layout for ``agent``.

    Every :class:`~atif_corpus.domain.agents.AgentSource` member has one, and
    the lookup raises rather than defaulting: a new agent added to the enum
    without a layout must fail loudly at the first scan instead of silently
    scanning with Claude Code's shape and reporting an empty corpus.
    """
    try:
        return _LAYOUTS[agent]
    except KeyError as exc:  # pragma: no cover — unreachable while the enum is closed
        msg = f"no source layout declared for agent {agent!r}"
        raise ValueError(msg) from exc
