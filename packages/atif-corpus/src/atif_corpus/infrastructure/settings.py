# SPDX-License-Identifier: Apache-2.0

"""Runtime configuration for atif-corpus.

Pydantic v2 ``BaseSettings`` populated from env vars prefixed with
``ATIF_SQL_`` (workspace convention). Reading process env is I/O, so this
lives in ``infrastructure`` and never in ``domain``. Every ``_default_*()``
factory reads env at CALL time — not import time — so tests and long-lived
processes that re-point ``CLAUDE_CONFIG_DIR`` observe the new value without
a module reload.

TWO AGENTS, TWO DEFAULT ROOTS. ``agent`` selects which pair of defaults the
unset roots take: ``<CLAUDE_CONFIG_DIR>/projects`` for Claude Code,
``<CODEX_HOME>/sessions`` for Codex, each with its own slugged corpus root so
one agent's corpus can never overwrite the other's. An EXPLICIT root — passed
in or set in the env — always wins over the agent default, which is what keeps
``ATIF_SQL_SOURCE_ROOT`` meaning exactly what it meant before Codex existed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import override

from pydantic import Field, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    SettingsError,
    TomlConfigSettingsSource,
)

from atif_corpus.domain.agents import DEFAULT_AGENT, AgentSource
from atif_corpus.domain.slug import corpus_slug


def _claude_config_root() -> str:
    """Return Claude Code's config-dir root, honoring ``CLAUDE_CONFIG_DIR``."""
    return str(Path(os.environ.get("CLAUDE_CONFIG_DIR", "~/.claude")).expanduser())


def _default_source_root() -> Path:
    """Root directory holding per-project session transcript directories."""
    return Path(_claude_config_root()) / "projects"


def _codex_config_root() -> str:
    """Return Codex CLI's config-dir root, honoring ``CODEX_HOME``.

    ``CODEX_HOME`` is Codex's own variable, not one this workspace invents, so
    a user who already re-points Codex gets their rollouts discovered with no
    extra configuration.
    """
    return str(Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser())


def _default_codex_source_root() -> Path:
    """Root directory holding Codex's per-day rollout directories."""
    return Path(_codex_config_root()) / "sessions"


def agent_source_root(agent: AgentSource) -> Path:
    """The agent's native transcript directory, honoring its own configuration home."""
    return _default_codex_source_root() if agent is AgentSource.CODEX else _default_source_root()


def _corpus_root_for(source_root: Path) -> Path:
    """Materialized corpus root: ``~/.atif-sql/corpus/<slug of source root>``.

    Slugging the SOURCE root (not a fixed name) keeps corpora for different
    inputs separate: re-pointing ``CLAUDE_CONFIG_DIR``, or switching agents,
    must never overwrite another corpus's artifacts.
    """
    return Path.home() / ".atif-sql" / "corpus" / corpus_slug(source_root)


def _default_corpus_root() -> Path:
    """The Claude Code corpus root — the default when no agent is named."""
    return _corpus_root_for(_default_source_root())


#: Ceiling on the default pool size. Conversion is CPU-bound and the corpus
#: filesystem takes the writes, so past this the pool stops earning its
#: process starts; an operator who has measured otherwise sets the env var.
MAX_DEFAULT_MATERIALIZE_WORKERS = 8


def default_materialize_workers() -> int:
    """``min(8, cpu_count)`` — the pool size a bare ``materialize`` uses.

    Read at CALL time like every other default here. ``os.cpu_count()`` can
    answer ``None`` on an exotic platform, which reads as one worker: the
    inline path, never a pool of nothing.
    """
    return max(1, min(MAX_DEFAULT_MATERIALIZE_WORKERS, os.cpu_count() or 1))


class CorpusSettings(BaseSettings):
    """Env-driven settings for corpus materialization."""

    model_config = SettingsConfigDict(
        env_prefix="ATIF_SQL_",
        env_file=".env",
        extra="ignore",
    )

    @classmethod
    @override
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Read [corpus] below the environment and .env when file settings are enabled."""
        sources = (init_settings, env_settings, dotenv_settings)
        if getattr(dotenv_settings, "env_file", None) is None:
            return *sources, file_secret_settings
        explicit = os.environ.get("ATIF_SQL_CONFIG")
        config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        path = Path(explicit).expanduser() if explicit else config_home / "atif-sql" / "config.toml"
        if explicit and not path.is_file():
            msg = f"ATIF_SQL_CONFIG does not name a readable file: {path}"
            raise SettingsError(msg)
        try:
            toml = TomlConfigSettingsSource(
                settings_cls, toml_file=path, toml_table_header=("corpus",)
            )
        except KeyError:  # The file can configure other packages only.
            toml = TomlConfigSettingsSource(settings_cls, toml_file=None)
        except (OSError, ValueError, AttributeError) as exc:
            msg = f"could not read [corpus] settings from {path}: expected a TOML table in a readable TOML file"
            raise SettingsError(msg) from exc
        return *sources, toml, file_secret_settings

    #: Which agent's transcripts this corpus holds (``ATIF_SQL_AGENT``).
    agent: AgentSource = DEFAULT_AGENT
    #: Where raw transcripts live: ``<config>/projects`` for Claude Code,
    #: ``<CODEX_HOME>/sessions`` for Codex.
    source_root: Path = Field(default_factory=_default_source_root)
    #: Where materialized artifacts are written (CONTRACT.md layout root).
    corpus_root: Path = Field(default_factory=_default_corpus_root)
    #: Query and search every registered corpus by default (``ATIF_SQL_ALL_CORPORA``).
    all_corpora: bool = False
    #: Seconds of source silence before a session may (re)materialize.
    quiesce_seconds: int = 300
    #: Processes for a materialize pass's convert+write stage
    #: (``ATIF_SQL_MATERIALIZE_WORKERS``). ``1`` is the inline reference path.
    materialize_workers: int = Field(default_factory=default_materialize_workers, ge=1)
    #: Write a corpus several machines can share (``ATIF_SQL_RELOCATABLE``):
    #: each session records this machine as ``meta.host``.
    relocatable: bool = False

    @model_validator(mode="after")
    def _apply_agent_defaults(self) -> CorpusSettings:
        """Explicit settings include TOML values. Leave only the unset roots to the agent."""
        if self.agent is DEFAULT_AGENT and "source_root" not in self.model_fields_set:
            return self
        source_root = self.source_root
        if "source_root" not in self.model_fields_set:
            source_root = _default_codex_source_root()
            self.source_root = source_root
        if "corpus_root" not in self.model_fields_set:
            self.corpus_root = _corpus_root_for(source_root)
        return self
