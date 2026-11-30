# SPDX-License-Identifier: Apache-2.0

"""atif-embed's ``LakeStepsPort``, implemented over atif-duck's lake.

atif-embed and atif-duck may not import each other, so the composition root
joins them: :class:`DuckLakeSteps` opens the corpus's steps through
:func:`atif_duck.infrastructure.lake_steps.open_lake_steps` and hands them to
atif-embed in the port's own types. Imported only inside command bodies, so
the fast paths never load DuckDB.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

from loguru import logger

from atif_embed.domain.ports import LakePosition

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from types import TracebackType

    from atif_corpus.infrastructure.settings import CorpusSettings
    from atif_duck.infrastructure.lake import LakeLayout
    from atif_duck.infrastructure.lake_steps import LakeSteps
    from atif_embed.infrastructure.settings import EmbedSettings


@dataclass(slots=True)
class _Snapshot:
    """One open :class:`~atif_duck.infrastructure.lake_steps.LakeSteps`, in the port's types."""

    steps: LakeSteps

    @property
    def position(self) -> LakePosition:
        return LakePosition(lineage=self.steps.lineage, snapshot_id=self.steps.snapshot_id)

    def can_read_changes_since(self, since: LakePosition) -> bool:
        return since.lineage == self.steps.lineage and self.steps.can_read_changes_since(
            since.snapshot_id
        )

    def step_texts(
        self, *, min_chars: int, changed_since: LakePosition | None
    ) -> Iterator[tuple[str, str]]:
        since = None if changed_since is None else changed_since.snapshot_id
        return self.steps.step_texts(min_chars=min_chars, since_snapshot=since)

    def step_keys(self) -> frozenset[str]:
        return self.steps.step_keys()

    def close(self) -> None:
        self.steps.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class DuckLakeSteps:
    """``LakeStepsPort`` over the lake at ``layout``."""

    layout: LakeLayout
    memory_limit_bytes: int | None = None
    index_agent: str | None = None

    def open_steps(self, corpus_root: Path) -> _Snapshot | None:
        """The corpus's steps at the published snapshot, or ``None`` (reason logged) to fall back."""
        from atif_duck.infrastructure.lake_steps import LakeSteps, open_lake_steps

        opened = open_lake_steps(
            self.layout,
            corpus_root,
            memory_limit_bytes=self.memory_limit_bytes,
            index=self.index_agent is not None,
            index_agent=self.index_agent,
        )
        if not isinstance(opened, LakeSteps):
            if self.index_agent is not None:
                from atif_embed.domain.errors import DomainError

                raise DomainError(opened.reason)
            logger.info("embed: {}; reading the per-session artifacts instead", opened.reason)
            return None
        return _Snapshot(opened)


def lake_steps_port() -> DuckLakeSteps:
    """The port over the lake ``ATIF_SQL_LAKE_ROOT`` names, capped like ``query``."""
    from atif_cli.app import query_memory_limit_bytes
    from atif_duck.infrastructure.lake import LakeLayout
    from atif_duck.infrastructure.lake_settings import LakeSettings

    return DuckLakeSteps(
        layout=LakeLayout(LakeSettings().lake_root),
        memory_limit_bytes=query_memory_limit_bytes(),
    )


@dataclass(frozen=True, slots=True)
class EmbedTarget:
    """A registered corpus and the lake that supplies its embedding inputs."""

    corpus_root: Path
    lake: DuckLakeSteps | None

    def store_uri(self, settings: EmbedSettings) -> Path:
        """Resolve this partition’s provider-specific store."""
        return settings.resolve_lance_uri(self.corpus_root)

    def backfill(
        self, settings: EmbedSettings, *, limit: int | None, dry_run: bool
    ) -> dict[str, Any]:
        """Embed from the corpus into its selected store and return the CLI report."""
        import asyncio

        from atif_embed.application.embed import run_backfill
        from atif_embed.infrastructure.corpus_text_rows import DuckDbTextRows
        from atif_embed.infrastructure.lake_text_rows import LAKE_WATERMARK_FILE, LakeTextRows

        uri = self.store_uri(settings)
        fallback = DuckDbTextRows()
        rows = (
            LakeTextRows(
                lake=self.lake, watermark_path=uri / LAKE_WATERMARK_FILE, fallback=fallback
            )
            if self.lake
            else fallback
        )
        result = asyncio.run(
            run_backfill(
                corpus_root=self.corpus_root,
                settings=settings.model_copy(update={"lance_uri": uri}),
                text_rows=rows,
                limit=limit,
                dry_run=dry_run,
            )
        )
        if isinstance(result, dict):
            return result
        return {"pipeline": "embed", "rows_processed": result, "dry_run": False}


def embed_targets(
    settings: CorpusSettings, *, explicit: bool, lake: bool, all_agents: bool
) -> list[EmbedTarget]:
    """Prefer durable artifacts and use indexed partitions for the remaining roots."""
    from atif_cli.index import index_root
    from atif_cli.lake import discover_corpora
    from atif_duck.infrastructure.lake import LakeLayout, registered_corpora
    from atif_duck.infrastructure.lake_settings import LakeSettings
    from atif_embed.domain.errors import DomainError

    root = settings.corpus_root
    durable = lake_steps_port() if lake else None
    target = EmbedTarget(root, durable)
    if not all_agents and (explicit or any(p.is_dir() for p in (root / "sessions").glob("*"))):
        return [target]
    lake_settings = LakeSettings()
    layout = LakeLayout(lake_settings.lake_root)
    registered = registered_corpora(layout) if lake else {}
    if not all_agents and any(c.root == root.resolve() for c in registered.values()):
        return [target]
    found = {}
    if all_agents:
        found = {c.name: EmbedTarget(c.root, durable) for c in registered.values()}
        for c in discover_corpora(layout, lake_settings, None):
            if any(p.is_dir() for p in (c.root / "sessions").glob("*")):
                found[c.name] = EmbedTarget(c.root, durable)
    index = LakeLayout(index_root() / "lake")
    indexed = list(registered_corpora(index).values())
    if not all_agents:
        indexed = [c for c in indexed if c.agent == settings.agent.value]
        indexed = [c for c in indexed if c.name == root.name] or indexed
    for c in indexed:
        if c.name in found:
            continue
        if not lake:
            if not all_agents:
                msg = "the selected corpus is a pointer index and requires --lake"
                raise DomainError(msg)
            continue
        found[c.name] = EmbedTarget(
            c.root, DuckLakeSteps(index, durable.memory_limit_bytes if durable else None, c.agent)
        )
    return sorted(found.values(), key=lambda t: t.corpus_root) if all_agents or found else [target]


def auto_embed_index(root: Path, configs: list[CorpusSettings]) -> None:
    """Catch up previously populated stores after explicit index publication."""
    import os

    from atif_cli.app import query_memory_limit_bytes
    from atif_duck.infrastructure.lake import LakeLayout
    from atif_embed.infrastructure.lake_text_rows import (
        LAKE_WATERMARK_FILE,
        read_watermark,
        watermark_position,
    )
    from atif_embed.infrastructure.settings import EmbedSettings

    try:
        limit = int(os.environ.get("ATIF_SQL_INDEX_EMBED_LIMIT", "500"))
        if limit <= 0:
            return
        settings = EmbedSettings()
    except ValueError:
        logger.warning(
            "index: skipping embedding; check embedding settings and ATIF_SQL_INDEX_EMBED_LIMIT"
        )
        return
    for config in configs:
        try:
            lake = DuckLakeSteps(
                LakeLayout(root / "lake"), query_memory_limit_bytes(), config.agent.value
            )
            target = EmbedTarget(config.corpus_root, lake)
            uri = target.store_uri(settings)
            if (
                not (uri / "embeddings.lance").is_dir()
                or not (config.corpus_root / "index_state.json").is_file()
            ):
                continue
            snapshot = lake.open_steps(config.corpus_root)
            if snapshot is None:
                continue
            with snapshot:
                if snapshot.position == watermark_position(
                    read_watermark(uri / LAKE_WATERMARK_FILE)
                ):
                    continue
            target.backfill(settings, limit=limit, dry_run=False)
        except Exception as exc:  # noqa: BLE001 - embedding failures do not undo index publication
            logger.warning("index: embedding {} failed: {}", config.corpus_root.name, exc)
