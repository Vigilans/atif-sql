# SPDX-License-Identifier: Apache-2.0

"""Runtime configuration for atif-embed.

``ATIF_SQL_EMBED_PROVIDER`` selects Cohere Embed v4 on Bedrock (the default),
EmbeddingGemma 2 on this machine, or an OpenAI-compatible HTTP endpoint.
Each provider has its own default store under the corpus root. A provider
name selects a dedicated store for one deployment.

Settings resolve the store and its expected identity offline, including
for read-only commands that never construct an embedder.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Self, override
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    SettingsError,
    TomlConfigSettingsSource,
)

MAX_OPENAI_DIMENSION = 8192

#: Matryoshka widths each provider can emit. Cohere Embed v4 takes these four
#: as ``output_dimension``; EmbeddingGemma 2 is trained for 768 natively and
#: for truncation to the other three (re-normalized after truncating).
PROVIDER_DIMENSIONS: dict[str, tuple[int, ...]] = {
    "cohere": (256, 512, 1024, 1536),
    "gemma": (768, 512, 256, 128),
}

#: Width a provider emits when ``output_dimension`` is unset.
DEFAULT_DIMENSION: dict[str, int] = {"cohere": 1024, "gemma": 768}

#: Store directory under the corpus root, per provider. Cohere keeps the name
#: every existing store already has.
STORE_DIRNAME: dict[str, str] = {
    "cohere": "embeddings_lance",
    "gemma": "embeddings_lance_gemma",
    "openai": "embeddings_lance_openai",
}


class EmbedSettings(BaseSettings, hide_input_in_errors=True):
    """Env-driven settings for the embedding pipeline."""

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
        """Read [embed] below the environment and .env when file settings are enabled."""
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
                settings_cls, toml_file=path, toml_table_header=("embed",)
            )
        except KeyError:  # The file can configure other packages only.
            toml = TomlConfigSettingsSource(settings_cls, toml_file=None)
        except (OSError, ValueError, AttributeError) as exc:
            msg = f"could not read [embed] settings from {path}: expected a TOML table in a readable TOML file"
            raise SettingsError(msg) from exc
        return *sources, toml, file_secret_settings

    #: Select the backend for both corpus and query vectors so they share
    #: the same embedding space.
    embed_provider: Literal["cohere", "gemma", "openai"] = "cohere"
    embed_provider_name: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    #: Cohere Embed v4 global CRIS profile on bedrock-runtime.
    embed_model_id: str = "global.cohere.embed-v4:0"
    #: Matryoshka output width; ``None`` takes the provider's default (1024
    #: for Cohere, 768 for Gemma). An ``int`` checked against the provider's
    #: widths rather than a ``Literal``, because pydantic refuses the string
    #: an environment variable carries for an integer ``Literal``.
    output_dimension: int | None = Field(default=None, ge=1, le=MAX_OPENAI_DIMENSION)
    #: Cohere document storage type. int8 documents + float queries is the
    #: adapter's asymmetry: docs are float-widened on the way out for the
    #: FLOAT[dim] Lance column, queries always embed as float for the distance
    #: math.
    embedding_type: Literal["int8", "float", "uint8", "binary", "ubinary"] = "int8"
    #: Max texts per invoke_model call (Cohere Embed v4 batch ceiling).
    batch_size: int = 96
    #: Concurrent Bedrock batches. 8 × batch 96 ran without throttling in
    #: testing — Cohere's TPM bucket is the binding constraint.
    embed_concurrency: int = 8
    #: AWS region for the bedrock-runtime client.
    region: str = "us-east-1"
    #: Hugging Face repository of the local model, also the identity stamped
    #: on every row it writes.
    gemma_model_id: str = "google/embeddinggemma-2"
    #: Repository commit the local model loads, pinned so a later upload under
    #: the same name cannot change the vectors a store already holds.
    gemma_revision: str = "914f7f89142e33e77833254d9c9b90c3cef7303b"
    #: Where the local model runs; ``auto`` takes CUDA, then Apple MPS, then CPU.
    gemma_device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    #: Texts per local forward pass. Peak memory grows with it times the
    #: longest text in the batch.
    gemma_batch_size: int = Field(default=32, ge=1)
    #: Local Lance store directory. ``None`` (the default) resolves per corpus
    #: and per provider via :meth:`resolve_lance_uri` — one vector store per
    #: corpus, so re-pointing the source root never mixes two corpora's
    #: vectors (the corpus-scoping rule). ``ATIF_SQL_HNSW_METRIC``, which
    #: picked the metric of a vector index embed no longer builds, is ignored
    #: like any other unknown key (``extra="ignore"``).
    lance_uri: Path | None = None

    openai_base_url: str = Field(default="https://api.openai.com/v1", repr=False)
    openai_model_id: str = "text-embedding-3-small"
    openai_api_key: SecretStr | None = None
    openai_batch_size: int = Field(default=64, ge=1)
    openai_timeout_seconds: float = Field(default=60.0, gt=0, allow_inf_nan=False)

    @field_validator("openai_api_key")
    @classmethod
    def _api_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        raw = value.get_secret_value()
        # Fold an empty env/.env entry to None so the transport omits Authorization.
        if not raw:
            return None
        # Reject whitespace, CRLF, and non-ASCII here: http.client.putheader
        # echoes the raw header value in its exception when encoding or syntax fails.
        if any(not ("\x21" <= c <= "\x7e") for c in raw):
            msg = "ATIF_SQL_OPENAI_API_KEY must contain only visible ASCII characters"
            raise ValueError(msg)
        return value

    @field_validator("openai_base_url")
    @classmethod
    def _base_url(cls, value: str) -> str:
        _validate_openai_base(value)
        return value.rstrip("/")

    @field_validator("openai_model_id")
    @classmethod
    def _model_id(cls, value: str) -> str:
        if not value.strip():
            msg = "ATIF_SQL_OPENAI_MODEL_ID must be non-empty"
            raise ValueError(msg)
        return value.strip()

    @model_validator(mode="after")
    def _width_fits_provider(self) -> Self:
        """Refuse a width the selected provider cannot emit."""
        allowed = PROVIDER_DIMENSIONS.get(self.embed_provider, ())
        if allowed and self.output_dimension is not None and self.output_dimension not in allowed:
            msg = (
                f"ATIF_SQL_OUTPUT_DIMENSION={self.output_dimension} is not a width the "
                f"{self.embed_provider} provider emits; use one of {list(allowed)} "
                f"or leave it unset for {DEFAULT_DIMENSION[self.embed_provider]}"
            )
            raise ValueError(msg)
        if self.embed_provider == "openai" and self.embed_concurrency < 1:
            msg = "ATIF_SQL_EMBED_CONCURRENCY must be positive for openai"
            raise ValueError(msg)
        return self

    @property
    def embedding_dim(self) -> int | None:
        """The vector width the selected provider writes and queries."""
        if self.output_dimension is None:
            return DEFAULT_DIMENSION.get(self.embed_provider)
        return int(self.output_dimension)

    @property
    def active_model_id(self) -> str:
        """The model identity the selected provider stamps on every row."""
        if self.embed_provider == "openai":
            return f"openai:{self.openai_model_id}"
        return self.gemma_model_id if self.embed_provider == "gemma" else self.embed_model_id

    @property
    def active_batch_size(self) -> int:
        """Texts per call. OpenAI and Gemma each have a provider-prefixed batch size."""
        return int(getattr(self, f"{self.embed_provider}_batch_size", self.batch_size))

    @property
    def active_concurrency(self) -> int:
        """Batches in flight at once; the local model runs one at a time."""
        return 1 if self.embed_provider == "gemma" else self.embed_concurrency

    def resolve_lance_uri(self, corpus_root: Path) -> Path:
        """Effective Lance dataset directory for ``corpus_root``."""
        if self.embed_provider_name is not None:
            return self.lance_uri or corpus_root / f"embeddings_lance_{self.embed_provider_name}"
        return self.lance_uri or corpus_root / STORE_DIRNAME[self.embed_provider]

    def expected_embedding_identity(self) -> tuple[str, int | None]:
        """Return ``(model_id, dim)`` without building the embedder.

        Dependency-free identity for the fail-loud store guard: callers that
        only need to BIND the store (e.g. the search path) can enforce the
        provider stamp without importing boto3 or torch.
        """
        return (self.active_model_id, self.embedding_dim)


def _validate_openai_base(base: str) -> None:
    msg = (
        "OpenAI base URL must use HTTP(S) with a valid host/port "
        "and contain no credentials, query, or fragment"
    )
    authority = base.partition("://")[2].partition("/")[0]
    if "?" in base or "#" in base or "@" in authority or any(c.isspace() for c in base):
        raise ValueError(msg)
    try:
        parts = urlsplit(base)
        port = parts.port  # Rejects non-numeric ports and values outside 0..65535.
    except ValueError:
        raise ValueError(msg) from None
    if parts.scheme not in {"http", "https"} or not parts.hostname or port == 0:
        raise ValueError(msg)


__all__ = [
    "DEFAULT_DIMENSION",
    "PROVIDER_DIMENSIONS",
    "STORE_DIRNAME",
    "EmbedSettings",
]
