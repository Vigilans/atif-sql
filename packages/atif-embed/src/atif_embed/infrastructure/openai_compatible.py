# SPDX-License-Identifier: Apache-2.0

"""OpenAI-compatible HTTP embeddings for local and hosted models."""

from __future__ import annotations

import asyncio
import json
import math
import os
from array import array
from http.client import HTTPException, IncompleteRead
from typing import TYPE_CHECKING, override
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from loguru import logger
from pydantic import BaseModel, FiniteFloat, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from atif_embed.domain.errors import (
    EmbeddingProviderMismatch,
    EmbeddingProviderUnavailable,
    EmbeddingResponseInvalid,
)
from atif_embed.domain.text_stamp import clip_text
from atif_embed.infrastructure.settings import MAX_OPENAI_DIMENSION

if TYPE_CHECKING:
    from typing import Any

    from atif_embed.infrastructure.settings import EmbedSettings


class _Row(BaseModel):
    index: int
    embedding: list[FiniteFloat]


class _Response(BaseModel):
    data: list[_Row]


class _NoRedirect(HTTPRedirectHandler):
    """Keep corpus text and credentials at the configured endpoint."""

    @override
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, HTTPError):
        return exc.code in {408, 429, 500, 502, 503, 504}
    return isinstance(exc, URLError | TimeoutError | ConnectionError | IncompleteRead)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(max=8),
    retry=retry_if_exception(_transient),
    before_sleep=lambda state: logger.warning(
        "Retrying embeddings after attempt {}", state.attempt_number
    ),
    reraise=True,
)
def _post(settings: EmbedSettings, body: bytes) -> bytes:
    # EmbedSettings validates the base scheme and authority before the adapter is built.
    request = Request(  # noqa: S310  # nosec B310 - validated HTTP(S) base, redirects disabled
        f"{settings.openai_base_url}/embeddings",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    if settings.openai_api_key_env and (token := os.environ.get(settings.openai_api_key_env)):
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with build_opener(_NoRedirect).open(
            request, timeout=settings.openai_timeout_seconds
        ) as response:
            return bytes(response.read())
    except HTTPError as exc:
        exc.close()
        raise


class _InputRejectedError(EmbeddingProviderUnavailable):
    """The endpoint rejected the batch's input or payload size."""


class OpenAICompatibleEmbedder:
    """Embed queries and document batches in one configured remote vector space."""

    def __init__(self, settings: EmbedSettings) -> None:
        self._settings = settings

    @property
    def model_id(self) -> str:
        """Store identity for the configured model."""
        return self._settings.active_model_id

    @property
    def dimension(self) -> int | None:
        """Declared output width, checked on every response."""
        return self._settings.output_dimension

    def _embed(self, texts: list[str]) -> list[list[float]]:
        payload: dict[str, object] = {
            "model": self._settings.openai_model_id,
            "input": [clip_text(text)[0] for text in texts],
            "encoding_format": "float",
        }
        if self.dimension is not None:
            payload["dimensions"] = self.dimension
        try:
            body = _post(self._settings, json.dumps(payload).encode())
        except HTTPError as exc:
            msg = f"OpenAI embeddings request failed with HTTP {exc.code}"
            if exc.code in {400, 413, 422}:
                raise _InputRejectedError(msg) from None
            raise EmbeddingProviderUnavailable(msg) from None
        except (OSError, HTTPException, ValueError) as exc:
            msg = f"OpenAI embeddings request failed ({type(exc).__name__})"
            raise EmbeddingProviderUnavailable(msg) from None
        try:
            rows = _Response.model_validate_json(body, strict=True).data
        except ValidationError:
            msg = "Invalid OpenAI embeddings response: expected indexed, finite numeric vectors"
            raise EmbeddingResponseInvalid(msg) from None
        rows.sort(key=lambda row: row.index)
        if len(rows) != len(texts) or any(row.index != i for i, row in enumerate(rows)):
            msg = "OpenAI response indexes do not cover the input batch"
            raise EmbeddingResponseInvalid(msg)
        width = self.dimension or len(rows[0].embedding)
        if not 1 <= width <= MAX_OPENAI_DIMENSION or any(
            len(row.embedding) != width for row in rows
        ):
            msg = f"OpenAI embedding width outside 1..8192 or inconsistent with dimension {width}"
            raise EmbeddingProviderMismatch(msg)
        for row in rows:
            # Cosine search uses FLOAT[dim]. Check the values after narrowing to that type.
            stored = array("f", row.embedding)
            if not all(map(math.isfinite, stored)) or not any(stored):
                msg = "OpenAI embedding must be finite and nonzero at float32 precision"
                raise EmbeddingResponseInvalid(msg)
        return [row.embedding for row in rows]

    async def embed_documents(self, texts: list[str]) -> list[list[float] | None]:
        """Keep successful batches in input order and leave failed slots for the next run."""
        sem = asyncio.Semaphore(self._settings.active_concurrency)
        size = self._settings.active_batch_size
        vectors: list[list[float] | None] = [None] * len(texts)

        async def embed_batch(start: int, batch: list[str]) -> None:
            try:
                async with sem:
                    vectors[start : start + len(batch)] = await asyncio.to_thread(
                        self._embed, batch
                    )
            except (EmbeddingProviderUnavailable, EmbeddingResponseInvalid) as exc:
                if isinstance(exc, _InputRejectedError) and len(batch) > 1:
                    for offset, text in enumerate(batch):
                        await embed_batch(start + offset, [text])
                else:
                    logger.error("Embedding batch at offset {} failed: {}", start, exc)

        await asyncio.gather(
            *(embed_batch(i, texts[i : i + size]) for i in range(0, len(texts), size))
        )
        if len({len(vector) for vector in vectors if vector is not None}) > 1:
            msg = "OpenAI embedding width changed between batches"
            raise EmbeddingProviderMismatch(msg)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed one query or raise a classified provider error."""
        return self._embed([text])[0]
