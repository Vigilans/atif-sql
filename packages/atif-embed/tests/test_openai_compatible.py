# SPDX-License-Identifier: Apache-2.0

"""OpenAI-compatible embedding through a loopback HTTP server and the real Lance store."""

from __future__ import annotations

import asyncio
import json
import os
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING, Any, override

import pytest
from embed_fixtures import EXPECTED_EMBEDDABLE_UUIDS

from atif_embed.application.embed import embed_query, run_backfill
from atif_embed.domain.errors import (
    EmbeddingProviderMismatch,
    EmbeddingProviderUnavailable,
    EmbeddingResponseInvalid,
)
from atif_embed.domain.text_stamp import MAX_EMBEDDABLE_CHARS
from atif_embed.infrastructure.lance_store import LanceVectorStore
from atif_embed.infrastructure.providers import build_embedder
from atif_embed.infrastructure.settings import EmbedSettings

if TYPE_CHECKING:
    from collections.abc import Iterator


def _settings(**overrides: Any) -> EmbedSettings:
    values: dict[str, Any] = {"embed_provider": "openai", **overrides}
    return EmbedSettings(**values)


@dataclass
class Endpoint:
    base: str = ""
    requests: list[tuple[str, str | None, dict[str, Any]]] = field(default_factory=list)
    replies: deque[tuple[int, bytes]] = field(default_factory=deque)

    def settings(self, **overrides: Any) -> EmbedSettings:
        return _settings(
            **{"openai_base_url": self.base, "openai_model_id": "wemm-embedding-2b", **overrides}
        )


@pytest.fixture(autouse=True)
def clear_embedding_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in tuple(os.environ):
        if name.startswith(("ATIF_SQL_OPENAI_", "ATIF_SQL_EMBED_PROVIDER")) or name in {
            "ATIF_SQL_LANCE_URI",
            "ATIF_SQL_OUTPUT_DIMENSION",
        }:
            monkeypatch.delenv(name)


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[Endpoint]:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    endpoint = Endpoint()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            endpoint.requests.append((self.path, self.headers.get("Authorization"), payload))
            if "over context limit" in payload["input"]:
                status, body = 400, b"input too long"
            elif endpoint.replies:
                status, body = endpoint.replies.popleft()
            else:
                rows = [
                    {"index": i, "embedding": [len(text), 0.5]}
                    for i, text in enumerate(payload["input"])
                ]
                status, body = 200, json.dumps({"data": rows[::-1]}).encode()
            self.send_response(status)
            if body == b"truncated":
                self.send_header("Content-Length", str(len(body) + 1))
            self.end_headers()
            self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        endpoint.base = f"http://127.0.0.1:{server.server_port}/custom/v1"
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield endpoint
        finally:
            server.shutdown()
            thread.join()


def test_offline_identity_from_env_and_explicit_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    explicit = _settings(
        openai_base_url="http://127.0.0.1:8080/v1",
        openai_model_id="org/model",
        output_dimension=2048,
    )
    monkeypatch.setenv("ATIF_SQL_EMBED_PROVIDER", "openai")
    monkeypatch.setenv("ATIF_SQL_OPENAI_BASE_URL", "http://127.0.0.1:8080/v1/")
    monkeypatch.setenv("ATIF_SQL_OPENAI_MODEL_ID", " org/model ")
    monkeypatch.setenv("ATIF_SQL_OUTPUT_DIMENSION", "2048")
    settings = EmbedSettings()
    assert settings.expected_embedding_identity() == explicit.expected_embedding_identity()
    assert settings.openai_base_url == explicit.openai_base_url
    assert settings.openai_model_id == "org/model"
    assert settings.active_model_id == "openai:org/model"
    assert settings.embedding_dim == 2048


@pytest.mark.parametrize(
    "overrides",
    [
        {"openai_base_url": "http://user:secret@host/v1#m"},
        {"openai_base_url": "http://host/v1?key=secret#m"},
        {"openai_base_url": "file:///tmp/model#m"},
        {"openai_base_url": "http://host/v1#"},
        {"embed_provider_name": "../bad"},
        {"embed_provider_name": "Name"},
        {"output_dimension": 0},
        {"output_dimension": 8193},
        {"openai_model_id": " "},
        {"openai_api_key": "bad secret\n"},
    ],
)
def test_invalid_configuration(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError) as info:
        _settings(**overrides)
    assert "secret" not in str(info.value)


@pytest.mark.parametrize(
    "authority", ["user:s3cret-pass@host／bad", "host:abc", "host:70000", "host:0"]
)
def test_invalid_authority_has_credential_safe_error(authority: str) -> None:
    with pytest.raises(ValueError, match="valid host/port") as info:
        _settings(openai_base_url=f"http://{authority}/v1")
    assert authority not in str(info.value)
    assert "s3cret-pass" not in str(info.value)


def test_openai_defaults_and_named_store_paths(tmp_path: Path) -> None:
    settings = _settings()
    assert settings.openai_base_url == "https://api.openai.com/v1"
    assert settings.openai_api_key is None
    assert settings.expected_embedding_identity() == ("openai:text-embedding-3-small", None)
    assert settings.resolve_lance_uri(tmp_path) == tmp_path / "embeddings_lance_openai"
    for provider in ("cohere", "gemma", "openai"):
        named = _settings(embed_provider=provider, embed_provider_name="wemm")
        assert named.resolve_lance_uri(tmp_path) == tmp_path / "embeddings_lance_wemm"
        explicit = _settings(
            embed_provider=provider, embed_provider_name="wemm", lance_uri=tmp_path
        )
        assert explicit.resolve_lance_uri(tmp_path) == tmp_path


def test_wire_batch_order_and_clipping(endpoint: Endpoint) -> None:
    provider = build_embedder(endpoint.settings(openai_batch_size=2))
    long = "x" * (MAX_EMBEDDABLE_CHARS + 1)
    assert asyncio.run(provider.embed_documents(["a", long, "xyz"])) == [
        [1, 0.5],
        [MAX_EMBEDDABLE_CHARS, 0.5],
        [3, 0.5],
    ]
    assert sorted(len(payload["input"]) for _, _, payload in endpoint.requests) == [1, 2]
    for path, auth, payload in endpoint.requests:
        assert path == "/custom/v1/embeddings"
        assert auth is None
        assert payload == {
            "model": "wemm-embedding-2b",
            "input": payload["input"],
            "encoding_format": "float",
        }


def test_query_auth_from_env_and_toml(
    endpoint: Endpoint, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    token = "synthetic-test-value"
    config = tmp_path / "config.toml"
    config.write_text(
        f'[embed]\nembed_provider = "openai"\nopenai_base_url = "{endpoint.base}"\n'
        f'openai_model_id = "wemm-embedding-2b"\nopenai_api_key = "{token}"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("ATIF_SQL_CONFIG", str(config))
    settings = EmbedSettings(output_dimension=2)
    assert embed_query("query", settings=settings) == [5, 0.5]
    _, auth, body = endpoint.requests[-1]
    assert auth == f"Bearer {token}"
    assert body["dimensions"] == 2
    assert token not in repr(settings)
    endpoint.replies.append((401, token.encode()))
    with pytest.raises(EmbeddingProviderUnavailable, match="401") as info:
        embed_query("query", settings=settings)
    assert token not in str(info.value)
    assert len(endpoint.requests) == 2
    override = "env-override-value"
    monkeypatch.setenv("ATIF_SQL_OPENAI_API_KEY", override)
    embed_query("query", settings=EmbedSettings(output_dimension=2))
    assert endpoint.requests[-1][1] == f"Bearer {override}"


@pytest.mark.parametrize("status", [429, 503])
def test_transient_status_retried(endpoint: Endpoint, status: int) -> None:
    endpoint.replies.append((status, b""))
    assert embed_query("q", settings=endpoint.settings()) == [1, 0.5]
    assert len(endpoint.requests) == 2


def test_incomplete_response_retried(endpoint: Endpoint) -> None:
    endpoint.replies.append((200, b"truncated"))
    assert embed_query("q", settings=endpoint.settings()) == [1, 0.5]
    assert len(endpoint.requests) == 2


def test_exhausted_retries_raise_provider_unavailable(endpoint: Endpoint) -> None:
    endpoint.replies.extend([(503, b"")] * 3)
    with pytest.raises(EmbeddingProviderUnavailable, match="503"):
        embed_query("q", settings=endpoint.settings())
    assert len(endpoint.requests) == 3


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b'{"data":[]}',
        b'{"data":[{"index":1,"embedding":[1,2]}]}',
        b'{"data":[{"index":0,"embedding":[1e40,1.0]}]}',
        b'{"data":[{"index":0,"embedding":[0,0]}]}',
        b'{"data":[{"index":0,"embedding":[1e-60,0]}]}',
        b'{"data":[{"index":0,"embedding":[1,NaN]}]}',
    ],
)
def test_invalid_query_response(endpoint: Endpoint, body: bytes) -> None:
    endpoint.replies.append((200, body))
    with pytest.raises(EmbeddingResponseInvalid):
        embed_query("q", settings=endpoint.settings())
    assert len(endpoint.requests) == 1


def test_wrong_width_is_terminal_for_documents_and_queries(endpoint: Endpoint) -> None:
    provider = build_embedder(endpoint.settings(output_dimension=3, openai_batch_size=1))
    with pytest.raises(EmbeddingProviderMismatch, match="dimension 3") as info:
        asyncio.run(provider.embed_documents(["first", "second"]))
    assert info.value.terminal
    with pytest.raises(EmbeddingProviderMismatch, match="dimension 3"):
        provider.embed_query("q")


def test_native_width_must_match_across_document_batches(endpoint: Endpoint) -> None:
    endpoint.replies.extend(
        [
            (200, b'{"data":[{"index":0,"embedding":[1,2]}]}'),
            (200, b'{"data":[{"index":0,"embedding":[3]}]}'),
        ]
    )
    provider = build_embedder(endpoint.settings(openai_batch_size=1, embed_concurrency=1))
    with pytest.raises(EmbeddingProviderMismatch, match="between batches"):
        asyncio.run(provider.embed_documents(["first", "second"]))


def test_input_rejection_recovers_other_texts_in_same_batch(endpoint: Endpoint) -> None:
    texts = ["ok", "over context limit", "also ok"]
    provider = build_embedder(endpoint.settings(openai_batch_size=3, embed_concurrency=1))
    assert asyncio.run(provider.embed_documents(texts)) == [[2, 0.5], None, [7, 0.5]]
    assert [body["input"] for _, _, body in endpoint.requests] == [texts, *([t] for t in texts)]


def test_failed_batches_keep_siblings(endpoint: Endpoint) -> None:
    endpoint.replies.extend(
        [
            (401, b""),
            (200, b'{"data":[{"index":0,"embedding":[1,2]},{"index":0,"embedding":[1,2]}]}'),
        ]
    )
    provider = build_embedder(endpoint.settings(openai_batch_size=2, embed_concurrency=1))
    assert asyncio.run(provider.embed_documents(["a", "b", "c", "d", "last"])) == [
        None,
        None,
        None,
        None,
        [4, 0.5],
    ]


def test_backfill_learns_width_and_checks_existing_store(
    corpus_root: Path, endpoint: Endpoint
) -> None:
    settings = endpoint.settings(embed_provider_name="wemm")
    path = settings.resolve_lance_uri(corpus_root)
    plan = asyncio.run(run_backfill(corpus_root=corpus_root, settings=settings, dry_run=True))
    assert isinstance(plan, dict) and plan["dim"] is None
    assert endpoint.requests == [] and not path.exists()
    assert asyncio.run(run_backfill(corpus_root=corpus_root, settings=settings, limit=1)) == 1
    store = LanceVectorStore(path, dim=None)
    assert store.table_identity() == ("openai:wemm-embedding-2b", 2)
    plan = asyncio.run(
        run_backfill(corpus_root=corpus_root, settings=settings, store=store, dry_run=True)
    )
    assert isinstance(plan, dict) and plan["dim"] == 2
    for overrides in ({"openai_model_id": "other"}, {"output_dimension": 3}):
        other = endpoint.settings(embed_provider_name="wemm", **overrides)
        with pytest.raises(EmbeddingProviderMismatch):
            asyncio.run(run_backfill(corpus_root=corpus_root, settings=other, store=store))
    endpoint.replies.append((200, b'{"data":[{"index":0,"embedding":[1,2,3]}]}'))
    with pytest.raises(EmbeddingProviderMismatch, match="dimension 2"):
        asyncio.run(run_backfill(corpus_root=corpus_root, settings=settings, store=store, limit=1))
    assert store.count_rows() == 1
    assert (
        asyncio.run(run_backfill(corpus_root=corpus_root, settings=settings, store=store))
        == len(EXPECTED_EMBEDDABLE_UUIDS) - 1
    )
    assert all("dimensions" not in body for _, _, body in endpoint.requests)
    store.close()


@pytest.mark.parametrize("width", [0, 8193])
def test_native_query_width_bounds(endpoint: Endpoint, width: int) -> None:
    endpoint.replies.append(
        (200, json.dumps({"data": [{"index": 0, "embedding": [1] * width}]}).encode())
    )
    with pytest.raises(EmbeddingProviderMismatch):
        embed_query("query", settings=endpoint.settings())


def test_optional_authorization_ignores_ambient_openai_env(
    endpoint: Endpoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-host-value")
    embed_query("query", settings=endpoint.settings())
    assert endpoint.requests[-1][1] is None
    embed_query("query", settings=endpoint.settings(openai_api_key=""))
    assert endpoint.requests[-1][1] is None
    monkeypatch.setenv("ATIF_SQL_OPENAI_API_KEY", "")
    embed_query("query", settings=endpoint.settings())
    assert endpoint.requests[-1][1] is None
