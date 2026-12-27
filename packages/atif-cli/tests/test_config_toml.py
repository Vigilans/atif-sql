# SPDX-License-Identifier: Apache-2.0

"""The five independent settings packages share one sectioned file format."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic_settings import BaseSettings

from atif_analytics.infrastructure.settings import AnalyticsSettings
from atif_cli.app import _corpus_settings
from atif_corpus.domain.slug import corpus_slug
from atif_corpus.infrastructure.settings import CorpusSettings
from atif_duck.infrastructure.lake_settings import LakeSettings
from atif_embed.infrastructure.settings import EmbedSettings
from atif_models.infrastructure.settings import LlmSettings


@pytest.mark.parametrize(
    ("settings", "table", "field"),
    [
        (EmbedSettings, "embed", "batch_size"),
        (LlmSettings, "models", "llm_concurrency"),
        (CorpusSettings, "corpus", "quiesce_seconds"),
        (LakeSettings, "lake", "lake_expire_days"),
        (AnalyticsSettings, "analytics", "batch_size"),
    ],
)
def test_table_and_source_precedence(
    settings: type[BaseSettings],
    table: str,
    field: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("ATIF_SQL_CONFIG", "")
    env_key = f"ATIF_SQL_{field.upper()}"
    monkeypatch.delenv(env_key, raising=False)
    config = tmp_path / "atif-sql" / "config.toml"
    config.parent.mkdir()
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / env_key).write_text("1")
    kwargs: dict[str, Any] = {"_secrets_dir": secrets}
    assert getattr(settings(**kwargs), field) == 1
    config.write_text(f"[other]\n{field} = 9\n")
    assert getattr(settings(**kwargs), field) == 1
    config.write_text(f"[{table}]\n{field} = 2\nunknown_key = true\n")
    assert getattr(settings(**kwargs), field) == 2
    override = tmp_path / "custom.toml"
    override.write_text(f"[{table}]\n{field} = 3\n")
    monkeypatch.setenv("ATIF_SQL_CONFIG", str(override))
    assert getattr(settings(**kwargs), field) == 3
    (tmp_path / ".env").write_text(f"{env_key}=4\nATIF_SQL_UNRELATED=true\n")
    assert getattr(settings(**kwargs), field) == 4
    assert getattr(settings(**(kwargs | {"_env_file": None})), field) == 1
    monkeypatch.setenv(env_key, "5")
    assert getattr(settings(**kwargs), field) == 5
    kwargs[field] = 6
    assert getattr(settings(**kwargs), field) == 6


def test_all_corpora_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[corpus]\nall_corpora = true\n")
    monkeypatch.setenv("ATIF_SQL_CONFIG", str(config))
    monkeypatch.delenv("ATIF_SQL_ALL_CORPORA", raising=False)
    assert CorpusSettings().all_corpora
    monkeypatch.setenv("ATIF_SQL_ALL_CORPORA", "false")
    assert not CorpusSettings().all_corpora


def test_agent_roots_from_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "native"))
    monkeypatch.setenv("XDG_CONFIG_HOME", "")
    for key in ("CONFIG", "AGENT", "SOURCE_ROOT", "CORPUS_ROOT"):
        monkeypatch.delenv(f"ATIF_SQL_{key}", raising=False)
    config = tmp_path / ".config" / "atif-sql" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text('[corpus]\nagent = "codex"\n')
    resolved = CorpusSettings()
    assert resolved.agent.value == "codex"
    assert resolved.source_root == tmp_path / "native" / "sessions"
    assert resolved.corpus_root == tmp_path / ".atif-sql" / "corpus" / corpus_slug(
        resolved.source_root
    )
    config.write_text(
        '[corpus]\nagent = "codex"\nsource_root = "configured"\ncorpus_root = "archive"\n'
    )
    assert CorpusSettings().source_root == Path("configured")
    assert _corpus_settings(tmp_path / "another", None).corpus_root == Path("archive")


@pytest.mark.parametrize(
    "contents",
    ["[embed", '[embed]\noutput_dimension = "secret-test-marker"\n', "embed = 4\n", None],
)
def test_cli_config_errors_exit_64(
    contents: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "custom.toml"
    if contents is not None:
        config.write_text(contents)
    monkeypatch.setenv("ATIF_SQL_CONFIG", str(config))
    result = subprocess.run(  # noqa: S603 - the current interpreter with fixed CLI arguments
        [
            sys.executable,
            "-c",
            "from atif_cli.app import main; main()",
            "embed",
            "--dry-run",
            "--no-lake",
            "--corpus-root",
            str(tmp_path),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 64
    assert json.loads(result.stderr)["error"]["kind"] == "invalid_input"
    assert "secret-test-marker" not in result.stderr
