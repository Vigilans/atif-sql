# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001 - packages/ groups independent distributions.

"""Keep package tests independent of the operator's atif-sql configuration."""

from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session", autouse=True)
def isolated_config_home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Let tests opt in to TOML settings with a temporary config file."""
    with pytest.MonkeyPatch.context() as env:
        env.delenv("ATIF_SQL_CONFIG", raising=False)
        env.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("config-home")))
        yield
