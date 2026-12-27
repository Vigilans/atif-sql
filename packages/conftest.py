# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001, S101 - shared pytest fixtures across independent packages.

"""Shared package test isolation and filesystem checks."""

import os
import re
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def isolated_config_home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Let tests opt in to TOML settings with a temporary config file."""
    with pytest.MonkeyPatch.context() as env:
        env.delenv("ATIF_SQL_CONFIG", raising=False)
        env.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("config-home")))
        yield


@pytest.fixture
def assert_private(tmp_path: Path) -> Callable[[Path, int], None]:
    """Check private files and directories using the host's access controls."""

    def check(path: Path, mode: int) -> None:
        if os.name != "nt":
            assert path.stat().st_mode & 0o777 == mode
            return
        # A native 0700 directory grants access to Owner Rights, SYSTEM and Administrators.
        acl = tmp_path / "private.acl"
        icacls = Path(os.environ["SYSTEMROOT"]) / "System32/icacls.exe"
        subprocess.run(  # noqa: S603 - system utility and fixture paths
            [str(icacls), str(path), "/save", str(acl), "/Q"], capture_output=True, check=True
        )
        dacl = acl.read_text(encoding="utf-16-le").splitlines()[1]
        assert set(re.findall(r"\(A;[^)]*;;;([^)]+)\)", dacl)) == {"OW", "SY", "BA"}

    return check
