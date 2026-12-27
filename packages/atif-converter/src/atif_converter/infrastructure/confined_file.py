# SPDX-License-Identifier: Apache-2.0

"""Open regular native sources beneath their registered roots."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

from atif_converter.domain.errors import InvalidSessionInput
from atif_platform.sources import Directory, immutable_database, open_source

__all__ = ["confined_fds", "immutable_database"]


def confined_fds(path: Path, root: Path, stack: ExitStack) -> tuple[Directory, int]:
    """Pin the registered source and its ancestors until the caller closes the stack."""
    path = path.absolute()
    if ".." in path.parts or not path.is_relative_to(root.absolute()):
        msg = f"source outside registered root: {path}"
        raise InvalidSessionInput(msg)
    return open_source(path, stack)
