# SPDX-License-Identifier: Apache-2.0

"""Native transcript facts with one-based, physical file coordinates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Gap:
    """Incomplete evidence. A consumer must keep this range available for review."""

    reason: str
