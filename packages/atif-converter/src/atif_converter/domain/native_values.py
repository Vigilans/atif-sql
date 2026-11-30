# SPDX-License-Identifier: Apache-2.0

"""ATIF field values shared by native JSONL and SQLite conversion."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from atif_converter.domain.errors import InvalidSessionInput


def native_timestamp(value: Any, *, milliseconds: bool) -> str | None:
    """Preserve source strings and convert numeric epochs in the source format's unit."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = "expected an ISO string or numeric timestamp"
        raise InvalidSessionInput(msg)
    try:
        return datetime.fromtimestamp(value / 1000 if milliseconds else value, tz=UTC).isoformat()
    except (ValueError, OSError, OverflowError) as exc:
        msg = "timestamp outside the supported UTC range"
        raise InvalidSessionInput(msg) from exc


def tool_arguments(value: Any) -> dict[str, Any]:
    """Decode serialized arguments and preserve non-object input in an ATIF object."""
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {"input": value}
    return value if isinstance(value, dict) else {"value": value}
