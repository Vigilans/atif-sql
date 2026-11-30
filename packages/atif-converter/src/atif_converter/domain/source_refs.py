# SPDX-License-Identifier: Apache-2.0

"""Bind a normalized payload to the exact input record the converter chose."""

from __future__ import annotations

import json
from typing import Any

from atif_converter.domain.trajectory_tree import iter_steps


class SourceRecord(dict[str, Any]):
    """A raw record carrying its byte span outside its JSON members."""

    def __init__(self, record: dict[str, Any], span: dict[str, Any]) -> None:
        super().__init__(record)
        self.span = span

    def selector(self, sel: str | int) -> str:
        """Serialize this source span and its converter selection rule."""
        return json.dumps({**self.span, "sel": sel}, separators=(",", ":"))


def _drop_result_copies(owner: dict[str, Any]) -> None:
    # Orphan Claude results also carry the metadata on their synthetic step.
    extra = owner.get("extra") or {}
    for name in ("tool_result_metadata", "metadata"):
        metadata = extra.get(name)
        if isinstance(metadata, dict):
            metadata.pop("raw_tool_result", None)
            metadata.pop("tool_use_result", None)


def externalize_refs(trajectory: dict[str, Any]) -> None:
    """Move selectors through the same grouping and ordering as their ATIF values.

    Claude joins same-message reasoning fragments with blank lines. Each
    fragment is one compact JSON span, whose embedded newlines are escaped.
    """
    for step in iter_steps(trajectory):
        _drop_result_copies(step)
        if (reasoning := step.pop("reasoning_content", None)) is not None:
            step["_reasoning_ref"] = '{"v":1,"spans":[' + ",".join(reasoning.split("\n\n")) + "]}"
        for result in (step.get("observation") or {}).get("results", []):
            _drop_result_copies(result)
            if (content := result.pop("content", None)) is not None:
                result["_content_ref"] = '{"v":1,"spans":[' + content + "]}"
