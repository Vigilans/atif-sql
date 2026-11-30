# SPDX-License-Identifier: Apache-2.0

"""Render one indexed source record with the same formatters as materialization."""

from __future__ import annotations

import json
from typing import Any

from atif_converter.application.convert_sqlite import hermes_content
from atif_converter.domain.blobs import (
    BlobCollector,
    extract_claude_code_blobs,
    extract_codex_blobs,
)
from atif_converter.domain.claude_code_conversion import (
    extract_text_reasoning_tool_uses,
    format_tool_result,
)
from atif_converter.domain.codex_conversion import parse_output_blob, reasoning_summary
from atif_converter.domain.codex_nested_calls import nested_result_content
from atif_converter.domain.extra_jsonl import payload_text


def decode_source_span(record: dict[str, Any], sel: object) -> str:
    """Render a private parsed record, rewriting its media blocks in place."""
    if sel == "hermes_content":
        return json.dumps(hermes_content(record["content"]), ensure_ascii=False)
    value: Any = None
    if isinstance(sel, str) and sel.startswith(("copilot_", "openclaw_", "pi_")):
        text = payload_text(record, sel)
        return text if sel.endswith("_reasoning") else json.dumps(text, separators=(",", ":"))
    if sel == "claude_reasoning":
        value = extract_text_reasoning_tool_uses(record["message"]["content"])[1]
    elif sel == "codex_reasoning":
        value = reasoning_summary(record["payload"])
    elif isinstance(sel, int) and not isinstance(sel, bool) and sel >= 0:
        extract_claude_code_blobs([record], BlobCollector())
        block = record["message"]["content"][sel]
        if isinstance(block, dict) and block.get("type") == "tool_result":
            value = format_tool_result(block, record.get("toolUseResult"))[0]
    elif sel in ("codex_output", "codex_nested"):
        extract_codex_blobs([record], BlobCollector())
        payload = record["payload"]
        if sel == "codex_output" and payload.get("type") in (
            "function_call_output",
            "custom_tool_call_output",
        ):
            value = parse_output_blob(payload["output"])[0]
        elif sel == "codex_nested" and payload.get("type") == "item_completed":
            value = nested_result_content(payload["item"])
    if value is None:
        msg = "source record no longer contains the indexed value"
        raise ValueError(msg)
    if sel in ("claude_reasoning", "codex_reasoning"):
        return str(value)
    return json.dumps(
        value,
        default=lambda part: part.model_dump(mode="json", exclude_none=True),
        separators=(",", ":"),
    )
