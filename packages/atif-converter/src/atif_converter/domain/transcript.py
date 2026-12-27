# SPDX-License-Identifier: Apache-2.0

"""Native transcript facts with one-based, physical file coordinates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Gap:
    """Incomplete evidence. A consumer must keep this range available for review."""

    reason: str


def text_blocks(content: object) -> str:
    """Visible text in block order. Ignore attachments, tools and opaque blocks."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        match block:
            case str(text) if text:
                parts.append(text)
            case {"type": "text" | "input_text" | "output_text", "text": str(text)} if text:
                parts.append(text)
            case _:
                continue
    return "\n".join(parts)
