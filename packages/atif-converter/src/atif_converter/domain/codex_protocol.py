# SPDX-License-Identifier: Apache-2.0

"""Codex response-item semantics shared by materialization and native transcript readers.

Mail is an inter-agent delivery, so the ATIF projection uses a system step.
The native reader also knows which side received it. An encrypted block
contributes an availability flag, never ciphertext or a guessed plaintext.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from atif_converter.domain.transcript import text_blocks

type ExternalTool = Literal["call", "result"]


def external_tool(text: str) -> ExternalTool | None:
    """Identify imported tool wrappers at the start of a message."""
    text = text.lstrip()
    if text.startswith("[external_agent_tool_call:"):
        return "call"
    if text.startswith(("[external_agent_tool_result]", "[external_agent_tool_result:")):
        return "result"
    return None


def has_encrypted_block(content: object) -> bool:
    """Whether visible content is accompanied or replaced by an opaque block."""
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("type") == "encrypted_content" for block in content
    )


def _field(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


@dataclass(frozen=True, slots=True)
class AgentMessage:
    """The visible part of one Codex inter-agent envelope."""

    message_type: str | None
    text: str
    sender: str | None
    recipient: str | None
    task_name: str | None
    encrypted: bool
    gap: str | None

    @property
    def from_parent(self) -> bool:
        """Recognize both the root coordinator and the immediate parent of a nested agent."""
        return self.sender == "/root" or bool(
            self.recipient and self.sender and self.sender == self.recipient.rpartition("/")[0]
        )

    @property
    def display_text(self) -> str:
        """Label the delivery while distinguishing unavailable payloads from empty text."""
        return f"[{self.message_type or 'agent_message'}] {self.text or '[payload unavailable]'}"

    def metadata(self) -> dict[str, Any]:
        """The envelope fields beside its ATIF message, without a second copy of the body."""
        return {
            k: v
            for k, v in {
                "message_type": self.message_type,
                "sender": self.sender,
                "recipient": self.recipient,
                "task_name": self.task_name,
                "payload_available": bool(self.text),
                "gap": self.gap,
            }.items()
            if v is not None
        }


def decode_agent_message(payload: dict[str, Any]) -> AgentMessage:
    """Read the header only up to the first Payload delimiter. Preserve later quoted headers."""
    content = payload.get("content")
    header, sep, body = text_blocks(content).replace("\r\n", "\n").partition("\nPayload:")
    fields = dict(
        re.findall(r"^(Message Type|Task name|Sender):[ \t]*([^\n]+)$", header, re.MULTILINE)
    )
    kind = fields.get("Message Type", "").strip() or None
    encrypted = has_encrypted_block(content)
    text = body.strip()
    gap = None
    if not kind or not sep:
        gap = "unrecognized agent_message envelope"
    elif kind not in ("NEW_TASK", "MESSAGE", "FINAL_ANSWER"):
        gap = "unrecognized agent_message type"
    elif not text and not encrypted:
        gap = f"{kind}: empty payload"
    return AgentMessage(
        kind,
        text,
        fields.get("Sender", "").strip() or _field(payload.get("author")),
        _field(payload.get("recipient")),
        fields.get("Task name", "").strip() or None,
        encrypted,
        gap,
    )


def protocol_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project messages for ATIF conversion, returning metadata keyed later by edge id.

    Only the in-memory projection changes. The raw edge kind, census and
    archived source always describe the original response item.
    """
    kind = payload.get("type")
    tags: dict[str, Any] = {}
    if kind == "agent_message":
        mail = decode_agent_message(payload)
        tags["agent_message"] = mail.metadata()
        if mail.encrypted:
            tags["encrypted_content"] = True
        if mail.message_type == "FINAL_ANSWER":
            tags["phase"] = "final_answer"
        return _system(mail.display_text), tags
    if kind == "encrypted_content":
        return _system("[encrypted content]"), {"encrypted_content": True}
    if kind != "message":
        return payload, tags
    if phase := _field(payload.get("phase")):
        tags["phase"] = phase
    content = payload.get("content")
    if isinstance(content, str):
        payload = {**payload, "content": [{"type": "text", "text": content}]}
    elif isinstance(content, list) and has_encrypted_block(content):
        tags["encrypted_content"] = True
        visible = [
            b for b in content if not (isinstance(b, dict) and b.get("type") == "encrypted_content")
        ]
        payload = {**payload, "content": visible}
    if marker := external_tool(text_blocks(payload.get("content"))):
        tags["external_tool"] = marker
    return payload, tags


def _system(text: str) -> dict[str, Any]:
    return {"type": "message", "role": "system", "content": [{"type": "text", "text": text}]}
