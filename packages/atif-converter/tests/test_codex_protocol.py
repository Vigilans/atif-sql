# SPDX-License-Identifier: Apache-2.0

"""Semantic messages beyond a bare Harbor trajectory, including mail-only rollouts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from atif_converter.application.convert_codex import convert_codex_and_audit
from atif_converter.domain.codex_protocol import decode_agent_message


def _rollout(tmp_path: Path, *payloads: dict[str, Any]) -> Path:
    rows = [{"type": "session_meta", "payload": {"id": "sample", "cli_version": "test"}}]
    rows.extend({"type": "response_item", "payload": item} for item in payloads)
    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _mail(kind: str, body: str) -> dict[str, Any]:
    return {
        "type": "agent_message",
        "recipient": "/root/research/code",
        "author": "/root/research",
        "content": [
            {
                "type": "input_text",
                "text": f"Message Type: {kind}\r\nTask name: code\r\nSender: /root/research\r\nPayload:\r\n{body}",
            },
            {"type": "encrypted_content", "text": "opaque-bytes"},
        ],
    }


def _answer(text: str, phase: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
        "phase": phase,
    }


def test_phase_and_imported_tool_boundaries_in_a_mixed_bundle(tmp_path: Path) -> None:
    path = _rollout(
        tmp_path,
        _answer("检查", "commentary"),
        _answer("[external_agent_tool_call: run]", "commentary"),
        _answer("[external_agent_tool_result: error]", "commentary"),
        _answer("answer\n\nend", "final_answer"),
    )
    result, report = convert_codex_and_audit(path)
    assert not result.validation_errors
    (step,) = result.trajectory["steps"]
    parts = step["extra"]["codex_messages"]
    assert "phase" not in step["extra"]
    assert [p["phase"] for p in parts] == ["commentary", "commentary", "commentary", "final_answer"]
    assert [p.get("external_tool") for p in parts] == [None, "call", "result", None]
    assert [p["source_uuid"] for p in parts] == step["extra"]["source_uuids"]
    assert [step["message"][p["start"] : p["end"]] for p in parts] == [
        "检查",
        "[external_agent_tool_call: run]",
        "[external_agent_tool_result: error]",
        "answer\n\nend",
    ]
    assert report.records_converted == 4


@pytest.mark.parametrize(
    ("body", "marker"),
    [
        (" [external_agent_tool_result]", "result"),
        ("[external_agent_tool_call: job]", "call"),
        ("Explain [external_agent_tool_result]", None),
    ],
)
def test_single_message_phase_is_directly_available(
    tmp_path: Path, body: str, marker: str | None
) -> None:
    result, _ = convert_codex_and_audit(_rollout(tmp_path, _answer(body, "commentary")))
    (step,) = result.trajectory["steps"]
    assert step["extra"]["phase"] == "commentary"
    assert step["extra"].get("external_tool") == marker


def test_mail_only_rollout_has_typed_envelopes_and_safe_opaque_markers(tmp_path: Path) -> None:
    path = _rollout(
        tmp_path,
        _mail("NEW_TASK", ""),
        _mail("MESSAGE", "work\nPayload:\nquoted"),
        _mail("FINAL_ANSWER", "done"),
        {"type": "encrypted_content", "data": "opaque-bytes"},
    )
    result, report = convert_codex_and_audit(path)
    assert not result.validation_errors
    assert "opaque-bytes" not in json.dumps(result.trajectory)
    assert report.records_converted == 4
    assert report.records_dropped == 1
    assert [json.loads(line)["type"] for line in result.edges_lines] == [
        "session_meta",
        *["agent_message"] * 3,
        "encrypted_content",
    ]
    steps = result.trajectory["steps"]
    task, message, answer, opaque = steps
    assert all(s["source"] == "system" and s["extra"]["encrypted_content"] for s in steps)
    assert task["extra"]["agent_message"] == {
        "message_type": "NEW_TASK",
        "sender": "/root/research",
        "recipient": "/root/research/code",
        "task_name": "code",
        "payload_available": False,
    }
    assert task["message"] == "[NEW_TASK] [payload unavailable]"
    assert message["message"] == "[MESSAGE] work\nPayload:\nquoted"
    assert answer["extra"]["phase"] == "final_answer"
    assert opaque["message"] == "[encrypted content]"
    assert decode_agent_message(_mail("MESSAGE", "next")).from_parent


def test_opaque_message_blocks_and_bad_envelopes(tmp_path: Path) -> None:
    answer = _answer("visible", "final_answer")
    answer["content"].append({"type": "encrypted_content", "text": "opaque-bytes"})
    mail = _mail("NEW_TASK", "")
    mail["content"].pop()
    result, _ = convert_codex_and_audit(
        _rollout(tmp_path, mail, answer, {"type": "agent_message", "content": "invalid"})
    )
    task, reply, malformed = result.trajectory["steps"]
    assert task["extra"]["agent_message"]["gap"] == "NEW_TASK: empty payload"
    assert reply["message"] == "visible"
    assert reply["extra"]["phase"] == "final_answer" and reply["extra"]["encrypted_content"]
    assert malformed["extra"]["agent_message"]["gap"] == "unrecognized agent_message envelope"
