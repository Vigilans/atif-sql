# SPDX-License-Identifier: Apache-2.0

"""Compare complete pointer conversions to archive conversions after dereference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import zstandard
from test_codex_threads import write_session

from atif_converter.application.convert_and_audit import convert_and_audit
from atif_converter.application.convert_codex import convert_codex_and_audit
from atif_converter.application.source_refs import decode_source_span
from atif_converter.domain.trajectory_tree import iter_steps


def _decode(ref: str) -> str:
    chunks: list[str] = []
    for span in json.loads(ref)["spans"]:
        data = Path(span["path"]).read_bytes()
        if span["kind"] == "jsonl_zst":
            data = zstandard.ZstdDecompressor().decompress(data)
        line = data[span["off"] : span["off"] + span["len"]]
        assert hashlib.sha256(line).hexdigest() == span["sha256"]
        chunks.append(decode_source_span(json.loads(line), span["sel"]))
    return "\n\n".join(chunks)


def _restore(trajectory: dict[str, Any]) -> None:
    for step in iter_steps(trajectory):
        assert "reasoning_content" not in step
        if ref := step.pop("_reasoning_ref", None):
            step["reasoning_content"] = _decode(ref)
        for result in (step.get("observation") or {}).get("results", []):
            assert "content" not in result
            if ref := result.pop("_content_ref", None):
                result["content"] = json.loads(_decode(ref))


def _omit_archive_copies(trajectory: dict[str, Any]) -> None:
    for step in iter_steps(trajectory):
        for owner in [step, *(step.get("observation") or {}).get("results", [])]:
            for name in ("metadata", "tool_result_metadata"):
                metadata = (owner.get("extra") or {}).get(name) or {}
                metadata.pop("tool_use_result", None)
                metadata.pop("raw_tool_result", None)


def test_merged_reasoning_and_multiple_tool_results(synthetic_session: Path) -> None:
    path = synthetic_session
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    message = records[1]["message"]
    message["content"].extend(
        [
            {"type": "thinking", "thinking": " A\n\nB "},
            {"type": "tool_use", "name": "Bash", "id": "second", "input": {}},
        ]
    )
    records[2]["message"]["content"].append(
        {"type": "tool_result", "tool_use_id": "second", "content": "another result"}
    )
    records.insert(
        2,
        {
            **records[1],
            "uuid": "another",
            "message": {**message, "content": [{"type": "thinking", "thinking": " pensée "}]},
        },
    )
    records[0]["message"]["content"] += " é"
    path.write_bytes(
        b" bad json\r\n\n"
        + b"\r\n".join(json.dumps(row, ensure_ascii=False).encode() for row in records)
    )
    expected, report = convert_and_audit(path)
    indexed, pointer_report = convert_and_audit(path, pointer=True)
    assert (
        expected.trajectory["steps"][1]["reasoning_content"] == "let me think\n\nA\n\nB\n\npensée"
    )
    assert len(expected.trajectory["steps"][1]["observation"]["results"]) == 2
    assert "another result" not in json.dumps(indexed.trajectory)
    _omit_archive_copies(expected.trajectory)
    _restore(indexed.trajectory)
    assert expected == indexed
    assert report == pointer_report


def test_claude_blob_parts_and_subagents(parallel_subagent_session: Path) -> None:
    expected, _ = convert_and_audit(parallel_subagent_session)
    indexed, _ = convert_and_audit(parallel_subagent_session, pointer=True)
    assert expected.blobs and not indexed.blobs
    _omit_archive_copies(expected.trajectory)
    _restore(indexed.trajectory)
    assert expected.trajectory == indexed.trajectory


def test_codex_compressed_continuation(tmp_path: Path) -> None:
    first, other = write_session(tmp_path)
    expected, report = convert_codex_and_audit(first, source_files=other)
    indexed, pointer_report = convert_codex_and_audit(first, source_files=other, pointer=True)
    assert '"kind":"jsonl_zst"' in str(indexed.trajectory)
    _restore(indexed.trajectory)
    assert expected == indexed
    assert report == pointer_report


def test_codex_reasoning_and_output(codex_rollout: Path) -> None:
    records = [json.loads(line) for line in codex_rollout.read_bytes().splitlines()]
    reasoning = next(r["payload"] for r in records if r["payload"].get("type") == "reasoning")
    reasoning["summary"] = [{"type": "summary_text", "text": "first"}, "second"]
    call = next(r["payload"] for r in records if r["payload"].get("type") == "function_call")
    call.update(type="custom_tool_call", name="exec", input="run()")
    pos = next(
        i for i, r in enumerate(records) if r["payload"].get("type") == "function_call_output"
    )
    records[pos]["payload"].update(
        type="custom_tool_call_output",
        output=[
            {"type": "text", "text": "Script completed"},
            {"type": "audio", "data": "AQIDBA==", "mimeType": "audio/wav"},
        ],
    )
    records.insert(
        pos,
        {
            "type": "event_msg",
            "payload": {
                "type": "item_completed",
                "item": {
                    "type": "CommandExecution",
                    "id": "nested",
                    "status": "completed",
                    "command": "run",
                    "exit_code": 0,
                    "aggregated_output": "from nested command",
                },
            },
        },
    )
    codex_rollout.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    expected, _ = convert_codex_and_audit(codex_rollout)
    indexed, _ = convert_codex_and_audit(codex_rollout, pointer=True)
    assert any(step.get("_reasoning_ref") for step in iter_steps(indexed.trajectory))
    assert '"sel":"codex_nested"' in str(indexed.trajectory)
    assert expected.blobs and not indexed.blobs
    _restore(indexed.trajectory)
    assert expected.trajectory == indexed.trajectory
