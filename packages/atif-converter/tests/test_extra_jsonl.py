# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import zstandard
from test_source_refs import _restore

from atif_converter.application.convert_extra_jsonl import convert_extra_jsonl_and_audit
from atif_converter.domain.errors import ConversionError, EmptySessionError
from atif_converter.infrastructure.source_archive import SourceArchiveWriter


def _run(path: Path, agent: str, rows: list[dict[str, Any]], *, sidecars: tuple[str, ...] = ()):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\r\n".join(json.dumps(row, ensure_ascii=False).encode() for row in rows))
    archive = SourceArchiveWriter(path.parent / "archive", base=path.parent)
    full, report = convert_extra_jsonl_and_audit(path, agent=agent, archive=archive)
    pointer, pointer_report = convert_extra_jsonl_and_audit(
        path, agent=agent, pointer=True, confined_root=path.parent
    )
    assert full.is_valid, full.validation_errors
    assert pointer.is_valid, pointer.validation_errors
    assert (
        report.records_converted + report.records_captured + report.records_dropped
        == report.records_total
        == len(rows)
    )
    assert len(full.edges_lines) == len(rows)
    assert {f.relative_path for f in archive.files} == {path.name, *sidecars}
    assert "synthetic payload" not in json.dumps(pointer.trajectory)
    _restore(pointer.trajectory)
    assert pointer == full
    assert pointer_report == report
    return full, report


@pytest.mark.parametrize("agent", ["pi", "openclaw"])
def test_session_timestamps(tmp_path: Path, agent: str) -> None:
    iso = "2025-09-01T01:00:00Z"
    millis = 1756684800123
    utc = "2025-09-01T00:00:00.123000+00:00"
    rows = [
        {"type": "session", "version": 3, "timestamp": millis},
        {
            "type": "message",
            "id": "a",
            "timestamp": iso,
            "message": {"role": "user", "timestamp": millis, "content": "outer wins"},
        },
        {"type": "custom", "id": "b", "parentId": "a", "timestamp": millis},
        {
            "type": "message",
            "id": "c",
            "parentId": "a",
            "message": {"role": "assistant", "timestamp": millis, "content": "inner only"},
        },
        {
            "type": "message",
            "id": "d",
            "parentId": "c",
            "timestamp": 0,
            "message": {"role": "user", "content": "epoch"},
        },
    ]
    result, _ = _run(tmp_path / "s.jsonl", agent, rows)
    epoch = "1970-01-01T00:00:00+00:00"
    assert [step["timestamp"] for step in result.trajectory["steps"]] == [iso, utc, epoch]
    edges = list(map(json.loads, result.edges_lines))
    assert [edge["ts"] for edge in edges] == [utc, iso, utc, utc, epoch]
    assert json.loads(result.events_lines[0])["ts"] == utc
    if agent == "pi":
        assert result.trajectory["extra"]["timestamp"] == utc
        assert edges[2]["is_sidechain"]


@pytest.mark.parametrize("stamp", [True, float("inf"), float("nan"), 10**400])
def test_invalid_numeric_timestamp(tmp_path: Path, stamp: float) -> None:
    from atif_converter.domain.errors import InvalidSessionInput

    path = tmp_path / "s.jsonl"
    path.write_text(json.dumps({"role": "user", "timestamp": stamp}))
    with pytest.raises(InvalidSessionInput, match="timestamp"):
        convert_extra_jsonl_and_audit(path, agent="openclaw")


def test_copilot_json_arguments(tmp_path: Path) -> None:
    rows = [
        {
            "type": "assistant.message",
            "data": {
                "toolRequests": [{"toolCallId": "one", "name": "read", "arguments": '{"path":"a"}'}]
            },
        },
        {
            "type": "tool.execution_start",
            "data": {"toolCallId": "two", "toolName": "write", "arguments": [0]},
        },
    ]
    result, _ = _run(tmp_path / "events.jsonl", "copilot", rows)
    assert [step["tool_calls"][0]["arguments"] for step in result.trajectory["steps"]] == [
        {"path": "a"},
        {"value": [0]},
    ]


def test_copilot_events(tmp_path: Path) -> None:
    events = [
        (
            "session.start",
            {
                "sessionId": "synthetic",
                "copilotVersion": "1.2",
                "context": {"cwd": "/project", "branch": "topic"},
            },
        ),
        ("user.message", {"content": "request é", "transformedContent": "injected prefix"}),
        (
            "assistant.message",
            {
                "content": "reply",
                "reasoningText": "synthetic payload: 思考",
                "toolRequests": [{"name": "read", "toolCallId": "one", "arguments": {"path": "a"}}],
            },
        ),
        (
            "tool.execution_start",
            {"toolCallId": "one", "toolName": "read", "arguments": {"path": "a"}},
        ),
        (
            "tool.execution_complete",
            {
                "toolCallId": "one",
                "success": True,
                "result": {"content": "synthetic payload: file"},
            },
        ),
        ("tool.execution_start", {"toolCallId": "two", "toolName": "write"}),
        (
            "tool.execution_end",
            {
                "toolCallId": "two",
                "result": None,
                "error": {"message": "synthetic payload: denied"},
            },
        ),
    ]
    result, report = _run(
        tmp_path / "synthetic" / "events.jsonl",
        "copilot",
        [{"type": kind, "id": str(i), "data": data} for i, (kind, data) in enumerate(events)],
    )
    trajectory = result.trajectory
    assert trajectory["session_id"] == "synthetic"
    assert trajectory["agent"] == {
        "name": "copilot",
        "version": "1.2",
        "extra": {"cwd": "/project", "git": {"branch": "topic"}},
    }
    user, agent, failed = trajectory["steps"]
    assert user["message"] == "request é"
    assert agent["reasoning_content"] == "synthetic payload: 思考"
    assert agent["tool_calls"] == [
        {"tool_call_id": "one", "function_name": "read", "arguments": {"path": "a"}}
    ]
    assert agent["observation"]["results"] == [
        {
            "source_call_id": "one",
            "content": "synthetic payload: file",
            "extra": {"is_error": False},
        }
    ]
    assert failed["observation"]["results"] == [
        {
            "source_call_id": "two",
            "content": "synthetic payload: denied",
            "extra": {"is_error": True},
        }
    ]
    assert report.records_captured == 1
    assert json.loads(result.events_lines[0])["event_type"] == "session.start"


@pytest.mark.parametrize("layout", ["list", "map"])
def test_openclaw_topic_and_metadata(tmp_path: Path, layout: str) -> None:
    path = tmp_path / "synthetic-topic-2.jsonl"
    other = {"id": "other", "name": "unrelated"}
    if layout == "list":
        entry = {"id": path.stem, "name": "test"}
        index = [other, entry]
    else:
        entry = {"sessionId": "synthetic", "label": "test", "cwd": "/work"}
        index = {"agent:main:other": other, "agent:main:chat": entry}
    path.with_name("sessions.json").write_text(json.dumps(index))
    result, _ = _run(
        path,
        "openclaw",
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "reply"},
            {"role": "tool", "name": "read", "input": {"path": "a"}},
            {"role": "tool_result", "name": "read", "content": "synthetic payload: file"},
        ],
        sidecars=("sessions.json",),
    )
    assert result.trajectory["session_id"] == path.stem
    assert result.trajectory["extra"] == entry
    for source in (path, path.with_name("sessions.json")):
        source.unlink()
        with zstandard.open(tmp_path / "archive" / f"{source.name}.zst", "rb") as archived:
            contents = archived.read()
        assert b"unrelated" not in contents
        if source.name == "sessions.json":
            assert json.loads(contents) == [entry]
        source.write_bytes(contents)
    restored, _ = convert_extra_jsonl_and_audit(path, agent="openclaw")
    assert restored == result
    agent = result.trajectory["steps"][-1]
    (call,) = agent["tool_calls"]
    (observation,) = agent["observation"]["results"]
    assert call["function_name"] == "read"
    assert observation == {
        "source_call_id": call["tool_call_id"],
        "content": "synthetic payload: file",
    }


@pytest.mark.parametrize(
    ("filename", "expected"),
    [("s-topic-2.jsonl", "topic two"), ("explicit.jsonl", "explicit"), ("s-topic-3.jsonl", None)],
)
def test_openclaw_session_file_precedence(
    tmp_path: Path, filename: str, expected: str | None
) -> None:
    entries = [
        {"sessionId": "s", "sessionFile": "s-topic-1.jsonl", "label": "topic one"},
        {"sessionId": "s-topic-2", "label": "stem match"},
        {"sessionId": "s", "sessionFile": "/sessions/s-topic-2.jsonl", "label": "topic two"},
        {"sessionId": "s", "sessionFile": "explicit.jsonl", "label": "explicit"},
        {"sessionId": "s", "label": "ambiguous"},
        {"id": "s-topic-3", "sessionFile": "other.jsonl", "label": "conflict"},
    ]
    path = tmp_path / filename
    path.write_text(json.dumps({"role": "user", "content": "hello"}))
    path.with_name("sessions.json").write_text(json.dumps(entries))
    result, _ = convert_extra_jsonl_and_audit(path, agent="openclaw")
    assert result.trajectory["extra"].get("label") == expected


@pytest.mark.parametrize("ambiguous", [False, True])
def test_openclaw_session_file_paths(tmp_path: Path, *, ambiguous: bool) -> None:
    directory = tmp_path / "sessions"
    path = directory / "sub2/shared.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"role": "user", "content": "hello"}))
    names = (
        ("/host-a/sessions/sub2/shared.jsonl", "/host-b/sessions/sub2/shared.jsonl")
        if ambiguous
        else ("sub1/shared.jsonl", "sub2\\shared.jsonl")
    )
    entries = [{"sessionFile": name, "label": str(i)} for i, name in enumerate(names)]
    (directory / "sessions.json").write_text(json.dumps(entries))
    archive = SourceArchiveWriter(tmp_path / "archive", base=directory)
    result, _ = convert_extra_jsonl_and_audit(
        path, agent="openclaw", archive=archive, confined_root=directory
    )
    assert result.trajectory["extra"] == ({} if ambiguous else entries[1])
    sidecar = archive.archive_dir / "sessions.json.zst"
    if ambiguous:
        assert not sidecar.exists()
    else:
        with zstandard.open(sidecar, "rb") as member:
            assert json.load(member) == [entries[1]]


def test_openclaw_native_messages(tmp_path: Path) -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "question"},
                {"type": "image", "data": "aGVsbG8="},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "reply"},
                {"type": "thinking", "thinking": "synthetic payload: thinking"},
                {"type": "toolCall", "id": "one", "name": "read", "arguments": {"path": "a"}},
                {"type": "tool_use", "id": "two", "name": "write", "input": {"path": "b"}},
            ],
        },
        {
            "role": "toolResult",
            "toolCallId": "one",
            "content": [{"type": "text", "text": "synthetic payload: result"}],
        },
        {"role": "toolResult", "toolCallId": "two", "content": "ok"},
    ]
    result, report = _run(
        tmp_path / "sid.jsonl",
        "openclaw",
        [
            {"type": "message", "id": str(i), "message": message}
            for i, message in enumerate(messages)
        ],
    )
    assert report.records_converted == len(messages)
    user, reply = result.trajectory["steps"]
    assert user["message"] == "question\n[image]"
    assert reply["message"] == "reply"
    assert reply["reasoning_content"] == "synthetic payload: thinking"
    assert [c["arguments"] for c in reply["tool_calls"]] == [{"path": "a"}, {"path": "b"}]
    assert reply["observation"]["results"] == [
        {"source_call_id": "one", "content": "synthetic payload: result"},
        {"source_call_id": "two", "content": "ok"},
    ]


def test_pi_active_branch(tmp_path: Path) -> None:
    def msg(uid: str, parent: str | None, role: str, **data: Any) -> dict[str, Any]:
        return {"type": "message", "id": uid, "parentId": parent, "message": {"role": role, **data}}

    path = tmp_path / "--work--" / "2026-01-01_synthetic.jsonl"
    result, report = _run(
        path,
        "pi",
        [
            {"type": "session", "id": "header", "version": 3, "cwd": "/work"},
            msg("root", None, "user", content="request"),
            msg("old", "root", "assistant", content=[{"type": "text", "text": "abandoned"}]),
            msg(
                "new",
                "root",
                "assistant",
                content=[
                    {"type": "text", "text": "new reply"},
                    {"type": "thinking", "thinking": "synthetic payload: thinking"},
                    {"type": "toolCall", "id": "tool", "name": "read", "arguments": {}},
                ],
            ),
            msg(
                "result",
                "new",
                "toolResult",
                toolCallId="tool",
                content=[{"type": "text", "text": "synthetic payload: file"}],
            ),
            msg(
                "bash",
                "result",
                "bashExecution",
                command="pwd",
                output="synthetic payload: shell",
                exitCode=0,
            ),
            {"type": "compaction", "id": "summary", "parentId": "bash", "summary": "compacted"},
        ],
    )
    assert result.trajectory["session_id"] == path.stem
    assert result.trajectory["agent"]["version"] == "3"
    assert "abandoned" not in json.dumps(result.trajectory)
    user, reply, bash, compact = result.trajectory["steps"]
    assert user["message"] == "request"
    assert reply["message"] == "new reply"
    assert reply["reasoning_content"] == "synthetic payload: thinking"
    assert reply["observation"]["results"][0]["content"] == "synthetic payload: file"
    assert bash["observation"]["results"][0]["content"] == "synthetic payload: shell"
    assert compact["extra"]["is_compact_summary"]
    assert report.records_dropped == 1
    assert report.gaps_observed == {"pi_off_branch"}


def test_pi_usage_scoped_ids_and_off_branch_custom_data(tmp_path: Path) -> None:
    rows = [
        {
            "type": "message",
            "id": "aaaa0001",
            "message": {
                "role": "user",
                "content": [{"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"}],
            },
        },
        {"type": "custom", "id": "aaaa0002", "parentId": "aaaa0001", "data": [1, 2]},
        {
            "type": "message",
            "id": "aaaa0003",
            "parentId": "aaaa0001",
            "message": {
                "role": "assistant",
                "content": "one",
                "usage": {
                    "input": 3,
                    "output": 7,
                    "cacheRead": 2,
                    "cacheWrite": 1,
                    "totalTokens": 13,
                    "cost": {"total": 0.25},
                },
            },
        },
        {
            "type": "message",
            "id": "aaaa0004",
            "parentId": "aaaa0003",
            "message": {
                "role": "assistant",
                "content": "two",
                "usage": {"input": 1, "output": 2, "totalTokens": 3, "cost": {"total": 0.125}},
            },
        },
    ]
    for sid in ("first", "second"):
        result, report = _run(tmp_path / f"{sid}.jsonl", "pi", rows)
        user, first, second = result.trajectory["steps"]
        assert user["message"] == "[image]"
        assert first["metrics"] == {
            "prompt_tokens": 6,
            "completion_tokens": 7,
            "cached_tokens": 2,
            "cost_usd": 0.25,
            "extra": {"cache_creation_input_tokens": 1, "total_tokens": 13},
        }
        assert result.trajectory["final_metrics"] == {
            "total_steps": 3,
            "total_prompt_tokens": 7,
            "total_completion_tokens": 9,
            "total_cached_tokens": 2,
            "total_cost_usd": 0.375,
            "extra": {"total_cache_creation_input_tokens": 1, "total_tokens": 16},
        }
        assert report.records_dropped == 1
        edges = list(map(json.loads, result.edges_lines))
        assert edges[1]["is_sidechain"]
        assert edges[1]["message_id"] is None
        assert second["extra"]["source_uuids"] == [edges[3]["uuid"]] == [f"{sid}:aaaa0004"]
        assert first["extra"]["source_uuids"] == [edges[3]["parent_uuid"]] == [f"{sid}:aaaa0003"]


def test_pi_v1_transcript_without_entry_ids(tmp_path: Path) -> None:
    path = tmp_path / "--work--" / "2026-01-01_v1.jsonl"
    result, report = _run(
        path,
        "pi",
        [
            {"type": "session", "version": 1, "cwd": "/work"},
            {"type": "message", "message": {"role": "user", "content": "request"}},
            {"type": "message", "message": {"role": "assistant", "content": "reply"}},
        ],
    )
    assert [s["message"] for s in result.trajectory["steps"]] == ["request", "reply"]
    assert report.records_dropped == 0
    assert "pi_off_branch" not in report.gaps_observed


@pytest.mark.parametrize(
    ("agent", "rows"),
    [
        ("pi", [{"type": "message", "id": "a", "parentId": None, "message": None}]),
        ("pi", [{"type": "message", "id": "a", "message": {"role": "assistant", "usage": [1]}}]),
        (
            "pi",
            [
                {
                    "type": "message",
                    "id": "a",
                    "message": {"role": "assistant", "usage": {"cost": 3}},
                }
            ],
        ),
        ("copilot", [{"type": "user.message", "data": None}]),
        ("copilot", [{"type": "assistant.message", "data": {"toolRequests": 3}}]),
        ("openclaw", [{"type": "message", "message": None}]),
    ],
)
def test_malformed_envelopes_are_conversion_errors(
    tmp_path: Path, agent: str, rows: list[dict[str, Any]]
) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ConversionError):
        convert_extra_jsonl_and_audit(path, agent=agent)


@pytest.mark.parametrize("agent", ["copilot", "openclaw", "pi"])
def test_corrupt_only_transcript_is_a_conversion_error_not_empty(
    tmp_path: Path, agent: str
) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text('{"type": "user.mess\n')
    with pytest.raises(ConversionError, match="malformed"):
        convert_extra_jsonl_and_audit(path, agent=agent)
    path.write_text("")
    with pytest.raises(EmptySessionError):
        convert_extra_jsonl_and_audit(path, agent=agent)
