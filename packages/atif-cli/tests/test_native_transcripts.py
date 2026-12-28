# SPDX-License-Identifier: Apache-2.0

"""Exercise the public native index with on-disk records and optional SQLite evidence."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
import zstandard

from atif_cli.transcripts import (
    Boundary,
    Compaction,
    Gap,
    Prompt,
    Reply,
    SubagentRef,
    Tool,
    claude,
    codex,
    codex_store,
    matches_cwd,
    preview,
    records,
)

ROOT = "aaaaaaaa-aaaa-4aaa-8aaa-111111111111"
CHILD = "bbbbbbbb-bbbb-4bbb-8bbb-222222222222"
SEG = "cccccccc-cccc-4ccc-8ccc-333333333333"


def _write(path: Path, *events: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events).encode()
    path.write_bytes(zstandard.compress(data) if path.suffix == ".zst" else data)
    return path


def _item(kind: str, **values: Any) -> dict[str, Any]:
    return {"type": "response_item", "payload": {"type": kind, **values}}


def _meta(tid: str, **values: Any) -> dict[str, Any]:
    return {"type": "session_meta", "ordinal": 0, "payload": {"id": tid, **values}}


def test_reader_counts_physical_lines_only_and_respects_bounds(tmp_path: Path) -> None:
    path = tmp_path / "rollout.jsonl.zst"
    prompt = _item("message", role="user", content="a\u2028b\u2029c")
    path.write_bytes(
        zstandard.compress(b"bad\n")
        + zstandard.compress((json.dumps(prompt, ensure_ascii=False) + "\nbad\n").encode())
    )
    assert list(records(path, start=2, end=2)) == [prompt]
    assert [s.item for s in preview("codex", path, 2, 2)] == [Prompt("a\u2028b\u2029c")]
    with pytest.raises(ValueError, match="#L3"):
        list(records(path, start=2))
    path.write_bytes(zstandard.compress(b'{}\n{"partial":'))
    assert list(records(path)) == [{}]
    with pytest.raises(ValueError, match="before inventoried"):
        list(codex.index_thread([codex.Snapshot(path, 2, ROOT, "root")]))


def test_store_joins_flat_archives_to_state_and_unindexed_active_threads(tmp_path: Path) -> None:
    # A query string in the directory name must not change the SQLite URI.
    root = tmp_path / "sessions #样本"
    path = _write(
        root / "archived_sessions" / f"rollout-2026-12-01-{ROOT}.jsonl.zst",
        _meta(ROOT, cwd="/original"),
    )
    child = _write(
        root / "sessions" / "2026/12/02" / f"rollout-2026-12-02-{CHILD}.jsonl",
        _meta(CHILD, source={"subagent": {"thread_spawn": {"parent_thread_id": ROOT}}}),
    )
    with sqlite3.connect(root / "state_5.sqlite") as db:
        db.execute("CREATE TABLE threads(id, cwd, memory_mode, thread_source)")
        db.execute(
            "INSERT INTO threads VALUES (?, '/current','disabled','guardian_review')", [ROOT]
        )
    with sqlite3.connect(root / "memories_1.sqlite") as db:
        db.execute("CREATE TABLE stage1_outputs(thread_id,rollout_summary)")
        db.execute("INSERT INTO stage1_outputs VALUES (?, 'memory')", [ROOT])
    store = codex_store.discover(root)
    (family,) = store.families()
    parent, nested = family
    assert parent.files == {ROOT: path} and nested.files == {CHILD: child}
    assert parent.guardian_review and parent.memory_mode == "disabled" and parent.summary is None
    assert list(codex_store.locations(family)) == [
        ("/current", None),
        (None, None),
        ("/original", None),
    ]
    assert codex_store.discover(root, include_summaries=True).threads[ROOT].summary == "memory"


def test_structured_launch_and_wait_edges(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "session.jsonl",
        _meta(ROOT),
        _item("function_call", name="spawn_agent", call_id="c"),
        {
            "type": "event_msg",
            "payload": {"type": "collab_agent_spawn_end", "new_thread_id": CHILD, "call_id": "c"},
        },
        _item("function_call_output", call_id="c", output=json.dumps({"agent_id": CHILD})),
        _item("function_call", name="wait_agent", call_id="w"),
        _item(
            "function_call_output",
            call_id="w",
            output=[
                {
                    "type": "output_text",
                    "text": json.dumps({"status": {CHILD: {"completed": "result"}}}),
                }
            ],
        ),
    )
    index = codex.probe(path)
    assert index.steps == []
    assert index.end_line == 6
    assert index.subagent_refs == [
        SubagentRef(CHILD, "c", "spawn_event"),
        SubagentRef(CHILD, "w", "wait_status"),
    ]
    assert index.tool_calls["c"].line == 2
    assert index.tool_calls["w"].result_line == 6
    (full,) = codex.index_thread([codex.Snapshot(path, 6, ROOT, "root")])
    assert [s.item for s in full.steps] == [Tool("spawn_agent", "c"), Tool("wait_agent", "w")]
    assert full.subagent_refs == index.subagent_refs


def test_covered_segment_still_limits_predecessor_and_appends_are_ignored(tmp_path: Path) -> None:
    path = _write(
        tmp_path / f"rollout-2026-12-01-{ROOT}.jsonl",
        _meta(ROOT),
        {"ordinal": 1, **_item("message", role="user", content="question")},
        {"ordinal": 2, **_item("message", role="assistant", content="left branch")},
        {"ordinal": 3, **_item("message", role="assistant", content="append")},
    )
    base = codex.Snapshot(path, 3, ROOT, "base")
    covered = codex.Snapshot(
        tmp_path / f"rollout-2026-12-02-{ROOT}_{SEG}.jsonl",
        5,
        ROOT,
        "covered",
        SEG,
        {"thread_id": ROOT, "end_ordinal_exclusive": 2},
    )
    (index,) = codex.index_thread([base, covered], selected={path})
    assert list(index.items(1, 3)) == [(2, None, Prompt("question"))]
    assert index.end_line == 3


def test_fork_evidence_is_kept_out_of_the_dialogue(tmp_path: Path) -> None:
    copied = _item("message", role="user", content="copied")
    parent = _write(tmp_path / "parent.jsonl", _meta(ROOT), copied)
    child = _write(
        tmp_path / "child.jsonl",
        _meta(CHILD, forked_from_id=ROOT),
        copied,
        _item("message", role="assistant", content="own", phase="final_answer"),
    )
    reader = codex.parent_reader([codex.Snapshot(parent, 2, ROOT, "parent")])
    snapshot = codex.Snapshot(child, 3, CHILD, "child")
    (index,) = codex.index_thread([snapshot], read_parent=reader)
    assert index.boundary == Boundary("fork", 3, "parent#L2")
    assert list(index.items(1, 3)) == [(3, None, Reply("own", "final_answer"))]
    (unresolved,) = codex.index_thread([snapshot], read_parent=codex.parent_reader([]))
    assert isinstance(unresolved.boundary, Gap) and not unresolved.steps


def test_claude_blocks_sidecars_history_and_windows_cwd(tmp_path: Path) -> None:
    cwd = r"C:\Work\项目\src"
    assert matches_cwd(cwd, ["c:/work/项目"])
    assert matches_cwd("\\\\?\\" + cwd, ["c:/work/项目"])
    assert matches_cwd(cwd, ["\\\\?\\C:\\Work\\项目"])
    assert not matches_cwd(cwd, ["c:/work/项"])
    path = _write(
        tmp_path / "projects/p/s.jsonl",
        {"type": "user", "cwd": cwd, "message": {"content": "<app-context>data</app-context>task"}},
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "tool_use", "name": "Agent", "id": "call"},
                    {"type": "text", "text": "then"},
                ]
            },
        },
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "call"}]}},
        {
            "type": "user",
            "isCompactSummary": True,
            "message": {
                "content": [{"type": "text", "text": "summary"}, {"type": "text", "text": "again"}]
            },
        },
    )
    agent = _write(
        path.parent / "s/subagents/agent-a.jsonl",
        {"type": "user", "message": {"content": "The coordinator sent a message: next"}},
    )
    agent.with_suffix(".meta.json").write_text(json.dumps({"toolUseId": "call"}))
    _write(
        tmp_path / "history.jsonl",
        {"sessionId": "s", "project": cwd},
        {"sessionId": "missing", "project": cwd},
    )
    found, missing = claude.discover(tmp_path, roots=["c:/work/项目"])
    assert missing.path is None and missing.session_id == "missing"
    index = claude.index(path, meta_calls=found.meta_calls(), roots=["c:/work/项目"])
    assert index.cwd == cwd and index.end_line == 4
    assert index.subagent_refs == [SubagentRef("a", "call", "meta")]
    assert index.tool_calls["call"].result_line == 3
    assert [step.item for step in index.steps] == [
        Prompt("task"),
        Tool("Agent", "call"),
        Reply("then"),
        Compaction(),
        Prompt("again"),
    ]
    assert claude.index(agent, role="subagent").steps[0].item == Prompt(
        "The coordinator sent a message: next", "queued_command"
    )


@pytest.mark.parametrize("probe", [True, False])
def test_replayed_tool_calls_keep_every_physical_position(tmp_path: Path, *, probe: bool) -> None:
    launch = {
        "type": "assistant",
        "message": {"content": [{"type": "tool_use", "name": "Agent", "id": "call"}]},
    }
    result = {
        "type": "user",
        "message": {"content": [{"type": "tool_result", "tool_use_id": "call"}]},
        "toolUseResult": {"agentId": "child"},
    }
    path = _write(tmp_path / "s.jsonl", launch, result, {"type": "system"}, launch, result)
    index = claude.index(path, probe=probe)
    assert index.subagent_refs == [SubagentRef("child", "call", "tool_result")]
    call = index.tool_calls["call"]
    assert (call.line, call.result_line) == (1, 2)
    assert call.lines == (1, 4)
    assert call.result_lines == (2, 5)
