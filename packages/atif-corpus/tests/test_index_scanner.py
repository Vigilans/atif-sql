# SPDX-License-Identifier: Apache-2.0

"""Stat-only rollout discovery and root confinement for pointer indexes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import zstandard

from atif_corpus.domain.source_layout import CODEX_LAYOUT
from atif_corpus.infrastructure import scanner

PARENT = "11111111-1111-1111-1111-111111111111"
CHILD = "22222222-2222-2222-2222-222222222222"


def _write(path: Path, thread: str, session: str) -> None:
    data = json.dumps({"type": "session_meta", "payload": {"id": thread, "session_id": session}})
    encoded = (data + "\n").encode()
    path.write_bytes(
        zstandard.ZstdCompressor().compress(encoded) if path.suffix == ".zst" else encoded
    )


def test_unchanged_rollout_headers_survive_json_roundtrip(tmp_path: Path) -> None:
    day = tmp_path / "2026/09/01"
    day.mkdir(parents=True)
    parent = day / f"rollout-t-{PARENT}.jsonl"
    child = day / f"rollout-t-{CHILD}.jsonl.zst"
    _write(parent, PARENT, PARENT)
    _write(child, CHILD, PARENT)
    cache: scanner.RolloutCache = {}
    first = scanner.scan_sources(tmp_path, CODEX_LAYOUT, rollout_cache=cache)
    assert [s.session_id for s in first.sessions] == [PARENT]
    assert set(first.sessions[0].source_files) == {str(parent), str(child)}
    cache = dict(json.loads(json.dumps(cache)))
    with patch.object(scanner, "_first_record", wraps=scanner._first_record) as read:
        assert scanner.scan_sources(tmp_path, CODEX_LAYOUT, rollout_cache=cache) == first
        read.assert_not_called()
        # A replacement can retain its predecessor's modification time.
        stamp = child.stat().st_mtime_ns
        child.unlink()
        _write(child, CHILD, CHILD)
        os.utime(child, ns=(stamp, stamp))
        changed = scanner.scan_sources(tmp_path, CODEX_LAYOUT, rollout_cache=cache)
        assert {s.session_id for s in changed.sessions} == {PARENT, CHILD}
        read.assert_called_once_with(child, confined=True)
        parent.unlink()
        scanner.scan_sources(tmp_path, CODEX_LAYOUT, rollout_cache=cache)
        assert set(cache) == {str(child)}


def test_index_scan_skips_symlinked_codex_rollouts_and_directories(tmp_path: Path) -> None:
    root = tmp_path / "root"
    day = root / "2026/09/01"
    day.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    rollout = outside / f"rollout-t-{PARENT}.jsonl"
    _write(rollout, PARENT, PARENT)
    (day / rollout.name).symlink_to(rollout)
    (day.parent / "02").symlink_to(outside, target_is_directory=True)
    with patch.object(scanner, "_first_record", wraps=scanner._first_record) as read:
        assert not scanner.scan_sources(root, CODEX_LAYOUT, rollout_cache={}).sessions
        read.assert_not_called()


def test_index_scan_holds_back_session_with_symlinked_sidefile(tmp_path: Path) -> None:
    project = tmp_path / "root/project"
    side = project / "sample/subagents"
    side.mkdir(parents=True)
    (project / "sample.jsonl").write_text("{}\n")
    outside = tmp_path / "outside.jsonl"
    outside.write_text("{}\n")
    (side / "agent-side.jsonl").symlink_to(outside)
    scan = scanner.scan_sources(project.parent, rollout_cache={})
    assert not scan.sessions
    assert scan.unreadable_session_ids == {"sample"}
