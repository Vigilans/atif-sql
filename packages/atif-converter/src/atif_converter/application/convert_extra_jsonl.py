# SPDX-License-Identifier: Apache-2.0

"""Convert and audit one Copilot, OpenClaw or Pi transcript."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from atif_converter.domain.errors import ConversionError, EmptySessionError, InvalidSessionInput
from atif_converter.domain.extra_jsonl import project_jsonl
from atif_converter.domain.fidelity import LossReport
from atif_converter.domain.source_refs import externalize_refs
from atif_converter.infrastructure.harbor_adapter import ConversionResult, validate_trajectory
from atif_converter.infrastructure.raw_records import native_source_file, native_transcript
from atif_converter.infrastructure.source_archive import SourceArchiveWriter


def _session_metadata(
    path: Path, root: Path | None, archive: SourceArchiveWriter | None
) -> dict[str, Any]:
    directory = next(
        (
            p
            for p in path.parents
            if p.name == "sessions"
            and (root is None or p.absolute().is_relative_to(root.absolute()))
        ),
        path.parent,
    )
    index_path = directory / "sessions.json"
    try:
        with native_source_file(index_path, root) as index:
            rows = json.load(index)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    if not isinstance(rows, dict | list):
        return {}
    sid = path.stem
    base_sid = sid.split("-topic-", 1)[0]
    exact: list[dict[str, Any]] = []
    relocated: list[dict[str, Any]] = []
    by_id: list[dict[str, Any]] = []
    by_base: list[dict[str, Any]] = []
    relative = path.relative_to(directory).as_posix()
    base_matches = 0
    for entry in rows.values() if isinstance(rows, dict) else rows:
        if not isinstance(entry, dict):
            continue
        ids = (entry.get("id"), entry.get("sessionId"))
        base_matches += base_sid in ids
        filename = entry.get("sessionFile")
        if isinstance(filename, str) and filename:
            recorded = Path(filename.replace("\\", "/"))
            if (directory / recorded).absolute() == path.absolute():
                exact.append(entry)
            elif (
                (PurePosixPath(filename).is_absolute() or PureWindowsPath(filename).is_absolute())
                and not recorded.is_relative_to(directory.absolute())
                and recorded.as_posix().endswith("/" + relative)
            ):
                relocated.append(entry)
            continue
        if sid in ids:
            by_id.append(entry)
        elif base_sid in ids:
            by_base.append(entry)
    matches = exact or relocated or by_id or (by_base if base_matches == 1 else [])
    if len(matches) != 1:
        return {}
    selected = matches[0]
    if archive is not None:
        data = json.dumps([selected], ensure_ascii=False).encode()
        with archive.member(index_path) as sink:
            sink(data)
        archive.record(index_path, size=len(data), sha256=hashlib.sha256(data).digest())
    return selected


def convert_extra_jsonl_and_audit(
    path: Path,
    *,
    agent: str,
    pointer: bool = False,
    archive: SourceArchiveWriter | None = None,
    confined_root: Path | None = None,
) -> tuple[ConversionResult, LossReport]:
    """Convert the selected transcript, keeping the step-to-source byte spans in pointer mode."""
    if path.suffix != ".jsonl" or agent not in ("copilot", "openclaw", "pi"):
        msg = f"expected a Copilot, OpenClaw or Pi session JSONL file: {path}"
        raise InvalidSessionInput(msg)
    sid = path.parent.name if agent == "copilot" and path.name == "events.jsonl" else path.stem
    unreadable = 0
    try:
        with native_transcript(
            path, pointer=pointer, archive=archive, confined_root=confined_root
        ) as raw:
            rows = [row for row in raw if isinstance(row, dict)]
            unreadable = getattr(raw, "malformed", 0) + len(raw) - len(rows)
            trajectory, edges, events, report = project_jsonl(rows, agent, sid, path.name)
            if agent == "openclaw":
                trajectory["extra"].update(_session_metadata(path, confined_root, archive))
            errors = validate_trajectory(trajectory)
    except FileNotFoundError as exc:
        msg = f"missing session JSONL file: {path}"
        raise InvalidSessionInput(msg) from exc
    except (AttributeError, KeyError, TypeError, UnicodeDecodeError, ValueError) as exc:
        msg = f"malformed {agent} transcript {path}: {exc}"
        raise ConversionError(msg) from exc
    if not trajectory["steps"]:
        if unreadable:
            msg = f"malformed {agent} transcript {path}: {unreadable} unreadable line(s)"
            raise ConversionError(msg)
        msg = f"no convertible events in {path}"
        raise EmptySessionError(msg)
    if pointer:
        externalize_refs(trajectory)
    return ConversionResult(trajectory, errors, edges, events), report
