# SPDX-License-Identifier: Apache-2.0

"""Convert one Copilot turn log or Hermes message log from a SQLite snapshot."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import TYPE_CHECKING, Any

from atif_converter.domain.agents import AgentSource
from atif_converter.domain.edges import edge_to_jsonl_line
from atif_converter.domain.errors import EmptySessionError, InvalidSessionInput
from atif_converter.domain.fidelity import AnyRecordType, LossReport
from atif_converter.domain.native_values import native_timestamp, tool_arguments
from atif_converter.domain.session_events import bound_payload, session_event_to_jsonl_line
from atif_converter.infrastructure.harbor_adapter import ConversionResult, validate_trajectory
from atif_converter.infrastructure.sqlite_sessions import SqliteSession, read_sqlite_session

if TYPE_CHECKING:
    from pathlib import Path


def _timestamp(row: dict[str, Any]) -> str | None:
    value = row.get("timestamp", row.get("created_at"))
    return native_timestamp(value, milliseconds=False)


def hermes_content(cell: str) -> str:
    """Decode Hermes structured content, keeping inline image data out of searchable text."""
    if not cell.startswith("\x00json:"):
        return cell
    try:
        value = json.loads(cell[6:])
    except json.JSONDecodeError:
        return cell
    if isinstance(value, str):
        return value
    parts = value if isinstance(value, list) else [value]
    return "\n".join(
        part if isinstance(part, str) else str(part.get("text", f"[{part.get('type', 'content')}]"))
        for part in parts
        if isinstance(part, str | dict)
    )


def _tool_calls(value: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    if value is None or value == "":
        return calls
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            msg = "invalid JSON tool calls in messages.tool_calls"
            raise InvalidSessionInput(msg) from exc
    if not isinstance(value, list):
        msg = "expected a list in messages.tool_calls"
        raise InvalidSessionInput(msg)
    for call in value:
        function = call.get("function", call) if isinstance(call, dict) else None
        if (
            not isinstance(function, dict)
            or not isinstance(call.get("id"), str)
            or not isinstance(function.get("name"), str)
        ):
            msg = "expected an id and function name in messages.tool_calls"
            raise InvalidSessionInput(msg)
        calls.append(
            {
                "tool_call_id": call["id"],
                "function_name": function["name"],
                "arguments": tool_arguments(function.get("arguments")),
            }
        )
    return calls


class _MessageLog:
    def __init__(self, path: Path, session: SqliteSession, *, pointer: bool) -> None:
        self.path = path
        self.session = session
        self.pointer = pointer
        self.steps: list[dict[str, Any]] = []
        self.edges: list[str] = []
        self.counts: Counter[AnyRecordType] = Counter()
        self.converted = 0
        self.calls: dict[str, dict[str, Any]] = {}
        self.refs: list[tuple[dict[str, Any], str, str]] = []

    def edge(
        self, uuid: str, kind: str, ts: str | None, tool_ids: list[str], parent: str | None = None
    ) -> None:
        self.counts[kind] += 1
        self.edges.append(
            edge_to_jsonl_line(
                {
                    "uuid": uuid,
                    "parent_uuid": parent,
                    "type": kind,
                    "ts": ts,
                    "source_file": self.path.name,
                    "is_sidechain": False,
                    "is_compact_summary": False,
                    "tool_use_ids": tool_ids,
                }
            )
        )

    def step(self, role: str, content: str, ts: str | None, uuid: str) -> dict[str, Any]:
        step: dict[str, Any] = {
            "step_id": len(self.steps) + 1,
            "source": role,
            "message": content,
            "extra": {"source_uuids": [uuid]},
        }
        if ts:
            step["timestamp"] = ts
        self.steps.append(step)
        return step

    def cell(self, owner: dict[str, Any], field: str, row: dict[str, Any], col: str) -> None:
        value = row[col]
        if not isinstance(value, str):
            msg = f"expected text in messages.{col}"
            raise InvalidSessionInput(msg)
        owner[field] = hermes_content(value) if field == "content" else value
        if self.pointer:
            ref = json.dumps(
                {
                    "v": 1,
                    "kind": "sqlite",
                    "path": str(self.path.absolute()),
                    "table": "messages",
                    "key_col": self.session.key_col,
                    "key_val": row["_atif_key"],
                    "val_col": col,
                    **({"active_only": True} if self.session.has_visibility else {}),
                    **({"encoding": "hermes_content"} if field == "content" else {}),
                    "sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
                },
                separators=(",", ":"),
            )
            self.refs.append((owner, field, ref))

    def copilot_turn(self, row: dict[str, Any], uuid: str, ts: str | None) -> None:
        """Each non-empty half of a turn is its own message record, step and edge."""
        parent: str | None = None
        for col, role, kind in (
            ("user_message", "user", "user"),
            ("assistant_response", "agent", "assistant"),
        ):
            text = row.get(col)
            if isinstance(text, str) and text:
                half = f"{uuid}:{role}"
                self.step(role, text, ts, half)
                self.edge(half, kind, ts, [], parent)
                self.converted += 1
                parent = half
        if parent is None:
            self.edge(uuid, "turn", ts, [])

    def hermes_message(self, row: dict[str, Any], uuid: str, ts: str | None) -> None:
        if row["_atif_withdrawn"]:
            self.edge(uuid, "withdrawn", ts, [])
            return
        role = str(row.get("role"))
        content_col = "content" if "content" in row else "text"
        ids: list[str] = []
        if role in {"system", "user", "assistant"}:
            content = hermes_content(row.get(content_col) or "")
            step = self.step("agent" if role == "assistant" else role, content, ts, uuid)
            if role == "assistant":
                for col in ("reasoning_content", "reasoning"):
                    if row.get(col):
                        self.cell(step, "reasoning_content", row, col)
                        break
                if calls := _tool_calls(row.get("tool_calls")):
                    step["tool_calls"] = calls
                    ids = [call["tool_call_id"] for call in calls]
                    self.calls.update(dict.fromkeys(ids, step))
            self.converted += 1
        elif role in {"tool", "tool_result"} and row.get(content_col) is not None:
            call_id = str(row.get("tool_call_id") or "")
            result: dict[str, Any] = {}
            if call_id in self.calls:
                step = self.calls[call_id]
                step["extra"]["source_uuids"].append(uuid)
                result["source_call_id"] = call_id
                ids = [call_id]
            else:
                step = self.step("agent", "", ts, uuid)
            self.cell(result, "content", row, content_col)
            step.setdefault("observation", {"results": []})["results"].append(result)
            self.converted += 1
        self.edge(uuid, role, ts, ids)


def convert_sqlite_and_audit(
    path: Path,
    *,
    agent: AgentSource | str,
    session_id: str | None = None,
    pointer: bool = False,
    confined_root: Path | None = None,
) -> tuple[ConversionResult, LossReport]:
    """Convert one selected session, recording heavy indexed cells by primary key and digest."""
    agent = AgentSource(agent)
    if agent not in (AgentSource.HERMES, AgentSource.COPILOT):
        msg = f"no SQLite session format for {agent}"
        raise InvalidSessionInput(msg)
    session = read_sqlite_session(
        path,
        copilot=agent is AgentSource.COPILOT,
        session_id=session_id,
        confined_root=confined_root or (path.absolute().parent if pointer else None),
    )
    log = _MessageLog(path, session, pointer=pointer)
    header = session.header
    ts = _timestamp(header)
    sid = session.session_id
    log.edge(f"session:{sid}", "session", ts, [])
    metadata = {
        k: header[k]
        for k in ("cwd", "branch", "created_at", "updated_at", "title", "name", "platform")
        if header.get(k) is not None
    }
    bounded, size, truncated = bound_payload(metadata)
    event = session_event_to_jsonl_line(
        {
            "seq": 0,
            "uuid": f"session:{sid}",
            "event_type": "session",
            "ts": ts,
            "source_file": path.name,
            "is_sidechain": False,
            "payload": bounded,
            "payload_bytes": size,
            "payload_truncated": truncated,
        }
    )
    parse = log.copilot_turn if agent is AgentSource.COPILOT else log.hermes_message
    for row in session.rows:
        parse(row, f"{sid}:{row['_atif_key']}", _timestamp(row))
    if not log.steps:
        msg = f"no convertible messages in session {sid!r}"
        raise EmptySessionError(msg)
    extra = dict(metadata)
    if branch := extra.pop("branch", None):
        extra["git"] = {"branch": branch}
    trajectory = {
        "schema_version": "ATIF-v1.7",
        "session_id": sid,
        "agent": {
            "name": agent.value,
            "version": str(header.get("version") or "unknown"),
            "extra": extra,
        },
        "steps": log.steps,
    }
    errors = validate_trajectory(trajectory)
    for owner, field, ref in log.refs:
        del owner[field]
        owner["_reasoning_ref" if field == "reasoning_content" else "_content_ref"] = ref
    dropped = sum(log.counts.values()) - 1 - log.converted
    report = LossReport(
        record_counts=dict(log.counts),
        records_converted=log.converted,
        records_captured=1,
        records_dropped=dropped,
        gaps_observed=frozenset({f"{agent.value}_records_dropped"}) if dropped else frozenset(),
    )
    return ConversionResult(trajectory, errors, tuple(log.edges), (event,)), report
