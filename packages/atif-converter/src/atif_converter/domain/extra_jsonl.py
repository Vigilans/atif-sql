# SPDX-License-Identifier: Apache-2.0

"""Project Copilot events, OpenClaw roles and Pi branch entries into ATIF steps."""

from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from atif_converter.domain.edges import edge_to_jsonl_line
from atif_converter.domain.errors import InvalidSessionInput
from atif_converter.domain.fidelity import AnyRecordType, LossReport
from atif_converter.domain.native_values import native_timestamp, tool_arguments
from atif_converter.domain.session_events import bound_payload, session_event_to_jsonl_line
from atif_converter.domain.source_refs import SourceRecord

type Row = dict[str, Any]
_UUID_HEX_LENGTH = 32


def _timestamp(row: Row) -> str | None:
    value = row.get("timestamp")
    if (
        value is None
        and row.get("type") == "message"
        and isinstance(message := row.get("message"), dict)
    ):
        value = message.get("timestamp")
    return native_timestamp(value, milliseconds=True)


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(_text(part) for part in value)
    if isinstance(value, dict):
        if value.get("type") == "text":
            return str(value.get("text", ""))
        if value.get("type") == "image":
            return "[image]"
    return "" if value is None else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _blocks(message: Row, *kinds: str) -> list[Row]:
    parts = message.get("content")
    return (
        [p for p in parts if isinstance(p, dict) and p.get("type") in kinds]
        if isinstance(parts, list)
        else []
    )


def payload_text(row: Row, selector: str) -> str:
    """Render a heavy field identically during conversion and late dereference."""
    match selector:
        case "copilot_reasoning":
            value = row["data"]["reasoningText"]
        case "copilot_output":
            data = row["data"]
            result = next(
                (data[k] for k in ("error", "result", "output") if data.get(k) is not None), None
            )
            value = (
                result.get("content", result.get("message", result))
                if isinstance(result, dict)
                else result
            )
        case "openclaw_output":
            value = row["content"]
        case "pi_reasoning":
            return "\n\n".join(
                str(part["thinking"])
                for part in _blocks(row["message"], "thinking")
                if part.get("thinking")
            )
        case "pi_output":
            value = row["message"]["content"]
        case "pi_bash_output":
            value = row["message"]["output"]
        case _:
            msg = f"unrecognized native JSONL payload selector: {selector}"
            raise ValueError(msg)
    return _text(value)


def _payload(row: Row, selector: str) -> str:
    return row.selector(selector) if isinstance(row, SourceRecord) else payload_text(row, selector)


def _object(value: Any) -> Row:
    if not isinstance(value, dict):
        msg = "expected a JSON object"
        raise TypeError(msg)
    return value


def _pi_metrics(usage: Row) -> Row:
    if not isinstance(usage.get("cost") or {}, dict):
        msg = "expected a cost object"
        raise TypeError(msg)
    metrics: Row = {}
    inputs = [usage[key] for key in ("input", "cacheRead", "cacheWrite") if key in usage]
    if inputs:
        metrics["prompt_tokens"] = sum(inputs)
    if "output" in usage:
        metrics["completion_tokens"] = usage["output"]
    if "cacheRead" in usage:
        metrics["cached_tokens"] = usage["cacheRead"]
    extra = {
        name: usage[key]
        for key, name in (
            ("cacheWrite", "cache_creation_input_tokens"),
            ("totalTokens", "total_tokens"),
        )
        if key in usage
    }
    if extra:
        metrics["extra"] = extra
    if "total" in (cost := usage.get("cost") or {}):
        metrics["cost_usd"] = cost["total"]
    return metrics


def _final_metrics(steps: list[Row]) -> Row:
    totals: Row = {"total_steps": len(steps)}
    metrics = [step["metrics"] for step in steps if "metrics" in step]
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "cost_usd"):
        if values := [m[key] for m in metrics if key in m]:
            totals[f"total_{key}"] = sum(values)
    extras = [m["extra"] for m in metrics if "extra" in m]
    for key, name in (
        ("cache_creation_input_tokens", "total_cache_creation_input_tokens"),
        ("total_tokens", "total_tokens"),
    ):
        if values := [e[key] for e in extras if key in e]:
            totals.setdefault("extra", {})[name] = sum(values)
    return totals


def _branch(rows: list[Row]) -> list[int]:
    entries = {
        r["id"]: i
        for i, r in enumerate(rows)
        if r.get("type") != "session" and isinstance(r.get("id"), str)
    }
    parents = {r.get("parentId") for r in rows if isinstance(r.get("parentId"), str)}
    if not entries:
        return list(range(len(rows)))
    leaf = next((key for key in reversed(entries) if key not in parents), None)
    chain: list[int] = []
    seen: set[str] = set()
    while leaf is not None:
        if leaf in seen or leaf not in entries:
            msg = "Pi branch contains a cycle or a missing parent"
            raise InvalidSessionInput(msg)
        seen.add(leaf)
        index = entries[leaf]
        chain.append(index)
        leaf = rows[index].get("parentId")
    return [i for i, r in enumerate(rows) if r.get("type") == "session"] + list(reversed(chain))


@dataclass
class _Steps:
    steps: list[Row] = field(default_factory=list)
    calls: dict[str, Row] = field(default_factory=dict)
    pending: defaultdict[str, deque[str]] = field(default_factory=lambda: defaultdict(deque))
    tool_ids_by_record: defaultdict[str, list[str]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def step(self, row: Row, uid: str, source: str, text: str) -> Row:
        step: Row = {
            "step_id": len(self.steps) + 1,
            "source": source,
            "message": text,
            "extra": {"source_uuids": [uid]},
        }
        if stamp := _timestamp(row):
            step["timestamp"] = stamp
        self.steps.append(step)
        return step

    def call(self, step: Row, call_id: str, name: str, args: Any) -> None:
        step.setdefault("tool_calls", []).append(
            {"tool_call_id": call_id, "function_name": name, "arguments": tool_arguments(args)}
        )
        self.calls[call_id] = step
        self.tool_ids_by_record[step["extra"]["source_uuids"][0]].append(call_id)
        self.pending[name].append(call_id)

    def result(
        self,
        row: Row,
        uid: str,
        call_id: str | None,
        selector: str,
        *,
        is_error: bool | None = None,
    ) -> bool:
        owner = self.calls.get(call_id) if call_id else None
        if owner is None:
            return False
        obs = owner.setdefault("observation", {"results": []})
        result: Row = {"source_call_id": call_id, "content": _payload(row, selector)}
        if is_error is not None:
            result["extra"] = {"is_error": is_error}
        obs["results"].append(result)
        if call_id is not None and call_id not in self.tool_ids_by_record[uid]:
            self.tool_ids_by_record[uid].append(call_id)
        if uid not in owner["extra"]["source_uuids"]:
            owner["extra"]["source_uuids"].append(uid)
        return True

    def copilot(self, row: Row, uid: str) -> bool:
        data = row.get("data", {})
        if not isinstance(data, dict):
            msg = "expected data object"
            raise TypeError(msg)
        match row.get("type"):
            case "user.message":
                self.step(row, uid, "user", _text(data.get("content")))
            case "assistant.message":
                step = self.step(row, uid, "agent", _text(data.get("content")))
                if data.get("reasoningText"):
                    step["reasoning_content"] = _payload(row, "copilot_reasoning")
                requests = data.get("toolRequests") or []
                if not isinstance(requests, list) or not all(isinstance(c, dict) for c in requests):
                    msg = "expected toolRequests list of objects"
                    raise TypeError(msg)
                for call in requests:
                    self.call(step, call["toolCallId"], call["name"], call.get("arguments"))
            case "tool.execution_start":
                call_id = data["toolCallId"]
                if call_id in self.calls:
                    self.calls[call_id]["extra"]["source_uuids"].append(uid)
                    self.tool_ids_by_record[uid].append(call_id)
                else:
                    self.call(
                        self.step(row, uid, "agent", ""),
                        call_id,
                        data["toolName"],
                        data.get("arguments"),
                    )
            case "tool.execution_complete" | "tool.execution_end":
                is_error = data.get("error") is not None or data.get("success") is False
                return self.result(
                    row, uid, data.get("toolCallId"), "copilot_output", is_error=is_error
                )
            case _:
                return False
        return True

    def openclaw(self, row: Row, uid: str) -> bool:
        if row.get("type") == "message":
            return self.session_message(row, uid)
        match role := row.get("role"):
            case "user" | "assistant" | "system":
                self.step(
                    row, uid, "agent" if role == "assistant" else role, _text(row.get("content"))
                )
            case "tool":
                call_id = row.get("tool_call_id") or row.get("toolCallId") or uid
                self.call(self.step(row, uid, "agent", ""), call_id, row["name"], row.get("input"))
            case "tool_result":
                queue = self.pending[row.get("name", "")]
                call_id = (
                    row.get("tool_call_id")
                    or row.get("toolCallId")
                    or (queue[0] if queue else None)
                )
                if call_id is not None and call_id in queue:
                    queue.remove(call_id)
                return self.result(row, uid, call_id, "openclaw_output")
            case _:
                return False
        return True

    def pi(self, row: Row, uid: str) -> bool:
        if row.get("type") == "compaction":
            step = self.step(row, uid, "system", _text(row.get("summary")))
            step["extra"]["is_compact_summary"] = True
            return True
        if row.get("type") == "message":
            return self.session_message(row, uid)
        return False

    def session_message(self, row: Row, uid: str) -> bool:
        message = row["message"]
        if not isinstance(message, dict):
            msg = "expected message object"
            raise TypeError(msg)
        match role := message.get("role"):
            case "user" | "system":
                self.step(row, uid, role, _text(message.get("content")))
            case "assistant":
                text = message.get("content")
                step = self.step(
                    row,
                    uid,
                    "agent",
                    text if isinstance(text, str) else _text(_blocks(message, "text")),
                )
                if message.get("model"):
                    step["model_name"] = message["model"]
                if payload_text(row, "pi_reasoning"):
                    step["reasoning_content"] = _payload(row, "pi_reasoning")
                for call in _blocks(message, "toolCall", "tool_use"):
                    self.call(
                        step, call["id"], call["name"], call.get("arguments", call.get("input"))
                    )
                if (usage := message.get("usage")) and (metrics := _pi_metrics(_object(usage))):
                    step["metrics"] = metrics
            case "toolResult":
                return self.result(
                    row,
                    uid,
                    message.get("toolCallId"),
                    "pi_output",
                    is_error=message.get("isError"),
                )
            case "bashExecution":
                step = self.step(row, uid, "agent", "")
                step["llm_call_count"] = 0
                self.call(step, uid, "bash", {"command": message["command"]})
                self.result(row, uid, uid, "pi_bash_output")
                if "exitCode" in message:
                    step["observation"]["results"][0]["extra"] = {"exit_code": message["exitCode"]}
            case _:
                return False
        return True


def _event(row: Row, edge: Row, seq: int) -> str:
    payload, size, truncated = bound_payload(row)
    return session_event_to_jsonl_line(
        {
            **edge,
            "seq": seq,
            "event_type": edge["type"],
            "subtype": None,
            "tool_use_id": None,
            "payload": payload,
            "payload_bytes": size,
            "payload_truncated": truncated,
        }
    )


def project_jsonl(
    rows: list[Row], agent: str, sid: str, source: str
) -> tuple[Row, tuple[str, ...], tuple[str, ...], LossReport]:
    """Build one trajectory, its raw-record edges, bounded metadata events and census."""
    builder = _Steps()
    convert = {"copilot": builder.copilot, "openclaw": builder.openclaw, "pi": builder.pi}[agent]
    active = _branch(rows) if agent == "pi" else list(range(len(rows)))
    active_set = set(active)
    edges: list[Row] = []
    counts: Counter[AnyRecordType] = Counter()

    def entry_uuid(value: str) -> str:
        return f"{sid}:{value}" if agent == "pi" or len(value) < _UUID_HEX_LENGTH else value

    for index, row in enumerate(rows):
        kind = row.get("type") or row.get("role") or "unknown"
        counts[kind] += 1
        data = row.get("data")
        edges.append(
            {
                "uuid": entry_uuid(uid) if (uid := row.get("id")) else f"{sid}:line:{index + 1}",
                "parent_uuid": entry_uuid(parent) if (parent := row.get("parentId")) else None,
                "type": kind,
                "ts": _timestamp(row),
                "source_file": source,
                "is_sidechain": index not in active_set,
                "is_compact_summary": kind == "compaction",
                "message_id": data.get("messageId") if isinstance(data, dict) else None,
                "tool_use_ids": [],
            }
        )
    events: list[str] = []
    converted = 0
    gaps: set[str] = {"pi_off_branch"} if len(active_set) < len(rows) else set()
    for i in active:
        row, edge = rows[i], edges[i]
        if convert(row, edge["uuid"]):
            edge["tool_use_ids"] = builder.tool_ids_by_record.get(edge["uuid"], [])
            converted += 1
        elif edge["type"] in (
            "session",
            "session.start",
            "assistant.turn_start",
            "session_info",
            "model_change",
            "thinking_level_change",
            "branch_summary",
            "label",
        ):
            events.append(_event(row, edge, len(events)))
        else:
            gaps.add(f"{agent}_unmapped_record")
    header = next((row for row in rows if row.get("type") in ("session", "session.start")), {})
    data = header.get("data", header)
    context = data.get("context", data) if isinstance(data, dict) else None
    if not isinstance(data, dict) or not isinstance(context, dict):
        msg = "expected session header data object"
        raise TypeError(msg)
    agent_extra: Row = {}
    if "cwd" in context:
        agent_extra["cwd"] = context["cwd"]
    if "branch" in context:
        agent_extra["git"] = {"branch": context["branch"]}
    extra: Row = {}
    if agent == "pi" and header:
        extra.update({key: header[key] for key in ("id", "parentSession") if key in header})
        if "timestamp" in header:
            extra["timestamp"] = _timestamp(header)
    trajectory = {
        "schema_version": "ATIF-v1.7",
        "session_id": sid,
        "agent": {
            "name": agent,
            "version": str(data.get("copilotVersion", data.get("version", "unknown"))),
            **({"extra": agent_extra} if agent_extra else {}),
        },
        "steps": builder.steps,
        "extra": extra,
    }
    if any("metrics" in step for step in builder.steps):
        trajectory["final_metrics"] = _final_metrics(builder.steps)
    report = LossReport(
        record_counts=dict(counts),
        records_converted=converted,
        records_captured=len(events),
        records_dropped=len(rows) - converted - len(events),
        gaps_observed=frozenset(gaps),
    )
    return trajectory, tuple(map(edge_to_jsonl_line, edges)), tuple(events), report
