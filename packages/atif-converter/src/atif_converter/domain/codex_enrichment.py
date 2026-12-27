# SPDX-License-Identifier: Apache-2.0

"""Post-conversion enrichment for Codex: restore what harbor 0.22.0 drops.

Pure function over a trajectory dict plus the rollout's raw records — no
harbor import, no I/O. The Claude Code counterpart is
:mod:`atif_converter.domain.enrichment`; this module repairs the Codex gaps
that are repairable wrap-locally and, exactly like that one, REFUSES rather
than guesses when its re-derivation disagrees with harbor.

What it repairs, by the gap it answers
--------------------------------------
``ITEM_IDS_NOT_PRESERVED``
    ``step.extra["source_uuids"]`` lists the rollout record ids that
    contributed to the step, using the SAME key the Claude Code pass writes so
    atif-duck's ``steps.source_uuids`` column means one thing for every agent.

Cache split
    ``trajectory.extra["cache_creation_total"]`` is surfaced from
    ``final_metrics.extra.total_cache_write_input_tokens``, again matching the
    Claude Code key so one query answers cache-creation for both agents.

``COMPACTION_UNHANDLED``
    ``trajectory.extra["codex_compaction_count"]`` records how many
    ``compacted`` records the rollout carried. The summaries themselves are
    not reconstructable into steps — harbor emitted none — so the count is
    the honest repair: it tells a reader the step list has a seam without
    inventing a step to mark it.

ATTRIBUTION STRATEGY: identity first, and position only where the format
leaves no id
-----------------------------------------------------------------------------
Three passes, ordered by how much they can be trusted.

1. **Tool records, by call id within a bundle.** harbor emits a tool call
   when its output arrives. Its bundle uses the request id from the call and
   the message boundary current at the output.

2. **Agent messages and web searches, by bundle.** Each non-assistant message
   flushes harbor's open bundles. Between those boundaries, ``api_call_id``
   identifies a bundle, including its empty assistant messages. The request id
   advances when a ``token_count`` closes a request that produced output.

3. **User and system message steps, by position.** These carry no id anywhere:
   harbor emits one step per non-assistant message record, in file order, with
   no bundling and nothing filtered. The walk therefore pairs them 1:1 and
   cross-checks each pairing against the converter's own message extraction
   (:func:`message_content`). The FIRST pair whose message or source
   disagrees stops this pass and records
   ``trajectory.extra["enrichment_truncated_at_step"]``: once positions
   disagree, every later pairing is suspect.

Reasoning records are attributed only to a step that actually carries
``reasoning_content``. A reasoning record belongs to the API call that
consumed it, but recent Codex builds ship the content encrypted and harbor
reads only the plaintext summary
(:attr:`~atif_converter.domain.codex_fidelity.CodexFidelityGap.REASONING_ENCRYPTED_DROPPED`),
so claiming a dropped record "contributed to" a step would overstate what the
step holds.

After all three passes, any step left with no ``source_uuids`` and any
non-assistant message record never consumed are counted into
``trajectory.extra["enrichment_unattributed_steps"]`` and
``trajectory.extra["enrichment_leftover_messages"]`` (present only when
nonzero). ``extra`` is free-form per the contract, so all of this is
contract-compatible; a truncation marker or a nonzero count means the
re-derivation disagreed with harbor and the affected attributions were
REFUSED, not guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger

from atif_converter.domain.atif import ContentPart
from atif_converter.domain.blobs import (
    BlobCollector,
    codex_attachment_ref,
    codex_audio_part,
    codex_audio_text,
    lifted_part,
)
from atif_converter.domain.codex_edges import build_codex_edges
from atif_converter.domain.codex_protocol import protocol_payload
from atif_converter.domain.trajectory_tree import iter_steps

if TYPE_CHECKING:
    from collections.abc import Sequence

_SOURCE_UUIDS = "source_uuids"
_TRUNCATED_AT = "enrichment_truncated_at_step"
#: Message records that reached no step: the silent end of the positional walk.
_LEFTOVER_MESSAGES = "enrichment_leftover_messages"

#: ATIF ``source`` values keyed by the raw Codex message role. ``developer``
#: and anything unknown land on ``system`` — the flattening named by
#: ``DEVELOPER_ROLE_FLATTENED_TO_SYSTEM``.
_ROLE_TO_SOURCE: dict[str, str] = {"user": "user", "assistant": "agent"}

#: Payload types that CONSUME a pending reasoning record, mirroring harbor's
#: normalization: each one clears ``pending_reasoning`` after reading it.
_REASONING_CONSUMERS: frozenset[str] = frozenset(
    {
        "message",
        "web_search_call",
        "function_call",
        "custom_tool_call",
        "function_call_output",
        "custom_tool_call_output",
    }
)


def _payload(record: dict[str, Any]) -> dict[str, Any]:
    payload = record.get("payload")
    return payload if isinstance(payload, dict) else {}


def message_text(payload: dict[str, Any]) -> str:
    """Replicate harbor's ``Codex._extract_message_text``, audio included.

    Every content block's ``text`` field, concatenated with NO separator —
    which is what harbor does, and the reason a two-block developer message
    reproduces as one run-together string rather than two lines. An
    ``input_audio`` item, which harbor drops, contributes
    :func:`~atif_converter.domain.blobs.codex_audio_text` in its place: its
    blob placeholder, or ``[audio: <file_id-or-url>]``. The converter reads an
    assistant message by this rule and a user or developer message by
    :func:`message_content`.
    """
    content = payload.get("content")
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict):
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
            elif block.get("type") == "input_audio":
                audio_text = codex_audio_text(block)
                if audio_text is not None:
                    parts.append(audio_text)
    return "".join(parts)


def message_content(payload: dict[str, Any]) -> str | list[ContentPart]:
    """A user or developer message's content as its step message.

    Each item is a part: its ``text``, the image or audio the pre-pass lifts
    from it (:func:`~atif_converter.domain.blobs.codex_attachment_ref`, the
    rule the pre-pass lifts message items by; a type with no ATIF part is its
    placeholder text), or, for an ``input_audio`` naming only a ``file_id`` or
    a URL, ``[audio: <file_id-or-url>]``. Any other item is dropped, as
    harbor's ``_extract_message_text`` drops it. A message holding an image
    or audio part is the list of parts; any other is their texts joined with
    no separator, which is harbor's text, audio and attachment placeholders
    aside.
    """
    content = payload.get("content")
    if not isinstance(content, list):
        return ""
    parts: list[ContentPart] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        part = lifted_part(block) or _message_item_part(block)
        if part is not None and (part.type != "text" or part.text):
            parts.append(part)
    if any(part.type != "text" for part in parts):
        return parts
    return "".join(part.text or "" for part in parts)


def _message_item_part(block: dict[str, Any]) -> ContentPart | None:
    """One message item's part: its ``text``, its media, or ``None`` (harbor drops it)."""
    text = block.get("text")
    if isinstance(text, str):
        return ContentPart(type="text", text=text)
    ref = codex_attachment_ref(block, BlobCollector(), tool_output=False)
    if ref is not None:
        return ref.content_part() or ContentPart(type="text", text=ref.placeholder())
    if block.get("type") == "input_audio":
        return codex_audio_part(block)
    return None


#: A step message as the trajectory JSON holds it: text, or ``ContentPart`` objects.
_MessageJson = str | list[dict[str, Any]]


def _message_json(payload: dict[str, Any]) -> _MessageJson:
    """:func:`message_content` as the trajectory JSON holds it."""
    content = message_content(payload)
    if isinstance(content, str):
        return content
    return [part.model_dump(mode="json", exclude_none=True) for part in content]


def _source_for_role(role: Any) -> str:
    return _ROLE_TO_SOURCE.get(role, "system") if isinstance(role, str) else "system"


@dataclass(slots=True)
class _RolloutIndex:
    """Everything the three passes need, derived from the raw records once."""

    #: (non-assistant message count, request id, call id) -> call and output records.
    by_call_id: dict[tuple[int, str, str], list[str]] = field(default_factory=dict)
    #: (non-assistant message count, request id) -> assistant message and web search records.
    by_bundle: dict[tuple[int, str], list[str]] = field(default_factory=dict)
    #: Non-assistant message records in file order: (record id, source, message
    #: as the step holds it in JSON).
    non_agent_messages: list[tuple[str, str, _MessageJson]] = field(default_factory=list)
    #: Record id -> the reasoning record it consumed.
    reasoning_for: dict[str, str] = field(default_factory=dict)
    #: ``compacted`` records seen.
    compaction_count: int = 0


def _index_rollout(
    records: list[tuple[dict[str, Any], str]], record_ids: Sequence[str] | None = None
) -> _RolloutIndex:
    """Re-derive harbor's grouping over the raw records, ids attached.

    A ``token_count`` advances the request id only after model output. Each
    non-assistant message closes all open bundles, including when the next
    assistant message still carries the same request id.
    """
    index = _RolloutIndex()
    ids = (
        [str(edge["uuid"]) for edge in build_codex_edges(records)]
        if record_ids is None
        else list(record_ids)
    )
    api_call_number = 1
    current_api_call = "api_call_1"
    saw_model_output = False
    pending_reasoning: str | None = None
    pending_calls: dict[str, tuple[str, str]] = {}
    boundary = 0

    for (record, _source_file), record_id in zip(records, ids, strict=True):
        record_type = record.get("type")
        payload = _payload(record)

        if record_type == "compacted":
            index.compaction_count += 1
            continue
        if record_type == "event_msg":
            if payload.get("type") == "token_count" and saw_model_output:
                api_call_number += 1
                current_api_call = f"api_call_{api_call_number}"
                saw_model_output = False
            continue
        if record_type != "response_item":
            continue

        item_type = payload.get("type")
        if item_type == "reasoning":
            pending_reasoning = record_id
            continue

        if _str(item_type) in _REASONING_CONSUMERS and pending_reasoning is not None:
            index.reasoning_for[record_id] = pending_reasoning
            pending_reasoning = None

        if item_type == "message":
            role = payload.get("role")
            source = _source_for_role(role)
            if role == "assistant":
                index.by_bundle.setdefault((boundary, current_api_call), []).append(record_id)
                saw_model_output = True
            else:
                index.non_agent_messages.append((record_id, source, _message_json(payload)))
                boundary += 1
            continue

        if item_type == "web_search_call":
            index.by_bundle.setdefault((boundary, current_api_call), []).append(record_id)
            saw_model_output = True
            continue

        call_id = payload.get("call_id")
        if isinstance(call_id, str) and call_id:
            if _str(item_type) in {"function_call", "custom_tool_call"}:
                pending_calls[call_id] = (current_api_call, record_id)
                saw_model_output = True
            elif _str(item_type) in {"function_call_output", "custom_tool_call_output"}:
                call = pending_calls.pop(call_id, None)
                request = call[0] if call else current_api_call
                tool_ids = index.by_call_id.setdefault((boundary, request, call_id), [])
                if call:
                    tool_ids.append(call[1])
                    # A matched output retains the call's reasoning.
                    index.reasoning_for.pop(record_id, None)
                tool_ids.append(record_id)

    return index


def _step_call_ids(step: dict[str, Any]) -> set[str]:
    """Every ``tool_call_id`` and ``source_call_id`` this step names."""
    ids: set[str] = set()
    for call in step.get("tool_calls") or []:
        if isinstance(call, dict):
            call_id = call.get("tool_call_id")
            if isinstance(call_id, str) and call_id:
                ids.add(call_id)
    observation = step.get("observation")
    if isinstance(observation, dict):
        for result in observation.get("results") or []:
            if isinstance(result, dict):
                call_id = result.get("source_call_id")
                if isinstance(call_id, str) and call_id:
                    ids.add(call_id)
    return ids


def _step_extra(step: dict[str, Any]) -> dict[str, Any]:
    extra = step.get("extra")
    return extra if isinstance(extra, dict) else {}


def _step_id(step: dict[str, Any]) -> int | None:
    step_id = step.get("step_id")
    return step_id if isinstance(step_id, int) else None


def _attach(step: dict[str, Any], ids: list[str]) -> None:
    """Merge ``ids`` into the step's ``extra.source_uuids``, order-preserving."""
    if not ids:
        return
    extra = step.get("extra")
    if not isinstance(extra, dict):
        extra = {}
        step["extra"] = extra
    existing = extra.get(_SOURCE_UUIDS)
    merged: list[str] = [str(value) for value in existing] if isinstance(existing, list) else []
    merged.extend(ids)
    extra[_SOURCE_UUIDS] = list(dict.fromkeys(merged))


def enrich_codex_trajectory(
    trajectory: dict[str, Any],
    records: list[tuple[dict[str, Any], str]],
    *,
    copy_input: bool = True,
    record_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return ``trajectory`` with Codex source attribution and cache totals.

    Parameters
    ----------
    trajectory
        The harbor Codex trajectory as a dict (``model_dump(mode="json")``).
    records
        The rollout's ``(record, source_file)`` pairs in FILE order — the same
        pairs :func:`~atif_converter.domain.codex_edges.build_codex_edges`
        reads, so the ids attributed here are the ids in ``edges.jsonl``.
    copy_input
        Deep-copy before mutating. The production caller passes ``False``
        because the harbor trajectory has no other consumer and a rollout's
        step list is large.
    record_ids
        The edge id of each of ``records``, when they are one thread's share
        of a session whose edges were built over all of its threads. Omitted,
        the ids are built over ``records`` themselves.
    """
    if copy_input:
        import copy

        trajectory = copy.deepcopy(trajectory)

    steps = trajectory.get("steps")
    if not isinstance(steps, list):
        return trajectory

    index = _index_rollout(records, record_ids)

    boundary = 0
    for step in steps:
        if not isinstance(step, dict):
            continue
        if step.get("source") != "agent":
            boundary += 1
            continue
        api_call_id = _step_extra(step).get("api_call_id")
        if not isinstance(api_call_id, str):
            continue
        attributed: list[str] = []
        for call_id in sorted(_step_call_ids(step)):
            attributed.extend(index.by_call_id.get((boundary, api_call_id, call_id), ()))
        attributed.extend(index.by_bundle.get((boundary, api_call_id), ()))
        if step.get("reasoning_content"):
            attributed += [
                index.reasoning_for[key] for key in attributed if key in index.reasoning_for
            ]
        _attach(step, attributed)

    # Pass 3 — position, over the non-assistant message steps only.
    truncated_at, leftover_messages = _attribute_non_agent_messages(steps, index.non_agent_messages)

    extra = trajectory.get("extra")
    if not isinstance(extra, dict):
        extra = {}
    _record_cache_total(trajectory, extra)
    if index.compaction_count:
        extra["codex_compaction_count"] = index.compaction_count
    if truncated_at is not None:
        extra[_TRUNCATED_AT] = truncated_at
        logger.warning(
            "codex enrichment: message attribution refused at step {} — the "
            "positional walk disagreed with harbor's step list; later steps "
            "carry no source_uuids rather than a guessed one",
            truncated_at,
        )
    unattributed = sum(
        1 for step in steps if isinstance(step, dict) and not _step_extra(step).get(_SOURCE_UUIDS)
    )
    if unattributed:
        extra["enrichment_unattributed_steps"] = unattributed
    if leftover_messages:
        extra[_LEFTOVER_MESSAGES] = leftover_messages
        logger.warning(
            "codex enrichment: {} message record(s) attributed to no step — the "
            "loss report counts them convertible, so this is real unreported loss",
            leftover_messages,
        )
    if extra:
        trajectory["extra"] = extra
    return trajectory


def _attribute_non_agent_messages(
    steps: list[Any],
    messages: list[tuple[str, str, _MessageJson]],
) -> tuple[int | None, int]:
    """Pair user/system steps with user/developer message records, 1:1.

    Returns the step id the walk refused at (``None`` when every such step
    paired cleanly) and the count of message records left unconsumed. A step is
    refused when the next unconsumed record's ATIF source or extracted message
    (:func:`message_content`) disagrees with it.

    THE TWO ENDS OF THE WALK FAIL DIFFERENTLY, and both have to be reported.
    Running out of RECORDS refuses the step, which is loud. Running out of
    STEPS is silent: the remaining records attribute to nothing, and the loss
    report still counts them convertible, so it would understate the loss with
    no marker anywhere. The leftover count is that marker.
    """
    cursor = 0
    for step in steps:
        if not isinstance(step, dict):
            continue
        source = step.get("source")
        if _str(source) not in {"user", "system"}:
            continue
        if cursor >= len(messages):
            return _step_id(step), 0
        record_id, record_source, record_message = messages[cursor]
        if record_source != source or record_message != (step.get("message") or ""):
            return _step_id(step), len(messages) - cursor
        _attach(step, [record_id])
        cursor += 1
    return None, len(messages) - cursor


@dataclass(frozen=True, slots=True)
class MessageFacts:
    """One source message's protocol markers and rendered length, without its body."""

    tags: dict[str, Any]
    length: int


def project_codex_messages(
    records: list[tuple[dict[str, Any], str]],
    record_keys: Sequence[str],
) -> dict[str, MessageFacts]:
    """Prepare the conversion stream after raw edges, census and archive data have been read."""
    facts: dict[str, MessageFacts] = {}
    for i, ((record, source), key) in enumerate(zip(records, record_keys, strict=True)):
        if record.get("type") != "response_item":
            continue
        raw = _payload(record)
        if raw.get("type") not in ("message", "encrypted_content", "agent_message"):
            continue
        projected, tags = protocol_payload(raw)
        if projected is not raw:
            records[i] = ({**record, "payload": projected}, source)
        # An assistant bundle joins non-empty messages with two newlines.
        length = len(message_text(projected)) if projected.get("role") == "assistant" else 0
        facts[key] = MessageFacts(tags, length)
    return facts


def mark_codex_messages(trajectory: dict[str, Any], facts: dict[str, MessageFacts]) -> None:
    """Associate phases with the actual source messages of each enriched step.

    A mixed bundle has one half-open character range per source message in
    step.message. Consumers can select a final answer without copying the
    original transcript or guessing the separator.
    """
    for step in iter_steps(trajectory):
        extra = _step_extra(step)
        items = [(key, facts[key]) for key in extra.get(_SOURCE_UUIDS, ()) if key in facts]
        if not any(item.tags for _, item in items):
            continue
        if len(items) == 1:
            extra.update(items[0][1].tags)
            continue
        parts: list[dict[str, Any]] = []
        offset = 0
        for key, item in items:
            if offset and item.length:
                offset += len("\n\n")
            parts.append(
                {"source_uuid": key, "start": offset, "end": offset + item.length, **item.tags}
            )
            offset += item.length
        extra["codex_messages"] = parts
        phases = {part.get("phase") for part in parts}
        if len(phases) == 1 and None not in phases:
            extra["phase"] = phases.pop()


def _record_cache_total(trajectory: dict[str, Any], extra: dict[str, Any]) -> None:
    """Surface the cache-creation total under the Claude Code key.

    harbor puts the Codex figure in
    ``final_metrics.extra.total_cache_write_input_tokens`` and the Claude Code
    figure in ``final_metrics.extra.cache_creation_input_tokens``. One name
    reaches SQL, so the Codex value is republished under
    ``trajectory.extra["cache_creation_total"]`` — the key the enrichment pass
    for Claude Code already writes and the corpus already carries.
    """
    final_metrics = trajectory.get("final_metrics")
    if not isinstance(final_metrics, dict):
        return
    metrics_extra = final_metrics.get("extra")
    if not isinstance(metrics_extra, dict):
        return
    total = metrics_extra.get("total_cache_write_input_tokens")
    if isinstance(total, int):
        extra["cache_creation_total"] = total


def _str(value: object) -> str | None:
    """``value`` when it is a string, else ``None``: a set-membership key that cannot raise.

    A transcript field can hold any JSON value, and an object or a list is unhashable, so
    testing one against a set raised ``TypeError`` past the converter (found by the fuzzer).
    A non-string value never matched one of these string sets, so no result changes.
    """
    return value if isinstance(value, str) else None
