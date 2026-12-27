# SPDX-License-Identifier: Apache-2.0

"""The converter-owned version of what a conversion produces.

The package version (``converter_version`` in ``meta.json``) moves with every
release, including ones that change nothing a corpus holds. This number moves
only when the artifacts a conversion writes change shape or meaning, so a
materialize pass can re-convert exactly the sessions an older converter wrote:
materialize stamps it into every ``meta.json`` as ``converter_schema`` and
treats a session recording a different value as stale, whether or not its
source moved. A source-removed session re-converts from its raw source archive.

THE RULE: bump this in the same commit as any change that can alter a byte of
any artifact for any input. A refactor that provably changes no output does not
bump it. ``packages/atif-converter/tests/test_converter_schema_version.py`` pins
a digest of the converter's code (docstrings and comments excluded) beside this
value, so any converter code change fails that test until someone decides:
bump if output can change, then re-pin the digest either way.

History:

* 1 — every converter before this constant existed (implicit).
* 2 — ``session_events.jsonl`` (hooks, injected context, API errors,
  compaction boundaries, cost-state, mode changes); ``records_captured`` in
  ``loss_report.json`` and the structural gaps reported only when enrichment
  didn't repair them; an unpriced model yields ``total_cost_usd`` NULL instead
  of $0; ``final_metrics.extra.reported_cost_usd`` from Claude Code's
  ``cost-state``; local price overrides for claude-opus-5-5 / claude-fable-5-1.
  In the same version: inline base64 attachments replaced by blob placeholders
  (and the bytes handed out for the corpus blob store); typed ``is_error`` /
  ``exit_code`` / ``interrupted`` / ``images`` on observation results;
  ``agent_id`` read from ``agentId`` and filled on every sidechain step;
  ``trajectory.extra.subagents`` from the ``agent-*.meta.json`` sidecars.
  Both change sets ship together and no corpus was ever stamped with only one
  of them, so one bump separates every version-1 session from every version-2
  one.
* 3 — harbor 0.23.0: every priced Claude Code step carries
  ``metrics.cost_usd`` and ``metrics.extra.cost_source`` (an unpriced step
  carries neither), and ``meta.json`` records ``harbor_version`` 0.23.0. Prices
  from litellm v1.102.0, which also prices claude-fable-5-1, so its local
  override retired and its sessions are labeled ``litellm_estimate``.
* 4 — Codex ``is_error`` / ``exit_code`` for code-mode ``exec`` scripts, from
  the script's own header and the items its nested commands, MCP calls and
  patches complete; ``is_error`` from the ``status`` of ``FileChange`` and
  ``CollabAgentToolCall`` items.
* 5 — Claude Code ``agent.extra`` lists (``cwds``, ``git_branches``,
  ``agent_ids``) in first-seen order instead of set order, so a session
  converts to the same bytes in every process.
* 6 — prices from litellm v1.103.2, whose arithmetic bills cache writes and
  cache reads at the input rate for a model that publishes no cache-creation
  or cache-read rate (every OpenAI text model's cache writes, and cached
  tokens of the 46 entries with no cache-read rate), where v1.102.0 billed
  them $0. The table also adds flex rates for gpt-5.1 and gpt-5.2 and moves
  o4-mini's flex cache-read rate. ``total_cost_usd`` and ``metrics.cost_usd``
  change for every such session.
* 7 — harbor 0.24.0: ``meta.json`` records ``harbor_version`` 0.24.0. The
  Claude Code port itself puts each event's ``agentId`` on every step the
  event becomes (prompts, tool results and turns, which enrichment filled
  before) and writes ``is_sidechain`` and ``agent_id`` right after ``id`` in
  ``extra``, harbor's key order; a snake_case ``agent_id`` key names no
  subagent (harbor #3434). A Codex tool output that is a list of content blocks or
  items is its text parts joined by newlines, with an inline image as its blob
  placeholder, where it was Python's ``str()`` of the list; a non-string
  ``output`` inside an output object is its JSON text; a JSON scalar output
  keeps its raw text (harbor #3467). A Codex ``web_search_call`` carries its
  item id, or ``<api call>_web_search_<n>``, where its id was empty (harbor
  #2972).
* 8 — every Codex tool output image the port writes a blob placeholder for is
  lifted by the pre-pass too: an MCP ``image`` block with inline base64 (by
  ``mimeType`` or ``mime_type``), and an ``input_image`` whose data URL
  carries parameters or whose base64 is wrapped. Its bytes reach the blob
  store, its result carries ``extra.images``, and a tool output list the port
  dumps as JSON (one element of an unknown type) holds the placeholder item
  where it held the base64. Placeholder text is unchanged.
* 9 — a Codex code-mode ``exec`` script's nested MCP calls and commands (the
  ``McpToolCall`` / ``CommandExecution`` items attributed to it) are tool
  calls of their own on its step, after the ``exec`` call, with
  ``extra.nested_in``, ``via`` and ``duration_ms``, and one result each
  carrying its content and its own ``is_error`` / ``exit_code`` (and
  ``images``: the pre-pass lifts images out of those items' MCP results too).
  The ``exec`` result's own fields are unchanged.
* 10 — prices from litellm v1.104.2. Upstream now prices claude-opus-5-5 at the
  rates its local override carried, so that override retired and its sessions
  are labeled ``litellm_estimate``. The table adds 34 ids (GPT-6 Luna and Sol, and
  Bedrock ids of Claude Opus 5.5, Mythos 5 and 5.1, and Fable 5 among them), rates
  for ``anthropic.claude-mythos-preview``, Bedrock's EU regional rates for
  ``eu.anthropic.claude-opus-4-5-20251101-v1:0`` and a 1h cache-write rate for
  ``jp.anthropic.claude-opus-4-7``. It drops the priority rates of gpt-5.1-codex,
  gpt-5.1-codex-mini, gpt-5.2-codex and gpt-5.1/5.2/5.3-chat-latest, so a priority
  step on those bills at the standard rates. Upstream deleted the models past their
  deprecation date (Claude 3.x, claude-opus-4-1, claude-opus-4-20250514,
  claude-sonnet-4-20250514 and older GPT-4 ids among them), so a session on one of
  those is unpriced.
* 11 — prices from litellm v1.106.3, with its threshold scan ported. The table adds
  28 ids: Claude Haiku 5.5 and Sonnet 5.5 (direct and every Bedrock region), GPT-6.1
  Sol, and a few OpenAI preview ids, so sessions of the new Claude and GPT-6.1 models
  that were unpriced now carry a cost. GPT-6 Astra gains its ultrafast rates, the
  four Bedrock gpt-oss ids gain flex and priority rates, and claude-sonnet-4-5 and
  the two Bedrock claude-3-5-sonnet ids lose their above-200k rates, so a long
  prompt on those bills at the base rate. The scan now reads a threshold from any
  of the four rate families and from the request's own tier variant, and applies
  every exceeded threshold lowest first, so a key the highest one leaves out keeps
  the lower threshold's rate. The new ``balanced`` tier reads its own keys.
* 12 — prices from litellm v1.109.1. The table adds five ids (gpt-6.1-terra direct
  and as ``us.openai.`` and ``global.openai.`` on Bedrock, gpt-6-rosalind and
  gpt-6-astra-law), so sessions on those that were unpriced now carry a cost.
  gpt-5-nano and gpt-5-nano-2025-08-07 lose their priority input rate, so a priority
  step on those bills input at the standard rate. No Claude rate changes and no id
  is removed. Upstream dropped ``max_tokens`` from every entry and added 12-hour
  cache-write rates to nine OpenAI ids; the arithmetic here reads neither.
* 13: ``loss_report.json`` counts more record types under their own names
  instead of ``other``. Claude Code: ``api-request``, ``api-request-blob``,
  ``api-request-shape``, ``api-request-route``, ``atis-latch``, ``tools-used``,
  ``fork-context-ref``, ``launched``, ``custom-title``, ``agent-name``,
  ``file-history-snapshot`` and ``file-history-delta``. Codex:
  ``inter_agent_communication_metadata``, ``inter_agent_communication``,
  ``dynamic_tools_updated``, ``retained_context``, ``security_risk_score`` and
  ``realtime_item``. Each is still dropped, so ``records_converted``,
  ``records_captured``, ``records_dropped``, the trajectory and every other
  artifact are unchanged; only the keys of ``record_counts`` move, and
  ``other`` goes back to meaning a type this converter has never looked at.
* 14: prices from litellm v1.112.0, and cache writes priced by cache lifetime. The
  table adds 35 ids: Claude Fable 5.2 and Mythos 5.2 (direct and five Bedrock ids
  each), GPT-6.2 Sol and GPT-6.2 Astra (direct and three Bedrock ids each),
  gpt-6.2-astra-law, gpt-6-cyber, and 13 more Bedrock ids, so sessions on those
  that were unpriced now carry a cost. gpt-6-rosalind's rates fall by a third and
  gpt-6-astra-law gains above-272k rates. No Claude rate changes and no id is
  removed. A Claude Code step whose ``usage.cache_creation`` reports 1-hour cache
  writes bills them at the entry's ``cache_creation_input_token_cost_above_1hr``,
  as harbor 0.28.0 does (harbor #4345), where every write billed at the 5-minute
  rate, so ``metrics.cost_usd`` and ``total_cost_usd`` rise for each such step and
  session. A model with no 1-hour rate, and a step that reports no split, bill as
  before.
* 15 — a Codex session is every rollout of its thread
  (:mod:`atif_converter.domain.codex_threads`): its first rollout and its
  continuation segments, read plain or ``.jsonl.zst``. Steps on a branch the
  thread left carry ``extra.reverted``. A Codex session event's ``uuid`` is
  its edge's, also where the edge ids fell back from a repeated id, and a
  repeated line-form edge id is qualified by its file.
* 16 — a Codex session also holds the rollouts of the sub-agent threads it
  spawned, whose ``session_meta.session_id`` names the root thread. Their
  copied parent history is dropped, their steps carry ``extra.is_sidechain``
  and ``extra.agent_id`` with their edges and session events marked
  ``is_sidechain``, and ``trajectory.extra.subagents`` lists each spawned
  thread.
* 17 — harbor 0.26.0: ``meta.json`` records ``harbor_version`` 0.26.0. Each
  Codex model request carries the model the ``turn_context`` before its first
  output names, and is priced at that model, where every request took the
  rollout's first model; the trajectory's model is the first request's. A zero
  final token total is kept rather than dropped, and a rollout whose
  ``session_meta`` names no thread id takes the rollout's stem as its
  ``session_id``.
* 18 — harbor 0.26.0 (#3435): each Codex thread converts into a trajectory of
  its own, and a spawned thread's trajectory is embedded in the
  ``subagent_trajectories`` of the thread that spawned it, with its thread id
  as ``trajectory_id``, the root thread's id as ``session_id``, its
  ``agent_path`` / ``agent_nickname`` in ``agent.extra``, and a
  ``subagent_trajectory_ref`` on the spawning call's result. A trajectory with
  children takes its thread id as ``trajectory_id`` and its ``final_metrics``
  include theirs. A spawned thread's steps no longer sit in the root's
  ``steps`` and carry no ``extra.is_sidechain`` / ``extra.agent_id``; each
  trajectory's ``source_uuids`` come from its own thread's records.
* 19 — harbor #4076: each Claude Code side-file agent's own transcript
  converts into a trajectory of its own, embedded in the
  ``subagent_trajectories`` of the trajectory whose ``Task`` / ``Agent`` call
  spawned it (else the root's), with the native agent id as
  ``trajectory_id`` and a ``subagent_trajectory_ref`` on each spawning or
  resuming call's result; each parent's ``final_metrics`` include its
  children's usage and cost. A side-file's copy of its parent's history is
  dropped, the root's ``agent.extra`` and model come from the root's own
  transcript, each trajectory's ``source_uuids`` come from its own
  transcript's records, and ``subagents_inlined`` is reported only when the
  root's own steps hold a sidechain.
* 20 — Codex inline audio is lifted into the blob store like an image: an
  ``input_audio`` with a base64 ``audio_url`` data URL or an OpenAI
  ``input_audio`` object (``data`` and ``format``), in message content or a
  tool output list, and an MCP ``audio`` block in a tool output list, under a
  media type ATIF's ``AudioMediaType`` names once its aliases are normalized
  (``audio/mp3`` is ``audio/mpeg``). The item becomes ``[audio sha256:<hash>
  <media_type> <n> bytes]``, where a message dropped it and a tool output
  kept its JSON text, base64 and all; an ``input_audio`` naming only a
  ``file_id`` or a URL is ``[audio: <file_id-or-url>]``. The blob is stored
  as ``.wav``, ``.mp3``, ``.m4a``, ``.aac``, ``.ogg``, ``.flac``, ``.webm``
  or ``.aiff``; ``images`` lists no audio.
* 21 — multimodal content keeps ATIF's native shape. A user message or tool
  result whose block list holds an image of a type ATIF's ``ImageSource``
  accepts, or audio of an ``AudioMediaType``, is a list of ``ContentPart``:
  each such attachment an ``image`` / ``audio`` part whose ``source.path`` is
  ``../../blobs/sha256/<ab>/<sha256>.<ext>`` (from the session directory),
  each text a ``text`` part, and harbor's Claude Code suffix chunks and error
  line ``text`` parts too. A Codex user or developer message keeps its
  pasted ``input_image``. Every text placeholder names its blob by its path
  below the corpus root, ``[file blobs/sha256/<ab>/<sha256>.<ext>
  <media_type>]`` (``image`` / ``audio`` for a type with no ATIF part). A Claude
  Code string tool result is kept verbatim, its outer whitespace included.
* 22 — the embedded trajectory of a Claude Code subagent whose
  ``agent-<id>.meta.json`` says ``"isBuiltIn": false`` gains ``source:
  "system"`` steps from its ``prompt_snapshot`` attachments (harbor #3333):
  the first snapshot's prompt, its sections joined with blank lines, before
  the turn steps, and each later snapshot whose prompt differs from the last
  one emitted at its place in the transcript. Each carries the snapshot's
  uuid in ``extra.source_uuids`` and counts as ``records_converted``. The
  root and built-in subagents gain none.
* 23 — Codex step source ids follow the request's bundle between consecutive
  non-assistant messages, including when several bundles share a request id.
* 24 — Copilot, Hermes, OpenClaw and Pi conversion emits UTC timestamps for native
  numeric times and object-valued tool arguments.
* 25 — Codex threads retain verified local history and record fork lineage,
  copied counts and unresolved ownership gaps.
* 26 — Codex messages carry phase and imported tool markers. Inter-agent mail
  and opaque response items become typed system steps without ciphertext.
* 27 — OpenClaw session metadata follows an absolute sessionFile recorded on
  either platform when the transcript tree moves between Windows and POSIX.
"""

from __future__ import annotations

from typing import Final

CONVERTER_SCHEMA_VERSION: Final = 27

__all__ = ["CONVERTER_SCHEMA_VERSION"]
