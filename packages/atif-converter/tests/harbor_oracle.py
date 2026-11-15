# SPDX-License-Identifier: Apache-2.0

"""The parity oracle: harbor's PRIVATE converters, reachable from tests only.

atif-converter used to call ``ClaudeCode._convert_events_to_trajectory`` and
``Codex._convert_events_to_trajectory`` in production. Those are not public API
(harbor documents the ``harbor.models.trajectories`` data classes and the
validator, and nothing that converts a native session log), and the two files
that hold them took 26 and 18 upstream commits between June and September 2026.
The converters now live in this package, built on the public models; harbor's
private ones survive HERE, as the oracle a port is measured against.

Two ways to consult the oracle:

* LIVE, through :func:`harbor_claude_code_trajectory` and
  :func:`harbor_codex_trajectory`, while harbor still ships the private method.
  A test that needs it calls :func:`require_harbor_private_api` first and is
  SKIPPED, loudly, the day the method is gone — a skip here is the signal that
  the frozen goldens are now the only oracle, never a failure.
* FROZEN, through the ``goldens/`` directory beside this module: harbor's
  output for each synthetic fixture, captured while the private method
  existed, so parity stays checkable after it is removed. ``test_goldens``
  asserts the live oracle still agrees with the frozen one, which is how an
  upstream behavior change becomes a failing test instead of silent drift.

Staging is replicated here rather than imported from the adapter, because the
adapter no longer stages anything: the private methods take a DIRECTORY and
discover the transcript inside it, which is the shape this module builds.
"""

from __future__ import annotations

import copy
import json
import re
import tempfile
from collections.abc import Collection, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from atif_converter.domain.trajectory_tree import iter_steps, iter_trajectories

if TYPE_CHECKING:
    from atif_converter.domain.atif import Trajectory

GOLDENS_DIR = Path(__file__).parent / "goldens"

_CONVERT_METHOD = "_convert_events_to_trajectory"

#: Where the port departs from harbor ON PURPOSE, one pattern per decision,
#: matched against :func:`diff_paths` lines. Anything not named here is still
#: a parity failure. Keep each entry narrow (a path AND a direction), so a
#: divergence the decision did not cover still fails.
#:
#: * Claude Code subagent side-files nest as ``subagent_trajectories``, the
#:   shape harbor #4076 proposes and harbor 0.26.0 does not ship: 0.26.0 reads
#:   every side-file into the root's step list. A pattern cannot forgive that
#:   narrowly (every step after the first subagent event moves), so the oracle
#:   itself carries the divergence: :func:`harbor_claude_code_trajectory`
#:   converts each transcript :func:`split_claude_code_records` keeps apart
#:   with harbor, then nests harbor's trajectories with
#:   :func:`nest_claude_code_subagents`. Every step, metric and field of every
#:   trajectory is still harbor's; only the split and the nesting are ours.
#: * A Codex spawned thread harbor's ``spawn_agent`` / ``task_name`` rule does
#:   not link is linked from the call that reported it
#:   (``atif_converter.domain.codex_nesting``), so the spawning result carries
#:   a ``subagent_trajectory_ref`` only in ours.
#: * The embedded trajectory of a Claude Code subagent whose sidecar says
#:   ``"isBuiltIn": false`` carries ``source: "system"`` steps from its
#:   ``prompt_snapshot`` attachments, which harbor 0.26.0's ``claude_code.py``
#:   drops: ATIF RFC 0001 §II gives the system prompt that step, and harbor
#:   #3333 (https://github.com/harbor-framework/harbor/issues/3333) reports
#:   the gap. Every later step id moves, so :func:`parity_diffs` takes those
#:   steps out of ours before the diff (:func:`_without_system_prompt_steps`)
#:   for the agent ids its caller names, and every other step is still
#:   compared with harbor's.
DELIBERATE_DIVERGENCES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\$(?:\.subagent_trajectories\[\d+\])*\.steps\[\d+\]\.observation\.results\[\d+\]"
        r"\.subagent_trajectory_ref: only in ours = "
    ),
)

#: The blob path a converter image or audio part names, as ``_media_content_forgiven`` reads it.
_OUR_BLOB_PATH = re.compile(r"\.\./\.\./blobs/sha256/[0-9a-f]{2}/(?P<sha>[0-9a-f]{64})\.\w+")
#: harbor's path for a Codex tool output image it saved (harbor #3467).
_HARBOR_IMAGE_PATH = re.compile(r"images/codex_(?P<sha16>[0-9a-f]{16})\.(?:png|jpg|gif|webp)")
#: The text the converter writes for a Codex message item harbor drops: an
#: ``input_audio`` naming a ``file_id`` or a URL, or an attachment of a type
#: ATIF has no part for (``blobs.BlobRef.placeholder``).
_DROPPED_ITEM_TEXT = re.compile(
    r"\[audio: [^\]]+\]|\[(?:image|audio|file) blobs/sha256/[0-9a-f]{2}/[0-9a-f]{64}\.\w+ \S+\]"
)
#: The audio block types harbor keeps as their JSON text in a tool output.
_AUDIO_BLOCK_TYPES = frozenset({"audio", "input_audio"})
#: The chunks harbor's Claude Code ``_format_tool_result`` appends after a result's own text.
_CLAUDE_RESULT_SUFFIX = re.compile(
    r"\n\n\[(?:stdout|stderr|exit_code|interrupted|is_image|metadata|error)\]"
)

#: ``agent.extra`` lists harbor builds from a Python ``set``, so its order
#: follows the process hash seed; ours keep first-seen order (see
#: ``_agent_extra`` in ``domain/claude_code_conversion.py``). Their element
#: paths are forgiven only when the two lists hold the same values, so a
#: missing, extra or changed value still fails parity.
SET_ORDER_DIVERGENCE_KEYS: tuple[str, ...] = ("cwds", "git_branches", "agent_ids")


def harbor_has_private_api(agent: str) -> bool:
    """Whether harbor still exposes the private converter for ``agent``."""
    if agent == "claude-code":
        from harbor.agents.installed.claude_code import ClaudeCode  # type: ignore[import-untyped]

        return callable(getattr(ClaudeCode, _CONVERT_METHOD, None))
    if agent == "codex":
        from harbor.agents.installed.codex import Codex  # type: ignore[import-untyped]

        return callable(getattr(Codex, _CONVERT_METHOD, None))
    msg = f"unknown agent {agent!r}"
    raise ValueError(msg)


def require_harbor_private_api(agent: str) -> None:
    """Skip the calling test when the live oracle is gone; never fail on it."""
    if not harbor_has_private_api(agent):
        pytest.skip(
            f"harbor no longer exposes {agent}'s private converter; the frozen "
            f"goldens under {GOLDENS_DIR} are now the only parity oracle"
        )


def _stage_claude_code_session(
    session_jsonl: Path, staging: Path, *, include_subagents: bool
) -> Path:
    """Symlink one session into the ``<projects>/<slug>/`` layout harbor discovers.

    Per-FILE symlinks under REAL directories (Python 3.13's ``rglob`` does not
    descend symlinked directories), and every side-file — including the
    workflow-nested ones harbor's own discovery cannot see — staged FLAT with
    ``__``-joined names. This is the staging the production adapter used to do.
    """
    session_dir = staging / "sessions" / "projects" / (session_jsonl.parent.name or "-unknown")
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / session_jsonl.name).symlink_to(session_jsonl.resolve())
    side_dir = session_jsonl.parent / session_jsonl.stem
    if include_subagents and side_dir.is_dir():
        staged_subagents = session_dir / side_dir.name / "subagents"
        for side_file in sorted(side_dir.rglob("*.jsonl")):
            rel_parts = side_file.relative_to(side_dir).parts
            if rel_parts and rel_parts[0] == "subagents":
                rel_parts = rel_parts[1:]
            staged = staged_subagents / "__".join(rel_parts)
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.symlink_to(side_file.resolve())
    return session_dir


def _harbor_claude_code_session(
    session_jsonl: Path, *, include_subagents: bool
) -> dict[str, Any] | None:
    """harbor's conversion of one Claude Code session staged as it is on disk."""
    from harbor.agents.installed.claude_code import ClaudeCode  # type: ignore[import-untyped]

    with tempfile.TemporaryDirectory(prefix="atif-oracle-") as scratch:
        staging = Path(scratch)
        session_dir = _stage_claude_code_session(
            session_jsonl, staging, include_subagents=include_subagents
        )
        logs_dir = staging / "logs"
        logs_dir.mkdir()
        trajectory = getattr(ClaudeCode(logs_dir=logs_dir), _CONVERT_METHOD)(session_dir)
    return None if trajectory is None else trajectory.to_json_dict()


def _harbor_claude_code_events(session_jsonl: Path, events: list[Any]) -> Trajectory | None:
    """harbor's conversion of one transcript's events, staged alone under the session's name."""
    from atif_converter.domain.atif import Trajectory

    with tempfile.TemporaryDirectory(prefix="atif-oracle-part-") as scratch:
        part = Path(scratch) / (session_jsonl.parent.name or "-unknown") / session_jsonl.name
        part.parent.mkdir(parents=True)
        part.write_text(
            "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events),
            encoding="utf-8",
        )
        trajectory = _harbor_claude_code_session(part, include_subagents=False)
    return None if trajectory is None else Trajectory.model_validate(trajectory)


def harbor_claude_code_trajectory(
    session_jsonl: Path, *, include_subagents: bool = True
) -> dict[str, Any] | None:
    """harbor's own conversion of one Claude Code session, as ``to_json_dict()``.

    A session with side-files is split and nested the way
    :data:`DELIBERATE_DIVERGENCES` describes: each transcript is harbor's
    conversion of that transcript alone.
    """
    from atif_converter.domain.claude_code_conversion import (
        nest_claude_code_subagents,
        split_claude_code_records,
    )
    from atif_converter.infrastructure.claude_code_converter import (
        discover_side_files,
        read_session_records,
    )

    side_files = discover_side_files(session_jsonl, include_subagents=include_subagents)
    if not side_files:
        return _harbor_claude_code_session(session_jsonl, include_subagents=include_subagents)
    transcripts = split_claude_code_records(
        read_session_records(session_jsonl),
        {name: read_session_records(path) for name, path in side_files.items()},
    )
    flat = [*transcripts.root, *(e for events in transcripts.children.values() for e in events)]
    root = _harbor_claude_code_events(session_jsonl, transcripts.root) if transcripts.root else None
    if root is None:
        flat_trajectory = _harbor_claude_code_events(session_jsonl, flat)
        return None if flat_trajectory is None else flat_trajectory.to_json_dict()
    children: dict[str, Trajectory] = {}
    for agent_id, events in transcripts.children.items():
        child = _harbor_claude_code_events(session_jsonl, events)
        if child is not None:
            child.trajectory_id = agent_id
            children[agent_id] = child
    nest_claude_code_subagents(root, children)
    return root.to_json_dict()


def harbor_codex_trajectory(rollout_jsonl: Path) -> dict[str, Any] | None:
    """harbor's own conversion of one Codex rollout, staged alone, as ``to_json_dict()``."""
    from harbor.agents.installed.codex import Codex  # type: ignore[import-untyped]

    with tempfile.TemporaryDirectory(prefix="atif-oracle-") as scratch:
        staging = Path(scratch)
        session_dir = staging / "sessions"
        session_dir.mkdir()
        (session_dir / rollout_jsonl.name).symlink_to(rollout_jsonl.resolve())
        logs_dir = staging / "logs"
        logs_dir.mkdir()
        trajectory = getattr(Codex(logs_dir=logs_dir), _CONVERT_METHOD)(session_dir)
    return None if trajectory is None else trajectory.to_json_dict()


def harbor_codex_session_trajectory(rollouts: list[Path]) -> dict[str, Any] | None:
    """harbor's own conversion of a Codex session's rollouts staged together, as ``to_json_dict()``.

    harbor 0.26.0 reads every rollout under the session directory, converts
    the root thread and nests each spawned thread in its spawner.
    """
    from harbor.agents.installed.codex import Codex  # type: ignore[import-untyped]

    with tempfile.TemporaryDirectory(prefix="atif-oracle-") as scratch:
        staging = Path(scratch)
        session_dir = staging / "sessions"
        session_dir.mkdir()
        for rollout in rollouts:
            (session_dir / rollout.name).symlink_to(rollout.resolve())
        logs_dir = staging / "logs"
        logs_dir.mkdir()
        trajectory = getattr(Codex(logs_dir=logs_dir), _CONVERT_METHOD)(session_dir)
    return None if trajectory is None else trajectory.to_json_dict()


def claude_code_system_prompt_agent_ids(session_jsonl: Path) -> frozenset[str]:
    """The subagents of a session whose trajectories carry system steps: ``"isBuiltIn": false``."""
    from atif_converter.domain.claude_code_conversion import custom_subagent_ids
    from atif_converter.infrastructure.claude_code_converter import sidecars_by_agent_id
    from atif_converter.infrastructure.raw_records import discover_sidecar_files, read_sidecar

    sidecars = {path: read_sidecar(path) for path in discover_sidecar_files(session_jsonl)}
    return custom_subagent_ids(sidecars_by_agent_id(sidecars))


def golden_path(name: str) -> Path:
    """Where the frozen oracle output for one named fixture lives."""
    return GOLDENS_DIR / f"{name}.trajectory.json"


def load_golden(name: str) -> dict[str, Any]:
    return json.loads(golden_path(name).read_text(encoding="utf-8"))


def write_golden(name: str, trajectory: dict[str, Any]) -> None:
    golden_path(name).write_text(
        json.dumps(trajectory, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def diff_paths(expected: Any, actual: Any, path: str = "$") -> list[str]:
    """Every JSON path where two trajectories disagree, with both values.

    A flat list rather than an assertion, so a parity failure names ALL the
    divergent fields at once instead of one per test run.
    """
    if isinstance(expected, dict) and isinstance(actual, dict):
        out: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            if key not in expected:
                out.append(f"{path}.{key}: only in ours = {actual[key]!r}")
            elif key not in actual:
                out.append(f"{path}.{key}: only in harbor = {expected[key]!r}")
            else:
                out.extend(diff_paths(expected[key], actual[key], f"{path}.{key}"))
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: length harbor={len(expected)} ours={len(actual)}"]
        out = []
        for index, (e, a) in enumerate(zip(expected, actual, strict=True)):
            out.extend(diff_paths(e, a, f"{path}[{index}]"))
        return out
    if expected != actual:
        return [f"{path}: harbor={expected!r} ours={actual!r}"]
    return []


#: JSON paths where our converter departs from harbor ON PURPOSE when a
#: session holds a model harbor prices at a fabricated $0 (a rate-less litellm
#: entry) or one we price from a local override (``pricing.override_models()``). harbor sums
#: litellm's ``(0.0, 0.0)``; we report no estimate, or the override's price.
PRICING_DIVERGENCE_PATHS: frozenset[str] = frozenset(
    {"$.final_metrics.total_cost_usd", "$.final_metrics.extra.cost_source"}
)


#: The same policy at the step level (harbor 0.23.0 prices every step): a step
#: whose model harbor prices at a fabricated $0 carries no ``cost_usd`` and no
#: label in ours, and a step priced from a local override carries the override's
#: price and label. ``{i}`` is the step index.
STEP_PRICING_DIVERGENCE_PATHS: tuple[str, ...] = (
    "$.steps[{i}].metrics.cost_usd",
    "$.steps[{i}].metrics.extra.cost_source",
)


def _diff_path(diff: str) -> str:
    return diff.split(":", 1)[0]


def _policy_prices_differently(model: object) -> bool:
    """Whether the pricing policy prices ``model`` differently from harbor's litellm.

    True for a model priced from a local override, and for one the vendored
    table can't price (harbor writes litellm's $0 there, we write nothing).
    """
    from atif_converter.domain import pricing

    if not isinstance(model, str):
        return False
    if pricing.is_local_override(model):
        return True
    try:
        priced = pricing.priced_cost_per_token(
            model=model,
            prompt_tokens=1,
            completion_tokens=1,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        )
    except Exception:  # noqa: BLE001 - a model nobody prices is not a policy divergence
        return False
    return priced is None


def _step_pricing_forgiven(expected: dict[str, Any], ours: dict[str, Any]) -> frozenset[str]:
    """The step-level :data:`STEP_PRICING_DIVERGENCE_PATHS` the pricing policy explains.

    Checked per step against that step's own model, so a priced step that
    regressed still fails parity even in a session holding an unpriced one.
    """
    forgiven: set[str] = set()
    harbor_steps = expected.get("steps") or []
    for index, step in enumerate(ours.get("steps") or []):
        if not _policy_prices_differently(step.get("model_name")):
            continue
        forgiven.update(path.format(i=index) for path in STEP_PRICING_DIVERGENCE_PATHS)
        # When the label was harbor's only metrics.extra key, ours has no extra
        # at all, and the diff names the parent path instead.
        harbor_step = harbor_steps[index] if index < len(harbor_steps) else {}
        harbor_extra = (harbor_step.get("metrics") or {}).get("extra")
        if isinstance(harbor_extra, dict) and set(harbor_extra) == {"cost_source"}:
            forgiven.add(f"$.steps[{index}].metrics.extra")
    return frozenset(forgiven)


def _pricing_divergence_expected(ours: dict[str, Any]) -> bool:
    """Whether ``ours`` is a trajectory the pricing policy SHOULD price differently from harbor.

    Two cases, each checked against the policy itself so a priced session that
    regressed to ``None`` still fails parity: an estimate labeled as using the
    local overrides, or no estimate while some agent step's model has no price.
    """
    from atif_converter.domain import pricing

    final_metrics = ours.get("final_metrics") or {}
    extra = final_metrics.get("extra") or {}
    if extra.get("cost_source") == pricing.COST_SOURCE_WITH_OVERRIDES:
        return True
    if final_metrics.get("total_cost_usd") is not None:
        return False
    # A total includes its embedded trajectories' costs, so their steps count.
    models = {
        model
        for model in (
            step.get("model_name") for step in iter_steps(ours) if step.get("source") == "agent"
        )
        if isinstance(model, str)
    }
    for model in models:
        try:
            priced = pricing.priced_cost_per_token(
                model=model,
                prompt_tokens=1,
                completion_tokens=1,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=0,
            )
        except Exception:  # noqa: BLE001, S112 - a model nobody prices is not a policy divergence
            continue
        if priced is None:
            return True
    return False


def _cost_without_split(step: dict[str, Any]) -> float | None:
    """What our pricing charges ``step`` when its cache-write split is withheld.

    The same call ``_estimate_step_costs`` makes, minus ``cache_creation_split``:
    every cache write at the base write rate, which is how harbor before 0.28.0
    prices a Claude Code step.
    """
    from atif_converter.domain import pricing

    metrics = step.get("metrics") or {}
    extra = metrics.get("extra") or {}
    model = step.get("model_name")
    if not isinstance(model, str):
        return None
    creation = extra.get("cache_creation_input_tokens")
    read = extra.get("cache_read_input_tokens")
    tier = extra.get("service_tier")
    priced = pricing.priced_cost_per_token(
        model=model,
        prompt_tokens=metrics.get("prompt_tokens") or 0,
        completion_tokens=metrics.get("completion_tokens") or 0,
        cache_creation_input_tokens=creation if isinstance(creation, int) else 0,
        cache_read_input_tokens=read
        if isinstance(read, int)
        else metrics.get("cached_tokens") or 0,
        service_tier=tier if isinstance(tier, str) else None,
    )
    return None if priced is None else priced[0] + priced[1]


def _cache_lifetime_forgiven(expected: dict[str, Any], ours: dict[str, Any]) -> frozenset[str]:
    """The cost paths explained by harbor billing a 1-hour cache write at the base rate.

    harbor before 0.28.0 gives litellm one cache-write count, so a write to the
    1-hour cache bills at the 5-minute rate. The port prices each lifetime at its
    own rate from the step's ``usage.cache_creation`` split, as harbor 0.28.0
    does (harbor #4345). A step's ``metrics.cost_usd`` is forgiven only when the
    step carries a split and harbor's figure is exactly our price for the same
    step without it, so any other cost difference on that step still fails. The
    session total is forgiven only when some step was, and harbor's total is the
    sum of harbor's own step costs, each of which is either ours or forgiven
    here. Nothing is forgiven once the pinned harbor prices the split itself;
    delete this rule then.
    """
    forgiven: set[str] = set()
    harbor_steps = expected.get("steps") or []
    harbor_total = 0.0
    for index, step in enumerate(ours.get("steps") or []):
        if index >= len(harbor_steps):
            return frozenset()
        metrics = step.get("metrics") or {}
        harbor_cost = (harbor_steps[index].get("metrics") or {}).get("cost_usd")
        if isinstance(harbor_cost, float):
            harbor_total += harbor_cost
        if not isinstance((metrics.get("extra") or {}).get("cache_creation"), dict):
            continue
        if harbor_cost is None or harbor_cost == metrics.get("cost_usd"):
            continue
        if harbor_cost == _cost_without_split(step):
            forgiven.add(f"$.steps[{index}].metrics.cost_usd")
    if forgiven and (expected.get("final_metrics") or {}).get("total_cost_usd") == harbor_total:
        forgiven.add("$.final_metrics.total_cost_usd")
    return frozenset(forgiven)


def _set_order_forgiven(expected: dict[str, Any], ours: dict[str, Any]) -> tuple[str, ...]:
    """Path prefixes of the :data:`SET_ORDER_DIVERGENCE_KEYS` lists that differ only in order."""
    harbor_extra = (expected.get("agent") or {}).get("extra") or {}
    our_extra = (ours.get("agent") or {}).get("extra") or {}
    forgiven: list[str] = []
    for key in SET_ORDER_DIVERGENCE_KEYS:
        theirs, mine = harbor_extra.get(key), our_extra.get(key)
        if isinstance(theirs, list) and isinstance(mine, list) and sorted(theirs) == sorted(mine):
            forgiven.append(f"$.agent.extra.{key}[")
    return tuple(forgiven)


def _media_marker(kind: str, sha16: str, media_type: object) -> str:
    """One media item in the comparable text :func:`_media_content_matches` builds."""
    return f"\0{kind}\0{sha16}\0{media_type}\0"


def _our_audio_line(line: str) -> str:
    """``line`` as ours renders it, when it is the JSON text of an audio block harbor kept.

    harbor 0.26.0 keeps a Codex tool output's audio block as its JSON text, one
    line per block; the converter writes ``blobs.codex_audio_part`` of the same
    block (an audio part naming its blob, or ``[audio: <file_id-or-url>]``) and
    keeps the JSON text of a block that function cannot read.
    """
    from atif_converter.domain.blobs import codex_audio_part

    try:
        block = json.loads(line)
    except json.JSONDecodeError:
        return line
    if not isinstance(block, dict) or block.get("type") not in _AUDIO_BLOCK_TYPES:
        return line
    part = codex_audio_part(block)
    if part is None:
        return line
    if part.text is not None:
        return part.text
    assert part.source is not None
    path = _OUR_BLOB_PATH.fullmatch(part.source.path)
    assert path is not None
    return _media_marker("audio", path["sha"][:16], part.source.media_type)


def _harbor_content_text(theirs: Any) -> str | None:
    """harbor's tool output content as comparable text, each image and audio block a marker."""
    if isinstance(theirs, str):
        text = theirs
    elif isinstance(theirs, list):
        texts: list[str] = []
        for part in theirs:
            if not isinstance(part, dict):
                return None
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
                continue
            source = part.get("source") or {}
            path = _HARBOR_IMAGE_PATH.fullmatch(str(source.get("path", "")))
            if part.get("type") != "image" or path is None:
                return None
            texts.append(_media_marker("image", path["sha16"], source.get("media_type")))
        text = "\n".join(texts)
    else:
        return None
    # A JSON text never holds a raw newline, so each audio block is one line.
    return "\n".join(_our_audio_line(line) for line in text.split("\n"))


def _our_content_text(ours: Any) -> str | None:
    """Our tool output content as comparable text, each image and audio part a marker."""
    if isinstance(ours, str):
        return ours
    if not isinstance(ours, list):
        return None
    texts: list[str] = []
    for part in ours:
        if not isinstance(part, dict):
            return None
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
            continue
        source = part.get("source") or {}
        path = _OUR_BLOB_PATH.fullmatch(str(source.get("path", "")))
        if part.get("type") not in {"image", "audio"} or path is None:
            return None
        texts.append(_media_marker(part["type"], path["sha"][:16], source.get("media_type")))
    return "\n".join(texts)


def _media_content_matches(theirs: Any, ours: Any) -> bool:
    """Whether ``ours`` is harbor's tool output, each image and audio block in our form.

    harbor 0.24.0 saves a Codex tool output's inline image to a file and points
    an image part there; our pure converter points the image part at the blob
    store instead (see ``_tool_output_content`` in ``domain/codex_conversion.py``).
    Each image part must name the same bytes harbor saved (its SHA-256 starts
    with the 16 hex digits of harbor's file name) and the same media type. Each
    audio block harbor kept as JSON text must be what the converter renders for
    that block (an audio part makes the content a list where harbor's is text),
    and every other text part must match exactly.
    """
    expected = _harbor_content_text(theirs)
    return expected is not None and _our_content_text(ours) == expected


def _verbatim_result_matches(theirs: Any, ours: Any) -> bool:
    """Whether ``ours`` is harbor's Claude Code result text with the result's own text kept verbatim.

    harbor strips a string ``tool_result`` before joining harbor's suffix
    chunks to it, and strips the joined text; the converter keeps the string
    as written. With the text before the chunks (all of it when there are
    none) stripped back, ours must be harbor's.
    """
    if not isinstance(theirs, str) or not isinstance(ours, str):
        return False
    ends = [match.start() for match in _CLAUDE_RESULT_SUFFIX.finditer(ours)] or [len(ours)]
    return any(ours[:end].strip() + ours[end:] == theirs for end in ends)


def _our_message_text(ours: Any) -> str | None:
    """Our step message as harbor would extract it: media parts and dropped items' texts removed."""
    if isinstance(ours, list):
        ours = "".join(
            part["text"]
            for part in ours
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return _DROPPED_ITEM_TEXT.sub("", ours) if isinstance(ours, str) else None


def _media_message_forgiven(expected: dict[str, Any], ours: dict[str, Any]) -> frozenset[str]:
    """The ``steps[i].message`` paths where ours adds only the message items harbor drops.

    harbor's ``_extract_message_text`` drops a Codex message's ``input_image``
    and ``input_audio`` items; ours keeps each as an image or audio part (the
    message then a list), as ``[audio: <file_id-or-url>]``, or as an
    attachment's placeholder (``codex_enrichment.message_content``). With
    those removed, ours must be harbor's message exactly.
    """
    forgiven: set[str] = set()
    harbor_steps = expected.get("steps") or []
    for index, (theirs, mine) in enumerate(
        zip(harbor_steps, ours.get("steps") or [], strict=False)
    ):
        harbor_message = theirs.get("message")
        if (
            isinstance(harbor_message, str)
            and _our_message_text(mine.get("message")) == harbor_message
        ):
            forgiven.add(f"$.steps[{index}].message")
    return frozenset(forgiven)


def _result_content_forgiven(expected: dict[str, Any], ours: dict[str, Any]) -> frozenset[str]:
    """The ``observation.results[j].content`` paths a deliberate content rule explains.

    :func:`_media_content_matches` (a Codex tool output's image and audio) or
    :func:`_verbatim_result_matches` (a Claude Code string result kept verbatim).
    """
    forgiven: set[str] = set()
    harbor_steps = expected.get("steps") or []
    for index, step in enumerate(ours.get("steps") or []):
        if index >= len(harbor_steps):
            break
        our_results = (step.get("observation") or {}).get("results") or []
        harbor_results = (harbor_steps[index].get("observation") or {}).get("results") or []
        for position, (theirs, mine) in enumerate(zip(harbor_results, our_results, strict=False)):
            theirs_content, our_content = theirs.get("content"), mine.get("content")
            if _media_content_matches(theirs_content, our_content) or _verbatim_result_matches(
                theirs_content, our_content
            ):
                forgiven.add(f"$.steps[{index}].observation.results[{position}].content")
    return frozenset(forgiven)


def _trajectory_pairs(
    expected: dict[str, Any], ours: dict[str, Any], prefix: str = "$"
) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Each trajectory of the two trees with its counterpart and JSON path, parents first."""
    yield prefix, expected, ours
    pairs = zip(
        expected.get("subagent_trajectories") or [],
        ours.get("subagent_trajectories") or [],
        strict=False,
    )
    for index, (harbor_child, our_child) in enumerate(pairs):
        if isinstance(harbor_child, dict) and isinstance(our_child, dict):
            yield from _trajectory_pairs(
                harbor_child, our_child, f"{prefix}.subagent_trajectories[{index}]"
            )


def _rebase(paths: Iterable[str], prefix: str) -> set[str]:
    """``paths``, written from a trajectory's ``$``, as paths below ``prefix``."""
    return {prefix + path.removeprefix("$") for path in paths}


def _covered(path: str, forgiven: set[str]) -> bool:
    """Whether ``path`` is one of ``forgiven`` or lies below one."""
    while path not in forgiven:
        cut = max(path.rfind("."), path.rfind("["))
        if cut <= 0:
            return False
        path = path[:cut]
    return True


def _without_system_prompt_steps(
    ours: dict[str, Any], agent_ids: Collection[str]
) -> dict[str, Any]:
    """``ours`` with the system steps of the embedded ``agent_ids`` trajectories taken out.

    Only an embedded trajectory whose ``trajectory_id`` is one of
    ``agent_ids`` loses its ``source: "system"`` steps, so a system step on
    the root or on any other subagent still fails parity. Each later step's
    ``step_id`` drops by the system steps before it and ``total_steps`` by
    their count, so a wrong id or total still fails too.
    """
    if not agent_ids:
        return ours
    ours = copy.deepcopy(ours)
    for node in iter_trajectories(ours):
        if node is ours or node.get("trajectory_id") not in agent_ids:
            continue
        kept: list[dict[str, Any]] = []
        removed = 0
        for step in node.get("steps") or []:
            if step.get("source") == "system":
                removed += 1
                continue
            if isinstance(step.get("step_id"), int):
                step["step_id"] -= removed
            kept.append(step)
        node["steps"] = kept
        final_metrics = node.get("final_metrics") or {}
        if removed and isinstance(final_metrics.get("total_steps"), int):
            final_metrics["total_steps"] -= removed
    return ours


def parity_diffs(
    expected: dict[str, Any],
    ours: dict[str, Any],
    *,
    system_prompt_agent_ids: Collection[str] = (),
) -> list[str]:
    """:func:`diff_paths` minus the documented deliberate divergences.

    ``system_prompt_agent_ids`` names the Claude Code subagents whose system
    steps are taken out of ours first (:func:`_without_system_prompt_steps`,
    usually :func:`claude_code_system_prompt_agent_ids` of the session).
    Then seven kinds are forgiven. Every line a :data:`DELIBERATE_DIVERGENCES`
    pattern matches, always; a Codex tool output's content where harbor saved
    an image or kept an audio block's JSON text and ours holds the converter's
    part or text for it, only when :func:`_media_content_matches` holds; a
    Claude Code string result ours keeps verbatim, only when
    :func:`_verbatim_result_matches` holds; a step message that differs only
    by the message items harbor drops, only when
    :func:`_media_message_forgiven` says so (these three cover the lines
    below the path too, a content list's elements); the element lines of a
    :data:`SET_ORDER_DIVERGENCE_KEYS` list, only when both sides hold the same
    values; the :data:`PRICING_DIVERGENCE_PATHS`, only when
    :func:`_pricing_divergence_expected` says the pricing policy explains them;
    a step's :data:`STEP_PRICING_DIVERGENCE_PATHS`, only when that step's
    model is one the policy prices differently; and the cost of a step with
    1-hour cache writes, with the session total it feeds, only when
    :func:`_cache_lifetime_forgiven` finds harbor's figure is the same step
    priced at the base write rate.
    Apply each check to the root and each embedded trajectory.
    """
    ours = _without_system_prompt_steps(ours, system_prompt_agent_ids)
    step_forgiven: set[str] = set()
    content_forgiven: set[str] = set()
    order_forgiven: list[str] = []
    forgiven: set[str] = set()
    for prefix, harbor_node, our_node in _trajectory_pairs(expected, ours):
        step_forgiven |= _rebase(
            _step_pricing_forgiven(harbor_node, our_node)
            | _cache_lifetime_forgiven(harbor_node, our_node),
            prefix,
        )
        content_forgiven |= _rebase(
            _result_content_forgiven(harbor_node, our_node)
            | _media_message_forgiven(harbor_node, our_node),
            prefix,
        )
        order_forgiven.extend(_rebase(_set_order_forgiven(harbor_node, our_node), prefix))
        if _pricing_divergence_expected(our_node):
            # When the label was harbor's only final_metrics.extra key, ours has
            # no extra at all, and the diff names the parent path instead.
            harbor_extra = (harbor_node.get("final_metrics") or {}).get("extra")
            label_only = isinstance(harbor_extra, dict) and set(harbor_extra) == {"cost_source"}
            forgiven |= _rebase(
                PRICING_DIVERGENCE_PATHS
                | ({"$.final_metrics.extra"} if label_only else frozenset()),
                prefix,
            )
    order_prefixes = tuple(order_forgiven)
    return [
        line
        for line in diff_paths(expected, ours)
        if not any(pattern.match(line) for pattern in DELIBERATE_DIVERGENCES)
        and _diff_path(line) not in step_forgiven
        and not _covered(_diff_path(line), content_forgiven)
        and not (order_prefixes and _diff_path(line).startswith(order_prefixes))
        and _diff_path(line) not in forgiven
    ]
