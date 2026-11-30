# SPDX-License-Identifier: Apache-2.0

"""The atif-sql CLI (cyclopts) — the workspace's composition root.

The ONLY package that may import another workspace member, and it imports
five: atif-converter, atif-corpus, atif-duck, atif-embed, and atif-analytics.
Those five may never import each other, so every cross-package seam (the
ConverterPort adapter, the clock, version pins, the DuckDB connection) is
wired here, per docs/CONTRACT.md §CLI.

The thirteen registered commands include ten functions and the ``cron``, ``lake`` and ``corpus`` sub-apps:

* ``convert``      one-shot convert+audit for a single session JSONL
* ``index``        refresh the local pointer index over current transcripts
* ``materialize``  sync the materialized corpus (RealConverter behind the port)
* ``status``       corpus freshness — read-only, fast
* ``query``        SQL over the atif-duck views/macros with classified errors
* ``analyze``      run the analytics pipelines — CALLS BEDROCK, spends money
* ``embed``        backfill step embeddings into the Lance store — CALLS BEDROCK
* ``search``       search step messages by keyword, vector, or both
* ``examples``     derived, test-executed example queries (also ``query --examples``)
* ``schema``       static catalog dump, no DuckDB bind, <50ms
* ``cron``         sub-app: ``install`` (prints, never writes) and ``status``
* ``lake``         sub-app: ``rebuild``, ``verify``, ``status``, ``compact`` for
  the DuckLake every corpus is queried through
* ``corpus``       sub-app: ``slim`` converts a corpus to the compressed layout

A command that reaches Bedrock is marked above because its spend is not
recoverable. Each one guards itself differently: ``analyze`` defaults to a DRY
RUN that only plans and estimates, a bare ``embed`` exits 64 rather than
choosing a scope for the caller, and ``search`` embeds at most one query
string per invocation.

Two agents
----------
``convert``, ``materialize`` and ``status`` take ``--agent``.
The flag picks three things at once and they must move together: which
converter reads a transcript, which discovery layout finds one, and which
source root and corpus slug the settings default to, so each agent gets its own
corpus unless ``--corpus-root`` names one for both. Each session's ``meta.json``
and trajectory name its agent, which is what downstream readers (the DuckDB
views, the lake's ``agent`` column) read, per session.

Agent-friendly defaults
-----------------------
* ``--format auto`` emits a human table on a TTY and JSON on a pipe.
* DuckDB errors classify into parse/catalog/runtime -> exit 64/65/70 with a
  JSON error envelope on non-TTY (see :mod:`atif_cli.errors`).

Heavy imports (duckdb, the ATIF models via atif_converter, pydantic via atif_corpus)
are DEFERRED into the command bodies that use them so the fast path
(``schema`` / ``--help`` / ``--version``) stays on a lean import graph —
pinned by the fresh-interpreter lean-import test in ``tests/test_lean_import``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NamedTuple

import cyclopts

from atif_cli.corpus import corpus_app
from atif_cli.cron import cron_app
from atif_cli.errors import EXIT_CODES, ClassifiedError
from atif_cli.lake import lake_app
from atif_cli.output import (
    OutputFormat,
    emit_cursor,
    emit_error,
    emit_json,
    emit_rows,
    resolve_format,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Sequence
    from typing import Never

    from atif_cli.embed_lake import EmbedTarget
    from atif_corpus.application.materialize import MaterializationReport
    from atif_corpus.infrastructure.settings import CorpusSettings
    from atif_duck.infrastructure.dereference import DereferenceWarnings
    from atif_duck.infrastructure.lake import LakeReader
    from atif_embed.infrastructure.settings import EmbedSettings

app = cyclopts.App(
    name="atif-sql",
    help="ATIF-native analytics over agent trajectories.",
    # The DISTRIBUTION, which is not the module. cyclopts resolves a default
    # `--version` by looking the calling module's name up in the installed metadata;
    # the module is `atif_cli` and the distribution is `atif-sql`, so the default
    # lookup raises PackageNotFoundError and cyclopts answers `0.0.0`. A callable
    # also keeps `importlib.metadata` out of the import path until `--version` is
    # actually asked for, which is what the lean-import test pins.
    version=lambda: _version_of("atif-sql"),
)

# The `cron` subcommand group (install / status) — lean stdlib+cyclopts module,
# safe to register eagerly (see atif_cli.cron's module docstring).
app.command(cron_app)
# The `lake` subcommand group (rebuild / verify / status / compact): lean at
# import like `cron`, every heavy import deferred into its command bodies.
app.command(lake_app)
# The `corpus` subcommand group (slim): lean at import, like `lake`.
app.command(corpus_app)


# ---------------------------------------------------------------------------
# Shared plumbing
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """ISO-8601 UTC instant — the CLI layer owns the wall clock."""
    from datetime import UTC, datetime

    return datetime.now(tz=UTC).isoformat()


def _version_of(distribution: str) -> str:
    """Installed version of ``distribution``, or ``"unknown"`` off-venv."""
    import importlib.metadata

    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _sql_str(value: str) -> str:
    """Escape a Python string as a single-quoted SQL literal."""
    escaped = value.replace("'", "''")
    return f"'{escaped}'"


#: Env override for the DuckDB memory cap ``query`` runs under: any size
#: literal DuckDB's ``SET memory_limit`` accepts (``6GB``, ``512MiB``, ``2000000000B``).
QUERY_MEMORY_LIMIT_ENV = "ATIF_SQL_QUERY_MEMORY_LIMIT"

#: Env override for the DuckDB thread count ``query`` runs under.
QUERY_THREADS_ENV = "ATIF_SQL_QUERY_THREADS"

#: Set to ``1`` to let ``query``, ``search`` and ``analyze`` run as uid 0.
ALLOW_ROOT_ENV = "ATIF_SQL_ALLOW_ROOT"

#: Target for ``query``'s DuckDB memory cap when the host can afford it: the
#: base views (``tool_calls``, ``tool_rank``) need several GiB on a multi-GB
#: corpus, and a tighter cap turns working queries into OutOfMemory. A
#: target, not a floor: it never exceeds what the host has (the old 8 GiB
#: floor set a "limit" above physical RAM on an 8 GiB guest).
_QUERY_MEMORY_TARGET_BYTES = 8 * 1024**3

#: Never cap below this. DuckDB needs room to open the readers at all, and a
#: host with less available than this fails to register whatever the cap says.
_QUERY_MEMORY_MIN_BYTES = 512 * 1024**2

#: Cap budgeted per DuckDB thread when deriving the thread count. The JSON
#: readers reserve about twice their ``maximum_object_size`` per thread, and
#: that bound is now sized from the largest file present (the largest
#: trajectory.json seen is 436 MB), so 2 GiB a thread keeps a corpus on the
#: JSON path registering under the cap.
_QUERY_BYTES_PER_THREAD = 2 * 1024**3


#: Where this process's cgroup v2 membership is listed (``0::/<path>``).
_PROC_SELF_CGROUP = Path("/proc/self/cgroup")
#: The cgroup v2 unified hierarchy's mount point.
_CGROUP_ROOT = Path("/sys/fs/cgroup")
#: /proc/meminfo, read for ``MemAvailable``.
_PROC_MEMINFO = Path("/proc/meminfo")


def _read_cgroup_int(path: Path) -> int | None:
    """An integer cgroup file (``memory.max``, ``memory.current``); ``None`` for ``max`` or unreadable."""
    try:
        text = path.read_text(encoding="ascii").strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def _reclaimable_file_bytes(level: Path) -> int:
    """Page cache the kernel can reclaim from this cgroup: ``active_file`` plus ``inactive_file``.

    Read from ``memory.stat``; 0 when the file is missing or unreadable, which
    leaves ``memory.current`` as the (conservative) usage.
    """
    try:
        text = (level / "memory.stat").read_text(encoding="ascii")
    except OSError:
        return 0
    total = 0
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        if key in {"active_file", "inactive_file"} and value.strip().isdigit():
            total += int(value)
    return total


def _cgroup_memory() -> tuple[int | None, int | None]:
    """``(limit, headroom)`` bytes from this process's cgroup v2 chain; ``None`` when unlimited.

    A limit can sit on any ancestor (``systemd-run --scope -p MemoryMax=``
    sets it on the scope; a container runtime on a parent), so every level
    from the process's own cgroup up to the root is read: the limit is the
    smallest ``memory.max``, and the headroom the smallest ``memory.max`` minus
    what that level holds and cannot give back. ``memory.current`` counts page
    cache, which the kernel reclaims under pressure, so the level's
    ``active_file`` and ``inactive_file`` from ``memory.stat`` are subtracted
    first, the same way ``MemAvailable`` counts reclaimable cache as free on
    the host. Without that, a slice full of cache reports almost no room and
    every query and lake command drops to the floor. A host without cgroup v2
    (macOS, a v1 host) has no ``0::`` line and answers ``(None, None)``.
    """
    try:
        lines = _PROC_SELF_CGROUP.read_text(encoding="ascii").splitlines()
    except OSError:
        return None, None
    relative = next((line[3:] for line in lines if line.startswith("0::")), None)
    if relative is None:
        return None, None
    level = _CGROUP_ROOT / relative.lstrip("/")
    limit: int | None = None
    headroom: int | None = None
    while True:
        level_max = _read_cgroup_int(level / "memory.max")
        if level_max is not None:
            limit = level_max if limit is None else min(limit, level_max)
            used = _read_cgroup_int(level / "memory.current") or 0
            used = max(0, used - _reclaimable_file_bytes(level))
            room = max(0, level_max - used)
            headroom = room if headroom is None else min(headroom, room)
        if level == _CGROUP_ROOT or _CGROUP_ROOT not in level.parents:
            break
        level = level.parent
    return limit, headroom


def _host_memory() -> tuple[int, int]:
    """``(physical, available)`` bytes this process can use.

    Windows reports both through GlobalMemoryStatusEx. On POSIX,
    physical comes from ``os.sysconf``. Available is Linux's ``MemAvailable``
    from ``/proc/meminfo`` (what a new allocation can really get, reclaimable
    page cache included); where that file is absent (macOS) available is
    taken as physical. A cgroup v2 ``memory.max`` below either one lowers it
    (:func:`_cgroup_memory`): /proc/meminfo describes the host, and a query
    capped by its cgroup that sized itself from the host would be OOM-killed
    instead of spilling.
    """
    if sys.platform == "win32":
        from atif_platform.windows import host_memory

        return host_memory()
    physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    available = physical
    try:
        with _PROC_MEMINFO.open(encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        pass
    limit, headroom = _cgroup_memory()
    if limit is not None:
        physical = min(physical, limit)
    if headroom is not None:
        available = min(available, headroom)
    return physical, min(physical, available)


def _query_memory_limit_bytes() -> int:
    """Bytes to cap ``query``'s DuckDB heap at, derived from the host.

    Half of physical RAM or :data:`_QUERY_MEMORY_TARGET_BYTES`, whichever is
    larger, but never above 80% of physical RAM (DuckDB's own default) and
    never above 80% of the memory available right now, floored at
    :data:`_QUERY_MEMORY_MIN_BYTES`. On a 124 GiB host that is 62 GiB; on an
    8 GiB guest with 6 GiB free it is 4.8 GiB, where the previous rule said
    8 GiB and DuckDB's default said 6.4 GiB, neither of which the guest had.
    """
    physical, available = _host_memory()
    target = max(int(physical * 0.5), _QUERY_MEMORY_TARGET_BYTES)
    ceiling = min(int(physical * 0.8), int(available * 0.8))
    return max(_QUERY_MEMORY_MIN_BYTES, min(target, ceiling))


def parse_size(text: str) -> int:
    """Bytes for a DuckDB-style size literal; raises ``ValueError`` on anything else."""
    return _parse_size(text)


def query_memory_limit_bytes() -> int:
    """The host- and cgroup-derived DuckDB cap; the ``lake`` commands open their writers under it."""
    return _query_memory_limit_bytes()


def _query_threads(memory_limit_bytes: int) -> int:
    """DuckDB threads for ``query``: one per :data:`_QUERY_BYTES_PER_THREAD` of cap.

    Capped at the CPUs this process may run on (``sched_getaffinity``, which
    sees a container's cpuset where ``cpu_count`` does not) and floored at
    one. DuckDB's own default is the core count, which is what made a 4 vCPU
    guest reserve four readers' worth of memory it did not have.
    """
    affinity = getattr(os, "sched_getaffinity", None)
    cpus = len(affinity(0)) if affinity is not None else (os.cpu_count() or 1)
    return max(1, min(cpus, memory_limit_bytes // _QUERY_BYTES_PER_THREAD))


_SIZE_UNITS: dict[str, int] = {
    "B": 1,
    "KB": 10**3,
    "MB": 10**6,
    "GB": 10**9,
    "TB": 10**12,
    "KIB": 1024,
    "MIB": 1024**2,
    "GIB": 1024**3,
    "TIB": 1024**4,
}

_SIZE_RE = re.compile(r"\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*")


def _parse_size(text: str) -> int:
    """Bytes for a DuckDB-style size literal (``6GB``, ``512 MiB``, ``123B``)."""
    match = _SIZE_RE.fullmatch(text)
    if match is None:
        problem = f"{text!r} is not a size (expected e.g. 6GB, 512MiB, 2000000000B)"
        raise ValueError(problem)
    number, unit = match.group(1), (match.group(2) or "B").upper()
    if unit not in _SIZE_UNITS:
        problem = f"{text!r} has an unknown unit (use B, KB, MB, GB, TB, KiB, MiB, GiB, TiB)"
        raise ValueError(problem)
    return int(float(number) * _SIZE_UNITS[unit])


@dataclass(frozen=True, slots=True)
class QueryResources:
    """What ``query`` hands DuckDB before it registers anything."""

    memory_limit_bytes: int
    threads: int


def _query_resources() -> QueryResources:
    """Resolve the memory cap and thread count for one ``query`` process.

    :data:`QUERY_MEMORY_LIMIT_ENV` and :data:`QUERY_THREADS_ENV` override the
    host-derived values; the thread default follows whichever cap is in
    force, so a caller who lowers the cap gets fewer threads for free.
    Raises ``ValueError`` on a malformed override; the command turns that
    into exit 64.
    """
    memory_env = os.environ.get(QUERY_MEMORY_LIMIT_ENV, "").strip()
    threads_env = os.environ.get(QUERY_THREADS_ENV, "").strip()
    if memory_env:
        memory = _parse_size(memory_env)
        if memory <= 0:
            problem = f"{QUERY_MEMORY_LIMIT_ENV} must be a positive size"
            raise ValueError(problem)
    else:
        memory = _query_memory_limit_bytes()
    if threads_env:
        threads = int(threads_env)
        if threads < 1:
            problem = f"{QUERY_THREADS_ENV} must be a positive integer"
            raise ValueError(problem)
    else:
        threads = _query_threads(memory)
    return QueryResources(memory_limit_bytes=memory, threads=threads)


def _checked_query_resources(fmt: OutputFormat) -> QueryResources:
    try:
        return _query_resources()
    except ValueError as exc:
        err = ClassifiedError(
            kind="invalid_input",
            exit_code=EXIT_CODES["invalid_input"],
            message=str(exc),
            hint=f"{QUERY_MEMORY_LIMIT_ENV} takes a size such as 6GB or 512MiB; "
            f"{QUERY_THREADS_ENV} takes a positive integer",
        )
        emit_error(err, fmt)
        raise SystemExit(err.exit_code) from exc


def _configure_query_resources(con: Any, resources: QueryResources, spill_dir: Path) -> None:
    """Size the connection to the host BEFORE registration.

    Registration is the heaviest thing ``query`` does (the eager JSON readers
    reserve memory per thread), so the cap and thread count must be in force
    before it runs, not after, which is where they used to be applied. The
    spill directory is set here for the same reason: a registration that
    spills must spill into the private directory. Extension auto-install and
    auto-load are switched off so nothing during registration can reach the
    network; the lance extension is LOADed only when it is already installed
    (:func:`atif_duck.infrastructure.registry.load_lance_extension`).
    """
    con.execute(f"SET threads={int(resources.threads)}")
    con.execute(f"SET memory_limit='{int(resources.memory_limit_bytes)}B'")
    con.execute(f"SET temp_directory={_sql_str(str(spill_dir))}")
    con.execute("SET autoinstall_known_extensions=false")
    con.execute("SET autoload_known_extensions=false")


@contextmanager
def _private_spill_dir() -> Generator[Path]:
    """A per-process spill directory outside the corpus, gone when the process is.

    ``mkdtemp`` creates it mode 0700 under the system temp dir. It is the
    ONLY directory the sandbox grants, so it is where DuckDB spills a query
    that exceeds ``memory_limit``; it used to be ``<corpus_root>/.duckdb_tmp``,
    inside the tree ``materialize`` scans, and files written there by caller
    SQL persisted between runs. Removed on every exit path, error included,
    after the connection is closed.
    """
    path = Path(tempfile.mkdtemp(prefix="atif-sql-query-"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _refuse_root(command: str, fmt: OutputFormat) -> None:
    """Exit 77 when running as uid 0, unless :data:`ALLOW_ROOT_ENV` is ``1``.

    The corpus artifacts are written mode 0444, which is what stops a
    ``COPY ... TO`` at a granted parquet from succeeding at the filesystem.
    Root ignores file modes, so as uid 0 that protection is gone and caller
    SQL could overwrite the corpus (measured: probe d2 of the MicroVM review
    rewrote ``steps.parquet`` as a one-row file). The override exists for
    containers that have no other user; it logs a warning so the run is on
    record.
    """
    geteuid = getattr(os, "geteuid", None)
    if geteuid is None or geteuid() != 0:
        return
    if os.environ.get(ALLOW_ROOT_ENV, "").strip() == "1":
        from loguru import logger

        logger.warning(
            "atif-sql {} is running as root because {}=1; the 0444 file modes no longer "
            "protect the corpus from the SQL this process runs",
            command,
            ALLOW_ROOT_ENV,
        )
        return
    err = ClassifiedError(
        kind="root_refused",
        exit_code=EXIT_CODES["root_refused"],
        message=f"atif-sql {command} refuses to run as root (uid 0)",
        hint=f"run it as an unprivileged user, or set {ALLOW_ROOT_ENV}=1 to override "
        "(a warning is logged; root can then overwrite corpus files from SQL)",
    )
    emit_error(err, fmt)
    raise SystemExit(err.exit_code)


#: Statement kinds the query sandbox executes. Everything else is refused
#: before execution, by name, using DuckDB's own parser on the hardened
#: connection. The refused kinds are the ones that name a file or defer a
#: statement past this check: COPY and COPY_DATABASE (DuckDB's ``allowed_paths``
#: grants are read-write, so ``COPY ... TO <granted parquet> (USE_TMP_FILE
#: false)`` would overwrite corpus data, and root ignores the 0444 mode that
#: used to stop it), EXPORT, ATTACH, DETACH, LOAD, EXTENSION (INSTALL),
#: PREPARE and EXECUTE (a prepared COPY parses as PREPARE). An allowlist, so a
#: statement kind a future DuckDB adds is refused until someone reads what it
#: does.
#:
#: PRAGMA and MULTI are out because DuckDB 2.0's parser no longer says what
#: they hold. 1.5 expanded a PRAGMA while parsing, so ``PRAGMA table_info``
#: came back as SELECT and ``COPY FROM DATABASE`` as COPY_DATABASE; 2.0 hands
#: back the unexpanded PRAGMA for every pragma and for ``COPY FROM DATABASE``
#: and ``IMPORT DATABASE`` alike, and one MULTI for a PIVOT that has to build
#: its column list first, whatever statement wraps it (``COPY (PIVOT ...) TO``
#: is one MULTI). Their SELECT forms still run: ``pragma_table_info('t')``,
#: ``DESCRIBE``, ``SHOW TABLES``, and PIVOT with an explicit ``IN`` list.
_QUERY_STATEMENT_KINDS: frozenset[str] = frozenset(
    {
        "SELECT",
        "EXPLAIN",
        "SET",
        "VARIABLE_SET",
        "CREATE",
        "CREATE_FUNC",
        "DROP",
        "ALTER",
        "INSERT",
        "UPDATE",
        "DELETE",
        "MERGE_INTO",
        "CALL",
        "TRANSACTION",
        "VACUUM",
        "ANALYZE",
    }
)


#: Lance table functions and path scans that open a dataset through Rust's
#: ``object_store`` rather than DuckDB's ``allowed_paths``. When ``register_vss``
#: loads the ``lance`` extension on the caller connection, direct calls to these
#: functions or replacement scans of ``*.lance`` directories are refused before
#: execution so caller SQL cannot read ``fts_lance/steps.lance`` outside its
#: corpus scope or outside the registered roots.
_LANCE_PATH_FUNCTIONS: frozenset[str] = frozenset(
    {
        "lance_fts",
        "lance_vector_search",
        "lance_hybrid_search",
        "__lance_scan",
        "__lance_namespace_scan",
        "__lance_exec",
        "__lance_show_auto_cleanup",
        "__lance_set_auto_cleanup",
        "__lance_cleanup_old_versions",
        "__lance_compact_files",
        "__lance_optimize_index",
    }
)
_TABLE_DIRECT_KEYWORDS: frozenset[str] = frozenset(
    {"FROM", "JOIN", "DESCRIBE", "SUMMARIZE", "TABLE"}
)
_FROM_END_KEYWORDS: frozenset[str] = frozenset(
    {
        "ON",
        "USING",
        "WHERE",
        "GROUP",
        "HAVING",
        "WINDOW",
        "QUALIFY",
        "ORDER",
        "LIMIT",
        "OFFSET",
        "UNION",
        "INTERSECT",
        "EXCEPT",
        "SELECT",
        "RETURNING",
        "SET",
        "VALUES",
    }
)
_DDL_TABLE_PREFIXES: frozenset[str] = frozenset(
    {"CREATE", "DROP", "ALTER", "TEMP", "TEMPORARY", "REPLACE"}
)


def _unquote_sql_token(text: str) -> str:
    quote = text[0]
    if quote in {'"', "'", "`"}:
        return text[1:-1].replace(quote * 2, quote)
    if text.startswith(("e'", "E'")):
        return text[2:-1]
    if quote == "$" and (end := text.find("$", 1)) >= 0:
        return text[end + 1 : -end - 1]
    return text


# DuckDB folds only ASCII letters when resolving identifiers, including quoted names.
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _ast_reads_lance(node: Any, relations: frozenset[str]) -> bool:
    """Find unqualified path relations, including scans folded out of the physical plan."""
    if isinstance(node, list):
        return any(_ast_reads_lance(child, relations) for child in node)
    if not isinstance(node, dict):
        return False
    if node.get("type") == "BASE_TABLE":
        name = str(node["table_name"]).translate(_ASCII_LOWER)
        return (
            not node["schema_name"]
            and not node["catalog_name"]
            and name.rstrip("/\\").endswith(".lance")
            and name not in relations
        )
    for entry in node.get("cte_map", {}).get("map", []):
        visible = relations.union([str(entry["key"]).translate(_ASCII_LOWER)])
        value = entry["value"]
        recursive = value["query_node"]["type"] == "RECURSIVE_CTE_NODE"
        if _ast_reads_lance(value, visible if recursive else relations):
            return True
        relations = visible
    return any(
        _ast_reads_lance(value, relations) for key, value in node.items() if key != "cte_map"
    )


def _tokens_read_lance(tokens: Sequence[tuple[str, str]], local_relations: set[str]) -> bool:
    """Table slots in DDL/DML, which DuckDB's SELECT serializer does not represent."""
    depth = 0
    from_depths: set[int] = set()
    scalar_from: set[int] = set()
    ctes: list[set[str]] = [local_relations.copy()]
    recursive_depths: set[int] = set()
    body_starts: dict[int, str] = {}
    cte_bodies: dict[int, str] = {}
    next_cte = -1
    for i, (kind, text) in enumerate(tokens):
        upper = text.upper()
        prev = tokens[i - 1][1].upper() if i else ""
        if text == "(":
            depth += 1
            body = body_starts.get(i)
            if body is not None:
                cte_bodies[depth] = body
            ctes.append({body} if body is not None and depth - 1 in recursive_depths else set())
            if prev in {"TRIM", "EXTRACT"}:
                scalar_from.add(depth)
        elif text == ")":
            from_depths.discard(depth)
            scalar_from.discard(depth)
            recursive_depths.discard(depth)
            ctes.pop()
            if name := cte_bodies.pop(depth, None):
                ctes[-1].add(name)
                if i + 1 < len(tokens) and tokens[i + 1][1] == ",":
                    next_cte = i + 2
            depth -= 1
        elif kind == "keyword":
            if upper == "WITH":
                next_cte = i + 1
                if next_cte < len(tokens) and tokens[next_cte][1].upper() == "RECURSIVE":
                    recursive_depths.add(depth)
                    next_cte += 1
                else:
                    recursive_depths.discard(depth)
            elif upper == "JOIN" or (upper == "FROM" and depth not in scalar_from):
                from_depths.add(depth)
            elif upper in _FROM_END_KEYWORDS and upper not in {"ON", "USING"}:
                from_depths.discard(depth)
        elif kind in {"identifier", "string_const"}:
            name = _unquote_sql_token(text).translate(_ASCII_LOWER)
            if i == next_cte:
                j = i + 1
                if j < len(tokens) and tokens[j][1] == "(":  # Optional CTE column aliases.
                    while j < len(tokens) and tokens[j][1] != ")":
                        j += 1
                    j += 1
                if [t.upper() for _, t in tokens[j : j + 2]] == ["AS", "("]:
                    body_starts[j + 1] = name
            if not name.rstrip("/\\").endswith(".lance") or any(name in scope for scope in ctes):
                continue
            if prev == "TABLE" and i > 1 and tokens[i - 2][1].upper() in _DDL_TABLE_PREFIXES:
                continue
            if prev == "FROM" and depth in scalar_from:
                continue
            if prev in _TABLE_DIRECT_KEYWORDS or (prev == "," and depth in from_depths):
                return True
    return False


def _plan_reads_lance(nodes: list[dict[str, Any]]) -> bool:
    return any(
        node["name"].strip() == "__LANCE_SCAN" or _plan_reads_lance(node["children"])
        for node in nodes
    )


def _lance_tokens(sql: str) -> list[tuple[str, str]]:
    import duckdb

    raw = duckdb.tokenize(sql)
    # DuckDB reports UTF-8 byte offsets, including for quoted and non-ASCII identifiers.
    encoded = sql.encode()
    return [
        (kind.name, encoded[start : raw[i + 1][0] if i + 1 < len(raw) else None].decode().strip())
        for i, (start, kind) in enumerate(raw)
        if kind.name != "comment"
    ]


def _update_local_relations(tokens: Sequence[tuple[str, str]], local: set[str]) -> None:
    words = [text.upper() for _, text in tokens if text != ";"]
    tokens = [token for token in tokens if token[1] != ";"]
    if not words:
        return
    i = 1
    if words[0] == "CREATE":
        if words[i : i + 2] == ["OR", "REPLACE"]:
            i += 2
        if words[i : i + 1] in (["TEMP"], ["TEMPORARY"]):
            i += 1
        if words[i : i + 1] in (["TABLE"], ["VIEW"]):
            i += 1
            if words[i : i + 3] == ["IF", "NOT", "EXISTS"]:
                i += 3
            if len(tokens) > i and tokens[i][0] == "identifier" and words[i + 1 : i + 2] != ["."]:
                local.add(_unquote_sql_token(tokens[i][1]).translate(_ASCII_LOWER))
    elif words[0] == "DROP" and words[1:2] in (["TABLE"], ["VIEW"]):
        i = 4 if words[2:4] == ["IF", "EXISTS"] else 2
        if len(tokens) == i + 1 and tokens[i][0] == "identifier":
            local.discard(_unquote_sql_token(tokens[i][1]).translate(_ASCII_LOWER))
        else:
            local.clear()
    elif words[0] in {"ALTER", "DROP", "ROLLBACK", "ABORT", "COMMIT", "END", "SET", "USE", "CALL"}:
        # The set models unqualified names at execution time. Forget names when
        # a catalog or search-path change makes their resolution uncertain.
        local.clear()


def _refused_lance_reads(
    con: Any, sql: str, tokens: Sequence[tuple[str, str]], local: set[str]
) -> list[str]:
    """Direct Lance path functions and replacement scans in one parser-delimited statement."""
    import duckdb

    functions = [
        name
        for ((kind, text), (_, following)) in pairwise(tokens)
        if kind == "identifier"
        and following == "("
        and (name := _unquote_sql_token(text).lower()) in _LANCE_PATH_FUNCTIONS
    ]
    if functions:
        return functions
    ast = json.loads(con.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])
    if (
        _tokens_read_lance(tokens, local)
        if ast["error"]
        else _ast_reads_lance(ast, frozenset(local))
    ):
        return ["LANCE_PATH"]
    # A plan can expose scans introduced at bind time. Later statements in a batch
    # can depend on local objects the earlier statements have yet to create.
    try:
        plan = con.execute("EXPLAIN (FORMAT JSON) " + sql).fetchone()
    except duckdb.Error:
        return []
    return ["LANCE_PATH"] if plan and _plan_reads_lance(json.loads(plan[1])) else []


def _refused_statement_kinds(con: Any, sql: str) -> list[str]:
    """Statement kinds in ``sql`` outside :data:`_QUERY_STATEMENT_KINDS`, in order, once each.

    ``extract_statements`` is the parser ``execute`` uses, so there is no
    second grammar to disagree with it, and it runs on the hardened
    connection so a PRAGMA that reads a file while parsing meets the same
    allowlist the query would. A parse error propagates as DuckDB's own
    ``ParserException`` (exit 64), exactly as ``execute`` would have raised it.

    A statement whose type the Python binding has no member for is refused as
    ``UNKNOWN``: DuckDB 2.0's ``StatementType`` raises ``ValueError`` there
    (``UPDATE EXTENSIONS`` is type 29), where 1.5 answered ``???``.
    """
    refused: list[str] = []
    statements = con.extract_statements(sql)
    for statement in statements:
        try:
            kind = str(statement.type.name)
        except ValueError:
            kind = "UNKNOWN"
        if kind not in _QUERY_STATEMENT_KINDS and kind not in refused:
            refused.append(kind)
    if refused:
        return refused
    import duckdb

    try:
        lance_loaded = con.execute(
            "SELECT 1 FROM duckdb_extensions() WHERE extension_name = 'lance' AND loaded"
        ).fetchone()
    except duckdb.PermissionException:
        # DuckDB 2.0 lists the on-disk extension directory, outside the query grants.
        # This internal table function is registered only when Lance is loaded.
        lance_loaded = con.execute(
            "SELECT 1 FROM duckdb_functions() WHERE internal AND function_name = '__lance_scan'"
        ).fetchone()
    if lance_loaded:
        rows = con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE schema_name=current_schema() "
            "AND database_name IN ('temp', current_database()) "
            "UNION ALL SELECT view_name FROM duckdb_views() WHERE schema_name=current_schema() "
            "AND database_name IN ('temp', current_database())"
        ).fetchall()
        local = {str(name).translate(_ASCII_LOWER) for (name,) in rows}
        for statement in statements:
            tokens = _lance_tokens(statement.query)
            refused.extend(_refused_lance_reads(con, statement.query, tokens, local))
            _update_local_relations(tokens, local)
    return list(dict.fromkeys(refused))


#: Config options caller SQL may still change after the sandbox locks. Only
#: ``TimeZone``: rendering timestamps in the reader's zone is an ordinary
#: analytics need and grants no filesystem or network reach. Everything else
#: (``threads``, ``errors_as_json``, ``memory_limit``, the allowlists) stays
#: frozen, because a widenable allowlist is not an allowlist.
_QUERY_UNLOCKED_CONFIGS: tuple[str, ...] = ("TimeZone",)


def _lazy_read_paths(*corpus_roots: Path) -> list[Path]:
    """Analytics parquets a registered view reads LAZILY, at caller-query time.

    ``register_raw`` materializes the JSON session artifacts into TEMP
    TABLEs, and ``register_vss`` holds the Lance store open through an
    ATTACH, so both survive the sandbox with no allowlist entry. The
    analytics views are ``read_parquet`` over files on disk, bound but not
    read until the caller selects from them — those paths are the ones that
    must stay reachable. The other lazily-read set, the per-session columnar
    parquets, is reported by ``register`` itself (``RawSources.lazy_read_paths``)
    because only the registry knows which sessions it bound that way.
    """
    return sorted(
        p for root in corpus_roots for p in (root / "analytics").rglob("*.parquet") if p.is_file()
    )


def _harden_query_connection(
    con: Any,
    *,
    corpus_root: Path,
    spill_dir: Path,
    columnar_paths: Sequence[Path] = (),
    analytics_roots: Sequence[Path] = (),
) -> None:
    """Sandbox a fully-registered connection before it runs caller SQL.

    ``query`` executes SQL an agent composed while reading third-party text
    out of the transcript corpus, so the statement is untrusted: without this
    it reaches ``read_text`` on any file the user can read, ``COPY`` to any
    path, ``ATTACH`` of unrelated databases, and ``INSTALL httpfs`` for
    network egress.

    The memory cap, thread count and spill directory are NOT set here any
    more: :func:`_configure_query_resources` applies them before
    ``register`` runs, because registration is what needs them. This
    function arms the allowlists and freezes the configuration.

    Reach is granted at two granularities, and the split is what keeps
    injected SQL from overwriting the corpus it was read from:

    * ``allowed_directories`` holds ONLY ``spill_dir``, the per-process
      private directory from :func:`_private_spill_dir`, which must accept
      writes for a query that exceeds ``memory_limit`` to complete at all.
      It lives outside the corpus and is removed when the process exits, so
      nothing written there persists and nothing under the corpus root is
      writable. (DuckDB grants a directory read-write, so a ``COPY`` into it
      would succeed at this layer; the statement gate in :func:`query`
      refuses COPY before it gets here.)
    * ``allowed_paths`` holds the individual files the views read lazily:
      the analytics parquets from :func:`_lazy_read_paths` and the
      per-session columnar parquets in ``columnar_paths`` (what
      ``register`` bound this connection to). A file grant lets
      ``read_parquet`` open that exact path. Nothing else under the corpus
      is named, so ``read_text`` of a ``trajectory.json`` is refused. DuckDB
      has no read-only grant, on 1.5.5 or 2.0.0 (measured: a ``read_parquet`` relation
      bound before ``enable_external_access=false`` is refused at query time
      without a grant, and ``duckdb_settings()`` lists no write switch), so
      each grant is read-write and ``COPY ... TO <granted parquet>
      (USE_TMP_FILE false)`` would overwrite it. Two things close that: the
      statement gate refuses COPY for any uid, and :func:`_refuse_root`
      keeps the producer's 0444 modes meaningful by refusing uid 0.

    Four ordering constraints, each one required:

    * Both allowlists must be set BEFORE ``enable_external_access``. On their
      own they block nothing; disabling external access is what arms them,
      and DuckDB then refuses to widen either list.
    * Those settings are rejected pre-boot, so they cannot move into
      ``duckdb.connect(config=...)`` — and they must follow ``register`` so
      the corpus globs and the Lance ATTACH still bind.
    * ``allowed_configs`` must precede ``lock_configuration``, which is what
      makes its exemptions mean anything.
    * ``lock_configuration`` must come LAST (it freezes every option above,
      including itself). Without it the memory cap is decorative: caller SQL
      can just ``SET memory_limit`` back up.
    """
    con.execute(f"SET allowed_directories=[{_sql_str(str(spill_dir))}]")
    lazy_paths = ", ".join(
        _sql_str(str(path))
        for path in (*columnar_paths, *_lazy_read_paths(*(analytics_roots or (corpus_root,))))
    )
    con.execute(f"SET allowed_paths=[{lazy_paths}]")
    unlocked = ", ".join(_sql_str(name) for name in _QUERY_UNLOCKED_CONFIGS)
    con.execute(f"SET allowed_configs=[{unlocked}]")
    con.execute("SET enable_external_access=false")
    con.execute("SET lock_configuration=true")


def sandbox_corpus_connection(corpus_root: Path, spill_dir: Path) -> Any:
    """A connection over ``corpus_root``'s per-session views, locked as ``query`` locks its own.

    Sized to the host with ``spill_dir`` as its spill directory, registered
    without the lake or the embeddings store, then hardened by
    :func:`_harden_query_connection`. ``materialize --filter`` runs each
    filter script on one of these (:mod:`atif_cli.sql_filter`). The caller
    closes it.
    """
    import duckdb

    from atif_duck.infrastructure.registry import register

    con = duckdb.connect()
    try:
        _configure_query_resources(con, _query_resources(), spill_dir)
        sources = register(con, corpus_root, skip_vss=True)
        _harden_query_connection(
            con,
            corpus_root=corpus_root,
            spill_dir=spill_dir,
            columnar_paths=sources.lazy_read_paths,
        )
    except BaseException:
        con.close()
        raise
    return con


def refused_statement_kinds(con: Any, sql: str) -> list[str]:
    """The statement kinds in ``sql`` the query sandbox refuses (:func:`_refused_statement_kinds`)."""
    return _refused_statement_kinds(con, sql)


def _corpus_settings(
    source_root: Path | None,
    corpus_root: Path | None,
    agent: str | None = None,
) -> CorpusSettings:
    """Pass explicit flags as settings inputs, before deriving the selected agent's roots."""
    from atif_corpus.domain.agents import AgentSource as CorpusAgentSource
    from atif_corpus.infrastructure.settings import CorpusSettings

    overrides: dict[str, Any] = {}
    if agent is not None:
        overrides["agent"] = _resolve_agent(agent, CorpusAgentSource)
    if source_root is not None:
        overrides["source_root"] = source_root
    if corpus_root is not None:
        overrides["corpus_root"] = corpus_root
    return CorpusSettings(**overrides)


def _env_agent() -> str:
    """The ``ATIF_SQL_AGENT`` setting, or the default spelling.

    ``materialize`` / ``status`` / ``query`` read this through
    ``CorpusSettings``, which is env-aware for every field. ``convert`` takes no
    corpus settings at all, so it would have ignored the variable and run the
    Claude Code converter over a Codex rollout — which fails with "no
    convertible events", blaming the transcript for the wrong adapter.
    """
    import os

    return os.environ.get("ATIF_SQL_AGENT", "claude-code")


def _resolve_agent(value: str, agent_enum: Any) -> Any:
    """Parse an ``--agent`` value, or exit 64 naming the accepted spellings.

    cyclopts would coerce a StrEnum parameter itself, but the enum lives behind
    a DEFERRED import (it comes from atif-converter, which builds the ATIF
    models), and the lean-import test pins that atif_converter stays out of
    the fast path. So the
    flag is typed ``str`` at the signature and parsed here, inside the command
    body, with the same exit code an unparseable path would get.
    """
    try:
        return agent_enum(value)
    except ValueError:
        accepted = ", ".join(member.value for member in agent_enum)
        print(f"error: unknown --agent {value!r} (expected one of: {accepted})", file=sys.stderr)
        raise SystemExit(EXIT_CODES["invalid_input"]) from None


# ---------------------------------------------------------------------------
# convert
# ---------------------------------------------------------------------------


@app.command
def convert(
    session_jsonl: Path,
    *,
    agent: str | None = None,
    session_id: str | None = None,
    include_subagents: Annotated[bool, cyclopts.Parameter(negative="--no-subagents")] = True,
    trajectory_out: Path | None = None,
) -> None:
    """Convert one native transcript or SQLite session to ATIF.

    One-shot convert-and-audit (CONTRACT §CLI). With ``--trajectory-out``,
    the ENRICHED trajectory is written there, ``edges.jsonl`` lands next to
    it (always — the edges are part of the contract's conversion output),
    and stdout carries the trajectory path plus the loss summary. Without
    it, the trajectory JSON itself goes to stdout (edges are skipped: there
    is no "next to the output" on a stream).

    Parameters
    ----------
    session_jsonl
        Path to the native transcript file or session database.
    agent
        Agent that wrote the transcript. Defaults to ``claude-code``.
    session_id
        Session to convert from a SQLite database holding multiple sessions.
    include_subagents
        Stage ``<session>/subagents/**.jsonl`` side-files alongside the main
        chain. Claude Code only — a Codex rollout has no side-files, so the
        flag is accepted and ignored there.
    trajectory_out
        Write the trajectory JSON here (plus ``edges.jsonl`` beside it)
        instead of stdout.

    Exit codes: 0 ok, 2 empty session, 64 invalid input or unknown agent,
    65 validation, 70 conversion.
    """
    from atif_cli.converter_adapter import RealConverter
    from atif_converter.domain.agents import AgentSource
    from atif_converter.domain.errors import (
        DomainError,
        EmptySessionError,
        InvalidSessionInput,
    )

    resolved_agent = _resolve_agent(agent or _env_agent(), AgentSource)
    try:
        result, report = RealConverter(
            agent=resolved_agent, include_subagents=include_subagents
        ).audit(session_jsonl, session_id=session_id)
    except InvalidSessionInput as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_CODES["invalid_input"]) from exc
    except EmptySessionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_CODES["empty_session"]) from exc
    except DomainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_CODES["runtime_error"]) from exc

    if trajectory_out is not None:
        trajectory_out.parent.mkdir(parents=True, exist_ok=True)
        trajectory_out.write_text(json.dumps(result.trajectory, indent=2, default=str) + "\n")
        edges_out = trajectory_out.parent / "edges.jsonl"
        edges_out.write_text("".join(f"{line}\n" for line in result.edges_lines))
        print(f"trajectory: {trajectory_out}")
        print(f"edges: {edges_out} ({len(result.edges_lines)} lines)")
    else:
        print(json.dumps(result.trajectory, indent=2, default=str))

    print(
        json.dumps(
            {
                "loss_report": report.to_json(),
                "validation_errors": list(result.validation_errors),
            },
            indent=2,
        )
    )
    if result.validation_errors:
        raise SystemExit(EXIT_CODES["validation_error"])


# ---------------------------------------------------------------------------
# materialize
# ---------------------------------------------------------------------------


def _print_report(report: MaterializationReport, fmt: OutputFormat) -> None:
    """Emit a MaterializationReport: human lines on TTY, JSON otherwise.

    An unreadable session lands in no other counter — not materialized, not
    up-to-date, not skipped-live, not failed, and never marked — so a pass
    that could only stat nothing prints all zeroes and reads as an idle,
    complete corpus unless ``unreadable`` is shown alongside them. A rejected
    session (a transcript whose name fails the session id boundary) is the
    same kind of silence and gets the same treatment; its name is printed
    ``repr``-quoted because the whole point is that it carries odd characters.

    ``removed`` counts sessions whose source vanished THIS pass. Nothing is
    deleted any more: their artifacts are kept and marked
    ``source_present: false``, and ``retained`` counts every session kept
    without a source. ``empty`` counts transcripts with nothing to convert,
    which are recorded rather than failed; ``from_archive`` counts
    source-removed sessions re-converted from their raw source archive.
    """
    payload = {
        "materialized": report.materialized_count,
        "up_to_date": report.up_to_date_count,
        "skipped_live": report.skipped_live_count,
        "failed": report.failed_count,
        "failures": [{"session_id": f.session_id, "error": f.error} for f in report.failures],
        "empty": report.empty_count,
        "empty_session_ids": list(report.empty_session_ids),
        "removed": report.sessions_removed,
        "removed_session_ids": list(report.removed_session_ids),
        "retained": report.retained_count,
        "from_archive": report.archive_count,
        "from_archive_session_ids": list(report.archive_session_ids),
        "unreadable": report.unreadable_count,
        "unreadable_session_ids": list(report.unreadable_session_ids),
        "rejected": report.rejected_count,
        "rejected_session_ids": list(report.rejected_session_ids),
        "total_seconds": round(report.total_seconds, 3),
        "convert_seconds": round(report.convert_seconds, 3),
        "workers": report.workers,
        "artifact_seconds": round(report.artifact_seconds, 3),
        "lake_synced": report.sink_synced_count,
        "lake_pending": len(report.sink_pending_session_ids),
        "lake_pending_session_ids": list(report.sink_pending_session_ids),
        "lake_error": report.sink_error,
        "lake_seconds": round(report.sink_seconds, 3),
    }
    if resolve_format(fmt) is OutputFormat.TABLE:
        print(
            f"materialized: {report.materialized_count}  "
            f"up-to-date: {report.up_to_date_count}  "
            f"skipped-live: {report.skipped_live_count}  "
            f"failed: {report.failed_count}  "
            f"empty: {report.empty_count}  "
            f"removed: {report.sessions_removed}  "
            f"retained: {report.retained_count}  "
            f"from-archive: {report.archive_count}  "
            f"unreadable: {report.unreadable_count}  "
            f"rejected: {report.rejected_count}"
        )
        print(
            f"total: {report.total_seconds:.2f}s  "
            f"(convert: {report.convert_seconds:.2f}s summed over {report.workers} worker(s), "
            f"lake: {report.sink_synced_count} synced in {report.sink_seconds:.2f}s)"
        )
        if report.sink_error is not None:
            print(
                f"  LAKE PENDING {len(report.sink_pending_session_ids)} session(s): "
                f"{report.sink_error}",
                file=sys.stderr,
            )
        for failure in report.failures:
            print(f"  FAILED {failure.session_id}: {failure.error}", file=sys.stderr)
        for session_id in report.unreadable_session_ids:
            print(f"  UNREADABLE {session_id}", file=sys.stderr)
        for session_name in report.rejected_session_ids:
            print(f"  REJECTED {session_name!r}", file=sys.stderr)
    else:
        emit_json(payload, fmt)


def _materialize_worker_setup() -> None:
    """Give a materialize pool worker the stderr sink :func:`main` gives the parent.

    A spawned worker starts with loguru's default DEBUG sink, so without this
    every debug line the converter or the atomic writer emits in a worker
    would land on the CLI's stderr in a format the parent never uses. Reads
    :data:`LOG_LEVEL_ENV` the same way, because the environment is what a
    spawned child inherits. Module-level so the executor can pickle it.
    """
    from loguru import logger

    logger.remove()
    try:
        logger.add(sys.stderr, level=_stderr_log_level())
    except ValueError:
        logger.add(sys.stderr, level=DEFAULT_LOG_LEVEL)


def _read_filter_scripts(paths: Sequence[str], fmt: OutputFormat) -> tuple[str, ...]:
    """Each ``--filter`` script's text, in command-line order; exit 64 on one that can't be used.

    ``-`` reads stdin, once, here in the parent, so a pool's workers share the
    text. A script that can't be read, or holds nothing, fails the command
    before the pass starts.
    """
    scripts: list[str] = []
    stdin_read = False
    for path in paths:
        problem: str | None = None
        text = ""
        if path == "-":
            if stdin_read:
                problem = "--filter - is given twice, and stdin holds one script"
            else:
                text = sys.stdin.read()
                stdin_read = True
        else:
            try:
                text = Path(path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                problem = f"cannot read filter script {path}: {exc}"
        if problem is None and not text.strip():
            problem = f"filter script {path} is empty"
        if problem is not None:
            err = ClassifiedError(
                kind="invalid_input",
                exit_code=EXIT_CODES["invalid_input"],
                message=problem,
                hint="pass each --filter a readable UTF-8 SQL script, or - once for stdin",
            )
            emit_error(err, fmt)
            raise SystemExit(err.exit_code)
        scripts.append(text)
    return tuple(scripts)


@app.command
def materialize(
    *,
    agent: str | None = None,
    force: bool = False,
    quiesce_seconds: int | None = None,
    source_root: Path | None = None,
    corpus_root: Path | None = None,
    sessions: str | None = None,
    workers: int | None = None,
    lake: Annotated[bool, cyclopts.Parameter(negative="--no-lake")] = True,
    relocatable: bool | None = None,
    filter_scripts: Annotated[
        list[str] | None,
        cyclopts.Parameter(name="--filter", consume_multiple=False, allow_leading_hyphen=True),
    ] = None,
    fmt: Annotated[OutputFormat, cyclopts.Parameter(name="--format")] = OutputFormat.AUTO,
) -> None:
    """Sync the materialized corpus with the raw transcript corpus.

    Runs one scan → plan → convert → write pass through atif-corpus's
    materialize use case, with atif-converter's real converter adapted
    behind the ConverterPort (see :mod:`atif_cli.converter_adapter`). Each
    session is written as ``trajectory.json.zst``, ``edges.jsonl.zst`` and
    ``session_events.jsonl.zst`` (zstd), ``loss_report.json``, ``meta.json``
    and its raw source archive; the lake holds the queryable rows. The CLI
    owns the wall clock and the version pins stamped into ``meta.json``.

    Parameters
    ----------
    agent
        Which agent's transcripts to discover and convert (default ``claude-code``).
        It selects the discovery layout, the converter,
        and — unless a root is given explicitly — both default roots, so
        ``--agent codex`` alone materializes ``<CODEX_HOME>/sessions`` into its
        own corpus without touching the Claude Code one.
    force
        Re-materialize every quiescent session regardless of the watermark.
    quiesce_seconds
        Source-silence threshold; default from settings (contract: 300).
    source_root
        Override the raw transcript root (default: env ``ATIF_SQL_SOURCE_ROOT``,
        or ``<CLAUDE_CONFIG_DIR>/projects`` / ``<CODEX_HOME>/sessions`` per
        ``--agent``).
    corpus_root
        Override the materialized corpus root (default: env or
        ``~/.atif-sql/corpus/<slug>``).
    sessions
        Comma-separated session-id filter — only these sessions are planned
        this pass (contract-compatible extension; other sessions' watermark
        entries are left untouched).
    workers
        Processes for the convert+write stage. Default from
        ``ATIF_SQL_MATERIALIZE_WORKERS``, else ``min(8, cpu_count)``. ``1``
        is the single-process reference path; above that a process pool
        converts sessions in parallel and writes byte-identical artifacts.
        Below ``1`` exits 64.
    lake
        After the sessions are swapped into place, replace the rows of every
        session whose rows in the DuckLake at ``ATIF_SQL_LAKE_ROOT`` (default
        ``~/.atif-sql/lake``) are missing or older than its ``meta.json``, one
        transaction per batch, in this process. Does nothing until ``atif-sql
        lake rebuild`` has created the lake. A failed lake write is reported,
        with the sessions this pass published in ``lake_pending``, and the
        next pass with the lake syncs whatever is still behind. ``--no-lake``
        skips the lake; ``status`` counts the sessions that leaves behind.
    relocatable
        Write a corpus several machines can share: each session records this machine as
        ``meta.host``, and the pass marks, guards and re-converts from an archive only this
        machine's sessions. Default from ``ATIF_SQL_RELOCATABLE``.
    filter_scripts
        A SQL script that decides what of each converted session publishes, run before
        any of it is written; repeatable, in order, and ``-`` reads one script from
        stdin. Each script sees the public views over that one session under the
        query sandbox and leaves a relation named ``directives`` (``prune_tool_result``,
        ``drop_reasoning``, ``drop_event``, ``drop_blob``, ``replace``); a script stops
        publication by calling ``error()``. The pass writes no raw source archive or
        edges, re-converts nothing from an archive, and stamps ``filtered: true`` into every
        ``meta.json`` it writes; a pass without ``--filter`` fails the filtered
        sessions it plans instead of overwriting them. Re-run a policy over a session
        with ``--sessions <id> --force --filter ...``. An unreadable or empty script
        exits 64.
    fmt
        Report format; ``auto`` = human lines on TTY, JSON on a pipe.
    """
    from atif_cli.converter_adapter import RealConverter
    from atif_cli.sql_filter import SqlArtifactFilter
    from atif_converter.domain.atif import UPSTREAM_VERSION as ATIF_MODELS_VERSION
    from atif_converter.domain.schema_version import CONVERTER_SCHEMA_VERSION
    from atif_corpus.application.materialize import (
        Provenance,
        SuspiciousEmptyScanError,
        materialize as materialize_use_case,
    )
    from atif_corpus.domain.source_layout import layout_for
    from atif_duck.infrastructure.fts import fts_needs_sync, sync_materialized_fts
    from atif_duck.infrastructure.lake import DuckLakeSessionSink, LakeLayout
    from atif_duck.infrastructure.lake_settings import LakeSettings

    settings = _corpus_settings(source_root, corpus_root, agent)
    lake_settings = LakeSettings()
    lake_layout = LakeLayout(lake_settings.lake_root)
    source_layout = layout_for(settings.agent)
    session_filter = (
        [s for s in (part.strip() for part in sessions.split(",")) if s]
        if sessions is not None
        else None
    )
    worker_count = workers if workers is not None else settings.materialize_workers
    if worker_count < 1:
        emit_error(
            ClassifiedError(
                kind="invalid_input",
                exit_code=EXIT_CODES["invalid_input"],
                message=f"--workers must be >= 1, got {worker_count}",
                hint="pass --workers 1 for the single-process path",
            ),
            fmt,
        )
        raise SystemExit(EXIT_CODES["invalid_input"])
    scripts = _read_filter_scripts(filter_scripts, fmt) if filter_scripts else ()
    try:
        report = materialize_use_case(
            source_root=settings.source_root,
            corpus_root=settings.corpus_root,
            converter=RealConverter(agent=settings.agent),
            source_layout=source_layout,
            provenance=Provenance(
                materialized_at=_now_iso(),
                # The harbor release the vendored ATIF models match; harbor itself
                # isn't installed with atif-sql, so this is provenance, not a lookup.
                harbor_version=ATIF_MODELS_VERSION,
                # The release that did the converting, looked up under the ONE
                # published distribution. `atif-converter` isn't a distribution in
                # the bundled wheel, so looking it up answered "unknown" for every
                # installed run. Provenance only: staleness keys on the schema below.
                converter_version=_version_of("atif-sql"),
            ),
            # The converter's own output version. A session recording another
            # one re-converts, from its source archive if the source is gone.
            converter_schema=CONVERTER_SCHEMA_VERSION,
            # No per-session parquet any more, so no columnar schema to
            # expect: a session written with them (before `corpus slim`) is
            # as current as one written without, and the lake loads either.
            quiesce_seconds=(
                quiesce_seconds if quiesce_seconds is not None else settings.quiesce_seconds
            ),
            force=force,
            session_ids=session_filter,
            workers=worker_count,
            worker_setup=_materialize_worker_setup,
            session_sink=(
                DuckLakeSessionSink(
                    lake_layout,
                    sync_lexical=not scripts,
                    lock_timeout_seconds=lake_settings.lake_lock_timeout_seconds,
                    load_batch_size=lake_settings.lake_load_batch_size,
                    sync_batch_size=lake_settings.lake_sync_batch_size,
                    memory_limit_bytes=_query_memory_limit_bytes(),
                    stage_workers=lake_settings.lake_stage_workers,
                )
                if lake
                else None
            ),
            relocatable=relocatable if relocatable is not None else settings.relocatable,
            artifact_filter=SqlArtifactFilter(scripts) if scripts else None,
        )
    except SuspiciousEmptyScanError as exc:
        # The corpus's loudest data-loss tripwire, so it gets a code an
        # unattended lane can branch on. Uncaught it would exit 1, which a
        # caller cannot tell apart from a crash — and the two want opposite
        # responses: a crash is worth retrying, a wrong source_root is not.
        emit_error(
            ClassifiedError(
                kind="suspicious_scan",
                exit_code=EXIT_CODES["suspicious_scan"],
                message=str(exc),
                hint="check --source-root / ATIF_SQL_SOURCE_ROOT; nothing was removed",
            ),
            fmt,
        )
        raise SystemExit(EXIT_CODES["suspicious_scan"]) from exc
    if (
        not scripts
        and (not lake or not lake_layout.exists() or report.sink_error)
        and fts_needs_sync(settings.corpus_root)
    ):
        sync_materialized_fts(settings.corpus_root)
    _print_report(report, fmt)


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def _embed_settings(fmt: OutputFormat) -> EmbedSettings:
    """The embedding settings from the environment, or exit 64 naming the bad one.

    A width the selected provider cannot emit (``ATIF_SQL_OUTPUT_DIMENSION=1024``
    with ``ATIF_SQL_EMBED_PROVIDER=gemma``) is malformed input, not a traceback.
    """
    from pydantic import ValidationError

    from atif_embed.infrastructure.settings import EmbedSettings

    try:
        return EmbedSettings()
    except ValidationError as exc:
        raise _invalid_settings(exc, fmt) from exc


def _invalid_settings(exc: ValueError, fmt: OutputFormat) -> SystemExit:
    """Report a settings error without echoing user-provided values."""
    from pydantic import ValidationError

    if isinstance(exc, ValidationError):
        reasons = "; ".join(str(e["msg"]).removeprefix("Value error, ") for e in exc.errors())
        message = f"invalid {exc.title}: {reasons}"
    else:
        message = str(exc)
    err = ClassifiedError(
        kind="invalid_input",
        exit_code=EXIT_CODES["invalid_input"],
        message=message,
        hint="check your ATIF_SQL_* environment variables, .env, and config.toml",
    )
    emit_error(err, fmt)
    return SystemExit(err.exit_code)


def _vector_surface(corpus_root: Path, fmt: OutputFormat) -> dict[str, Any]:
    """How ``query`` and ``search`` will see the embeddings store, without installing anything.

    The extension check reads ``duckdb_extensions()`` on a throwaway
    connection (the local extension directory, a few milliseconds, no
    network); the store check is the directory ``embed`` writes, resolved the
    way ``query`` and ``search`` resolve it (``ATIF_SQL_LANCE_URI`` wins, then
    the selected provider's directory under the corpus root).
    """
    import duckdb

    from atif_duck.infrastructure.registry import lance_extension_installed

    embed_settings = _embed_settings(fmt)
    store = embed_settings.resolve_lance_uri(corpus_root)
    con = duckdb.connect()
    try:
        installed = lance_extension_installed(con)
    finally:
        con.close()
    store_present = store.is_dir()
    if store_present and installed:
        state, note = "ready", f"store at {store}"
    elif store_present:
        state = "extension_missing"
        note = (
            "store present but the lance DuckDB extension is not installed; "
            "run `atif-sql embed --install-extension`"
        )
    else:
        state, note = "no_store", "no embeddings store; run `atif-sql embed --all --no-dry-run`"
    return {
        "embed_provider": embed_settings.embed_provider,
        "embeddings_store": str(store),
        "lance_extension_installed": installed,
        "embeddings_store_present": store_present,
        "vector_search": state,
        "note": note,
    }


def _lake_surface(corpus_root: Path) -> dict[str, Any]:
    """Whether ``query`` will read this corpus from the lake, and the lake's vitals.

    ``state`` is ``ready`` (query reads the lake), ``absent``, ``stale``,
    ``extension_missing``, or ``corpus_missing`` (the lake does not hold this
    corpus yet; the next materialize loads it). ``pending`` counts this
    corpus's sessions whose lake rows are missing or older than their
    ``meta.json``.
    """
    from atif_duck.infrastructure.lake import LakeLayout, lake_pending_session_ids, lake_status
    from atif_duck.infrastructure.lake_settings import LakeSettings

    layout = LakeLayout(LakeSettings().lake_root)
    state = lake_status(layout).as_dict()
    registered = {c["corpus"]: c for c in state["corpora"]}
    mine = registered.get(corpus_root.name)
    if not state["present"]:
        name, note = "absent", "no lake; run `atif-sql lake rebuild`"
    elif not state["extension_installed"]:
        name, note = "extension_missing", "the ducklake extension is not installed"
    elif not state["schema_current"]:
        name, note = "stale", f"schema {', '.join(state['stale']) or state['error']}"
    elif mine is None or Path(mine["corpus_root"]).resolve() != corpus_root.resolve():
        name, note = "corpus_missing", "the lake does not hold this corpus"
    else:
        name, note = "ready", f"{mine['sessions']} sessions, last write {state['last_write']}"
    return {
        "state": name,
        "note": note,
        "root": state["root"],
        "schema": state["schema"],
        "snapshots": state["snapshots"],
        "data_files": state["data_files"],
        "last_write": state["last_write"],
        "sessions": mine["sessions"] if mine else 0,
        "pending": len(lake_pending_session_ids(layout, corpus_root)) if name == "ready" else 0,
    }


def _emit_vector_probe(corpus_root: Path, fmt: OutputFormat) -> None:
    """``status --vector-probe``: time ``search``'s exact kNN over this corpus's store."""
    import duckdb

    from atif_cli.duck_errors import classify_duckdb_error
    from atif_cli.vector_probe import PROBE_K, probe_store
    from atif_embed.domain.errors import DomainError, LanceExtensionMissing

    store = _embed_settings(fmt).resolve_lance_uri(corpus_root)
    try:
        probe = probe_store(store, corpus=corpus_root.name)
    except LanceExtensionMissing as exc:
        err = ClassifiedError(
            kind="extension_missing",
            exit_code=EXIT_CODES["extension_missing"],
            message=f"the lance DuckDB extension is not installed, so the embeddings "
            f"store at {store} cannot be read",
            hint="run: atif-sql embed --install-extension (a one-time download)",
        )
        emit_error(err, fmt)
        raise SystemExit(err.exit_code) from exc
    except DomainError as exc:
        # A store the extension can't open is terminal, as it is for embed.
        kind = "terminal_state" if exc.terminal else "runtime_error"
        err = ClassifiedError(kind=kind, exit_code=EXIT_CODES[kind], message=str(exc))
        emit_error(err, fmt)
        raise SystemExit(err.exit_code) from exc
    except duckdb.Error as exc:
        err = classify_duckdb_error(exc)
        emit_error(err, fmt)
        raise SystemExit(err.exit_code) from exc
    if probe is None:
        err = ClassifiedError(
            kind="no_embeddings",
            exit_code=EXIT_CODES["no_embeddings"],
            message=f"no embeddings to scan at {store}",
            hint="Run: atif-sql embed --all --no-dry-run (or --limit N)",
        )
        emit_error(err, fmt)
        raise SystemExit(err.exit_code)
    if resolve_format(fmt) is OutputFormat.TABLE:
        print(
            f"vector probe: {probe.vector_rows:,} vectors, exact top-{PROBE_K} scan in "
            f"{probe.scan_s:.3f}s  ({probe.store})"
        )
    else:
        emit_json(probe.as_dict(), fmt)


def _dir_bytes(root: Path) -> int:
    """Total bytes of every file under ``root`` (0 if absent)."""
    if not root.is_dir():
        return 0
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


@app.command
def status(
    *,
    agent: str | None = None,
    source_root: Path | None = None,
    corpus_root: Path | None = None,
    quiesce_seconds: int | None = None,
    relocatable: bool | None = None,
    vector_probe: Annotated[bool, cyclopts.Parameter(name="--vector-probe")] = False,
    fmt: Annotated[OutputFormat, cyclopts.Parameter(name="--format")] = OutputFormat.AUTO,
) -> None:
    """Report corpus freshness: watermark age, counts, bytes, staleness.

    Read-only and fast: scans source mtimes and replays the same planning
    decision ``materialize`` would make (quiescence, watermark, and the
    recorded converter schema), without converting
    anything. The staleness summary is therefore exactly "what would a
    materialize pass do right now", and ``stale`` includes sessions a
    converter upgrade made stale (``generation_stale`` counts those alone).

    ``retained`` counts sessions the corpus keeps whose source transcript is
    gone (``meta.source_present`` false, or about to be marked so), and
    ``from_archive`` how many of them the next pass would re-convert from
    their raw source archive. ``empty`` counts transcripts recorded as having
    nothing to convert. ``--relocatable`` (default from
    ``ATIF_SQL_RELOCATABLE``) replays a relocatable pass, which retains and
    re-converts only this machine's sessions.

    ``--agent`` selects which corpus is reported, resolving the same way
    ``materialize`` resolves it, so the two commands always describe the same
    pair of roots. The JSON payload carries the resolved agent, which is what
    lets an unattended lane confirm it ticked the corpus it meant to.

    ``layout`` says how many sessions are still stored the old way (plain
    ``trajectory.json`` / ``edges.jsonl`` / ``session_events.jsonl``, or the
    per-session parquet files materialize no longer writes) and how many
    bytes that is; ``atif-sql corpus slim`` converts them. ``query path``
    says how ``query`` reads this corpus when it can't use the lake:
    ``columnar`` when every complete session still carries its parquet,
    ``json`` when none does (every session materialized or slimmed since the
    parquet was dropped), ``mixed`` in between. It applies the same
    per-session predicate the registry does.

    ``embeddings_store`` names the selected provider's store, even before it exists.
    ``vector_search`` reports ``ready`` when that store and the lance extension are
    present, ``no_store`` when the store needs an ``atif-sql embed`` run, or
    ``extension_missing`` when DuckDB's local extension listing lacks lance.
    In the last case ``query`` binds ``message_embeddings`` empty until
    ``atif-sql embed --install-extension`` installs the extension.

    ``--vector-probe`` prints a timing instead of the report. It runs the
    exact top-10 cosine scan ``search`` runs over the embeddings store, with
    the stored embedding of the smallest uuid as the query vector, so it
    calls no embedding model and reaches no network. Only the scan is timed,
    on the store's own bounded connection (1 GiB, 2 threads). Output:
    ``{corpus, store, vector_rows, scan_s}``. It reads every stored vector,
    so it costs what a ``search`` costs, and a plain ``status`` never runs
    it. The nightly compact lane logs it per corpus to tell when ``search``
    needs a vector index. Exit codes: 0, 2 no_embeddings (no store, or one
    with no rows), 78 extension_missing (the lance extension isn't
    installed; the probe never downloads it) or terminal_state (the store
    holds a Lance dataset the extension can't open), and a DuckDB error
    during the scan exits the way ``query``'s do (70 for a runtime error).
    """
    if vector_probe:
        settings = _corpus_settings(source_root, corpus_root, agent)
        _emit_vector_probe(settings.corpus_root, fmt)
        return

    import time

    from atif_cli.corpus import storage_layout
    from atif_converter.domain.schema_version import CONVERTER_SCHEMA_VERSION
    from atif_corpus.application.materialize import preview_pass, read_watermark
    from atif_corpus.domain.layout import CorpusLayout
    from atif_corpus.domain.source_layout import layout_for
    from atif_corpus.infrastructure.hostname import machine_hostname
    from atif_duck.domain.columnar import COLUMNAR_SCHEMA_VERSION
    from atif_duck.infrastructure.columnar import columnar_coverage

    settings = _corpus_settings(source_root, corpus_root, agent)
    layout = CorpusLayout(corpus_root=settings.corpus_root)
    quiesce = quiesce_seconds if quiesce_seconds is not None else settings.quiesce_seconds

    relocatable_pass = relocatable if relocatable is not None else settings.relocatable
    watermark = read_watermark(
        layout.watermark_path, host=machine_hostname() if relocatable_pass else None
    )
    # Planned as a default `materialize` would plan it.
    preview = preview_pass(
        source_root=settings.source_root,
        corpus_root=settings.corpus_root,
        converter_version=_version_of("atif-sql"),
        converter_schema=CONVERTER_SCHEMA_VERSION,
        quiesce_seconds=quiesce,
        source_layout=layout_for(settings.agent),
        relocatable=relocatable_pass,
    )
    plan = preview.plan
    source_sessions = (*plan.to_materialize, *plan.up_to_date, *plan.skipped_live)
    # Read after the scan, like the pass's own "now".
    now_ns = time.time_ns()
    watermark_age_seconds: float | None = None
    if layout.watermark_path.exists():
        watermark_age_seconds = round((now_ns - layout.watermark_path.stat().st_mtime_ns) / 1e9, 1)
    materialized_dirs = (
        sorted(p.name for p in layout.sessions_dir.iterdir() if p.is_dir())
        if layout.sessions_dir.is_dir()
        else []
    )

    corpus_bytes = _dir_bytes(settings.corpus_root)
    staleness = {
        "stale": len(plan.to_materialize),
        "up_to_date": len(plan.up_to_date),
        "live": len(plan.skipped_live),
        "generation_stale": len(preview.generation_stale_session_ids),
        "from_archive": len(preview.archive_session_ids),
    }
    coverage = columnar_coverage(settings.corpus_root)
    storage = storage_layout(settings.corpus_root)
    vector = _vector_surface(settings.corpus_root, fmt)
    lake_block = _lake_surface(settings.corpus_root)
    if resolve_format(fmt) is OutputFormat.TABLE:
        print(f"agent:        {settings.agent.value}")
        print(f"source root:  {settings.source_root}")
        print(f"corpus root:  {settings.corpus_root}")
        age = "never materialized" if watermark_age_seconds is None else f"{watermark_age_seconds}s"
        print(f"watermark:    {age} old  ({len(watermark)} entries)")
        print(
            f"sessions:     {len(source_sessions)} in source, {len(materialized_dirs)} materialized"
        )
        print(f"corpus bytes: {corpus_bytes:,}")
        print(
            f"staleness:    {staleness['stale']} stale "
            f"({staleness['generation_stale']} from a converter or schema change), "
            f"{staleness['up_to_date']} up-to-date, {staleness['live']} live"
        )
        print(
            f"retained:     {len(preview.retained_session_ids)} kept without a source "
            f"({staleness['from_archive']} to re-convert from archive), "
            f"{len(preview.empty_session_ids)} empty"
        )
        print(f"layout:       {storage.summary}")
        print(
            f"query path:   {coverage.query_path} without the lake  "
            f"({coverage.columnar_sessions} of {coverage.total_sessions} complete sessions "
            "still carry per-session parquet)"
        )
        print(f"vector search: {vector['vector_search']}  ({vector['note']})")
        print(f"lake:         {lake_block['state']}  ({lake_block['note']})")
    else:
        emit_json(
            {
                "agent": settings.agent.value,
                "source_root": str(settings.source_root),
                "corpus_root": str(settings.corpus_root),
                "watermark_age_seconds": watermark_age_seconds,
                "watermark_entries": len(watermark),
                "source_sessions": len(source_sessions),
                "materialized_sessions": len(materialized_dirs),
                "corpus_bytes": corpus_bytes,
                "staleness": staleness,
                "retained_sessions": len(preview.retained_session_ids),
                "empty_sessions": len(preview.empty_session_ids),
                "converter_schema": CONVERTER_SCHEMA_VERSION,
                "columnar_schema": COLUMNAR_SCHEMA_VERSION,
                "columnar_sessions": coverage.columnar_sessions,
                "json_sessions": coverage.json_sessions,
                "query_path": coverage.query_path,
                "layout": storage.as_dict(),
                "lance_extension_installed": vector["lance_extension_installed"],
                "embeddings_store": vector["embeddings_store"],
                "embeddings_store_present": vector["embeddings_store_present"],
                "vector_search": vector["vector_search"],
                "lake": lake_block,
            },
            fmt,
        )


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------


@app.command
def query(
    sql: str | None = None,
    /,
    *,
    examples_flag: Annotated[bool, cyclopts.Parameter(name="--examples")] = False,
    category: str | None = None,
    requires: str | None = None,
    agent: str | None = None,
    corpus_root: Path | None = None,
    all_corpora: Annotated[bool | None, cyclopts.Parameter(negative="--no-all-corpora")] = None,
    lake: Annotated[bool, cyclopts.Parameter(negative="--no-lake")] = True,
    fmt: Annotated[OutputFormat, cyclopts.Parameter(name="--format")] = OutputFormat.AUTO,
) -> None:
    """Run one SQL statement against the atif-duck catalog and emit results.

    Opens an in-memory DuckDB connection, registers the corpus views +
    macros via ``atif_duck.register``, executes, and emits: TTY -> plain
    table, pipe -> JSON array of row objects.

    ``--examples`` short-circuits to the ``examples`` listing of the query
    examples (same output, same ``--category`` / ``--requires`` filters; the
    ``materialize --filter`` scripts only under ``--category filter``)
    without opening DuckDB — the natural discovery path when an agent is
    already composing a query.

    Where the rows come from
    ------------------------
    When the DuckLake at ``ATIF_SQL_LAKE_ROOT`` exists, its schema is current
    and it holds the requested corpus, every view reads the lake, scoped to
    that corpus (``--agent`` / ``--corpus-root`` pick it, as before), and
    nothing is loaded before the statement runs. ``--all-corpora`` scopes the
    views to every corpus the lake holds instead; ``sessions.corpus`` tells
    them apart (the analytics views stay the selected corpus's, and
    ``message_embeddings`` spans every corpus's store unless
    ``ATIF_SQL_LANCE_URI`` pins one). Otherwise, or with ``--no-lake``, ``query`` reads the
    per-session artifacts as it always has, after a one-line warning saying
    why. ``--all-corpora`` has no per-session fallback and exits 78
    (``lake_unavailable``) without a usable lake.

    Without an explicit corpus, ``query`` reads the selected agent's index if
    the durable lake cannot serve that corpus and it has no materialized sessions.
    ``--all-corpora`` prefers the usable durable lake, then the published index.
    Run ``atif-sql index`` to build it. After 60 seconds a query tries to refresh
    it. A busy lock or failed refresh leaves the published snapshot available.

    Sandbox
    -------
    Before anything is registered the connection is sized to the host
    (:func:`_query_resources`: a memory cap derived from available RAM and a
    thread count derived from that cap, overridable with
    ``ATIF_SQL_QUERY_MEMORY_LIMIT`` and ``ATIF_SQL_QUERY_THREADS``), its spill
    directory is a private ``mkdtemp`` (mode 0700) outside the corpus that is
    removed when the process exits, and extension auto-install and auto-load
    are off. The lance extension is loaded only when it is already installed;
    when a store exists and it is not, the vector surface binds empty with a
    warning and ``atif-sql status`` says so. Registration therefore reaches
    neither the network nor the corpus for writing, and it fits an 8 GiB
    guest, where it used to exit 70 out of memory before the cap applied.

    The statement then runs against the hardened connection (see
    :func:`_harden_query_connection`). Reads reach the registered views and
    nothing else. ``read_text`` outside the corpus, ``ATTACH`` of unrelated
    databases and extension installs fail with exit 70 rather than reading
    credentials or reaching the network, and nothing under the corpus root
    is writable. Two layers keep caller SQL from writing the corpus:

    * DuckDB's file grants are read-write, and ``COPY ... TO <granted
      parquet> (USE_TMP_FILE false)`` used to overwrite one, so every
      statement kind that names a file is refused BEFORE execution, for any
      uid, by DuckDB's own parser: COPY, EXPORT, ATTACH, DETACH, INSTALL,
      LOAD, and PREPARE/EXECUTE (which could defer one). So are PRAGMA and
      MULTI, which DuckDB 2.0 no longer expands while parsing (a PRAGMA can be
      ``COPY FROM DATABASE`` or ``IMPORT DATABASE``, and a MULTI can wrap a
      COPY): run ``pragma_table_info(...)``, ``DESCRIBE`` or ``SHOW`` instead,
      and give a PIVOT an explicit ``IN`` list. Exit 70, kind
      ``sandbox_refused``.
    * A 0444 file mode does not bind root, so ``query`` refuses to run as
      uid 0 (exit 77) unless ``ATIF_SQL_ALLOW_ROOT=1`` is set, which logs a
      warning.

    The embedding-store guard binds here exactly as it does for ``search``,
    so a store written by a different provider refuses to bind (exit 65)
    instead of scoring garbage.

    One residual hole remains, over recomputable derived data rather than
    the transcript artifacts: ``DELETE``/``INSERT`` against
    ``lance_store.main.embeddings`` reach the ATTACHed store, which the
    filesystem allowlist does not cover. Re-run
    ``atif-sql embed --all --no-dry-run`` to rebuild.

    What caller SQL can still see, and why that is accepted:
    ``duckdb_settings()`` and ``current_setting(...)`` return the sandbox's
    own configuration, including the corpus root, the spill directory, the
    memory cap and every granted parquet path, which names every session id.
    DuckDB cannot hide a setting from SQL, and the grants have to be per-file
    for the lazy reads to work at all, so the inventory is a property of the
    design. The caller is the local user, who can list the corpus directory
    and ``SELECT session_id FROM sessions`` anyway; ``query`` is not a
    privilege boundary (SECURITY.md) and must not be exposed to a caller who
    may not know the session ids.

    ``lock_configuration`` freezes the connection's settings, so ``SET`` is
    refused for everything except ``TimeZone``, which stays open for
    timestamp rendering. ``SET threads`` and ``SET errors_as_json`` fail with
    exit 70 — deliberately: an unfreezable option is one injected SQL can
    turn back off.

    Exit codes
    ----------
    * 64  parse_error   malformed SQL (or no SQL and no --examples)
    * 64  invalid_input a malformed ``ATIF_SQL_QUERY_MEMORY_LIMIT`` or
      ``ATIF_SQL_QUERY_THREADS``
    * 65  catalog_error unknown view/macro/column (try ``atif-sql schema``)
    * 65  embedding_mismatch the Lance store was written by another provider
    * 70  sandbox_refused a statement kind the sandbox never runs (COPY,
      EXPORT, ATTACH, INSTALL, LOAD, PREPARE, PRAGMA, ...)
    * 70  runtime_error everything else (an unmaterialized corpus, or SQL
      the sandbox refused)
    * 77  root_refused  running as uid 0 without ``ATIF_SQL_ALLOW_ROOT=1``

    Examples
    --------
    ::

        atif-sql query 'SELECT count(*) FROM sessions'
        atif-sql query 'SELECT * FROM tool_rank(14)' --format json
        atif-sql query --examples --requires core
        atif-sql query --agent codex 'SELECT agent, count(*) FROM sessions GROUP BY 1'

    ``--agent codex`` selects the Codex corpus root the way ``materialize``
    selects it, so the corpus a Codex materialize wrote is queryable without
    spelling its path. ``--corpus-root`` still wins.
    """
    if examples_flag:
        _list_examples(category, requires, fmt, filters=False)
        return
    if sql is None:
        emit_error(
            ClassifiedError(
                kind="parse_error",
                exit_code=EXIT_CODES["parse_error"],
                message="no SQL given",
                hint="pass a statement (atif-sql query 'SELECT ...') or list "
                "tested templates with: atif-sql examples",
            ),
            fmt,
        )
        raise SystemExit(EXIT_CODES["parse_error"])

    _refuse_root("query", fmt)
    resources = _checked_query_resources(fmt)

    import duckdb

    from atif_cli.duck_errors import REGISTRATION_ERRORS, classify_registration_error
    from atif_duck.infrastructure.registry import analytics_roots, register

    settings = _corpus_settings(None, corpus_root, agent)
    embed_settings = _embed_settings(fmt)
    expected_model, expected_dim = embed_settings.expected_embedding_identity()
    if all_corpora is None:
        all_corpora = settings.all_corpora and agent is None and corpus_root is None and lake
    if all_corpora and not lake:
        err = ClassifiedError(
            kind="invalid_input",
            exit_code=EXIT_CODES["invalid_input"],
            message="--all-corpora reads the lake, and --no-lake turns it off",
            hint="drop one of the two flags",
        )
        emit_error(err, fmt)
        raise SystemExit(err.exit_code)

    with _private_spill_dir() as spill_dir:
        con = duckdb.connect()
        lake_reader = None
        warnings = None
        try:
            try:
                _configure_query_resources(con, resources, spill_dir)
                root, lake_reader, warnings = _query_source(
                    con,
                    settings,
                    corpus_root,
                    lake=lake,
                    all_corpora=all_corpora,
                    fmt=fmt,
                    command="query",
                )
                sources = register(
                    con,
                    root,
                    expected_model=expected_model,
                    expected_dim=expected_dim,
                    lake=lake_reader,
                    lance_uris=_embedding_stores(root, lake_reader, embed_settings),
                )
                _harden_query_connection(
                    con,
                    corpus_root=root,
                    spill_dir=spill_dir,
                    columnar_paths=sources.lazy_read_paths,
                    analytics_roots=analytics_roots(root, lake_reader),
                )
                refused = _refused_statement_kinds(con, sql)
                if refused:
                    err = ClassifiedError(
                        kind="sandbox_refused",
                        exit_code=EXIT_CODES["sandbox_refused"],
                        message=f"the query sandbox does not run {', '.join(refused)} statements",
                        hint="query runs SELECT and in-memory DDL/DML only; COPY, EXPORT, "
                        "ATTACH, DETACH, INSTALL, LOAD, PREPARE and EXECUTE are refused "
                        "because they reach files or defer a statement past this check, and "
                        "PRAGMA and MULTI because the parser no longer says what they hold "
                        "(use pragma_table_info(...), DESCRIBE or SHOW for a PRAGMA, and an "
                        "explicit IN list for a PIVOT)",
                    )
                    emit_error(err, fmt)
                    raise SystemExit(err.exit_code)
                cursor = con.execute(sql)
            except REGISTRATION_ERRORS as exc:
                err = _per_session_memory_hint(classify_registration_error(exc), exc, lake_reader)
                emit_error(err, fmt)
                raise SystemExit(err.exit_code) from exc
            try:
                emit_cursor(cursor, fmt)
            except REGISTRATION_ERRORS as exc:
                err = _per_session_memory_hint(classify_registration_error(exc), exc, lake_reader)
                emit_error(err, fmt)
                raise SystemExit(err.exit_code) from exc
        finally:
            con.close()
            if warnings is not None:
                warnings.report()


#: The hint a query that ran out of memory on the per-session path carries.
PER_SESSION_MEMORY_HINT = (
    "this query read the per-session files because no usable lake holds the corpus, "
    "and that path holds every document it reads in memory; the lake answers it in "
    "bounded memory: run `atif-sql lake rebuild` (or `atif-sql materialize`), or raise "
    f"{QUERY_MEMORY_LIMIT_ENV}"
)


def _per_session_memory_hint(
    err: ClassifiedError, exc: Exception, lake_reader: object | None
) -> ClassifiedError:
    """Point an out-of-memory error on the per-session path at the lake.

    The per-session reader loads each trajectory whole through DuckDB's JSON
    reader, so a full scan of a large corpus can exceed the query cap where
    the lake, reading typed parquet, doesn't.
    """
    import dataclasses

    import duckdb

    if lake_reader is not None or not isinstance(exc, duckdb.OutOfMemoryException):
        return err
    return dataclasses.replace(err, hint=PER_SESSION_MEMORY_HINT)


def _embedding_stores(
    root: Path, lake_reader: LakeReader | None, settings: EmbedSettings
) -> list[Path]:
    """Resolve vector stores for the same partitions as the attached steps."""
    from atif_duck.infrastructure.registry import analytics_roots

    if settings.lance_uri is not None:
        return [settings.lance_uri]
    return [settings.resolve_lance_uri(path) for path in analytics_roots(root, lake_reader)]


def _query_source(
    con: Any,
    settings: CorpusSettings,
    corpus_root: Path | None,
    *,
    lake: bool,
    all_corpora: bool,
    fmt: OutputFormat,
    command: str,
) -> tuple[Path, LakeReader | None, DereferenceWarnings | None]:
    """Select the durable corpus or attach the selected agent's published live index."""
    from loguru import logger

    from atif_duck.infrastructure.lake import (
        LakeLayout,
        LakeReader,
        attach_lake_for_query,
        pending_session_ids,
    )
    from atif_duck.infrastructure.lake_settings import LakeSettings

    root = settings.corpus_root
    if not lake:
        return root, None, None
    durable = LakeLayout(LakeSettings().lake_root)
    attached = attach_lake_for_query(con, durable, corpus_root=root, all_corpora=all_corpora)
    if isinstance(attached, LakeReader):
        if attached.corpus is not None and (pending := pending_session_ids(con, root)):
            logger.warning(
                "{}: {} session(s) of this corpus are pending a lake write; "
                "their lake rows are missing or older than their artifacts until the next "
                "materialize pass syncs the lake",
                command,
                len(pending),
            )
        return root, attached, None

    if corpus_root is None and "ATIF_SQL_CORPUS_ROOT" not in os.environ:
        has_sessions = any(path.is_dir() for path in (root / "sessions").glob("*"))
        if all_corpora or not has_sessions:
            from atif_cli.index import index_root

            cache = index_root()
            if LakeLayout(cache / "lake").exists():
                return _query_index_source(con, settings, cache, all_corpora=all_corpora, fmt=fmt)
            if not all_corpora and not has_sessions and not durable.root.is_dir():
                err = ClassifiedError(
                    kind="runtime_error",
                    exit_code=EXIT_CODES["runtime_error"],
                    message=f"no materialized corpus at {root} or published index at {cache}",
                    hint="run `atif-sql index` or `atif-sql materialize`",
                )
                emit_error(err, fmt)
                raise SystemExit(err.exit_code)
    if all_corpora:
        err = ClassifiedError(
            kind="lake_unavailable",
            exit_code=EXIT_CODES["lake_unavailable"],
            message=f"--all-corpora needs the lake: {attached.reason}",
            hint="run `atif-sql index` or `atif-sql lake rebuild`",
        )
        emit_error(err, fmt)
        raise SystemExit(err.exit_code)
    logger.warning("{}: {}; reading the per-session artifacts instead", command, attached.reason)
    return root, None, None


def _query_index_source(
    con: Any, settings: CorpusSettings, cache: Path, *, all_corpora: bool, fmt: OutputFormat
) -> tuple[Path, LakeReader, DereferenceWarnings]:
    """Refresh and attach a published index. Refresh failures leave it available for reads."""
    from loguru import logger

    from atif_cli.index import refresh_index_if_stale
    from atif_converter.application.source_refs import decode_source_span
    from atif_duck.infrastructure.dereference import register_dereference
    from atif_duck.infrastructure.lake import LakeLayout, LakeUnavailable, attach_lake_for_query

    try:
        refresh_index_if_stale(cache)
    except Exception as exc:  # noqa: BLE001 - refresh is best-effort for a published index
        logger.warning("index: refresh skipped: {}; reading the published snapshot", exc)
    root = settings.corpus_root
    attached = attach_lake_for_query(
        con,
        LakeLayout(cache / "lake"),
        corpus_root=root,
        all_corpora=all_corpora,
        index=True,
        index_agent=settings.agent.value,
    )
    if isinstance(attached, LakeUnavailable):
        err = ClassifiedError(
            kind="lake_unavailable",
            exit_code=EXIT_CODES["lake_unavailable"],
            message=attached.reason,
            hint="run `atif-sql index` for the selected agent",
        )
        emit_error(err, fmt)
        raise SystemExit(err.exit_code)
    warnings = register_dereference(con, attached.index_source_roots, decode_source_span)
    if attached.corpus is not None:
        root = attached.corpus_roots[attached.corpora.index(attached.corpus)]
    return root, attached, warnings


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------


@app.command
def analyze(
    *,
    since_days: int | None = 30,
    limit: int | None = None,
    max_sessions: Annotated[int | None, cyclopts.Parameter(name="--max-sessions")] = None,
    max_cost_usd: Annotated[float | None, cyclopts.Parameter(name="--max-cost-usd")] = None,
    no_dry_run: Annotated[bool, cyclopts.Parameter(name="--no-dry-run")] = False,
    llm_only: bool = False,
    skip_classify: bool = False,
    skip_conflicts: bool = False,
    skip_friction: bool = False,
    skip_perceived: bool = False,
    narrate: Annotated[bool, cyclopts.Parameter(name="--narrate", negative="")] = False,
    review: Annotated[bool, cyclopts.Parameter(name="--review", negative="")] = False,
    corpus_root: Path | None = None,
    lake: Annotated[bool, cyclopts.Parameter(negative="--no-lake")] = True,
    fmt: Annotated[OutputFormat, cyclopts.Parameter(name="--format")] = OutputFormat.AUTO,
) -> None:
    """Run the LLM analytics pipelines: classify, conflicts, friction, perceived, and narrate and review on request.

    Defaults to a DRY RUN (plan dicts + cost estimates, zero LLM spend);
    pass ``--no-dry-run`` to execute them. ``--skip-<stage>`` subtracts
    individual stages, and ``--narrate`` and ``--review`` add the narrate
    and review stages, which are off by default. The deterministic surfaces (``user_steps``,
    ``human_turns``, ``session_outcomes``) are views, so they need no run.

    Session data comes from the lake when it holds the corpus (a session
    whose lake rows are not its current artifacts is read from its files),
    and from the per-session files otherwise, after one warning. The
    summary's ``session_source`` says which. Outputs still land under the
    corpus's ``analytics/`` directory either way.

    Parameters
    ----------
    since_days
        Restrict the stages to sessions whose last step is within N days
        (default 30).
    limit
        Cap the number of sessions (newest-first) per stage.
    max_sessions
        Hard per-run session ceiling per LLM pipeline (newest-first wins);
        overrides ``ATIF_SQL_LLM_MAX_SESSIONS_PER_RUN`` (default 50).
    max_cost_usd
        Hard per-run dollar ceiling across all LLM pipelines, checked against
        running actual usage; overrides ``ATIF_SQL_LLM_MAX_COST_USD_PER_RUN``
        (default 25.0). When crossed, remaining LLM work aborts cleanly and
        the summary flags ``budget_exhausted``.
    no_dry_run
        Execute the LLM stages for real (costs money).
    llm_only
        Accepted and ignored: since the structural stages were cut
        (2026-09-27) every stage is an LLM stage. Kept so existing crontab
        lines and scripts keep parsing.
    skip_classify, skip_conflicts, skip_friction, skip_perceived
        Opt out of one stage.
    narrate
        Also run the narrate stage: a plain-language account of each window
        of every session (``session_narration``) and a story per session
        (``session_stories``). It reads every session, one-shot jobs and
        audits included, and makes one model call per window, so it's opt-in.
    review
        Also run the review stage, after narrate: read each session's
        narrations, open the steps of the windows worth a closer look, and
        store where the agent fell short as expected-versus-actual findings
        (``session_findings``) whose quotes are checked against the steps
        they cite, plus one record per reviewed session
        (``session_reviews``). It reads every session kind but turn audits
        and needs the session narrated, so pass it with ``--narrate`` or
        after a narrate run. Opt-in.
    corpus_root
        Override the materialized corpus root.
    lake
        Read session data from the lake (default). ``--no-lake`` reads the
        per-session files.
    fmt
        Summary format; ``auto`` = JSON on a pipe.
    """
    _refuse_root("analyze", fmt)
    del llm_only  # a no-op flag; see the docstring

    from atif_analytics.application.analyze import run_analyze
    from atif_analytics.infrastructure.settings import AnalyticsSettings

    settings = AnalyticsSettings()
    if corpus_root is None and "corpus_root" not in settings.model_fields_set:
        # Reuse the corpus-root resolution the other commands share so
        # ATIF_SQL_SOURCE_ROOT/-CORPUS_ROOT behave identically here.
        settings = settings.model_copy(
            update={"corpus_root": _corpus_settings(None, None).corpus_root}
        )
    elif corpus_root is not None:
        settings = settings.model_copy(update={"corpus_root": corpus_root})
    # Budget ceilings: explicit flags beat env/defaults so the crontab line
    # carries the spend cap visibly (CONTRACT-V2 §Cost guards).
    if max_sessions is not None:
        settings = settings.model_copy(update={"llm_max_sessions_per_run": max_sessions})
    if max_cost_usd is not None:
        settings = settings.model_copy(update={"llm_max_cost_usd_per_run": max_cost_usd})

    source = _analyze_lake_source(settings.corpus_root) if lake else None
    try:
        summary = run_analyze(
            settings,
            since_days=since_days,
            limit=limit,
            dry_run=not no_dry_run,
            skip_classify=skip_classify,
            skip_conflicts=skip_conflicts,
            skip_friction=skip_friction,
            skip_perceived=skip_perceived,
            narrate=narrate,
            review=review,
            source=source,
        )
    finally:
        if source is not None:
            source.close()
    if source is not None:
        summary["sessions_read_from_files"] = len(source.from_files)
        summary["lake_read_failed"] = source.failed
    emit_json(summary, fmt)


def _analyze_lake_source(corpus_root: Path) -> Any:
    """The lake's session source for ``corpus_root``, or ``None`` (after a warning) to read the files."""
    from loguru import logger

    from atif_cli.lake_sessions import LakeSessionSource
    from atif_duck.infrastructure.lake import LakeLayout
    from atif_duck.infrastructure.lake_settings import LakeSettings

    opened = LakeSessionSource.open(
        LakeLayout(LakeSettings().lake_root),
        corpus_root,
        memory_limit_bytes=query_memory_limit_bytes(),
    )
    if not isinstance(opened, LakeSessionSource):
        logger.warning("analyze: {}; reading the per-session artifacts instead", opened.reason)
        return None
    return opened


# ---------------------------------------------------------------------------
# embed
# ---------------------------------------------------------------------------


def _install_lance_extension(fmt: OutputFormat, *, quiet: bool = False) -> None:
    """``INSTALL lance; LOAD lance`` on a throwaway connection.

    The one network reach outside Bedrock, so it lives behind ``embed``.
    With ``quiet`` (a real embed run) a failure is a warning rather than an
    exit: the backfill itself still runs, and ``status`` will keep saying
    the extension is missing until a later attempt succeeds. Without
    ``quiet`` (``--install-extension``) the result is emitted as JSON and a
    failure exits 70.
    """
    import duckdb

    from atif_cli.duck_errors import classify_duckdb_error
    from atif_duck.infrastructure.registry import install_lance_extension

    con = duckdb.connect()
    try:
        try:
            install_path = install_lance_extension(con)
        except duckdb.Error as exc:
            if quiet:
                from loguru import logger

                logger.warning(
                    "Could not install the lance DuckDB extension ({}); the embeddings store "
                    "can't be written or searched until `atif-sql embed --install-extension` "
                    "succeeds",
                    str(exc).splitlines()[0],
                )
                return
            err = classify_duckdb_error(exc)
            emit_error(err, fmt)
            raise SystemExit(err.exit_code) from exc
    finally:
        con.close()
    if not quiet:
        emit_json({"extension": "lance", "installed": True, "install_path": install_path}, fmt)


@app.command
def embed(
    *,
    limit: int | None = None,
    all_steps: Annotated[bool, cyclopts.Parameter(name="--all")] = False,
    dry_run: bool | None = None,
    install_extension: Annotated[bool, cyclopts.Parameter(name="--install-extension")] = False,
    prune_orphans: Annotated[bool, cyclopts.Parameter(name="--prune-orphans")] = False,
    lake: Annotated[bool, cyclopts.Parameter(negative="--no-lake")] = True,
    corpus_root: Path | None = None,
    agent: str | None = None,
    all_agents: bool = False,
    fmt: Annotated[OutputFormat, cyclopts.Parameter(name="--format")] = OutputFormat.AUTO,
) -> None:
    """Embed unembedded corpus steps and append them to the Lance store.

    Provider
    --------
    ``ATIF_SQL_EMBED_PROVIDER`` picks the embedder. ``cohere`` (the default)
    calls Cohere Embed v4 on Bedrock and writes ``<corpus_root>/embeddings_lance``.
    ``gemma`` runs EmbeddingGemma 2 on this machine, text-only, and writes
    ``<corpus_root>/embeddings_lance_gemma``; it needs the ``local`` extra and
    downloads about 1.5 GB into the Hugging Face cache on first use. Each
    store is stamped with its model and width, so ``search`` reads the store
    of the provider selected when it runs.

    Discovery
    ---------
    When the DuckLake at ``ATIF_SQL_LAKE_ROOT`` holds this corpus (current
    schema, same directory), the steps to embed are read from its ``steps``
    table rather than from every session's ``trajectory.json``, and only the
    rows changed since the last complete run: the lake snapshot that run
    reached is kept in ``lake_watermark.json`` inside the store directory.
    A run cut short by ``--limit``, or one where any row failed to embed,
    leaves the watermark where it was. Without a usable lake, or with
    ``--no-lake``, discovery reads the per-session artifacts as before. The
    dry-run plan's ``discovery`` says which path ran (``corpus``,
    ``lake-full``, ``lake-incremental``, ``lake-unchanged``).

    Orphans
    -------
    ``--prune-orphans`` counts the stored rows whose uuid is no step's
    primary uuid in the lake (sessions deleted before the corpus kept them,
    re-keyed steps). It's a dry run unless ``--no-dry-run`` is given too,
    and it never calls Bedrock. It needs the lake (exit 78 without one), and
    it refuses to delete while any session of the corpus is still pending a
    lake write (exit 78), since those sessions' rows would look orphaned.
    Output: ``{pipeline, lake_snapshot, stored, lake_keys, orphans, deleted,
    dry_run}``.

    Extension
    ---------
    The store is written and read only through DuckDB's lance extension.
    ``query`` and ``search`` never install it themselves (installing is a
    242 MB download from the extension repository, and ``query`` runs
    unattended). It is installed here, where the network is already a
    deliberate act: every REAL run installs it first, and
    ``--install-extension`` installs it and exits without touching Bedrock
    or the store (``{"extension": "lance", "installed": true,
    "install_path": ...}``). A dry run never installs it, so a dry run over
    an existing store without the extension exits 78 and names
    ``--install-extension``. ``atif-sql status`` reports whether it is
    present.

    Cost
    ----
    With Cohere, calls Bedrock (``global.cohere.embed-v4:0``) on every
    unembedded step (main + sidechain text >= 32 chars, keyed by the step's
    primary source uuid); with Gemma, the same steps embed on this machine
    for no charge. A REAL run requires an explicit scope: either ``--limit N``
    or ``--all`` — a bare ``atif-sql embed`` exits 64 with a hint, so an
    accidental full backfill (potentially every step ever recorded) can't
    happen from a mistyped command. ``--dry-run`` needs no scope: it spends
    nothing and previews the full plan.

    Flags
    -----
    --agent         Select the agent whose corpus or pointer index to embed.
    --all-agents    Process every available corpus, reporting one result per corpus.
    --limit N       Cap the number of steps embedded per selected corpus.
    --all           Explicitly embed EVERY unembedded step (full backfill).
    --dry-run       Preview only; emit plan JSON, no embedding calls.
    --install-extension  Install the lance DuckDB extension and exit (no Bedrock).
    --prune-orphans Count (and with --no-dry-run, delete) rows no lake step names.
    --no-lake       Discover from the per-session artifacts even when a lake exists.
    --corpus-root   Override the materialized corpus root.

    Output
    ------
    Dry run: the plan JSON ``{pipeline, discovery, candidates, batches,
    batch_size, concurrency, provider, model, dim, store, limit, dry_run}``.
    Real run:
    ``{"pipeline": "embed", "rows_processed": N, "dry_run": false}``.

    Exit codes: 0 success, 64 missing --limit/--all or an embedding setting
    the provider cannot take, 70 runtime (Bedrock / local model / DuckDB /
    Lance failure — transient, safe to retry), 78 terminal state (the store
    or its config requires operator action, such as the gemma provider without
    the ``local`` extra; retrying without intervention cannot succeed, so
    unattended lanes suppress retries on 78).
    """
    from atif_cli.embed_lake import embed_targets
    from atif_embed.domain.errors import DomainError

    if all_agents and (agent is not None or corpus_root is not None):
        _search_error(
            fmt, "invalid_input", "--all-agents is incompatible with --agent and --corpus-root"
        )
    if install_extension:
        _install_lance_extension(fmt)
        return
    if not prune_orphans and not dry_run and limit is None and not all_steps:
        emit_error(
            ClassifiedError(
                kind="invalid_input",
                exit_code=EXIT_CODES["invalid_input"],
                message="a real embed run needs an explicit scope",
                hint="pass --limit N (bounded) or --all (full backfill), or preview with --dry-run",
            ),
            fmt,
        )
        raise SystemExit(EXIT_CODES["invalid_input"])

    settings = _corpus_settings(None, corpus_root, agent)
    embed_settings = _embed_settings(fmt)
    try:
        targets = embed_targets(
            settings,
            explicit=corpus_root is not None or "ATIF_SQL_CORPUS_ROOT" in os.environ,
            lake=lake,
            all_agents=all_agents,
        )
        if len(targets) > 1 and embed_settings.lance_uri is not None and prune_orphans:
            _search_error(
                fmt, "invalid_input", "pruning multiple corpora requires per-corpus Lance stores"
            )
        if not dry_run and not prune_orphans and targets:
            _install_lance_extension(fmt, quiet=True)
        results = []
        for target in targets:
            result = (
                _prune_orphans(target, embed_settings, dry_run=dry_run is not False, fmt=fmt)
                if prune_orphans
                else target.backfill(embed_settings, limit=limit, dry_run=bool(dry_run))
            )
            results.append(
                {"corpus": target.corpus_root.name, **result}
                if all_agents or len(targets) > 1
                else result
            )
    except DomainError as exc:
        kind = "terminal_state" if exc.terminal else "runtime_error"
        _search_error(fmt, kind, str(exc))
    emit_json({"corpora": results} if all_agents or len(results) > 1 else results[0], fmt)


def _prune_orphans(
    target: EmbedTarget, settings: EmbedSettings, *, dry_run: bool, fmt: OutputFormat
) -> dict[str, Any]:
    """Count stored rows missing from this corpus's lake and optionally delete them."""
    from atif_duck.infrastructure.lake import lake_pending_session_ids
    from atif_embed.application.prune import prune_orphans
    from atif_embed.infrastructure.lance_store import LanceVectorStore

    if target.lake is None:
        _search_error(fmt, "lake_unavailable", "--prune-orphans requires --lake")
    pending = (
        ()
        if target.lake.index_agent is not None
        else lake_pending_session_ids(target.lake.layout, target.corpus_root)
    )
    if pending and not dry_run:
        emit_error(
            ClassifiedError(
                kind="lake_unavailable",
                exit_code=EXIT_CODES["lake_unavailable"],
                message=f"{len(pending)} session(s) of this corpus are pending a lake write, "
                "so their stored rows would look orphaned",
                hint="let the next materialize pass land them, then prune again",
            ),
            fmt,
        )
        raise SystemExit(EXIT_CODES["lake_unavailable"])
    report = prune_orphans(
        target.corpus_root,
        lake=target.lake,
        store=LanceVectorStore(
            target.store_uri(settings), dim=settings.embedding_dim, install_extension=not dry_run
        ),
        dry_run=dry_run,
    )
    if report is None:
        emit_error(
            ClassifiedError(
                kind="lake_unavailable",
                exit_code=EXIT_CODES["lake_unavailable"],
                message="--prune-orphans checks the store against the lake, and there is no "
                "usable lake for this corpus",
                hint="run `atif-sql lake rebuild`",
            ),
            fmt,
        )
        raise SystemExit(EXIT_CODES["lake_unavailable"])
    report["pending_sessions"] = len(pending)
    return report


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


_MAX_SEARCH_K = 10_000
_DOMINANT_BM25 = 3.0
_SEARCH_COLUMNS = ["session_id", "trajectory_id", "step_id", "snippet", "sim"]


def _search_error(fmt: OutputFormat, kind: str, message: str, hint: str | None = None) -> Never:
    err = ClassifiedError(kind=kind, exit_code=EXIT_CODES[kind], message=message, hint=hint)
    emit_error(err, fmt)
    raise SystemExit(err.exit_code)


@app.command
def search(
    query_text: str,
    /,
    *,
    k: Annotated[int, cyclopts.Parameter(name=["-k", "--k"])] = 10,
    session_id: str | None = None,
    corpus_root: Path | None = None,
    agent: str | None = None,
    mode: str = "hybrid",
    all_corpora: Annotated[bool | None, cyclopts.Parameter(negative="--no-all-corpora")] = None,
    lake: Annotated[bool, cyclopts.Parameter(negative="--no-lake")] = True,
    fmt: Annotated[OutputFormat, cyclopts.Parameter(name="--format")] = OutputFormat.AUTO,
) -> None:
    """Find matching steps by keyword (lex), cosine similarity (vec), or both (hybrid).

    Hybrid searches the corpus's lexical index first and uses the selected embedding
    provider when a store exists and lexical results have no dominant match.
    Lex uses only the lexical index. Vec needs embeddings. Select a corpus with
    --agent or --corpus-root, or use --all-corpora to include every lake corpus.
    --no-lake reads the selected corpus's per-session artifacts.
    """
    _refuse_root("search", fmt)
    if mode not in {"hybrid", "lex", "vec"}:
        _search_error(
            fmt,
            "invalid_input",
            f"unknown search mode {mode!r}",
            "expected one of: hybrid, lex, vec",
        )
    settings = _corpus_settings(None, corpus_root, agent)
    if all_corpora is None:
        all_corpora = settings.all_corpora and agent is None and corpus_root is None and lake
    if all_corpora and not lake:
        _search_error(
            fmt,
            "invalid_input",
            "--all-corpora reads the lake, and --no-lake turns it off",
            "drop one of the two flags",
        )
    if k > _MAX_SEARCH_K:
        _search_error(fmt, "invalid_input", f"--k must be at most {_MAX_SEARCH_K}")
    resources = _checked_query_resources(fmt)
    if k <= 0:
        emit_rows(
            [
                *_SEARCH_COLUMNS,
                *(["corpus"] if all_corpora else []),
                *(["score"] if mode != "vec" else []),
            ],
            [],
            fmt,
        )
        return

    import duckdb

    from atif_cli.duck_errors import REGISTRATION_ERRORS, classify_registration_error
    from atif_duck.infrastructure.fts import fts_needs_sync
    from atif_duck.infrastructure.registry import (
        analytics_roots,
        lance_extension_installed,
        register,
    )

    embed_settings = None if mode == "lex" else _embed_settings(fmt)
    with _private_spill_dir() as spill_dir:
        con = duckdb.connect()
        warnings = None
        try:
            _configure_query_resources(con, resources, spill_dir)
            root, lake_reader, warnings = _query_source(
                con,
                settings,
                corpus_root,
                lake=lake,
                all_corpora=all_corpora,
                fmt=fmt,
                command="search",
            )
            installed = lance_extension_installed(con)
            pointer = con if lake_reader and lake_reader.index_source_roots else None
            lex_ready = (
                mode != "vec"
                and installed
                and any(
                    not fts_needs_sync(path, pointer) for path in analytics_roots(root, lake_reader)
                )
            )
            if embed_settings is None:
                if not installed:
                    _search_error(
                        fmt,
                        "extension_missing",
                        "the lexical index needs the lance DuckDB extension",
                        "run: atif-sql embed --install-extension",
                    )
                if not lex_ready:
                    _search_error(
                        fmt,
                        "terminal_state",
                        "no selected corpus has a ready lexical index",
                        "run `atif-sql index` or `atif-sql materialize`",
                    )
                register(con, root, lake=lake_reader, skip_vss=True)
                has_vectors = False
            else:
                has_vectors = _register_search_vectors(
                    con,
                    root,
                    lake_reader,
                    embed_settings,
                    installed=installed,
                    fmt=fmt,
                )
                if not has_vectors and not lex_ready:
                    _search_error(
                        fmt,
                        "no_embeddings",
                        "No embeddings yet.",
                        "Run: atif-sql embed --all --no-dry-run (or --limit N)",
                    )

            def scopes(*, vectors: bool) -> Generator[tuple[str, Any]]:
                if (
                    lake_reader is None
                    or lake_reader.corpus is not None
                    or len(lake_reader.corpora) <= 1
                ):
                    name = lake_reader.corpora[0] if lake_reader and lake_reader.corpora else ""
                    yield ((lake_reader.corpus or name) if lake_reader else ""), con
                    return
                # Neither SQL search surface exposes corpus on a hit. Bind one corpus at
                # a time so copied sessions and UUIDs join only to their own steps.
                from atif_duck.infrastructure.lake import (
                    LakeLayout,
                    LakeUnavailable,
                    attach_lake_for_query,
                )

                for path in lake_reader.corpus_roots:
                    with duckdb.connect() as scoped:
                        _configure_query_resources(scoped, resources, spill_dir)
                        reader = attach_lake_for_query(
                            scoped,
                            LakeLayout(lake_reader.root),
                            corpus_root=path,
                            all_corpora=False,
                            index=bool(lake_reader.index_source_roots),
                        )
                        if isinstance(reader, LakeUnavailable):
                            _search_error(
                                fmt,
                                "lake_unavailable",
                                reader.reason,
                                "run `atif-sql index` or `atif-sql lake rebuild`",
                            )
                        if reader.index_source_roots:
                            from atif_converter.application.source_refs import decode_source_span
                            from atif_duck.infrastructure.dereference import register_dereference

                            register_dereference(
                                scoped, reader.index_source_roots, decode_source_span
                            )
                        if vectors and embed_settings is not None:
                            if not _register_search_vectors(
                                scoped,
                                path,
                                reader,
                                embed_settings,
                                installed=installed,
                                fmt=fmt,
                            ):
                                continue
                        else:
                            register(scoped, path, lake=reader, skip_vss=True)
                        yield path.name, scoped

            _rank_search(
                query_text,
                k,
                session_id,
                scopes=lambda vectors: scopes(vectors=vectors),
                all_corpora=all_corpora,
                mode=mode,
                lex_ready=lex_ready,
                settings=embed_settings if has_vectors else None,
                fmt=fmt,
            )
        except REGISTRATION_ERRORS as exc:
            err = classify_registration_error(exc)
            emit_error(err, fmt)
            raise SystemExit(err.exit_code) from exc
        finally:
            con.close()
            if warnings is not None:
                warnings.report()


def _register_search_vectors(
    con: Any,
    root: Path,
    lake_reader: LakeReader | None,
    settings: EmbedSettings,
    *,
    installed: bool,
    fmt: OutputFormat,
) -> bool:
    from atif_duck.infrastructure.registry import lance_store_unreadable, register

    stores = _embedding_stores(root, lake_reader, settings)
    expected_model, expected_dim = settings.expected_embedding_identity()
    register(
        con,
        root,
        expected_model=expected_model,
        expected_dim=expected_dim,
        lake=lake_reader,
        lance_uris=stores,
    )
    if not installed and (existing := next((uri for uri in stores if uri.is_dir()), None)):
        _search_error(
            fmt,
            "extension_missing",
            f"the lance DuckDB extension is not installed, so the embeddings store at {existing} cannot be read",
            "run: atif-sql embed --install-extension (a one-time download)",
        )
    for uri in stores:
        if lance_store_unreadable(con, uri):
            _search_error(
                fmt,
                "terminal_state",
                f"the embeddings store at {uri} holds a Lance dataset the extension can't open",
                "restore the store from a backup, or move it aside and re-embed with `atif-sql embed --all --no-dry-run`",
            )
    return bool(con.execute("SELECT count(*) FROM message_embeddings").fetchone()[0])


class _SearchHit(NamedTuple):
    session_id: str
    trajectory_id: str
    step_id: int
    snippet: str
    value: float
    corpus: str

    @property
    def key(self) -> tuple[str, str, str, int]:
        return self.corpus, self.session_id, self.trajectory_id, self.step_id


_LEX_SQL = """
    SELECT s.session_id, s.trajectory_id, s.step_id, substr(s.message, 1, 200) AS snippet, hit.score
    FROM bm25_search(?, ?) hit
    JOIN steps s USING (session_id, trajectory_id, step_id)
    {session_filter}
    ORDER BY hit.score DESC, s.session_id, s.step_id, s.trajectory_id
    LIMIT ?
"""
_CORPUS_JOIN = "\n    JOIN sessions c ON c.session_id = s.session_id"
_SESSION_FILTER = "WHERE s.session_id = ?"


def _rank_search(
    query_text: str,
    k: int,
    session_id: str | None,
    *,
    scopes: Callable[[bool], Iterable[tuple[str, Any]]],
    all_corpora: bool,
    mode: str,
    lex_ready: bool,
    settings: EmbedSettings | None,
    fmt: OutputFormat,
) -> None:
    from heapq import nsmallest

    import duckdb
    from loguru import logger

    from atif_cli.duck_errors import classify_duckdb_error
    from atif_embed.application.embed import embed_query
    from atif_embed.domain.errors import DomainError, EmbeddingProviderMismatch

    candidates = min(_MAX_SEARCH_K, max(3 * k, 50))
    session_filter = _SESSION_FILTER if session_id is not None else ""
    scope = [session_id] if session_id is not None else []

    def hits(
        fetch: Callable[[Any], Iterable[tuple[Any, ...]]], *, vectors: bool, limit: int = candidates
    ) -> list[_SearchHit]:
        try:
            rows = [
                _SearchHit._make((*row, corpus))
                for corpus, connection in scopes(vectors)
                for row in fetch(connection)
            ]
        except duckdb.Error as exc:
            err = classify_duckdb_error(exc)
            emit_error(err, fmt)
            raise SystemExit(err.exit_code) from exc
        return nsmallest(
            limit,
            rows,
            key=lambda h: (-h.value, h.session_id, h.step_id, h.trajectory_id, h.corpus),
        )

    lexical = (
        hits(
            lambda con: con.execute(
                _LEX_SQL.format(session_filter=session_filter),
                [query_text, _MAX_SEARCH_K if scope else candidates, *scope, candidates],
            ).fetchall(),
            vectors=False,
        )
        if lex_ready
        else []
    )
    dominant = (
        lexical
        and lexical[0].value >= _DOMINANT_BM25
        and (len(lexical) == 1 or lexical[0].value >= 2 * lexical[1].value)
    )
    vectors: list[_SearchHit] = []
    if settings is not None and not dominant:
        try:
            vector = embed_query(query_text, settings=settings)
        except DomainError as exc:
            if isinstance(exc, EmbeddingProviderMismatch):
                _search_error(fmt, "embedding_mismatch", str(exc))
            if exc.terminal or not lex_ready:
                _search_error(fmt, "terminal_state" if exc.terminal else "runtime_error", str(exc))
            logger.warning("Query embedding failed, using lexical results: {}", exc)
        else:
            vector_limit = k if not lexical else candidates
            vectors = hits(
                lambda con: search_rows(con, vector, k=vector_limit, session_id=session_id)[1],
                vectors=True,
                limit=vector_limit,
            )

    keywords = {h.key: h for h in lexical}
    semantic = {h.key: h for h in vectors}
    if vectors:
        score = {h.key: 1 / (60 + rank) for rank, h in enumerate(lexical, 1)}
        for rank, h in enumerate(vectors, 1):
            score[h.key] = score.get(h.key, 0.0) + 1 / (60 + rank)
        ranked = sorted(
            (keywords | semantic).values(),
            key=lambda h: (
                -score[h.key],
                -semantic[h.key].value if h.key in semantic else float("inf"),
                -keywords[h.key].value if h.key in keywords else float("inf"),
                h.session_id,
                h.step_id,
                h.trajectory_id,
                h.corpus,
            ),
        )
    else:
        ranked = lexical
        score = {h.key: h.value for h in lexical}
    columns = [
        *_SEARCH_COLUMNS,
        *(["corpus"] if all_corpora else []),
        *(["score"] if mode != "vec" else []),
    ]
    rows = [
        (
            h.session_id,
            h.trajectory_id,
            h.step_id,
            h.snippet,
            semantic[h.key].value if h.key in semantic else None,
            *([h.corpus] if all_corpora else []),
            *([score[h.key]] if mode != "vec" else []),
        )
        for h in ranked[:k]
    ]
    emit_rows(columns, rows, fmt)


#: Join to the selected steps before ranking so orphan embeddings do not consume hits.
_SEARCH_SQL = """
    WITH qv AS (SELECT CAST(? AS FLOAT[{dim}]) AS v)
    SELECT s.session_id                                                AS session_id,
           s.trajectory_id                                             AS trajectory_id,
           s.step_id                                                   AS step_id,
           substr(s.message, 1, 200)                                   AS snippet,
           array_cosine_similarity(me.embedding, (SELECT v FROM qv))   AS sim{corpus}
    FROM message_embeddings me
    JOIN steps s
      ON json_extract_string(s.source_uuids, '$[0]') = me.uuid{corpus_join}
    {session_filter}
    ORDER BY array_cosine_distance(me.embedding, (SELECT v FROM qv)) ASC
    LIMIT ?
"""


def search_rows(
    con: Any,
    query_vector: list[float],
    *,
    k: int,
    session_id: str | None = None,
    with_corpus: bool = False,
) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Run ``search``'s kNN on a registered connection; return ``(columns, rows)``.

    Separate from the command so the same statement runs over a query vector
    the caller already has (the tests' fixed vectors; no Bedrock call).
    """
    from atif_duck.domain.embedding_guard import ensure_store_matches

    identity = con.execute("SELECT model, dim FROM message_embeddings LIMIT 1").fetchone()
    if identity is not None:
        model, width = identity
        ensure_store_matches(
            stored_model=model,
            stored_dim=width,
            expected_model=model,
            expected_dim=len(query_vector),
        )
    params: list[object] = [query_vector]
    if session_id is not None:
        params.append(session_id)
    params.append(k)
    sql = _SEARCH_SQL.format(
        dim=len(query_vector),
        corpus=",\n           c.corpus                                                    AS corpus"
        if with_corpus
        else "",
        corpus_join=_CORPUS_JOIN if with_corpus else "",
        session_filter=_SESSION_FILTER if session_id is not None else "",
    )
    cursor = con.execute(sql, params)
    columns = [d[0] for d in cursor.description or ()]
    return columns, cursor.fetchall()


# ---------------------------------------------------------------------------
# examples
# ---------------------------------------------------------------------------

#: Header line stamped onto the examples output. Honest by construction:
#: packages/atif-duck/tests/test_examples.py executes every one of these
#: statements against the fixture corpus, so a release with a broken example
#: cannot ship.
_EXAMPLES_NOTE = "test-executed against this version"


@app.command
def examples(
    *,
    category: str | None = None,
    requires: str | None = None,
    fmt: Annotated[OutputFormat, cyclopts.Parameter(name="--format")] = OutputFormat.AUTO,
) -> None:
    """List tested example queries for every view and macro, and example filter scripts.

    Examples are DERIVED from the static atif-duck catalog (never hardcoded
    per object) and each one is executed by atif-duck's test suite against a
    fixture corpus — the listing is proof-carrying, not documentation that
    can rot. The ``filter`` category lists ``materialize --filter`` scripts
    for the common policies, executed by the same suite and by atif-cli's
    through ``materialize --filter``. Answers from :mod:`atif_duck.domain`
    alone: no DuckDB import, no connection, lean-import fast like ``schema``.

    Output
    ------
    TTY: the query examples grouped by ``requires`` (core / analytics /
    vss), then the filter scripts under ``[filter]``. Piped or ``--format
    json``: ``{"note": ..., "examples": [{name, sql, description, requires,
    category}, ...]}``.

    Flags
    -----
    --category   Filter: view | table-macro | scalar-macro | filter.
    --requires   Filter: core | analytics | vss.

    Exit codes: 0 ok, 64 unknown --category/--requires value.
    """
    _list_examples(category, requires, fmt, filters=True)


def _list_examples(
    category: str | None, requires: str | None, fmt: OutputFormat, *, filters: bool
) -> None:
    """Emit the examples ``category`` and ``requires`` select.

    With no ``category``, the ``filter`` scripts are listed only when
    ``filters`` is set: ``query --examples`` lists the statements ``query``
    runs, and a filter script is a ``materialize --filter`` policy.
    """
    from atif_duck.domain.examples import (
        CATEGORY_VALUES,
        FILTER_EXAMPLES,
        REQUIRES_VALUES,
        build_examples,
    )

    for flag, value, allowed in (
        ("--category", category, CATEGORY_VALUES),
        ("--requires", requires, REQUIRES_VALUES),
    ):
        if value is not None and value not in allowed:
            emit_error(
                ClassifiedError(
                    kind="invalid_input",
                    exit_code=EXIT_CODES["invalid_input"],
                    message=f"unknown {flag} value: {value!r}",
                    hint=f"one of: {', '.join(allowed)}",
                ),
                fmt,
            )
            raise SystemExit(EXIT_CODES["invalid_input"])

    selected = [
        example
        for example in (*build_examples(), *FILTER_EXAMPLES)
        if (
            example.category == category
            if category is not None
            else filters or example.category != "filter"
        )
        and (requires is None or example.requires == requires)
    ]

    if resolve_format(fmt) is OutputFormat.TABLE:
        print(f"# {len(selected)} examples — {_EXAMPLES_NOTE}")
        queries = [e for e in selected if e.category != "filter"]
        sections = [
            *(
                (group, [e for e in queries if e.requires == group])
                for group in ("core", "analytics", "vss")
            ),
            ("filter", [e for e in selected if e.category == "filter"]),
        ]
        for header, grouped in sections:
            if not grouped:
                continue
            print(f"\n[{header}]")
            width = max(len(e.name) for e in grouped)
            indent = f"  {'':<{width}}  "
            for example in grouped:
                first, *rest = example.sql.splitlines()
                print(f"  {example.name:<{width}}  {first}")
                for line in rest:
                    print(f"{indent}{line}")
                print(f"{indent}# {example.description}")
        return
    emit_json(
        {
            "note": _EXAMPLES_NOTE,
            "examples": [
                {
                    "name": e.name,
                    "sql": e.sql,
                    "description": e.description,
                    "requires": e.requires,
                    "category": e.category,
                }
                for e in selected
            ],
        },
        fmt,
    )


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------


@app.command
def schema(
    *,
    fmt: Annotated[OutputFormat, cyclopts.Parameter(name="--format")] = OutputFormat.AUTO,
) -> None:
    """List every view (with columns) and every macro signature, with what each requires.

    The canonical catalog for composing ``query`` calls. Answers from the
    static :mod:`atif_duck.domain.catalog` dicts (core :data:`VIEW_SCHEMA`
    and :data:`MACRO_SIGNATURES`, then :data:`ANALYTICS_VIEW_SCHEMA` and
    :data:`ANALYTICS_MACRO_SIGNATURES`) with no DuckDB import, no
    connection, no view registration; sub-50ms by construction (drift
    against the real DDL is caught by atif-duck's CI tests).

    Each object carries ``requires``: ``core`` binds on any corpus,
    ``analytics`` once ``atif-sql analyze`` has written its parquet, ``vss``
    once ``atif-sql embed`` has built the store.
    """
    from atif_duck.domain.catalog import (
        ANALYTICS_MACRO_SIGNATURES,
        ANALYTICS_VIEW_SCHEMA,
        MACRO_SIGNATURES,
        VIEW_SCHEMA,
    )
    from atif_duck.domain.examples import object_requires

    views = {**VIEW_SCHEMA, **ANALYTICS_VIEW_SCHEMA}
    macros = {**MACRO_SIGNATURES, **ANALYTICS_MACRO_SIGNATURES}
    examples_hint = "tested example queries: atif-sql examples (or: atif-sql query --examples)"
    if resolve_format(fmt) is OutputFormat.TABLE:
        for name, cols in views.items():
            print(f"\n{name} ({len(cols)} cols, requires: {object_requires(name)})")
            for col, col_type in cols:
                print(f"  {col:<28} {col_type}")
        print(f"\nMacros ({len(macros)})")
        for macro, params in macros.items():
            call = f"{macro}({', '.join(params)})"
            print(f"  {call:<44} requires: {object_requires(macro)}")
        print(f"\n{examples_hint}")
        return
    emit_json(
        {
            "views": {
                name: [{"column": c, "type": t} for c, t in cols] for name, cols in views.items()
            },
            "view_requires": {name: object_requires(name) for name in views},
            "macros": [
                {"name": n, "params": list(p), "requires": object_requires(n)}
                for n, p in macros.items()
            ],
            "examples_hint": examples_hint,
        },
        fmt,
    )


#: Env var selecting the stderr log level. `logger.remove()` below drops the
#: default handler, and with it the `LOGURU_LEVEL` that would have
#: parameterized it, so this is the ONE knob reaching the workspace's INFO and
#: DEBUG surface — measured 2026-08-28 over `packages/*/src`, 110 `logger.info`
#: and 41 `logger.debug` sites that are otherwise unreachable through the CLI.
#: Named to the pydantic-settings prefix every other setting uses.
LOG_LEVEL_ENV: str = "ATIF_SQL_LOG_LEVEL"
DEFAULT_LOG_LEVEL: str = "WARNING"


def _stderr_log_level() -> str:
    """The level :func:`main` gives its stderr sink, read from the environment.

    Upper-cased, and an unset or blank value reads as the default rather than
    as a request for level ``""``.
    """
    return os.environ.get(LOG_LEVEL_ENV, DEFAULT_LOG_LEVEL).strip().upper() or DEFAULT_LOG_LEVEL


def main() -> None:
    """Console-script entry point.

    Default stderr stays quiet for routine reads: loguru's default DEBUG sink
    is replaced with WARNING-and-up, so a piped read emits data on stdout and
    nothing on stderr unless something is actually wrong. Set
    :data:`LOG_LEVEL_ENV` to widen it.

    An unknown level falls back to WARNING and says so, rather than replacing
    the caller's command with a loguru traceback — a bad log level is not a
    reason to refuse to run.

    A usage error cyclopts refuses (an unknown option, a missing or uncoercible
    value) exits ``EXIT_CODES["invalid_input"]`` (64) after cyclopts prints its
    error panel, never cyclopts' own 2, which the table gives to ``empty_session``.
    """
    from loguru import logger
    from pydantic import ValidationError
    from pydantic_settings import SettingsError

    if sys.platform == "win32":
        # Windows opens redirected text streams in the local ANSI code page.
        # JSON, CSV and TSV consumers read the same UTF-8 wire format on every host.
        import io

        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, io.TextIOWrapper) and not stream.isatty():
                stream.reconfigure(encoding="utf-8", newline="\n")

    level = _stderr_log_level()
    logger.remove()
    try:
        logger.add(sys.stderr, level=level)
    except ValueError:
        logger.add(sys.stderr, level=DEFAULT_LOG_LEVEL)
        logger.warning(
            "{}={!r} is not a loguru level; using {}", LOG_LEVEL_ENV, level, DEFAULT_LOG_LEVEL
        )
    try:
        app(sys.argv[1:], exit_on_error=False)
    except (SettingsError, ValidationError) as exc:
        _, bound, _ = app.parse_args(sys.argv[1:], exit_on_error=False)
        raise _invalid_settings(exc, bound.arguments.get("fmt", OutputFormat.AUTO)) from exc
    except cyclopts.CycloptsError:
        # cyclopts 5 exits 2 on a usage error (unknown option, missing or uncoercible
        # value), and EXIT_CODES gives 2 to empty_session and no_embeddings. A malformed
        # flag is invalid_input. cyclopts has already printed its error panel.
        raise SystemExit(EXIT_CODES["invalid_input"]) from None


@app.command
def index(
    *,
    agent: str | None = None,
    all_agents: bool = False,
    source_root: Path | None = None,
    index_root: Path | None = None,
    sessions: str | None = None,
    workers: int | None = None,
    force: bool = False,
    fmt: Annotated[OutputFormat, cyclopts.Parameter(name="--format")] = OutputFormat.AUTO,
) -> None:
    """Index current local transcripts for SQL queries. Use --all-agents for every available native root."""
    import duckdb

    from atif_cli.index import index_root as configured_root, run_index
    from atif_corpus.domain.agents import AgentSource
    from atif_corpus.domain.slug import corpus_slug
    from atif_corpus.infrastructure.settings import agent_source_root
    from atif_duck.infrastructure.lake import LakeError

    problem = None
    if workers is not None and workers < 1:
        problem = "--workers must be >= 1"
    elif all_agents and (agent is not None or source_root is not None):
        problem = "--all-agents is incompatible with --agent and --source-root"
    if problem:
        err = ClassifiedError(
            kind="invalid_input",
            exit_code=EXIT_CODES["invalid_input"],
            message=problem,
            hint="see `atif-sql index --help`",
        )
        emit_error(err, fmt)
        raise SystemExit(err.exit_code)
    try:
        if all_agents:
            configs = [
                _corpus_settings(agent_source_root(item), None, item.value) for item in AgentSource
            ]
        else:
            configs = [_corpus_settings(source_root, None, agent)]
        root = (index_root or configured_root()).expanduser().resolve()
        for config in configs:
            config.corpus_root = root / "corpus" / corpus_slug(config.source_root)
            if workers is not None:
                config.materialize_workers = workers
        only = None if sessions is None else {s.strip() for s in sessions.split(",") if s.strip()}
        counts = run_index(root, configs, only=only, force=force, all_agents=all_agents)
    except (OSError, ValueError, LakeError, duckdb.Error) as exc:
        kind = "invalid_input" if isinstance(exc, ValueError) else "runtime_error"
        err = ClassifiedError(
            kind=kind,
            exit_code=EXIT_CODES[kind],
            message=str(exc),
            hint="check the index and source directories",
        )
        emit_error(err, fmt)
        raise SystemExit(err.exit_code) from exc
    from atif_cli.embed_lake import auto_embed_index

    auto_embed_index(root, configs)
    if resolve_format(fmt) is OutputFormat.TABLE:
        print("  ".join(f"{key}: {value}" for key, value in counts.items()))
    else:
        emit_json(dict(counts), fmt)


__all__ = [
    "EXIT_CODES",
    "ClassifiedError",
    "analyze",
    "app",
    "convert",
    "embed",
    "examples",
    "main",
    "materialize",
    "query",
    "schema",
    "search",
    "status",
]
