---
name: atif-sql
description: >
  Use `atif-sql` whenever you need to read, query, or search local AI coding-agent session transcripts or history (`~/.claude`, `~/.codex`, `~/.copilot`, `~/.hermes`, `~/.openclaw`, or `~/.pi`), including inspecting a known transcript (`<session-id>.jsonl`), checking earlier turns, decisions, errors, tool calls, or subagent prompts, or searching past sessions. Prefer it over `Read`, `rg`, `grep`, or `python` on raw transcript files.
---

# atif-sql: DuckDB SQL and Search Over ATIF Session Trajectories

`atif-sql` exposes local coding-agent transcripts as read-only DuckDB SQL views and macros over ATIF trajectories (`sessions`, `steps`, `tool_calls`, `tool_results`, `subagent_spawns`, …), paired with step-level BM25 and vector search. Address a known transcript by its `--session-id` (the session UUID or thread ID) and `--agent` (`claude-code`, `codex`, `copilot`, `hermes`, `openclaw`, or `pi`), or pass `--all-corpora` to span all indexed agents.

If `atif-sql` reports that no store exists yet, ask the user once whether to build a lightweight pointer index (`atif-sql index --all-agents`, dereferencing live transcripts) or a durable corpus (`atif-sql materialize --agent <agent>`, retaining sessions across client cleanups), then rerun.

## Search

Locate relevant steps across history or inside one session (`--session-id`):

```sh
atif-sql search '<terms>' [--session-id <id>] [--agent <agent> | --all-corpora] [--mode lex] [--format tsv|json]
```

Each hit returns `(session_id, trajectory_id, step_id)` (plus `corpus` under `--all-corpora`). Add `--mode lex` for keyword-only BM25 without query-embedding calls. To filter sessions by `cwd`, `git_branch`, time, or tool usage, run a DuckDB SQL `query` below.

## Read and SQL query

Before writing DuckDB SQL over unfamiliar views, columns, or macros, check the static catalog (`<50 ms`, no database open):

```sh
atif-sql schema --format table
atif-sql examples --requires core --format table
```

Then query the target turn window from `steps`, delegated prompts from `subagent_spawns`, or calls from `tool_calls` and `tool_results` under the same `--agent` or `--all-corpora` scope, bounding rows with `step_id BETWEEN <a> AND <b>` or `LIMIT`:

```sh
atif-sql query [--agent <agent> | --all-corpora] [--format tsv|json] '<SQL>'
```
