# Architecture overview

ClaudeRunway moves work from Claude's context onto your machine. It has two independent pieces, and you can run either without the other:

- **Qdrant codebase memory**: code and docs are embedded into a Qdrant collection, and Claude searches it instead of reading whole files.
- **Local compression**: a model in LM Studio summarizes large output before Claude reads it.

Around them:

- **Memory bank** (needs Qdrant): lessons and decisions kept across sessions and projects. See [Memory bank](../memory-bank.md).
- **Conversation compacts** (needs Qdrant; LM Studio is optional): save a conversation and restore it later. See [Session continuity](../session-continuity.md).
- **Analytics** (opt-in): reports what compression saved and what other tools recorded. See [Savings tracker](../savings-tracker.md) and [Shared metrics store](../metrics.md).
- **Codebase reviewer** (opt-in, needs LM Studio): local models review a change. It imports nothing from the other servers. See [Codebase reviewer](../codebase-reviewer.md).

Terms are defined in the [glossary](glossary.md). If you come from another language, read the [Python primer](python-primer.md) as well.

Reference pages: [MCP servers](servers.md), [libraries](libraries.md), [hooks](hooks.md) and [storage](storage.md). For sequence diagrams of the main paths see [Flows](flows.md), and for the reasons behind the behaviour see [Design decisions](design-decisions.md). To follow a review from the calling model to the reviewers' tools see [MCP overview](codebase-mcp-overview.md), and for the codebase reviewer's parts and tools see [Codebase reviewer internals](codebase-reviewer.md).

## What runs

### MCP servers

Claude Code starts each server listed in the project's `.mcp.json` as its own process and talks to it over stdio. The processes live as long as the session. Every script is in `mcpservers/`.

| Server | Script | Tools | Talks to |
|---|---|---|---|
| `codebase-indexer` | `codebase_indexer_mcp_server.py` | `cb_indexer_*`: index, sync, search and store | Qdrant, embedding model, SQLite |
| `memory-bank` | `memory_bank_mcp_server.py` | `remember`, `recall`, `forget`, copy and list tools | Qdrant, embedding model, SQLite |
| `compact` | `compact_mcp_server.py` | `compact_store`, `compact_find`, `compact_prune` | Qdrant, embedding model, LM Studio (`compact_store` only) |
| `local-compress` | `compress_mcp_server.py` | `compress_file`, `compress_command_output`, `fetch_url`, `compress_text`, `list_local_models` | LM Studio |
| `analytics` | `analytics_mcp_server.py` | `savings_summary`, `savings_detail`, `savings_trend`, `get_metrics`, `record_metric` | SQLite |
| `codebase-reviewer` | `codebase_reviewer_mcp_server.py` | `list_reviewers`, `review`, `review_report` | LM Studio, SQLite |

The embedding model runs inside the server process (FastEmbed). Qdrant and LM Studio are separate programs that you start yourself, by default at `http://localhost:6333` and `http://localhost:1234/v1`.

### Hooks

Claude Code starts a new Python process for each hook event, as registered in the project's `.claude/settings.json`. A hook reads the event as JSON on stdin and sees only your shell environment, not `.mcp.json`. Every hook fails open. See [Skills and hooks](../skills-and-hooks.md).

| Hook (in `hooks/`) | Event | Job |
|---|---|---|
| `compress_output.py` | `PostToolUse` | Compresses large tool output, and logs savings events when tracking is on |
| `redirect_webfetch_to_fetch_url.py` | `PreToolUse` on `WebFetch` | Sends the main session to `fetch_url` while LM Studio is reachable; subagent calls pass |
| `record_session_id.py` | `SessionStart`, `SessionEnd` | Writes and removes the session's marker file |
| `session_end_savings.py` | `SessionEnd` | Rolls the session's savings events into `savings.db` |
| `session_end_pr_rounds.py` | `SessionEnd` | When opted in, starts a detached worker that records pull-request review rounds |

### CLIs and skills

Scripts in `tools/` are run by a person (or by a hook or skill). Three are installed as commands: `claude-runway-setup` (writes a project's config), `claude-runway-doctor` (checks it) and `claude-runway-ingest` (first full index). The others record and report; the [Files](../files.md) table has a row for each.

Skills (`skills/`) are not processes. Each is a Markdown file of instructions that Claude follows when you type its slash command.

## Where data lives

### Qdrant

| Collection | Name | Written by |
|---|---|---|
| Codebase index, one per project | `COLLECTION_NAME` | `codebase-indexer`, `claude-runway-ingest` |
| Conversation compacts, one per project | `<COMPACT_COLLECTION>-<project>` | `compact` |
| Memory bank, one shared by all projects | `MEMORY_BANK_COLLECTION` (default `memory-bank`) | `memory-bank` |

### `~/.claude/claude-runway/`

These are the default locations. [Environment variables](../environment-variables.md) lists the overrides.

| Path | Written by | Holds |
|---|---|---|
| `savings.db` | `session_end_savings.py` | Savings per session |
| `metrics.db` | `memory-bank`, `analytics`, `codebase-reviewer`, `tools/` recorders | Append-only events from several tools |
| `memory-events.db` | `memory-bank` | One row per recalled or remembered memory |
| `codebase-reviewer.db` | `codebase-reviewer` | One record per review run |
| `cache.db` | `codebase-indexer`, `analytics`, `redirect_webfetch_to_fetch_url.py` | Disposable cache; safe to delete |
| `sessions/` | `compress_output.py`, `codebase-reviewer`, `record_session_id.py` | Savings events of running sessions (when tracking is on), and session markers |
| `codebase-reviewer-logs/` | `codebase-reviewer` | A readable log of each session's reviews |
| `codebase-reviewer-debug/` | `codebase-reviewer` | One file per run that has something for it: the understand stage's full prompts, raw replies and lookups, and every stage's thinking; never pruned |
| `pr-round-capture.log` | `session_end_pr_rounds.py` and its worker | Counts and errors from pull-request round capture |
| `fastembed-cache/` | the embedding processes | The downloaded embedding model |

### In your project

`.mcp.json` and `.claude/settings.json` hold the configuration. `.qdrant_index_manifest.json` and its `.lock` file, written by indexing runs, track what is already indexed.

## Where the code is

| Folder | Contents |
|---|---|
| `mcpservers/` | The MCP servers |
| `hooks/` | The hook scripts |
| `libs/` | Shared logic that the servers, hooks and CLIs import |
| `tools/` | The CLIs |
| `skills/` | The skills shipped to users |
| `templates/` | The `.mcp.json`, `settings.json` and `CLAUDE.md` that `init` writes from |
| `claude_runway/` | The package behind the three installed commands |
| `tests/` | Unit tests |
| `harness/` | Development tooling that tests the codebase reviewer with real models |
