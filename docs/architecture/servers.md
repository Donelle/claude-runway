# MCP servers

One section per server: its script, tools, environment variables and the `libs/` modules it imports directly. For how the servers fit with the rest, see the [overview](overview.md#mcp-servers); for what each library imports in turn, see [Libraries](libraries.md).

Each server reads its variables from its own `env` block in the project's `.mcp.json`, and also inherits the shell that started Claude Code. Defaults, and which variables must be set in both places, are in [Environment variables](../environment-variables.md).

## codebase-indexer

Script: `mcpservers/codebase_indexer_mcp_server.py`.

| Tool | What it does |
|---|---|
| `cb_indexer_index_repo` | Indexes a repository's code and docs into a collection |
| `cb_indexer_sync_repo` | Re-embeds only the files that changed, and removes deleted ones |
| `cb_indexer_preview_index` | Shows how a repository would be chunked, writing nothing |
| `cb_indexer_get_collection_info` | Whether a collection exists and how many points it holds |
| `cb_indexer_find_repo` | Searches this project's collection |
| `cb_indexer_store_repo` | Stores a short text in this project's collection |
| `cb_indexer_find_in_collection` | Searches another project's collection |
| `cb_indexer_list_collections` | Lists the collections in Qdrant |
| `cb_indexer_set_collection_description` | Sets the one-line hint that the list shows |

Environment: `QDRANT_URL`, `QDRANT_API_KEY`, `COLLECTION_NAME`, `COLLECTION_DESCRIPTION`, `EMBEDDING_MODEL`, `INDEX_INCLUDE_EXTENSIONS`, `INDEX_EXCLUDE_DIRS`, `CLAUDE_RUNWAY_CACHE_DB`, `FASTEMBED_CACHE_PATH`.

Libraries: `mcp_tool_introspect`, `memory_bank_lib`, `qdrant_batch_store`, `qdrant_code_index_marker`, `qdrant_collection_hints`, `qdrant_compact_marker`, `qdrant_connector`, `qdrant_credentials`, `qdrant_embeddings`, `qdrant_index_prep`, `qdrant_ingest_lib`, `qdrant_model_check`, `qdrant_retry`, `runway_defaults`, `sync_manifest_lib`.

## memory-bank

Script: `mcpservers/memory_bank_mcp_server.py`. See [Memory bank](../memory-bank.md).

| Tool | What it does |
|---|---|
| `remember` | Stores a memory |
| `recall` | Searches memories |
| `forget` | Deletes one memory, or all of this project's |
| `copy_memories` | Copies another project's memories into this one |
| `transfer_memories` | Copies memories from a legacy or foreign collection |
| `list_memory_banks` | Counts the memories of each project |

Environment: `QDRANT_URL`, `QDRANT_API_KEY`, `MEMORY_BANK_ID`, `MEMORY_BANK_COLLECTION`, `MEMORY_BANK_FOLLOW_REPOS`, `EMBEDDING_MODEL`, `CLAUDE_RUNWAY_TRACK_MEMORY_EVENTS`, `CLAUDE_RUNWAY_MEMORY_EVENTS_DB`, `CLAUDE_RUNWAY_METRICS_DB`, `FASTEMBED_CACHE_PATH`.

Libraries: `mcp_tool_introspect`, `memory_bank_lib`, `memory_events_lib`, `qdrant_credentials`, `qdrant_embeddings`, `qdrant_ingest_lib`, `qdrant_model_check`, `qdrant_retry`, `runway_defaults`, `session_id_lib`.

## compact

Script: `mcpservers/compact_mcp_server.py`. See [Session continuity](../session-continuity.md).

| Tool | What it does |
|---|---|
| `compact_store` | Saves a conversation summary, compressed first when LM Studio answers |
| `compact_find` | Lists or searches a project's compacts |
| `compact_prune` | Deletes old compacts; a dry run unless `dry_run=False` |

Environment: `QDRANT_URL`, `QDRANT_API_KEY`, `COMPACT_COLLECTION`, `COMPACT_EMBEDDING_MODEL`, `CLAUDE_RUNWAY_LMSTUDIO_URL`, `CLAUDE_RUNWAY_LMSTUDIO_MODEL`, `CLAUDE_RUNWAY_LMSTUDIO_TIMEOUT_SECONDS`, `FASTEMBED_CACHE_PATH`.

Libraries: `local_compress_lib`, `memory_bank_lib`, `qdrant_compact_marker`, `qdrant_credentials`, `qdrant_embeddings`, `qdrant_ingest_lib`, `qdrant_model_check`, `qdrant_retry`, `runway_defaults`, and `lmstudio_client` when `compact_store` runs.

## local-compress

Script: `mcpservers/compress_mcp_server.py`. It does not use Qdrant.

| Tool | What it does |
|---|---|
| `compress_file` | Summarizes a file that the server reads itself |
| `compress_command_output` | Runs a command and summarizes its output |
| `fetch_url` | Fetches a page and summarizes it |
| `compress_text` | Summarizes text that Claude already holds |
| `list_local_models` | Lists the models loaded in LM Studio |

Environment: `CLAUDE_RUNWAY_LMSTUDIO_URL`, `CLAUDE_RUNWAY_LMSTUDIO_MODEL`, `CLAUDE_RUNWAY_LMSTUDIO_TIMEOUT_SECONDS`, `CLAUDE_RUNWAY_TRACK_SAVINGS`.

Libraries: `lmstudio_client`, `local_compress_lib`, `runway_defaults`, `savings_envelope_lib`, `savings_ledger`.

## analytics

Script: `mcpservers/analytics_mcp_server.py`. Opt-in. It needs no embedding model, LM Studio or Qdrant. See [Savings tracker](../savings-tracker.md) and [Shared metrics store](../metrics.md).

| Tool | What it does |
|---|---|
| `savings_summary` | This session's and this project's before and after totals |
| `savings_detail` | The same, split by tool, model and project |
| `savings_trend` | Totals by day or week |
| `get_metrics` | Reads the shared metrics store |
| `record_metric` | Writes one event to the shared metrics store |

Environment: `CLAUDE_RUNWAY_TRACK_SAVINGS`, `CLAUDE_RUNWAY_SAVINGS_DB`, `CLAUDE_RUNWAY_METRICS_DB`, `CLAUDE_RUNWAY_SESSION_MARKER_TTL_HOURS`, `CLAUDE_RUNWAY_FETCH_RATES`, `CLAUDE_RUNWAY_CACHE_DB`.

`savings_detail` makes one outbound request: it downloads Anthropic's pricing page when the model rates in `cache.db` are missing or more than 7 days old.

Libraries: `metrics_lib`, `savings_ledger`.

## codebase-reviewer

Script: `mcpservers/codebase_reviewer_mcp_server.py`. Opt-in. See [Codebase reviewer](../codebase-reviewer.md).

| Tool | What it does |
|---|---|
| `list_reviewers` | Validates the configuration and shows what a review would run |
| `review` | Reviews a change with local models |
| `review_report` | Shows what past reviews cost |

Environment: `REVIEWERS_FILE`, `MAX_REVIEWERS`, `MAX_REVIEW_ROUNDS`, `REVIEW_ID`, `REVIEW_OUTPUT_DIR`, `CLAUDE_RUNWAY_LMSTUDIO_URL`, `CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS`, `CLAUDE_RUNWAY_CODEBASE_REVIEWER_DB`, `CLAUDE_RUNWAY_METRICS_DB`, `CLAUDE_RUNWAY_TRACK_SAVINGS`, `CLAUDE_RUNWAY_SAVINGS_DB`, `CLAUDE_RUNWAY_SESSION_MARKER_TTL_HOURS`. `QDRANT_URL` and `QDRANT_API_KEY` are read into the settings, and nothing connects to Qdrant with them.

Libraries: `codebase_reviewer_config_lib`, `lmstudio_client`, `lmstudio_model_loader_lib`, `reasoning_reviewer_lib`, `reviewer_context_lib`, `reviewer_db_lib`, `reviewer_files_lib`, `reviewer_orchestrator_lib`, `reviewer_report_lib`, `reviewer_scheduler_lib`, `reviewer_tools_lib`, `runway_defaults`.
