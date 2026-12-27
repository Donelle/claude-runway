# Storage

The SQLite files and the Qdrant collections: what is in them and who writes it. The [overview](overview.md#where-data-lives) lists the other files the toolkit keeps.

## SQLite

All five files are in `~/.claude/claude-runway/` unless the variable given for each one moves it. A relative path in that variable is taken from your home directory. The schema version is the file's `PRAGMA user_version`, except in `cache.db`.

### savings.db

Override: `CLAUDE_RUNWAY_SAVINGS_DB`. Schema version: 11. Code: `libs/savings_ledger.py`. Written by `hooks/session_end_savings.py`, read by the `analytics` server. During a session the events are in a JSONL file per session under `sessions/`, next to this database. See [Savings tracker](../savings-tracker.md).

| Table | Columns | One row per |
|---|---|---|
| `sessions` | `session_id`, `project`, `ended_at`, `event_count`, `fetch_url_count`, `actual_input_tokens`, `actual_output_tokens`, `actual_cache_read_tokens`, `actual_cache_write_tokens`, `raw_chars_sum`, `out_chars_sum`, `credited_saved_chars` | session |
| `session_tools` | `session_id`, `tool`, `event_count`, `credited_event_count`, `raw_chars_sum`, `out_chars_sum`, `saved_chars` | session and tool |
| `session_agents` | `session_id`, `is_subagent`, `agent_type`, `event_count`, `credited_event_count`, `raw_chars_sum`, `out_chars_sum`, `saved_chars` | session and kind of agent |
| `session_models` | `session_id`, `model`, `event_count`, `raw_chars_sum`, `out_chars_sum`, `saved_chars`, `derived_tokens`, `chars_per_token`, `ratio_samples` | session and model |
| `session_model_tokens` | `session_id`, `model`, `requests`, `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_write_tokens`, `long_input_tokens`, `long_output_tokens`, `long_cache_read_tokens`, `long_cache_write_tokens`, `cache_write_1h_tokens`, `long_cache_write_1h_tokens` | session and model |
| `meta` | `key`, `value` | key |

### metrics.db

Override: `CLAUDE_RUNWAY_METRICS_DB`. No schema version. Code: `libs/metrics_lib.py`. Written by the `memory-bank`, `analytics` and `codebase-reviewer` servers and the recorders in `tools/`; read by the `analytics` server and the report CLIs. See [Shared metrics store](../metrics.md).

| Table | Columns | One row per |
|---|---|---|
| `metrics` | `id`, `metric_id`, `event_type`, `value`, `metadata`, `event_timestamp`, `session_id` | event; rows are only appended |

### memory-events.db

Override: `CLAUDE_RUNWAY_MEMORY_EVENTS_DB`. Schema version: 1. Code: `libs/memory_events_lib.py`. Written by the `memory-bank` server, read by `tools/memory_bank_report.py`. It holds ids and times, not the text of a memory.

| Table | Columns | One row per |
|---|---|---|
| `memory_events` | `id`, `event_type`, `point_id`, `repo`, `kind`, `summary_created_at`, `event_timestamp`, `turn`, `session_id`, `project` | memory remembered or recalled |

### codebase-reviewer.db

Override: `CLAUDE_RUNWAY_CODEBASE_REVIEWER_DB`. Schema version: 12. Code: `libs/reviewer_db_lib.py`. Written by the `codebase-reviewer` server, read by its `review_report` tool and `tools/codebase_reviewer_report.py`. It uses SQLite's WAL mode, because several sessions share it.

| Table | Columns | One row per |
|---|---|---|
| `machines` | `id`, `fingerprint`, `chip`, `memory_bytes`, `os`, `arch`, `lmstudio_version`, `first_seen`, `host` | computer |
| `models` | `id`, `model_id`, `publisher`, `arch`, `format`, `quantization`, `max_context_length`, `loaded_context_length`, `first_seen` | model build |
| `reviewer_setups` | `id`, `setup_hash`, `model`, `reply_format`, `translator`, `prompt_hash` | distinct reviewer configuration |
| `runs` | `id`, `source`, `review_type`, `started_at`, `ended_at`, `wall_s`, `outcome`, `error`, `repo`, `base_ref`, `head_ref`, `branch`, `pr`, `chunks`, `findings`, `confirmed`, `timeouts`, `failures`, `settings`, `combination`, `machine_id`, `session_id` | review run |
| `stages` | `id`, `run_id`, `stage`, `started_at`, `ended_at`, `wall_s`, `models` | stage of a run |
| `requests` | `id`, `run_id`, `stage`, `setup_id`, `reviewer`, `model`, `role`, `subject_kind`, `subject_id`, `started_at`, `ended_at`, `wall_s`, `prompt_chars`, `reply_chars`, `prompt_tokens`, `reply_tokens`, `reasoning_tokens`, `latency_ms`, `ttft_ms`, `inter_token_ms`, `tokens_per_second`, `generation_ms`, `stop_reason`, `outcome`, `problems`, `problem_summary`, `log_ref`, `need_round`, `need_limit_hit` | request to a model |
| `tool_calls` | `id`, `run_id`, `request_id`, `round`, `tool`, `result_chars`, `truncated`, `error`, `shown_chars`, `elapsed_ms` | tool call a reviewer made |
| `model_loads` | `id`, `run_id`, `model_id`, `action`, `started_at`, `ended_at`, `wall_s`, `ok`, `error`, `model_row_id`, `loaded_context_length` | model load or unload |
| `classifications` | `id`, `run_id`, `finding_no`, `file`, `line_start`, `line_end`, `finding_class`, `verification`, `status`, `entry`, `level`, `confidence`, `overlap`, `overlapping`, `answers`, `scores` | finding the classifier handled |
| `understanding_items` | `id`, `run_id`, `request_id`, `group_no`, `question`, `difference`, `status`, `checked`, `answer`, `citations`, `citations_given`, `citations_verified`, `problems`, `lookups`, `refused_for`, `reviewer` | answer the understand stage saved |

### cache.db

Override: `CLAUDE_RUNWAY_CACHE_DB`. Code: `libs/cache_db.py` opens it, and each user creates its own tables. Everything in it can be rebuilt, so the file is safe to delete. Only the hint cache has a schema version, 1, kept as a row in `schema_versions`.

| Table | Columns | Used by |
|---|---|---|
| `model_rates` | `model`, `tier`, `position`, `input`, `cache_read`, `cache_write_5m`, `cache_write_1h`, `output`, `listed` | `libs/model_pricing.py` (the `analytics` server) |
| `model_rates_fetch` | `id`, `fetched_at`, `attempted_at` | `libs/model_pricing.py` |
| `collection_hints` | `qdrant_url`, `collection`, `description`, `search_limit`, `updated_at` | the `codebase-indexer` server |
| `schema_versions` | `name`, `version` | `libs/qdrant_collection_hints.py` |
| `webfetch_denied_urls` | `url_digest`, `denied_at` | `hooks/redirect_webfetch_to_fetch_url.py` |

## Qdrant

Every point has one vector, named `fast-` plus the embedding model's name in lower case (`fast-all-minilm-l6-v2` for `sentence-transformers/all-MiniLM-L6-v2`), compared by cosine distance. A collection can only be searched with the model that filled it.

Every payload has a `document` field, which holds the text that was embedded, and a `metadata` field. A point written by an earlier version can lack some of the fields shown below.

### Codebase index

One collection per project, `COLLECTION_NAME`. Point ids are random. A chunk written by indexing:

```json
{
  "document": "the chunk's text",
  "metadata": {
    "file_path": "libs/cache_db.py",
    "line_number": 43,
    "char_range": "1650-2100",
    "type": "code"
  }
}
```

`type` is `code` or `doc`. A point indexed before chunking by token window has `line_range` (`"start-end"`) instead of `line_number` and `char_range`. A text stored with `cb_indexer_store_repo` has the same two top-level fields, and its `metadata` is whatever the caller passed, or `null`. `metadata.file_path` has a keyword index.

### Memory bank

One collection for all projects, `MEMORY_BANK_COLLECTION`. Point ids are random, or derived from the source for a copied or transferred memory.

```json
{
  "document": "the summary, the only text that is searched",
  "metadata": {
    "source": "memory-bank",
    "kind": "lesson",
    "description": "the full text",
    "repo": "claude-runway",
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "weight": 1.0,
    "shared": false,
    "pending": false,
    "created_at": 1750000000.0
  }
}
```

`repo` is the writing project's `MEMORY_BANK_ID`, or `general` for a memory that applies everywhere. `pending` is `true` only while a memory is being written, and `recall` skips such points. `metadata.source` and `metadata.repo` have keyword indexes, and `metadata.shared` has a boolean one.

### Conversation compacts

One collection per project, `<COMPACT_COLLECTION>-<project>`. A point id is derived from the project, label and date, so saving the same compact again overwrites it.

```json
{
  "document": "the stored summary",
  "information": "the same text as document",
  "project": "claude-runway",
  "label": "what the session was about",
  "date": "2026-01-31",
  "stored_at": "2026-01-31T18:04:05.000000Z",
  "metadata": {"source": "conversation-compact"}
}
```

### Collection metadata

Qdrant also keeps metadata on a collection itself:

| Key | Value | Meaning |
|---|---|---|
| `claude_runway_kind` | `code-index` | The indexer made or adopted this collection; it writes into no other |
| `claude_runway_internal` | `conversation-compacts` | A compact collection: searches of other collections and the collection list leave it out |
| `description` | text | The hint that `cb_indexer_list_collections` shows |
| `search_limit` | number | How many results `cb_indexer_find_in_collection` returns from this collection when no limit is passed |
