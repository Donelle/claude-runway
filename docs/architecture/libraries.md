# Libraries

Every module in `libs/`, what it imports from `libs/` and what imports it. For the programs on top, see the [servers](servers.md) and [hooks](hooks.md) references, and the [overview](overview.md). The [Files](../files.md) table describes each file in more detail.

`libs/` is not a package. The servers, hooks and CLIs put the folder on `sys.path` and import a module by its bare name; the [Python primer](python-primer.md) explains how. An entry marked `*` is imported inside a function, when it is first needed. Imports by the unit tests and by `harness/` are not listed.

## Qdrant and indexing

| Library | What it does | Imports | Imported by |
|---|---|---|---|
| `qdrant_connector` | Async Qdrant client wrapper: point format, collection creation, find and store | none | `codebase-indexer` server, `tools/ingest_to_qdrant.py`, `qdrant_batch_store` |
| `qdrant_batch_store` | Batched embed and upsert, and the `metadata.file_path` index | `qdrant_connector`, `qdrant_retry` | `codebase-indexer` server, `tools/ingest_to_qdrant.py`, `qdrant_index_prep` |
| `qdrant_embeddings` | The FastEmbed embedding provider and vector names | `qdrant_ingest_lib` | `codebase-indexer` server, `compact` server, `memory-bank` server, `tools/ingest_to_qdrant.py` |
| `qdrant_ingest_lib` | File selection and chunking, and the ingestion settings | `runway_defaults` | `codebase-indexer` server, `compact` server, `memory-bank` server, `tools/ingest_to_qdrant.py`, `qdrant_embeddings`, `sync_manifest_lib`, `upgrade_lib` |
| `qdrant_index_prep` | Prepares a collection before a full index | `memory_bank_lib`, `qdrant_batch_store`, `qdrant_model_check`, `qdrant_retry` | `codebase-indexer` server, `tools/ingest_to_qdrant.py` |
| `sync_manifest_lib` | Reads, writes and locks the sync manifest | `qdrant_ingest_lib` | `codebase-indexer` server, `tools/ingest_to_qdrant.py` |
| `qdrant_code_index_marker` | Marks the collections the indexer owns and refuses the others | `memory_bank_lib`, `qdrant_compact_marker`, `qdrant_retry` | `codebase-indexer` server, `tools/ingest_to_qdrant.py` |
| `qdrant_compact_marker` | Marks compact collections as internal | `qdrant_retry` | `codebase-indexer` server, `compact` server, `qdrant_code_index_marker` |
| `qdrant_collection_hints` | Cache of collection descriptions and search limits | `cache_db` | `codebase-indexer` server |
| `qdrant_model_check` | Detects a collection filled by another embedding model | `qdrant_retry` | `codebase-indexer` server, `compact` server, `memory-bank` server, `tools/ingest_to_qdrant.py`, `memory_bank_lib`, `qdrant_index_prep` |
| `qdrant_credentials` | Chooses the URL and API key a call uses | none | `codebase-indexer` server, `compact` server, `memory-bank` server, `tools/ingest_to_qdrant.py` |
| `qdrant_retry` | Retries dropped Qdrant connections | none | `codebase-indexer` server, `compact` server, `memory-bank` server, `tools/ingest_to_qdrant.py`, `memory_bank_lib`, `qdrant_batch_store`, `qdrant_code_index_marker`, `qdrant_compact_marker`, `qdrant_index_prep`, `qdrant_model_check` |

## Local model and compression

| Library | What it does | Imports | Imported by |
|---|---|---|---|
| `local_compress_lib` | Chunking and summarizing through the local model | `credential_redaction_lib`, `lmstudio_client`, `openai_lib` | `compact` server, `local-compress` server, `hooks/compress_output.py`, `hooks/redirect_webfetch_to_fetch_url.py` |
| `lmstudio_client` | LM Studio's URL, request timeout and client | `openai_lib`, `runway_defaults` | `codebase-reviewer` server, `compact` server\*, `local-compress` server, `hooks/compress_output.py`, `codebase_reviewer_models_lib`\*, `local_compress_lib` |
| `openai_lib` | Calls to an OpenAI-compatible endpoint | none | `classifier_reviewer_lib`, `codebase_reviewer_models_lib`\*, `codebase_reviewer_recover_lib`, `lmstudio_client`, `local_compress_lib`, `reasoning_reviewer_lib`, `reviewer_native_tools_lib`, `verifier_reviewer_lib` |
| `lmstudio_model_loader_lib` | Loads and unloads LM Studio models | none | `codebase-reviewer` server, `classifier_reviewer_lib`, `codebase_reviewer_memory_lib`, `codebase_reviewer_models_lib`, `doctor_lib`, `reasoning_reviewer_lib`, `reviewer_orchestrator_lib`, `reviewer_scheduler_lib`, `verifier_reviewer_lib` |
| `credential_redaction_lib` | Finds and redacts credential-shaped text | none | `classifier_reviewer_lib`, `codebase_reviewer_memory_lib`, `codebase_reviewer_models_lib`, `local_compress_lib`, `reasoning_reviewer_lib`, `verifier_reviewer_lib` |
| `savings_envelope_lib` | The JSON envelope that carries size figures from `local-compress` to the hook | none | `local-compress` server, `hooks/compress_output.py` |

## Memory and metrics

| Library | What it does | Imports | Imported by |
|---|---|---|---|
| `memory_bank_lib` | Remember, recall, forget, copy and transfer | `qdrant_model_check`, `qdrant_retry` | `codebase-indexer` server, `compact` server, `memory-bank` server, `qdrant_code_index_marker`, `qdrant_index_prep` |
| `memory_events_lib` | Writes `memory-events.db` | `metrics_lib`, `runway_defaults` | `memory-bank` server, `tools/memory_bank_report.py` |
| `memory_bank_report_lib` | Read-only report over `memory-events.db` | `runway_defaults` | `tools/memory_bank_report.py` |
| `metrics_lib` | The shared metrics store | `runway_defaults` | `analytics` server, `tools/autowork_cost.py`, `tools/backfill_pr_rounds.py`, `tools/capture_pr_rounds.py`, `tools/pr_round_report.py`, `tools/record_pr_rounds.py`, `memory_events_lib`, `pr_round_backfill_lib`, `pr_round_capture_lib`, `pr_round_record_lib`, `reviewer_db_lib`\* |

## Savings, sessions and transcripts

| Library | What it does | Imports | Imported by |
|---|---|---|---|
| `savings_ledger` | The per-session savings ledger and `savings.db` | `model_pricing`, `runway_defaults`, `session_id_lib`, `transcript_attribution_lib` | `analytics` server, `local-compress` server, `hooks/compress_output.py`, `hooks/session_end_savings.py`, `pr_round_record_lib`, `reviewer_db_lib`\* |
| `session_id_lib` | The ways to get or approximate a session id | none | `memory-bank` server, `hooks/record_session_id.py`, `reviewer_db_lib`\*, `savings_ledger` |
| `cache_db` | Opens the disposable cache database | none | `hooks/redirect_webfetch_to_fetch_url.py`\*, `model_pricing`, `qdrant_collection_hints` |
| `transcript_context_lib` | Reads a session transcript | `runway_defaults` | `tools/context_breakdown.py`, `tools/measure_startup_context.py`, `autowork_cost_lib`, `context_breakdown_lib`, `pr_round_backfill_lib`, `pr_round_cost_lib`, `pr_round_record_lib`, `transcript_attribution_lib` |
| `transcript_attribution_lib` | Joins compression events to the model and turn | `transcript_context_lib` | `savings_ledger` |
| `model_pricing` | Model rates read from Anthropic's pricing page, their cache and the comparison between models | `cache_db`, `runway_defaults` | `savings_ledger` |
| `context_breakdown_lib` | Itemizes a subagent transcript's context | `transcript_context_lib` | `tools/context_breakdown.py` |
| `autowork_cost_lib` | Cost of a ticket from subagent transcripts | `transcript_context_lib` | `tools/autowork_cost.py`, `tools/context_breakdown.py`, `pr_round_backfill_lib` |

## Pull-request review rounds

| Library | What it does | Imports | Imported by |
|---|---|---|---|
| `pr_round_cost_lib` | Reads the review rounds of a pull request from a transcript | `runway_defaults`, `transcript_context_lib` | `pr_round_backfill_lib`, `pr_round_capture_lib`, `pr_round_record_lib` |
| `pr_round_record_lib` | Stores review rounds in the metrics store | `metrics_lib`, `pr_round_cost_lib`, `runway_defaults`, `savings_ledger`, `transcript_context_lib` | `tools/backfill_pr_rounds.py`, `tools/capture_pr_rounds.py`, `tools/record_pr_rounds.py`, `pr_round_backfill_lib`, `pr_round_capture_lib` |
| `pr_round_capture_lib` | Records one session's rounds when it ends | `metrics_lib`, `pr_round_backfill_lib`, `pr_round_cost_lib`, `pr_round_record_lib`, `runway_defaults` | `hooks/session_end_pr_rounds.py`, `tools/capture_pr_rounds.py` |
| `pr_round_backfill_lib` | Records rounds from older transcripts | `autowork_cost_lib`, `metrics_lib`, `pr_round_cost_lib`, `pr_round_record_lib`, `runway_defaults`, `transcript_context_lib` | `tools/backfill_pr_rounds.py`, `pr_round_capture_lib` |
| `pr_round_report_lib` | Read-only report over the stored rounds | none | `tools/pr_round_report.py` |
| `copilot_review_poll_lib` | Bounded wait for a Copilot review of one commit | none | `tools/poll_copilot_review.py` |

## Codebase reviewer

| Library | What it does | Imports | Imported by |
|---|---|---|---|
| `codebase_reviewer_config_lib` | Settings and the reviewers file | none | `codebase-reviewer` server, `classifier_reviewer_lib`, `codebase_reviewer_memory_lib`, `codebase_reviewer_models_lib`, `codebase_reviewer_pipeline_lib`, `codebase_reviewer_recover_lib`, `doctor_lib`, `reasoning_reviewer_lib`, `reviewer_files_lib`, `reviewer_native_tools_lib`, `reviewer_orchestrator_lib`, `reviewer_scheduler_lib`, `verifier_reviewer_lib` |
| `reviewer_orchestrator_lib` | A review as steps over one run | `classifier_reviewer_lib`, `codebase_reviewer_config_lib`, `lmstudio_model_loader_lib`, `reasoning_reviewer_lib`, `reviewer_db_lib`, `reviewer_files_lib`, `reviewer_tools_lib`, `reviewer_understand_lib`, `verifier_reviewer_lib` | `codebase-reviewer` server |
| `reviewer_scheduler_lib` | Which reviewers run when, and model loading | `codebase_reviewer_config_lib`, `lmstudio_model_loader_lib`, `reviewer_db_lib` | `codebase-reviewer` server, `classifier_reviewer_lib`, `codebase_reviewer_memory_lib`, `reasoning_reviewer_lib`, `verifier_reviewer_lib` |
| `reasoning_reviewer_lib` | The reasoning stage | `codebase_reviewer_config_lib`, `credential_redaction_lib`, `lmstudio_model_loader_lib`, `openai_lib`, `reply_translator_lib`, `reviewer_db_lib`, `reviewer_native_tools_lib`, `reviewer_scheduler_lib` | `codebase-reviewer` server, `classifier_reviewer_lib`, `codebase_reviewer_combine_lib`, `codebase_reviewer_recover_lib`, `reviewer_context_lib`, `reviewer_files_lib`, `reviewer_orchestrator_lib`, `reviewer_tools_lib`, `verifier_reviewer_lib` |
| `verifier_reviewer_lib` | Grounding and the verifier stage | `codebase_reviewer_config_lib`, `credential_redaction_lib`, `lmstudio_model_loader_lib`, `openai_lib`, `reasoning_reviewer_lib`, `reviewer_db_lib`, `reviewer_native_tools_lib`, `reviewer_scheduler_lib` | `classifier_reviewer_lib`, `codebase_reviewer_combine_lib`, `reviewer_files_lib`, `reviewer_orchestrator_lib` |
| `classifier_reviewer_lib` | The classifier stage | `codebase_reviewer_config_lib`, `credential_redaction_lib`, `lmstudio_model_loader_lib`, `openai_lib`, `reasoning_reviewer_lib`, `reviewer_db_lib`, `reviewer_scheduler_lib`, `verifier_reviewer_lib` | `codebase_reviewer_combine_lib`, `codebase_reviewer_recover_lib`, `reviewer_files_lib`, `reviewer_orchestrator_lib` |
| `reviewer_answers_lib` | Checks and keeps the answers a stage's model records | `runway_defaults` | `reviewer_files_lib`, `reviewer_native_tools_lib`, `reviewer_understand_lib`, `reviewer_understand_merge_lib` |
| `reviewer_native_tools_lib` | Native tool calls for a reviewer | `codebase_reviewer_config_lib`, `openai_lib`, `reviewer_answers_lib`, `runway_defaults` | `codebase_reviewer_recover_lib`, `reasoning_reviewer_lib`, `reviewer_understand_lib`, `verifier_reviewer_lib` |
| `reviewer_understand_lib` | The understand stage: four questions about a change, answered with lookups | `codebase_reviewer_config_lib`, `credential_redaction_lib`, `lmstudio_model_loader_lib`, `openai_lib`, `reasoning_reviewer_lib`, `reviewer_answers_lib`, `reviewer_db_lib`, `reviewer_native_tools_lib`, `reviewer_scheduler_lib`, `reviewer_understand_merge_lib`, `runway_defaults` | `codebase-reviewer` server, `codebase_reviewer_combine_lib`, `reviewer_files_lib`, `reviewer_orchestrator_lib`, `reviewer_understand_merge_lib` |
| `pi_session_lib` | Reads a review config, and runs one review in Pi in a container, with caps | `codebase_reviewer_config_lib`, `pi_relay`, `reasoning_reviewer_lib`\*, `reviewer_context_lib`\*, `reviewer_db_lib`\*, `reviewer_files_lib`\*, `runway_defaults` | `codebase_reviewer_control_lib`, `codebase_reviewer_recover_lib` |
| `pi_relay` | Between a Pi session's container and LM Studio: records each request and reply, stops one that goes in circles | none | `codebase_reviewer_recover_lib`, `pi_session_lib` |
| `codebase_reviewer_planner_lib` | Which models to load and unload, and when | none | `codebase_reviewer_memory_lib`, `codebase_reviewer_models_lib` |
| `codebase_reviewer_memory_lib` | What a run needs loaded, memory estimates and the budget | `codebase_reviewer_config_lib`, `codebase_reviewer_planner_lib`, `credential_redaction_lib`, `lmstudio_model_loader_lib`, `reviewer_db_lib`, `reviewer_scheduler_lib` | `codebase_reviewer_control_lib`, `codebase_reviewer_models_lib`, `codebase_reviewer_pipeline_lib` |
| `codebase_reviewer_models_lib` | Carries a load plan out in LM Studio, and checks each model | `codebase_reviewer_config_lib`, `codebase_reviewer_memory_lib`, `codebase_reviewer_planner_lib`, `credential_redaction_lib`, `lmstudio_client`\*, `lmstudio_model_loader_lib`, `openai_lib`\*, `runway_defaults` | `codebase_reviewer_control_lib`, `codebase_reviewer_pipeline_lib` |
| `codebase_reviewer_combine_lib` | Judges each session and merges one stage's results | `classifier_reviewer_lib`, `reasoning_reviewer_lib`, `reviewer_files_lib`, `reviewer_understand_lib`, `reviewer_understand_merge_lib`, `runway_defaults`, `verifier_reviewer_lib` | `codebase_reviewer_pipeline_lib` |
| `codebase_reviewer_pipeline_lib` | Runs a review's sessions in order and passes findings between stages | `codebase_reviewer_combine_lib`, `codebase_reviewer_config_lib`, `codebase_reviewer_memory_lib`, `codebase_reviewer_models_lib`, `reviewer_files_lib`, `runway_defaults` | `codebase_reviewer_control_lib`, `codebase_reviewer_recover_lib` |
| `codebase_reviewer_control_lib` | One run per machine: its folder and state, stopping it, and when the database may be read | `codebase_reviewer_memory_lib`, `codebase_reviewer_models_lib`, `codebase_reviewer_pipeline_lib`, `codebase_reviewer_recover_lib`, `pi_session_lib` | none yet: only `harness/` uses it |
| `codebase_reviewer_recover_lib` | Adds a killed session's requests to the database | `classifier_reviewer_lib`, `codebase_reviewer_config_lib`, `codebase_reviewer_pipeline_lib`, `openai_lib`, `pi_relay`, `pi_session_lib`, `reasoning_reviewer_lib`, `reviewer_db_lib`, `reviewer_native_tools_lib` | `codebase_reviewer_control_lib` |
| `reviewer_understand_merge_lib` | Merges what two understand reviewers understood | `reviewer_answers_lib`, `reviewer_understand_lib` | `codebase_reviewer_combine_lib`, `reviewer_understand_lib` |
| `reviewer_tools_lib` | The tools a reviewer's lookups run | `reasoning_reviewer_lib`, `runway_defaults` | `codebase-reviewer` server, `reviewer_context_lib`, `reviewer_orchestrator_lib` |
| `reviewer_files_lib` | The findings and results files | `classifier_reviewer_lib`, `codebase_reviewer_config_lib`, `reasoning_reviewer_lib`, `reviewer_answers_lib`, `reviewer_understand_lib`, `verifier_reviewer_lib` | `codebase-reviewer` server, `codebase_reviewer_combine_lib`, `codebase_reviewer_pipeline_lib`, `reviewer_context_lib`, `reviewer_orchestrator_lib` |
| `reviewer_context_lib` | What a review is told about a change besides its diff | `reasoning_reviewer_lib`, `reviewer_files_lib`, `reviewer_tools_lib` | `codebase-reviewer` server |
| `reply_translator_lib` | Runs a reviewer's `translator` script | none | `reasoning_reviewer_lib` |
| `reviewer_db_lib` | Writes `codebase-reviewer.db` and the run logs | `metrics_lib`\*, `savings_ledger`\*, `session_id_lib`\* | `codebase-reviewer` server, `classifier_reviewer_lib`, `codebase_reviewer_memory_lib`, `codebase_reviewer_recover_lib`, `reasoning_reviewer_lib`, `reviewer_orchestrator_lib`, `reviewer_report_lib`, `reviewer_scheduler_lib`, `verifier_reviewer_lib` |
| `reviewer_report_lib` | Reads `codebase-reviewer.db` | `reviewer_db_lib` | `codebase-reviewer` server, `tools/codebase_reviewer_report.py` |

## Setup and diagnostics

| Library | What it does | Imports | Imported by |
|---|---|---|---|
| `setup_project_lib` | Writes a project's `.mcp.json`, `settings.json` and `CLAUDE.md` | `runway_defaults` | `tools/setup_project.py`, `doctor_lib`, `upgrade_lib` |
| `upgrade_lib` | Migrates an already configured project | `qdrant_ingest_lib`, `runway_defaults`, `setup_project_lib` | `tools/setup_project.py` |
| `doctor_lib` | Checks a project's configuration | `codebase_reviewer_config_lib`, `lmstudio_model_loader_lib`, `runway_defaults`, `setup_project_lib` | `tools/doctor.py` |
| `version_lib` | The version the CLIs report | none | `tools/doctor.py`, `tools/ingest_to_qdrant.py`, `tools/setup_project.py` |
| `mcp_tool_introspect` | Counts a server's tools and schema size | none | `codebase-indexer` server, `memory-bank` server, `tools/report_tool_counts.py` |
| `runway_defaults` | The LM Studio and Qdrant URLs, embedding model and memory-bank collection defaults, plus the environment variable names, file names, `mcpServers` key, server names, UTC timestamp format and the codebase reviewer's own tool definitions that files must agree on, written once | none | the codebase-indexer, codebase-reviewer, compact, local-compress and memory-bank servers, `tools/`, `harness/`, `codebase_reviewer_combine_lib`, `codebase_reviewer_models_lib`, `codebase_reviewer_pipeline_lib`, `doctor_lib`, `lmstudio_client`, `memory_bank_report_lib`, `memory_events_lib`, `metrics_lib`, `pr_round_backfill_lib`, `pr_round_capture_lib`, `pr_round_cost_lib`, `pr_round_record_lib`, `qdrant_ingest_lib`, `reviewer_answers_lib`, `reviewer_native_tools_lib`, `reviewer_tools_lib`, `reviewer_understand_lib`, `savings_ledger`, `setup_project_lib`, `transcript_context_lib`, `upgrade_lib` |
