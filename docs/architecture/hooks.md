# Hooks

One section per script in `hooks/`. Claude Code starts a new process for each event, as registered in the project's `.claude/settings.json`; the registrations that `claude-runway-setup init` writes come from `templates/settings.json.template`. A hook reads the event as JSON on stdin. It has no `env` block, so it sees only your shell environment. What each hook does for you is described in [Skills and hooks](../skills-and-hooks.md#the-hooks-this-toolkit-ships).

Every hook fails open: when it cannot do its job, it leaves Claude Code's behaviour as it was. Each one also accepts `TOOLS_REPO_DIR`, an extra folder to import `libs/` from.

| Hook | Event | Matcher | Written when |
|---|---|---|---|
| `compress_output.py` | `PostToolUse` | listed below | local compression is set up |
| `redirect_webfetch_to_fetch_url.py` | `PreToolUse` | `WebFetch` | local compression is set up |
| `record_session_id.py` | `SessionStart`, `SessionEnd` | none | hooks are not skipped |
| `session_end_savings.py` | `SessionEnd` | none | local compression is set up |
| `session_end_pr_rounds.py` | `SessionEnd` | none | hooks are not skipped |

## compress_output.py

Script: `hooks/compress_output.py`. Event: `PostToolUse`. Matcher:

```
Bash|Grep|WebFetch|Glob|WebSearch|mcp__local-compress__.*|mcp__compact__(?:compact_store|compact_find|compact_prune)$|mcp__github__(?:search_code|search_issues|search_repositories|search_users|list_issues|list_pull_requests|list_commits|get_issue|get_pull_request|get_pull_request_comments|get_pull_request_reviews|get_pull_request_status|add_issue_comment|create_pull_request_review)$
```

It replaces large tool output with a summary, unwraps the savings envelope that `local-compress` returns, and logs savings events when tracking is on. [Exactness-critical commands](../skills-and-hooks.md#exactness-critical-commands-bash-only) are left as they are.

Libraries: `lmstudio_client`, `local_compress_lib`, `savings_envelope_lib`, `savings_ledger`.

Environment: `CLAUDE_RUNWAY_COMPRESS_THRESHOLD_CHARS`, `CLAUDE_RUNWAY_EXTRA_EXACT_PATTERNS`, `CLAUDE_RUNWAY_LMSTUDIO_URL`, `CLAUDE_RUNWAY_LMSTUDIO_MODEL`, `CLAUDE_RUNWAY_LMSTUDIO_TIMEOUT_SECONDS`, `CLAUDE_RUNWAY_TRACK_SAVINGS`, `CLAUDE_RUNWAY_SAVINGS_DB`, `HOOK_DEBUG_LOG`.

When it cannot do its job:

- The compression libraries cannot be imported: it says why on stderr and exits, changing nothing.
- `savings_ledger` cannot be imported: it compresses without logging.
- The event on stdin is not valid JSON: it exits, changing nothing.
- The model request fails, or something else raises: the output stays as it was, and a note tells Claude why.
- Writing a savings event fails: the error is ignored.

## redirect_webfetch_to_fetch_url.py

Script: `hooks/redirect_webfetch_to_fetch_url.py`. Event: `PreToolUse`. Matcher: `WebFetch`.

It denies `WebFetch` and tells Claude to call `fetch_url`, while LM Studio is reachable and a model can be chosen. It keeps a SHA-256 digest of each denied URL in `cache.db`, and lets one retry of that URL through within the time limit.

It never denies a call made inside a subagent (the event carries `agent_id`). The hook cannot see a subagent's tools, and the built-in `web-fetch` agent has only `WebFetch`, so a denial leaves it with no way to read the page. Only the main session is redirected.

Libraries: `local_compress_lib`, `cache_db`.

Environment: `CLAUDE_RUNWAY_LMSTUDIO_URL`, `CLAUDE_RUNWAY_LMSTUDIO_MODEL`, `CLAUDE_RUNWAY_WEBFETCH_FAILED_URL_TTL`, `CLAUDE_RUNWAY_CACHE_DB`, `HOOK_DEBUG_LOG`.

When it cannot do its job, `WebFetch` is allowed: the libraries cannot be imported, the event is not valid JSON, LM Studio does not answer within 2 seconds, no single model can be chosen, an old variable name is set without its new one, or the denied URL cannot be recorded.

## record_session_id.py

Script: `hooks/record_session_id.py`. Events: `SessionStart` and `SessionEnd`, no matcher.

On start it writes a marker file for the session, which other code reads to find the live session's id, and now and then removes stale markers. On end it removes the session's own marker.

Libraries: `session_id_lib`.

Environment: `CLAUDE_RUNWAY_SESSION_MARKER_TTL_HOURS`.

When it cannot do its job (an import fails, the event is not valid JSON, or something raises), it exits silently.

## session_end_savings.py

Script: `hooks/session_end_savings.py`. Event: `SessionEnd`, no matcher.

When savings tracking is on, it rolls the session's savings events into `savings.db`, picks up the ledgers of sessions that never ended, and shows a summary when something was compressed.

Libraries: `savings_ledger`.

Environment: `CLAUDE_RUNWAY_TRACK_SAVINGS`, `CLAUDE_RUNWAY_SAVINGS_DB`, `CLAUDE_RUNWAY_PARSE_TRANSCRIPT_TOKENS`, `CLAUDE_RUNWAY_SESSION_MARKER_TTL_HOURS`.

When it cannot do its job (tracking is off, an import fails, the event is not valid JSON, or the database cannot be written), it exits without a message.

## session_end_pr_rounds.py

Script: `hooks/session_end_pr_rounds.py`. Event: `SessionEnd`, no matcher.

It does nothing unless `CLAUDE_RUNWAY_CAPTURE_PR_ROUNDS` is on. Then it starts `tools/capture_pr_rounds.py` as a detached process, which records the session's pull-request review rounds in `metrics.db`, and returns at once. See [capturing the rounds](../metrics.md#capturing-the-rounds-when-a-session-ends-hookssession_end_pr_roundspy).

Libraries: `pr_round_capture_lib`.

Environment: `CLAUDE_RUNWAY_CAPTURE_PR_ROUNDS`. The process it starts also reads `CLAUDE_RUNWAY_METRICS_DB`.

When it cannot do its job, it exits without failing the session end. A missing transcript, a session folder that is gone or a worker that will not start is noted in `pr-round-capture.log`, next to `metrics.db`.
