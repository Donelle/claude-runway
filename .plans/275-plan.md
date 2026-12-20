# Plan: #275 — Move shared environment variable names and plain values into libs/runway_defaults.py

## Goal
Write each name or value that two or more files must agree on once, in `libs/runway_defaults.py`, import it everywhere else, and make the guard test fail if a copy reappears. No behaviour change.

## What's already known (from the issue, checked at `main` 53e5b51; re-count before editing)
- `CLAUDE_RUNWAY_TRACK_SAVINGS` in code: `savings_ledger.py:65`, `setup_project_lib.py:514,528,760`, `upgrade_lib.py:932,2445`. Also read in `doctor_lib.py` (own table, lines 88/109/145). The rest are docstrings/messages (prose, left alone).
- `MEMORY_BANK_FOLLOW_REPOS` in code: `setup_project_lib.py:496,653`, `memory_bank_mcp_server.py:91`.
- `HOOK_DEBUG_LOG`: `hooks/compress_output.py:798`, `hooks/redirect_webfetch_to_fetch_url.py:302`. Hooks fail open on `ImportError` of `libs/`.
- `TOOLS_REPO_DIR`: bootstrap for five hooks; cannot move.
- Plain values: `"settings.json"`, `".mcp.json"` (doctor/setup/upgrade libs + `tools/setup_project.py`); `"mcpServers"` (also `pi_driver.py`, two servers); time format `"%Y-%m-%dT%H:%M:%SZ"` in 7 libs; server names `local-compress`, `codebase-indexer`, `codebase-reviewer`.
- `GIT_TIMEOUT_SECONDS`, `/api/v0/models`, LM Studio setting names: out of scope.

## Approach
Classification first (recorded in the PR body), then one commit per group, each: add constant, replace code uses, extend guard.

1. **Classify.** Move only a value spelled by two or more files that must agree: written by setup/upgrade into a generated config and read by a server/hook/doctor. Leave values that only match.
2. **Env var names (one commit each):** `CLAUDE_RUNWAY_TRACK_SAVINGS` → `TRACK_SAVINGS_ENV`; `MEMORY_BANK_FOLLOW_REPOS` → `MEMORY_BANK_FOLLOW_REPOS_ENV`. Doctor's own table also imports the first.
3. **`HOOK_DEBUG_LOG`: stays literal in both hooks** (recommended answer to the open question; a hook importing `runway_defaults` would be unavailable exactly when its fail-open path runs). Stated in the PR; no guard entry for it.
4. **Plain values (one commit per group):** file names `settings.json`/`.mcp.json`; `mcpServers`; the time format; server names (`local-compress`, `codebase-indexer`, `codebase-reviewer`) — only where two or more files spell them in code, per the "move only what two files spell out" recommendation. Server names that appear only as prose or in `report_tool_counts` display labels are left, and the classification table in the PR says which.
5. **Guard test:** add each moved literal to `MOVED_LITERALS` (same rules: module docstrings excepted, no file allow-list). Patterns match the quoted code form (e.g. `["']CLAUDE_RUNWAY_TRACK_SAVINGS["']`) so prose in comments/messages isn't flagged. Add a drift check that the names `build_mcp_servers` writes into the generated `.mcp.json` equal the constants.
6. **Hooks:** no hook is changed to import, so "fails open" holds trivially; verify by running each of the two `HOOK_DEBUG_LOG` hooks once with `libs/` removed from the path to confirm the existing message (no code change expected).
7. **Docs:** update the `runway_defaults` row in `docs/files.md`, and the `runway_defaults` row plus the imports columns in `docs/architecture/libraries.md` and `servers.md` for each module that newly imports it (`savings_ledger`, `memory_bank_mcp_server`, and the libs touched by the plain-value groups).

## Acceptance mapping
- Defined once + guard fails on retype → steps 2, 4, 5.
- No behaviour change: capture `init --dry-run` and `upgrade --dry-run` output on a scratch project before and after and diff; `doctor` still doesn't import `local_compress_lib`/`savings_ledger` (existing isolation test; `runway_defaults` stays stdlib-only).
- Hooks fail open → step 6 (unchanged hooks).
- Tests, ruff, Pyright pass; `docs/files.md` updated → step 7.

## Open questions (for you at this gate)
1. Leave `HOOK_DEBUG_LOG` literals in the hooks (recommended)?
2. Server names: move only those spelled in code by 2+ files (recommended), or skip server names entirely, since they are also JSON keys in `templates/mcp.json.template` that a Python constant can't cover?
3. Time format: one constant (e.g. `UTC_TIMESTAMP_FORMAT`) across the 7 libs. Confirm they all use it as a `strftime` format meaning the same thing, which I'll verify during classification.

## Files
- Modify: `libs/runway_defaults.py`, `libs/savings_ledger.py`, `libs/setup_project_lib.py`, `libs/upgrade_lib.py`, `libs/doctor_lib.py`, `mcpservers/memory_bank_mcp_server.py`, `tools/setup_project.py`, the 7 time-format libs, `mcpservers/{codebase_indexer,compress}_mcp_server.py` and `harness/pi/pi_driver.py` (for `mcpServers`, if classified shared), `tests/test_runway_defaults.py`, `docs/files.md`, `docs/architecture/libraries.md`, `docs/architecture/servers.md`.

## Test strategy
stdlib `unittest`, no network. Extend `tests/test_runway_defaults.py` (guard patterns, drift check against `build_mcp_servers`, constants' values equal the old literals). Existing suite covers behaviour; plus the before/after dry-run diff and ruff + Pyright per the skill.
