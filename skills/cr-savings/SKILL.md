---
name: cr-savings
description: "Show the opt-in savings tracker: exact characters before and after local compression this session, percent reduction, and project history (detail and trend views)."
---

# Skill: cr-savings

Show the opt-in ClaudeRunway savings tracker: the exact characters before and after local compression this session, and the percent reduction, plus this project's history. This includes both the `local-compress` MCP server's tools (`compress_file`, `compress_command_output`, `fetch_url`) and the `compress_output.py` hook's own compressions of Bash/Grep/Glob/WebFetch/WebSearch output — both contribute to the same session total.

Optional argument: `detail` (e.g. `/cr-savings detail`), `trend` (e.g. `/cr-savings trend`, `/cr-savings trend day`). Omit it for the simple view.

**Which tools this uses:** the simple view calls `savings_summary`, `/cr-savings detail` calls `savings_detail`, and `/cr-savings trend` calls `savings_trend`. All three come from the opt-in `analytics` MCP server, not from `local-compress`. That server exists only when the project's `.mcp.json` has an `analytics` block (`setup_project.py init --track-savings` writes it; `upgrade` adds it to a project that already tracks savings). Recording does not depend on it: the `local-compress` server and the hooks log savings events either way, so a project without the block still records and still gets the `SessionEnd` summary; only this skill's views are missing. Shared metrics (`autowork`, `memory-bank`) are a different store, read through `/cr-metrics`.

**Important — this is an observation, not a benchmark.** The character counts are exact, but the counterfactual ("what would this have cost without compression") is observed live, not measured in a controlled A/B run (a rigorous measurement would run the same task twice, with and without compression); this skill reports what was observed in real time. Don't present the two as equivalent, and don't convert the character counts into tokens yourself: a token count depends on the model's vocabulary, which isn't public. The one exception is the per-model block (shown when `CLAUDE_RUNWAY_PARSE_TRANSCRIPT_TOKENS=1` is set), which lists exact characters before and after per model plus a token figure the tracker itself labels as *derived* (with the chars-per-token and sample count it came from). Relay that line with its label intact; it is not a measurement.

## When to use

Run this any time you want to check how much local compression has saved this session, or how this project trends over time. Requires `CLAUDE_RUNWAY_TRACK_SAVINGS` (accepted values: `1`, `true`, or `yes`, case-insensitive) to be set in **both** `.mcp.json`'s `local-compress` and `analytics` env blocks **and** exported in the shell environment that launches `claude` (hook entries in `.claude/settings.json` have no `env` field of their own, so they only ever see what the shell already has) — if it's off, the tools will say so.

## Steps

1. **Determine the view**: if the argument is `detail`, use the detail view; if the argument is `trend` (optionally followed by `day` or `week`), use the trend view; otherwise use the simple view.

2. **Simple view** (no argument): call the `savings_summary` MCP tool (from the `analytics` server) with no arguments — it defaults `project` to the current working directory's folder name. Print its return value to the user verbatim (it's pre-formatted text, not something to summarize or reformat).

3. **Detail view** (`detail` argument): call the `savings_detail` MCP tool the same way. Print its return value verbatim.

4. **Trend view** (`trend` argument): call the `savings_trend` MCP tool. If the user also supplied `day` or `week` after `trend`, pass that as the `bucket` parameter; otherwise the tool defaults to weekly buckets. Print its return value verbatim. Example: `/cr-savings trend day` calls `savings_trend(bucket="day")`.

5. **If the tool reports tracking is off**: relay that message plainly — don't try to work around it or guess a number. Tell the user both places `CLAUDE_RUNWAY_TRACK_SAVINGS=1` needs to be set: their project's `.mcp.json` (the `local-compress` and `analytics` env blocks), and exported in the shell environment that launches `claude` (not `.claude/settings.json` — hook entries there have no `env` field of their own).

6. **If the savings tool is not available** (the call fails because no such tool is connected): the project has no `analytics` server. That is not "no savings": say the views need it, and tell the user `setup_project.py init --track-savings` writes it (or `setup_project.py upgrade` adds it to a project that already tracks savings) and that Claude Code must be restarted afterwards.

7. **If the tool reports no session data yet**: this is normal at the very start of a session, or in a project where nothing has been compressed yet. Don't treat it as an error — just relay what it says.

## Notes

- This is read-only — it never writes, modifies, or deletes anything. (The perpetual SQLite rollup happens automatically at session end via a separate hook, not through this skill.)
- Only local-compression events are credited toward the headline figures. Qdrant/`cb_indexer_find_repo` activity is intentionally never counted here — its counterfactual (what Grep+Read would have cost) isn't observable, so crediting it would be a guess dressed up as a measurement.
- The per-model block (`detail` view, and the session-end summary) needs a transcript, so the detail view shows the most recent finished session's split, not the one in progress. An `unattributed` row holds events that could not be matched to a transcript turn.
- The "Tokens Anthropic processed" block (transcript opt-in) splits those tokens by model, and the `detail` view adds Anthropic's per-token API rates (read from its pricing page, with the date) with what the same tokens would cost on each other model, as a ratio. Relay the ratios as ratios: never multiply tokens by a rate into a session or daily cost, since a subscription is not billed per token and an API account may have its own terms.
- `fetch_url` calls are logged but never credited — its honest counterfactual is WebFetch's own already-compressed summary, which isn't observed. The tool's output will show fetch_url call counts separately from the credited savings figure.
