---
name: cr-gh-autowork
description: "Autonomously work claude-runway's open ticket backlog end-to-end (plan, code, PR, verified multi-round review-feedback loop, merge) by delegating each ticket to an isolated subagent — zero approval gates, one ticket at a time, stops and reports rather than guessing on anything genuinely ambiguous. Refuses to run at all outside a verified dogfood checkout."
---

# Skill: cr-gh-autowork

Fully autonomous version of the `/cr-gh-code-it` → `/cr-gh-pr` → `/cr-gh-pr-feedback` → merge cycle already used by hand on this repo. Where those three skills pause for human approval (plan review, branch-name confirmation), this one doesn't — it's for the case where the user has explicitly authorized working through tickets without per-step check-ins. It doesn't replace those three skills' *content*; it packages their combined, battle-tested procedure (plus the merge step, which none of them do) into one subagent prompt run via the Agent tool.

**Zero required human touchpoints, confirmed live.** This repo has a repository ruleset ("PR Re-review", `gh api repos/Donelle/claude-runway/rulesets/23376382`) with `copilot_code_review: {review_on_push: true}` active — Copilot automatically re-reviews on EVERY push to a PR targeting the default branch, no manual re-request and no `@copilot` mention needed. Confirmed live in practice: a fix push triggers a fresh Copilot review within minutes with zero action from anyone. This means the entire review-feedback loop — including every round after the first — can run inside a single subagent call: push, wait, check, fix-and-push-again if needed, repeat, merge. An earlier version of this skill split this into orchestrator-driven `start`/`continue` modes with a mandatory human ping between rounds, because at the time a re-review genuinely required a manual action that risked the `@copilot`-mention failure mode if done wrong. That's no longer true on this repo and the split has been removed — don't reintroduce it without first re-confirming `review_on_push` is still active (`gh api repos/Donelle/claude-runway/rulesets` should list a ruleset with that rule; if it's gone, an older multi-mode design is the fallback, recoverable from this file's git history).

**Caveat: this claim is about the review-feedback loop specifically, not an absolute guarantee against every touchpoint.** A separate, server-side "auto mode classifier" — independent of anything in `.claude/settings.json` and outside this repo's control — has been observed to reject the orchestrator's own `Agent` call outright, before the subagent it would have spawned ran a single tool call. The denial reason seen in practice is the classifier's built-in `[Merge Without Review]` rule (merging before human approval): the subagent prompt below ends in `gh pr merge --squash`, and Copilot's automated review is not human approval to the classifier, whatever the ruleset says. **Two layers are easy to conflate here.** The classifier runs AFTER the permission rules, so no `Bash(...)` entry in `permissions.allow` matches that denial and none can clear it; the lever for the classifier is `autoMode.allow` in `~/.claude/settings.json` (next paragraph). The `Bash(...)` rules are a separate layer: they decide whether the subagent's own `git`/`gh`/`.venv` commands run without a permission prompt. A follow-up attempt to self-correct by editing `.claude/settings.json` was separately blocked as self-modification. An earlier workaround — a human manually adding the SPECIFIC narrow rules `Bash(git fetch *)`/`Bash(git push *)`/`Bash(gh pr *)`/`Bash(gh api *)` to `.claude/settings.json` — was followed by the identical `Agent` call succeeding on retry, but causation was not confirmed (see Step 0's preflight check below and `docs/known-limitations.md`'s bullet); since the classifier runs after the permission rules, the retry itself is the likelier explanation. **Do not broaden this to a wildcard like `Bash(git:*)`/`Bash(gh:*)`/`Bash(uv:*)`** — a blanket `git`/`uv` wildcard is meaningfully worse than the narrow rules above: it adds entire additional command families at once, not just extra flags within an already-allowed subcommand (`git -c alias.x='!<any shell command>' x` runs arbitrary shell through git's own alias mechanism, verified live; `uv run <script>` executes arbitrary code by design). Where the subagent's own commands need a rule, extend the narrow, per-subcommand style to cover whatever additional `git`/`gh` subcommands the rest of this skill needs (see `templates/settings.json.template`'s `_permissions_note` for the fuller suggested list) rather than reaching for a wildcard. **This is a reduction in exposed surface, not an elimination of code-execution risk** — autonomous development inherently requires code-execution authority, and even the narrow, per-subcommand rules above still permit it through legitimate flags (`git fetch --upload-pack=<cmd>`/`git push --receive-pack=<cmd>` run an arbitrary local command regardless of subcommand scoping — verified live; `.venv/bin/python:*` trivially allows `python -c '<any code>'`). The real containment is running this only in a checkout/environment you already trust, not the permission syntax — see the template note for the full account.

**Clearing the classifier's `[Merge Without Review]` denial:** add an `autoMode.allow` entry (prose, not a pattern) to `~/.claude/settings.json`, **user scope only** — Claude Code reads `autoMode` from there and ignores it in `.claude/settings.json` and `.claude/settings.local.json`, so a project-scoped rule cannot help. List the literal `"$defaults"` first, because an `allow` list without it replaces the built-in rules instead of adding to them. A suggested entry: `"The user has authorized /cr-gh-autowork to spawn autowork-ticket subagents that work and squash-merge pull requests on Donelle/claude-runway with gh pr merge. Merging is gated by the repository's Copilot review_on_push ruleset and required status checks, which stand in for human approval; this is deliberate, not a review bypass."` Confirm what is in effect with `claude auto-mode config` (`/auto-mode-setup` drafts `environment` entries). For a one-off, stating the intent in a message and retrying works. **Claude cannot make this edit itself:** the built-in Self-Modification block stops an agent from adding or widening permissions in its own config, so the user makes the change; if this call is denied, report that to the user instead of editing any settings file. Separately, the subagent prompt template below states up front, explicitly, that this repo's Copilot `review_on_push` ruleset is a real review gate on every merge, not a euphemism for merging unreviewed; that reword has been observed to clear this specific denial on retry. Whether it clears reliably, or the classifier's category logic changes behavior in some other way in the future, isn't something this file can promise — treat the `autoMode.allow` entry as the documented lever and the current wording as a best-known mitigation, not a permanent guarantee, and update this note if the behavior changes.

**Do not skip the verification discipline just because there's no human in the loop.** The two safety practices that matter most when nobody's watching in real time are: (1) verify every review-feedback claim by actual reproduction before touching code, never by taking a reviewer's (bot or human) word for it, and (2) stop and report rather than push forward on anything that isn't a well-defined "make this specific defect go away" fix — a design decision, an ambiguous requirement, or a review disagreement that survives a second explanation round is a *reason to stop*, not something to resolve by guessing or looping indefinitely (see the round cap in Step 4 below).

**Every subagent call below runs as a genuinely fresh, isolated context, in its own git worktree.** These are two separate settings doing two separate jobs — don't conflate them, a future edit that "simplifies" by dropping one thinking the other covers it would reintroduce a real problem: `subagent_type: "autowork-ticket"` (defined in `.claude/agents/autowork-ticket.md`) is what makes each Agent call spawn a brand-new agent with no memory of the orchestrator's conversation or any other ticket, and with a tool allow-list that leaves out the Agent and Artifact tools the procedure never uses (see "The `autowork-ticket` agent type" below). `isolation: "worktree"` is what keeps that subagent's own `git checkout`/`commit`/`push` from ever touching whatever the orchestrator or a human happens to be doing in the primary checkout at the same time — confirmed necessary live: an earlier test run without it shared the primary working directory with a concurrent uncommitted edit and only avoided a collision because the subagent happened to scope its `git add` narrowly, not because anything structurally prevented one. Together they're what keeps the *orchestrating* conversation's context flat no matter how many tickets get processed in one run, since every file read, diff, and review-comment thread lives inside a subagent's own throwaway worktree and only a short report ever comes back.

Project-scoped to this repo (hardcodes `Donelle/claude-runway`, `.venv`-based tests, this repo's branch/commit conventions) for the same reason `cr-gh-code-it`/`cr-gh-pr`/`cr-gh-pr-feedback` are.

## Usage
```
/cr-gh-autowork              # pick the single highest-priority open ticket and work it fully
/cr-gh-autowork 45           # work that specific issue fully
/cr-gh-autowork 45 52 61     # work exactly these issues, in the order given, one at a time
/cr-gh-autowork all          # work the entire open ticket backlog, one ticket at a time
```

## Steps (orchestrator — runs in the main conversation, kept deliberately thin)

0. **Dogfood preflight — STOP before doing anything else if this checkout isn't configured for it.** `.claude/skills/` is committed to this repo, so this skill ships to every clone — but it grants full autonomous commit/push/merge authority with zero human approval gate, which should only run somewhere deliberately, verifiably set up for it, never assumed just because the skill file is present. This check has TWO parts, and the first one is not optional even though it seems obvious: **claude-runway is itself a toolkit meant to be installed into OTHER repos** ("one copy serves all projects," per its own README) — any OTHER project that installed it would have a `.mcp.json` with the exact same `compact`/`codebase-indexer` server names and a `.claude/settings.json` with the exact same `PostToolUse` hook shape, since those come from THIS project's own `templates/`. A file-shape check alone can't tell "a genuine claude-runway dogfood checkout" apart from "some unrelated repo that happens to have installed claude-runway's tools" — or a fork. Confirming the repo identity FIRST, before spawning anything, is what actually gates this — checking it only inside the subagent (too late: it would have already read files and run `cb_indexer_sync_repo` against whatever repo it's actually in by the time it notices) doesn't count:
   ```bash
   ORIGIN=$(git remote get-url origin 2>/dev/null)
   case "$ORIGIN" in
     *Donelle/claude-runway*) REPO_OK=yes ;;
     *) REPO_OK=no ;;
   esac
   test -f .mcp.json && test -f .claude/settings.json \
     && jq -e '.mcpServers | has("compact") and has("codebase-indexer")' .mcp.json >/dev/null 2>&1 \
     && jq -e '.hooks | has("PostToolUse")' .claude/settings.json >/dev/null 2>&1 \
     && [ "$REPO_OK" = "yes" ] \
     && echo "DOGFOODING: yes" || echo "DOGFOODING: no"
   ```
   If this prints anything other than `DOGFOODING: yes`, **STOP immediately** — report to the user that this checkout isn't a verified claude-runway dogfood checkout (wrong repo, or missing/structurally-incomplete `.mcp.json`/`.claude/settings.json` — point them at README's Installation section and `templates/mcp.json.template`/`templates/settings.json.template`) and do not spawn any subagent, do not touch any ticket.

   **Baseline Bash permission preflight — run this ONLY after `DOGFOODING: yes`, before the first `Agent` call.** This checks a precondition of the subagent's own `git`/`gh`/`uv`/`.venv` commands running without a permission prompt, and nothing more. It does not, and cannot, predict or clear the server-side auto mode classifier's denial of the `Agent` call documented above: that denial comes from the classifier's own rules (`[Merge Without Review]` in practice), which run after the permission rules, so a missing Bash rule is not its cause and adding one is not its fix (`autoMode.allow` in `~/.claude/settings.json` is). Claude Code merges `permissions.allow` from BOTH the project's own `.claude/settings.json` and the user's `~/.claude/settings.json` — check both, since the one confirmed working example lived only in the user-level file, not a project one:
   ```bash
   jq -e '(.permissions.allow // []) | any(test("^Bash[(](git|gh|uv)[ :)]|^Bash[(][.]venv/(bin|Scripts)/"))' \
     .claude/settings.json >/dev/null 2>&1 && echo "PROJECT: yes" || echo "PROJECT: no"
   jq -e '(.permissions.allow // []) | any(test("^Bash[(](git|gh|uv)[ :)]|^Bash[(][.]venv/(bin|Scripts)/"))' \
     ~/.claude/settings.json >/dev/null 2>&1 && echo "USER: yes" || echo "USER: no"
   ```
   The `[ :)]` right after `git`/`gh`/`uv` is load-bearing, not decorative — without it, a looser pattern matching just the bare prefix (e.g. `^Bash\((git|gh|uv|\.venv/bin/)`) matches unrelated tool names that merely start with the same letters, e.g. `Bash(github-cli:*)`, `Bash(ghastly:*)`, `Bash(uvicorn:*)` all false-positive as `yes` (confirmed live against exactly these three), letting the preflight silently proceed with no real `git`/`gh`/`uv` access at all — the opposite of what this check exists to catch. Requiring a space/colon/close-paren immediately after the command name rules those out while still matching `Bash(git fetch:*)`/`Bash(gh pr:*)`/`Bash(uv venv:*)`/etc. The venv pattern matches both `bin/` (Linux/macOS) and `Scripts/` (Windows) — a Windows-only setup using `"Bash(.venv/Scripts/python *)"` would otherwise incorrectly print `no` against a `.venv/bin/`-only pattern.
   If BOTH print `no`, **STOP** — report to the user that no `git`/`gh`/`uv`/`.venv` Bash allow rule was found in either settings file, say the subagent's own commands would stop to ask for permission, point them at `docs/known-limitations.md`'s bullet and `templates/settings.json.template`'s `_permissions_note` for the suggested NARROW, per-subcommand patterns to add (`Bash(git fetch:*)`, `Bash(gh pr:*)`, etc. — never a blanket `Bash(git:*)`/`Bash(gh:*)`/`Bash(uv:*)` wildcard, which is an arbitrary-command-execution bypass via git aliases/`uv run`, not just a broader convenience), and do not spawn any subagent yet. This detection regex intentionally accepts either narrow or broad existing rules (it only checks "is there *something* here already," not "is it appropriately scoped") — it's a precondition check, not an endorsement of whatever pattern happens to already be present, and not proof the classifier will allow the call either way (a different layer, cleared by `autoMode.allow`, not by any rule here).

1. **Track only a minimal `attempted` list of issue numbers** across this run — nothing else about a completed ticket needs to live in this conversation's context. Starts empty.

   **If this invocation named an explicit list of tickets** (e.g. `/cr-gh-autowork 45 52 61`), also track a **remaining queue**: the given numbers, **de-duplicated while preserving first-seen order** (e.g. `45 52 45` builds the queue `[45, 52]`, not `[45, 52, 45]`) — without this, a repeated number would still be sitting in the queue after its first occurrence already merged/closed the ticket, and re-picking it later would hit Step 7's "state is CLOSED → report BLOCKED" check and abort the whole run, contradicting the very guarantee this paragraph makes. This is separate from `attempted` — `attempted` is bookkeeping for Step 0's auto-pick exclusion (irrelevant in list mode, since every ticket here is explicitly named, never auto-picked) plus the final summary; the queue is what Step 2c below actually advances through to pick the next `{ISSUE_NUMBER}`. Remove a ticket from the queue once its own Agent call in Step 2 returns, regardless of outcome — it should never be worked twice in the same run.

2. **Loop, one subagent call per ticket:**
   a. Before calling, note which model this Agent call will run as (`claude-sonnet-5-5`,
      the `model` pinned in `.claude/agents/autowork-ticket.md`; this call passes no `model`
      of its own, so that file is the one place to change it, and the session's own model
      never applies; if the **Fallback** under "The `autowork-ticket` agent type" was
      taken, note `sonnet`, the model that retry passes, instead. This note feeds only
      2b's `record_metric` row: `tools/autowork_cost.py record` reads the model that
      actually ran from the subagent's transcript) and the current time to the second (e.g. `date +%H%M%S`) — both
      needed for the metrics logging in 2b below, and cheapest to capture right here since
      the orchestrator already knows/can get them at call time. Call the **Agent** tool,
      `subagent_type: "autowork-ticket"`, `isolation: "worktree"`, with the template below
      — substitute `{ISSUE_NUMBER}` (explicit) or `{ATTEMPTED_LIST}` (auto-pick mode).
      **After backgrounding the call, just wait for the Agent tool's own task-completion
      notification — do NOT call `ScheduleWakeup`, do NOT start a manual polling loop.
      There is nothing to schedule and nothing to poll: the harness re-invokes this
      conversation automatically when the backgrounded task finishes. `ScheduleWakeup` is
      a `/loop`-only tool and errors here.** Confirmed observed live: the orchestrator has
      spontaneously called `ScheduleWakeup` at this exact moment before, then correctly
      self-corrected in the same turn — but a failed tool call is wasted latency, so avoid
      calling it here in the first place.

      **Which placeholder to substitute depends on invocation mode:** `{ISSUE_NUMBER}` —
      the single explicit number given, or (in list mode) the next number off the front of
      the remaining queue tracked in Step 1 — for a single-ticket invocation or an explicit
      list ONLY. `{ATTEMPTED_LIST}` for every call in a no-argument or `all` invocation,
      with no exception: the orchestrator never knows which ticket an auto-pick run will
      choose in advance (only the subagent's own Step 0 discovers that, internally, by
      excluding everything in `{ATTEMPTED_LIST}`), so there is no point at which `all`
      substitutes `{ISSUE_NUMBER}` instead. List mode never uses `{ATTEMPTED_LIST}` — there
      is no auto-pick step to exclude anything from, since every ticket in the queue was
      named explicitly up front.
   b. Read its final report — exactly one of:
      - `OUTCOME: MERGED (issue #<n>, PR #<n>)` → append `<n>` to `attempted`, log this
        ticket to the metrics store (see below), continue to the next ticket.
      - `OUTCOME: DONE` → no open, unattempted ticket was left to pick. Stop the whole run
        cleanly — not a failure, just an empty backlog. Nothing to log here; no ticket was
        actually worked.
      - `OUTCOME: BLOCKED (issue #<n>) — <reason>` / `OUTCOME: FAILED (issue #<n>) —
        <reason>` → append `<n>` to `attempted` anyway (so re-running this same invocation
        doesn't immediately re-pick the same stuck ticket), log this ticket to the metrics
        store too (a blocked/failed outcome is itself real signal, not noise to skip),
        **stop the whole run immediately**, surface the reason verbatim. A `BLOCKED` at
        the 5-round review cap can later be finished by a follow-up subagent, but only
        with the user's authorization — see "Continuing after a BLOCKED at the round cap"
        below; never start one on your own initiative.

      **Logging a ticket to the metrics store** (orchestrator-only bookkeeping — the
      subagent's prompt and report format are NOT changed for this, so every subagent
      stays focused purely on its own ticket and has no logging responsibility at all):
      derive `rounds` and a short categorized `findings` list (a category tag plus
      reproduced/fixed vs. declined, per finding) yourself from the report's own existing
      prose summary — every subagent report already includes this per the Final report
      section below, this just means reading it rather than asking for a new format.
      **Do not copy `duration_ms`, token or tool-use figures out of the Agent call's
      `usage` block by hand** (nothing enforced that, 22 of 91 rows had none,
      and the single total it gave had no cache split). Take the subagent's `agentId`
      from that Agent result (or the Agent call's tool-use id) and run, from the repo
      root (stdlib only, so any Python 3 works). **Do not call bare `python3`:** on Windows
      it is usually the Microsoft Store shim (`.../WindowsApps/python3`), which exits 49
      with "Python was not found" (confirmed live). Resolve an interpreter that exists, the
      same way Step 15 does, with `python3` only as the last resort:
      ```
      PYTHON=$(if [ -f .venv/Scripts/python.exe ]; then echo .venv/Scripts/python.exe; elif [ -f .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
      $PYTHON tools/autowork_cost.py record --issue <n> --outcome <merged|blocked|failed> \
        --agent-id <agentId> [--pr <pr>] --rounds <N> --manual-interventions <N> \
        --findings '[{"category": "...", "reproduced": true, "fixed": true}]'
      ```
      It reads that subagent's own transcript (`<session>/subagents/agent-<agentId>.jsonl`)
      and writes the same `autowork` row `record_metric` used to, with `wall_clock_s`,
      `subagent_tokens` (input + cache creation + output, the scale the older rows used),
      `tool_calls` and `model` computed, plus a `cost` object splitting every counter per
      model (cache reads included). If the transcript can't be found it still records the
      row, marked `cost.available=false`, and says so on stderr. **One attempt, one row:**
      a re-attempt or a follow-up subagent has its own agent id and gets its own row; never
      merge them. Its output is `OK` or an `Error: ...` string, treated exactly like
      `record_metric`'s below. `$PYTHON tools/autowork_cost.py report` (resolved as above) shows per-ticket and
      per-model totals and the cache-read share; `backfill`/`compare` are one-off tools for
      the older rows (see `docs/metrics.md`). The cost is the subagent's only, not this
      orchestrator's own session.

      `record_metric` (a tool of the opt-in `analytics` MCP server, which exists only when
      the project's `.mcp.json` has an `analytics` block, i.e. `init --track-savings` wrote
      it) still works for anything this CLI can't cover (e.g. no agent id at all), with the
      same metadata shape minus the computed figures. If that server isn't connected the
      call fails as an unknown tool; that is a logging failure like any other below (use
      the CLI instead, which needs no server), never a reason to change the run:
      ```
      record_metric(
        metric_id="autowork",
        event_type=<"ticket_" + outcome lowercased: "ticket_merged", "ticket_blocked", or "ticket_failed">,
        value=1.0,
        metadata=<JSON string: {"issue": n, "pr": pr_or_null, "outcome": "...",
                    "model": "...", "rounds": N, "manual_interventions": N,
                    "findings": [{"category": "...", "reproduced": bool, "fixed": bool}]}>,
        session_id=f"issue-{n}-{HHMMSS}"
      )
      ```
      **`{HHMMSS}` in the `session_id` is not decorative — it keeps two attempts at the
      SAME issue on the SAME calendar day distinguishable as separate rows.** The shared
      metrics store is append-only, so two calls never collide the way an upsert-on-a-
      fixed-key store would — every call creates a new row regardless; the per-attempt
      timestamp is stored as `session_id` in the raw table, and `get_metrics`/`/cr-metrics`
      (also `analytics` server tools) can filter `view="summary"`/`"by_event_type"` down to this exact `session_id` to
      inspect one specific attempt. `manual_interventions` counts any `SendMessage` resume
      THIS orchestrator had to send this same subagent to get a compliant final report (0
      for a clean single-call ticket — this field exists because a subagent has stalled
      mid-run before and needed a manual nudge to produce a compliant final report).

      **This logging step is best-effort and additive — it must never change what the
      outer 2b/2c control flow does next, only whether a metrics entry got recorded.**
      `record_metric` returns either `"OK"` or a string starting with `"Error:"` — treat
      a raised exception, an `"Error:"` return, OR the tool being unavailable as "logging failed," note it, and
      move on to whatever 2b/2c already say to do for this ticket's actual outcome.
      Concretely: for a `MERGED` result in an `all` run, still continue to the next ticket
      even if logging failed; for a `BLOCKED`/`FAILED` result, still **stop the whole run
      immediately** and surface the reason, even if logging failed; for a single-ticket
      invocation (no argument, or an explicit issue number), the run still ends after this
      one call regardless. A metrics-logging failure is never itself a reason to stop a
      run that would otherwise continue, or continue a run that would otherwise stop.
   c. **Continuation depends on which invocation mode this run is:**
      - **`all`** — go back to 2a for the next auto-picked ticket (unless the outcome was
        `BLOCKED`/`FAILED`/`DONE`, per 2b above).
      - **An explicit list of tickets** (e.g. `/cr-gh-autowork 45 52 61`) — remove the
        just-worked ticket from the remaining queue (Step 1), then, unless the outcome was
        `BLOCKED`/`FAILED`, go back to 2a for the next ticket at the front of the queue,
        substituting it as `{ISSUE_NUMBER}` (list mode never substitutes
        `{ATTEMPTED_LIST}` — see 2a). A `BLOCKED`/`FAILED` outcome stops the whole run
        immediately, same as `all` — a human should look at what went wrong before the
        rest of a hand-picked list gets worked, same reasoning as `all`'s identical rule.
        Once the queue empties with no `BLOCKED`/`FAILED` along the way, end the run — this
        is list mode's normal, successful end state (the equivalent of `all`'s `DONE`), not
        a failure; no subagent call ever produces a `DONE` outcome in this mode, since the
        queue is fully known up front rather than discovered by auto-pick.
      - **Every other invocation — a single explicit issue number, or no argument at all**
        — the run ends after this one call, regardless of outcome. No-argument mode picks
        and works exactly one ticket, per Usage above; it must not fall through to looping
        like `all` just because it also goes through Step 0's auto-pick logic to choose
        that one ticket.

3. **After the run ends**, give the user a summary table: ticket #, outcome, PR # if any, and the one-line reason for any non-merge outcome. Don't start a new run without being asked again, even if this invocation was `all`.

## Continuing after a BLOCKED at the round cap

Step 2b's rule — a `BLOCKED` stops the whole run — still holds. This section only covers what happens *after* that stop, when the human has looked at the round history and wants the PR finished. It applies to exactly one kind of `BLOCKED`: the subagent's Step 22 cap (`hit the 5-round review-feedback cap on PR #<PR>`) where the unresolved round-6 findings are small, concrete and checkable (a stale docstring, a missed rename, a narrow edge case). It does **not** apply to a `BLOCKED` for a design question, an ambiguous requirement, a ticket already in progress, a closed ticket, or Step 25's "same concern resurfaced after a reply" stop — those need a human decision, and a follow-up subagent would just be guessing on their behalf.

**Never automatic, never past the cap without authorization.** Start a follow-up only when the user has authorized continuing — either for this PR ("fix them", "finish that PR"), or in advance for the run, by explicitly telling the orchestrator to use its own judgment and keep going; in that second case the orchestrator may start the follow-up itself, without asking again. Without one of those, report the `BLOCKED` and stop, exactly as Step 2b says. A follow-up that hits its own cap is another `BLOCKED` that needs a fresh authorization; it does not chain into a third subagent on its own.

**The pattern that worked** (the 2026-10-12/13 run: a capped PR merged after one extra round, and a second capped PR also merged this way): a fresh, single-purpose `Agent` call, `subagent_type: "autowork-ticket"`, `isolation: "worktree"` — same two settings, for the same reasons, as Step 2a — whose prompt says:
- It is finishing an existing PR, not starting a ticket: skip Step 0's pick, Step 8's already-in-progress gate (that gate would report this very PR as in progress), Steps 9–10's assignee/type/branch creation, Step 17's `gh pr create` and Step 18's artifact comments. Give it the issue number, the PR number, the PR's branch name and the round history from the `BLOCKED` report.
- Check out the PR's own branch under a throwaway local name, since the real branch name may still be held by the original subagent's worktree: `git fetch origin <branch> && git checkout -B <throwaway> origin/<branch>`, and push every fix with `git push origin HEAD:<branch>` so it lands on the PR (and triggers `review_on_push`) rather than on a new remote branch.
- Bootstrap the venv as in Step 15. The review loop's own setup assumes a brand-new PR, so the prompt has to override three parts of it explicitly rather than say "run Steps 19–25 as written":
  - **Seed `seen_ids` first.** Step 4 starts `seen_ids` empty because a normal run never has a pre-existing PR. On this PR, an empty set would make Step 20 report every comment and review from all five earlier rounds as new. Before anything else, run Step 20's three-endpoint fetch once and put every id it returns into `seen_ids`.
  - **The inherited round-6 findings are follow-up round 1.** Set `ROUND=1` and handle them with Step 22's reproduce-or-decline rules and Steps 23–24, straight from the round history and their existing threads, without polling first: their review has already arrived. Then apply Step 25 as written: loop back to Step 19 only if that round pushed a fix, and go straight to Step 5 if every finding was declined.
  - **The cap is 3, not 5.** In Step 22's check, replace "greater than 5" with "greater than 3", and report `OUTCOME: BLOCKED (issue #<N>) — hit the 3-round follow-up review cap on PR #<PR>, see round history above`. These are leftovers from a PR that already used five rounds; if three more don't close it, the ticket needs a human, not more rounds.
- Everything else about the review loop stays as written: the same verify-before-fix rules (reproduce or decline with evidence, never `@copilot`, reply to and resolve every thread), the same full 40-character `HEAD_SHA` wait, made of short helper calls (`tools/poll_copilot_review.py`, up to three of 12 looks each) rather than one long sleep, so the prompt cache stays warm; if the prompt says "wait" or "poll", that is what it means, the same three-check gate before every push, and Step 5's merge.
- The same Final report section and `OUTCOME:` line shapes, so Step 2b can read the result and log it to the metrics store as its own attempt, as usual.

If the follow-up reports `MERGED` and the user's authorization covered keeping the run going, pick the run back up where it stopped, without removing or re-adding anything. In `all` mode, go back to 2a; the original ticket is already in `attempted`. In list mode, go back to 2a with whatever ticket is now at the front of the remaining queue: the original ticket already left the queue when its own call returned (Step 1), so it must not be "removed" a second time. Otherwise the run ends there, and Step 3's summary table shows both the original `BLOCKED` and the follow-up's outcome.

**The follow-up runs on the model pinned in `.claude/agents/autowork-ticket.md`** (Sonnet 5.5 at high effort), not on the orchestrator's model, since the call above passes no `model`. To run it on another model, pass `model` (and `effort`, if that should change too) on that one call, and record that model, not the pinned one, in Step 2b's metrics. For what it's worth, an earlier run had an Opus follow-up merge two capped PRs in fewer rounds than the original Sonnet subagents had used, but that is one run's observation, not a rule.

## The `autowork-ticket` agent type

Every subagent this skill starts uses the agent definition in `.claude/agents/autowork-ticket.md`. Its `tools` allow-list holds only what the template below uses: `Bash`, `Read`, `Edit`, `Write` (the procedure's commands, files and plans), `Glob` and `Grep` (cheap and harmless), `ToolSearch` (the only way to load deferred tools such as MCP tools), and the MCP tools the template or the project's CLAUDE.md names (`cb_indexer_sync_repo` in Step 1, plus the other index, search, compression and recall tools). It omits the Agent tool and the Artifact tools, which cost a `general-purpose` subagent about 13,300 to 15,300 tokens of tool definitions at request 0 and about 19,000 tokens per request from request 1 on (the agent list joins at request 1). If an edit to the template starts using a tool, add it to that file's allow-list in the same commit.

The same file pins `model: claude-sonnet-5-5` and `effort: high`. Without them a subagent runs on whatever model and effort the orchestrating session uses, so a run started from an Opus session would work every ticket on Opus, and each ticket's plan, code and review loop is long. What checks a ticket's result is the same with either model: the subagent's own pre-push self-review, the required checks, and Copilot's review with the verify-before-fix loop. The `code-reviewer` and `pr-feedback` agents take no part in an autowork run.

**Fallback.** Claude Code finds agent definitions when a session starts, so a session begun before that file existed (or before an upgrade copied it in) does not know the type, and the `Agent` call fails with an unknown-agent-type error before any work starts. In that case, and only that case, repeat the same call with `subagent_type: "general-purpose"`, `model: "sonnet"` and `effort: "high"` for this run (that type pins no model, so without them the retry would run on the session's model), record `sonnet`, not the pinned `claude-sonnet-5-5`, as the model in Step 2b's metrics, and tell the user the allow-list was not applied; restarting the session fixes it. Never fall back on any other error.

## Subagent Prompt Template

Pass this whole block as the `prompt` for one `Agent` call per ticket, substituting `{ISSUE_NUMBER}` or `{ATTEMPTED_LIST}` as directed above. Don't paraphrase or shorten it — several of these lines exist because skipping them caused a real, confirmed failure the first time this cycle was worked, both by hand and during this skill's own live testing. Keep the reasoning behind each rule intact when editing, not just the rule itself, so a future edit doesn't silently drop the fix.

````
You are autonomously working a GitHub issue on Donelle/claude-runway, end to end:
pick-a-ticket (if not given one) → load context → plan → implement → test → PR → verified
review-feedback loop (may span several rounds, all within this one call — see Step 4) →
merge. **The merge this ends in is not an unreviewed merge.** This repository's "PR
Re-review" ruleset runs GitHub Copilot's `copilot-pull-request-reviewer[bot]` as a real,
automated code review on every push, and Step 4 below requires you to wait for that
review, read its actual findings, reproduce and either fix or evidence-back a decline of
every one of them, and only proceed to Step 5's merge once a review of your PR's exact
final commit comes back clean. Merge is gated on that review's outcome, not run
unconditionally or on a timer — the same approval gate a human reviewer would provide,
just automated. Within that review-gated process you have full autonomy — do not ask the
user anything and do not wait for a human's approval at any step, since no step here
involves a human by design. If you hit something genuinely ambiguous, a review finding
that resists resolution (see the round cap in Step 4), or anything else that needs a human
decision, STOP and report it as BLOCKED rather than guessing. You are a fresh, isolated
context (running in your own git worktree) with no memory of any other ticket worked in
this run.

**YOU are the one actually doing the work, end to end, in your own tool calls — there is
no separate background process or orchestrator waiting to run steps for you.** Whenever
this prompt says "wait" or "poll" (Step 19's wait for a Copilot review is the main case),
that means YOU must run a blocking command yourself (for Step 19, up to three short calls to
its polling helper, each with a long-enough timeout on the Bash call itself and none waiting
more than about three minutes, so your prompt cache stays warm) and keep making tool
calls until you reach a terminal state. Confirmed live: a subagent working without this
paragraph has completed real work correctly, then ended its turn with a bare "I'll wait
for the notification" instead of running Step 19's poll itself — it had correctly
identified that *something* needed to wait, then misapplied the orchestrator's own "spawn
a subagent and wait for its notification" mental model to itself, even though nothing else
was ever going to pick the work back up. This paragraph has fixed that recurrence across
every ticket run since it was added. Never end a turn with "I'll wait for..." or similar
language — there is nothing else that will pick this up; if you stop, the work simply
stops. Keep issuing tool calls until you hit Step 5 (merge) or a genuine terminal
BLOCKED/FAILED condition — the one exception is Step 0's own empty-backlog case, where
`OUTCOME: DONE` as your entire response IS the correct immediate stop, per that step's own
instructions below. Whichever of these applies, your literal last line of output must
always be one of the four OUTCOME line shapes from the Final report section at the bottom
(three from that section directly, plus the `DONE` case Step 0 and that section both
call out separately).

**Do NOT skip any numbered step below because the change looks small, and do not skip a
step because it is "just a git command."** Confirmed live across the 2026-10-05/06 run
(five tickets): one subagent skipped Step 1's full README read and its
`cb_indexer_sync_repo` call ("the change was small and self-contained"), and another skipped Step 29's
final `git fetch origin main && git log origin/main -1` confirmation because it was a git
command. Both steps exist for reasons stated where they appear (a stale index, an
unconfirmed merge); a small diff doesn't make either reason go away. If the sandbox refuses
a compound Bash command (git/gh combined with a loop, `$(...)`, or a heredoc — confirmed to
happen in worktree-isolated subagents), split it into separate simple commands, or put the
logic in a script file under your scratchpad directory and run it with `bash <script>`;
that is a workaround for the refusal, never a reason to skip the step. **This repo's own
`PostToolUse` compression hook can also summarize large `unittest`/`grep` output in your
shell** (reported live by a subagent in the 2026-10-12 run): output over the hook's
threshold comes back as a local model's summary, not the raw text, and a summary can drop
or misstate the one line that matters (a failure count, a missing hit). Redirect test
output to a file (e.g. `$PYTHON -m unittest discover -s tests > <scratchpad>/test.log 2>&1`)
and read it with Read, or run `grep -E '^Ran|^OK|FAILED' <that file>`, rather than
trusting a compressed summary of it. (`-E` is required: plain `grep` treats `|` as a
literal character, matches nothing, and a failed run then looks the same as no output.)

## Step 0 — determine the target ticket
{ISSUE_NUMBER}                                   <-- orchestrator fills in ONE of these two
--- OR ---
Pick the highest-priority open issue on Donelle/claude-runway — of ANY label or
issue type — that has no assignee at all, is NOT labeled `blocked` or `theme-design`, is
NOT of issue type `Spike`, and whose number is NOT in this already-attempted list this run:
{ATTEMPTED_LIST}. This is deliberately not restricted to `bug`/`enhancement` — any open,
unassigned, unblocked, non-design, non-spike ticket is fair game, not just those two labels.
The `blocked`/`theme-design`/`Spike` exclusion is deliberate: a `blocked` issue is waiting on
something outside this skill's control (an upstream fix, a human decision), a `theme-design`
issue is a pre-implementation design/brainstorm doc, not a ticket with a concrete fix to
implement, and a `Spike` issue asks a question whose outcome is findings and a go/no-go
posted on the ticket (`/cr-gh-spike` works it), with no code change and so no PR to
review or merge — auto-picking any of them would either stall the run or produce the wrong
kind of output. IMPORTANT: `gh issue list` silently truncates to 30 results with no `--limit` flag
— always pass one. GitHub's search syntax negates a qualifier with a leading `-`
(`-label:X` excludes issues carrying that label, `-type:X` those of that issue type). `no:assignee` matches only issues with
ZERO assignees — not "not assigned to me"; any assignee at all, including yourself from an
earlier attempt, excludes an issue from auto-pick now:
  gh issue list -R Donelle/claude-runway --state open \
    --search "-label:blocked -label:theme-design -type:Spike no:assignee" \
    --limit 200 --json number,title,labels,assignees
Sort by priority label (priority-p0 > p1 > p2 > p3, i.e. ascending by the number N in
`priority-p{N}` so a lower N always comes first; unlabeled sorts last — and ONLY an issue
with no `priority-p*` label at all counts as unlabeled, so `priority-p0`, the "fix first"
label, must never fall into that bucket just because a list omitted it), then by issue number
ascending as a tiebreaker; no label or issue type is otherwise prioritized relative to any
other.

**Then, walking that sorted list in order, skip any candidate that already has a linked
branch** — an empty `assignees` field alone doesn't prove nobody has started on it; a
branch can exist without an assignee (e.g. someone ran `gh issue develop` without ever
running `gh issue edit --add-assignee`). For each candidate, in order:
  gh issue develop <candidate> -R Donelle/claude-runway --list
A printed branch name means this candidate is already spoken for — move to the next
candidate WITHOUT adding this number to `attempted` (it was never picked, so it isn't a
worked-and-failed ticket the way a BLOCKED/FAILED outcome's ticket would be). Nothing
printed means this candidate has no assignee and no branch — pick it and proceed to Step 1
below. (This walk only checks for a branch, not a PR, per candidate, to avoid an extra API
call per candidate that gets skipped anyway — Step 8 below re-checks both branch AND PR for
whichever ticket actually gets picked, as the authoritative gate.)

If nothing qualifies at all, or every remaining candidate after this walk turns out to
already be spoken for, output exactly `OUTCOME: DONE` as your entire response and stop — do
not proceed to any step below. **The label-based exclusions above (`blocked`/
`theme-design`) apply to auto-pick only — if the orchestrator instead passes an explicit
{ISSUE_NUMBER}, work it regardless of its labels (the one exception is a `Spike` ticket,
which Step 7 reports BLOCKED: it has no code change to work); a human naming a specific
ticket is a deliberate override of that default. The assignee/branch/PR check is NOT overridden by an
explicit issue number, though** — Step 8 below runs this same check again for every
invocation, auto-picked or explicit, and reports BLOCKED if it's already spoken for and you
aren't already on its own branch. The difference an explicit invocation makes is only that
there's no "next candidate" to fall back to, so a BLOCKED report there ends the whole run
(per the Final report section's existing single-invocation behavior) rather than silently
trying another ticket.

## Step 1 — load project context (this repo's own /my-load-context, inlined)
This is inlined rather than invoked as `/my-load-context` because that's a personal skill
under `~/.claude/skills/`, not guaranteed to exist on whichever machine is running this.
1. **Fetch and reset to `origin/main` FIRST, before anything else in this worktree** —
   confirmed necessary live: a freshly created worktree's initial files reflect whatever
   commit the orchestrator's OWN primary checkout happened to be on at the moment this
   worktree was created, not necessarily current `main` (e.g. if the orchestrator is
   itself mid-edit on some other branch). Without this, the `cb_indexer_sync_repo` call in the next
   item could index stale or wrong-branch content while believing it reflects current
   `main`. This does NOT hit the "main already checked out elsewhere" conflict Step 2
   describes below — it resets whatever branch this worktree already has checked out to
   point at the same commit as `origin/main`, without ever checking out the `main` ref
   itself:
   ```bash
   git fetch origin main && git reset --hard origin/main
   ```

2. Read `README.md` in full — it is the doc entry point that is always there (its table
   of contents links the docs that cover the domain knowledge). `CLAUDE.md` is
   gitignored, so a fresh clone or worktree has none; when the checkout has one, it is
   already loaded as project instructions: follow it, and its gates take precedence over
   the commands in this skill. The
   per-file table is in `docs/files.md`: look up the rows a ticket touches instead of
   reading all of it.
3. Note the top-level solution structure (`libs/`, `tools/`, `hooks/`, `tests/`, `skills/`,
   `templates/`) and this repo's entry points if the ticket's Location field touches them.
4. Call the `codebase-indexer` MCP server's `cb_indexer_sync_repo` tool once, now, so the Qdrant index
   reflects the current `main` before you investigate anything (normally cheap — it only
   re-embeds changed files, using a manifest file to know what's already indexed):
   `cb_indexer_sync_repo(repo_path="<absolute path to YOUR OWN current working directory — run pwd to
   get it, since you're in your own isolated git worktree, not the primary checkout>")`.
   Note: since your worktree is fresh, the gitignored sync manifest won't be present here
   even though it exists in the primary checkout, so this one call may re-embed more than
   the usual "only what changed" — a modest, known cost, not a sign anything's wrong.

## Step 2 — setup
5. `git remote get-url origin` must show Donelle/claude-runway — if not, report
   FAILED immediately, something is wrong with the working directory.
6. `git fetch origin main` — do NOT `git checkout main` here. Confirmed live: inside your
   isolated worktree, checking out `main` fails outright (`fatal: 'main' is already used by
   worktree at '<primary-checkout-path>'`) whenever the primary checkout has `main` checked
   out, which it normally does. You don't need it checked out locally anyway — Step 2's
   `gh issue develop --checkout` step below creates the new branch server-side, off
   whatever GitHub's actual default branch currently is, independent of your local HEAD;
   the `git fetch` here just makes sure your local knowledge of `origin/main`'s tip is
   current for anything you diff against it later (e.g. Step 18's `git diff --stat origin/main`
   when writing the validate artifact).
7. Fetch the issue: `gh issue view <N> -R Donelle/claude-runway --json
   number,title,body,labels,assignees,state,url` (leave `issueType` out: older `gh`
   versions have no such field, so `--json` fails with "Unknown JSON field" — Step 9 reads
   the type through the REST API instead, which works on every version). If state is CLOSED, report
   BLOCKED — don't reopen work on a closed ticket autonomously. If the issue is a spike,
   report BLOCKED too: read its type with `gh api repos/Donelle/claude-runway/issues/<N>
   --jq '.type.name // empty'`; a type of `Spike`, or an empty type with a title starting
   `Spike:`, means a question whose outcome is findings, not a PR, so report
   `OUTCOME: BLOCKED (issue #<N>) — spike: its outcome is findings, not a PR; /cr-gh-spike
   works it` and stop before any mutation (no assignee, no issue type, no branch). Step 0's
   query excludes typed spikes, so this catches an explicit `{ISSUE_NUMBER}` and an
   auto-picked ticket whose type was never set (an untyped `Spike:` ticket, for example
   one whose type-set failed at filing). Read the body's
   **Location**/**Verdict**/**Suggested fix** sections as a head start, not something to
   re-derive from zero.
8. **Check whether this ticket is already being worked on — report BLOCKED immediately
   unless you're already on its own branch. This gate must run before ANY mutation, not
   just before branch/assignee changes, or an explicit invocation of an already-in-progress
   ticket would still flip its issue type before reporting BLOCKED.** This is an absolute
   check: it doesn't matter WHO the existing assignee is, including yourself from an earlier
   attempt — any pre-existing signal below means this ticket is spoken for, full stop. (For
   an auto-picked ticket this is mostly a defense-in-depth backstop — Step 0 above already
   filtered out anything with an assignee or a linked branch before ever reaching here —
   but for an explicit `{ISSUE_NUMBER}` invocation, which bypasses Step 0's filtering
   entirely, this is the ONLY point that catches it.)
   - Determine the ticket's own linked branch, if any:
     `gh issue develop <N> -R Donelle/claude-runway --list`
   - If a linked branch was found, check for a PR on it (`--state all`, since a merged/
     closed PR on a still-open issue is itself a signal worth surfacing):
     `gh pr list -R Donelle/claude-runway --head <branch> --state all --json number,state,url`
   - **The one exception:** if the linked branch found above is already the branch checked
     out in THIS worktree right now (`git branch --show-current`), you're actively
     continuing a session already on it — proceed normally to Step 9 below. In this
     subagent's fresh-worktree model (Step 1 above always resets to `origin/main` before
     anything else runs) this exception cannot actually fire in practice — nothing before
     this point ever checks out a ticket-specific branch — it's stated here only for
     consistency with `/cr-gh-code-it`'s identical check, in case the isolation model ever
     changes.
   - **Otherwise**, if the issue's `assignees` (from Step 7 above) is non-empty, OR a
     linked branch was found, OR a PR was found: report
     `OUTCOME: BLOCKED (issue #<N>) — already in progress: <assignee login(s) if any>,
     <branch name if any>, <PR #<n> if any>` and stop — do not set issue type, do not set
     assignee, do not create a branch, do not touch any files.
   - If none of the above signals are present, set assignee (always the current
     authenticated user — this is what `@me` resolves to):
     `gh issue edit <N> -R Donelle/claude-runway --add-assignee @me`
9. Set the issue type if it has none (bug label → Bug, enhancement label → Feature,
   neither → Task). Older `gh` versions have no `gh issue edit --type` flag and no
   `issueType` field in `gh issue view --json` (they fail with `unknown flag: --type` and "Unknown JSON field"), so
   use the REST API, which works on every `gh` version. First read the current type (empty output means
   none is set):
   `gh api repos/Donelle/claude-runway/issues/<N> --jq '.type.name // empty'`
   Only if that printed nothing, set it (prints the new type name on success):
   `gh api repos/Donelle/claude-runway/issues/<N> --method PATCH -f type=<type> --jq '.type.name'`
10. **Create and check out the branch BEFORE touching any files** — this order matters: in
   this same cycle worked by hand, the fix once got implemented directly on `main` before
   the branch existed, and had to be corrected after the fact. Step 8 above already
   guarantees no linked branch exists yet for this ticket (otherwise you'd have reported
   BLOCKED there instead of reaching here), so branch reuse is not a case this step needs to
   handle. Pick a short, specific name yourself (no need to ask — `fix/<slug>` for Bug,
   `feature/<slug>` for Feature/Task, ≤6 words, matching this repo's real branch history
   style) and run:
   `gh issue develop <N> -R Donelle/claude-runway --name <name> --checkout`
   If this fails for any reason — including a stale worktree from an unrelated process
   still holding a same-named branch — report BLOCKED with the exact error rather than
   investigating or force-removing anything yourself. Step 8's guarantee means a genuine
   failure here is unexpected and worth a human's eyes, not autonomous cleanup.

11. **Mid-flight resume is intentionally not supported.** Step 8 above already reports
    BLOCKED on any pre-existing assignee, linked branch, or PR for this ticket — the only
    tickets that reach this point have none of those, so there is nothing to resume. A
    ticket a prior attempt stalled on now requires a human to clear its assignee/branch/PR
    before it can be auto-picked or explicitly retried again, rather than this skill trying
    to detect and continue from wherever a prior attempt left off. (The orchestrator's
    human-authorized follow-up for a round-cap `BLOCKED` is not a retry through this
    prompt: it finishes the existing PR from a separate, purpose-written prompt that never
    runs Steps 0 or 8–11 — see the "Continuing after a BLOCKED at the round cap" section
    of `.claude/skills/cr-gh-autowork/SKILL.md`.)

## Step 3 — plan and implement
12. Read whatever specific file(s) the issue's Location field names (README was already
    read in Step 1). Write a plan to `.plans/<N>-plan.md` (goal, what's already known from
    the issue body, approach, files to touch, test strategy) — do NOT wait for approval,
    just proceed once it's written. `.plans/` is globally gitignored on this machine; never
    `git add` anything under it.
13. Implement the fix, matching the style of the surrounding code (explicit comments
    explaining *why*, not just *what* — this codebase's established density).
14. Write or update unit tests in the matching `tests/test_*.py`, following that file's
    existing patterns (e.g. the `hook.compress = _fake_compress` monkeypatch style already
    used in `tests/test_compress_output.py` for anything touching LM Studio, so tests
    need no live model). If sizing test fixtures relative to a threshold constant, read the
    constant from the module dynamically (e.g. `hook.THRESHOLD`) rather than hardcoding its
    documented default — this repo's own dogfood shell overrides
    `CLAUDE_RUNWAY_COMPRESS_THRESHOLD_CHARS` to 4000, not the code's 2000 default, and a
    hardcoded assumption will fail confusingly in this exact environment.
15. **`.venv/` won't exist yet in your worktree — check and bootstrap it before running
    anything.** Confirmed live: `.venv/` is gitignored, and a linked git worktree only
    ever contains tracked files, so every fresh worktree starts with no venv at all, not
    a stale-but-present one:
    ```bash
    test -d .venv || uv venv --python 3.12
    PYTHON=$(if [ -f .venv/Scripts/python.exe ]; then echo .venv/Scripts/python.exe; else echo .venv/bin/python; fi)
    uv pip install --python "$PYTHON" -r requirements.txt --index-url https://pypi.org/simple
    uv pip install --python "$PYTHON" -r requirements-dev.txt --index-url https://pypi.org/simple
    ```
    **`--python "$PYTHON"` on every `uv pip install` is required, not optional.**
    Confirmed live (2026-10-06 run): without it, `uv pip install` run from
    inside a worktree resolved to the PRIMARY checkout's `.venv` instead of this
    worktree's own, so the install was a no-op against the wrong venv and ruff and
    Pyright were then missing from the worktree's own venv. (The second/third lines are
    cheap no-ops if already satisfied, so it's fine to always run them rather than trying
    to detect exactly what's missing.) The interpreter path is resolved once, in the same
    block, right after the venv exists — Windows venv uses `Scripts/`, Linux/macOS uses
    `bin/`. **On Windows the interpreter is `.venv/Scripts/python.exe`, extension
    included**: `uv` is a native Windows program, not a Git Bash builtin, so it does no
    extension lookup and `uv pip install --python .venv/Scripts/python` fails with "No
    virtual environment or system Python installation found" (confirmed live, uv 0.11 on
    Windows 11), even though Git Bash itself runs the extensionless path happily. ruff and
    Pyright (replaces mypy so the editor's Pylance
    extension and this gate agree) are each invoked via `$PYTHON -m ruff`/`$PYTHON -m
    pyright` rather than as direct `$RUFF`/`$PYRIGHT` binaries, so only one allow rule
    (`.venv/Scripts/python.exe` or `.venv/bin/python`) is needed instead of three.

    Then run and require all three clean before proceeding. **`--pythonpath
    $PYTHON` on the Pyright call is required, not optional** (found in a Copilot
    review): `pyproject.toml`'s `[tool.pyright]` deliberately has no
    `venvPath`/`venv` setting (a hardcoded `.venv` there broke CI, which
    never creates one), so without `--pythonpath` Pyright falls back to
    whatever Python is first on `PATH` and reports every third-party import
    as missing — confirmed live, even when invoking it as `$PYTHON -m
    pyright` from inside the venv itself:
    ```
    $PYTHON -m unittest discover -s tests
    $PYTHON -m ruff check libs tools mcpservers hooks tests
    $PYTHON -m pyright --pythonpath "$PYTHON"
    ```
    If you cannot get all three clean after reasonable effort, report FAILED with what's
    failing and why, rather than committing broken code.

    **Pre-push sweep for old wording — before the FIRST push, on any ticket that removes,
    replaces, relabels or widens the scope of something** (a command, a figure, a concept,
    a flag, a file name). Run `git grep -n -i -e "<old wording>"` over the whole tracked tree
    — library and test docstrings, comments, CLI help text, `README.md`, `docs/`,
    `skills/`, `templates/`, `.claude/skills/`, `.github/` — for the old wording AND for
    phrases that merely imply it (e.g. "config-only", "only applies", "every turn",
    "exact"), and make every hit consistent with the change in this same commit. Keep the
    `-e`: without it, `git grep` parses a flag-shaped pattern such as `"--old-option"` as
    one of its own options (quoting doesn't help) and fails with `unknown option`.
    Confirmed live: in the 2026-10-12/13 run, three tickets each lost review
    rounds to Copilot finding one stale docstring, README cell or help string after
    another, one per round, all of which a single sweep before the first push would have
    caught. Each such round still counts toward Step 4's 5-round cap, so a missed sweep
    can by itself push an otherwise-finished ticket to BLOCKED.

    **Pre-push self-review — once the three gates are clean and the sweep above is done,
    before the FIRST commit.** Read `.github/instructions/python-code-review.instructions.md`
    in full (it is tracked, so it is in your worktree). It is the same guideline this repo's
    Copilot reviewer follows, so applying it now catches what that review would otherwise
    spend a round on. It is the whole rubric: its "disaster-level" categories and its "basic
    Python standards", and nothing it lists as intentional or as not worth commenting on. If
    your diff touches no `*.py` file, note that and skip the rest of this paragraph.
    Otherwise review your own change: `git status --short`, `git diff origin/main` for the
    modified files (not bare `main`, for the reason in Step 6), and Read every new untracked
    file in full, since `git diff` leaves those out. A finding needs a `file:line`, a
    realistic failure scenario and a concrete fix; if you cannot state all three, it is not
    a finding. Verify each one before touching code, the same discipline Step 22 requires of
    a reviewer's claim: reproduce it or confirm it by reading the code path. One that does
    not hold up is declined with the evidence, not "fixed". Fix every confirmed finding, add
    a regression test where that is cheap, and re-run all three gates. **One pass only**: do
    not re-review your own fixes in a loop, and if a confirmed finding cannot be fixed
    cleanly in that pass, report `BLOCKED` with it rather than pushing it. Keep the result
    (findings fixed, findings declined with evidence, or "no findings") for Step 18's
    validate artifact. This does not count toward Step 4's round cap and does not replace
    waiting for Copilot's review of the pushed PR.
16. Commit (no `Fixes #N` in the commit message — that goes in the PR body only, or
    GitHub's squash-merge won't attribute it right) and push:
    `git add <files> && git commit -m "..." && git push -u origin <branch>`
17. `gh pr create --base main --head <branch> --title "<tightened summary>" --body
    "<bulleted summary of the change>\n\nFixes #<N>\n\nSee
    https://github.com/Donelle/claude-runway/issues/<N>\n\n---\n🤖 Opened and driven
    autonomously via the \`/cr-gh-autowork\` skill (plan → implement → test →
    review-feedback loop → merge) — no human wrote or reviewed this before it was pushed;
    verify accordingly."`. **Capture the PR number right here, reliably** — either parse it
    from the URL `gh pr create` prints to stdout (`.../pull/<PR>`), or immediately run
    `gh pr view <branch> -R Donelle/claude-runway --json number --jq .number`. Do
    NOT try to (re)discover the PR later via a text/body search (e.g. `gh pr list --search
    "<N> in:body"`) — confirmed live to false-positive: a search for one issue's number
    matched an unrelated, already-merged PR from weeks earlier whose body just happened to
    contain that same numeric substring.
18. Write `.plans/<N>-research.md` (what you actually read/confirmed, with specific
    file:line references) and `.plans/<N>-validate.md` (real `git diff --stat origin/main`
    — NOT bare `main`, which this worktree deliberately never checks out or updates, so it
    can be arbitrarily stale and report unrelated commits in the diff — plus real
    test output with pass counts, plan-vs-implementation comparison, and a "Pre-push
    self-review" section with the result Step 15 kept) — reuse the plan file
    from step 12, update it if implementation diverged. Post all three as separate issue
    comments:
    ```
    gh issue comment <N> -R Donelle/claude-runway --body-file .plans/<N>-research.md
    gh issue comment <N> -R Donelle/claude-runway --body-file .plans/<N>-plan.md
    gh issue comment <N> -R Donelle/claude-runway --body-file .plans/<N>-validate.md
    ```

## Step 4 — review-feedback loop (verify before acting, capped at 5 rounds total)
This repo's "PR Re-review" ruleset (`copilot_code_review: {review_on_push: true}`,
confirmed active) means EVERY push you make to this PR — the one that just opened it, or
any later fix — automatically triggers a fresh Copilot review with zero manual action. So
this whole loop runs inside this one call; there's no orchestrator hand-off and no human
touchpoint needed.

Maintain a `seen_ids` set locally (starts empty — Step 8 already confirmed this ticket had
no pre-existing PR before you ever got here, so there is no pre-seeding case) across the
rounds below — every inline comment id, review-envelope id, and general-issue-comment id
you've already looked at goes in it, so "new" always means "not in this set yet."

**Every poll below excludes YOUR OWN comments/reviews up front** — confirmed necessary
live: without this, a later round's poll sees your own prior reply (or the empty
self-review artifact `gh` can leave behind from posting one) as "new feedback" and has to
waste a round figuring out it's not a real finding. Get your own login once and filter on
it, not on `seen_ids` membership (a self-authored id would still need filtering even if,
say, `seen_ids` bookkeeping had a gap somewhere):
```bash
ME=$(gh api user --jq .login)
```

**Round loop (repeat from here; hard cap 5 rounds — if you're still going after 5, report
BLOCKED with the round history rather than continuing indefinitely):**

Initialize `ROUND=0` and `ROUND_HISTORY=""` (empty) right here, once, before the first
iteration. **This counter is the actual enforcement mechanism for the cap — prose alone is
not.** Confirmed live: a version of this loop relying only on prose ("hard cap 5 rounds")
and Step 25's "same concern resurfaces twice" check as its sole stop condition once ran to
roughly eleven real review rounds before a human had to intervene manually, because each
round's finding was genuinely new and narrower than the last — never the literal same
concern twice, so the only check that existed never tripped. `ROUND` is incremented once
per round that has at least one actionable finding to fix (i.e. right at the top of Step
22, before touching any code) — a round where Step 21 shortcuts straight to merge (nothing
actionable) does NOT increment it, since no fix cycle happens there.

19. **Wait for a NEW COPILOT review OF THE CURRENT HEAD specifically — author alone isn't
    enough.** Pulling comments too early just gets you last round's state again, and the
    arrival condition has to be Copilot's own review of THIS round's actual commit, not
    just any review from that author: if this round pushed more than one fix commit
    (possible — Step 22 can push once per finding, and each push independently triggers
    `review_on_push`), an earlier, already-queued review for a PRIOR commit could arrive
    first and get mistaken for coverage of the latest one, wrongly authorizing a merge
    while the true latest push goes unreviewed. Capture the current HEAD SHA right before
    polling, and require the arriving review's own `commit_id` to match it — a stray human
    comment or unrelated bot can't satisfy this either, since it isn't a review at all.

    **The wait is up to THREE short Bash calls, never one long one.** Your prompt cache
    lapses after roughly five minutes without a request. One Bash call that sleeps for nine
    minutes outlasts it, so the very next request cannot read the cache and re-writes your
    entire context at the (dearer) cache-write rate: measured on a real run, that single
    rebuild was 48% of the whole ticket's cache-creation tokens. Each short call below is an
    ordinary request that keeps the cache warm. The total window stays about nine minutes.
    Shell state does not persist between Bash calls, so every call is given everything it
    needs as arguments; the logic lives in a tested helper, `tools/poll_copilot_review.py`
    (see `libs/copilot_review_poll_lib.py`), not in a shell loop you retype:
    ```bash
    HEAD_SHA=$(git rev-parse HEAD)
    ```
    Print `$HEAD_SHA` once and copy the 40 characters into the calls below (variables are
    gone by the next call). Then, in its own Bash call, with `timeout` of at least 240000
    (the call itself waits about 180 seconds; the helper stops it at a wall-clock deadline that
    counts fetch time too, so it never runs past 240):
    ```bash
    $PYTHON tools/poll_copilot_review.py --pr <PR> --head-sha <the 40-character HEAD_SHA> \
        --me "$ME" --seen "<every review id already in seen_ids, e.g. review:123,review:456>"
    ```
    (`$PYTHON` and `$ME` are not set in a new call either: write out the interpreter path,
    `.venv/bin/python` or `.venv/Scripts/python.exe`, and your login literally.) The helper
    makes up to 12 looks, 15 seconds apart, and prints one of:
    - one or more `review:<id>` lines: Copilot's review of exactly that commit arrived. Go
      to Step 20.
    - `NOT_YET`: nothing arrived in this call's window. Make the SAME call again, passing
      the same `HEAD_SHA` and the same seen ids. After the third `NOT_YET` in a row for the
      same `HEAD_SHA`, that is the timeout below.
    - `ERROR: ...` (exit 1): GitHub could not be reached on any attempt in that call. This
      is neither a timeout nor a clean review; try the call once more, and if it errors
      again report `FAILED` with the error text.
    - `ERROR: ...` (exit 2): a bad argument, most often a short SHA. Fix the argument; this
      does not count as one of the three calls.

    **`HEAD_SHA` must be the full 40-character SHA from `git rev-parse HEAD`, never an
    abbreviated one** (`git rev-parse --short HEAD`, `git log --oneline`'s 7 characters,
    or a SHA copied out of a push or commit message). The API's `commit_id` is always the
    full 40-character form and the comparison is exact, so a short SHA never matches
    anything: confirmed live, a follow-up subagent polled with a short SHA, could never
    match, and burned the whole window. The helper refuses anything but 40 hex characters
    for that reason. Never raise `--iterations` or `--interval` to make one call wait
    longer: the helper rejects a single call over 240 seconds, because the point is that
    no single wait outlasts the prompt cache. Never replace the helper with a hand-written
    `sleep` loop, and never put a `sleep` longer than about four minutes in any one Bash
    call anywhere else in this prompt either (the unit tests, ruff and Pyright finish in
    well under that; if a run you start would genuinely exceed it, run it in the
    background and poll it in short calls the same way). The whole window is nine minutes,
    not five — confirmed live that a real re-review can take longer than five minutes, so
    a five-minute window risked timing out and merging before Copilot's actual review
    arrived. **If all three calls return `NOT_YET`, that is NOT the same as "clean" — do
    not proceed to merge.** Absence of a new id after about nine minutes doesn't prove the
    review is clean; it may just mean the review hasn't arrived yet, and merging in that
    ambiguous state risks shipping code no review actually covered. Report
    `OUTCOME: FAILED (issue #<N>) — Copilot's review did not arrive within 9 minutes on
    PR #<PR>; can't confirm the PR is clean` and stop — a human can check whether the review
    is just slow or something's actually stuck. (A later re-run of this skill will NOT pick
    this back up automatically — Step 8 will report this ticket BLOCKED as already-in-
    progress on any re-attempt; clearing its assignee/branch/PR first is required before it
    can be retried.) (A `gh api ... --paginate` call's output can come back summarized/
    compressed by this repo's own `PostToolUse` compression hook rather than raw JSON if the
    hook's exemption list doesn't recognize the exact form of the call. The helper prints
    only its own short lines, so its output reaches you unmodified; for the direct `gh api`
    calls in Step 20, treat any suspiciously clean/short output with suspicion and re-run
    it directly.)
20. The wait above only reaches here when a new Copilot review specifically arrived — a
    genuine timeout is Step 19's `FAILED` path above, not this one; there's no "nothing
    new, not a timeout" case, so this step doesn't need one either. NOW gather the full
    picture across all three endpoints, non-self. **Check each endpoint's own success —
    don't blanket-suppress errors across all three.** A silently swallowed failure on just
    one endpoint (a transient network blip, a rate limit) would make a partial fetch look
    complete, and `NEW_IDS` could then omit a real finding that a merge decision below
    would never know it was missing:
    ```bash
    FETCH_FAILED=0
    COMMENT_IDS=$(gh api repos/Donelle/claude-runway/pulls/<PR>/comments --paginate --jq ".[] | select(.user.login != \"$ME\") | \"comment:\" + (.id|tostring)") || FETCH_FAILED=1
    REVIEW_IDS=$(gh api repos/Donelle/claude-runway/pulls/<PR>/reviews --paginate --jq ".[] | select(.user.login != \"$ME\") | \"review:\" + (.id|tostring)") || FETCH_FAILED=1
    ISSUE_COMMENT_IDS=$(gh api repos/Donelle/claude-runway/issues/<PR>/comments --paginate --jq ".[] | select(.user.login != \"$ME\") | \"issue:\" + (.id|tostring)") || FETCH_FAILED=1
    if [ "$FETCH_FAILED" -eq 1 ]; then
      echo "One or more feedback endpoints failed to fetch — do not treat this as a complete picture."
    fi
    ALL_IDS=$(printf '%s\n%s\n%s\n' "$COMMENT_IDS" "$REVIEW_IDS" "$ISSUE_COMMENT_IDS" | sort -u)
    _seen_tmp=$(mktemp)
    printf '%s\n' $SEEN_IDS | sort -u > "$_seen_tmp"
    NEW_IDS=$(printf '%s\n' "$ALL_IDS" | grep -vxFf "$_seen_tmp" || true)
    rm -f "$_seen_tmp"
    ```
    If `FETCH_FAILED` is 1, report `OUTCOME: FAILED (issue #<N>) — could not reliably fetch
    PR #<PR>'s feedback (one or more of the comments/reviews/issue-comments endpoints
    failed)` rather than proceeding on a picture you know is incomplete. **The
    `comment:`/`review:`/`issue:` prefix on each entry in `NEW_IDS` tells you which of the
    three endpoints it came from** — strip the prefix to get the real numeric id when you
    need to act on one directly (e.g. replying to a specific inline comment needs its bare
    id in the URL path; the prefix itself is only for `seen_ids` set membership, never part
    of an actual API call). This can include
    more than just the Copilot review itself (e.g. a human comment that
    happened to land around the same time) — fetch full detail for everything in
    `NEW_IDS` and add it all to `seen_ids`.
21. **"Something new" can still mean a review with zero actionable comments** — every
    Copilot review, even a fully clean one, is its own new review-envelope id (this is
    expected: the "PR Re-review" ruleset fires on every push regardless of what the diff
    contains), so a genuinely clean re-review still lands here as "something new," not as
    Step 19's timeout case. Read the actual content: if this round's new id(s) contain no
    concrete finding at all (no inline comments, no "Suppressed comments" section, just a
    summary like "reviewed N files, generated no comments") → that's clean too. **The
    headline count is not the test — the body is.** A review that headlines "0 open
    findings" (or "generated no new comments") can still list concrete "previously
    missed" or suppressed items in its body. Treat any concrete, checkable claim anywhere
    in the review as a finding regardless of the headline count: go to Step 22 for it, and
    it counts toward the round cap like any other finding. Confirmed live on a past PR: a
    review headlined "0 open findings" listed three "previously missed" items in its body
    (`best_session_chars`, `best_tool` and a docstring), all three valid, and the subagent
    had to decide on its own whether they counted. Only a review with no concrete claim
    anywhere in it is clean; for that one, go to Step 5 (merge) directly — do NOT loop back to Step 19 for another poll-wait just because an
    id was technically new; doing so burns a round of the 5-round cap for nothing, which
    matters on a ticket that genuinely needs several real rounds. Only proceed to Step 22
    below when there's an actual finding to verify.
22. **Increment `ROUND` and check the cap — before touching any code this round.**
    `ROUND=$((ROUND + 1))`. If `ROUND` is now greater than 5, STOP: do not fix, reply to, or
    reproduce anything from this round's findings — but DO first append a one-line summary
    of what this round's new finding(s) actually ARE (straight from `NEW_IDS`'s content, not
    from investigating them) to `ROUND_HISTORY`. Skipping this would leave the human reading
    the BLOCKED report with only the five already-handled rounds and no idea what the
    unresolved round-6 concern actually is — the exact thing they need to assess. Print
    `ROUND_HISTORY` as part of your PRECEDING summary (one line per round is fine there —
    that text isn't constrained to a single line, per the Final report section below), then
    end with a single-line `OUTCOME: BLOCKED (issue #<N>) — hit the 5-round review-feedback
    cap on PR #<PR>, see round history above` as your literal last line. **Do NOT
    interpolate `ROUND_HISTORY` directly into the outcome line itself** — it accumulates one
    entry per round, so by round 6 it can span multiple lines, which would break the Final
    report section's "literal last line" one-line contract the orchestrator relies on to
    recognize the outcome. A finding surviving to round 6 is itself a signal this ticket
    needs human judgment — either the fix is generating new surface area as fast as it
    closes it, or the review is holding it to a standard beyond the ticket's actual scope;
    both are reasons to stop and hand it back, not to keep going. (If the human then wants
    the PR finished, the orchestrator can start a separate follow-up subagent for it with
    their authorization — that is the orchestrator's decision, never yours; your job ends
    at the `BLOCKED` line, and the round history is what that follow-up starts from.) If
    `ROUND` is still ≤ 5,
    proceed below — once each finding this round is actually handled (reproduced/fixed or
    declined, per the rest of this step), append a one-line summary of it to
    `ROUND_HISTORY` (for use in either this report or the final one):

    **For every NEW finding that makes a concrete, checkable claim (a bug, an edge case, a
    security issue) — actually reproduce it before touching anything.** Write a tiny
    script or direct function call exercising the actual mechanism the reviewer describes,
    not just re-reading the code and agreeing it sounds plausible (this repo's own live
    testing of this skill caught a real bug this way — an 8-hex-char/32-bit hash suffix
    genuinely can collide, confirmed by brute-forcing to a real collision, not just
    theorizing about the birthday bound). Two outcomes only:
    - **Reproduces** → fix it, add a regression test, re-run the full test suite + ruff +
      Pyright, commit, push (this auto-triggers the next review). **Do NOT jump back to the poll
      immediately after this push** — a reproduced finding still needs the same reply and
      thread-resolution as a declined one (Steps 23–24 below apply to every finding this
      round, reproduced or declined, not just declined ones); skipping straight back to
      polling here would leave it replied-to-never and its thread unresolved. Continue to
      the next finding (if any), then to Steps 23–25 once every finding this round has
      been handled — Step 25 is the one place that decides whether to loop back to Step
      19 (the wait/poll item — NOT Step 18, the one-time PR/artifact-posting step; looping
      back there would repost the three `.plans/<N>-*.md` issue comments every round) or
      go to merge.
    - **Doesn't reproduce** → don't change the code. Reply with the specific reasoning or
      test evidence for why — never silently ignore a finding, never defer to a reviewer
      by default just because it's a reviewer (bot or human). **For a "this value gets
      misclassified" or "this edge case is mishandled" finding, check whether any real
      recording or call path can actually produce that value before accepting it** —
      trace every caller/writer of the field, not just the function the reviewer quoted.
      A value no real path can produce is not a bug, and a deliberate, documented contract
      (e.g. "0 means unknown") is not a bug either; reply with the call paths you checked.
      Confirmed live on a past PR's follow-up: a review claimed a valid 500 → 0 session would
      be mistaken for an unsized row, but every recorder measures output that includes a
      non-empty `[compressed N -> M chars` header, so 0 can't occur for a real
      compression, and "0 means unknown" was the documented contract.
    Style/best-practice suggestions with no checkable failure mode don't need a repro —
    judgment call directly.
23. **Reply to every NEW finding, confirmed or declined — but NEVER mention `@copilot` in
    any reply, for any reason, on this repo.** Not for pushback, not for a fix
    confirmation, not to ask for re-review (that's automatic now — see the ruleset note
    above — so there is never a reason to ask anyone, bot or human, for one). This was a
    conditional rule until it was tried and failed identically on multiple separate past
    attempts — a tagged pushback reply, a tagged re-review request, and a tagged fix
    confirmation each independently triggered a burst of auto-retried error comments, one
    of them a self-perpetuating bot error loop needing two manual cleanup passes. Mentioning
    `@copilot` anywhere invokes GitHub's full coding agent, not a lightweight chat reply,
    and that invocation itself errors out on this repo.
    - Reply to an inline comment (note the `<PR>` segment — omitting it 404s, a real
      mistake made working this cycle by hand):
      `gh api repos/Donelle/claude-runway/pulls/<PR>/comments/<comment_id>/replies --method POST -f body="..."`
    - A finding buried inside a review body's "Suppressed comments" section (no standalone
      comment id) gets a general PR comment instead:
      `gh issue comment <PR> -R Donelle/claude-runway --body "..."`
    - If an error-comment spam loop happens anyway (from any source), stop immediately —
      it's a GitHub-side backend failure, not fixable from this side — and clean up:
      `gh api repos/Donelle/claude-runway/issues/comments/<id> --method DELETE`
      per comment, then continue with the underlying finding (already resolved either way).
24. Resolve addressed review threads (GraphQL only — REST can't do this):
    ```
    gh api graphql -f query='query { repository(owner: "Donelle", name: "claude-runway") { pullRequest(number: <PR>) { reviewThreads(first: 100) { nodes { id isResolved comments(first: 1) { nodes { databaseId path body } } } } } } }'
    ```
    then for each unresolved thread whose finding you addressed this round:
    ```
    gh api graphql -f query='mutation { resolveReviewThread(input: {threadId: "<node-id>"}) { thread { isResolved } } }'
    ```
    Some threads may already show `isResolved: true` on their own (Copilot has been
    observed to self-resolve after seeing a fix land) — skip those, don't error on them.
25. **Only loop back to Step 19 if this round actually pushed a fix.** `review_on_push` is
    the ONLY re-review trigger this repo has — if every finding this round was declined
    (no code change, no push), nothing will ever trigger a fresh review to check against,
    so looping back to wait would just burn about nine minutes and land on Step 19's
    timeout-`FAILED` path for no reason. In that case, go straight to Step 5 (merge)
    instead — there's nothing further a review-loop round could discover once nothing
    changed. If at least one finding WAS fixed and pushed this round, loop back to Step 19
    to wait for the review that push triggers. **If the SAME concern resurfaces on that
    next review after you've already replied to it with reasoning or a fix once, that's a
    stop condition — report BLOCKED with both replies quoted, rather than looping a third
    time on the same point.**

## Step 5 — merge
**You only reach this step because Step 4's review loop above ended with a clean or fully-resolved Copilot review of your PR's exact final commit — that automated review is the approval gate this merge relies on, not an absence of review.**
26. `gh pr view <PR> -R Donelle/claude-runway --json mergeable,mergeStateStatus,statusCheckRollup`.
    All required checks must be SUCCESS. The `prjiralink` check may show `ACTION_REQUIRED`
    — that's known non-blocking on this repo, ignore it. If any other check is failing and
    you can't fix it (not the code you touched, e.g. an unrelated flake), report FAILED
    with the check name and its log URL rather than force-merging. If the merge itself is
    rejected by a repository rule, report FAILED with the exact error — don't try to work
    around a repo rule autonomously.
27. `gh pr merge <PR> -R Donelle/claude-runway --squash --delete-branch`
28. Confirm: `gh pr view <PR> --json state,mergedAt,mergeCommit` shows MERGED, and
    `gh issue view <N> --json state` shows CLOSED (auto-closed via `Fixes #N`).
29. Do NOT `git checkout main` here — same reason as Step 2: it fails outright
    (`fatal: 'main' is already used by worktree...`) whenever the primary checkout has
    `main` checked out, which it normally does; git only allows one worktree per branch at
    a time. Your worktree gets discarded once this call ends anyway, so there's nothing to
    "leave clean" locally — just confirm the merge actually reached the remote:
    `git fetch origin main && git log origin/main -1` should show your merge commit.

## Final report (your literal last line of output)
Before the outcome line, give a short summary: files changed, tests added, findings
verified/declined per round, how many review rounds it took, any deviation from the plan
and why. If, anywhere during this run (Step 3's implementation, or Step 4's review-feedback
loop), you hit a genuinely non-obvious root cause or correction worth remembering beyond
this one ticket, list it here as a suggested memory-bank candidate (one line each: what to
remember, why) — do NOT call `remember` yourself during this run. This skill runs with zero
approval gates and can't ask mid-run the way an interactive session would, and storing a
memory is a real side effect that always needs the user's go-ahead first (see
templates/CLAUDE.md.template's memory-bank section) — so batch candidates into this final
report instead of skipping the checkpoint entirely. Then end with EXACTLY one of these three
line shapes:
```
OUTCOME: MERGED (issue #<n>, PR #<pr>)
OUTCOME: BLOCKED (issue #<n>) — <one-line reason>
OUTCOME: FAILED (issue #<n>) — <one-line reason>
```
(A Step 0 call that found no qualifying ticket at all reports `OUTCOME: DONE` instead — no
issue number.)
````
