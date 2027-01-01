# The harness orchestrator

The harness's commands for the orchestrator, and the checklist for trying it on Windows. The orchestrator itself is in
`libs/`: see [Codebase reviewer orchestrator](../../docs/architecture/codebase-reviewer-orchestrator.md). **The commands
that use it are `orchestrate.py`** (`list`, `precheck`, `run`, `stop`, `judge`; see
`../live-tests/README.md`).

A development tool, not product code: CI does not lint or type-check `harness/`. The tests for this folder
(`tests/test_harness_*.py`) need no LM Studio, `lms`, Docker or network.

| File | What it does |
| :-- | :-- |
| `orchestrate.py` | The commands: `list`, `precheck`, `run`, `stop`, `judge`, `record`. |
| `orchestrator_config.py` | Reads a live test's config, or says why it cannot run. |
| `orchestrator_report.py` | A run's report. |
| `orchestrator_judge.py` | A local model says which known defects a finished run found. |
| `orchestrator_baselines.py` | Records and compares how often each known defect is found. |
| `libs/change_set_lib.py`, `libs/understanding_set_lib.py` | The real changes the tests review and the cache of their commits; the context files and their leak check. |
| `plan_check.py` | Previews a plan on this machine, and can try it out with no review sessions. |
| `shared_db_check.py` | Checks that several containers can record into one reviewer database (see `../pi/README.md`). |

## Preview a plan, or try it out

```
.venv/bin/python harness/orchestrator/plan_check.py REVIEWERS_FILE --caller <model id>                     # preview
.venv/bin/python harness/orchestrator/plan_check.py REVIEWERS_FILE --caller <model id> --memory-gb 21
.venv/bin/python harness/orchestrator/plan_check.py REVIEWERS_FILE --caller <model id> --apply             # carry it out
```

On Windows use `.venv\Scripts\python.exe`. `REVIEWERS_FILE` is in the codebase-reviewer's own format
(`libs/codebase_reviewer_config_lib.py`); a `harness/live-tests/configs/*.json` file is not one, because of its `stages`
key. Model ids are the ones `lms ls` shows. `--reviews N` only changes the session counts printed. `--lmstudio-url`
defaults to `CLAUDE_RUNWAY_LMSTUDIO_URL`. A URL with a user name or password in it (an `@`) is refused before anything
is asked of it: nothing here signs in with them, and an error message could repeat the password.

A **preview** asks LM Studio what it has and asks `lms` for estimates. It loads nothing and sends no model a request. It
shows each load and unload and, under each, the model checks and the number of review sessions that run while that set of
models is loaded, those of models that stay loaded included.

**`--apply`** runs the real driver through the whole plan, model checks included, with no review sessions. After each
step it compares what LM Studio has loaded with what the driver believes, and at the end only what was loaded before
should be. It writes a record of each load and unload (`--record` names the file). Exit code: 0 fine; 1 a failed model
check or a mismatch; 2 it refused the run or could not run; 3 stopped (Ctrl+C).

The model checks are the plan's first stage: see
[The model checks](../../docs/architecture/codebase-reviewer-orchestrator.md#the-model-checks).

## Windows checklist

The live checks of the commands on Windows: the memory budget and plan preview, `stop` during a review and during a model
load, and Ctrl+C. The expected lines below come from the code and from running these checks on the Windows desktop
(RTX 5090, 32 GB VRAM). The results of each time they are run are recorded on the ticket for the work, not here.

**If the mechanism fails a check, stop and take it to the owner. Do not work around it.**

### Set up

Use PowerShell in the repository's root, with the branch under test checked out and nothing uncommitted. In **each**
terminal you use, run:

```powershell
$py = ".venv\Scripts\python.exe"
$orch = "harness\orchestrator\orchestrate.py"
$cfg = "pipeline-gguf-01"
```

The config reviews one change once, so `--runs 1` below is what it already does; keep it if you point `$cfg` at a config that reviews more.

| Step | Command | What to see |
| :-- | :-- | :-- |
| Note the commit | `git rev-parse --short HEAD` and `git status --short` | A commit id, and nothing from the second |
| Start Docker Desktop and build the image | `docker build -t claude-runway-pi:dev harness/pi` | The build succeeds |
| Start LM Studio's server | `lms server status` | It is running |
| Check the models | `lms ls` | `google/gemma-4-e2b` (the caller), `qwen3-coder-30b-a3b-instruct`, `qwen/qwen3-4b-2507`, `qwen2.5-7b-instruct`, `qwen/qwen3.5-9b` and `granite-3.3-8b-instruct` (the reviewers), and `llama-3.2-3b-instruct`. `google/gemma-4-12b` is the judge and is not loaded by a run. The builds the checks expect are GGUF `Q4_K_M` for all but the last (`../live-tests/README.md`) |
| Start with nothing loaded | `lms ps` | `No models are currently loaded`. If a model is there and you do not need it, unload it: `lms unload <id>` |

**Keep everything else off LM Studio until you are done.** That includes Claude Code sessions with this toolkit's
compression hook or tools: they send long outputs to the model in `CLAUDE_RUNWAY_LMSTUDIO_MODEL`, and LM Studio loads it
if it has to. When that model is `google/gemma-4-12b`, it can come up with its full context of 262,144 tokens, which was
estimated at 47.05 GiB here, and the run is then refused.

Then the precheck:

```powershell
& $py $orch precheck
$LASTEXITCODE
```

**Pass:** every line is `ok` or `note`, `loaded now: nothing`, it ends `a run could start`, and the exit code is 0. It
fetches the commits of the change set that are missing and creates the harness database if there is none.

### 1. Budget and plan preview

```powershell
& $py $orch run $cfg --runs 1 --plan-only
$LASTEXITCODE
lms ps
```

**Pass:**
- `budget: 29.84 GiB (detected: the largest NVIDIA card's 31.84 GiB less 2.00 GiB)`. Check it against your card's memory,
  and note it if it differs. `--memory-gb` and `CLAUDE_RUNWAY_REVIEW_MODEL_MEMORY_GB` both replace the detected figure,
  so use neither for this check.
- It ends `plan only: nothing was loaded`, the exit code is 0, and `lms ps` still shows nothing.

### One normal run first

Not one of the required checks. It shows that the setup works, so that a setup problem is not taken for a fault in
`stop`.

```powershell
& $py $orch run $cfg --runs 1
$LASTEXITCODE
lms ps
```

**Pass:** `the run is complete (exit 0)`, every session that ran `usable`, nothing loaded afterwards, and `report.md` (its
path is printed) shows `Integrity: ok` with each session that ran recorded. **How many sessions run depends on what the
models answer:** when a later stage has nothing to check (the verifier rejected every finding, say), it is skipped as
`nothing to check` and the run is still complete. One run says nothing about review quality. If it is incomplete, read why
in the report before you go on.

### Load a model by hand, for checks 2 to 4

The run must leave this one alone. The config does not use it.

```powershell
lms load llama-3.2-3b-instruct --context-length 4096 -y
lms ps
```

**Pass:** it is the only model listed, with no time in the `TTL` column. (The preview with it loaded counted it at
2.15 GiB, and everything still fit.)

### What "cleaned up" means, for checks 2 to 4

After the run has ended:

```powershell
docker ps -a --filter "name=claude-runway-pi-" --filter "name=claude-runway-db-check-"
lms ps
```

**All of these:**
- Docker lists **no** container.
- LM Studio lists **only** `llama-3.2-3b-instruct`.
- `report.md` says `Loaded before: llama-3.2-3b-instruct; after: llama-3.2-3b-instruct` and `Integrity: ok`. A stopped
  session's record shows as `unconfirmed`, which is expected: it saved no results file.

### When a session is really running, for checks 2 and 4

**A session's `started` line comes before its container does.** A stop that arrives that early runs nothing, and the
output looks the same as a pass. In one attempt, `stop` took effect 0.6 s after the line, and the session had never run.
Sessions are short too (under 10 s each on the Windows desktop). So go by the container, not the line. This waits for a
session's container, then for as long as `Start-Sleep` says:

```powershell
while (-not (docker ps -q --filter name=claude-runway-pi- --filter status=running)) { Start-Sleep -Milliseconds 200 }; Start-Sleep 1
```

An attempt counts only if:
- `a stop was asked for` comes **after** a session's `started` line and **before** that session's own ending line;
- that session's record, `findings\<change>\run-1\sessions\<stage>-01-<reviewer>.json` in the run's folder, has
  `result.elapsed_seconds` **above 0**. `0.0` means it never ran; and
- its container was seen running (by the command above, or `docker ps`) before the stop.

If not, run it again. Any session will do. A stop soon after the container appears can arrive while the calling model is
still working, before it calls the review tool; the record's `tool_calls` says which.

### 2. `stop` during a review

1. In terminal B, type the line below and **do not press Enter yet**. It waits for a session's container, gives it 2 s,
   then stops the run:

   ```powershell
   while (-not (docker ps -q --filter name=claude-runway-pi- --filter status=running)) { Start-Sleep -Milliseconds 200 }; Start-Sleep 2; & $py $orch stop
   ```

2. In terminal A: `& $py $orch run $cfg --runs 1`
3. Press Enter in B once A has started. B waits by itself.
4. When both have ended, run `$LASTEXITCODE` in each, then check the cleanup.

**Pass:**
- A shows ``a stop was asked for (`stop`): finishing up``, then the running session as `stopped`, **not** `failed`, and
  ends `the run is stopped (exit 3)`. Its exit code is 3.
- B shows `the run ended: stopped` and `no harness container is left`. Its exit code is 0.
- Cleaned up, as above.

### 3. `stop` during a model load

In terminal B, type `& $py $orch stop` without pressing Enter, start the run in A, and press Enter in B as soon as A
shows a `loading <model>` line (an earlier measurement put a load at about 10 s on the Windows desktop). It counts only if
`a stop was asked for` comes **between** a `loading <model>` line and that model's `loaded <model>` line. If not, run it
again.

**Pass:**
- The load is left to finish (`loaded <model>`), and **no** session `started` line follows.
- A ends `the run is stopped (exit 3)`, and that model is among those `unloaded at the end`.
- B shows `the run ended: stopped` and `no harness container is left`. A's exit code is 3 and B's is 0.
- Cleaned up, as above.

### 4. Ctrl+C

Press the keys yourself: the real keypress is what is being checked. Do not pipe or redirect the run's output.

1. In terminal B, start this cue. It waits for a session's container, gives it 1 s, then says so:

   ```powershell
   while (-not (docker ps -q --filter name=claude-runway-pi- --filter status=running)) { Start-Sleep -Milliseconds 200 }; Start-Sleep 1; [console]::Beep(1000,600); Write-Host "PRESS CTRL+C IN THE RUN WINDOW NOW" -ForegroundColor Yellow
   ```

2. In terminal A: `& $py $orch run $cfg --runs 1`
3. At the cue, click into A and press **Ctrl+C once**.
4. When it has ended, run `$LASTEXITCODE`, then check the cleanup. The attempt counts by the rules above (what you see
   in the cue stands for the container).

**Pass:**
- A shows `a stop was asked for (Ctrl+C or a signal): finishing up`, then the session as `stopped`, **not** `failed`, and
  ends `the run is stopped (exit 3)` with no Python traceback.
- The exit code is 3. (If PowerShell gives none after Ctrl+C, note that, and take the result from `report.md`.)
- Cleaned up, as above.

### Afterwards

```powershell
lms unload llama-3.2-3b-instruct
lms ps
```

`lms ps` shows nothing. If a check left something behind, note it before you remove it. `precheck` names harness
containers and the models a killed run may have left; it removes and unloads nothing.

### Record the results

Post them as comments on the ticket for this work, whether they passed or not:
- the date, the commit, the machine, and the Docker and LM Studio versions;
- for each check: pass or fail, the lines named above, the exit codes, and what `docker ps -a` and `lms ps` showed after;
- each run's `report.md`;
- every attempt that did not count, and why.

The repository is public: replace your home folder's path, which holds your user name, before posting.
