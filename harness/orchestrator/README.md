# The harness orchestrator

The code that runs every reviewer of a codebase-reviewer config in its own Pi session and combines the results. It has
three parts: planning and loading the models, running a review's sessions and combining their results, and controlling a
run. **The commands that use it are `../live-tests/orchestrate.py`** (`list`, `precheck`, `run`, `stop`; see
`../live-tests/README.md`). What knows about tests (configs, the branch's changes, scores and the report) is under
`../live-tests/`; nothing in this folder does.

A development tool, not product code: CI does not lint or type-check `harness/`. The tests for this folder
(`tests/test_harness_orchestrator_*.py`) need no LM Studio, `lms`, Docker or network.

| File | What it does |
| :-- | :-- |
| `orchestrator_planner.py` | Which models to load and unload, and when. Pure: no I/O. |
| `orchestrator_memory.py` | What a run needs loaded, each model's memory estimate, the memory budget, and the checks made before anything loads. |
| `orchestrator_models.py` | Carries a plan out in LM Studio, checks each model, and records what it loads. |
| `plan_check.py` | Previews a plan on this machine, and can try it out with no review sessions. |
| `orchestrator_combine.py` | Whether a session's result can be used, and one stage's usable results merged into one. Pure. |
| `orchestrator_pipeline.py` | Runs each review's sessions in order, passes findings between stages, saves what they gave. |
| `orchestrator_control.py` | One run per machine, its folder and state, stopping it, and when the harness database may be read. |
| `shared_db_check.py` | Checks that several containers can record into one reviewer database (see `../pi/README.md`). |

## Running a review's sessions

`run_pipeline` takes the reviews, the reviewers file, the model driver, and **a function that runs one session** and
returns the driver's `RunResult`. It is not told which change a review is of or where the answers are: the caller binds
those. A review's stages run in order (reasoning, then verification and classification, as selected); reviews are
independent. A selection with no reasoning stage is refused, since starting from fixed findings is not built yet.

The demand it is given (what each stage needs loaded, which the model driver plans from) must be the one made from the
same reviewers file: one with a reviewer of a stage missing, added or out of order is refused. **A demand that leaves out
a whole stage is accepted**, because that is how stages are selected, so the caller has to mean it.

- **Each session** gets a reviewers file with that one reviewer as written, but `loadOnDemand: false` (the model driver
  loads the models, so the review tool in the container only checks), and the rubric. A verifier or classifier session
  also gets its stage's findings file.
- **Order.** When every model fits at once, one review is finished before the next; otherwise one stage runs for every
  review before the next stage.
- **Several at once** (`max_running`). The model driver is only asked while no session is running, because it may unload
  a model. With one at a time it is asked before every session. With more, a free slot is filled until a model runs out
  of work in a stage or a session fails; the running sessions then finish and the driver plans again. More than 4 prints
  a warning.
- **Stop.** No session starts after the signal, and running ones get the same signal. A stage with a stopped or unstarted
  session is not combined.

### Combining

The results are merged with the review tool's own functions, so that for the same replies, **with every reviewer
usable**, they match its all-in-one review. (The failure rules below are stricter than the tool's: if no verifier is
usable, for one, the classifier is skipped here.) Two things are needed for the match:

- **Reviewers are combined in the review tool's order, not config order.** The tool groups reviewers by model and runs
  those that must already be loaded (`loadOnDemand: false`) first. Merging depends on order, so config order could give
  a merged finding another main claim.
- **With a classifier and no verifier, the pipeline grounds the findings itself** (the caller gives a function that reads
  a changed file), because the tool drops a finding whose quoted code is not there even when no verifier is active.

A line number above what a findings file allows (a model can invent one) is lowered to the limit, so that it does not
fail every verifier. **This is the one exception to the match:** two findings of one file and class whose line ranges are
apart only above the limit overlap once lowered, so the merged reasoning findings hold one, with the other claim as its
alternate, where the tool lists two. A verifier gets the lowered numbers either way, and checks each claim.

### When a reviewer fails

**A session can pass while its reviewer failed**, so each result is looked into. A reviewer failed when its session
could not run or did not pass; saved no results file of its stage, or more than one (nothing says which call was the
review); saved one for another review; has an `error` in its entry, or no entry when there was something to check; sent
requests and got no readable reply; or saved data of the wrong shape, two entries for the reviewer included. A
classifier failed too when its results list other findings than it was given, or an answer does not rate each rubric
entry once (an entry left out would count as 0, "does not fit"). A failed reviewer's output is saved and not combined.
No session is retried.

| What happened | Later stages | Run |
| :-- | :-- | :-- |
| Every reviewer usable, no problems | run | complete |
| A reviewer failed, or its model could not be had, and others are usable | run on the usable results | incomplete |
| A usable reviewer reported a problem (an unread reply, say) | run | incomplete |
| No usable reviewer, or the verifiers' lists of grounded findings differ | skipped | incomplete |
| Nothing to pass on: no findings, all ungrounded, or all rejected | skipped as "nothing to check" | unchanged |

Warnings alone do not make a run incomplete. A verifier with nothing grounded has no entry in its results and is not a
failure.

The run itself ends early, as incomplete with what was done, if the model driver cannot go on or a result cannot be
saved. If the driver's checks before the first session fail, nothing runs.

### What is saved

Under the findings folder the caller gives, in a folder per review:

- `sessions/<stage>-<position>-<reviewer>.json`: what the session was asked, its whole result and the verdict on it,
  written as soon as it ends. When an unexpected error ends the run, the sessions still running are stopped, waited for
  and saved too. A reviewer whose model could not be had ran no session, so it has no file.
- `verifier-input.json` and `classifier-input.json`: what each of those stages was given.

The combined results are returned to the caller; the report is the test side's (`../live-tests/orchestrator_report.py`).

The pipeline's tests use the review tool itself with only the model calls stubbed. For its runs with real sessions, see
"Checked for real through the commands".

## Controlling a run

`orchestrator_control.py` is what sits around the pipeline.

- **One run per machine.** An OS file lock at `~/.claude/claude-runway/harness-orchestrator.lock`, which the OS drops if
  the process dies. A file beside it names the active run's folder.
- **A run's folder** (`<date-time>-<name>`) holds `state.json`, `models.jsonl` (the model record), `findings/` and a stop
  request when there is one.
- **Stopping.** `stop_run` writes the request into the active run's folder and waits for the lock to be freed. It
  asks only the run it finds first: if it then sees another one holding the lock, it stops waiting and names it without
  asking it to stop. (Nothing tells a run that started afterwards from one whose name a killed run left behind, so in
  the second case `stop` has to be run again.)
  `run_controlled` runs the work in a worker thread while the main thread watches for the request. Ctrl+C, `SIGTERM` and
  (not on Windows) `SIGHUP` set the same stop signal; a second Ctrl+C does not interrupt the cleanup. A stop during a
  model load takes effect when the load returns.
- **Sessions must be started with `pi_driver.spawn_isolated`.** Otherwise a terminal's Ctrl+C also reaches the `docker`
  client, which exits at once, often before the session sees the stop: on macOS, 2 of 5 stopped sessions were then judged
  failed. With it, 5 of 5 were judged stopped.
- **The harness database is read only when nothing suggests a container may still be writing it:** every session
  returned a result that confirms its container is gone (a session that raised is a doubt, since no result came back;
  one that never started is not), and Docker lists no `claude-runway-pi-` or `claude-runway-db-check-` container. Then
  its integrity is checked and each session's record is matched by run id and review ID. It is never written or created.
- **"Complete" means clean.** A run whose reviews are complete is incomplete when a model may be left loaded, a record is
  missing or under another review ID, the integrity check fails or the database could not be read. Exit codes: 0
  complete, 1 incomplete, 2 could not start, 3 stopped.
- **A killed run** leaves its state saying `running`. `dead_runs` names the models loaded now that such a run may have
  left. Its containers stay until their own time limit. Nothing is removed or unloaded for you.

### Run control, checked for real

2026-11-28, MacBook (Apple M5 Max, 48 GiB), Docker 29.9.3. A temporary script bound `change-6` to `run_review`: two
reasoning reviewers and the calling model, all `google/gemma-4-e4b` (MLX, 4-bit), two sessions at once.

| Run | Result |
| :-- | :-- |
| Left to finish | Incomplete, exit 1: one session was usable; the other's `review` call hit the model's output token limit. Database read, integrity ok, the usable session's record matched and the other was "unconfirmed" |
| `stop_run` from another process, two sessions running | Both judged stopped, exit 3; no container left and the model unloaded 1.5 s after the request |
| `stop_run` during the model load | The load finished, no session started, the model was unloaded; exit 3 |
| Ctrl+C (typed into a pseudo-terminal), a second model loaded by hand first | Both judged stopped, exit 3; only the run's model was unloaded |
| `kill -9` with two sessions running | The lock was freed; both containers and the model stayed; `dead_runs` named the model; the database check refused to read while the containers were listed |

### Checked for real through the commands

2026-11-28, the same machine. A temporary three-stage config on `change-6`: calling model `google/gemma-4-e4b`;
reasoning `meta-llama-3.1-8b-instruct` and `google/gemma-4-e4b`; verifier `deepseek-r1-distill-qwen-7b`; classifier
`meta-llama-3.1-8b-instruct`; one session at a time. It tests the mechanism, not review quality.

| Command | Result |
| :-- | :-- |
| `precheck` | Every check passed |
| `run --plan-only`, 32 and 21 GiB | 2 loads and 4 loads besides the calling model; nothing loaded or created |
| `run`, 32 GiB (detected) | Complete, exit 0, in 210 s: all 4 sessions usable, findings passed through all three stages, all 4 records matched in a database that passed its integrity check, nothing left loaded and no container left. 2,272 MiB of swap was in use afterwards; it was not read beforehand |
| `stop` from a second process during a review, 21 GiB, the calling model loaded by hand first | Exit 3; `stop` returned after 1.2 s with the report written, no container left and only the run's model unloaded. Swap did not change |
| The same, during a model load | The load finished, no session started, only the run's model was unloaded; exit 3 |

2026-11-29, the same machine. A second config, since saved as
`../live-tests/configs/pipeline-mlx-qwen-7b-deepseek-7b-classifier-qwen-7b-caller-gemma-12b.json`: it is
`pipeline-mlx-qwen-7b-deepseek-7b-classifier-qwen-7b.json` with each reviewer's `contextLength` at 16384. Calling model
`google/gemma-4-12b` (GGUF, Q4_K_M); reasoning and classifier `qwen2.5-coder-7b-instruct-mlx` (MLX, 4-bit); verifier
`deepseek-r1-distill-qwen-7b` (MLX, 4-bit). The first two rows ran all three stages on `change-6`; so did the Ctrl+C and
`kill -9` rows. The other three ran reasoning only, on `change-6` and `change-5`, at 32 GiB. One run each.

| Check | Result |
| :-- | :-- |
| `run`, 18 GiB (not everything fits) | Complete, exit 0: 3 of 3 sessions usable, 4 loads besides the calling model, 3 of 3 records, integrity ok, nothing left |
| `run`, 32 GiB (everything fits) | Complete, exit 0: 3 of 3 sessions usable, 2 loads besides the calling model, 3 of 3 records, integrity ok, nothing left |
| `maxRunning: 2` | Two containers seen at once; both sessions usable and recorded, integrity ok, exit 0 |
| Unexpected error while one of two sessions was still running (a throwaway script made the progress callback raise) | Exit 1 with the error in the report; both sessions' results saved, one usable and the one still running stopped; neither review scored; no container or model left |
| Failed save (a directory put where the first session's file goes) | Exit 1 with the error in the report; the second session never started; no container or model left |
| Ctrl+C (typed into a pseudo-terminal) during a review, `google/gemma-4-e4b` loaded by hand first | Exit 3 within 1.5 s, report written; the session judged stopped; no container left and only the hand-loaded model still loaded |
| `kill -9` during a review, then `precheck` | `precheck` failed, naming the leftover container and the three models the dead run may have left, and removed and unloaded nothing. The container then ended by itself; after the models were unloaded by hand `precheck` passed, and the database passed its integrity check |

Earlier lower-budget runs with other calling models ended incomplete because Pi refused a `review` call's arguments and
the session had no successful retry: `google/gemma-4-e4b` put `type` inside `params`, and
`meta-llama-3.1-8b-instruct` (8-bit MLX) sent `params` as a string.

Not checked for real: a second Ctrl+C during cleanup, `SIGTERM`, a hangup, and anything on Windows.

**Changed after these live checks, and covered by unit tests only:** `stop` asks only the run it finds first; the `git`
commands that set a session up run outside the terminal's process group (so a Ctrl+C during setup should leave the
session stopped, not failed); and a run whose report cannot be made is recorded as incomplete.

## Windows checklist

The live checks of the commands on Windows: the memory budget and plan preview, `stop` during a review and during a model
load, and Ctrl+C. **They have not been run yet.** The expected lines below come from the code and, for the preview and the
hand-loaded model, from trying them on the Windows desktop (RTX 5090, 32 GB VRAM).

**If the mechanism fails a check, stop and take it to the owner. Do not work around it.**

### Set up

Use PowerShell in the repository's root, with the branch under test checked out and nothing uncommitted. In **each**
terminal you use, run:

```powershell
$py = ".venv\Scripts\python.exe"
$orch = "harness\live-tests\orchestrate.py"
$cfg = "pipeline-gguf-qwen-7b-deepseek-7b-classifier-qwen-7b-caller-gemma-12b"
```

| Step | Command | What to see |
| :-- | :-- | :-- |
| Note the commit | `git rev-parse --short HEAD` and `git status --short` | A commit id, and nothing from the second |
| Start Docker Desktop and build the image | `docker build -t claude-runway-pi:dev harness/pi` | The build succeeds |
| Start LM Studio's server | `lms server status` | It is running |
| Check the models | `lms ls` | `google/gemma-4-12b`, `qwen2.5-coder-7b-instruct`, `deepseek-r1-distill-qwen-7b` and `llama-3.2-3b-instruct`. The builds the checks expect are GGUF `Q4_K_M` for the first three (`../live-tests/README.md`) |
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
fetches the `harness-live-tests` tags if they are missing and creates the harness database if there is none.

### 1. Budget and plan preview

```powershell
& $py $orch run $cfg --plan-only
$LASTEXITCODE
lms ps
```

**Pass:**
- `budget: 29.84 GiB (detected: the largest NVIDIA card's 31.84 GiB less 2.00 GiB)`. Check it against your card's memory,
  and note it if it differs. `--memory-gb` and `CLAUDE_RUNWAY_HARNESS_MODEL_MEMORY_GB` both replace the detected figure,
  so use neither for this check.
- Three models, each at context 16384; `2 load(s), 10.66 GiB loaded in all`; `everything fits at once`.
- It ends `plan only: nothing was loaded`, the exit code is 0, and `lms ps` still shows nothing.

### One normal run first

Not one of the required checks. It shows that the setup works, so that a setup problem is not taken for a fault in
`stop`.

```powershell
& $py $orch run $cfg
$LASTEXITCODE
lms ps
```

**Pass:** `the run is complete (exit 0)`, three sessions `usable`, nothing loaded afterwards, and `report.md` (its path is
printed) shows `Integrity: ok` with 3 sessions recorded. One run says nothing about review quality. If it is incomplete,
read why in the report before you go on.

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
- `report.md` says `Loaded before: llama-3.2-3b-instruct; after: llama-3.2-3b-instruct` and `Integrity: ok`.

### 2. `stop` during a review

1. In terminal B, type `& $py $orch stop` and **do not press Enter yet**.
2. In terminal A: `& $py $orch run $cfg`
3. When A shows `reasoning 'general' started`, press Enter in B.
4. When both have ended, run `$LASTEXITCODE` in each, then check the cleanup.

It counts only if A's `a stop was asked for` line comes **after** a session's `started` line and **before** that session's
own ending line. If the session ended first, run it again.

**Pass:**
- A shows ``a stop was asked for (`stop`): finishing up``, then the running session as `stopped`, **not** `failed`, and
  ends `the run is stopped (exit 3)`. Its exit code is 3.
- B shows `the run ended: stopped` and `no harness container is left`. Its exit code is 0.
- Cleaned up, as above.

### 3. `stop` during a model load

The same, but press Enter in B as soon as A shows `loading google/gemma-4-12b`. A load takes only a few seconds, so be
ready. It counts only if `a stop was asked for` comes **between** a `loading <model>` line and that model's
`loaded <model>` line. If not, run it again.

**Pass:**
- The load is left to finish (`loaded <model>`), and **no** session `started` line follows.
- A ends `the run is stopped (exit 3)`, and that model is among those `unloaded at the end`.
- B shows `the run ended: stopped` and `no harness container is left`. A's exit code is 3 and B's is 0.
- Cleaned up, as above.

### 4. Ctrl+C

Press the keys yourself: the real keypress is what is being checked. Do not pipe or redirect the run's output.

1. In terminal A: `& $py $orch run $cfg`
2. When it shows `reasoning 'general' started`, press **Ctrl+C once** in A.
3. When it has ended, run `$LASTEXITCODE`, then check the cleanup.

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

## Why plan the loads

Some machines cannot hold every model a review run needs. The planner works out, before anything is loaded, which models
to load, when, and which can stay loaded from one stage to the next, so that the least data is loaded. A model used by
several roles (a reasoning reviewer that is also the classifier, say) is one loaded copy.

- **Stay loaded while the run works, and are counted against the budget:** the calling model (every session needs it),
  any model that was loaded before the run, and reviewers with `loadOnDemand: false`, which must already be loaded.
- **Only models the run loaded are ever unloaded.** That includes the calling model, which is unloaded at the end if the
  run loaded it. The calling model need not be loaded beforehand, even when a reviewer that uses it says
  `loadOnDemand: false`: the run loads it.
- **If every other model fits beside those**, each is loaded once, and one review can be finished before the next starts.
- **If not**, each stage runs for every review before the next stage starts. That loads no more than the best plan for a
  single review would, but no review is complete until the last stage.
- **A reviewer's model that cannot fit** beside the models that stay refuses the run before anything is loaded, with the
  figures and the ways out.
- **More than 10 models for the plan to load and unload** are refused, because the search is exact and grows quickly with
  that number. Models that stay loaded do not count towards it.

The driver does not follow a fixed plan: before every step it looks at what LM Studio really has loaded and plans again.
A skipped stage, a failed load and a model something else loaded all go through that one path.

| What happens during a run | What the driver does |
| :-- | :-- |
| Something else loads a model | Counts it against the budget and never unloads it |
| What the run loaded no longer fits | Unloads its own models until the rest fits |
| A model the run loaded disappears | Loads it again when it is needed |
| LM Studio answers a load with an error | Unloads its other models and tries that one alone, once. If that works, it never holds that set together again; if not, that model's reviewers are "could not load" and the run goes on (the run stops if it is the calling model) |
| A load gets no answer: a timeout or a dropped connection, a gateway's 408, 502 or 504 included | Does not ask again, since LM Studio may still be carrying it out and a second request could load a second copy. That model's reviewers are "could not load" (the run stops if it is the calling model), and at the end it is reported as "may be left loaded" even if it never turned up |
| A model whose load failed turns out to be loaded, then or later in the run | Reports it as "may be left loaded" and does not unload it, since nothing shows the run loaded it |
| An unload fails | Counts the model as still loaded, so its memory is never taken as free: beside it, loads only what still fits in the budget, and with no budget no other reviewer model. A calling model that is lost is still loaded again (within the budget, when there is one). The model's own work goes on, and the unload is tried again when the run ends |
| No room is left for a reviewer | Reports that reviewer unavailable; nothing is loaded over the budget |
| LM Studio answers a request for its model list with a server error (HTTP 5xx) | Asks for the list again, up to three times in all, half a second apart, before treating the request as failed. Only the list is asked for again this way: a load or an unload is not |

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

The **model checks** need every model loaded once, so they are the plan's first stage. Each model must end its turn when
asked for one word (40 tokens; 2000 for the calling model and a verifier, which may think first), and a classifier must
answer yes or no with a probability. Every model is checked, then any failure refuses the run.

## The memory budget

The memory the models may use, in GiB. The first of these applies:

1. `--memory-gb`
2. `CLAUDE_RUNWAY_HARNESS_MODEL_MEMORY_GB`
3. A detected default: on Apple Silicon, **two thirds of unified memory**; with NVIDIA, the **largest card's** memory less
   2 GiB. These are safety margins that were chosen, not measured limits.
4. If nothing can be detected (an Intel Mac, no NVIDIA card, or LM Studio on another computer): **one reviewer model at a
   time** beside the models that stay loaded. No memory size is used then, so a model something else loads during the
   run, of any size or of none that can be estimated, does not stop this.

A budget belongs to the machine, not to a test config. A value that is not a number above 0 is an error, even when
another source would win.

## What this cannot guarantee

**Choose the budget with care: it is the real protection against over-committing the machine.**

- **Estimates are coarse.** They are LM Studio's own (`lms load --estimate-only`), or the file size times 1.4 when `lms`
  gives none (and for a remote LM Studio). On the MLX builds tried on a MacBook, LM Studio's estimate was 1.4 times the
  file size, marked "Confidence: LOW", and did not change with the context length (8,192 or 32,768, three models) or with
  1 or 4 parallel requests (one model). Estimates for GGUF builds on Windows have not been checked.
- **Nothing measures what other programs use**, and the estimates do not show what concurrent requests cost.
- **A failed load is a weak safety net.** The driver reacts to a load LM Studio refuses. An over-committed Mac may swap
  instead of refusing.
- **A load that got no answer might still be running** when the run asks for the next one. Its memory is not set aside, so
  such a load and the next one could pass the budget together until the run's next look finds it and counts it. This was
  decided after a test: LM Studio on a MacBook cancelled every load whose client gave up and closed the connection (see
  "Checked for real"). It cannot cancel what it does not see: behind a gateway that holds its own connection open, or
  after a network break that LM Studio does not notice, expect the load to go on. Neither has been tested.
- **Another program can load a model** between the driver's look and its load. While that load is running, the model is
  not counted: LM Studio lists it as `loading`, and the driver counts only `loaded`.
- If you unload and reload, while a run is going, a model that the run had loaded, the run may still treat it as its own.

## What a killed run leaves behind

The driver writes each model to the run's record **before** it asks for the load, so a run that is killed outright (and
so cleans up nothing) leaves a trace. `orchestrator_models.left_behind(record, loaded models)` names the models loaded now
that the run may have left there, those whose load failed included. It only reports; nothing is unloaded for you. After
Ctrl+C during a load, or a load that got no answer, the run reports that model as "may be left loaded" whether or not it
is there, because LM Studio may still finish it.

## Checked for real

2026-11-28, MacBook (Apple M5 Max, 48 GiB), LM Studio with MLX builds. Calling model and one reasoning reviewer
`google/gemma-4-e4b` (4-bit); a second reasoning reviewer and the classifier `meta-llama-3.1-8b-instruct` (8-bit); the
verifier `deepseek-r1-distill-qwen-7b` (8-bit). `plan_check.py --apply`, with `lms ps` also asked at each checkpoint.
This tests the mechanism, not review quality. "Loads" leaves out the calling model. "Free memory" is what
`memory_pressure -Q` reports. The three runs below were made one after another, and the swap one run used was still in
use when the next began (30, then 30, then 476 MiB at the start of each).

| Budget | Loads | What LM Studio had at each checkpoint | Most swap in use | Least free memory |
| :-- | :-- | :-- | :-- | :-- |
| 21 GiB (`--memory-gb`) | 4, as previewed | as planned | 30 MiB | 55% |
| 32 GiB (detected) | 2, as previewed | as planned | 476 MiB | 30% |
| 32 GiB, the verifier's model loaded by hand first | 1, as previewed | as planned; the run neither loaded nor unloaded that model | 1,235 MiB | 31% |

- The same three runs made earlier that day, before a change to how failed loads are handled, never had more than
  30 MiB of swap in use, so how much swapping the 32 GiB budget causes on this machine is not settled.
- Every model passed its check, the classifier's yes/no question included.
- LM Studio reported the loaded context length (`loaded_context_length`) that the driver's checks read.
- **Ctrl+C during a load** (SIGINT, 32 GiB, one model loaded by hand): the run unloaded what it had loaded, kept the hand
  loaded model, exited 3 and reported the interrupted model as "may be left loaded". That model did not appear in
  `lms ps` in the 30 seconds afterwards.
- **Not checked for real** (tested with a fake only): a load that LM Studio refuses, which means over-committing a machine
  on purpose, so how it answers one has not been seen (the driver takes an HTTP error reply as a refusal); and a load
  whose answer is lost while LM Studio sees the connection as still open. Anything on **Windows** is not done yet.

### A load the client gives up on

The same day and machine, LM Studio 0.4.29+2. A load request was given a short client timeout, so that the connection
closed while the load was under way.

| Model | Client gave up after | A load left to finish |
| :-- | :-- | :-- |
| `meta-llama-3.1-8b-instruct` | 0.2, 1.0, 2.4 and 2.5 s | about 3 to 5 s (23 s the first time that day) |
| `google/gemma-4-e4b` | 2.0 and 3.8 s | about 4.4 to 5.2 s |
| `deepseek-r1-distill-qwen-7b`, through the driver | 1.5 s | about 3 to 3.6 s |

- For all seven, LM Studio's server log said `Model load request cancelled by client disconnect`, and the model was not
  seen loaded afterwards: watched until 45 s after each of the first six requests, and for the seventh through the run and
  for 45 s after it.
- Through the driver (`plan_check.py --apply` with only that one load's timeout shortened): one request for that model
  and no second, the next model loaded after the cancel, the model reported as "may be left loaded", and nothing loaded at
  the end.
- Not tried: giving up in the last half second or so of a load, or deliberately during a slow one like that first load.
- While a load runs, `lms ps` lists the model from the start, as `idle`, so that does not show it has finished. LM
  Studio's `/api/v0/models` says `loading` (from about 0.2 s), then `loaded`.

### A model list answered with HTTP 500

In that test, LM Studio answered HTTP 500 to a list asked for just as a load started, during 2 of 4 loads that were
watched closely. Before the list was asked for again, one such answer would stop the run, and one given to the loader's
look before a load was taken for a refused load (against the fake: seven loads instead of three, and a wrong lesson that
two models cannot be held together). With the retry, on the same machine:

- 12 loads with the list asked for over and over: LM Studio gave HTTP 500 seven times, and the list never failed to be
  read (1,680 reads).
- `plan_check.py --apply` at 21 GiB: 4 loads, as previewed, every model check passed, and nothing loaded at the end.
