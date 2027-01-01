# The harness orchestrator

The code that runs every reviewer of a codebase-reviewer config in its own Pi session and combines the results. It has
three parts: planning and loading the models, running a review's sessions and combining their results, and controlling a
run. **The commands that use it are `../live-tests/orchestrate.py`** (`list`, `precheck`, `run`, `stop`, `judge`; see
`../live-tests/README.md`). What knows about tests (configs, the change set and the report) is under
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
| `orchestrator_recover.py` | Adds a killed session's requests to the harness database, from the relay's record. |
| `shared_db_check.py` | Checks that several containers can record into one reviewer database (see `../pi/README.md`). |

## Running a review's sessions

`run_pipeline` takes the reviews, the reviewers file, the model driver, and **a function that runs one session** and
returns the driver's `RunResult`. It is not told which change a review is of or where the answers are: the caller binds
those. A review's stages run in order (understanding, reasoning, verification and classification, as selected); reviews
are independent.

**The understand stage** passes on a file of its own: the session's `understanding` section is saved as
`understanding.json`, and the reasoning and verifier sessions get its path. It needs the reasoning stage. With two
understand reviewers, their sections are merged by the review tool's own function, in the order of the reviewers file; one
that failed is part of the merge, as it is in the tool. When it gives nothing usable the review goes on without it, as the review tool does.

**A run with no reasoning stage starts from findings the caller supplies** (`supplied`, asked once for each review before
anything runs): findings for a verifier, or findings with what verification made of each for a classifier. The pipeline
writes them to the first stage's findings file, as an earlier stage would have, and goes on as usual.

The demand it is given (what each stage needs loaded, which the model driver plans from) must be the one made from the
same reviewers file: one with a reviewer of a stage missing, added or out of order is refused. **A demand that leaves out
a whole stage is accepted**, because that is how stages are selected, so the caller has to mean it.

- **Each session** gets a reviewers file with that one reviewer as written, but `loadOnDemand: false` (the model driver
  loads the models, so the review tool in the container only checks), and the rubric. A verifier or classifier session
  also gets its stage's findings file, and a reasoning or verifier session the understanding file when there is one.
- **Order.** One review at a time, in the order given: a review goes through all its stages before the next one starts.
  The model driver is asked for the models of the review being run only, so a model that the review is done with is
  unloaded and the next review loads it again, even when every model would fit at once.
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
requests and got no readable reply; or saved data of the wrong shape, two entries for the reviewer included. An
understand reviewer failed when it understood nothing (no group of files, or every group failed); an answer it could not
give is a warning. A
classifier failed too when its results list other findings than it was given, or an answer does not rate each rubric
entry once (an entry left out would count as 0, "does not fit"). A failed reviewer's output is saved and not combined.
No session is retried.

| What happened | Later stages | Run |
| :-- | :-- | :-- |
| Every reviewer usable, no problems | run | complete |
| A reviewer failed, or its model could not be had, and others of its stage are usable | run on the usable results | complete; the report names the failed reviewer |
| The only understand reviewer failed, or both did | run, without its answers | incomplete |
| A usable reviewer reported a problem (an unread reply, say) | run | complete; the report names the problem |
| No usable reviewer | skipped | incomplete |
| The verifiers' lists of grounded findings differ | run; none of the verifiers' decisions is used, and the findings go on as unchecked | complete; the report names the difference |
| Nothing to pass on: no findings, all ungrounded, or all rejected | skipped as "nothing to check" | unchanged |

Warnings alone do not make a run incomplete. A verifier with nothing grounded has no entry in its results and is not a
failure.

The run itself ends early, as incomplete with what was done, if the model driver cannot go on or a result cannot be
saved. If the driver's checks before the first session fail, nothing runs.

### What is saved

Under the findings folder the caller gives, in a folder per review:

- `sessions/<stage>-<position>-<reviewer>.json`: what the session was asked, its result and the verdict on it,
  written as soon as it ends. The result holds Pi's events (`result.events`) only when the session did not pass. When an unexpected error ends the run, the sessions still running are stopped, waited for
  and saved too. A reviewer whose model could not be had ran no session, so it has no file.
- `sessions/<stage>-<position>-<reviewer>.requests.jsonl`: every request the session sent to LM Studio and its reply,
  as the relay in its container wrote them ([harness/pi](../pi/README.md)).
- `verifier-input.json` and `classifier-input.json`: what each of those stages was given.
- `understanding.json`: what the understand stage saved, as the later sessions were given it.

The combined results are returned to the caller; the report is the test side's (`../live-tests/orchestrator_report.py`).

The pipeline's tests use the review tool itself with only the model calls stubbed.

## Controlling a run

`orchestrator_control.py` is what sits around the pipeline.

- **One run per machine.** An OS file lock at `~/.claude/claude-runway/harness-orchestrator.lock`, which the OS drops if
  the process dies. A file beside it names the active run's folder.
- **A run's folder** (`<date-time>-<name>`) holds `state.json`, `models.jsonl` (the model record), `findings/` and a stop
  request when there is one.
- **Stopping.** `stop_run` writes the request into the active run's folder and waits for the lock to be freed. It
  asks only the run it finds first (a `judge` of a finished run names itself in the lock's sidecar with `kind: judge`, so
  `stop` asks it the same way and says it is the judge; it polls the request between two findings): if it then sees another
  one holding the lock, it stops waiting and names it without
  asking it to stop. (Nothing tells a run that started afterwards from one whose name a killed run left behind, so in
  the second case `stop` has to be run again.)
  `run_controlled` runs the work in a worker thread while the main thread watches for the request. Ctrl+C, `SIGTERM` and
  (not on Windows) `SIGHUP` set the same stop signal; a second Ctrl+C does not interrupt the cleanup. A stop during a
  model load takes effect when the load returns.
- **Sessions must be started with `pi_session_lib.spawn_isolated`.** Otherwise a terminal's Ctrl+C also reaches the `docker`
  client, which exits at once, often before the session sees the stop: on macOS, 2 of 5 stopped sessions were then judged
  failed. With it, 5 of 5 were judged stopped.
- **The harness database is read only when nothing suggests a container may still be writing it:** every session
  returned a result that confirms its container is gone (a session that raised is a doubt, since no result came back;
  one that never started is not), and Docker lists no `claude-runway-pi-` or `claude-runway-db-check-` container. Then
  its integrity is checked and each session's record is matched by run id and review ID. The check never writes or creates
  it. Once it has passed, `orchestrator_recover.py` adds the requests of the sessions that were killed before their
  reviewer wrote them; when it does not pass, each such session is reported as not added.
- **"Complete" means clean.** A run whose reviews are complete is incomplete when a model may be left loaded, a record is
  missing or under another review ID, the integrity check fails or the database could not be read. Exit codes: 0
  complete, 1 incomplete, 2 could not start, 3 stopped.
- **A killed run** leaves its state saying `running`. `dead_runs` names the models loaded now that such a run may have
  left. Its containers stay until their own time limit. Nothing is removed or unloaded for you.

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
$orch = "harness\live-tests\orchestrate.py"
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
  and note it if it differs. `--memory-gb` and `CLAUDE_RUNWAY_HARNESS_MODEL_MEMORY_GB` both replace the detected figure,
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

## Why plan the loads

Some machines cannot hold every model a review run needs. The planner works out, before anything is loaded, which models
to load, when, and which can stay loaded from one stage to the next, so that the least data is loaded. A model used by
several roles (a reasoning reviewer that is also the classifier, say) is one loaded copy.

- **Stay loaded while the run works, and are counted against the budget:** the calling model (every session needs it),
  any model that was loaded before the run, and reviewers with `loadOnDemand: false`, which must already be loaded.
- **Only models the run loaded are ever unloaded.** That includes the calling model, which is unloaded at the end if the
  run loaded it. The calling model need not be loaded beforehand, even when a reviewer that uses it says
  `loadOnDemand: false`: the run loads it.
- **If every other model fits beside those**, the plan is one phase that loads them all.
- **If not**, the plan loads and unloads them stage by stage. Either way the plan is for one review: the pipeline runs
  each review through all its stages before the next, so a run of several reviews loads again for each of them, and a
  review that has finished is complete whatever becomes of the next.
- **A reviewer's model that cannot fit** beside the models that stay refuses the run before anything is loaded, with the
  figures and the ways out.
- **A calling model that does not report `tool_use`** in LM Studio's model list (or lists no `capabilities`) refuses the run
  before anything is loaded, because the calling model has to call the `review` tool.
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
asked for one word (40 tokens; 2000 for the calling model and an understand, reasoning or verifier model, which may think
first), and a classifier must answer yes or no with a probability. Each request carries the `thinking` or `reasoningEffort`
of the reviewers on that model, and of the calling model when that is the model, once for each distinct setting. Every model is checked, then any failure refuses the
run.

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
  decided after a test: LM Studio on a MacBook cancelled every load whose client gave up and closed the connection. It
  cannot cancel what it does not see: behind a gateway that holds its own connection open, or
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
