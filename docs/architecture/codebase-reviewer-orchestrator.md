# Codebase reviewer orchestrator

The code that runs every reviewer of a reviewers file in its own Pi session and combines the results. It has three parts: planning and loading the models, running a review's sessions and combining their results, and controlling a run.

It is not [reviewer_orchestrator_lib.py](../../libs/reviewer_orchestrator_lib.py), which orders the stages inside a single `review` call. At present its only caller is the harness, through [orchestrate.py](../../harness/live-tests/README.md).

| File | What it does |
| :-- | :-- |
| [codebase_reviewer_planner_lib.py](../../libs/codebase_reviewer_planner_lib.py) | Which models to load and unload, and when. Pure: no I/O. |
| [codebase_reviewer_memory_lib.py](../../libs/codebase_reviewer_memory_lib.py) | What a run needs loaded, each model's memory estimate, the memory budget, and the checks made before anything loads. |
| [codebase_reviewer_models_lib.py](../../libs/codebase_reviewer_models_lib.py) | Carries a plan out in LM Studio and records what it loads. |
| [codebase_reviewer_combine_lib.py](../../libs/codebase_reviewer_combine_lib.py) | Whether a session's result can be used, and one stage's usable results merged into one. Pure. |
| [codebase_reviewer_pipeline_lib.py](../../libs/codebase_reviewer_pipeline_lib.py) | Runs each review's sessions in order, passes findings between stages, saves what they gave. |
| [codebase_reviewer_control_lib.py](../../libs/codebase_reviewer_control_lib.py) | One run per machine, its folder and state, stopping it, and when the database may be read. |
| [codebase_reviewer_recover_lib.py](../../libs/codebase_reviewer_recover_lib.py) | Adds a killed session's requests to the database, from the relay's record. |

One session is run by [pi_session_lib.py](../../libs/pi_session_lib.py). The tests (`tests/test_codebase_reviewer_*_lib.py`) need no LM Studio, `lms`, Docker or network.

## What the caller gives

`run_review` takes what it cannot know from its caller:

- the function that runs one session, and the folder the run is kept in;
- the database the sessions record into, and a function that lists the containers that could be writing it (`list_containers`, given what their names start with);
- `RecordedAs`: the two refs, the branch and the metrics database a killed session's requests are recorded under, which are the ones its sessions use.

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

- **Each session** gets a reviewers file with that one reviewer as written, but with `loadOnDemand: false` (the model
  driver loads the models, so the review tool in the container only checks). Only a classifier session is given the
  rubric. A verifier or classifier session also gets its stage's findings file, and a reasoning or verifier session the
  understanding file when there is one.
- **Order.** One review at a time, in the order given: a review goes through all its stages before the next one starts.
  The model driver is asked for the models of the review being run only, so a model that the review is done with is
  unloaded and the next review loads it again, even when every model would fit at once.
- **Several at once** (`max_running`). The model driver is asked what to load only while no session is running. With one at
  a time it is asked before every session. With more, a free slot is filled until a model runs out of work in a stage or a
  session fails; the running sessions then finish and the driver plans again. More than 4 prints a warning.
- **A model is unloaded as soon as its work in the stage is done,** while the other sessions go on, unless the next stage
  uses it too. Nothing is loaded in its place until the running sessions have finished.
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
saved. If the model driver fails before the first session, nothing runs and the run could not start.

### What is saved

Under the findings folder the caller gives, in a folder per review:

- `sessions/<stage>-<position>-<reviewer>.json`: what the session was asked, its result and the verdict on it,
  written as soon as it ends. The result holds Pi's events (`result.events`) only when the session did not pass. When an unexpected error ends the run, the sessions still running are stopped, waited for
  and saved too. A reviewer whose model could not be had ran no session, so it has no file.
- `sessions/<stage>-<position>-<reviewer>.requests.jsonl`: every request the session sent to LM Studio and its reply,
  as the relay in its container wrote them ([harness/pi](../../harness/pi/README.md)).
- `verifier-input.json` and `classifier-input.json`: what each of those stages was given.
- `understanding.json`: what the understand stage saved, as the later sessions were given it.

The combined results are returned to the caller; a report is the caller's.

The pipeline's tests use the review tool itself with only the model calls stubbed.

## Controlling a run

`codebase_reviewer_control_lib.py` is what sits around the pipeline.

- **One run per machine.** An OS file lock at `~/.claude/claude-runway/review-orchestrator.lock`, which the OS drops if
  the process dies. Every use of the orchestrator takes this one lock, because two runs would load models into the same LM Studio. A file beside it names the active run's folder.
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
- **The database is read only when nothing suggests a container may still be writing it:** every session
  returned a result that confirms its container is gone (a session that raised is a doubt, since no result came back;
  one that never started is not), and Docker lists none of the caller's containers. Then
  its integrity is checked and each session's record is matched by run id and review ID. The check never writes or creates
  it. Once it has passed, `codebase_reviewer_recover_lib.py` adds the requests of the sessions that were killed before their
  reviewer wrote them; when it does not pass, each such session is reported as not added.
- **"Complete" means clean.** A run whose reviews are complete is incomplete when a model may be left loaded, a record is
  missing or under another review ID, the integrity check fails or the database could not be read. Exit codes: 0
  complete, 1 incomplete, 2 could not start, 3 stopped.
- **A killed run** leaves its state saying `running`. `dead_runs` names the models loaded now that such a run may have
  left. Its containers stay until their own time limit. Nothing is removed or unloaded for you.

## Why plan the loads

Some machines cannot hold every model a review run needs. The planner takes **one stage at a time**, once the stage before
it is complete, and works out which of that stage's models to load together. A model used by several roles (by a reasoning
reviewer and a classifier, say) is one loaded copy.

- **Stay loaded while the run works, and are counted against the budget:** the calling model (every session needs it),
  any model that was loaded before the run, and reviewers with `loadOnDemand: false`, which must already be loaded.
- **Only models the run loaded are ever unloaded.** That includes the calling model, which is unloaded at the end if the
  run loaded it. The calling model need not be loaded beforehand, even when a reviewer that uses it says
  `loadOnDemand: false`: the run loads it.
- **A stage has only its own models loaded.** Anything else the run loaded goes when the stage starts, even when it would
  fit and a later stage uses it: the sizes are estimates, and a model that only waits can push a working one out of video
  memory. A model the stage uses that is already loaded stays. One that the next stage uses too stays after its sessions
  end, while it fits beside what the stage still needs, so it is not loaded twice.
- **When a stage's models do not all fit**, they are split into the fewest rounds that do, and a round's models are loaded
  together. The next round's models are loaded only once every session of the round has ended. A model whose work in the stage
  is done has already been unloaded by then, unless the next stage uses it. The plan is for one review: the pipeline runs each review through
  all its stages before the next, so a run of several reviews loads again for each of them, and a review that has finished
  is complete whatever becomes of the next.
- **A reviewer's model that cannot fit** beside the models that stay refuses the run before anything is loaded, with the
  figures and the ways out.
- **A calling model that does not report `tool_use`** in LM Studio's model list (or lists no `capabilities`) refuses the run
  before anything is loaded, because the calling model has to call the `review` tool.
- **More than 10 models for the plan to load and unload** are refused, because the search for the fewest rounds is exact
  and grows quickly with that number. Models that stay loaded do not count towards it.

The driver does not follow a fixed plan: before every load it looks at what LM Studio really has loaded and asks again.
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
| A request for a model list gets a server error (HTTP 5xx), times out or is cut off | Asks for the list again, up to three times in all, half a second apart, before treating the request as failed. Only the lists are asked for again this way: a load or an unload is not |

## The memory budget

The memory the models may use, in GiB. The first of these applies:

1. `--memory-gb` on the command line
2. `CLAUDE_RUNWAY_REVIEW_MODEL_MEMORY_GB`
3. A detected default: on Apple Silicon, **two thirds of unified memory**; with NVIDIA, the **largest card's** memory less
   2 GiB. These are safety margins that were chosen, not measured limits.
4. If nothing can be detected (an Intel Mac, no NVIDIA card, or LM Studio on another computer): **one reviewer model at a
   time** beside the models that stay loaded. No memory size is used then, so a model something else loads during the
   run, of any size or of none that can be estimated, does not stop this.

A budget belongs to the machine, not to a config. A value that is not a number above 0 is an error, even when
another source would win.

## What this cannot guarantee

**Choose the budget with care: it is the real protection against over-committing the machine.**

- **Estimates are coarse.** A model is taken to need the size LM Studio's `/api/v1/models` lists for it, plus **1 GiB for
  every 16,384 tokens of context** (a context that is not known counts as 16,384). Nothing is loaded to find this out. The
  context part is a rule of thumb: what a context really takes depends on the model's layers and attention heads, which LM Studio does
  not list.
- **No model is tried before it is used.** One that never ends its turn, or a classifier that cannot answer yes or no,
  shows up as failed or timed-out sessions during the run.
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
so cleans up nothing) leaves a trace. `codebase_reviewer_models_lib.left_behind(record, loaded models)` names the models loaded now
that the run may have left there, those whose load failed included. It only reports; nothing is unloaded for you. After
Ctrl+C during a load, or a load that got no answer, the run reports that model as "may be left loaded" whether or not it
is there, because LM Studio may still finish it.
