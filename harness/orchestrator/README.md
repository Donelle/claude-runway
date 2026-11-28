# The harness orchestrator

The code that will run every reviewer of a codebase-reviewer config in its own Pi session and combine the results. It is
being built in three parts. **What exists today is the first: planning and loading the models.** Running review sessions,
and the commands to run, watch and stop a test, are not here yet.

A development tool, not product code: CI does not lint or type-check `harness/`. The tests for this folder
(`tests/test_harness_orchestrator_*.py`) need no LM Studio, `lms`, Docker or network.

| File | What it does |
| :-- | :-- |
| `orchestrator_planner.py` | Which models to load and unload, and when. Pure: no I/O. |
| `orchestrator_memory.py` | What a run needs loaded, each model's memory estimate, the memory budget, and the checks made before anything loads. |
| `orchestrator_models.py` | Carries a plan out in LM Studio, checks each model, and records what it loads. |
| `plan_check.py` | Previews a plan on this machine, and can try it out with no review sessions. |
| `shared_db_check.py` | Checks that several containers can record into one reviewer database (see `../pi/README.md`). |

## Why plan the loads

Some machines cannot hold every model a review run needs. The planner works out, before anything is loaded, which models
to load, when, and which can stay loaded from one stage to the next, so that the least data is loaded. A model used by
several roles (a reasoning reviewer that is also the classifier, say) is one loaded copy.

- **Never unloaded, and counted against the budget:** the calling model (every session needs it), any model that was
  loaded before the run, and reviewers with `loadOnDemand: false`, which must already be loaded. Only models the run
  loaded are ever unloaded.
- **If every other model fits beside those**, each is loaded once, and one review can be finished before the next starts.
- **If not**, each stage runs for every review before the next stage starts. That loads no more than the best plan for a
  single review would, but no review is complete until the last stage.
- **A reviewer's model that cannot fit** beside the models that stay refuses the run before anything is loaded, with the
  figures and the ways out.

The driver does not follow a fixed plan: before every step it looks at what LM Studio really has loaded and plans again.
A skipped stage, a failed load and a model something else loaded all go through that one path.

| What happens during a run | What the driver does |
| :-- | :-- |
| Something else loads a model | Counts it against the budget and never unloads it |
| What the run loaded no longer fits | Unloads its own models until the rest fits |
| A model the run loaded disappears | Loads it again when it is needed |
| A load fails | Unloads its other models and tries that one alone, once. If that works, it never holds that set together again; if not, that model's reviewers are "could not load" and the run goes on (the run stops if it is the calling model) |
| A load fails, yet the model is loaded | Reports it as "may be left loaded" and does not unload it, since nothing shows the run loaded it |
| An unload fails | Loads nothing on top of it |
| No room is left for a reviewer | Reports that reviewer unavailable; nothing is loaded over the budget |

## Preview a plan, or try it out

```
.venv/bin/python harness/orchestrator/plan_check.py REVIEWERS_FILE --caller <model id>                     # preview
.venv/bin/python harness/orchestrator/plan_check.py REVIEWERS_FILE --caller <model id> --memory-gb 21
.venv/bin/python harness/orchestrator/plan_check.py REVIEWERS_FILE --caller <model id> --apply             # carry it out
```

On Windows use `.venv\Scripts\python.exe`. `REVIEWERS_FILE` is in the codebase-reviewer's own format
(`libs/codebase_reviewer_config_lib.py`); a `harness/live-tests/configs/*.json` file is not one, because of its `stages`
key. Model ids are the ones `lms ls` shows. `--reviews N` only changes the session counts printed. `--lmstudio-url`
defaults to `CLAUDE_RUNWAY_LMSTUDIO_URL`.

A **preview** asks LM Studio what it has and asks `lms` for estimates. It loads nothing and sends no model a request.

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
   time** beside the models that stay loaded.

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
- **Another program can load a model** between the driver's look and its load.
- If you unload and reload, while a run is going, a model that the run had loaded, the run may still treat it as its own.

## What a killed run leaves behind

The driver writes each model to the run's record **before** it asks for the load, so a run that is killed outright (and
so cleans up nothing) leaves a trace. `orchestrator_models.left_behind(record, loaded models)` names the models it may
have left loaded. It only reports; nothing is unloaded for you. After Ctrl+C during a load, the run reports that model
as "may be left loaded" without looking, because LM Studio can still finish a load whose request was abandoned.

## Checked for real

2026-11-28, MacBook (Apple M5 Max, 48 GiB), LM Studio with MLX builds. Calling model and one reasoning reviewer
`google/gemma-4-e4b` (4-bit); a second reasoning reviewer and the classifier `meta-llama-3.1-8b-instruct` (8-bit); the
verifier `deepseek-r1-distill-qwen-7b` (8-bit). `plan_check.py --apply`, with `lms ps` also asked at each checkpoint.
This tests the mechanism, not review quality. "Loads" leaves out the calling model. "Free memory" is what
`memory_pressure -Q` reports.

| Budget | Loads | What LM Studio had at each checkpoint | Most swap in use | Least free memory |
| :-- | :-- | :-- | :-- | :-- |
| 21 GiB (`--memory-gb`) | 4, as previewed | as planned | 8 MiB | 54% |
| 32 GiB (detected) | 2, as previewed | as planned | 30 MiB | 36% |
| 32 GiB, the verifier's model loaded by hand first | 1, as previewed | as planned; the run neither loaded nor unloaded that model | 30 MiB | 33% |

- Every model passed its check, the classifier's yes/no question included.
- LM Studio reported the loaded context length (`loaded_context_length`) that the driver's checks read.
- **Ctrl+C during a load** (SIGINT, 32 GiB, one model loaded by hand): the run unloaded what it had loaded, kept the hand
  loaded model, exited 3 and reported the interrupted model as "may be left loaded". That model did not appear in
  `lms ps` in the 30 seconds afterwards.
- **Not checked for real:** a load that LM Studio refuses (that means over-committing a machine on purpose; the handling
  is tested with a fake only), and anything on **Windows**, which is not done yet.
