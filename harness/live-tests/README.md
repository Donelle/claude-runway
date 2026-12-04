# Live tests: the harness against real LM Studio models

These run the codebase-reviewer for real, so a change to a prompt, a parser or the grounding step is judged by what an
actual model does with it, not by a stub. **A config in `configs/` is a test.** Nothing about a test is written in Python.

`orchestrate.py` runs a config with every reviewer in a Pi session of its own, in a Docker container, through the harness
orchestrator (`../orchestrator/README.md`). In Claude Code, `/cr-gh-run-harness` lists the configs, asks which to run,
runs it and reports the result.

It needs Docker, the harness image (`docker build -t claude-runway-pi:dev harness/pi`), LM Studio with its server enabled
and the config's models downloaded. A run takes minutes, so run them by hand.

## Commands

```
.venv/bin/python harness/live-tests/orchestrate.py list
.venv/bin/python harness/live-tests/orchestrate.py precheck
.venv/bin/python harness/live-tests/orchestrate.py run <config name or path> [--runs N] [--plan-only] [--memory-gb N] [--timeout S]
.venv/bin/python harness/live-tests/orchestrate.py stop
```

On Windows use `.venv\Scripts\python.exe`.

| Command | What it does |
| :--- | :--- |
| `list` | Every config in `configs/`: runnable (with its stages, changes, runs and calling model), or every reason it is not. With LM Studio not answering, it says the models were not checked. Loads nothing |
| `precheck` | Takes the machine's lock, then checks that no harness container is left, Docker, the image, LM Studio, the memory budget and the branch's tags. Creates the database when it is missing, without opening one that is there. Fetches missing tags (`git fetch --no-tags`, those of the live branch only). Names models a killed run may have left. Removes and unloads nothing |
| `run` | The precheck, then the test, one line for each event, and a report. A config anywhere can be run by its path. `--runs` replaces the config's `testing.runs`. `--timeout` is one session's limit in seconds (default 600). **`--plan-only` only shows the model load plan:** it needs the config and LM Studio, takes no lock, creates and loads nothing |
| `stop` | Run it from another terminal. Asks the active run to stop, waits for it, and says what it unloaded, what may be left and whether any harness container remains. While a run is still in its precheck there is nothing to ask yet: run it again. **It asks only the run it finds first.** If it then sees another one holding the lock, it says so, leaves it running and does not check containers, which may be that run's: run `stop` again to stop it |

Ctrl+C in the run's own terminal stops it too. Exit codes of `run`: **0** complete and clean; **1** incomplete (a
reviewer failed or reported a problem, a check failed, a model may be left loaded, or the database could not be read or
does not hold every record), or its report could not be made; **2** could not start; **3** stopped. `precheck`: 0 or 2.
`stop`: 0 when no run is active or the stopped one left nothing; 2 when it could not do its job (it could not open the
lock or write the stop request); else 1.

**Keep everything else off LM Studio while a run is going,** this toolkit's compression hook and tools included: they can
load a model that takes the memory the run needs, and a run is then refused.

## A config

A config is a reviewers file (`reviewers`, `rubric`) with `stages` (left out: every stage an active reviewer has) and
`testing`:

```json
"testing": {"changes": ["change-6"], "runs": 1, "callerModel": "<id from lms ls>", "maxRunning": 1}
```

| Key | Meaning | Default |
| :--- | :--- | :--- |
| `callerModel` | The model Pi calls the review tool with | required |
| `changes` | The changes of the `harness-live-tests` branch to review | every change in `answer_key.json`; with no reasoning stage, every change that has fixed findings |
| `runs` | How many times to review each change; `--runs` replaces it | 1 |
| `maxRunning` | How many sessions run at once | 1 |

The memory budget belongs to the machine, so it is not a config setting (see `../orchestrator/README.md`). Neither
`testing` nor `stages` reaches a session's reviewers file. A config is refused with every reason found: an unknown key
(at the top or under `testing`); a `translator`, `definitionFile` or a `promptFile` the Pi driver will not copy into a
container; no `callerModel`; an unknown change; a selected stage with no active reviewer; fixed findings that are missing
or that the review tool would refuse; or anything the review tool's own validator refuses. `list` also says what depends
on the machine: a model that is not downloaded or does not fit the memory budget, or one already loaded with too little
context. It loads nothing.

**To add a test**, put a config in `configs/`. **To try other models**, copy a config, change the model ids to ones
`lms ls` shows, and run it. A model's id is what LM Studio lists, and it can change when a second build of the same model
is installed, so name the build in the config's file name.

## The configs that ship

Every one names its changes and its calling model, which is `google/gemma-4-12b` for all of them. **Never load a model
of 14B or larger on the MacBook;** the limit does not apply to the Windows desktop. One id covers both builds of that
model: LM Studio serves the build that is installed and, with both installed, the selected variant (`lms ls
google/gemma-4-12b` lists them). The Mac runs below used the 4-bit MLX build.

The MLX configs called `google/gemma-4-e4b` before. With it, one `classifier-mlx-qwen-7b-4bit` run on the Mac had 5 of
10 reviews usable: in the other 5 no `review` call succeeded. With `google/gemma-4-12b` one run of the same config had 9
of 10, and the tenth was refused for invalid parameters, so a run may still end incomplete. That is one run each, and no
other MLX config has been run since the change.

| Config | Stages | Reviewer models | Changes | Runs on |
| :--- | :--- | :--- | :--- | :--- |
| `reasoning-gguf-llama-3.2-3b` | reasoning | `bartowski/llama-3.2-3b-instruct` (Q4_K_S GGUF) | 6 | any platform |
| `reasoning-gguf-seed-coder-8b` | reasoning | `seed-coder-8b-instruct` (Q4_K_S GGUF) | 6 | any platform |
| `reasoning-mlx-qwen-7b-4bit` | reasoning | `qwen2.5-coder-7b-instruct-mlx` | 6 | Apple Silicon |
| `reasoning-mlx-qwen-7b-4bit-promptfile` | reasoning | the same, with `prompts/reasoning-lines.md` as the whole prompt | 6 | Apple Silicon |
| `reasoning-mlx-qwen-7b-8bit` | reasoning | `qwen2.5-coder-7b-instruct` (8-bit MLX) | 6 | Apple Silicon |
| `reasoning-mlx-llama-3.1-8b-4bit` | reasoning | `meta-llama-3.1-8b-instruct` (4-bit MLX) | 6 | Apple Silicon |
| `reasoning-mlx-llama-3.2-3b-4bit` | reasoning | `llama-3.2-3b-instruct@4bit` | 6 | Apple Silicon |
| `reasoning-mlx-llama-3.2-3b-8bit` | reasoning | `llama-3.2-3b-instruct@8bit` | 6 | Apple Silicon |
| `pipeline-mlx-qwen-7b-deepseek-7b` | reasoning, verifier | `qwen2.5-coder-7b-instruct-mlx`, `deepseek-r1-distill-qwen-7b@4bit` | 6 | Apple Silicon |
| `pipeline-mlx-qwen-7b-deepseek-7b-8bit` | reasoning, verifier | `qwen2.5-coder-7b-instruct-mlx`, `deepseek-r1-distill-qwen-7b@8bit` | 6 | Apple Silicon |
| `pipeline-mlx-qwen-7b-deepseek-llama-8b` | reasoning, verifier | `qwen2.5-coder-7b-instruct-mlx`, `deepseek-r1-distill-llama-8b` | 6 | Apple Silicon |
| `pipeline-mlx-qwen-7b-8bit-deepseek-7b` | reasoning, verifier | `qwen2.5-coder-7b-instruct`, `deepseek-r1-distill-qwen-7b@4bit` | 6 | Apple Silicon |
| `pipeline-mlx-qwen-7b-8bit-deepseek-llama-8b` | reasoning, verifier | `qwen2.5-coder-7b-instruct`, `deepseek-r1-distill-llama-8b` | 6 | Apple Silicon |
| `pipeline-mlx-qwen-7b-deepseek-7b-classifier-qwen-7b` | all three | `qwen2.5-coder-7b-instruct-mlx` (reasoning and classifier), `deepseek-r1-distill-qwen-7b@4bit` | 6 | Apple Silicon |
| `pipeline-mlx-qwen-7b-deepseek-7b-classifier-qwen-7b-caller-gemma-12b` | all three | the same, with `contextLength` 16384 and the verifier id without `@4bit` | 6 | Apple Silicon |
| `pipeline-gguf-qwen-7b-deepseek-7b-classifier-qwen-7b-caller-gemma-12b` | all three | `qwen2.5-coder-7b-instruct` and `deepseek-r1-distill-qwen-7b` (both Q4_K_M GGUF), `contextLength` 16384 | 6 | any platform |
| `verifier-mlx-deepseek-7b` | verifier | `deepseek-r1-distill-qwen-7b@4bit` | 1, 2, 3, 4, 6 | Apple Silicon |
| `verifier-mlx-deepseek-7b-8bit` | verifier | `deepseek-r1-distill-qwen-7b@8bit` | 1, 2, 3, 4, 6 | Apple Silicon |
| `verifier-gguf-deepseek-llama-8b` | verifier | `deepseek-r1-distill-llama-8b` | 1, 2, 3, 4, 6 | any platform |
| `classifier-mlx-qwen-7b-4bit` | classifier, 2 runs | `qwen2.5-coder-7b-instruct-mlx` | 1, 2, 3, 4, 6 | Apple Silicon |
| `classifier-gguf-qwen-7b` | classifier, 2 runs | `qwen2.5-coder-7b-instruct` (Q4_K_M GGUF) | 1, 2, 3, 4, 6 | any platform |

**Runs on.** MLX builds run on Apple Silicon only; GGUF builds run on any platform LM Studio runs on. An id can resolve
to a different build on another machine: `qwen2.5-coder-7b-instruct` is an 8-bit MLX build on the Mac and a Q4_K_M GGUF
build on the Windows desktop, and `meta-llama-3.1-8b-instruct` can be served as a GGUF build there too. So the same
config can test different builds on the two machines. `prompts/README.md` maps the models that were measured to their
source and quant, and has the numbers of two other Llama-3.1-8B builds that have no config here. The classifier models
that were tried and have no config are in `../README.md` ("Code Classifier Models").

On the Mac the three-stage MLX config with the gemma 12B caller has completed once with a budget that holds every model
(32 GiB) and once with one that does not (18 GiB, set with `--memory-gb`): one run each, which says nothing about how
reliably it completes or how well it reviews. On the Windows desktop (RTX 5090), with nothing loaded, `--plan-only`
showed all three models of the GGUF three-stage config fitting in the detected 29.84 GiB budget (estimates: 9.74 GiB for
the calling model and 5.33 GiB for each of the other two).

**Both three-stage `-caller-gemma-12b` configs use the same verifier id**, so it means whichever build of that model is
installed. LM Studio lists it without a suffix such as `@4bit` when only one build is there; with a second one, change
the id to what `lms ls` shows.

## A verifier or classifier alone

A config with no reasoning stage tests that reviewer type's code. Its sessions start from **fixed findings** instead of
ones a model raised:

```
findings/verifier/<change>.json     what a verifier run is given: the branch's bugs and decoys, and one wrong quote
findings/classifier/<change>.json   what a classifier run is given: clear matches, style-only, no match, several matches
findings/expected.json              which findings grounding must drop (read here; never given to a container)
```

Each is a findings file in the review tool's own format. **Nothing in one says which finding is right:** every finding has
the class `uncategorized` and the reviewer `fixture`, and a classifier file calls every one `unchecked`. A change with no
bug or decoy (`change-5`) has no file. A config with both a verifier and a classifier stage starts from the verifier's
files.

Such a run passes or fails on the **code**, whatever the model answers. The report lists each check; a failed one makes
the run incomplete (exit 1).

| Check | Applies to | Fails when |
| :--- | :--- | :--- |
| every review ran with no stage errors | every such run | a reviewer failed or reported a problem, or a stage has no result |
| grounding kept every valid quote and dropped each wrong one | a verifier run | a finding was dropped that should not be, one in `expected.json` was kept, one is missing, or the results hold one that was not given or hold one more often than it was given |
| every finding given to the classifiers got a usable answer | a run with a classifier | one came back unchecked, an answer is missing, or an answer is for a finding the classifiers were not given. After a verifier they are given what it did not reject |
| each average repeats from run to run (within 0.1) | a run with a classifier | an entry's average for one finding moved more than that between runs. With one run it is "not checked", so classifier configs set `runs: 2` |

A verifier run also scores what stands after verification against the answer key. A classifier run has no score.

## Reply formats: `lines` and `json`

A reasoning reviewer's `replyFormat` is `lines` or `json`, and some models do better with one than the other. To compare
them, run a reasoning config once with each: copy it, change `replyFormat`, and run the copy by its path (a `promptFile`
is relative to the config's folder). The report's `Readable` column says how many replies could be read.

## The report, scores and the answer key

**The report** is `report.json` and `report.md` in `logs/<date-time>-<config>/`, beside the findings of every session.
That folder is outside everything a container can see, and Git ignores it. It is written for every run that got as far
as having a folder. Every session runs on the **calling model**, which calls the review tool; the tool then asks the
reviewer's own model. A session can therefore fail on the calling model's tool call before its reviewer is asked
anything: the error is listed under the reviewer, and that reviewer shows 0 requests.

Each review is scored before verification (every usable reasoning reviewer's own findings, a repeat counted once), per
reasoning reviewer, and after verification when a verifier stage ran. **What was not measured is "not scored", never
zero found**, and a score from a stage that lost a reviewer is marked partial.

[`answer_key.json`](answer_key.json) holds each change's bugs and decoys (file, line, claim and the kind of evidence it
takes: `diff`, `same-file` or `other-file`). The scoring rules and the table of the branch are in
[../README.md](../README.md). The key is never on the branch and never given to a container: the Pi driver mounts `libs/`
and `mcpservers/` of this checkout, the harness database folder and what it copies for the session, and nothing else.

**Baselines.** None ships. A `<config name>.baselines.json` beside a config is compared with a run's totals, and a missed
bar is reported without changing the exit code:

```json
{"measured": "2026-11-08", "model": "some-model", "runType": "live",
 "metadata": {"tags": [
   {"tagId": "change-1",
    "bugs":   [{"id": "B1", "file": "libs/qdrant_batch_store.py", "line": 99, "class": "wrong-argument-order",
                "claim": "the first two arguments are swapped", "evidence": "other-file"}],
    "decoys": [{"id": "D1", "file": "libs/qdrant_batch_store.py", "line": 91,
                "claim": "two processes can both create the collection", "evidence": "other-file"}]},
   {"tagId": "change-5", "clean": true, "bugs": [], "decoys": []}]},
 "expect": {"min_other_file_found": 1, "max_clean_false_positives": 0}}
```

`metadata.tags` is what the bars were counted on, in the shape of `answer_key.json`. They are compared only when the file
is `live` with a measured date and bars, was counted on the same changes with the same bugs and decoys, and the run is
complete; otherwise the report says why not.

| `expect` key | Meaning (per run, on what stands after verification when a verifier ran) |
| :--- | :--- |
| `min_diff_found`, `min_same_file_found`, `min_other_file_found` | bugs of that evidence kind found, at least |
| `max_diff_decoy_alarms`, `max_same_file_decoy_alarms`, `max_other_file_decoy_alarms` | decoys of that kind alarmed, at most |
| `max_clean_false_positives` | findings on a `clean` change, at most |

## Where a run is recorded

Each session writes its own record into one database, `logs/db/codebase-reviewer.db` (one per machine, kept between runs,
separate from the real one under `~/.claude`). The report says whether every session's record is there. See
[../pi/README.md](../pi/README.md).

The unit tests of all this are in `tests/test_harness_orchestrator_*.py` and, for the scoring, `tests/test_harness_live_scoring.py`
(`.venv/bin/python -m unittest discover -s tests`);
they need no LM Studio, Docker or network.
