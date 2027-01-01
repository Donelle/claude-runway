# Testing the codebase-reviewer through Pi, in a container

`pi_driver.py` runs [Pi](https://pi.dev) (a coding agent) in a throwaway Docker container, gives it the reviewer's MCP server, and asks it to call the `review` tool on a change of the change set: a real commit of a public repository, with a known defect or none (see [the harness README](../README.md#the-change-set)). It tests the path a real caller takes, finding the tool over MCP and calling it. `score_run.py` lists the findings of a reasoning run's output and counts the ones on a clean change.

One run is one **session**: one container, one review of one type (`reasoning`, `verifier` or `classifier`). The driver does only that. Reading a config for a whole run, choosing reviewers, loading models, combining results and judging them belong to whoever calls it (the [orchestrator](../../docs/architecture/codebase-reviewer-orchestrator.md)). The session itself, its container and its caps are [pi_session_lib.py](../../libs/pi_session_lib.py), which knows nothing of the harness; the driver gives it the change's repository and the harness's own folders.

A development tool, not product code. CI does not run it (it needs Docker, LM Studio and real models); the driver's logic is covered by `tests/test_harness_pi_driver.py` and the session's by `tests/test_pi_session_lib.py`, both with a fake `docker`, the reader of a summary (`score_run.py`) by `tests/test_harness_pi_score_run.py`, and the shared-database check's by `tests/test_harness_shared_db_check.py`.

## Run it

```
docker build -t claude-runway-pi:dev harness/pi          # once; or add --build below
.venv/bin/python harness/pi/pi_driver.py \
    --model <caller model> \
    --config harness/live-tests/configs/pipeline-gguf-01.json
```

- `--model` is the model **Pi** calls the tool with (the caller). It must be one LM Studio lists (`lms ls`) and it must make tool calls reliably. Load it first, with the context you pass to `--context-length` (default 16384); see "Before and after" below.
- `--config` is a `harness/live-tests/configs/*.json` file; its reviewers become the reviewer's `REVIEWERS_FILE`, so the reviewer models and contexts come from where the harness already records them. It needs an active reviewer of the session's `--type`; its other reviewers are passed on as they are (a session meant to run one reviewer is given a config with one). Without `--config`, one reasoning reviewer is built from `--model` (`--reviewer-model` changes it). A `promptFile` is copied into the container (see below), and `replyFormat` (`lines` or `json`) stays each reasoning reviewer's own choice. A config that uses `translator` or a rubric `definitionFile` is refused: the driver does not copy those.
- `--type` is the review the session runs (default `reasoning`), and the driver writes Pi's prompt for it. `understand`, `verifier` and `classifier` need a `--config`. `verifier` and `classifier` run **only** that stage, on `--findings-file PATH`. The file's format is described in `libs/reviewer_files_lib.py`; a classifier's findings must each carry a `verification` status. The driver checks the file with the review tool's own reader and gives the container a read-only **copy**, so the file may sit anywhere on the host.
- `--context-file PATH` says what the change is for (`libs/reviewer_context_lib.py` has the format), and `--understanding-file PATH` hands a reasoning, verifier or classifier session a saved understanding (the `understanding` section of a results file), so the understand stage does not run (a classifier session starts from findings, so it reads the understanding and does not use it). The container gets a checked, read-only copy of each.
- `--review-id` is stored in the run's record, to group the sessions of one review. It goes into the review tool's own settings, so the Pi model never has to copy it.
- `--change` is the change the reviewer is asked to review, named as in `harness/live-tests/change_set.json` (default `change-02`: two lines replaced in one file, with a defect that can be judged from the diff). `--cache PATH` is the folder of the fetched changes (default: `harness/live-tests/logs/changes/`). A change that is not there is fetched into it from its public repository: its commit and that commit's parent, and nothing later. The driver then builds an empty scratch repository from the cache and checks the change out, so the repository holds those two commits and nothing else, and it is that repository the container is given. A change that cannot be fetched stops at once, before a model is asked or an image built.
- The reviewer model is loaded by the reviewer server when its reviewer has `loadOnDemand: true` or leaves it out (the config says), and unloaded again afterwards. With `loadOnDemand: false` the server only checks that the model is loaded, and loads and unloads nothing. The driver loads nothing.
- Other options: `--prompt` (what Pi is asked; `{repo}`, `{base}` and `{head}` are filled in with the repository's path in the container and the two tags it holds, and `{findings}`, `{context}` and `{understanding}` with those files' paths, each empty when the file is not given; the call check below applies whatever the prompt says), `--log FILE` (every event Pi emitted, written to a new file: an existing file, or any path under `~/.claude` or `~/.pi`, is refused), `--dry-run` (print the `docker run` command and stop), `--build` and `--image` (build or name the image), and the container's limits `--memory` (default `4g`), `--cpus` (`2`) and `--pids-limit` (`256`).
- A session ends after `--max-turns` turns (default 10) or `--timeout` (seconds for the whole run; default: `CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS`, else 600).
- `--mcp-timeout` (Pi's limit for one `review` call) is `--timeout` unless given. It is 60 seconds by itself, and Pi would then give up on a longer review and call again while it was still running.
- `--lmstudio-timeout` (the reviewer's limit for one LM Studio request, in seconds) is, unless given, the `CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS` of the shell that started the driver, else the reviewer's own default of 600.

### Before and after: loading and restoring models

The driver loads and unloads nothing in LM Studio, so a run starts and ends with whatever you left loaded. To keep your own setup:

```
lms ps                                              # note what is loaded now (and its context length)
lms load <caller model> --context-length 16384      # the same context you pass to --context-length
.venv/bin/python harness/pi/pi_driver.py --model <caller model> --config ...
lms unload <caller model>                           # afterwards
lms load <each model that lms ps showed>            # restore what was loaded before, with its context
```

The reviewer's model is not part of this: a reviewer with `loadOnDemand: true`, or without the field, is loaded by the reviewer server when it runs and unloaded again afterwards, except when the run is stopped during the review (Ctrl+C, or a cap or timeout that kills the container): the server dies before it can unload, so check `lms ps` and unload the reviewer model yourself. If the caller and the reviewer are the same model, load it once. Both models need room at the same time, so check `lms ps` against your GPU memory first (the sizes are in the tier table below).

Output: one progress line per turn and tool call on stderr, then a JSON summary on stdout. It names the **`change`** that was reviewed, so `score_run.py` needs no flag to find its change, and the session's `review_type` and `review_id`. **`results`** holds the review tool's structured results (complete findings, each verifier's verdicts, each classifier's probabilities, how many replies were readable, errors), as `libs/reviewer_files_lib.py` writes them. **`review_text`** is the reviewer tool's own text, from the last `review` call that ran (when none ran, what Pi said about the last one it refused); `final_text` is the caller's summary of it, which varies from run to run and can leave most of it out. `call_errors` and `failures` say why a run that finished did not pass.

| Exit code | Meaning |
| :-- | :-- |
| 0 | Pi finished, its `review` call was this session's, and the results came back |
| 1 | it finished without that: no `review` call ran, every call errored (an error result, or the tool's own `Error: ...` refusal, which it returns as plain text), a call that ran was not this session's (`call_errors`), or no results file of the session's type arrived (`failures`). Also: Pi aborted (`stopped_by: aborted`), or the container failed, including a nonzero exit after Pi had settled, or Pi's output ended without it settling, whatever the exit code (`stopped_by: error`) |
| 2 | a bad argument (an unknown `--change` among them), a findings file or `promptFile` the container must not be given, a model the preflight could not find, a change that is not in the cache and could not be fetched, or `docker` could not be started (nothing was run) |
| 3 | a cap, the time limit or a stop request stopped it (`stopped_by` says `turns`, `timeout` or `stopped`) |

### When a session passes

The Pi model chooses what it sends, so the driver checks every `review` call that **ran**: its `type`, `repo_path`, `base_ref`, `head_ref`, `findings_file`, `context_file` and `understanding_file` must be the session's (`head_ref` may be left out or be `HEAD`, since the change is checked out). One wrong call fails the session, even if a right one follows: swapped refs, say, would review another diff and still look like a review. A call Pi **refused before running it** (arguments that fail its check, say) ran nothing and is not judged, so a refused call followed by a good retry passes. Pi sends `tool_execution_start` before it checks the arguments, so the start record cannot tell the two apart; only the `tool_execution_end` of a call that ran carries `durationMs` (Pi 1.6.0). A session also needs at least one right call that succeeded and a results file of its own type, and no results file of another. So if a later Pi stopped sending `durationMs`, sessions would fail rather than pass unchecked.

### From Python

`run_session(SessionSpec(...), stop=None, on_event=...)` is the same session, returning the same fields. With `keep_events=True` in the spec, the result's **`events`** holds Pi's events of the session (the same events `--log` writes, except the streamed `message_update` ones, and cut at 200,000 characters of JSON: from the first event that does not fit nothing more is kept, so the list has no gaps, and a closing `events_left_out` record counts what was cut); it is empty otherwise, and always on the command line, where `--log` is the way. The orchestrator asks for them and saves them in the file of a session that did not pass. `SessionSpec` takes the reviewers file's content as a dict (`reviewers_from_config` builds one from a config, with each `promptFile` made an absolute path) and LM Studio's address as the container sees it (`container_url`). `stop` is a `threading.Event`: setting it is noticed within about half a second, and the session then removes its container and returns `stopped_by: stopped` (in under a second in all, in the live runs). It raises `SessionError` when the session cannot be set up, with nothing run. The model preflight is the command line's; a Python caller checks its own models.

A caller that ends sessions with `stop` and handles Ctrl+C itself must pass `spawn=spawn_isolated`. Otherwise the terminal's Ctrl+C also reaches the `docker` client, which exits with 130 at once; on macOS (2026-11-28), 2 of 5 sessions stopped that way ended as `error` instead of `stopped`, and with `spawn_isolated` 5 of 5 ended as `stopped`. Not tried on Windows. The command line does not use it. The driver's own `docker kill`, `rm` and `ps` run outside the terminal's group too, so that a second Ctrl+C should not end a cleanup (not tried live).

`container_unconfirmed` in the result is true when cleanup could not confirm the container is gone. It is only there when a result is returned: after an exception from `run_session` there is none, so a caller that is about to read the harness database must treat that session as unknown.

## The harness database and results

Every session records its run in one database, `harness/live-tests/logs/db/codebase-reviewer.db` (ignored by Git, one per machine, kept between runs, separate from the real one under `~/.claude`), with the reviewer's text logs beside it, and each review's summary event in `metrics.db` there. The `db/` **folder** is mounted writable, never the single file and never `logs/` above it. The driver creates the database when it is missing, before a container starts, and otherwise never opens it, and it does not read the record back. These rules come from a test of sharing one database between containers: containers that created it together lost records, and writes from the host while containers wrote lost records and damaged it. Reading it from the host while a container writes has not been tested, so read it when no session is running.

`harness/orchestrator/shared_db_check.py` is that test as a script, for each machine whose containers will share a database. It uses a throwaway database under `logs/`, never the harness one:

```
.venv/bin/python harness/orchestrator/shared_db_check.py     # .venv/Scripts/python.exe on Windows
```

6 containers record 25 synthetic runs each with the reviewer's real recording code, all at once, 5 times; a trial passes when all 150 records are there, SQLite's integrity check says `ok` and every container exited 0. A failed database write only prints a warning, so the count of records is what shows a loss.

| Machine | Result |
| :-- | :-- |
| Windows desktop, Docker Desktop | 5 of 5 trials passed, 150 of 150 records each (2026-11-27) |
| MacBook (Apple M5 Max), Docker 29.9.3 | 5 of 5 trials passed, 150 of 150 records each (2026-11-28) |

## What keeps it contained

Pi has no turn limit of its own, so the driver reads Pi's JSON event stream (split on LF only, as Pi's docs require) and stops the run when a cap is reached. Tool calls are counted and have no limit: a flood of them inside one turn ends when the time is up. A run that does not end cleanly (a cap, a stop request, Ctrl+C, an error, or output that ends without Pi having settled, as a `docker` client that died leaves its container running) is cleaned up the same way: the `docker` client is killed first and waited for (up to 10 seconds: a killed client lives on for some milliseconds), so a container it has not asked for yet is never created; then `docker kill`; then `docker rm --force`, which also removes a container that was created and never started, and a check that it is gone (`failures` says so when that cannot be confirmed, or when the client does not exit). One thing this cannot reach: Docker still carries out a request the client sent before it exited, so a create sent just before the kill can leave a container that is never started, possibly after that check (`docker ps -a` shows it). Each `docker` command gives up after 30 seconds. Stopping uses no operating system signal. As a backstop for a driver that is killed outright, which then cleans up nothing, the container runs Pi under the image's `timeout` command, set 15 seconds past `--timeout`, so it ends by itself; the models it was using stay loaded. It runs with `--init`, so signals reach the processes inside and none are left unreaped.

The container sees only: the reviewer's `libs/` and `mcpservers/` (read-only), a scratch repository holding the chosen change and its parent (read-only), the reviewers file with any copied prompt files (read-only), copies of the session's findings, context and understanding files where it has them (read-only), two scratch folders (Pi's agent directory and the review tool's results, where the relay writes its record), and the harness database folder. It never sees the rest of the checkout, `~/.claude`, `~/.pi`, Qdrant or the memory bank, and **never the change list or a fix**: the list is `harness/live-tests/change_set.json` in the checkout, which is not mounted, older logs under `logs/` outside `db/` (which can print its claims) are not either, and the scratch repository has no commit but the change and its parent. Files copied in are checked first. A findings file or a context file with any key its format does not have is refused, and an understanding file is read by the review tool's own reader, so the change list cannot be passed off as one. A `promptFile` must be a regular `.md` file outside `~/.claude` and `~/.pi` (a named pipe, say, is refused before it is read, and so is one given as the config), and one inside the checkout must be under `harness/live-tests/prompts/`. `tests/test_harness_pi_driver.py` checks that the repository holds nothing else and that no mount reaches the list. The driver refuses to start if a mount would overlap the checkout, `~/.claude` or `~/.pi`; the exceptions are `libs/` and `mcpservers/` read-only, and `logs/db/` as the database mount. Each must be the checkout's own folder (a symlink in its place, or above `db/`, is refused, wherever it points). `~/.pi/agent` is Pi's own folder, where it keeps credentials, settings, extensions and sessions; the container gets a scratch one through `PI_CODING_AGENT_DIR` instead. Pi runs with its read-only tools plus the reviewer's, never `bash`, `edit` or `write`, and with the tools of any [MCP server a config adds](../live-tests/README.md#more-mcp-servers-for-the-calling-model), which runs in the container too. Memory, CPU and process limits are set, and capabilities are dropped.

The limits that remain: the container runs as root on Windows (as your user on Linux and macOS) and has open outbound network access, so it is a sandbox for files and not an egress barrier.

## The record of requests

Pi and the reviewer do not call LM Studio directly. The container starts `relay.py` (a copy of [pi_relay.py](../../libs/pi_relay.py)) first, in a process of its own, and both are pointed at it; Pi's address on it begins its path with `/caller`, which the relay takes off, so the record tells the calling model's requests from the reviewer's even on the same endpoint (a classifier asks where Pi does). It forwards each request to LM Studio and appends a line to `requests.jsonl` for the request and another for the reply, or for why none came, as each happens. When a caller gives up, it hangs up on LM Studio too, so the model stops generating; a reply LM Studio breaks off reaches the caller broken off. The driver returns the record as `record` (left out of what the command line prints) and counts the reviewer's requests and replies in it as `relay_counts`, which is how a session that was killed, whose reviewer saved nothing, is still counted. A record the relay could not write (a full disk) does not stop the forwarding; its counts are then not used. The script is standard library only and is copied into the session's read-only config folder, so the image does not change. The reviewer is also given LM Studio's own address (`CLAUDE_RUNWAY_CODEBASE_REVIEWER_MACHINE_URL`), so its database records the machine that ran the model and not the container.

## Stopping a reply that goes in circles

A model can get stuck going over the same ground. A limit on time or output ends that late, and ends a slow reply that is still getting somewhere just the same. A reviewer asks for a whole reply and learns nothing until the model has finished, so the relay does the watching. It asks LM Studio for the reply in pieces, and hangs up when too many of the reply's lines are ones it had already written. The check is always on; a `stuckCheck` section in the reviewers file changes its settings, and `relay.py` itself uses the default for any key its settings file leaves out.

```json
"stuckCheck": { "everyChars": 7500, "repeatedShare": 0.5, "maxRetry": 1, "repeatPenalty": 1.05 }
```

The section and each of its four keys are optional: those are the defaults, and a key that is there replaces its default. The text (the answer and the thinking) is only collected until there are `everyChars` more characters of it; then the lines that ended in that block are looked at. When `repeatedShare` or more of them had already been written, the reply is stopped: the first such block stops it. Lines shorter than 15 characters are not counted, and a block with fewer than 5 other lines is not judged. No model is asked, so it needs no memory.

Stopping is a jolt, not the end of the work. The relay asks again, `maxRetry` times at most (0 never asks again), with the caller's request and two messages added: what the model had written before its first repeated line, and a short note telling it to stop repeating and act. That request also carries `repeatPenalty` as its `repeat_penalty`, in place of the request's own (1 penalizes nothing); the first request is not changed. The caller gets the new reply as if it were the first, within the same wait, so the caller's time limit covers every attempt: when it runs out during a later attempt, the caller gets a timeout and none of the earlier text, which the record's `retry` line keeps. A review says nothing about a reply that was stopped and then finished. A streamed caller gets the new reply in the same stream, unless part of a tool call has already been passed on to it. The record has a `retry` line for each stopped attempt, with what it had written, the messages added and the repeat penalty sent.

When the last attempt goes in circles too, or LM Studio will not take one or its reply fails, the caller still gets one ordinary reply: what had been written, `finish_reason` `length`, no tool call, and `stats` with `stop_reason` `stoppedByStuckCheck` and why. The reviewer treats it as a reply cut at the output limit, says it was stopped, and goes on to its next chunk or finding. The calling model asks for pieces itself, so its stream is ended early. A streamed reply carries no `stats`, so for a watched request the relay measures the times itself (the time to first token then includes any wait in LM Studio's queue; after a retry the times and token counts are the last attempt's), and a stopped reply has no token counts. A request for token probabilities (a classifier's) is passed on as it is. The record holds what each side sent and was given, as before, with `stopped` on the line of a stopped reply.

On replies saved on 2026-12-28 this stops 16 of 16 that had run away repeating lines, and also 3 of 36 that finished: each of those 3 repeated itself for a while and then got somewhere. It does not catch a model that goes round in new words each time, one that repeats itself without ever starting a new line, or text LM Studio holds back inside a tool call, which the relay is never sent.

## LM Studio and the models

LM Studio's address comes from `libs/runway_defaults.py` (`CLAUDE_RUNWAY_LMSTUDIO_URL`, else `http://localhost:1234/v1`). The container cannot use `localhost`, so the driver swaps that name for `host.docker.internal` and keeps the port; `--lmstudio-url` and `--host-lmstudio-url` override either side. Windows, macOS and Linux (WSL2) with Docker Desktop have been run (Docker Desktop resolves the name on all three): on plain Linux Docker Engine, without Docker Desktop, the name comes from `--add-host host.docker.internal:host-gateway`, which reaches LM Studio only if it listens beyond `127.0.0.1`, and that has not been tried.

Which reviewer model to use is not a question for this kit: `harness/README.md` lists the reviewer builds per role (reasoning, verifier, classifier) and which build runs where. What Pi adds is the **caller**: the model that finds the `review` tool over MCP and calls it with the right arguments. This section records which models can do that, per hardware tier. Sizes are the weights only. MLX builds run on Apple Silicon only, so the Mac rows (MLX) and the Windows rows (GGUF) are different builds and are not comparable.

**Machines the comparison is run on** (recorded 2026-11-23; the caller and the reviewer are loaded at the same time, so both must fit in what the GPU can use, which on a Mac is less than the unified memory):

| Machine | CPU / GPU | Memory | OS | Builds it runs |
| :-- | :-- | :-- | :-- | :-- |
| MacBook Pro (Mac17,6) | Apple M5 Max, 18 cores (6 Super, 12 Performance), 40-core GPU | 48 GB unified | macOS 27.2.1 | MLX (`safetensors` in `lms ls`); GGUF also runs under llama.cpp |
| Windows desktop | Intel Core Ultra 9 285K, NVIDIA RTX 5090 | 191 GB RAM, 32 GB VRAM | Windows | GGUF |

### Callers, measured on the Mac (Apple M5 Max, 48 GB)

**Historical.** Measured on a made-up case that is gone: these runs used other test code and are not comparable with runs on the change set. 4 runs per pair, so this is a first measurement, not a ranking. Every model was loaded beforehand at 16384 context (no on-demand load), with the default prompt, caps of 10 turns, 30 tool calls and 240 seconds, and Pi's own sampling (the driver sets no caller temperature). A run is **clean** when the driver exited 0 and a review actually ran. Seconds include the reviewer's time. The reviewer is held to a model that answers well inside Pi's 60-second MCP timeout (`qwen3-coder-30b-a3b-instruct-mlx`, 6 to 7 seconds when it calls itself), so that a failure is the caller's; a few runs use another reviewer.

| Tier | Weights | Caller | Clean | Failed calls before the review | Seconds |
| :-- | :-- | :-- | :-- | :-- | :-- |
| Small | 3 to 9 GB | `google/gemma-4-e4b` (6.9 GB) | 7 of 8 | the first call failed Pi's argument check in 6 of the 7 clean runs and the retry worked | 8 to 40 |
| Moderate | 15 to 17 GB | `mistralai/devstral-small-2-2512` (15.1 GB) | 8 of 8 | none | 8 to 16 |
| Moderate | | `qwen3-coder-30b-a3b-instruct-mlx` (17.2 GB) | 15 of 16 | none; the one failure never called `review` (it called `list_reviewers`, then hit the turn cap) | 6 to 26 |
| Moderate | | `qwen/qwen3.8-27b` (16.1 GB) | 4 of 4 | none | 14 to 23 |
| Large | 40 GB and up | none measured | | | no model of this size fits this Mac |


### Callers, measured on Windows (NVIDIA RTX 5090, 32 GB VRAM)

**Historical.** Measured on a made-up case that is gone: these runs used other test code and are not comparable with runs on the change set. 4 runs per caller, so this is a first measurement, not a ranking. Every model is a GGUF build, loaded beforehand at 16384 context with full GPU offload, with the default prompt, caps of 10 turns, 30 tool calls and 240 seconds, and Pi's own sampling. The reviewer is `seed-coder-8b-instruct` (`reasoning-gguf-seed-coder-8b.json`, since removed). A run is **clean** when the driver exited 0 and a review actually ran. Seconds include the reviewer's time.

| Tier | Weights | Caller | Clean | Failed calls before the review | Seconds |
| :-- | :-- | :-- | :-- | :-- | :-- |
| Small | 2 to 9 GB | `llama-3.2-3b-instruct` (1.9 GB) | 4 of 4 | none | 10 to 17 |
| Small | | `meta-llama-3.1-8b-instruct` (4.9 GB) | 4 of 4 | none | 10 to 26 |
| Small | | `google/gemma-4-12b` (7.6 GB) | 4 of 4 | none | 10 to 14 |
| Moderate | 12 to 20 GB | `openai/gpt-oss-20b` (12.1 GB) | 4 of 4 | none | 9 to 19 |
| Moderate | | `qwen/qwen3.8-27b` (17.7 GB) | 4 of 4 | none | 10 to 13 |
| Moderate | | `meta/muse-glimmer` (18.2 GB) | 4 of 4 | none | 18 to 26 |
| Moderate | | `qwen2.5-32b-instruct` (19.9 GB) | 4 of 4 | none | 12 to 13 |
| Large | 40 GB and up | none measured | | | no model of this size fits this GPU |

### Comparing more callers

To compare calling models, run the driver on **`change-02`** (the default: two lines replaced in `requests/models.py`) with the **same reviewer settings** for every caller: the same `--config`, or the same `--reviewer-model`, and the same `--context-length`. `score_run.py` turns one run's JSON summary into one row, so every caller is read the same way. It reads the change from the summary, lists the findings the reviewer's text holds, and counts them. It does not say which known defect a finding found: where a finding's lines sit says where the model looked, not what it claimed. The one count that needs no judging is the findings on a clean change (such as `change-06`): each is a **clean false alarm**.

A result that is not a review at all (Pi's `Validation failed for tool ...`, `MCP request timed out`) is marked `no review ran` instead of being read as an empty review. A run the driver says did not pass (`call_errors` or `failures`) is still read, but its row says `readable=NO` and `FAILED SESSION:` with the first reason:

```
.venv/bin/python harness/pi/pi_driver.py --model <caller> --config <config> > run.json
.venv/bin/python harness/pi/score_run.py run.json            # one row; add --json for the findings themselves
```

The row reads `change=change-02 stopped_by=completed readable=yes clean_false_alarms=0 findings=2 review_calls=1 review_errors=0 turns=2 tool_calls=1 seconds=10.8 caller_repeated=0/2`. For a caller, the columns that matter are `readable`, `review_calls` against `review_errors` (failed calls before the review) and `turns`; `caller_repeated` is how many of the findings the caller's final message repeats. `score_run.py` exits 2 when the summary names no change (the output of an older driver, which reviewed made-up code) or one the change list does not have. Run each caller 4 times, with the same reviewer, and record the rows in a new table of runs on `change-02`, beside the historical ones above.

## One reviewer of each type, run for real

On 2026-11-27, on the Windows desktop above (Docker Desktop 29.9.3, Pi 1.6.0), with `google/gemma-4-12b` as the caller, on a change of an earlier test set that is gone. Every model was loaded beforehand and every reviewer had `loadOnDemand: false`. This shows that a session works, not how good any model is: one run each.

| Session | Reviewer | Result |
| :-- | :-- | :-- |
| reasoning | `seed-coder-8b-instruct` | passed in 9 s; 2 findings |
| reasoning, the caller as its own reviewer | `google/gemma-4-12b`, one loaded copy | passed in 50 s (the `review` call took 39 s); 1 finding |
| verifier alone, on the first session's findings | `deepseek-r1-distill-llama-8b` | passed in 13 s; no reasoning request; one finding dropped as ungrounded (its quote had `...`), the other confirmed |
| classifier alone, on the confirmed finding | `qwen2.5-coder-14b-instruct` | passed in 6 s; 4 requests, one per rubric entry, all readable (`wrong-result` 0.63) |

In each, Pi's event log showed the `review` call's arguments and its `durationMs`; the results file came back; the database held a finished run with the same run ID and review ID and **no model load**; no container was left; and `lms ps` was the same before and after. Also checked live:

- **Stop:** set 8 s into a review, with the container running: the session returned 0.6 s later and `docker ps -a` showed no container.
- **Backstop:** with Pi waiting on a stand-in model server that never answers, the driver and its child processes were killed outright (`--timeout 20`). The container ran on until `timeout` ended it at its 35-second limit (exit code 124), and was then removed.
- **What a container can see:** a shell run with a verifier session's own `docker run` command hashed all 36,906 files visible to it. None had the content of the list of known defects, a baselines file or any log outside `db/`, and no path was named like one.

## What this showed that the orchestrator will need

- **Read the tool's result, not the caller's summary.** The caller's final text differed between two identical runs, and dropped the descriptions and failing inputs; the reviewer's result was the same both times.
- **A review has to finish within Pi's MCP timeout.** The default is 60 seconds per MCP request (`MCP request timed out after 60000ms`). The `timeout` setting (in seconds) on the server's `mcp.json` entry changes it, and Pi's documentation says progress notifications reset it. The reviewer sends no progress, so the whole `review` call has to fit in that time. Each model request also has its own limit, 600 seconds by default (`CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS`). The driver sets Pi's to the session's `--timeout` (`--mcp-timeout` overrides it) and hands the session the host's value of the variable (`--lmstudio-timeout` overrides it); `--timeout` still bounds the whole run. The caller tables above were measured with Pi's own 60 seconds.
- **A caller needs Pi's MCP naming.** Pi names the tool `mcp__<server>__<tool>`, and `--tools` must list `mcp__reviewer__*` or the tool is not offered. A server's `exposure` must be `direct` too, or its tools are not declared to the model. The same goes for every server a config adds, and a session does both for it.
- **A run needs a models file for LM Studio.** Pi starts with no models; the driver writes a `models.json` that points an OpenAI-compatible provider at the relay, which forwards to LM Studio.
- **The reviewer is registered by a file, not a command.** The driver writes Pi's `mcp.json` (the file `pi mcp add` would write) into the agent scratch folder, so the LM Studio URL, which can carry a user name and password, never appears on a command line (host `ps`, `docker inspect`, `--dry-run`). Printed URLs show `***` in place of a user name and password. Pi itself cannot use such a URL as its own provider address: with `http://user:pass@...` the caller made no tool calls at all.
- **An unreadable or empty reviewer reply** shows up in the tool result's text, not in Pi's exit status: a run can exit 0 and still carry a failed review. That is the subject of "codebase-reviewer: put a review's failure state at the top of the result so a caller cannot report 'no bugs' when a reviewer's reply was unreadable".

On Windows with Git Bash, if you run the `docker` command it prints by hand, set `MSYS_NO_PATHCONV=1` or Git Bash rewrites the mount paths. The driver itself passes paths as a list and is not affected.
