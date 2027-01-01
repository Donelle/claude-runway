# Live tests: the harness against real LM Studio models

These run the codebase-reviewer for real, so a change to a prompt, a parser or the grounding step is judged by what an
actual model does with it, not by a stub. **A config in `configs/` is a test.** Nothing about a test is written in Python.

This folder holds the tests' data; the code that runs them is in [`../orchestrator/`](../orchestrator/README.md).

`orchestrate.py` runs a config with every reviewer in a Pi session of its own, in a Docker container, through the
[orchestrator](../../docs/architecture/codebase-reviewer-orchestrator.md). In Claude Code, `/cr-gh-run-harness` lists the configs, asks which to run,
runs it and reports the result.

It needs Docker, the harness image (`docker build -t claude-runway-pi:dev harness/pi`), LM Studio with its server enabled
and the config's models downloaded. A run takes minutes, so run them by hand.

## Commands

```
.venv/bin/python harness/orchestrator/orchestrate.py list
.venv/bin/python harness/orchestrator/orchestrate.py precheck
.venv/bin/python harness/orchestrator/orchestrate.py run <config name or path> [--runs N] [--plan-only] [--memory-gb N] [--timeout S] [--no-understand]
.venv/bin/python harness/orchestrator/orchestrate.py stop
.venv/bin/python harness/orchestrator/orchestrate.py judge <run folder or its name> [--judge-model M] [--allow-same-model] [--timeout S] [--baselines FILE]
.venv/bin/python harness/orchestrator/orchestrate.py record <run folder or its name>
```

On Windows use `.venv\Scripts\python.exe`.

| Command | What it does |
| :--- | :--- |
| `list` | Every config in `configs/`: runnable (with its stages, changes, runs and calling model), or every reason it is not. With LM Studio not answering, it says the models were not checked. Loads nothing |
| `precheck` | Takes the machine's lock, then checks that no harness container is left, Docker, the image, LM Studio, the memory budget and the commits of the change set. Creates the database when it is missing, without opening one that is there. Fetches the commits that are missing from their public repositories into `logs/changes/`. Names models a killed run may have left. Removes and unloads nothing |
| `run` | The precheck (fetching only the changes the config reviews), then the test, one line for each event, and a report. A config anywhere can be run by its path. `--runs` replaces the config's `testing.runs`; the reviews run one after another, each through all the stages before the next starts. `--timeout` is one session's limit in seconds ([Time limits](#time-limits)). `--no-understand` leaves [the understand stage](#the-understand-stage) out. **`--plan-only` only shows the model load plan:** it needs the config and LM Studio, takes no lock, creates and loads nothing |
| `stop` | Run it from another terminal. Asks the active run to stop, waits for it, and says what it unloaded, what may be left and whether any harness container remains. While a run is still in its precheck there is nothing to ask yet: run it again. **It asks only the run it finds first.** If it then sees another one holding the lock, it says so, leaves it running and does not check containers, which may be that run's: run `stop` again to stop it |
| `judge` | After a run has ended (with or without a reasoning stage; one with none starts from fixed findings): loads the judge model, has it say for every finding the run's report lists whether it states a known defect of its change, and writes `judge.json` and `judge.md` beside the report: what each finding is, which defects were found (with `testing.judge.findings`, which were expected and whether each was) and, when the run had a classifier, the rubric's answer beside the judge's. It then sets the defects found beside the config's [baseline](#baselines), or the one `--baselines` names. With no finding to judge, or only findings on clean changes, it loads no model. How it runs is the config's `testing.judge` (`--judge-model` replaces its model); one of the run's reviewers' models is refused unless `--allow-same-model` (the calling model is not). It unloads what it loaded and does not change the run's report. A judge result already in the folder is replaced (a line says which model's), and the last line, however it ends, starts `judge ended` (an argument the parser refuses stops it before that). Ctrl+C, or `stop` (which asks it between two findings), stops it with exit code 3: nothing is written and the model is unloaded. See [the judge](../README.md#the-judge-what-each-finding-states) |
| `record` | Writes the config's [baselines](#baselines) file from a finished run, and for a change with known defects from the judge's result of it. Loads no model |

Ctrl+C in the run's own terminal stops it too. Exit codes of `run`: **0** complete and clean (a stage counts as complete when at least one of its reviewers was usable; a reviewer that failed is named in the report); **1** incomplete (a stage with no usable
reviewer, a check failed, a model may be left loaded, or the database could not be read or
does not hold every record), or its report could not be made; **2** could not start; **3** stopped. `precheck`: 0 or 2.
`stop`: 0 when no run is active or the stopped one left nothing; 2 when it could not do its job (it could not open the
lock or write the stop request); else 1.

**Keep everything else off LM Studio while a run is going,** this toolkit's compression hook and tools included: they can
load a model that takes the memory the run needs, and a run is then refused.

## A config

A config is one JSON file in `configs/`. It holds a reviewers file (`reviewers`, `rubric` and optionally
[`stuckCheck`](../pi/README.md#stopping-a-reply-that-goes-in-circles)), `stages` and `testing`. This is
an example with one reviewer of each kind and one rubric entry:

```json
{
  "stages": [
    "reasoning",
    "verifier",
    "classifier"
  ],
  "rubric": [
    {
      "name": "setting-gated-on-unrelated-flag",
      "level": "high",
      "score": 0.5,
      "definition": "A setting is applied only inside a branch guarded by a flag that controls something else, ..."
    }
  ],
  "reviewers": [
    {
      "name": "reviewer-general",
      "model": "qwen3-coder-30b-a3b-instruct",
      "promptFile": "../prompts/reasoning-qwen3.md",
      "active": true,
      "type": [
        "reasoning"
      ],
      "loadOnDemand": true,
      "contextLength": 16384,
      "contextShare": 0.6,
      "temperature": 0.2,
      "topK": 20,
      "topP": 0.95,
      "repeatPenalty": 1.0,
      "presencePenalty": 0.0
    },
    {
      "name": "verifier-1",
      "model": "qwen2.5-7b-instruct",
      "promptFile": "../prompts/verifier-base.md",
      "active": true,
      "type": [
        "verifier"
      ],
      "loadOnDemand": true,
      "contextLength": 16384,
      "contextShare": 0.1
    },
    {
      "name": "classifier",
      "model": "granite-3.3-8b-instruct",
      "prompt": "You check whether a reported defect falls under a category's definition.",
      "active": true,
      "type": [
        "classifier"
      ],
      "loadOnDemand": true,
      "contextLength": 16384
    }
  ],
  "testing": {
    "changes": [
      "change-02"
    ],
    "runs": 1,
    "sessionTimeoutSeconds": 900,
    "caller": {
      "model": "google/gemma-4-e2b",
      "promptFile": "../prompts/caller-gemma-4.md",
      "temperature": 0.2,
      "topK": 20
    },
    "judge": {
      "model": "google/gemma-4-12b",
      "contextLength": 16384,
      "timeoutSeconds": 90,
      "promptFile": "../prompts/judge-gemma-4.md",
      "temperature": 0.2,
      "topP": 0.95,
      "findings": [
        {
          "key": "change-02"
        }
      ]
    }
  }
}
```

- **`stages`** (left out: every stage an active reviewer has) are the stages the run goes through.
- **`reviewers`** are the review tool's own reviewers, described in full in
  [the codebase reviewer's reviewers file](../../docs/codebase-reviewer.md). The main ones: `name`,
  `model`, `prompt` and/or `promptFile`, `active`, `type`, `loadOnDemand`, `contextLength`, `tools` (definitions of extra
  tools of your own; the reviewer's lookup tools are always given and are not listed), `contextShare` (the share of the reviewer's context kept for what its tool
  calls return, 0.25 if left out), `temperature`, `topK`, `topP`, `repeatPenalty`, `presencePenalty`, `thinking`, `reasoningEffort`, `maxOutputTokens` (the most one request may generate; the run report lists it for each reviewer that sets one, classifiers aside) and `timeoutSeconds` (the limit of one model request). A `promptFile` is relative to the config's folder, and the Pi driver refuses one it will not copy into a
  container; a `translator` and a `definitionFile` are refused.
- **`rubric`** holds the entries a classifier checks a finding against: `name`, `level`, `score` (the average probability a
  finding needs to match) and `definition`. **Only a classifier session is given it**; a reasoning or verifier session gets an
  empty one, because its entries describe the defects. A classifier with an empty rubric is refused.
- **Sampling settings.** `temperature`, `topK`, `topP`, `repeatPenalty` and `presencePenalty` can be set on a reviewer,
  on `testing.caller` and on `testing.judge`, and so can `thinking` and `reasoningEffort`. The values above only show where they go. What each accepts, and what has no
  effect (`topK` and `topP` at temperature 0; `presencePenalty` on the MLX models tried), is in
  [the reviewers file](../../docs/codebase-reviewer.md).
- **`testing`** is for the orchestrator and never reaches a session:

| Key | Meaning | Default |
| :--- | :--- | :--- |
| `caller` | The model Pi calls the review tool with, an object: `model` (required), `contextLength` (what it is loaded with and what Pi is told its window is; a reviewer on the same model that asks for more wins) and `promptFile` (a `.md` file, relative to the config's folder, with what the calling model is told: [Caller model prompt files](prompts/README.md#caller-model-prompt-files)) and `temperature` (a number of 0 or more, no maximum, written into Pi's model entry as `samplingParams.temperature`), and `topK`, `topP`, `repeatPenalty` and `presencePenalty` (the reviewers' rules, written into `samplingParams` as `top_k`, `top_p`, `repeat_penalty` and `presence_penalty`; one left out is not sent), and `thinking` and `reasoningEffort` (the reviewers' rules, written into `samplingParams` as `reasoning_effort`, which the check made of the model before the run sends too), and `mcpServers` ([more MCP servers](#more-mcp-servers-for-the-calling-model) whose tools it may use); any other key is refused | required; `contextLength` 16384, `promptFile` the driver's own prompt, `temperature` none sent, so LM Studio's own setting applies and the report says "default" |
| `changes` | The changes of [the change set](../README.md#the-change-set) to review | every change in `change_set.json`; with no reasoning stage, every change that has fixed findings |
| `runs` | How many times to review each change; `--runs` replaces it. A model asked at temperature 0 gives the same answers each time, so repeats show variance only for a model asked above 0 (a reasoning or verifier reviewer's `temperature`; a classifier's does not change its answer) or a calling model not set to 0 | 1 |
| `maxRunning` | How many sessions run at once | 1 |
| `sessionTimeoutSeconds` | How long one session may take, a whole number of 1 or more; it replaces `--timeout` ([Time limits](#time-limits)) | `--timeout`, else the reviewer's request timeout |
| `judge` | How `orchestrate.py judge` judges a finished run, an object with three required keys when it is there: `model` (`list` shows it and says when it is not downloaded), `contextLength` (what it is loaded with; each reply's token limit is the room it has left after the request, because a model that thinks before it answers spends most of a reply thinking, and a reply cut off at the limit is "not judged") and `promptFile` (a `.md` file, relative to the config's folder and under `prompts/`, with no placeholders; the result names it and a hash of its text); and the optional `maxReplyTokens`, which replaces that limit, and `timeoutSeconds`, how long one request may take (`--timeout` replaces it; with neither, 120), and `temperature` (0 or more, default 0) and `topK`, `topP`, `repeatPenalty` and `presencePenalty` (the reviewers' rules; one left out is not sent), and `thinking` and `reasoningEffort` (the reviewers' rules), all of which `judge.json` and `judge.md` name; and `findings`, the defects the run is expected to find: `"all"` (every change it reviews, every known defect), `"None"` (nothing: for a config that reviews only clean changes, and a string because `null` reads as left out), or a list of `{"key": "change-13"}` entries, which expect every known defect of the change, or `{"key": "change-02", "defects": ["F2"]}` for only those; a change not listed has no expectation and its findings are not judged. It is refused when it is another string, a `key` is not in `testing.changes`, is named twice or is a clean change, a defect is not the change's or is named twice, or an entry has other keys. It never reaches a session. A run never loads the judge, so none of it is part of what a run needs | none: `judge` is refused |

The memory budget belongs to the machine, so it is not a config setting (see [The memory budget](../../docs/architecture/codebase-reviewer-orchestrator.md#the-memory-budget)). Neither
`testing` nor `stages` reaches a session's reviewers file. A config is refused with every reason found: an unknown key
(at the top or under `testing`); a `translator`, `definitionFile` or a `promptFile` the Pi driver will not copy into a
container; no `caller.model`; a `caller.mcpServers` mistake listed under
[More MCP servers for the calling model](#more-mcp-servers-for-the-calling-model); an unknown change; a selected stage
with no active reviewer; fixed findings that are missing or that the review tool would refuse; or anything the review tool's own validator refuses. `list` also says what depends
on the machine: a model that is not downloaded or does not fit the memory budget, or one already loaded with too little
context, or a `caller.model` that LM Studio does not list as reporting `tool_use` (the calling model has to call the `review`
tool; the message names `testing.caller.model` and the model; a model with no `capabilities` listed counts as not reporting
it). `list` loads nothing. `run` refuses the same before it loads anything.

**To add a test**, put a config in `configs/`, name it as [The configs that ship](#the-configs-that-ship) says (to test a new change, see "Adding a change" in [the harness README](../README.md)).
**To try other models**, copy a config, change the model ids to ones `lms ls` shows, and run it. A model's id is what LM
Studio lists, and it can change when a second build of the same model is installed, so name the build in the config's file
name.

### More MCP servers for the calling model

`testing.caller.mcpServers` gives the calling model other tools beside `review`, in every session of the run. It is an object
of servers by name, in the shape of Pi's `mcp.json`. An entry of Claude Desktop, Claude Code or Cursor can be copied as it is; one of VS Code,
Codex or OpenCode has to be converted first:

```json
"caller": {
  "model": "<model id>",
  "promptFile": "../prompts/<file>.md",
  "mcpServers": {
    "notes": { "command": "npx", "args": ["-y", "<package>"] },
    "docs": { "url": "https://<host>/mcp" }
  }
}
```

- **The prompt has to ask for the tool.** The harness's own prompt asks for `review` alone, so the config needs a
  `promptFile` ([Caller model prompt files](prompts/README.md#caller-model-prompt-files)). Pi names a tool
  `mcp__<server>__<tool>`, with a `-` in the server's name written as `_`.
- **Two kinds of server:** a program in the container (`command`, and `args`, `env`, `cwd`) or one reached over streamable HTTP
  (`url`, and `headers`). Pi takes no `sse` server.
- **A program has to be in the [image](../pi/Dockerfile)** (`npx`, `uv`, the Python in `/opt/venv` with `mcp[cli]`, `openai` and
  `requests`) or be fetched by `npx` or `uvx`, again for each session, since each has a new container.
- **A server on this machine** is at `host.docker.internal`; `localhost` is the container.
- **No variable of this machine reaches the container,** so `${NAME}` in an entry is empty there.
- **`exposure` is `direct` unless the entry says otherwise.** Pi's own default, `codemode`, and `deferred` do not declare a
  server's tools to the model, which then cannot call them here.
- **Pi says nothing about a server it cannot start or use.** The session goes on without it. The report then says in how many sessions
  none of a server's tools reached the calling model, under "What went wrong"; the run's result does not change. Pi waits about
  10 seconds for a server before the first request, and one that is ready later has its tools in the later requests only.
- **What a server can reach.** It runs in the session's container: it can read everything mounted there, with LM Studio's URL and any
  password in it, and write the results and the harness database. One that reaches the network can show the model the commit
  that fixed the defect under review.

A config is refused when a server is named `reviewer` (the review server's own name), a name holds anything but letters, digits, `_`
and `-`, two names differ only in `-` and `_`, an entry has neither or both of `command` and `url`, `args` is not a list of
strings, or `type` is not one Pi takes. The message never repeats a value, since `env` and `headers` can hold a secret, and the
report holds the servers' names only.

## Time limits

| Limit | Covers | Set by, first one that is there | Default |
| :--- | :--- | :--- | :--- |
| Session | one Pi session: every request of one reviewer on one change | `testing.sessionTimeoutSeconds`, `--timeout`, `CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS` | 600 seconds |
| Request | one request to a reviewer's model | the reviewer's `timeoutSeconds`, `CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS` | 600 seconds |

A session holds several requests, so one very long request can use up the whole session when both limits are the same
figure. A reviewer's `timeoutSeconds` does not lengthen a session: `run` prints the session limit and where it came from
(also with `--plan-only`), and warns about each reviewer whose `timeoutSeconds` is not shorter than it. The report states
the limit too. The variable is read from the shell that starts the run; `CLAUDE_RUNWAY_LMSTUDIO_TIMEOUT_SECONDS` plays
no part in a session. The judge's limit is its own (`testing.judge.timeoutSeconds`).

## The configs that ship

What a config holds (its stages, models, prompts, tools, limits, rubric and expected defects) is in the config itself and is not
repeated here. `orchestrate.py list` prints the stages, changes, run count, calling model and judge of every one.

**File names.** A config that runs one stage is `[stage]-[format]-[model].json`. A config that runs more than one is
`pipeline-[format]-[setup].json`, where the setup says which stages run (`all` for the configs below, which run reasoning,
verifier and classifier); a config of one change is `pipeline-[format]-[NN].json`, where NN is that change's own number:

| Setup | Stages |
| :--- | :--- |
| `all` | reasoning, verifier, classifier |
| `reason-verifier` | reasoning, verifier |
| `verifier-classifier` | verifier, classifier |

`[format]` is `gguf` or `mlx`. The setup names above are for a config you add: every config that ships reviews one change
([A single change](#a-single-change)). A config can also run [the understand stage](#the-understand-stage), which no name says.

A reasoning session of a `pipeline-mlx-NN` config can need more than the default session limit: give those more with
`testing.sessionTimeoutSeconds`, or with `--timeout` for a config that does not set it.

A config with no reasoning stage would review the five changes that have fixed findings to start from: `change-02`,
`change-03`, `change-04`, `change-05` and `change-13` ([A verifier or classifier alone](#a-verifier-or-classifier-alone)).

An earlier MLX pipeline config used `qwen2.5-coder-7b-instruct-mlx` as the caller. With it, 2 of the 32 sessions of a run on
the change set ended with a made-up tool result and no `review` call. With `google/gemma-4-12b`, all 34 sessions of the same
pipeline made the call, and so did 30 of 30 reasoning sessions. That is one run each, and the Gemma run took longer (17
minutes against 8). Both runs were made when that config had one reasoning reviewer and DeepSeek as its verifier, so they do
not describe the configs that ship now. The GGUF build of Qwen was worse: on the Windows desktop `qwen2.5-coder-7b-instruct` wrote
the `review` call as text in 18 of 18 sessions, and none of them made a tool call.

**Runs on.** MLX builds run on Apple Silicon only; GGUF builds run on any platform LM Studio runs on. An id can resolve
to a different build on another machine, so the same config can test different builds on the two machines. Check with
`lms ls --json` before recording a result.  [prompts/README.md](prompts/README.md) maps the builds the live tests run to their source and
quant. The models for each role are in [../README.md](../README.md) ("Recommended models"). LM Studio lists a model's id without a
suffix such as `@4bit` when only one build is there; with a second one, change the id to what `lms ls` shows.

## A single change

Reviewing the whole change set takes minutes (an earlier full MLX pipeline run took about 8, and 17 with the Gemma caller;
one run each, not re-timed), so checking one change means paying for all of them. The `pipeline-gguf-NN` configs (Windows
desktop) and the `pipeline-mlx-NN` configs (MacBook) review one change each, so a prompt, parser or grounding change can be
tried against one known defect in a short run. The number in a name is the change's own (`pipeline-gguf-08` and
`pipeline-mlx-08` review `change-08`), and there is no `change-07`, so no `-07`. [The change set](../README.md#the-change-set)
says what each change is. The two formats have the same rubric and judge findings for the same change, since those describe
the change, not the model.

- **Rubric.** The change's own entry or entries first, then another change's entry (two for a clean change, which has none
  of its own and is given entries it must not match), then `change-applied-to-one-copy`, which matches no defect of the
  change set and is in every rubric as an entry a classifier must reject. The classifier is asked about only those.
- **Judge.** A change with a defect lists it in `testing.judge.findings`; a clean change lists none, because the key is
  refused for a clean change.
- **Cost.** A run takes the models through the stages for its one review. On a machine where they do not all fit at once
  (`orchestrate.py run <config> --plan-only` says which), one run for each change loads each model every time, where one run of all
  changes would load it about once. Use these for a quick check of one change. Not
  measured; read from `harness/orchestrator/plan_check.py`.

## The understand stage

A config whose `stages` hold `understand` (or that leaves `stages` out and has an understand reviewer) first has one
model, or two whose answers are merged, work out what the change does: what the code did before, what it does now, whether that was intended and what else
relies on the old behaviour. Each runs in a session of its own, and the reasoning and verifier sessions are given what was
saved (`understanding.json` in the review's findings folder). It needs the reasoning stage. A review goes on without it
when it gives nothing, and the run is then incomplete; an answer it could not give is a warning.

`run <config> --no-understand` leaves the stage and its model out. The verifier then gets no understanding, and so no context file either (below); everything else
is the same, so the two runs show what the stage costs and what it changes.

**Context files** (`context/<change>.json`) say what a requester would have said about each change: the introducing
commit's own message and the language of each file, in the review tool's `context_file` format. The understand and
reasoning sessions of every run with a reasoning stage are given the change's file, with the stage or without it. A verifier
session is given it when it is also given an understanding, which may quote the description.

**No leaks.** A config is refused when a context file of one of its changes, or a prompt it uses, holds a defect's claim,
its fixing commit (short or whole) or that commit's message. The check finds a copy of the claim, the commit, or the whole message or its first line;
not a copied part of the message's body, and not a paraphrase.

**What measures it** is what the review finds: run a config with the stage and with `--no-understand`, and `judge` both.
The judge says how many known defects were found, and the report gives the findings on a clean change and the time. The
stage's answers are not scored. `report.md` prints them, to be read when a defect is missed. A run is one sample.

## A verifier or classifier alone

A config with no reasoning stage tests that reviewer type's code. No shipped config is one now: the verifier,
classifier and verifier-classifier configs were removed, and the files below stay for one you add. Its sessions start from
**fixed findings** instead of ones a model raised:

```
findings/verifier/<change>.json     what a verifier run is given: known defects, wrong claims, and one wrong quote
findings/classifier/<change>.json   what a classifier run is given: known defects and style remarks
findings/expected.json              which findings grounding must drop (read here; never given to a container)
```

Each is a findings file in the review tool's own format. **Nothing in one says which finding is right:** every finding has
the class `uncategorized` and the reviewer `fixture`, and a classifier file calls every one `unchecked`. Most
changes have no file. A config with both a verifier and a classifier stage starts from the verifier's
files.

Such a run passes or fails on the **code**, whatever the model answers. The report lists each check; a failed one makes
the run incomplete (exit 1).

| Check | Applies to | Fails when |
| :--- | :--- | :--- |
| every review ran with no stage errors | every such run | a reviewer failed or reported a problem, or a stage has no result |
| grounding kept every valid quote and dropped each wrong one | a verifier run | a finding was dropped that should not be, one in `expected.json` was kept, one is missing, or the results hold one that was not given or hold one more often than it was given |
| every finding given to the classifiers got a usable answer | a run with a classifier | one came back unchecked, an answer is missing, or an answer is for a finding the classifiers were not given. After a verifier they are given what it did not reject |
| each average repeats from run to run (within 0.1) | a run with a classifier | an entry's average for one finding moved more than that between runs. With one run it is "not checked", so a classifier config with no reasoning stage needs at least 2 runs |

A verifier run lists what stands after verification, and a classifier run lists how each finding was classified.

## Reply formats: `lines` and `json`

A reasoning reviewer's `replyFormat` is `lines` or `json`, and some models do better with one than the other. To compare
them, run a reasoning config once with each: copy it, change `replyFormat`, and run the copy by its path (a `promptFile`
is relative to the config's folder, and it says how to reply, so one written for `lines` cannot be used with `json`). The report's `Readable` column says how many replies could be read.

## The report and the change set

**The report** is `report.json` and `report.md` in `logs/<date-time>-<config>/`, beside the findings of every session.
That folder is outside everything a container can see, and Git ignores it. It is written for every run that got as far
as having a folder. Every session runs on the **calling model**, which calls the review tool; the tool then asks the
reviewer's own model. A session can therefore fail on the calling model's tool call before its reviewer is asked
anything: the error is listed under the reviewer, and that reviewer shows 0 requests. To see what the calling model sent
instead of a call, read the session's file, `findings/<change>/run-<n>/sessions/<stage>-<position>-<reviewer>.json`: a
session that did not pass keeps Pi's events in its `result.events` (the calling model's whole messages, the tool's start and
end, the turn records; not the streamed updates, and cut at 200,000 characters: from the first event that does not fit
nothing more is kept, so there are no gaps, and a closing `events_left_out` record counts what was cut). A session that
passed keeps none.

**What was sent to LM Studio.** Every session also has `<stage>-<position>-<reviewer>.requests.jsonl` beside its file:
one line for each request the calling model or the reviewer sent, and one for its reply, or for why none came (with what
had arrived by then), and a `retry` line for each reply that was stopped for going in circles and asked for again, written as each happens by the relay the session's container runs ([harness/pi](../pi/README.md)).
It is there for a session that was killed. It holds whole prompts and replies, the reviewed code among them, and is as
large as they are. A line whose `path` starts with `/caller/` is the calling model's, and every
other chat completion the reviewer's.

**In the database.** A reviewer writes its run when it closes, which a killed session never does. When the run is over
and no container is left, the harness writes such a session's requests to the harness database from its record, with the
record's times, as a run whose `source` is `relay-record` and whose outcome is `incomplete`; the report's Database
section names each. The run is filed under the repository, diff range and branch every harness session reviews. What the
record cannot say is left empty: the chunk a request was for, how long each lookup took, the findings, the understand
stage's answers, why a saved answer was refused and whether the model was asked again. A lookup that cut its own result
is not marked as cut, and one there was no room to show the model has size 0 and no error. A session whose reviewer did
write its requests is left as it is.

A reviewer's **Requests**, **Replies** and **Readable** come from the review result its session saved. A session whose
result holds none (it timed out, was stopped, or every request failed) has its requests and replies counted from that
record, and what was readable is not known unless nothing was replied. An understand reviewer's requests and replies come
from the record too, and its **Readable** is always `-`. A session whose file could not be saved has no known count. In a
row, `-` is a count that is not known and `6+` is at least 6: some session's count is not known.

The report lists every finding of every review, whole: the file, lines and claim; what the verifiers made of it; and, when a
classifier ran, the rubric entry, level and average probability it got. It counts the findings raised, before and after
verification, and the ones on clean changes, which have no known defect. **Nothing in it says a finding found a known
defect**: a finding's lines say where a model looked, not what it claimed. The judge says that. What was not counted is "not counted", never
zero, and a count from a stage that lost a reviewer is marked partial.

It also says how each model was asked. The first line gives the calling model's temperature ("default" when the config sets
none), the sampling settings it sets and the names of the MCP servers it adds; the Reviewers table gives each reviewer's temperature, with a line under it for
each reviewer that sets other sampling settings, and an "Output limits" line for each that sets `maxOutputTokens` (classifiers
aside). `judge.json` and `judge.md` name the judge's.

[`change_set.json`](change_set.json) holds the changes: the repository and commit of each, its known defects (what was wrong,
the commit that fixed it, its message and the lines it changed or the deleted file it brought back), and which changes are clean. [The change
set](../README.md#the-change-set) lists them and says how to add one. The rubric of a pipeline config holds category entries, not
the list: each `pipeline-gguf-*` and `pipeline-mlx-NN` config has the few that bear on its change. Only a classifier session is given the rubric; reasoning
and verifier sessions get an empty one, since its entries describe the defects. The list is never mounted in a container: the Pi
driver mounts `libs/` and `mcpservers/` of this checkout, the harness database folder and what it copies for the session, and
nothing else.

## Baselines

A baseline is what a config's pipeline did before, for a later run to be set beside: for each known defect of its change, in
how many reviews the pipeline found it (counted by the judge), and for a clean change, how many findings it raised. It is
`<config name>.baselines.json`, beside the config. A config with no such file has nothing to compare with
(`ls harness/live-tests/configs/*.baselines.json` lists the ones that have).

**Record** one from 3 runs; in Claude Code, `/cr-gh-run-baseline` does this for the configs you choose. The shipped configs stay
at `runs: 1`.

```bash
.venv/bin/python harness/orchestrator/orchestrate.py run <config> --runs 3
.venv/bin/python harness/orchestrator/orchestrate.py judge <run>      # a change with known defects; read judge.md
.venv/bin/python harness/orchestrator/orchestrate.py record <run>     # replaces the config's file
```

`record` refuses a run that is not complete, a change with known defects that was not judged, a run where whether a
defect was found is not known, a run whose known defects, or what the judge read of them (the fixing commit's message, its lines and any deleted file it brought back), the change list has since changed, even those the config does not expect (judge it again; so is a judge result saved before it kept what the judge read), a clean change counted in a run that lost a reviewer (its count may be short), and a run whose commits the change list no longer has (or whose report names none). The sample is small: a difference of one review may be chance.

**Compare.** Every `judge` compares, and prints both counts for each defect, or for a clean change the findings on it beside
the limit, and the models of both runs (`judge.json` and `judge.md` hold the same). A worse result does not change the exit
code.

```
baselines: F2 (change-02): found in 1 of 1 review(s); baseline 3 of 3
```

To try another model or prompt, copy the config, change it, `run` the copy, then name the original's file: `judge <run>
--baselines harness/live-tests/configs/<original>.baselines.json`.

Nothing is compared, and the line says why, when the run reviewed other commits or defects than the file's `metadata`, the
change list no longer has the commits the run's report names, or the run is not complete. The defect counts are also not
compared when the run was judged by another judge (its model, prompt text, temperature, sampling and thinking settings), has
another `testing.judge.findings`, or left it unknown whether a defect was found. The reviewers' models and prompts are never a
reason: they are what is being compared.

| Key | Meaning |
| :--- | :--- |
| `defects` | for each known defect, in how many of the `reviews` it was `found`: a finding the pipeline kept states it |
| `expect.max_clean_false_positives` | the most findings any one run raised on a clean change (on what stands after verification when a verifier ran). The run's own report compares it too, with its own run that raised the most |
| `metadata` | the changes the numbers are about, which have to be the same |
| `judge`, `findings` | what also has to be the same for the defect counts to be compared |
| `measured`, `runs`, `run`, `machine`, `model`, `builds`, `note` | when, from how many runs and on what it was measured. `builds` is what `lms ls` listed when it was recorded: an id can be another build on another machine |

A bar is compared only for a complete run of exactly the changes, with exactly the defects, that it was counted on, and only
when one of those changes is clean: with none its count is always 0 and it would pass without testing anything.

## Where a run is recorded

Each session writes its own record into one database, `logs/db/codebase-reviewer.db` (one per machine, kept between runs,
separate from the real one under `~/.claude`), and each review's summary event, with the understand stage's numbers, into `logs/db/metrics.db`. To
read those events with the analytics server, start it with `CLAUDE_RUNWAY_METRICS_DB` set to that file. The report says whether every session's record is there. See
[../pi/README.md](../pi/README.md).

The unit tests of all this are in `tests/test_harness_orchestrator_*.py`, for the orchestrator itself `tests/test_codebase_reviewer_*_lib.py` and, for the change set, `tests/test_harness_change_set.py`
(`.venv/bin/python -m unittest discover -s tests`);
they need no LM Studio, Docker or network.
