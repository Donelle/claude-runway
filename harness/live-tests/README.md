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
.venv/bin/python harness/live-tests/orchestrate.py run <config name or path> [--runs N] [--plan-only] [--memory-gb N] [--timeout S] [--no-understand]
.venv/bin/python harness/live-tests/orchestrate.py stop
.venv/bin/python harness/live-tests/orchestrate.py judge <run folder or its name> [--judge-model M] [--allow-same-model] [--timeout S]
```

On Windows use `.venv\Scripts\python.exe`.

| Command | What it does |
| :--- | :--- |
| `list` | Every config in `configs/`: runnable (with its stages, changes, runs and calling model), or every reason it is not. With LM Studio not answering, it says the models were not checked. Loads nothing |
| `precheck` | Takes the machine's lock, then checks that no harness container is left, Docker, the image, LM Studio, the memory budget and the commits of the change set. Creates the database when it is missing, without opening one that is there. Fetches the commits that are missing from their public repositories into `logs/changes/`. Names models a killed run may have left. Removes and unloads nothing |
| `run` | The precheck (fetching only the changes the config reviews), then the test, one line for each event, and a report. A config anywhere can be run by its path. `--runs` replaces the config's `testing.runs`. `--timeout` is one session's limit in seconds (default 600). `--no-understand` leaves [the understand stage](#the-understand-stage) out. **`--plan-only` only shows the model load plan:** it needs the config and LM Studio, takes no lock, creates and loads nothing |
| `stop` | Run it from another terminal. Asks the active run to stop, waits for it, and says what it unloaded, what may be left and whether any harness container remains. While a run is still in its precheck there is nothing to ask yet: run it again. **It asks only the run it finds first.** If it then sees another one holding the lock, it says so, leaves it running and does not check containers, which may be that run's: run `stop` again to stop it |
| `judge` | After a run has ended (with or without a reasoning stage; one with none starts from fixed findings): loads the judge model, has it say for every finding the run's report lists whether it states a known defect of its change, and writes `judge.json` and `judge.md` beside the report: what each finding is, which defects were found (with `testing.judge.findings`, which were expected and whether each was) and, when the run had a classifier, the rubric's answer beside the judge's. How it runs is the config's `testing.judge` (`--judge-model` replaces its model); one of the run's reviewers' models is refused unless `--allow-same-model` (the calling model is not). It unloads what it loaded and does not change the run's report. A judge result already in the folder is replaced (a line says which model's), and the last line, however it ends, starts `judge ended` (an argument the parser refuses stops it before that). Ctrl+C, or `stop` (which asks it between two findings), stops it with exit code 3: nothing is written and the model is unloaded. See [the judge](../README.md#the-judge-what-each-finding-states) |

Ctrl+C in the run's own terminal stops it too. Exit codes of `run`: **0** complete and clean; **1** incomplete (a
reviewer failed or reported a problem, a check failed, a model may be left loaded, or the database could not be read or
does not hold every record), or its report could not be made; **2** could not start; **3** stopped. `precheck`: 0 or 2.
`stop`: 0 when no run is active or the stopped one left nothing; 2 when it could not do its job (it could not open the
lock or write the stop request); else 1.

**Keep everything else off LM Studio while a run is going,** this toolkit's compression hook and tools included: they can
load a model that takes the memory the run needs, and a run is then refused.

## A config

A config is one JSON file in `configs/`. It holds a reviewers file (`reviewers`, `rubric`), `stages` and `testing`. This is
`pipeline-gguf-02`, cut to one reviewer of each kind (the file has two reasoning and two verifier reviewers, and a rubric
of three entries):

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
      "tools": [
        "read_file",
        "grep"
      ],
      "contextShare": 0.6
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
      "tools": [
        "read_file",
        "grep"
      ],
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
    "caller": {
      "model": "google/gemma-4-e2b",
      "promptFile": "../prompts/caller-gemma-4.md"
    },
    "judge": {
      "model": "google/gemma-4-12b",
      "contextLength": 16384,
      "timeoutSeconds": 90,
      "promptFile": "../prompts/judge-gemma-4.md",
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
  [the codebase reviewer's reviewers file](../../docs/codebase-reviewer.md). The ones the shipped configs use: `name`,
  `model`, `prompt` and/or `promptFile`, `active`, `type`, `loadOnDemand`, `contextLength`, `tools` (`read_file`, `grep`
  and, in `pipeline-mlx-01`, the other lookup tools; they need a model that reports `tool_use`), `contextShare` (the share of the reviewer's context kept for what its tool
  calls return, 0.25 if left out), `temperature` and `timeoutSeconds` (the limit of one model request). A `promptFile` is relative to the config's folder, and the Pi driver refuses one it will not copy into a
  container; a `translator` and a `definitionFile` are refused.
- **`rubric`** holds the entries a classifier checks a finding against: `name`, `level`, `score` (the average probability a
  finding needs to match) and `definition`. **Only a classifier session is given it**; a reasoning or verifier session gets an
  empty one, because its entries describe the defects. A classifier with an empty rubric is refused.
- **`testing`** is for the orchestrator and never reaches a session:

| Key | Meaning | Default |
| :--- | :--- | :--- |
| `caller` | The model Pi calls the review tool with, an object: `model` (required), `contextLength` (what it is loaded with and what Pi is told its window is; a reviewer on the same model that asks for more wins) and `promptFile` (a `.md` file, relative to the config's folder, with what the calling model is told: [Caller model prompt files](prompts/README.md#caller-model-prompt-files)) and `temperature` (a number of 0 or more, no maximum, written into Pi's model entry as `samplingParams.temperature`); any other key is refused | required; `contextLength` 16384, `promptFile` the driver's own prompt, `temperature` none sent, so LM Studio's own setting applies and the report says "default" |
| `changes` | The changes of [the change set](../README.md#the-change-set) to review | every change in `change_set.json`; with no reasoning stage, every change that has fixed findings |
| `runs` | How many times to review each change; `--runs` replaces it. A model asked at temperature 0 gives the same answers each time, so repeats show variance only for a model asked above 0 (a reasoning or verifier reviewer's `temperature`; a classifier's does not change its answer) or a calling model not set to 0 | 1 |
| `maxRunning` | How many sessions run at once | 1 |
| `judge` | How `orchestrate.py judge` judges a finished run, an object with three required keys when it is there: `model` (`list` shows it and says when it is not downloaded), `contextLength` (what it is loaded with; each reply's token limit is the room it has left after the request, because a model that thinks before it answers spends most of a reply thinking, and a reply cut off at the limit is "not judged") and `promptFile` (a `.md` file, relative to the config's folder and under `prompts/`, with no placeholders; the result names it and a hash of its text); and the optional `maxReplyTokens`, which replaces that limit, and `timeoutSeconds`, how long one request may take (`--timeout` replaces it; with neither, 120), and `temperature` (0 or more, default 0), which `judge.json` and `judge.md` name; and `findings`, the defects the run is expected to find: `"all"` (every change it reviews, every known defect), or a list of `{"key": "change-13"}` entries, which expect every known defect of the change, or `{"key": "change-02", "defects": ["F2"]}` for only those; a change not listed has no expectation and its findings are not judged. It is refused when it is another string, a `key` is not in `testing.changes`, is named twice or is a clean change, a defect is not the change's or is named twice, or an entry has other keys. It never reaches a session. A run never loads the judge, so none of it is part of what a run needs | none: `judge` is refused |

The memory budget belongs to the machine, so it is not a config setting (see [../orchestrator/README.md](../orchestrator/README.md)). Neither
`testing` nor `stages` reaches a session's reviewers file. A config is refused with every reason found: an unknown key
(at the top or under `testing`); a `translator`, `definitionFile` or a `promptFile` the Pi driver will not copy into a
container; no `caller.model`; an unknown change; a selected stage with no active reviewer; fixed findings that are missing
or that the review tool would refuse; or anything the review tool's own validator refuses. `list` also says what depends
on the machine: a model that is not downloaded or does not fit the memory budget, or one already loaded with too little
context. It loads nothing.

**To add a test**, put a config in `configs/`, name it as [The configs that ship](#the-configs-that-ship) says and add
a row for it to the table there (to test a new change, see "Adding a change" in [the harness README](../README.md)).
**To try other models**, copy a config, change the model ids to ones `lms ls` shows, and run it. A model's id is what LM
Studio lists, and it can change when a second build of the same model is installed, so name the build in the config's file
name.

## The configs that ship

**File names.** A config that runs one stage is `[stage]-[format]-[model].json`. A config that runs more than one is
`pipeline-[format]-[setup].json`, where the setup says which stages run (`all` for the configs below, which run reasoning,
verifier and classifier); a config of one change is `pipeline-[format]-[NN].json`, where NN is that change's own number:

| Setup | Stages |
| :--- | :--- |
| `all` | reasoning, verifier, classifier |
| `reason-verifier` | reasoning, verifier |
| `verifier-classifier` | verifier, classifier |

`[format]` is `gguf` or `mlx`. Only `all` configs ship now (below; `pipeline-mlx-01` also runs
[the understand stage](#the-understand-stage), which its name does not say): the ones that ran one or two stages were
removed, and the setup names above are for a config you add.

Every config names its changes, its calling model and a judge. The calling model is `google/gemma-4-e2b` (Q4_K_M GGUF) in
the 15 `pipeline-gguf-*` configs and `gemma-4-12b-coder-fable5-composer2.5` (with a `temperature` of 0.1) in
the 16 `pipeline-mlx-NN` configs; both use `caller-gemma-4.md` ([Caller model prompt files](prompts/README.md#caller-model-prompt-files)).
The `pipeline-gguf-*` configs load `qwen3-coder-30b-a3b-instruct` (18.63 GB) and are for the Windows desktop; the
`pipeline-mlx-*` configs use `qwen/qwen3.8-27b`, `gemma-4-12b-coder-fable5-composer2.5` and `granite-3.3-8b-instruct`, with the other
models the table below lists for each, and are for the MacBook.

The reviewers of the `pipeline-gguf-*` configs are loaded with a `contextLength` of 16384 and review a change with `tools: read_file,
grep`; the classifier has none. So do the verifiers and the classifier of `pipeline-mlx-03` to `-15`. The reasoning reviewer of every
`pipeline-mlx-NN` config has 132768 and all six lookup tools, and an understand reviewer has 131072. The other limits and tools of
`pipeline-mlx-01`, `-02`, `-16` and `-17` are in the configs. The two `pipeline-mlx-17`
runs that finished took 605 and 637 seconds for the reasoning session, more than a session may by default (600 seconds), so run
these configs with `--timeout 900`.

Each `pipeline-gguf-*` and `pipeline-mlx-NN` config reviews one change ([A single change](#a-single-change)). A
config with no reasoning stage would review the five changes that have fixed findings to start from: `change-02`,
`change-03`, `change-04`, `change-05` and `change-13` ([A verifier or classifier alone](#a-verifier-or-classifier-alone)).

An earlier MLX pipeline config used `qwen2.5-coder-7b-instruct-mlx` as the caller. With it, 2 of the 32 sessions of a run on
the change set ended with a made-up tool result and no `review` call. With `google/gemma-4-12b`, all 34 sessions of the same
pipeline made the call, and so did 30 of 30 reasoning sessions. That is one run each, and the Gemma run took longer (17
minutes against 8). Both runs were made when that config had one reasoning reviewer and DeepSeek as its verifier, so they do
not describe the configs below. The GGUF build of Qwen was worse: on the Windows desktop `qwen2.5-coder-7b-instruct` wrote
the `review` call as text in 18 of 18 sessions, and none of them made a tool call.

| Config | Stages | Reviewer models | Changes | Runs on |
| :--- | :--- | :--- | :--- | :--- |
| `pipeline-mlx-01` | understand and all three | understand: `openai/gpt-oss-20b` (inline `prompt`); reasoning: `qwen/qwen3.8-27b` (`reasoning-thinking`, `reasoning-qwen3.md`); verifier: `gemma-4-12b-coder-fable5-composer2.5` (`verifier-base.md`); classifier: `granite-3.3-8b-instruct`. A `temperature` of 0.2 on every reviewer but the classifier | `change-01` | Apple Silicon |
| `pipeline-mlx-03` to `-15` | all three | reasoning: `qwen/qwen3.8-27b` (`reasoning`, `reasoning-qwen3.md`); verifier: `qwen3-4b-instruct-2507-mlx` and `gemma-4-12b-coder-fable5-composer2.5` (both `verifier-base.md`); classifier: `granite-3.3-8b-instruct`. A `temperature` of 0.2 on every reasoning and verifier reviewer. [One change each](#a-single-change), no `-07` | one each | Apple Silicon |
| `pipeline-mlx-02`, `-16`, `-17` | understand and all three | understand: `openai/gpt-oss-20b` (inline `prompt`); reasoning: `qwen/qwen3.8-27b` (`reasoning-qwen3.md`); verifier: `gemma-4-12b-coder-fable5-composer2.5` (in `-17` `mistralai/devstral-small-2-2512`, with `verifier-devstral.md`) and `mellum2.1-12b-a2.5b-thinking` (`verifier-base.md`); classifier: `granite-3.3-8b-instruct`. A `temperature` of 0.2 on every reviewer but the classifier. [One change each](#a-single-change) | one each | Apple Silicon |
| `pipeline-gguf-01` to `-15` | all three | reasoning: `qwen3-coder-30b-a3b-instruct` (`reviewer-general`) and `qwen/qwen3-4b-2507` (`reviewer-reuse`); verifier: `qwen2.5-7b-instruct` and `qwen/qwen3.5-9b`; classifier: `granite-3.3-8b-instruct` (all Q4_K_M GGUF). [One change each](#a-single-change), no `-07` | one each | Windows desktop |

`pipeline-mlx-01`, `-02`, `-16` and `-17` also run [the understand stage](#the-understand-stage), with `openai/gpt-oss-20b` as its reviewer.

**Runs on.** MLX builds run on Apple Silicon only; GGUF builds run on any platform LM Studio runs on. An id can resolve
to a different build on another machine, so the same config can test different builds on the two machines. Check with
`lms ls --json` before recording a result.  [prompts/README.md](prompts/README.md) maps the builds the live tests run to their source and
quant. The models for each role are in [../README.md](../README.md) ("Recommended models"). LM Studio lists a model's id without a
suffix such as `@4bit` when only one build is there; with a second one, change the id to what `lms ls` shows.

## A single change

Reviewing the whole change set takes minutes (an earlier full MLX pipeline run took about 8, and 17 with the Gemma caller;
one run each, not re-timed), so checking one change means paying for all 16. The 15 `pipeline-gguf-*` configs (Windows
desktop) and the 16 `pipeline-mlx-NN` configs (MacBook) review one change each, through reasoning, verifier and classifier, so a prompt,
parser or grounding change can be tried against one known defect in a short run. The number in a name is the change's own
(`pipeline-gguf-08` and `pipeline-mlx-08` review `change-08`), and there is no `change-07`, so no `-07`. The configs of one
format share the reviewers, models, prompt files, tools, caller and judge (`google/gemma-4-12b`, with `judge-gemma-4.md`),
and differ in the change, the rubric and the judge's expected defect. (The `pipeline-mlx-NN` configs are the exception: the table above has three groups of them.) The two formats have the same rubric and judge
findings for the same change, since those describe the change, not the model.

- **Rubric.** The change's own entry or entries first, then another change's entry (two for a clean change, which has none
  of its own and is given entries it must not match), then `change-applied-to-one-copy`, which matches no defect of the
  change set and is in every rubric as an entry a classifier must reject. The classifier is asked about only those.
  `-01` (`pipeline-gguf-01`, `pipeline-mlx-01`) is the exception: it has its own entry and `change-applied-to-one-copy`, with none from another change.
- **Judge.** A change with a defect lists it in `testing.judge.findings`; a clean change lists none, because the key is
  refused for a clean change.
- **Prompts.** The `pipeline-gguf-*` configs use `reasoning-qwen3.md` for their reasoning reviewers and `verifier-base.md`
  for their verifiers, whatever the change's language. In the `pipeline-mlx-NN` configs the one reasoning reviewer
  uses `reasoning-qwen3.md` and every verifier `verifier-base.md`, except Devstral in `pipeline-mlx-17` (`verifier-devstral.md`).
  `reasoning-qwen3-python.md` and `verifier-qwen3-python.md` are used by no shipped config now.
- **Cost.** A run takes the models through the stages for its one review. On a machine where they do not all fit at once
  (`orchestrate.py run <config> --plan-only` says which), 16 single runs load each model 16 times where one run of all
  changes would load it about once. Use these for a quick check of one change. Not
  measured; read from `harness/orchestrator/plan_check.py`.

| Configs | Change | Repository | Defect | Rubric entries |
| :--- | :--- | :--- | :--- | :--- |
| `pipeline-gguf-01`, `pipeline-mlx-01` | `change-01` | mongo-connector | F1 | `empty-treated-as-missing`, `change-applied-to-one-copy` |
| `pipeline-gguf-02`, `pipeline-mlx-02` | `change-02` | requests | F2 | `setting-gated-on-unrelated-flag`, `stale-state-from-earlier-use`, `change-applied-to-one-copy` |
| `pipeline-gguf-03`, `pipeline-mlx-03` | `change-03` | plog | F3 | `macro-expansion-breaks-following-syntax`, `split-drops-trailing-empty-part`, `change-applied-to-one-copy` |
| `pipeline-gguf-04`, `pipeline-mlx-04` | `change-04` | mongo-connector | F4 | `iterator-exhaustion-escapes-batch`, `empty-treated-as-missing`, `change-applied-to-one-copy` |
| `pipeline-gguf-05`, `pipeline-mlx-05` | `change-05` | freeze | F5 | `unchecked-index-on-new-path`, `output-choice-ignores-explicit-option`, `change-applied-to-one-copy` |
| `pipeline-gguf-06`, `pipeline-mlx-06` | `change-06` | requests | clean | `setting-gated-on-unrelated-flag`, `stale-state-from-earlier-use`, `change-applied-to-one-copy` |
| `pipeline-gguf-08`, `pipeline-mlx-08` | `change-08` | requests | F7 | `stale-state-from-earlier-use`, `setting-gated-on-unrelated-flag`, `change-applied-to-one-copy` |
| `pipeline-gguf-09`, `pipeline-mlx-09` | `change-09` | plog | F8 | `split-drops-trailing-empty-part`, `macro-expansion-breaks-following-syntax`, `change-applied-to-one-copy` |
| `pipeline-gguf-10`, `pipeline-mlx-10` | `change-10` | mongo-connector | F9 | `name-not-in-scope`, `empty-treated-as-missing`, `change-applied-to-one-copy` |
| `pipeline-gguf-11`, `pipeline-mlx-11` | `change-11` | plog | clean | `macro-expansion-breaks-following-syntax`, `split-drops-trailing-empty-part`, `change-applied-to-one-copy` |
| `pipeline-gguf-12`, `pipeline-mlx-12` | `change-12` | freeze | F10 | `output-choice-ignores-explicit-option`, `unchecked-index-on-new-path`, `change-applied-to-one-copy` |
| `pipeline-gguf-13`, `pipeline-mlx-13` | `change-13` | mongo-connector | F11, F12 | `off-by-one-growing-a-sequence`, `length-taken-before-null-check`, `empty-treated-as-missing`, `change-applied-to-one-copy` |
| `pipeline-gguf-14`, `pipeline-mlx-14` | `change-14` | requests | F13 | `case-folded-on-one-side`, `setting-gated-on-unrelated-flag`, `change-applied-to-one-copy` |
| `pipeline-gguf-15`, `pipeline-mlx-15` | `change-15` | requests | clean | `setting-gated-on-unrelated-flag`, `stale-state-from-earlier-use`, `change-applied-to-one-copy` |
| `pipeline-gguf-16`, `pipeline-mlx-16` | `change-16` | mongo-connector | F14, F15 | `removed-code-still-used-elsewhere`, `exception-built-but-not-raised`, `empty-treated-as-missing`, `change-applied-to-one-copy` |
| `pipeline-mlx-17` | `change-17` | mongo-connector | F16 | `removed-code-still-used-elsewhere`, `empty-treated-as-missing`, `change-applied-to-one-copy` |

## The understand stage

A config whose `stages` hold `understand` (or that leaves `stages` out and has an understand reviewer) first has one
model work out what the change does: what the code did before, what it does now, whether that was intended and what else
relies on the old behaviour. It runs in a session of its own, and the reasoning and verifier sessions are given what it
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

The report lists every finding of every review, whole: the file, lines and claim; what the verifiers made of it; and, when a
classifier ran, the rubric entry, level and average probability it got. It counts the findings raised, before and after
verification, and the ones on clean changes, which have no known defect. **Nothing in it says a finding found a known
defect**: a finding's lines say where a model looked, not what it claimed. The judge says that. What was not counted is "not counted", never
zero, and a count from a stage that lost a reviewer is marked partial.

[`change_set.json`](change_set.json) holds the changes: the repository and commit of each, its known defects (what was wrong,
the commit that fixed it, its message and the lines it changed or the deleted file it brought back), and which changes are clean. [The change
set](../README.md#the-change-set) lists them and says how to add one. The rubric of a pipeline config holds category entries, not
the list: each `pipeline-gguf-*` and `pipeline-mlx-NN` config has the few that bear on its change. Only a classifier session is given the rubric; reasoning
and verifier sessions get an empty one, since its entries describe the defects. The list is never mounted in a container: the Pi
driver mounts `libs/` and `mcpservers/` of this checkout, the harness database folder and what it copies for the session, and
nothing else.

**Baselines.** None ships. A `<config name>.baselines.json` beside a config is compared with a run's totals, and a missed
bar is reported without changing the exit code. This one is for a config that reviews `change-06` only:

```json
{"measured": "2026-11-08", "model": "some-model", "runType": "live",
 "metadata": {"changes": [{"id": "change-06", "repository": "https://github.com/psf/requests", "licence": "Apache-2.0",
                           "commit": "02618c8df5071d608a8c8341e4a44e26f58215d5", "clean": true, "defects": []}]},
 "expect": {"max_clean_false_positives": 0}}
```

`metadata.changes` is what the bars were counted on: a copy of `change_set.json`'s entries for the changes the config
reviews, with every field the same. The bars are compared only when the file is `live` with a measured date and bars, was
counted on the same changes with the same commits and defects, and the run is complete; otherwise the report says why not.
`max_clean_false_positives` is also compared only when the config reviews a clean change: with none, its count is
always 0 and the bar would pass without testing anything.

| `expect` key | Meaning (per run, on what stands after verification when a verifier ran) |
| :--- | :--- |
| `max_clean_false_positives` | findings on a `clean` change, at most |

## Where a run is recorded

Each session writes its own record into one database, `logs/db/codebase-reviewer.db` (one per machine, kept between runs,
separate from the real one under `~/.claude`), and each review's summary event, with the understand stage's numbers, into `logs/db/metrics.db`. To
read those events with the analytics server, start it with `CLAUDE_RUNWAY_METRICS_DB` set to that file. The report says whether every session's record is there. See
[../pi/README.md](../pi/README.md).

The unit tests of all this are in `tests/test_harness_orchestrator_*.py` and, for the change set, `tests/test_harness_change_set.py`
(`.venv/bin/python -m unittest discover -s tests`);
they need no LM Studio, Docker or network.
