# Live review harness

Runs the codebase-reviewer against a **real LM Studio**. The unit tests never do that, so they prove the plumbing and
say nothing about review quality. This answers the questions they cannot: what does this model report on real commits
whose defects are known, and does a review run end to end.

A development tool, not product code, and how the local review quality is measured (see Track F in `EVALUATION.md`). CI does not lint or type-check this folder, it is not shipped in the wheel, and nothing here gates a PR. Run it by hand. It needs Docker and LM Studio:

```
docker build -t claude-runway-pi:dev harness/pi                         # once
.venv/bin/python harness/orchestrator/orchestrate.py list                 # which tests can run here
.venv/bin/python harness/orchestrator/orchestrate.py run <config name>
```

| Where | What it holds |
| :--- | :--- |
| [`live-tests/`](live-tests/README.md) | the tests' data: one config each, the change set (`change_set.json`), prompts, fixed findings and context files, and `logs/` |
| [`orchestrator/`](orchestrator/README.md) | the command line (`orchestrate.py`), the config loader, report, judge and baselines, a preview of a run's model load plan, the shared-database check, and the Windows checklist |
| [`pi/`](pi/README.md) | one review session in a container, driven by Pi |
| [`live-tests/prompts/`](live-tests/prompts/README.md) | ready-made reviewer prompt files and the model builds the tests run |

## Through Pi, in a container: `pi/`

`pi/pi_driver.py` runs Pi (a coding agent) in a throwaway Docker container (through [pi_session_lib.py](../libs/pi_session_lib.py)), gives it the reviewer's MCP server and asks it to call the `review` tool on a change of the change set (below), so the path a real caller takes is tested and not only the libraries. One run is one session of one review type (understand, reasoning, verifier or classifier), and can be given what the change is for (`--context-file`) and a saved [understanding](live-tests/README.md#the-understand-stage) (`--understanding-file`). It limits turns and time, leaves `~/.claude` and `~/.pi` untouched, and writes nothing in the checkout except the harness database, `live-tests/logs/db/` (and a `--log` file you ask for). `pi/score_run.py` lists the findings of a reasoning run's output and counts the ones on a clean change. `orchestrator/shared_db_check.py` checks that containers can share that database on this machine. See [pi/README.md](pi/README.md).

## Every reviewer in its own session

An orchestrator, in `libs/`, that runs every reviewer in its own Pi session. It plans which LM Studio models to load, and when, one stage at a time within a memory budget (`orchestrator/plan_check.py` previews that plan with no review sessions); runs each review's sessions in order, combines each stage's results and applies the failure rules; and controls a run so that it can be watched and stopped. `orchestrator/orchestrate.py` is its command line (`list`, `precheck`, `run`, `stop`), and writes a report that lists every finding. It has been run live on a Mac and on Windows. See [Codebase reviewer orchestrator](../docs/architecture/codebase-reviewer-orchestrator.md), [orchestrator/README.md](orchestrator/README.md) and [the commands](live-tests/README.md).

## The live tests: `live-tests/`

Each config in `live-tests/configs/` is a test, run by the orchestrator above through `orchestrator/orchestrate.py`; `/cr-gh-run-harness` does the choosing and running from Claude Code. See [live-tests/README.md](live-tests/README.md).

## The judge: what each finding states

A finding's lines say where a model looked, not what it claimed, so a finding on the line a fix changed can still be about something else. The judge is a second model that reads each finding of a finished run beside the known defects of its change and says which one it states, or none. It works on any finished run: one with a reasoning stage, and one with none, which starts from fixed findings (each a known defect's claim, plus one that is not). When the run also had a classifier, it doubles as a check of the rubric: a small classifier answers a yes/no question per finding and entry, and the judge's independent answer is set beside it. It belongs to the harness: it is not part of a review, and the review tool never sees it.

- **What a finding turns out to be:**

  | Result | Meaning |
  | --- | --- |
  | the fix's reason | it states a known defect: the same cause and effect, wherever it points |
  | a different reason on a changed line | it states none, though it names a line the fix changed |
  | unrelated | it states none, and is somewhere else. The code may hold a defect nobody has listed, so this is not "wrong" |
  | false alarm | it is on a clean change. The judge is not asked: there is no defect to state |
  | not judged | the request failed or the reply could not be read |

- **What became of each known defect,** per review: found (a finding the pipeline kept states it), thrown away (only a finding that grounding dropped or the verifiers rejected does), missed, or not known (the review gave no result, lost a reviewer, or holds a finding that was not judged).
- **What the run is expected to find.** The optional `testing.judge.findings` says which defects the run must find, so the result can say for each whether it was found and a line reads "N of M expected defects found". It is `"all"` (every change the run reviews, every known defect of each), `"None"` (nothing: for a config that reviews only clean changes, and a string because `null` reads as left out) or a list of entries, one per change: `{"key": "change-13"}` expects every known defect of that change, and `{"key": "change-02", "defects": ["F2"]}` only those listed. With a list, a change that is not listed has no expectation: its findings are not judged, and nothing is said to be missing from it. A clean change cannot be listed (use `"None"` when a config reviews only clean changes). With no `findings`, every change and known defect is covered and none is called expected. An expected defect that was not found is only reported: the exit code stays 0. It is read on the host and never reaches a session. In a run with no reasoning stage nothing was raised, so a review is whole, and a defect no kept finding states is "missed" rather than "not known", when its result is complete and every finding was judged.
- **Settings.** The `testing.judge` object of the run's config, which also holds the calling model (`agents.pi`), because each machine and format has models of its own. It holds `model`, `contextLength` (what the model is loaded with) and `promptFile`, all required, and the optional `maxReplyTokens`. The most tokens one reply may take is worked out for each request as the room `contextLength` has left after it (the reviewers' rule, `output_limit_for`), because a model that thinks before it answers spends most of a reply thinking and a fixed number cuts off whichever finding it thinks longest about; `maxReplyTokens` replaces that limit. A reply still cut off at the limit is "not judged", and says how many of its tokens were thinking. The optional `timeoutSeconds` is how long one request may take (`--timeout` replaces it; with neither, 120): a model that loops while it thinks is ended by it, and that finding is "not judged" too, never read as "matches nothing". The optional `temperature` (0 or more, default 0) is sent with each of the judge's requests, and `judge.json` and `judge.md` name it. So are `topK`, `topP`, `repeatPenalty` and `presencePenalty`, all optional with no default and held to [the reviewers' rules](../docs/codebase-reviewer.md): one left out is not sent. `thinking` and `reasoningEffort` are optional too, held to the same rules and sent the same way. `--judge-model` replaces the model for one command. A run never loads it. The command refuses a model that is one of the run's reviewers (understand, reasoning, verifier or classifier), since it helped write, check or rate the findings and would grade its own work; `--allow-same-model` overrides that. The calling model is not refused: it only sends the call to the review tool and writes no finding.
- **Prompt.** The file named by `testing.judge.promptFile` (relative to the config's folder, under `live-tests/prompts/`), with no wording kept in code. `judge-model-example.md` is the starting point for a new one. The result names the file and a hash of its text. For each finding the judge is given the finding (file, lines, class, claim, failing input, quoted code) and, for each known defect of its change, what was wrong, the message of the commit that fixed it and the lines that commit changed; never those of another change. **It is never given the rubric's answer or what the verifiers said,** so it cannot be led by them. It replies `MATCH: <id or none>` and `REASON: <one sentence>`; any other reply is "not judged", never read as "none": text besides the two lines (a `<think>` block aside), or a defect of another change, makes it so.
- **What it reads.** Every finding the run's report lists, also those grounding dropped or the verifiers rejected. The result says when one of those gives the fix's reason, and how many of the false alarms are among them.
- **Run it** after a run has ended (it loads the judge model, so it takes the machine's lock and cannot overlap a run):

  ```
  .venv/bin/python harness/orchestrator/orchestrate.py judge <run folder, or its name under live-tests/logs/> [--judge-model M] [--allow-same-model] [--timeout S]
                                                         [--baselines FILE]
  ```

  It writes `judge.json` and `judge.md` in the run's folder and leaves `report.json` and `report.md` as they are. **A second judge of the same run replaces the first one's files** (a line says which model's result it replaced), so copy them first to keep both; the last line of the output, however the command ends, starts `judge ended` (an argument the parser refuses stops it before that). Exit code 0: every finding judged; 1: some were not (the file says why); 2: it could not start; 3: it was stopped with Ctrl+C or `orchestrate.py stop` (nothing is written and the model is unloaded). `stop` asks the judge between two findings, so a request already sent is waited for (at most the timeout).
- **Read the result as a lead.** The judge is a small local model too and nothing checks it, so read a sample of the findings. `judge.md` lists the findings thrown away though they give the fix's reason, those that give another reason on a changed line, every one on a clean change and, when there was a classifier, those where the rubric and the judge differ (the first few are marked "read this").
- **Against a baseline.** The defects found are set beside the config's baselines file, or another's with `--baselines`: both counts for each defect, or for a clean change the findings on it beside the limit. A run whose report lists no finding, or only findings on clean changes (which the judge is not asked about), needs no judge model and is compared too. See [Baselines](live-tests/README.md#baselines).

## The change set

The harness reviews real commits of public repositories whose defects are known because a later commit fixed them. The list is
[`live-tests/change_set.json`](live-tests/change_set.json), and `orchestrator/libs/change_set_lib.py` reads it.

**What a change is.** One commit, reviewed against its parent. It either introduced a defect, and then the list has, for each
one, what was wrong in one sentence, the commit that fixed it, that commit's message and the lines it changed, numbered as in the
reviewed commit, or the file it brought back when the reviewed commit had deleted it. Or it is **clean**: it has no known defect, so any finding on it counts as a false alarm and is listed for a
person to check. Clean does not mean proven correct.

| Change | Repository | Commit | Known defects | File of the fix |
| --- | --- | --- | --- | --- |
| `change-01` | mongodb-labs/mongo-connector | `2e1948ad1278` | F1 | `mongo_connector/oplog_manager.py` |
| `change-02` | psf/requests | `4677ba5cd9ba` | F2 | `requests/models.py` |
| `change-03` | SergiusTheBest/plog | `53e881cfe6ae` | F3 | `include/plog/Log.h` |
| `change-04` | mongodb-labs/mongo-connector | `177654d39448` | F4 | `mongo_connector/doc_managers/solr_doc_manager.py` |
| `change-05` | charmbracelet/freeze | `587eff3d152e` | F5 | `ansi.go` |
| `change-06` | psf/requests | `02618c8df507` | none (clean) |  |
| `change-08` | psf/requests | `3a9d9f22791d` | F7 | `requests/auth.py` |
| `change-09` | SergiusTheBest/plog | `1515e2327161` | F8 | `include/plog/CsvFormatter.h` |
| `change-10` | mongodb-labs/mongo-connector | `49933317954f` | F9 | `mongo-connector/oplog_manager.py` |
| `change-11` | SergiusTheBest/plog | `7c1593c3a9c5` | none (clean) |  |
| `change-12` | charmbracelet/freeze | `168f49a3bb8a` | F10 | `main.go` |
| `change-13` | mongodb-labs/mongo-connector | `b586127ac6ef` | F11, F12 | `mongo_connector/doc_managers/doc_manager_base.py` |
| `change-14` | psf/requests | `5e94f38001fd` | F13 | `requests/sessions.py` |
| `change-15` | psf/requests | `4947cd01ae4e` | none (clean) |  |
| `change-16` | mongodb-labs/mongo-connector | `f67050ed8484` | F14, F15 | `mongo_connector/compat.py` (deleted by the change), `mongo_connector/util.py` |
| `change-17` | mongodb-labs/mongo-connector | `2234340ad2b9` | F16 | `mongo-connector/doc_managers/doc_manager_simulator.py` (deleted by the change) |

The licences are Apache-2.0 (mongo-connector, requests) and MIT (plog, freeze). No code of these repositories is kept in this one.

**Where the code comes from.** `orchestrate.py precheck` (and `run`, for the changes it reviews) fetches each commit and its
parent from the public repository into `live-tests/logs/changes/`, which Git ignores: about a second a change, once. A session's
repository is built from that cache with no network. It holds those two commits and nothing else, tagged `harness/base` and
`harness/change` for every change, so the commit that fixed the defect is not in it and nothing in it says which change it is.

**What is credited.** Nothing, by line: a finding's lines say where a model looked, not what it claimed. The report lists every
finding whole, and [the judge](#the-judge-what-each-finding-states) says which known defect each one states. A pipeline
config also holds a rubric of category entries (what a defect should not have), not the list's sentences. The one
count that needs no judging is the findings on clean changes.

**The list is never mounted in a container.** The rubric holds category entries, not its sentences, and only classifier sessions are given the rubric.

**Adding a change.** Choose the commit by reading the fix: the defect must be in the reviewed commit's diff and not already
in its parent, and the fix must be about it. Then:

1. Clone the repository in full and run `change_set_lib.py lines <clone> <reviewed commit> <fix commit> [file ...]` (in
   `orchestrator/libs/`), which prints the `lines` of the entry. Name the code files to leave out tests and docs. When the fix brings back a file
   the reviewed commit deleted there are no lines to print: list the file under `deleted`, instead of `lines` or beside it.
2. Add the entry with the next `change-NN`, an unused `F` id, and the repository's licence. Do not use `change-07` or `F6`
   again: that entry was removed because its defect was already in the parent commit.
3. Add `pipeline-gguf-NN` and `pipeline-mlx-NN`, `NN` being the change's number: copy the config of a change in the same language, set `testing.changes` to the new change, give it a rubric (its own entry, another change's entry and `change-applied-to-one-copy`) and a `testing.judge.findings` entry for it.

Never change the commit of an existing entry: that changes what a recorded result was measured on.

## Where a run is recorded

Every review session records into one database of its own, `live-tests/logs/db/codebase-reviewer.db` (ignored by Git, one
per machine, kept between runs), so test runs stay out of the real history under `~/.claude/claude-runway/`. Each run also
writes its report to `live-tests/logs/<date-time>-<config>/`. See [pi/README.md](pi/README.md) and
[live-tests/README.md](live-tests/README.md).

## Recommended models

For local deployment within a **3 GB to 9 GB** memory or VRAM footprint, here are the recommended **Instruct-tuned** models. These models include built-in chat templates (like ChatML or Llama-3) and pre-configured stop tokens, ensuring they answer your prompts directly without endlessly hallucinating text.

**When a model is added to a config or swapped for another,** run `/cr-gh-fetch-model-card <config-name> <reviewer-name>` (a contributor skill in `.claude/skills/`). It finds the model's card (from `lms ls --json`, following a conversion such as an MLX or GGUF build to the maker's own card), saves the card's text and reads it as written, so no setting is paraphrased. It then reports what the maker recommends for sampling, thinking and output length, with the card's link, and a table of each setting the reviewer can send, the reviewer's value now beside the recommended one. It lists what it will not set (a recommendation with no reviewer key, or a setting the card does not give), asks whether to change the config, and edits only the agreed keys of that reviewer if the answer is yes. It loads no model and runs no test. Whether a changed setting is kept is the person's call: run the same test changes before and after. What it returns for `reasoning-1` of `pipeline-mlx-01` (`qwen/qwen3.8-27b`, read on 2026-12-30; the id loads a Q4_K_M GGUF build on the Windows desktop, and the card is the maker's, `Qwen/Qwen3.8-27B`):

```text
Card: https://huggingface.co/Qwen/Qwen3.8-27B  (Best Practices, and generation_config.json)
Thinking mode: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0
Instruct (non-thinking) mode: temperature 0.7, top_p 0.80, top_k 20, min_p 0.0, presence_penalty 1.5, repetition_penalty 1.0
Thinking is on by default; reasoning_effort is xhigh (default), medium or low.
Output length for agentic tasks: reasoning 262,144 tokens, final response 131,072 tokens.
The table below uses the thinking mode: the reviewer sets reasoningEffort low, so it thinks.

key              now    card         change
temperature      0.2    1.0          yes
topK             64     20           yes
topP             0.95   0.95         unchanged
reasoningEffort  low    xhigh is the card's default; low is only listed as supported  unchanged (see the caution)
repeatPenalty    unset  1.0          yes (the card's value is the neutral one)
presencePenalty  unset  0.0          yes (the card's value is the neutral one)
maxOutputTokens  unset (not sent)  262,144 / 131,072; 262,144 is above the reviewer's context (132,768) and 131,072 just under it, so either would lower the limit little or not at all

Not set: min_p (no reviewer key), preserve_thinking (no reviewer key).
Caution: the engine decides whether presencePenalty has an effect (it changed nothing on three MLX models on 2026-12-27).
Caution, from the card: "In multi-turn agentic tasks, lower reasoning effort does not always reduce overall task completion time. Although it may produce faster per-turn responses, it can also lead to insufficient analysis, more failures, and repeated retries, which may increase total latency and token consumption." This reviewer calls tools at low.
Change the config?
```

### Which build runs where

A model ships in more than one file format, and the format decides which machines can run it:

| Format | Runs on | Builds the live tests run |
| :-- | :-- | :-- |
| **MLX** | Apple Silicon (M-series Macs) only | Understand: `openai/gpt-oss-20b` and `google/gemma-4-e4b`. Reviewer: `qwen/qwen3.8-27b`. Classifier: `granite-3.3-8b-instruct`. Verifier: `qwen3-4b-instruct-2507-mlx`, `gemma-4-12b-coder-fable5-composer2.5`, `mellum2.1-12b-a2.5b-thinking`, `mistralai/devstral-small-2-2512` (4-bit). Other quants not recorded |
| **GGUF** | Any platform LM Studio runs on (Windows, Linux, macOS), Apple Silicon included | Reviewer: Qwen3-Coder-30B-A3B-Instruct Q4_K_M, Qwen3-4B-2507 Q4_K_M. Classifier: Granite-3.3-8B Q4_K_M. Verifier: Qwen2.5-7B-Instruct Q4_K_M, Qwen3.5-9B Q4_K_M |

- **On a machine without Apple Silicon only the GGUF builds run.** A result on an MLX build does not carry over to a GGUF build of the same model.
- **A model id does not say its format.** `meta-llama-3.1-8b-instruct` was the 4-bit MLX build when it was measured on the Mac, and the same id on a Windows machine can be a Q4_K_M GGUF build, which was never measured. Check what an id loads with `lms ls --json` (`path` and `quantization`) before trusting a number.

### 1. Codebase-reviewer models

The models behind the `codebase-reviewer` need to hold large contexts (e.g., git diffs, pull request comments, project style guides) and communicate structured, actionable suggestions in idiomatic English.

When you report or compare a result, name the build (format and quant, for example "Qwen2.5-Coder-7B 4-bit MLX"), not just the family: LM Studio ids do not carry the quant reliably, and an id can change when a second build of the same model is installed. `live-tests/prompts/README.md` has the LM Studio id, source repository and quant of the builds the GGUF configs run; the models a config runs are named in the config itself (`live-tests/configs/`). The sections below recommend models by role, whether or not a config runs them now.

- **Qwen2.5-Coder-7B-Instruct**
  - **MLX Repo (the build earlier live tests ran):** `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` (\~4.3 GB), LM Studio id `qwen2.5-coder-7b-instruct-mlx`; `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` is a different conversion
  - **GGUF build earlier live tests ran on Windows:** `lmstudio-community/Qwen2.5-Coder-7B-Instruct-GGUF` (`Q4_K_M` \~4.7 GB)
  - **Embedded Template:** Native ChatML (`<|im_start|>`, `<|im_end|>`)
  - **Reply format and prompt:** `lines`. As a reasoning reviewer it used a prompt file of its own (removed with the configs that named it), which replaced the built-in reply instructions, and an inline `prompt` that said what that reviewer looks for. No live test uses a `translator`: no measured model needs one. `json` is also a reply format; see `live-tests/prompts/README.md`.
  - **Why it works out of the box:** Unlike the Base variant, the `-Instruct` checkpoint contains pre-configured stop criteria in its tokenizer config. It handles multi-file diffs and refactoring without hallucinating follow-up text.

- **Seed-Coder-8B-Instruct**
  - **GGUF build:** `unsloth/Seed-Coder-8B-Instruct-GGUF` (`Q4_K_S` \~4.8 GB), LM Studio id `seed-coder-8b-instruct`
  - **MLX build:** `mlx-community/Seed-Coder-8B-Instruct-6bit` (\~6.7 GB), the same id
  - **Reply format and prompt:** `lines`, built-in reply instructions, no `promptFile`.

### 2. Code Classifier Models

For each finding the classifier answers, one rubric entry at a time, whether the finding falls under that entry's definition, and its answer is the model's probability of "yes" read from its token probabilities. A classifier therefore has to return token probabilities (the reasoning-distilled DeepSeek builds, whose reply starts with their thinking, do not), and it has to rate the entries on a scale the rubric's `score` cut-offs fit.

- **Qwen2.5-Coder-7B-Instruct** (4-bit MLX)
  - **MLX Repo:** `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` (\~4.3 GB), LM Studio id `qwen2.5-coder-7b-instruct-mlx`
  - **Embedded Template:** Native ChatML

- **Granite-3.3-8B-Instruct** (4-bit MLX)
  - **MLX Repo:** `mlx-community/granite-3.3-8b-instruct-4bit`, LM Studio id `granite-3.3-8b-instruct` (check which build the id loads with `lms ls --json`)
  - **GGUF build the live tests run on Windows:** `lmstudio-community/granite-3.3-8b-instruct-GGUF` (`Q4_K_M` \~4.9 GB)

### 3. Code Verifier Models

Code verification requires explicit logic-tracing to catch off-by-one errors, race conditions, or unhandled null branches. These reasoning-distilled models generate hidden thinking chains before issuing an assessment.

- **Mellum2.1-12B-A2.5B-Thinking**
  - **MLX Repo (the build earlier live tests ran):** `mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit` (\~9.9 GB, above the range this section is for), LM Studio id `mellum2.1-12b-a2.5b-thinking`
  - **Measured on 2026-12-13,** on the Mac at temperature 0, with the built-in verifier instructions for both models, on 43 hand-checked claims about the change set's commits and other commits of the same repositories (19 real defects, 24 wrong claims), one run each. The claims are not in the repository.

    | Verifier | Real defects confirmed | Wrong claims rejected |
    | :-- | :-- | :-- |
    | Mellum2.1-12B-A2.5B-Thinking 6-bit | 16 of 19 | 24 of 24 |
    | DeepSeek-R1-Distill-Qwen-7B 4-bit | 7 of 19 | 18 of 24 |

- **DeepSeek-R1-Distill-Qwen-7B**
  - **MLX Repo:** `mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit` (\~4.3 GB)
  - **Higher-Precision MLX:** `mlx-community/DeepSeek-R1-Distill-Qwen-7B-8bit` (\~8.1 GB)
  - **GGUF build earlier live tests ran on Windows:** `lmstudio-community/DeepSeek-R1-Distill-Qwen-7B-GGUF` (`Q4_K_M` \~4.7 GB)
  - **Embedded Template:** Reasoning ChatML (outputs `<think>...</think>` before the answer)
  - **Why it works out of the box:** Distilled from DeepSeek-R1 onto Qwen2.5. Traces execution paths step-by-step and automatically stops generation once the final verdict is reached.

- **DeepSeek-R1-Distill-Llama-8B**
  - **MLX Repo:** `mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit` (\~4.5 GB)
  - **GGUF build earlier live tests ran on Windows:** `bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF` (`Q4_K_S` \~4.7 GB)
  - **Embedded Template:** Reasoning Llama-3 format
  - **Why it works out of the box:** Combines Llama-3 structure with reasoning tokens. Suitable for synthesizing edge-case unit tests (e.g., Hypothesis/PyTest) to falsify suspect code.

- **Seed-Coder-8B-Reasoning**
  - **MLX Repo:** `mlx-community/Seed-Coder-8B-Reasoning-6bit` (\~6.7 GB)
  - **GGUF build:** `unsloth/Seed-Coder-8B-Reasoning-GGUF` (`Q4_K_S` \~4.8 GB)
  - **LM Studio id:** `seed-coder-8b-reasoning` for both, so check which build the id loads with `lms ls --json`

### Hugging Face Direct Download Reference

Where the models of the live tests come from, split by what runs where (see "Which build runs where"). The
caller is the model that calls the `review` tool; the judge is the model that says which known defect a finding states.
1 GB = 10^9 bytes.

#### Apple Silicon only (MLX)

Where a repository or size was not recorded, run `lms ls --json` on the Mac and fill it in.

| Role | LM Studio id | Hugging Face repository | Download |
| :-- | :-- | :-- | :-- |
| **Understand** | `openai/gpt-oss-20b` | `openai/gpt-oss-20b` (MXFP4) | 12.10 GB |
| **Understand** | `google/gemma-4-e4b` | not recorded | 6.86 GB |
| **Reviewer** | `qwen/qwen3.8-27b` | `qwen/qwen3.8-27b` (4-bit) | 16.08 GB |
| **Verifier** | `qwen3-4b-instruct-2507-mlx` | not recorded | not recorded |
| **Verifier** | `mistralai/devstral-small-2-2512` | `mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit` (4-bit) | not recorded |
| **Verifier** | `mellum2.1-12b-a2.5b-thinking` | not recorded | not recorded |
| **Verifier, caller** | `gemma-4-12b-coder-fable5-composer2.5` | not recorded | not recorded |
| **Classifier** | `granite-3.3-8b-instruct` | `mlx-community/granite-3.3-8b-instruct-4bit` (4-bit, as recorded for an earlier config; not re-checked) | \~4.6 GB |

#### Any platform (GGUF)

All Q4_K_M; sizes from `lms ls --json` on the Windows desktop on 2026-12-19. Where the repository is the LM Studio catalog id, that is what `lms ls` reports as `path`.

| Role | LM Studio id | Repository (`path`) | Download |
| :-- | :-- | :-- | :-- |
| **Reviewer** | `qwen3-coder-30b-a3b-instruct` | `lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-GGUF` | 18.63 GB |
| **Reviewer** | `qwen/qwen3-4b-2507` | `qwen/qwen3-4b-2507` | 2.50 GB |
| **Verifier** | `qwen2.5-7b-instruct` | `lmstudio-community/Qwen2.5-7B-Instruct-GGUF` | 4.68 GB |
| **Verifier** | `qwen/qwen3.5-9b` | `qwen/qwen3.5-9b` | 6.55 GB |
| **Classifier** | `granite-3.3-8b-instruct` | `lmstudio-community/granite-3.3-8b-instruct-GGUF` | 4.94 GB |
| **Caller** | `google/gemma-4-e2b` | `google/gemma-4-e2b` | 4.41 GB |
| **Judge** | `google/gemma-4-12b` | `google/gemma-4-12b` | 7.56 GB |
