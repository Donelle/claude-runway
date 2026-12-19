# Live review harness

Runs the codebase-reviewer against a **real LM Studio**. The unit tests never do that, so they prove the plumbing and
say nothing about review quality. This answers the questions they cannot: what does this model report on real commits
whose defects are known, and does a review run end to end.

A development tool, not product code, and how the local review quality is measured (see Track F in `EVALUATION.md`). CI does not lint or type-check this folder, it is not shipped in the wheel, and nothing here gates a PR. Run it by hand. It needs Docker and LM Studio:

```
docker build -t claude-runway-pi:dev harness/pi                         # once
.venv/bin/python harness/live-tests/orchestrate.py list                 # which tests can run here
.venv/bin/python harness/live-tests/orchestrate.py run <config name>
```

| Where | What it holds |
| :--- | :--- |
| [`live-tests/`](live-tests/README.md) | the tests (one config each), the change set (`change_set.json`, read by `libs/change_set_lib.py`) and the command line, `orchestrate.py` |
| [`orchestrator/`](orchestrator/README.md) | model loading, running each review's sessions, combining results, run control |
| [`pi/`](pi/README.md) | one review session in a container, driven by Pi |
| [`live-tests/prompts/`](live-tests/prompts/README.md) | ready-made reviewer prompt files and the model builds the tests run |

## Through Pi, in a container: `pi/`

`pi/pi_driver.py` runs Pi (a coding agent) in a throwaway Docker container, gives it the reviewer's MCP server and asks it to call the `review` tool on a change of the change set (below), so the path a real caller takes is tested and not only the libraries. One run is one session of one review type (reasoning, verifier or classifier). It caps turns, tool calls and time, leaves `~/.claude` and `~/.pi` untouched, and writes nothing in the checkout except the harness database, `live-tests/logs/db/` (and a `--log` file you ask for). `pi/score_run.py` lists the findings of a reasoning run's output and counts the ones on a clean change. `orchestrator/shared_db_check.py` checks that containers can share that database on this machine. See [pi/README.md](pi/README.md).

## Every reviewer in its own session: `orchestrator/`

An orchestrator that runs every reviewer in its own Pi session. It plans which LM Studio models to load, when, and which can stay loaded, within a memory budget (`orchestrator/plan_check.py` previews that plan with no review sessions); runs each review's sessions in order, combines each stage's results and applies the failure rules; and controls a run so that it can be watched and stopped. `live-tests/orchestrate.py` is its command line (`list`, `precheck`, `run`, `stop`), and writes a report that lists every finding. It has been run live on a Mac and on Windows. See [orchestrator/README.md](orchestrator/README.md) and [the commands](live-tests/README.md).

## The live tests: `live-tests/`

Each config in `live-tests/configs/` is a test, run by the orchestrator above through `live-tests/orchestrate.py`; `/cr-gh-run-harness` does the choosing and running from Claude Code. See [live-tests/README.md](live-tests/README.md).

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
- **What the run is expected to find.** The optional `testing.judge.findings` says which defects the run must find, so the result can say for each whether it was found and a line reads "N of M expected defects found". It is `"all"` (every change the run reviews, every known defect of each) or a list of entries, one per change: `{"key": "change-13"}` expects every known defect of that change, and `{"key": "change-02", "defects": ["F2"]}` only those listed. With a list, a change that is not listed has no expectation: its findings are not judged, and nothing is said to be missing from it. A clean change cannot be listed. With no `findings`, every change and known defect is covered and none is called expected. An expected defect that was not found is only reported: the exit code stays 0. It is read on the host and never reaches a session. In a run with no reasoning stage nothing was raised, so a review is whole, and a defect no kept finding states is "missed" rather than "not known", when its result is complete and every finding was judged.
- **Settings.** The `testing.judge` object of the run's config, next to `testing.caller`, because each machine and format has models of its own. It holds `model`, `contextLength` (what the model is loaded with) and `promptFile`, all required, and the optional `maxReplyTokens`. The most tokens one reply may take is worked out for each request as the room `contextLength` has left after it (the reviewers' rule, `output_limit_for`), because a model that thinks before it answers spends most of a reply thinking and a fixed number cuts off whichever finding it thinks longest about; `maxReplyTokens` replaces that limit. A reply still cut off at the limit is "not judged", and says how many of its tokens were thinking. The optional `timeoutSeconds` is how long one request may take (`--timeout` replaces it; with neither, 120): a model that loops while it thinks is ended by it, and that finding is "not judged" too, never read as "matches nothing". The optional `temperature` (0 or more, default 0) is sent with each of the judge's requests, and `judge.json` and `judge.md` name it. `--judge-model` replaces the model for one command. A run never loads it. The command refuses a model that is one of the run's reviewers (reasoning, verifier or classifier), since it wrote, checked or scored the findings and would grade its own work; `--allow-same-model` overrides that. The calling model is not refused: it only sends the call to the review tool and writes no finding.
- **Prompt.** The file named by `testing.judge.promptFile` (relative to the config's folder, under `live-tests/prompts/`), with no wording kept in code. `judge-model-example.md` is the starting point for a new one. The result names the file and a hash of its text. For each finding the judge is given the finding (file, lines, class, claim, failing input, quoted code) and, for each known defect of its change, what was wrong, the message of the commit that fixed it and the lines that commit changed; never those of another change. **It is never given the rubric's answer or what the verifiers said,** so it cannot be led by them. It replies `MATCH: <id or none>` and `REASON: <one sentence>`; any other reply is "not judged", never read as "none": text besides the two lines (a `<think>` block aside), or a defect of another change, makes it so.
- **What it reads.** Every finding the run's report lists, also those grounding dropped or the verifiers rejected. The result says when one of those gives the fix's reason, and how many of the false alarms are among them.
- **Run it** after a run has ended (it loads the judge model, so it takes the machine's lock and cannot overlap a run):

  ```
  .venv/bin/python harness/live-tests/orchestrate.py judge <run folder, or its name under live-tests/logs/> [--judge-model M] [--allow-same-model] [--timeout S]
  ```

  It writes `judge.json` and `judge.md` in the run's folder and leaves `report.json` and `report.md` as they are. **A second judge of the same run replaces the first one's files** (a line says which model's result it replaced), so copy them first to keep both; the last line of the output, however the command ends, starts `judge ended` (an argument the parser refuses stops it before that). Exit code 0: every finding judged; 1: some were not (the file says why); 2: it could not start; 3: it was stopped with Ctrl+C or `orchestrate.py stop` (nothing is written and the model is unloaded). `stop` asks the judge between two findings, so a request already sent is waited for (at most the timeout).
- **Read the result as a lead.** The judge is a small local model too and nothing checks it, so read a sample of the findings. `judge.md` lists the findings thrown away though they give the fix's reason, those that give another reason on a changed line, every one on a clean change and, when there was a classifier, those where the rubric and the judge differ (the first few are marked "read this"). Nothing here is a baselines bar.

## The change set

The harness reviews real commits of public repositories whose defects are known because a later commit fixed them. The list is
[`live-tests/change_set.json`](live-tests/change_set.json), and `live-tests/libs/change_set_lib.py` reads it.

**What a change is.** One commit, reviewed against its parent. It either introduced a defect, and then the list has, for each
one, what was wrong in one sentence, the commit that fixed it, that commit's message and the lines it changed, numbered as in the
reviewed commit. Or it is **clean**: it has no known defect, so any finding on it counts as a false alarm and is listed for a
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

The licences are Apache-2.0 (mongo-connector, requests) and MIT (plog, freeze). No code of these repositories is kept in this one.

**Where the code comes from.** `orchestrate.py precheck` (and `run`, for the changes it reviews) fetches each commit and its
parent from the public repository into `live-tests/logs/changes/`, which Git ignores: about a second a change, once. A session's
repository is built from that cache with no network. It holds those two commits and nothing else, tagged `harness/base` and
`harness/change` for every change, so the commit that fixed the defect is not in it and nothing in it says which change it is.

**What is credited.** Nothing, by line: a finding's lines say where a model looked, not what it claimed. The report lists every
finding whole, and [the judge](#the-judge-what-each-finding-states) says which known defect each one states. A full pipeline
config also holds a rubric with one `high` entry for each known defect, whose definition is the list's sentence for it. The one
count that needs no judging is the findings on clean changes.

**The list is never mounted in a container.** Its sentences do reach classifier sessions, through the rubric above.

**Adding a change.** Choose the commit by reading the fix: the defect must be in the reviewed commit's diff and not already
in its parent, and the fix must be about it. Then:

1. Clone the repository in full and run `change_set_lib.py lines <clone> <reviewed commit> <fix commit> [file ...]` (in
   `live-tests/libs/`), which prints the `lines` of the entry. Name the code files to leave out tests and docs.
2. Add the entry with the next `change-NN`, an unused `F` id, and the repository's licence. Do not use `change-07` or `F6`
   again: that entry was removed because its defect was already in the parent commit.
3. Add a rubric entry to every config that runs all three stages (both `pipeline-*-all-01` configs and `pipeline-mlx-all-02`), and the change to the configs that should review it.

Never change the commit of an existing entry: that changes what a recorded result was measured on.

## Where a run is recorded

Every review session records into one database of its own, `live-tests/logs/db/codebase-reviewer.db` (ignored by Git, one
per machine, kept between runs), so test runs stay out of the real history under `~/.claude/claude-runway/`. Each run also
writes its report to `live-tests/logs/<date-time>-<config>/`. See [pi/README.md](pi/README.md) and
[live-tests/README.md](live-tests/README.md).

## Recommended models

For local deployment within a **3 GB to 9 GB** memory or VRAM footprint, here are the recommended **Instruct-tuned** models. These models include built-in chat templates (like ChatML or Llama-3) and pre-configured stop tokens, ensuring they answer your prompts directly without endlessly hallucinating text.

### Which build runs where

A model ships in more than one file format, and the format decides which machines can run it:

| Format | Runs on | Builds the live tests run |
| :-- | :-- | :-- |
| **MLX** | Apple Silicon (M-series Macs) only | Reviewer: Qwen2.5-Coder-7B 4-bit, Seed-Coder-8B 6-bit. Classifier: Qwen2.5-Coder-7B 4-bit, Granite-3.3-8B 4-bit. Verifier: Mellum2.1-12B-A2.5B-Thinking 6-bit, DeepSeek-R1-Distill-Qwen-7B 4-bit, Seed-Coder-8B-Reasoning 6-bit |
| **GGUF** | Any platform LM Studio runs on (Windows, Linux, macOS), Apple Silicon included | Reviewer: Qwen2.5-Coder-7B Q4_K_M, Seed-Coder-8B Q4_K_S. Classifier: Qwen2.5-Coder-7B Q4_K_M, Granite-3.3-8B Q4_K_M. Verifier: DeepSeek-R1-Distill-Qwen-7B Q4_K_M, DeepSeek-R1-Distill-Llama-8B Q4_K_S, Seed-Coder-8B-Reasoning Q4_K_S |

- **On a machine without Apple Silicon only the GGUF builds run.** A result on an MLX build does not carry over to a GGUF build of the same model.
- **A model id does not say its format.** `meta-llama-3.1-8b-instruct` was the 4-bit MLX build when it was measured on the Mac, and the same id on a Windows machine can be a Q4_K_M GGUF build, which was never measured. Check what an id loads with `lms ls --json` (`path` and `quantization`) before trusting a number.

### 1. Codebase-reviewer models

The models behind the `codebase-reviewer` need to hold large contexts (e.g., git diffs, pull request comments, project style guides) and communicate structured, actionable suggestions in idiomatic English.

When you report or compare a result, name the build (format and quant, for example "Qwen2.5-Coder-7B 4-bit MLX"), not just the family: LM Studio ids do not carry the quant reliably, and an id can change when a second build of the same model is installed. `live-tests/prompts/README.md` has the LM Studio id, source repository and quant of the builds it names; [live-tests/README.md](live-tests/README.md) lists every config and its models.

- **Qwen2.5-Coder-7B-Instruct**
  - **MLX Repo (the build the live tests run):** `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` (\~4.3 GB), LM Studio id `qwen2.5-coder-7b-instruct-mlx`, in `reasoning-mlx-qwen-7b`, `pipeline-mlx-all-01` and `pipeline-mlx-reason-verifier-01`; `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` is a different conversion
  - **GGUF build the live tests run on Windows:** `lmstudio-community/Qwen2.5-Coder-7B-Instruct-GGUF` (`Q4_K_M` \~4.7 GB), in `reasoning-gguf-qwen-7b`, `classifier-gguf-qwen-7b`, `pipeline-gguf-all-01` and `pipeline-gguf-reason-verifier-01`
  - **Embedded Template:** Native ChatML (`<|im_start|>`, `<|im_end|>`)
  - **Reply format and prompt:** `lines`. As a reasoning reviewer it uses the prompt file [`reasoning-qwen2.5-coder-7b-instruct.md`](live-tests/prompts/reasoning-qwen2.5-coder-7b-instruct.md) in every config, which replaces the built-in reply instructions, and an inline `prompt` that says what that reviewer looks for. No live test uses a `translator`: no measured model needs one. `json` is also a reply format; see `live-tests/prompts/README.md`.
  - **Why it works out of the box:** Unlike the Base variant, the `-Instruct` checkpoint contains pre-configured stop criteria in its tokenizer config. It handles multi-file diffs and refactoring without hallucinating follow-up text.

- **Seed-Coder-8B-Instruct**
  - **GGUF build:** `unsloth/Seed-Coder-8B-Instruct-GGUF` (`Q4_K_S` \~4.8 GB), LM Studio id `seed-coder-8b-instruct`, in `reasoning-gguf-seed-coder-8b`
  - **MLX build:** `mlx-community/Seed-Coder-8B-Instruct-6bit` (\~6.7 GB), the same id, in `reasoning-mlx-seed-coder-8b`
  - **Reply format and prompt:** `lines`, built-in reply instructions, no `promptFile`.

### 2. Code Classifier Models

For each finding the classifier answers, one rubric entry at a time, whether the finding falls under that entry's definition, and its answer is the model's probability of "yes" read from its token probabilities. A classifier therefore has to return token probabilities (the reasoning-distilled DeepSeek builds, whose reply starts with their thinking, do not), and it has to rate the entries on a scale the rubric's `score` cut-offs fit.

- **Qwen2.5-Coder-7B-Instruct** (4-bit MLX)
  - **MLX Repo:** `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` (\~4.3 GB), LM Studio id `qwen2.5-coder-7b-instruct-mlx`, in `classifier-mlx-qwen-7b-4bit`
  - **Embedded Template:** Native ChatML

- **Granite-3.3-8B-Instruct** (4-bit MLX)
  - **MLX Repo:** `mlx-community/granite-3.3-8b-instruct-4bit`, LM Studio id `granite-3.3-8b-instruct`, in `classifier-mlx-granite-3.3-8b`
  - **GGUF build the live tests run on Windows:** `lmstudio-community/granite-3.3-8b-instruct-GGUF` (`Q4_K_M` \~4.9 GB), in `classifier-gguf-granite-3.3-8b`, `pipeline-gguf-all-01` and `pipeline-gguf-verifier-classifier-01`

### 3. Code Verifier Models

Code verification requires explicit logic-tracing to catch off-by-one errors, race conditions, or unhandled null branches. These reasoning-distilled models generate hidden thinking chains before issuing an assessment.

- **Mellum2.1-12B-A2.5B-Thinking**
  - **MLX Repo (the build the live tests run):** `mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit` (\~9.9 GB, above the range this section is for), LM Studio id `mellum2.1-12b-a2.5b-thinking`, in `pipeline-mlx-all-01`
  - **Prompt:** the built-in verifier instructions, no `promptFile`
  - **Measured on 2026-12-13,** on the Mac at temperature 0, with the same prompt for both models, on 43 hand-checked claims about the change set's commits and other commits of the same repositories (19 real defects, 24 wrong claims), one run each. The claims are not in the repository.

    | Verifier | Real defects confirmed | Wrong claims rejected |
    | :-- | :-- | :-- |
    | Mellum2.1-12B-A2.5B-Thinking 6-bit | 16 of 19 | 24 of 24 |
    | DeepSeek-R1-Distill-Qwen-7B 4-bit | 7 of 19 | 18 of 24 |

- **DeepSeek-R1-Distill-Qwen-7B**
  - **MLX Repo:** `mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit` (\~4.3 GB)
  - **Higher-Precision MLX:** `mlx-community/DeepSeek-R1-Distill-Qwen-7B-8bit` (\~8.1 GB)
  - **GGUF build the live tests run on Windows:** `lmstudio-community/DeepSeek-R1-Distill-Qwen-7B-GGUF` (`Q4_K_M` \~4.7 GB), in the `pipeline-gguf-*` configs
  - **Embedded Template:** Reasoning ChatML (outputs `<think>...</think>` before the answer)
  - **Why it works out of the box:** Distilled from DeepSeek-R1 onto Qwen2.5. Traces execution paths step-by-step and automatically stops generation once the final verdict is reached.

- **DeepSeek-R1-Distill-Llama-8B**
  - **MLX Repo:** `mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit` (\~4.5 GB)
  - **GGUF build the live tests run on Windows:** `bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF` (`Q4_K_S` \~4.7 GB), in `verifier-gguf-deepseek-llama-8b`
  - **Embedded Template:** Reasoning Llama-3 format
  - **Why it works out of the box:** Combines Llama-3 structure with reasoning tokens. Suitable for synthesizing edge-case unit tests (e.g., Hypothesis/PyTest) to falsify suspect code.

- **Seed-Coder-8B-Reasoning**
  - **MLX Repo:** `mlx-community/Seed-Coder-8B-Reasoning-6bit` (\~6.7 GB), in `verifier-mlx-seed-coder-8b`
  - **GGUF build:** `unsloth/Seed-Coder-8B-Reasoning-GGUF` (`Q4_K_S` \~4.8 GB), in `verifier-gguf-seed-coder-8b`
  - **LM Studio id:** `seed-coder-8b-reasoning` for both, so check which build the id loads with `lms ls --json`

### Hugging Face Direct Download Reference

The models that a config in `live-tests/configs/` runs, split by what runs where (see "Which build runs where"). The
caller is the model that calls the `review` tool. A download is the size of the model's files on Hugging Face
(1 GB = 10^9 bytes), checked on 2026-12-05.

#### Apple Silicon only (MLX)

| Role | Hugging Face repository | Parameters | Quant | Download | Template | Live tests that run it |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| **Reviewer** | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` | 7B | 4-bit | \~4.3 GB | ChatML | `reasoning-mlx-qwen-7b`, `pipeline-mlx-all-01`, `pipeline-mlx-reason-verifier-01` |
| **Reviewer** | `mlx-community/Seed-Coder-8B-Instruct-6bit` | 8B | 6-bit | \~6.7 GB | not recorded | `reasoning-mlx-seed-coder-8b` |
| **Classifier** | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` | 7B | 4-bit | \~4.3 GB | ChatML | `classifier-mlx-qwen-7b-4bit`, `pipeline-mlx-all-01`, `pipeline-mlx-verifier-classifier-01` |
| **Classifier** | `mlx-community/granite-3.3-8b-instruct-4bit` | 8B | 4-bit | \~4.6 GB | Granite | `classifier-mlx-granite-3.3-8b` |
| **Verifier** | `mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit` | 7B | 4-bit | \~4.3 GB | Reasoning ChatML | `verifier-mlx-deepseek-7b`, `pipeline-mlx-reason-verifier-01`, `pipeline-mlx-verifier-classifier-01` |
| **Verifier** | `mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit` | 12B | 6-bit | \~9.9 GB (as installed, 2026-12-13) | not recorded | `pipeline-mlx-all-01` |
| **Verifier** | `mlx-community/Seed-Coder-8B-Reasoning-6bit` | 8B | 6-bit | \~6.7 GB | not recorded | `verifier-mlx-seed-coder-8b` |
| **Caller** | `lmstudio-community/gemma-4-12B-it-MLX-4bit` | 12B | 4-bit | \~6.8 GB | not recorded | every `-mlx-` config |

#### Any platform (GGUF)

| Role | Hugging Face repository | Parameters | Quant | Download | Template | Live tests that run it |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| **Reviewer** | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-GGUF` | 7B | Q4_K_M | \~4.7 GB | ChatML | `reasoning-gguf-qwen-7b`, `pipeline-gguf-all-01`, `pipeline-gguf-reason-verifier-01` |
| **Reviewer** | `unsloth/Seed-Coder-8B-Instruct-GGUF` | 8B | Q4_K_S | \~4.8 GB | not recorded | `reasoning-gguf-seed-coder-8b` |
| **Classifier** | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-GGUF` | 7B | Q4_K_M | \~4.7 GB | ChatML | `classifier-gguf-qwen-7b` |
| **Classifier** | `lmstudio-community/granite-3.3-8b-instruct-GGUF` | 8B | Q4_K_M | \~4.9 GB | Granite | `classifier-gguf-granite-3.3-8b`, `pipeline-gguf-all-01`, `pipeline-gguf-verifier-classifier-01` |
| **Verifier** | `lmstudio-community/DeepSeek-R1-Distill-Qwen-7B-GGUF` | 7B | Q4_K_M | \~4.7 GB | Reasoning ChatML | the `pipeline-gguf-*` configs |
| **Verifier** | `bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF` | 8B | Q4_K_S | \~4.7 GB | Reasoning Llama-3 | `verifier-gguf-deepseek-llama-8b` |
| **Verifier** | `unsloth/Seed-Coder-8B-Reasoning-GGUF` | 8B | Q4_K_S | \~4.8 GB | not recorded | `verifier-gguf-seed-coder-8b` |
| **Caller** | `lmstudio-community/gemma-4-12B-it-GGUF` | 12B | Q4_K_M | \~7.6 GB | not recorded | every `-gguf-` config |
