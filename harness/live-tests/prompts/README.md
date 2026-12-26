# Prompt files

The prompts the live tests can be given, and the model builds they run on. Three kinds of file live here, for the
three models a live test can use:

- **Reviewer prompts** tell the model being tested how to review and how to reply. A reviewer names one with
  `promptFile`.
- **Caller prompts** (`caller-*.md`) tell the calling model how to call the `review` tool. A config names one with
  `testing.caller.promptFile`.
- **Judge prompts** (`judge-*.md`) tell the judge model how to compare a finding with the known defects of the change it was made on and
  how to reply. A config names one with `testing.judge.promptFile`.

## Contents

- [Reviewer prompt files](#reviewer-prompt-files)
  - [What a `promptFile` does](#what-a-promptfile-does)
  - [The files](#the-files)
  - [The model builds](#the-model-builds)
- [Caller model prompt files](#caller-model-prompt-files)
- [Judge prompt files](#judge-prompt-files)

## Reviewer prompt files

Markdown prompts for the reasoning stage of the `codebase-reviewer` server, used through a reviewer's `promptFile`
(in a reviewers file, or in a live test's config under `harness/live-tests/configs/`). They exist so that what a
model is told can change as we learn what suits it, with no code change: a `promptFile` is read again on every review.

## What a `promptFile` does

- It is **merged** with the reviewer's inline `prompt` text into the reviewer's lens: the inline text first, then the
  file. So a file can carry the lens, examples and extended instructions.
- It **replaces the built-in reply instructions.** Without a `promptFile` the server ends the prompt with the built-in
  instructions for the reviewer's `replyFormat`; with one it adds none. The file has to tell the model how to reply,
  in the format `replyFormat` selects (`lines` by default), because the reader is strict. A model whose own format is
  neither can be given a `translator`: a script that turns its reply into the `replyFormat` format. No model measured so
  far needs one, so no live test uses one, and the harness refuses a config that has one.
- The repo's own rules, the description of how the diff is shown (`INPUT_FORMAT`) and the description of the metadata a
  request may begin with (`CONTEXT_FORMAT`) are still added, **after** the file. So the reply instructions in a file come before them, where the built-in text comes last; if that placement
  turns out to matter for a model, record it below.
- A reviewer that is both a reasoning and a verifier reviewer shares the file, but the verifier adds its own JSON verdict
  instructions after it. Give such a model two reviewer entries instead, one per role.

## The files

| File | What it is |
|---|---|
| [`reasoning-model-example.md`](reasoning-model-example.md) | A starting point for a reasoning reviewer that reads the repository with tools: when to report a defect, the order to work in, and the finding-block reply format. It holds no example finding: a model may copy one into its own reply. Copy it to `reasoning-<model>.md` to start a prompt for a model. |
| [`reasoning-qwen3.md`](reasoning-qwen3.md) | For Qwen3 models as reasoning reviewers with tools: when to call them, and the finding-block reply, with no example finding. Language-neutral. Used by the reasoning reviewer of every `pipeline-mlx-NN` config, and by both reasoning reviewers of every `pipeline-gguf-*` config. |
| [`reasoning-qwen3-python.md`](reasoning-qwen3-python.md) | The Qwen3 file for Python changes. It sets the bar for a finding (a literal failing input, followed line by line), lists where defects in Python tend to be (places to look, not defects to report) and gives two worked replies. No shipped config uses it now. |
| [`verifier-model-example.md`](verifier-model-example.md) | A starting point for a verifier that reads the repository with tools: judge one claim, assume it wrong until the code proves it, and reply with a JSON verdict. Copy it to `verifier-<model>.md`. |
| [`verifier-base.md`](verifier-base.md) | The verifier prompt with no language in it. Used by every verifier in the `pipeline-mlx-NN` configs but `verifier-1` of `-17`, and by both verifiers of every `pipeline-gguf-*` config. |
| [`verifier-devstral.md`](verifier-devstral.md) | The verifier prompt for `mistralai/devstral-small-2-2512`, with no language in it. It follows Mistral's [prompting guide](https://docs.mistral.ai/inference/prompting): the role and task first, Markdown sections, numbered steps, and an ordered list for the verdict where rules could contradict each other. It also says that a path in a claim may be shortened, so a search that finds nothing under a path is repeated without it, and that a reply without the JSON object is thrown away. Used by `verifier-1` of `pipeline-mlx-17`. |
| [`verifier-qwen3-python.md`](verifier-qwen3-python.md) | The verifier prompt for Python changes: what a true finding is and is not, in Python code. No shipped config uses it now. |

The files that are not for Python do not say what to look for: the reviewer's inline `prompt` does where a config has one (the
`pipeline-mlx-NN` reasoning reviewers do, and it comes first); the GGUF reasoning reviewers have none.

## The model builds

**Name the build, not just the model.** A model family comes in several quantizations and several conversions of the same weights, and they behave differently. LM Studio's id for a build can also change: it was `meta-llama-3.1-8b-instruct` while one Llama-3.1 build was installed and became `meta-llama-3.1-8b-instruct@8bit` once a second was added, and back once that second build was removed. So re-check an id with `lms ls --json` before trusting it, and say the quant. The tables give the exact source of each build as `lms ls --json` reports it (`path` and `quantization`); use them, not the family name, to say which model a result belongs to.

The builds are split by where they run. **MLX runs on Apple Silicon only; GGUF runs on any platform LM Studio runs on, Apple Silicon included.** A machine without Apple Silicon can only run the GGUF rows, and a result on an MLX build does not describe the GGUF build of the same model. An id is not a format: the id in a row is what `lms ls` showed for the build in that row, and the same id on another machine may load a different build.

**Apple Silicon only (MLX).** The `pipeline-mlx-NN` configs use `qwen/qwen3.8-27b`, `gemma-4-12b-coder-fable5-composer2.5`, and `granite-3.3-8b-instruct` as the classifier; `-03` to `-15` add `qwen3-4b-instruct-2507-mlx`, the others `openai/gpt-oss-20b`, and `-02`, `-16` and `-17` also `mellum2.1-12b-a2.5b-thinking`; `-17` has `mistralai/devstral-small-2-2512` (`mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit`) as its first verifier. Their sources, formats and quants were not recorded here: run `lms ls --json` on the Mac and add them.

**Any platform (GGUF).** The `pipeline-gguf-*` configs, from `lms ls --json` on the Windows desktop:

| LM Studio id | Source (`path`) | Format | Quant | Size | Role |
|---|---|---|---|---|---|
| `qwen3-coder-30b-a3b-instruct` | `lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-GGUF` (`Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf`) | GGUF | Q4_K_M | 18.63 GB | reasoning (`reviewer-general`) |
| `qwen/qwen3-4b-2507` | `qwen/qwen3-4b-2507` | GGUF | Q4_K_M | 2.50 GB | reasoning (`reviewer-reuse`) |
| `qwen2.5-7b-instruct` | `lmstudio-community/Qwen2.5-7B-Instruct-GGUF` (`Qwen2.5-7B-Instruct-Q4_K_M.gguf`) | GGUF | Q4_K_M | 4.68 GB | verifier (`verifier-1`) |
| `qwen/qwen3.5-9b` | `qwen/qwen3.5-9b` | GGUF | Q4_K_M | 6.55 GB | verifier (`verifier-2`) |
| `granite-3.3-8b-instruct` | `lmstudio-community/granite-3.3-8b-instruct-GGUF` (`granite-3.3-8b-instruct-Q4_K_M.gguf`) | GGUF | Q4_K_M | 4.94 GB | classifier |
| `google/gemma-4-e2b` | `google/gemma-4-e2b` | GGUF | Q4_K_M | 4.41 GB | calling model |
| `google/gemma-4-12b` | `google/gemma-4-12b` | GGUF | Q4_K_M | 7.56 GB | judge |

To compare the two reply formats for a model, run a reasoning config once with each `replyFormat` (see "Reply formats" in [the live tests](../README.md#reply-formats-lines-and-json)). The report's `Readable` column says how many replies could be read.

## Caller model prompt files

By default every calling model is told the same few sentences (`DEFAULT_PROMPT` and `FINDINGS_PROMPT` in [pi_driver.py](../../pi/pi_driver.py)). A model that needs it put differently gets a file of its own through `testing.caller.promptFile`. The file must hold `{type}` and `{params}`: the harness fills in the review type and that session's arguments, so one file serves every stage. Inside the checkout it must be under `prompts/`. The report names the file and a hash of its text, so results from different wordings can be told apart.

The config setting is described in [the live tests](../README.md#a-config).

| File | What it is |
|---|---|
| [`caller-model-example.md`](caller-model-example.md) | A starting point for any model, with no model's own call format in it. Copy it to `caller-<model>.md`. It loads and fills in for every stage. |
| [`caller-gemma-4.md`](caller-gemma-4.md) | What every shipped config uses: `google/gemma-4-e2b` is the caller in the `pipeline-gguf-*` configs and `gemma-4-12b-coder-fable5-composer2.5` in the `pipeline-mlx-NN` configs. An exact copy of the example. The file for `qwen2.5-coder-7b-instruct-mlx` as the caller was removed; the measurements below are of it. |

### What the example does, and why

- **One action, asked for early:** call `review` once, in the first reply.
- **The other tools are named on line 3,** `review_report` and `list_reviewers`, so they are not called instead. Keep the sentence there: with it moved to the end of the Qwen prompt, fewer sessions passed (table below).
- **No made-up notation.** A model may copy an example word for word. An example that only described a call (`reply type: toolCall ...`) was typed back as text, and no session made a call.
- **The result is the tool's to give.** Qwen sometimes wrote a `[TOOL_RESULT]` block of its own instead of calling. The line against that has not been measured.
- **`{type}` and `{params}` stay,** or the config is refused.

### Adapting it to a model

1. Run it unchanged first, and add only what an observed failure calls for. A session that made no call has its reply in `final_text`, in the session file under the run's `findings/` folder.
2. If the model writes the call as text, add the exact format it has to use, taken from the documentation of the model or of LM Studio. For a model without tool use of its own, LM Studio [asks for the call as text](https://lmstudio.ai/docs/developer/openai-compat/tools) between `[TOOL_REQUEST]` and `[END_TOOL_REQUEST]`, which is what the Qwen prompt ends with.
3. Do not carry that line over to another model without checking: a model with tool use of its own has a format of its own.
4. Make sure no two lines contradict each other. In the Qwen prompt, "writing the call as text is a failure" and a line asking for a typed call cannot both stand.
5. Judge a change on 30 or more sessions. When one session in 18 fails on average, a clean run of 18 still happens about a third of the time.

### What was measured

These measurements were made with configs that have since been removed (`reasoning-mlx-qwen-7b`, `classifier-mlx-granite-3.3-8b`, `classifier-gguf-granite-3.3-8b`, `pipeline-mlx-all-01`), so they cannot be repeated as they were. On the Mac, caller `qwen2.5-coder-7b-instruct-mlx` (4-bit MLX), with `reasoning-mlx-qwen-7b` and `classifier-mlx-granite-3.3-8b`. A pass is a session whose `review` call ran. The samples are small. In a later run of `pipeline-mlx-all-01` on the change set (then with one reasoning reviewer and DeepSeek as the verifier), with the prompt as it is, 30 of 32 sessions passed; the other two wrote a `[TOOL_RESULT]` block of their own.

| Wording | Sessions passed |
|---|---|
| The Qwen prompt as it is: `[TOOL_REQUEST]` line, other tools named on line 3 | 51 of 51 |
| The same, with the sentence naming the other tools moved to the end | 28 of 33 |
| No example of a call | 37 of 39 |
| A line asking for reply type `toolCall`, against line 3 | 8 of 18 |
| An example that described the call instead of showing its format | 0 of 18 |

On the Mac, caller `google/gemma-4-12b` (4-bit MLX) with its file, on the change set. A pass is a session whose `review` call ran.

| Run | Sessions passed |
|---|---|
| Reasoning sessions, reviewer `qwen2.5-coder-7b-instruct-mlx` | 30 of 30 |
| `pipeline-mlx-all-01` as it was then, with one reasoning reviewer and DeepSeek as the verifier (15 reasoning, 15 verifier, 4 classifier) | 34 of 34 |

On Windows, caller `google/gemma-4-12b` (Q4_K_M GGUF), classifier sessions only. Reasoning, verifier and pipeline sessions have not been run there with its file. Here a pass is a session the harness accepts, which a `review` call that ran with wrong arguments prevents even when a later call is right.

| Wording | Sessions passed | Sessions with a call that errored |
|---|---|---|
| The driver's own prompt (several classifier configs and pipeline runs) | 63 of 66 | 3: each left out `findings_file`, and none passed |
| The example, unchanged (`classifier-gguf-granite-3.3-8b`, 13 runs) | 65 of 65 | 2: both passed |

The samples are small. The failures stopped, but calls that errored did not clearly become rarer, and the saved session records do not say what was wrong with the two.

## Judge prompt files

The judge ([the judge](../../README.md#the-judge-what-each-finding-states)) is given its whole system text from a file named by `testing.judge.promptFile`; no wording of it is kept in code. The file is plain text with no placeholders: each request after it is one finding and the known defects of the change it was made on. It has to ask for the two lines the judge's reader accepts, `MATCH: <id or none>` and `REASON: <one sentence>`; any other reply is "not judged". It must not hold the change list's claims or the rubric's answers (the prompt folder rule above keeps files elsewhere out). The judge's result names the file and a hash of its text, so results from different wordings can be told apart.

| File | What it is |
|---|---|
| [`judge-model-example.md`](judge-model-example.md) | A starting point for any judge model, with no model's own format in it. Copy it to `judge-<model>.md` and name the copy in `testing.judge.promptFile`. It holds no id or claim of the change list. |
| [`judge-gemma-4.md`](judge-gemma-4.md) | Judge prompt for `google/gemma-4-12b`, the judge of every shipped config. |
