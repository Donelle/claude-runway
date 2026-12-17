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
- The repo's own rules and the description of how the diff is shown (`INPUT_FORMAT`) are still added, **after** the
  file. So the reply instructions in a file come before them, where the built-in text comes last; if that placement
  turns out to matter for a model, record it below.
- A reviewer that is both a reasoning and a verifier reviewer shares the file, but the verifier adds its own JSON verdict
  instructions after it. Give such a model two reviewer entries instead, one per role.

## The files

| File | What it is |
|---|---|
| [`reasoning-lines-example.md`](reasoning-lines-example.md) | The standard file: the lens used in the first reply-format experiments, the built-in plain-lines reply instructions, verbatim, and one worked example reply whose quote contains double quotes. No shipped config uses it. Copy it to `reasoning-<model>.md` to start a prompt for a model. |
| [`reasoning-qwen2.5-coder-7b-instruct.md`](reasoning-qwen2.5-coder-7b-instruct.md) | The base file for Qwen2.5-Coder-7B as a reasoning reviewer, GGUF and MLX: when to report a defect, the reply format and one worked example. It does not say what to look for: each reviewer that uses it says that in its inline `prompt`, which comes first. So two reviewers can share the file and look for different things, as `reviewer` and `reviewer-reuse` do in `pipeline-mlx-all-01`. |
| [`reasoning-seed-coder.md`](reasoning-seed-coder.md) | Written for Seed-Coder-8B as a reasoning reviewer: report a defect only when the input and the wrong result can be named, the reply format (finding blocks, each with a `failing_input` line) and one worked example. Like the Qwen file it does not say what to look for: the reviewer's inline `prompt` does. Used by `reviewer-general` in `pipeline-mlx-all-02`. |

A test keeps the reply instructions in `reasoning-lines-example.md` equal to the built-in text, so the copy cannot drift. A file for one model may word them differently: the test checks that it names every field the reader looks for and that its worked example can be read.

## The model builds

**Name the build, not just the model.** A model family comes in several quantizations and several conversions of the same weights, and they behave differently. LM Studio's id for a build can also change: it was `meta-llama-3.1-8b-instruct` while one Llama-3.1 build was installed and became `meta-llama-3.1-8b-instruct@8bit` once a second was added, and back once that second build was removed. So re-check an id with `lms ls --json` before trusting it, and say the quant. The tables give the exact source of each build as `lms ls --json` reports it (`path` and `quantization`); use them, not the family name, to say which model a result belongs to.

The builds are split by where they run. **MLX runs on Apple Silicon only; GGUF runs on any platform LM Studio runs on, Apple Silicon included.** A machine without Apple Silicon can only run the GGUF rows, and a result on an MLX build does not describe the GGUF build of the same model. An id is not a format: the id in a row is what `lms ls` showed for the build in that row, and the same id on another machine may load a different build.

**Apple Silicon only (MLX)**

| Config | LM Studio id | Source (`path`) | Format | Quant | Size |
|---|---|---|---|---|---|
| `reasoning-mlx-qwen-7b` | `qwen2.5-coder-7b-instruct-mlx` | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` | MLX | 4-bit | 4.30 GB |

**Any platform (GGUF)**

| Config | LM Studio id | Source (`path`) | Format | Quant | Size |
|---|---|---|---|---|---|
| `reasoning-gguf-seed-coder-8b` | `seed-coder-8b-instruct` | `unsloth/Seed-Coder-8B-Instruct-GGUF` (`Seed-Coder-8B-Instruct-Q4_K_S.gguf`) | GGUF | Q4_K_S | 4.84 GB |

**Verifier builds.** The two DeepSeek-Qwen verifier builds are MLX builds (Apple Silicon only) and the DeepSeek-Llama one a GGUF build (any platform), as confirmed on 2026-11-22. `lms ls --json` paths and the GGUF quant were not recorded for them, so the table gives only the id and the format. The Mellum build is `mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit` (MLX, 6-bit, 9.88 GB).

| Config | LM Studio id | Format |
|---|---|---|
| `verifier-mlx-deepseek-7b` | `deepseek-r1-distill-qwen-7b` (the 4-bit build was `@4bit` with two builds installed) | MLX |
| `verifier-gguf-deepseek-llama-8b` | `deepseek-r1-distill-llama-8b` | GGUF |
| `pipeline-mlx-all-01`, `pipeline-mlx-all-02` | `mellum2.1-12b-a2.5b-thinking` | MLX |

To compare the two reply formats for a model, run a reasoning config once with each `replyFormat` (see "Reply formats" in [the live tests](../README.md#reply-formats-lines-and-json)). The report's `Readable` column says how many replies could be read.

## Caller model prompt files

By default every calling model is told the same few sentences (`DEFAULT_PROMPT` and `FINDINGS_PROMPT` in [pi_driver.py](../../pi/pi_driver.py)). A model that needs it put differently gets a file of its own through `testing.caller.promptFile`. The file must hold `{type}` and `{params}`: the harness fills in the review type and that session's arguments, so one file serves every stage. Inside the checkout it must be under `prompts/`. The report names the file and a hash of its text, so results from different wordings can be told apart.

The config setting is described in [the live tests](../README.md#a-config).

| File | What it is |
|---|---|
| [`caller-model-example.md`](caller-model-example.md) | A starting point for any model, with no model's own call format in it. Copy it to `caller-<model>.md`. It loads and fills in for every stage. |
| [`caller-gemma-4-12b.md`](caller-gemma-4-12b.md) | What every shipped config uses; `google/gemma-4-12b` is its caller in all but `pipeline-mlx-all-02`. An exact copy of the example. |
| [`caller-qwen2.5-coder-7b.md`](caller-qwen2.5-coder-7b.md) | For `qwen2.5-coder-7b-instruct-mlx` as the caller. No shipped config uses it now. It ends with the exact line Qwen has to reply with. |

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

On the Mac, caller `qwen2.5-coder-7b-instruct-mlx` (4-bit MLX), with the configs `reasoning-mlx-qwen-7b` and `classifier-mlx-granite-3.3-8b`. A pass is a session whose `review` call ran. The samples are small. In a later run of `pipeline-mlx-all-01` on the change set (then with one reasoning reviewer and DeepSeek as the verifier), with the prompt as it is, 30 of 32 sessions passed; the other two wrote a `[TOOL_RESULT]` block of their own.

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
| [`judge-gemma-4-12b.md`](judge-gemma-4-12b.md) | Judge prompt for gemma-4-12b model. |
| [`judge-seed-coder-8b-reasoning.md`](judge-seed-coder-8b-reasoning.md) | Judge prompt for the seed-coder-8b-reasoning model. No shipped config names it now: on one live run that model left 3 of 6 findings unjudged (two timeouts, one unreadable reply). |
