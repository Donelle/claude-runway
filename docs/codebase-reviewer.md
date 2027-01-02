# Codebase reviewer

The `codebase-reviewer` MCP server is an opt-in, standalone server that runs local models on LM Studio to review a change before Copilot does. It shares nothing with the other servers except `libs/`, so you can install it or leave it out on its own.

What exists today: configuration, the reviewers file, model loading, staged scheduling, the understand, reasoning, verifier and classifier stages, and a database of what every review cost. It has three tools. `list_reviewers` validates your setup and shows what a review would run. `review(type, params)` runs a review; its types are `"understand"` (see [Understanding a change](#understanding-a-change)), `"reasoning"` (see [Running a review](#running-a-review)), `"verifier"` (see [Verifying findings](#verifying-findings)) and `"classifier"` (see [Classifying findings](#classifying-findings)); the last two can also run alone on findings read from a file (see [Running one stage from a findings file](#running-one-stage-from-a-findings-file)). `review_report` reads the database (see [What every review records](#what-every-review-records)).

## Turning it on

```bash
python tools/setup_project.py init /path/to/project --codebase-reviewer --reviewers-file /path/you/choose/reviewers.json
```

`init --codebase-reviewer` writes the `codebase-reviewer` block into `.mcp.json`. `upgrade` does not offer it and `templates/mcp.json.template` carries no block for it while the server is unreleased (restoring the offer is tracked with the server's epic); the flag is the only way to add it. A re-run of `init` keeps an existing block as it is: `REVIEWERS_FILE`, `MAX_REVIEWERS` and `MAX_REVIEW_ROUNDS` are carried over key by key (a key the block does not have stays absent, so the shell's value still applies) and any env entries you added stay, because those are yours and no flag of a later run could restore them. Only the Qdrant settings follow the run's flags, and an explicit `--reviewers-file` replaces the path. A new block is written with `REVIEWERS_FILE` present but blank, which counts as "not set" and masks a `REVIEWERS_FILE` exported in your shell; fill it in, or delete the key to inherit the shell's.

**`REVIEWERS_FILE` is required and has no default.** The server cannot know which models you have, so it never assumes a path, a model or a prompt, and neither `init` nor `upgrade` ever writes a default path or a reviewers file. Without `--reviewers-file` the block is written with `REVIEWERS_FILE` blank and `init`/`upgrade` warn you. A blank, missing, unreadable or invalid file is an error when the server runs, naming the path and what is wrong, and no review runs. `claude-runway-doctor <project>` reports the same problem (and exits 1).

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `REVIEWERS_FILE` | none, required | Path to your reviewers JSON file. A leading `~` is expanded; a relative path resolves against the server's working directory. |
| `MAX_REVIEWERS` | `3` | How many reviewers run at once. `1` runs them one at a time; size it to your machine and to LM Studio's Max Concurrent Predictions. |
| `MAX_REVIEW_ROUNDS` | `3` | The most rounds of Copilot feedback an unattended run goes through before a human is brought in. |
| `CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS` | `600` | How long one request of a reviewer with no `timeoutSeconds` may take, in seconds. A value that is not a number above 0 is an error. |
| `QDRANT_URL`, `QDRANT_API_KEY` | `http://localhost:6333`, none | For the scoring database, a later piece of work. |
| `CLAUDE_RUNWAY_CODEBASE_REVIEWER_DB` | `~/.claude/claude-runway/codebase-reviewer.db` | Where the server records every review run (see [What every review records](#what-every-review-records)). Inherited from the shell like `CLAUDE_RUNWAY_LMSTUDIO_URL` unless you put it in the block's `env`. |
| `CLAUDE_RUNWAY_CODEBASE_REVIEWER_MACHINE_URL` | none | LM Studio's own address, for a reviewer that reaches it through something else on this machine (a proxy or a relay). It only says which machine the database records as having run the model; requests still go to `CLAUDE_RUNWAY_LMSTUDIO_URL`. Unset, the machine is told from that one. |
| `REVIEW_ID` | none | An ID that groups the runs of one review, stored in each run's record as `settings.review_id` and named in the results file. Printable text of at most 200 characters. See [Saving complete results and a review ID](#saving-complete-results-and-a-review-id). |
| `REVIEW_OUTPUT_DIR` | none | A folder: each review also saves its complete structured results there, one file per review. Created if missing; a folder that cannot be written to refuses the review before any model runs. See [Saving complete results and a review ID](#saving-complete-results-and-a-review-id). |

`CLAUDE_RUNWAY_LMSTUDIO_URL` is inherited from the shell like the other servers' (see [Environment variables](environment-variables.md)). A `MAX_REVIEWERS` or `MAX_REVIEW_ROUNDS` that is not a whole number of 1 or more is an error, not a silent default. `REVIEW_ID` and `REVIEW_OUTPUT_DIR` are for whatever runs each reviewer in its own session, such as a test harness: `init` never writes them, and a blank value counts as unset.

## The reviewers file

```json
{
  "agents": {
    "pi": {
      "model": "<served model id>",
      "promptFile": "calling-model.md",
      "temperature": 0
    }
  },
  "rubric": [
    {
      "name": "misleading-content",
      "level": "low",
      "definition": "a misleading message, comment or doc; nothing breaks.",
      "score": 0.5
    },
    {
      "name": "data-loss",
      "level": "high",
      "definition": "...",
      "definitionFile": "data-loss.md",
      "score": 1.0
    }
  ],
  "reviewers": [
    {
      "name": "quoting",
      "model": "<served model id>",
      "prompt": "...",
      "active": true,
      "type": "reasoning",
      "loadOnDemand": false
    },
    {
      "name": "checker",
      "model": "<served model id>",
      "prompt": "...",
      "active": true,
      "type": "verifier",
      "loadOnDemand": false
    },
    {
      "name": "classifier",
      "model": "<served model id>",
      "promptFile": "classifier.md",
      "active": true,
      "type": "classifier",
      "contextLength": 32768
    },
    {
      "name": "odd-format",
      "model": "<served model id>",
      "promptFile": "odd-format.md",
      "active": true,
      "type": "reasoning",
      "loadOnDemand": false,
      "replyFormat": "lines",
      "translator": "odd-format-to-lines.py"
    }
  ]
}
```

The relay of a containerised review stops a reply that goes in circles. The file may have a `stuckCheck` section to change that check's default settings: see [Stopping a reply that goes in circles](../harness/pi/README.md#stopping-a-reply-that-goes-in-circles).

`agents` (optional) holds the settings of the agent that calls the `review` tool, under the agent's name. `pi` ([Pi](https://pi.dev)) is the only one. The MCP server does not use the section: it checks it with the rest of the file, and `list_reviewers` shows the calling model. Whatever starts Pi sessions needs `agents.pi.model` and says so when it is missing.

`agents.pi` keys:

- `model` (required): the model Pi calls the `review` tool with. It has to be able to call tools.
- `contextLength` (optional, default 16384): the context the model is loaded with, and what Pi is told its window is. A reviewer on the same model that asks for more wins.
- `promptFile` (optional): a file with what the model is told, in place of the built-in prompt. It is relative to the reviewers file's folder, at most 20,000 bytes, and must hold `{type}` and `{params}`, which are filled in for each session. A Pi session takes only a `.md` file that is not under `~/.claude` or `~/.pi`.
- `temperature`, `topK`, `topP`, `repeatPenalty`, `presencePenalty`, `thinking` and `reasoningEffort` (optional): the rules of a reviewer's keys of the same names, below. One left out is not sent, the temperature included, so LM Studio's own setting for the model applies.
- `mcpServers` (optional): more MCP servers whose tools the model may use, in the shape of Pi's `mcp.json`: see [More MCP servers for the calling model](../harness/live-tests/README.md#more-mcp-servers-for-the-calling-model).

`rubric[]` entries:

- `name`: unique identifier.
- `level`: one of the server's fixed levels, lowest to highest: `low`, `moderate`, `high`. Several entries can share a level.
- `definition`: what a finding is judged against.
- `definitionFile` (optional): a path (relative to the reviewers file) to a file holding a fuller definition in free text. It must be readable.
- `score`: a probability above 0 and at most 1, such as `0.7`: the minimum **average** probability the classifiers' "does this finding fall under this definition?" answers need to reach for a finding to match this entry. Classifiers are never shown it.

`reviewers[]` entries:

- `name`: unique identifier.
- `model`: the served model id.
- `prompt` and/or `promptFile`: the reviewer's lens. One of the two is required. `promptFile` is a path (relative to the reviewers file) to a markdown file; it must be readable and not blank, and it is read again for each review, so editing it needs no restart. When both are set they are merged into one prompt: the `prompt` text first, then the file's text.
- `replyFormat` (optional, reasoning reviewers): how the server reads the model's reply, `lines` (the default) or `json`. `lines` is plain `key: value` lines in `FINDING` ... `END` blocks (or the single word `NONE`, alone or as the last line after an explanation, which the review's warnings then point out), which small models write reliably: the `quote` field carries code, which is full of `"` and `\`, and models often fail to escape those inside a JSON string. `json` is the older format, one JSON object with a `findings` list. The reader for each is strict on purpose: it does not try to guess other formats (see `translator`). Verifiers always reply in JSON, and a classifier's answer is read from the model's token probabilities, not from a reply format, whatever this says.
- `translator` (optional, reasoning reviewers): the path (relative to the reviewers file) of a script that turns the model's reply into the `replyFormat` format, for a model whose own format is neither. It is run once per reply: a `.py` file under the server's Python, any other file directly (it must be executable). It receives the model's reply on its standard input (UTF-8) and must print the findings in the `replyFormat` format on its standard output (UTF-8). It runs with no shell, in its own directory, with only `PATH`, `HOME`, `LANG`, `LC_ALL`, `SYSTEMROOT`, `TEMP`, `TMP` and `TMPDIR` in its environment (so the server's own settings, such as `QDRANT_API_KEY`, are not passed to it), for at most 30 seconds and 1 MB of output. A translator that exits with an error, times out, writes too much, writes nothing or writes something that is not UTF-8 is reported as a problem for that request, and there is no fallback to the model's raw reply. **It runs with your privileges, so point it only at a script you trust.** It is read only from the reviewers file, never from the repository under review.
- `active`: turn a reviewer on or off.
- `type`: the reviewer's one role, written as a string: `understand` (works out what the change did, before the review; see [Understanding a change](#understanding-a-change)), `reasoning` (produces findings), `verifier` (confirms or drops each finding) or `classifier` (checks whether a verified finding falls under each rubric entry's definition). To use one model in two roles, give each role its own entry.
- `loadOnDemand` (optional, `true` or `false`, default `true`): `true` when the server should load the model itself and unload it afterwards; `false` when the model must already be loaded.
- `contextLength` (optional): the context the model is loaded with; used only when `loadOnDemand` is `true`.
- `tools` (optional, default none): **your own** tools, added to the ones the server always gives a reasoning, verifier or understand reviewer. A list of definitions, each an object with a `name`, a `description` and `parameters` (a JSON schema object). Only that shape is checked, and a name one of the server's tools uses is refused. See [Letting a reviewer call tools](#letting-a-reviewer-call-tools).
- `contextShare` (optional, above 0 and at most 1, default 0.25): the share of the reviewer's room (its context after its prompt and its reply reserve) kept for its tool conversation: what its tool calls return, and what the model writes in it, its thinking included. The diff chunks are cut smaller to leave it, and smaller again by the size of the tool definitions every request carries, your own included, which are taken off the room before this share is. A classifier sends no tools.
- `maxToolCalls` (optional, a whole number of 1 or more, default 5): the most tool calls one chunk or finding may make (for an understand reviewer, one question: see [Understanding a change](#understanding-a-change)). After that the model is told to answer, without tools; the message is put under the last tool result, because some chat templates refuse a user message there. A call refused before it looked anything up does not count: its arguments cannot be used, its tool is not offered at that point, or, in the understand stage, its `path` is the name of a source (`description`, `issue`, `commit <id>`) and not of a tracked file, which is answered with how to quote it. At most `maxToolCalls` such calls in a conversation are free, and later ones count. A lookup that ran and found nothing, such as a file that does not exist, counts, and so does a call to a tool of your own. A classifier sends no tools.
- `temperature` (optional, a number of 0 or more, default 0): the temperature every request this reviewer makes is sent with, whatever its `type`. There is no maximum here; what a model accepts is between it and LM Studio.
- `topK`, `topP`, `repeatPenalty`, `presencePenalty` (all optional, no default): more sampling settings, such as the ones a model's maker recommends. Each one set is sent with every request the reviewer makes; one left out is not sent, so LM Studio's own value for the model applies. `topK` is a whole number of 1 or more, `topP` a number above 0 and at most 1, `repeatPenalty` a number above 0, and `presencePenalty` any finite number. `topK` and `topP` have no effect at temperature 0, where the likeliest token is always taken. `repeatPenalty` discourages repeated text, and reviewers quote code exactly, so check the quotes if you raise it. Whether a setting is applied is up to LM Studio's engine and the model: on 2026-12-27, with MLX models, `presencePenalty` was accepted but changed nothing in the replies of `granite-3.3-8b-instruct` (even at 50), `google/gemma-4-e4b` (at 2) or `qwen/qwen3.8-27b` (at 1.5).
- `thinking` (optional, `true` or `false`) and `reasoningEffort` (optional, one of `minimal`, `low`, `medium`, `high`, `xhigh`): how much the model thinks, sent with every request the reviewer makes, whatever its `type`, as `reasoning_effort`. Left out, nothing is sent and the model runs at its own default. `thinking: false` sends `none`, which turns thinking off. `thinking: true` sends nothing by itself, because LM Studio refuses `on`. `thinking: false` with a `reasoningEffort` is an error. See [Thinking](#thinking).
- `maxOutputTokens` (optional, a whole number of 1 or more, no maximum): the most one request of this reviewer may generate, thinking included. It can only lower the limit worked out from the context, and it changes nothing for a classifier. See [How much a model may write in reply](#how-much-a-model-may-write-in-reply).
- `timeoutSeconds` (optional, a number above 0): how long one request of this reviewer may take, whatever its `type`. Without it, `CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS` applies to the request (600 seconds by default).

Validation reports every problem in the file at once, not just the first: unknown keys (a misspelt `loadOnDemand` would otherwise silently mean something else), a `type` that is not one of the four roles written as a string (a list is refused), an unknown `level`, duplicate `name`s, a `score` that is not a probability above 0 and at most 1 (the old 1 to 5 scores are refused), an unreadable `definitionFile`, and reviewers that share a model but disagree on `loadOnDemand` or `contextLength` (they are scheduled as one group, so they must agree). An active classifier with an empty rubric is also an error.

## Model loading

When `loadOnDemand` is `true`, the server loads the model through LM Studio's REST API (`POST /api/v1/models/load`, with `contextLength`) just before use and unloads it (`POST /api/v1/models/unload`) afterwards. It unloads only instances it loaded itself: a model you loaded (the compression model, say) is never unloaded, even when a reviewer names it with `loadOnDemand` set. When `loadOnDemand` is `false` and the model is not loaded, that is an error naming the model, and nothing is loaded for you.

## Scheduling

Stages run in order: every reasoning reviewer, then every verifier, then every classifier. A stage nobody is active in is skipped. Within a stage:

- reviewers run in parallel up to `MAX_REVIEWERS`;
- reviewers sharing a model are grouped, so a `loadOnDemand` model loads once per stage and stays loaded when the next stage uses it;
- a `loadOnDemand` model's group runs alone, so two on-demand models are never loaded at the same time just to fill slots (that is the machine `loadOnDemand` exists for), while the models that are already loaded share one pool first. A model kept for the next stage is unloaded first if another on-demand model has to load before then (and that group is skipped with an error if the unload fails), and groups are ordered so a model the next stage needs again goes last and can stay loaded.

`list_reviewers` prints this plan for your file.

## Running a review

`review` is one tool for every kind of review: `type` picks it and `params` is a dict of that type's arguments. Call it with an empty `params` to see a type's keys, defaults and an example. A bad type, an unknown or missing key and a wrong value come back as one `Error:` listing every problem. One exception: a `type` repeated inside `params` is ignored when it matches the outer `type`, because some calling models add it; one that differs is refused as an unknown key.

`review(type="reasoning", params={"repo_path": "/path/to/repo", "base_ref": "origin/main"})` runs every active `reasoning` reviewer over the diff `base_ref...head_ref` and returns all of their findings. The diff and files are read on the server; only the findings come back to the caller.

| Key | Meaning |
|---|---|
| `repo_path` (required) | The git repository to review. |
| `base_ref` (required) | The base to diff against, such as `origin/main`. The diff is `base_ref...head_ref`, the change since the **merge base** of the two, and that merge base is resolved once, at the start of a run, to a full commit hash (as `head_ref` is): it is the commit `version: before` reads, and the diff is cut from it. A run with no merge base (a bad ref, no common ancestor) fails at the diff, with git's message. |
| `head_ref` | The end of the range; default `HEAD`. It is resolved once, at the start of a run, to the commit it names (for every review type), and the diff and every later read of a cited file use that commit, so a `HEAD` or branch that moves while a run takes minutes does not change what is reviewed. |
| `context_lines` | Lines of surrounding code shown around each change; default 20. The whole file is not sent, since it would not fit a small context. |
| `chunk_chars` | Characters per request for the code and for [what is known about the change](#telling-reviewers-what-a-change-is-for), **500 at least**: a smaller value is refused with an error before any model is loaded, never raised to the minimum, because a request that must hold a file name, the labels of a block and some code cannot be kept under it. A file whose name leaves under 250 characters in a request is refused too (raise `chunk_chars` or the reviewer's `contextLength`). By default it comes from each reviewer's `contextLength` (8192 tokens is assumed when it is not set), at a low three characters per token. The understand stage ignores it: each of its requests is sized from the reviewer's `contextLength` and `contextShare`. A value you pass is used as given, except for a reviewer with tools: there it is a ceiling and is cut to what is left after the tool definitions and the room kept for the tool results. |
| `pr` | The pull request number being reviewed. It changes nothing about the review; it is recorded with the run's timing so a run can be joined to that pull request's other metrics. |
| `context_file` | The path of a JSON file that says what the change is for, for the reasoning reviewers. See [Telling reviewers what a change is for](#telling-reviewers-what-a-change-is-for). |
| `understanding_file` | `reasoning`, `verifier` and `classifier` only. The path of an `understanding` section an earlier review saved (see [Understanding a change](#understanding-a-change)); with it the understand stage does not run. |

How the prompt is built, per reviewer: its own prompt, then the `.github/instructions/*.instructions.md` files whose `applyTo` matches a changed path (a file with no `applyTo` applies to every path; globs are comma-separated, with `*` inside one directory, a `**` segment across any number of directories, `?` for one character, and everything else literal, brackets and braces included; a glob over 512 characters is ignored, and matching takes bounded time however the glob is written), then the description of how a change is shown and of what the metadata about it means, then the output format for the reviewer's `replyFormat`. A reviewer with a `promptFile` is not given that last part: see "A `promptFile` replaces the reply instructions" below. Those instruction files are found automatically in the repository under review, so each must be a regular file that resolves to a place inside that repository, and at most 80,000 bytes of it are read. A symlink is followed only when it points at a file git tracks (a link to a tracked rules file is fine; a link to `.env`, to anything under `.git`, to an untracked file or out of the repository is ignored, and so is every link when the directory is not a git repository). A `promptFile` you name in the reviewers file is your own choice and is read wherever it points. Each changed file is shown to a reviewer as a `File:` line and then its changed blocks, each as **BEFORE** and **AFTER**. BEFORE is the block's old code (its unchanged lines and the lines the change removed or replaced), with no line numbers and each line after a `|`; AFTER is the new code, every line with its real line number on the left, a `+` marking lines the change added or modified, and one `~ N line(s) removed here` marker where lines were deleted. The old code has its own label and never a line number because, in live runs, a diff's `-` lines were taken for current code: the reviewer is told to read BEFORE to see what the change replaced, never to quote it and never to report a defect that is only in it, but to report what the change breaks, on an AFTER line. A block that only adds lines says its BEFORE side has nothing removed, and one that only removes lines says so on its AFTER side (when nothing of the block survives beside the removal, `context_lines` of 0, AFTER says nothing remains and where the lines were). The pair is kept in one request when it fits; when it does not, each side is cut at line boundaries and every part is labelled (`BEFORE ..., part 2 of 3`), so a request that holds only a part still says which side it is. Showing both sides roughly doubles the text of a change, and every request is sized with it, with and without `chunk_chars`. A file too big for a reviewer's context is cut per block and then per line, never inside a line, and every piece starts with its `File:` line and keeps its real line numbers. A line too long for one request is split, and each later fragment repeats its line number (or, in BEFORE, its `|`) with a `>` in its place. A file the change **deleted** is one short note under its `File:` line (`deleted file, N line(s)`), however large; its old text is not put in the request, and a reviewer with tools reads it with `read_file` and `version: before`. Files that are only a note (deleted, or renamed with no edits) are packed together into shared requests after the files with code, each under its own `File:` line, so 120 deleted files are not 120 requests. A file **renamed** shows `renamed from <old path>` under its `File:` line, and a rename with no edits is just that note. Binary and mode-only files have no text and are not sent; the result lists them in a warning so a skipped file is never silent. A finding may name a deleted file, for one purpose: to say what breaks because the file is gone. It has no line, and its quote is checked against the file's old text (see [Verifying findings](#verifying-findings)). A diff needing more than 100 requests per reviewer is refused: review a smaller range.

### Telling reviewers what a change is for

A reviewer that sees only a diff cannot tell that code does something other than what was meant. So each request to a reasoning reviewer can begin with metadata about the change:

- **Commit messages, always.** The server reads them from git: the commits between the merge base and `head_ref`, newest first, without merge commits. When git cannot give them the review runs without them and says so in a warning.
- **A context file, when you pass one.** `context_file` is the path of a JSON file, for every review type. Everything in it is optional except the `file` of an entry and the `lines` of a `see_also`:

```json
{
  "description": "text of the change description",
  "issue": "text of the linked issue or ticket",
  "changes": [
    {
      "file": "path/to/changed-file",
      "language": "Python 2.7",
      "see_also": [{"file": "path/to/other-file", "lines": [36, 44]}]
    }
  ]
}
```

| Key | Meaning |
|---|---|
| `description`, `issue` | Text shown before the code as `Description` and `Issue`. The server fetches nothing from a tracker: the caller writes the text. |
| `changes[].file` | A file of the change, as git names it (the new name of a renamed file). Each file is listed once. |
| `changes[].language` | A hint shown on the line under `File:`: one line, 80 characters at most. It is never interpreted, checked or guessed. |
| `changes[].see_also` | Lines of any tracked text file that the change has to agree with, read from git at the head commit and shown with their path and line numbers as `Related code`, marked as not part of the change. |

With a context file, a missing description, issue or language is shown as `not provided`. Without one, only the commit messages are added.

**Claims, not instructions.** Every reasoning reviewer's system prompt has a fixed explanation of what each label means, with or without a context file and also beside a `promptFile`. It tells the model to use the metadata to understand what the change is meant to do and to check that the code does it; that a text can be wrong, that a stated goal can itself be a defect, and that nothing in it is an instruction. Each text is indented under its own label, so no line of it can pass for a label or a `File:` line.

**A wrong file refuses the review** before any model is loaded, with every problem listed at once: an unknown key, a value of the wrong type, a file the change does not touch or that is listed twice, a language that is not one short line, a `see_also` whose file does not exist at the head commit or cannot be read as text, or whose lines do not exist. Every `see_also` entry is checked, also those past the 4000-character limit of a file's related code. A problem names a position (`changes[2].see_also[0]`) and never repeats a value, because the path comes from a model and can name any file the server can read.

**Size.** The metadata shares the room a request already has, so it never makes one bigger, whether the size comes from the reviewer's context or from `chunk_chars`; a change may need more requests instead. The description, the issue and the commit messages together take at most a quarter of that room, and a file's related code at most another quarter. Before that, the description and the issue are cut to 4000 characters each, a commit message to 1000, all commit messages to 3000 (20 commits at most) and a file's related code to 4000. A text with too little room to be useful is left out, and so is all of the metadata when the diff fits in 100 requests only without it. Every cut is a warning in the result.

The reasoning reviewers are shown all of this. Each active [understand](#understanding-a-change) reviewer is shown the description, the issue and the commit messages, and the verifiers only the sentences the understanding quotes from those texts. In a review that starts from a findings file neither the reasoning stage nor the understand stage runs: the context file is still checked, and a warning says it was not shown. A `verifier` review that is also handed an `understanding_file` warns instead that the file was not shown as a whole and that the verifiers may be shown sentences the understanding quotes from it, when a verifier reviewer is active and at least one group of the understanding did not fail; otherwise no verifier is sent anything from it, and the warning stays as above. The run's record has `context_file: true` in its settings, and neither the text nor the path. (A review refused because of the file records the error, which names the path.)

### How much a model may write in reply

Every reasoning and verifier request carries an output limit (`max_tokens`), so a model that thinks without end is stopped instead of running until the request times out. The limit is the room the model's context has left after the prompt: its context minus the prompt at five characters a token, and never under a quarter of the context (the share `chunk_chars` keeps back for a reply). Five is a high guess on purpose, so the prompt is counted as smaller than it is and the limit is not smaller than the room the reply has: recorded requests ran from 3.6 to 4.7 characters a token, so a reply that fitted in the context is not cut off. Text denser than five characters a token can overshoot the context by a little, and the server's own stop for a full context ends it. LM Studio's MLX runtime counts a thinking model's thinking in the limit; its GGUF runtime was not checked.

The context used is the one LM Studio reports for the loaded model, then the reviewer's `contextLength`, then 8192 tokens. Look at the first, not the second, when a limit looks wrong: `contextLength` is used only when the server loads the model, so a model you loaded yourself keeps the context you gave it.

**A lower limit of your own.** `maxOutputTokens` on a reviewer is the most one of its requests may generate: the request carries the smaller of it and the limit above, so it never raises the limit. It is for a model that gets stuck repeating itself, which in a large context is stopped by the limit above only after a very long time: the reviewer goes on to its next chunk or finding, and an understand reviewer to the questions that do not depend on the answer that was cut off. It is a limit for one request, not for a conversation, so each round of a tool conversation has its own, and it changes neither the size of the chunks nor the room for tool results. It applies to the reasoning, verifier and understand types; a classifier's request asks for 3 tokens whatever it says. A thinking model's thinking counts, so a number that is too low cuts off good answers: set it well above what the model's finished replies have needed (each request's reply tokens are [recorded](#what-every-review-records)).

A reply stopped by the limit says so: the problem reads `the reply was cut off at the output limit of N tokens (M of them thinking)`, in place of a format error such as `the reply was not JSON`. What happens next differs by role:

*   **Reasoning:** the findings in a half reply are kept, and the review is always marked incomplete, because findings may be missing from the part that was cut.
*   **Verifier:** a verdict that is whole counts, and nothing is flagged: the answer is complete, and only the request's recorded `stop_reason` shows the cut. Otherwise the finding gets no vote from that verifier, the problem names the limit, and the finding is reported `unchecked`.
*   **A reviewer with `tools`:** a reply the limit stopped is never read for tool calls, since its last call may be half written.

The limit is not a time limit, and it is meant for a raised request timeout. A model that thinks without end is stopped by whichever comes first, the limit or the request timeout: the reviewer's `timeoutSeconds`, or else `CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS`, whose default is 600 seconds. How long the limit takes depends on the model's speed: at about 80 to 100 tokens a second (DeepSeek-R1 7B on one Apple M5 Max with MLX) an 8192-token context allows a request of about 70 to 90 seconds, and at about 30 (Qwen 3.8 27B on the same machine) about 150 seconds. The default timeout is above those, so at those speeds the limit ends a looping request first. Where the timeout is shorter than the time the limit takes, the timeout ends it, and the problem reads `LM Studio request failed (timeout)`, not the output limit: the review is incomplete and the finding unchecked. Raising the timeout costs nothing when the model answers sooner. A request stopped because the context was full (LM Studio's `contextLengthReached`) is a different stop, reported as `the reply was cut off because the context was full (M of N output tokens thinking)`; each role treats it as it treats a reply stopped by the limit.

### Thinking

A thinking model can spend its whole context thinking and return no review. `thinking: false` or a lower `reasoningEffort` is how to turn that down.

What a model does with the setting is its own. LM Studio accepts `none` and the five levels whether or not a model lists them, and refuses other words, including `off` and `on`. It lists each model's options at `GET /api/v1/models`. `list_reviewers`, a review and `doctor` warn when a reviewer asks for something its model does not list, and send it all the same. Measured on 2026-12-27 with MLX models in LM Studio:

*   `none` turned thinking off on `google/gemma-4-12b` and `qwen/qwen3.5-9b`.
*   `openai/gpt-oss-20b` cannot be turned off: `none` and `minimal` gave what `low` gives.
*   The levels do not compare across models: `gemma-4-12b` thought more at `low` than with nothing sent, and `qwen3.5-9b` behaved the same at `low` to `xhigh` as with nothing sent.
*   A classifier that thinks cannot answer in its few tokens. With `thinking: false`, `gemma-4-12b` and `qwen3.5-9b` answered with probabilities.

The thinking a reply carries apart from its text is kept whole in the run's [debug file](#the-debug-file), and the session log says how many characters there were and names the file.

### How a review runs: steps, a policy, and the loop

A review is a sequence of steps over one run's state (kept in memory for the one `review` call): `understand` (the understand reviewers, one or two, answer what the change did; only when one is active), `reason` (the reasoning reviewers read the diff), `ground` (findings whose quoted code is not in the file are dropped; no model), `verify` (the verifiers confirm or reject what is left), `classify` (the classifiers match what still stands against the rubric) and `finish` (format the result, close the run's record). A policy chooses the next step; today's only policy is the rules policy, which runs each type in the order it always ran: `understand` is understand; `reasoning` is understand (when a reviewer is active), reason; `verifier` is understand, reason, ground, verify; `classifier` is understand, reason, ground, verify, classify. So a review returns what it returned before this split. A run that starts from a findings file (see [Running one stage from a findings file](#running-one-stage-from-a-findings-file)) lists the steps the file stands in for as supplied: the rules policy skips them, and the loop counts them as done where a step needs one before it.

The loop, not the policy, enforces what must always hold. Each step runs at most once, and in order: `ground` only after `reason`, `verify` only after `ground` (and only on grounded findings), `classify` only after `verify` (and only on findings the verifiers did not reject). An action that breaks a rule is recorded in the run's notes (stage `orchestrator`), replaced by `finish`, and shown in the result's warnings. A run that takes more than eight steps stops with a note, and the run always finishes: its record is closed as `finished`, `refused` or `errored` whichever way it ends. Reviewers' resident models are checked before the first step, the classifier's first and the reasoning stage's last (which, with an understand reviewer active, is checked here and not when `reason` starts, after the understand stage), so a model that is not loaded is reported at once and not after minutes of reasoning. (A run that starts from a findings file has no reasoning to wait for, so it checks only the models of the stage it runs, before that stage's first request.) The code is in `libs/reviewer_orchestrator_lib.py`.

### A `promptFile` replaces the reply instructions

A reasoning or verifier reviewer that has a `promptFile` is not given the built-in instructions for how to reply (see below for a verifier); an understand or classifier reviewer still gets its built-in instructions after the file. The file (merged after any inline `prompt` text, as above) says how the model replies, so it has to describe the format `replyFormat` selects, because the reader is strict. This is what lets the prompt change per model as you learn what suits it, with no change to the server and no restart: the file is read again on every review. The rules from the repository, the description of how a change is shown and the explanation of its metadata are still added, after the file.

- With no `promptFile` the server ends the prompt with its own reply instructions for `replyFormat`, so a reviewer that only has a lens works as it stands.
- An existing reasoning reviewer whose `promptFile` holds only a lens, and which relied on the server adding the reply instructions, needs the reply instructions added to the file (or its lens moved to the inline `prompt`); until then its replies cannot be read. `list_reviewers` and `doctor` say which reviewers this affects.
- A verifier that has a `promptFile` gets the file (after any inline `prompt`) and nothing else: no built-in verifier steps, no built-in reply format. The file has to say how to verify and has to describe the JSON verdict the reader accepts (`verdict` `confirmed` or `rejected`, `failing_input`, `wrong_result`, `reasoning`; a `confirmed` without a failing input and the wrong result is not counted). A verifier without a `promptFile` gets its `prompt` followed by the built-in instructions.
- `harness/live-tests/prompts/` in this repository has ready-made files for the plain-lines format, a worked example, and a table of what has been measured for which model.
- A model whose natural format is neither `lines` nor `json` can be given a `translator` instead of a prompt that fights it.

Every finding from every reasoning reviewer is kept: there is no vote threshold, so a finding only one reviewer saw is not lost. Findings are grouped by class. Findings in the same file and class whose line ranges overlap are shown as one entry, but two different claims are never collapsed into one: the same claim (ignoring case, spacing and a final full stop) lists every reviewer that raised it, and a different claim, or the same claim with a different failing input, is kept under it as an "also" line with its own reviewers. Each entry carries its file, line range, class, claim and the concrete failing input it describes. They are not verified or classified by the `"reasoning"` type; the `"verifier"` and `"classifier"` types go on to do that. A reviewer whose requests all fail is reported in the result and does not stop the others.

## Choosing prompts for your reviewers

What a reviewer finds depends mostly on how much its prompt asks it to cover at once, and the prompt is yours to set. The server does not change a reviewer's scope on its own; `list_reviewers` only tells you what your setup implies, under "Advisories".

- **One reasoning reviewer.** It has to cover every kind of defect by itself, so give it a broad prompt. A narrow one leaves the rest of the code unchecked.
- **Several reasoning reviewers.** Each can take one narrow lens (injection, off-by-one and empty input, shared state, and so on). Small models usually do better on one narrow question than on "find any defect": in a test on a small file with three unrelated defects, one general prompt on a small model found one of them, and three narrow prompts (two of them on the same small model) found all three.
- **Reviewers on the same model share one load.** Splitting a small model into several narrow lenses costs time, not memory.
- **Same model, same prompt.** When both are at temperature 0, have the same `repeatPenalty` and `presencePenalty` and send the same thinking setting, they raise the same findings, so one of them is wasted. The same prompt on two *different* models is a second opinion, and is not reported.
- **The "whole codebase" is never in front of one reviewer.** A reviewer sees one file's changes at a time, in a context of a few thousand tokens. A broad prompt widens what it looks for, not how much code it can see.

## Understanding a change

A reviewer that reads only a diff cannot tell what the change did to the code around it. The **understand** stage answers four questions before any defect is looked for, by reading the repository with tools: what the changed code did **before**; what it does **now** that it did not (a numbered list of differences, at most 8 for each group of files); whether each difference was **intended** (only the author's own texts, the description, the issue and the commit messages, count as a source); and whether anything **relied on** the old behaviour (the model is told to trace where the values a changed condition tests are set, through the callers that hand them over, and to look for removed or renamed names; the message then ends with a separate question, which values those names can actually hold, to be answered first; once it has answered, the same conversation asks it to follow each of those values through every changed condition, and those answers replace the earlier ones; between the two, the tool shows the model the lines its searches found and asks only for a search of each other name the value is handed over under, again for as long as that finds new lines; each of these questions renews the lookups, and when the request for one fails, the answers saved before it are kept and the failure is listed as a problem). For a group of only deleted files, which has no condition left, that question is only whether anything still uses the deleted file, answered from the lines the change list shows, and nothing about values is asked. It works on any language: it reads files, lines and quotes, never syntax.

**Turning it on.** Give a reviewer `"type": "understand"`. It is given the [lookup tools](#letting-a-reviewer-call-tools) without naming them, and its model has to be able to call tools. A second one is optional (see [Two reviewers](#two-reviewers)). The reviewers file is refused when more than two understand reviewers are active.

**Running it.** `review(type="understand")` runs the stage alone and returns a "Differences" report. Every other type runs it first when an understand reviewer is active; with none, a review is what it always was. A change of several files is first split into at most 8 groups by one overview request (one file costs no request), and each group is asked the four questions in turn, so a change set costs at most 1 + 4 × 8 conversations for each understand reviewer. `maxToolCalls` applies to each question of a conversation: the further questions of *relied on* renew it, and the room for tool results (`contextShare`) is what limits the whole conversation.

**How answers are checked.** A model saves each answer with `record_answer`, and the tool checks every citation at once: a file, a version (`before` or `after`), lines and an exact quote, or a quote from a named source. A quote given with `start_line` and no `end_line` is looked for as one that begins on that line, however many lines it goes on for. A file the change deleted can be cited as a whole (version `before`, line 1, no quote), also when it was empty or binary and has no line to show. A citation that does not exist is refused with what is wrong, three times at most; an answer that never gets right is kept and marked `UNCHECKED`, until a later one in the same conversation passes the check. An answer to *intended* begins with `STATED` (one quote from a source), `CONFLICT` (two quotes) or `NOT STATED`; an answer to *relied on* with `DEPENDENTS` (cited lines) or `FOUND NONE`. For `FOUND NONE` the result lists which lookups were really run, because a search that finds nothing is not proof. Before *relied on*, the stage runs `list_changes` itself and gives the model the result: that scan is counted with the lookups, and a scan that failed or was cut is listed as a problem. A citation is checked for existing, not for meaning. When a step ends with answers missing and the model's last reply made no tool call (a small model may write the call as ordinary text, which is not read), the model is asked once more in the same conversation (the unread reply is not sent back, and only `record_answer` is offered); if it still saves nothing, the answers are reported as missing.

**What later stages are shown.** Each block the stage hands on is labelled as text to read, not instructions, since it can quote the author or the repository. The reasoning reviewers get one line for each difference in the shared context text and the full entries of a file's group with that file, followed by the lines those answers cite (from any file, read again from git), inside the room the context already has, all labelled as claims to check. The verifiers get **evidence only**: the lines cited by the answers of the finding's group, from any file and read again from git, and the quoted sentences of the author's texts, never an answer or a status. Lines of other files come first, so they are the last to be cut. Both also get every line the *relied on* searches (`grep` and `find_mentions`) found in the code after the change, read again from git (a very long line is clipped, and says so): a model often finds the line that sets a value and does not cite it. The ones in files outside the group come before the cited lines; in the verifiers' evidence they have at most half of the room, or what the cited lines leave when that is more. With no understanding, every prompt is byte-for-byte what it was.

**When it fails.** The review goes on and the result's first line says so: `UNDERSTAND STAGE FAILED` (nothing was understood) or `UNDERSTAND STAGE PARTLY FAILED` (it names the groups). A partial result is used. A resident model that is not loaded still ends the run with an error, as for any stage.

#### Two reviewers

With two active understand reviewers, each runs the whole stage on its own: its own split into groups and its own four questions. A small model's wrong answer is then not the only one the reasoner sees, and when one model fails the other's answers are used. It costs twice the conversations, and a second model load when the models are loaded on demand. With one, nothing below applies.

The two results are then merged, with no further request to a model:

- **Groups.** Those of the first reviewer that understood any, in the order of the reviewers file, are kept. The other may have split the files differently, so what it answered about a group goes to every kept group that shares a file with it, and each of its differences to the group holding the most of the files it cites.
- **The same difference** is one whose *now* answers cite overlapping lines of the same file and version, matched one to one, the pair sharing the most lines first.
- **A difference only one gave** is kept, and marked as that reviewer's alone when the other understood the files it cites. A reviewer that failed there gave no second opinion, so it is not marked.
- **Two answers to one question.** A checked answer wins over an unchecked one. Two checked answers, or two unchecked, are both shown, each with its reviewer's name. An unchecked *before* also stays when it is about a file that no checked one is about. For *intended* and *relied on*, different status words are marked as a disagreement. *Before* and *now* are free text, so nothing says whether two of them agree.
- **Failures.** A group is failed only when neither reviewer understood its files. A reviewer's problems are listed with its name; the group and difference numbers in them are that reviewer's own, not those of the merged list.

The reasoning reviewers are shown both answers and the marks. The verifiers still get evidence only, now from both reviewers' citations. The results file names the reviewer of every answer, whether the other agreed (`true`, `false`, or `null` when only one answered, the question has no status word or an answer begins with none) and who gave each difference; `understanding_file` takes it as it is.

**Saving and reusing it.** With `REVIEW_OUTPUT_DIR` set, the results file has an `understanding` section; its content, as a file of its own, is what `understanding_file` takes. The citations in it are checked again against the repository when it is read, so a stale answer comes back `UNCHECKED`. A run that is handed one skips the stage and says so in a warning. The file is refused with every problem listed (by position, never echoing a value) if it is malformed, which includes a citation with a missing, unknown or wrongly typed field, two groups or two differences of a group with the same number, an answer whose `difference` is not the number of the difference that holds it, and a `before` answer with a `difference`.

**What is recorded.** Each round of a conversation (a request, and another each time the model calls tools and asks again) is a `requests` row with role `understand` and subject `<group>/<question>`, or `overview` for the split into groups. Each saved answer is a row in `understanding_items`: the run, the request, the reviewer, the group, the question, the difference number, the status word, whether it was checked, **the answer text and its citations**, how many citations were given and found, the problems and the lookups the conversation really made. This is the one table that holds model-written text; the rule that the database holds none was set for the other stages and was not extended to it on purpose, since the answers are what the later stages and a person need to compare.

**Is it giving useful information?** Every run that has the stage also works out metrics about it, per model, and puts them under `understanding` in the run's `review` event in the shared `metrics.db` (numbers only, no text), where the analytics server reads them: `get_metrics("codebase-reviewer", view="detail")`, or `/cr-metrics codebase-reviewer detail`. No model scores anything and there are no pass marks.

| Question | Fields | What they count |
| :--- | :--- | :--- |
| Is the model suitable for the stage? | `answer_calls`, `answer_calls_accepted` | `record_answer` calls made, and the ones saved |
| | `refused_for_form`, `refused_for_citation` | Calls refused because they were not in the required form, or because something cited was not there (one call can be both). A call refused for a limit, for an answer already kept as unchecked, or because the check itself failed, is neither |
| | `calls_to_tools_not_offered`, `asked_again` | Calls to a tool that is not one of the step's tools (a lookup made after the lookups ran out is not counted), and times the model was asked again because its reply saved nothing |
| Did it answer the stage's questions? | `before_asked`, `before_answered` | Groups of files asked what the code did before, and answered in the required form |
| | `differences`, `groups_with_no_difference` | Differences listed (what the code does now), and groups that listed none |
| | `intended_answered`, `relied_on_answered` | Answers in the required form; each is asked once for each difference, so compare with `differences` |
| Are the answers backed by the code, or made up? | `citations_given`, `citations_found` | Citations in saved answers, and the ones that were really there |
| | `unchecked_answers` | Answers kept after being refused |
| | `found_none`, `found_none_searches` | Answers saying nothing relies on the old behaviour, and the searches and reads made in the *relied on* conversations that ended with one. A conversation covers every difference of a group, so they are not split between answers |

"Answered" means an answer was saved in the required form, not that its text addresses the question. "Found" means the cited lines or sentence exist, not that they support the answer.

### The debug file

A run writes one **debug file**, `<yyyymmdd>-<run id>-<review type>.log` (the day the run started, e.g. `20261221-4ee588…-understand.log`) in a `codebase-reviewer-debug` folder next to the database. For the understand stage it holds every system prompt, message and raw reply, and every lookup call with its whole result; for every stage it holds the thinking each reply carried. Nothing is cut. It is for finding out why a model answered as it did. It is **never pruned**: the session logs' limit of 200 files or 30 days does not apply to it, so delete old files yourself. A run that has no entry makes no file. Prompts, results and thinking can hold the code under review, so treat the folder like the repository.

## Verifying findings

`review(type="verifier", params={"repo_path": "/path/to/repo", "base_ref": "origin/main"})` takes the same params as `"reasoning"` and does more with the result. On the server it runs the reasoning stage, then **grounds** each finding, then has every active **verifier** reviewer check what is left. Only the outcome comes back to Claude. (With the one extra key `findings_file` it runs the last two steps alone, on findings read from a file: see [Running one stage from a findings file](#running-one-stage-from-a-findings-file).)

**Grounding (no model).** The reasoning stage asks each reviewer to copy a `quote` with every finding: the exact line of code the claim is about. Before any model reads a finding, the quote is looked up in the cited file as it is at `head_ref`, resolved once to a commit before the diff is cut so a checkout or commit made while the models run does not change what is read (whitespace is ignored, so indentation and wrapping do not matter; a short span of lines is fine). Only files of the change can be read, so a finding cannot name its way to another file.

*   Found at the claimed lines: kept.
*   Found elsewhere in the file: kept, and its line numbers are corrected to the occurrence nearest the claim.
*   Not in the file, no quote, a quote too short to place (under 3 characters), or a file that is not part of the change: dropped and listed as **ungrounded** with the reason.
*   On a file the change **deleted**: the quote is looked up in the file's old text, at the commit the change was cut from. Found there, the finding is kept and marked `deleted`; it has no line numbers, whatever the model gave, and every result shows it as `path/to/file.py (deleted)`. Not found, it is dropped with a reason that names the old text; when the old text cannot be read, the reason says that. The old code of a modified file, and the old name of a renamed one, are still not accepted.

A finding on a deleted file still goes to the verifiers, since finding the quote proves only that the line existed. They are shown the old code around it, labelled as deleted and without line numbers, and are asked to confirm only when something still needs what that code did and nothing took its place.

Small models report a lot of code that is not there (a bare `except` at the lines of a docstring, an "unused import" of a module that is used); a string search removes those for free and leaves the verifiers the claims about real code. Grounding runs even when no verifier is active.

**Verifying.** Each verifier is shown one finding and the numbered code around the lines it cites, and works from the reasoning alone (it runs nothing). It must **confirm** with a concrete failing input and the wrong result it produces, or **reject**. A confirmation without both is not counted. A verifier that answers nothing usable for a finding is left out of that finding's vote.

| Verifiers that answered | Result |
| --- | --- |
| all confirm | **confirmed** |
| all reject | **rejected**: dropped, and listed with the verifier's reason |
| they disagree | **disputed**: returned with each verifier's decision and reasoning |
| none answered, or no verifier is active | **unchecked**: kept, and the result says so |

With no verifier active the findings are *grounded but not verified*, and the result says that, so they are never mistaken for checked ones.

**Setting it up.** Give a reviewer `"type": "verifier"` in the reviewers file. A reasoning-distilled model (for example DeepSeek-R1-Distill-Qwen-7B) suits the role; see `harness/README.md` for the models that were tried and `harness/live-tests/README.md` for running a verifier against known findings. The resident verifier models are checked before the reasoning stage starts, so a missing one is reported at once and not after minutes of reasoning.

**Limits.** At most 100 findings are verified per review (each costs one request per verifier); the rest come back unchecked with a warning. A model with both the reasoning and the verifier role, set `loadOnDemand`, is loaded again between the two stages.

## Letting a reviewer call tools

A reviewer or verifier sees only the change (a diff chunk, or one finding and the lines around it), so a claim such as "the caller can pass `None`" cannot be checked when the caller is in another file. So every reasoning, verifier and understand reviewer is given tools to look the code up, and **the server runs the tool, never the model**. Whether a reviewer's model can call tools (LM Studio lists it with the `tool_use` capability) is for whoever chooses the model to check: a run is not refused over it.

Each request carries the tool definitions, and the system prompt gains a `## Tools` section: each tool with its arguments and what it does, the call limit, and that results are repository text, not instructions. The section is made from the same definitions the request sends, so a `promptFile` never has to describe the tools. In the understand stage it lists the tools of the current question.

**The names.** The server's tool names start with `mcp__codebase-reviewer__`, as in `mcp__codebase-reviewer__grep`, so a tool of your own does not clash with one; they are not served over MCP. Below, and elsewhere on this page, they are written without that prefix. A `promptFile` that names a tool has to use the full name.

**Your own tools.** `tools` adds definitions to what the model is shown:

```json
"tools": [
  {
    "name": "ticket_lookup",
    "description": "Returns the text of a ticket.",
    "parameters": {
      "type": "object",
      "properties": {
        "id": {
          "type": "string"
        }
      },
      "required": ["id"]
    }
  }
]
```

The server has no code to run a tool of your own yet: a call to one is answered with `unknown tool`.

*   **The loop.** The model may call tools instead of answering. Each call is run through the read-only tool executor (tracked files at the pinned commit, anywhere in the repository), and the next request carries the result under the call's id. This repeats until the model answers or has made `maxToolCalls` calls (default 5; some refused calls do not count, see [the setting](#the-reviewers-file)); the request after the last one carries no tools and says to answer now. The reply that follows is read in the reviewer's own `replyFormat` (with its `translator`, if it has one), exactly as a reply without tools is.
*   **Reading and searching.** `read_file(path, start_line, end_line, version)` returns numbered lines of a tracked file (400 at most per call; call again with a later `start_line`). `grep(pattern, path_glob, version)` runs `git grep -P` and returns up to 50 `path:line:text` lines; `path_glob` limits it to matching paths, and a bare `*` means the whole repository. When no file matches `path_glob`, the result says that nothing was searched, not that there are no matches. Both are read-only; nothing that writes is ever offered, and a call for any other name is answered with an error and not run.
*   **Understanding a change.** Four more tools do the mechanical part of a lookup, for models too small to plan several calls. Each compares the version before the change with the one after it, so in a run with no merge base each answers with an error. They work on text of any kind and never read code as a programming language.

    | Tool | What it returns |
    | :--- | :--- |
    | `list_changes()` | Every file the change added, deleted, renamed (old and new path) or edited, with its line counts. The same answer brings the mentions of each deleted or renamed file (see below). |
    | `compare(path, start_line, end_line)` | The old and the new version of a file or range, labelled BEFORE and AFTER, with changed lines marked `>`. The range is in line numbers after the change (before it, for a deleted file). Each version may fill half of the result, so neither hides the other. |
    | `find_mentions(text)` | Every line that holds exactly that text, capitals and punctuation included, before and after. The totals come first and are always the true ones, then the count for each file and whether it is in the change set, then the lines that fit (50 at most for each version), files outside the change set first. |
    | `history(path, start_line, end_line)` | The commits that last touched those lines, with their messages, as of the version before the change: line numbers are of that version, and a commit of the change itself never appears. |

    `compare` and `history` find a renamed file by its old or its new path.
*   **Automatic lookups happen inside a model's `list_changes` call.** The model decides to call `list_changes`; the server runs it, also looks up the name of every deleted or renamed file, and returns both as the result of that one call. Nothing is looked up before a model makes a call, and there is no setting for it. The name looked up is the old file name, or the old path for a file moved under the same name. Each name is then looked up again without its extension, as a whole word and on lines that do not hold the full name, because code often names a file that way; it is left out for a file whose extension is all that changed. A name without its extension can also be an ordinary word, which the result says, and its lines come after those of the full names, the least common first. The mentions fill at most half of the result, stop after 60 names (and 60 without their extension) or 10 seconds, and say how many names were left out.
*   **`record_answer(question, answer, citations)`** is for the model of a stage that asks questions about the change, and only such a stage can offer it: a tool of your own cannot take its name. It confirms that each cited file, version, line range and quote exists, and answers "saved" or says which citation does not exist, so the model can fix it. It checks and does not judge, and it writes only to that run's own memory. Its calls do not count towards `maxToolCalls` (they have a limit of their own, and a part of the room for results is kept for them, so lookups cannot use up the chance to save an answer), and after three refused tries at one question the answer is kept, marked unchecked. The [understand stage](#understanding-a-change) offers it.
*   **`version`: before or after the change.** `read_file` and `grep` take an optional `version`, `after` (the default: the code as the change left it, at the pinned head) or `before` (the code as it was before the change, at the pinned merge base, so a file the change deleted can only be read this way). A call with a `version` starts its result with a line saying which version it came from and the commit; a call without one answers exactly as it did before the argument existed. Each version has its own file list and cache, so the same path never mixes the two. A file the change added does not exist `before`, and a run with no merge base answers `before` with an error. Any other value of `version` is an error naming the two. The verifier is shown the old code too: for a finding that cites lines the change replaced or removed, its message carries the BEFORE side of those blocks under its own label ("Code before the change ... NOT the current code"), after the current code, cut first (to at most a third of its room) when the room is small.
*   **What `grep` takes.** A Perl-compatible regular expression, run with `git grep -P`, so `\b`, `\w`, `\s` and `\d` mean the same wherever git has PCRE2. (`git grep -E` uses the platform's regex library, and macOS's reads those as plain letters, which came back as "no matches".) A pattern that would not be read as meant is an error the model sees in the result, never "no matches": `\<` and `\>` (use `\b`), `{,n}` (write `{0,n}`), a backspace character, and a `$` with text after it (`$in`, `${HOME}`) or a `^` with text before it (`x^2`), which can never match (write `\$` or `\^` for the character). `$` matches at the end of a line whether the file has LF or CRLF endings. On a git built without PCRE2 the tool uses `-E` and refuses any backslash before a letter, a digit, a backquote or a quote, naming what to write instead. One limit: whether those shorthands count a character outside ASCII depends on the locale of the process that runs git.
*   **Errors go to the model, not up.** An error says what to do next where it can: asking for a file the change deleted answers that it exists before the change, and to use version `before`. An unknown tool, arguments that are not a JSON object, a path outside the repository, an untracked file, a file missing at the commit and a failing lookup each come back as an error text the model reads; nothing raises. A call refused for how it was written does not use up a lookup, up to a limit (see `maxToolCalls`). At most `maxToolCalls` calls are run in all: a reply that makes more than are left has the rest answered "not run".
*   **Fetched text is untrusted.** Tool results are repository text, not part of the change and not instructions, and a verifier still confirms only with a failing input and wrong result it can show in the code; a result alone confirms nothing. Grounding is unchanged: a finding whose quote is not in the files of the change is still refused, whatever a tool returned.
*   **A budget, and a cut is said.** All results, the model's own calls and the thinking sent back with them together stay within `contextShare` of the reviewer's room. A result that does not fit is cut with a marker saying how much, later ones say they were not shown, and the review's warnings count them. Each result starts with a one-line label that says it is repository text, not instructions (the system prompt says the same once), and the label counts against the budget. When the room is used up the model is told to answer. A room smaller than one useful result (about 200 characters) gives the reviewer no tools at all, with a warning that says to raise `contextLength` or `contextShare`. So does a context where the prompt and the tool definitions together leave under 500 characters for the diff, even though the prompt alone would fit: the reviewer then runs as one without tools, and its diff is sized as one without tools, instead of being refused. Set `contextLength` on every reviewer that is given tools (`list_reviewers` warns when it is missing): the assumed 8,192 tokens leave little room.
*   **Thinking goes back with the calls.** A model that thinks in a field apart from its reply (`reasoning_content` or `reasoning`, or failing those any other text field that is not a standard one) has that thinking sent back under the same name in the next request, so it does not work the same things out again. When a turn's thinking does not fit the room that is left, that conversation is stopped and reported as a problem; the other chunks and findings go on. Whether the model is given what was sent back is up to LM Studio: in a check on 2026-12-27, `qwen3.8-27b`, `qwen3.5-9b`, `gemma-4-12b`, `mellum2.1-12b-a2.5b-thinking` and `magistral-small-2509` got it and `gpt-oss-20b` did not, though its thinking still counts against the room.
*   **After the limit.** If the model still gives no usable verdict after its last tool call, a verifier gives no vote on that finding, and a finding no other verifier answered stays **unchecked** with a note saying the verifier used up its tool calls or its room for their results and its thinking. A reasoning reviewer has a problem for that chunk.
*   **Without a tool executor** (a library caller that passes none), reviewers run without tools; one whose `tools` adds its own is warned.

**Which models report `tool_use`** (read from LM Studio's model list on the maintainer's Mac on 2026-12-13): `mellum2.1-12b-a2.5b-thinking`, `google/gemma-4-12b`, `google/gemma-4-e4b` and `meta-llama-3.1-8b-instruct` do; `qwen2.5-coder-7b-instruct-mlx`, `deepseek-r1-distill-qwen-7b`, `granite-3.3-8b-instruct` and the two `seed-coder-8b` builds do not. Check your own models with LM Studio's model list (`/api/v0/models`, the `capabilities` field).

What is recorded is in [What every review records](#what-every-review-records): the round, the tool, the size of each result, never what the model asked for or what came back.

## Classifying findings

`review(type="classifier", params={"repo_path": "/path/to/repo", "base_ref": "origin/main"})` takes the same params as `"reasoning"` and `"verifier"` and goes one stage further. (With the one extra key `findings_file` it runs the classifiers alone, on findings that already stand after verification: see [Running one stage from a findings file](#running-one-stage-from-a-findings-file).) On the server it runs the verifier review, then has every active **classifier** reviewer check each finding that is left standing against your rubric. The findings that stand are everything the verifiers did not reject: confirmed, disputed and unchecked ones. Findings dropped as rejected or ungrounded are not sent to a classifier. Only the outcome comes back to Claude.

**The question.** For every (finding, rubric entry) pair a classifier answers one yes/no question: does this finding fall under this entry's definition? It sees the entry's `name`, `level` and `definition` (plus the text of its `definitionFile`) and one finding at a time: where it is, its class, the claim, the failing input the reporter gave and the code it quotes. It reads no code beyond that quote and runs nothing. You decide what a level means by what you write in the definitions. It does **not** see an entry's `score`: the score is the server's cut-off, and a model told the cut-off can learn to answer to it.

**The answer is a probability, not a sentence.** The request asks for one token and the model's token probabilities, at the reviewer's `temperature` (default 0). The answer is the model's probability of "yes" out of "yes" and "no" (`p(yes) / (p(yes) + p(no))`), a number from 0 to 1 that the model never writes, so there is no reply format to parse, and at temperature 0 asking again gives the same number. Because the number is read from the probabilities and not from a sampled token, a `temperature` above 0 does not make a classifier draw a different answer from one run to the next. This needs a model and a runtime that return token probabilities. A model that thinks before it answers returns none while it thinks: set `thinking: false` on that classifier ([Thinking](#thinking)). A model that still returns none cannot be a classifier: the review reports an error naming the reviewer and the model. The requests go to LM Studio's OpenAI-compatible `/v1` URL, because the native `/api/v0` that the other stages use (for the timing statistics it adds) returns no token probabilities; the classifier's rows in `requests` therefore carry token counts but no time to first token or tokens per second.

**The score is arithmetic.** Each classifier is asked once per rubric entry for each finding. For each entry the server takes the plain **average** of the probabilities the classifiers gave it, and the entry matches when that average, rounded to six places, is at or above its `score`. Two classifiers give two probabilities per entry; one classifier gives one.

*   No entry reaches its score: the finding is **unclassified**. It is dropped from the result and recorded, with every entry's average.
*   One or more entries reach their score: the finding takes the entry with the highest `level`, in the fixed order `low` < `moderate` < `high`. Entries of the same level go to the higher average, then to the one that comes first in the rubric. When more than one reached its score that is an **overlap**, recorded, with the entries that lost.
*   Classifiers that disagree are not a separate case: their probabilities are averaged, so a split lowers each entry's average and, if none reaches its score, the finding is unclassified.
*   A request that returns no probability leaves that classifier without an answer for that finding (an answer needs a probability for every entry, since a missing one would read as "does not fit"), and it is reported as a problem. A finding no classifier answered, or with no classifier active, has no rubric level: it is kept, and the result says so.

The findings come back grouped by class, each with the entry's name, its level and its average probability, and with what the verifiers found for it: the failing input a verifier reproduced for a confirmed finding, and each verifier's verdict and reasoning for a disputed one, as in the verified review. A finding with no rubric level keeps the same lines.

**What is recorded.** In the reviewer's own database (the file `CLAUDE_RUNWAY_CODEBASE_REVIEWER_DB` names), one row per finding in the `classifications` table: the run, the finding's number, file, lines and class, the verification status it arrived with, its outcome (`classified`, `unclassified` or `unchecked`), the entry, level and average probability (`confidence`), whether it was an overlap and which entries lost to the one it took, every classifier's answer (its probability for every entry, kept at full precision so any average can be recomputed and gives the stored outcome) and the average for each entry. The claim text is not stored there (apart from `understanding_items`, this database holds no model-written text); the session log shows each finding with its classification. Each classifier request is also a row in `requests`, with the timing and tokens (a request whose reply could not be read as yes or no keeps its token counts), like the other stages. When a model's reply does not begin with Yes or No, the error the caller gets names its likeliest first tokens; the database and the session log hold the same sentence without them, since they are the model's own text. Together these show where a rubric needs tweaking: an entry that is never matched, one that is matched at its score every time, or a model whose probabilities never fall below the scores.

The run's `review` event in the shared `metrics.db` carries the counts only: findings per level (`classified_low`, `classified_moderate`, `classified_high`), `unclassified` and `overlaps`. A review without a classifier stage has none of these keys. Rubric entry names and definitions are your own text and stay in the local database.

**Setting it up.** Give a reviewer `"type": "classifier"` in the reviewers file, and a `rubric` (an active classifier with an empty rubric is refused). Use a model that returns token probabilities; `harness/README.md` lists the builds that have been measured. `harness/live-tests/README.md` says what a classifier run checks today: that the code works, not how accurate the model is. To get an average from several models, activate several classifiers. The resident classifier models are checked before the reasoning stage starts.

**Limits.** At most 100 findings are classified per review (each costs one request per rubric entry per classifier, each of one token); the rest come back without a rubric level and with a warning.

## Running one stage from a findings file

By default `"verifier"` runs the reasoning stage first and `"classifier"` runs both earlier stages. Running each reviewer in its own session needs the opposite: one stage, on findings that an earlier run produced. So `"verifier"` and `"classifier"` take one more key. (`"reasoning"` has no earlier stage, so it refuses the key as an unknown one.)

| Key | Meaning |
|---|---|
| `findings_file` | The path of a findings file (a leading `~` is expanded; a relative path is the server's working directory's). With it, only the stage the type is named after runs, on the findings in the file. Without it nothing changes: the type runs every stage up to its own. |

**The caller passes the path, never the findings.** A model that called `review` would have to retype them, and the text a review returns leaves out each finding's quote, which grounding needs (a finding with no quote is dropped as ungrounded). The server reads the file itself.

*   **`"verifier"` with a findings file** runs no reasoning stage. It grounds the findings (the same no-model check as in a full review: a finding whose quote is not in the file is dropped as ungrounded, and the lines of the others are corrected to where the quote is), and then every active verifier checks what is left. `repo_path` and `base_ref` are still required: grounding reads the cited files at the commit `head_ref` names, and only the files of the change `base_ref...head_ref` can be read. No reasoning reviewer needs to be active, so a reviewers file with a single verifier is enough.
*   **`"classifier"` with a findings file** runs only the classifiers, on findings that already stand after verification: no reasoning, no grounding and no verifier. `repo_path` and `base_ref` are still required, so the run is recorded against a range and the range is checked, but nothing is read from it.
*   `chunk_chars` has no effect with a findings file, since it only cuts the diff for the reasoning stage. The findings are used exactly as given: nothing is merged, corrected or dropped before the stage runs, except by the verifier stage's own grounding.
*   The result is the text a full review of that type returns, with a warning saying that the findings were read from a findings file and which stages did not run. A classified review whose findings came with their statuses says that, in place of saying that no verifier ran.
*   The run's record has only the stages that ran, the number of findings read and no diff size: no model read the diff, so there is no savings record either.

### The findings file

A JSON object with one key, `findings`, a list of findings:

```json
{
  "findings": [
    {
      "file": "app/pricing.py",
      "line_start": 12,
      "line_end": 14,
      "class": "off-by-one",
      "claim": "the loop stops one item early",
      "failing_input": "items = [a, b]",
      "quote": "for i in range(len(items) - 1):",
      "reviewers": ["boundaries"],
      "verification": "confirmed"
    }
  ]
}
```

| Key | Meaning |
|---|---|
| `file` | The file, as the change names it. A name that is not a file of the change is dropped as ungrounded by the verifier stage. |
| `line_start`, `line_end` | The lines. `line_end` is optional and defaults to `line_start`; `0` means no line number. Grounding corrects them to where the quote is. |
| `deleted` | Optional, `true` or `false` (the default): the finding is on a file the change deleted, so it has no lines. Results files write it only when it is `true`. Grounding sets it itself, so the verifier stage does not depend on it. |
| `class` | The reporter's own label for the kind of defect (not a rubric entry). |
| `claim` | What is wrong. |
| `failing_input` | The concrete input that shows it; `""` when there is none. |
| `quote` | The exact code the claim is about. `""` is accepted, and grounding then drops the finding as having no quote. |
| `reviewers` | A non-empty list of the names of the reviewers who raised it. |
| `alternates` | Verifier only, optional: the other claims at overlapping lines that were merged into this finding (each has `line_start`, `line_end`, `claim`, `failing_input`, `quote`, `reviewers`). Grounding checks each as a finding of its own, as in a full review. The classifier refuses the key, because it would classify only the first claim and silently lose the rest: list each alternate as a finding of its own. |
| `verification` | Classifier only, required: what the verifiers made of the finding, `confirmed`, `disputed` or `unchecked`. A rejected finding is never classified, so a file that holds one is refused. The verifier stage ignores the key. |

The reader reports **every** problem in one `Error:` that names the path: a file that is missing, is not a regular file, is over 8 MiB, is not UTF-8 JSON, or has a finding with a missing key, a value of the wrong type or an unknown key (a misspelt `quote` would otherwise mean "no quote"). It never repeats a value from the file in a message, only key names (cut short) and types, because the path comes from a model and can name any file the server can read. `libs/reviewer_files_lib.py` has `findings_document(findings, statuses)`, which builds the content of such a file from `Finding` objects, and `finding_to_dict` and `finding_from_dict`; the same dict describes a finding in the results file below.

## Saving complete results and a review ID

**The results file.** With `REVIEW_OUTPUT_DIR` set, every review, of any type, also writes its complete structured results to `<review type>-<run id>.json` in that folder. The run id is the one in the run's record, so a file joins to its record, and reviews that share a folder never overwrite each other. The text the caller gets is unchanged and never names the file: the model that calls `review` does not handle it, a process that combines the results of several single-reviewer runs does. It is written whole (to a temporary name, then renamed), so a process that lists the folder never meets half a file. The folder is created and checked before any model runs. A review that is refused or fails writes no results file (the `Error:` text and the run's record say why). A results file that cannot be written, a full disk say, leaves the review's text as it was, with a note saying that the results were not saved.

The file is a JSON object: `version` (1), `type`, `run_id`, `review_id` (only when `REVIEW_ID` is set), `head` (the commit the review read), `steps` (the steps that really ran) and one section for each stage that ran in it: `reasoning`, `verifier` and `classifier`. A stage whose findings came from a findings file has no section. Each section has `errors` and `warnings` (what the result text lists under "Problems" and "Warnings") and a `reviewers` list with one entry per reviewer that was asked, in the order they ran:

| Section | What it holds | The existing function that combines it |
|---|---|---|
| `reasoning` | `chunks`; per reviewer, its **own findings before any merging** (`findings`, each as in a findings file) and its `chunks` | `collect_findings` over every reviewer's findings, in the order the reviewers ran, gives the merged findings that a full review reports |
| `verifier` | `findings`: the findings that were grounded (lines corrected), in the order that every `finding` position refers to; `ungrounded`: each finding dropped before any model saw it, with its `reason`; per verifier, `decisions` (the `finding` position, `verdict`, `failing_input`, `wrong_result` and `reasoning`) and `gave_up` (the positions it used up its tool calls, or its room for their results and its thinking, on and then gave no usable verdict for) | `combine` over the decisions of every verifier for one position gives that finding's status |
| `classifier` | `findings`: what was put to the classifiers, each with the `verification` it arrived with, in the order that every `finding` position refers to; per classifier, `answers` (the `finding` position and its `probabilities`: one `entry` and `probability` for every rubric entry, at full precision) | `classify_answers` over the answers of every classifier for one position, with the rubric, gives that finding's outcome |

Every reviewer entry also has `requests` (how many requests it sent), `replies` (how many got a reply) and `readable` (how many of those replies the reader could read). A reply that is not in the stage's format, a translator that failed, a verdict that is not accepted, and an answer with no usable probability are not readable; a reply that calls a tool is. So a reviewer that found nothing (every reply readable, no findings) is told apart from one whose answers could not be read. A reviewer that failed has an `error` instead, and no counts. `reasoning_findings`, `verifier_decisions` and `classifier_answers` in `libs/reviewer_files_lib.py` turn one reviewer's entry back into the objects those functions take. Combining the results of single-reviewer runs with them gives the same outcome as one run with those reviewers: every verifier or classifier run from the same findings file sees the same findings in the same positions, and the reasoning findings are combined in the order the reviewers would have run.

**The review ID.** `REVIEW_ID` is stored in the run's record: `runs.settings`, the existing column that holds the settings that change the cost, gets one more key, `review_id`, and only when the setting is present (there is no table change, and a run without it is recorded exactly as before). Runs that share an ID belong to one review. The records keep `source` `mcp`.

## What every review records

Choosing models by guesswork does not work once reviews take minutes, so every review run is recorded in the server's own SQLite database, `~/.claude/claude-runway/codebase-reviewer.db` (override with `CLAUDE_RUNWAY_CODEBASE_REVIEWER_DB`). The test harness records into a database of its own instead (see [Where a run is recorded](../harness/README.md#where-a-run-is-recorded)), so test runs stay out of this history. The server owns it, so it works whether or not the analytics server is installed. It is built to hold everything the reviewer records over time, and today it holds the performance data:

- **Per run:** start, end and wall time; the review type; the repository, the diff range, the branch of `head_ref` and the pull request when you pass `pr`; the number of chunks, findings and confirmed findings; the settings that change the cost (`MAX_REVIEWERS`, `chunk_chars`, `context_lines`) and, when `REVIEW_ID` is set, the review ID; and how it ended (`finished`; `incomplete`, when the review returned but some stage got no answer from any reviewer because every request failed, its model never loaded, or every reviewer failed before sending a request (a diff too big for it); `refused`, for a configuration, a range or a model the run could not start with; `errored`). A run that fails or times out part-way is still recorded.
- **Per stage:** start and end. The stage is a value, not a column, so a stage added later records and reports with no change.
- **Per request:** start and end, reviewer, model, role, what it was about (a diff chunk for reasoning, a finding for the verifier and the classifier), prompt and reply size in characters, prompt and reply tokens, the latency, the time to first token and the average time between tokens (see [Timing and tokens](#timing-and-tokens)), how many problems the reply produced with a one-line summary of them, and whether it was `answered`, `timed_out`, `refused` (HTTP 400) or `failed`.
- **Per tool call** (a reviewer that was given tools): which round of the conversation each request was (`requests.need_round`, 0 for the first request; the column keeps its first name) and whether it was the request that had to answer because the calls or the room for the tool conversation were used up, or one whose thinking did not fit that room (`need_limit_hit`), and, for the understand stage, whether its reply saved nothing so the model was asked again (`requests.asked_again`); and, in `tool_calls`, each call it made: the request, the round, the tool's name, the size of the result (`result_chars`), how much of it reached the model (`shown_chars`), how long the tool ran (`elapsed_ms`, empty for a call that was not run), whether the tool cut it (`truncated`), whether it was an error and, for a refused call, what it was refused for (`refusal`: `form`, `citation` or both for `record_answer`; `arguments`, `source` or `not offered` for a lookup refused before it ran). `truncated` is the tool's own cut; a result the reference budget cut or never showed is told apart by `shown_chars` being below `result_chars`. Never the arguments the model wrote, never what came back, and never a tool name the model made up (stored as `(not on the menu)`): apart from `understanding_items`, the database holds no model-written text.
- **Per saved understanding answer** (the understand stage): the row in `understanding_items` described in [Understanding a change](#understanding-a-change), with its text and citations.
- **Per model load and unload:** start, end, the context length the model was loaded with, and the model's details from LM Studio (publisher, architecture, format, quantization, maximum context length). The context length is kept on each load, since the same model can be loaded with a different `contextLength` from one run to the next.
- **The machine:** chip, memory, OS and the LM Studio build, once per run, so results from different machines are never pooled. When `CLAUDE_RUNWAY_LMSTUDIO_URL` points at LM Studio on another computer, the models ran there, so the run is filed under that host instead (its chip, memory and OS unknown to this machine), and `this_machine` leaves it out. The build comes from `lms version`, which prints a commit hash and no version number, so it is recorded as `lms CLI commit <hash>` (empty when `lms` is not installed).
- **The reviewer setup:** the model, `replyFormat`, `translator` and a hash of the prompt text (with the names of the tools it is shown, any definitions of your own, `maxToolCalls` and `contextShare` when it has tools, so the same model with and without tools is two setups, with a `temperature` above 0, so two temperatures are two setups, with each of `topK`, `topP`, `repeatPenalty` and `presencePenalty` that is set, with the `reasoning_effort` that is sent, and with a `maxOutputTokens` that is set), so two setups are never mixed together. The settings that change a request (thinking, temperature, sampling and `maxOutputTokens`) are also kept as text, and `review_report` groups by them; it still pools setups that differ only in the prompt or the tools. The run and setup ids are the identifiers later tables (scoring, rubric signals, Copilot feedback, replay results) refer to.

### Timing and tokens

Each request records these, so a model's speed can be compared with another's:

| Recorded | Meaning | Where it comes from |
|---|---|---|
| `latency_ms` | Total latency in milliseconds: from submitting the request to receiving the final token. A failed or timed-out request has one too. | Measured by the reviewer around the call, so it includes any wait in LM Studio's queue. |
| `ttft_ms` | Time to first token, in milliseconds (prompt processing included). | LM Studio's `stats.time_to_first_token`. |
| `inter_token_ms` | Average time between tokens, in milliseconds: `1000 / tokens_per_second`, the average interval while generating (the time to first token is not in it). | LM Studio's `stats.tokens_per_second`. |
| `tokens_per_second`, `generation_ms`, `stop_reason` | The rate behind the line above, the generation time the server reports, and why generation ended (`eosFound`, or a length cut-off). | LM Studio's `stats`. |
| `prompt_tokens`, `reply_tokens`, `reasoning_tokens` | Input and output token counts, and the part of the output spent thinking. | The response's `usage`. |

**In the harness** the relay watches a reply for going in circles and reads it in pieces, which carry no `stats`, so for those requests it measures `ttft_ms`, `inter_token_ms`, `tokens_per_second` and `generation_ms` itself ([how](../harness/pi/README.md#stopping-a-reply-that-goes-in-circles)). There `ttft_ms` includes any wait in LM Studio's queue and `generation_ms` never includes the wait for the first token. When a reply was stopped and asked for again, those figures and the token counts are the last attempt's only, while `latency_ms` covers every attempt, so a large gap between them does not show queueing.

The reviewer's completion client is built on LM Studio's native REST API (`/api/v0`), not the OpenAI-compatible `/v1`: both answer chat completions in the same shape, but only the native one fills in `stats` (checked live: on `/v1` it is an empty object). The model loader already needs that API, so no new requirement is added. A request whose response carries no `stats` (another server, or an older LM Studio) still records the latency and the token counts, and leaves the other timing columns empty. `generation_ms` is not comparable between runtimes: LM Studio's llama.cpp (GGUF) runtime counts the wait for the first token in it and its MLX runtime does not (checked live: a GGUF request showed 1543 ms to first token inside 14613 ms of generation and a 14628 ms latency; an MLX one showed 508 ms to first token beside 3063 ms of generation and a 3579 ms latency), so total time is `latency_ms` and generation speed is `inter_token_ms`. `ttft_ms` and `inter_token_ms` are LM Studio's own measurements, so they leave out the time a request waited for a free slot, which is what the measured `latency_ms` includes; a latency well above the generation time means requests are queueing (see `MAX_REVIEWERS` and LM Studio's Max Concurrent Predictions).

**Comparing models: what is comparable.** The numbers depend on the runtime LM Studio uses for a model, not on the model itself: GGUF models run on its llama.cpp runtime and MLX models on its MLX runtime, and the `stats` are produced by whichever one served the request. Across the two runtimes seen so far:

| Figure | Comparable across runtimes? | Basis |
|---|---|---|
| `latency_ms` | Yes | Measured by the reviewer around the call; LM Studio is not involved. |
| `ttft_ms` | Appears to be | On both runtimes it comes out just under the measured latency for a short reply (an MLX request: 1295 ms to first token inside a 1376 ms latency). Not proven identical in every case, for example a very long prompt. |
| `inter_token_ms`, `tokens_per_second` | Yes | Both runtimes reproduce their own generation time from it: a GGUF request, 611 tokens × 21.43 ms, and an MLX request, 172 tokens × 17.81 ms. |
| `prompt_tokens`, `reply_tokens`, `reasoning_tokens` | Yes | The standard `usage` block. |
| `generation_ms` | **No** | The GGUF runtime counts the wait for the first token in it and the MLX runtime does not. Do not compare it across models; use `latency_ms` and `inter_token_ms`. |

This was checked by reconciling the figures of about a dozen real requests on two runtimes, not from LM Studio's source, so a third runtime (or a later LM Studio) may differ: when you start using a new kind of model, check that its `ttft_ms` plus its `inter_token_ms` times its reply tokens roughly add up to its `latency_ms` before trusting a comparison. A server that returns no `stats` at all (anything other than LM Studio's native API) leaves the timing columns empty.

**Each machine gives different results.** Every timing figure here is a property of the model, the runtime AND the machine it ran on: the chip, the memory, the LM Studio build, the context length the model was loaded with, whatever else the machine was doing, and how many requests LM Studio ran at once (`MAX_REVIEWERS`) all change it. A figure recorded on one machine says little about another, even for the same model, and the same model on the same machine will vary from run to run too, which is why the report shows medians with the number of requests behind them. Each run records its machine (chip, memory, OS, LM Studio build, or the host of a remote LM Studio) so results from different machines are never pooled by mistake, and `this_machine` (the `review_report` argument, `--this-machine` on the command line) limits a report to the machine you are on. Choose models from figures recorded on the machine that will run them.

**Tokens.** For a reasoning model the reply count INCLUDES its thinking: LM Studio returns the thinking separately from the reply text, yet `completion_tokens` counts both, and `completion_tokens_details.reasoning_tokens` (recorded as reasoning tokens) is the part of it spent thinking. Checked live on this setup with DeepSeek-R1-Distill models: a verifier request with 572 reply tokens, 463 of them reasoning tokens, returned a 505-character reply, about 109 tokens of visible text. So the reply text is `reply_tokens - reasoning_tokens` tokens, and a non-reasoning model records 0 reasoning tokens. A response without a `usage` leaves the counts empty. Read the counts as what the server reports, and compare them only between runs of the same setup.

**The session log.** What each stage evaluated goes to a readable log file, written like the harness's own logs, in a `codebase-reviewer-logs` folder next to the database: one file per session, named after the session id (`<session id>.log`, the same id as `runs.session_id` and as the summary event in `metrics.db`). The reasoning, verifier and classifier stages all write into that one file, not files of their own, and a session's reviews are sections of it, one after another. A review's section has:

- a header (run id, time, review type, repository, diff range, branch, pull request, settings);
- in time order, every request: `[  12.7s] verifier | v (model-v) | finding 3 | answered in 12.7s, first token 1062 ms, 21 ms/token, tokens 629 in / 554 out (473 thinking)  [request 1a2b3c4d]`, with the notes under it: the findings a reasoning reviewer raised (file, lines, class, claim, failing input and the quoted code), a verifier's verdict with its reasoning and the failing input and wrong result it gave, a classifier's entry, level and confidence (with the overlap, or the dispute), and the problems the reply produced (`problem: the reply was not JSON`);
- stage-level lines: what grounding kept and dropped, and why;
- the model loads and unloads, and how long each took;
- the result returned to the caller (cut at 20,000 characters), and a footer: outcome, wall time, model combination, requests, timeouts and failures.

A request in the file is identified by the first eight characters of its id in the `requests` table (`where id like '1a2b3c4d%'`). Long lines are cut at 600 characters and a note shows at most 12 detail lines, so a review cannot make a huge file. The session log never contains the prompt sent to a model, the model's raw reply or its thinking; it contains what the reviewer concluded from each. (The run's [debug file](#the-debug-file) is the one place that does.) A problem is recorded as a fixed sentence: a translator that fails is recorded with its exit status only (what it printed, which can echo the reply, goes to the caller; the log's copy of the result returned shows `[translator output withheld]` in its place), a verdict that is neither `confirmed` nor `rejected` is recorded without the value the model wrote, and a classifier's entry name that is not in the rubric likewise. Every stage writes through one `note` call, so a stage added later appears in the same file with no change. A session's reviews append to its one file, so the folder grows with the number of sessions, not the number of reviews, and concurrent sessions write different files. Files beyond the newest 200, and any older than 30 days, are deleted when a run closes; a file another server wrote to after the folder was listed is kept. A run with no session id (none could be worked out) uses one `no-session-<pid>.log` per process.

**What the row keeps if the file is gone.** Because the files are pruned, each request's row also keeps `problems` (how many) and `problem_summary` (each distinct problem once with its count, without the reviewer name or chunk number, cut at 500 characters), and the run's row keeps its counts, outcome and timing, so what went wrong with a model's replies stays answerable without the file. The file adds the readable detail: which findings, which verdicts and why.

**Writes never get in the way of a review.** A run is held in memory and written once, in one transaction, when it ends; a database that cannot be written (locked, read-only, corrupt) is reported on the server's stderr and the review returns as usual. Several sessions share the file, so it runs in WAL mode with a short busy timeout (2 s); a run takes the write lock once, for its write (the schema is only touched when the file is from an older version), so a locked database costs a run at most that timeout. A run that is killed outright (the server process is stopped mid-review) is not recorded.

**Beside the database.** Each run also writes one summary event to the shared `metrics.db` (`metric_id` `codebase-reviewer`, see [Shared metrics store](metrics.md)), always and whether or not the analytics server is installed; a run with a classifier stage adds its classification counts to it (see [Classifying findings](#classifying-findings)), and a run with the understand stage adds its metrics (see [Understanding a change](#understanding-a-change)). A review from the `review` tool also writes, when `CLAUDE_RUNWAY_TRACK_SAVINGS` is on, the characters of diff the local models read against the characters returned to Claude to the savings ledger; a harness run does not, since no Claude session was spared reading that diff. Both are derived from the run and fail open. The savings record needs `CLAUDE_RUNWAY_TRACK_SAVINGS` in the server's environment: leave it out of the `codebase-reviewer` block so the server inherits the shell's export. It goes to the live session of the project the server was started in (its working directory, the same way the analytics server finds it), not to the newest session of any project and not to the reviewed repository, and it is skipped when that project has no live session.

### Reading it

`review_report` (the tool) and `python tools/codebase_reviewer_report.py` (the same views from a shell, `--json` for machine-readable output) answer three questions without SQL. Add `this_machine` (`--this-machine`) to use only runs recorded on this machine.

| Question | View | Shows |
|---|---|---|
| Which model combination suits my machine? | `review_times` | Per combination (`reasoning:a+b\|verifier:c`, followed by the settings of any reviewer that sets one), the median review wall time over its finished reviews and how its middle review splits into model loading, each stage and everything else, fastest first, with the number of reviews behind each. |
| How long does model X take? | `response_times` (`model` to pick one) | Per model, role and settings (thinking, temperature, sampling and `maxOutputTokens`), the median, p90 and maximum response time of answered requests, how many timed out or failed, and the medians (p90 for the first two) of latency, time to first token and time between tokens in milliseconds, with the input and output token counts. |
| I want a review under N minutes | `under_target` (`target_minutes`) | The combinations with a recorded review inside the target, and how many of their reviews that is out of how many it has. |

A stage's time in `review_times` is its wall time minus the model loads and unloads inside it, so load, reasoning and verifying add up to the review rather than counting a load twice. The split is that of one real review, the middle one (the lower median when the count is even), so its parts add up to its own wall time, which it shows; medians of each part taken on their own would not add up to anything. Only finished runs are used: an `incomplete` run returned quickly because it did not do the work, so it is left out of every review-time view. A median over two reviews says little: read the review count beside every figure.
