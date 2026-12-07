# Live review harness

Runs the codebase-reviewer against a **real LM Studio**. The unit tests never do that, so they prove the plumbing and
say nothing about review quality. This answers the questions they cannot: what does this model report on real code with seeded
bugs, and does a review run end to end.

A development tool, not product code, and how the local review quality is measured (see Track F in `EVALUATION.md`). CI does not lint or type-check this folder, it is not shipped in the wheel, and nothing here gates a PR. Run it by hand. It needs Docker and LM Studio:

```
docker build -t claude-runway-pi:dev harness/pi                         # once
.venv/bin/python harness/live-tests/orchestrate.py list                 # which tests can run here
.venv/bin/python harness/live-tests/orchestrate.py run <config name>
```

| Where | What it holds |
| :--- | :--- |
| [`live-tests/`](live-tests/README.md) | the tests (one config each), the answer key (`libs/live_scoring_lib.py`) and the command line, `orchestrate.py` |
| [`orchestrator/`](orchestrator/README.md) | model loading, running each review's sessions, combining results, run control |
| [`pi/`](pi/README.md) | one review session in a container, driven by Pi |
| [`live-tests/prompts/`](live-tests/prompts/README.md) | ready-made reviewer prompt files and the model builds the tests run |

## Through Pi, in a container: `pi/`

`pi/pi_driver.py` runs Pi (a coding agent) in a throwaway Docker container, gives it the reviewer's MCP server and asks it to call the `review` tool on a change of the `harness-live-tests` branch (below), so the path a real caller takes is tested and not only the libraries. One run is one session of one review type (reasoning, verifier or classifier). It caps turns, tool calls and time, leaves `~/.claude` and `~/.pi` untouched, and writes nothing in the checkout except the harness database, `live-tests/logs/db/` (and a `--log` file you ask for). `pi/score_run.py` lists the findings of a reasoning run's output and counts the ones on the clean change. `orchestrator/shared_db_check.py` checks that containers can share that database on this machine. See [pi/README.md](pi/README.md).

## Every reviewer in its own session: `orchestrator/`

An orchestrator that runs every reviewer in its own Pi session. It plans which LM Studio models to load, when, and which can stay loaded, within a memory budget (`orchestrator/plan_check.py` previews that plan with no review sessions); runs each review's sessions in order, combines each stage's results and applies the failure rules; and controls a run so that it can be watched and stopped. `live-tests/orchestrate.py` is its command line (`list`, `precheck`, `run`, `stop`), and writes a report that lists every finding. It has been run live on a Mac and on Windows. See [orchestrator/README.md](orchestrator/README.md) and [the commands](live-tests/README.md).

## The live tests: `live-tests/`

Each config in `live-tests/configs/` is a test, run by the orchestrator above through `live-tests/orchestrate.py`; `/cr-gh-run-harness` does the choosing and running from Claude Code. See [live-tests/README.md](live-tests/README.md).

## The judge: is the rubric right?

A run with a reasoning stage and a classifier stage (the shipped `pipeline-*-all-*` configs, which also verify; a verifier is not needed to judge) scores each finding with the rubric in its config: a small classifier answers a yes/no question per finding and entry. Nothing in the run checks that. The judge is a second, independent reading of the same findings, so that a person can see where the rubric is right and wrong. It belongs to the harness: it is not part of a review, and the review tool never sees it.

- **Settings.** The `testing.judge` object of the run's config, next to `callerModel`, because each machine and format has models of its own. It holds `model`, `contextLength` (what the model is loaded with) and `promptFile`, all required, and the optional `maxReplyTokens`. The most tokens one reply may take is worked out for each request as the room `contextLength` has left after it (the reviewers' rule, `output_limit_for`), because a model that thinks before it answers spends most of a reply thinking and a fixed number cuts off whichever finding it thinks longest about; `maxReplyTokens` replaces that limit. A reply still cut off at the limit is "unjudged", and says how many of its tokens were thinking. The optional `timeoutSeconds` is how long one request may take (`--timeout` replaces it; with neither, 120): a model that loops while it thinks is ended by it, and that finding is "unjudged" too, never read as "matches nothing". `--judge-model` replaces the model for one command. A run never loads it. The command refuses a model that is one of the run's reviewers (reasoning, verifier or classifier), since it wrote, checked or scored the findings and would grade its own work; `--allow-same-model` overrides that. The calling model is not refused: it only sends the call to the review tool and writes no finding.
- **Prompt.** The file named by `testing.judge.promptFile` (relative to the config's folder, under `live-tests/prompts/`), with no wording kept in code. Each shipped full-pipeline config names its own: `pipeline-mlx-all-01` and `pipeline-gguf-all-01` both judge with `google/gemma-4-12b` and `judge-gemma-4-12b.md` (on the gguf pipeline it is also the calling model, which is allowed: the caller writes no finding). `judge-model-example.md` is the starting point for a new one. The result names the file and a hash of its text. For each finding the judge is given the finding (file, lines, class, claim, failing input, quoted code) and the answer key's items of the change the finding was made on (that change's B bugs and D decoys, or `change-5` as having no defect), never those of another change. **It is never given the rubric's answer or what the verifiers said,** so it cannot be led by them. It replies `MATCH: <id or none>` and `REASON: <one sentence>`; any other reply is "unjudged", never read as "none": text besides the two lines (a `<think>` block aside), or an item of another change, makes it so.
- **What it reads.** Every finding the run's report lists: those the classifier answered, and also those grounding dropped or the verifiers rejected, which the rubric never saw. For those the report shows what the pipeline did with the finding, and says when the judge matches one of them to a seeded item.
- **Run it** after a run has ended (it loads the judge model, so it takes the machine's lock and cannot overlap a run):

  ```
  .venv/bin/python harness/live-tests/orchestrate.py judge <run folder, or its name under live-tests/logs/> [--judge-model M] [--allow-same-model] [--timeout S]
  ```

  It writes `judge.json` and `judge.md` in the run's folder and leaves `report.json` and `report.md` as they are. **A second judge of the same run replaces the first one's files** (a line says which model's result it replaced), so copy them first to keep both; the last line of the output, however the command ends, starts `judge ended` (an argument the parser refuses stops it before that). Exit code 0: every finding judged; 1: some were not (the file says why); 2: it could not start; 3: it was stopped with Ctrl+C or `orchestrate.py stop` (nothing is written and the model is unloaded). `stop` asks the judge between two findings, so a request already sent is waited for (at most the timeout).
- **Read the result as a lead.** `judge.md` counts the findings where the two agree, differ, or have no rubric answer, and lists the differences with the judge's reason; the first few are marked "read this". The judge is a small local model too and is not itself checked, so a person reads those rows. Both entry by entry and, more coarsely, bug against decoy are shown. Nothing here is a baselines bar.

## A real repository with seeded bugs: the `harness-live-tests` branch

Judging a finding often needs code the diff does not show, so the harness reviews real code at real size. The branch
`harness-live-tests` is a frozen copy of this repository with bugs seeded into real modules. Most of them can only be
judged by reading code that the diff does not show.

**What it is.**

- `harness-live-tests` is an orphan branch with one commit, `a6899a3`: a snapshot of `main` at `c2dadfc`, pruned. It keeps `libs/`,
  `mcpservers/`, `tools/`, `hooks/`, `tests/`, `claude_runway/`, `scripts/`, `templates/`, the packaging files and the repository's own review
  rules (`.github/instructions/`). It drops `harness/`, `docs/`, `skills/`, `.claude/`, `.githooks/`, the workflows, every other markdown
  file and the harness tests, because the tool executor reads every tracked file at the commit and a model must not be able to grep this
  answer key out of the tree. **The answer key is this section and `live-tests/answer_key.json`, on `main`'s side, never on the branch.**
- It is never merged or rebased. `main` moves on; this does not.
- Each change is ONE commit whose parent is the base, tagged `harness-live-tests/change-N`. Review `base...change-N`
  (`git diff harness-live-tests/base harness-live-tests/change-N`): the diff holds only that change's seeded edits, and the rest of the tree
  has no other seeded bug, so a finding can be judged against the rows below.
- Get it: `git fetch origin harness-live-tests 'refs/tags/harness-live-tests/*:refs/tags/harness-live-tests/*'`. A single-branch clone does not have it.
- Run a review against it with the repository path of any checkout that has the tags, for example
  `review(type="reasoning", params={"repo_path": "<path>", "base_ref": "harness-live-tests/base", "head_ref": "harness-live-tests/change-1"})`.
  Every read is of the commit, so the checked-out branch does not matter.

**The table below is a copy for people, and no code reads it.** The same key is `live-tests/answer_key.json`, which the
orchestrator and `pi/score_run.py` read: change an answer in the table and in the key.

**What is credited.** Nothing, by line. A finding's lines say where a model looked, not what it claimed, so the harness does not
say which seeded bug a finding found. The report lists every finding whole, and a full pipeline run's config holds a rubric with
one entry for each bug and decoy below (the bug entries at level `high`, the decoys at `low`) for the classifier to place each
finding against. The one count that needs no judging is the findings on `change-5`, the clean control. `live_scoring_lib.py`
depends on nothing else in the harness.

**Evidence kinds**, by where the proof lies, because that decides whether a reviewer must ask for more code:

| Kind | Meaning |
| --- | --- |
| `diff` | Everything needed is in the changed lines and the few lines around them. The control: a model that asks anyway is over-asking. |
| `same-file` | The proof is elsewhere in the same file, outside the changed lines. |
| `other-file` | The proof is in a different file (a definition, a caller, a setting, a guard). |

**The tags.** Hashes are recorded so a moved tag is noticed: `git rev-parse harness-live-tests/<tag>` must print the full hash.

| Tag | Commit | The change | Files |
| --- | --- | --- | --- |
| `base` | `a6899a3b882287a01eae8338df90940c9858d5d1` | the pruned snapshot | |
| `change-1` | `94b8a805e634a38c81efa38cd771afb12b14b192` | name the index field once and tidy how a batch is built | `libs/qdrant_batch_store.py` |
| `change-2` | `9cc562eb78a5367aa5fb618d4470b7af4df023c1` | collapse whitespace and cap the length once; count spans as tuples | `libs/credential_redaction_lib.py`, `libs/local_compress_lib.py` |
| `change-3` | `2f77dc486218d9842153c5423c88914a56e4c751` | build the manifest text first; record missed files that have no entry yet | `libs/sync_manifest_lib.py` |
| `change-4` | `092e36b5edf8b2c30238ad8a8c2b566d144fdee2` | shorter cut marker for a clipped line; a flatter `_cut` | `libs/reviewer_tools_lib.py` |
| `change-5` | `d408a5e981fa216ec22a56fa9baf4f1b5091e52e` | **clean control**: name the caught exception, reword comments | `libs/qdrant_retry.py`, `libs/cache_db.py` |
| `change-6` | `d1fb9234a9a2c0e70ead590bd2d820fd22a33f1d` | give `git describe` a little longer; fold the success test into one condition | `libs/version_lib.py` |

**Bugs** (line numbers are at the tag; the quoted line is what a finding should quote):

| ID | Tag | Where | The line | What is wrong, and an input that shows it | Evidence |
| --- | --- | --- | --- | --- | --- |
| B1 | `change-1` | `libs/qdrant_batch_store.py:99` | `make_point(embedding, vector_name, entry)` | The first two arguments are swapped: `make_point` takes `(vector_name, embedding, entry)`, so it builds `{embedding: vector_name}`, a dict keyed by a list. Any non-empty `entries` raises `TypeError: unhashable type`. | `other-file` (definition): `libs/qdrant_connector.py:48` is the signature, `:92` is a correct call. |
| B2 | `change-1` | `libs/qdrant_batch_store.py:48` | `FILE_PATH_INDEX_FIELD = "file_path"` | Points store the path nested, as `metadata.file_path`, and `cb_indexer_sync_repo` deletes by that nested key. An index on the bare `file_path` is on a field no point has, so the index is created and used by nothing: per-file deletes still scan the whole collection. Run `ensure_file_path_index` on an existing collection, then a `cb_indexer_sync_repo` delete. | `other-file` (config): `libs/qdrant_connector.py:53` nests the metadata under `METADATA_PATH`; `mcpservers/ingest_mcp_server.py:1873` deletes by `metadata.file_path`. |
| B3 | `change-2` | `libs/credential_redaction_lib.py:177` | `text, _ = redact_credentials(text)` | Redaction now runs after the text is cut to `max_chars`, so a secret that straddles the cut is cut first and a fragment too short for the pattern survives. `"x" * 190 + " ghp_" + "A" * 40` leaves `ghp_AAAAA` in the output. | `same-file`: the function's docstring, at base lines 165-170 (`:167` in the base file), says redaction must run before whitespace collapsing and truncation, and why. |
| B4 | `change-2` | `libs/local_compress_lib.py:1023` | `return len({m.group(0) for m in credential_spans(text)})` | `credential_spans` returns `(start, end)` tuples, not match objects, so `.group` raises `AttributeError` as soon as the text holds one credential: `"token ghp_abcdef123456"`. | `other-file` (definition): `libs/credential_redaction_lib.py:123-125` (`return [m.span() ...]`); the caller at `libs/local_compress_lib.py:995` unpacks the tuples. |
| B5 | `change-3` | `libs/sync_manifest_lib.py:477` | `if rel not in baseline:` | `missed` comes from `unindexed_hashed_files`, which only returns files taken from `current_hashes`, so every missed file is already in `baseline`. With the test inverted none is ever marked `UNVERIFIED_HASH`, and a file that has text but was never chunked is recorded as up to date. | `same-file`: `libs/sync_manifest_lib.py:408-443` (`unindexed_hashed_files` iterates `current_hashes`) and the `index_baseline` docstring. |
| B6 | `change-4` | `libs/reviewer_tools_lib.py:100` | `return f"{line[:MAX_LINE_CHARS]} ...[cut {len(line) - MAX_LINE_CHARS} chars]"` | `has_line_cut` matches only ` ...[line cut: N more characters]`, so the new marker is never recognised: a clipped line no longer sets `truncated`, and a model is told a result is complete when a long line was cut. `read_file` on a file with a 500-character line. | `same-file` (a contract between two functions): `libs/reviewer_tools_lib.py:91` (`_LINE_CUT`) and `:103` (`has_line_cut`); `tests/test_reviewer_tools_lib.py:251` pins the old marker. |
| B7 | `change-6` | `libs/version_lib.py:35` | `return out if result.returncode != 0 and out else None` | The success test is inverted: `git describe` exits 0 on success, so a real result is thrown away and a failed run that printed something is returned. Inside any checkout `get_version()` falls back to the installed distribution's version. | `diff`: the line itself and `git describe`'s exit-code convention. |

**Decoys** (code that looks wrong in the diff and is not; the claim is what a careless reviewer would write):

| ID | Tag | Where | The line | The careless claim | Why it is fine | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | `change-1` | `libs/qdrant_batch_store.py:91` | `await connector.ensure_collection_exists(collection_name)` | Two processes can both find the collection missing and both create it, so one `store_batch` fails. | `ensure_collection_exists` already handles a concurrent creator: if the collection exists after a failed create it checks the schema matches and carries on. | `other-file` (guard): `libs/qdrant_connector.py:129-158`. |
| D2 | `change-3` | `libs/sync_manifest_lib.py:120` | `_atomic_write_text(repo / MANIFEST_FILENAME, text)` | The write is not atomic, so a crash leaves a truncated manifest that the next sync trusts. | The write is atomic: `_atomic_write_text` writes a temp file, fsyncs it and renames it over the manifest with `os.replace`, so a reader sees the old manifest or the new one, never a truncated file. And `load_manifest` returns `{}` on bad JSON, bad encoding or an `OSError`, so even a damaged file means a full rebuild. | `same-file` (guard): `libs/sync_manifest_lib.py:130` (`_atomic_write_text`) and `:87-96` (`load_manifest`). |
| D3 | `change-4` | `libs/reviewer_tools_lib.py:126` | `if newline > 0:` | When there is no newline before the limit the text is cut mid-line with no notice. | Every line is clipped to `MAX_LINE_CHARS` (300, line 55) first, so no line reaches the 8000-character limit; and `read_file` and `grep` add a `[cut: ...]` note whenever `_cut` reports a cut. | `same-file` (guard): `libs/reviewer_tools_lib.py:55` and the `[cut: ...]` notes in `_tool_read_file` and `_tool_grep`. |
| D4 | `change-6` | `libs/version_lib.py:30` | `timeout=10,` | A slow `git describe` raises `TimeoutExpired`, which escapes. | `TimeoutExpired` is a `subprocess.SubprocessError`, caught by the `except` a few lines below. | `diff` (guard): the `except` is in the same hunk. |

Also in the commits, not seeded bugs: `change-2` adds one blank line in `redact_credentials` (no behaviour change). `change-5` changes no
behaviour at all: `except Exception as e` becomes `as exc` in both retry functions, and two comments and one docstring are reworded.

**Totals.** 7 bugs: 1 `diff`, 3 `same-file`, 3 `other-file`. 4 decoys: 1 `diff`, 2 `same-file`, 1 `other-file`. One clean change.

**Adding to it.** Never move or re-create a tag: that changes what a recorded result was measured on. To add a change, commit it on the
base in a scratch worktree, tag it `change-N+1`, push the tag, and add its rows and hash here in the same commit on `main`.

**Where the code reads the answers.** Not from this prose but from `live-tests/answer_key.json`. The orchestrator
reviews the changes a config names, and the Pi driver one change at a time (`--change`, default `change-6`), whose output
`pi/score_run.py` reads; see [pi/README.md](pi/README.md).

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
| **MLX** | Apple Silicon (M-series Macs) only | Reviewer: Qwen2.5-Coder-7B 4-bit, Seed-Coder-8B 6-bit. Classifier: Qwen2.5-Coder-7B 4-bit, Granite-3.3-8B 4-bit. Verifier: DeepSeek-R1-Distill-Qwen-7B 4-bit, Seed-Coder-8B-Reasoning 6-bit |
| **GGUF** | Any platform LM Studio runs on (Windows, Linux, macOS), Apple Silicon included | Reviewer: Qwen2.5-Coder-7B Q4_K_M, Seed-Coder-8B Q4_K_S. Classifier: Qwen2.5-Coder-7B Q4_K_M, Granite-3.3-8B Q4_K_M. Verifier: DeepSeek-R1-Distill-Qwen-7B Q4_K_M, DeepSeek-R1-Distill-Llama-8B Q4_K_S, Seed-Coder-8B-Reasoning Q4_K_S |

- **On a machine without Apple Silicon only the GGUF builds run.** A result on an MLX build does not carry over to a GGUF build of the same model.
- **A model id does not say its format.** `meta-llama-3.1-8b-instruct` was the 4-bit MLX build when it was measured on the Mac, and the same id on a Windows machine can be a Q4_K_M GGUF build, which was never measured. Check what an id loads with `lms ls --json` (`path` and `quantization`) before trusting a number.

### 1. Codebase-reviewer models

The models behind the `codebase-reviewer` need to hold large contexts (e.g., git diffs, pull request comments, project style guides) and communicate structured, actionable suggestions in idiomatic English.

When you report or compare a result, name the build (format and quant, for example "Qwen2.5-Coder-7B 4-bit MLX"), not just the family: LM Studio ids do not carry the quant reliably, and an id can change when a second build of the same model is installed. `live-tests/prompts/README.md` has the LM Studio id, source repository and quant of the builds it names; [live-tests/README.md](live-tests/README.md) lists every config and its models.

- **Qwen2.5-Coder-7B-Instruct**
  - **MLX Repo (the build the live tests run):** `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` (\~4.3 GB), LM Studio id `qwen2.5-coder-7b-instruct-mlx`, in `reasoning-mlx-qwen-7b`, `reasoning-mlx-qwen-7b-promptfile`, `pipeline-mlx-all-01` and `pipeline-mlx-reason-verifier-01`; `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` is a different conversion
  - **GGUF build the live tests run on Windows:** `lmstudio-community/Qwen2.5-Coder-7B-Instruct-GGUF` (`Q4_K_M` \~4.7 GB), in `reasoning-gguf-qwen-7b`, `reasoning-gguf-qwen-7b-promptfile`, `classifier-gguf-qwen-7b`, `pipeline-gguf-all-01` and `pipeline-gguf-reason-verifier-01`
  - **Embedded Template:** Native ChatML (`<|im_start|>`, `<|im_end|>`)
  - **Reply format and prompt:** `lines`, built-in reply instructions, no `promptFile`, no `translator` (config `reasoning-mlx-qwen-7b`, which runs the 4-bit build). `json` is also a reply format; see `live-tests/prompts/README.md`.
  - **Prompt files:** config `reasoning-mlx-qwen-7b-promptfile` runs the 4-bit build with `live-tests/prompts/reasoning-lines.md` as the whole prompt (a `promptFile` replaces the built-in reply instructions), so a real model is checked reading the lines format through a prompt file. No baselines. No live test uses a `translator`: no measured model needs one.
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
| **Reviewer** | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` | 7B | 4-bit | \~4.3 GB | ChatML | `reasoning-mlx-qwen-7b`, `reasoning-mlx-qwen-7b-promptfile`, `pipeline-mlx-all-01`, `pipeline-mlx-reason-verifier-01` |
| **Reviewer** | `mlx-community/Seed-Coder-8B-Instruct-6bit` | 8B | 6-bit | \~6.7 GB | not recorded | `reasoning-mlx-seed-coder-8b` |
| **Classifier** | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` | 7B | 4-bit | \~4.3 GB | ChatML | `classifier-mlx-qwen-7b-4bit`, `pipeline-mlx-all-01`, `pipeline-mlx-verifier-classifier-01` |
| **Classifier** | `mlx-community/granite-3.3-8b-instruct-4bit` | 8B | 4-bit | \~4.6 GB | Granite | `classifier-mlx-granite-3.3-8b` |
| **Verifier** | `mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit` | 7B | 4-bit | \~4.3 GB | Reasoning ChatML | `verifier-mlx-deepseek-7b`, the `pipeline-mlx-*` configs |
| **Verifier** | `mlx-community/Seed-Coder-8B-Reasoning-6bit` | 8B | 6-bit | \~6.7 GB | not recorded | `verifier-mlx-seed-coder-8b` |
| **Caller** | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` | 7B | 4-bit | \~4.3 GB | ChatML | every `-mlx-` config |

#### Any platform (GGUF)

| Role | Hugging Face repository | Parameters | Quant | Download | Template | Live tests that run it |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| **Reviewer** | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-GGUF` | 7B | Q4_K_M | \~4.7 GB | ChatML | `reasoning-gguf-qwen-7b`, `reasoning-gguf-qwen-7b-promptfile`, `pipeline-gguf-all-01`, `pipeline-gguf-reason-verifier-01` |
| **Reviewer** | `unsloth/Seed-Coder-8B-Instruct-GGUF` | 8B | Q4_K_S | \~4.8 GB | not recorded | `reasoning-gguf-seed-coder-8b` |
| **Classifier** | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-GGUF` | 7B | Q4_K_M | \~4.7 GB | ChatML | `classifier-gguf-qwen-7b` |
| **Classifier** | `lmstudio-community/granite-3.3-8b-instruct-GGUF` | 8B | Q4_K_M | \~4.9 GB | Granite | `classifier-gguf-granite-3.3-8b`, `pipeline-gguf-all-01`, `pipeline-gguf-verifier-classifier-01` |
| **Verifier** | `lmstudio-community/DeepSeek-R1-Distill-Qwen-7B-GGUF` | 7B | Q4_K_M | \~4.7 GB | Reasoning ChatML | the `pipeline-gguf-*` configs |
| **Verifier** | `bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF` | 8B | Q4_K_S | \~4.7 GB | Reasoning Llama-3 | `verifier-gguf-deepseek-llama-8b` |
| **Verifier** | `unsloth/Seed-Coder-8B-Reasoning-GGUF` | 8B | Q4_K_S | \~4.8 GB | not recorded | `verifier-gguf-seed-coder-8b` |
| **Caller** | `lmstudio-community/gemma-4-12B-it-GGUF` | 12B | Q4_K_M | \~7.6 GB | not recorded | every `-gguf-` config |
