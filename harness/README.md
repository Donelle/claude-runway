# Live review harness

Runs the codebase-reviewer against a **real LM Studio**. The unit tests never do that, so they prove the plumbing and
say nothing about review quality. This answers the questions they cannot: does this model find the bugs, how many false
alarms does it raise, and does a review run end to end.

A development tool, not product code, and how the local review quality is measured (see Track F in `EVALUATION.md`). CI does not lint or type-check this folder, it is not shipped in the wheel, and nothing here gates a PR. Run it by hand. It needs Docker and LM Studio:

```
docker build -t claude-runway-pi:dev harness/pi                         # once
.venv/bin/python harness/live-tests/orchestrate.py list                 # which tests can run here
.venv/bin/python harness/live-tests/orchestrate.py run <config name>
```

| Where | What it holds |
| :--- | :--- |
| [`live-tests/`](live-tests/README.md) | the tests (one config each), the answer key and the command line, `orchestrate.py` |
| [`orchestrator/`](orchestrator/README.md) | model loading, running each review's sessions, combining results, run control |
| [`pi/`](pi/README.md) | one review session in a container, driven by Pi |
| [`live-tests/prompts/`](live-tests/prompts/README.md) | ready-made reviewer prompt files and what was measured with them |
| `live_scoring_lib.py` | reads the answer key and scores a review against it |

## Through Pi, in a container: `pi/`

`pi/pi_driver.py` runs Pi (a coding agent) in a throwaway Docker container, gives it the reviewer's MCP server and asks it to call the `review` tool on a change of the `harness-live-tests` branch (below), so the path a real caller takes is tested and not only the libraries. One run is one session of one review type (reasoning, verifier or classifier). It caps turns, tool calls and time, leaves `~/.claude` and `~/.pi` untouched, and writes nothing in the checkout except the harness database, `live-tests/logs/db/` (and a `--log` file you ask for). `pi/score_run.py` scores a reasoning run's output against the branch's answer key. `orchestrator/shared_db_check.py` checks that containers can share that database on this machine. See [pi/README.md](pi/README.md).

## Every reviewer in its own session: `orchestrator/`

An orchestrator that runs every reviewer in its own Pi session. It plans which LM Studio models to load, when, and which can stay loaded, within a memory budget (`orchestrator/plan_check.py` previews that plan with no review sessions); runs each review's sessions in order, combines each stage's results and applies the failure rules; and controls a run so that it can be watched and stopped. `live-tests/orchestrate.py` is its command line (`list`, `precheck`, `run`, `stop`), and writes a report with scores. It has been run live on a Mac and on Windows. See [orchestrator/README.md](orchestrator/README.md) and [the commands](live-tests/README.md).

## The live tests: `live-tests/`

Each config in `live-tests/configs/` is a test, run by the orchestrator above through `live-tests/orchestrate.py`; `/cr-gh-run-harness` does the choosing and running from Claude Code. See [live-tests/README.md](live-tests/README.md).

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
  has no other seeded bug, so a finding can be scored against the rows below.
- Get it: `git fetch origin harness-live-tests 'refs/tags/harness-live-tests/*:refs/tags/harness-live-tests/*'`. A single-branch clone does not have it.
- Run a review against it with the repository path of any checkout that has the tags, for example
  `review(type="reasoning", params={"repo_path": "<path>", "base_ref": "harness-live-tests/base", "head_ref": "harness-live-tests/change-1"})`.
  Every read is of the commit, so the checked-out branch does not matter.

**The table below is a copy for people, and no code reads it.** The same key is `live-tests/answer_key.json`, which the
orchestrator and the Pi scorer read: change an answer in the table and in the key.

**Scoring rules** (`live_scoring_lib.py`, which depends on nothing else in the harness). A finding is matched by file and nearby line only;
what the model called the defect, or how it worded it, is never compared. A finding within three lines of a bug's line, in that file, is a
hit. One within three lines of a decoy's line is a false positive (a false alarm); a finding as near a bug as a decoy is credited to the
bug. A finding on `change-5` is a false positive (it is the clean control). **A finding that matches nothing below is unscored, not
wrong**: the code is real and may have real bugs nobody has listed. Do not count unscored findings against a model.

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

Also in the commits, not scored: `change-2` adds one blank line in `redact_credentials` (no behaviour change). `change-5` changes no
behaviour at all: `except Exception as e` becomes `as exc` in both retry functions, and two comments and one docstring are reworded.

**Totals.** 7 bugs: 1 `diff`, 3 `same-file`, 3 `other-file`. 4 decoys: 1 `diff`, 2 `same-file`, 1 `other-file`. One clean change.

**Adding to it.** Never move or re-create a tag: that changes what a recorded score was measured on. To add a change, commit it on the
base in a scratch worktree, tag it `change-N+1`, push the tag, and add its rows and hash here in the same commit on `main`.

**Where the code reads the answers.** Not from this prose but from `live-tests/answer_key.json`. The orchestrator
reviews the changes a config names, and the Pi driver one change at a time (`--change`, default `change-6`), whose output
`pi/score_run.py` scores; see [pi/README.md](pi/README.md).

## Where a run is recorded

Every review session records into one database of its own, `live-tests/logs/db/codebase-reviewer.db` (ignored by Git, one
per machine, kept between runs), so test runs stay out of the real history under `~/.claude/claude-runway/`. Each run also
writes its report to `live-tests/logs/<date-time>-<config>/`. See [pi/README.md](pi/README.md) and
[live-tests/README.md](live-tests/README.md).

## Recommended models, and what was measured

**A dated record.** The numbers in this section were measured before December 2026 with an earlier harness, on made-up
cases (38 seeded bugs, 13 decoys and 5 clean cases for reasoning; 16 findings against 4 rubric entries for the
classifier). That harness and its cases are gone, so these numbers cannot be re-run and are not comparable with results
on the `harness-live-tests` branch.

For local deployment within a **3 GB to 9 GB** memory or VRAM footprint, here are the recommended **Instruct-tuned** models. These models include built-in chat templates (like ChatML or Llama-3) and pre-configured stop tokens, ensuring they answer your prompts directly without endlessly hallucinating text.

### Which build runs where

A model ships in more than one file format, and the format decides which machines can run it:

| Format | Runs on | Builds with results |
| :-- | :-- | :-- |
| **MLX** | Apple Silicon (M-series Macs) only | Reviewer: Qwen2.5-Coder-7B 4-bit and 8-bit, Llama-3.1-8B 4-bit, Llama-3.2-3B 4-bit and 8-bit. Classifier: Qwen2.5-Coder-7B 4-bit, Granite-3.3-8B 4-bit, Qwen3-4B-Instruct-2507 4-bit |
| **GGUF** | Any platform LM Studio runs on (Windows, Linux, macOS), Apple Silicon included | Reviewer: Seed-Coder-8B Q4_K_S, Llama-3.2-3B Q4_K_S. Classifier: Qwen2.5-Coder-14B Q4_K_M |

- **On a machine without Apple Silicon only the GGUF builds run.** The MLX numbers below do not carry over to a GGUF build of the same model: Llama-3.2-3B at 4 bits found 19 of 38 bugs with 21 false alarms per run as MLX, and 15 of 38 with 11 as Q4_K_S GGUF (`live-tests/prompts/README.md` has both rows).
- **A model id does not say its format.** `meta-llama-3.1-8b-instruct` was the 4-bit MLX build when `live-tests/configs/reasoning-mlx-llama-3.1-8b-4bit.json` was measured, and the same id on a Windows machine can be a Q4_K_M GGUF build, which was never measured. Check what an id loads with `lms ls --json` (`path` and `quantization`) before trusting a number.
- **The GGUF alternatives named under each model in sections 1 to 3 were not run.** Only a build marked "measured" has numbers; on Windows or Linux read the rest as a pointer to try, not as a result. The GGUF builds that were measured are listed in "Measured GGUF builds" below.

### 1. Codebase-reviewer models

The models behind the `codebase-reviewer` need to hold large contexts (e.g., git diffs, pull request comments, project style guides) and communicate structured, actionable suggestions in idiomatic English.

When you report or compare a result, name the build (format and quant, for example "Llama-3.1-8B 4-bit MLX"), not just the family: LM Studio ids do not carry the quant reliably, and an id can change when a second build of the same model is installed. `live-tests/prompts/README.md` has a table mapping each config to its LM Studio id, source repository and quant.

- **Qwen2.5-Coder-7B-Instruct**
  - **MLX Repo (the build measured):** `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` (\~4.3 GB); `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` is a different conversion and was not measured
  - **Higher-Precision MLX:** `mlx-community/Qwen2.5-Coder-7B-Instruct-8bit` (\~7.9 GB)
  - **GGUF Alternative:** `bartowski/Qwen2.5-Coder-7B-Instruct-GGUF` (`Q4_K_M` \~4.7 GB / `Q5_K_M` \~5.3 GB)
  - **Embedded Template:** Native ChatML (`<|im_start|>`, `<|im_end|>`)
  - **Reply format and prompt:** `lines`, built-in reply instructions, no `promptFile`, no `translator` (configs `reasoning-mlx-qwen-7b-4bit` and `reasoning-mlx-qwen-7b-8bit`). Measured on 38 seeded bugs over 14 cases, 2 runs: all replies readable. `json` also read (95% or so) and found more bugs with more false alarms; see `live-tests/prompts/README.md`.
  - **Prompt files:** config `reasoning-mlx-qwen-7b-4bit-promptfile` runs the 4-bit build with `live-tests/prompts/reasoning-lines.md` as the whole prompt (a `promptFile` replaces the built-in reply instructions), so a real model is checked reading the lines format through a prompt file. No baselines. No live test uses a `translator`: no measured model needs one.
  - **Why it works out of the box:** Unlike the Base variant, the `-Instruct` checkpoint contains pre-configured stop criteria in its tokenizer config. It handles multi-file diffs and refactoring without hallucinating follow-up text.

- **Llama-3.1-8B-Instruct**
  - **MLX Repo (the build measured):** `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` (\~4.5 GB); `mlx-community/Llama-3.1-8B-Instruct-4bit` is a different 4-bit conversion that skipped findings and failed the live test, so it is not recommended
  - **GGUF Alternative:** `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` (`Q4_K_M` \~4.9 GB)
  - **Embedded Template:** Llama-3 (`<|start_header_id|>`, `<|eot_id|>`)
  - **Reply format and prompt:** `lines`, built-in reply instructions, no `promptFile`, no `translator` (config `reasoning-mlx-llama-3.1-8b-4bit`). Measured on 38 seeded bugs over 14 cases, 2 runs: 42 of 44 requests answered and every reply that came back readable, and it passed the earlier live test's mechanics checks. It raised 26 false alarms per run on `lines`, against 5 for either Qwen build (the fewest), 11 to 21 for the Llama-3.2-3B builds and 32 for Seed-Coder-8B (the most, with the most bugs found, 24 of 38), so prefer the Qwen builds when fewer false alarms matter. The 8-bit MLX build and the other 4-bit conversion did worse and were dropped; see `live-tests/prompts/README.md` for each build's source and numbers.
  - **Why it works out of the box:** Highly aligned for stylistic critique and conversational feedback. It adheres strictly to custom review rules (e.g., "only highlight severity P0/P1 bugs and do not touch formatting").

### Measured GGUF builds (any platform)

The reviewer builds above are MLX, so they need Apple Silicon. These two GGUF builds were measured on the same 14 cases (38 seeded bugs, 13 decoys, 5 clean), 2 runs, `lines` route, at `temperature: 0`; the full table, with the `json` route and the unanswered requests, is in `live-tests/prompts/README.md`.

| Build | LM Studio id | Source | Size | `lines` readable | Bugs found of 38 | False alarms per run | Config |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Seed-Coder-8B-Instruct Q4_K_S | `seed-coder-8b-instruct` | `unsloth/Seed-Coder-8B-Instruct-GGUF` | 4.84 GB | 44 of 44 | 24 | 32 | `reasoning-gguf-seed-coder-8b` |
| Llama-3.2-3B-Instruct Q4_K_S | `bartowski/llama-3.2-3b-instruct` | `bartowski/Llama-3.2-3B-Instruct-GGUF` | 1.93 GB | 44 of 44 | 15 | 11 | `reasoning-gguf-llama-3.2-3b` |

On `lines`, Seed-Coder-8B found the most bugs of any build measured and raised the most false alarms (the Qwen2.5-Coder-7B MLX builds found 13 with 5). The Llama-3.2-3B GGUF's `json` route was not reliable (62% readable), so use `lines`. The Qwen2.5-Coder-14B Q4_K_M GGUF is measured as a classifier, in the next section.

### 2. Code Classifier Models

For each finding the classifier answers, one rubric entry at a time, whether the finding falls under that entry's definition, and its answer is the model's probability of "yes" read from its token probabilities. A classifier therefore has to return token probabilities (the reasoning-distilled DeepSeek builds, whose reply starts with their thinking, do not), and it has to rate the entries on a scale the rubric's `score` cut-offs fit. Only builds that were run through the earlier classifier fixtures (16 findings against 4 rubric entries, `score` 0.5, 0.5, 0.5 and 0.75) are listed, each with its result. Every figure below was measured over 2 runs and was the same in both, with no entry average differing between the runs by more than the repeat tolerance.

- **Qwen2.5-Coder-7B-Instruct** (4-bit MLX): **13 of 16** on the expected entry.
  - **MLX Repo (the build measured):** `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` (\~4.3 GB), LM Studio id `qwen2.5-coder-7b-instruct-mlx`
  - **Embedded Template:** Native ChatML
  - **Measured:** the three claims that fit nothing came back unclassified, the finding that fits two entries took the higher level, and the three misses were `division-by-zero` and `empty-average` (`crash-on-input`, whose probability stayed under 0.5) and `weak/partial-wrong`. Config `classifier-mlx-qwen-7b-4bit` passed all of the earlier live-test checks, and so did the pipeline config that classified with it.

- **Qwen2.5-Coder-14B-Instruct** (GGUF Q4_K_M): **13 of 16**.
  - **GGUF Repo (the build measured):** `lmstudio-community/Qwen2.5-Coder-14B-Instruct-GGUF`, LM Studio id `qwen2.5-coder-14b-instruct`
  - **Measured:** the same two `crash-on-input` misses as the 7B and `weak/vague-name`; the overlap finding took the higher level.

- **Granite-3.3-8B-Instruct** (4-bit MLX): **10 of 16**.
  - **MLX Repo (the build measured):** `mlx-community/granite-3.3-8b-instruct-4bit`, LM Studio id `granite-3.3-8b-instruct`
  - **Measured:** three more misses than the Qwen builds, and the overlap finding went to `crash-on-input`, the lower level.

- **Qwen3-4B-Instruct-2507** (4-bit MLX, the instruct build, not the thinking one): **12 of 16**.
  - **MLX Repo (the build measured):** `lmstudio-community/Qwen3-4B-Instruct-2507-MLX-4bit` (\~2.3 GB), LM Studio id `qwen3-4b-instruct-2507-mlx`
  - **Measured:** the same numbers in both runs. The three claims that fit nothing came back unclassified. It answered "no" to both injection claims (`orders/sql-injection`, `orders/path-traversal`), so those and the overlap finding came back unclassified, and `weak/vague-name` missed as well.

### 3. Code Verifier Models

Code verification requires explicit logic-tracing to catch off-by-one errors, race conditions, or unhandled null branches. These reasoning-distilled models generate hidden thinking chains before issuing an assessment.

- **DeepSeek-R1-Distill-Qwen-7B**
  - **MLX Repo:** `mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit` (\~4.4 GB)
  - **Higher-Precision MLX:** `mlx-community/DeepSeek-R1-Distill-Qwen-7B-8bit` (\~7.8 GB)
  - **GGUF Alternative:** `bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF` (`Q4_K_M` \~4.7 GB)
  - **Embedded Template:** Reasoning ChatML (outputs `<think>...</think>` before the answer)
  - **Why it works out of the box:** Distilled from DeepSeek-R1 onto Qwen2.5. Traces execution paths step-by-step and automatically stops generation once the final verdict is reached.

- **DeepSeek-R1-Distill-Llama-8B**
  - **MLX Repo:** `mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit` (\~4.9 GB)
  - **GGUF Alternative:** `bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF` (`Q4_K_M` \~4.9 GB)
  - **Embedded Template:** Reasoning Llama-3 format
  - **Why it works out of the box:** Combines Llama-3 structure with reasoning tokens. Suitable for synthesizing edge-case unit tests (e.g., Hypothesis/PyTest) to falsify suspect code.

### Hugging Face Direct Download Reference

Split by what runs where (see "Which build runs where"). A build in a table here was measured; a GGUF alternative named in a list above and absent from these tables was not.

#### Apple Silicon only (MLX)

| Role           | Hugging Face Repository (MLX)                     | Parameters | Precision / Quant | Memory Footprint | Embedded Template |
| -------------- | ------------------------------------------------- | ---------- | ----------------- | ---------------- | ----------------- |
| **Reviewer**   | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` | 7B   | 4-bit             | \~4.3 GB         | ChatML            |
| **Reviewer**   | `mlx-community/Qwen2.5-Coder-7B-Instruct-8bit`    | 7B         | 8-bit             | \~7.9 GB         | ChatML            |
| **Reviewer**   | `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`   | 8B         | 4-bit             | \~4.5 GB         | Llama-3           |
| **Classifier** | `lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit` | 7B   | 4-bit             | \~4.3 GB         | ChatML            |
| **Classifier** | `mlx-community/granite-3.3-8b-instruct-4bit`      | 8B         | 4-bit             | \~4.3 GB         | Granite           |
| **Classifier** | `lmstudio-community/Qwen3-4B-Instruct-2507-MLX-4bit` | 4B      | 4-bit             | \~2.3 GB         | ChatML            |
| **Verifier**   | `mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit`  | 7B         | 4-bit             | \~4.4 GB         | Reasoning ChatML  |
| **Verifier**   | `mlx-community/DeepSeek-R1-Distill-Qwen-7B-8bit`  | 7B         | 8-bit             | \~7.8 GB         | Reasoning ChatML  |
| **Verifier**   | `mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit` | 8B         | 4-bit             | \~4.9 GB         | Reasoning Llama-3 |

#### Any platform (GGUF)

| Role           | Hugging Face Repository (GGUF)                    | Parameters | Precision / Quant | Memory Footprint | Embedded Template |
| -------------- | ------------------------------------------------- | ---------- | ----------------- | ---------------- | ----------------- |
| **Reviewer**   | `unsloth/Seed-Coder-8B-Instruct-GGUF`             | 8B         | Q4_K_S            | \~4.8 GB         | not recorded      |
| **Reviewer**   | `bartowski/Llama-3.2-3B-Instruct-GGUF`            | 3B         | Q4_K_S            | \~1.9 GB         | not recorded      |
| **Classifier** | `lmstudio-community/Qwen2.5-Coder-14B-Instruct-GGUF` | 14B     | Q4_K_M            | \~8.4 GB         | ChatML            |

The DeepSeek verifier builds above are listed from their MLX repositories. Of the harness's verifier configs, the two DeepSeek-Qwen ones (`verifier-mlx-...`) were measured on MLX builds and the DeepSeek-Llama one (`verifier-gguf-deepseek-llama-8b`) on a GGUF build, with mechanics checks only and no recorded quant. No GGUF verifier has a quality baseline, so on a non-Apple machine a verifier needs measuring before it is trusted.

### Quick Verification Test

To confirm that a downloaded Instruct model terminates correctly when tested via Python, load the model with its native chat template applied using this script:

```python
from mlx_lm import load, generate

# Ensure you use the '-Instruct' version!
repo_id = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
model, tokenizer = load(repo_id)

messages = [
    {"role": "system", "content": "You are a code reviewer. Reply with one concise paragraph."},
    {"role": "user", "content": "Review this function:\ndef add(a, b): return a + b"}
]

# Applies the embedded ChatML template and stop tokens
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

response = generate(
    model,
    tokenizer,
    prompt=prompt,
    max_tokens=512,
    verbose=False
)

print(response)
```
