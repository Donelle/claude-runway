# Design decisions

Why the toolkit behaves as it does. Each entry gives the reason and links the place it comes from. The paths through the code are drawn in [Flows](flows.md).

## The next Edit decides what the hook compresses

The test for a tool in the compression hook's matcher is whether Claude uses its raw output as the exact basis for a following `Edit`. Running locally is not the test. `Bash`, `Grep` and `Glob` output is read for gist or lookup, so a lossy summary is safe. `Read` output is edited from, so it is left out.

Source: [compress_output.py](../../hooks/compress_output.py), [Skills and hooks](../skills-and-hooks.md#the-hooks-this-toolkit-ships).

## Exact-output Bash commands are skipped whatever their size

Bash output is not one kind of thing: a build log can be skimmed, a commit hash cannot. A size threshold sees only length, and the dangerous outputs are often small ones, so the hook reads the command instead.

Source: [Exactness-critical commands](../skills-and-hooks.md#exactness-critical-commands-bash-only).

## Every hook fails open

A hook that cannot do its job leaves Claude Code's behaviour as it was. The compression hook runs after the tool, so losing the real output to a failed compression would be worse than leaving it alone. This differs from choosing a model, where the toolkit reports an error rather than guessing.

Source: [compress_output.py](../../hooks/compress_output.py), [Hooks](hooks.md).

## Summaries are checked, not only prompted

A local model cannot be prompted into keeping everything. Asking it to keep a test run's totals line also made it list every passing test. So the code compares the summary with the source and restores a dropped totals line, and identifiers when asked to.

Source: [local_compress_lib.py](../../libs/local_compress_lib.py).

## Savings are counted in characters, not tokens

A character count is exact. A token count depends on the model's vocabulary, which is not public, and the earlier estimate of characters divided by 3.5 was about 29% low.

Source: [Savings tracker](../savings-tracker.md), [savings_ledger.py](../../libs/savings_ledger.py).

## The savings figures travel in a JSON envelope

Claude Code gives the session id to hooks and not to the `local-compress` server. The server puts the figures next to the text in a JSON envelope. The hook accepts only that exact shape, parsed as JSON, so ordinary tool output is left alone.

Source: [savings_envelope_lib.py](../../libs/savings_envelope_lib.py), [compress_mcp_server.py](../../mcpservers/compress_mcp_server.py).

## One memory-bank collection for all projects

The code index has one collection per project. The memory bank has one for all of them, so `recall` can return this project's memories and the general ones without a separate cross-repo step. The cost is that every project has to use the same embedding model for it.

Source: [Why a separate collection, not per-project](../memory-bank.md#why-a-separate-collection-not-per-project).

## Events are appended, never counted in place

Several processes can write at once, and reading a counter, adding to it and writing it back can lose updates. The event logs insert one row per event and add them up when read.

Source: [memory_events_lib.py](../../libs/memory_events_lib.py), [Shared metrics store](../metrics.md).

## The disposable cache has its own file

`cache.db` holds only what can be rebuilt. Keeping it apart from `savings.db` means that deleting it to clear a stuck cache cannot delete savings history.

Source: [cache_db.py](../../libs/cache_db.py).

## A second sync is refused, not queued

The manifest is written through a temp file and a rename, so a reader never sees half of it. That does not stop a slow run from replacing newer chunks with older ones, so a lock lets one run at a time work on a checkout. A second run gets an error at once instead of waiting behind a long embedding run.

Source: [sync_manifest_lib.py](../../libs/sync_manifest_lib.py).

## Sync chunks files before it deletes anything

If old chunks were deleted first and a file then failed to chunk, that file would have nothing searchable. Chunking first means that a file which fails to chunk keeps its old chunks. A file which chunks without error to nothing, such as an emptied one, has its old chunks deleted and none stored.

Source: [codebase_indexer_mcp_server.py](../../mcpservers/codebase_indexer_mcp_server.py).

## Chunks are cut to the embedding model's window

The embedding model reads only the first tokens of a text, so each chunk is cut to fit, with no per-file cap. The cost is more chunks, slower indexing and bigger collections.

Source: [Known limitations](../known-limitations.md).

## The review loop keeps the order, a policy only chooses

In the codebase reviewer a policy picks the next step and a loop refuses a step that is out of order, such as verifying a finding that was not grounded. The invariants therefore hold whichever policy is used.

Source: [How a review runs](../codebase-reviewer.md#how-a-review-runs-steps-a-policy-and-the-loop), [reviewer_orchestrator_lib.py](../../libs/reviewer_orchestrator_lib.py).

## Two understand reviewers both run, and their answers are merged without a model

A second understand reviewer could have run only when the first failed. It always runs instead, because a weak model's wrong answer looks like any other answer: a fallback would cover a failure and challenge nothing. The merge asks no model which differences are the same, it compares the lines their answers cite, so it reads no language and costs nothing. It marks what the two do not share and drops no checked answer. No measure of which answers are wrong existed when this was chosen, so the rule does not prefer either reviewer.

Source: [Two reviewers](../codebase-reviewer.md#two-reviewers), [reviewer_understand_merge_lib.py](../../libs/reviewer_understand_merge_lib.py).

## The understand stage's answers are stored in the database, its prompts and replies are not pruned

Every other stage keeps model-written text out of the codebase-reviewer's database. The understand stage's saved answers (their text and citations) are the exception, in the `understanding_items` table, because a person and the later stages compare them. Its full prompts, raw replies and tool results go to a debug file for each run that no pruning touches, since they are the way to find out why a model answered as it did.

Source: [Understanding a change](../codebase-reviewer.md#understanding-a-change), [reviewer_understand_lib.py](../../libs/reviewer_understand_lib.py), [reviewer_db_lib.py](../../libs/reviewer_db_lib.py).
