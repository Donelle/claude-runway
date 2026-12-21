# Glossary

Short definitions of the terms used in the code and docs. Each links to the page that explains it. For how the parts fit together, see the [overview](overview.md).

## Storage and search

| Term | Meaning |
|---|---|
| Chunk | A piece of a file, cut to fit the embedding model's token window and stored as one point. See [Installation](../installation.md). |
| Collection | A named set of points in Qdrant. The codebase index and the compacts get one per project; the memory bank shares one. See [overview](overview.md#where-data-lives). |
| Embedding model | The model that turns text into a vector so that it can be searched by meaning. A collection can only be searched with the model that filled it. See [Known limitations](../known-limitations.md). |
| Manifest | `.qdrant_index_manifest.json` in an indexed repository: what has been indexed, so that `cb_indexer_sync_repo` re-embeds only what changed. One indexing run uses it at a time. See [Installation](../installation.md). |
| Ownership mark | Metadata the codebase-indexer puts on a collection it creates. It writes only into collections it created and refuses any other. See [Known limitations](../known-limitations.md). |
| Point | One record in a collection: a vector plus a payload with the text and its metadata. |
| Token window | The number of tokens an embedding model reads from one text. It ignores the rest. See [Known limitations](../known-limitations.md). |

## Memory and compacts

| Term | Meaning |
|---|---|
| Compact | A structured summary of a conversation, stored so that a later session can restore it. See [Session continuity](../session-continuity.md). |
| Follow | A setting that adds another project's shared memories to this project's default `recall`. See [sharing a memory](../memory-bank.md#sharing-a-memory-with-related-repos). |
| General memory | A memory that applies to every project. See [Memory bank](../memory-bank.md#using-it). |
| Memory | One entry stored by `remember`, such as a lesson or a decision. Its summary is what gets searched. See [Memory bank](../memory-bank.md#using-it). |
| Shared memory | A memory that its project offers to the projects that follow it. See [sharing a memory](../memory-bank.md#sharing-a-memory-with-related-repos). |

## Claude Code

| Term | Meaning |
|---|---|
| Deferred tool | A tool that Claude Code lists by name and loads the schema of only when it is needed. See [measuring the fixed overhead](../../EVALUATION.md#step-a4-measure-the-fixed-overhead). |
| Hook | A script Claude Code runs on an event such as `PostToolUse`. See [Skills and hooks](../skills-and-hooks.md#the-hooks-this-toolkit-ships). |
| Matcher | The pattern that selects which tools a hook runs for. See [Skills and hooks](../skills-and-hooks.md). |
| MCP server | A program that offers tools to Claude Code over the Model Context Protocol. See [overview](overview.md#mcp-servers). |
| Skill | A Markdown file of instructions run as a slash command. See [the shipped skills](../skills-and-hooks.md#the-skills-this-toolkit-ships). |

## Compression and savings

| Term | Meaning |
|---|---|
| Credited event | A compression whose saving counts toward the savings totals. A `fetch_url` result is logged but not credited, because what `WebFetch` would have returned is not observed. See [Savings tracker](../savings-tracker.md). |
| Envelope | The JSON that `local-compress` returns instead of plain text when savings tracking is on and it compressed something: the compressed text plus its size figures. The hook unwraps it. See [Savings tracker](../savings-tracker.md). |
| Exactness-critical command | A Bash command whose output must stay byte-exact, so the hook leaves it uncompressed. See [the list](../skills-and-hooks.md#exactness-critical-commands-bash-only). |
| Fail open | When a hook cannot do its job, it leaves Claude Code's behaviour as it was instead of blocking. See [Skills and hooks](../skills-and-hooks.md). |
| Savings ledger | The per-session file of compression events, rolled into `savings.db` when the session ends. See [Savings tracker](../savings-tracker.md). |

## Codebase reviewer

| Term | Meaning |
|---|---|
| Grounding | The check that the code a finding quotes is really in the file; a finding that fails it is dropped. See [Verifying findings](../codebase-reviewer.md#verifying-findings). |
| Rubric | Your list of problem definitions, each with a level, that findings are classified against. See [the reviewers file](../codebase-reviewer.md#the-reviewers-file). |
| Stage | One of the steps of a review: understand (answer what the change did), reasoning (raise findings), verifier (confirm or reject), classifier (match to the rubric). See [Scheduling](../codebase-reviewer.md#scheduling). |
| Understand stage | Answers four questions about a change (before, now, intended, relied on) by reading the repository, before any defect is looked for. See [Understanding a change](../codebase-reviewer.md#understanding-a-change). |
