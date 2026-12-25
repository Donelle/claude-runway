# Flows

Sequence diagrams of six paths through the toolkit. A solid arrow is a call and a dashed arrow is a reply. Not every error path is drawn. The parts are described in [MCP servers](servers.md), [Hooks](hooks.md) and [Storage](storage.md), and the reasons behind the behaviour in [Design decisions](design-decisions.md).

## A Bash call through the compression hook

Claude Code runs the command first, then starts the hook on the result.

```mermaid
sequenceDiagram
    participant C as Claude Code
    participant B as Bash
    participant H as compress_output.py
    participant M as LM Studio
    participant L as Session ledger

    C->>B: run the command
    B-->>C: stdout and stderr
    C->>H: PostToolUse event on stdin
    alt the command needs exact output
        H-->>C: nothing, the output stays
    else the output is under the threshold
        H-->>C: nothing, the output stays
    else large output
        opt no model is pinned
            H->>M: which models are loaded?
            M-->>H: model id
        end
        loop each chunk
            H->>M: summarize the chunk
            M-->>H: chunk summary
        end
        opt more than one chunk
            H->>M: combine the chunk summaries
            M-->>H: one summary
        end
        alt compression failed
            H-->>C: a note saying why, the output stays
        else compressed
            opt savings tracking is on
                H->>L: append one event
            end
            H-->>C: updatedToolOutput, the summary replaces the output
        end
    end
```

Code: [compress_output.py](../../hooks/compress_output.py), [local_compress_lib.py](../../libs/local_compress_lib.py).

## compress_file and the savings envelope

The server reads the file itself, so for a large file only the summary reaches Claude's context. Claude Code does not give the server the session id, so it hands the savings figures to the hook in a JSON envelope.

```mermaid
sequenceDiagram
    participant C as Claude Code
    participant S as local-compress server
    participant M as LM Studio
    participant H as compress_output.py
    participant L as Session ledger
    participant E as session_end_savings.py
    participant D as savings.db

    C->>S: compress_file with a path
    S->>S: read and decode the file
    opt the file is not under skip_if_under_chars
        S->>M: summarize the chunks and combine them
        M-->>S: summary
    end
    alt tracking is on in the server and the file was compressed
        S-->>C: envelope holding compressed_text and metrics
    else
        S-->>C: plain text
    end
    C->>H: PostToolUse event on stdin
    alt the result is an envelope
        opt tracking is on in the shell
            H->>L: append one event
        end
        H-->>C: updatedToolOutput, only compressed_text
    else
        H-->>C: nothing, the result stays
    end
    Note over C,D: later, when the session ends
    C->>E: SessionEnd event
    opt tracking is on in the shell
        E->>L: read the events
        E->>D: write the session totals
    end
```

With a `focus` that asks for something specific, the server first asks the model which chunks are relevant and summarizes only those.

A plain result that happens to have the exact shape of an envelope is wrapped in one with no figures, so the hook gives back the text unchanged and records nothing.

Code: [compress_mcp_server.py](../../mcpservers/compress_mcp_server.py), [savings_envelope_lib.py](../../libs/savings_envelope_lib.py), [compress_output.py](../../hooks/compress_output.py), [session_end_savings.py](../../hooks/session_end_savings.py).

## sync_repo with the manifest lock

```mermaid
sequenceDiagram
    participant C as Claude Code
    participant S as codebase-indexer server
    participant F as Repository and manifest
    participant Q as Qdrant

    C->>S: cb_indexer_sync_repo with the repo path
    S->>Q: if the collection exists, did the indexer create it?
    Note over S,Q: a collection it did not create is refused
    S->>F: take the manifest lock without waiting
    alt another run holds the lock
        S-->>C: error, nothing deleted or indexed
    else lock taken
        S->>F: read the manifest
        S->>F: hash every file in scope
        opt the manifest lists files
            S->>Q: does the collection still hold file chunks?
            Note over S,Q: if it should and does not, the run stops with an error
        end
        alt nothing changed and nothing was removed
            Note over S: the result is "No changes"
        else
            S->>S: load the embedding model and read its token window
            S->>F: chunk the changed files
            opt the collection exists
                S->>Q: check the collection and its embedding model
                S->>Q: delete old chunks, except for files that failed to chunk
            end
            S->>S: embed the new chunks
            S->>Q: store them in batches
            S->>F: save the manifest, temp file then rename
        end
        S->>F: release the lock
        S-->>C: result
    end
```

Without a usable manifest every file counts as changed, and on an existing collection the run also deletes the chunks of files that no longer exist on disk.

Code: [codebase_indexer_mcp_server.py](../../mcpservers/codebase_indexer_mcp_server.py), [sync_manifest_lib.py](../../libs/sync_manifest_lib.py).

## remember and recall with event logging

Event logging is on unless `CLAUDE_RUNWAY_TRACK_MEMORY_EVENTS` turns it off.

```mermaid
sequenceDiagram
    participant C as Claude Code
    participant S as memory-bank server
    participant Q as Qdrant
    participant M as metrics.db
    participant E as memory-events.db

    C->>S: remember with summary, description and kind
    opt logging is on
        S->>M: count one remember call
    end
    S->>Q: create the collection and indexes if missing
    S->>S: embed the summary only
    S->>Q: upsert the point with pending set to true
    S->>Q: set created_at and pending to false
    opt logging is on
        S->>E: one remember row
    end
    S-->>C: the new id

    C->>S: recall with a query
    opt logging is on
        S->>M: count one recall call
    end
    S->>S: embed the query
    S->>Q: search the memories in scope
    Q-->>S: candidates
    S->>S: re-rank by similarity times weight
    opt logging is on and there are hits
        S->>E: one recall row per hit
    end
    S-->>C: results as JSON
```

The default scope is this project's memories, the general ones, and the shared memories of followed projects. Neither database holds the text of a memory.

Code: [memory_bank_mcp_server.py](../../mcpservers/memory_bank_mcp_server.py), [memory_bank_lib.py](../../libs/memory_bank_lib.py), [memory_events_lib.py](../../libs/memory_events_lib.py).

## cr-compact and cr-resume

`/cr-compact` saves a conversation, and `/cr-resume` restores it in a new session. Both are [skills](../session-continuity.md): instructions that Claude follows.

```mermaid
sequenceDiagram
    actor U as You
    participant C as Claude Code
    participant S as compact server
    participant M as LM Studio
    participant Q as Qdrant

    U->>C: /cr-compact
    C->>C: write a structured summary
    C->>S: compact_store with summary, project, date and label
    S->>M: compress, keeping identifiers and sections
    alt a shorter text comes back
        M-->>S: shorter text
    else LM Studio cannot be used, or the summary is already small
        Note over S: the summary is kept as given
    end
    S->>S: embed the text
    S->>Q: upsert, with an id from project, label and date
    S-->>C: Stored compact in the project's collection

    U->>C: /clear, then /cr-resume
    C->>S: compact_find with the project and an optional query
    S->>S: embed the query, if there is one
    S->>Q: read or search this project's compacts
    Q-->>S: entries
    S-->>C: newest first, or by relevance with a query
    opt more than one entry
        C->>U: which one?
        U-->>C: your choice
    end
    C-->>U: the restored summary
    C->>C: read up to five files that the summary names
```

When nothing is found, the skill says so, and offers other projects that have compacts if `compact_find` lists them. The `compact` tools are in the compression hook's matcher, so their replies pass through [compress_output.py](hooks.md#compress_outputpy) too.

Code: [cr-compact](../../skills/cr-compact/SKILL.md), [cr-resume](../../skills/cr-resume/SKILL.md), [compact_mcp_server.py](../../mcpservers/compact_mcp_server.py).

## A codebase-reviewer run

One `review` call. The `type` decides which stages run: `understand` runs only the understand stage, `reasoning` stops after the reasoning stage, `verifier` adds grounding and verification, and `classifier` adds classification. Every type but `understand` runs the understand stage first when a reviewer for it is active.

```mermaid
sequenceDiagram
    participant C as Claude Code
    participant S as codebase-reviewer server
    participant G as git
    participant M as LM Studio
    participant D as SQLite
    participant L as Session ledger

    C->>S: review with type and params
    S->>S: read the settings and the reviewers file
    S->>G: resolve head_ref to one commit and diff against base_ref
    G-->>S: diff
    opt an active reviewer has tools
        S->>M: does each such reviewer's model report tool_use? (before any model is loaded)
    end
    opt verifier or classifier type, without a findings file
        S->>M: before any stage, are their resident models loaded?
    end
    Note over S,M: every type, each stage first checks that its resident models are loaded
    opt an understand reviewer is active and no understanding_file was given
        loop each group of files, each of four questions
            S->>M: what did it do before, now, was it intended, who relied on it
            M-->>S: tool calls, then record_answer
            S->>G: run the lookup tool and check each citation
        end
        S->>D: write understanding_items, and the debug file next to the database
    end
    loop each reasoning reviewer
        S->>M: review the diff chunk by chunk
        M-->>S: findings
        opt the reply calls a tool
            S->>G: run the lookup tool at the same commits
            S->>M: ask again with the result, until it answers or hits maxToolCalls
        end
    end
    opt verifier or classifier type
        S->>G: read the cited files at the same commit
        S->>S: drop findings whose quoted code is not there
        loop each verifier
            S->>M: confirm or reject each finding
            M-->>S: verdicts
        end
    end
    opt classifier type
        loop each classifier
            S->>M: how likely does each finding fit each rubric entry?
            M-->>S: probabilities
        end
    end
    S->>D: record the run in codebase-reviewer.db and metrics.db
    opt savings tracking is on and a session is found
        S->>L: append one event
    end
    S-->>C: the findings as text
```

- A resident model is one whose reviewers are not `loadOnDemand`. If it is not loaded in LM Studio, the review ends with an `Error:` before that stage sends a request.
- Within a stage, up to `MAX_REVIEWERS` reviewers run at once. A `loadOnDemand` model is loaded before its group runs and unloaded afterwards, unless the next stage uses it.
- A reviewer with `tools` needs a model that reports `tool_use`: the check runs before any model is loaded, and a model that does not report it ends the run as refused. A verifier with `tools` calls them the same way a reasoning reviewer does.
- With a findings file the stages before the type's own are skipped, and no savings event is written.
- A failed understand stage does not stop the review: the result's first line says so. The reasoning reviewers are shown its differences as claims to check; the verifiers are shown only the lines and quotes it cited and the lines its searches found.
- With `REVIEW_OUTPUT_DIR` set, the structured results are also saved there.

Code: [codebase_reviewer_mcp_server.py](../../mcpservers/codebase_reviewer_mcp_server.py), [reviewer_orchestrator_lib.py](../../libs/reviewer_orchestrator_lib.py), [reviewer_scheduler_lib.py](../../libs/reviewer_scheduler_lib.py), [reviewer_db_lib.py](../../libs/reviewer_db_lib.py).
