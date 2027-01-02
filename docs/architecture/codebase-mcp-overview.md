# MCP overview: how a review works from end to end

This page follows one code review from the model that asks for it to the tools the reviewer models use, and then shows how the harness does the same thing inside a container. Settings are in [Codebase reviewer](../codebase-reviewer.md). The other MCP servers are in [MCP servers](servers.md).

## The one idea to hold on to

There are **two models** and **two separate connections**. MCP is only used on the first.

```mermaid
flowchart LR
    C["Calling model<br/>(Claude Code, or Pi in the harness)"] -- "MCP: review(...)" --> S["codebase-reviewer server"]
    S -- "LM Studio chat request<br/>with a tools list" --> R["Reviewer model"]
    R -- "findings, or a tool call" --> S
    S -- "runs the tool call" --> G[("The repository (git)")]
```

| Who | What it is | What it can call |
|---|---|---|
| Calling model | The model that wants a review. In real use, Claude in Claude Code. In the harness, a local model driven by Pi. | The reviewer server's MCP tools, beside its own agent's tools. |
| `codebase-reviewer` server | A Python process. It is the only part that talks to both models. | LM Studio, git, SQLite. |
| Reviewer model | A local model in LM Studio, named in the reviewers file. There can be several. | Only the tools listed in the request the server sends it. It never speaks MCP. |

## Connection 1: the calling model and the server

The server is an MCP server, started by whatever runs the calling model:

- **In real use**, `init --codebase-reviewer` writes a `codebase-reviewer` block into the project's `.mcp.json`, and Claude Code starts the server from it.
- **In the harness**, the driver writes Pi's `mcp.json`, and Pi starts the server inside its container.

It has three MCP tools:

| MCP tool | What it does |
|---|---|
| `list_reviewers` | Validates the setup and shows what a review would run. |
| `review` | Runs a review of one `type`: `understand`, `reasoning`, `verifier` or `classifier`. |
| `review_report` | Reads the database of past runs. |

The calling model sends `review` a type and parameters (the repository, the refs and so on). It gets back the findings as text. The diff, the reviewers' prompts and their tool lookups stay on the server's side.

## Connection 2: the server and the reviewer models

For each piece of work (a chunk of the diff, or one finding to check) the server sends LM Studio an ordinary chat request. This is LM Studio's OpenAI-style API, not MCP.

```json
{
  "model": "<the reviewer's model>",
  "messages": [
    { "role": "system", "content": "<the reviewer's instructions, and a ## Tools section>" },
    { "role": "user", "content": "<the diff chunk>" }
  ],
  "tools": [
    { "type": "function", "function": { "name": "mcp__codebase-reviewer__grep", "description": "...", "parameters": { } } }
  ]
}
```

The `tools` list is how a reviewer model learns that a tool exists. There is nothing to connect to: the definition is text inside the request.

## What happens in one `review` call

```mermaid
sequenceDiagram
    participant C as Calling model
    participant S as Reviewer server
    participant M as Reviewer model (LM Studio)
    participant G as git

    C->>S: review(type, params), over MCP
    S->>S: read the settings and the reviewers file
    S->>G: diff base_ref against head_ref
    G-->>S: diff
    loop each chunk of the diff
        S->>M: instructions + chunk + tools list
        loop while the reply is a tool call
            M-->>S: call mcp__codebase-reviewer__grep("...")
            S->>G: run it, read-only, at the pinned commit
            G-->>S: matching lines
            S->>M: the same conversation + the result
        end
        M-->>S: findings
    end
    S-->>C: the findings as text, over MCP
```

A full review runs up to five stages, and `type` says how far it goes:

| Stage | What it does | Sends tools |
|---|---|---|
| Understand | Answers what the change did, when an understand reviewer is active. | Yes |
| Reasoning | Finds defects, chunk by chunk. | Yes |
| Grounding | The server itself drops findings whose quoted code is not in the files. | No model |
| Verify | Confirms or rejects each finding. | Yes |
| Classify | Grades findings against the rubric. | No |

Each run is recorded in `codebase-reviewer.db`, with a summary event in `metrics.db`. [Flows](flows.md#a-codebase-reviewer-run) has the full diagram with model loading and recording.

## Tools

### Definition and executor

A **definition** is the text a model is shown: name, description, arguments. The **executor** is the code that runs a call. They live in different files, and a model can be shown a tool the executor cannot run.

| Piece | File |
|---|---|
| Definitions of the server's own tools | [runway_defaults.py](../../libs/runway_defaults.py) |
| The call-and-answer loop | [reviewer_native_tools_lib.py](../../libs/reviewer_native_tools_lib.py) |
| Executor | [reviewer_tools_lib.py](../../libs/reviewer_tools_lib.py) |
| `record_answer`, where the understand stage saves answers | [reviewer_answers_lib.py](../../libs/reviewer_answers_lib.py) |

### The internal tools

These belong to the reviewer server. The executor runs them, read-only, and none reads code as a programming language.

Each name a model sees starts with `mcp__codebase-reviewer__`, as in `mcp__codebase-reviewer__grep`, so a user's own tool does not clash with one. **The name looks like an MCP tool, but these are not served over MCP**: the server's MCP tools are only `list_reviewers`, `review` and `review_report`. The tables here leave the prefix out.

| Tool | What it returns |
|---|---|
| `read_file` | Numbered lines of a tracked file, before or after the change. |
| `grep` | Lines matching a pattern, before or after the change. |
| `list_changes` | Every file the change added, deleted, renamed or edited. |
| `compare` | The old and new version of a file or range. |
| `find_mentions` | Every line holding a given text, before and after. |
| `history` | The commits that last touched some lines. |

`record_answer` is a seventh, offered only by the understand stage. It saves an answer and checks that its citations exist; the executor does not run it.

### One call, step by step

1. The reply holds a tool call: a name and arguments.
2. The session checks the call limit (`maxToolCalls`, default 5) and that the name is on this conversation's menu.
3. The executor runs it. A bad argument, an unknown name or a failed lookup becomes error text, never a crash. A call refused before anything was looked up does not count towards the limit, up to `maxToolCalls` of them in a conversation.
4. The result is added to the conversation under the call's id, cut to fit the share of the context kept for results (`contextShare`, default 0.25).
5. The request goes again. When calls or room run out, the next request has no `tools` and says to answer now.

### Which tools a reviewer is shown

- Every reasoning, verifier and understand reviewer is shown the internal tools. A reviewers file does not name them.
- Its `tools` adds the user's own, each a full definition: `name`, `description` and `parameters`. Only the shape is checked, and a name an internal tool uses is refused.
- A call is a call: the model decides, and a call on the menu goes to the executor while there are calls left. The session answers two kinds itself: arguments that are not a JSON object, and, for an internal tool, a `path` that names a source. The executor has no code for a user's tool, so it answers `unknown tool`.
- Each understand step offers its own short list of internal tools, plus the user's tools and `record_answer`.
- The classifier sends no tools.
- Whether a model can call tools is checked by whoever chooses it, not by a run. No skill in this repository checks it.

`review` is not shown to reviewer models. It reaches the calling model over MCP.

The reviewer is for anyone who writes a reviewers file. The harness is its only caller at present, so check that a behaviour serves that person and not only the harness.

## In the harness

The harness measures the reviewer with real models. It takes the same two connections and puts them inside a throwaway Docker container.

```mermaid
flowchart LR
    O["orchestrate.py<br/>(on the host)"] -- "one container per reviewer and stage" --> P
    subgraph container ["Docker container"]
        P["Pi + calling model"] -- MCP --> S["reviewer server"]
        P --> Y["relay"]
        S --> Y
    end
    Y --> L["LM Studio (on the host)"]
    S --> D[("harness database<br/>and results file")]
```

### With and without the harness

**Without the harness**, there are two steps:

1. Claude is given `list_reviewers`, `review` and `review_report` through `.mcp.json`, and calls `review` once.
2. The server runs every stage and every reviewer inside that one call.

**With the harness**, a script splits the same work into many small sessions, one for each reviewer in each stage. The script never calls `review` itself. It starts Pi and tells the model inside what to call.

```mermaid
sequenceDiagram
    participant O as Harness orchestrator (script)
    participant P as Calling model in Pi (container)
    participant S as Reviewer server (same container)
    participant L as LM Studio

    O->>O: read the config (stages, reviewers, changes)
    loop each stage, in order
        O->>L: load this stage's models, unload the ones it does not use
        loop each reviewer of the stage
            O->>P: start a container with a one-reviewer file and a prompt
            Note over P,L: the calling model also runs in LM Studio
            P->>S: review(type, params), over MCP
            S->>L: chat requests to the reviewer model, with tools
            L-->>S: tool calls, then findings
            S-->>P: findings as text
            S-->>O: results file
        end
        O->>O: combine the results into a file for the next stage
    end
```

In order:

1. [orchestrate.py](../../harness/orchestrator/orchestrate.py) reads a config from [configs/](../../harness/live-tests/configs/). The config says which stages run and which reviewers each has.
2. Before each stage, it loads that stage's models into LM Studio and unloads the ones the stage does not use. A model whose reviewers have finished is unloaded while the others go on, unless the next stage uses it. The calling model stays loaded. Models that do not all fit are loaded in rounds.
3. For one reviewer in one stage, [pi_driver.py](../../harness/pi/pi_driver.py) starts a Pi container, through [pi_session_lib.py](../../libs/pi_session_lib.py), which runs the session. It gets a reviewers file holding **only that reviewer**, and a prompt that says to call `review` with one `type` and its parameters.
4. The calling model in Pi reads the prompt and calls `review` over MCP.
5. The reviewer server in the container sends the requests to the reviewer model. That model is not inside the container: it runs in LM Studio on the host.
6. When every reviewer of a stage is done, the orchestrator combines their results and passes them to the next stage as a file.

All of this repeats for each change and each run in the config. A judge model then reads the finished run and reports which known defects were found (`orchestrate.py judge`).

### Two things called "orchestrator"

| Name | Where | What it orders |
|---|---|---|
| The session orchestrator | [codebase_reviewer_pipeline_lib.py](../../libs/codebase_reviewer_pipeline_lib.py) and the libraries beside it ([how it works](codebase-reviewer-orchestrator.md)), run by the harness's `orchestrate.py` | Containers: one for each reviewer and stage. |
| The server's orchestrator | [reviewer_orchestrator_lib.py](../../libs/reviewer_orchestrator_lib.py) | The stages inside a single `review` call. |

### Inside the container

- Pi is given its own read-only tools (`read`, `grep`, `find`, `ls`) and every MCP tool of the reviewer server. Pi's `grep` and the reviewer's `grep` are different tools.
- The reviewer server is the only MCP server the container has, unless the config adds more.
- [pi_relay.py](../../libs/pi_relay.py) stands between the container and LM Studio. It records each request and reply, and stops a reply that goes in circles.

### Giving the calling model more MCP servers

A config adds them with `agents.pi.mcpServers`: see [More MCP servers for the calling model](../../harness/live-tests/README.md#more-mcp-servers-for-the-calling-model). How it works:

- Pi starts only the servers in the `mcp.json` a session is given (`mcp_file` in [pi_session_lib.py](../../libs/pi_session_lib.py)).
- A server's tools are offered only if Pi's `--tools` argument lists `mcp__<server>__*` (`pi_arguments` in the same file). Registering the server is not enough. Its `exposure` has to be `direct` as well. A session writes all three for each server.
- The [container image](../../harness/pi/Dockerfile) holds Node 24, git, ripgrep and a Python 3.12 environment with `mcp[cli]`, `openai` and `requests`. Of this repository only `libs/` and `mcpservers/` are mounted.
- The container has a network, so a server in it can reach services outside it.
- Pi says nothing about a server that did not start. The session's record of requests shows which tools the model was offered, and the run report names a server that never had one among them.
- The calling model calls a tool only if its prompt asks for it, and the caller prompts ask for `review` alone.

See the [orchestrator](codebase-reviewer-orchestrator.md) and [Pi driver](../../harness/pi/README.md) pages.

## Where the code is

| Part | File |
|---|---|
| MCP server | [codebase_reviewer_mcp_server.py](../../mcpservers/codebase_reviewer_mcp_server.py) |
| Reviewers file | [codebase_reviewer_config_lib.py](../../libs/codebase_reviewer_config_lib.py) |
| Order of the stages | [reviewer_orchestrator_lib.py](../../libs/reviewer_orchestrator_lib.py) |
| Model loading and scheduling | [reviewer_scheduler_lib.py](../../libs/reviewer_scheduler_lib.py) |
| Understand, reasoning, verify | [reviewer_understand_lib.py](../../libs/reviewer_understand_lib.py), [reasoning_reviewer_lib.py](../../libs/reasoning_reviewer_lib.py), [verifier_reviewer_lib.py](../../libs/verifier_reviewer_lib.py) |
| Database | [reviewer_db_lib.py](../../libs/reviewer_db_lib.py) |
