# Codebase reviewer internals

How the `codebase-reviewer` is put together, and how its tools work. Settings and behaviour for a user are in [Codebase reviewer](../codebase-reviewer.md). The diagram of one run is in [Flows](flows.md#a-codebase-reviewer-run).

## Who it is for

The reviewer is a server for anyone who writes a reviewers file and asks for a review of their own change.

At present its only caller is the [harness](../../harness/README.md), which measures it with real models. Much of it grew while working out how to get small local models to do the job there. So before building on a behaviour, ask whether it serves a person with their own reviewers file and models, or only the harness.

## The pieces

| Piece | File | Job |
|---|---|---|
| Server | [codebase_reviewer_mcp_server.py](../../mcpservers/codebase_reviewer_mcp_server.py) | The MCP tools `list_reviewers`, `review` and `review_report`. |
| Reviewers file | [codebase_reviewer_config_lib.py](../../libs/codebase_reviewer_config_lib.py) | Reads and validates the file that `REVIEWERS_FILE` names. |
| Orchestrator | [reviewer_orchestrator_lib.py](../../libs/reviewer_orchestrator_lib.py) | Runs the stages of one review in order and owns the run's tool executor. |
| Stages | [reviewer_understand_lib.py](../../libs/reviewer_understand_lib.py), [reasoning_reviewer_lib.py](../../libs/reasoning_reviewer_lib.py), [verifier_reviewer_lib.py](../../libs/verifier_reviewer_lib.py) | Ask the models. |
| Tool conversation | [reviewer_native_tools_lib.py](../../libs/reviewer_native_tools_lib.py) | Runs the call-and-answer loop for one chunk or finding. |
| Tool executor | [reviewer_tools_lib.py](../../libs/reviewer_tools_lib.py) | Runs a tool call, read-only, at the pinned commits. |
| Saved answers | [reviewer_answers_lib.py](../../libs/reviewer_answers_lib.py) | `record_answer`, the understand stage's way to save an answer. |

## Two things that are easy to confuse

A **tool definition** is text: a name, a description and the arguments. It goes to the model in the request, so the model knows the tool exists.

The **executor** is code. It takes the name and arguments of a call and returns a result.

They are separate. A model can be shown a definition that the executor has no code for. The model, not the server, decides whether to call anything.

The server's own definitions are in [runway_defaults.py](../../libs/runway_defaults.py), shared so that the reviewers file check, the request and the executor use the same names.

## How one tool conversation goes

The stage makes the requests; `NativeToolSession` keeps the conversation. There is one session for each chunk or finding.

1. The request carries the tool definitions, and the system prompt gains a `## Tools` section made from the same definitions.
2. The model replies with an answer, or with tool calls.
3. For each call, the session checks the limits and that the name is on the session's menu, then asks the executor to run it.
4. The result goes back under the call's id, cut to fit the room kept for tool results, and the next request is made.
5. When the calls or the room are used up, the next request carries no tools and says to answer now.

Nothing raises: a bad argument, an unknown tool or a failed lookup comes back to the model as error text.

## Design rules

The owner's rules for the tools:

1. The internal tools are not named in a reviewers file. The models are always shown them.
2. `tools` in a reviewers file is for the user's own tools, each a full definition, shown beside the internal ones.
3. A call is a call. The model decides what to call, and no tool is a special case.
4. The config library checks the shape of a definition. It assumes nothing about what a tool does and holds no definitions.
5. Whether a model supports tools is checked higher up, by a skill. The libraries do not require it. No skill in this repository checks it yet.

Which reviewer is shown which tool is in [MCP overview](codebase-mcp-overview.md#which-tools-a-reviewer-is-shown).
