"""Defaults more than one part of the toolkit needs, written once so they are not retyped in every file."""

import os

# LM Studio's own default address for its OpenAI-compatible endpoint. The literal, with no environment lookup: the setup and
# upgrade code writes it into a generated .mcp.json and compares a project's config against it.
LMSTUDIO_URL_DEFAULT = "http://localhost:1234/v1"

# Qdrant's own default address, the fallback for every server, tool and generated config that reads QDRANT_URL.
QDRANT_URL_DEFAULT = "http://localhost:6333"

# The sentence-transformers model every Qdrant-writing server and the ingest CLI embed with unless EMBEDDING_MODEL says otherwise.
EMBEDDING_MODEL_DEFAULT = "sentence-transformers/all-MiniLM-L6-v2"

# The one Qdrant collection every project's memory-bank server shares (a collection name, not the server's `.mcp.json` key).
MEMORY_BANK_COLLECTION_DEFAULT = "memory-bank"

# The address a running process uses: CLAUDE_RUNWAY_LMSTUDIO_URL when set, else LMSTUDIO_URL_DEFAULT.
LMSTUDIO_URL = os.environ.get("CLAUDE_RUNWAY_LMSTUDIO_URL", LMSTUDIO_URL_DEFAULT)

# The environment variable that turns savings tracking on. Setup and upgrade write it into a generated .mcp.json; the
# ledger, doctor and upgrade read it back, so a spelling that differs in one place leaves tracking silently off.
TRACK_SAVINGS_ENV = "CLAUDE_RUNWAY_TRACK_SAVINGS"

# The environment variable that lists the repo IDs a memory-bank server also recalls from. Setup writes it into a generated
# .mcp.json and reads it back on a re-run; the memory-bank server reads it at start.
MEMORY_BANK_FOLLOW_REPOS_ENV = "MEMORY_BANK_FOLLOW_REPOS"

# File names setup, upgrade and doctor all open in a target project: its MCP server config and Claude Code settings (the
# latter lives under `.claude/`).
MCP_JSON_FILENAME = ".mcp.json"
SETTINGS_JSON_FILENAME = "settings.json"

# The top-level key of a `.mcp.json` that holds its servers. Setup and upgrade write it, doctor, the servers' docs and the
# harness's Pi config read it.
MCP_SERVERS_KEY = "mcpServers"

# The UTC timestamp format every ledger, metrics and event store writes ("2026-12-20T14:03:09Z"). It sorts as text, and
# metrics_lib checks a stored timestamp against it, so every writer must use this exact one.
UTC_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

# The names of the servers setup writes into a generated .mcp.json. They are the keys under mcpServers, the `mcp__<name>__`
# prefix of every tool, and the name each server gives itself, so setup, upgrade, doctor and the servers must agree.
LOCAL_COMPRESS_SERVER = "local-compress"
CODEBASE_INDEXER_SERVER = "codebase-indexer"
CODEBASE_REVIEWER_SERVER = "codebase-reviewer"

# The names of the review stages: the types a reviewers file and a harness config name, used by the review server's libraries and the harness.
STAGE_REASONING = "reasoning"
STAGE_UNDERSTAND = "understand"
STAGE_VERIFIER = "verifier"
STAGE_CLASSIFIER = "classifier"

# The codebase reviewer's own tools: what the server always shows a reviewer model. Each name carries an MCP-style prefix so a
# tool a user adds in a reviewers file does not clash with one; they are not served over MCP. The config library refuses a
# user's tool that takes one of these names, the session sends the definitions, and the executor runs them by name.
REVIEWER_TOOL_PREFIX = f"mcp__{CODEBASE_REVIEWER_SERVER}__"
REVIEWER_READ_FILE = f"{REVIEWER_TOOL_PREFIX}read_file"
REVIEWER_GREP = f"{REVIEWER_TOOL_PREFIX}grep"
REVIEWER_LIST_CHANGES = f"{REVIEWER_TOOL_PREFIX}list_changes"
REVIEWER_COMPARE = f"{REVIEWER_TOOL_PREFIX}compare"
REVIEWER_FIND_MENTIONS = f"{REVIEWER_TOOL_PREFIX}find_mentions"
REVIEWER_HISTORY = f"{REVIEWER_TOOL_PREFIX}history"
# The understand stage's way to save an answer. The executor does not run it (`reviewer_answers_lib`).
REVIEWER_RECORD_ANSWER = f"{REVIEWER_TOOL_PREFIX}record_answer"
# What a lookup whose arguments cannot be used is refused for: the executor says it and the tool loop records it.
REVIEWER_BAD_ARGUMENTS = "arguments"
# What a `record_answer` call answers, and the most differences of a change one conversation lists.
REVIEWER_QUESTIONS = ("before", "now", "intended", "relied_on")
REVIEWER_MAX_DIFFERENCES = 8

# The definitions of the tools the executor runs, by name, in the order a model is shown them.
REVIEWER_TOOL_DEFINITIONS = {
    definition["name"]: definition
    for definition in (
        {
            "name": REVIEWER_READ_FILE,
            "description": (
                "Read a file of the repository as it is at the commit under review, or with version 'before' as it was before the "
                "change (a file the change deleted can only be read that way). Returns numbered lines (400 at most per call; "
                "call again with a later start_line to read on). Call it when the answer depends on code you were not shown: what a "
                "function you see called really does, what a caller passes in, or whether a check is made elsewhere."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path of a tracked file, relative to the repository root."},
                    "start_line": {"type": "integer", "description": "First line to return (1-based). Default 1."},
                    "end_line": {"type": "integer", "description": "Last line to return. Default: 400 lines from start_line."},
                    "version": {
                        "type": "string",
                        "enum": ["before", "after"],
                        "description": "'after' (default): the code as the change left it. 'before': the code as it was before the change.",
                    },
                },
                "required": ["path"],
            },
        },
        {
            "name": REVIEWER_GREP,
            "description": (
                "Search the repository at the commit under review (or with version 'before', as it was before the change) with a "
                "Perl-compatible regular expression. Returns matching lines as path:line:text (50 at most). Call it to find where "
                "something is defined, called or checked, and before you say that something does not exist."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Perl-compatible regular expression, such as \\bname\\b."},
                    "path_glob": {"type": "string", "description": "Only search paths matching this glob, such as libs/*.py."},
                    "version": {
                        "type": "string",
                        "enum": ["before", "after"],
                        "description": "'after' (default): the code as the change left it. 'before': the code as it was before the change.",
                    },
                },
                "required": ["pattern"],
            },
        },
        {
            "name": REVIEWER_LIST_CHANGES,
            "description": (
                "List every file the change added, deleted, renamed or edited, with its line counts, and who still mentions each deleted "
                "or renamed file. Call it when you need to see the whole change and not only the part you were shown."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "name": REVIEWER_COMPARE,
            "description": (
                "Show the old and the new version of a file, or of some of its lines, labelled BEFORE and AFTER. Call it to see what "
                "the code did before the change and what it does now."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path of the file, relative to the repository root. The old or the new path of a renamed file."},
                    "start_line": {"type": "integer", "description": "First line of the range, as numbered after the change (before it, for a deleted file). Default 1."},
                    "end_line": {"type": "integer", "description": "Last line of the range. Default: the end of the file."},
                },
                "required": ["path"],
            },
        },
        {
            "name": REVIEWER_FIND_MENTIONS,
            "description": (
                "Find every line of the repository that holds an exact text, before and after the change, with totals and whether each "
                "file is part of the change. Call it for each name the change removed, renamed or gave another meaning, to see who "
                "still relies on it. One name at a time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The exact text, such as a name. Not a pattern: nothing needs escaping."},
                },
                "required": ["text"],
            },
        },
        {
            "name": REVIEWER_HISTORY,
            "description": (
                "Show the commits that last touched some lines before the change, with their messages. Call it to learn why the old "
                "code was written that way."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path of the file, relative to the repository root."},
                    "start_line": {"type": "integer", "description": "First line of the range, as numbered before the change. Default 1."},
                    "end_line": {"type": "integer", "description": "Last line of the range. Default: the end of the file."},
                },
                "required": ["path"],
            },
        },
    )
}

# Kept apart from the tools the executor runs: only a caller that holds an `AnswerBook` can offer it.
REVIEWER_ANSWER_DEFINITION = {
    "name": REVIEWER_RECORD_ANSWER,
    "description": (
        "Save your answer to one question. Its citations are checked at once: the result is 'saved', or which citation does not "
        "exist, so that you can fix it and call again."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "enum": list(REVIEWER_QUESTIONS), "description": "The question this answers."},
            "difference": {
                "type": "integer",
                "description": f"For a question answered once for each difference: the number of the difference this answers (1 to {REVIEWER_MAX_DIFFERENCES}).",
            },
            "answer": {"type": "string", "description": "The answer."},
            "citations": {
                "type": "array",
                "description": "What the answer rests on, at least one: lines of a file (path, version, start_line), or a quote from a named source (source, quote).",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path of a file, relative to the repository root."},
                        "version": {"type": "string", "enum": ["before", "after"], "description": "Which version of the file."},
                        "start_line": {"type": "integer", "description": "First cited line."},
                        "end_line": {"type": "integer", "description": "Last cited line. Leave it out when the quote begins on start_line: its own lines are cited then. Without a quote the default is start_line."},
                        "source": {"type": "string", "description": "Name of a source you were given, instead of a path."},
                        "quote": {"type": "string", "description": "Text copied exactly from those lines or that source."},
                    },
                },
            },
        },
        "required": ["question", "answer", "citations"],
    },
}
