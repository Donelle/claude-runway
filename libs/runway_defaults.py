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
