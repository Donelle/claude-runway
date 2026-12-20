"""Defaults more than one part of the toolkit needs, written once so they are not retyped in every file."""

import os

# LM Studio's own default address for its OpenAI-compatible endpoint. The literal, with no environment lookup: the setup and
# upgrade code writes it into a generated .mcp.json and compares a project's config against it.
LMSTUDIO_URL_DEFAULT = "http://localhost:1234/v1"

# Qdrant's own default address, the fallback for every server, tool and generated config that reads QDRANT_URL.
QDRANT_URL_DEFAULT = "http://localhost:6333"

# The address a running process uses: CLAUDE_RUNWAY_LMSTUDIO_URL when set, else LMSTUDIO_URL_DEFAULT.
LMSTUDIO_URL = os.environ.get("CLAUDE_RUNWAY_LMSTUDIO_URL", LMSTUDIO_URL_DEFAULT)
