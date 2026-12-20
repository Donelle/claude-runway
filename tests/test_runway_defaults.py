"""
Tests for libs/runway_defaults.py: each shared default is written once.

Three things are held here:
  - a GUARD: a moved literal does not reappear in another source file, so a
    copy cannot silently disagree with the shared one;
  - a DRIFT check: what `build_mcp_servers` writes into a generated .mcp.json
    equals the shared defaults, since a stale copy there changes what a
    user's servers do, not only this repository's tools;
  - ISOLATION: `doctor_lib` still does not load the compression stack, which
    holds only while `runway_defaults` stays stdlib-only.
"""

import ast
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(REPO_ROOT / "libs"))

import runway_defaults  # noqa: E402
from setup_project_lib import build_mcp_servers  # noqa: E402

SCANNED_DIRS = ("libs", "tools", "mcpservers", "hooks", "harness")

# Each literal that moved into runway_defaults, as a pattern a stray copy would
# match. The memory-bank collection is matched by its code forms only (a
# fallback, an env default, a comparison), because "memory-bank" is also the
# server's key, a source value and a label.
MOVED_LITERALS = {
    "LM Studio URL": re.compile(r"localhost:1234"),
    "Qdrant URL": re.compile(r"localhost:6333"),
    "embedding model": re.compile(r"all-MiniLM-L6-v2"),
    "memory-bank collection (fallback)": re.compile(r"""\b(?:or|else)\s+["']memory-bank["']"""),
    "memory-bank collection (comparison)": re.compile(r"""\bvalue\s*==\s*["']memory-bank["']"""),
    "memory-bank collection (env default)": re.compile(r"""MEMORY_BANK_COLLECTION["']\s*,\s*["']memory-bank["']"""),
}


def _source_files():
    for name in SCANNED_DIRS:
        for path in sorted((REPO_ROOT / name).rglob("*.py")):
            yield path


def _code_without_module_docstring(path):
    """The file's text minus its module docstring's lines, which is where usage examples and example configs live."""
    text = path.read_text(encoding="utf-8")
    body = ast.parse(text).body
    first = body[0] if body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        lines = text.split("\n")
        del lines[first.lineno - 1 : first.end_lineno]
        return "\n".join(lines)
    return text


# Names and plain values that files must agree on, as the exact string a retyped copy would be. Matched against the file's
# string constants (not its comments, docstrings or prose), so a message that mentions a name is not a copy of it.
SERVER_NAMES = ("local-compress", "codebase-indexer", "codebase-reviewer")

MOVED_CONSTANTS = {
    "codebase-reviewer": "CODEBASE_REVIEWER_SERVER",
    "codebase-indexer": "CODEBASE_INDEXER_SERVER",
    "local-compress": "LOCAL_COMPRESS_SERVER",
    "%Y-%m-%dT%H:%M:%SZ": "UTC_TIMESTAMP_FORMAT",
    "mcpServers": "MCP_SERVERS_KEY",
    "settings.json": "SETTINGS_JSON_FILENAME",
    ".mcp.json": "MCP_JSON_FILENAME",
    "CLAUDE_RUNWAY_TRACK_SAVINGS": "TRACK_SAVINGS_ENV",
    "MEMORY_BANK_FOLLOW_REPOS": "MEMORY_BANK_FOLLOW_REPOS_ENV",
}


def _is_stored_label(node, parent):
    """A string that is a label stored in a database, which happens to equal a server name but must not follow its rename.

    Two places: `METRIC_ID = ...` (the key of a server's rows in metrics.db) and the tool argument of `record_event`
    (the label a savings-ledger row is filed under). Everything else is a name the files must agree on.
    """
    if node.value not in SERVER_NAMES:
        return False
    if isinstance(parent, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == "METRIC_ID" for t in parent.targets)
    if isinstance(parent, ast.Call):
        func = parent.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        return name == "record_event" and len(parent.args) > 1 and parent.args[1] is node
    return False


def _string_constants(path):
    """Every string constant in the file except docstrings, the pieces of an f-string and stored labels."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = set()
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body:
            first = body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                skip.add(id(first.value))
        # The literal pieces of an f-string that formats something are message text, not a name. An f-string with no
        # placeholder is just a string, so it is checked like one.
        if isinstance(node, ast.JoinedStr) and any(isinstance(v, ast.FormattedValue) for v in node.values):
            skip.update(id(v) for v in node.values)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            if not _is_stored_label(node, parents.get(id(node))):
                yield node.value


class NoCopyOfAMovedDefault(unittest.TestCase):
    def test_each_moved_constant_is_written_only_in_runway_defaults(self):
        offenders = []
        for path in _source_files():
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel == "libs/runway_defaults.py":
                continue
            found = set(_string_constants(path))
            offenders.extend(f"{rel}: {value!r} (use runway_defaults.{name})" for value, name in MOVED_CONSTANTS.items() if value in found)
        self.assertEqual(offenders, [], "a shared name is retyped; import it from libs/runway_defaults.py instead")

    def test_the_template_uses_the_shared_servers_key(self):
        template = json.loads((REPO_ROOT / "templates" / "mcp.json.template").read_text(encoding="utf-8"))
        self.assertIn(runway_defaults.MCP_SERVERS_KEY, template)

    def test_the_template_spells_the_shared_env_names(self):
        # Compared with the template itself, not with what build_mcp_servers writes: that writes the names through these
        # constants, so it could never disagree with them.
        template = json.loads((REPO_ROOT / "templates" / "mcp.json.template").read_text(encoding="utf-8"))
        servers = template[runway_defaults.MCP_SERVERS_KEY]
        for server in (runway_defaults.LOCAL_COMPRESS_SERVER, "analytics"):
            self.assertIn(runway_defaults.TRACK_SAVINGS_ENV, servers[server]["env"], server)
        self.assertIn(runway_defaults.MEMORY_BANK_FOLLOW_REPOS_ENV, servers["memory-bank"]["env"])

    def test_a_stored_label_is_not_a_copy_of_a_server_name(self):
        reviewer_db = REPO_ROOT / "libs" / "reviewer_db_lib.py"
        self.assertIn("codebase-reviewer", reviewer_db.read_text(encoding="utf-8"))
        self.assertNotIn(runway_defaults.CODEBASE_REVIEWER_SERVER, set(_string_constants(reviewer_db)))

    def test_no_server_name_is_embedded_in_a_tool_name_outside_the_hooks(self):
        # `mcp__<server>__<tool>` is how a transcript and a hook matcher spell a tool, so it has to follow the server's name:
        # build it from the constant. The hooks are the one place that cannot (they must still run, and fail open, when
        # libs/ cannot be imported), so they keep their literals and are not scanned here.
        offenders = []
        for path in _source_files():
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel == "libs/runway_defaults.py" or rel.startswith("hooks/"):
                continue
            # A value with whitespace is a sentence that mentions a tool, not a tool name or matcher.
            for value in (v for v in _string_constants(path) if not re.search(r"\s", v)):
                offenders.extend(f"{rel}: {value!r}" for name in SERVER_NAMES if f"mcp__{name}__" in value)
        self.assertEqual(offenders, [], "a tool name retypes a server name; build it from runway_defaults instead")

    def test_each_constant_holds_its_value(self):
        for value, name in MOVED_CONSTANTS.items():
            self.assertEqual(getattr(runway_defaults, name), value)

    def test_each_moved_literal_is_written_only_in_runway_defaults(self):
        offenders = []
        for path in _source_files():
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel == "libs/runway_defaults.py":
                continue
            text = _code_without_module_docstring(path)
            for label, pattern in MOVED_LITERALS.items():
                if pattern.search(text):
                    offenders.append(f"{rel}: {label}")
        self.assertEqual(offenders, [], "a default is retyped; import it from libs/runway_defaults.py instead")

    def test_the_module_still_holds_every_literal(self):
        text = (REPO_ROOT / "libs" / "runway_defaults.py").read_text(encoding="utf-8")
        for label in ("LM Studio URL", "Qdrant URL", "embedding model"):
            self.assertRegex(text, MOVED_LITERALS[label])
        self.assertEqual(runway_defaults.MEMORY_BANK_COLLECTION_DEFAULT, "memory-bank")


class GeneratedConfigMatchesTheDefaults(unittest.TestCase):
    def setUp(self):
        template = json.loads((REPO_ROOT / "templates" / "mcp.json.template").read_text(encoding="utf-8"))
        self.servers = build_mcp_servers(
            template,
            collection_name="my-project",
            venv_python=Path("/v/bin/python"),
            tools_repo_dir=Path("/t"),
            home_dir=Path("/home/user"),
        )

    def test_lmstudio_url_in_every_server_that_carries_one(self):
        urls = {
            name: s["env"]["CLAUDE_RUNWAY_LMSTUDIO_URL"]
            for name, s in self.servers.items()
            if "CLAUDE_RUNWAY_LMSTUDIO_URL" in s.get("env", {})
        }
        self.assertTrue(urls)
        for name, url in urls.items():
            self.assertEqual(url, runway_defaults.LMSTUDIO_URL_DEFAULT, name)

    def test_qdrant_url_in_every_server_that_carries_one(self):
        urls = {name: s["env"]["QDRANT_URL"] for name, s in self.servers.items() if "QDRANT_URL" in s.get("env", {})}
        self.assertTrue(urls)
        for name, url in urls.items():
            self.assertEqual(url, runway_defaults.QDRANT_URL_DEFAULT, name)

    def test_embedding_model_in_every_server_that_carries_one(self):
        models = {
            name: s["env"]["EMBEDDING_MODEL"] for name, s in self.servers.items() if "EMBEDDING_MODEL" in s.get("env", {})
        }
        self.assertTrue(models)
        for name, model in models.items():
            self.assertEqual(model, runway_defaults.EMBEDDING_MODEL_DEFAULT, name)

    def test_server_names(self):
        # The reviewer is not in the default build (it is opt-in), so only the two servers every project gets.
        for name in (runway_defaults.LOCAL_COMPRESS_SERVER, runway_defaults.CODEBASE_INDEXER_SERVER):
            self.assertIn(name, self.servers)

    def test_savings_tracking_name_in_the_blocks_that_carry_it(self):
        carriers = [name for name, s in self.servers.items() if runway_defaults.TRACK_SAVINGS_ENV in s.get("env", {})]
        self.assertIn(runway_defaults.LOCAL_COMPRESS_SERVER, carriers)

    def test_memory_bank_collection(self):
        self.assertEqual(
            self.servers["memory-bank"]["env"]["MEMORY_BANK_COLLECTION"], runway_defaults.MEMORY_BANK_COLLECTION_DEFAULT
        )


class DoctorStaysLight(unittest.TestCase):
    def test_importing_doctor_lib_does_not_load_the_compression_stack(self):
        # A fresh interpreter: this process has already imported plenty.
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]);"
            "import doctor_lib;"
            "bad = [m for m in ('local_compress_lib', 'savings_ledger') if m in sys.modules];"
            "sys.exit(1 if bad else 0)"
        )
        result = subprocess.run([sys.executable, "-I", "-c", code, str(REPO_ROOT / "libs")], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
