"""
Tests for libs/runway_defaults.py: each shared default is written once.

Three things are held here:
  - a GUARD: a moved literal does not reappear in another source file, so a
    copy cannot silently disagree with the shared one (issue #194);
  - a DRIFT check: what `build_mcp_servers` writes into a generated .mcp.json
    equals the shared defaults, since a stale copy there changes what a
    user's servers do, not only this repository's tools;
  - ISOLATION: `doctor_lib` still does not load the compression stack, which
    holds only while `runway_defaults` stays stdlib-only.
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(REPO_ROOT / "libs"))

import runway_defaults  # noqa: E402
from setup_project_lib import build_mcp_servers  # noqa: E402

SCANNED_DIRS = ("libs", "tools", "mcpservers", "hooks", "harness")

# Places that may spell a default out because they are documentation, not code:
# a usage example or an example config inside a docstring. Keyed by file so a
# new, real copy anywhere else still fails.
ALLOWED_FILES = {
    "libs/runway_defaults.py",
    "mcpservers/compress_mcp_server.py",  # docstring and example config
    "mcpservers/codebase_indexer_mcp_server.py",  # docstring example config
    "tools/ingest_to_qdrant.py",  # usage example in the module docstring
}

# Each literal that moved into runway_defaults, as a substring a stray copy
# would contain. The memory-bank collection is matched by its two code forms
# only, because `"memory-bank"` is also the server's key and a label.
MOVED_LITERALS = {
    "LM Studio URL": "localhost:1234",
    "Qdrant URL": "localhost:6333",
    "embedding model": "all-MiniLM-L6-v2",
    "memory-bank collection (fallback)": 'or "memory-bank"',
    "memory-bank collection (comparison)": 'value == "memory-bank"',
    "memory-bank collection (env default)": 'MEMORY_BANK_COLLECTION", "memory-bank"',
}


def _source_files():
    for name in SCANNED_DIRS:
        for path in sorted((REPO_ROOT / name).rglob("*.py")):
            yield path


class NoCopyOfAMovedDefault(unittest.TestCase):
    def test_each_moved_literal_is_written_only_in_runway_defaults(self):
        offenders = []
        for path in _source_files():
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel in ALLOWED_FILES:
                continue
            text = path.read_text(encoding="utf-8")
            for label, literal in MOVED_LITERALS.items():
                if literal in text:
                    offenders.append(f"{rel}: {label} ({literal})")
        self.assertEqual(offenders, [], "a default is retyped; import it from libs/runway_defaults.py instead")

    def test_the_module_still_holds_every_literal(self):
        text = (REPO_ROOT / "libs" / "runway_defaults.py").read_text(encoding="utf-8")
        for label in ("LM Studio URL", "Qdrant URL", "embedding model"):
            self.assertIn(MOVED_LITERALS[label], text)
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

    def test_lmstudio_url(self):
        self.assertEqual(
            self.servers["local-compress"]["env"]["CLAUDE_RUNWAY_LMSTUDIO_URL"], runway_defaults.LMSTUDIO_URL_DEFAULT
        )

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
