# Python primer

The few Python conventions this repository relies on, for contributors who usually work in another language. Setup commands are in [Developer setup](../development-workflow.md#developer-setup-running-from-a-clone).

## The virtual environment

A virtual environment ("venv") is a folder with its own Python interpreter and installed packages, kept apart from the system Python. This repository's is `.venv/` in the root. It is not committed, so a new clone or a new git worktree has none until you create it. The project needs Python 3.12 or later.

| | Interpreter |
|---|---|
| macOS, Linux | `.venv/bin/python` |
| Windows | `.venv/Scripts/python.exe` |

You do not have to activate the venv: run its interpreter by path. A generated `.mcp.json` and `.claude/settings.json` name the interpreter by absolute path for the same reason.

Packages are split into `requirements.txt` (needed to run the toolkit) and `requirements-dev.txt` (development tools for linting, type checking and packaging).

```bash
.venv/bin/python -m unittest discover -s tests
```

`python -m <module>` runs an installed or standard-library module with that interpreter. The lint and type-check commands are in [Development workflow](../development-workflow.md).

## Why `mcpservers/` has no `__init__.py`

A folder with an `__init__.py` file is a **package**: code can `import` it by the folder's name.

The files in `mcpservers/` are scripts. Claude Code runs each one by its path, and nothing imports the folder as a package, so it needs no `__init__.py`.

The repository also keeps it that way on purpose. The servers import the MCP SDK, an installed package called `mcp`. A local folder that is named `mcp` and has an `__init__.py`, found earlier on the import path, would be imported instead of the SDK. The server folder is named `mcpservers` and must never get an `__init__.py`.

`libs/`, `tools/` and `hooks/` have none either. The one real package in the repository is `claude_runway/`, which backs the installed commands.

## How scripts find `libs/`

`import` searches the folders in the list `sys.path`, in order. `libs/` is not an installed package, so each entry script adds it to that list before importing a module by its bare name:

```python
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libs"))

from local_compress_lib import compress
```

`__file__` is the script's own path, so this works from any working directory. A `pipx` or `uv tool` install keeps `libs/`, `tools/`, `mcpservers/` and `hooks/` side by side, so the same lines work there.

Hooks try several folders, in case a hook script was moved:

```python
_candidates = [os.environ.get("TOOLS_REPO_DIR"), os.path.join(_root, "libs"), _root, _here]
for _dir in _candidates:
    if _dir:
        sys.path.insert(0, _dir)
```

Each one is inserted at the front, so the search order is the reverse of the list: the script's own folder, the repository root, `libs/`, then `TOOLS_REPO_DIR`. `TOOLS_REPO_DIR` is therefore a fallback, not an override, and must name the folder that holds the modules. If the import fails, the hook exits without blocking Claude.

Tests add the folders they need to `sys.path` the same way. Pyright learns them from `extraPaths` in `pyproject.toml`.

## Standard-library-only libraries

The **standard library** is what ships with Python itself (`json`, `sqlite3`, `os` and so on). Most modules in `libs/` import nothing else when they are loaded, so a hook or CLI can use one without loading the large third-party packages.

The exceptions are `memory_bank_lib.py` and the `qdrant_*` modules that need `qdrant-client` or `fastembed` to load.

A module that needs a package for only part of its work imports it inside the function that uses it: `openai_lib.py` imports `openai` when it builds a client, and `qdrant_ingest_lib.py` imports `pathspec` when it reads a `.gitignore`.
