"""
Shared, dependency-free logic behind `tools/setup_project.py` -- computing
defaults and patching `templates/mcp.json.template` /
`templates/settings.json.template` into a real, ready-to-use `.mcp.json` /
`.claude/settings.json` for a target project repo, instead of the manual
copy-and-hand-edit flow docs/installation.md's steps 4/4b/4c otherwise require -- and
bringing the target's `CLAUDE.md` in line with `templates/CLAUDE.md.template`'s usage
sections for the servers written (step 5; see `plan_claude_md`).
Kept separate from `tools/setup_project.py` (the thin CLI) the
same way `qdrant_ingest_lib.py`/`local_compress_lib.py` are kept separate
from their own CLI/MCP-server callers -- pure functions here are what make
this testable without touching disk beyond reading the template files
themselves.

Deliberately patches KNOWN fields structurally (dict/list traversal) rather
than doing a blind string find-and-replace of the placeholder tokens over
the raw template text, so each field gets exactly the value meant for it
(and `find_unresolved_placeholders` can prove nothing was missed).
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from runway_defaults import (
    CODEBASE_INDEXER_SERVER,
    CODEBASE_REVIEWER_SERVER,
    LMSTUDIO_URL_DEFAULT,
    LOCAL_COMPRESS_SERVER,
    MCP_JSON_FILENAME,
    MCP_SERVERS_KEY,
    MEMORY_BANK_COLLECTION_DEFAULT,
    MEMORY_BANK_FOLLOW_REPOS_ENV,
    QDRANT_URL_DEFAULT,
    SETTINGS_JSON_FILENAME,
    TRACK_SAVINGS_ENV,
)


def default_collection_name(repo_path: Path) -> str:
    """
    Derive a Qdrant collection name suggestion from the target repo's own
    directory name, e.g. "My Cool App!" -> "my-cool-app".

    This is only a convenience DEFAULT, not a collision-proofed identifier.
    mcpservers/compact_mcp_server.py's `_sanitize_project` is not one either: it
    appends no hash, so names differing only in punctuation/whitespace map to
    the same conversation-compacts collection, and per-project isolation there
    comes from payload filtering on read/prune. Here the collection name is a
    one-time, visible choice a human reviews in the generated `.mcp.json`
    before ever committing it -- so a plain, readable slug is what we want. Pass
    `--collection-name` explicitly if this default would collide with an
    already-indexed project's collection on the same Qdrant instance.
    """
    name = repo_path.resolve().name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "-", name).strip("-")
    return name or "project"


def venv_python_path(tools_repo_dir: Path, *, windows: bool = False) -> Path:
    """
    Deterministic path to the tools-repo's OWN venv python interpreter,
    matching the layout `docs/installation.md`'s step 3 creates
    (`uv venv --python 3.12` at the tools-repo root). Takes `windows`
    as an explicit parameter rather than reading `os.name`/`sys.platform`
    directly so this stays a pure function callers (including tests) can
    exercise for either platform without patching a global.
    """
    if windows:
        return tools_repo_dir / ".venv" / "Scripts" / "python.exe"
    return tools_repo_dir / ".venv" / "bin" / "python"


def load_json(path: Path) -> dict:
    """Loads a JSON file (a template, or an already-existing target config)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class MalformedConfigError(Exception):
    """
    Raised when a target project's EXISTING `.mcp.json`/`.claude/settings.json`
    cannot be used as the base of a merge: not valid JSON (or unreadable), a
    top level that is not an object, or an `mcpServers`/`hooks` member that is
    present but not an object (an explicit `null` counts as present -- see
    `check_object_member`).

    One shared error for `init`, `upgrade` and `doctor`: `doctor`
    was hardened against these shapes first (it reports them as a config
    error); `init`/`upgrade` read the very same files and used to crash with a
    raw `AttributeError`/`TypeError`/`JSONDecodeError` from deep inside the
    merge code instead. The message names the file and the problem, so the
    CLI can print it as a one-line `error:` and exit nonzero BEFORE anything
    is written. `doctor_lib.MalformedMcpJsonError` is an alias of this class.
    """


def read_config_object(path: Path) -> dict:
    """
    Reads an existing config file that must hold a JSON object, raising
    `MalformedConfigError` for a file that cannot be read or parsed (invalid
    JSON, bad encoding, a directory in its place) and for a top level that is
    not an object. The caller checks the file exists first: a MISSING config
    is a legitimate state each caller handles itself (`{}` for `init`/
    `upgrade`, "nothing to check" for `doctor`), not an error.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        raise MalformedConfigError(f"{path} could not be read as valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise MalformedConfigError(f"{path}'s top level is a {type(data).__name__}, expected an object")
    return data


def check_object_member(path: Path, data: dict, key: str) -> dict:
    """
    Returns `data[key]`, or `{}` if the key is ABSENT; raises
    `MalformedConfigError` if it is present but not an object. Presence is
    decided by key membership, not by the value being `None`: `.get(key)` and
    `setdefault(key, {})` both hand back an explicit JSON `null` as-is, which
    is exactly how `"mcpServers": null` and `"hooks": null` used to crash the
    merge code.
    """
    if key not in data:
        return {}
    value = data[key]
    if not isinstance(value, dict):
        raise MalformedConfigError(f"{path}'s \"{key}\" is a {type(value).__name__}, expected an object")
    return value


def _is_string_list(value: object) -> bool:
    """True for a JSON list whose every element is a string (`args` shape)."""
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def load_existing_mcp_json(path: Path) -> dict:
    """
    The target's existing `.mcp.json` for `init`/`upgrade` (`{}` when the file
    does not exist), validated once at the load boundary so the merge and
    migration code can rely on `mcpServers` being an object when present.
    Raises `MalformedConfigError` otherwise.
    """
    if not path.exists():
        return {}
    data = read_config_object(path)
    servers = check_object_member(path, data, MCP_SERVERS_KEY)
    # The migrations and the merge read each server block's `env` through
    # chained `.get()`s, so a server entry (or its `env`) that is not an object
    # crashes them just like a non-object `mcpServers` does.
    for name, server in servers.items():
        if not isinstance(server, dict):
            raise MalformedConfigError(
                f"{path}'s \"{name}\" server is a {type(server).__name__}, expected an object"
            )
        if "env" in server and not isinstance(server["env"], dict):
            raise MalformedConfigError(
                f"{path}'s \"{name}\".\"env\" is a {type(server['env']).__name__}, expected an object"
            )
        # `args` is iterated by the qdrant-server migration's launcher check.
        if not _is_string_list(server.get("args", [])):
            raise MalformedConfigError(f"{path}'s \"{name}\" server has \"args\" that is not a list of strings")
    return data


def load_existing_settings_json(path: Path) -> dict:
    """
    The target's existing `.claude/settings.json` for `init`/`upgrade` (`{}`
    when the file does not exist); see `load_existing_mcp_json`. Validates
    `hooks` is an object when present. Raises `MalformedConfigError` otherwise.
    """
    if not path.exists():
        return {}
    data = read_config_object(path)
    hooks = check_object_member(path, data, "hooks")
    # The same shape rule one level at a time down to the `args` the merge and
    # migrations match script names against: event -> list of blocks, block ->
    # object whose `hooks` is a list of objects, hook `args` -> list of strings.
    for event, blocks in hooks.items():
        where = f"{path}'s \"hooks\".\"{event}\""
        if not isinstance(blocks, list):
            raise MalformedConfigError(f"{where} is a {type(blocks).__name__}, expected a list")
        for block in blocks:
            if not isinstance(block, dict):
                raise MalformedConfigError(f"{where} has a {type(block).__name__} entry, expected an object")
            inner = block.get("hooks", [])
            if not isinstance(inner, list):
                raise MalformedConfigError(
                    f"{where} has a block whose \"hooks\" is a {type(inner).__name__}, expected a list"
                )
            for hook in inner:
                if not isinstance(hook, dict):
                    raise MalformedConfigError(
                        f"{where} has a hook that is a {type(hook).__name__}, expected an object"
                    )
                if not _is_string_list(hook.get("args", [])):
                    raise MalformedConfigError(f"{where} has a hook whose \"args\" is not a list of strings")
            # The compress-hook migrations put each block's matcher in sets and
            # compare it as text, so a list/number there is unhashable or silently
            # never matches.
            if not isinstance(block.get("matcher", ""), str):
                raise MalformedConfigError(
                    f"{where} has a block whose \"matcher\" is a {type(block['matcher']).__name__}, expected a string"
                )
    return data


_PLACEHOLDER_MARKERS = ("REPLACE-WITH-", "/absolute/path/to/")


def find_unresolved_placeholders(value: object) -> list:
    """
    Recursively walks a dict/list/str structure for any string that still
    contains an unresolved REPLACE-WITH-*/`/absolute/path/to/...` marker.
    Used as a correctness check right after patching (a field this module
    forgot to patch would otherwise silently ship a broken generated config,
    indistinguishable at a glance from a hand-edit mistake) and directly by
    tests.
    """
    found: list = []

    def _walk(v: object) -> None:
        if isinstance(v, dict):
            for x in v.values():
                _walk(x)
        elif isinstance(v, list):
            for x in v:
                _walk(x)
        elif isinstance(v, str):
            if any(marker in v for marker in _PLACEHOLDER_MARKERS):
                found.append(v)

    _walk(value)
    return found


# The `codebase-reviewer` MCP server block. It is NOT in `templates/mcp.json.template`:
# the server is not live yet, so a hand-copied template must not
# carry it and `upgrade` no longer offers it. `init --codebase-reviewer` /
# `--reviewers-file` still write it, from this constant, so what they write is
# the same block the template used to hold. Restoring the offer (and deciding
# whether the block returns to the template) is the follow-up once the server ships.
CODEBASE_REVIEWER_BLOCK: dict = {
    "_comment": (
        "OPTIONAL: delete this block unless you use the local review loop. "
        "`init --codebase-reviewer` writes it; without that it is not written. "
        "REVIEWERS_FILE is REQUIRED and has NO default: set it to the path of your own reviewers JSON file (the models, prompts and rubric are entirely yours; this toolkit ships none and never writes a default path or a default file). "
        "A blank, missing, unreadable or invalid file is an error at run time that names the file and what is wrong, and no review runs; `claude-runway-doctor` reports it too. "
        "MAX_REVIEWERS is how many reviewers run at once (\"1\" runs them one at a time); size it to your machine and to LM Studio's Max Concurrent Predictions. "
        "MAX_REVIEW_ROUNDS is the most rounds of Copilot feedback an unattended run goes through before a human is brought in. "
        "QDRANT_URL/QDRANT_API_KEY are for the scoring database (a later piece of work); leave QDRANT_API_KEY empty for an unauthenticated local Qdrant (see the top-level _comment's warning about a real key). "
        "The LM Studio URL is not written here: the server reads CLAUDE_RUNWAY_LMSTUDIO_URL from the shell like the other servers do."
    ),
    "command": "REPLACE-WITH-VENV-PYTHON",
    "type": "stdio",
    "args": ["/absolute/path/to/mcpservers/codebase_reviewer_mcp_server.py"],
    "env": {
        "REVIEWERS_FILE": "",
        "MAX_REVIEWERS": "3",
        "MAX_REVIEW_ROUNDS": "3",
        "QDRANT_URL": QDRANT_URL_DEFAULT,
        "QDRANT_API_KEY": "",
    },
}


def build_mcp_servers(
    template: dict,
    *,
    collection_name: str,
    venv_python: Path,
    tools_repo_dir: Path,
    home_dir: Path,
    qdrant_url: str = QDRANT_URL_DEFAULT,
    qdrant_api_key: str = "",
    collection_description: str = "",
    include_extensions: str = "",
    exclude_dirs: str = "",
    lmstudio_url: str = LMSTUDIO_URL_DEFAULT,
    lmstudio_model: str = "",
    track_savings: bool = False,
    savings_db: str = "",
    metrics_db: str = "",
    compact_collection: str = "",
    memory_bank_collection: str = "",
    memory_bank_id: str = "",
    include_compress: bool = True,
    embedding_model: str = "",
    memory_bank_embedding_model: str = "",
    compact_embedding_model: str = "",
    codebase_reviewer: bool = False,
    reviewers_file: str = "",
    max_reviewers: str = "",
    max_review_rounds: str = "",
    memory_bank_follow_repos: str = "",
) -> dict:
    """
    Returns a fresh `mcpServers` dict (deep-copied from `template`, never
    mutated in place) with every placeholder in the compact/codebase-indexer/
    memory-bank/local-compress blocks resolved to a real value. Paths are emitted as
    forward-slash (`Path.as_posix()`) to match the templates' own style,
    which uses forward slashes even in its Windows-facing example paths.

    `compact_collection`, if blank, defaults to the template's own historical
    "conversation-compacts" -- a single bucket shared by every project on
    the machine. This is a shared base prefix: compact_mcp_server.py
    appends the sanitized project name at runtime, and per-project isolation
    comes from its payload filtering on read/prune, not from the name being
    unique (see `_collections_for_project`'s sibling-scan there, which finds other
    collections for the same project by matching this exact prefix).
    Deliberately NOT derived from `collection_name` here the way
    `COLLECTION_NAME` on the codebase-indexer server is: found in review that
    doing so silently changes this value on EVERY
    already-configured project the moment its `.mcp.json` gets regenerated
    (a plain re-run with no new flags, the exact "safe to re-run" workflow
    this script's own module docstring advertises) -- since every project's
    `COMPACT_COLLECTION` (then in the `local-compress` env, now in the `qdrant`
    env) has only ever held this one constant so far (this function never
    touched the key at all originally), and `merge_mcp_json` replaces the
    whole server block wholesale, not a per-key deep merge. Changing the *base prefix* silently
    orphans that project's entire conversation-compact history: the
    sibling-scan and canonical-name computation both key off this exact
    string, so the moment it changes, `/cr-resume` can no longer find
    anything stored under the old prefix -- not an error, just silently
    invisible data going forward. A genuinely per-project default
    (`<collection_name>-conversation`) is still worth having for NEW setups
    -- that's exactly what `/cr-setup`'s own Q5 computes and
    passes explicitly via `--compact-collection`, the same way Q2 always
    explicitly passes `--collection-name` rather than leaving it to this
    function's own bare fallback. Direct CLI users bypassing the skill keep
    getting the shared historical default unless they opt in explicitly --
    consistent with every other option here (`--qdrant-url`/`--collection-
    description`/etc.), none of which is "sticky" either; see this
    docstring's own `qdrant_api_key` paragraph below.

    Whatever `compact_collection` resolves to is deliberately never left
    blank in the generated env block, regardless of source: relying on
    `os.environ.get("COMPACT_COLLECTION", "conversation-compacts")`'s own
    fallback in compact_mcp_server.py isn't enough on its own, since that
    fallback only fires when the key is genuinely ABSENT, not when it's
    present-but-empty -- an explicit `.mcp.json` env entry set to `""`
    would otherwise build a collection name with a leading stray hyphen
    (`-<sanitized-project>`).

    `memory_bank_collection`, if blank, defaults to
    `runway_defaults.MEMORY_BANK_COLLECTION_DEFAULT` (`"memory-bank"`) -- the ONE collection every project's
    memory-bank server shares, deliberately NOT derived from
    `collection_name` the same way `COLLECTION_NAME` is: every project on a
    machine needs to agree on this exact string for their memories to
    actually be shared/found across projects, so treating it as per-project
    the way `collection_name` is would defeat the whole point. Never left
    blank in the generated env block for the same reason `compact_collection`
    isn't (see that paragraph above) -- the server's own `MEMORY_BANK_COLLECTION_DEFAULT` fallback only fires when the key is genuinely
    ABSENT, not present-but-empty. Written into the `memory-bank` block only:
    the `codebase-indexer` block once carried a copy purely to refuse
    indexing code into it, but the indexer now refuses every existing
    collection it did not create (libs/qdrant_code_index_marker.py), so it
    needs no copy, and `upgrade` removes an old one.

    `memory_bank_id`, if blank, defaults to `collection_name` -- a
    convenient one-time default for a brand-new project, since most
    projects have no reason to want it different. But unlike
    `memory_bank_collection` above, this IS meant to vary per project (it's
    the per-project identity tag, not the shared storage location) -- found in review:
    an earlier version hardcoded this to always equal
    `collection_name` with no independent parameter at all, so a project
    that later changed `--collection-name` would silently retag all FUTURE
    memories under the new name while every EXISTING memory stayed under
    the old one, becoming invisible to default recall/wipe scope. Passing
    `memory_bank_id` explicitly on a re-run (the caller's job -- this
    function doesn't detect re-runs itself, same as every other setting
    here) preserves the existing identity independent of whatever
    `collection_name` resolves to on that run.

    `memory_bank_follow_repos` is the `memory-bank` block's
    `MEMORY_BANK_FOLLOW_REPOS`: the comma-separated repo IDs whose `shared`
    memories this project's default `recall` also returns. Always written:
    the trimmed value when there is one, `""` otherwise, so a
    generated `.mcp.json` shows the key without the reader having to know it
    exists. A blank value follows nothing. The server reads the variable from
    its environment, so a block without the key would inherit a shell export,
    but a key present here, even blank, overrides one: `.mcp.json` is the
    place to configure it (see docs/environment-variables.md). Like `embedding_model` it is sticky across
    re-runs, but `run_setup` decides that (see `resolve_memory_bank_follow`):
    this function writes exactly what it is given, and since `merge_mcp_json`
    replaces the whole block, a caller that does not pass the existing value
    drops it.

    `qdrant_api_key` is applied to the Qdrant-talking servers'
    `QDRANT_API_KEY` (`compact`, `codebase-indexer` and `memory-bank`, plus
    `codebase-reviewer` when that opt-in block is written, which all read the
    exact same variable so a single project's `.mcp.json` keeps
    every one of them aligned). Found in review: since this script
    previously always replaced these servers' `env` blocks wholesale with
    values it computed, an authenticated remote-Qdrant setup's
    manually-added `QDRANT_API_KEY` was silently dropped on every rerun. Passing `--qdrant-api-key` explicitly on every
    run (the same pattern already used for `--qdrant-url`/`--collection-
    name`/etc. -- none of this CLI's other options are "sticky" either) is
    what keeps it from reverting.

    `compact_embedding_model` is the `compact` block's `COMPACT_EMBEDDING_MODEL`
    (it was the `local-compress` block's `EMBEDDING_MODEL` before the compact
    tools moved), deliberately separate from `embedding_model`: compacts are
    stored under a model-named vector, so changing it orphans an existing
    install's compacts. Blank leaves the template default. `run_setup` decides
    what to pass (see `resolve_compact_embedding_model`).

    `track_savings` also decides whether the opt-in `analytics` block is
    emitted at all (it is dropped from the result otherwise); `savings_db` and
    `metrics_db` reach that block only when non-blank. A non-blank
    `metrics_db` is also written into the `memory-bank` block and, when it is
    emitted, the `codebase-reviewer` block, which both write into the same
    shared store, so they all stay on one file.

    `codebase_reviewer` decides whether the opt-in `codebase-reviewer` block is
    emitted at all (absent from the result otherwise). The block is built from
    `CODEBASE_REVIEWER_BLOCK`, not read from `template`: the template no longer
    carries it while the server is unreleased. `reviewers_file` is the
    block's `REVIEWERS_FILE`, which is REQUIRED by that server and has NO
    default: blank is written as blank (the server then refuses to run a review
    and says why), never a made-up path, and no reviewers file is ever created.
    `max_reviewers`/`max_review_rounds` override the template's values only when
    non-blank. The block's Qdrant settings follow `qdrant_url`/`qdrant_api_key`
    like every other server's.

    The `compact` block also carries `lmstudio_url`/`lmstudio_model`, which
    only `compact_store` uses (to compress a summary before storing it), so a
    `--qdrant-only` setup (`include_compress=False`) still writes them: the
    server stores uncompressed when LM Studio is not there.

    `embedding_model`, if blank, leaves the template's own
    `EMBEDDING_MODEL` default in place; otherwise it is written into the
    `codebase-indexer` block, the only one that reads it (the `compact` block
    has no `COLLECTION_NAME` or `EMBEDDING_MODEL`). It is never written into `memory-bank`: that block's
    model is `memory_bank_embedding_model`, a separate value. Like
    everything else here this function does not detect re-runs itself:
    deciding WHICH value to pass (explicit flag > the target's existing
    config > template default) is `run_setup`'s job, see
    `resolve_embedding_model`.
    """
    servers = copy.deepcopy(template[MCP_SERVERS_KEY])
    venv_python_str = venv_python.as_posix()
    # Deliberately NOT .resolve()'d here: callers (run_setup/the CLI) are
    # responsible for passing an already-absolute tools_repo_dir. Calling
    # .resolve() on it would additionally walk symlinks/synthetic mount
    # points -- harmless for a real existing directory in the common case,
    # but confirmed live to silently rewrite a path through macOS's "/home"
    # synthetic firmlink into "/System/Volumes/Data/home/..." on a machine
    # where that top-level name isn't a real user directory. Staying a
    # simple, predictable string join avoids that surprise entirely.
    tools_repo_str = Path(tools_repo_dir).as_posix()

    compact = servers["compact"]
    compact["command"] = venv_python_str
    compact["args"] = [f"{tools_repo_str}/mcpservers/compact_mcp_server.py"]
    compact["env"]["QDRANT_URL"] = qdrant_url
    compact["env"]["QDRANT_API_KEY"] = qdrant_api_key
    compact["env"]["COMPACT_COLLECTION"] = compact_collection or "conversation-compacts"
    compact["env"]["CLAUDE_RUNWAY_LMSTUDIO_URL"] = lmstudio_url
    compact["env"]["CLAUDE_RUNWAY_LMSTUDIO_MODEL"] = lmstudio_model
    # The compact embedding model is its own value, never blindly the
    # template's: changing it orphans existing compacts. Blank leaves the
    # template default (a brand-new install).
    if compact_embedding_model:
        compact["env"]["COMPACT_EMBEDDING_MODEL"] = compact_embedding_model

    resolved_memory_bank_collection = memory_bank_collection or MEMORY_BANK_COLLECTION_DEFAULT
    resolved_memory_bank_id = memory_bank_id or collection_name

    indexer = servers[CODEBASE_INDEXER_SERVER]
    indexer["command"] = venv_python_str
    indexer["args"] = [f"{tools_repo_str}/mcpservers/codebase_indexer_mcp_server.py"]
    indexer["env"]["QDRANT_URL"] = qdrant_url
    indexer["env"]["QDRANT_API_KEY"] = qdrant_api_key
    indexer["env"]["COLLECTION_NAME"] = collection_name
    indexer["env"]["COLLECTION_DESCRIPTION"] = collection_description
    indexer["env"]["INDEX_INCLUDE_EXTENSIONS"] = include_extensions
    indexer["env"]["INDEX_EXCLUDE_DIRS"] = exclude_dirs

    memory_bank = servers["memory-bank"]
    memory_bank["command"] = venv_python_str
    memory_bank["args"] = [f"{tools_repo_str}/mcpservers/memory_bank_mcp_server.py"]
    memory_bank["env"]["QDRANT_URL"] = qdrant_url
    memory_bank["env"]["QDRANT_API_KEY"] = qdrant_api_key
    memory_bank["env"]["MEMORY_BANK_ID"] = resolved_memory_bank_id
    memory_bank["env"]["MEMORY_BANK_COLLECTION"] = resolved_memory_bank_collection

    # memory-bank's model is its own value, never derived from
    # `embedding_model`. The memory-bank collection is ONE shared collection
    # locked to the model that first created it, so a change made for the
    # per-project code collections must never reach it.
    # `memory-bank` writes its call tally (metric_id="memory-bank") into the same
    # shared metrics database the `analytics` server reads, so a non-default
    # path has to reach both blocks, or a launch without the shell export
    # (a GUI, say) leaves the two on different files and `/cr-metrics
    # memory-bank` silently reports partial data. Written only when given (a
    # blank value would mask an inherited shell value), and regardless of
    # `track_savings`, since the memory-bank server needs it either way.
    if metrics_db:
        memory_bank["env"]["CLAUDE_RUNWAY_METRICS_DB"] = metrics_db
    memory_bank["env"][MEMORY_BANK_FOLLOW_REPOS_ENV] = memory_bank_follow_repos.strip()

    if embedding_model:
        indexer["env"]["EMBEDDING_MODEL"] = embedding_model
    if memory_bank_embedding_model:
        memory_bank["env"]["EMBEDDING_MODEL"] = memory_bank_embedding_model

    if include_compress:
        compress = servers[LOCAL_COMPRESS_SERVER]
        compress["command"] = venv_python_str
        compress["args"] = [f"{tools_repo_str}/mcpservers/compress_mcp_server.py"]
        compress["env"]["CLAUDE_RUNWAY_LMSTUDIO_URL"] = lmstudio_url
        compress["env"]["CLAUDE_RUNWAY_LMSTUDIO_MODEL"] = lmstudio_model
        # TRACK_SAVINGS stays here: this server reads it to decide whether to
        # mark a compressed result for the hook to record. SAVINGS_DB does
        # not: this server never opens the savings database (the hooks write
        # it, the `analytics` server below reads it), so a copy here would be
        # inert and would only mislead `doctor` and anyone reading the config.
        compress["env"][TRACK_SAVINGS_ENV] = "1" if track_savings else ""
    else:
        del servers[LOCAL_COMPRESS_SERVER]

    # The `analytics` server (savings_summary/savings_detail/savings_trend,
    # get_metrics, record_metric) is opt-in: it is written only when savings
    # tracking is on, and only alongside local-compress (the tracker records
    # compression events, which need that server and its hooks). Both DB keys
    # are written only when overridden: a blank value would mask the
    # inherited shell value instead of falling through to the default path.
    if track_savings and include_compress:
        analytics = servers["analytics"]
        analytics["command"] = venv_python_str
        analytics["args"] = [f"{tools_repo_str}/mcpservers/analytics_mcp_server.py"]
        analytics["env"][TRACK_SAVINGS_ENV] = "1"
        if savings_db:
            analytics["env"]["CLAUDE_RUNWAY_SAVINGS_DB"] = savings_db
        if metrics_db:
            analytics["env"]["CLAUDE_RUNWAY_METRICS_DB"] = metrics_db
    else:
        del servers["analytics"]

    # The `codebase-reviewer` server is opt-in and independent of every other
    # server (it needs neither local-compress nor the savings tracker), so it is
    # written only when asked for. REVIEWERS_FILE is written exactly as given,
    # blank included: the server requires it and has no default, so inventing a
    # path here would hide the one thing the user must supply.
    if codebase_reviewer:
        # Built from the constant above, not read from the template: the template
        # no longer carries the block, so `servers` has no "codebase-reviewer" key.
        reviewer = servers[CODEBASE_REVIEWER_SERVER] = copy.deepcopy(CODEBASE_REVIEWER_BLOCK)
        reviewer["command"] = venv_python_str
        reviewer["args"] = [f"{tools_repo_str}/mcpservers/codebase_reviewer_mcp_server.py"]
        reviewer["env"]["QDRANT_URL"] = qdrant_url
        reviewer["env"]["QDRANT_API_KEY"] = qdrant_api_key
        reviewer["env"]["REVIEWERS_FILE"] = reviewers_file
        if max_reviewers:
            reviewer["env"]["MAX_REVIEWERS"] = max_reviewers
        if max_review_rounds:
            reviewer["env"]["MAX_REVIEW_ROUNDS"] = max_review_rounds
        # It writes a summary event per review into the same shared metrics database, so a non-default path has
        # to reach it too, for the same reason as memory-bank above.
        if metrics_db:
            reviewer["env"]["CLAUDE_RUNWAY_METRICS_DB"] = metrics_db
    else:
        # A template from before this block moved out still carries it; an absent
        # key is the normal case now, so this must not raise.
        servers.pop(CODEBASE_REVIEWER_SERVER, None)

    return servers


# Blocks whose env may carry the code-index `EMBEDDING_MODEL`, in the order
# `existing_embedding_model` consults them. `codebase-indexer` is the one that
# reads it; `compact` is read only as a fallback for a config written before
# that block stopped carrying the key (`compact-server-dead-env-dropped`
# removes it). `memory-bank` is deliberately NOT here: its model belongs to a
# shared, cross-project collection and is resolved on its own, see
# `resolve_memory_bank_embedding_model`.
_EMBEDDING_MODEL_SERVERS = (CODEBASE_INDEXER_SERVER, "compact")


def existing_embedding_model(existing_mcp: dict) -> str:
    """
    Returns the `EMBEDDING_MODEL` already configured in an existing
    `.mcp.json` document (first non-blank string found across the
    `codebase-indexer` and, for an older config, `compact` blocks -- never
    `memory-bank`'s), or ""
    if none is set. Tolerant
    of missing/odd-shaped blocks -- a hand-edited file may lack any of them.
    """
    servers = existing_mcp.get(MCP_SERVERS_KEY) if isinstance(existing_mcp, dict) else None
    if not isinstance(servers, dict):
        return ""
    for name in _EMBEDDING_MODEL_SERVERS:
        block = servers.get(name)
        env = block.get("env") if isinstance(block, dict) else None
        value = env.get("EMBEDDING_MODEL") if isinstance(env, dict) else None
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def resolve_embedding_model(explicit: str, existing_mcp: dict, template_default: str) -> str:
    """
    The rule for which `EMBEDDING_MODEL` a (re-)run of `init` writes,
    in priority order:
      1. an explicit `--embedding-model` value (the caller opted in);
      2. otherwise the model already configured in the target's existing
         `.mcp.json` -- so a plain re-run preserves a hand-customized model
         instead of resetting it to the template default, the same
         preserve-don't-reset behavior `upgrade` already applies;
      3. otherwise the template's default (a brand-new project).
    Invariant: a re-run never changes the model unless the caller passed it
    explicitly, because changing it invalidates every vector already indexed
    under the old model and breaks agreement with the shared memory-bank
    collection.
    """
    return (explicit or "").strip() or existing_embedding_model(existing_mcp) or template_default


def existing_memory_bank_model(existing_mcp: dict) -> str:
    """
    Returns the `EMBEDDING_MODEL` in an existing `.mcp.json`'s `memory-bank`
    block, or "" if there is no such block or it has no non-blank value.
    Tolerant of missing/odd-shaped blocks, like `existing_embedding_model`.
    """
    servers = existing_mcp.get(MCP_SERVERS_KEY) if isinstance(existing_mcp, dict) else None
    block = servers.get("memory-bank") if isinstance(servers, dict) else None
    env = block.get("env") if isinstance(block, dict) else None
    value = env.get("EMBEDDING_MODEL") if isinstance(env, dict) else None
    return value.strip() if isinstance(value, str) else ""


def resolve_memory_bank_embedding_model(explicit: str, existing_mcp: dict, template_default: str) -> str:
    """
    Which `EMBEDDING_MODEL` a (re-)run of `init` writes into `memory-bank`,
    from memory-bank's own sources only -- never the code-index
    model, because the shared collection is locked to whichever model created
    it and a change made for code search must not make `remember`/`recall`
    fail for every project:
      1. an explicit `--memory-bank-embedding-model` value;
      2. otherwise the existing `memory-bank` block's own value;
      3. otherwise the template's default (a brand-new install, or a config
         with no memory-bank block).
    """
    return (explicit or "").strip() or existing_memory_bank_model(existing_mcp) or template_default


def existing_memory_bank_follow(existing_mcp: dict) -> str:
    """
    Returns `MEMORY_BANK_FOLLOW_REPOS` from an existing `.mcp.json`'s
    `memory-bank` block, trimmed, or "" if there is no such block
    or no non-blank value. Tolerant of missing/odd-shaped blocks, like
    `existing_memory_bank_model`.
    """
    servers = existing_mcp.get(MCP_SERVERS_KEY) if isinstance(existing_mcp, dict) else None
    block = servers.get("memory-bank") if isinstance(servers, dict) else None
    env = block.get("env") if isinstance(block, dict) else None
    value = env.get(MEMORY_BANK_FOLLOW_REPOS_ENV) if isinstance(env, dict) else None
    return value.strip() if isinstance(value, str) else ""


def resolve_memory_bank_follow(explicit: Optional[str], existing_mcp: dict) -> str:
    """
    Which `MEMORY_BANK_FOLLOW_REPOS` a (re-)run of `init` writes,
    following `resolve_memory_bank_embedding_model`'s preserve-don't-reset rule:
      1. `None` (the flag was not passed): the existing `memory-bank` block's
         own value, so a plain re-run keeps the follow list instead of silently
         dropping it (the block is regenerated wholesale on every run);
      2. a string (the flag was passed): that value, trimmed. An explicit empty
         string clears the list, which is the one way to stop following
         everything from the CLI.
    """
    if explicit is None:
        return existing_memory_bank_follow(existing_mcp)
    return explicit.strip()


# ---------------------------------------------------------------------------
# Savings tracker offer
# ---------------------------------------------------------------------------
# The savings tracker is opt-in, and the `analytics` MCP server that serves
# /cr-savings and /cr-metrics is written only with it. Before this, a CLI user
# ran `init`, got a config with no `analytics` block, and met an unknown-tool
# error from those two skills with nothing saying why (only
# /cr-setup asked, as its Q4). `init` and `upgrade` now ask the
# same question with the same wording, from this one place so the two cannot
# drift apart from each other or from that skill.

# The values `savings_ledger.tracking_enabled()` accepts, case-insensitive and
# whitespace-trimmed. Duplicated rather than imported for the same reason
# `doctor_lib` does: this module must not load the savings stack.
TRACK_SAVINGS_TRUTHY = frozenset({"1", "true", "yes"})

# Same wording as the Q4 option descriptions in skills/cr-setup.
SAVINGS_TRACKER_ENABLED_DESCRIPTION = "Set CLAUDE_RUNWAY_TRACK_SAVINGS=1; also requires a shell export"
SAVINGS_TRACKER_DISABLED_DESCRIPTION = "No token savings tracking"

SAVINGS_TRACKER_SHELL_EXPORT_REMINDER = (
    "Export CLAUDE_RUNWAY_TRACK_SAVINGS=1 in your shell too (e.g. in ~/.zshrc/~/.bashrc, wherever `claude` is "
    "launched from): the generated hooks have no env block of their own and inherit the shell's environment, "
    "so without it they record no savings events."
)


def _mcp_server_block(mcp_json: dict, name: str) -> "Optional[dict]":
    servers = mcp_json.get(MCP_SERVERS_KEY) if isinstance(mcp_json, dict) else None
    block = servers.get(name) if isinstance(servers, dict) else None
    return block if isinstance(block, dict) else None


def has_analytics_block(mcp_json: dict) -> bool:
    """True when `mcp_json` already has an `analytics` MCP server block."""
    return _mcp_server_block(mcp_json, "analytics") is not None


def has_codebase_reviewer_block(mcp_json: dict) -> bool:
    """True when `mcp_json` already has a `codebase-reviewer` MCP server block."""
    return _mcp_server_block(mcp_json, CODEBASE_REVIEWER_SERVER) is not None


# What `init` and `upgrade` say about the one setting the reviewer server cannot
# work without. Defined once so the two cannot drift apart. They never write a
# default path or a default reviewers file: which models a user has, and what
# they should be asked to look for, is the user's to decide.
REVIEWERS_FILE_REQUIRED_WARNING = (
    "the codebase-reviewer server's REVIEWERS_FILE is not set. It is REQUIRED and has no default: until you "
    "point it at your own reviewers JSON file (the `env` block of the `codebase-reviewer` server in .mcp.json, "
    "or `init --reviewers-file PATH`), the server refuses to run any review and says so. No default path "
    "and no reviewers file were written."
)


def ask_codebase_reviewer(*, default_enabled: bool = False, input_fn=None, print_fn=print) -> bool:
    """
    Asks whether to add the opt-in `codebase-reviewer` MCP server and returns
    the answer, with the same blank-input and closed-stdin rules as
    `ask_savings_tracker`. Callers only ask on a terminal.

    Nothing calls this today: the server is not live, so `tools/setup_project.py`
    no longer passes it to `run_upgrade` as `offer_reviewer_fn`. It is kept so
    restoring the offer is a one-line change once the server ships.
    """
    input_fn = input_fn or input
    print_fn("")
    print_fn(
        "Local review loop (opt-in): adds the `codebase-reviewer` MCP server, which runs local models on LM Studio "
        "to review a change before Copilot does. It needs a reviewers file (the models, prompts and rubric) that "
        "you write yourself; REVIEWERS_FILE is required and has no default, and nothing here creates one."
    )
    hint = "[Y/n]" if default_enabled else "[y/N]"
    try:
        answer = input_fn(f"Add the codebase-reviewer server? {hint} ").strip().lower()
    except EOFError:
        print_fn(f"(no input available -- {'kept' if default_enabled else 'not added'})")
        return default_enabled
    if not answer:
        return default_enabled
    return answer in ("y", "yes")


def local_compress_tracks_savings(mcp_json: dict) -> bool:
    """True when the `local-compress` block's `CLAUDE_RUNWAY_TRACK_SAVINGS` is a truthy string."""
    block = _mcp_server_block(mcp_json, LOCAL_COMPRESS_SERVER)
    env = block.get("env") if block is not None else None
    raw = env.get(TRACK_SAVINGS_ENV) if isinstance(env, dict) else None
    return isinstance(raw, str) and raw.strip().lower() in TRACK_SAVINGS_TRUTHY


def ask_savings_tracker(*, default_enabled: bool = False, input_fn=None, print_fn=print) -> bool:
    """
    Asks whether to enable the savings tracker and returns the answer.

    Blank input takes `default_enabled`, which a caller sets when the project
    already tracks savings or already has the `analytics` block, so pressing
    Enter on a re-run keeps it rather than removing it. A closed stdin
    (`EOFError`) also takes the default instead of crashing. The question is
    only meaningful on a terminal; callers check that first and never call
    this for a non-interactive run. `input_fn=None` reads `input` at call
    time, not at import, so a test can patch `builtins.input`.
    """
    input_fn = input_fn or input
    print_fn("")
    print_fn(
        "Savings tracker (opt-in): counts what local compression saves, and adds the `analytics` MCP server "
        "that /cr-savings and /cr-metrics need (without it, both fail with an unknown-tool error)."
    )
    print_fn(f"  Enabled  - {SAVINGS_TRACKER_ENABLED_DESCRIPTION}")
    print_fn(f"  Disabled - {SAVINGS_TRACKER_DISABLED_DESCRIPTION}")
    hint = "[Y/n]" if default_enabled else "[y/N]"
    try:
        answer = input_fn(f"Enable the savings tracker? {hint} ").strip().lower()
    except EOFError:
        print_fn(f"(no input available -- {'kept enabled' if default_enabled else 'left disabled'})")
        return default_enabled
    if not answer:
        return default_enabled
    return answer in ("y", "yes")


# What an install that predates the compact embedding-model setting actually
# stored its compacts with -- must match
# `compact_mcp_server.LEGACY_COMPACT_EMBEDDING_MODEL`. Full model id, never the
# short name.
LEGACY_COMPACT_EMBEDDING_MODEL = "BAAI/bge-small-en"


def _server_env(existing_mcp: dict, name: str) -> "Optional[dict]":
    """The `env` dict of the named server block in an existing `.mcp.json`, or
    None when the block or its env is missing or oddly shaped."""
    servers = existing_mcp.get(MCP_SERVERS_KEY) if isinstance(existing_mcp, dict) else None
    block = servers.get(name) if isinstance(servers, dict) else None
    env = block.get("env") if isinstance(block, dict) else None
    return env if isinstance(env, dict) else None


def _non_blank(env: "Optional[dict]", key: str) -> str:
    value = env.get(key) if env is not None else None
    return value.strip() if isinstance(value, str) else ""


def resolve_compact_embedding_model(existing_mcp: dict, project_model: str) -> str:
    """
    Which `COMPACT_EMBEDDING_MODEL` a (re-)run of `init`, and the migration that
    moves the compact tools onto the `compact` server, writes. Unlike the
    code-index model there is no explicit-override flag: changing it only ever
    orphans stored compacts, so a re-run must never do that on its own:
      1. the compact server block's own non-blank `COMPACT_EMBEDDING_MODEL` is
         kept (the compact tools already live there). That block is the
         `compact` block or, on an install from before the rename, the one old
         compact-server block found by what it launches (`init` replaces that
         block, so its value must be read here or it is lost);
      2. otherwise, an existing `local-compress` block is where a pre-move
         install's compacts were configured: its non-blank `EMBEDDING_MODEL`
         is kept;
      3. otherwise, ANY existing toolkit config (a compact server block as in
         step 1, or a `local-compress` block) is pinned to the legacy model. A missing `local-compress`
         block does not prove no compact was ever stored: a full setup later
         re-run with `--qdrant-only` deletes that block but leaves its
         compacts in Qdrant, and every compact stored before this setting
         existed was embedded with the legacy model. Guessing wrong the other
         way orphans them; guessing legacy for a project that never stored a
         compact costs nothing, since its first compact simply creates the
         collection under that model;
      4. only a config with neither block (genuinely empty, or holding just
         unrelated servers) uses the project model.
    """
    compact_key = _compact_server_block_key(existing_mcp)
    compact_value = _non_blank(_server_env(existing_mcp, compact_key), "COMPACT_EMBEDDING_MODEL") if compact_key else ""
    if compact_value:
        return compact_value
    compress_value = _non_blank(_server_env(existing_mcp, LOCAL_COMPRESS_SERVER), "EMBEDDING_MODEL")
    if compress_value:
        return compress_value
    servers = existing_mcp.get(MCP_SERVERS_KEY) if isinstance(existing_mcp, dict) else None
    if compact_key or (isinstance(servers, dict) and isinstance(servers.get(LOCAL_COMPRESS_SERVER), dict)):
        return LEGACY_COMPACT_EMBEDDING_MODEL
    return project_model


def _compact_server_block_key(existing_mcp: dict) -> str:
    """The key of this project's compact server block: `compact`, else the one
    old compact-server block found by what it launches. "" when there is
    neither, or more than one old block (nothing to pick from safely)."""
    servers = existing_mcp.get(MCP_SERVERS_KEY) if isinstance(existing_mcp, dict) else None
    if not isinstance(servers, dict):
        return ""
    if isinstance(servers.get("compact"), dict):
        return "compact"
    old = old_compact_server_keys(existing_mcp)
    return old[0] if len(old) == 1 else ""


# (event, script filename) for every hook this toolkit's templates define,
# split into two groups:
#   - _CORE_HOOK_SCRIPTS: written for EVERY project regardless of
#     --qdrant-only/local-compress config -- today, just record_session_id.py
#     (registered under SessionStart and SessionEnd), which keeps
#     libs/session_id_lib.py's SHADOW_FILE strategy actually populated.
#     SessionStart replaced PostToolUse: the '.*' PostToolUse
#     matcher fired on EVERY tool call (~400ms Python startup × N calls on
#     Windows), while SessionStart fires exactly once per session lifecycle
#     event (startup/resume/clear/compact/fork).
#   - _COMPRESS_HOOK_SCRIPTS: only written when local-compress is configured
#     (include_compress=True below) -- the pre-existing three hooks.
# _TOOLKIT_HOOK_SCRIPTS (both groups combined) is the single source of truth
# for _is_toolkit_owned_hook below (which recognizes a block as ours by
# script filename alone, independent of the mutable path/matcher/array
# position around it) -- keeping every group derived from the same tuples is
# what stops them from silently drifting apart if a script is ever renamed
# or a new hook added.
# Shared with upgrade_lib (the add-the-hook migration) and doctor_lib (the present/missing
# check) so the three cannot disagree about the script name.
PR_ROUND_CAPTURE_HOOK_SCRIPT = "session_end_pr_rounds.py"
_CORE_HOOK_SCRIPTS = (
    ("SessionStart", "record_session_id.py"),
    ("SessionEnd", "record_session_id.py"),
    # Records the session's PR review rounds to metrics.db. Installed with
    # the base hooks, but a silent no-op until CLAUDE_RUNWAY_CAPTURE_PR_ROUNDS is on.
    ("SessionEnd", PR_ROUND_CAPTURE_HOOK_SCRIPT),
)
_COMPRESS_HOOK_SCRIPTS = (
    ("PostToolUse", "compress_output.py"),
    ("PreToolUse", "redirect_webfetch_to_fetch_url.py"),
    ("SessionEnd", "session_end_savings.py"),
)
_TOOLKIT_HOOK_SCRIPTS = _CORE_HOOK_SCRIPTS + _COMPRESS_HOOK_SCRIPTS

# The compress hook's pre-rename filename. Existing installs' settings.json
# still reference it, so it must stay RECOGNIZED as toolkit-owned (otherwise
# `init` would treat that block as a user's own hook and append a second,
# new-named block beside it, double-compressing every tool call). It is
# deliberately NOT in _COMPRESS_HOOK_SCRIPTS: nothing generates it anymore.
# Shared with upgrade_lib (the rename migration) and doctor_lib (the stale-
# registration check) so the three can't disagree about the old name.
LEGACY_COMPRESS_HOOK_SCRIPT = "compress_bash_output.py"
COMPRESS_HOOK_SCRIPT = "compress_output.py"


def _find_and_patch_block(blocks: list, script_name: str, *, command: str, args: list) -> bool:
    """
    Finds the (single) block in `blocks` whose FIRST inner hook's args
    reference `script_name` by basename, and patches its command/args in
    place. Matching by script basename (not array position) so the
    template's own block ORDER is free to change without this needing to
    track index numbers per event -- the same basename-matching principle
    _is_toolkit_owned_hook already uses for the identical reason (a moved
    tools-repo checkout / recreated venv / reordered template must still be
    recognized). Returns True if a block was found and patched, False
    otherwise (the caller treats "not found" as a template bug, since every
    script in _TOOLKIT_HOOK_SCRIPTS is expected to have exactly one
    matching block in the real settings.json.template).
    """
    for block in blocks:
        inner_hooks = block.get("hooks") or []
        if not inner_hooks:
            continue
        first_args = inner_hooks[0].get("args") or []
        if first_args and Path(first_args[-1]).name == script_name:
            inner_hooks[0]["command"] = command
            inner_hooks[0]["args"] = args
            return True
    return False


def _strip_block_for_script(blocks: list, script_name: str) -> list:
    """Returns `blocks` with any block whose first inner hook references
    `script_name` removed entirely -- used to drop a compress-gated
    template block outright (not just leave it unpatched, which would ship
    with unresolved REPLACE-WITH-VENV-PYTHON/.../ placeholders) when
    include_compress=False."""
    kept = []
    for block in blocks:
        inner_hooks = block.get("hooks") or []
        first_args = inner_hooks[0].get("args") if inner_hooks else []
        if inner_hooks and first_args and Path(first_args[-1]).name == script_name:
            continue
        kept.append(block)
    return kept


def build_settings_hooks(
    template: dict, *, venv_python: Path, tools_repo_dir: Path, include_compress: bool = True
) -> dict:
    """
    Returns a fresh `hooks` dict (SessionStart/PostToolUse/PreToolUse/SessionEnd)
    with every REPLACE-WITH-VENV-PYTHON / /absolute/path/to/tools-repo/...
    placeholder resolved. Mirrors build_mcp_servers()'s "patch known fields,
    don't blind-replace" approach.

    `_CORE_HOOK_SCRIPTS` are ALWAYS patched and kept, regardless of
    `include_compress` (record_session_id.py is base install).
    `_COMPRESS_HOOK_SCRIPTS` are patched and kept only when
    `include_compress=True`; when False, their template blocks are dropped
    from the returned dict entirely (not merely left unpatched) -- the
    EVENT KEY itself is deliberately still present with a (possibly empty)
    list rather than removed, so a caller merging this into an EXISTING
    settings.json (see merge_settings_hooks) still processes that event and
    strips any stale compress-gated block a PRIOR full setup left there,
    even when this run contributes nothing new for it.
    """
    hooks = copy.deepcopy(template["hooks"])
    venv_python_str = venv_python.as_posix()
    # See build_mcp_servers()'s matching comment -- no .resolve() here either.
    tools_repo_str = Path(tools_repo_dir).as_posix()

    for event, script_name in _CORE_HOOK_SCRIPTS:
        blocks = hooks.get(event, [])
        if not _find_and_patch_block(
            blocks, script_name, command=venv_python_str, args=[f"{tools_repo_str}/hooks/{script_name}"]
        ):
            raise RuntimeError(
                f"setup_project_lib bug: no template block found for core hook {script_name!r} under {event!r}"
            )

    for event, script_name in _COMPRESS_HOOK_SCRIPTS:
        blocks = hooks.get(event, [])
        if include_compress:
            if not _find_and_patch_block(
                blocks, script_name, command=venv_python_str, args=[f"{tools_repo_str}/hooks/{script_name}"]
            ):
                raise RuntimeError(
                    f"setup_project_lib bug: no template block found for {script_name!r} under {event!r}"
                )
        else:
            hooks[event] = _strip_block_for_script(blocks, script_name)

    return hooks


# Every MCP server name this toolkit could ever generate -- NOT just the
# ones present in a given run's generated_servers. merge_mcp_json needs the
# full set (not only what this run produced) to correctly REMOVE a
# toolkit-owned server a prior run added but this run omits (e.g.
# `--qdrant-only` after a previous run had configured local-compress) --
# see merge_mcp_json's docstring.
#
# `codebase-reviewer` is deliberately NOT in this tuple. Every other opt-in
# block here (local-compress, analytics) is reset to each run's flags, so a bare
# re-run drops it. The reviewer block holds the path to the user's own reviewers
# file, which no flag of this run can reconstruct, so `run_setup` keeps an
# existing block (carrying its REVIEWERS_FILE and limits over) instead of
# letting this merge remove it.
_OWNED_MCP_SERVER_KEYS = ("compact", CODEBASE_INDEXER_SERVER, "memory-bank", LOCAL_COMPRESS_SERVER, "analytics")

# What an old compact-server block launches, under whatever key it was given:
# this toolkit's pre-rename script, or the third-party console script it replaced.
OLD_COMPACT_SERVER_SCRIPTS = ("qdrant_mcp_server.py", "mcp-server-qdrant", "mcp-server-qdrant.exe")
# A package version pinned on a `uvx`/`pipx run` argument: `mcp-server-qdrant@0.7.1`,
# `mcp-server-qdrant==0.7.1`.
_LAUNCHER_VERSION_SUFFIX = re.compile(r"(?:@|==)[^\\/]+$")


def strip_launcher_version(name: str) -> str:
    """`name` without a trailing `@<version>` or `==<version>` pin."""
    return _LAUNCHER_VERSION_SUFFIX.sub("", name)


def launcher_keys(mcp_json: dict, script_names: "tuple[str, ...]") -> "list[str]":
    """Keys of every server block whose `command` or one of its `args` has a
    basename (split on `/` and `\\`, version pin dropped) in `script_names`, so
    the key the user chose does not matter."""
    servers = mcp_json.get(MCP_SERVERS_KEY) if isinstance(mcp_json, dict) else None
    if not isinstance(servers, dict):
        return []
    found = []
    for key, block in servers.items():
        if not isinstance(block, dict):
            continue
        candidates = [block.get("command")]
        args = block.get("args")
        if isinstance(args, list):
            candidates.extend(args)
        if any(
            isinstance(v, str) and strip_launcher_version(re.split(r"[\\/]", v)[-1]) in script_names
            for v in candidates
        ):
            found.append(key)
    return found


_OWN_OLD_COMPACT_SCRIPTS = ("qdrant_mcp_server.py",)
_THIRD_PARTY_QDRANT_SCRIPTS = ("mcp-server-qdrant", "mcp-server-qdrant.exe")


def old_compact_server_keys(mcp_json: dict) -> "list[str]":
    """
    Keys of every block that launches an old compact server, whatever the user
    named it, in `.mcp.json` order. A block launching this toolkit's own
    `qdrant_mcp_server.py` always counts: that script was only ever ours. A
    block launching the third-party `mcp-server-qdrant` counts only while there
    is no `compact` block yet: that is the pre-upgrade install it stands for,
    while next to a `compact` block it is a general-purpose Qdrant server of
    the user's own, which `init` and `upgrade` leave alone.
    """
    servers = mcp_json.get(MCP_SERVERS_KEY) if isinstance(mcp_json, dict) else None
    if not isinstance(servers, dict):
        return []
    found = set(launcher_keys(mcp_json, _OWN_OLD_COMPACT_SCRIPTS))
    if not isinstance(servers.get("compact"), dict):
        found.update(launcher_keys(mcp_json, _THIRD_PARTY_QDRANT_SCRIPTS))
    return [key for key in servers if key in found]


def merge_mcp_json(existing: dict, generated_servers: dict, *, owned_keys: tuple = _OWNED_MCP_SERVER_KEYS) -> dict:
    """
    Merges `generated_servers` into an existing `.mcp.json`'s "mcpServers"
    map without touching any OTHER server a project may already have
    configured (e.g. a project-specific custom MCP server) -- only keys in
    `owned_keys` are ever added, overwritten, or removed.

    `owned_keys` is deliberately the full set this toolkit could ever
    generate, not just `generated_servers`' keys THIS run: found in review that omitting
    a key from `generated_servers` (e.g. running
    `--qdrant-only` after an earlier run had configured `local-compress`)
    previously left that stale entry in place, since a plain dict `.update`
    only ever adds/overwrites keys it's given and never removes anything.
    Any `owned_keys` member missing from `generated_servers` is now
    explicitly dropped from the existing config before the update, so
    `--qdrant-only` actually results in `local-compress` being absent.
    """
    merged = copy.deepcopy(existing)
    servers = merged.setdefault(MCP_SERVERS_KEY, {})
    for key in owned_keys:
        if key not in generated_servers:
            servers.pop(key, None)
    servers.update(generated_servers)
    return merged


# Every script filename (basename, not full path) this toolkit's hooks
# generate -- used by _is_toolkit_owned_hook below.
_TOOLKIT_HOOK_SCRIPT_NAMES = frozenset(name for _, name in _TOOLKIT_HOOK_SCRIPTS) | {LEGACY_COMPRESS_HOOK_SCRIPT}


def _is_toolkit_owned_hook(hook: dict) -> bool:
    """
    True if this single INNER hook entry (one item of a block's "hooks"
    list, not the whole block) invokes one of this toolkit's own scripts --
    checked by whether any of its args end with one of this toolkit's own
    script FILENAMES (a basename match, not a full-path/command match).

    Basename is the one thing that stays stable across a moved tools-repo
    checkout, a venv recreated at a new path, or a future template matcher
    update -- unlike comparing the old entry's exact command/args strings
    (an earlier approach), which is what let a *stale* entry through
    unrecognized: found in review that re-running after any of
    those changes appended a second block instead of replacing the first,
    leaving the stale one's now-nonexistent command wired up to fire on
    every matching event indefinitely.
    """
    return any(Path(a).name in _TOOLKIT_HOOK_SCRIPT_NAMES for a in hook.get("args", []))


def _strip_toolkit_owned_inner_hooks(block: dict) -> Optional[dict]:
    """
    Returns a copy of `block` with any toolkit-owned INNER hook entry (see
    _is_toolkit_owned_hook) removed, or None if nothing is left afterward
    (signaling the caller should drop the whole block object).

    Operates at INNER-HOOK granularity, not whole-BLOCK granularity, because
    a single block's "hooks" list can hold more than one entry sharing the
    same matcher -- e.g. a user manually adding their own custom hook
    alongside this toolkit's `compress_output.py` entry in the SAME
    block object, rather than as a separate top-level block. Found in review and
    confirmed by reproducing it directly: an earlier
    whole-block check discarded that entire block -- including the user's
    unrelated custom entry -- the moment ANY inner hook in it matched a
    toolkit script name, silently deleting configuration this toolkit does
    not own.
    """
    remaining = [h for h in block.get("hooks", []) if not _is_toolkit_owned_hook(h)]
    if not remaining:
        return None
    residual = copy.deepcopy(block)
    residual["hooks"] = remaining
    return residual


def merge_settings_hooks(existing: dict, generated_hooks: dict) -> dict:
    """
    Merges `generated_hooks` into an existing `.claude/settings.json`'s
    "hooks" map, preserving any unrelated existing hook blocks/inner hook
    entries (e.g. a project's own custom PostToolUse hook, even one sharing
    a block with this toolkit's own) and REPLACING -- not duplicating --
    whatever this toolkit generated in a prior run. "Generated by this
    toolkit before" is decided at the INNER-HOOK level by
    _strip_toolkit_owned_inner_hooks (a script-basename match), not by
    comparing an old block's exact command/args to the new one and not by
    discarding a whole block just because ONE of its inner entries matches
    -- see that function's docstring for why both distinctions matter. A
    moved tools-repo checkout / changed venv / updated matcher still results
    in exactly one up-to-date entry per event instead of a stale one
    lingering alongside a fresh duplicate. Returns the full top-level
    document (ready to write as-is).
    """
    merged = copy.deepcopy(existing)
    target_hooks = merged.setdefault("hooks", {})
    for event, blocks in generated_hooks.items():
        existing_blocks = target_hooks.setdefault(event, [])
        cleaned_blocks = [
            residual
            for residual in (_strip_toolkit_owned_inner_hooks(b) for b in existing_blocks)
            if residual is not None
        ]
        cleaned_blocks.extend(copy.deepcopy(b) for b in blocks)
        existing_blocks[:] = cleaned_blocks
    return merged


def strip_toolkit_hooks(existing: dict) -> dict:
    """
    Removes any toolkit-owned INNER hook entry (see
    _strip_toolkit_owned_inner_hooks) from an existing `.claude/
    settings.json`'s "hooks" map, leaving any unrelated hook entries/blocks
    and every other top-level key untouched -- including a block that mixed
    this toolkit's own hook with a user's unrelated one, where only the
    toolkit's entry is removed and the block survives with the rest intact.

    Unlike merge_settings_hooks (which ADDS/refreshes this toolkit's own
    entries), this ACTIVELY REMOVES them with nothing to replace them with --
    used for `--qdrant-only`. Found in review: `--qdrant-only`
    correctly omitted `local-compress` from the generated `.mcp.json` (see
    merge_mcp_json), but previously left settings.json completely untouched
    either way, so a repo that had a prior FULL setup (local-compress +
    hooks) still had compress_output.py/session_end_savings.py firing
    on every matching event, and the PreToolUse hook still denying WebFetch
    and redirecting to a `fetch_url` tool that's no longer configured --
    both silently broken rather than genuinely "qdrant only".
    """
    if "hooks" not in existing:
        return copy.deepcopy(existing)
    merged = copy.deepcopy(existing)
    target_hooks = merged["hooks"]
    for event in list(target_hooks.keys()):
        target_hooks[event] = [
            residual
            for residual in (_strip_toolkit_owned_inner_hooks(b) for b in target_hooks[event])
            if residual is not None
        ]
    return merged


def default_skills_dir(home_dir: Path) -> Path:
    """
    Default install destination for `plan_skill_installs` below
    -- `~/.claude/skills/`, the SAME user-level location
    `docs/session-continuity.md`/`docs/savings-tracker.md` already document
    installing skills to by hand ("install globally... only once"), and
    what `/cr-resume`'s own per-project scoping (by current directory name,
    not by install location) already assumes. `--skills-dir` overrides this
    for e.g. a per-project `<repo>/.claude/skills` install instead.
    """
    return home_dir / ".claude" / "skills"


def split_skill_frontmatter(data: bytes) -> "tuple[bytes, bytes]":
    """
    Splits a SKILL.md's raw bytes into `(frontmatter_prefix, body)`.
    `frontmatter_prefix` is everything from the opening `---` line
    through the closing `---` line PLUS the blank line(s) after it, so
    `frontmatter_prefix + body == data` always holds; it is `b""` when
    `data` has no frontmatter block.

    Why this exists: every shipped `skills/*/SKILL.md` carries `name`/
    `description` frontmatter (a skill needs it to be listed with a real
    description), but an installed copy may carry its own, hand-edited
    block, or none at all (an install made before the shipped files had
    one). A raw byte comparison would call a copy whose header differs from
    the shipped one "update" on EVERY run. The decision (see
    `plan_skill_installs`): the installed
    copy's frontmatter is the USER'S (it may carry a hand-edited
    description), so it is preserved verbatim and only the body is compared
    and replaced. Never delete it, never invent one.

    Operates on bytes and tolerates CRLF line endings, so it is safe on a
    copy saved by a Windows editor. An opening fence with no closing fence
    is not frontmatter (returns `b""` prefix): there is no well-defined
    boundary to preserve, so the whole file is treated as body.
    """
    # A UTF-8 BOM before the opening fence (common from Windows editors) is
    # not part of the fence line: skip it for detection but keep its bytes in
    # the returned prefix, so the file is still recognised as having
    # frontmatter and a refresh keeps the BOM along with the block.
    bom = b"\xef\xbb\xbf" if data.startswith(b"\xef\xbb\xbf") else b""
    lines = data[len(bom):].splitlines(keepends=True)
    if not lines or lines[0].rstrip() != b"---":
        return b"", data
    close = next((i for i in range(1, len(lines)) if lines[i].rstrip() == b"---"), None)
    if close is None:
        return b"", data
    end = close + 1
    while end < len(lines) and lines[end].strip() == b"":
        end += 1
    prefix = bom + b"".join(lines[:end])
    return prefix, data[len(prefix):]


@dataclass
class SkillInstallPlan:
    """
    One entry per skill directory found under `tools_repo_dir/skills/`
    -- `name` is the skill's directory name (e.g.
    "my-compact"), `action` is one of "install" (dest doesn't exist yet),
    "up_to_date" (dest already holds exactly what this plan would write --
    nothing to do), or "update" (dest exists but differs -- overwrite).
    `content` is the FULL text this plan would write to `dest`: the shipped
    SKILL.md, preceded by the installed copy's own frontmatter block when it
    has one (`frontmatter_preserved`), already computed here so a
    caller can write it without touching `source` again (and so
    --dry-run/tests never need to re-read the file to report what WOULD be
    written). Bytes that are not valid UTF-8 inside a preserved frontmatter
    block round-trip via `surrogateescape` (see `SKILL_TEXT_ERRORS`).
    """

    name: str
    action: str
    source: Path
    dest: Path
    content: str
    frontmatter_preserved: bool = False
    # Every other file that sits beside SKILL.md in the shipped skill folder
    # (`cr-load-context` keeps its facts script in its folder).
    # Empty for a skill that is just a SKILL.md, which is every skill before
    # that one. `action` above already folds these in: a changed extra file
    # makes an installed skill "update", so `upgrade`'s refresh (which only
    # touches "update") brings the script along with the instructions.
    extra_files: "list[SkillExtraFile]" = field(default_factory=list)


@dataclass
class SkillExtraFile:
    """
    One non-SKILL.md file shipped in a skill folder: `action` is
    "install" (dest missing), "up_to_date" (byte-identical) or "update"
    (differs). `data` is the exact bytes to write; unlike SKILL.md there is no
    frontmatter rule, because a script has none and the installed copy is
    never the user's to hand-edit the way a skill's description is.
    """

    name: str
    action: str
    source: Path
    dest: Path
    data: bytes


def _plan_skill_extra_files(skill_dir: Path, dest_dir: Path) -> "list[SkillExtraFile]":
    """
    Plans the files beside SKILL.md in `skill_dir`: every regular,
    non-hidden file directly in the folder other than SKILL.md, sorted by name.
    Not recursive on purpose: a skill is one flat folder, and `setup.py`'s wheel
    globs the same set (`_skill_data_files`), so a clone and a pipx/uv install
    ship and copy the same files. Raw bytes both ways, for the same line-ending
    reason `plan_skill_installs` gives for SKILL.md.
    """
    extras: list = []
    for source in sorted(skill_dir.iterdir()):
        if source.name == "SKILL.md" or source.name.startswith(".") or not source.is_file():
            continue
        data = source.read_bytes()
        dest = dest_dir / source.name
        if not dest.is_file():
            action = "install"
        elif dest.read_bytes() == data:
            action = "up_to_date"
        else:
            action = "update"
        extras.append(SkillExtraFile(name=source.name, action=action, source=source, dest=dest, data=data))
    return extras


# The one error handler used to decode/encode skill text, shared with
# tools/setup_project.py's _atomic_write so a preserved frontmatter block
# that is not valid UTF-8 survives the round trip instead of crashing the
# run or being silently dropped. For valid UTF-8 it behaves
# exactly like plain "strict".
SKILL_TEXT_ERRORS = "surrogateescape"


def plan_skill_installs(tools_repo_dir: Path, skills_dir: Path) -> list:
    """
    Read-only planning step for `claude-runway-setup init --install-skills`
    and `upgrade`'s skill refresh -- scans
    `tools_repo_dir/skills/*/SKILL.md` (the shipped
    source of truth: the SAME path for a clone and a pipx/`uv tool install`,
    since `skills/` is shipped as wheel data files (setup.py's `data_files()`)
    landing as a sibling of `libs/tools/mcpservers/templates/hooks` under `<env>/src/`,
    exactly the same "sibling directories" arithmetic every other
    TOOLS_REPO_DIR-relative path in this module already relies on) and
    reports what installing into `skills_dir` would do to each one -- never
    writes anything itself. Mirrors `run_setup`'s own "pure computation, the
    CLI does the actual writing" split, so this stays trivially testable
    with only tmp directories, no mocking of file I/O needed.

    Frontmatter rule: when the installed copy has a frontmatter block, it is
    preserved and only the body is compared/replaced
    (`split_skill_frontmatter`). So an installed copy that differs from the
    shipped one ONLY by its frontmatter is "up_to_date" (no perpetual false
    "update"), and an "update" rewrites the body while keeping the user's
    frontmatter. A fresh "install" writes the shipped source as-is, which
    carries its own `name`/`description` header. An installed copy's own
    block STILL wins over the shipped one; only an installed copy with no
    frontmatter (an install made before the shipped files had one) gets the
    shipped file whole, header included, which is how `upgrade` repairs it.

    Files beside `SKILL.md` (a skill's own script) are planned and
    installed with it, byte for byte, as `SkillInstallPlan.extra_files`.

    A skill directory is recognised by its `SKILL.md`; a skill directory without one
    (shouldn't happen for anything shipped by this repo, but a defensive
    skip rather than a crash for e.g. a stray non-skill directory someone
    drops under `skills/`) is silently omitted from the plan. Returns `[]`
    if `tools_repo_dir/skills` doesn't exist at all, rather than raising --
    letting a caller decide how to report "nothing to install" is more
    useful than forcing every caller to handle a missing-directory
    exception for what may just be an unusual install layout.

    Sorted by skill name for stable, deterministic output across runs (a
    plain `Path.iterdir()` order isn't guaranteed) -- matters for both
    human-readable --dry-run output and assertion-friendly tests.
    """
    plans: list = []
    skills_root = Path(tools_repo_dir) / "skills"
    if not skills_root.is_dir():
        return plans
    skills_dir = Path(skills_dir)
    for skill_dir in sorted(p for p in skills_root.iterdir() if p.is_dir()):
        source = skill_dir / "SKILL.md"
        if not source.is_file():
            continue
        # Read as raw bytes then decode, NOT source.read_text():
        # read_text() opens in universal-newlines text
        # mode, which silently translates a CRLF source's line endings to
        # bare "\n" -- lossy on every platform, and specifically broken on
        # Windows once combined with _atomic_write's own text-mode write
        # (which re-translates "\n" back to the PLATFORM's line ending,
        # CRLF there): the written dest then has CRLF bytes while `content`
        # (and every future run's freshly re-read `content`) has bare "\n",
        # so the byte comparison below never matches and every install
        # perpetually reports (and rewrites) as "update", never "up_to_date".
        # Reading raw bytes here, and _atomic_write below writing raw bytes
        # right back with no text-mode translation on either end, keeps
        # this byte-for-byte round-trippable regardless of platform or
        # what line-ending style the shipped SKILL.md actually uses.
        source_bytes = source.read_bytes()
        content = source_bytes.decode("utf-8")
        dest = skills_dir / skill_dir.name / "SKILL.md"
        preserved = False
        if not dest.exists():
            action = "install"
        else:
            # Compare raw bytes, not decoded text:
            # a pre-existing dest SKILL.md a user hand-edited and saved in a
            # non-UTF-8 encoding would otherwise raise UnicodeDecodeError
            # here, crashing the entire --install-skills run before the
            # documented "different -> update" path ever got a chance to
            # run. Reading bytes on both sides needs no decoding of dest at
            # all -- source is always our own shipped UTF-8 content
            # (already read above), so encoding it once and comparing bytes
            # is both simpler and more precise than a lossy decode (e.g.
            # errors="replace") would be.
            dest_bytes = dest.read_bytes()
            # The installed copy's own frontmatter always wins.
            # It is carried over in front of the shipped BODY -- if a future
            # shipped source gains frontmatter of its own, that block is
            # dropped from what is written (an installed copy already has
            # one, which is the user's to keep), so a refresh can never
            # replace or delete it. An installed copy with NO frontmatter
            # gets the shipped file whole, frontmatter included if any.
            prefix = split_skill_frontmatter(dest_bytes)[0]
            if prefix:
                source_body = split_skill_frontmatter(source_bytes)[1]
                content = prefix.decode("utf-8", errors=SKILL_TEXT_ERRORS) + source_body.decode("utf-8")
                preserved = True
            if dest_bytes == content.encode("utf-8", errors=SKILL_TEXT_ERRORS):
                action = "up_to_date"
            else:
                action = "update"
        extras = _plan_skill_extra_files(skill_dir, dest.parent)
        # An installed skill whose SKILL.md is current but whose script is
        # missing or stale is still out of date: without this,
        # `upgrade`'s refresh, which only touches "update", would never ship
        # the script to a skill installed before it had one.
        if action == "up_to_date" and any(e.action != "up_to_date" for e in extras):
            action = "update"
        plans.append(
            SkillInstallPlan(
                name=skill_dir.name, action=action, source=source, dest=dest, content=content,
                frontmatter_preserved=preserved, extra_files=extras,
            )
        )
    return plans


# ---------------------------------------------------------------------------
# CLAUDE.md: the usage guidance a configured project needs.
#
# `.mcp.json` gives Claude the tools; the sections of `templates/CLAUDE.md.template`
# tell it when to reach for each one (and when not to). Until `init` wrote them,
# only `/cr-setup` (which needs a full clone) did, so a pipx/`uv
# tool install` user got working servers and no guidance. The template is read
# from `run_setup`'s `templates_dir`, the same place `mcp.json.template` comes
# from: `<env>/src/templates/` in a tool install (setup.py ships every
# `templates/*.template`), the checkout's `templates/` otherwise.
# ---------------------------------------------------------------------------

CLAUDE_MD_TEMPLATE_NAME = "CLAUDE.md.template"
CLAUDE_MD_FILENAME = "CLAUDE.md"

CLAUDE_MD_QDRANT_HEADING = "## Vector memory (Qdrant MCP)"
CLAUDE_MD_MEMORY_BANK_HEADING = "## Durable memory (memory-bank MCP)"
CLAUDE_MD_COMPRESS_HEADING = "## Local compression (LM Studio MCP)"
CLAUDE_MD_ANALYTICS_HEADING = "## Analytics (opt-in MCP server)"
CLAUDE_MD_REVIEWER_HEADING = "## Local review (opt-in MCP server)"

# Every section `init` manages, in template order (which is also the order
# missing sections are appended in). Each is tied to the server it describes,
# and `init` keeps the two in step: a section is added when its server is in
# the `.mcp.json` this run writes and removed when it is not, so CLAUDE.md
# never points Claude at tools that are not connected (the template's own
# "only include a section if that project actually has the corresponding MCP
# server configured" rule). The template's "Setup and diagnostics" section is
# deliberately NOT here: it depends on which skills a person installed, which
# nothing in `.mcp.json` records, so `init` leaves it to them.
CLAUDE_MD_SECTION_SERVERS = (
    (CLAUDE_MD_QDRANT_HEADING, "compact"),
    (CLAUDE_MD_MEMORY_BANK_HEADING, "memory-bank"),
    (CLAUDE_MD_COMPRESS_HEADING, LOCAL_COMPRESS_SERVER),
    (CLAUDE_MD_ANALYTICS_HEADING, "analytics"),
    (CLAUDE_MD_REVIEWER_HEADING, CODEBASE_REVIEWER_SERVER),
)

# A level-1 or level-2 ATX heading ends a section. A level-3+ heading inside a
# section is part of it. Up to three leading spaces are still a heading in
# Markdown; four make it an indented code block.
_SECTION_BOUNDARY_RE = re.compile(r"^ {0,3}#{1,2}(?:[ \t]|$)")
# Opening/closing line of a fenced code block (``` or ~~~, up to three spaces in).
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


def _heading_line_indices(lines: list) -> list:
    """
    Indices of the level-1/2 heading lines in `lines`, skipping anything
    inside a fenced code block, so a `## ...` line that is an example inside a
    fence is never mistaken for a section boundary (or for a section that is
    already present). A fence closes on a run of the same character at least
    as long as the one that opened it, as in CommonMark.
    """
    indices = []
    fence: Optional[str] = None
    for i, line in enumerate(lines):
        text = line.rstrip("\r\n")
        match = _FENCE_RE.match(text)
        if fence is None:
            if match:
                fence = match.group(1)
            elif _SECTION_BOUNDARY_RE.match(text):
                indices.append(i)
        elif match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence):
            # Only a bare fence closes one: text after the closing run would
            # make it an info string, which CommonMark only allows on an opener.
            if not text.strip()[len(match.group(1)):].strip():
                fence = None
    return indices


def _is_heading(line: str, heading: str) -> bool:
    """Whether `line` is exactly `heading` (trailing whitespace and the line ending ignored)."""
    return line.rstrip() == heading


def _section_spans(lines: list, heading: str) -> list:
    """
    `(start, end)` line-index spans of every section headed exactly `heading`
    (outside fenced code), `end` exclusive: from the heading line through to
    the next level-1/2 heading, or the end of the file.
    """
    boundaries = _heading_line_indices(lines)
    spans = []
    for pos, start in enumerate(boundaries):
        if _is_heading(lines[start], heading):
            end = boundaries[pos + 1] if pos + 1 < len(boundaries) else len(lines)
            spans.append((start, end))
    return spans


def extract_claude_md_sections(template_text: str) -> dict:
    """
    `{heading: section text}` for every heading in `CLAUDE_MD_SECTION_SERVERS`,
    cut verbatim from the CLAUDE.md template: the heading line through the
    last non-blank line before the next level-1/2 heading (or the end of the
    file), with `\\n` line endings and no trailing newline. The HTML comment at
    the top of the template sits before the first heading, so it is never part
    of a section. Raises `ValueError` naming any managed heading the template
    lacks: that is a template/code mismatch to fix here, not something to
    paper over by writing a CLAUDE.md without the section.
    """
    lines = template_text.splitlines()
    sections = {}
    missing = []
    for heading, _server in CLAUDE_MD_SECTION_SERVERS:
        spans = _section_spans(lines, heading)
        if not spans:
            missing.append(heading)
            continue
        start, end = spans[0]
        body = lines[start:end]
        while body and not body[-1].strip():
            body.pop()
        sections[heading] = "\n".join(body)
    if missing:
        raise ValueError(f"setup_project_lib bug: {CLAUDE_MD_TEMPLATE_NAME} has no section(s) {missing}")
    return sections


def wanted_claude_md_headings(mcp_servers: dict) -> list:
    """
    The managed headings whose server is in `mcp_servers` (the `mcpServers`
    of the `.mcp.json` this run writes), in template order.
    """
    return [heading for heading, server in CLAUDE_MD_SECTION_SERVERS if server in mcp_servers]


@dataclass
class ClaudeMdPlan:
    """
    What `init` does to the target's CLAUDE.md. `content` is the full text to
    write, or None when the file is already in the wanted state (nothing to
    write: re-running `init` never rewrites it). `created` is True when the
    file does not exist yet. `added`/`removed` name the headings (without the
    leading `## `) for the CLI to report.
    """

    path: Path
    content: Optional[str]
    created: bool
    added: list = field(default_factory=list)
    removed: list = field(default_factory=list)


def plan_claude_md(existing_text: Optional[str], sections: dict, wanted: list) -> "tuple[Optional[str], list, list]":
    """
    Pure computation of the new CLAUDE.md text. Returns `(content, added,
    removed)`, `content` None when nothing changes.

    `existing_text` None means there is no CLAUDE.md: the result is the
    `wanted` sections, a blank line apart. Otherwise the file is edited, and
    only in two ways, so nothing a person wrote is lost:
      - a managed section NOT in `wanted` is removed: its heading line through
        to the next level-1/2 heading (or the end of the file). When it ran to
        the end of the file, the blank lines before it go too, so the file
        does not end in a gap. Every copy of it goes, should there be two.
      - a `wanted` section with no heading line in the file is appended, after
        one blank line, in template order. A section already present is left
        exactly as it is, even if its text differs from the template's now:
        it may have been edited on purpose, and replacing it is not this
        step's call.
    The file's own line ending is kept (CRLF if it uses any, else LF), and
    so is a leading UTF-8 byte-order mark, which would otherwise hide a
    heading on the first line.
    """
    wanted_set = set(wanted)
    if existing_text is None:
        if not wanted:
            return None, [], []
        return "\n\n".join(sections[h] for h in wanted) + "\n", list(wanted), []

    bom = ""
    text = existing_text
    if text.startswith("﻿"):
        bom, text = "﻿", text[1:]
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines(keepends=True)

    removed = []
    for heading, _server in CLAUDE_MD_SECTION_SERVERS:
        if heading in wanted_set:
            continue
        spans = _section_spans(lines, heading)
        if not spans:
            continue
        removed.append(heading)
        # Last span first, so earlier indices stay valid while cutting.
        for start, end in reversed(spans):
            if end == len(lines):
                while start > 0 and not lines[start - 1].strip():
                    start -= 1
            del lines[start:end]

    present = set()
    for index in _heading_line_indices(lines):
        present.add(lines[index].rstrip())
    added = [h for h in wanted if h not in present]

    new_text = "".join(lines)
    for heading in added:
        if new_text:
            if not new_text.endswith(("\n", "\r")):
                new_text += newline
            if not new_text.endswith(newline + newline):
                new_text += newline
        new_text += sections[heading].replace("\n", newline) + newline

    if not added and not removed:
        return None, [], []
    return bom + new_text, added, removed


def read_claude_md(path: Path) -> Optional[str]:
    """
    The target's CLAUDE.md as text, or None when it does not exist. Read as
    UTF-8 with `surrogateescape`, the same error handler `_atomic_write`
    encodes with, so bytes that are not valid UTF-8 survive a rewrite
    unchanged instead of failing the run or being replaced. A CLAUDE.md that
    exists but cannot be read (a directory in its place, no permission) raises
    `MalformedConfigError`, which `init` reports as a one-line error before
    writing anything.
    """
    if not path.exists() and not path.is_symlink():
        return None
    try:
        return path.read_bytes().decode("utf-8", errors=SKILL_TEXT_ERRORS)
    except OSError as exc:
        raise MalformedConfigError(f"{path} could not be read: {exc}") from exc


def plan_claude_md_update(target_repo: Path, templates_dir: Path, mcp_servers: dict) -> ClaudeMdPlan:
    """
    Reads the template and the target's current CLAUDE.md (writes nothing)
    and plans the edit that brings the managed sections in line with
    `mcp_servers`. See `plan_claude_md` for the rules.
    """
    template_text = (Path(templates_dir) / CLAUDE_MD_TEMPLATE_NAME).read_text(encoding="utf-8")
    sections = extract_claude_md_sections(template_text)
    path = Path(target_repo) / CLAUDE_MD_FILENAME
    existing = read_claude_md(path)
    content, added, removed = plan_claude_md(existing, sections, wanted_claude_md_headings(mcp_servers))
    return ClaudeMdPlan(
        path=path,
        content=content,
        created=existing is None and content is not None,
        added=[h[3:] for h in added],
        removed=[h[3:] for h in removed],
    )


def describe_claude_md_plan(plan: ClaudeMdPlan) -> str:
    """One-line summary of a CLAUDE.md plan that changes something, for `changes`."""
    parts = []
    if plan.added:
        parts.append(("new file with " if plan.created else "add ") + ", ".join(plan.added))
    if plan.removed:
        parts.append("remove " + ", ".join(plan.removed))
    return f"CLAUDE.md ({'; '.join(parts)}) -> {plan.path}"


# Product skills whose directory was renamed from `my-*` to `cr-*`, old
# name -> new name. The ONE table both `upgrade`'s migration and `init
# --install-skills`'s warning read. Only the product skills that are installed
# into `~/.claude/skills` belong here: the contributor skills live in this
# repo's `.claude/skills/` and are renamed in place, so they need no install
# migration. A `my-*` skill that is not in this table (a user's own, e.g.
# `my-code-it`) is never touched. An entry stays inert until the shipped
# `skills/` actually holds the new directory (see `plan_skill_renames`).
RENAMED_PRODUCT_SKILLS: "dict[str, str]" = {
    "my-compact": "cr-compact",
    "my-resume": "cr-resume",
    "my-savings": "cr-savings",
    "my-metrics": "cr-metrics",
    "my-setup-clauderunway": "cr-setup",
    "my-pr-feedback": "cr-pr-feedback",
}

_UTF8_BOM = b"\xef\xbb\xbf"


def set_skill_frontmatter_name(prefix: bytes, new_name: str) -> bytes:
    """
    Returns the frontmatter block `prefix` (from `split_skill_frontmatter`)
    with its `name:` value set to `new_name`; every other line, the
    description included, is kept byte for byte. A block with no `name:` line
    gets one right after the opening fence, since an installed skill is listed
    by that name. Works on bytes and keeps each line's own ending (a BOM and
    CRLF survive); only looks inside the block, never the body.
    """
    lines = prefix.splitlines(keepends=True)
    if not lines or lines[0].removeprefix(_UTF8_BOM).rstrip() != b"---":
        return prefix
    close_idx = next((i for i in range(1, len(lines)) if lines[i].rstrip() == b"---"), len(lines))
    new_value = b"name: " + new_name.encode("utf-8")
    for i in range(1, close_idx):
        if lines[i].startswith(b"name:"):
            ending = lines[i][len(lines[i].rstrip(b"\r\n")):]
            lines[i] = new_value + ending
            return b"".join(lines)
    ending = b"\r\n" if lines[0].endswith(b"\r\n") else b"\n"
    lines.insert(1, new_value + ending)
    return b"".join(lines)


@dataclass
class SkillRenamePlan:
    """
    One installed product skill under an old `my-*` name that the shipped
    `skills/` now carries under its `cr-*` name. `old_dir` is the installed
    old directory (removed after the new copy is written), `new_dest` the new
    `SKILL.md`, and `content` the full text to write there: the shipped body
    behind the old copy's own frontmatter with `name:` rewritten to
    `new_name` (an old copy with no frontmatter gets the shipped file whole).
    `new_exists` is true when `new_dest` is already installed as a plain file;
    its body is then kept and `content` is that copy, with the old copy's
    frontmatter (name rewritten) put in front of it only when it has none of
    its own, so removing the old directory never discards a customized
    description. `needs_write` is false when `content` is what is on disk.
    A destination that exists but is not a plain file (a symlink, a directory
    named SKILL.md, a symlinked skill directory) is never planned at all: it
    cannot safely stand in for the old copy.
    """

    old_name: str
    new_name: str
    old_dir: Path
    new_dest: Path
    content: str
    new_exists: bool = False
    needs_write: bool = True


def plan_skill_renames(tools_repo_dir: Path, skills_dir: Path) -> list:
    """
    Read-only planning step for `upgrade`'s skill-rename migration. For each
    entry of `RENAMED_PRODUCT_SKILLS` whose old directory is installed under
    `skills_dir` (a real directory holding a `SKILL.md`; a symlink is never
    followed or removed) AND whose new name exists in the shipped
    `tools_repo_dir/skills/`, returns what migrating it would do. Anything else
    is omitted, which keeps the migration inert until the renamed directories
    ship, and idempotent: once migrated the old directory is gone. Sorted by
    old name for deterministic output. Never writes.
    """
    plans: list = []
    skills_root = Path(tools_repo_dir) / "skills"
    skills_dir = Path(skills_dir)
    for old_name, new_name in sorted(RENAMED_PRODUCT_SKILLS.items()):
        source = skills_root / new_name / "SKILL.md"
        old_dir = skills_dir / old_name
        old_file = old_dir / "SKILL.md"
        # A symlinked SKILL.md inside a real old directory is skipped too: is_file() follows the
        # link, and its target's front matter would otherwise be copied into the new skill.
        if (
            old_dir.is_symlink()
            or not old_dir.is_dir()
            or old_file.is_symlink()
            or not old_file.is_file()
            or not source.is_file()
        ):
            continue
        new_dir = skills_dir / new_name
        new_dest = new_dir / "SKILL.md"
        # Anything at the destination that is not a plain file in a plain
        # directory could be (or point at) the old copy itself, and removing
        # the old directory would then leave nothing; skip, never guess.
        if new_dir.is_symlink() or (new_dir.exists() and not new_dir.is_dir()):
            continue
        if new_dest.is_symlink() or (new_dest.exists() and not new_dest.is_file()):
            continue
        old_prefix = split_skill_frontmatter(old_file.read_bytes())[0]
        renamed_prefix = set_skill_frontmatter_name(old_prefix, new_name) if old_prefix else b""
        new_exists = new_dest.is_file()
        if new_exists:
            existing = new_dest.read_bytes()
            existing_prefix, existing_body = split_skill_frontmatter(existing)
            if existing_prefix:
                # Its own block stays, but a `name:` left over from a copied old
                # directory would no longer match the directory it sits in.
                content_bytes = set_skill_frontmatter_name(existing_prefix, new_name) + existing_body
            elif renamed_prefix:
                content_bytes = renamed_prefix + existing
            else:
                content_bytes = existing
            needs_write = content_bytes != existing
            content = content_bytes.decode("utf-8", errors=SKILL_TEXT_ERRORS)
        else:
            source_bytes = source.read_bytes()
            if renamed_prefix:
                content_bytes = renamed_prefix + split_skill_frontmatter(source_bytes)[1]
            else:
                content_bytes = source_bytes
            needs_write = True
            content = content_bytes.decode("utf-8", errors=SKILL_TEXT_ERRORS)
        plans.append(
            SkillRenamePlan(
                old_name=old_name, new_name=new_name, old_dir=old_dir, new_dest=new_dest,
                content=content, new_exists=new_exists, needs_write=needs_write,
            )
        )
    return plans


@dataclass
class SetupResult:
    """
    `mcp_json`/`settings_json` are the FULL `.mcp.json`/`.claude/
    settings.json` documents this run would produce, ready to write to disk
    as-is -- including any pre-existing, unrelated content (other MCP
    servers, other hooks) merged in from the target repo's current files.

    `generated_mcp_servers`/`generated_settings_hooks`, by contrast, hold
    ONLY the toolkit-owned portion this run itself contributed -- no
    pre-existing content at all. These exist specifically so a caller
    previewing changes (`tools/setup_project.py`'s `--dry-run`) never has
    to print the full merged document just to show what changed. Found in
    Printing `mcp_json`/`settings_json` directly for
    --dry-run meant any unrelated MCP server's secret (an API token sitting
    in that server's own `env` block, merged in unchanged from the target's
    EXISTING `.mcp.json`) got printed to the terminal/CI log right along
    with it -- a real credential leak, not a hypothetical one, since
    merging in unrelated existing servers/hooks untouched is this whole
    module's own explicit design goal (see merge_mcp_json/
    merge_settings_hooks). `generated_settings_hooks` is None only for
    --skip-hooks's "leave settings.json alone entirely" -- NOT for
    --qdrant-only: that mode still generates and returns the
    CORE record_session_id.py hooks (they're written/kept either way, not
    local-compress-gated), it just omits the compress-dependent blocks
    from what it builds. So --qdrant-only's `changes` entry summarizes a
    real (non-empty) `generated_settings_hooks` value, same as a normal
    run -- callers/dry-run code should not assume it's None for this mode.

    `claude_md` is the planned CLAUDE.md edit (see `ClaudeMdPlan`), or None
    when the caller asked to leave CLAUDE.md alone (`claude_md=False`, the
    CLI's `--skip-claude-md`). A plan whose `content` is None means CLAUDE.md
    is already up to date.
    """

    mcp_json: dict
    settings_json: Optional[dict]
    generated_mcp_servers: dict
    generated_settings_hooks: Optional[dict]
    changes: list = field(default_factory=list)
    claude_md: Optional[ClaudeMdPlan] = None


def run_setup(
    target_repo: Path,
    tools_repo_dir: Path,
    *,
    collection_name: Optional[str] = None,
    venv_python: Optional[Path] = None,
    windows: bool = False,
    qdrant_url: str = QDRANT_URL_DEFAULT,
    qdrant_api_key: str = "",
    collection_description: str = "",
    include_extensions: str = "",
    exclude_dirs: str = "",
    lmstudio_url: str = LMSTUDIO_URL_DEFAULT,
    lmstudio_model: str = "",
    track_savings: bool = False,
    savings_db: str = "",
    metrics_db: str = "",
    compact_collection: str = "",
    memory_bank_collection: str = "",
    memory_bank_id: str = "",
    include_compress: bool = True,
    include_hooks: bool = True,
    clean_hooks_if_unused: bool = False,
    home_dir: Optional[Path] = None,
    templates_dir: Optional[Path] = None,
    embedding_model: str = "",
    memory_bank_embedding_model: str = "",
    codebase_reviewer: bool = False,
    reviewers_file: str = "",
    claude_md: bool = True,
    memory_bank_follow: Optional[str] = None,
) -> SetupResult:
    """
    Pure computation (no disk writes to `target_repo`) of the final
    `.mcp.json`/`.claude/settings.json` contents for `target_repo`. The
    caller (the CLI in tools/setup_project.py) is responsible for actually
    writing the result or printing it for --dry-run. Reads the target repo's
    CURRENT files if they already exist, so re-running this (or running it
    against a repo with pre-existing unrelated config) merges rather than
    clobbers -- see merge_mcp_json/merge_settings_hooks.

    `embedding_model` (CLI `--embedding-model`) is the one
    setting that IS sticky across re-runs: blank means "keep whatever the
    target's existing `.mcp.json` already has" (template default for a
    brand-new project), never "reset to the template default". A non-blank
    value that differs from the existing one adds a WARNING to `changes`.

    `memory_bank_embedding_model` (CLI `--memory-bank-embedding-model`)
    is the same sticky setting for the `memory-bank` block ONLY, and is fully
    independent of `embedding_model`: blank keeps the block's existing value
    (template default for a block that does not exist). A non-blank value that
    differs from the existing one adds a WARNING, because the shared collection
    is locked to the model that created it.

    `memory_bank_follow` (CLI `--memory-bank-follow`) is the
    `memory-bank` block's follow list and is sticky the same way: `None` (flag
    not passed) keeps the block's existing value, any string (even empty, which
    clears it) replaces it; see `resolve_memory_bank_follow`. Entries equal to
    this project's own `MEMORY_BANK_ID` or to `general` are written as given
    but add a note to `changes` (the server ignores them: both are already in
    recall's scope).

    `codebase_reviewer`/`reviewers_file` (CLI `--codebase-reviewer`/`--reviewers-file`)
    add the opt-in `codebase-reviewer` block; a `reviewers_file` alone implies
    the block. Unlike the other opt-in blocks, an existing one is KEPT by a run
    that passes neither, because its settings are the user's own and no flag of
    a later run can restore them. `REVIEWERS_FILE`, `MAX_REVIEWERS` and
    `MAX_REVIEW_ROUNDS` are carried over key by key, including a key's ABSENCE
    (an absent key inherits the shell's value and a present one masks it, so
    writing a template default there would override a working export), and any
    custom env entries the user added stay too; a non-blank `reviewers_file`
    replaces the carried path, and the Qdrant settings follow this run's flags
    like every other server's. A block whose `REVIEWERS_FILE` is blank adds a
    WARNING to `changes`: the setting is required and has no default, and none
    is written.

    `include_hooks=False` corresponds to the CLI's `--skip-hooks`: don't
    touch `.claude/settings.json` at all, even if it already has this
    toolkit's hooks in it -- the caller explicitly asked to leave that file
    alone. `clean_hooks_if_unused=True` is this same escape hatch's OWN
    lower-level cleanup path (see `strip_toolkit_hooks`), still supported
    for a caller that wants "leave settings.json alone UNLESS it already has
    stale toolkit hooks, in which case remove them" -- but the CLI itself no
    longer needs it: `--qdrant-only` now keeps
    `include_hooks=True` (record_session_id.py is CORE/base install and must
    still be written) and instead passes `include_compress=False` into the
    `include_hooks=True` branch below, whose `build_settings_hooks(
    include_compress=False)` + `merge_settings_hooks` already strip any
    STALE compress-gated block a prior full setup left behind, as a normal
    part of that same write -- no separate "clean, don't add" branch
    required for that case anymore.

    `claude_md=False` corresponds to the CLI's `--skip-claude-md`: leave the
    target's CLAUDE.md alone. Otherwise the result carries a `ClaudeMdPlan`
    that adds the template's usage section for every server in the merged
    `.mcp.json` and removes the section of a managed server that is not there
    (see `plan_claude_md`). Keyed on the merged document, not this run's
    flags, so a server block kept from before (the reviewer's) keeps its
    guidance too.
    """
    target_repo = Path(target_repo)
    tools_repo_dir = Path(tools_repo_dir)
    templates_dir = Path(templates_dir) if templates_dir else tools_repo_dir / "templates"
    home_dir = Path(home_dir) if home_dir else Path.home()
    resolved_venv_python = Path(venv_python) if venv_python else venv_python_path(tools_repo_dir, windows=windows)
    resolved_collection_name = collection_name or default_collection_name(target_repo)
    # Same fallback build_mcp_servers applies internally -- computed here too
    # so the collision check below (and any other caller) can compare against
    # the SAME resolved value rather than re-deriving/guessing it.
    resolved_memory_bank_collection = memory_bank_collection or MEMORY_BANK_COLLECTION_DEFAULT
    resolved_memory_bank_id = memory_bank_id or resolved_collection_name

    mcp_template = load_json(templates_dir / "mcp.json.template")

    # Read the target's existing .mcp.json BEFORE deciding the
    # embedding model (and before the warm-up below, which must warm the
    # model that will actually be written). See resolve_embedding_model for
    # the explicit > existing > template rule.
    mcp_json_path = target_repo / MCP_JSON_FILENAME
    existing_mcp = load_existing_mcp_json(mcp_json_path)
    template_embedding_model = mcp_template[MCP_SERVERS_KEY][CODEBASE_INDEXER_SERVER]["env"]["EMBEDDING_MODEL"]
    previous_embedding_model = existing_embedding_model(existing_mcp)
    resolved_embedding_model = resolve_embedding_model(embedding_model, existing_mcp, template_embedding_model)
    # memory-bank's model is resolved from its own sources only
    # (explicit flag > its own existing block > template default).
    template_memory_bank_model = mcp_template[MCP_SERVERS_KEY]["memory-bank"]["env"]["EMBEDDING_MODEL"]
    previous_memory_bank_model = existing_memory_bank_model(existing_mcp)
    resolved_memory_bank_model = resolve_memory_bank_embedding_model(
        memory_bank_embedding_model, existing_mcp, template_memory_bank_model
    )
    # The follow list is sticky for the same reason (the block is
    # regenerated wholesale below): not passed -> keep what is there.
    previous_memory_bank_follow = existing_memory_bank_follow(existing_mcp)
    resolved_memory_bank_follow = resolve_memory_bank_follow(memory_bank_follow, existing_mcp)

    # The reviewer block is kept across re-runs (see the docstring): include it
    # when asked, or when the target already has one, and carry the user's own
    # values over from it.
    had_reviewer_block = has_codebase_reviewer_block(existing_mcp)
    # A block with no `env` (or an oddly shaped one) is an EXISTING block with
    # nothing set, so every key is absent and inherits the shell: an empty env,
    # never None (None means "no block", and takes the fresh-block path).
    existing_reviewer_env: Optional[dict] = (_server_env(existing_mcp, CODEBASE_REVIEWER_SERVER) or {}) if had_reviewer_block else None
    include_reviewer = bool(codebase_reviewer or reviewers_file.strip() or had_reviewer_block)

    generated_servers = build_mcp_servers(
        mcp_template,
        collection_name=resolved_collection_name,
        venv_python=resolved_venv_python,
        tools_repo_dir=tools_repo_dir,
        home_dir=home_dir,
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        collection_description=collection_description,
        include_extensions=include_extensions,
        exclude_dirs=exclude_dirs,
        lmstudio_url=lmstudio_url,
        lmstudio_model=lmstudio_model,
        track_savings=track_savings,
        savings_db=savings_db,
        metrics_db=metrics_db,
        compact_collection=compact_collection,
        memory_bank_collection=memory_bank_collection,
        memory_bank_id=memory_bank_id,
        include_compress=include_compress,
        embedding_model=resolved_embedding_model,
        memory_bank_embedding_model=resolved_memory_bank_model,
        compact_embedding_model=resolve_compact_embedding_model(existing_mcp, resolved_embedding_model),
        codebase_reviewer=include_reviewer,
        reviewers_file=reviewers_file.strip(),
        memory_bank_follow_repos=resolved_memory_bank_follow,
    )
    reviewer_file_unset = False
    if include_reviewer:
        reviewer_env = generated_servers[CODEBASE_REVIEWER_SERVER]["env"]
        if existing_reviewer_env is not None:
            # Keep the existing block's state for the user's own settings,
            # key by key. A key ABSENT from the block inherits the shell's
            # value at run time, while a key PRESENT (even blank) masks it, so
            # writing the template's "3" or a blank path where the block had
            # nothing would silently override a working shell export. An
            # explicit --reviewers-file still wins.
            for key in ("REVIEWERS_FILE", "MAX_REVIEWERS", "MAX_REVIEW_ROUNDS"):
                if key == "REVIEWERS_FILE" and reviewers_file.strip():
                    continue
                if key in existing_reviewer_env:
                    reviewer_env[key] = existing_reviewer_env[key]
                else:
                    reviewer_env.pop(key, None)
        # Warn only when the block itself says "no file" (blank): a key that is
        # absent from an existing block may be supplied by the shell.
        reviewer_file_unset = "REVIEWERS_FILE" in reviewer_env and not str(reviewer_env["REVIEWERS_FILE"]).strip()
    unresolved = find_unresolved_placeholders(generated_servers)
    if unresolved:
        raise RuntimeError(
            f"setup_project_lib bug: unresolved placeholder(s) survived patching in mcp.json: {unresolved}"
        )

    # An old compact-server block (found by what it launches, never by key) is
    # replaced by the `compact` block written here, so it is dropped: kept, it
    # would point at a script that no longer exists, next to the new block, and
    # `upgrade` could never finish renaming it. Settings entries that name its
    # key are not moved by `init`, and once the block is gone `upgrade` cannot
    # find that key either, so say so.
    dropped_old_compact_keys = [k for k in old_compact_server_keys(existing_mcp) if k not in generated_servers]
    if dropped_old_compact_keys:
        existing_mcp = copy.deepcopy(existing_mcp)
        for key in dropped_old_compact_keys:
            existing_mcp[MCP_SERVERS_KEY].pop(key, None)
    final_mcp = merge_mcp_json(existing_mcp, generated_servers)
    if include_reviewer and existing_reviewer_env is not None:
        # Custom entries the user added to the kept block (an LM Studio URL,
        # say) survive. Added to the merged document only, never to
        # `generated_servers`, which --dry-run prints: that preview must show
        # what this toolkit contributes, not echo the user's own env values.
        # merge_mcp_json puts the generated block object itself into the
        # result, so it is copied first: editing it in place would edit
        # `generated_servers` too.
        final_reviewer = copy.deepcopy(generated_servers[CODEBASE_REVIEWER_SERVER])
        for key, value in existing_reviewer_env.items():
            final_reviewer["env"].setdefault(key, value)
        final_mcp[MCP_SERVERS_KEY][CODEBASE_REVIEWER_SERVER] = final_reviewer
    changes = [f"mcpServers ({', '.join(sorted(generated_servers))}) -> {mcp_json_path}"]
    if dropped_old_compact_keys:
        names = ", ".join(f"'{k}'" for k in dropped_old_compact_keys)
        changes.append(
            f"WARNING: the old compact server block {names} in .mcp.json is replaced by the 'compact' block. "
            f"init does not rename entries that name {names}: permission rules in .claude/settings.json and "
            ".claude/settings.local.json, enabledMcpjsonServers/disabledMcpjsonServers in "
            ".claude/settings.local.json, and (with --skip-hooks) the compress-hook matcher. Change them to "
            "'compact' by hand: `upgrade` cannot find them once the old block is gone. (On an old install, "
            "running `upgrade` instead of init moves them for you.)"
        )
    if reviewer_file_unset:
        changes.append(f"WARNING: {REVIEWERS_FILE_REQUIRED_WARNING}")
    if previous_embedding_model and resolved_embedding_model != previous_embedding_model:
        # Only reachable via an explicit --embedding-model that differs from
        # what's configured: the drop-and-reindex scenario the README documents.
        changes.append(
            f"WARNING: EMBEDDING_MODEL changed from '{previous_embedding_model}' to "
            f"'{resolved_embedding_model}'. Vectors already indexed under the old model are "
            f"incompatible: drop the project's collection (directly in Qdrant) and re-run "
            f"cb_indexer_index_repo. The memory-bank server's model is separate and is not changed by "
            f"--embedding-model."
        )
    elif previous_embedding_model and previous_embedding_model != template_embedding_model:
        changes.append(
            f"Preserved the existing EMBEDDING_MODEL '{previous_embedding_model}' (pass "
            f"--embedding-model to change it)."
        )
    if previous_memory_bank_model and resolved_memory_bank_model != previous_memory_bank_model:
        # Only reachable via an explicit --memory-bank-embedding-model.
        changes.append(
            f"WARNING: the memory-bank EMBEDDING_MODEL changed from '{previous_memory_bank_model}' to "
            f"'{resolved_memory_bank_model}'. Its collection ('{resolved_memory_bank_collection}') is shared "
            f"by every project and locked to the model that created it, so remember/recall will fail "
            f"for EVERY project using it until that collection is rebuilt (or they all move to the new model)."
        )
    elif previous_memory_bank_model and previous_memory_bank_model != template_memory_bank_model:
        changes.append(
            f"Preserved the existing memory-bank EMBEDDING_MODEL '{previous_memory_bank_model}' (pass "
            f"--memory-bank-embedding-model to change it)."
        )
    # Say what the follow list is and when it applies. The entries
    # are split the way memory_bank_lib.parse_follow_repos splits them (this
    # module must not import that one: it needs qdrant-client); an entry equal
    # to this project's own ID or to "general" is ignored by the server, so
    # surface it here, at setup time, rather than only in a later recall note.
    if resolved_memory_bank_follow:
        entries = [e.strip() for e in resolved_memory_bank_follow.split(",") if e.strip()]
        changes.append(
            f"memory-bank follows: {', '.join(entries) if entries else '(nothing)'}"
            + (
                " (kept from the existing .mcp.json; pass --memory-bank-follow to change it)"
                if memory_bank_follow is None
                else ""
            )
            + ". Takes effect when the memory-bank server next starts: restart Claude Code or reconnect it."
        )
        for entry in entries:
            if entry == "general" or entry == resolved_memory_bank_id:
                changes.append(
                    f"WARNING: MEMORY_BANK_FOLLOW_REPOS entry '{entry}' is "
                    + ("the reserved general tag" if entry == "general" else "this project's own MEMORY_BANK_ID")
                    + ", which recall already includes: the server ignores it."
                )
    elif previous_memory_bank_follow:
        changes.append(
            "memory-bank follow list cleared (MEMORY_BANK_FOLLOW_REPOS is now blank). "
            "Takes effect when the memory-bank server next starts."
        )
    # memory-bank reserves "general" as its cross-project
    # sentinel (metadata.repo) -- a project whose own MEMORY_BANK_ID
    # resolves to exactly that string would be indistinguishable from
    # genuinely general knowledge. Checked against resolved_memory_bank_id,
    # NOT resolved_collection_name -- since
    # memory_bank_id is now an independently-settable value, it's the one
    # that actually ends up as the repo tag; collection_name is only its
    # DEFAULT when memory_bank_id isn't passed. Warn rather than silently
    # letting this collide (memory_bank_mcp_server.py itself also refuses
    # at first use, this just surfaces it earlier, at setup time).
    if resolved_memory_bank_id == "general":
        changes.append(
            "WARNING: this project's MEMORY_BANK_ID resolved to 'general', which collides "
            "with memory-bank's reserved general-knowledge tag -- pass --memory-bank-id "
            "with a different value."
        )

    # Found in review: a target repo directory named e.g. "memory-bank"
    # with both COLLECTION_NAME and MEMORY_BANK_COLLECTION left at their
    # defaults resolves them to the SAME string. Once the memory bank holds
    # memories, mcpservers/codebase_indexer_mcp_server.py refuses EVERY
    # cb_indexer_index_repo/cb_indexer_sync_repo call for this project (the
    # collection exists and the indexer did not create it), and if the
    # indexer gets there first, memories land in the code index. Setup is the
    # one place that knows both names, so it warns here rather than leaving
    # this to surface later as a confusing refusal on the first index attempt.
    if resolved_collection_name == resolved_memory_bank_collection:
        changes.append(
            f"WARNING: this project's COLLECTION_NAME ('{resolved_collection_name}') is the same "
            f"as MEMORY_BANK_COLLECTION -- cb_indexer_index_repo/cb_indexer_sync_repo will refuse to run at all for this "
            f"project (they never write into a collection the codebase-indexer did not create, such as the "
            f"shared memory-bank collection). Pass --collection-name or --memory-bank-collection so the two differ."
        )

    final_settings: Optional[dict] = None
    generated_hooks: Optional[dict] = None
    if include_hooks:
        settings_template = load_json(templates_dir / "settings.json.template")
        generated_hooks = build_settings_hooks(
            settings_template,
            venv_python=resolved_venv_python,
            tools_repo_dir=tools_repo_dir,
            include_compress=include_compress,
        )
        unresolved = find_unresolved_placeholders(generated_hooks)
        if unresolved:
            raise RuntimeError(
                f"setup_project_lib bug: unresolved placeholder(s) survived patching in settings.json: {unresolved}"
            )

        settings_path = target_repo / ".claude" / SETTINGS_JSON_FILENAME
        existing_settings = load_existing_settings_json(settings_path)
        final_settings = merge_settings_hooks(existing_settings, generated_hooks)
        changes.append(f"hooks ({', '.join(sorted(generated_hooks))}) -> {settings_path}")
    elif clean_hooks_if_unused:
        settings_path = target_repo / ".claude" / SETTINGS_JSON_FILENAME
        if settings_path.exists():
            existing_settings = load_existing_settings_json(settings_path)
            cleaned_settings = strip_toolkit_hooks(existing_settings)
            if cleaned_settings != existing_settings:
                final_settings = cleaned_settings
                changes.append(f"hooks (removing this toolkit's own blocks, --qdrant-only) -> {settings_path}")

    claude_md_plan: Optional[ClaudeMdPlan] = None
    if claude_md:
        claude_md_plan = plan_claude_md_update(target_repo, templates_dir, final_mcp.get(MCP_SERVERS_KEY, {}))
        if claude_md_plan.content is not None:
            changes.append(describe_claude_md_plan(claude_md_plan))

    return SetupResult(
        mcp_json=final_mcp,
        settings_json=final_settings,
        generated_mcp_servers=generated_servers,
        generated_settings_hooks=generated_hooks,
        changes=changes,
        claude_md=claude_md_plan,
    )
