"""
Shared logic behind `tools/setup_project.py upgrade` -- a config
MIGRATION tool for an already-configured project, distinct from `init`
(`libs/setup_project_lib.py`'s `run_setup`). `init` is safe to re-run in the
sense that it never clobbers UNRELATED config, but it still resets every
toolkit-owned setting to whatever flags this run's command line passes (or
their defaults) -- a user who forgets `--compact-collection`, or who just
wants to pick up ONE new hook/env var a recent release added, has to
remember and re-specify every option they originally set. `upgrade` instead
compares the target's CURRENT `.mcp.json`/`.claude/settings.json` against
specific, NAMED gaps this toolkit already knows how to fill, tells the user
about each one individually, and applies only the ones they approve --
surgically, with no effect on anything else.

Each `Migration.detect` is the source of truth for whether it still needs
applying -- not its position in `MIGRATIONS`. Running `upgrade` twice is
always safe: after the first apply, `detect` returns False and the migration
silently drops off the pending list on the second run.

Deliberately NOT reusing `setup_project_lib.merge_mcp_json`/
`merge_settings_hooks` for the migrations below, even though the issue this
module implements suggested doing so for the hooks migration specifically --
see `_apply_record_session_id_hooks_missing`'s own docstring for why: those
two functions are RESYNC primitives (built for `init`, which regenerates and
re-merges every toolkit-owned field on every run) and their "strip every
toolkit-owned entry for this event, then re-add only what this run
generated" semantics silently DELETE an unrelated toolkit hook (e.g. an
existing `compress_output.py` PostToolUse block) that a narrower,
single-migration apply never intended to touch. A migration's `apply` only
ever ADDS the one thing its `detect` found missing -- confirmed by writing
the naive merge-based version first and catching it deleting a pre-existing
compress hook in a test before shipping this.
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

# Flat import, matching every other libs/*.py module's own convention (see
# setup_project_lib.py's module docstring for why: libs/ is added to
# sys.path directly by callers, not treated as a real Python package).
from runway_defaults import (
    CODEBASE_INDEXER_SERVER,
    CODEBASE_REVIEWER_SERVER,
    LMSTUDIO_URL_DEFAULT,
    LOCAL_COMPRESS_SERVER,
    MCP_JSON_FILENAME,
    MCP_SERVERS_KEY,
    MEMORY_BANK_COLLECTION_DEFAULT,
    QDRANT_URL_DEFAULT,
    SETTINGS_JSON_FILENAME,
    TRACK_SAVINGS_ENV,
)
from qdrant_ingest_lib import MANIFEST_FILENAME, is_old_format_manifest
from setup_project_lib import (
    CLAUDE_MD_FILENAME,
    CLAUDE_MD_MEMORY_BANK_HEADING,
    CLAUDE_MD_QDRANT_HEADING,
    CLAUDE_MD_TEMPLATE_NAME,
    COMPRESS_HOOK_SCRIPT,
    LEGACY_COMPRESS_HOOK_SCRIPT,
    PR_ROUND_CAPTURE_HOOK_SCRIPT,
    REVIEWERS_FILE_REQUIRED_WARNING,
    SKILL_TEXT_ERRORS,
    SAVINGS_TRACKER_SHELL_EXPORT_REMINDER,
    TRACK_SAVINGS_TRUTHY,
    build_mcp_servers,
    build_settings_hooks,
    has_analytics_block,
    has_codebase_reviewer_block,
    load_existing_mcp_json,
    load_existing_settings_json,
    load_json,
    local_compress_tracks_savings,
    resolve_compact_embedding_model,
    extract_claude_md_sections,
    read_claude_md,
)
from setup_project_lib import _section_spans
from setup_project_lib import launcher_keys, old_compact_server_keys, strip_launcher_version


@dataclass
class MigrationContext:
    """The two values every migration's `apply` needs to resolve a fresh
    toolkit-owned path -- the SAME two values `cmd_init` already computes
    (`TOOLS_REPO_DIR`, `_pip_installed_venv_python()` or its pure fallback)
    and passes into `run_setup`, so `cmd_upgrade` needs no new machinery to
    obtain them."""

    tools_repo_dir: Path
    venv_python: Path
    # The key of the block that launched `qdrant_mcp_server.py` BEFORE any
    # migration in this run was applied (None when there was none, or more than
    # one). `run_upgrade` fills it in from the pre-apply `.mcp.json`, because by
    # the time a repo migration applies, `compact-server-renamed` has already
    # renamed that block and its old key can no longer be read from disk.
    compact_old_key: Optional[str] = None


@dataclass
class Migration:
    """
    One named, independently-detectable config gap and its fix.

    `id` must be stable and never reused -- it's the only thing a caller (a
    human reading `--dry-run` output, a test) has to refer to a specific
    migration by, across every version of this file.

    `detect(mcp_json, settings_json) -> bool`: True when this migration
    still needs applying. Pure -- no disk access, no mutation of its
    arguments.

    `apply(mcp_json, settings_json, ctx) -> (mcp_json, settings_json)`:
    never mutates the inputs in place (callers/tests rely on being able to
    compare before/after) and returns the documents with exactly this
    migration's own fix applied, nothing else. A document it changes is a
    new copy; one it leaves alone, including both when a guard makes the
    whole call a no-op, may be returned as the same object. `run_upgrade`
    compares by value, so a no-op is reported as still pending either way.
    """

    id: str
    title: str
    kind: str  # "add" | "remove" | "update"
    description: str
    note: str  # printed after apply; blank when there's nothing to customize
    detect: Callable[[dict, dict], bool]
    apply: Callable[[dict, dict, MigrationContext], "tuple[dict, dict]"]


@dataclass
class RepoMigration:
    """
    One named, independently-detectable gap in a FILE inside the target repo
    (not in its `.mcp.json`/`.claude/settings.json`), and its fix.

    Same shape as `Migration` for everything a prompt or a printout reads (`id`,
    `title`, `kind`, `description`, `note`), but `detect(target_repo) -> bool`
    and `apply(target_repo, ctx) -> None` take the repo path and touch disk. Kept
    config-only in spirit: an apply may delete or rewrite a bookkeeping file,
    never run indexing or embedding code.
    """

    id: str
    title: str
    kind: str  # "add" | "remove" | "update"
    description: str
    note: str
    detect: Callable[[Path], bool]
    apply: Callable[[Path, MigrationContext], None]


# ---------------------------------------------------------------------------
# index-manifest-old-format
# ---------------------------------------------------------------------------


def _detect_old_format_manifest(target_repo: Path) -> bool:
    """
    True when the repo's `.qdrant_index_manifest.json` is in the old flat
    `{file: hash}` format and holds at least one entry.

    The manifest is versioned now (see `qdrant_ingest_lib.MANIFEST_FORMAT_VERSION`),
    so `cb_indexer_sync_repo` already ignores an old-format one and rebuilds by itself; this
    migration exists to say so out loud and to remove the stale file, not for
    correctness. Idempotent by construction: once the file is deleted (or
    rewritten by the next sync in the new format) this returns False. An absent,
    unreadable, empty or new-format manifest is not pending.
    """
    manifest_path = Path(target_repo) / MANIFEST_FILENAME
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return is_old_format_manifest(data)


def _apply_old_format_manifest(target_repo: Path, ctx: Optional[MigrationContext] = None) -> None:
    (Path(target_repo) / MANIFEST_FILENAME).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# memory-bank-server-missing
# ---------------------------------------------------------------------------


def _detect_memory_bank_server_missing(mcp_json: dict, settings_json: dict) -> bool:
    return "memory-bank" not in mcp_json.get(MCP_SERVERS_KEY, {})


def _apply_memory_bank_server_missing(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Adds the `memory-bank` server block, reusing `build_mcp_servers` (the
    SAME function `init` uses) rather than hand-assembling the server's
    fields here, so this can't silently drift from what a fresh `init` run
    would generate. Only the `memory-bank` KEY is taken from the result --
    every other key `build_mcp_servers` also computes (`qdrant`,
    `codebase-indexer`, and `local-compress` if requested) is discarded, so
    this migration never touches anything but the one key its own `detect`
    found missing.

    `QDRANT_URL`/`QDRANT_API_KEY` are derived from the target's EXISTING
    `qdrant` server block (present already -- every already-configured
    project has one; `memory-bank` is the thing that's missing, not
    `qdrant`) rather than a hardcoded default, so an authenticated remote
    Qdrant setup gets the memory-bank server pointed at the SAME instance,
    not silently reset to the unauthenticated localhost default.
    `MEMORY_BANK_COLLECTION` similarly reuses whatever the existing
    `codebase-indexer` block has recorded (an install set up before the
    indexer dropped its copy still has one, and with no memory-bank block it
    is the only record of a custom name; see
    `codebase-indexer-memory-bank-collection-dropped`, which waits for this),
    falling back to `runway_defaults.MEMORY_BANK_COLLECTION_DEFAULT` when it is
    missing, as it is on every newer install. `MEMORY_BANK_ID` defaults to the
    project's own `COLLECTION_NAME` -- the issue's own specified default,
    matching what a fresh `init` run does when `--memory-bank-id` isn't
    passed.

    `EMBEDDING_MODEL` is deliberately NOT copied from the `compact`/
    `codebase-indexer` blocks. Memory-bank's model is its own value,
    independent of the code-index model, and the shared `memory-bank`
    collection locks in whichever model created it first
    (`docs/memory-bank.md`), so a customized code-index model is not a valid
    source: copying it would pin the new block to a model the collection may
    not use. This migration only runs when the block is missing, so there is
    no existing memory-bank value to preserve; the block gets the template's
    default, the same as `init` writes for a config with no memory-bank block
    (`resolve_memory_bank_embedding_model`). A copy was once made after a
    review (a customized project got the template default and mismatched),
    which memory-bank's own model made obsolete. Detecting the existing
    collection's model would need a live Qdrant call, which `upgrade` does not
    make.
    """
    mcp_json = copy.deepcopy(mcp_json)
    servers = mcp_json.setdefault(MCP_SERVERS_KEY, {})
    qdrant_env = _compact_server_env(mcp_json)
    indexer_env = servers.get(CODEBASE_INDEXER_SERVER, {}).get("env", {})

    qdrant_url = qdrant_env.get("QDRANT_URL") or QDRANT_URL_DEFAULT
    qdrant_api_key = qdrant_env.get("QDRANT_API_KEY") or ""
    collection_name = qdrant_env.get("COLLECTION_NAME") or indexer_env.get("COLLECTION_NAME") or "project"
    memory_bank_collection = indexer_env.get("MEMORY_BANK_COLLECTION") or MEMORY_BANK_COLLECTION_DEFAULT

    template = load_json(Path(ctx.tools_repo_dir) / "templates" / "mcp.json.template")
    generated = build_mcp_servers(
        template,
        collection_name=collection_name,
        venv_python=ctx.venv_python,
        tools_repo_dir=ctx.tools_repo_dir,
        home_dir=Path.home(),
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        memory_bank_collection=memory_bank_collection,
        memory_bank_id=collection_name,
        include_compress=False,
    )
    servers["memory-bank"] = generated["memory-bank"]
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# codebase-indexer-memory-bank-collection-dropped
# ---------------------------------------------------------------------------
#
# The codebase-indexer used to carry a copy of the memory-bank server's
# MEMORY_BANK_COLLECTION, only to refuse indexing into that one name. It now
# refuses every existing collection it did not create
# (libs/qdrant_code_index_marker.py) and reads the key no more, so an old
# copy is dead config that also had to be kept equal to the memory-bank
# block by hand. The memory-bank block holds the real value, so removing the
# copy orphans nothing -- except where no memory-bank block names its
# collection: with no block, `memory-bank-server-missing` reads the copy to
# build one, and a hand-edited block without the key is left alone by it. A
# custom name is then its only record, so it stays until a block records it.

_INDEXER_MEMORY_BANK_KEY = "MEMORY_BANK_COLLECTION"


def _indexer_memory_bank_copy_droppable(mcp_json: dict) -> bool:
    """True when the `codebase-indexer` env has the key and removing it loses
    nothing: the copy is blank or the default name (what the memory-bank
    server and `memory-bank-server-missing` fall back to anyway), or the
    `memory-bank` block records its own non-blank MEMORY_BANK_COLLECTION
    (the real value). A `memory-bank` block that exists but records no name
    (no `env`, or no such key) does not count: `memory-bank-server-missing`
    leaves an existing block alone, so the copy may be the only record of a
    custom name and is kept until that block names its collection."""
    servers = mcp_json.get(MCP_SERVERS_KEY, {})
    indexer = servers.get(CODEBASE_INDEXER_SERVER)
    if not isinstance(indexer, dict):
        return False
    env = indexer.get("env")
    if not isinstance(env, dict) or _INDEXER_MEMORY_BANK_KEY not in env:
        return False
    value = env.get(_INDEXER_MEMORY_BANK_KEY)
    if not value or value == MEMORY_BANK_COLLECTION_DEFAULT:
        return True
    memory_bank = servers.get("memory-bank")
    memory_bank_env = memory_bank.get("env") if isinstance(memory_bank, dict) else None
    recorded = memory_bank_env.get(_INDEXER_MEMORY_BANK_KEY) if isinstance(memory_bank_env, dict) else None
    return isinstance(recorded, str) and bool(recorded.strip())


def _detect_indexer_memory_bank_collection_dropped(mcp_json: dict, settings_json: dict) -> bool:
    """
    True when an existing `codebase-indexer` block still carries
    MEMORY_BANK_COLLECTION and it can be removed without losing a value (see
    `_indexer_memory_bank_copy_droppable`). False with no indexer block, with
    no such key, and while a custom name in it is the only record of where
    this install's memories live (no `memory-bank` block naming its
    collection yet): that install is offered this again once a block records
    the name (`memory-bank-server-missing` adds one when it is missing),
    rather than being shown a migration that could not apply.
    """
    return _indexer_memory_bank_copy_droppable(mcp_json)


def _apply_indexer_memory_bank_collection_dropped(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Removes MEMORY_BANK_COLLECTION from the `codebase-indexer` env. Every
    other key in that block, every other server (the `memory-bank` block's
    own MEMORY_BANK_COLLECTION included) and the whole of `settings.json` are
    left as they were. Re-checks `detect`'s rule, so it never removes the
    only record of a custom name.
    """
    if not _indexer_memory_bank_copy_droppable(mcp_json):
        return mcp_json, settings_json
    mcp_json = copy.deepcopy(mcp_json)
    mcp_json[MCP_SERVERS_KEY][CODEBASE_INDEXER_SERVER]["env"].pop(_INDEXER_MEMORY_BANK_KEY, None)
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# record-session-id-hooks-missing
# ---------------------------------------------------------------------------


# The two events record_session_id.py must be registered under:
# SessionStart creates/refreshes libs/session_id_lib.py's
# SHADOW_FILE marker once per session lifecycle event (startup/resume/
# clear/compact/fork), SessionEnd deletes it on graceful exit.  Both
# matter independently -- see _missing_record_session_id_events below.
# PostToolUse was the original event but was replaced by SessionStart
# to eliminate the ~400ms-per-tool-call Python startup overhead on
# Windows.  Projects still carrying the old PostToolUse '.*' registration
# are handled by the separate record-session-id-sessionstart migration below.
_RECORD_SESSION_ID_EVENTS = ("SessionStart", "SessionEnd")


def _has_record_session_id_hook_for_event(settings_json: dict, event: str) -> bool:
    for block in settings_json.get("hooks", {}).get(event, []):
        for hook in block.get("hooks", []):
            if any(Path(a).name == "record_session_id.py" for a in hook.get("args", [])):
                return True
    return False


def _missing_record_session_id_events(settings_json: dict) -> "list[str]":
    """
    Which of `_RECORD_SESSION_ID_EVENTS` still lack a record_session_id.py
    registration -- checked PER EVENT, not "does record_session_id.py
    appear ANYWHERE in settings_json's hooks at all". Found in Copilot
    review and confirmed by reproducing it directly: an earlier,
    single boolean `_has_record_session_id_hook` treated the migration as
    already-applied the moment EITHER event had the registration, so a
    partially-configured project with only a SessionEnd entry (no
    SessionStart) permanently skipped the repair -- SessionStart is the one
    that actually creates/refreshes the marker (PostToolUse was
    the original event), so that project's SHADOW_FILE
    strategy would silently never populate at all, forever, since `detect`
    would keep reporting "nothing to do" on every future `upgrade` run too.
    """
    return [event for event in _RECORD_SESSION_ID_EVENTS if not _has_record_session_id_hook_for_event(settings_json, event)]


def _detect_record_session_id_hooks_missing(mcp_json: dict, settings_json: dict) -> bool:
    return bool(_missing_record_session_id_events(settings_json))


def _apply_record_session_id_hooks_missing(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Appends the CORE `record_session_id.py` block for whichever of
    `_RECORD_SESSION_ID_EVENTS` this migration's `detect` found missing --
    and ONLY those event(s) -- to whatever `settings_json` already has.
    Deliberately per-event, not "always both": a partially-configured
    project that already has (say) `SessionEnd`'s registration but not
    `SessionStart`'s must get only `SessionStart` added -- appending BOTH
    unconditionally would duplicate the one that's already there (see
    `_missing_record_session_id_events`'s own docstring for the real-world
    scenario this fixes, found in Copilot review).

    Deliberately does NOT go through `setup_project_lib.merge_settings_hooks`
    (unlike what an earlier draft of this migration, following the issue's
    own suggested implementation literally, did) -- that function's
    "strip every toolkit-owned inner hook for an event present in the
    generated dict, then re-add only what was just generated" semantics is
    exactly right for `init`, which regenerates every toolkit-owned block on
    every run, but wrong here: this migration's own `detect` fires precisely
    for a project that adopted local-compress BEFORE the session-id hook shipped, i.e. one
    whose PostToolUse already has a REAL `compress_output.py` block and
    no separate CORE block at all (the template's own SessionStart entry for
    record_session_id.py didn't exist yet when that project was set up --
    it was originally a PostToolUse entry, replaced by SessionStart).
    Calling `build_settings_hooks(..., include_compress=False)`
    and merging the result would treat PostToolUse as "generated -> only the
    core block" and, via `merge_settings_hooks`'s strip-then-replace logic,
    silently DELETE that project's real, working `compress_output.py`
    entry -- confirmed by writing that version first and catching it wiping
    the compress hook out of a fixture that had one, in this file's own tests.
    A pure append has no such failure mode: it only ever adds the core
    blocks this migration's `detect` found missing, never inspects or
    touches any other block.

    Still reuses `build_settings_hooks` itself (not `merge_settings_hooks`)
    purely to get the core blocks' `command`/`args` resolved against THIS
    `MigrationContext`'s `tools_repo_dir`/`venv_python`. With
    `include_compress=False` the compress-gated blocks are stripped from the
    RETURNED dict (not from `settings_json`), but `SessionEnd` still holds
    more than one CORE block (record_session_id.py and
    session_end_pr_rounds.py), so the blocks are filtered down to this
    migration's own script: appending all of them would duplicate the
    other core hook whenever it is already registered.
    """
    settings_json = copy.deepcopy(settings_json)
    missing_events = _missing_record_session_id_events(settings_json)
    if not missing_events:
        return mcp_json, settings_json

    template = load_json(Path(ctx.tools_repo_dir) / "templates" / "settings.json.template")
    generated_hooks = build_settings_hooks(
        template, venv_python=ctx.venv_python, tools_repo_dir=ctx.tools_repo_dir, include_compress=False
    )
    hooks = settings_json.setdefault("hooks", {})
    for event in missing_events:
        existing_blocks = hooks.setdefault(event, [])
        existing_blocks.extend(
            copy.deepcopy(b) for b in _blocks_for_script(generated_hooks[event], "record_session_id.py")
        )
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# pr-round-capture-hook-missing
# ---------------------------------------------------------------------------


def _blocks_for_script(blocks: list, script_name: str) -> list:
    """The blocks whose first inner hook runs `script_name` (matched by basename, like every
    other hook lookup in this toolkit)."""
    out = []
    for block in blocks:
        inner = block.get("hooks") or []
        first_args = inner[0].get("args") if inner else None
        if first_args and Path(first_args[-1]).name == script_name:
            out.append(block)
    return out


def _has_pr_round_capture_hook(settings_json: dict) -> bool:
    for block in settings_json.get("hooks", {}).get("SessionEnd", []):
        for hook in block.get("hooks", []):
            if any(Path(a).name == PR_ROUND_CAPTURE_HOOK_SCRIPT for a in hook.get("args", [])):
                return True
    return False


def _detect_pr_round_capture_hook_missing(mcp_json: dict, settings_json: dict) -> bool:
    return not _has_pr_round_capture_hook(settings_json)


def _apply_pr_round_capture_hook_missing(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Appends the CORE `session_end_pr_rounds.py` SessionEnd block, and only that block, to
    whatever `settings_json` already has. A pure append for the reason
    `_apply_record_session_id_hooks_missing` gives (the merge primitives strip and re-add
    every toolkit-owned block of an event, which a one-gap migration must not do). The hook
    is a silent no-op until CLAUDE_RUNWAY_CAPTURE_PR_ROUNDS is exported, so adding it changes
    nothing a session does by itself.
    """
    settings_json = copy.deepcopy(settings_json)
    if _has_pr_round_capture_hook(settings_json):
        return mcp_json, settings_json
    template = load_json(Path(ctx.tools_repo_dir) / "templates" / "settings.json.template")
    generated_hooks = build_settings_hooks(
        template, venv_python=ctx.venv_python, tools_repo_dir=ctx.tools_repo_dir, include_compress=False
    )
    hooks = settings_json.setdefault("hooks", {})
    hooks.setdefault("SessionEnd", []).extend(
        copy.deepcopy(b) for b in _blocks_for_script(generated_hooks["SessionEnd"], PR_ROUND_CAPTURE_HOOK_SCRIPT)
    )
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# qdrant-server-replaced (feature: own qdrant MCP server)
# ---------------------------------------------------------------------------
#
# This migration replaces two earlier ones that no longer have anything to do:
# `hf-hub-offline-missing` (the new server never needs HF_HUB_OFFLINE: the
# embedding provider loads from the local cache without the network on its own)
# and `local-compress-embedding-model-missing` (the compact embedding model now
# lives in the `qdrant` block, and this migration carries it over, pinning the
# legacy model exactly as that one did).

_THIRD_PARTY_QDRANT_SCRIPT = "mcp-server-qdrant"
# The script the server ran as before it became `compact_mcp_server.py`. Spelled
# out here on purpose: this and compact-server-renamed below are the only places
# that still need the old name.
_OWN_QDRANT_SCRIPT = "qdrant_mcp_server.py"
_NEW_COMPACT_SCRIPT = "compact_mcp_server.py"
COMPACT_SERVER_KEY = "compact"


def _launches_third_party_qdrant_server(block: object) -> bool:
    """
    True when a server block (any key) still starts the third-party
    `mcp-server-qdrant` console script -- as its `command` (what `init` wrote:
    `<venv>/bin/mcp-server-qdrant`, `.exe` on Windows) or, for a hand-edited
    launcher such as `uvx`/`pipx run`, as one of its `args`, with or without a
    version pin (`mcp-server-qdrant@0.7.1`, `==0.7.1`). Matched by basename so
    it holds wherever the venv or tool environment lives.
    """
    if not isinstance(block, dict):
        return False
    candidates = [block.get("command")] + list(block.get("args") or [])
    for value in candidates:
        if not isinstance(value, str):
            continue
        name = strip_launcher_version(Path(value).name)
        if name.lower().endswith(".exe"):
            name = name[: -len(".exe")]
        if name == _THIRD_PARTY_QDRANT_SCRIPT:
            return True
    return False


def _third_party_qdrant_keys(mcp_json: dict) -> "list[str]":
    """Keys of the blocks that still start the third-party console script,
    whatever the user named them (found by what they launch, not by key). Empty
    once there is a `compact` block: a third-party server next to it is the
    user's own, not this toolkit's old one (see `old_compact_server_keys`)."""
    servers = mcp_json.get(MCP_SERVERS_KEY)
    if not isinstance(servers, dict) or isinstance(servers.get(COMPACT_SERVER_KEY), dict):
        return []
    return [key for key, block in servers.items() if _launches_third_party_qdrant_server(block)]


def _detect_qdrant_server_replaced(mcp_json: dict, settings_json: dict) -> bool:
    """False for a project with no such block (nothing to rewrite) and for
    one that already runs this repo's own server (nothing left to do), which is
    what makes re-running `upgrade` a no-op."""
    return bool(_third_party_qdrant_keys(mcp_json))


def _env_str(env: object, key: str) -> str:
    value = env.get(key) if isinstance(env, dict) else None
    return value if isinstance(value, str) else ""


# Pre-move servers that talk to Qdrant, in the order a missing value is looked
# for. `init` wrote the same URL and key into all of them, but a hand-edited or
# older config can have them in only one (the setup skill checks every one of
# these blocks for the key for exactly that reason), and the compact tools now
# reach Qdrant through the compact block alone.
_QDRANT_USING_SERVERS = (LOCAL_COMPRESS_SERVER, CODEBASE_INDEXER_SERVER, "memory-bank")


def _first_qdrant_env_str(servers: dict, key: str, first: str) -> str:
    """The first non-blank `key` found across the Qdrant-using pre-move blocks,
    starting with `first`, the third-party block's own key."""
    for name in (first, *_QDRANT_USING_SERVERS):
        block = servers.get(name)
        value = _env_str(block.get("env") if isinstance(block, dict) else None, key)
        if value.strip():
            return value
    return ""


def _with_server_key(mcp_json: dict, old_key: str, new_key: str) -> dict:
    """A copy of `mcp_json` whose `old_key` server block is keyed `new_key`
    (same position). A no-op rename when the keys are equal."""
    view = dict(mcp_json)
    view[MCP_SERVERS_KEY] = {(new_key if key == old_key else key): block for key, block in mcp_json[MCP_SERVERS_KEY].items()}
    return view


def _apply_qdrant_server_replaced(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Replaces the block that launches the third-party server with the `compact`
    block (`mcpservers/compact_mcp_server.py` under the venv interpreter, with
    the env that server reads), reusing `build_mcp_servers` (the SAME function
    `init` uses) so it cannot drift from a fresh `init`. The old block is
    removed under whatever key it had, so this lands directly on the final key
    and `compact-server-renamed` has nothing left to do for it. When more than
    one block launches the third-party script, or an unrelated block is already
    keyed `compact`, it says so and changes nothing. Only that one block is
    touched; every other server, and the whole of `settings.json`, is left as
    it was. The settings files that name the old key are moved to `compact` by
    `compact-server-settings-renamed`, which reads that key before this runs.

    What is carried over from the old config, so nothing a user set is reset:
      - `QDRANT_URL` and `QDRANT_API_KEY` from the old block. Its
        `COLLECTION_NAME`/`EMBEDDING_MODEL` (falling back to the
        `codebase-indexer` block's) are used only to build the block and pin
        the compact model; the new block does not carry them, since the
        compact server reads neither. The URL and key fall back through `local-compress`, `codebase-indexer`
        and `memory-bank`, so a credential kept in only one of them survives);
      - the conversation-compact settings from the `local-compress` block,
        where the compact tools used to live: `COMPACT_COLLECTION`, the LM
        Studio URL and model, and the compact embedding model. The model is
        resolved by `resolve_compact_embedding_model`, so an install whose
        compacts were stored before that setting existed is pinned to
        `BAAI/bge-small-en`, never the new default, which would orphan them.
        (The `local-compress` block itself is left alone here: it keeps
        working, it just no longer serves the compact tools. Its leftover
        Qdrant and compact keys are removed afterwards by
        `local-compress-dead-env-dropped`, which waits for this step.)

    What is dropped, because the new server has no use for it: `HF_HUB_OFFLINE`,
    `FASTEMBED_CACHE_PATH` (set in code now) and the `TOOL_FIND_DESCRIPTION`/
    `TOOL_STORE_DESCRIPTION` texts (the descriptions live in the server).
    """
    if _refuse_mixed_old_compact_blocks(mcp_json):
        return mcp_json, settings_json
    third_party_keys = _third_party_qdrant_keys(mcp_json)
    if len(third_party_keys) != 1:
        print(
            "      Not applied: more than one .mcp.json block launches the third-party qdrant server "
            f"({', '.join(third_party_keys)}). Leave one, then run upgrade again."
        )
        return mcp_json, settings_json
    old_key = third_party_keys[0]
    if old_key != COMPACT_SERVER_KEY and COMPACT_SERVER_KEY in mcp_json.get(MCP_SERVERS_KEY, {}):
        print(f"      Not applied: .mcp.json already has a different '{COMPACT_SERVER_KEY}' block next to '{old_key}'.")
        return mcp_json, settings_json
    mcp_json = copy.deepcopy(mcp_json)
    servers = mcp_json.setdefault(MCP_SERVERS_KEY, {})
    old_env = servers.get(old_key, {}).get("env", {})
    indexer_env = servers.get(CODEBASE_INDEXER_SERVER, {}).get("env", {})
    compress_env = servers.get(LOCAL_COMPRESS_SERVER, {}).get("env", {})
    # The old third-party block's own values win. A value missing from it is looked
    # for in the other Qdrant-using blocks, so an authenticated install whose
    # key lives only in local-compress (or the indexer) keeps it instead of
    # having the moved compact tools write an empty one.
    qdrant_url = _first_qdrant_env_str(servers, "QDRANT_URL", old_key) or QDRANT_URL_DEFAULT
    qdrant_api_key = _first_qdrant_env_str(servers, "QDRANT_API_KEY", old_key)

    collection_name = _env_str(old_env, "COLLECTION_NAME") or _env_str(indexer_env, "COLLECTION_NAME") or "project"
    embedding_model = _env_str(old_env, "EMBEDDING_MODEL") or _env_str(indexer_env, "EMBEDDING_MODEL")

    template = load_json(Path(ctx.tools_repo_dir) / "templates" / "mcp.json.template")
    template_model = template[MCP_SERVERS_KEY][CODEBASE_INDEXER_SERVER]["env"]["EMBEDDING_MODEL"]
    generated = build_mcp_servers(
        template,
        collection_name=collection_name,
        venv_python=ctx.venv_python,
        tools_repo_dir=ctx.tools_repo_dir,
        home_dir=Path.home(),
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        lmstudio_url=_env_str(compress_env, "CLAUDE_RUNWAY_LMSTUDIO_URL") or LMSTUDIO_URL_DEFAULT,
        lmstudio_model=_env_str(compress_env, "CLAUDE_RUNWAY_LMSTUDIO_MODEL"),
        compact_collection=_env_str(compress_env, "COMPACT_COLLECTION"),
        embedding_model=embedding_model,
        compact_embedding_model=resolve_compact_embedding_model(
            # The old block under the key the resolver reads, so an install whose compacts were
            # stored before COMPACT_EMBEDDING_MODEL existed is still pinned to the legacy model.
            _with_server_key(mcp_json, old_key, COMPACT_SERVER_KEY),
            embedding_model or template_model,
        ),
        include_compress=False,
    )
    # Same position the old block had, under the final key.
    mcp_json[MCP_SERVERS_KEY] = {
        (COMPACT_SERVER_KEY if key == old_key else key): (generated[COMPACT_SERVER_KEY] if key == old_key else block)
        for key, block in servers.items()
    }
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# record-session-id-sessionstart
# ---------------------------------------------------------------------------


def _detect_record_session_id_posttooluse_wildcard(mcp_json: dict, settings_json: dict) -> bool:
    """
    True when .claude/settings.json still has the OLD PostToolUse '.*' block
    for record_session_id.py (the original registration, superseded
    by SessionStart).  Detects by matcher value AND script name
    so a user's own unrelated '.*' PostToolUse block isn't falsely flagged.
    """
    for block in settings_json.get("hooks", {}).get("PostToolUse", []):
        if block.get("matcher") != ".*":
            continue
        for hook in block.get("hooks", []):
            if any(Path(a).name == "record_session_id.py" for a in hook.get("args", [])):
                return True
    return False


def _apply_record_session_id_posttooluse_wildcard(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Removes only the record_session_id.py INNER HOOK entry from any PostToolUse
    block whose matcher is '.*' -- the stale registration that fired a Python
    subprocess (~400ms on Windows) on every single tool call.
    Operates at INNER-HOOK granularity (same as _strip_toolkit_owned_inner_hooks
    in setup_project_lib.py), not whole-block: if a user manually added another
    inner hook to the same '.*' block, only the record_session_id.py entry is
    removed and the block survives with the remaining content intact (confirmed
    as the data-loss-safe behaviour by Copilot review).  A block
    that contained ONLY the record_session_id.py entry is dropped entirely,
    leaving 'PostToolUse: []' rather than removing the key -- consistent with
    _strip_toolkit_owned_inner_hooks.  An empty PostToolUse array is harmless.

    Safety guard: returns unchanged (no-op) when SessionStart is not yet present,
    preventing the dangerous state of removing the PostToolUse fallback before
    its replacement is in place (see inline comment below).  Re-run after
    record-session-id-hooks-missing has added the SessionStart block.
    """
    # Safety guard: only remove the stale PostToolUse
    # '.*' block if a SessionStart registration for record_session_id.py is
    # ALREADY PRESENT in the current (in-memory) settings_json.  Without this
    # guard, a user who declines record-session-id-hooks-missing (the migration
    # that ADDS SessionStart) but accepts this removal would end up with no
    # SHADOW_FILE recorder at all -- worse than the original state.
    #
    # run_upgrade passes each migration the cumulative in-memory result of all
    # prior applies, so this guard also handles the normal "both pending, both
    # accepted" case correctly: by the time this apply runs,
    # record-session-id-hooks-missing has already added SessionStart to the
    # in-memory settings_json, so the guard passes and the removal proceeds.
    if not _has_record_session_id_hook_for_event(settings_json, "SessionStart"):
        return mcp_json, settings_json  # no-op; safe to re-run after SessionStart is configured

    settings_json = copy.deepcopy(settings_json)
    hooks = settings_json.get("hooks", {})
    post_blocks = hooks.get("PostToolUse", [])
    surviving = []
    for block in post_blocks:
        if block.get("matcher") == ".*":
            # Strip at INNER-HOOK granularity (same as _strip_toolkit_owned_inner_hooks
            # in setup_project_lib.py) so a user who manually added their own hook
            # to the same '.*' block doesn't lose it.  A whole-block drop would only
            # be correct if the block contained ONLY the record_session_id.py entry --
            # confirmed as the real failure mode by Copilot review.
            remaining_inner = [
                hook for hook in block.get("hooks", [])
                if not any(Path(a).name == "record_session_id.py" for a in hook.get("args", []))
            ]
            if not remaining_inner:
                continue  # nothing left in this block -- drop it entirely
            modified = copy.deepcopy(block)
            modified["hooks"] = remaining_inner
            surviving.append(modified)
        else:
            surviving.append(block)
    hooks["PostToolUse"] = surviving
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# compress-hook-renamed
# ---------------------------------------------------------------------------


def _is_script_hook(hook: dict, script_name: str) -> bool:
    return any(Path(a).name == script_name for a in hook.get("args", []))


def _detect_compress_hook_renamed(mcp_json: dict, settings_json: dict) -> bool:
    """True when ANY hook, under any event, still invokes the pre-rename
    `compress_bash_output.py` -- a path that no longer exists in the toolkit
    repo, so that hook now fails on every tool call."""
    for blocks in settings_json.get("hooks", {}).values():
        for block in blocks:
            if any(_is_script_hook(h, LEGACY_COMPRESS_HOOK_SCRIPT) for h in block.get("hooks", [])):
                return True
    return False


def _apply_compress_hook_renamed(mcp_json: dict, settings_json: dict, ctx: MigrationContext) -> "tuple[dict, dict]":
    """
    Rewrites ONLY the script filename in each legacy hook's args
    (`.../hooks/compress_bash_output.py` -> `.../hooks/compress_output.py`),
    keeping the directory, the command/venv, the matcher, and every sibling
    inner hook exactly as they were -- the same "never delete a working
    block" discipline as record-session-id-hooks-missing (see its docstring
    for why a regenerate-and-merge would be wrong here: it would clobber a
    project's own matcher/path customizations).

    One guarded exception: if the SAME event AND MATCHER already has a hook
    invoking the new name (hand-added, or from a partial earlier run),
    rewriting would leave two compress hooks double-compressing every call
    matching it, so the stale legacy inner hook is dropped instead (the
    block itself survives if it still holds anything else). Scoped to the
    matcher, not the whole event: a legacy `Bash` block beside a new-named
    `Grep` block is NOT a duplicate -- dropping it would silently disable
    Bash compression.
    """
    settings_json = copy.deepcopy(settings_json)
    for blocks in settings_json.get("hooks", {}).values():
        new_matchers = {
            b.get("matcher")
            for b in blocks
            if any(_is_script_hook(h, COMPRESS_HOOK_SCRIPT) for h in b.get("hooks", []))
        }
        surviving = []
        for block in blocks:
            has_new = block.get("matcher") in new_matchers
            inner = []
            for hook in block.get("hooks", []):
                if _is_script_hook(hook, LEGACY_COMPRESS_HOOK_SCRIPT):
                    if has_new:
                        continue  # the new-named hook is already registered; drop the stale duplicate
                    hook["args"] = [
                        a[: -len(LEGACY_COMPRESS_HOOK_SCRIPT)] + COMPRESS_HOOK_SCRIPT
                        if Path(a).name == LEGACY_COMPRESS_HOOK_SCRIPT
                        else a
                        for a in hook.get("args", [])
                    ]
                inner.append(hook)
            if block.get("hooks") and not inner:
                continue  # block held only the stale duplicate
            if "hooks" in block:
                block["hooks"] = inner
            surviving.append(block)
        blocks[:] = surviving
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# compress-hook-matcher-covers-compact-tools (follows qdrant-server-replaced)
# ---------------------------------------------------------------------------

# The alternative `templates/settings.json.template`'s compress-hook matcher
# carries for the conversation-compact tools, served by the `compact`
# server. tests/test_upgrade_lib.py pins that the template contains exactly it.
COMPACT_TOOLS_MATCHER = "mcp__compact__(?:compact_store|compact_find|compact_prune)$"
_LOCAL_COMPRESS_MATCHER = f"mcp__{LOCAL_COMPRESS_SERVER}__.*"


def _compress_hook_blocks_missing_compact_matcher(settings_json: dict) -> "list[dict]":
    """
    Blocks that run the compress hook (under its current or its legacy name)
    with a matcher that lists the `local-compress` tools by the exact text
    `init` writes but not the compact tools' `mcp__compact__` alternative.
    A matcher this toolkit did not write (no `mcp__local-compress__.*` in it)
    is deliberately not matched: it is the user's own, and guessing where to
    splice into it could break it.
    """
    found = []
    for blocks in settings_json.get("hooks", {}).values():
        for block in blocks:
            matcher = block.get("matcher")
            if not isinstance(matcher, str):
                continue
            runs_compress_hook = any(
                _is_script_hook(h, COMPRESS_HOOK_SCRIPT) or _is_script_hook(h, LEGACY_COMPRESS_HOOK_SCRIPT)
                for h in block.get("hooks", [])
            )
            if runs_compress_hook and _LOCAL_COMPRESS_MATCHER in matcher and COMPACT_TOOLS_MATCHER not in matcher:
                found.append(block)
    return found


def _detect_compress_hook_matcher_missing_compact_tools(mcp_json: dict, settings_json: dict) -> bool:
    return bool(_compress_hook_blocks_missing_compact_matcher(settings_json))


def _apply_compress_hook_matcher_missing_compact_tools(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Adds the compact tools' `mcp__compact__` alternative right after
    `mcp__local-compress__.*` in each compress-hook matcher that lacks it. The
    compact tools used to be `mcp__local-compress__` tools, so a matcher `init`
    wrote before they moved stops reaching the hook for them after
    `qdrant-server-replaced`, silently dropping their size-based compression
    (and its savings events) until `init` is re-run. Touches nothing else: not
    the hook's command or args, not any other alternative in the matcher, not
    any other block or hook, and not a matcher the user wrote themselves.
    """
    settings_json = copy.deepcopy(settings_json)
    for block in _compress_hook_blocks_missing_compact_matcher(settings_json):
        block["matcher"] = block["matcher"].replace(
            _LOCAL_COMPRESS_MATCHER, f"{_LOCAL_COMPRESS_MATCHER}|{COMPACT_TOOLS_MATCHER}", 1
        )
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# analytics-server-missing (follows the savings and metrics tools' move)
# ---------------------------------------------------------------------------

# The values `savings_ledger.tracking_enabled()` accepts: defined once in
# `setup_project_lib` (which `init`'s savings question shares), not duplicated.
_TRACK_SAVINGS_TRUTHY = TRACK_SAVINGS_TRUTHY


def _local_compress_env(mcp_json: dict) -> dict:
    servers = mcp_json.get(MCP_SERVERS_KEY)
    block = servers.get(LOCAL_COMPRESS_SERVER) if isinstance(servers, dict) else None
    env = block.get("env") if isinstance(block, dict) else None
    return env if isinstance(env, dict) else {}


def _detect_analytics_server_missing(mcp_json: dict, settings_json: dict) -> bool:
    """
    True when this project's `local-compress` block has savings tracking on
    (its `CLAUDE_RUNWAY_TRACK_SAVINGS` is a truthy string) but there is no
    `analytics` block. That block now serves `savings_summary`/`savings_detail`/
    `savings_trend`, `get_metrics` and `record_metric`, so `/cr-savings` and
    `/cr-metrics` stop working after the tools leave `local-compress` until it
    is added. A project with tracking off is deliberately not offered THIS
    migration: the server is opt-in. An interactive `upgrade` asks about the
    tracker separately, before the migrations are listed (`run_upgrade`'s
    `offer_savings_fn`), and a yes turns tracking on so this one then applies.
    """
    servers = mcp_json.get(MCP_SERVERS_KEY)
    if isinstance(servers, dict) and "analytics" in servers:
        return False
    raw = _local_compress_env(mcp_json).get(TRACK_SAVINGS_ENV)
    return isinstance(raw, str) and raw.strip().lower() in _TRACK_SAVINGS_TRUTHY


def _existing_metrics_db(mcp_json: dict) -> str:
    """
    The `CLAUDE_RUNWAY_METRICS_DB` override this project already has, so a new
    `analytics` block reads the same file. `init --metrics-db` writes it into
    the `memory-bank` block in EVERY mode (that server writes into the store),
    and into `analytics` only with `--track-savings`; a project that never
    tracked savings therefore has it only in `memory-bank`. An older config
    can have it in `local-compress` instead, which is the fallback. First
    non-blank wins, in the same order the setup skill reads it. Without this,
    adding `analytics` for a project with a custom metrics database would
    silently split the data: `memory-bank` writes the custom file while
    `analytics` reads and writes the default one.
    """
    servers = mcp_json.get(MCP_SERVERS_KEY)
    if not isinstance(servers, dict):
        return ""
    for name in ("memory-bank", LOCAL_COMPRESS_SERVER):
        block = servers.get(name)
        value = _env_str(block.get("env") if isinstance(block, dict) else None, "CLAUDE_RUNWAY_METRICS_DB")
        # Blank is checked on the stripped text, but the ORIGINAL is returned:
        # `metrics_lib.resolve_db_path()` does not strip, and `memory-bank` keeps
        # its own value untouched, so trimming here would point `analytics` at a
        # different file than the one `memory-bank` writes.
        if value.strip():
            return value
    return ""


def _apply_analytics_server_missing(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Adds the `analytics` block, reusing `build_mcp_servers` (the SAME function
    `init --track-savings` uses) so it cannot drift from a fresh `init`. Only
    the `analytics` KEY is taken from the result; every other server, and the
    whole of `settings.json`, is left as it was. A non-blank
    `CLAUDE_RUNWAY_SAVINGS_DB` in the `local-compress` block and a non-blank
    `CLAUDE_RUNWAY_METRICS_DB` in the `memory-bank` block (else `local-compress`)
    are carried over, so the server reads the same files the tools read before
    they moved, and the same metrics file `memory-bank` writes.
    """
    mcp_json = copy.deepcopy(mcp_json)
    servers = mcp_json.setdefault(MCP_SERVERS_KEY, {})
    compress_env = _local_compress_env(mcp_json)
    template = load_json(Path(ctx.tools_repo_dir) / "templates" / "mcp.json.template")
    generated = build_mcp_servers(
        template,
        collection_name="project",
        venv_python=ctx.venv_python,
        tools_repo_dir=ctx.tools_repo_dir,
        home_dir=Path.home(),
        track_savings=True,
        savings_db=_env_str(compress_env, "CLAUDE_RUNWAY_SAVINGS_DB").strip(),
        metrics_db=_existing_metrics_db(mcp_json),
        include_compress=True,
    )
    servers["analytics"] = generated["analytics"]
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# local-compress-savings-db-inert
# ---------------------------------------------------------------------------

_SAVINGS_DB_KEY = "CLAUDE_RUNWAY_SAVINGS_DB"


def _detect_local_compress_savings_db_inert(mcp_json: dict, settings_json: dict) -> bool:
    """
    True when the `local-compress` block's env still has a
    `CLAUDE_RUNWAY_SAVINGS_DB` key (blank or not). That server only reads
    `CLAUDE_RUNWAY_TRACK_SAVINGS` (to mark a compressed result for the hook);
    it never opens the savings database, so the key there is inert. Every
    earlier `init` wrote it, blank unless `--savings-db` was given.
    """
    return _SAVINGS_DB_KEY in _local_compress_env(mcp_json)


def _apply_local_compress_savings_db_inert(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Removes just that one key from the `local-compress` env block; every
    other key, server and the whole of `settings.json` are left as they were.

    A no-op while `analytics-server-missing` is still pending:
    that migration carries this very value over into the new `analytics`
    block, so removing it first (or at all, if the user declined that one)
    would lose a real override before the one server that reads it has it.
    The guard runs here rather than in `detect` because `run_upgrade` computes
    the pending list once, before anything is applied: in a single run where
    both are accepted, `analytics-server-missing` (earlier in `MIGRATIONS`)
    has already added the block by the time this runs, so the removal goes
    ahead; if it was declined, this changes nothing and `run_upgrade` reports
    it as still pending (same pattern as `record-session-id-sessionstart`).
    """
    if _detect_analytics_server_missing(mcp_json, settings_json):
        return mcp_json, settings_json
    mcp_json = copy.deepcopy(mcp_json)
    _local_compress_env(mcp_json).pop(_SAVINGS_DB_KEY, None)
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# mcp-server-scripts-moved
# ---------------------------------------------------------------------------
#
# The five MCP server scripts moved from `tools/` to `mcpservers/` (same file
# names). Every `.mcp.json` written before that hardcodes
# `<checkout>/tools/<server>.py`, so after a pull all five servers fail to start
# until the path is rewritten. Detection is by the OLD path alone, which is what
# makes a re-run a no-op: once rewritten, nothing matches any more.

_MOVED_MCP_SERVER_SCRIPTS = (
    "compress_mcp_server",
    "analytics_mcp_server",
    "qdrant_mcp_server",
    "ingest_mcp_server",
    "memory_bank_mcp_server",
)

# `tools` as a whole path segment (either separator, so a Windows path written
# with backslashes is caught too) directly followed by one of the five script
# names and end of string. Anchoring on the segment and the exact file name
# means a user's own script that happens to sit in some other `tools/` folder,
# or a path merely ending in `compress_mcp_server.py` elsewhere, is not touched.
_OLD_MCP_SERVER_PATH = re.compile(
    r"(^|[\\/])tools([\\/])((?:" + "|".join(_MOVED_MCP_SERVER_SCRIPTS) + r")\.py)$"
)


def _rewrite_moved_server_path(value: object) -> "Optional[str]":
    """The `mcpservers/` form of an old `tools/<server>.py` path, keeping the
    separator the old path used, or None when `value` is not such a path."""
    if not isinstance(value, str):
        return None
    new, count = _OLD_MCP_SERVER_PATH.subn(r"\1mcpservers\2\3", value)
    return new if count else None


def _detect_mcp_server_scripts_moved(mcp_json: dict, settings_json: dict) -> bool:
    """True when any server block still launches one of the five scripts from
    its old `tools/` location (a bare script path in `args`)."""
    servers = mcp_json.get(MCP_SERVERS_KEY, {})
    if not isinstance(servers, dict):
        return False
    for block in servers.values():
        if not isinstance(block, dict):
            continue
        # Only a list is walked: a scalar `args` (1, true) would raise here, and a
        # bare string would be walked one character at a time. `apply` already
        # skips non-lists, so detect now agrees with it.
        args = block.get("args")
        if not isinstance(args, list):
            continue
        for arg in args:
            if _rewrite_moved_server_path(arg) is not None:
                return True
    return False


def _apply_mcp_server_scripts_moved(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Rewrites each matching `args` entry from `.../tools/<server>.py` to
    `.../mcpservers/<server>.py`, and nothing else: the venv `command`, every
    `env` value, every other server and the whole of `settings.json` are left
    as they were. Pure path rewriting rather than regenerating the blocks with
    `build_mcp_servers`, so a hand-edited block keeps everything the user put
    in it. A pipx or `uv tool` install has the same `tools/` segment under
    `<env>/src/`, so its paths are rewritten by the same rule.
    """
    mcp_json = copy.deepcopy(mcp_json)
    servers = mcp_json.get(MCP_SERVERS_KEY, {})
    for block in servers.values():
        if not isinstance(block, dict) or not isinstance(block.get("args"), list):
            continue
        block["args"] = [
            _rewrite_moved_server_path(arg) or arg for arg in block["args"]
        ]
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# codebase-indexer-script-renamed
# ---------------------------------------------------------------------------
#
# The codebase-indexer server's script was renamed from `ingest_mcp_server.py`
# to `codebase_indexer_mcp_server.py`, so its file name matches the server it
# runs like every other `<server>_mcp_server.py`. Every `.mcp.json` written
# before that names the old file, and the server fails to start until the path
# is rewritten. Matched by file name in any server block, not only the one
# keyed `codebase-indexer`, so a user who renamed that key is still migrated
# (same as mcp-server-scripts-moved above).
#
# The old name is spelled out here on purpose: this migration and
# `_MOVED_MCP_SERVER_SCRIPTS` above are the only places that still need it.

_OLD_INDEXER_SCRIPT = "ingest_mcp_server.py"
_NEW_INDEXER_SCRIPT = "codebase_indexer_mcp_server.py"

# The old script directly under a `mcpservers` path segment (either
# separator). This is the form `apply` rewrites.
_OLD_INDEXER_PATH = re.compile(r"(^|[\\/])mcpservers([\\/])" + re.escape(_OLD_INDEXER_SCRIPT) + r"$")

# The same file still under `tools/`, from before mcp-server-scripts-moved.
# `detect` counts it so one `upgrade` run on a very old install offers both
# migrations: `run_upgrade` computes the pending list once, before anything is
# applied, so detecting only the `mcpservers/` form would leave this one for a
# second run. `apply` never rewrites this form itself (see its docstring).
_OLD_INDEXER_TOOLS_PATH = re.compile(r"(^|[\\/])tools[\\/]" + re.escape(_OLD_INDEXER_SCRIPT) + r"$")


def _rewrite_renamed_indexer_path(value: object) -> "Optional[str]":
    """The renamed form of an old `.../mcpservers/ingest_mcp_server.py` path,
    keeping the directory and separator, or None when `value` is not one."""
    if not isinstance(value, str):
        return None
    new, count = _OLD_INDEXER_PATH.subn(r"\1mcpservers\2" + _NEW_INDEXER_SCRIPT, value)
    return new if count else None


def _detect_codebase_indexer_script_renamed(mcp_json: dict, settings_json: dict) -> bool:
    """True when any server block still launches the old indexer script, from
    `mcpservers/` or from the even older `tools/`."""
    servers = mcp_json.get(MCP_SERVERS_KEY, {})
    if not isinstance(servers, dict):
        return False
    for block in servers.values():
        if not isinstance(block, dict):
            continue
        # A list only, same as mcp-server-scripts-moved and this migration's own
        # apply: a scalar `args` would raise, a bare string would be walked by character.
        args = block.get("args")
        if not isinstance(args, list):
            continue
        for arg in args:
            if not isinstance(arg, str):
                continue
            if _OLD_INDEXER_PATH.search(arg) or _OLD_INDEXER_TOOLS_PATH.search(arg):
                return True
    return False


def _apply_codebase_indexer_script_renamed(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Rewrites each `.../mcpservers/ingest_mcp_server.py` entry in `args` to
    `.../mcpservers/codebase_indexer_mcp_server.py`, and nothing else: the
    venv `command`, every `env` value, every other server and the whole of
    `settings.json` are left as they were.

    A `.../tools/ingest_mcp_server.py` entry is left alone. When
    mcp-server-scripts-moved is accepted in the same run, it has already moved
    that path to `mcpservers/` (it is earlier in `MIGRATIONS`), so it is
    rewritten here. When that one was declined, rewriting the file name alone
    would point at a `tools/codebase_indexer_mcp_server.py` that has never
    existed, so this changes nothing and `run_upgrade` reports it as still
    pending (same pattern as `local-compress-savings-db-inert`).
    """
    mcp_json = copy.deepcopy(mcp_json)
    servers = mcp_json.get(MCP_SERVERS_KEY, {})
    if not isinstance(servers, dict):
        return mcp_json, settings_json
    for block in servers.values():
        if not isinstance(block, dict) or not isinstance(block.get("args"), list):
            continue
        block["args"] = [
            _rewrite_renamed_indexer_path(arg) or arg for arg in block["args"]
        ]
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# cb-indexer-tools-renamed (codebase-indexer's tools renamed to cb_indexer_*,
# and qdrant-find/qdrant-store served by it as cb_indexer_find_repo/_store_repo)
# ---------------------------------------------------------------------------
#
# Every old name stops working at once (no aliases), so a permission rule or a
# hook matcher that still names one silently stops matching. This rewrites the
# ones that name the toolkit's own servers, found BY SHAPE: the server key is
# whatever the user named the block that launches the script, never assumed.

# Old indexer tool -> new, as the bare tool name an `mcp__<key>__<tool>` rule ends in.
_RENAMED_INDEXER_TOOLS = {
    name: f"cb_indexer_{name}"
    for name in (
        "index_repo",
        "sync_repo",
        "preview_index",
        "get_collection_info",
        "find_in_collection",
        "set_collection_description",
        "list_collections",
    )
}
# The two tools that moved off the `qdrant` server.
_MOVED_QDRANT_TOOLS = {"qdrant-find": "cb_indexer_find_repo", "qdrant-store": "cb_indexer_store_repo"}
_INDEXER_SCRIPTS = ("ingest_mcp_server.py", "codebase_indexer_mcp_server.py")


def _launcher_keys(mcp_json: dict, script_names: "tuple[str, ...]") -> "list[str]":
    """Keys of every server block whose `command` or `args` has a basename in
    `script_names` -- matched by file name (a `uvx`-style version pin such as
    `mcp-server-qdrant@0.7.1` dropped), so the key the user chose does not
    matter. Shared with `init` (`setup_project_lib.launcher_keys`)."""
    return launcher_keys(mcp_json, script_names)


def _tool_renames(mcp_json: dict, ctx: "Optional[MigrationContext]" = None) -> "tuple[dict, list[str]]":
    """
    `({old full name: new full name}, problems)`. `problems` is non-empty when
    either launcher matches more than one block: which block owns a rule is then
    a guess, so nothing is renamed and the caller reports it instead. A missing
    indexer block means there is nothing to rename to, so the map is empty.

    The old qdrant block's key comes from its shape when it is still there,
    else from `ctx.compact_old_key`. That fallback is what an apply needs on a
    third-party install: `qdrant-server-replaced` runs earlier in the same
    `upgrade` and has already turned the block into `compact`, so no block of
    the old shape is left to read the key from, and without it the
    `qdrant-find`/`qdrant-store` rules would stay on a server that no longer
    has those tools. `run_upgrade` reads that key before anything is applied,
    and only when exactly one old block existed, so the ambiguity rule above
    still holds. `detect` passes no `ctx`: it runs before anything is applied,
    when the block is still found by shape.
    """
    indexer_keys = _launcher_keys(mcp_json, _INDEXER_SCRIPTS)
    qdrant_keys = find_old_compact_server_keys(mcp_json)
    if not qdrant_keys and ctx is not None and ctx.compact_old_key:
        qdrant_keys = [ctx.compact_old_key]
    problems = []
    if len(indexer_keys) > 1:
        problems.append(
            f"more than one .mcp.json block launches the codebase-indexer script ({', '.join(indexer_keys)})"
        )
    if len(qdrant_keys) > 1:
        problems.append(f"more than one .mcp.json block launches the qdrant script ({', '.join(qdrant_keys)})")
    if problems or len(indexer_keys) != 1:
        return {}, problems
    indexer = indexer_keys[0]
    renames = {f"mcp__{indexer}__{old}": f"mcp__{indexer}__{new}" for old, new in _RENAMED_INDEXER_TOOLS.items()}
    if qdrant_keys:
        renames.update(
            {f"mcp__{qdrant_keys[0]}__{old}": f"mcp__{indexer}__{new}" for old, new in _MOVED_QDRANT_TOOLS.items()}
        )
    return renames, []


def _old_names_under_every_candidate_key(mcp_json: dict) -> "set[str]":
    """Every old full name under EVERY candidate key, for the stop-and-report
    case: detect still has to say whether anything is waiting on the user."""
    names = set()
    for key in _launcher_keys(mcp_json, _INDEXER_SCRIPTS):
        names.update(f"mcp__{key}__{old}" for old in _RENAMED_INDEXER_TOOLS)
    for key in find_old_compact_server_keys(mcp_json):
        names.update(f"mcp__{key}__{old}" for old in _MOVED_QDRANT_TOOLS)
    return names


_PERMISSION_LISTS = ("allow", "deny", "ask")


def _rename_matcher(matcher: str, renames: dict) -> str:
    """Rewrites each old full name in a hook matcher, only where it is a whole
    name (not followed by a name character), so one tool is never mistaken for
    a longer name that starts with it."""
    for old, new in renames.items():
        matcher = re.sub(re.escape(old) + r"(?![\w-])", lambda _m, n=new: n, matcher)
    return matcher


def _compress_hook_matcher_blocks(settings_json: dict) -> "list[dict]":
    """Blocks that run the toolkit's compress hook (current or legacy name) --
    the only hook blocks this toolkit writes a tool-name matcher into."""
    found = []
    hooks = settings_json.get("hooks")
    if not isinstance(hooks, dict):
        return found
    for blocks in hooks.values():
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict) or not isinstance(block.get("matcher"), str):
                continue
            inner = block.get("hooks")
            if isinstance(inner, list) and any(
                isinstance(h, dict)
                and (_is_script_hook(h, COMPRESS_HOOK_SCRIPT) or _is_script_hook(h, LEGACY_COMPRESS_HOOK_SCRIPT))
                for h in inner
            ):
                found.append(block)
    return found


def _permission_rules(settings_json: dict, name: str) -> list:
    permissions = settings_json.get("permissions")
    rules = permissions.get(name) if isinstance(permissions, dict) else None
    return rules if isinstance(rules, list) else []


def _detect_cb_indexer_tools_renamed(mcp_json: dict, settings_json: dict) -> bool:
    renames, problems = _tool_renames(mcp_json)
    old_names = _old_names_under_every_candidate_key(mcp_json) if problems else set(renames)
    if not old_names:
        return False
    if any(rule in old_names for name in _PERMISSION_LISTS for rule in _permission_rules(settings_json, name)):
        return True
    placeholder = {old: "x" for old in old_names}
    return any(
        _rename_matcher(block["matcher"], placeholder) != block["matcher"]
        for block in _compress_hook_matcher_blocks(settings_json)
    )


def _apply_cb_indexer_tools_renamed(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Rewrites `permissions.allow`/`deny`/`ask` entries and compress-hook matcher
    names that use an old tool's full `mcp__<key>__<tool>` name. Touches nothing
    else: not the server blocks, not a rule on a server this toolkit does not
    launch (the user's own rules), not `settings.local.json`, and not a hook
    block that is not the toolkit's compress hook. When either launcher matches
    more than one block it says why and changes nothing, so `run_upgrade`
    reports the migration as still pending.
    """
    renames, problems = _tool_renames(mcp_json, ctx)
    if problems:
        print(
            "      Not applied: " + "; ".join(problems) + ". Rename the old tool names in "
            ".claude/settings.json by hand, or leave one block per script."
        )
        return mcp_json, settings_json
    settings_json = copy.deepcopy(settings_json)
    for name in _PERMISSION_LISTS:
        rules = _permission_rules(settings_json, name)
        rewritten = [renames.get(r, r) if isinstance(r, str) else r for r in rules]
        # A rule that is already there under the new name must not be doubled.
        rules[:] = [r for i, r in enumerate(rewritten) if not (isinstance(r, str) and r in rewritten[:i])]
    for block in _compress_hook_matcher_blocks(settings_json):
        block["matcher"] = _rename_matcher(block["matcher"], renames)
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# compact-server-renamed / compact-server-settings-renamed
# ---------------------------------------------------------------------------
#
# The `qdrant` MCP server was renamed to `compact`: its script to
# `compact_mcp_server.py`, its `.mcp.json` key to `compact`, its tool prefix to
# `mcp__compact__`. Nothing keeps answering to the old names, so the block and
# every settings entry that names it have to move together.
#
# The old block is found BY SHAPE (what it launches), never by the key `qdrant`:
# a user may have named it anything. Two migrations carry it, because the
# settings files are not part of what a config migration is handed:
#   - compact-server-renamed (a Migration) renames the `.mcp.json` block;
#   - compact-server-settings-renamed (a RepoMigration) rewrites
#     .claude/settings.json and .claude/settings.local.json.
# The second runs after the first has already renamed the block, so the old key
# is read BEFORE anything is applied (`MigrationContext.compact_old_key`). It is
# read from either old shape: our own `qdrant_mcp_server.py` or the third-party
# `mcp-server-qdrant` that `qdrant-server-replaced` swaps out. Once the block is
# renamed there is no shape left to read, so the old key is never guessed.

_COMPACT_TOOL_NAMES = ("compact_store", "compact_find", "compact_prune")
# Only the `mcpservers/` form is rewritten: a path still under `tools/` (from
# before mcp-server-scripts-moved) is left for that migration, since renaming
# the file there would point at a script that has never existed.
_OLD_COMPACT_SCRIPT_PATH = re.compile(r"(^|[\\/])mcpservers([\\/])" + re.escape(_OWN_QDRANT_SCRIPT) + r"$")
_LOCAL_SETTINGS_LISTS = ("enabledMcpjsonServers", "disabledMcpjsonServers")
# The key every `init` wrote for the old block. Used ONLY to word the refusal
# for a block upgrade cannot recognise (`_unrecognised_qdrant_block_note`);
# migrations always find the old block by shape.
_PRE_RENAME_BLOCK_KEY = "qdrant"


def find_old_compact_server_keys(mcp_json: dict) -> "list[str]":
    """
    Keys of every `.mcp.json` block that launches the pre-rename compact server
    (`qdrant_mcp_server.py`, or, while there is no `compact` block yet, the
    third-party `mcp-server-qdrant` it replaced), whatever the user named the
    block. Shared with `init` (`setup_project_lib.old_compact_server_keys`).
    `/cr-setup` uses this to tell an install that still needs `upgrade` from a
    current one.
    """
    return old_compact_server_keys(mcp_json)


def _refuse_mixed_old_compact_blocks(mcp_json: dict) -> bool:
    """
    True (after saying why) when more than one block launches an old compact
    server, counting both old shapes together: our `qdrant_mcp_server.py` and
    the third-party `mcp-server-qdrant`. Both are one set of candidates for the
    compact block, so more than one match means stop and report every match,
    never pick one. Each
    block migration checks this before changing anything, so neither
    `qdrant-server-replaced` nor `compact-server-renamed` half-migrates an
    install that has one block of each shape; both stay pending.
    """
    keys = find_old_compact_server_keys(mcp_json)
    if len(keys) <= 1:
        return False
    print(
        "      Not applied: more than one .mcp.json block launches an old compact server "
        f"({', '.join(keys)}). Leave one, then run upgrade again."
    )
    return True


def _compact_server_env(mcp_json: dict) -> dict:
    """The `env` of this project's compact server block: the `compact` block, or
    else the one old block found by shape. `{}` when there is none or it is
    ambiguous."""
    servers = mcp_json.get(MCP_SERVERS_KEY)
    if not isinstance(servers, dict):
        return {}
    block = servers.get(COMPACT_SERVER_KEY)
    if not isinstance(block, dict):
        keys = find_old_compact_server_keys(mcp_json)
        block = servers.get(keys[0]) if len(keys) == 1 else None
    env = block.get("env") if isinstance(block, dict) else None
    return env if isinstance(env, dict) else {}


def _rewrite_old_compact_script(value: object) -> "Optional[str]":
    """`value` with the old script's file name replaced (directory and separator
    kept), or None when it is not a path to that script."""
    if not isinstance(value, str):
        return None
    new, count = _OLD_COMPACT_SCRIPT_PATH.subn(
        lambda m: m.group(1) + "mcpservers" + m.group(2) + _NEW_COMPACT_SCRIPT, value
    )
    return new if count else None


def _detect_compact_server_renamed(mcp_json: dict, settings_json: dict) -> bool:
    return bool(_launcher_keys(mcp_json, (_OWN_QDRANT_SCRIPT,)))


def _apply_compact_server_renamed(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Renames the block that launches `qdrant_mcp_server.py` to `compact` (keeping
    its position and every env value) and rewrites that script's file name in
    its `command`/`args` to `compact_mcp_server.py`. Touches nothing else: not
    another server, not `settings.json`. When more than one block launches the
    script, or a different block is already keyed `compact`, it says why and
    changes nothing, so `run_upgrade` reports the migration as still pending.
    """
    keys = _launcher_keys(mcp_json, (_OWN_QDRANT_SCRIPT,))
    if not keys:
        return mcp_json, settings_json
    if _refuse_mixed_old_compact_blocks(mcp_json):
        return mcp_json, settings_json
    if len(keys) > 1:
        print(
            f"      Not applied: more than one .mcp.json block launches {_OWN_QDRANT_SCRIPT} "
            f"({', '.join(keys)}). Leave one, then run upgrade again."
        )
        return mcp_json, settings_json
    old_key = keys[0]
    if old_key != COMPACT_SERVER_KEY and COMPACT_SERVER_KEY in mcp_json[MCP_SERVERS_KEY]:
        print(
            f"      Not applied: .mcp.json already has a different '{COMPACT_SERVER_KEY}' block next to "
            f"'{old_key}'. Rename or remove one, then run upgrade again."
        )
        return mcp_json, settings_json
    original = mcp_json
    mcp_json = copy.deepcopy(mcp_json)
    block = mcp_json[MCP_SERVERS_KEY][old_key]
    command = _rewrite_old_compact_script(block.get("command"))
    if command is not None:
        block["command"] = command
    if isinstance(block.get("args"), list):
        block["args"] = [_rewrite_old_compact_script(arg) or arg for arg in block["args"]]
    if _launcher_keys(mcp_json, (_OWN_QDRANT_SCRIPT,)):
        # The script is still launched from somewhere this does not rewrite (the
        # old tools/ folder): renaming only the key would leave a block that
        # cannot start, so wait for mcp-server-scripts-moved.
        print(
            f"      Not applied: '{old_key}' still launches {_OWN_QDRANT_SCRIPT} from outside mcpservers/. "
            "Apply mcp-server-scripts-moved first."
        )
        return original, settings_json
    mcp_json[MCP_SERVERS_KEY] = {
        (COMPACT_SERVER_KEY if key == old_key else key): value for key, value in mcp_json[MCP_SERVERS_KEY].items()
    }
    return mcp_json, settings_json


# Keys the compact block used to carry and the compact server never reads.
_COMPACT_DEAD_ENV_KEYS = ("COLLECTION_NAME", "EMBEDDING_MODEL")


def _own_compact_server_keys(mcp_json: dict) -> "list[str]":
    """Keys of every block launching our compact server, under its new or its
    pre-rename script name (the rename may still be pending in this run)."""
    return _launcher_keys(mcp_json, (_NEW_COMPACT_SCRIPT, _OWN_QDRANT_SCRIPT))


def _detect_compact_server_dead_env(mcp_json: dict, settings_json: dict) -> bool:
    servers = mcp_json.get(MCP_SERVERS_KEY)
    keys = _own_compact_server_keys(mcp_json)
    # An install with more than one old compact block (of either shape) is
    # waiting on the user; changing one of its blocks would be a partial migration.
    if len(keys) != 1 or not isinstance(servers, dict) or len(find_old_compact_server_keys(mcp_json)) > 1:
        return False
    env = servers[keys[0]].get("env")
    return isinstance(env, dict) and any(k in env for k in _COMPACT_DEAD_ENV_KEYS)


def _apply_compact_server_dead_env(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """Removes `COLLECTION_NAME`/`EMBEDDING_MODEL` from the one block that
    launches our compact server. Nothing else in it, or anywhere, changes."""
    if not _detect_compact_server_dead_env(mcp_json, settings_json):
        return mcp_json, settings_json
    mcp_json = copy.deepcopy(mcp_json)
    env = mcp_json[MCP_SERVERS_KEY][_own_compact_server_keys(mcp_json)[0]]["env"]
    for key in _COMPACT_DEAD_ENV_KEYS:
        env.pop(key, None)
    return mcp_json, settings_json


# ---------------------------------------------------------------------------
# local-compress-dead-env-dropped
# ---------------------------------------------------------------------------
#
# Every `init` from before the compact tools moved wrote the Qdrant URL/key and
# the compact settings into the `local-compress` block, because that server
# held the compact tools then. `compress_mcp_server.py` reads none of them now,
# but they make the block look as if it needs Qdrant. Two things still read
# them, which is why this has guards instead of a plain pop:
#   - `qdrant-server-replaced` falls back to `local-compress`'s
#     QDRANT_URL/QDRANT_API_KEY and reads its COMPACT_COLLECTION, so nothing is
#     removed while a third-party block is still waiting on that carry-over;
#   - `resolve_compact_embedding_model` (used by `init` re-runs too) keeps
#     `local-compress`'s EMBEDDING_MODEL when the compact block has no
#     COMPACT_EMBEDDING_MODEL. In that case the key is the only record of the
#     model the compacts were stored with, and dropping it would make a later
#     `init` pin the legacy model and orphan them, so it stays.

_LOCAL_COMPRESS_DEAD_ENV_KEYS = ("QDRANT_URL", "QDRANT_API_KEY", "COMPACT_COLLECTION")
_LOCAL_COMPRESS_EMBEDDING_KEY = "EMBEDDING_MODEL"
# Any string the resolver can never return from the config itself, so a
# with/without comparison cannot be fooled by its last-resort fallback.
_RESOLVER_PROBE_MODEL = "\0no-project-model"


def _embedding_model_droppable(mcp_json: dict) -> bool:
    """True when removing `local-compress`'s EMBEDDING_MODEL does not change
    which compact model `resolve_compact_embedding_model` picks, i.e. the
    compact block already records it (or a blank value was never used)."""
    without = copy.deepcopy(mcp_json)
    _local_compress_env(without).pop(_LOCAL_COMPRESS_EMBEDDING_KEY, None)
    return resolve_compact_embedding_model(mcp_json, _RESOLVER_PROBE_MODEL) == resolve_compact_embedding_model(
        without, _RESOLVER_PROBE_MODEL
    )


def _detect_local_compress_dead_env(mcp_json: dict, settings_json: dict) -> bool:
    """
    True when the `local-compress` env still has QDRANT_URL, QDRANT_API_KEY or
    COMPACT_COLLECTION, or an EMBEDDING_MODEL that is (or, once a pending
    `qdrant-server-replaced` writes COMPACT_EMBEDDING_MODEL in this same run,
    will be) safe to drop. False with no `local-compress` block (a
    `--qdrant-only` install), and for one whose only leftover is an
    EMBEDDING_MODEL that is still the compact model's sole record, so that
    install is not offered a migration that could never apply.

    Also False while more than one old compact block (of either shape) is
    left: that install is waiting on the user to keep one, the other compact
    migrations refuse until then, and trimming `local-compress` meanwhile
    would be a partial migration (same rule as `compact-server-dead-env-dropped`).
    """
    if len(find_old_compact_server_keys(mcp_json)) > 1:
        return False
    env = _local_compress_env(mcp_json)
    if any(key in env for key in _LOCAL_COMPRESS_DEAD_ENV_KEYS):
        return True
    if _LOCAL_COMPRESS_EMBEDDING_KEY not in env:
        return False
    return bool(_third_party_qdrant_keys(mcp_json)) or _embedding_model_droppable(mcp_json)


def _apply_local_compress_dead_env(
    mcp_json: dict, settings_json: dict, ctx: MigrationContext
) -> "tuple[dict, dict]":
    """
    Removes QDRANT_URL, QDRANT_API_KEY and COMPACT_COLLECTION from the
    `local-compress` env, and EMBEDDING_MODEL when `_embedding_model_droppable`
    says so. Every other key in it (including any the user added), every other
    server and the whole of `settings.json` are left as they were.

    A no-op while any block still launches the third-party qdrant server:
    `qdrant-server-replaced` reads these values to build the compact block, so
    they must survive until it has. That covers it being declined, and it
    refusing over a clashing `compact` block. (An install with more than one
    old compact block, of either shape, is never offered this at all: see
    `detect`, re-checked here.) A third-party block next to a `compact` block
    is the user's own server, not a pending carry-over (see
    `_third_party_qdrant_keys`), so it does not hold this back. Checked
    here rather than in `detect` because `run_upgrade` computes the pending
    list once, before anything runs: when both are accepted in one run,
    `qdrant-server-replaced` (earlier in `MIGRATIONS`) has already replaced the
    block by the time this runs; otherwise this changes nothing and
    `run_upgrade` reports it as still pending (same pattern as
    `local-compress-savings-db-inert`).
    """
    if _third_party_qdrant_keys(mcp_json) or len(find_old_compact_server_keys(mcp_json)) > 1:
        return mcp_json, settings_json
    drop_embedding = _embedding_model_droppable(mcp_json)
    mcp_json = copy.deepcopy(mcp_json)
    env = _local_compress_env(mcp_json)
    for key in _LOCAL_COMPRESS_DEAD_ENV_KEYS:
        env.pop(key, None)
    if drop_embedding:
        env.pop(_LOCAL_COMPRESS_EMBEDDING_KEY, None)
    return mcp_json, settings_json


def _read_json_object(path: Path) -> "Optional[dict]":
    """A JSON object read from `path`, or None when the file is missing,
    unreadable or not an object -- a file this migration cannot safely edit."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _old_compact_key_for_settings(target_repo: Path, ctx: "Optional[MigrationContext]") -> "Optional[str]":
    """
    The key the settings files may still name, or None when there is nothing to
    rename. Order: the key `run_upgrade` read before applying anything; else the
    one block still launching an old compact server (ours or the third-party
    one, see `find_old_compact_server_keys`). It is never guessed from the key
    name: once no block of either shape is left, a later run cannot tell the
    old key from a server of the user's own, so it returns None.
    """
    if ctx is not None and ctx.compact_old_key:
        return ctx.compact_old_key
    mcp_json = _read_json_object(Path(target_repo) / MCP_JSON_FILENAME)
    servers = mcp_json.get(MCP_SERVERS_KEY) if mcp_json is not None else None
    if mcp_json is None or not isinstance(servers, dict):
        return None
    keys = find_old_compact_server_keys(mcp_json)
    if len(keys) != 1:
        return None
    return None if keys[0] == COMPACT_SERVER_KEY else keys[0]


def _drop_repeated_compact_matcher(matcher: str) -> str:
    """Removes every copy of the compact alternative after the first, so a
    matcher that already had the new one (added by
    compress-hook-matcher-covers-compact-tools) does not end up with two."""
    alt = COMPACT_TOOLS_MATCHER
    while matcher.count(alt) > 1:
        i = matcher.rfind(alt)
        if i > 0 and matcher[i - 1] == "|":
            matcher = matcher[: i - 1] + matcher[i + len(alt):]
        else:
            matcher = matcher[:i] + matcher[i + len(alt) + 1:]
    return matcher


def _settings_with_compact_renamed(settings_json: dict, old_key: str) -> dict:
    """A copy of `.claude/settings.json` with the compact server's tool names
    moved from `old_key` to `compact`: the toolkit's compress-hook matcher
    alternative and the `mcp__<old>`, `mcp__<old>__*` and `mcp__<old>__compact_*`
    permission rules. Every other alternative and rule is left exactly as it is."""
    new = copy.deepcopy(settings_json)
    names = {f"mcp__{old_key}__{tool}": f"mcp__{COMPACT_SERVER_KEY}__{tool}" for tool in _COMPACT_TOOL_NAMES}
    _rename_compact_permission_rules(new, old_key)
    old_alternative = f"mcp__{old_key}__(?:{'|'.join(_COMPACT_TOOL_NAMES)})$"
    for block in _compress_hook_matcher_blocks(new):
        matcher = block["matcher"].replace(old_alternative, COMPACT_TOOLS_MATCHER)
        block["matcher"] = _drop_repeated_compact_matcher(_rename_matcher(matcher, names))
    return new


def _rename_compact_permission_rules(settings: dict, old_key: str) -> None:
    """Rewrites, in place, `settings`' `permissions.allow/deny/ask` rules on the
    compact server from `old_key` to `compact`: `mcp__<old>`, `mcp__<old>__*`,
    `mcp__<old>__compact_*` and each compact tool's full name. Every other rule
    is left as it is; a rule that becomes a duplicate is dropped."""
    names = {f"mcp__{old_key}__{tool}": f"mcp__{COMPACT_SERVER_KEY}__{tool}" for tool in _COMPACT_TOOL_NAMES}
    rule_names = {
        **names,
        f"mcp__{old_key}": f"mcp__{COMPACT_SERVER_KEY}",
        f"mcp__{old_key}__*": f"mcp__{COMPACT_SERVER_KEY}__*",
        f"mcp__{old_key}__compact_*": f"mcp__{COMPACT_SERVER_KEY}__compact_*",
    }
    for list_name in _PERMISSION_LISTS:
        rules = _permission_rules(settings, list_name)
        rewritten = [rule_names.get(r, r) if isinstance(r, str) else r for r in rules]
        rules[:] = [r for i, r in enumerate(rewritten) if not (isinstance(r, str) and r in rewritten[:i])]


def _local_settings_with_compact_renamed(local_json: dict, old_key: str) -> dict:
    """A copy of `.claude/settings.local.json` with `old_key` replaced by
    `compact` in `enabledMcpjsonServers`/`disabledMcpjsonServers`, in place, so
    Claude Code does not ask to approve the renamed server again, and with its
    `permissions.allow/deny/ask` rules on the compact server moved the same way
    as in `.claude/settings.json` (Claude Code saves "don't ask again" approvals
    here)."""
    new = copy.deepcopy(local_json)
    _rename_compact_permission_rules(new, old_key)
    for list_name in _LOCAL_SETTINGS_LISTS:
        entries = new.get(list_name)
        if not isinstance(entries, list):
            continue
        renamed = [COMPACT_SERVER_KEY if e == old_key else e for e in entries]
        entries[:] = [e for i, e in enumerate(renamed) if not (e == COMPACT_SERVER_KEY and e in renamed[:i])]
    return new


def _settings_files(target_repo: Path) -> "list[tuple[Path, Callable[[dict, str], dict]]]":
    claude_dir = Path(target_repo) / ".claude"
    return [
        (claude_dir / SETTINGS_JSON_FILENAME, _settings_with_compact_renamed),
        (claude_dir / "settings.local.json", _local_settings_with_compact_renamed),
    ]


def _detect_compact_server_settings_renamed(target_repo: Path) -> bool:
    old_key = _old_compact_key_for_settings(target_repo, None)
    if old_key is None:
        return False
    for path, rewrite in _settings_files(target_repo):
        data = _read_json_object(path)
        if data is not None and rewrite(data, old_key) != data:
            return True
    return False


def _apply_compact_server_settings_renamed(target_repo: Path, ctx: "Optional[MigrationContext]" = None) -> None:
    """
    Rewrites the two settings files (see `_settings_with_compact_renamed` and
    `_local_settings_with_compact_renamed`), each only when something in it
    changes and never creating either one. It does nothing until `.mcp.json`
    actually has the `compact` block and no block left launching an old
    compact server (ours or the third-party one), so declining `compact-server-renamed` cannot leave the settings
    naming a server that does not exist yet.
    """
    old_key = _old_compact_key_for_settings(target_repo, ctx)
    if old_key is None:
        return
    mcp_json = _read_json_object(Path(target_repo) / MCP_JSON_FILENAME)
    servers = mcp_json.get(MCP_SERVERS_KEY) if mcp_json is not None else None
    if mcp_json is None or not isinstance(servers, dict) or not isinstance(servers.get(COMPACT_SERVER_KEY), dict):
        return
    if find_old_compact_server_keys(mcp_json):
        return
    for path, rewrite in _settings_files(target_repo):
        data = _read_json_object(path)
        if data is None:
            continue
        new = rewrite(data, old_key)
        if new != data:
            _atomic_write_json(path, new)


# The CLAUDE.md section the template writes for the code-index tools. It names
# these tools, so it is the one section this migration may rewrite.
_OLD_TOOL_NAME_IN_TEXT = re.compile(
    r"(?<![\w-])(?:index_repo|sync_repo|preview_index|get_collection_info|find_in_collection|"
    r"set_collection_description|list_collections|qdrant-find|qdrant-store)(?![\w-])"
)
# The Durable memory section only ever cross-referenced the old third-party
# tools ("separate from qdrant-store/qdrant-find above"). Only those two names
# are renamed there, in place: that section has drifted from the template in
# other ways, and a whole-section replace would discard those edits.
_OLD_MEMORY_BANK_TOOL_NAMES = {
    "qdrant-store": "cb_indexer_store_repo",
    "qdrant-find": "cb_indexer_find_repo",
}
_OLD_MEMORY_BANK_NAME_IN_TEXT = re.compile(
    r"(?<![\w-])(" + "|".join(_OLD_MEMORY_BANK_TOOL_NAMES) + r")(?![\w-])"
)
_CLAUDE_MD_TEMPLATE = Path(__file__).resolve().parent.parent / "templates" / CLAUDE_MD_TEMPLATE_NAME
_BOM = "\ufeff"


def _stale_claude_md_spans(lines: list) -> "list[tuple[int, int]]":
    """Spans of the `## Vector memory (Qdrant MCP)` section(s) that still name an
    old tool. A section already on the new names is not touched."""
    return [
        (start, end)
        for start, end in _section_spans(lines, CLAUDE_MD_QDRANT_HEADING)
        if _OLD_TOOL_NAME_IN_TEXT.search("".join(lines[start:end]))
    ]


def _stale_memory_bank_spans(lines: list) -> "list[tuple[int, int]]":
    """Spans of the `## Durable memory (memory-bank MCP)` section(s) that still
    name `qdrant-store`/`qdrant-find`."""
    return [
        (start, end)
        for start, end in _section_spans(lines, CLAUDE_MD_MEMORY_BANK_HEADING)
        if _OLD_MEMORY_BANK_NAME_IN_TEXT.search("".join(lines[start:end]))
    ]


def _detect_cb_indexer_claude_md_renamed(target_repo: Path) -> bool:
    text = read_claude_md(Path(target_repo) / CLAUDE_MD_FILENAME)
    if text is None:
        return False
    lines = text.removeprefix(_BOM).splitlines(keepends=True)
    return bool(_stale_claude_md_spans(lines) or _stale_memory_bank_spans(lines))


def _apply_cb_indexer_claude_md_renamed(target_repo: Path, ctx: Optional[MigrationContext] = None) -> None:
    """
    Replaces each stale `## Vector memory (Qdrant MCP)` section with the
    current template's, so the tool names AND the sentence about which server
    they come from are right. In the `## Durable memory (memory-bank MCP)`
    section it only renames `qdrant-store`/`qdrant-find` in place. Everything
    outside those two sections -- the user's own text, every other section --
    is left byte for byte as it was, and so are the file's line ending and
    byte-order mark. Edits made inside the Vector memory section are replaced;
    it named tools that no longer exist.
    """
    path = Path(target_repo) / CLAUDE_MD_FILENAME
    text = read_claude_md(path)
    if text is None:
        return
    bom = _BOM if text.startswith(_BOM) else ""
    body = text[len(bom):]
    newline = "\r\n" if "\r\n" in body else "\n"
    lines = body.splitlines(keepends=True)
    spans = _stale_claude_md_spans(lines)
    memory_bank_spans = _stale_memory_bank_spans(lines)
    if not spans and not memory_bank_spans:
        return
    # Rename in the Durable memory section first: it is a line-for-line edit, so
    # the line indexes the Vector memory replacement below relies on stay valid.
    for start, end in memory_bank_spans:
        for i in range(start, end):
            lines[i] = _OLD_MEMORY_BANK_NAME_IN_TEXT.sub(
                lambda m: _OLD_MEMORY_BANK_TOOL_NAMES[m.group(1)], lines[i]
            )
    section = extract_claude_md_sections(_CLAUDE_MD_TEMPLATE.read_text(encoding="utf-8"))[CLAUDE_MD_QDRANT_HEADING]
    for start, end in reversed(spans):
        trailing = 0
        while end - trailing - 1 > start and not lines[end - trailing - 1].strip():
            trailing += 1
        had_final_newline = lines[end - 1].endswith(("\n", "\r"))
        replacement = [part + newline for part in section.split("\n")] + [newline] * trailing
        if end == len(lines) and not had_final_newline:
            replacement[-1] = replacement[-1].rstrip("\r\n")
        lines[start:end] = replacement
    path.write_bytes((bom + "".join(lines)).encode("utf-8", errors=SKILL_TEXT_ERRORS))


# List order is both display and apply order when more than one migration is
# pending; `detect` alone decides whether each one is shown at all. Order only
# matters where one migration's guard depends on another:
# record-session-id-sessionstart needs record-session-id-hooks-missing to
# appear (and be applied) earlier in this list,
# local-compress-savings-db-inert needs analytics-server-missing earlier,
# codebase-indexer-script-renamed needs mcp-server-scripts-moved earlier,
# local-compress-dead-env-dropped needs qdrant-server-replaced earlier, and
# codebase-indexer-memory-bank-collection-dropped needs
# memory-bank-server-missing earlier.
MIGRATIONS: "list[Migration]" = [
    Migration(
        id="memory-bank-server-missing",
        title="Add memory-bank MCP server to .mcp.json",
        kind="add",
        description=(
            "This project's .mcp.json has no 'memory-bank' server configured -- durable, cross-session "
            "remember/recall/forget storage isn't available here yet. Adds the memory-bank "
            "server block, reusing this project's existing compact server's QDRANT_URL/QDRANT_API_KEY."
        ),
        note=(
            "MEMORY_BANK_ID defaults to your collection name -- customize it in .mcp.json if you want a "
            "different per-project tag for recall scoping."
        ),
        detect=_detect_memory_bank_server_missing,
        apply=_apply_memory_bank_server_missing,
    ),
    # Must stay AFTER memory-bank-server-missing: that one reads this key to
    # build the memory-bank block. This one is only offered once removing the
    # key loses nothing (see _indexer_memory_bank_copy_droppable).
    Migration(
        id="codebase-indexer-memory-bank-collection-dropped",
        title="Drop MEMORY_BANK_COLLECTION from the codebase-indexer block in .mcp.json",
        kind="remove",
        description=(
            "This project's codebase-indexer block still carries MEMORY_BANK_COLLECTION, a copy of the "
            "memory-bank server's setting it once used to refuse indexing into the shared memory-bank "
            "collection. The indexer no longer reads it: it now refuses every existing collection it did not "
            "create, whatever its name. Removes just that key from the codebase-indexer block; the "
            "memory-bank block keeps its own MEMORY_BANK_COLLECTION, and every other value and server is "
            "left untouched."
        ),
        note="Restart Claude Code afterwards.",
        detect=_detect_indexer_memory_bank_collection_dropped,
        apply=_apply_indexer_memory_bank_collection_dropped,
    ),
    Migration(
        id="record-session-id-hooks-missing",
        title="Add record_session_id.py hooks to .claude/settings.json",
        kind="add",
        description=(
            "No hook entry in this project's .claude/settings.json references record_session_id.py for "
            "SessionStart or SessionEnd -- the CORE/base-install hook that keeps "
            "libs/session_id_lib.py's SHADOW_FILE session-id strategy populated isn't running here yet. "
            "Adds the SessionStart + SessionEnd blocks; any other existing hooks (including local-compress's "
            "own) are left completely untouched."
        ),
        note="",
        detect=_detect_record_session_id_hooks_missing,
        apply=_apply_record_session_id_hooks_missing,
    ),
    Migration(
        id="pr-round-capture-hook-missing",
        title="Add the session_end_pr_rounds.py SessionEnd hook to .claude/settings.json",
        kind="add",
        description=(
            "No SessionEnd hook entry in this project's .claude/settings.json references "
            "session_end_pr_rounds.py, the hook that records the session's pull-request "
            "review rounds to the shared metrics store when it ends. Adds its SessionEnd block; any other "
            "existing hooks are left completely untouched. The hook does nothing until you opt in."
        ),
        note=(
            "Opt in by exporting CLAUDE_RUNWAY_CAPTURE_PR_ROUNDS=1 in your shell profile (a hook has no env "
            "field, so it cannot be set in settings.json), then restart Claude Code. It records a PR only "
            "once it is merged or closed, and logs to pr-round-capture.log beside metrics.db."
        ),
        detect=_detect_pr_round_capture_hook_missing,
        apply=_apply_pr_round_capture_hook_missing,
    ),
    Migration(
        id="qdrant-server-replaced",
        title="Run this repo's own compact MCP server instead of mcp-server-qdrant",
        kind="update",
        description=(
            "The server in .mcp.json still launches the third-party mcp-server-qdrant console "
            "script. This repo now ships its own (mcpservers/compact_mcp_server.py): the conversation-compact tools "
            "(compact_store, compact_find, compact_prune) that /cr-compact and /cr-resume use, which "
            "have moved there from local-compress. (The note search and save tools the third-party "
            "server provided as qdrant-find/qdrant-store are served by the codebase-indexer server as "
            "cb_indexer_find_repo/cb_indexer_store_repo; the cb-indexer-tools-renamed migration updates "
            "references to them.) Replaces that block with the compact block (new command and env), "
            "keeping your Qdrant URL/key, and carrying over the compact "
            "collection, LM Studio URL/model and compact embedding model from the local-compress block; "
            "drops COLLECTION_NAME, EMBEDDING_MODEL, HF_HUB_OFFLINE, FASTEMBED_CACHE_PATH and the "
            "TOOL_*_DESCRIPTION entries, which the new server does not read (the collection and the "
            "code-index model stay in the codebase-indexer block). Permission rules and approvals in "
            ".claude/settings.json/settings.local.json are moved to compact by compact-server-settings-renamed."
        ),
        note=(
            "Restart Claude Code to load the new server. Your stored compacts stay readable: "
            "COMPACT_EMBEDDING_MODEL is pinned to the model they were stored with (BAAI/bge-small-en for "
            "installs that never set one). Do NOT change it once you have saved compacts. The Qdrant "
            "and compact settings the local-compress block no longer uses are removed by "
            "local-compress-dead-env-dropped, later in this list; `/cr-compact` and `/cr-resume` copies "
            "installed under ~/.claude/skills/ are refreshed by `upgrade` itself."
        ),
        detect=_detect_qdrant_server_replaced,
        apply=_apply_qdrant_server_replaced,
    ),
    Migration(
        id="record-session-id-sessionstart",
        title="Remove stale PostToolUse '.*' record_session_id.py hook from .claude/settings.json",
        kind="remove",
        description=(
            "This project's .claude/settings.json has the old PostToolUse '.*' registration for "
            "record_session_id.py, which fires a Python subprocess (~400ms on Windows) on "
            "EVERY tool call. It was replaced by a SessionStart hook that fires exactly once per "
            "session lifecycle event (startup/resume/clear/compact/fork). Removes the stale '.*' block; "
            "any other PostToolUse hooks are left completely untouched. Run 'claude-runway-setup upgrade' "
            "first to add the SessionStart block if it isn't present yet."
        ),
        note=(
            "If the record-session-id-hooks-missing migration is also pending in the same run, apply "
            "it first (it appears earlier in this list, so auto-yes handles ordering automatically). "
            "If you decline record-session-id-hooks-missing, this migration becomes a safe no-op -- "
            "it will not remove the PostToolUse fallback until a SessionStart registration is in place."
        ),
        detect=_detect_record_session_id_posttooluse_wildcard,
        apply=_apply_record_session_id_posttooluse_wildcard,
    ),
    Migration(
        id="compress-hook-renamed",
        title="Point the compress hook at hooks/compress_output.py",
        kind="update",
        description=(
            "This project's .claude/settings.json still runs hooks/compress_bash_output.py, which was "
            "renamed to hooks/compress_output.py -- the old path no longer exists, so "
            "output compression silently stops working. Rewrites just the script filename in each such "
            "hook; the venv path, tools-repo directory, matcher, and every other hook are left untouched."
        ),
        note="",
        detect=_detect_compress_hook_renamed,
        apply=_apply_compress_hook_renamed,
    ),
    Migration(
        id="compress-hook-matcher-covers-compact-tools",
        title="Make the compress hook matcher cover the compact tools",
        kind="update",
        description=(
            "This project's .claude/settings.json compress hook matches the local-compress tools but not "
            "mcp__compact__compact_store/compact_find/compact_prune, where the conversation-compact tools now "
            "live, so their size-based compression stops. Adds that "
            "alternative to the matcher right after mcp__local-compress__.*; every other part of the matcher, "
            "and every other hook, is left untouched. A matcher you wrote by hand (without "
            "mcp__local-compress__.*) is never edited."
        ),
        note="",
        detect=_detect_compress_hook_matcher_missing_compact_tools,
        apply=_apply_compress_hook_matcher_missing_compact_tools,
    ),
    Migration(
        id="analytics-server-missing",
        title="Add the opt-in analytics MCP server to .mcp.json",
        kind="add",
        description=(
            "This project tracks savings (CLAUDE_RUNWAY_TRACK_SAVINGS is on in its local-compress block), "
            "but its .mcp.json has no 'analytics' server. The savings and metrics tools (savings_summary, "
            "savings_detail, savings_trend, get_metrics, record_metric) have moved there from "
            "local-compress, so /cr-savings and /cr-metrics stop working until it is added. Adds the "
            "analytics block, carrying over any CLAUDE_RUNWAY_SAVINGS_DB override from the "
            "local-compress block and any CLAUDE_RUNWAY_METRICS_DB override from the memory-bank "
            "(or, in an older config, local-compress) block. Recording is unaffected either way: the "
            "hooks still write savings events without it."
        ),
        note=(
            "Restart Claude Code to load the new server. A project that does not track savings is not "
            "offered this migration; an interactive `upgrade` asks about the tracker first, and "
            "`init --track-savings` writes the block for a new setup."
        ),
        detect=_detect_analytics_server_missing,
        apply=_apply_analytics_server_missing,
    ),
    # Must stay AFTER analytics-server-missing: that one reads this key to
    # carry an override over, and this one's apply is a no-op until it has.
    Migration(
        id="local-compress-savings-db-inert",
        title="Remove the unused CLAUDE_RUNWAY_SAVINGS_DB from the local-compress server env",
        kind="remove",
        description=(
            "This project's local-compress block still sets CLAUDE_RUNWAY_SAVINGS_DB, which that server "
            "does not read: it never opens the savings database. The hooks write it (reading the shell "
            "export) and the analytics server reads it (from its own block). Removes just that key; "
            "CLAUDE_RUNWAY_TRACK_SAVINGS, which local-compress does read, stays."
        ),
        note=(
            "If the removed value was a non-default path, keep it in the analytics block and your shell "
            "export; `claude-runway-doctor` compares those two. If analytics-server-missing is also "
            "pending, this changes nothing until that one has carried the value over."
        ),
        detect=_detect_local_compress_savings_db_inert,
        apply=_apply_local_compress_savings_db_inert,
    ),
    Migration(
        id="mcp-server-scripts-moved",
        title="Point the MCP servers at mcpservers/ instead of tools/",
        kind="update",
        description=(
            "This project's .mcp.json launches one or more of the five MCP server scripts "
            "(qdrant, ingest, memory_bank, compress, analytics) from tools/, where they no longer "
            "are: they moved to mcpservers/ (same file names; codebase-indexer's ingest_mcp_server.py "
            "is then renamed by codebase-indexer-script-renamed), so those servers fail to start until "
            "the path is rewritten. Rewrites just the script path in each such server's args from "
            ".../tools/<server>.py to .../mcpservers/<server>.py; the venv command, env values, "
            "every other server and .claude/settings.json are left untouched."
        ),
        note=(
            "Restart Claude Code to load the servers from their new location. A pipx or `uv tool` "
            "install needs reinstalling first (`pipx upgrade claude-runway` / `uv tool upgrade "
            "claude-runway`), since the old install has no mcpservers/ directory yet."
        ),
        detect=_detect_mcp_server_scripts_moved,
        apply=_apply_mcp_server_scripts_moved,
    ),
    Migration(
        id="codebase-indexer-script-renamed",
        title="Point codebase-indexer at codebase_indexer_mcp_server.py",
        kind="update",
        description=(
            "This project's .mcp.json launches the codebase-indexer server from "
            "mcpservers/ingest_mcp_server.py, which was renamed to "
            "mcpservers/codebase_indexer_mcp_server.py, so that server fails to start until the path "
            "is rewritten. Rewrites just that file name in args, keeping the directory; the venv "
            "command, env values, every other server and .claude/settings.json are left untouched."
        ),
        note=(
            "Restart Claude Code to load the server from its new file. A pipx or `uv tool` install "
            "needs upgrading first (`pipx upgrade claude-runway` / `uv tool upgrade claude-runway`). "
            "If mcp-server-scripts-moved is also pending, this changes nothing until that one has "
            "moved the path to mcpservers/."
        ),
        detect=_detect_codebase_indexer_script_renamed,
        apply=_apply_codebase_indexer_script_renamed,
    ),
    Migration(
        id="cb-indexer-tools-renamed",
        title="Rename codebase-indexer's tools in .claude/settings.json to cb_indexer_*",
        kind="update",
        description=(
            "The codebase-indexer server's tools were renamed to cb_indexer_* (index_repo is now "
            "cb_indexer_index_repo, and so on), and qdrant-find/qdrant-store moved from the qdrant server "
            "to it as cb_indexer_find_repo/cb_indexer_store_repo. Every old name stops working at once, "
            "so a permission rule or a compress-hook matcher name that still uses one silently "
            "stops matching. Rewrites each such entry in .claude/settings.json's permissions.allow/deny/ask "
            "and in the toolkit's compress-hook matcher to the new full name; the server keys, every other "
            "rule and every other hook are left untouched. Finds the two servers by the script each "
            "launches, not by key, and changes nothing if either script is launched by more than one block."
        ),
        note=(
            "Restart Claude Code to load the renamed tools. Not touched, so update them by hand if they "
            "name an old tool: rules in your user-level ~/.claude/settings.json, rules in "
            ".claude/settings.local.json, and any rule of your own on a server this toolkit does not launch. "
            "The new tools are deliberately not added to the compress hook, as qdrant-find/qdrant-store were not. "
            "If an earlier upgrade already replaced the mcp-server-qdrant block, rules still naming "
            "mcp__<old key>__qdrant-find/qdrant-store are left as they are (the old key can no longer be "
            "told apart from a server of your own): rename them to "
            "mcp__<indexer key>__cb_indexer_find_repo/cb_indexer_store_repo by hand, where <indexer key> is "
            "the key of the .mcp.json block that launches codebase_indexer_mcp_server.py (codebase-indexer "
            "unless you renamed it)."
        ),
        detect=_detect_cb_indexer_tools_renamed,
        apply=_apply_cb_indexer_tools_renamed,
    ),
    Migration(
        id="compact-server-renamed",
        title="Rename the qdrant MCP server block in .mcp.json to compact",
        kind="update",
        description=(
            "The server that holds the conversation-compact tools (compact_store, compact_find, compact_prune) "
            "was renamed from qdrant to compact: its script is now mcpservers/compact_mcp_server.py, its "
            ".mcp.json key is compact and its tools are mcp__compact__*. Every old name stops working at "
            "once, with no transition. Renames the block that launches the old script (found by that script, "
            "not by its key) to compact, keeps its env as it is, and points it at the new script. The "
            "settings files are handled by the next step. Changes nothing, and says why, if more than one "
            "block launches the old script or a different block is already called compact."
        ),
        note=(
            "Restart Claude Code to load the renamed server. Not touched, so update them by hand if they name "
            "the old server: rules in your user-level ~/.claude/settings.json (mcp__qdrant__*)."
        ),
        detect=_detect_compact_server_renamed,
        apply=_apply_compact_server_renamed,
    ),
    Migration(
        id="compact-server-dead-env-dropped",
        title="Drop COLLECTION_NAME and EMBEDDING_MODEL from the compact block in .mcp.json",
        kind="remove",
        description=(
            "The compact server's env block still carries COLLECTION_NAME and EMBEDDING_MODEL, left over "
            "from when it also served the project's note search. It reads neither now: the project "
            "collection and the code-index model belong to the codebase-indexer block, which keeps them. "
            "Removes just those two keys from the block that launches the compact server (found by its "
            "script, not by its key); every other value and every other server is left untouched. "
            "Changes nothing if more than one block launches it."
        ),
        note="Restart Claude Code afterwards. Your codebase-indexer block is not changed.",
        detect=_detect_compact_server_dead_env,
        apply=_apply_compact_server_dead_env,
    ),
    # Must stay AFTER qdrant-server-replaced: that one reads these keys to
    # build the compact block, and this one's apply is a no-op until it has.
    Migration(
        id="local-compress-dead-env-dropped",
        title="Drop the Qdrant and compact settings from the local-compress block in .mcp.json",
        kind="remove",
        description=(
            "This project's local-compress block still carries QDRANT_URL, QDRANT_API_KEY, "
            "COMPACT_COLLECTION and/or EMBEDDING_MODEL, left over from when it also served the "
            "conversation-compact tools. That server reads none of them now; the compact block has its "
            "own copies. Removes just those keys from the local-compress block; every other value "
            "(including CLAUDE_RUNWAY_LMSTUDIO_URL/MODEL and CLAUDE_RUNWAY_TRACK_SAVINGS, which it does "
            "read) and every other server is left untouched. EMBEDDING_MODEL is kept when the compact "
            "block has no COMPACT_EMBEDDING_MODEL, since it is then the only record of the model your "
            "compacts were stored with."
        ),
        note=(
            "Restart Claude Code afterwards. If qdrant-server-replaced is also pending, this changes "
            "nothing until that one has carried your Qdrant URL/key and compact settings over."
        ),
        detect=_detect_local_compress_dead_env,
        apply=_apply_local_compress_dead_env,
    ),
]


# Migrations on files inside the target repo, shown and applied after every
# config migration above.
REPO_MIGRATIONS: "list[RepoMigration]" = [
    RepoMigration(
        id="index-manifest-old-format",
        title="Remove the old-format sync manifest so the next cb_indexer_sync_repo rebuilds the index",
        kind="remove",
        description=(
            "This repo has a .qdrant_index_manifest.json in the old format. Chunks are now cut by the "
            "embedding model's token window instead of by line count, and their position metadata is "
            "line_number + char_range instead of line_range, so every file has to be re-chunked and "
            "re-embedded. The manifest only records file content, not how files were chunked, so it cannot "
            "tell. Deletes it: the next cb_indexer_sync_repo finds no manifest, rebuilds the whole index, and writes a "
            "new versioned one. Nothing is embedded or sent to Qdrant by this command."
        ),
        note=(
            "Cost: the first cb_indexer_sync_repo afterwards re-embeds the WHOLE repo in one long call, and the "
            "collection ends up with several times as many chunks as before -- more for minified or "
            "generated files, which are indexed in full with no per-file cap. It reports per-file "
            "progress and names the files that produced the most chunks. Run it when you are ready. "
            "A file that is still on disk but outside that first rebuild's scope keeps its old chunks "
            "and is recorded as kept in the new manifest, so later syncs remove its chunks if it is "
            "deleted."
        ),
        detect=_detect_old_format_manifest,
        apply=_apply_old_format_manifest,
    ),
    RepoMigration(
        id="cb-indexer-claude-md-renamed",
        title="Update CLAUDE.md's Vector and Durable memory sections to the cb_indexer_* tool names",
        kind="update",
        description=(
            "This repo's CLAUDE.md has the toolkit's '## Vector memory (Qdrant MCP)' section, and it still "
            "names the old tools (qdrant-find, sync_repo, ...), so Claude is told to call tools that no longer "
            "exist. Replaces that one section with the current template's, which names the cb_indexer_* tools "
            "and says they come from the codebase-indexer server. The '## Durable memory (memory-bank MCP)' "
            "section's reference to qdrant-store/qdrant-find is renamed to cb_indexer_store_repo/"
            "cb_indexer_find_repo in place. Everything else in CLAUDE.md, including your own text and every "
            "other section, is left exactly as it is."
        ),
        note=(
            "Any edit you made inside the Vector memory section is replaced; re-apply it after upgrading. "
            "In the Durable memory section only those two tool names change."
        ),
        detect=_detect_cb_indexer_claude_md_renamed,
        apply=_apply_cb_indexer_claude_md_renamed,
    ),
    RepoMigration(
        id="compact-server-settings-renamed",
        title="Point .claude/settings.json and settings.local.json at the compact server",
        kind="update",
        description=(
            "The qdrant MCP server is now called compact. In .claude/settings.json this rewrites the "
            "compress-hook matcher's mcp__<old>__(compact_store|compact_find|compact_prune) alternative and any "
            "permissions.allow/deny/ask rule on those tools, so compact results are still compressed and "
            "permission prompts do not come back. In .claude/settings.local.json it renames the server in "
            "enabledMcpjsonServers/disabledMcpjsonServers, so Claude Code does not ask you to approve it again, "
            "and moves the same permissions.allow/deny/ask rules (where Claude Code saves \"don't ask again\"). "
            "Every other matcher alternative (including ones you added), rule and entry is left as it is, and "
            "neither file is created."
        ),
        note=(
            "Runs only once .mcp.json has the compact block. Restart Claude Code afterwards. Your user-level "
            "~/.claude/settings.json is not touched. If you decline this step after the block is renamed, "
            "update these entries by hand: a later run cannot tell the old key from a server of your own."
        ),
        detect=_detect_compact_server_settings_renamed,
        apply=_apply_compact_server_settings_renamed,
    ),
]


def pending_repo_migrations(target_repo: "Path | str") -> "list[RepoMigration]":
    """Pure helper: every repo-file migration whose `detect` currently returns
    True for `target_repo`, in `REPO_MIGRATIONS`' order."""
    return [m for m in REPO_MIGRATIONS if m.detect(Path(target_repo))]


def pending_migrations(mcp_json: dict, settings_json: dict) -> "list[Migration]":
    """Pure helper: every migration whose `detect` currently returns True,
    in `MIGRATIONS`' own display order. Exposed separately from
    `run_upgrade` so a caller/test can compute "what's pending" without
    triggering any prompting or disk writes."""
    return [m for m in MIGRATIONS if m.detect(mcp_json, settings_json)]


def _unrecognised_qdrant_block_note(mcp_json: dict) -> str:
    """
    For a project `upgrade` refuses: a note naming a block keyed `qdrant` (what
    every `init` wrote) whose launcher it cannot recognise, e.g. `python -m ...`
    or a command string with its arguments in it. The key is used ONLY to word
    this message; nothing is migrated by key. Only `command` is shown, never
    `env`, which can hold a `QDRANT_API_KEY`. "" when there is no such block.
    """
    servers = mcp_json.get(MCP_SERVERS_KEY)
    block = servers.get(_PRE_RENAME_BLOCK_KEY) if isinstance(servers, dict) else None
    if not isinstance(block, dict):
        return ""
    command = block.get("command")
    shown = f" (command: {command!r})" if isinstance(command, str) else ""
    return (
        f"note: .mcp.json has a '{_PRE_RENAME_BLOCK_KEY}' block{shown}, but upgrade cannot tell what it "
        "launches: it recognises a command or argument that is qdrant_mcp_server.py or mcp-server-qdrant "
        "(optionally @version / ==version). If that block is this toolkit's old compact server, edit it "
        "to launch one of those directly and run upgrade again, or re-run `init` and remove the block by hand."
    )


def _has_compact_server(mcp_json: dict) -> bool:
    """True if `mcp_json` already has this toolkit's OWN base-install
    marker -- the `compact` server block, present in EVERY real `init` run
    regardless of `--qdrant-only`/`--skip-hooks` -- or a block that launches an
    old compact server (`qdrant_mcp_server.py`, or the third-party
    `mcp-server-qdrant`, version pin allowed, found by shape whatever its key),
    which is an
    install `upgrade` renames to `compact`."""
    return COMPACT_SERVER_KEY in mcp_json.get(MCP_SERVERS_KEY, {}) or bool(find_old_compact_server_keys(mcp_json))


def is_project_configured(target_repo: "Path | str") -> bool:
    """
    Path-based convenience wrapper around `_has_compact_server`, for a caller
    (`cmd_upgrade`) that wants to check this BEFORE calling `run_upgrade` at
    all -- mirroring `cmd_init`'s own `target_repo.is_dir()` pre-check, so a
    typo'd/genuinely-unconfigured target gets a clean CLI-level error and
    exit code rather than reaching `run_upgrade`'s own (necessarily
    non-process-exiting, since it's also called directly by tests/scripts)
    guard.

    `upgrade` is documented as a tool for an ALREADY-configured project
    (`init` is what a brand-new project needs first) -- without this check,
    every migration's own `detect` fires on an effectively-empty `{}` (a
    missing `.mcp.json` is treated the same as one with no keys at all) and
    happily writes a BROKEN partial config: found in Copilot review and confirmed live,
    `upgrade <empty-dir> --auto-yes` wrote a
    server block with an `env` but no `command`/`type` at all --
    plus a default `memory-bank` block, for a directory that had never been
    `init`'d.
    """
    mcp_json_path = Path(target_repo) / MCP_JSON_FILENAME
    if not mcp_json_path.exists():
        return False
    return _has_compact_server(load_existing_mcp_json(mcp_json_path))


def _atomic_write_json(path: Path, data: dict) -> None:
    """Same atomicity guarantee as `tools/setup_project.py`'s own
    `_atomic_write`/`_write_json` (temp file in the same directory, fsync,
    then `os.replace`) -- duplicated here rather than imported, since that
    helper lives in the CLI module (`tools/setup_project.py`), not a
    `libs/*.py` module this file can import the way it imports from
    `setup_project_lib`. Kept deliberately tiny and side-effect-identical so
    it can't drift in a way that matters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2) + "\n"
    fd, tmp_path_str = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_path_str)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _format_migration_block(migration: "Migration | RepoMigration", index: int, total: int) -> str:
    lines = [f"[{index}/{total}] {migration.kind.upper()}: {migration.title}", f"      {migration.description}"]
    if migration.note:
        lines.append(f"      Note: {migration.note}")
    return "\n".join(lines)


def _console_prompt(migration: "Migration | RepoMigration", index: int, total: int) -> bool:
    """Default, real interactive prompt -- prints this migration's block
    then reads a Y/n answer from stdin. Blank input (just pressing Enter)
    defaults to Yes, matching the issue's own illustrated "Apply? [Y/n]"."""
    print()
    print(_format_migration_block(migration, index, total))
    answer = input("      Apply? [Y/n] ").strip().lower()
    return answer not in ("n", "no")


def _savings_offer_applies(mcp_json: dict) -> bool:
    """
    True when the savings tracker could be offered: the project has
    a `local-compress` block (the tracker needs it; a `--qdrant-only` project
    deliberately has none), no `analytics` block, and tracking is not already
    on. A project with tracking already on is not asked: it is simply missing
    the block, and `analytics-server-missing` offers that on its own.
    """
    servers = mcp_json.get(MCP_SERVERS_KEY)
    block = servers.get(LOCAL_COMPRESS_SERVER) if isinstance(servers, dict) else None
    return (
        isinstance(block, dict)
        and not has_analytics_block(mcp_json)
        and not local_compress_tracks_savings(mcp_json)
    )


def _enable_savings_tracking(mcp_json: dict) -> dict:
    """
    A copy of `mcp_json` with `CLAUDE_RUNWAY_TRACK_SAVINGS=1` in the
    `local-compress` env block -- exactly what `init --track-savings` writes
    there. That makes `analytics-server-missing` detect the project, so the
    `analytics` block itself is added by that migration (the one function,
    `build_mcp_servers`, that `init` also uses), not by a second code path.
    """
    mcp_json = copy.deepcopy(mcp_json)
    block = mcp_json[MCP_SERVERS_KEY][LOCAL_COMPRESS_SERVER]
    if not isinstance(block.get("env"), dict):
        block["env"] = {}
    block["env"][TRACK_SAVINGS_ENV] = "1"
    return mcp_json


# The offer's id in `run_upgrade`'s returned list. Not a `Migration`: those are
# detected from the config alone and reappear on every run until applied, which
# would nag every project that never wants a local review loop. This is asked
# once per interactive run instead, like the savings tracker.
CODEBASE_REVIEWER_OFFER_ID = "codebase-reviewer-server-offer"


def _reviewer_offer_applies(mcp_json: dict) -> bool:
    """True when the `codebase-reviewer` server could be offered: the project has
    none yet."""
    return not has_codebase_reviewer_block(mcp_json)


def _add_codebase_reviewer_block(mcp_json: dict, ctx: MigrationContext) -> dict:
    """
    A copy of `mcp_json` with the `codebase-reviewer` block added through
    `build_mcp_servers` (the one function `init --codebase-reviewer` also uses,
    so the two cannot drift). `REVIEWERS_FILE` is left BLANK: the server
    requires it and has no default, and no default path or reviewers file is
    ever written. The block's Qdrant URL and key follow the project's own
    `compact` block; every other server and `settings.json` are untouched.
    """
    mcp_json = copy.deepcopy(mcp_json)
    servers = mcp_json.setdefault(MCP_SERVERS_KEY, {})
    qdrant_env = _compact_server_env(mcp_json)
    template = load_json(Path(ctx.tools_repo_dir) / "templates" / "mcp.json.template")
    generated = build_mcp_servers(
        template,
        collection_name="project",
        venv_python=ctx.venv_python,
        tools_repo_dir=ctx.tools_repo_dir,
        home_dir=Path.home(),
        qdrant_url=_env_str(qdrant_env, "QDRANT_URL").strip() or QDRANT_URL_DEFAULT,
        qdrant_api_key=_env_str(qdrant_env, "QDRANT_API_KEY"),
        codebase_reviewer=True,
    )
    servers[CODEBASE_REVIEWER_SERVER] = generated[CODEBASE_REVIEWER_SERVER]
    return mcp_json


def run_upgrade(
    target_repo: "Path | str",
    tools_repo_dir: "Path | str",
    venv_python: "Path | str",
    *,
    auto_yes: bool = False,
    dry_run: bool = False,
    prompt_fn: Optional[Callable[["Migration | RepoMigration", int, int], bool]] = None,
    offer_savings_fn: Optional[Callable[[], bool]] = None,
    offer_reviewer_fn: Optional[Callable[[], bool]] = None,
) -> "list[str]":
    """
    Reads `target_repo`'s current `.mcp.json`/`.claude/settings.json`
    (a missing file is treated as `{}`, same convention `run_setup` uses),
    computes `pending_migrations`, and -- unless `dry_run` -- applies
    whichever ones are approved (every pending one, if `auto_yes=True`;
    otherwise one at a time via `prompt_fn`, defaulting to a real console
    Y/n prompt) atomically to both files via the same temp-file+`os.replace`
    guarantee `tools/setup_project.py`'s own `_write_json` uses.

    Prints its own interactive framing (a "Checking .../Found N pending..."
    header, one block per pending migration, and a final summary line) --
    unlike `setup_project_lib.run_setup` (a pure computation the CLI prints
    for), this function owns that output directly, since `cmd_upgrade` has
    nothing useful to add around it (the issue this implements describes
    `cmd_upgrade` as simply delegating here) and the per-migration
    accept/decline loop is inherently interleaved with prompting anyway.

    `--dry-run` never prompts (there's nothing to write either way) and
    reports every pending migration as-if approved, purely for the returned
    list/printed description -- nothing is written to disk. `auto_yes=True`
    approves every pending migration with no prompt (for scripting/CI).
    Declined migrations (interactive mode only) are simply not applied and
    reappear on the next run -- no permanent-dismiss mechanism in v1, per
    the issue's own spec.

    `offer_savings_fn` is the interactive "enable the savings
    tracker?" question for a project that has never tracked savings and has no
    `analytics` server, so `/cr-savings` and `/cr-metrics` would fail with an
    unknown-tool error and nothing would say why. It is asked at most once,
    before the migrations are listed, and only when the caller passes one
    AND neither `dry_run` nor `auto_yes` is set: `None` (the default), a
    dry run and `--auto-yes` all keep today's behavior of leaving the tracker
    off. A yes turns tracking on in the `local-compress` block and applies
    `analytics-server-missing` without asking a second time; the rest of the
    flow is unchanged.

    `offer_reviewer_fn` is the same kind of one-time interactive question for
    the opt-in `codebase-reviewer` server. `tools/setup_project.py` does NOT
    pass one while that server is unreleased, so `upgrade` never
    asks; the parameter and its handling stay so the offer is easy to restore.
    When one is passed it is asked (after the savings one) only
    when the project has no such block, the caller passes one, and neither
    `dry_run` nor `auto_yes` is set. A yes adds the block with `REVIEWERS_FILE`
    BLANK and prints a warning that the setting is required and has no default:
    no path and no reviewers file are ever written. The change is written even
    when no migration is pending, and `CODEBASE_REVIEWER_OFFER_ID` is added to
    the returned list.

    Returns the list of migration `id`s that were (or, for `--dry-run`, would
    have been) applied, in `MIGRATIONS`' display order. Returns `[]` with an
    error printed (no exception, no files touched) if `target_repo` has no
    existing toolkit configuration at all -- see `is_project_configured`'s
    own docstring for why this refusal exists; `cmd_upgrade` additionally
    checks this itself BEFORE ever calling here, for a clean CLI exit code,
    but this guard stays here too since `run_upgrade` is also called
    directly (by tests, or any other script), not only through that CLI.
    """
    target_repo = Path(target_repo)
    ctx = MigrationContext(tools_repo_dir=Path(tools_repo_dir), venv_python=Path(venv_python))

    mcp_json_path = target_repo / MCP_JSON_FILENAME
    settings_path = target_repo / ".claude" / SETTINGS_JSON_FILENAME
    mcp_json = load_existing_mcp_json(mcp_json_path)
    settings_json = load_existing_settings_json(settings_path)
    # Read before anything is applied: compact-server-renamed or
    # qdrant-server-replaced re-keys this block to `compact`, and the settings
    # migration that runs after them still needs the old key.
    old_compact_keys = find_old_compact_server_keys(mcp_json)
    if len(old_compact_keys) == 1 and old_compact_keys[0] != COMPACT_SERVER_KEY:
        ctx.compact_old_key = old_compact_keys[0]

    print(f"Checking {target_repo} for pending upgrades...")

    if not _has_compact_server(mcp_json):
        print(
            f"\nerror: no existing toolkit configuration found at {mcp_json_path} (no 'compact' MCP "
            "server block) -- `upgrade` only applies migrations to an ALREADY-configured project. "
            "Run `init` first, then `upgrade` to pick up anything released since."
        )
        unrecognised = _unrecognised_qdrant_block_note(mcp_json)
        if unrecognised:
            print(unrecognised)
        return []

    savings_offer_accepted = False
    if (
        offer_savings_fn is not None
        and not dry_run
        and not auto_yes
        and _savings_offer_applies(mcp_json)
        and offer_savings_fn()
    ):
        mcp_json = _enable_savings_tracking(mcp_json)
        savings_offer_accepted = True

    reviewer_offer_accepted = False
    if (
        offer_reviewer_fn is not None
        and not dry_run
        and not auto_yes
        and _reviewer_offer_applies(mcp_json)
        and offer_reviewer_fn()
    ):
        mcp_json = _add_codebase_reviewer_block(mcp_json, ctx)
        reviewer_offer_accepted = True

    pending = pending_migrations(mcp_json, settings_json)
    repo_pending = pending_repo_migrations(target_repo)
    total = len(pending) + len(repo_pending)

    if not total:
        if reviewer_offer_accepted:
            # The offer changed .mcp.json with no migration to carry the write.
            _atomic_write_json(mcp_json_path, mcp_json)
            print("\nAdded the codebase-reviewer MCP server to .mcp.json.")
            print(f"WARNING: {REVIEWERS_FILE_REQUIRED_WARNING}")
            return [CODEBASE_REVIEWER_OFFER_ID]
        print("\nNo pending upgrades -- .mcp.json/.claude/settings.json already reflect every known migration.")
        return []

    print(f"\nFound {total} pending upgrade(s):")

    ask = prompt_fn or _console_prompt
    applied: "list[str]" = []
    skipped = 0
    noop = 0
    # The accepted offer changed mcp_json before any migration ran. The
    # analytics migration it triggers writes it again, but keep the flag
    # honest in case that migration ever stops detecting it.
    mcp_dirty = savings_offer_accepted or reviewer_offer_accepted
    settings_dirty = False
    applied_offer: "list[str]" = [CODEBASE_REVIEWER_OFFER_ID] if reviewer_offer_accepted else []
    for index, migration in enumerate(pending, start=1):
        if dry_run:
            print()
            print(_format_migration_block(migration, index, total))
            applied.append(migration.id)
            continue
        if auto_yes:
            print()
            print(_format_migration_block(migration, index, total))
            print("      Auto-applying (--auto-yes).")
            accept = True
        elif savings_offer_accepted and migration.id == "analytics-server-missing":
            # The user just said yes to exactly this; do not ask again.
            print()
            print(_format_migration_block(migration, index, total))
            print("      Applying (you chose to enable the savings tracker).")
            accept = True
        else:
            accept = ask(migration, index, total)
        if not accept:
            skipped += 1
            continue
        new_mcp, new_settings = migration.apply(mcp_json, settings_json, ctx)
        # Diff each document against its pre-apply value so we know what this
        # migration ACTUALLY touched. Migrations deep-copy before
        # mutating, so comparing by value is reliable.
        mcp_changed = new_mcp != mcp_json
        settings_changed = new_settings != settings_json
        if not (mcp_changed or settings_changed):
            # A guarded no-op apply (e.g. record-session-id-sessionstart when
            # its prerequisite migration was declined) changed nothing: don't
            # report it as applied -- it is still pending and will be detected
            # again next run, matching the module docstring's contract.
            noop += 1
            continue
        # An apply() can deliberately no-op when its safety guard isn't met
        # (e.g. record-session-id-sessionstart won't remove the PostToolUse
        # fallback while no SessionStart block exists). Only count it as
        # applied if detect() agrees the gap is actually closed now. Checked
        # before adopting new_mcp/new_settings so a half-applied migration
        # never leaks into a document another migration later writes.
        if migration.detect(new_mcp, new_settings):
            print(f"      Not applied: its precondition isn't met yet, so {migration.id} stays pending.")
            skipped += 1
            continue
        mcp_json, settings_json = new_mcp, new_settings
        mcp_dirty = mcp_dirty or mcp_changed
        settings_dirty = settings_dirty or settings_changed
        applied.append(migration.id)

    # Write only documents some applied migration actually changed:
    # an unconditional both-file write would materialize a settings.json a
    # --skip-hooks project opted out of, and re-indent an untouched .mcp.json.
    if not dry_run:
        if mcp_dirty:
            _atomic_write_json(mcp_json_path, mcp_json)
        if settings_dirty:
            _atomic_write_json(settings_path, settings_json)

    # Repo-file migrations come after the config ones, numbered on
    # from them. They act on disk, so the config files are already written.
    for index, repo_migration in enumerate(repo_pending, start=len(pending) + 1):
        if dry_run:
            print()
            print(_format_migration_block(repo_migration, index, total))
            applied.append(repo_migration.id)
            continue
        if auto_yes:
            print()
            print(_format_migration_block(repo_migration, index, total))
            print("      Auto-applying (--auto-yes).")
            accept = True
        else:
            accept = ask(repo_migration, index, total)
        if not accept:
            skipped += 1
            continue
        repo_migration.apply(target_repo, ctx)
        # A guarded apply can return without changing anything (e.g.
        # compact-server-settings-renamed when compact-server-renamed was
        # declined or another block already holds `compact`). Each repo
        # migration's detect() reads the disk state its apply clears, so if it
        # still detects, nothing was done: count it the way the config loop
        # counts a no-op, still pending, never as applied.
        if repo_migration.detect(target_repo):
            print(f"      Not applied: its precondition isn't met yet, so {repo_migration.id} stays pending.")
            noop += 1
            continue
        applied.append(repo_migration.id)

    if dry_run:
        print(f"\nDry run: no changes written. {total} pending upgrade(s) would be applied.")
        return applied

    if savings_offer_accepted:
        print(f"\nSavings tracker: {SAVINGS_TRACKER_SHELL_EXPORT_REMINDER}")
    if reviewer_offer_accepted:
        print(f"\nAdded the codebase-reviewer MCP server to .mcp.json.\nWARNING: {REVIEWERS_FILE_REQUIRED_WARNING}")
        applied = applied_offer + applied

    noop_note = f", {noop} had nothing to change (still pending)" if noop else ""
    print(f"\nDone. {len(applied)} change(s) applied, {skipped} skipped{noop_note}.")
    return applied
