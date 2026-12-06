"""The `harness-live-tests` branch as a git ref: its base, and whether a checkout has the refs a run needs.

The answer key (`live_scoring_lib.py`) says what is on each change; this says where the changes are. Used by the Pi driver
and the orchestrator's commands, which both have to stop at once, with the `git fetch` that fixes it, when a clone does not
carry the branch.

Standard library only; the one harness module it imports is `live_scoring_lib` (for the tag prefix).
"""

import subprocess
from pathlib import Path

from live_scoring_lib import PREFIX

BASE_REF = PREFIX + "base"
# What to run when a tag is missing: the README's own command, so a person can paste it.
FETCH_COMMAND = "git fetch origin harness-live-tests 'refs/tags/harness-live-tests/*:refs/tags/harness-live-tests/*'"


def missing_refs(repo: Path, tags: tuple, **run_arguments) -> list:
    """The refs among `base` and `tags` that `repo` does not have as commits. `run_arguments` go to `subprocess.run`: a
    caller says how its `git` is to be started."""
    missing = []
    for ref in (BASE_REF, *(tag.head for tag in tags)):
        found = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                               capture_output=True, text=True, check=False, **run_arguments)
        if found.returncode != 0:
            missing.append(ref)
    return missing


def missing_refs_message(repo: Path, missing: list) -> str:
    """What to tell a person whose checkout lacks `missing`: the README's own `git fetch`, ready to paste, and where to run it
    (named in the sentence instead of using `git -C`)."""
    return (f"{repo} does not have {', '.join(missing)}. A single-branch clone does not carry the live branch. "
            f"Run this in {repo}:\n  {FETCH_COMMAND}")
