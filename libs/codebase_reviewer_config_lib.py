"""
Configuration for the `codebase-reviewer` MCP server: the environment settings
and the reviewers file (`REVIEWERS_FILE`).

Standard-library only, so `mcpservers/codebase_reviewer_mcp_server.py`,
`libs/doctor_lib.py` and the tests can all load it without the model client or
the MCP SDK.

Two rules shape everything here:

  - `REVIEWERS_FILE` is required and has NO default. The server cannot know
    which models a user has, so it never assumes a path, a model or a prompt. A
    missing, unreadable or invalid file is a `ConfigError` that names the path
    and what is wrong, and no review runs.
  - Validation reports EVERY problem in the file at once, not the first one.
    Fixing a reviewers file one error per round trip is what this avoids, so
    the validators below collect into a list and only raise at the end.

The reviewers file is JSON (MCP `env` values must be strings, so the structured
part cannot live in the env block):

    {
      "rubric": [
        {"name": "misleading-content", "level": "low",
         "definition": "a misleading message, comment or doc; nothing breaks.",
         "definitionFile": "optional/path/to/a/longer/definition.md",
         "score": 2}
      ],
      "reviewers": [
        {"name": "quoting", "model": "<served model id>", "prompt": "...",
         "active": true, "type": ["reasoning", "verifier"], "loadOnDemand": false},
        {"name": "classifier", "model": "<served model id>",
         "promptFile": "optional/path/to/a/prompt.md",
         "active": true, "type": ["classifier"],
         "loadOnDemand": true, "contextLength": 32768},
        {"name": "lines", "model": "<served model id>", "prompt": "...",
         "replyFormat": "lines", "translator": "optional/path/to/a/script.py",
         "active": true, "type": ["reasoning"], "loadOnDemand": false}
      ]
    }

A reviewer's prompt is `prompt` (text), `promptFile` (a path to a markdown file),
or both: one of the two is required, and when both are set they are merged into
one prompt, the `prompt` text first, then the file's text (`load_prompt`).

`replyFormat` (reasoning reviewers) is how the server reads the model's reply: `lines`
(the default; plain `key: value` lines, which small models write reliably) or `json`.
A `promptFile`, when present, replaces the built-in reply instructions for that format
(`reasoning_reviewer_lib.build_system_prompt`), so the file has to describe the format
`replyFormat` selects. `translator` is an optional script that turns a model's own reply
format into the `replyFormat` format; the server's readers stay strict, and a translator
is how a model with some other format is used (`reply_translator_lib`).

`level` is one of the server's own fixed levels, lowest to highest (`LEVELS`).
`score` is a probability above 0 and at most 1, such as 0.7: the average probability
the classifiers' "does this finding fall under this definition?" answers need to reach
for a finding to match that entry (`libs/classifier_reviewer_lib.py` applies it; this
module validates it and reads an entry's definition with `load_definition`). The
classifiers are never shown it.
`contextLength` is used only when
`loadOnDemand` is true.

`tools` (optional, default none) is the list of tools the reviewer may call natively (`KNOWN_TOOLS`): the server sends them
with the request, runs each call, and sends the result back (`reviewer_native_tools_lib`). The reviewer's model has to report
`tool_use` in LM Studio (`tool_support_problems`). Without `tools`, the reviewer's prompt and requests are exactly what they
were, and it may use any model. `maxToolCalls` (optional, a whole number of 1 or more, default 5) is the most tool calls one
chunk or finding may make; after that the model is told to answer. `contextShare` (optional, above 0 and at most 1, default
0.25) is the share of the reviewer's room kept for the whole tool conversation: tool results, and what the model writes in it, its thinking included. Both are ignored without
`tools`.

`temperature` (optional, a number of 0 or more, default 0) is sent with every request the reviewer makes, whatever its
`type`. It has no maximum here: what a model accepts is between it and its server.

`topK` (a whole number of 1 or more), `topP` (above 0, at most 1), `repeatPenalty` (above 0) and `presencePenalty` (any
finite number) are optional too, sent in the same way when set and not sent when left out (`SAMPLING_SETTINGS`).

`thinking` (optional, true or false) and `reasoningEffort` (optional, one of `REASONING_EFFORTS`) say how much the model
thinks, and go with every request the same way, as `reasoning_effort`. `thinking: false` sends "none". `thinking: true`
sends nothing by itself: LM Studio refuses "on", and a model that thinks does so unless told not to. So `thinking: false`
with a `reasoningEffort` is an error. What a model does with the value is its own: `reasoning_support_warnings` says when
LM Studio lists no such option for it.

`maxOutputTokens` (optional, a whole number of 1 or more, no maximum) is the most one request may generate, a model's
thinking included. A request's output limit is the smaller of it and what the context has left (`reasoning_reviewer_lib.
output_limit_for`), so it can only lower the limit: it is how a looping model is stopped long before its context is full. It
is per request, so each round of a tool conversation has its own. A classifier's request asks for a few tokens whatever it says.
"""

import errno
import json
import math
import os
import stat
from dataclasses import dataclass
from runway_defaults import STAGE_UNDERSTAND, STAGE_REASONING, STAGE_VERIFIER, STAGE_CLASSIFIER
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence, Union

# The server's own fixed levels, lowest to highest. The user picks one per
# rubric entry; an entry with any other level is a configuration error.
LEVELS = ("low", "moderate", "high")

# The roles a reviewer can take, in the order their stages run: the understand
# reviewer first (it answers what the change did, once, for the stages after it),
# then every reasoning reviewer (they produce findings), then every verifier (each
# confirms or drops a finding), then every classifier (each matches a finding to a
# rubric entry). Each stage depends on the one before it, except that `understand`
# is optional: with none active the later stages run as they always did.
ROLES = (STAGE_UNDERSTAND, STAGE_REASONING, STAGE_VERIFIER, STAGE_CLASSIFIER)
# The one role that cannot be combined with another in a reviewer's `type`, and the tools such a reviewer needs to look anything up.
UNDERSTAND_ROLE = STAGE_UNDERSTAND
UNDERSTAND_TOOLS = ("read_file", "grep")

# How a reasoning reviewer's reply is read. `lines` is the default: plain
# `key: value` lines gave no format failures on the small models that mis-escape
# code inside JSON. `json` stays selectable, and the verifier always
# replies in JSON, whatever this says.
REPLY_FORMATS = ("lines", "json")
DEFAULT_REPLY_FORMAT = "lines"

# A rubric entry's `score` is a probability: above 0, at most 1.

DEFAULT_MAX_REVIEWERS = 3
DEFAULT_MAX_REVIEW_ROUNDS = 3
# The reviewer's own limit for one request to LM Studio, for a reviewer with no `timeoutSeconds`, and the harness's limit for
# one session. Its default is far above the other LM Studio users' 60 seconds: a review's request can run for minutes.
REQUEST_TIMEOUT_ENV_VAR = "CLAUDE_RUNWAY_CODEBASE_REVIEWER_REQ_TIMEOUT_SECS"
# LM Studio itself, when the reviewer reaches it through something else on this machine: it only says which machine ran the
# model, for the database. Requests still go to CLAUDE_RUNWAY_LMSTUDIO_URL.
MACHINE_URL_ENV_VAR = "CLAUDE_RUNWAY_CODEBASE_REVIEWER_MACHINE_URL"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600
# The longest `REVIEW_ID` accepted: it is written into every run record and log line of the review.
MAX_REVIEW_ID_CHARS = 200

# The tools a reviewer may be given with `tools`: the names `reviewer_tools_lib.TOOL_NAMES` runs. Spelled out
# here because that module imports the reasoning stage, which imports this one; a test keeps the two lists equal.
KNOWN_TOOLS = ("read_file", "grep", "list_changes", "compare", "find_mentions", "history")
# The share of a reviewer's room (its context minus its system prompt and reply reserve) kept for its tool conversation
# (tool results, and what the model writes in it, its thinking included), when `contextShare` is not set (the default).
DEFAULT_CONTEXT_SHARE = 0.25
# The most tool calls one chunk or finding may make when `maxToolCalls` is not set (the default).
DEFAULT_MAX_TOOL_CALLS = 5
# The values a reviewer's `reasoningEffort` may take: what LM Studio accepts as `reasoning_effort`, apart from "none",
# which a reviewer asks for with `thinking: false`.
REASONING_EFFORTS = ("minimal", "low", "medium", "high", "xhigh")
# The `reasoning_effort` that turns thinking off, and the name LM Studio's list of a model's options gives it.
NO_THINKING_EFFORT = "none"
NO_THINKING_OPTION = "off"
# What LM Studio's model list (`/api/v0/models`) puts in a model's `capabilities` when it was trained to call tools.
TOOL_USE_CAPABILITY = "tool_use"

_RUBRIC_KEYS = frozenset({"name", "level", "definition", "definitionFile", "score"})
_REVIEWER_KEYS = frozenset(
    {
        "name", "model", "prompt", "promptFile", "active", "type", "loadOnDemand", "contextLength",
        "replyFormat", "translator", "tools", "contextShare", "maxToolCalls", "temperature", "timeoutSeconds",
        "topK", "topP", "repeatPenalty", "presencePenalty", "thinking", "reasoningEffort", "maxOutputTokens",
    }
)
# The optional sampling settings of a request, besides the temperature: the key a file spells each with, and the name it has
# everywhere else (the `Reviewer` field and the request argument). A reviewer and the harness's calling model and judge take them.
SAMPLING_SETTINGS = (
    ("topK", "top_k"), ("topP", "top_p"), ("repeatPenalty", "repeat_penalty"), ("presencePenalty", "presence_penalty"),
)
_TOP_LEVEL_KEYS = frozenset({"rubric", "reviewers", "stuckCheck"})
_STUCK_CHECK_KEYS = frozenset(
    {
        "model", "promptFile", "messageFile", "intervalSeconds", "minChars", "threshold", "loadOnDemand", "contextLength",
        "temperature", "timeoutSeconds", "topK", "topP", "repeatPenalty", "presencePenalty", "thinking", "reasoningEffort",
        "maxOutputTokens",
    }
)
DEFAULT_CHECK_INTERVAL_SECONDS = 60
DEFAULT_CHECK_MIN_CHARS = 4000
# Where the shipped prompt's "clear recurring loop" begins.
DEFAULT_CHECK_THRESHOLD = 0.71


class ConfigError(Exception):
    """The reviewers file, or an environment setting, is unusable.

    `problems` holds every individual problem found (one line each). `str()` is
    one message that names the file and lists all of them, which is what the
    server and `doctor` show."""

    def __init__(self, message: str, problems: Optional[list] = None):
        super().__init__(message)
        self.problems = list(problems) if problems else [message]


@dataclass(frozen=True)
class RubricEntry:
    name: str
    level: str
    definition: str
    score: float
    # Resolved path of the optional free-text definition file; "" when absent.
    # Validated as readable at load time, read by `load_definition` when a classifier runs.
    definition_file: str = ""


@dataclass(frozen=True)
class Reviewer:
    name: str
    model: str
    # The inline `prompt` text; "" when the reviewer uses only `promptFile`.
    prompt: str
    active: bool
    roles: tuple
    load_on_demand: bool
    # Used only when the server loads the model itself (load_on_demand).
    context_length: Optional[int] = None
    # Resolved path of the optional `promptFile`; "" when absent. Validated as
    # readable and non-blank at load time, read again by `load_prompt` when a
    # review runs, so an edit to the file applies without a restart.
    prompt_file: str = ""
    # How the reasoning stage reads this reviewer's reply (REPLY_FORMATS). With a
    # `translator`, it is the format the translator's output is read in.
    reply_format: str = DEFAULT_REPLY_FORMAT
    # Resolved path of the optional `translator` script; "" when absent. Validated
    # as readable (and, unless it is a .py file, executable) at load time.
    translator: str = ""
    # The tools this reviewer may call natively (KNOWN_TOOLS names, in file order). Empty, the default, is no tools at all:
    # the reviewer's prompt and requests are exactly what they were before tools existed.
    tools: tuple = ()
    # The share of the reviewer's room kept for its tool conversation. Used only with `tools`.
    context_share: float = DEFAULT_CONTEXT_SHARE
    # The most tool calls one chunk or finding may make. Used only with `tools`.
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    # The temperature every request of this reviewer is sent with.
    temperature: float = 0
    # How long one request of this reviewer may take, in seconds. None leaves the client's own timeout (the server's
    # `ReviewerSettings.request_timeout`).
    timeout_seconds: Optional[float] = None
    # The other sampling settings (SAMPLING_SETTINGS). None is not sent, so LM Studio's own value for the model applies.
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    repeat_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    # How much the model thinks (`thinking`, `reasoningEffort`). None, the default, sends nothing.
    thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    # The most one request may generate (`maxOutputTokens`). None, the default, leaves the limit the context gives.
    max_output_tokens: Optional[int] = None

    def effort_sent(self) -> Optional[str]:
        """The `reasoning_effort` every request of this reviewer carries, or None when it carries none."""
        return effort_of(self.thinking, self.reasoning_effort)

    def thinking_settings(self) -> dict:
        """The thinking settings this reviewer sets, as a file spells them, for a description or a report."""
        return thinking_keys({"thinking": self.thinking, "reasoning_effort": self.reasoning_effort})

    def sampling(self) -> dict:
        """The sampling settings this reviewer sets, by request argument name, in SAMPLING_SETTINGS order."""
        return {name: getattr(self, name) for _key, name in SAMPLING_SETTINGS if getattr(self, name) is not None}

    def settings_text(self, check: Optional["StuckCheck"] = None) -> str:
        """The settings that change this reviewer's requests besides its model and prompt, as a file spells them ("" with
        none): recorded with each run so that a report does not pool the times of different settings. `check` is the stuck
        check watching the request, when one is: it streams the reply and runs beside it, so its times are its own."""
        sent = self.effort_sent()
        effort = {} if sent is None else {"thinking": False} if sent == NO_THINKING_EFFORT else {"reasoningEffort": sent}
        temperature = [f"temperature: {self.temperature:g}"] if self.temperature else []
        limit = [] if self.max_output_tokens is None else [f"maxOutputTokens: {self.max_output_tokens}"]
        watched = [] if check is None else [f"stuckCheck: {check.checker.model} every {check.interval_seconds:g}s"]
        parts = [*thinking_texts(effort), *temperature, *sampling_texts(sampling_keys(self.sampling())), *limit, *watched]
        return ", ".join(parts)

    def request_options(self) -> dict:
        """What a request of this reviewer adds to the call: its timeout, its sampling settings and its `reasoning_effort`,
        each only when set."""
        timed = {} if self.timeout_seconds is None else {"timeout": self.timeout_seconds}
        effort = self.effort_sent()
        return {**timed, **self.sampling(), **({} if effort is None else {"reasoning_effort": effort})}


@dataclass(frozen=True)
class StuckCheck:
    """The `stuckCheck` section: a second model that reads a reply while it is being written and has it stopped when it keeps
    going over the same ground (`reviewer_stuck_lib`)."""

    # The checking model and how its requests are sent, held as a reviewer of no stage so that it is loaded, sized and asked
    # the way a reviewer is. Its `prompt_file` is the system prompt.
    checker: Reviewer
    # Resolved path of the message sent with each check.
    message_file: str
    # How often a reply is looked at, and how much of it must have been written first.
    interval_seconds: float = DEFAULT_CHECK_INTERVAL_SECONDS
    min_chars: int = DEFAULT_CHECK_MIN_CHARS
    # A reply is stopped when two answers in a row are at or above this.
    threshold: float = DEFAULT_CHECK_THRESHOLD


@dataclass(frozen=True)
class ReviewersConfig:
    rubric: tuple = ()
    reviewers: tuple = ()
    # The file this was read from ("" when built from data directly).
    path: str = ""
    # None, the default, is no check: requests are not streamed and are sent as they always were.
    stuck_check: Optional[StuckCheck] = None

    def active_reviewers(self, role: Optional[str] = None) -> list:
        """Active reviewers, in file order, optionally only those with `role`."""
        return [r for r in self.reviewers if r.active and (role is None or role in r.roles)]


@dataclass(frozen=True)
class ReviewerSettings:
    """The environment settings (everything except the reviewers file's body)."""

    reviewers_file: str
    max_reviewers: int = DEFAULT_MAX_REVIEWERS
    max_review_rounds: int = DEFAULT_MAX_REVIEW_ROUNDS
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    # The ID that groups the runs of one review (a harness that runs each reviewer in its own session sets the same one for all of
    # them); "" when unset. Stored in the run record's `settings`.
    review_id: str = ""
    # The folder a review's structured results file is written to; "" (the default) writes none.
    results_dir: str = ""
    # How long one request may take for a reviewer with no `timeoutSeconds`, in seconds.
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS


# ---------------------------------------------------------------------------
# Environment settings
# ---------------------------------------------------------------------------


def _parse_request_timeout(env: Mapping[str, str], problems: list) -> float:
    """`REQUEST_TIMEOUT_ENV_VAR` in `env`: a number above 0, and `DEFAULT_REQUEST_TIMEOUT_SECONDS` when it is unset or blank.
    A whole number comes back as an int, so that it is written and printed as one. A problem is recorded for anything else."""
    raw = env.get(REQUEST_TIMEOUT_ENV_VAR, "")
    if not raw.strip():
        return DEFAULT_REQUEST_TIMEOUT_SECONDS
    try:
        value = float(raw.strip())
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        problems.append(f"{REQUEST_TIMEOUT_ENV_VAR} must be a number above 0 (got {raw!r})")
        return DEFAULT_REQUEST_TIMEOUT_SECONDS
    return int(value) if value.is_integer() else value


def read_request_timeout(env: Mapping[str, str]) -> float:
    """The reviewer's limit for one request, from `env`. The one reading of the variable, so that the server and the
    harness refuse the same values. Raises ConfigError."""
    problems: list = []
    value = _parse_request_timeout(env, problems)
    if problems:
        raise ConfigError("Invalid codebase-reviewer settings: " + "; ".join(problems), problems)
    return value


def _parse_positive_int(raw: str, name: str, problems: list) -> Optional[int]:
    text = raw.strip()
    try:
        value = int(text)
    except ValueError:
        problems.append(f"{name} must be a whole number of 1 or more (got {raw!r})")
        return None
    if value < 1:
        problems.append(f"{name} must be a whole number of 1 or more (got {raw!r})")
        return None
    return value


def read_settings(env: Mapping[str, str]) -> ReviewerSettings:
    """Reads the server's settings from `env` (normally `os.environ`).

    Does NOT require `REVIEWERS_FILE`: whether it is set is checked where the
    file is loaded (`load_reviewers_file`), so a caller that only wants the
    numeric settings, or `doctor` reporting a blank value, can still read the
    rest. `MAX_REVIEWERS` and `MAX_REVIEW_ROUNDS` default when unset or blank;
    a present value that is not a positive whole number is an error rather than
    a silent fallback, since "3" misspelt as "three" quietly running 3 would
    hide the mistake. Every bad setting is reported together.

    `REVIEW_ID` (the ID that groups the runs of one review) and `REVIEW_OUTPUT_DIR`
    (the folder a review's structured results file goes to) have no default: unset
    or blank, each is the empty string and the feature is off. A `REVIEW_ID` that is
    not printable text of at most `MAX_REVIEW_ID_CHARS` characters is an error. The
    folder is only read here, not checked: whether it can be used is checked where
    a review writes to it (`reviewer_files_lib.prepare_results_folder`), so a caller
    that only reads settings, such as `doctor`, never touches the file system."""
    problems: list = []
    max_reviewers = DEFAULT_MAX_REVIEWERS
    raw = env.get("MAX_REVIEWERS", "")
    if raw.strip():
        parsed = _parse_positive_int(raw, "MAX_REVIEWERS", problems)
        if parsed is not None:
            max_reviewers = parsed
    max_rounds = DEFAULT_MAX_REVIEW_ROUNDS
    raw = env.get("MAX_REVIEW_ROUNDS", "")
    if raw.strip():
        parsed = _parse_positive_int(raw, "MAX_REVIEW_ROUNDS", problems)
        if parsed is not None:
            max_rounds = parsed
    review_id = env.get("REVIEW_ID", "").strip()
    if len(review_id) > MAX_REVIEW_ID_CHARS or not review_id.isprintable():
        problems.append(f"REVIEW_ID must be printable text of at most {MAX_REVIEW_ID_CHARS} characters")
        review_id = ""
    request_timeout = _parse_request_timeout(env, problems)
    if problems:
        raise ConfigError("Invalid codebase-reviewer settings: " + "; ".join(problems), problems)
    return ReviewerSettings(
        reviewers_file=env.get("REVIEWERS_FILE", ""),
        max_reviewers=max_reviewers,
        max_review_rounds=max_rounds,
        qdrant_url=env.get("QDRANT_URL", ""),
        qdrant_api_key=env.get("QDRANT_API_KEY", ""),
        review_id=review_id,
        results_dir=env.get("REVIEW_OUTPUT_DIR", "").strip(),
        request_timeout=request_timeout,
    )


# ---------------------------------------------------------------------------
# The reviewers file
# ---------------------------------------------------------------------------


def _int_in_range(value: object, low: int, high: Optional[int] = None) -> Optional[int]:
    """`value` if it is a whole number in range, else None. A bool is not a
    number here: `true` is neither a score nor a context length."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < low or (high is not None and value > high):
        return None
    return value


def _probability(value: object) -> Optional[float]:
    """`value` as a float if it is a number above 0 and at most 1, else None. A bool is not a number here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not 0 < value <= 1:
        return None
    return float(value)


def _required_string(raw: dict, key: str, where: str, problems: list) -> Optional[str]:
    """`raw[key]` if it is a non-blank string, else records a problem and returns None."""
    value = raw.get(key)
    if isinstance(value, str) and value.strip():
        return value
    problems.append(f"{where}: '{key}' is required and must be a non-empty string")
    return None


def _required_bool(raw: dict, key: str, where: str, problems: list) -> Optional[bool]:
    value = raw.get(key)
    if isinstance(value, bool):
        return value
    problems.append(f"{where}: '{key}' is required and must be true or false (got {value!r})")
    return None


def _unknown_keys(entry: dict, allowed: frozenset, where: str, problems: list) -> None:
    for key in sorted(k for k in entry if k not in allowed):
        problems.append(f"{where}: unknown key {key!r} (allowed: {', '.join(sorted(allowed))})")


def _validate_rubric(rubric: object, base_dir: Path, problems: list) -> list:
    entries: list = []
    if not isinstance(rubric, list):
        problems.append(f"'rubric' must be a list (got {type(rubric).__name__})")
        return entries
    seen: dict = {}
    for index, raw in enumerate(rubric):
        where = f"rubric[{index}]"
        if not isinstance(raw, dict):
            problems.append(f"{where}: must be an object (got {type(raw).__name__})")
            continue
        _unknown_keys(raw, _RUBRIC_KEYS, where, problems)
        name = _required_string(raw, "name", where, problems)
        if name is not None:
            where = f"rubric[{index}] ({name!r})"
            if name in seen:
                problems.append(f"{where}: duplicate rubric name {name!r} (also rubric[{seen[name]}])")
                name = None
            else:
                seen[name] = index
        level = raw.get("level")
        if level not in LEVELS:
            problems.append(f"{where}: 'level' must be one of {', '.join(LEVELS)} (got {level!r})")
        definition = _required_string(raw, "definition", where, problems)
        score = _probability(raw.get("score"))
        if score is None:
            problems.append(
                f"{where}: 'score' must be a probability above 0 and at most 1, such as 0.7 (got {raw.get('score')!r})"
            )
        definition_file: Optional[str] = ""
        if "definitionFile" in raw:
            definition_file = _readable_definition_file(raw["definitionFile"], base_dir, where, problems)
        if (
            name is not None
            and level in LEVELS
            and definition is not None
            and score is not None
            and definition_file is not None
        ):
            entries.append(
                RubricEntry(
                    name=name, level=level, definition=definition, score=score, definition_file=definition_file
                )
            )
    return entries


def _readable_definition_file(raw_path: object, base_dir: Path, where: str, problems: list) -> Optional[str]:
    """The resolved path of a readable `definitionFile`, or None with a problem recorded."""
    return _readable_file(raw_path, base_dir, "definitionFile", where, problems)


def _readable_file(
    raw_path: object, base_dir: Path, key: str, where: str, problems: list, *, require_text: bool = False
) -> Optional[str]:
    """The resolved path of a readable file named by `key`, or None with a problem recorded.

    `require_text` also rejects a file with nothing but whitespace in it (a
    `promptFile` like that would give a reviewer an empty prompt)."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        problems.append(f"{where}: '{key}' must be a non-empty path string (got {raw_path!r})")
        return None
    resolved = _resolve_path(raw_path, base_dir)
    try:
        # Opened, not just stat'ed: "exists" is not "readable".
        with open(resolved, "r", encoding="utf-8") as f:
            text = f.read() if require_text else f.read(1)
    except (OSError, UnicodeDecodeError) as exc:
        problems.append(f"{where}: '{key}' {str(resolved)!r} cannot be read ({_describe(exc)})")
        return None
    if require_text and not text.strip():
        problems.append(f"{where}: '{key}' {str(resolved)!r} is empty")
        return None
    return str(resolved)


def _validate_roles(raw: dict, where: str, problems: list) -> Optional[tuple]:
    roles_raw = raw.get("type")
    if not isinstance(roles_raw, list) or not roles_raw:
        problems.append(
            f"{where}: 'type' is required and must be a non-empty list of {', '.join(ROLES)} (got {roles_raw!r})"
        )
        return None
    bad = [r for r in roles_raw if r not in ROLES]
    if bad:
        problems.append(f"{where}: 'type' has unknown role(s) {bad!r}; allowed: {', '.join(ROLES)}")
        return None
    if len(set(roles_raw)) != len(roles_raw):
        problems.append(f"{where}: 'type' lists a role more than once ({roles_raw!r})")
        return None
    # Stage order, not the order the user happened to write.
    return tuple(r for r in ROLES if r in roles_raw)


def _validate_prompt_sources(raw: dict, base_dir: Path, where: str, problems: list) -> Optional[tuple]:
    """`(prompt, prompt_file)` for one reviewer, or None with problems recorded.

    One of `prompt` / `promptFile` is required; either may be given, and both
    together are merged by `load_prompt`. A key that is present must be valid
    even when the other one is fine."""
    if "prompt" not in raw and "promptFile" not in raw:
        problems.append(f"{where}: one of 'prompt' or 'promptFile' is required")
        return None
    ok = True
    prompt = ""
    if "prompt" in raw:
        value = raw["prompt"]
        if isinstance(value, str) and value.strip():
            prompt = value
        else:
            problems.append(f"{where}: 'prompt' is required and must be a non-empty string when given (got {value!r})")
            ok = False
    prompt_file: Optional[str] = ""
    if "promptFile" in raw:
        prompt_file = _readable_file(raw["promptFile"], base_dir, "promptFile", where, problems, require_text=True)
        if prompt_file is None:
            ok = False
    return (prompt, prompt_file or "") if ok else None


def _validate_reply_format(raw: dict, where: str, problems: list) -> Optional[str]:
    """The reviewer's `replyFormat` (the default when absent), or None with a problem recorded."""
    if "replyFormat" not in raw:
        return DEFAULT_REPLY_FORMAT
    value = raw["replyFormat"]
    if isinstance(value, str) and value in REPLY_FORMATS:
        return value
    problems.append(f"{where}: 'replyFormat' must be one of {', '.join(REPLY_FORMATS)} (got {value!r})")
    return None


def _validate_tools(raw: dict, where: str, problems: list) -> Optional[tuple]:
    """The reviewer's `tools` as a tuple of unique known names, `()` when the key is absent, None (with problems) when bad."""
    if "tools" not in raw:
        return ()
    value = raw["tools"]
    if not isinstance(value, list):
        problems.append(f"{where}: 'tools' must be a list of tool names (got {value!r})")
        return None
    ok = True
    names: list = []
    for item in value:
        if not isinstance(item, str) or item not in KNOWN_TOOLS:
            problems.append(f"{where}: 'tools' has {item!r}, which is not a tool (the tools are: {', '.join(KNOWN_TOOLS)})")
            ok = False
        elif item in names:
            problems.append(f"{where}: 'tools' lists {item!r} twice")
            ok = False
        else:
            names.append(item)
    return tuple(names) if ok else None


def _validate_context_share(raw: dict, where: str, problems: list) -> Optional[float]:
    if "contextShare" not in raw:
        return DEFAULT_CONTEXT_SHARE
    share = _probability(raw["contextShare"])
    if share is None:
        problems.append(f"{where}: 'contextShare' must be a number above 0 and at most 1 (got {raw['contextShare']!r})")
    return share


def _validate_max_tool_calls(raw: dict, where: str, problems: list) -> Optional[int]:
    if "maxToolCalls" not in raw:
        return DEFAULT_MAX_TOOL_CALLS
    count = _int_in_range(raw["maxToolCalls"], 1)
    if count is None:
        problems.append(f"{where}: 'maxToolCalls' must be a whole number of 1 or more (got {raw['maxToolCalls']!r})")
    return count


def validate_temperature(raw: dict, where: str, problems: list) -> Optional[float]:
    """`raw`'s `temperature` (0 when the key is absent), or None with a problem recorded. A reviewer entry is held to it,
    and so are the harness's caller and judge settings.

    `json` reads `NaN`, `Infinity` and whole numbers too big for a float, none of which can be sent to a server."""
    if "temperature" not in raw:
        return 0
    value = raw["temperature"]
    number = _finite_number(value)
    if number is not None and number >= 0:
        return number
    problems.append(f"{where}: 'temperature' must be a number of 0 or more (got {value!r})")
    return None


def _finite_number(value: object) -> Optional[float]:
    """`value` as a float if it is a number a server can be sent, else None: not a bool, `NaN`, infinity or a whole number too
    big for a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def validate_sampling(raw: dict, where: str, problems: list) -> Optional[dict]:
    """`raw`'s sampling settings by request argument name (only the ones it sets), or None with every problem recorded. A
    reviewer entry is held to it, and so are the harness's caller and judge settings."""
    checks = {
        "topK": (lambda value: _int_in_range(value, 1), "a whole number of 1 or more"),
        "topP": (_probability, "a number above 0 and at most 1"),
        "repeatPenalty": (lambda value: number if (number := _finite_number(value)) is not None and number > 0 else None,
                          "a number above 0"),
        "presencePenalty": (_finite_number, "a finite number"),
    }
    found: dict = {}
    ok = True
    for key, name in SAMPLING_SETTINGS:
        if key not in raw:
            continue
        check, rule = checks[key]
        value = check(raw[key])
        if value is None:
            problems.append(f"{where}: {key!r} must be {rule} (got {raw[key]!r})")
            ok = False
        else:
            found[name] = value
    return found if ok else None


def effort_of(thinking: Optional[bool], reasoning_effort: Optional[str]) -> Optional[str]:
    """The `reasoning_effort` a request carries for these settings, or None when it carries none."""
    return NO_THINKING_EFFORT if thinking is False else reasoning_effort


def thinking_keys(values: Mapping) -> dict:
    """Thinking settings by field name, as a file spells them (`{"thinking": False}`), only the ones set."""
    names = (("thinking", "thinking"), ("reasoningEffort", "reasoning_effort"))
    return {key: values[name] for key, name in names if values.get(name) is not None}


def validate_thinking(raw: dict, where: str, problems: list) -> Optional[dict]:
    """`raw`'s `thinking` and `reasoningEffort` by field name (only the ones it sets), or None with every problem recorded. A
    reviewer entry is held to it, and so are the harness's caller and judge settings."""
    found: dict = {}
    ok = True
    if "thinking" in raw:
        if isinstance(raw["thinking"], bool):
            found["thinking"] = raw["thinking"]
        else:
            problems.append(f"{where}: 'thinking' must be true or false (got {raw['thinking']!r})")
            ok = False
    if "reasoningEffort" in raw:
        value = raw["reasoningEffort"]
        allowed = ", ".join(repr(effort) for effort in REASONING_EFFORTS)
        if value == NO_THINKING_EFFORT:
            problems.append(f"{where}: 'reasoningEffort' must be one of {allowed}; to turn thinking off use 'thinking': false")
            ok = False
        elif value not in REASONING_EFFORTS:
            problems.append(f"{where}: 'reasoningEffort' must be one of {allowed} (got {value!r})")
            ok = False
        else:
            found["reasoning_effort"] = value
    if found.get("thinking") is False and "reasoningEffort" in raw:
        problems.append(f"{where}: 'thinking' is false, so 'reasoningEffort' cannot be set too: they are one request field")
        ok = False
    return found if ok else None


def sampling_keys(values: Mapping) -> dict:
    """Sampling settings by request argument name, as a file spells them (`{"topK": 20}`), for a report."""
    return {key: values[name] for key, name in SAMPLING_SETTINGS if name in values}


def sampling_texts(settings: Mapping) -> list:
    """`["topK: 20", "topP: 0.95"]` for settings spelled as a file spells them (`sampling_keys`)."""
    return [f"{key}: {value:g}" if isinstance(value, float) else f"{key}: {value}" for key, value in settings.items()]


def thinking_texts(settings: Mapping) -> list:
    """`["thinking: false", "reasoningEffort: low"]` for settings spelled as a file spells them (`thinking_settings`)."""
    return [f"{key}: {str(value).lower() if isinstance(value, bool) else value}" for key, value in settings.items()]


def _validate_timeout(raw: dict, where: str, problems: list) -> "tuple[bool, Optional[float]]":
    """`(whether it can be used, the reviewer's `timeoutSeconds`)`: a number above 0, or None when the key is absent. A problem is
    recorded for anything else."""
    if "timeoutSeconds" not in raw:
        return True, None
    value = raw["timeoutSeconds"]
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        try:
            number = float(value)
        except OverflowError:
            number = math.inf
        if math.isfinite(number) and number > 0:
            return True, number
    problems.append(f"{where}: 'timeoutSeconds' must be a number above 0 (got {value!r})")
    return False, None


def _validate_translator(raw: dict, base_dir: Path, where: str, problems: list) -> Optional[str]:
    """The resolved path of the reviewer's `translator` ("" when absent), or None with a problem recorded.

    It is a script the server will run, so it must exist as a regular file and be readable; a `.py` file runs
    under the server's own Python, so anything else must also be executable (a check that means little on
    Windows, where it only confirms the file can be read)."""
    if "translator" not in raw:
        return ""
    value = raw["translator"]
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{where}: 'translator' must be a non-empty path string (got {value!r})")
        return None
    resolved = _resolve_path(value, base_dir)
    try:
        found = stat_if_present(resolved)
    except OSError as exc:
        problems.append(f"{where}: 'translator' {str(resolved)!r} cannot be read ({_describe(exc)})")
        return None
    if found is None or not stat.S_ISREG(found.st_mode):
        problems.append(f"{where}: 'translator' {str(resolved)!r} is not a file")
        return None
    needs_exec = resolved.suffix.lower() != ".py" and os.name != "nt"
    if not os.access(resolved, os.R_OK) or (needs_exec and not os.access(resolved, os.X_OK)):
        why = "is not executable (only a .py file runs without it)" if needs_exec and os.access(resolved, os.R_OK) else "cannot be read"
        problems.append(f"{where}: 'translator' {str(resolved)!r} {why}")
        return None
    return str(resolved)


def _validate_reviewers(reviewers: object, base_dir: Path, problems: list) -> list:
    entries: list = []
    if not isinstance(reviewers, list):
        problems.append(f"'reviewers' must be a list (got {type(reviewers).__name__})")
        return entries
    seen: dict = {}
    for index, raw in enumerate(reviewers):
        where = f"reviewers[{index}]"
        if not isinstance(raw, dict):
            problems.append(f"{where}: must be an object (got {type(raw).__name__})")
            continue
        _unknown_keys(raw, _REVIEWER_KEYS, where, problems)
        name = _required_string(raw, "name", where, problems)
        if name is not None:
            where = f"reviewers[{index}] ({name!r})"
            if name in seen:
                problems.append(f"{where}: duplicate reviewer name {name!r} (also reviewers[{seen[name]}])")
                name = None
            else:
                seen[name] = index
        model = _required_string(raw, "model", where, problems)
        prompt_sources = _validate_prompt_sources(raw, base_dir, where, problems)
        reply_format = _validate_reply_format(raw, where, problems)
        translator = _validate_translator(raw, base_dir, where, problems)
        active = _required_bool(raw, "active", where, problems)
        roles = _validate_roles(raw, where, problems)
        load_on_demand = _required_bool(raw, "loadOnDemand", where, problems)
        tools = _validate_tools(raw, where, problems)
        context_share = _validate_context_share(raw, where, problems)
        max_tool_calls = _validate_max_tool_calls(raw, where, problems)
        temperature = validate_temperature(raw, where, problems)
        timeout_ok, timeout_seconds = _validate_timeout(raw, where, problems)
        sampling = validate_sampling(raw, where, problems)
        thinking = validate_thinking(raw, where, problems)
        context_length: Optional[int] = None
        context_ok = True
        if "contextLength" in raw:
            context_length = _int_in_range(raw["contextLength"], 1)
            if context_length is None:
                problems.append(
                    f"{where}: 'contextLength' must be a whole number of 1 or more (got {raw['contextLength']!r})"
                )
                context_ok = False
        max_output_tokens: Optional[int] = None
        output_ok = True
        if "maxOutputTokens" in raw:
            max_output_tokens = _int_in_range(raw["maxOutputTokens"], 1)
            if max_output_tokens is None:
                problems.append(
                    f"{where}: 'maxOutputTokens' must be a whole number of 1 or more (got {raw['maxOutputTokens']!r})"
                )
                output_ok = False
        if (
            name is not None
            and model is not None
            and prompt_sources is not None
            and reply_format is not None
            and translator is not None
            and active is not None
            and roles is not None
            and load_on_demand is not None
            and tools is not None
            and context_share is not None
            and max_tool_calls is not None
            and temperature is not None
            and timeout_ok
            and sampling is not None
            and thinking is not None
            and context_ok
            and output_ok
        ):
            entries.append(
                Reviewer(
                    name=name,
                    model=model.strip(),
                    prompt=prompt_sources[0],
                    prompt_file=prompt_sources[1],
                    active=active,
                    roles=roles,
                    load_on_demand=load_on_demand,
                    context_length=context_length,
                    reply_format=reply_format,
                    translator=translator,
                    tools=tools,
                    context_share=context_share,
                    max_tool_calls=max_tool_calls,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                    max_output_tokens=max_output_tokens,
                    **sampling,
                    **thinking,
                )
            )
    return entries


def _validate_stuck_check(raw: object, base_dir: Path, problems: list) -> Optional[StuckCheck]:
    where = "stuckCheck"
    if not isinstance(raw, dict):
        problems.append(f"{where}: must be an object (got {type(raw).__name__})")
        return None
    found = len(problems)
    _unknown_keys(raw, _STUCK_CHECK_KEYS, where, problems)
    model = _required_string(raw, "model", where, problems)
    files = {}
    for key in ("promptFile", "messageFile"):
        if key not in raw:
            problems.append(f"{where}: {key!r} is required")
        else:
            files[key] = _readable_file(raw[key], base_dir, key, where, problems, require_text=True)
    load_on_demand = _required_bool(raw, "loadOnDemand", where, problems)
    whole: dict = {}
    for key, default in (("contextLength", None), ("maxOutputTokens", None), ("minChars", DEFAULT_CHECK_MIN_CHARS)):
        whole[key] = default
        if key in raw:
            whole[key] = _int_in_range(raw[key], 1)
            if whole[key] is None:
                problems.append(f"{where}: {key!r} must be a whole number of 1 or more (got {raw[key]!r})")
    interval: Optional[float] = DEFAULT_CHECK_INTERVAL_SECONDS
    if "intervalSeconds" in raw:
        interval = _finite_number(raw["intervalSeconds"])
        if interval is None or interval <= 0:
            problems.append(f"{where}: 'intervalSeconds' must be a number above 0 (got {raw['intervalSeconds']!r})")
    threshold: Optional[float] = DEFAULT_CHECK_THRESHOLD
    if "threshold" in raw:
        threshold = _probability(raw["threshold"])
        if threshold is None:
            problems.append(f"{where}: 'threshold' must be a number above 0 and at most 1 (got {raw['threshold']!r})")
    temperature = validate_temperature(raw, where, problems)
    _ok, timeout_seconds = _validate_timeout(raw, where, problems)
    sampling = validate_sampling(raw, where, problems)
    thinking = validate_thinking(raw, where, problems)
    if len(problems) != found:
        return None
    # Each of these is None only with a problem recorded above.
    assert model is not None and load_on_demand is not None and temperature is not None
    assert sampling is not None and thinking is not None and interval is not None and threshold is not None
    checker = Reviewer(
        name="stuck check",
        model=model.strip(),
        prompt="",
        prompt_file=files["promptFile"],
        active=True,
        roles=(),
        load_on_demand=load_on_demand,
        context_length=whole["contextLength"],
        temperature=temperature,
        timeout_seconds=timeout_seconds,
        max_output_tokens=whole["maxOutputTokens"],
        **sampling,
        **thinking,
    )
    return StuckCheck(checker, files["messageFile"], interval, whole["minChars"], threshold)


def _check_understand(entries: list, problems: list) -> None:
    """What the `understand` stage needs of its reviewers, found before any model is asked. The stage works by looking things up, so
    each reviewer has to have the tools to read and search; at most two are active, one to cover the other and give a second
    opinion, since the merge of their answers is defined for that; and a reviewer that is also another type would be asked for
    answers its prompt was not written for."""
    for reviewer in entries:
        if UNDERSTAND_ROLE in reviewer.roles and len(reviewer.roles) > 1:
            problems.append(
                f"reviewer {reviewer.name!r}: 'understand' cannot be combined with another type (got {list(reviewer.roles)!r}); "
                "give the understand reviewer an entry of its own"
            )
        if reviewer.active and UNDERSTAND_ROLE in reviewer.roles:
            missing = [tool for tool in UNDERSTAND_TOOLS if tool not in reviewer.tools]
            if missing:
                problems.append(
                    f"reviewer {reviewer.name!r}: an active understand reviewer needs 'tools' with {', '.join(repr(t) for t in UNDERSTAND_TOOLS)} "
                    f"(missing: {', '.join(repr(t) for t in missing)}): the stage answers by reading and searching the repository"
                )
    active = [r for r in entries if r.active and UNDERSTAND_ROLE in r.roles]
    if len(active) > 2:
        names = ", ".join(repr(r.name) for r in active)
        problems.append(f"reviewers {names}: {len(active)} understand reviewers are active; at most two may be")


def _check_cross_references(entries: list, rubric: list, problems: list) -> None:
    """Problems that need more than one entry to see."""
    # Reviewers sharing a model are scheduled as one group and the model is
    # loaded once, so they have to agree on HOW it is loaded. Two reviewers
    # asking for the same model with different loadOnDemand/contextLength has no
    # single right answer, so it is a configuration error, not a tie-break.
    by_model: dict = {}
    for reviewer in entries:
        by_model.setdefault(reviewer.model, []).append(reviewer)
    for model, group in by_model.items():
        loads = {r.load_on_demand for r in group}
        # contextLength only matters when the server loads the model itself.
        contexts = {r.context_length for r in group if r.load_on_demand}
        if len(loads) > 1:
            names = ", ".join(repr(r.name) for r in group)
            problems.append(
                f"reviewers {names} share model {model!r} but disagree on 'loadOnDemand'; "
                "reviewers sharing a model must agree"
            )
        elif len(contexts) > 1:
            names = ", ".join(repr(r.name) for r in group)
            problems.append(
                f"reviewers {names} share model {model!r} but disagree on 'contextLength'; "
                "reviewers sharing a model must agree"
            )
    _check_understand(entries, problems)
    if not rubric:
        for reviewer in entries:
            if reviewer.active and STAGE_CLASSIFIER in reviewer.roles:
                problems.append(
                    f"reviewer {reviewer.name!r} is an active classifier but 'rubric' has no entries to classify against"
                )


def _describe(exc: BaseException) -> str:
    return getattr(exc, "strerror", None) or str(exc) or type(exc).__name__


# What `stat` raises for a path that no file can be at: not there, a file in the middle of it, a symlink loop, and macOS's EBADF;
# then Windows' "drive not ready", "invalid name" and "cannot resolve". Python 3.12's `Path.is_file` answers False for these.
_NOT_THERE_ERRNOS = (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP)
_NOT_THERE_WINERRORS = (21, 123, 1921)


def stat_if_present(path: Path) -> Optional[os.stat_result]:
    """`path.stat()`, or None when no file can be at `path`. Any other `OSError` (a folder that may not be entered, a name too long
    to exist) is raised, so the caller can say why the file cannot be read.

    `Path.exists` and `Path.is_file` cannot be used for that: from Python 3.14 they answer False for every `OSError`."""
    try:
        return path.stat()
    except ValueError:  # a null byte in the name
        return None
    except OSError as exc:
        if exc.errno in _NOT_THERE_ERRNOS or getattr(exc, "winerror", None) in _NOT_THERE_WINERRORS:
            return None
        raise


def _resolve_path(raw: str, base_dir: Path) -> Path:
    expanded = Path(os.path.expanduser(raw.strip()))
    return expanded if expanded.is_absolute() else base_dir / expanded


def validate_reviewers(data: object, *, base_dir: Union[str, Path, None] = None, path: str = "") -> ReviewersConfig:
    """Validates parsed reviewers-file content and returns the config.

    Raises `ConfigError` listing EVERY problem found, not the first. `base_dir`
    is what a relative `definitionFile` or `promptFile` resolves against (the reviewers file's
    own directory when called through `load_reviewers_file`; the current
    directory when omitted). `path` is only used in the error message."""
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    problems: list = []
    rubric: list = []
    reviewers: list = []
    stuck_check: Optional[StuckCheck] = None
    if not isinstance(data, dict):
        problems.append(f"the top level must be a JSON object with 'rubric' and 'reviewers' (got {type(data).__name__})")
    else:
        for key in sorted(k for k in data if k not in _TOP_LEVEL_KEYS):
            problems.append(f"unknown top-level key {key!r} (allowed: rubric, reviewers, stuckCheck)")
        for required in ("rubric", "reviewers"):
            if required not in data:
                problems.append(f"missing required key {required!r}")
        if "rubric" in data:
            rubric = _validate_rubric(data["rubric"], base, problems)
        if "reviewers" in data:
            reviewers = _validate_reviewers(data["reviewers"], base, problems)
        if "stuckCheck" in data:
            stuck_check = _validate_stuck_check(data["stuckCheck"], base, problems)
        # The checking model is loaded beside the reviewers', so one it shares with them is held to the same agreement.
        checkers = [] if stuck_check is None else [stuck_check.checker]
        _check_cross_references(reviewers + checkers, rubric, problems)
    if problems:
        raise ConfigError(_format_problems(path, "is invalid", problems), problems)
    return ReviewersConfig(rubric=tuple(rubric), reviewers=tuple(reviewers), path=path, stuck_check=stuck_check)


def _format_problems(path: str, what: str, problems: list) -> str:
    head = f"Reviewers file {path!r} {what}" if path else f"Reviewers configuration {what}"
    count = len(problems)
    lines = [f"{head} ({count} problem{'s' if count != 1 else ''}):"]
    lines.extend(f"  - {p}" for p in problems)
    return "\n".join(lines)


def load_reviewers_file(path: Optional[str], *, base_dir: Union[str, Path, None] = None) -> ReviewersConfig:
    """Reads and validates the reviewers file at `path` (the `REVIEWERS_FILE` value).

    `path` is required: None or blank is a `ConfigError` saying so, because the
    server has no default and never guesses one. A leading `~` is expanded; a
    relative path resolves against `base_dir` (the server's working directory
    when omitted; `doctor` passes the project directory). Missing, not a
    regular file, unreadable, not UTF-8 text, and not valid JSON are each a
    `ConfigError` that names the path and says which; content problems are all
    reported together by `validate_reviewers`."""
    if path is None or not path.strip():
        message = (
            "REVIEWERS_FILE is not set. The codebase-reviewer server requires it and has no default: "
            "set it to the path of your reviewers JSON file in the server's env block."
        )
        raise ConfigError(message)
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    resolved = _resolve_path(path, base)
    shown = str(resolved)
    try:
        found = stat_if_present(resolved)
        if found is None:
            raise ConfigError(_format_problems(shown, "does not exist", ["no file at that path"]), ["no file at that path"])
        if not stat.S_ISREG(found.st_mode):
            raise ConfigError(_format_problems(shown, "is not a file", ["that path is not a regular file"]), ["that path is not a regular file"])
        text = resolved.read_text(encoding="utf-8")
    except ConfigError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        problem = f"cannot be read ({_describe(exc)})"
        raise ConfigError(_format_problems(shown, "cannot be read", [problem]), [problem]) from exc
    try:
        data = json.loads(text)
    except ValueError as exc:
        problem = f"not valid JSON ({exc})"
        raise ConfigError(_format_problems(shown, "is not valid JSON", [problem]), [problem]) from exc
    return validate_reviewers(data, base_dir=resolved.parent, path=shown)


# ---------------------------------------------------------------------------
# A short, human-readable view (used by the server tool and doctor)
# ---------------------------------------------------------------------------


def _prompt_source(reviewer: Reviewer) -> str:
    if reviewer.prompt and reviewer.prompt_file:
        return f"inline text + {reviewer.prompt_file}"
    return reviewer.prompt_file or "inline text"


def load_prompt(reviewer: Reviewer) -> str:
    """The reviewer's full prompt: `prompt` text and/or `promptFile` content.

    When both are set they are merged into one prompt, the inline text first
    and the file's text after a blank line. The file is read here, at run
    time, not cached from load time, so editing it takes effect on the next
    review. A file that has become unreadable or blank since the reviewers file
    was validated is a `ConfigError` naming the reviewer and the path."""
    parts = []
    if reviewer.prompt.strip():
        parts.append(reviewer.prompt.strip())
    if reviewer.prompt_file:
        try:
            text = Path(reviewer.prompt_file).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigError(
                f"reviewer {reviewer.name!r}: 'promptFile' {reviewer.prompt_file!r} cannot be read ({_describe(exc)})"
            ) from exc
        if text.strip():
            parts.append(text.strip())
    if not parts:
        raise ConfigError(f"reviewer {reviewer.name!r} has no prompt text (is its 'promptFile' empty?)")
    return "\n\n".join(parts)


def load_definition(entry: RubricEntry) -> str:
    """A rubric entry's full definition: its `definition` text, then the `definitionFile` content after a blank line.

    The file is read here, at run time, like `load_prompt`'s, so an edit applies to the next review. A file that has
    become unreadable since the reviewers file was validated is a `ConfigError` naming the entry and the path. A blank
    file adds nothing (the inline `definition` is required, so there is always some text)."""
    parts = [entry.definition.strip()]
    if entry.definition_file:
        try:
            text = Path(entry.definition_file).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigError(
                f"rubric entry {entry.name!r}: 'definitionFile' {entry.definition_file!r} cannot be read ({_describe(exc)})"
            ) from exc
        if text.strip():
            parts.append(text.strip())
    return "\n\n".join(part for part in parts if part)


def advisories(config: ReviewersConfig) -> list:
    """Plain-language notes on how the active REASONING reviewers divide the work. Never an error:
    a setup that triggers one is valid, and what to do about it is the user's call.

    How well a small model reviews depends mostly on how much it is asked to cover at once, and that
    is set by the reviewers' prompts, which the user owns. So nothing here changes what runs; it only
    says what the current setup implies:
    - a single reasoning reviewer has to cover every kind of defect by itself;
    - two reviewers on the same model with the same prompt, penalties and thinking, both at temperature 0 (and so giving the
      same answers), only repeat each other (`topK` and `topP` change nothing at temperature 0; the penalties can, depending on the engine and model);
    - a reviewer with a `promptFile` is not given the built-in reply instructions (the file replaces them), so
      its replies are only readable when the file describes the format `replyFormat` selects."""
    reasoning = config.active_reviewers(STAGE_REASONING)
    notes: list = []
    if len(reasoning) == 1:
        notes.append(
            f"Only one reasoning reviewer is active ({reasoning[0].name!r}), so it must cover every kind of defect "
            "on its own: give it a broad prompt, because a narrow one leaves the rest of the code unchecked. "
            "Small models usually do better on one narrow question at a time: to split the work, add reviewers "
            "on the same model with narrower prompts (reviewers that share a model load it once)."
        )
    for reviewer in reasoning:
        if reviewer.prompt_file:
            notes.append(
                f"Reviewer {reviewer.name!r} has a 'promptFile', which replaces the built-in reply instructions, so "
                f"its replies are read as {reviewer.reply_format!r}: the file has to tell the model to reply in that "
                "format (or name a 'translator' that converts the model's own format into it)."
            )
    by_key: dict = {}
    for reviewer in reasoning:
        if reviewer.temperature:
            continue  # above 0 it samples, so it does not have to repeat another reviewer
        try:
            text = " ".join(load_prompt(reviewer).split())
        except (OSError, ConfigError):
            # A promptFile that vanished or became unreadable after validation is reported where it is
            # used (load_prompt wraps the failure in ConfigError); a note about prompts must not raise.
            continue
        setup = (reviewer.model, text, reviewer.repeat_penalty, reviewer.presence_penalty, reviewer.effort_sent())
        by_key.setdefault(setup, []).append(reviewer.name)
    for (model, *_setup), names in by_key.items():
        if len(names) > 1:
            notes.append(
                f"Reviewers {', '.join(repr(n) for n in names)} use the same model ({model!r}) and the same prompt, so they "
                "will raise the same findings: give each its own lens, or drop all but one."
            )
    for reviewer in config.active_reviewers(STAGE_VERIFIER):
        if reviewer.prompt_file and tuple(reviewer.roles) == (STAGE_VERIFIER,):
            notes.append(
                f"Reviewer {reviewer.name!r} is a verifier with a 'promptFile', which replaces the built-in verifier instructions, so "
                "its file has to tell the model how to verify and to reply with the JSON verdict (verdict, failing_input, "
                "wrong_result, reasoning)"
                + "."
            )
    for reviewer in config.active_reviewers():
        if reviewer.tools and reviewer.context_length is None:
            notes.append(
                f"Reviewer {reviewer.name!r} has 'tools' but no 'contextLength', so its room is the assumed "
                "8,192 tokens, and tool results may use only a share of that: set 'contextLength' to the length "
                "its model is loaded with, or results will be cut short."
            )
    return notes


def tool_support_problems(
    config: "ReviewersConfig", model_details: Callable[[str], Optional[dict]], roles: Optional[Sequence[str]] = None,
) -> "tuple[list, list]":
    """`(errors, warnings)` for the active reviewers that have `tools`. `model_details(model)` is what LM Studio lists for a
    model (its `/api/v0/models` entry, as `ModelLoader.model_details` returns it), or None when it cannot be asked or the model
    is not listed. With `roles`, only reviewers that have one of those roles are looked at (a review run passes the roles of the
    steps it will run, so a reviewer it will never call cannot refuse it); without, every active reviewer is, as `doctor` does.

    A listed model that does not report `tool_use` cannot call tools natively: an error naming the reviewer and the model. A
    model that is not listed cannot be checked: a warning, since LM Studio may simply not have it loaded or downloaded yet.
    A reviewer without `tools` is never looked at, so it may use any model."""
    errors: list = []
    warnings: list = []
    checked: dict = {}
    for reviewer in config.active_reviewers():
        if not reviewer.tools:
            continue
        if roles is not None and not any(role in reviewer.roles for role in roles):
            continue
        if reviewer.model not in checked:
            checked[reviewer.model] = model_details(reviewer.model)
        entry = checked[reviewer.model]
        if not isinstance(entry, dict):
            warnings.append(
                f"Reviewer {reviewer.name!r} has 'tools', but its model {reviewer.model!r} could not be read from LM Studio's model "
                f"list (LM Studio is not running, or does not list that model), so whether it reports '{TOOL_USE_CAPABILITY}' "
                "could not be checked."
            )
            continue
        capabilities = entry.get("capabilities")
        if not isinstance(capabilities, list) or TOOL_USE_CAPABILITY not in capabilities:
            errors.append(
                f"Reviewer {reviewer.name!r} has 'tools', but its model {reviewer.model!r} does not report "
                f"'{TOOL_USE_CAPABILITY}' in LM Studio, so it cannot call tools: remove 'tools' from the reviewer or choose a model "
                "that reports it."
            )
    return errors, warnings


def reasoning_support_warnings(
    config: "ReviewersConfig", reasoning_options: Callable[[str], Optional[dict]], roles: Optional[Sequence[str]] = None,
) -> list:
    """Warnings for the active reviewers whose model may not do what their thinking settings ask. `reasoning_options(model)`
    is the `reasoning` capability LM Studio's `/api/v1/models` lists for a model (as `ModelLoader.reasoning_options` returns
    it): `{}` for a listed model with none, None when it cannot be asked or the model is not listed. With `roles`, only
    reviewers that have one of those roles are looked at. Only a reviewer that sends a `reasoning_effort` is, so nothing is
    asked of LM Studio otherwise. Warnings only: the request is sent as configured, and the server decides what it does."""
    warnings: list = []
    listed: dict = {}
    for reviewer in config.active_reviewers():
        effort = reviewer.effort_sent()
        if effort is None or (roles is not None and not any(role in reviewer.roles for role in roles)):
            continue
        if reviewer.model not in listed:
            listed[reviewer.model] = reasoning_options(reviewer.model)
        found = listed[reviewer.model]
        if found is None:
            continue  # nothing is known about it
        allowed = found.get("allowed_options")
        allowed = [str(option) for option in allowed] if isinstance(allowed, list) else []
        asked = "'thinking': false" if reviewer.thinking is False else f"'reasoningEffort': {effort!r}"
        who = f"Reviewer {reviewer.name!r} sets {asked}, but LM Studio lists"
        if not allowed:
            warnings.append(f"{who} no reasoning setting for its model {reviewer.model!r}, so it may have no effect.")
        elif (NO_THINKING_OPTION if effort == NO_THINKING_EFFORT else effort) not in allowed:
            warnings.append(
                f"{who} no such option for its model {reviewer.model!r} (its options: {', '.join(allowed)}), so the model may "
                "not follow the setting."
            )
    return warnings


def describe_config(config: ReviewersConfig, settings: Optional[ReviewerSettings] = None) -> str:
    """One text summary of a valid config: settings, rubric and reviewers."""
    lines = []
    if settings is not None:
        lines.append(
            f"Settings: MAX_REVIEWERS={settings.max_reviewers}, MAX_REVIEW_ROUNDS={settings.max_review_rounds}, "
            f"request timeout {settings.request_timeout:g}s"
        )
    if config.path:
        lines.append(f"Reviewers file: {config.path}")
    lines.append(f"Rubric ({len(config.rubric)}):")
    for entry in config.rubric:
        lines.append(f"  - {entry.name} [{entry.level}, min average probability {entry.score:g}]")
    lines.append(f"Reviewers ({len(config.reviewers)}):")
    for r in config.reviewers:
        state = "active" if r.active else "inactive"
        load = "loaded on demand" + (f", context {r.context_length}" if r.context_length else "") if r.load_on_demand else "must already be loaded"
        extras = ""
        if STAGE_REASONING in r.roles:
            if r.reply_format != DEFAULT_REPLY_FORMAT:
                extras += f"; reply format: {r.reply_format}"
            if r.translator:
                extras += f"; translator: {r.translator}"
        if r.tools:
            extras += (
                f"; tools: {', '.join(r.tools)} (up to {r.max_tool_calls} calls, up to {r.context_share:g} of its room for what "
                "they return and its thinking)"
            )
        if r.temperature:
            extras += f"; temperature: {r.temperature:g}"
        extras += "".join(f"; {text}" for text in sampling_texts(sampling_keys(r.sampling())))
        extras += "".join(f"; {text}" for text in thinking_texts(r.thinking_settings()))
        if r.max_output_tokens is not None:
            extras += f"; maxOutputTokens: {r.max_output_tokens}"
        if r.timeout_seconds is not None:
            extras += f"; request timeout: {r.timeout_seconds:g}s"
        lines.append(f"  - {r.name}: {state}, {'/'.join(r.roles)}, model {r.model} ({load}); prompt: {_prompt_source(r)}{extras}")
    check = config.stuck_check
    if check is not None:
        checker = check.checker
        context = f", context {checker.context_length}" if checker.context_length else ""
        load = f"loaded on demand{context}" if checker.load_on_demand else "must already be loaded"
        lines.append(
            f"Stuck check: model {checker.model} ({load}); every {check.interval_seconds:g}s once a reply has {check.min_chars} "
            f"characters, stopped at {check.threshold:g} or more twice in a row; prompt: {checker.prompt_file}; "
            f"message: {check.message_file}"
        )
    return "\n".join(lines)


__all__ = [
    "SAMPLING_SETTINGS",
    "validate_sampling",
    "sampling_keys",
    "sampling_texts",
    "thinking_texts",
    "thinking_keys",
    "validate_thinking",
    "effort_of",
    "REASONING_EFFORTS",
    "NO_THINKING_EFFORT",
    "reasoning_support_warnings",
    "LEVELS",
    "ROLES",
    "UNDERSTAND_ROLE",
    "UNDERSTAND_TOOLS",
    "REPLY_FORMATS",
    "DEFAULT_REPLY_FORMAT",
    "KNOWN_TOOLS",
    "DEFAULT_CONTEXT_SHARE",
    "DEFAULT_MAX_TOOL_CALLS",
    "TOOL_USE_CAPABILITY",
    "ConfigError",
    "RubricEntry",
    "Reviewer",
    "ReviewersConfig",
    "StuckCheck",
    "DEFAULT_CHECK_INTERVAL_SECONDS",
    "DEFAULT_CHECK_MIN_CHARS",
    "DEFAULT_CHECK_THRESHOLD",
    "ReviewerSettings",
    "read_settings",
    "read_request_timeout",
    "REQUEST_TIMEOUT_ENV_VAR",
    "DEFAULT_REQUEST_TIMEOUT_SECONDS",
    "validate_reviewers",
    "load_reviewers_file",
    "load_prompt",
    "load_definition",
    "stat_if_present",
    "describe_config",
    "advisories",
    "tool_support_problems",
]
