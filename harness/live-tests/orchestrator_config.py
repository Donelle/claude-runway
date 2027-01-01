"""What the orchestrator needs to know about a live test, read from its config file, or every reason it cannot run.

A config is a reviewers file (`reviewers`, `rubric`) with the keys the server would refuse: `stages`, which of the review's
stages to run (left out: every stage an active reviewer has), and `testing`:

    "testing": {
        "changes": ["change-02"],
        "runs": 1,
        "maxRunning": 1,
        "sessionTimeoutSeconds": 900,
        "caller": {
            "model": "<model id>",
            "contextLength": 16384,
            "promptFile": "../prompts/<file>.md",
            "temperature": 0.2,
            "topK": 20,
            "topP": 0.95
        },
        "judge": {
            "model": "<model id>",
            "contextLength": 8192,
            "promptFile": "../prompts/<file>.md",
            "temperature": 0
        }
    }

`caller` is the model Pi calls the review tool with and how: `model`, which is required, the `contextLength` it is loaded
with and `promptFile`, both optional. The rest default to every change in the change list, 1 run, 1 session at a time, a
context of 16384 (`orchestrator_memory.CALLER_CONTEXT`) and the driver's own prompt. The memory budget belongs to the
machine, so it is not a setting here. `sessionTimeoutSeconds`, optional, is how long one session may take, a whole number
of 1 or more; it replaces the command line's `--timeout`, and with neither it is the reviewer's request timeout
(`codebase_reviewer_config_lib.read_request_timeout`). `caller.promptFile`, relative to the config's folder, is what the calling model is
told instead of that prompt; it must hold `{type}` and `{params}`, which are filled in for each session. `caller.mcpServers`,
optional, names more MCP servers for that model, in the shape of Pi's `mcp.json` (`pi_session_lib.mcp_servers_problems` says
what is refused); every session of the run has them.
`judge` is the model that judges a finished
run (`orchestrate.py judge`, `orchestrator_judge.py`) and how: `model`, the `contextLength` it is loaded with
and `promptFile`, in the same way as the caller's but with no placeholders, the prompt it is given. These three are
required when `judge` is there. The most tokens one reply may take is worked out for each request from the context, as the
reviewers' is (`reasoning_reviewer_lib.output_limit_for`): a model that thinks before it answers (the common case) spends
most of its reply thinking, and a fixed number would cut off whatever it thinks longest about. `maxReplyTokens`, optional,
replaces that limit. `timeoutSeconds`, optional, is how long one request may take (a model that loops while thinking is
ended by it and its finding is "not judged"); the command line's `--timeout` replaces it, and with neither the command's
own limit applies. A run never loads the judge, so none of it is part of what a run needs; each machine and format names
its own model, as it does `caller.model`.

`judge.findings`, optional, says which defects the run is expected to find, so `judge.json` and `judge.md` can say for each
whether it was found: `"all"` (every change the run reviews, every known defect of each) or a list of `{"key": "change-13",
"defects": ["F11"]}` entries, one per change the run is meant to find defects in. `defects` left off means every known defect
of that change; a change not listed has no expectation and the judge skips its findings. `"None"` says that nothing is expected to be found, for a config that reviews only clean changes. It is read here, on the host, and
never reaches a session. It works with or without a reasoning stage.

`caller.temperature` and `judge.temperature`, both optional, are held to the reviewers' rule (a number of 0 or more, no
maximum). With none the judge is asked at 0, and Pi sends the calling model no temperature, so it runs at what LM Studio
has for it.

`caller` and `judge` also take `topK`, `topP`, `repeatPenalty` and `presencePenalty`, held to the reviewers' rules
(`codebase_reviewer_config_lib.validate_sampling`). One that is set is sent with that model's requests; one that is not is
not sent. They take `thinking` and `reasoningEffort` as a reviewer does too (`validate_thinking`), sent the same way.

THE UNDERSTAND STAGE is run like the others when `stages` selects it (or is left out and a reviewer has that type). It needs
the reasoning stage. `load(..., understand=False)` leaves it and its model out and changes nothing else, so that one config can
be run with and without it. CONTEXT FILES (`context/<change>.json` beside the change list) are given to sessions of a run
with a reasoning stage, with the understand stage or without (`orchestrate.session_runner` says which sessions). A context file or a prompt that holds a defect's claim, its fixing
commit or that commit's message is refused (`understanding_set_lib.leaks`).

A config with NO REASONING STAGE runs its first stage on fixed findings: `findings/<stage>/<change>.json`, in the review
tool's findings-file format and with nothing in it that says which finding is right. Its changes default to the ones
that have such a file. For a verifier run, `findings/expected.json` says which findings grounding has to drop (a wrong
quote); it is read here, on the host, and a session is given only a copy of the one findings file.

The reviewers are read the way the Pi driver reads them, which refuses what a container would not have (`translator`,
`definitionFile`, a `promptFile` that must not be copied into it). `testing` and `stages` never reach a session.

`load` gives a `LiveTest` or raises `NotRunnable` with every reason it can find. What depends on this machine (a model not
downloaded, or too large) is `model_problems`, so a config can be judged with no LM Studio.

Standard library only, apart from the harness's own modules and libs.
"""

import json
import os
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence, Union

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CONFIGS = HERE / "configs"
for _directory in (REPO_ROOT / "libs", HERE, REPO_ROOT / "harness" / "pi",
                   REPO_ROOT / "harness" / "orchestrator", HERE / "libs"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from runway_defaults import MCP_SERVERS_KEY, STAGE_CLASSIFIER, STAGE_REASONING, STAGE_VERIFIER  # noqa: E402
import change_set_lib as changesets  # pyright: ignore[reportMissingImports] # noqa: E402
import understanding_set_lib as understanding  # noqa: E402  # pyright: ignore[reportMissingImports]
# The three below are in `harness/orchestrator/` and `harness/pi/`, which are put on sys.path just above.
import orchestrator_memory as memory  # noqa: E402  # pyright: ignore[reportMissingImports]
import orchestrator_pipeline as pipeline  # noqa: E402  # pyright: ignore[reportMissingImports]
import pi_driver  # noqa: E402  # pyright: ignore[reportMissingImports]
import pi_session_lib  # noqa: E402
from codebase_reviewer_config_lib import (ROLES, SAMPLING_SETTINGS, UNDERSTAND_ROLE, ConfigError, effort_of,  # noqa: E402
                                          read_settings, thinking_keys, validate_reviewers, validate_sampling,
                                          validate_temperature, validate_thinking)
from reasoning_reviewer_lib import ReviewError  # noqa: E402
from reviewer_files_lib import read_findings_file  # noqa: E402
from verifier_reviewer_lib import flatten  # noqa: E402

FINDINGS = HERE / "findings"
EXPECTED_FILE = "expected.json"
BASELINES_SUFFIX = ".baselines.json"
REVIEWER_KEYS = ("reviewers", "rubric", "stuckCheck")
CONFIG_KEYS = (*REVIEWER_KEYS, "stages", "testing")
TESTING_KEYS = ("changes", "runs", "caller", "maxRunning", "judge", "sessionTimeoutSeconds")
SAMPLING_KEYS = tuple(key for key, _name in SAMPLING_SETTINGS)
THINKING_KEYS = ("thinking", "reasoningEffort")
CALLER_KEYS = ("model", "contextLength", "promptFile", "temperature", *SAMPLING_KEYS, *THINKING_KEYS, MCP_SERVERS_KEY)
JUDGE_KEYS = ("model", "contextLength", "maxReplyTokens", "promptFile", "timeoutSeconds", "temperature", *SAMPLING_KEYS,
              *THINKING_KEYS, "findings")
FINDINGS_ENTRY_KEYS = ("key", "defects")
# What `testing.judge.findings` says when nothing is expected to be found. A string, because `null` reads as "not given".
NOTHING = "None"
# What `testing.judge.findings` says for every change and every known defect.
ALL = "all"
OPTIONAL_JUDGE_KEYS = ("maxReplyTokens", "timeoutSeconds")
# A prompt is passed to Pi as one command-line argument.
MAX_CALLER_PROMPT_BYTES = 20_000
# The longest a run folder's name is made (`orchestrator_control.make_run_folder`: date and time, the config's name cut to
# 80 characters, a number), with room to spare. Review IDs start with it.
LONGEST_RUN_FOLDER_NAME = 110


class NotRunnable(Exception):
    """A config the orchestrator cannot run. `problems` holds every reason found, one line each."""

    def __init__(self, problems: list):
        super().__init__("\n".join(problems))
        self.problems = list(problems)


@dataclass(frozen=True)
class CallerSettings:
    """`testing.caller` of a config."""

    model: str = ""  # "" when there is none to be had, which refuses the config
    context_length: int = memory.CALLER_CONTEXT
    prompt_file: str = ""  # as written; both empty for the driver's own prompt
    prompt: str = ""  # its text
    temperature: Optional[float] = None  # None: not set, so none is sent
    sampling: Mapping = field(default_factory=dict)  # the sampling settings set, by request argument name
    thinking: Mapping = field(default_factory=dict)  # `thinking` and `reasoningEffort`, as written
    effort: Optional[str] = None  # the `reasoning_effort` they send; None: none
    mcp_servers: Mapping = field(default_factory=dict)  # `mcpServers`, as written


@dataclass(frozen=True)
class JudgeSettings:
    """`testing.judge` of a config; every field is empty (0) when the config has none."""

    model: str = ""
    context_length: int = 0
    max_reply_tokens: int = 0  # 0: not set, so each reply's limit is worked out from the context
    prompt_file: str = ""  # as written
    prompt: str = ""  # its text
    timeout_seconds: int = 0  # 0: not set, so the command's own limit for one request applies
    temperature: float = 0  # not set is 0
    # `testing.judge.findings`: None when not given, `ALL`, or `((change, (defect ids...)), ...)` in the order written, with
    # an entry that left `defects` off already holding every known defect of its change.
    findings: Union[None, str, tuple] = None
    sampling: Mapping = field(default_factory=dict)  # the sampling settings set, by request argument name
    thinking: Mapping = field(default_factory=dict)  # `thinking` and `reasoningEffort`, as written
    effort: Optional[str] = None  # the `reasoning_effort` they send; None: none


@dataclass(frozen=True)
class LiveTest:
    """A config the orchestrator can run. Whether this machine can is `model_problems`."""

    name: str
    path: Path
    stages: tuple  # in the order they run
    reviewers_doc: dict  # the reviewers file's content: `rubric` and `reviewers`, each `promptFile` an absolute path
    changes: tuple
    runs: int
    caller: str
    max_running: int
    # Only for a run with no reasoning stage: for each change, the `FindingsInput` its reviews start from, and (verifier
    # first) the claims grounding has to drop.
    supplied: Mapping = field(default_factory=dict)
    must_drop: Mapping = field(default_factory=dict)
    # `testing.caller.promptFile` as written, and its text; both empty for the driver's own prompt.
    caller_prompt_file: str = ""
    caller_prompt: str = ""
    # `testing.caller.contextLength`: what the calling model is loaded with, unless a reviewer on it asks for more.
    caller_context: int = memory.CALLER_CONTEXT
    # `testing.caller.temperature`; None when the config sets none.
    caller_temperature: Optional[float] = None
    # `testing.judge`, empty when the config names none. Not part of `demand`: a run never loads the judge.
    judge: JudgeSettings = field(default_factory=JudgeSettings)
    # `{(stage, reviewer name): temperature}` for every active reviewer, read when the config was loaded. The report takes
    # them from here: checking the reviewers file again at the end of a run would read its prompt files again, and a file
    # renamed meanwhile would cost the run its report.
    temperatures: Mapping = field(default_factory=dict)
    # `{change: path}` of the changes that have a context file; empty for a run with no reasoning stage.
    contexts: Mapping = field(default_factory=dict)
    # `testing.sessionTimeoutSeconds`; None when the config sets none.
    session_timeout: Optional[int] = None
    # `{reviewer name: timeoutSeconds}` for the active reviewers of a stage in `stages` that set one.
    request_timeouts: Mapping = field(default_factory=dict)
    # `testing.caller`'s sampling settings, and `{(stage, reviewer name): settings}` for every active reviewer, both by request
    # argument name and read when the config was loaded, as the temperatures are.
    caller_sampling: Mapping = field(default_factory=dict)
    samplings: Mapping = field(default_factory=dict)
    # `{(stage, reviewer name): settings}` of the reviewers' thinking settings, as a file spells them, read with the samplings.
    thinkings: Mapping = field(default_factory=dict)
    # `testing.caller`'s thinking settings, as written, and the `reasoning_effort` they send.
    caller_thinking: Mapping = field(default_factory=dict)
    caller_effort: Optional[str] = None
    # `{(stage, reviewer name): maxOutputTokens}` for the active reviewers that set one, read with the samplings. No classifier
    # is listed: its request asks for a few tokens whatever the setting says.
    output_limits: Mapping = field(default_factory=dict)
    # `testing.caller.mcpServers`, as written: more MCP servers for the calling model, in every session.
    caller_mcp_servers: Mapping = field(default_factory=dict)

    def demand(self) -> memory.Demand:
        """What a run needs loaded. A new one each time: the pipeline and the model driver must be given the same."""
        config = validate_reviewers(json.loads(json.dumps(self.reviewers_doc)), path=str(self.path))
        return memory.demand_from_config(config, self.caller, self.stages, self.caller_context, self.caller_effort)

    def reviews(self, run_folder_name: str) -> list:
        """One review for each change and run, in that order. The key names its folder under the findings folder, and
        the ID is what its sessions record: `<run folder>-<change>-r<n>`. Raises ValueError for an ID the review tool
        would refuse."""
        made = []
        for change in self.changes:
            for number in range(1, self.runs + 1):
                review_id = f"{run_folder_name}-{change}-r{number}"
                problem = _review_id_problem(review_id)
                if problem:
                    raise ValueError(problem)
                made.append(pipeline.Review(f"{change}/run-{number}", review_id))
        return made


def _review_id_problem(review_id: str) -> str:
    """The review tool's own rule, asked of the tool's own settings reader."""
    try:
        taken = read_settings({"REVIEW_ID": review_id}).review_id
    except ConfigError as exc:
        return f"the review ID {review_id!r} would be refused: {exc}"
    return "" if taken == review_id else f"the review ID {review_id!r} would be recorded as {taken!r}"


def discover(configs_dir: Path = CONFIGS) -> list:
    """Every config in the folder, by file name: `*.json` except the baselines files."""
    return sorted(path for path in Path(configs_dir).glob("*.json") if not path.name.endswith(BASELINES_SUFFIX))


def find(wanted: str, configs_dir: Path = CONFIGS) -> Path:
    """The config `wanted` means. With a folder in it, it is a path, so a temporary config anywhere can be run. Otherwise
    it is the name of one in `configs_dir`, with or without `.json`; a `.json` file of that name in the current folder
    comes first. Raises NotRunnable when there is none."""
    given = Path(os.path.expanduser(wanted))
    is_path = os.sep in wanted or "/" in wanted
    if is_path or wanted.endswith(".json"):
        if os.path.exists(given):
            return given.resolve()
        if is_path:
            raise NotRunnable([f"there is no config at {given}"])
    named = Path(configs_dir) / (wanted if wanted.endswith(".json") else f"{wanted}.json")
    if named.name.endswith(BASELINES_SUFFIX) or not os.path.exists(named):
        known = ", ".join(path.stem for path in discover(configs_dir)) or "none"
        raise NotRunnable([f"there is no config named {wanted!r}; the configs are: {known}"])
    return named.resolve()


def _read(path: Path) -> dict:
    try:
        # `stat`, not `is_file`, which on Python 3.14 answers False for a file that may not be looked at. Asked first
        # because reading a named pipe waits for a writer, possibly for ever.
        if not stat.S_ISREG(path.stat().st_mode):
            raise NotRunnable([f"invalid: {path} is not a regular file"])
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise NotRunnable([f"invalid: cannot read {path} ({type(exc).__name__}: {exc})"]) from exc
    if not isinstance(data, dict):
        raise NotRunnable([f"invalid: {path} is not a JSON object"])
    return data


def _whole_number(testing: dict, key: str, problems: list) -> int:
    value = testing.get(key, 1)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    problems.append(f"testing.{key} must be a whole number from 1 (got {value!r})")
    return 1


def _changes(testing: dict, known: tuple, problems: list) -> tuple:
    if "changes" not in testing:
        return known
    value = testing["changes"]
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        problems.append(f"testing.changes must be a non-empty list of change names (got {value!r})")
        return ()
    unknown = [item for item in dict.fromkeys(value) if item not in known]
    if unknown:
        problems.append(f"testing.changes: unknown change(s) {', '.join(map(repr, unknown))}; the change list has "
                        f"{', '.join(known)}")
    if len(set(value)) != len(value):
        problems.append("testing.changes names a change more than once")
    return tuple(value)


def _findings(value: object, change_set: Sequence, changes: Sequence, problems: list) -> Union[None, str, tuple]:
    """`testing.judge.findings`: `ALL`, `NOTHING`, or `((change, (defect ids...)), ...)` with each entry's missing `defects` filled in
    from the change list. A problem is added for each thing wrong (it names the entry), and what is wrong is left out."""
    prefix = "testing.judge.findings"
    if isinstance(value, str):
        if value == ALL:
            return ALL
        if value == NOTHING:
            defective = [change.change_id for change in change_set if change.change_id in changes and not change.clean]
            if defective:
                problems.append(f'{prefix} is "{NOTHING}", which says nothing is expected to be found, and '
                                f"{', '.join(defective)} has defects")
                return None
            return NOTHING
        problems.append(f'{prefix} must be "{ALL}" or a list of entries with a key and optionally defects (got {value!r})')
        return None
    if not isinstance(value, list) or not value:
        problems.append(f'{prefix} must be "{ALL}" or a non-empty list of entries with a key and optionally defects '
                        f"(got {value!r})")
        return None
    by_id = {change.change_id: change for change in change_set}
    resolved: list = []
    named: set = set()
    for number, entry in enumerate(value):
        where = f"{prefix}[{number}]"
        if not isinstance(entry, dict):
            problems.append(f"{where} must be an object with a key and optionally defects (got {type(entry).__name__})")
            continue
        unknown = sorted(set(entry) - set(FINDINGS_ENTRY_KEYS))
        if unknown:
            problems.append(f"{where}: unknown key(s) {', '.join(map(repr, unknown))} (allowed: {', '.join(FINDINGS_ENTRY_KEYS)})")
        key = entry.get("key")
        if not isinstance(key, str) or key not in changes:
            problems.append(f"{where}: key must be a change in testing.changes ({', '.join(changes)}) (got {key!r})")
            continue
        if key in named:
            problems.append(f"{where}: {key} is named more than once")
            continue
        named.add(key)
        change = by_id.get(key)
        if change is None:
            continue  # an unknown change is already a problem of testing.changes
        if change.clean:
            problems.append(f'{where}: {key} is a clean change, which has no defect to expect (for a config that reviews only '
                            f'clean changes, {prefix} is "{NOTHING}")')
            continue
        known = tuple(defect.id for defect in change.defects)
        if "defects" not in entry:
            resolved.append((key, known))
            continue
        listed = entry["defects"]
        if not isinstance(listed, list) or not listed or not all(isinstance(item, str) for item in listed):
            problems.append(f"{where}: defects of {key} must be a non-empty list of defect ids, or left off for all of them "
                            f"(got {listed!r})")
            continue
        wrong = [item for item in dict.fromkeys(listed) if item not in known]
        if wrong:
            problems.append(f"{where}: {key} has no defect {', '.join(map(repr, wrong))}; its defects are {', '.join(known)}")
        if len(set(listed)) != len(listed):
            problems.append(f"{where}: defects of {key} names a defect more than once")
        if not wrong and len(set(listed)) == len(listed):
            resolved.append((key, tuple(listed)))
    return tuple(resolved)


def _judge(data: object, folder: Path, problems: list, change_set: Sequence, changes: Sequence) -> JudgeSettings:
    """`testing.judge` of a config's content, empty when there is none. `model`, `contextLength` and `promptFile` are
    required and `maxReplyTokens`, `timeoutSeconds`, `temperature`, the sampling settings and `findings` are optional (0, none
    or None when absent); a problem is added for each key that is missing or wrong. `changes` are the changes `findings` may name."""
    testing = data.get("testing") if isinstance(data, dict) else None
    if not isinstance(testing, dict) or "judge" not in testing:
        return JudgeSettings()
    node = testing["judge"]
    if not isinstance(node, dict):
        problems.append(f"testing.judge must be an object (got {type(node).__name__})")
        return JudgeSettings()
    unknown = sorted(set(node) - set(JUDGE_KEYS))
    if unknown:
        problems.append(f"testing.judge: unknown key(s) {', '.join(map(repr, unknown))} (allowed: {', '.join(JUDGE_KEYS)})")
    model = node.get("model")
    if not isinstance(model, str) or not model.strip():
        problems.append(f"testing.judge.model must be a model id (a non-empty string) (got {model!r})")
        model = ""
    numbers = {}
    # `maxReplyTokens` and `timeoutSeconds` are optional: left out, the limit of each reply is worked out from the context and
    # the command's own time limit applies (0 for both here).
    for key in ("contextLength", "maxReplyTokens", "timeoutSeconds"):
        if key in OPTIONAL_JUDGE_KEYS and key not in node:
            numbers[key] = 0
            continue
        value = node.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
            numbers[key] = value
        else:
            problems.append(f"testing.judge.{key} must be a whole number from 1 (got {value!r})")
            numbers[key] = 0
    if "promptFile" in node:
        written, text = _prompt_file(node, folder, problems, "promptFile", prefix="testing.judge")
    else:
        problems.append("testing.judge.promptFile is required: the judge's prompt is a file, not wording kept in code")
        written, text = "", ""
    temperature = validate_temperature(node, "testing.judge", problems)
    sampling = validate_sampling(node, "testing.judge", problems)
    thinking = validate_thinking(node, "testing.judge", problems) or {}
    findings = _findings(node["findings"], change_set, changes, problems) if "findings" in node else None
    return JudgeSettings(model.strip(), numbers["contextLength"], numbers["maxReplyTokens"], written, text,
                         numbers["timeoutSeconds"], temperature or 0, findings, sampling or {}, thinking_keys(thinking),
                         effort_of(thinking.get("thinking"), thinking.get("reasoning_effort")))


def judge_settings(path: Path, change_list: Optional[Path] = None) -> tuple:
    """`(testing.judge of the config at path, problems)`: empty settings when it names none or the file cannot be read as a
    config. The judge command asks only this, so a run's own checks (fixtures, reviewers) are not repeated for it. `findings`
    is checked against the change list and the config's own `testing.changes` (every change of the list when it has none)."""
    problems: list = []
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return JudgeSettings(), problems
    try:
        change_set = changesets.load_change_set(change_list)
    except changesets.ChangeSetError as exc:
        return JudgeSettings(), [str(exc)]
    known = tuple(change.change_id for change in change_set)
    testing = data.get("testing") if isinstance(data, dict) else None
    written = testing.get("changes") if isinstance(testing, dict) else None
    changes = tuple(written) if isinstance(written, list) and all(isinstance(item, str) for item in written) else known
    return _judge(data, Path(path).parent, problems, change_set, changes), problems


def _testing(data: dict, known_changes: tuple, problems: list) -> tuple:
    """`(changes, runs, max_running, session_timeout or None)`."""
    testing = data.get("testing", {})
    if not isinstance(testing, dict):
        problems.append(f"testing must be an object (got {type(testing).__name__})")
        testing = {}
    unknown = sorted(set(testing) - set(TESTING_KEYS))
    if unknown:
        problems.append(f"testing: unknown key(s) {', '.join(map(repr, unknown))} (allowed: {', '.join(TESTING_KEYS)})")
    session_timeout = (_whole_number(testing, "sessionTimeoutSeconds", problems)
                       if "sessionTimeoutSeconds" in testing else None)
    return (_changes(testing, known_changes, problems), _whole_number(testing, "runs", problems),
            _whole_number(testing, "maxRunning", problems), session_timeout)


def _caller(data: dict, folder: Path, problems: list) -> CallerSettings:
    """`testing.caller` of a config's content. `model` is required and `contextLength`, `promptFile`, `temperature`, the
    sampling settings and `mcpServers` are optional; a problem is added for each key that is missing or wrong."""
    testing = data.get("testing")
    if not isinstance(testing, dict) or "caller" not in testing:
        problems.append("no testing.caller.model: the config must name the model Pi calls the review tool with")
        return CallerSettings()
    node = testing["caller"]
    if not isinstance(node, dict):
        problems.append(f"testing.caller must be an object (got {type(node).__name__})")
        return CallerSettings()
    unknown = sorted(set(node) - set(CALLER_KEYS))
    if unknown:
        problems.append(f"testing.caller: unknown key(s) {', '.join(map(repr, unknown))} "
                        f"(allowed: {', '.join(CALLER_KEYS)})")
    model = node.get("model")
    if not isinstance(model, str) or not model.strip():
        problems.append(f"testing.caller.model must be a model id (a non-empty string) (got {model!r})")
        model = ""
    context = node.get("contextLength", memory.CALLER_CONTEXT)
    if not isinstance(context, int) or isinstance(context, bool) or context < 1:
        problems.append(f"testing.caller.contextLength must be a whole number from 1 (got {context!r})")
        context = memory.CALLER_CONTEXT
    written, text = _prompt_file(node, folder, problems, "promptFile", pi_session_lib.CALLER_PROMPT_PLACEHOLDERS,
                                 prefix="testing.caller")
    temperature = validate_temperature(node, "testing.caller", problems) if "temperature" in node else None
    sampling = validate_sampling(node, "testing.caller", problems)
    thinking = validate_thinking(node, "testing.caller", problems) or {}
    servers = node.get(MCP_SERVERS_KEY, {})
    wrong = pi_session_lib.mcp_servers_problems(servers)
    problems += [f"testing.caller.{MCP_SERVERS_KEY}: {problem}" for problem in wrong]
    return CallerSettings(model.strip(), context, written, text, temperature, sampling or {}, thinking_keys(thinking),
                          effort_of(thinking.get("thinking"), thinking.get("reasoning_effort")), {} if wrong else servers)


def _prompt_file(section: object, folder: Path, problems: list, key: str, placeholders: tuple = (),
                 prefix: str = "testing") -> tuple:
    """`(<prefix>.<key> as written, its text)`, both "" when there is none or it cannot be used. `section` is the object
    that holds the key. The file is held to the same rule on where it may be as a reviewer's `promptFile`: it must not hand a
    model the change list. `placeholders` are words the text must hold, which are filled in for each session."""
    if not isinstance(section, dict) or key not in section:
        return "", ""
    written = section[key]
    if not isinstance(written, str) or not written.strip():
        problems.append(f"{prefix}.{key} must be a file name (got {written!r})")
        return "", ""
    label = f"{prefix}.{key} {written!r}"
    try:
        source = folder / os.path.expanduser(written)
        why = pi_driver.prompt_file_problem(source)
        if why:
            problems.append(f"{label} {why}")
            return "", ""
        with open(source, "rb") as handle:
            raw = handle.read(MAX_CALLER_PROMPT_BYTES + 1)
        # A Windows checkout can hold the file with CRLF line ends. The model must be told the same bytes on every machine,
        # and the report's hash of the text must name the wording, not the checkout.
        text = raw.decode("utf-8").replace("\r\n", "\n")
    except (OSError, ValueError, RuntimeError) as exc:  # RuntimeError: a symlink that loops, before Python 3.13
        problems.append(f"{label} cannot be read ({type(exc).__name__}: {exc})")
        return "", ""
    if len(raw) > MAX_CALLER_PROMPT_BYTES:
        problems.append(f"{label} is longer than {MAX_CALLER_PROMPT_BYTES} bytes")
        return "", ""
    missing = [word for word in placeholders if word not in text]
    if missing:
        problems.append(f"{label} must hold {' and '.join(missing)}, which are filled in for each session")
        return "", ""
    if "\0" in text:
        problems.append(f"{label} holds a NUL character, which cannot be passed to Pi")
        return "", ""
    return written, text


def _written_stages(data: dict, problems: list) -> Optional[tuple]:
    """The stages the config selects, in the order they run; None when it selects none itself (or not usably)."""
    if "stages" not in data:
        return None
    value = data["stages"]
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        problems.append(f"invalid: stages must be a non-empty list from {', '.join(ROLES)} (got {value!r})")
        return None
    unknown = [item for item in value if item not in ROLES]
    if unknown:
        problems.append(f"invalid: stages names unknown stage(s) {', '.join(map(repr, unknown))}")
    if len(set(value)) != len(value):
        problems.append("invalid: stages lists a stage more than once")
    return tuple(role for role in ROLES if role in value) or None


def _first_active_role(data: dict) -> str:
    """A role some active reviewer has, as written. The driver's loader wants one that is there, and which one does not
    matter here: this module says for itself which stages are missing."""
    entries = data.get("reviewers")
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and entry.get("active", True) and isinstance(entry.get("type"), list):
            for role in ROLES:
                if role in entry["type"]:
                    return role
    return ROLES[0]


def _fixed_findings(folder: Path, stage: str, changes: tuple, problems: list) -> dict:
    """`{change: FindingsInput}` read from `folder/<stage>/<change>.json` with the review tool's own reader."""
    found = {}
    for change in changes:
        path = folder / stage / f"{change}.json"
        try:
            given = read_findings_file(str(path), stage)
        except ReviewError as exc:
            problems.append(f"fixed findings for {change}: {exc}")
            continue
        if not given.findings:
            problems.append(f"fixed findings for {change}: {path} holds no findings")
            continue
        found[change] = given
    return found


def _must_drop(folder: Path, supplied: Mapping, problems: list) -> dict:
    """`{change: claims}` from the expectations file, for the changes of a verifier run. A claim it names that the
    change's findings do not hold is a problem: the check on it could never pass."""
    path = folder / EXPECTED_FILE
    try:
        listed = json.loads(path.read_text(encoding="utf-8"))[STAGE_VERIFIER]
        if not isinstance(listed, dict) or not all(
                isinstance(claims, list) and all(isinstance(claim, str) for claim in claims) for claims in listed.values()):
            raise ValueError("'verifier' must map each change to a list of claims")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        problems.append(f"cannot read {path} ({type(exc).__name__}: {exc})")
        return {}
    wanted = {}
    for change, given in supplied.items():
        claims = tuple(listed.get(change, ()))
        held = {unit.claim for finding in given.findings for unit in flatten(finding)}
        for claim in claims:
            if claim not in held:
                problems.append(f"{path}: the findings of {change} hold no claim {claim!r}")
        wanted[change] = claims
    return wanted


def _prompt_texts(doc: dict, caller_prompt: str, problems: list) -> list:
    """`(what it is, its text)` for every prompt a session of the config is given. A prompt file that cannot be read cannot
    be checked, so it is a problem."""
    found = [("testing.caller.promptFile", caller_prompt)]
    for entry in doc.get("reviewers", []):
        where = f"reviewer {entry.get('name')!r}"
        found.append((f"{where}: prompt", str(entry.get("prompt") or "")))
        if entry.get("promptFile"):
            try:
                found.append((f"{where}: promptFile", Path(entry["promptFile"]).read_text(encoding="utf-8", errors="replace")))
            except OSError as exc:
                problems.append(f"{where}: promptFile cannot be read ({type(exc).__name__}: {exc})")
    return found


def _contexts(changes: Sequence, change_list: Optional[Path], problems: list) -> dict:
    """`{change: context file}` for the changes that have one, each checked for leaks of its own change."""
    found: dict = {}
    for change in changes:
        path = understanding.context_path(change.change_id, change_list)
        if path is None:
            continue
        try:
            said = understanding.context_text(path)
        except understanding.UnderstandingSetError as exc:
            problems.append(f"context file of {change.change_id}: {exc}")
            continue
        problems += [f"context file of {change.change_id} {leak}" for leak in understanding.leaks(said, [change])]
        found[change.change_id] = path
    return found


def load(path: Path, *, change_list: Optional[Path] = None, findings_dir: Optional[Path] = None,
         runs: Optional[int] = None, understand: bool = True) -> LiveTest:
    """The live test of the config at `path`. Raises NotRunnable with every reason that can be found. `runs`, when
    given, replaces the config's `testing.runs`. `understand=False` leaves the understand stage out."""
    path = Path(path).resolve()
    data = _read(path)
    problems: list = []
    unknown = sorted(set(data) - set(CONFIG_KEYS))
    if unknown:
        # The driver's loader drops what it does not know without a word, so a misspelt key would just be ignored.
        problems.append(f"invalid: unknown key(s) {', '.join(map(repr, unknown))} (allowed: {', '.join(CONFIG_KEYS)})")
    try:
        change_set = changesets.load_change_set(change_list)
        known = tuple(change.change_id for change in change_set)
    except changesets.ChangeSetError as exc:
        raise NotRunnable([*problems, str(exc)]) from exc
    changes, config_runs, max_running, session_timeout = _testing(data, known, problems)
    runs = config_runs if runs is None else runs
    caller = _caller(data, path.parent, problems)
    written = _written_stages(data, problems)

    doc: Optional[dict] = None
    stages: tuple = written or ()
    temperatures: dict = {}
    samplings: dict = {}
    thinkings: dict = {}
    output_limits: dict = {}
    request_timeouts: dict = {}
    try:
        doc = pi_driver.reviewers_from_config(path, _first_active_role(data))
        config = validate_reviewers(json.loads(json.dumps(doc)), path=str(path))
    except (ValueError, OSError, ConfigError) as exc:  # ConfigError is the config library's own, not a ValueError
        problems.append(f"invalid: {exc}")
    else:
        temperatures = {(role, reviewer.name): reviewer.temperature
                        for role in ROLES for reviewer in config.active_reviewers(role)}
        samplings = {(role, reviewer.name): reviewer.sampling()
                     for role in ROLES for reviewer in config.active_reviewers(role)}
        thinkings = {(role, reviewer.name): reviewer.thinking_settings()
                     for role in ROLES for reviewer in config.active_reviewers(role)}
        output_limits = {(role, reviewer.name): reviewer.max_output_tokens
                         for role in ROLES if role != STAGE_CLASSIFIER for reviewer in config.active_reviewers(role)
                         if reviewer.max_output_tokens is not None}
        active = tuple(role for role in ROLES if config.active_reviewers(role))
        stages = written or active
        for role in stages:
            if role not in active:
                problems.append(f"stage {role!r} is selected, but no active reviewer has that type")
        if not understand:
            stages = tuple(role for role in stages if role != UNDERSTAND_ROLE)
        request_timeouts = {reviewer.name: reviewer.timeout_seconds
                            for role in ROLES if role in stages for reviewer in config.active_reviewers(role)
                            if reviewer.timeout_seconds is not None}
    if UNDERSTAND_ROLE in stages and STAGE_REASONING not in stages:
        problems.append(f"stage {UNDERSTAND_ROLE!r} needs the 'reasoning' stage: a run without it starts from fixed findings")
    supplied: dict = {}
    must_drop: dict = {}
    # Read whatever else is wrong, as long as the stages are known.
    if stages and STAGE_REASONING not in stages:
        folder = Path(findings_dir) if findings_dir is not None else FINDINGS
        testing = data.get("testing")
        if not isinstance(testing, dict) or "changes" not in testing:
            # `isfile` and not a listing: only changes of the change list can be reviewed.
            changes = tuple(change for change in known if os.path.isfile(folder / stages[0] / f"{change}.json"))
            if not changes:
                problems.append(f"no reasoning stage, and there are no fixed findings for a {stages[0]} run in "
                                f"{folder / stages[0]}")
        supplied = _fixed_findings(folder, stages[0], tuple(c for c in changes if c in known), problems)
        if stages[0] == STAGE_VERIFIER and supplied:
            must_drop = _must_drop(folder, supplied, problems)
    # After the changes are settled: a run with no reasoning stage and no `testing.changes` reviews the ones with fixed findings.
    judge = _judge(data, path.parent, problems, change_set, changes)
    by_id = {change.change_id: change for change in change_set}
    reviewed = [by_id[change] for change in changes if change in by_id]
    contexts = _contexts(reviewed, change_list, problems) if STAGE_REASONING in stages else {}
    if doc is not None:
        for what, text in _prompt_texts(doc, caller.prompt, problems):
            problems += [f"{what} {leak}" for leak in understanding.leaks(text, reviewed)]
    longest = f"{'x' * LONGEST_RUN_FOLDER_NAME}-{max(changes, key=len, default='')}-r{runs}"
    too_long = _review_id_problem(longest)
    if too_long:
        problems.append(f"its review IDs could be refused: {too_long}")
    if problems or doc is None:
        raise NotRunnable(problems)
    return LiveTest(path.stem, path, stages, doc, changes, runs, caller.model, max_running, supplied, must_drop,
                    caller.prompt_file, caller.prompt, caller.context_length, caller.temperature, judge, temperatures, contexts,
                    session_timeout, request_timeouts, caller_sampling=caller.sampling, samplings=samplings,
                    thinkings=thinkings, caller_thinking=caller.thinking, caller_effort=caller.effort,
                    output_limits=output_limits, caller_mcp_servers=caller.mcp_servers)


def remembering(estimator: Callable) -> Callable:
    """`estimator`, asked once for each model and context: listing every config would otherwise run `lms` for the same
    model many times. A model that cannot be estimated is asked about again."""
    answers: dict = {}

    def estimate(model: str, context: Optional[int], size_bytes: Optional[int]) -> object:
        key = (model, context, size_bytes)
        if key not in answers:
            answers[key] = estimator(model, context, size_bytes)
        return answers[key]

    return estimate


def model_problems(test: LiveTest, listed: Mapping, budget: memory.Budget, estimator: Callable) -> list:
    """Why this machine cannot run `test` as things stand: a model that is not downloaded or does not fit in the budget,
    one already loaded (or required to be) in a way that will not do, or a calling model that does not report `tool_use`.
    Empty when it can. It loads nothing. `listed` is `orchestrator_memory.list_models`'s answer."""
    try:
        memory.survey(test.demand(), budget, listed, estimator)
    except memory.PlanRefused as exc:
        return list(exc.problems)
    return []
