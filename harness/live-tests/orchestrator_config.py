"""What the orchestrator needs to know about a live test, read from its config file, or every reason it cannot run.

A config is a reviewers file (`reviewers`, `rubric`) with the keys the server would refuse: `stages`, which of the review's
stages to run (left out: every stage an active reviewer has), and `testing`:

    "testing": {"changes": ["change-6"], "runs": 1, "callerModel": "<model id>", "maxRunning": 1}

`callerModel`, the model Pi calls the review tool with, is required. The rest default to every change in the answer key,
1 run and 1 session at a time. The memory budget belongs to the machine, so it is not a setting here.

The reviewers are read the way the Pi driver reads them, which refuses what a container would not have (`translator`,
`definitionFile`, a `promptFile` that must not be copied into it). `testing` and `stages` never reach a session.

`load` gives a `LiveTest` or raises `NotRunnable` with every reason it can find. What depends on this machine (a model not
downloaded, or too large) is `model_problems`, so a config can be judged with no LM Studio.

The older runners have a loader of their own (`live_configs.py`), which refuses a `testing` key. Standard library only,
apart from the harness's own modules and libs.
"""

import json
import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CONFIGS = HERE / "configs"
for _directory in (REPO_ROOT / "libs", REPO_ROOT / "harness", REPO_ROOT / "harness" / "pi",
                   REPO_ROOT / "harness" / "orchestrator"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import live_scoring_lib as scoring  # noqa: E402
# The three below are in `harness/orchestrator/` and `harness/pi/`, which are put on sys.path just above.
import orchestrator_memory as memory  # noqa: E402  # pyright: ignore[reportMissingImports]
import orchestrator_pipeline as pipeline  # noqa: E402  # pyright: ignore[reportMissingImports]
import pi_driver  # noqa: E402  # pyright: ignore[reportMissingImports]
from codebase_reviewer_config_lib import ROLES, ConfigError, read_settings, validate_reviewers  # noqa: E402

BASELINES_SUFFIX = ".baselines.json"
REVIEWER_KEYS = ("reviewers", "rubric")
CONFIG_KEYS = (*REVIEWER_KEYS, "stages", "testing")
TESTING_KEYS = ("changes", "runs", "callerModel", "maxRunning")
# The longest a run folder's name is made (`orchestrator_control.make_run_folder`: date and time, the config's name cut to
# 80 characters, a number), with room to spare. Review IDs start with it.
LONGEST_RUN_FOLDER_NAME = 110


class NotRunnable(Exception):
    """A config the orchestrator cannot run. `problems` holds every reason found, one line each."""

    def __init__(self, problems: list):
        super().__init__("\n".join(problems))
        self.problems = list(problems)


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

    def demand(self) -> memory.Demand:
        """What a run needs loaded. A new one each time: the pipeline and the model driver must be given the same."""
        config = validate_reviewers(json.loads(json.dumps(self.reviewers_doc)), path=str(self.path))
        return memory.demand_from_config(config, self.caller, self.stages)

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
        problems.append(f"testing.changes: unknown change(s) {', '.join(map(repr, unknown))}; the answer key has "
                        f"{', '.join(known)}")
    if len(set(value)) != len(value):
        problems.append("testing.changes names a change more than once")
    return tuple(value)


def _testing(data: dict, known_changes: tuple, problems: list) -> tuple:
    """`(changes, runs, caller, max_running)`; the caller is "" when there is none to be had."""
    testing = data.get("testing", {})
    if not isinstance(testing, dict):
        problems.append(f"testing must be an object (got {type(testing).__name__})")
        testing = {}
    unknown = sorted(set(testing) - set(TESTING_KEYS))
    if unknown:
        problems.append(f"testing: unknown key(s) {', '.join(map(repr, unknown))} (allowed: {', '.join(TESTING_KEYS)})")
    caller = testing.get("callerModel")
    if not isinstance(caller, str) or not caller.strip():
        problems.append("no testing.callerModel: the config must name the model Pi calls the review tool with")
        caller = ""
    return (_changes(testing, known_changes, problems), _whole_number(testing, "runs", problems), caller.strip(),
            _whole_number(testing, "maxRunning", problems))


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


def load(path: Path, *, answer_key: Optional[Path] = None) -> LiveTest:
    """The live test of the config at `path`. Raises NotRunnable with every reason that can be found."""
    path = Path(path).resolve()
    data = _read(path)
    problems: list = []
    unknown = sorted(set(data) - set(CONFIG_KEYS))
    if unknown:
        # The driver's loader drops what it does not know without a word, so a misspelt key would just be ignored.
        problems.append(f"invalid: unknown key(s) {', '.join(map(repr, unknown))} (allowed: {', '.join(CONFIG_KEYS)})")
    try:
        known = tuple(tag.tag_id for tag in scoring.load_answer_key(answer_key))
    except scoring.LiveMetadataError as exc:
        raise NotRunnable([*problems, str(exc)]) from exc
    changes, runs, caller, max_running = _testing(data, known, problems)
    written = _written_stages(data, problems)

    doc: Optional[dict] = None
    stages: tuple = written or ()
    try:
        doc = pi_driver.reviewers_from_config(path, _first_active_role(data))
        config = validate_reviewers(json.loads(json.dumps(doc)), path=str(path))
    except (ValueError, OSError) as exc:  # ConfigError is a ValueError
        problems.append(f"invalid: {exc}")
    else:
        active = tuple(role for role in ROLES if config.active_reviewers(role))
        stages = written or active
        for role in stages:
            if role not in active:
                problems.append(f"stage {role!r} is selected, but no active reviewer has that type")
    # Said whatever else is wrong, as long as the stages are known.
    if stages and "reasoning" not in stages:
        problems.append("no reasoning stage: starting from fixed findings is not built yet")
    longest = f"{'x' * LONGEST_RUN_FOLDER_NAME}-{max(changes, key=len, default='')}-r{runs}"
    too_long = _review_id_problem(longest)
    if too_long:
        problems.append(f"its review IDs could be refused: {too_long}")
    if problems or doc is None:
        raise NotRunnable(problems)
    return LiveTest(path.stem, path, stages, doc, changes, runs, caller, max_running)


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
    or one already loaded (or required to be) in a way that will not do. Empty when it can. It loads nothing. `listed` is
    `orchestrator_memory.list_models`'s answer."""
    try:
        memory.survey(test.demand(), budget, listed, estimator)
    except memory.PlanRefused as exc:
        return list(exc.problems)
    return []
