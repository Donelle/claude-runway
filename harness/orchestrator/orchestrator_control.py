"""Controls a harness run from outside its sessions: one run at a time, a way to stop it, and what may be read afterwards.

A container sees one reviewer only, so everything about the whole run is here:

  * ONE RUN PER MACHINE: `MachineLock`, an OS file lock that the OS drops when its process dies. A file beside it names the
    active run's folder.
  * THE RUN'S FOLDER (`make_run_folder`) holds its state, its model record, its findings and its stop request.
  * STOPPING: `stop_run` writes a request into the active run's folder and waits for the lock to be freed. `run_controlled`
    runs the work in a worker thread while the main thread watches for that request and turns Ctrl+C into the same signal.
    Nothing here depends on an operating system signal to stop a run, which matters on Windows.
  * THE RUN ITSELF: `run_review` gives the pipeline its model driver, closes the driver however the run ends, and says how
    the run ended.
  * THE DATABASE: the harness reads it only when nothing suggests a container may still be writing it (`check_database`).
    Each session writes its own record from inside its container. The harness writes to it only after that check passed,
    to add a killed session's requests (`orchestrator_recover`).

It is not told which change a review is of or where the answers are: the caller gives the session runner. It knows about the
Pi driver only for the names of its containers, the error that means a session never started, and how to keep a `docker`
command out of the terminal's process group.

Standard library only, apart from the sibling modules and libs.
"""

import contextlib
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for _directory in (REPO_ROOT / "libs", REPO_ROOT / "harness" / "pi", Path(__file__).resolve().parent):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import orchestrator_memory as memory  # noqa: E402
import orchestrator_models as models  # noqa: E402
import orchestrator_pipeline as pipeline  # noqa: E402
import orchestrator_recover as recovery  # noqa: E402
import pi_driver  # noqa: E402  # pyright: ignore[reportMissingImports]  (harness/pi is put on sys.path just above)

# How a run ended, and the exit code each gives. The first two and "stopped" are the pipeline's own words.
COMPLETE = "complete"
INCOMPLETE = "incomplete"
STOPPED = "stopped"
COULD_NOT_START = "could-not-start"  # nothing ran
EXIT_CODES = {COMPLETE: 0, INCOMPLETE: 1, COULD_NOT_START: 2, STOPPED: 3}
RUNNING = "running"  # a state file's status until the run ends; one still saying this after its process has gone was killed

# One lock for the machine, not one for each checkout: two worktrees would load models into the same LM Studio.
LOCK_PATH = Path.home() / ".claude" / "claude-runway" / "harness-orchestrator.lock"

STATE_FILE = "state.json"
STOP_FILE = "stop.requested"
RUN_KIND, JUDGE_KIND = "run", "judge"  # what can hold the lock and be asked to stop
RECORD_FILE = "models.jsonl"  # the model driver's record of what it loaded
FINDINGS_FOLDER = "findings"

# What the names of the harness's containers start with: the Pi driver's sessions and the shared database check's writers.
# Every one of them can write the harness database.
CONTAINER_PREFIXES = ("claude-runway-pi-", "claude-runway-db-check-")

_NOT_IN_A_FOLDER_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_NAME_CHARS = 80
# Windows refuses to replace or delete a file another process has open, which a reader of these files does for a moment.
_BUSY_FILE_ATTEMPTS = 20
_BUSY_FILE_PAUSE_SECONDS = 0.05


class ControlError(Exception):
    """A run cannot be started or stopped as asked."""


class LockBusy(ControlError):
    """Another harness run, or a precheck, holds the machine's lock."""


# ---------------------------------------------------------------------------
# Small files
# ---------------------------------------------------------------------------


def _when_free(action: Callable[[], None]) -> None:
    for _ in range(_BUSY_FILE_ATTEMPTS - 1):
        try:
            action()
            return
        except PermissionError:
            time.sleep(_BUSY_FILE_PAUSE_SECONDS)
    action()  # the last try: whatever it raises is the answer


def _write_json(path: Path, data: dict) -> None:
    """Replaces `path` in one step, so a reader sees the old file or the new one and never half of either."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        _when_free(lambda: os.replace(temporary, path))
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> Optional[dict]:
    """The object in `path`, or None when there is none to be had right now."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------
# One run per machine
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    import msvcrt

    def _try_lock(fd: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # the first byte; allowed past the end of an empty file
        except OSError:
            return False
        return True

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class MachineLock:
    """The lock that keeps two harness runs apart, and the file beside it that names the active run's folder.

    The OS drops the lock when the process dies, so a killed run never leaves the machine locked. Child processes do not
    get the descriptor (Python's default), so a `docker` client that outlives a killed run does not hold it."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else LOCK_PATH
        self.sidecar = self.path.with_name(self.path.name + ".active.json")
        self._fd: Optional[int] = None

    def _open(self) -> int:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            return os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise ControlError(f"cannot open the harness lock {self.path} ({exc})") from exc

    def acquire(self) -> None:
        """Takes the lock, or raises LockBusy at once. Then forgets whatever run the sidecar still names: it is not this
        one, and `stop` must not be sent to a run that has gone."""
        if self._fd is not None:
            raise ControlError("this lock is already held")
        fd = self._open()
        if not _try_lock(fd):
            os.close(fd)
            raise LockBusy("another harness run or precheck is active on this machine (`stop` ends a run)")
        self._fd = fd
        try:
            _when_free(lambda: self.sidecar.unlink(missing_ok=True))
        except OSError as exc:
            self.release()
            raise ControlError(f"cannot clear {self.sidecar} ({exc})") from exc

    def name_run(self, folder: Path, kind: str = RUN_KIND) -> None:
        """Says which run holds the lock, so `stop` knows where to send its request. `kind` is what holds it: a `run`, or a
        `judge` of a run that has ended (its folder is the one it judges)."""
        if self._fd is None:
            raise ControlError("only the holder of the lock can name the run")
        _write_json(self.sidecar, {"run_folder": str(Path(folder).resolve()), "pid": os.getpid(), "kind": kind})

    def release(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            # Before the lock is freed, so nobody finds this run named once another can start.
            with contextlib.suppress(OSError):
                _when_free(lambda: self.sidecar.unlink(missing_ok=True))
            _unlock(fd)
        finally:
            os.close(fd)

    def __enter__(self) -> "MachineLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> bool:
        self.release()
        return False

    def held(self) -> bool:
        """Whether anyone holds the lock. It finds out by taking it for a moment, and touches nothing else."""
        if self._fd is not None:
            return True
        fd = self._open()
        try:
            if not _try_lock(fd):
                return True
            _unlock(fd)
            return False
        finally:
            os.close(fd)

    def active(self) -> tuple[Optional[Path], str]:
        """The folder the sidecar names, if it names one, and what holds the lock: `RUN_KIND` or `JUDGE_KIND` (a sidecar
        with no kind is a run's). Both come from one read, so they are always the same holder's. Only means something while
        the lock is held."""
        data = _read_json(self.sidecar) or {}
        folder = data.get("run_folder")
        kind = JUDGE_KIND if data.get("kind") == JUDGE_KIND else RUN_KIND
        return Path(folder) if isinstance(folder, str) and folder else None, kind

    def active_run(self) -> Optional[Path]:
        """The folder the sidecar names, if it names one. Only means something while the lock is held."""
        return self.active()[0]


# ---------------------------------------------------------------------------
# A run's folder, its state and its stop request
# ---------------------------------------------------------------------------


def make_run_folder(parent: Path, name: str, *, now: Optional[datetime] = None) -> Path:
    """A new folder `<date-time>-<name>` under `parent`. Never one that exists: a second run in the same second gets a
    number after the name."""
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    cleaned = _NOT_IN_A_FOLDER_NAME.sub("-", name)[:_MAX_NAME_CHARS] or "run"
    try:
        Path(parent).mkdir(parents=True, exist_ok=True)
        for number in range(1, 1000):
            folder = Path(parent) / (f"{stamp}-{cleaned}" + ("" if number == 1 else f"-{number}"))
            try:
                folder.mkdir()
            except FileExistsError:
                continue
            return folder
    except OSError as exc:
        raise ControlError(f"cannot make a run folder under {parent} ({exc})") from exc
    raise ControlError(f"cannot make a new run folder under {parent}: too many have the name {stamp}-{cleaned}")


def read_state(folder: Path) -> Optional[dict]:
    return _read_json(Path(folder) / STATE_FILE)


def write_state(folder: Path, status: str, **fields) -> None:
    """Writes the run's state, keeping what was written before and not replaced now."""
    state = read_state(folder) or {}
    state.update(fields, status=status, updated=time.time())
    _write_json(Path(folder) / STATE_FILE, state)


def is_final(state: Optional[dict]) -> bool:
    return bool(state) and state.get("status") in EXIT_CODES  # pyright: ignore[reportOptionalMemberAccess]


def request_stop(folder: Path) -> None:
    (Path(folder) / STOP_FILE).write_text(f"asked at {time.time()}\n", encoding="utf-8")


def stop_requested(folder: Path) -> bool:
    return (Path(folder) / STOP_FILE).exists()


def clear_stop_request(folder: Path) -> None:
    """Removes a stop request, so that one left in a finished run's folder does not stop the next judge of it."""
    (Path(folder) / STOP_FILE).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------


def _print_line(line: str) -> None:
    print(line, flush=True)


class Progress:
    """One flushed line for each event, safe to call from several threads.

    IT NEVER RAISES. The model driver reports through it while it unloads, so a terminal that has gone (a hangup) must not
    stop the run from cleaning up. An event's text can come out of a container, so it is kept to one printable line."""

    def __init__(self, out: Callable[[str], None] = _print_line, clock: Callable[[], float] = time.monotonic):
        self._out = out
        self._clock = clock
        self._started = clock()
        self._lock = threading.Lock()

    def __call__(self, message: str) -> None:
        text = " ".join(str(message).splitlines())
        text = "".join(char if char.isprintable() else " " for char in text)
        line = f"[{self._clock() - self._started:7.1f}s] {text}"
        with self._lock:
            try:
                self._out(line)
            except UnicodeError:  # a console that cannot print some character in it
                with contextlib.suppress(OSError, ValueError):
                    self._out(line.encode("ascii", "backslashreplace").decode("ascii"))
            except (OSError, ValueError):  # the output has gone or is closed
                pass


# ---------------------------------------------------------------------------
# The worker thread, the stop request and signals
# ---------------------------------------------------------------------------


def _stop_signals() -> list:
    names = ("SIGINT", "SIGTERM", "SIGBREAK") if sys.platform == "win32" else ("SIGINT", "SIGTERM", "SIGHUP")
    return [getattr(signal, name) for name in names if hasattr(signal, name)]


@contextlib.contextmanager
def caught_signals(received: list) -> Iterator[None]:
    """While active, each stop signal is only appended to `received`.

    The handler does nothing else on purpose: it runs between two instructions of the main thread, which may be inside a
    `print` or setting an event, and doing either again from here can fail or deadlock. A signal that was ignored stays
    ignored (`nohup`, or a shell's background job). Only the main thread may set handlers; elsewhere this does nothing."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def note(number, _frame) -> None:
        received.append(number)

    before: dict = {}
    try:
        for number in _stop_signals():
            if signal.getsignal(number) != signal.SIG_IGN:
                before[number] = signal.signal(number, note)
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler if handler is not None else signal.SIG_DFL)


def run_controlled(work: Callable[[], object], folder: Path, stop: threading.Event, tell: Callable[[str], None],
                   *, poll: float = 0.25) -> object:
    """Runs `work` in a worker thread and returns what it returns, or raises what it raises. Meanwhile this thread sets
    `stop` for a stop request in `folder` or a stop signal. A second Ctrl+C does not interrupt: the run is already ending,
    and breaking into its cleanup is how containers and models get left behind.

    The sessions must be started outside the terminal's process group (`pi_driver.spawn_isolated`), or a Ctrl+C reaches
    their `docker` client before `stop` is set. It does not return until `work` has."""
    done = threading.Event()
    box: dict = {}
    received: list = []
    handled = 0
    asked_by_file = False

    def target() -> None:
        try:
            box["result"] = work()
        except BaseException as exc:
            box["error"] = exc
        finally:
            done.set()

    def look() -> None:
        nonlocal handled, asked_by_file
        while handled < len(received):
            handled += 1
            if stop.is_set():
                tell("already stopping: waiting for the containers to be removed and the models to be unloaded")
            else:
                stop.set()
                tell("a stop was asked for (Ctrl+C or a signal): finishing up")
        if not asked_by_file and stop_requested(folder):
            asked_by_file = True
            if not stop.is_set():
                stop.set()
                tell("a stop was asked for (`stop`): finishing up")

    with caught_signals(received):
        worker = threading.Thread(target=target, name="orchestrator-run")
        look()  # a request that is already there must be seen before any work starts
        worker.start()
        try:
            while not done.wait(poll):
                look()
        except BaseException:
            stop.set()
            raise
        finally:
            worker.join()
    if "error" in box:
        raise box["error"]
    return box["result"]


# ---------------------------------------------------------------------------
# What the sessions leave to be sure of
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionNote:
    """What one session leaves to check afterwards."""

    review: str  # the review's key
    review_id: str
    stage: str
    reviewer: str
    started: bool = True  # False: it could not be set up, so there is no container and no record
    run_ids: tuple = ()  # the database records its results files name
    doubt: str = ""  # why its container may still be there, when it may

    @property
    def label(self) -> str:
        return f"{self.review} {self.stage} {self.reviewer!r}"


def _run_ids(result: object) -> tuple:
    """The run ids in a result's results files. The files come out of a container, so any shape is taken."""
    files = getattr(result, "results", None)
    if not isinstance(files, list):
        return ()
    return tuple(item["run_id"] for item in files if isinstance(item, dict) and isinstance(item.get("run_id"), str))


class SessionLedger:
    """Wraps the session runner and notes what each session leaves to check.

    It is needed beside `RunResult.container_unconfirmed`: when a session ends in an exception there is no result to carry
    that, although the driver may have failed to remove the container on its way out. So any exception but `nothing_started`
    is a doubt, and so is a result that does not say."""

    def __init__(self, runner: Callable, nothing_started: tuple = (pi_driver.SessionError,)):
        self._runner = runner
        self._nothing_started = nothing_started
        self._lock = threading.Lock()
        self._notes: list = []
        self._running: dict = {}

    def __call__(self, request, stop: threading.Event) -> object:
        fields = {"review": request.review.key, "review_id": request.review.review_id, "stage": request.stage,
                  "reviewer": request.reviewer}
        note = SessionNote(**fields)
        token = object()
        with self._lock:
            self._running[token] = note
        try:
            try:
                result = self._runner(request, stop)
            except self._nothing_started:
                note = SessionNote(**fields, started=False)
                raise
            except BaseException as exc:
                note = SessionNote(**fields, doubt=f"it ended in {type(exc).__name__}, so nothing says its container is gone")
                raise
            doubt = ""
            if getattr(result, "container_unconfirmed", None) is not False:
                doubt = "its container could not be confirmed gone"
            note = SessionNote(**fields, run_ids=_run_ids(result), doubt=doubt)
            return result
        finally:
            with self._lock:
                del self._running[token]
                self._notes.append(note)

    @property
    def notes(self) -> tuple:
        with self._lock:
            return tuple(self._notes)

    @property
    def started_any(self) -> bool:
        with self._lock:
            return bool(self._running) or any(note.started for note in self._notes)

    def doubts(self) -> list:
        """Why a session's container may still be writing the database; empty when nothing suggests it."""
        with self._lock:
            found = [f"{note.label}: {note.doubt}" for note in self._notes if note.doubt]
            found += [f"{note.label}: it is still running" for note in self._running.values()]
        return found


def list_harness_containers(docker: str = "docker", *, run: Callable = subprocess.run) -> tuple:
    """`(names, "")` of every harness container there is, running or not; `(None, why)` when Docker cannot say. Docker
    takes two filters of one kind as "either"."""
    command = [docker, "ps", "--all", "--format", "{{.Names}}"]
    for prefix in CONTAINER_PREFIXES:
        command += ["--filter", f"name={prefix}"]
    try:
        done = run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                   timeout=pi_driver.DOCKER_COMMAND_TIMEOUT_SECONDS, **pi_driver.own_process_group())
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"the harness containers cannot be listed ({type(exc).__name__}: {exc})"
    if done.returncode != 0:
        said = (done.stderr or "").strip().splitlines()
        return None, f"the harness containers cannot be listed (docker: {said[0] if said else 'no message'})"
    return [line.strip() for line in done.stdout.splitlines() if line.strip()], ""


# ---------------------------------------------------------------------------
# The database
# ---------------------------------------------------------------------------

RECORDED = "recorded"
MISSING = "missing"
WRONG_REVIEW = "wrong review ID"
UNCONFIRMED = "unconfirmed"  # no results file came back, so nothing says which record is the session's, or that there is one


@dataclass(frozen=True)
class RecordCheck:
    review: str
    stage: str
    reviewer: str
    status: str
    run_id: str = ""


@dataclass(frozen=True)
class DatabaseCheck:
    read: bool
    why_not: tuple = ()  # why it was not read
    integrity: str = ""
    records: tuple = ()

    @property
    def problems(self) -> tuple:
        """What is wrong with what was found, or why nothing was. A session that is only unconfirmed is not listed: it
        has no results file, which fails its reviewer already."""
        if not self.read:
            return (f"the database was not read: {'; '.join(self.why_not)}",)
        found = [] if self.integrity == "ok" else [f"the database failed its integrity check: {self.integrity}"]
        for record in self.records:
            who = f"{record.review} {record.stage} {record.reviewer!r}"
            if record.status == MISSING:
                found.append(f"{who}: the database has no record {record.run_id}")
            elif record.status == WRONG_REVIEW:
                found.append(f"{who}: record {record.run_id} is under another review ID")
        return tuple(found)


def _review_id_of(settings: object) -> object:
    try:
        data = json.loads(str(settings or "{}"))
    except ValueError:
        return None
    return data.get("review_id") if isinstance(data, dict) else None


def check_database(path: Path, notes: Iterable[SessionNote], doubts: Sequence[str], containers: Callable[[], tuple]) -> DatabaseCheck:
    """Reads the harness database, if it is safe to: no session left a doubt, and Docker lists no harness container, which
    also covers a driver session someone else is running. Then its integrity is checked and each session's record is looked
    for by the run id in its results file and by its review ID. Nothing is written, and a missing database is not made.

    ONE LIMIT: a container asked for just before its `docker` client was killed can appear after the listing (see
    `pi_driver.stop_client`)."""
    reasons = list(doubts)
    names, problem = containers()
    if names is None:
        reasons.append(problem)
    elif names:
        reasons.append(f"harness container(s) are still there, and one may be writing it: {', '.join(names)} "
                       "(check `docker ps -a`)")
    if reasons:
        return DatabaseCheck(False, tuple(reasons))
    path = Path(path)
    if not path.is_file():
        return DatabaseCheck(False, (f"there is no database at {path}",))
    integrity = ""
    try:
        # mode=rw: opened for what SQLite itself needs to do to a WAL database, and never created.
        with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)) as connection:
            integrity = "; ".join(str(row[0]) for row in connection.execute("PRAGMA integrity_check"))
            rows = dict(connection.execute("SELECT id, settings FROM runs"))
    except sqlite3.Error as exc:
        said = f" (integrity check: {integrity})" if integrity else ""
        return DatabaseCheck(False, (f"it cannot be read ({type(exc).__name__}: {exc}){said}",))
    records = []
    for note in notes:
        if not note.started:
            continue
        who = (note.review, note.stage, note.reviewer)
        if not note.run_ids:
            records.append(RecordCheck(*who, UNCONFIRMED))
        for run_id in note.run_ids:
            if run_id not in rows:
                status = MISSING
            elif note.review_id and _review_id_of(rows[run_id]) != note.review_id:
                status = WRONG_REVIEW
            else:
                status = RECORDED
            records.append(RecordCheck(*who, status, run_id))
    return DatabaseCheck(True, integrity=integrity, records=tuple(records))


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReviewRun:
    """How a run ended."""

    status: str  # COMPLETE, INCOMPLETE, STOPPED or COULD_NOT_START
    outcome: Optional[pipeline.PipelineOutcome]  # None when the pipeline gave none; the saved session files still hold what ran
    database: DatabaseCheck
    error: str = ""
    check_failures: tuple = ()  # the models that failed their check
    reasons: tuple = ()  # what is wrong besides the reviews: a model that may be left loaded, the database
    loaded_before: tuple = ()
    loaded_after: Optional[tuple] = None  # None when LM Studio could not be asked
    unloaded: tuple = ()
    left: dict = field(default_factory=dict)  # model -> why it is, or may be, loaded on the run's account
    sessions: tuple = ()  # the SessionNotes
    recovered: tuple = ()  # `orchestrator_recover.Recovered`: killed sessions added to the database from their records

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.status]


def final_status(status: str, left: dict, database: DatabaseCheck) -> tuple:
    """`(status, reasons)`. A run whose reviews are complete is incomplete all the same when it may have left a model
    loaded or its records cannot be vouched for, so that "complete" always means clean. Other statuses stay."""
    reasons = [f"{model} may be left loaded: {why}" for model, why in left.items()]
    reasons += list(database.problems)
    return (INCOMPLETE if status == COMPLETE and reasons else status), tuple(reasons)


def _close(driver: models.ModelDriver, tell: Callable[[str], None]) -> models.CloseReport:
    try:
        return driver.close()
    except Exception as exc:  # the run's own result must not be lost to this
        tell(f"closing the model driver failed ({type(exc).__name__}: {exc})")
        return models.CloseReport(left={model: "the model driver failed while closing" for model in sorted(driver.owned)})


def _recover(findings: Path, database: Path, base_url: str, checked: DatabaseCheck) -> tuple:
    """`(added, problems)`: the killed sessions' requests written to the database. Only when the database was read and
    is sound, which also means no container is left that could be writing it. A session left out is a problem of its own:
    nothing adds it later."""
    if not checked.read or checked.integrity != "ok":
        why = "the database was not read" if not checked.read else "the database is not sound"
        return (), tuple(f"{name}: its requests were not added to the database, because {why}"
                         for name in recovery.waiting(findings))
    try:
        return recovery.recover(findings, database, pi_driver.container_url(base_url))
    except Exception as exc:  # the run's own result must not be lost to this
        return (), (f"killed sessions were not added to the database ({type(exc).__name__}: {exc})",)


def _loaded_now(base_url: str, http: Optional[memory.Http]) -> Optional[tuple]:
    try:
        listed = memory.list_models(base_url, http or memory.urllib_http)
    except memory.InventoryError:
        return None
    return tuple(sorted(model for model, info in listed.items() if info.loaded))


def run_review(folder: Path, *, reviews: Sequence, reviewers_doc: dict, inventory: memory.Inventory, base_url: str,
               estimator: Callable, run_session: Callable, database: Path, containers: Callable[[], tuple],
               stop: threading.Event, tell: Callable[[str], None], max_running: int = 1,
               reader_for: Optional[Callable] = None, checker: Optional[Callable] = None,
               http: Optional[memory.Http] = None, supplied: Optional[Callable] = None) -> ReviewRun:
    """One whole run in `folder`: the pipeline with its model driver, which is closed however the run ends, then the
    database check. The state file says `running` until it ends. Everything it calls the model driver from is the
    calling thread, as the driver requires.

    An error is reported in what it returns, not raised, so that a report can still be written. It raises only when the
    state file cannot be written before anything starts, and for what is not an `Exception`."""
    folder = Path(folder)
    ledger = SessionLedger(run_session)
    before = tuple(sorted(inventory.loaded_before))
    write_state(folder, RUNNING, pid=os.getpid(), started=time.time(), loaded_before=list(before))
    outcome: Optional[pipeline.PipelineOutcome] = None
    error = ""
    check_failures: tuple = ()
    closed = models.CloseReport()
    try:
        driver = models.ModelDriver(inventory, base_url, record_path=folder / RECORD_FILE, estimator=estimator,
                                    checker=checker, stop=stop, http=http, on_event=tell)
        try:
            outcome = pipeline.run_pipeline(reviews, reviewers_doc, inventory.demand, driver, ledger,
                                            folder / FINDINGS_FOLDER, max_running=max_running, stop=stop, on_event=tell,
                                            reader_for=reader_for, supplied=supplied)
        finally:
            closed = _close(driver, tell)
    except models.CheckFailed as exc:
        error, check_failures = "model checks failed", tuple(exc.problems)
    except (models.DriverError, ValueError) as exc:
        error = str(exc)
    except Exception as exc:  # a fault in the harness itself: the report must still say what happened
        error = f"{type(exc).__name__}: {exc}"
        with contextlib.suppress(OSError, ValueError):
            traceback.print_exc()
    if outcome is not None:
        status, error = outcome.status, outcome.error
    else:
        status = INCOMPLETE if ledger.started_any else COULD_NOT_START
        tell(f"the run ended early: {error}")
    after = _loaded_now(base_url, http)
    checked = check_database(database, ledger.notes, ledger.doubts(), containers)
    recovered, not_added = _recover(folder / FINDINGS_FOLDER, database, base_url, checked)
    status, reasons = final_status(status, closed.left, checked)
    status = INCOMPLETE if status == COMPLETE and not_added else status
    reasons += not_added
    for item in recovered:
        tell(f"{item.review}: {item.stage} {item.reviewer!r}: {item.requests} request(s) added to the database from the "
             "relay's record")
    for reason in reasons:
        tell(reason)
    try:
        write_state(folder, status, ended=time.time(), error=error, reasons=list(reasons),
                    unloaded=list(closed.unloaded), left=dict(closed.left))
    except OSError as exc:
        tell(f"warning: could not save the run's state ({exc})")
    return ReviewRun(status, outcome, checked, error, check_failures, reasons, before, after, tuple(closed.unloaded),
                     dict(closed.left), ledger.notes, recovered)


# ---------------------------------------------------------------------------
# From outside a run: what a dead one left, and stopping a live one
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeadRun:
    folder: Path
    models: tuple = ()  # loaded now, and possibly left by this run
    problem: str = ""


def dead_runs(runs_dir: Path, loaded: Iterable[str]) -> list:
    """The runs under `runs_dir` that never reached an end and may have left one of the models in `loaded`. Only to be
    asked while holding the machine's lock, when no run is alive. It reports and changes nothing."""
    loaded = set(loaded)
    found = []
    try:
        folders = sorted(path for path in Path(runs_dir).iterdir() if (path / STATE_FILE).is_file())
    except FileNotFoundError:
        return found
    for folder in folders:
        if is_final(read_state(folder)):
            continue
        try:
            left = models.left_behind(folder / RECORD_FILE, loaded)
        except OSError as exc:
            found.append(DeadRun(folder, problem=f"its model record cannot be read ({exc})"))
            continue
        if left:
            found.append(DeadRun(folder, tuple(left)))
    return found


NO_RUN = "no run"
IN_PRECHECK = "precheck"
ENDED = "ended"


@dataclass(frozen=True)
class StopReport:
    result: str  # NO_RUN, IN_PRECHECK or ENDED
    folder: Optional[Path] = None
    state: Optional[dict] = None  # the stopped run's last state; not a final one when it ended without saying how
    another: Optional[Path] = None  # a run that was seen holding the lock afterwards. It was NOT asked to stop
    kind: str = RUN_KIND  # what was asked to stop: a run, or the judge of one that had ended


def stop_run(lock: MachineLock, tell: Callable[[str], None], *, poll: float = 0.5, remind: float = 30.0,
             sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> StopReport:
    """Asks the active run to stop and waits until it has let the lock go. It waits as long as that takes: a stop during a
    model load takes effect when the load returns.

    Only the run it finds first is ever asked. If another one is then seen holding the lock, it stops waiting and says so
    in `another`: nothing tells a run that started afterwards from one whose name a killed run left behind, and stopping a
    run nobody asked to stop is the worse mistake. In the second case `stop` has to be run again.

    With the lock held and no run named, a precheck is under way (or a run's own, before it has a folder), and there is
    nothing to ask yet."""
    if not lock.held():
        return StopReport(NO_RUN)
    target, kind = lock.active()  # before the request: a judge can end, and its name go, as soon as it is asked
    if target is None:
        return StopReport(IN_PRECHECK)

    try:
        request_stop(target)
    except OSError as exc:
        raise ControlError(f"cannot write the stop request into {target} ({exc})") from exc
    tell(f"asked the {kind} in {target} to stop; waiting for it to finish up")
    reminded = clock()
    another = None
    while lock.held():
        named = lock.active_run()
        if named is not None and named != target:
            another = named
            break
        if clock() - reminded >= remind:
            reminded = clock()
            tell("still waiting for the run to finish up (a model load cannot be interrupted)")
        sleep(poll)
    return StopReport(ENDED, target, read_state(target), another, kind)
