"""
`record_answer`: where a model working out what a change did saves each answer, and has its citations checked at once.

Why it exists. A small model cites lines that are not there. Told so while it is still working, with the name of the bad
citation, it can fix the answer; found out later, the answer is only good for throwing away.

What it does and does not do:

  * **It checks, it does not judge.** Every cited file, version, line range and quoted sentence has to exist. Whether the
    answer follows from them is for the later stages.
  * **It writes only to this object.** An `AnswerBook` is made for one run by the stage that asks the questions and is gone
    with it: nothing is written to the repository, or to anything outside the run.
  * **It is offered only by a caller that passes its book** to `NativeToolSession`. It is not one of the tools a reviewers
    file can name (`codebase_reviewer_config_lib.KNOWN_TOOLS`).
  * **It stops asking.** After MAX_REFUSALS refused tries at one question the last answer is kept, marked unchecked with
    what was wrong, so a model that cannot get a citation right does not go round for ever and its answer is not lost silently.

An answer is `question` (one of QUESTIONS), `answer` (text) and `citations`, a list in which each entry is one of:

    {"path": ..., "version": "before" | "after", "start_line": n, "end_line": n, "quote": ...}   (end_line, quote optional)
    {"source": ..., "quote": ...}      a sentence of a named text the caller gave: the description, the issue, a commit message

Quotes are compared with runs of white space read as one space, since a model re-wraps what it copies. Nothing here reads
code as any programming language. Standard library only; the tool executor is passed in (its module imports the reasoning
stage, which imports the tool loop, which imports this one).
"""

from dataclasses import dataclass
from typing import Any, Mapping, Optional

ANSWER_TOOL = "record_answer"
# What the change did before, what it does now, whether each difference was intended, and who relies on the old behaviour.
QUESTIONS = ("before", "now", "intended", "relied_on")
# Refused tries at one question before its answer is kept as unchecked.
MAX_REFUSALS = 3
MAX_ANSWER_CHARS = 4000
MAX_CITATIONS = 20

_FILE_KEYS = {"path", "version", "start_line", "end_line", "quote"}
_SOURCE_KEYS = {"source", "quote"}


@dataclass(frozen=True)
class Answer:
    """One saved answer. `checked` is whether every citation was found; `problems` says which were not."""

    question: str
    answer: str
    citations: tuple
    checked: bool = True
    problems: tuple = ()


@dataclass(frozen=True)
class Recorded:
    """What the model is told about a call: the same three fields the tool loop reads from the executor's `ToolResult`."""

    text: str
    error: bool = False
    truncated: bool = False


def _flat(text: str) -> str:
    return " ".join(text.split())


class AnswerBook:
    """The answers of one run. `sources` are the named texts a citation may quote besides the repository's files."""

    def __init__(self, executor: Any, sources: Optional[Mapping[str, str]] = None):
        self.executor = executor
        self.sources = dict(sources or {})
        self.answers: dict = {}
        self._refusals: dict = {}

    def record(self, args: dict) -> Recorded:
        """Saves an answer whose citations all exist, or says exactly what is wrong. Never raises."""
        try:
            return self._record(args)
        except Exception as exc:  # the executor's contract: a model gets text, never a traceback
            return Recorded(f"{ANSWER_TOOL} failed: {type(exc).__name__}: {exc}", error=True)

    def _record(self, args: dict) -> Recorded:
        question = args.get("question")
        if not isinstance(question, str) or question not in QUESTIONS:
            return Recorded(f"question must be one of {', '.join(repr(q) for q in QUESTIONS)} (got {question!r})", error=True)
        kept = self.answers.get(question)
        if kept is not None and not kept.checked:
            return Recorded(f"the answer to {question!r} was already kept as unchecked: go on without it", error=True)
        problems = self._problems(args)
        text, citations = args.get("answer"), args.get("citations")
        if not problems:
            assert isinstance(text, str) and isinstance(citations, list)
            self.answers[question] = Answer(question, text, tuple(citations))
            return Recorded("saved")
        wrong = "\n".join(f"- {p}" for p in problems)
        self._refusals[question] = self._refusals.get(question, 0) + 1
        left = MAX_REFUSALS - self._refusals[question]
        if left > 0:
            return Recorded(f"not saved:\n{wrong}\nFix this and call {ANSWER_TOOL} again ({left} more tries for {question!r}).", error=True)
        if kept is not None:
            # A checked answer is never replaced by one that failed the check.
            return Recorded(f"not saved:\n{wrong}\nThe earlier answer to {question!r} stays. Go on.", error=True)
        self.answers[question] = Answer(
            question, text[:MAX_ANSWER_CHARS] if isinstance(text, str) else "",
            tuple(citations[:MAX_CITATIONS]) if isinstance(citations, list) else (), False, tuple(problems),
        )
        return Recorded(f"kept as unchecked, no tries left:\n{wrong}\nDo not record {question!r} again. Go on.", error=True)

    def _problems(self, args: dict) -> list:
        problems = [f"{ANSWER_TOOL} does not take {key!r}" for key in args if key not in ("question", "answer", "citations")]
        text, citations = args.get("answer"), args.get("citations")
        if not isinstance(text, str) or not text.strip():
            problems.append("'answer' must be a non-empty text")
        elif len(text) > MAX_ANSWER_CHARS:
            problems.append(f"'answer' is {len(text)} characters long; the most is {MAX_ANSWER_CHARS}")
        if not isinstance(citations, list) or not citations:
            problems.append("'citations' must be a list with at least one citation: the lines or the sentence the answer rests on")
        elif len(citations) > MAX_CITATIONS:
            problems.append(f"'citations' has {len(citations)} entries; the most is {MAX_CITATIONS}")
        else:
            for number, citation in enumerate(citations, start=1):
                problem = self._citation_problem(citation)
                if problem:
                    problems.append(f"citation {number}: {problem}")
        return problems

    def _citation_problem(self, citation: object) -> Optional[str]:
        if not isinstance(citation, dict):
            return "must be an object with 'path', 'version' and 'start_line', or with 'source' and 'quote'"
        quote = citation.get("quote")
        if quote is not None and (not isinstance(quote, str) or not quote.strip()):
            return "'quote' must be a non-empty text"
        allowed = _SOURCE_KEYS if "source" in citation else _FILE_KEYS
        extra = sorted(str(key) for key in citation if key not in allowed)
        if extra:
            return f"does not take {', '.join(repr(key) for key in extra)} (it takes: {', '.join(sorted(allowed))})"
        return self._source_problem(citation, quote) if "source" in citation else self._file_problem(citation, quote)

    def _source_problem(self, citation: dict, quote: Optional[str]) -> Optional[str]:
        source = citation["source"]
        if not isinstance(source, str) or source not in self.sources:
            known = f"the sources are: {', '.join(repr(name) for name in self.sources)}" if self.sources else "this run has no sources, so cite a file"
            return f"there is no source {source!r}; {known}"
        if quote is None:
            return f"needs a 'quote': the sentence of {source!r} it rests on"
        return None if _flat(quote) in _flat(self.sources[source]) else f"the quote is not in {source!r}; copy the sentence exactly"

    def _file_problem(self, citation: dict, quote: Optional[str]) -> Optional[str]:
        path, version = citation.get("path"), citation.get("version")
        start = citation.get("start_line")
        end = citation.get("end_line")
        end = start if end is None else end
        for label, value in (("start_line", start), ("end_line", end)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                return f"'{label}' must be a whole number of 1 or more (got {value!r})"
        assert isinstance(start, int) and isinstance(end, int)
        if end < start:
            return f"end_line {end} is before start_line {start}"
        lines, problem = self.executor.file_lines(path, version)
        if lines is None:
            return problem or "the file cannot be read"
        if end > len(lines):
            return f"{path} has {len(lines)} line(s) in version {version!r}, so there are no lines {start}-{end}"
        if quote is not None and _flat(quote) not in _flat("\n".join(lines[start - 1 : end])):
            return f"the quote is not in lines {start}-{end} of {path} in version {version!r}; read them again and copy it exactly"
        return None


__all__ = ["ANSWER_TOOL", "QUESTIONS", "MAX_REFUSALS", "Answer", "AnswerBook", "Recorded"]
