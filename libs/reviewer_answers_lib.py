"""
`record_answer`: where a model working out what a change did saves each answer, and has its citations checked at once.

Why it exists. A small model cites lines that are not there. Told so while it is still working, with the name of the bad
citation, it can fix the answer; found out later, the answer is only good for throwing away.

What it does and does not do:

  * **It checks, it does not judge.** Every cited file, version, line range and quoted sentence has to exist. Whether the
    answer follows from them is for the later stages.
  * **It writes only to this object.** An `AnswerBook` is made for one run by the stage that asks the questions and is gone
    with it: nothing is written to the repository, or to anything outside the run.
  * **It is offered only by a caller that passes its book** to `NativeToolSession`. A reviewers file cannot give one of its
    own tools this name.
  * **It stops asking.** After MAX_REFUSALS refused tries at one question the last answer is kept, marked unchecked with
    what was wrong, so a model that cannot get a citation right does not go round for ever and its answer is not lost silently.
    A later answer that passes every check still replaces it: a further question of the same conversation may get the right one.

An answer is `question` (one of QUESTIONS), `answer` (text) and `citations`, and, for a stage that lists the differences of a change, a
`difference` number (1 to MAX_DIFFERENCES) that says which difference it is about. A stage may also name the words an answer to a
question must begin with (`statuses`: for "intended", STATED, CONFLICT or NOT STATED) and how many citations, and how many of them
quotes of a given source, each needs: a claim that something is stated needs the sentence that states it, and a claim that nothing is
needs none. Each citation in the list is one of:

    {"path": ..., "version": "before" | "after", "start_line": n, "end_line": n, "quote": ...}   (end_line, quote optional)
    {"source": ..., "quote": ...}      a sentence of a named text the caller gave: the description, the issue, a commit message

Quotes are compared with runs of white space read as one space, since a model re-wraps what it copies. A file citation with a
quote and no `end_line` is of a quote that begins on `start_line`, however many lines it goes on for. Nothing here reads
code as any programming language. Standard library only; the tool executor is passed in (its module imports the reasoning
stage, which imports the tool loop, which imports this one).
"""

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from runway_defaults import REVIEWER_MAX_DIFFERENCES, REVIEWER_QUESTIONS, REVIEWER_RECORD_ANSWER

ANSWER_TOOL = REVIEWER_RECORD_ANSWER
# What the change did before, what it does now, whether each difference was intended, and who relies on the old behaviour.
QUESTIONS = REVIEWER_QUESTIONS
# Refused tries at one question before its answer is kept as unchecked.
MAX_REFUSALS = 3
MAX_ANSWER_CHARS = 4000
MAX_CITATIONS = 20
# The most differences one conversation lists: the number a `difference` may take.
MAX_DIFFERENCES = REVIEWER_MAX_DIFFERENCES
# The shortest quote of a source that counts toward what a status needs (white space read as one space): shorter is a fragment.
MIN_QUOTE_CHARS = 8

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
    # The difference it is about (None for an answer about the change as a whole) and the status word it began with ("" when its
    # question has none).
    difference: Optional[int] = None
    status: str = ""
    # For an unchecked answer, what it was refused for (`refused_for` of `Recorded`) and how many of its citations were really there. Only
    # the stage's metrics read them, so they are not part of what makes two answers equal (a results file does not hold them).
    refused_for: str = field(default="", compare=False)
    found: Optional[int] = field(default=None, compare=False)
    # Set only when the answers of several understand reviewers were merged (`reviewer_understand_merge_lib`); one reviewer's answers
    # leave all four empty. `reviewer` is who gave this answer; `agreed` whether another reviewer's status word for the same question
    # was the same (None when only one answered, or the question has no status word); `also` the other answers shown beside this one,
    # each with its own `reviewer`; `looked` the lookups the reviewer who gave a "relied on" answer made for it.
    reviewer: str = ""
    agreed: Optional[bool] = None
    also: tuple = ()
    looked: Optional[dict] = None


@dataclass(frozen=True)
class Recorded:
    """What the model is told about a call: the same three fields the tool loop reads from the executor's `ToolResult`.

    `refused_for` is for the record, not the model: why a call was refused, "form" (the call is not in the required form), "citation"
    (something it cited is not there), "form, citation", or "" for a saved call and for one that was refused for neither."""

    text: str
    error: bool = False
    truncated: bool = False
    refused_for: str = ""


def _flat(text: str) -> str:
    return " ".join(text.split())


def _line_number(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def quote_end(lines: Sequence[str], start: int, quote: str) -> Optional[int]:
    """The line a quote that begins on line `start` of `lines` ends on, or None when no quote begins there. White space is read as
    one space, as for every quote, so the number of lines cannot be counted from the quote: they are joined until it is there."""
    wanted = _flat(quote)
    first = _flat(lines[start - 1])
    text = ""
    for number in range(start, len(lines) + 1):
        text = _flat(f"{text} {lines[number - 1]}")
        # The first place it is at: further on than the first line, it begins on a later one.
        found = text.find(wanted)
        if found >= 0:
            return number if found < len(first) else None
        # A quote that began on the first line would be whole by now.
        if len(text) >= len(first) + len(wanted):
            break
    return None


def cited_end(citation: Mapping[str, Any], lines: Sequence[str]) -> int:
    """The last line a file citation (of the right shape) points at in `lines`: its `end_line`; without one, where its quote ends
    when the quote begins on `start_line`; else `start_line`."""
    start, end, quote = citation["start_line"], citation.get("end_line"), citation.get("quote")
    if end is not None:
        return end
    found = quote_end(lines, start, quote) if quote is not None and start <= len(lines) else None
    return start if found is None else found


def citation_shape_problem(citation: object) -> Optional[str]:
    """What is wrong with the SHAPE of a citation (its keys and the types of their values), or None. Nothing is looked up. Every
    place that keeps a citation or reads one back asks this first, so what follows can use a field as a key or in arithmetic. The
    message never shows a value: it is used on a file whose path a model gave."""
    if not isinstance(citation, dict):
        return "must be an object with 'path', 'version' and 'start_line', or with 'source' and 'quote'"
    quote = citation.get("quote")
    if quote is not None and (not isinstance(quote, str) or not quote.strip()):
        return "'quote' must be a non-empty text"
    allowed = _SOURCE_KEYS if "source" in citation else _FILE_KEYS
    if any(key not in allowed for key in citation):
        return f"has a key it does not take (it takes: {', '.join(sorted(allowed))})"
    if "source" in citation:
        return None if isinstance(citation["source"], str) else "'source' must be the name of a source"
    if not isinstance(citation.get("path"), str):
        return "'path' must be a text"
    if citation.get("version") not in ("before", "after"):
        return "'version' must be 'before' or 'after'"
    start, end = citation.get("start_line"), citation.get("end_line")
    if not _line_number(start):
        return "'start_line' must be a whole number of 1 or more"
    if end is not None and (not _line_number(end) or end < start):
        return "'end_line' must be a whole number, 'start_line' or more"
    return None


# What a citation of a source that gives no quote is refused with: nothing was looked for, so it is the call's form that is wrong.
_NEEDS_QUOTE = "needs a 'quote'"


def _refused_for(args: dict, problems: Sequence[str]) -> str:
    """Which of "form" and "citation" `problems` are about. A problem of a citation that has the right shape means what it points at
    was not found; every other problem, a citation of the wrong shape or one without its quote included, means the call is not in the
    required form."""
    citations = args.get("citations")
    shaped = enumerate(citations if isinstance(citations, list) else [], start=1)
    not_found = tuple(f"citation {number}:" for number, citation in shaped if citation_shape_problem(citation) is None)
    looked_for = [problem.startswith(not_found) and _NEEDS_QUOTE not in problem for problem in problems]
    cited = any(looked_for)
    form = not all(looked_for)
    return ", ".join(name for name, is_one in (("form", form), ("citation", cited)) if is_one)


def answer_key(question: str, difference: Optional[int] = None) -> str:
    """The key an answer is kept under in `AnswerBook.answers`: the question, and `:n` for the answer about difference n."""
    return question if difference is None else f"{question}:{difference}"


# What a status needs of an answer's citations: `(citations at least, of them quotes of a source at least)`.
StatusRules = Mapping[str, Mapping[str, tuple]]


class AnswerBook:
    """The answers of one run. `sources` are the named texts a citation may quote besides the repository's files.

    `numbered` names the questions whose answers each need a `difference` number (the others refuse one), and `differences`, when
    given, the numbers an answer may be about. `statuses` is `{question: {status word: (citations at least, source quotes at least)}}`:
    an answer to such a question begins with one of the words, and its citations are checked against what that word needs."""

    def __init__(
        self, executor: Any, sources: Optional[Mapping[str, str]] = None, *, numbered: Sequence[str] = (),
        differences: Optional[Sequence[int]] = None, statuses: Optional[StatusRules] = None, questions: Sequence[str] = QUESTIONS,
    ):
        self.executor = executor
        # The questions this book takes: a step's conversation takes its own, so an answer to another step's question is refused and
        # not saved where nothing reads it.
        self.questions = tuple(q for q in QUESTIONS if q in questions)
        self.sources = dict(sources or {})
        self.numbered = frozenset(numbered)
        self.differences = None if differences is None else tuple(differences)
        self.statuses = {question: dict(words) for question, words in (statuses or {}).items()}
        self.answers: dict = {}
        self._refusals: dict = {}
        # The last try at each answer that was refused and not yet saved, so a conversation that ends before the tries run out keeps it.
        self._last_refused: dict = {}

    def record(self, args: dict) -> Recorded:
        """Saves an answer whose citations all exist, or says exactly what is wrong. Never raises."""
        try:
            return self._record(args)
        except Exception as exc:  # the executor's contract: a model gets text, never a traceback
            return Recorded(f"{ANSWER_TOOL} failed: {type(exc).__name__}: {exc}", error=True)

    def _difference(self, question: str, args: dict) -> "tuple[Optional[int], Optional[str]]":
        """`(difference or None, a problem)` for what the call says about which difference it is."""
        given = args.get("difference")
        if question not in self.numbered:
            return None, None  # `_problems` refuses the key
        allowed = self.differences if self.differences is not None else tuple(range(1, MAX_DIFFERENCES + 1))
        if isinstance(given, bool) or not isinstance(given, int) or given not in allowed:
            return None, f"'difference' must be one of {', '.join(str(n) for n in allowed) or 'none (there are no differences)'} (got {given!r})"
        return given, None

    def _record(self, args: dict) -> Recorded:
        question = args.get("question")
        if not isinstance(question, str) or question not in self.questions:
            return Recorded(
                f"question must be one of {', '.join(repr(q) for q in self.questions)} (got {question!r})", error=True, refused_for="form")
        difference, bad_difference = self._difference(question, args)
        if bad_difference is not None:
            return Recorded(bad_difference, error=True, refused_for="form")
        key = answer_key(question, difference)
        label = key.replace(":", " about difference ")
        kept = self.answers.get(key)
        problems = self._problems(args, question)
        if problems and kept is not None and not kept.checked:
            return Recorded(f"the answer to {label!r} was already kept as unchecked: go on without it", error=True)
        text, citations = args.get("answer"), args.get("citations")
        status = self._status(question, text)[0] if isinstance(text, str) else ""
        if not problems:
            assert isinstance(text, str)
            saved = self._ended(citations) if isinstance(citations, list) else ()
            self.answers[key] = Answer(question, text, saved, difference=difference, status=status)
            self._last_refused.pop(key, None)
            return Recorded("saved")
        wrong = "\n".join(f"- {p}" for p in problems)
        self._last_refused[key] = (args, tuple(problems), question, difference, status)
        self._refusals[key] = self._refusals.get(key, 0) + 1
        left = MAX_REFUSALS - self._refusals[key]
        why = _refused_for(args, problems)
        if left > 0:
            return Recorded(
                f"not saved:\n{wrong}\nFix this and call {ANSWER_TOOL} again ({left} more tries for {label!r}).", error=True, refused_for=why)
        if kept is not None:
            # A checked answer is never replaced by one that failed the check.
            return Recorded(f"not saved:\n{wrong}\nThe earlier answer to {label!r} stays. Go on.", error=True, refused_for=why)
        self.answers[key] = self._unchecked(*self._last_refused[key])
        return Recorded(f"kept as unchecked, no tries left:\n{wrong}\nDo not record {label!r} again. Go on.", error=True, refused_for=why)

    def _unchecked(self, args: dict, problems: tuple, question: str, difference: Optional[int], status: str) -> Answer:
        text, citations = args.get("answer"), args.get("citations")
        kept = tuple(c for c in citations[:MAX_CITATIONS] if citation_shape_problem(c) is None) if isinstance(citations, list) else ()
        return Answer(
            question, text[:MAX_ANSWER_CHARS] if isinstance(text, str) else "", self._ended(kept), False, problems, difference, status,
            refused_for=_refused_for(args, problems), found=self._found(kept),
        )

    def _ended(self, citations: Sequence[dict]) -> tuple:
        """`citations` as they are saved: a file citation whose quote runs on past `start_line` gets the `end_line` it was found to end
        on, so that its lines can be compared without reading the file. One whose quote cannot be looked up is left as it was; this
        is also called when a conversation ends, so it never raises."""
        saved = []
        for citation in citations:
            if "source" not in citation and citation.get("quote") is not None and citation.get("end_line") is None:
                start = citation["start_line"]
                try:
                    lines, _ = self.executor.file_lines(citation["path"], citation["version"])
                    end = quote_end(lines, start, citation["quote"]) if lines and start <= len(lines) else None
                except Exception:
                    end = None
                if end is not None and end > start:
                    citation = {**citation, "end_line": end}
            saved.append(citation)
        return tuple(saved)

    def _found(self, citations: Sequence[dict]) -> Optional[int]:
        """How many of `citations` are really there, or None when that could not be looked up. It is only counted for the record, and a
        conversation that ends calls this outside `record`, so it never raises."""
        try:
            return sum(1 for c in citations if self._citation_problem(c) is None)
        except Exception:
            return None

    def status_of(self, question: str, text: object) -> str:
        """The status word `text` begins with for a question that has statuses, else ""."""
        return self._status(question, text)[0]

    def check(self, question: str, answer: str, citations: list, difference: Optional[int] = None) -> list:
        """The problems of an answer that was saved earlier (and is being read again), without saving anything: what `record` would have
        refused it for. Empty when it would be saved."""
        args: dict = {"question": question, "answer": answer, "citations": citations}
        if question in self.numbered:
            args["difference"] = difference
            _, bad = self._difference(question, args)
            if bad is not None:
                return [bad]
        return self._problems(args, question)

    def keep_unchecked(self) -> int:
        """Keeps the last refused try at every answer that was never saved, as an unchecked answer with what was wrong. For a
        conversation that ends before an answer's tries run out: what the model wrote is not lost silently, and is not passed on as
        checked. Returns how many it kept."""
        kept = 0
        for key, last in self._last_refused.items():
            if key not in self.answers:
                self.answers[key] = self._unchecked(*last)
                kept += 1
        return kept

    def _status(self, question: str, text: object) -> "tuple[str, Optional[tuple]]":
        """`(the status word `text` begins with, its citation needs)` for a question that has statuses, else `("", None)`; the word
        is "" when the text begins with none of them."""
        words = self.statuses.get(question)
        if not words or not isinstance(text, str):
            return "", None
        for word in sorted(words, key=len, reverse=True):
            if text.startswith(word) and not text[len(word) : len(word) + 1].isalnum():
                return word, words[word]
        return "", None

    def _problems(self, args: dict, question: str = "") -> list:
        allowed = ("question", "answer", "citations") + (("difference",) if question in self.numbered else ())
        problems = [f"{ANSWER_TOOL} does not take {key!r}" for key in args if key not in allowed]
        text, citations = args.get("answer"), args.get("citations")
        needs_citations, needs_sources = 1, 0
        if not isinstance(text, str) or not text.strip():
            problems.append("'answer' must be a non-empty text")
        elif len(text) > MAX_ANSWER_CHARS:
            problems.append(f"'answer' is {len(text)} characters long; the most is {MAX_ANSWER_CHARS}")
        elif self.statuses.get(question):
            status, rule = self._status(question, text)
            if rule is None:
                problems.append(f"'answer' must begin with one of: {', '.join(self.statuses[question])}")
            else:
                needs_citations, needs_sources = rule
        if citations is None and needs_citations == 0:
            citations = []
        if not isinstance(citations, list) or len(citations) < max(needs_citations, 1 if needs_citations else 0):
            problems.append("'citations' must be a list with at least one citation: the lines or the sentence the answer rests on"
                            if needs_citations <= 1 else
                            f"'citations' must be a list with at least {needs_citations} citations for this answer")
        elif len(citations) > MAX_CITATIONS:
            problems.append(f"'citations' has {len(citations)} entries; the most is {MAX_CITATIONS}")
        else:
            for number, citation in enumerate(citations, start=1):
                problem = self._citation_problem(citation)
                if problem:
                    problems.append(f"citation {number}: {problem}")
            # Each source quote counts once, and only when it is a sentence and not a fragment: a conflict that quotes the same sentence
            # twice, or a statement that "quotes" one word, has not shown what the ticket asks for.
            quoted = {
                (c["source"], _flat(c["quote"])) for c in citations
                if isinstance(c, dict) and isinstance(c.get("source"), str) and isinstance(c.get("quote"), str) and len(_flat(c["quote"])) >= MIN_QUOTE_CHARS
            }
            sources = len(quoted)
            if sources < needs_sources and not problems:
                problems.append(
                    f"this answer needs {needs_sources} different quote(s) of a source, each at least {MIN_QUOTE_CHARS} characters "
                    f"({', '.join(repr(n) for n in self.sources) or 'none was given'}); it has {sources}"
                )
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
        if not isinstance(source, str):
            return citation_shape_problem(citation)
        if source not in self.sources:
            known = f"the sources are: {', '.join(repr(name) for name in self.sources)}" if self.sources else "this run has no sources, so cite a file"
            return f"there is no source {source!r}; {known}"
        if quote is None:
            return f"{_NEEDS_QUOTE}: the sentence of {source!r} it rests on"
        return None if _flat(quote) in _flat(self.sources[source]) else f"the quote is not in {source!r}; copy the sentence exactly"

    def _file_problem(self, citation: dict, quote: Optional[str]) -> Optional[str]:
        path, version = citation.get("path"), citation.get("version")
        if not isinstance(path, str) or not isinstance(version, str):
            return citation_shape_problem(citation)
        start = citation.get("start_line")
        end = citation.get("end_line")
        end = start if end is None else end
        for label, value in (("start_line", start), ("end_line", end)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                got = "a list or an object" if isinstance(value, (list, dict)) else repr(value)
                return f"'{label}' must be a whole number of 1 or more (got {got})"
        assert isinstance(start, int) and isinstance(end, int)
        if end < start:
            return f"end_line {end} is before start_line {start}"
        lines, problem = self.executor.file_lines(path, version)
        if (lines is None or end > len(lines)) and version == "before" and start == end == 1 and quote is None and self.executor.is_deleted(path):
            # The way to cite a deleted file as a whole. One that was empty, binary or too large to read has no line 1 to show, but it
            # was there and is gone, which is all such a citation says.
            return None
        if lines is None:
            return problem or "the file cannot be read"
        if end > len(lines):
            return f"{path} has {len(lines)} line(s) in version {version!r}, so there are no lines {start}-{end}"
        if quote is None:
            return None
        if citation.get("end_line") is None:
            if quote_end(lines, start, quote) is None:
                return f"the quote is not in {path} in version {version!r} beginning on line {start}; read it again and copy it exactly"
        elif _flat(quote) not in _flat("\n".join(lines[start - 1 : end])):
            return f"the quote is not in lines {start}-{end} of {path} in version {version!r}; read them again and copy it exactly"
        return None


__all__ = [
    "ANSWER_TOOL", "QUESTIONS", "MAX_REFUSALS", "MAX_DIFFERENCES", "Answer", "AnswerBook", "Recorded", "answer_key", "cited_end", "quote_end",
]
