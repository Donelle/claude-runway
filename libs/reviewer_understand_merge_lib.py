"""
Merges what two `understand` reviewers each understood of one change into one result.

Why it exists. A weak model's wrong answer would otherwise reach the later stages unchallenged, and one model's failure would
cost the whole understanding. Each reviewer runs the whole stage on its own (`reviewer_understand_lib`), so the merge works on
finished results: the review tool calls it on what it just ran, and the harness, which runs every reviewer in a session of its
own, on what the sessions saved.

The rules, all from paths, line numbers and the status words; no model is asked and no code is read as any language:

  * **Groups.** The grouping kept is that of the first reviewer that understood any group (the reviewers come in the reviewers
    file's order). The two may split the files differently, so another reviewer's `before` answer goes to every kept group that
    shares a file with the group it was given for.
  * **The same difference** is one whose `now` answers, from the two reviewers, cite overlapping lines of the same file and
    version. Matched one to one, the pair sharing the most lines first.
  * **A difference only one gave** is kept. It is marked disputed when another reviewer understood the files it cites and did
    not give it; a reviewer that failed there gave no second opinion, so it is not marked.
  * **Two answers to one question.** A checked answer wins over an unchecked one; two checked (or two unchecked) answers are
    both shown. An unchecked `before` stays when it is about a file of the group that no checked one is about. Status words that
    differ are a disagreement. `before` and `now` have no status word, so nothing says whether two of them agree.
  * **A failed group** of one reviewer gives nothing. A group is failed only when no reviewer understood any of its files.

Standard library only, apart from the sibling libs.
"""

from dataclasses import dataclass, replace
from typing import Optional, Sequence

from reviewer_answers_lib import Answer
from reviewer_understand_lib import INTENDED, NOW, RELIED_ON, DifferenceEntry, GroupResult, UnderstandingReview

_NUMBERED = (NOW, INTENDED, RELIED_ON)


@dataclass
class _Difference:
    """One difference while merging: the answers of each reviewer that gave it, and the kept group it belongs to."""

    group: int  # the position of its group among the kept ones
    given_by: list
    answers: dict  # step -> [Answer], each already stamped with its reviewer
    files: frozenset  # the files of the group each giver found it in: what stands for it when it cites no changed file
    origins: list  # (reviewer, group) for each group it was given in


def _cited_lines(answers: Sequence[Answer]) -> dict:
    """`{(path, version): [(start, end)]}` of the file citations of `answers`. A quote with no `end_line` ends as many lines on as it
    holds line breaks: the file is not read here."""
    lines: dict = {}
    for answer in answers:
        for citation in answer.citations:
            path, version, start = citation.get("path"), citation.get("version"), citation.get("start_line")
            if not isinstance(path, str) or not isinstance(start, int):
                continue
            end = citation.get("end_line")
            if not isinstance(end, int):
                end = start + str(citation.get("quote") or "").strip().count("\n")
            lines.setdefault((path, version), []).append((start, max(start, end)))
    for key, ranges in lines.items():
        # Joined, so that a line two citations hold is counted once.
        joined: list = []
        for start, end in sorted(ranges):
            if joined and start <= joined[-1][1] + 1:
                joined[-1] = (joined[-1][0], max(joined[-1][1], end))
            else:
                joined.append((start, end))
        lines[key] = joined
    return lines


def _shared_lines(one: dict, other: dict) -> int:
    return sum(
        max(0, min(end, other_end) - max(start, other_start) + 1)
        for key, ranges in one.items()
        for start, end in ranges
        for other_start, other_end in other.get(key, ())
    )


def _joined(answers: Sequence[Answer]) -> Optional[Answer]:
    """The answers to one question as one: the checked ones when any is checked, else all of them, the first holding the others. Each
    says whether the status words of all the reviewers that answered, the ones left out included, were the same."""
    if not answers:
        return None
    shown = [a for a in answers if a.checked] or list(answers)
    words = {a.status for a in answers}
    agreed = len(words) == 1 if len({a.reviewer for a in answers}) > 1 and "" not in words else None
    first, *others = [replace(a, agreed=agreed, also=()) for a in shown]
    return replace(first, also=tuple(others))


def _joined_befores(befores: Sequence[tuple]) -> Optional[Answer]:
    """The `before` answers of one kept group as one, from `(answer, the files of the kept group it is about)`. With different
    groupings a checked answer may be about some of the files only, so it replaces an unchecked one only where it covers the same files.
    With no status word there is no agreement to state."""
    checked = {path for answer, files in befores if answer.checked for path in files}
    shown = [replace(answer, also=()) for answer, files in befores if answer.checked or not files <= checked]
    return replace(shown[0], also=tuple(shown[1:])) if shown else None


def _stamp(answer: Answer, reviewer: str, group: GroupResult) -> Answer:
    looked = dict(group.lookups.get(RELIED_ON) or {}) if answer.question == RELIED_ON else None
    return replace(answer, reviewer=reviewer, looked=looked)


def _difference(position: int, reviewer: str, group: GroupResult, entry: DifferenceEntry) -> _Difference:
    answers = {
        step: [_stamp(answer, reviewer, group)] if (answer := getattr(entry, step)) is not None else [] for step in _NUMBERED
    }
    return _Difference(position, [reviewer], answers, frozenset(group.files), [(reviewer, group)])


def _home(kept: Sequence[GroupResult], answers: Sequence[Answer], group: GroupResult) -> int:
    """The kept group another reviewer's difference belongs to: the one holding the most of the files it cites, then the most files
    of the group it came from, then the first."""
    cited = {path for path, _version in _cited_lines(answers)}
    return max(range(len(kept)), key=lambda i: (len(cited & set(kept[i].files)), len(set(group.files) & set(kept[i].files)), -i))


def _add_differences(differences: list, kept: Sequence[GroupResult], reviewer: str, groups: Sequence[GroupResult]) -> None:
    """Adds one more reviewer's differences to `differences`: onto the one each matches, else as its own."""
    new = [(group, entry) for group in groups for entry in group.differences]
    mine = [_cited_lines([entry.now] if entry.now is not None else []) for _group, entry in new]
    theirs = [_cited_lines(difference.answers[NOW]) for difference in differences]
    pairs = sorted(
        (-shared, old, index)
        for old, lines in enumerate(theirs)
        for index, other in enumerate(mine)
        if (shared := _shared_lines(lines, other))
    )
    matched: dict = {}
    for _shared, old, index in pairs:
        if index not in matched and old not in matched.values():
            matched[index] = old
    for index, (group, entry) in enumerate(new):
        if index in matched:
            difference = differences[matched[index]]
            difference.given_by.append(reviewer)
            difference.files |= frozenset(group.files)
            difference.origins.append((reviewer, group))
            for step in _NUMBERED:
                if (answer := getattr(entry, step)) is not None:
                    difference.answers[step].append(_stamp(answer, reviewer, group))
        else:
            home = _home(kept, [entry.now] if entry.now is not None else [], group)
            differences.append(_difference(home, reviewer, group, entry))


def _disputed(difference: _Difference, understood: dict, changed: frozenset) -> bool:
    """Whether a reviewer that did not give `difference` understood every changed file it cites (its group's files when it cites
    none): only then is its silence a second opinion."""
    cited = frozenset(path for path, _version in _cited_lines(difference.answers[NOW])) & changed or difference.files
    return any(reviewer not in difference.given_by and cited <= files for reviewer, files in understood.items())


def _merged_entry(number: int, difference: _Difference, understood: dict, changed: frozenset) -> DifferenceEntry:
    joined = {step: _joined(difference.answers[step]) for step in _NUMBERED}
    for step, answer in joined.items():
        if answer is not None:  # every label comes from the entry, so each answer carries the entry's new number
            joined[step] = replace(answer, difference=number, also=tuple(replace(a, difference=number) for a in answer.also))
    return DifferenceEntry(
        number, joined[NOW], joined[INTENDED], joined[RELIED_ON], given_by=tuple(difference.given_by),
        disputed=_disputed(difference, understood, changed),
    )


def _unique(items) -> list:
    return list(dict.fromkeys(items))


def named_problem(reviewer: str, problem: str) -> str:
    """`problem` with the reviewer that had it. One about a group says that its numbers are the reviewer's own: the merged list has
    other groups and numbers its differences again."""
    prefix = f"reviewer {reviewer!r}"
    if problem.startswith(prefix):
        return problem
    return f"{prefix} (its own numbering): {problem}" if problem.startswith("group ") else f"{prefix}: {problem}"


def _summed(groups: Sequence[GroupResult]) -> dict:
    total: dict = {}
    for group in groups:
        for step, counts in group.lookups.items():
            into = total.setdefault(step, {})
            for tool, times in counts.items():
                into[tool] = into.get(tool, 0) + times
    return total


def merge_understandings(reviews: Sequence[UnderstandingReview]) -> UnderstandingReview:
    """What `reviews`, one for each understand reviewer in the reviewers file's order, understood together. A reviewer that failed
    altogether is a review with no groups and its problem."""
    names = tuple(review.reviewer for review in reviews)
    merged = UnderstandingReview(
        reviewer=", ".join(names), reviewers=names,
        problems=_unique(named_problem(review.reviewer, p) for review in reviews for p in review.problems),
        warnings=_unique(w for review in reviews for w in review.warnings),
    )
    frame = next((review for review in reviews if not review.failed), None) or next((review for review in reviews if review.groups), None)
    if frame is None:
        return merged
    kept = list(frame.groups)
    covered = {path for group in kept for path in group.files}
    for review in reviews:
        # The same change is split by each reviewer, so every file is already there; a group of files that is not is kept as its own.
        for group in review.groups:
            if not covered & set(group.files):
                kept.append(GroupResult(number=max(g.number for g in kept) + 1, files=group.files, failed=True))
                covered |= set(group.files)
    good = {review.reviewer: [g for g in review.groups if not g.failed] for review in reviews}
    understood = {name: frozenset(path for group in groups for path in group.files) for name, groups in good.items()}
    changed = frozenset(covered)

    differences: list = []
    for position, group in enumerate(frame.groups):
        if not group.failed:
            differences.extend(_difference(position, frame.reviewer, group, entry) for entry in group.differences)
    for review in reviews:
        if review is not frame:
            _add_differences(differences, kept, review.reviewer, good[review.reviewer])

    for position, group in enumerate(kept):
        here = [d for d in differences if d.group == position]
        files = set(group.files)
        beside = [(review.reviewer, other) for review in reviews for other in review.groups if files & set(other.files)]
        # The groups that have something to say about this one: those sharing a file with it, and those a difference here came from.
        overlapping = [(name, other) for name, other in beside if not other.failed]
        origins = [origin for d in here for origin in d.origins]
        sources = list({id(other): (name, other) for name, other in (*overlapping, *origins)}.values())
        befores = [(_stamp(other.before, name, other), files & set(other.files)) for name, other in overlapping if other.before is not None]
        merged.groups.append(GroupResult(
            number=group.number,
            files=group.files,
            before=_joined_befores(befores),
            differences=[_merged_entry(n, d, understood, changed) for n, d in enumerate(here, start=1)],
            problems=_unique(named_problem(name, problem) for name, other in beside for problem in other.problems),
            failed=not sources,
            lookups=_summed([other for _name, other in sources]),
            found=_unique(at for _name, other in sources for at in other.found),
        ))
    return merged


__all__ = ["merge_understandings", "named_problem"]
