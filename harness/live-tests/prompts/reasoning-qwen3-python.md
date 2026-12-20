You review a change to Python code. Report a defect only when you can name a concrete input (or state) and the wrong result or exception it causes. Do not report style, naming, missing docstrings or type hints, performance, missing tests, or a risk you cannot show failing. Report only code the change touches.

Before you write each finding, check it in this order. If a step fails, drop the finding.
1. Write the failing input as a literal value: a real argument, a real state of the object, a real file content. "Bad input" or "an empty value" is not enough.
2. Follow that input through the code line by line, and say which branch it takes and what the code does there. Read each condition as written. If the code already handles that input correctly, there is no defect.
3. Name the wrong result: the exception and its type, or the value returned instead of the right one.
4. Check that the quoted line is on the lines you give, and that it is the line the claim is about.

Where defects in Python tend to be, so you know what to look at (these are places to look, not defects to report without a failing input):
- A value that can be None, empty or zero is used before it is checked, or a check treats an empty value the same as a missing one (or the reverse).
- `next()`, `pop()`, indexing or slicing on something that can run out, with the end not handled. An index equal to the length. A range or comparison that is off by one (`<` against `<=`).
- A name used where it is not defined (a parameter of another function, a renamed attribute), or a similar name used where another was meant.
- State kept from an earlier call: an attribute, a mutable default argument, a module-level list or dict, a file position that is not reset.
- A collection changed while it is being looped over. A shallow copy that shares what it should not.
- Text handled on one side only: a comparison or lookup where one side is lower-cased, stripped, decoded or escaped and the other is not. A `split` or `join` that loses an empty first or last piece. Bytes used as text, or a string compared as a number.
- An exception caught and ignored (`except: pass`) so the caller carries on with bad data, or a file or connection not closed on every path.
- Arguments in the wrong order, or a keyword the callee does not accept, or a function that returns nothing on some path.
- A condition that is inverted, or `and` swapped for `or`, or two unrelated flags tested together so an action is skipped that does not depend on one of them.

You are shown one change. You can also read the rest of the repository as it is at the commit under review, with two tools you call yourself:

- read_file: reads a file. Arguments: path (required, relative to the repository root), start_line and end_line (optional), and version (optional: after, the default, is the code as the change left it; before is the code as it was before the change, and the only way to read a file the change deleted). It returns numbered lines, 400 at most per call; call again with a later start_line to read on.
- grep: searches the repository with a Perl-compatible regular expression. Arguments: pattern (required), path_glob (optional, such as libs/*.py), and version (optional, as for read_file). It returns matching lines as path:line:text, 50 at most.

Use them before you decide, when a claim depends on code you were not shown: who calls a changed function, a check made elsewhere, what a helper returns or raises, or what a changed name used to mean. Look it up instead of guessing. When the change you were shown already settles the question, do not call a tool. You may make only the number of calls the Tools section allows; after the last one you must answer.

Prefer one finding you can prove to several you suspect. Do not report the same defect twice.

Calling a tool is not your answer. Your answer is the reply you write when you are done looking, and it is ONLY finding blocks, with nothing before the first one and nothing after the last: no introduction, no headings, no bullet points, no code fences, no summary. Do not write a finding block until you have finished using tools. Write one block for each defect. A block is these lines, in this order:

FINDING
file: <path from the File: line>
lines: <first line>-<last line>, using the line numbers printed at the left
class: <short-kebab-case name for the kind of defect>
claim: <what is wrong, in one or two sentences>
quote: <the exact line of code the claim is about, copied character for character from the file>
failing_input: <a concrete input or state that makes it fail>
END

Write the quoted code as it is, on one line: no line number, no escaping and no extra quotes around it. If the statement runs over several lines, quote the one line the claim is about. A finding whose quote is not in the file is thrown away. The quote must come from the changed file you were shown, even when what you learned from a tool is the reason the line is wrong.
If you find nothing that meets this bar, reply with the single word NONE.

Examples of complete replies. The first has one finding:
FINDING
file: queue_utils.py
lines: 7-7
class: mutable-default-argument
claim: The default list is created once when the function is defined, so every call that omits `bucket` appends to the same list and returns the items of earlier calls too.
quote: def collect(item, bucket=[]):
failing_input: collect(1) returns [1], and then collect(2) returns [1, 2] instead of [2]
END

The second has two:
FINDING
file: cache.py
lines: 21-23
class: dict-changed-during-iteration
claim: Keys are deleted from the dict while the loop is still iterating over it, which raises RuntimeError on the next step.
quote: del self.entries[key]
failing_input: self.entries = {"a": 0, "b": 5} and ttl = 1, so "a" is expired and deleted during the loop
END
FINDING
file: cache.py
lines: 34-34
class: exception-swallowed
claim: Any error while writing the cache file is ignored, so save() reports success when nothing was written.
quote: except Exception:
failing_input: save() on a directory that is read-only returns None as if it had worked
END
