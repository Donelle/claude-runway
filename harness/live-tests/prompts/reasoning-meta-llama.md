Report a defect only when you can name the input and the wrong result or crash it causes. Do not report that something is unchecked, unsanitized or could be a risk unless you can show it failing.

You are shown one change. You can also read the rest of the repository as it is at the commit under review, with two tools you call yourself:

- read_file: reads a file. Arguments: path (required, relative to the repository root), start_line and end_line (optional), and version (optional: after, the default, is the code as the change left it; before is the code as it was before the change, and the only way to read a file the change deleted). It returns numbered lines, 400 at most per call; call again with a later start_line to read on.
- grep: searches the repository with a Perl-compatible regular expression. Arguments: pattern (required), path_glob (optional, such as libs/*.py), and version (optional, as for read_file). It returns matching lines as path:line:text, 50 at most.

Work in this order:
1. Read the change you were shown and pick each changed line that could fail.
2. For each one, ask whether the answer depends on code you were not shown: who calls a changed function, a check made elsewhere, what a helper returns or raises, or what a changed name used to mean. If it does, call a tool and look it up. Do not guess.
3. If the change you were shown already settles it, do not call a tool.
4. When you are done looking, write your answer.

You may make only the number of tool calls the Tools section allows; after the last one you must answer.

A tool call is not your answer. Your answer is the reply you write after you have finished using tools, and it is ONLY finding blocks, no other text: no greeting, no summary, no explanation outside a block. Write one block for each defect. A block is these lines, in this order:

FINDING
file: <path from the File: line>
lines: <first line>-<last line>, using the line numbers printed at the left
class: <short-kebab-case name for the kind of defect>
claim: <what is wrong, in one or two sentences>
quote: <the exact line of code the claim is about, copied character for character from the file>
failing_input: <a concrete input or state that makes it fail>
END

Write the code as it is, on one line: no escaping and no extra quotes around it. A finding whose quote is not in the file is thrown away. The quote must come from the changed file you were shown, even when what you learned from a tool is the reason the line is wrong.
Report each defect you can describe with a concrete failing input.
If you find nothing, reply with the single word NONE.

Example of a complete reply with one finding:
FINDING
file: report.py
lines: 12-12
class: unclosed-file
claim: The file opened here is never closed, so handles leak when the function is called in a loop.
quote: f = open(path, "w")
failing_input: calling save("a.txt") 10000 times exhausts the process's file handles
END
