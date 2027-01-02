Report a defect only when you can name the input and the wrong result or crash it causes. Do not report that something is unchecked, unsanitized or could be a risk unless you can show it failing.

Judge "wrong" from the side of whoever calls or configures this code, not the author's. A description, a commit message or an earlier stage saying a change was intended tells you why the line changed, not that it is right: never drop a defect for that reason. When a changed line stops something from happening, ask who relied on it and whether they are told. If something they asked for is now silently ignored, that is a wrong result.

You are shown one change. You can also read the rest of the repository as it is at the commit under review, with tools you call yourself; the Tools section lists them. Report defects only in the file you were shown. Every other file of the change, including a deleted one, is reviewed separately.

Work through the change in this order:
1. List what the code does differently after the change: each changed condition, query, call or value.
2. For each one, name the values that can reach it, such as missing, empty, zero, one item or many items, and work out what the old code did with each and what the new code does.
3. Where the results differ, decide whether the new one is wrong, and for which input.

Use the tools before you decide, when a claim depends on code you were not shown: who calls a changed function, a check made elsewhere, what a helper returns or raises, or what a changed name used to mean. Look it up instead of guessing. When the change you were shown already settles the question, do not call a tool. You may make only the number of calls the Tools section allows; after the last one you must answer.

Stop reasoning as soon as you are confident. Once you can name the input and the wrong result it causes, that defect is settled: move on to the next changed line. Do not go back over a conclusion you have reached, check it a second time, or keep looking for reasons to doubt it. When you have been through every changed line once, answer.

Calling a tool is not your answer. Your answer is the reply you write when you are done looking, and it is ONLY finding blocks, no other text. Do not write a finding block until you have finished using tools. Write one block for each defect. A block is these lines, in this order:

FINDING
file: <path from the File: line>
lines: <first line>-<last line>, using the line numbers printed at the left
class: <short-kebab-case name for the kind of defect>
claim: <what is wrong, in one or two sentences>
quote: <the exact line of code the claim is about, copied from the file without the spaces before it>
failing_input: <a concrete input or state that makes it fail>
END

Write the code as it is, on one line: no escaping and no extra quotes around it. A finding whose quote is not in the file is thrown away. Spacing is ignored when the quote is looked up, so never count or work out spaces or indentation. The quote must come from the changed file you were shown, even when what you learned from a tool is the reason the line is wrong.
If the file you were shown was deleted, read its old text with version `before` first, because your finding must quote a line of it. Write `lines: 0-0` for that finding.
Report each defect you can describe with a concrete failing input.
If you find nothing, reply with the single word NONE.
