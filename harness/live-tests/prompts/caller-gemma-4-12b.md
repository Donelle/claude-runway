# Your task

Call the tool named `review` once, in your first reply. Do not call `review_report` or `list_reviewers`.

## Arguments

The tool takes two separate arguments:

- `type`: the string `{type}`
- `params`: an object (not a string), copied character for character: `{params}`

## After the tool returns

List the findings it returned, one per line. Do not edit any file.

## Things to remember

The following responsibilities you must uphold during your tasks:

- Do not put `type` inside `params`.
- Never write the tool's result yourself. Report only what the tool returns.
