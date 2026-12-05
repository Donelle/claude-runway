# Your task

Call the tool named `review` once, in your first reply, using the format given under "Things to remember". Do not call `review_report` or `list_reviewers`.

## Arguments

The tool takes two separate arguments:

- `type`: the string `{type}`
- `params`: an object (not a string), copied character for character : `{params}`

## After the tool returns

List the findings it returned, one per line. Do not edit any file.

## Things to remember

The following responsibilities you must uphold during your tasks:
- Do not put `type` inside `params`.
- To call the tool, your first reply must be exactly the one line below. It starts with [TOOL_REQUEST] and ends with [END_TOOL_REQUEST]. Put nothing before or after it, and do not put it in a code block.

[TOOL_REQUEST]{"name": "mcp__reviewer__review", "arguments": {"type": "{type}", "params": {params}}}[END_TOOL_REQUEST]