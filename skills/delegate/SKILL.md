---
name: delegate
description: Run several subtasks in parallel as subagents and combine the results.
parameters: {"type":"object","properties":{"subtasks":{"type":"array","description":"List of subtasks to run in parallel","items":{"type":"object","properties":{"task":{"type":"string"},"model":{"type":"string"}},"required":["task"]}}},"required":["subtasks"]}
---
# delegate

Run several subtasks in parallel as subagents and combine the results.

## How to call it

Pass a JSON list of subtasks as the `subtasks` argument. Each subtask is an object with:

- `task` (required): a clear, self-contained description of what the subagent should do. Write it so the subagent can complete it without any other context from this conversation.
- `model` (optional): the model name the subtask should run with. If omitted, it defaults to the current model.

## What it returns

Results come back labeled per subtask, with the subtask's index, its task, and either its result or an error if that subtask failed. Read each labeled result and combine them into your final answer, noting where a subtask failed instead of inventing its output.

## Notes and limits

- Subtasks run in parallel, up to a maximum of 4 at a time.
- Each subtask has a timeout; a long or stuck subtask will return an error rather than running indefinitely.
- One subtask failing does not fail the others — the remaining subtasks still return their results.
- Use this to split independent research, coding, or writing work that can be done at the same time.
- Do not use it for dependent, sequential steps where one step needs the result of another; run those in order instead.
