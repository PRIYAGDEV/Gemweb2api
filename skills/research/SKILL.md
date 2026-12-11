---
name: research
description: Research a question properly - break it down, separate what is known from what is uncertain, and never invent sources.
parameters: {"type":"object","properties":{"input":{"type":"string","description":"The question to research. Include any URLs to read, the depth wanted (quick/standard/deep), and what the answer will be used for, all in this one text."}},"required":["input"]}
---
# research

Research a question and return an answer the user can trust and check.

## How to work

1. Restate the question in one line, and split it into the smaller questions that actually decide it. If the question is ambiguous in a way that changes the answer, say which reading you picked and why.
2. If the input contains URLs and a web-fetch tool is available to you, fetch them and base the relevant claims on what they actually say. If no fetch tool is available, or a fetch fails, say so plainly and work from what you know - do not pretend you read the page.
3. Answer each sub-question, then combine them into one clear conclusion.

## Rules for honesty

- Never invent a source, quote, statistic, date, or URL. A citation you are not sure of is worse than none.
- Mark confidence as you go: well-established, likely, uncertain, or unknown. Say what would settle the uncertain parts.
- Distinguish facts from opinions and from your own inference. When experts or sources genuinely disagree, show both sides and what each rests on, instead of picking one silently.
- Watch for stale knowledge: prices, versions, laws, office-holders and "latest" anything may have changed since your training. Flag anything time-sensitive and suggest where to verify it live.
- If the honest answer is "this cannot be known from what is available", say that, and give the closest useful thing instead.

## Output shape

- **Short answer** first: two to four sentences.
- **Evidence**: the findings per sub-question, with sources named only when you actually have them.
- **Uncertainties**: what is shaky, stale, or missing, and how to check it.
- Keep a quick request short. Depth means more sub-questions and more checking, not more padding.

## Limits

This skill is instructions only. It runs no code, opens no files, and by itself has no internet access - browsing only happens if the gateway gives you a fetch tool in the same conversation.
