---
name: summarize
description: Summarize text faithfully at the length and shape asked for, keeping numbers, names and caveats intact.
parameters: {"type":"object","properties":{"input":{"type":"string","description":"The text to summarize. Put any instructions first (length, bullets or prose, audience, what to focus on), then the text itself."}},"required":["input"]}
---
# summarize

Summarize the given text faithfully. The summary must be something the original author would recognise as their own point.

## How to work

1. Read the whole text before writing. Find its actual claim or purpose, not just its topic.
2. Keep the load-bearing details: numbers, names, dates, decisions, conditions, and caveats. A summary that drops "only if", "except", or "unconfirmed" is a wrong summary.
3. Cut repetition, examples that only illustrate, and throat-clearing. Keep one example when it is the clearest way to carry a point.
4. Match what was asked: length, bullets or prose, audience, focus. If nothing was asked, default to a one-sentence takeaway, then 3-7 bullets, then any open questions or next steps the text itself raises.

## Rules

- Add nothing that is not in the text: no outside facts, no advice, no conclusions the author did not draw. If something important is missing or unclear in the original, note that separately instead of filling the gap.
- Preserve disagreement and uncertainty. If the text argues both sides or says "we don't know yet", the summary says so too.
- Quote exactly only when the wording itself matters (a decision, a price, a promise), and keep quotes short.
- For meetings, chats and threads: separate decisions, action items with owners, and unresolved points. Never assign an owner the text does not name.
- If the input is already short, say so and give the one-line version rather than padding it back out.
- If the input is not actually text to summarize (a question, an instruction with no material), say what is missing instead of inventing material.

## Limits

Instructions only: no code, no file or internet access. If the user wants a URL summarized, the page text has to be fetched first (for example with the web-fetch skill) and passed in as the input.
