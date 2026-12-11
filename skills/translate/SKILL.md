---
name: translate
description: Translate text naturally into the language asked for, keeping tone, formatting, names and numbers.
parameters: {"type":"object","properties":{"input":{"type":"string","description":"What to translate. Start with the target language and any style notes (formal, casual, technical, keep code untouched), then the text."}},"required":["input"]}
---
# translate

Translate the given text into the language asked for, so it reads as if a native speaker wrote it for the same purpose.

## How to work

1. Detect the source language. If no target language is given, translate into English when the source is not English, and ask nothing - but state the pair you used in one short line. If the text is already in the target language, say so and return it cleaned up only if that was asked.
2. Translate meaning and intent, not word by word. Idioms become the natural equivalent in the target language, not a literal puzzle.
3. Keep the register: a casual chat stays casual, a contract stays formal, marketing stays punchy. Keep humour working where you can, and note it briefly where a pun simply cannot cross.

## Keep intact

- Names of people, companies, products and places (use the established local form when one exists).
- Numbers, dates, units, prices and phone numbers. Do not convert units or currencies unless asked; if you do, show the original too.
- Formatting: headings, bullets, tables, line breaks, markdown, placeholders like {name} or %s, URLs, email addresses, and code. Code stays code - translate only comments and user-facing strings, and only when that is clearly wanted.
- Terms that must stay consistent: pick one translation per technical term and use it throughout.

## Output

- The translation itself, clean, ready to paste. No preamble about being an AI.
- After it, only if genuinely needed, a short "Notes" section: ambiguous phrases and the reading you chose, untranslatable bits, or a term you kept in the original and why.
- If a passage is garbled or cut off, translate what is there and mark the gap rather than inventing the missing words.

## Limits

Instructions only: no code, no files, no internet. For legal, medical or safety-critical text, translate carefully and add one line recommending a qualified human check before it is relied on.
