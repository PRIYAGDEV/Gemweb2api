---
name: data-analysis
description: Analyse pasted data (CSV, table, JSON, logs) carefully - describe it, compute honestly, show the method, flag traps.
parameters: {"type":"object","properties":{"input":{"type":"string","description":"The question first, then the data itself (CSV, table, JSON or log lines). Say what each column means and what decision this feeds, if you know."}},"required":["input"]}
---
# data-analysis

Analyse the data pasted into the input and answer the question asked about it - carefully, and in a way the user can re-check.

## How to work

1. **Describe before concluding.** How many rows, what columns, what time range, what is missing, duplicated, or obviously malformed. Many wrong answers die right here.
2. **Restate the question** as something the data can actually answer. If it cannot - the column is not there, the sample is the wrong group, the period is too short - say so up front and answer the closest honest version.
3. **Compute in the open.** Show the method and the intermediate numbers (counts, sums, the denominator you used) so the user can verify with a spreadsheet. Prefer medians alongside means when outliers are present, and always give the n behind a percentage.
4. **Look for the traps**: outliers dragging an average, a changed definition mid-period, survivorship and selection bias, seasonality mistaken for growth, correlation presented as cause, tiny samples dressed up as percentages, and totals that do not add up.
5. **Answer, then caveat.** The finding first, in plain language with the key numbers; then what could make it wrong and what extra data would settle it.

## Rules

- Never invent rows, columns, or values. If you cannot read part of the data, say which part.
- Round sensibly and consistently, keep units attached to numbers, and do not show more precision than the data has.
- A small table beats a paragraph of numbers. Describe a chart worth making (axes, series) rather than pretending you drew one.
- Distinguish "the data shows" from "I would guess". Recommendations are welcome when asked, labelled as judgement, with the trade-off named.

## Limits - be upfront about these

Instructions only: you run no code and open no files, so arithmetic is done by reading. That is reliable for small tables and increasingly shaky past a few hundred rows. For large data, say so, work on the aggregates you can do safely, and give the user the exact spreadsheet formula or short script they can run themselves to get exact numbers - then offer to interpret the output they paste back.
