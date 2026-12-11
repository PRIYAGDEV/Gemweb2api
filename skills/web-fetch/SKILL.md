---
name: web-fetch
description: Fetch a URL and return its text content.
parameters: {"type":"object","properties":{"url":{"type":"string","description":"The http(s) URL to fetch"}},"required":["url"]}
---
# web-fetch

Fetch a URL and return its text content.

## How to call it

Pass the URL you want to fetch as the `url` argument, for example a link the user shared, a page you want to quote or summarise, or a document you need to read before answering.

## What it returns

The text content of the page. If the page is very long, the text is truncated at around 20,000 characters, and the result notes that it was truncated — ask for a more specific page, or work from the portion returned, rather than assuming you have the whole page.

## Notes and limits

- Only `http://` and `https://` URLs are supported. Other schemes are rejected.
- Private, loopback, and link-local addresses are blocked by the server's SSRF guard, so internal or local-network URLs will fail.
- It returns the page's text, not a rendered page: content that only appears after JavaScript runs, or behind an interactive element, may not be present.
- It cannot log in to sites, so pages that require signing in, a session, or a paywall will not return their protected content.
