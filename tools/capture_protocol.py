#!/usr/bin/env python3
"""Redact a captured Gemini StreamGenerate request down to slot facts.

When Google changes the web protocol, the useful evidence is WHICH
payload slots hold which numbers/enums -- never your prompt, cookies,
tokens, conversation ids or file references. This tool takes what
Brave/Chrome DevTools gives you and prints only that safe shape:

  * a HAR export (DevTools > Network > right-click > Save all as HAR)
  * a form-encoded request body (f.req=...&at=...)
  * the f.req value alone ([null, "[...]"]), URL-encoded or not
  * the inner JSON list alone
  * DevTools "Copy as fetch" / payload text containing f.req

Redaction is default-deny for strings: numbers, booleans and nulls
are kept; a string survives only if it is an aspect ratio ("16:9"),
a locale ("en", "en-US"), empty, or a known short code. Everything
else -- prompt (length + short hash only), cookies, at/SNlM0e and
other tokens, UUIDs, c_/r_/rc_ ids, emails, URLs, file refs, long or
token-like strings -- is replaced by its kind and length. HAR
headers and cookies are never read into the output at all; URL query
strings are dropped except the build label (bl), which is the one
useful, public value.

Still read the output once before sharing it. It should contain
nothing personal, and you are the final check.

Usage (Windows first):
    python tools\\capture_protocol.py capture.har
    python tools\\capture_protocol.py payload.txt --out redacted.json
    capture-protocol.bat capture.har
    python3 tools/capture_protocol.py -          (read stdin)

Stdlib only. Nothing is sent anywhere; this only reads a local file.
"""

import argparse
import hashlib
import json
import re
import sys
import urllib.parse

_SAFE_STRING = re.compile(
    r"^(?:|\d{1,2}:\d{1,2}|[a-z]{2}(?:-[A-Z]{2})?|generic|en|"
    r"boq_[\w.-]+)$")
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
                   r"[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_CONV_ID = re.compile(r"^(?:c|r|rc)_[0-9a-f]{6,}$")


def _string_kind(text):
    if _UUID.match(text):
        return "uuid"
    if _CONV_ID.match(text):
        return "conversation_id"
    if _EMAIL.search(text):
        return "email_or_text"
    if text.startswith(("http://", "https://")):
        return "url"
    if text.startswith("/"):
        return "file_ref_or_path"
    if " " not in text and len(text) >= 16:
        return "token_like"
    return "text"


def redact_value(value, path=()):
    """One payload value -> its safe shape (default-deny strings)."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if path == (0, 0):
            return {"redacted": "prompt", "length": len(value),
                    "sha256": hashlib.sha256(
                        value.encode("utf-8", "replace")).hexdigest()[:12]}
        if len(value) <= 60 and _SAFE_STRING.match(value):
            return value
        return {"redacted": _string_kind(value), "length": len(value)}
    if isinstance(value, list):
        return [redact_value(item, path + (i,))
                for i, item in enumerate(value)]
    if isinstance(value, dict):
        out = {}
        for i, (key, item) in enumerate(value.items()):
            safe_key = key if re.fullmatch(r"\d{1,4}|[A-Za-z_]{1,24}",
                                           str(key)) else "redacted_key_%d" % i
            out[safe_key] = redact_value(item, path + (safe_key,))
        return out
    return {"redacted": type(value).__name__}


def redact_inner(inner, source="payload", build=None, form_fields=None):
    """The shareable report for one inner StreamGenerate list."""
    slots = {}
    for i, value in enumerate(inner):
        if value is not None:
            slots[str(i)] = redact_value(value, (i,))
    message = inner[0] if inner and isinstance(inner[0], list) else []
    extras = message[9] if len(message) > 9 else None
    summary = {
        "inner_length": len(inner),
        "inner_17_turn": redact_value(inner[17], (17,))
        if len(inner) > 17 else None,
        "inner_41_persistence": redact_value(inner[41], (41,))
        if len(inner) > 41 else None,
        "inner_49_feature_mode": inner[49] if len(inner) > 49 else None,
        "inner_54": redact_value(inner[54], (54,))
        if len(inner) > 54 else None,
        "inner_55_composer_options": redact_value(inner[55], (55,))
        if len(inner) > 55 else None,
        "inner_79_model_category": redact_value(inner[79], (79,))
        if len(inner) > 79 else None,
        "message_9_6_media": redact_value(extras[6], (0, 9, 6))
        if isinstance(extras, list) and len(extras) > 6 else None,
        "has_file_refs": bool(len(message) > 3 and message[3]),
    }
    report = {"source": source, "summary": summary, "slots": slots}
    if build:
        report["build_bl"] = build if _SAFE_STRING.match(build) else None
    if form_fields:
        # Field NAMES only; at= and friends never keep their values.
        report["form_fields"] = sorted(form_fields)
    return report


def _inner_from_freq(freq):
    """f.req text/value -> inner list, or None."""
    if isinstance(freq, str):
        freq = freq.strip()
        for candidate in (freq, urllib.parse.unquote_plus(freq)):
            try:
                freq = json.loads(candidate)
                break
            except ValueError:
                continue
        else:
            return None
    if isinstance(freq, list) and len(freq) >= 2 \
            and isinstance(freq[1], str):
        try:
            inner = json.loads(freq[1])
        except ValueError:
            return None
        return inner if isinstance(inner, list) else None
    if isinstance(freq, list) and freq and isinstance(freq[0], list):
        return freq  # already the inner list (message at [0])
    return None


def _captures_from_body(text, source):
    """Form body / bare f.req / fetch text -> [report, ...]."""
    fields = {}
    if "f.req=" in text:
        # Works for a raw form body and for copy-as-fetch text that
        # embeds one: take the form-looking tail.
        tail = text[text.index("f.req="):]
        tail = tail.split('"')[0].split("'")[0].strip()
        fields = dict(urllib.parse.parse_qsl(tail, keep_blank_values=True))
        inner = _inner_from_freq(fields.get("f.req", ""))
        if inner is not None:
            return [redact_inner(inner, source,
                                 form_fields=list(fields))]
    match = re.search(r"f\.req\s*[:=]\s*(\[.*)", text, re.DOTALL)
    for candidate in ([match.group(1)] if match else []) + [text]:
        inner = _inner_from_freq(candidate.strip().rstrip(",;"))
        if inner is not None:
            return [redact_inner(inner, source)]
    return []


def captures_from_text(text):
    """Any supported input -> list of redacted capture reports."""
    text = (text or "").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict) and isinstance(
            (data.get("log") or {}).get("entries"), list):
        reports = []
        for entry in data["log"]["entries"]:
            request = entry.get("request") or {}
            url = request.get("url") or ""
            if "StreamGenerate" not in url:
                continue
            parsed = urllib.parse.urlparse(url)
            build = dict(urllib.parse.parse_qsl(parsed.query)).get("bl")
            post = request.get("postData") or {}
            body = post.get("text") or ""
            if not body and post.get("params"):
                body = urllib.parse.urlencode(
                    {p.get("name", ""): p.get("value", "")
                     for p in post["params"]})
            for report in _captures_from_body(body, "har"):
                report["path"] = parsed.path  # no query, no ids
                if build and _SAFE_STRING.match(build):
                    report["build_bl"] = build
                reports.append(report)
        return reports
    if data is not None:
        inner = _inner_from_freq(data)
        if inner is not None:
            return [redact_inner(inner, "json")]
    return _captures_from_body(text, "payload")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Redact a Gemini StreamGenerate capture (HAR, "
                    "form body or f.req) down to safe slot facts.")
    parser.add_argument("input", help="capture file, or - for stdin")
    parser.add_argument("--out", help="write JSON here instead of stdout")
    args = parser.parse_args(argv)
    if args.input == "-":
        text = sys.stdin.read()
    else:
        with open(args.input, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    reports = captures_from_text(text)
    if not reports:
        print("No StreamGenerate f.req found in that input. In Brave: "
              "F12 > Network, send one image/video, click the "
              "StreamGenerate request, then save a HAR or copy the "
              "Payload's f.req. See README: \"If generation breaks\".",
              file=sys.stderr)
        return 2
    output = json.dumps(
        {"tool": "capture_protocol", "captures": reports,
         "note": "Prompt, cookies, tokens, ids, emails, URLs and file "
                 "refs were redacted by default-deny. Read once "
                 "before sharing."},
        indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(output + "\n")
        print("Wrote %d redacted capture(s) to %s. Read it once before "
              "sharing." % (len(reports), args.out))
    else:
        print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
